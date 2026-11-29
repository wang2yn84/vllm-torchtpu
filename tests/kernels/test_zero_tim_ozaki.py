# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for Zero-TIM (Ozaki int8-slice) kernels and config plumbing."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.zero_tim import mode_spec, ozaki_ops, pallas_ozaki, pallas_ozaki_kv


def test_ozaki_ops_is_pure_jax_leaf():
    """kernels/zero_tim/{ozaki_ops,pallas_ozaki,mode_spec}.py must have zero vllm/torch_tpu imports."""
    forbidden = ("vllm", "torch", "torch_tpu")
    for mod in (ozaki_ops, pallas_ozaki, pallas_ozaki_kv, mode_spec):
        src_path = Path(mod.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"{mod.__name__}: forbidden import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"{mod.__name__}: forbidden import {node.module}"
    # Socrates Q6: ozaki_ops.py must stay a zero-dispatch reference (never import pallas_ozaki)
    oz_src = Path(ozaki_ops.__file__).read_text(encoding="utf-8")
    assert "pallas_ozaki" not in oz_src


def test_envs_default_off_and_validation(monkeypatch):
    """TPU_ZERO_TIM_MODE defaults to 'off', accepts all P63 modes, and rejects unknown values."""
    from vllm_torchtpu import env_validation, envs

    monkeypatch.delenv("TPU_ZERO_TIM_MODE", raising=False)
    assert envs.TPU_ZERO_TIM_MODE == "off"

    for m in ("d3x2t", "d3x2t_p7", "w8_oz2", "w8_oz2_all", "d3x2t_xla"):
        monkeypatch.setenv("TPU_ZERO_TIM_MODE", m)
        assert envs.TPU_ZERO_TIM_MODE == m
        spec = mode_spec.get_zero_tim_spec(m)
        assert spec.name == m

    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "invalid_mode")
    with pytest.raises(ValueError, match="TPU_ZERO_TIM_MODE"):
        _ = envs.TPU_ZERO_TIM_MODE

    assert "XLA_FLAGS" in env_validation.PACKAGE_WRITTEN_ENV_VARS


@pytest.mark.parametrize("k_dim", [256, 1024, 2048, 3072])
def test_row_parallel_tp_invariance_0ulp(k_dim: int):
    """Sharded RowParallel (AllReduce(MAX) + int32 AllReduce(SUM)) is 0-ULP across TP=1,2,4."""
    rng = np.random.default_rng(42 + k_dim)
    m, n = 8, 64
    x = jnp.array(
        rng.standard_normal((m, k_dim)).astype(np.float32), dtype=jnp.bfloat16
    )
    w = jnp.array(
        rng.standard_normal((n, k_dim)).astype(np.float32), dtype=jnp.bfloat16
    )

    # TP=1 reference
    w0_1, w1_1, w2_1, ew_1 = ozaki_ops.oz3_slice_2d(
        ozaki_ops.ftz_bf16(w).astype(jnp.float32)
    )
    ref = ozaki_ops.oz3_col_mm_bf16(x, w0_1, w1_1, w2_1, ew_1)
    ref_bits = np.asarray(ref.astype(jnp.float32)).view(np.int32)

    for tp in (2, 4):
        assert k_dim % tp == 0
        k_sh = k_dim // tp
        # Weight-row amax sync across TP shards (at load time)
        wf = ozaki_ops.ftz_bf16(w).astype(jnp.float32)
        mw_global = jnp.max(
            jnp.stack(
                [
                    jnp.max(jnp.abs(wf[:, r * k_sh : (r + 1) * k_sh]), axis=-1)
                    for r in range(tp)
                ],
                axis=0,
            ),
            axis=0,
        )
        w_shards = [
            ozaki_ops.oz3_slice_with_mx(wf[:, r * k_sh : (r + 1) * k_sh], mw_global)
            for r in range(tp)
        ]
        ew_global = w_shards[0][3]

        # Runtime: AllReduce(MAX) on activation row amax
        xf = ozaki_ops.ftz_bf16(x).astype(jnp.float32)
        mx_global = jnp.max(
            jnp.stack(
                [
                    jnp.max(jnp.abs(xf[:, r * k_sh : (r + 1) * k_sh]), axis=-1)
                    for r in range(tp)
                ],
                axis=0,
            ),
            axis=0,
        )

        # Runtime: local int32 partial sums + exact int32 AllReduce(SUM)
        g_sum = jnp.zeros((3, m, n), dtype=jnp.int32)
        eh_global = None
        for r in range(tp):
            x_sh = x[:, r * k_sh : (r + 1) * k_sh]
            w0_sh, w1_sh, w2_sh, _ = w_shards[r]
            g_r, eh_r = ozaki_ops.oz3_row_gemm_raw3(
                x_sh, mx_global, w0_sh, w1_sh, w2_sh
            )
            g_sum = g_sum + g_r
            eh_global = eh_r

        assert eh_global is not None
        out_tp = ozaki_ops.oz3_epilogue_bf16(g_sum, eh_global, ew_global)
        out_bits = np.asarray(out_tp.astype(jnp.float32)).view(np.int32)
        assert np.array_equal(out_bits, ref_bits), (
            f"TP={tp} K={k_dim} diverged from TP=1: "
            f"max_abs={np.max(np.abs(np.asarray(out_tp, dtype=np.float32) - np.asarray(ref, dtype=np.float32)))}"
        )


def test_canonical_vocab_log_normalizer_matches_f32():
    """Canonical 8-block log normalizer matches fp32 log_softmax to ~1e-6."""
    rng = np.random.default_rng(7)
    logits = jnp.array(rng.standard_normal((4, 256)).astype(np.float32))
    gm, log_gs = ozaki_ops.ozaki_vocab_log_normalizer(logits)
    got = (logits - gm) - log_gs
    ref = jax.nn.log_softmax(logits, axis=-1)
    assert np.max(np.abs(np.asarray(got) - np.asarray(ref))) < 5e-6


def test_rpa_5d_stale_kv_tail_invariance():
    """Stale non-zero KV cache entries at slots >= kv_len must produce 0-ULP diff."""
    rng = np.random.default_rng(123)
    num_q_heads, num_kv_heads, head_dim = 4, 2, 128
    block_size = 128
    num_pages = 4
    seq_len = 5
    kv_len = 5

    q = jnp.array(
        rng.standard_normal((seq_len, num_q_heads, head_dim)), dtype=jnp.bfloat16
    )
    k = jnp.array(
        rng.standard_normal((seq_len, num_kv_heads, head_dim)), dtype=jnp.bfloat16
    )
    v = jnp.array(
        rng.standard_normal((seq_len, num_kv_heads, head_dim)), dtype=jnp.bfloat16
    )

    # 5D HEAD_ALONG_SUBLANE: [num_blocks, 128, cdiv(2*H_KV, p), p, D]
    kv_clean = jnp.zeros(
        (num_pages, block_size, num_kv_heads, 2, head_dim), dtype=jnp.bfloat16
    )
    kv_dirty = jnp.full(
        (num_pages, block_size, num_kv_heads, 2, head_dim),
        100.0,
        dtype=jnp.bfloat16,
    )

    seq_lens = jnp.array([kv_len], dtype=jnp.int32)
    block_tables = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    query_start_loc = jnp.array([0, seq_len], dtype=jnp.int32)
    request_distribution = jnp.array([0, 0, 1], dtype=jnp.int32)
    sm_scale = float(1.0 / np.sqrt(head_dim))

    _, out_clean = ozaki_ops.ozaki_ragged_paged_attn_5d(
        kv_clean,
        q,
        k,
        v,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        sm_scale=sm_scale,
    )
    _, out_dirty = ozaki_ops.ozaki_ragged_paged_attn_5d(
        kv_dirty,
        q,
        k,
        v,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        sm_scale=sm_scale,
    )
    bits_clean = np.asarray(out_clean.astype(jnp.float32)).view(np.int32)
    bits_dirty = np.asarray(out_dirty.astype(jnp.float32)).view(np.int32)
    assert np.array_equal(bits_clean, bits_dirty), (
        f"Stale KV tail leaked into attention output: "
        f"max_abs={np.max(np.abs(np.asarray(out_clean, dtype=np.float32) - np.asarray(out_dirty, dtype=np.float32)))}"
    )


def test_scatter_kv_vectorized_zero_tail_query_start_loc():
    """Vectorized KV scatter must handle zero-padded query_start_loc tail from vllm-torchtpu."""
    rng = np.random.default_rng(63)
    num_blocks, page_size, h_kv, d = 8, 128, 2, 128
    t_pad = 16
    max_num_seqs, pages_per_seq = 8, 2

    k = jnp.asarray(rng.standard_normal((t_pad, h_kv, d)), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((t_pad, h_kv, d)), dtype=jnp.bfloat16)
    kv_flat = jnp.zeros((num_blocks, page_size, 2 * h_kv, d), dtype=jnp.bfloat16)
    # 3 active requests with lens 3, 4, 2 -> total 9 tokens; tail padded with 0s!
    seq_lens = jnp.array([3, 4, 2, 0, 0, 0, 0, 0], dtype=jnp.int32)
    q_start = jnp.array([0, 3, 7, 9, 0, 0, 0, 0, 0], dtype=jnp.int32)
    bt_2d = jnp.arange(max_num_seqs * pages_per_seq, dtype=jnp.int32).reshape(
        max_num_seqs, pages_per_seq
    ) % num_blocks

    kv_out = pallas_ozaki._scatter_kv_vectorized(
        kv_flat, k, v, seq_lens, bt_2d, q_start, jnp.int32(3)
    )
    # Verify request 1 (tokens 3..6) landed in block bt_2d[1, 0]=2, slots 0..3
    for i in range(4):
        got_k = kv_out[2, i, 0 : 2 * h_kv : 2, :]
        got_v = kv_out[2, i, 1 : 2 * h_kv : 2, :]
        assert jnp.array_equal(got_k, k[3 + i])
        assert jnp.array_equal(got_v, v[3 + i])


def test_rpa_5d_last_slot_no_clobber():
    """Request at the exact last token slot t_pad - 1 must not be clobbered by padding."""
    rng = np.random.default_rng(99)
    h_q, h_kv, d = 4, 2, 128
    B = 4
    t_pad = 4  # exact match: last req sits at t_pad - 1
    q = jnp.asarray(rng.standard_normal((t_pad, h_q, d)) * 0.5, dtype=jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((t_pad, h_kv, d)) * 0.5, dtype=jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((t_pad, h_kv, d)) * 0.5, dtype=jnp.bfloat16)
    kv = jnp.zeros((8, 128, h_kv, 2, d), dtype=jnp.bfloat16)
    seq_lens = jnp.array([1, 1, 1, 1], dtype=jnp.int32)
    bt = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    q_start = jnp.array([0, 1, 2, 3, 4], dtype=jnp.int32)
    dist = jnp.array([4, 4, 4], dtype=jnp.int32)

    _, out = ozaki_ops.ozaki_ragged_paged_attn_5d(
        kv, q, k, v, seq_lens, bt, q_start, dist, sm_scale=float(1.0 / np.sqrt(d))
    )
    assert float(jnp.linalg.norm(out[3].astype(jnp.float32))) > 0.1


def test_slice_w_oz_kn_matches_oz3_and_w8():
    """slice_w_oz_kn_jax produces [K, N] slices matching oz3_slice_2d and W8-Oz2."""
    rng = np.random.default_rng(7)
    w_nk = jnp.asarray(rng.standard_normal((64, 128)) * 0.05, dtype=jnp.bfloat16)
    sl3, pew3 = pallas_ozaki.slice_w_oz_kn_jax(w_nk, sw=3)
    w0, w1, w2, ew = ozaki_ops.oz3_slice_2d(ozaki_ops.ftz_bf16(w_nk).astype(jnp.float32))
    assert len(sl3) == 3 and sl3[0].shape == (128, 64)
    assert jnp.array_equal(sl3[0], w0.T)
    assert jnp.array_equal(sl3[1], w1.T)
    assert jnp.array_equal(sl3[2], w2.T)
    assert jnp.array_equal(pew3, ozaki_ops.pow2_f32(ew - jnp.int32(7)))

    sl1, s_w = pallas_ozaki.slice_w_oz_kn_jax(w_nk, sw=1)
    assert len(sl1) == 1 and sl1[0].shape == (128, 64) and sl1[0].dtype == jnp.int8
    assert s_w.shape == (64,) and float(jnp.min(s_w)) > 0.0


# ===================== P67 pre-sliced KV cache (CPU-checkable parts) =====================


@pytest.mark.parametrize(
    ("h_kv", "sk", "sv", "want"),
    [(8, 3, 3, 49), (4, 3, 3, 25), (2, 3, 3, 16), (8, 2, 2, 33), (4, 2, 2, 17), (2, 2, 2, 16)],
)
def test_presliced_slot_count_is_single_owner(h_kv, sk, sv, want):
    """mode_spec (allocator) and PreslicedKVLayout (kernels) agree on the page slot count."""
    assert mode_spec.presliced_kv_n_slots(h_kv, sk, sv) == want
    lay = pallas_ozaki_kv.PreslicedKVLayout(h_kv, sk, sv)
    assert lay.n_slots == want
    assert lay.vs0 + h_kv * sv <= want and lay.rows_tok <= want


@pytest.mark.parametrize(
    ("h_kv", "sk", "sv", "want"),
    [(8, 3, 3, 65), (8, 2, 2, 49), (4, 2, 2, 33), (2, 2, 2, 25)],
)
def test_presliced_keep_open_slot_count(h_kv, sk, sv, want):
    """Speculative decoding layout: slices follow the open view, never overlap it."""
    assert mode_spec.presliced_kv_n_slots(h_kv, sk, sv, keep_open_view=True) == want
    lay = pallas_ozaki_kv.PreslicedKVLayout.for_n_slots(h_kv, sk, sv, want)
    assert lay.keep_open and lay.n_slots == want
    assert lay.kt(0, 0) == lay.slices0 == lay.rows_tok
    assert lay.vs(h_kv - 1, sv - 1) == want - 1
    plain = pallas_ozaki_kv.PreslicedKVLayout.for_n_slots(
        h_kv, sk, sv, mode_spec.presliced_kv_n_slots(h_kv, sk, sv)
    )
    assert not plain.keep_open and plain.slices0 == 0
    with pytest.raises(ValueError, match="no pre-sliced KV layout"):
        pallas_ozaki_kv.PreslicedKVLayout.for_n_slots(h_kv, sk, sv, want + 1)


@pytest.mark.parametrize("keep_open", [False, True])
def test_presliced_seal_keeps_open_view_only_with_keep_open(keep_open):
    """A sealed page is still readable as bf16 iff the keep-open layout is used.

    Under speculative decoding a draft that writes slot 127 seals the page; if
    the draft is rejected the page is open again and attention reads its bf16
    view, which the default layout has overwritten with slices.
    """
    h_kv = 8
    lay = pallas_ozaki_kv.PreslicedKVLayout(h_kv, 2, 2, keep_open)
    nb = 8 * 4 + 1
    kv = jnp.full((nb, lay.n_slots, 1, 128, 128), 7.0, jnp.bfloat16)
    sl, bt, qs, nr = _ragged_meta([128], [0])
    t_pad = 128
    rng = np.random.default_rng(69)
    k = ozaki_ops.ftz_bf16(jnp.asarray(rng.standard_normal((t_pad, h_kv, 128)), jnp.bfloat16))
    v = ozaki_ops.ftz_bf16(jnp.asarray(rng.standard_normal((t_pad, h_kv, 128)), jnp.bfloat16))
    valid, blk, poff = pallas_ozaki_kv.token_positions(sl, bt, qs, nr, t_pad)
    kv = pallas_ozaki_kv.write_tokens(kv, k, v, valid, blk, poff, lay)
    seal = pallas_ozaki_kv.seal_list(valid, blk, poff, t_pad, 8, nb)
    sealed = pallas_ozaki_kv.seal_pages_xla(kv, seal, lay)
    kk, vv = pallas_ozaki_kv.open_view_xla(sealed, lay)
    same = bool(
        np.array_equal(np.asarray(kk[0, :, :]), np.asarray(jnp.swapaxes(k, 0, 1)))
        and np.array_equal(np.asarray(vv[0, :, :]), np.asarray(jnp.swapaxes(v, 0, 1)))
    )
    assert same == keep_open
    kf = k.astype(jnp.float32)
    for h in range(h_kv):
        _, k1, _, ek = ozaki_ops.oz3_slice_2d(kf[:, h])
        np.testing.assert_array_equal(np.asarray(sealed[0, lay.slot_e, 0, h], np.int32), np.asarray(ek))
        np.testing.assert_array_equal(
            np.asarray(sealed[0, lay.kt(h, 1), 0], np.float32).T, np.asarray(k1, np.float32)
        )


def test_slice_along_matches_oz3_rows_and_columns():
    """XLA seal-time slicing == canonical oz3_slice_2d per row (K) and per column (V)."""
    rng = np.random.default_rng(67)
    x = jnp.asarray(rng.standard_normal((128, 128)) * 3.0, jnp.bfloat16)
    x = x.at[5].set(0.0).at[:, 7].set(jnp.bfloat16(1e-30))  # zero row, FTZ-scale column
    xf = ozaki_ops.ftz_bf16(x).astype(jnp.float32)
    sl, e = pallas_ozaki_kv.slice_along(xf, 3, axis=1)
    r0, r1, r2, re = ozaki_ops.oz3_slice_2d(xf)
    for a, b in zip(sl, (r0, r1, r2)):
        np.testing.assert_array_equal(np.asarray(a, np.int32), np.asarray(b, np.int32))
    np.testing.assert_array_equal(np.asarray(e[:, 0]), np.asarray(re))
    slc, ec = pallas_ozaki_kv.slice_along(xf, 3, axis=0)
    c0, _, c2, ce = ozaki_ops.oz3_slice_2d(xf.T)
    np.testing.assert_array_equal(np.asarray(slc[0], np.int32).T, np.asarray(c0, np.int32))
    np.testing.assert_array_equal(np.asarray(slc[2], np.int32).T, np.asarray(c2, np.int32))
    np.testing.assert_array_equal(np.asarray(ec[0]), np.asarray(ce))


def _ragged_meta(lens, ctx, max_num_seqs=8, pps=4):
    sl = np.zeros((max_num_seqs,), np.int32)
    qs = np.zeros((max_num_seqs + 1,), np.int32)
    for r, (n, c) in enumerate(zip(lens, ctx)):
        sl[r] = c + n
        qs[r + 1] = qs[r] + n
    bt = jnp.arange(max_num_seqs * pps, dtype=jnp.int32).reshape(max_num_seqs, pps)
    return jnp.asarray(sl), bt, jnp.asarray(qs), jnp.int32(len(lens))


@pytest.mark.parametrize("h_kv", [8, 4, 2])
def test_presliced_write_open_view_and_seal_roundtrip(h_kv):
    """Token writes land in the open view; sealing writes K^T/V slices + exponents of exactly those pages."""
    lay = pallas_ozaki_kv.PreslicedKVLayout(h_kv, 3, 3)
    nb = 8 * 4 + 1
    kv = jnp.full((nb, lay.n_slots, 1, 128, 128), 7.0, jnp.bfloat16)  # recycled garbage
    lens, ctx = [130, 1, 127], [0, 255, 1]  # seq0 fills page 0, seq1 fills page 1, seq2 fills page 0
    sl, bt, qs, nr = _ragged_meta(lens, ctx)
    t_pad = 512
    rng = np.random.default_rng(h_kv)
    k = ozaki_ops.ftz_bf16(jnp.asarray(rng.standard_normal((t_pad, h_kv, 128)), jnp.bfloat16))
    v = ozaki_ops.ftz_bf16(jnp.asarray(rng.standard_normal((t_pad, h_kv, 128)), jnp.bfloat16))
    valid, blk, poff = pallas_ozaki_kv.token_positions(sl, bt, qs, nr, t_pad)
    kv = pallas_ozaki_kv.write_tokens(kv, k, v, valid, blk, poff, lay)
    kk, vv = pallas_ozaki_kv.open_view_xla(kv, lay)
    # seq0 token 129 -> block 1 (bt row 0), slot 1; seq2 token 0 (pos 1) -> block 8, slot 1
    np.testing.assert_array_equal(np.asarray(kk[1, :, 1]), np.asarray(k[129]))
    np.testing.assert_array_equal(np.asarray(vv[8, :, 1]), np.asarray(v[131]))
    seal = pallas_ozaki_kv.seal_list(valid, blk, poff, t_pad, 8, nb)
    assert sorted(int(b) for b in np.asarray(seal) if b >= 0) == [0, 5, 8]
    sealed = pallas_ozaki_kv.seal_pages_xla(kv, seal, lay)
    # Block 0 (seq0 tokens 0..127): K^T slices + e_k and V slices + e_v match oz3 slicing.
    kf = k[0:128].astype(jnp.float32)  # [tok, H, d]
    for h in range(h_kv):
        k0, k1, k2, ek = ozaki_ops.oz3_slice_2d(kf[:, h])
        np.testing.assert_array_equal(
            np.asarray(sealed[0, lay.kt(h, 1), 0], np.float32).T, np.asarray(k1, np.float32)
        )
        np.testing.assert_array_equal(np.asarray(sealed[0, lay.slot_e, 0, h], np.int32), np.asarray(ek))
        v0, _, _, ev = ozaki_ops.oz3_slice_2d(v[0:128, h].astype(jnp.float32).T)
        np.testing.assert_array_equal(
            np.asarray(sealed[0, lay.vs(h, 0), 0], np.float32).T, np.asarray(v0, np.float32)
        )
        np.testing.assert_array_equal(np.asarray(sealed[0, lay.slot_e, 0, h_kv + h], np.int32), np.asarray(ev))
    # Unsealed blocks keep their open view untouched.
    np.testing.assert_array_equal(np.asarray(sealed[1]), np.asarray(kv[1]))


def test_presliced_kv_cache_shape_env_gated(monkeypatch):
    """The inflated page shape only exists with Zero-TIM on AND TPU_ZERO_TIM_PRESLICED_KV=1."""
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "d3x2t")
    monkeypatch.delenv("TPU_ZERO_TIM_PRESLICED_KV", raising=False)
    base = PallasAttentionBackend.get_kv_cache_shape(10, 128, 8, 128, "bfloat16")
    assert base == (10, 128, 8, 2, 128)
    monkeypatch.setenv("TPU_ZERO_TIM_PRESLICED_KV", "1")
    assert PallasAttentionBackend.get_kv_cache_shape(10, 128, 8, 128, "bfloat16") == (10, 49, 1, 128, 128)
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "w8_oz2")
    assert PallasAttentionBackend.get_kv_cache_shape(10, 128, 8, 128, "bfloat16") == (10, 33, 1, 128, 128)
    import types

    from vllm_torchtpu.layers.adapter import attention as attn_mod

    # Speculative decoding: the slices must not overwrite the open view.
    monkeypatch.setattr(
        attn_mod,
        "get_current_vllm_config_or_none",
        lambda: types.SimpleNamespace(speculative_config=object()),
    )
    assert PallasAttentionBackend.get_kv_cache_shape(10, 128, 8, 128, "bfloat16") == (
        10, 49, 1, 128, 128)
    monkeypatch.setattr(attn_mod, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "d3x2t_xla")
    with pytest.raises(ValueError, match="Pallas"):
        PallasAttentionBackend.get_kv_cache_shape(10, 128, 8, 128, "bfloat16")
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "off")
    assert PallasAttentionBackend.get_kv_cache_shape(10, 128, 8, 128, "bfloat16") == base


def test_p29_trainer_canon_dispatch_and_logsm():
    """W8-Oz modes take the P29/P61 trainer forms only with the pre-sliced KV cache."""
    for name in ("w8_oz2", "w8_oz2_all"):
        spec = mode_spec.get_zero_tim_spec(name)
        assert spec.attention_open_page_mode(presliced_kv=True) == "p29_trainer"
        assert spec.attention_open_page_mode(presliced_kv=False) == "p7_per_token"
        assert spec.uses_p29_logsm(True) and not spec.uses_p29_logsm(False)
    d3 = mode_spec.get_zero_tim_spec("d3x2t")
    assert d3.attention_open_page_mode(presliced_kv=True) == "a23_block"
    assert not d3.uses_p29_logsm(True)

    rng = np.random.default_rng(29)
    lg = jnp.asarray(rng.standard_normal((4, 151936)) * 4.0, jnp.float32)
    gm, lgs = ozaki_ops.p29_vocab_log_normalizer(lg)
    x = np.asarray(lg, np.float64)
    np.testing.assert_array_equal(np.asarray(gm[:, 0]), np.asarray(lg).max(axis=1))
    want = np.log(np.exp(x - x.max(axis=1, keepdims=True)).sum(axis=1))
    np.testing.assert_allclose(np.asarray(lgs[:, 0], np.float64), want, rtol=0, atol=3e-6)


def test_sw_exp_handles_neginf_and_preserves_finite_and_nan():
    """sw_exp(-inf) must return +0.0 without NaN while preserving finite & NaN bits."""
    xs = jnp.asarray([-np.inf, -200.0, -88.0, -10.0, 0.0, 1.5, 87.0, 200.0, np.nan], jnp.float32)
    ys = np.asarray(ozaki_ops.sw_exp(xs), np.float32)
    assert ys[0] == 0.0 and not np.signbit(ys[0])  # +0.0, no NaN
    assert np.all(np.isfinite(ys[1:8]))
    assert ys[1] == 0.0 and ys[2] == 0.0
    np.testing.assert_allclose(ys[3:6], np.exp(np.array([-10.0, 0.0, 1.5])), rtol=1e-6, atol=1e-7)
    assert np.isnan(ys[8])


def test_vocab_log_normalizers_handle_neginf_masked_logits():
    """-inf masked logits (top-k/top-p, empty blocks, all-masked rows) must never NaN."""
    rng = np.random.default_rng(6903)
    full = rng.standard_normal((4, 151936)).astype(np.float32) * 3.0
    masked = np.full((4, 151936), -np.inf, dtype=np.float32)
    # Row 0: top-20 concentrated in block 0 (blocks 1..7 are all -inf).
    masked[0, :20] = np.linspace(1.0, 5.0, 20, dtype=np.float32)
    # Row 1: unmasked finite logits (must stay bit-identical to unmasked reference).
    masked[1, :] = full[1, :]
    # Row 2: top-p style sparse mask across blocks 2 and 7 only (other blocks all -inf).
    top_p_idx = np.array([40000, 40005, 40100, 145000, 151935], dtype=np.int32)
    top_p_vals = np.array([2.5, 1.0, -0.5, 3.25, 0.75], dtype=np.float32)
    masked[2, top_p_idx] = top_p_vals
    # Row 3: all-masked row (every vocab entry is -inf).
    lg = jnp.asarray(masked)
    want_r0 = float(np.log(np.exp(masked[0, :20].astype(np.float64) - 5.0).sum()))
    want_r1 = float(
        np.log(np.exp(full[1].astype(np.float64) - full[1].max().astype(np.float64)).sum())
    )
    want_r2 = float(np.log(np.exp(top_p_vals.astype(np.float64) - 3.25).sum()))
    token_ids = jnp.asarray([[19], [100], [145000], [0]], dtype=jnp.int32)

    for fn in (ozaki_ops.p29_vocab_log_normalizer, ozaki_ops.ozaki_vocab_log_normalizer):
        gm, lgs = fn(lg)
        gm_np, lgs_np = np.asarray(gm[:, 0], np.float64), np.asarray(lgs[:, 0], np.float64)
        assert np.all(np.isfinite(gm_np)), f"{fn.__name__}: non-finite gm={gm_np}"
        assert np.all(np.isfinite(lgs_np)), f"{fn.__name__}: non-finite lgs={lgs_np}"
        np.testing.assert_allclose(gm_np[:3], [5.0, float(full[1].max()), 3.25], rtol=0, atol=0)
        np.testing.assert_allclose(lgs_np[0], want_r0, rtol=0, atol=3e-6)
        np.testing.assert_allclose(lgs_np[1], want_r1, rtol=0, atol=3e-6)
        np.testing.assert_allclose(lgs_np[2], want_r2, rtol=0, atol=3e-6)
        # All-masked row: (picked - gm) - lgs must be -inf, never NaN.
        picked = jnp.take_along_axis(lg, token_ids, axis=-1)
        lp = np.asarray((picked - gm) - lgs, np.float32)[:, 0]
        assert not np.any(np.isnan(lp)), f"{fn.__name__}: NaN in gathered logprobs {lp}"
        assert np.all(np.isfinite(lp[:3]))
        assert np.isneginf(lp[3])
        # Bit-identical on the unmasked finite row vs running alone.
        gm_u, lgs_u = fn(jnp.asarray(full[1:2]))
        np.testing.assert_array_equal(
            np.asarray(lgs[1:2], np.float32).view(np.int32),
            np.asarray(lgs_u, np.float32).view(np.int32),
        )

    # ozaki_vocab_log_softmax_gather delegates to ozaki_vocab_log_normalizer (0-ULP).
    gathered = np.asarray(ozaki_ops.ozaki_vocab_log_softmax_gather(lg, token_ids), np.float32)
    gm_oz, lgs_oz = ozaki_ops.ozaki_vocab_log_normalizer(lg)
    expected = np.asarray((jnp.take_along_axis(lg, token_ids, axis=-1) - gm_oz) - lgs_oz, np.float32)
    assert not np.any(np.isnan(gathered))
    assert np.isneginf(gathered[3, 0])
    np.testing.assert_array_equal(gathered.view(np.int32), expected.view(np.int32))


def test_zero_tim_bypass_nesting_and_kv_shape(monkeypatch):
    """zero_tim_bypass() is reentrant, exception-safe, and restores standard BF16 KV pages."""
    import types

    from vllm_torchtpu.layers.adapter import attention as attn_mod
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "w8_oz2")
    monkeypatch.setenv("TPU_ZERO_TIM_PRESLICED_KV", "1")
    monkeypatch.setattr(
        attn_mod,
        "get_current_vllm_config_or_none",
        lambda: types.SimpleNamespace(speculative_config=object()),
    )

    assert mode_spec.is_zero_tim_active() is True
    assert PallasAttentionBackend.get_kv_cache_shape(4, 128, 8, 128, "bfloat16") == (
        4,
        49,
        1,
        128,
        128,
    )

    with mode_spec.zero_tim_bypass():
        assert mode_spec.is_zero_tim_active() is False
        assert PallasAttentionBackend.get_kv_cache_shape(
            4, 128, 8, 128, "bfloat16"
        ) == (4, 128, 8, 2, 128)
        with mode_spec.zero_tim_bypass():
            assert mode_spec.is_zero_tim_active() is False
        # Still inside outer bypass.
        assert mode_spec.is_zero_tim_active() is False

    # Restored on exit.
    assert mode_spec.is_zero_tim_active() is True
    assert PallasAttentionBackend.get_kv_cache_shape(4, 128, 8, 128, "bfloat16") == (
        4,
        49,
        1,
        128,
        128,
    )

    # Restored on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with mode_spec.zero_tim_bypass():
            assert mode_spec.is_zero_tim_active() is False
            raise RuntimeError("boom")
    assert mode_spec.is_zero_tim_active() is True

    # Inactive when TPU_ZERO_TIM_MODE=off.
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "off")
    assert mode_spec.is_zero_tim_active() is False

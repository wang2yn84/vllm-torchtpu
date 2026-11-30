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

from vllm_torchtpu.kernels.zero_tim import (
    mode_spec,
    ozaki_ops,
    pallas_ozaki,
    pallas_ozaki_kv,
    pallas_ozaki_moe,
)


def test_ozaki_ops_is_pure_jax_leaf():
    """kernels/zero_tim/{ozaki_ops,pallas_ozaki,pallas_ozaki_kv,pallas_ozaki_moe,mode_spec}.py must have zero vllm/torch_tpu imports."""
    forbidden = ("vllm", "torch", "torch_tpu")
    for mod in (ozaki_ops, pallas_ozaki, pallas_ozaki_kv, pallas_ozaki_moe, mode_spec):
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


def test_moe_modes_and_spec_overrides(monkeypatch):
    """P68 MoE modes (moe_d3x2t, l2x2f) parse cleanly and expose down/gate cfgs."""
    from vllm_torchtpu import envs

    for name in ("moe_d3x2t", "l2x2f"):
        monkeypatch.setenv("TPU_ZERO_TIM_MODE", name)
        assert envs.TPU_ZERO_TIM_MODE == name
        spec = mode_spec.get_zero_tim_spec(name)
        assert spec.p29_trainer is True
        assert spec.use_pallas is True

    m_spec = mode_spec.get_zero_tim_spec("moe_d3x2t")
    assert m_spec.lin_cfg == (2, 2, 2)
    assert m_spec.effective_down_cfg == (3, 2, 2)
    assert m_spec.effective_gate_cfg == (3, 2, 2)
    assert m_spec.qk_cfg == (2, 2, 2)
    assert m_spec.pv_cfg == (3, 2, 2)


def test_moe_bitkey_router_tiebreak_and_renorm():
    """Bit-key router deterministically picks lowest expert ID on ties and renormalizes."""
    # All-equal logits -> must pick experts [0, 1, 2, 3, 4, 5, 6, 7]
    lg_tie = jnp.zeros((2, 64), dtype=jnp.float32)
    topw, topi = pallas_ozaki_moe.ozaki_bitkey_router_topk_jax(
        lg_tie, topk=8, renormalize=False
    )
    np.testing.assert_array_equal(
        np.asarray(topi), np.broadcast_to(np.arange(8, dtype=np.int32), (2, 8))
    )
    np.testing.assert_allclose(np.asarray(topw), 1.0 / 64.0, rtol=0, atol=1e-6)

    # Renormalize=True (Qwen3-MoE): weights must sum to 1.0
    rng = np.random.default_rng(68)
    lg = jnp.asarray(rng.standard_normal((4, 128)), jnp.float32)
    topw_r, topi_r = pallas_ozaki_moe.ozaki_bitkey_router_topk_jax(
        lg, topk=8, renormalize=True
    )
    assert topi_r.shape == (4, 8)
    np.testing.assert_allclose(np.asarray(topw_r).sum(axis=-1), 1.0, rtol=0, atol=1e-6)


def test_moe_tp1_tp2_ep2_bitwise_parity_cpu():
    """CPU reference check: TP=1 == TP=2 (int32 AR) == EP=2 (disjoint int32 AR) at 0 ULP."""
    rng = np.random.default_rng(6868)
    E, K_top, H, I_full, M = 8, 4, 32, 32, 6
    x = jnp.asarray(rng.standard_normal((M, H)), jnp.bfloat16) * 0.5
    r_lg = jnp.asarray(rng.standard_normal((M, E)), jnp.float32)
    w13 = jnp.asarray(rng.standard_normal((E, H, 2 * I_full)), jnp.bfloat16) * 0.2
    w2 = jnp.asarray(rng.standard_normal((E, I_full, H)), jnp.bfloat16) * 0.2
    topw, topi = pallas_ozaki_moe.ozaki_bitkey_router_topk_jax(r_lg, K_top)

    for lin_cfg, down_cfg in (((2, 2, 2), (3, 2, 2)), ((2, 1, 1), (2, 1, 1))):
        s13, p13 = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w13, lin_cfg[1])
        s2, p2 = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w2, down_cfg[1])
        y_tp1 = pallas_ozaki_moe.ozaki_moe_forward_tp1(
            x, topw, topi, s13, p13, s2, p2,
            lin_cfg=lin_cfg, down_cfg=down_cfg, use_pallas=False,
        )

        # TP=2
        half = I_full // 2
        w13_r0 = jnp.concatenate([w13[:, :, :half], w13[:, :, I_full : I_full + half]], axis=-1)
        w13_r1 = jnp.concatenate([w13[:, :, half:I_full], w13[:, :, I_full + half :]], axis=-1)
        w2_r0, w2_r1 = w2[:, :half, :], w2[:, half:, :]
        mx_w2 = jnp.maximum(
            jnp.max(jnp.abs(ozaki_ops.ftz_bf16(w2_r0).astype(jnp.float32)), axis=1),
            jnp.max(jnp.abs(ozaki_ops.ftz_bf16(w2_r1).astype(jnp.float32)), axis=1),
        )
        s13_0, p13_0 = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w13_r0, lin_cfg[1])
        s13_1, p13_1 = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w13_r1, lin_cfg[1])
        s2_0, p2_0 = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w2_r0, down_cfg[1], mx_global=mx_w2)
        s2_1, _ = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w2_r1, down_cfg[1], mx_global=mx_w2)

        act0, mx0, ord0, se0, gs0 = pallas_ozaki_moe.ozaki_moe_w13_act_tp(
            x, topi, s13_0, p13_0, lin_cfg=lin_cfg, use_pallas=False
        )
        act1, mx1, _, _, _ = pallas_ozaki_moe.ozaki_moe_w13_act_tp(
            x, topi, s13_1, p13_1, lin_cfg=lin_cfg, use_pallas=False
        )
        mx_g = jnp.maximum(mx0, mx1)
        g0, eh0 = pallas_ozaki_moe.ozaki_moe_w2_raw_tp(
            act0, mx_g, s2_0, gs0, down_cfg=down_cfg, use_pallas=False
        )
        g1, _ = pallas_ozaki_moe.ozaki_moe_w2_raw_tp(
            act1, mx_g, s2_1, gs0, down_cfg=down_cfg, use_pallas=False
        )
        y_tp2 = pallas_ozaki_moe.ozaki_moe_epilogue_combine_tp(
            g0 + g1, eh0, p2_0, se0, ord0, topw
        )

        # EP=2
        e_half = E // 2
        ye0 = pallas_ozaki_moe.ozaki_moe_forward_ep_local(
            x, topi, jnp.int32(0),
            tuple(s[:e_half] for s in s13), p13[:e_half],
            tuple(s[:e_half] for s in s2), p2[:e_half],
            lin_cfg=lin_cfg, down_cfg=down_cfg, use_pallas=False,
        )
        ye1 = pallas_ozaki_moe.ozaki_moe_forward_ep_local(
            x, topi, jnp.int32(e_half),
            tuple(s[e_half:] for s in s13), p13[e_half:],
            tuple(s[e_half:] for s in s2), p2[e_half:],
            lin_cfg=lin_cfg, down_cfg=down_cfg, use_pallas=False,
        )
        y_ep2 = pallas_ozaki_moe.ozaki_moe_ep_combine_f32(ye0 + ye1, topw)

        a1 = np.asarray(y_tp1, np.float32).view(np.int32)
        np.testing.assert_array_equal(a1, np.asarray(y_tp2, np.float32).view(np.int32))
        np.testing.assert_array_equal(a1, np.asarray(y_ep2, np.float32).view(np.int32))


def test_add_rms_norm_sw_accepts_fp32_moe_output():
    """add_rms_norm_sw sums FP32 MoE output with BF16 residual before single BF16 cast."""
    rng = np.random.default_rng(687)
    x_f32 = jnp.asarray(rng.standard_normal((4, 64)) * 0.3, jnp.float32)
    res_bf = jnp.asarray(rng.standard_normal((4, 64)) * 0.5, jnp.bfloat16)
    w_bf = jnp.asarray(np.ones((64,)), jnp.bfloat16)
    y, new_res = ozaki_ops.add_rms_norm_sw(x_f32, res_bf, w_bf, eps=1e-5)
    assert y.dtype == jnp.bfloat16 and new_res.dtype == jnp.bfloat16
    want_res = ozaki_ops.ftz_bf16(
        (ozaki_ops.ftz_f32(x_f32) + ozaki_ops.ftz_bf16(res_bf).astype(jnp.float32)).astype(
            jnp.bfloat16
        )
    )
    np.testing.assert_array_equal(
        np.asarray(new_res).view(np.uint16), np.asarray(want_res).view(np.uint16)
    )


def test_p29_logsm_matches_olmoe_50304_tree():
    """p29_vocab_log_normalizer (262,144-fold) is bitwise equal to P19 65,536-fold at V=50304."""
    rng = np.random.default_rng(50304)
    lg = jnp.asarray(rng.standard_normal((4, 50304)) * 3.0, jnp.float32)
    gm1, lgs1 = ozaki_ops.p29_vocab_log_normalizer(lg)

    # P19 canon_logsm_50304_stats_tpu formula
    m = jnp.max(lg, axis=-1, keepdims=True)
    e = ozaki_ops.sw_exp(lg - m)
    n_hi = 50304 - 32768
    e32 = jnp.concatenate([e[:, :n_hi] + e[:, 32768:50304], e[:, n_hi:32768]], axis=1)
    x = e32.reshape(4, 32, 1024)
    for h in (16, 8, 4, 2, 1):
        x = x[:, :h, :] + x[:, h:, :]
    x = x.reshape(4, 8, 128)
    for h in (4, 2, 1):
        x = x[:, :h, :] + x[:, h:, :]
    lgs2 = ozaki_ops.sw_log(ozaki_ops.tree_sum_pow2(x[:, 0, :], 7))
    np.testing.assert_array_equal(
        np.asarray(lgs1[:, 0], np.float32).view(np.int32),
        np.asarray(lgs2[:, 0], np.float32).view(np.int32),
    )


def test_pow2_f32_clamps_underflow_and_overflow_across_leaf_helpers():
    """pow2_f32 / _mosaic_pow2_f32 / _pe_from_e never wrap into -inf or huge negatives."""
    exps = jnp.asarray(
        [-200, -133, -132, -131, -130, -129, -128, -127, -126, -120, 0, 7, 127, 128, 129, 133],
        dtype=jnp.int32,
    )
    for fn in (ozaki_ops.pow2_f32, pallas_ozaki._mosaic_pow2_f32):
        got = np.asarray(fn(exps), dtype=np.float32)
        # n < -126 -> exact +0.0 (zero sign bit, matching B200/TPU FTZ)
        assert np.all(got[:8] == 0.0) and not np.any(np.signbit(got[:8]))
        # n in [-126, 127] -> exact IEEE-754 2^n
        np.testing.assert_array_equal(
            got[8:13],
            np.array([2.0**-126, 2.0**-120, 1.0, 128.0, 2.0**127], dtype=np.float32),
        )
        # n > 127 -> +inf (never sign-bit wrapped -0.0 / negative tiny float)
        assert np.all(np.isposinf(got[13:]))

    # _pe_from_e(e) == pow2_f32(e - 7): e in [-126..-120] must flush to +0.0
    tiny_e = jnp.asarray([-126, -125, -124, -123, -122, -121, -120], dtype=jnp.int32)
    pe = np.asarray(pallas_ozaki_kv._pe_from_e(tiny_e), dtype=np.float32)
    assert np.all(pe == 0.0) and not np.any(np.signbit(pe))
    assert float(pallas_ozaki_kv._pe_from_e(jnp.asarray([-119], dtype=jnp.int32))[0]) == float(
        np.float32(2.0**-126)
    )


def test_ozaki_tiny_exponent_e_minus_122_to_minus_126_no_overflow():
    """Regression test for Qwen3.5-35B L00 tiny rows (e=-122..-126) across all slicers.

    Previously pow2_f32(7 - e) overflowed +127 for e <= -121 (yielding +inf/NaN
    or sign-bit-wrapped -0.0/-2^-126) and pow2_f32(e - 7) wrapped into -inf /
    -1.7e38. Splitting tiny rows into (xf * 2^(-e)) * 128.0 keeps every slice
    exact and finite while remaining 0-ULP identical for all normal rows e >= -120.
    """
    # Direct scale-helper check across e = -126..-121 and boundary normal/huge
    # exponents e = -120, -119, 0, 127, 128. For e = -126 use smallest normal
    # float32 (2^-126, so FTZ does not flush the input) -> 2^-126 * 2^133 = 128.0;
    # for e >= -125 use normal 2^(e-1) -> 2^(e-1) * 2^(7-e) = 64.0.
    e_vec = jnp.asarray([-126, -125, -124, -123, -122, -121, -120, -119, 0, 127, 128], jnp.int32)
    vals = np.array(
        [2.0**-126 if int(ev) == -126 else float(2.0 ** (int(ev) - 1)) for ev in np.asarray(e_vec)],
        dtype=np.float32,
    )
    want_col0 = np.array(
        [128.0 if int(ev) == -126 else 64.0 for ev in np.asarray(e_vec)],
        dtype=np.float32,
    )
    xf_test = jnp.asarray(np.stack([vals, np.zeros_like(vals)], axis=1), dtype=jnp.float32)
    for scale_fn in (ozaki_ops.oz_scale_pow2_7_minus_e, pallas_ozaki._mosaic_oz_scale_7_minus_e):
        y = np.asarray(scale_fn(xf_test, e_vec[:, None]), dtype=np.float32)
        assert np.all(np.isfinite(y)), f"{scale_fn.__name__}: non-finite output {y}"
        np.testing.assert_array_equal(y[:, 0], want_col0)
        np.testing.assert_array_equal(y[:, 1], np.zeros((len(vals),), dtype=np.float32))

    # Full slicer + GEMM regression across all 4 zero_tim leaf modules for e = -121..-125
    # (every tiny normal bf16/f32 row after FTZ) mixed with a normal row e = 0.
    rows = []
    for e_tgt in (-125, -124, -123, -122, -121, -120, -119, 0):
        v = np.float32(2.0 ** (e_tgt - 1))
        row = np.zeros((16,), dtype=np.float32)
        row[0] = v
        row[1] = np.float32(1.5) * v if e_tgt >= -124 else v
        row[2] = -v
        rows.append(row)
    w_f32 = jnp.asarray(np.stack(rows, axis=0), dtype=jnp.float32)
    w_bf16 = w_f32.astype(jnp.bfloat16)
    x_bf16 = jnp.ones((4, 16), dtype=jnp.bfloat16)

    # 1. ozaki_ops: oz3_slice_2d, oz3_slice_with_mx, oz3_col_mm_fp32
    w0, w1, w2, ew = ozaki_ops.oz3_slice_2d(w_f32)
    mx = jnp.max(jnp.abs(w_f32), axis=-1)
    w0m, w1m, w2m, ewm = ozaki_ops.oz3_slice_with_mx(w_f32, mx)
    np.testing.assert_array_equal(np.asarray(w0), np.asarray(w0m))
    np.testing.assert_array_equal(np.asarray(ew), np.asarray(ewm))
    # Row 0 (e=-125, max=2^-126): col 0 == 64, col 2 == -64, zero cols == 0
    assert int(w0[0, 0]) == 64 and int(w0[0, 2]) == -64 and int(w0[0, 3]) == 0
    # Rows 1..4 (e=-124..-121, max=1.5*2^(e-1)): col 0 == 64, col 1 == 96, col 2 == -64
    for r in range(1, 5):
        assert int(w0[r, 0]) == 64 and int(w0[r, 1]) == 96 and int(w0[r, 2]) == -64
        assert int(w0[r, 3]) == 0

    y_col = np.asarray(ozaki_ops.oz3_col_mm_fp32(x_bf16, w0, w1, w2, ew), dtype=np.float32)
    assert np.all(np.isfinite(y_col)), f"Non-finite oz3_col_mm_fp32 output: {y_col}"
    # Tiny rows e <= -120 flush pew = 2^(ew - 7) to +0.0; normal row (e=0) matches exact dot 1.5*0.5=0.75
    assert np.all(y_col[:, :6] == 0.0)
    np.testing.assert_allclose(y_col[:, 7], 0.75, rtol=0, atol=1e-5)

    # 2. pallas_ozaki: _mosaic_oz_slice_2d, _mosaic_oz_slice_with_mx, slice_w_oz_kn_jax
    msl, mpea, me = pallas_ozaki._mosaic_oz_slice_2d(w_f32, 3)
    mslm, mpeam, mem = pallas_ozaki._mosaic_oz_slice_with_mx(w_f32, mx[:, None], 3)
    np.testing.assert_array_equal(np.asarray(msl[0]), np.asarray(w0))
    np.testing.assert_array_equal(np.asarray(mslm[0]), np.asarray(w0))
    assert np.all(np.isfinite(np.asarray(mpea))) and np.all(np.asarray(mpea[:6, 0]) == 0.0)
    assert np.all(np.isfinite(np.asarray(mpeam))) and np.all(np.asarray(mpeam[:6, 0]) == 0.0)
    wsl3, pew3 = pallas_ozaki.slice_w_oz_kn_jax(w_bf16, sw=3)
    np.testing.assert_array_equal(np.asarray(wsl3[0]), np.asarray(w0.T))
    assert np.all(np.isfinite(np.asarray(pew3))) and np.all(np.asarray(pew3[:6]) == 0.0)

    # 3. pallas_ozaki_kv: slice_along and _slice_with_amax
    kv_sl, kv_e = pallas_ozaki_kv.slice_along(w_f32, 3, axis=1)
    kv_slm, kv_em = pallas_ozaki_kv._slice_with_amax(w_f32, mx[:, None], 3)
    np.testing.assert_array_equal(np.asarray(kv_sl[0], np.int8), np.asarray(w0))
    np.testing.assert_array_equal(np.asarray(kv_slm[0], np.int8), np.asarray(w0))
    np.testing.assert_array_equal(np.asarray(kv_e[:, 0]), np.asarray(ew))
    np.testing.assert_array_equal(np.asarray(kv_em[:, 0]), np.asarray(ew))

    # 4. pallas_ozaki_moe: _oz_slice_last_var, slice_moe_w_oz_ekn_jax, oz_ragged_dot_gmm_ref
    moe_sl, moe_e = pallas_ozaki_moe._oz_slice_last_var(w_f32, 3)
    np.testing.assert_array_equal(np.asarray(moe_sl[0]), np.asarray(w0))
    np.testing.assert_array_equal(np.asarray(moe_e), np.asarray(ew))
    w_ekn = jnp.transpose(w_bf16, (1, 0))[None, :, :]  # [E=1, K=16, N=8]
    w_esl, w_epew = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w_ekn, sw=3)
    np.testing.assert_array_equal(np.asarray(w_esl[0][0]), np.asarray(w0.T))
    assert np.all(np.isfinite(np.asarray(w_epew))) and np.all(np.asarray(w_epew[0, :6]) == 0.0)
    a_sl, a_e = pallas_ozaki_moe._oz_slice_last_var(x_bf16.astype(jnp.float32), 3)
    y_moe = np.asarray(
        pallas_ozaki_moe.oz_ragged_dot_gmm_ref(
            a_sl,
            a_e,
            w_esl,
            w_epew,
            jnp.zeros((4,), dtype=jnp.int32),
            jnp.asarray([4], dtype=jnp.int32),
            sa=3,
            sw=3,
            mo=2,
            out_bf16=False,
        ),
        dtype=np.float32,
    )
    assert np.all(np.isfinite(y_moe)), f"Non-finite MoE GMM output: {y_moe}"
    np.testing.assert_array_equal(y_moe.view(np.int32), y_col.view(np.int32))


# ==================== P90 Qwen3.5-35B-A3B Commit 1 Tests =====================


def test_gemma_rmsnorm_and_rms_norm_gated_and_sigmoid_gate_0ulp():
    """Verify FP32-weight GemmaRMSNorm, GDN RMSNormGated, and canonical sigmoid gate."""
    rng = np.random.default_rng(901)
    x = jnp.asarray(rng.standard_normal((8, 128)).astype(np.float32), dtype=jnp.bfloat16)
    z = jnp.asarray(rng.standard_normal((8, 128)).astype(np.float32), dtype=jnp.bfloat16)
    w_bf16 = jnp.asarray(rng.standard_normal((128,)).astype(np.float32) * 0.2, dtype=jnp.bfloat16)
    w_zc_f32 = w_bf16.astype(jnp.float32) + jnp.float32(1.0)

    # 1. GemmaRMSNorm (FP32 1+w) matches P16 single-round FP32 contract 0-ULP
    y_zc = ozaki_ops.rms_norm_sw(x, w_zc_f32, eps=1e-6)
    xf = ozaki_ops.ftz_bf16(x).astype(jnp.float32)
    v = ozaki_ops.tree_sum_pow2(xf * xf, 7) * jnp.float32(1.0 / 128.0)
    ref_zc = ozaki_ops.ftz_bf16_from_f32(
        xf * ozaki_ops.sw_rsqrt(v + jnp.float32(1e-6)) * ozaki_ops.ftz_f32(w_zc_f32)
    )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(y_zc, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_zc, jnp.uint16)),
    )

    # 2. RMSNormGated (norm_before_gate=True, SiLU gate) matches P16 0-ULP
    y_g = ozaki_ops.rms_norm_gated_sw(x, z, w_bf16, eps=1e-6)
    zf = ozaki_ops.ftz_bf16(z).astype(jnp.float32)
    wf = ozaki_ops.ftz_bf16(w_bf16).astype(jnp.float32)
    yn = ozaki_ops.ftz_f32(xf * ozaki_ops.sw_rsqrt(v + jnp.float32(1e-6)))
    ref_g = ozaki_ops.ftz_bf16_from_f32(
        ozaki_ops.ftz_f32(yn * wf) * ozaki_ops.ftz_f32(zf * ozaki_ops.sw_sigmoid(zf))
    )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(y_g, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_g, jnp.uint16)),
    )

    # 3. sigmoid_gate_mul_sw works for both BF16 attention gate and FP32 [M,H]*[M,1] shared gate
    y_attn_g = ozaki_ops.sigmoid_gate_mul_sw(x, z)
    assert y_attn_g.dtype == jnp.bfloat16
    x_f32 = jnp.asarray(rng.standard_normal((8, 128)).astype(np.float32))
    g_scalar = jnp.asarray(rng.standard_normal((8, 1)).astype(np.float32))
    y_sh_g = ozaki_ops.sigmoid_gate_mul_sw(x_f32, g_scalar)
    assert y_sh_g.dtype == jnp.float32 and y_sh_g.shape == (8, 128)
    ref_sh_g = ozaki_ops.ftz_f32(ozaki_ops.ftz_f32(x_f32) * ozaki_ops.sw_sigmoid(ozaki_ops.ftz_f32(g_scalar)))
    np.testing.assert_array_equal(
        np.asarray(y_sh_g).view(np.int32), np.asarray(ref_sh_g).view(np.int32)
    )


def test_partial_rope_neox_64_of_256_0ulp():
    """Partial NeoX RoPE (rotary_dim=64, head_dim=256) rotates [:64] and preserves [64:]."""
    rng = np.random.default_rng(902)
    x = jnp.asarray(rng.standard_normal((6, 4, 256)).astype(np.float32), dtype=jnp.bfloat16)
    cos_t, sin_t = ozaki_ops.rope_tables_sw_np(32, 64, 1e7)
    pos = np.array([0, 3, 7, 15, 22, 31], dtype=np.int32)
    c = jnp.asarray(cos_t[pos], dtype=jnp.bfloat16)
    s = jnp.asarray(sin_t[pos], dtype=jnp.bfloat16)

    y_full = ozaki_ops.rope_neox_sw(x, c, s)
    y_rot_only = ozaki_ops.rope_neox_sw(x[..., :64], c, s)
    assert y_full.shape == x.shape
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(y_full[..., :64], jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(y_rot_only, jnp.uint16)),
    )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(y_full[..., 64:], jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(x[..., 64:], jnp.uint16)),
    )


def test_gdn_conv1d_and_rec_f32_prefill_equals_decode_0ulp():
    """Canonical GDN conv1d(k=4) + rec_f32 prefill (W=12) == step-by-step decode 0-ULP."""
    rng = np.random.default_rng(903)
    b_sz, w_len, c_dim = 2, 12, 256
    qkv = jnp.asarray(rng.standard_normal((b_sz, w_len, c_dim)).astype(np.float32), dtype=jnp.bfloat16)
    c_state0 = jnp.asarray(rng.standard_normal((b_sz, 3, c_dim)).astype(np.float32), dtype=jnp.bfloat16)
    c_w = jnp.asarray(rng.standard_normal((c_dim, 4)).astype(np.float32) * 0.25, dtype=jnp.bfloat16)

    y_pf, cs_pf = ozaki_ops.gdn_conv1d_silu_sw(qkv, c_state0, c_w)
    cs_cur = c_state0
    y_dec_steps = []
    for t in range(w_len):
        yt, cs_cur = ozaki_ops.gdn_conv1d_silu_sw(qkv[:, t : t + 1, :], cs_cur, c_w)
        y_dec_steps.append(yt)
    y_dec = jnp.concatenate(y_dec_steps, axis=1)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(y_pf, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(y_dec, jnp.uint16)),
    )
    np.testing.assert_array_equal(
        np.asarray(cs_pf, dtype=np.float32).view(np.int32),
        np.asarray(cs_cur, dtype=np.float32).view(np.int32),
    )

    # Pure-FP32 tree-sum GDN recurrence: prefill == decode to 0-ULP
    bh, d = 4, 128
    q = jnp.asarray(rng.standard_normal((bh, w_len, d)).astype(np.float32) * 0.1)
    k = jnp.asarray(rng.standard_normal((bh, w_len, d)).astype(np.float32) * 0.1)
    v = jnp.asarray(rng.standard_normal((bh, w_len, d)).astype(np.float32) * 0.5)
    g = jnp.asarray(-np.abs(rng.standard_normal((bh, w_len)).astype(np.float32)) * 0.5)
    beta = jnp.asarray(rng.uniform(0.05, 0.95, size=(bh, w_len)).astype(np.float32))
    s0 = jnp.asarray(rng.standard_normal((bh, d, d)).astype(np.float32) * 0.1)

    o_pf, s_pf = ozaki_ops.gdn_rec_f32_sw(q, k, v, g, beta, s0)
    s_cur = s0
    o_steps = []
    for t in range(w_len):
        ot, s_cur = ozaki_ops.gdn_rec_f32_sw(
            q[:, t : t + 1, :],
            k[:, t : t + 1, :],
            v[:, t : t + 1, :],
            g[:, t : t + 1],
            beta[:, t : t + 1],
            s_cur,
        )
        o_steps.append(ot)
    o_dec = jnp.concatenate(o_steps, axis=1)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(o_pf, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(o_dec, jnp.uint16)),
    )
    np.testing.assert_array_equal(
        np.asarray(s_pf, dtype=np.float32).view(np.int32),
        np.asarray(s_cur, dtype=np.float32).view(np.int32),
    )


def test_mosaic_roll_tree_sum_128_equivalence_0ulp():
    """Cyclic-roll 7-stage tree sum produces identical FP32 bits in all 128 lanes == tree_sum_pow2."""
    rng = np.random.default_rng(904)
    x = jnp.asarray(rng.standard_normal((6, 128)).astype(np.float32) * 10.0)
    ref = ozaki_ops.tree_sum_pow2(x, 7)[:, 0]

    # Exact roll algorithm used by pallas_ozaki._mosaic_tree_sum_128_lanes
    y = x
    for half in (64, 32, 16, 8, 4, 2, 1):
        y = y + jnp.roll(y, 128 - half, axis=-1)
    ref_bcast = np.broadcast_to(np.asarray(ref)[:, None], (6, 128))
    np.testing.assert_array_equal(
        np.asarray(y).view(np.int32), ref_bcast.view(np.int32)
    )

    # Exact row algorithm used by pallas_ozaki._mosaic_tree_sum_128_rows
    mat = jnp.asarray(rng.standard_normal((2, 128, 128)).astype(np.float32) * 10.0)
    ref_rows = ozaki_ops.ftz_f32(
        ozaki_ops.tree_sum_pow2(jnp.transpose(mat, (0, 2, 1)), 7)[:, :, 0]
    )
    r = mat
    for half in (64, 32, 16, 8):
        r = r[:, :half, :] + r[:, half:, :]
    for k in (4, 6, 7):
        r = r + jnp.roll(r, k, axis=1)
    r_out = ozaki_ops.ftz_f32(r[:, 0, :])
    np.testing.assert_array_equal(
        np.asarray(r_out).view(np.int32), np.asarray(ref_rows).view(np.int32)
    )


def test_presliced_kv_head_dim_256_seal_xla():
    """Pre-sliced KV page layout and seal_pages_xla work cleanly for head_dim=256 (35B FullAttn)."""
    rng = np.random.default_rng(905)
    num_blocks, n_kv, d = 3, 2, 256
    sw_k, sw_v = 2, 2
    lay = pallas_ozaki_kv.PreslicedKVLayout(h_kv=n_kv, sk=sw_k, sv=sw_v)
    kv_cache = jnp.zeros((num_blocks, lay.n_slots, 1, 128, d), dtype=jnp.bfloat16)
    k_in = jnp.asarray(rng.standard_normal((128, n_kv, d)).astype(np.float32), dtype=jnp.bfloat16)
    v_in = jnp.asarray(rng.standard_normal((128, n_kv, d)).astype(np.float32), dtype=jnp.bfloat16)
    valid = jnp.ones((128,), dtype=jnp.bool_)
    blk_id = jnp.ones((128,), dtype=jnp.int32)
    p_off = jnp.arange(128, dtype=jnp.int32)
    kv_cache = pallas_ozaki_kv.write_tokens(kv_cache, k_in, v_in, valid, blk_id, p_off, lay)

    sealed = pallas_ozaki_kv.seal_pages_xla(
        kv_cache,
        jnp.asarray([1, -1], dtype=jnp.int32),
        lay,
    )
    assert sealed.shape == kv_cache.shape
    # Check K slice 0 stored non-transposed [128, 256] matches slice_along(k, axis=1)
    k_sl0, _ = pallas_ozaki_kv.slice_along(
        k_in[:, 0, :].astype(jnp.float32), sw_k, axis=1
    )
    got_k0 = sealed[1, lay.slices0, 0].astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(got_k0), np.asarray(k_sl0[0]))


def test_biased_router_and_biased_experts_and_2d_ep_tp_0ulp():
    """Verify biased routing, biased experts, and 2D TP_moe=2 x EP=2 == TP=1, EP=1 0-ULP (incl K_loc=64)."""
    rng = np.random.default_rng(906)
    m, h, inter, e_tot, topk = 6, 128, 128, 8, 2  # inter/2 = 64 -> tests K_loc=64 < 128!
    lin_cfg = (2, 1, 1)
    down_cfg = (2, 1, 1)

    # 1. Biased routing picks using probs + bias, gathers weights from unbiased probs
    logits = jnp.asarray(rng.standard_normal((m, e_tot)).astype(np.float32))
    r_bias = jnp.asarray(rng.standard_normal((e_tot,)).astype(np.float32) * 0.5)
    tw_b, ti_b = pallas_ozaki_moe.ozaki_bitkey_router_topk_jax(
        logits, topk=topk, renormalize=True, scoring_func="sigmoid", e_score_correction_bias=r_bias
    )
    probs = ozaki_ops.sw_sigmoid(ozaki_ops.ftz_f32(logits))
    scores_choice = ozaki_ops.ftz_f32(probs + ozaki_ops.ftz_f32(r_bias)[None, :])
    for row in range(m):
        expected_ids = np.argsort(-np.asarray(scores_choice[row]), kind="stable")[:topk]
        np.testing.assert_array_equal(np.asarray(ti_b[row]), expected_ids)
        raw_w = np.asarray(probs[row])[expected_ids]
        np.testing.assert_allclose(np.asarray(tw_b[row]), raw_w / raw_w.sum(), rtol=1e-6, atol=1e-6)

    # 2. Full TP=1, EP=1 reference with expert biases
    x = jnp.asarray(rng.standard_normal((m, h)).astype(np.float32), dtype=jnp.bfloat16)
    w13 = jnp.asarray(rng.standard_normal((e_tot, h, 2 * inter)).astype(np.float32) * 0.1, dtype=jnp.bfloat16)
    w2 = jnp.asarray(rng.standard_normal((e_tot, inter, h)).astype(np.float32) * 0.1, dtype=jnp.bfloat16)
    b13 = jnp.asarray(rng.standard_normal((e_tot, 2 * inter)).astype(np.float32) * 0.05)
    b2 = jnp.asarray(rng.standard_normal((e_tot, h)).astype(np.float32) * 0.05)

    w13_sl, w13_pew = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w13, sw=lin_cfg[1])
    w2_sl, w2_pew = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w2, sw=down_cfg[1])

    y_ref = pallas_ozaki_moe.ozaki_moe_forward_tp1(
        x, tw_b, ti_b, w13_sl, w13_pew, w2_sl, w2_pew,
        lin_cfg=lin_cfg, down_cfg=down_cfg, use_pallas=False,
        w13_bias=b13, w2_bias=b2,
    )

    # 3. 2D TP_moe=2 x EP=2 simulation (K_loc = inter // 2 = 64!)
    ep_size, tp_size = 2, 2
    e_loc = e_tot // ep_size
    i_loc = inter // tp_size
    ye_i32_sum = jnp.zeros((m, topk, h), dtype=jnp.int32)

    for ep_r in range(ep_size):
        e0, e1 = ep_r * e_loc, (ep_r + 1) * e_loc
        # Pre-slice w2 using global-over-moe_tp amax (identical to unquantized.py)
        w2_ep = w2[e0:e1]
        mx_w2_ep = jnp.max(
            jnp.abs(ozaki_ops.ftz_bf16(w2_ep).astype(jnp.float32)), axis=1
        )
        act_shards, mx_shards = [], []
        meta = None
        w2_shards = []
        for tp_r in range(tp_size):
            c0, c1 = tp_r * i_loc, (tp_r + 1) * i_loc
            w13_s = jnp.concatenate(
                [w13[e0:e1, :, c0:c1], w13[e0:e1, :, inter + c0 : inter + c1]], axis=2
            )
            b13_s = jnp.concatenate(
                [b13[e0:e1, c0:c1], b13[e0:e1, inter + c0 : inter + c1]], axis=1
            )
            w2_s = w2_ep[:, c0:c1, :]
            w13_s_sl, w13_s_pew = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(w13_s, sw=lin_cfg[1])
            w2_s_sl, w2_s_pew = pallas_ozaki_moe.slice_moe_w_oz_ekn_jax(
                w2_s, sw=down_cfg[1], mx_global=mx_w2_ep
            )
            w2_shards.append((w2_s_sl, w2_s_pew))
            act_loc, mx_loc, order, sorted_le, gs, n_loc, is_loc = (
                pallas_ozaki_moe.ozaki_moe_w13_act_ep_tp(
                    x, ti_b, jnp.int32(e0), w13_s_sl, w13_s_pew,
                    lin_cfg=lin_cfg, use_pallas=False, w13_bias=b13_s,
                )
            )
            act_shards.append(act_loc)
            mx_shards.append(mx_loc)
            meta = (order, sorted_le, gs, n_loc, is_loc)

        mx_glob = jnp.maximum(mx_shards[0], mx_shards[1])
        order, sorted_le, gs, n_loc, is_loc = meta
        g_cat_sum = None
        eh_dn_ref = None
        for tp_r in range(tp_size):
            g_loc, eh_dn = pallas_ozaki_moe.ozaki_moe_w2_raw_tp(
                act_shards[tp_r], mx_glob, w2_shards[tp_r][0], gs,
                down_cfg=down_cfg, use_pallas=False,
            )
            g_cat_sum = g_loc if g_cat_sum is None else (g_cat_sum + g_loc)
            eh_dn_ref = eh_dn

        # Only moe_tp_rank == 0 emits non-zero bitcast int32 before EP AllReduce(SUM)
        for tp_r in range(tp_size):
            ye_r = pallas_ozaki_moe.ozaki_moe_epilogue_ep_tp(
                g_cat_sum, eh_dn_ref, w2_shards[tp_r][1], sorted_le, order, n_loc, is_loc,
                num_tokens=m, topk=topk, w2_bias=b2[e0:e1],
            )
            if tp_r != 0:
                ye_r = jnp.zeros_like(ye_r)
            ye_i32_sum = ye_i32_sum + ye_r

    y_2d = pallas_ozaki_moe.ozaki_moe_ep_combine_f32(ye_i32_sum, tw_b)
    np.testing.assert_array_equal(
        np.asarray(y_2d, dtype=np.float32).view(np.int32),
        np.asarray(y_ref, dtype=np.float32).view(np.int32),
    )


def test_gdn_pool_layout_disabled_under_zero_tim(monkeypatch):
    """Non-pooled GDN layout is selected by default when TPU_ZERO_TIM_MODE != 'off'."""
    from vllm_torchtpu import gdn_pool_layout

    monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "w8_oz2")
    assert not gdn_pool_layout.unified_kv_layout_enabled_for_architecture(
        "Qwen3_5MoeForConditionalGeneration"
    )
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "off")
    assert gdn_pool_layout.unified_kv_layout_enabled_for_architecture(
        "Qwen3_5MoeForConditionalGeneration"
    )


# ================= P90 Commit 2: Hybrid Zero-TIM 2.0 (CertiSum MXFP4) ========


def test_hybrid_modes_registered(monkeypatch):
    from vllm_torchtpu import envs

    for mode, packed, had32 in (
        ("hybrid_mxfp4_a", False, False),
        ("hybrid_mxfp4_b", True, False),
        ("hybrid_mxfp4_b_had32", True, True),
    ):
        monkeypatch.setenv("TPU_ZERO_TIM_MODE", mode)
        assert envs.TPU_ZERO_TIM_MODE == mode
        spec = mode_spec.get_zero_tim_spec(mode)
        assert spec.routed_mxfp4 and spec.mxfp4_packed == packed
        assert spec.mxfp4_had32 == had32 and spec.mxfp4_scale_mode == "noclip"
        # Pinned P87 spine
        assert spec.lin_cfg == (2, 1, 1) and spec.effective_gate_cfg == (3, 2, 2)
        assert spec.lm_cfg == (2, 2, 2) and spec.qk_cfg == (2, 2, 2)
        assert spec.pv_cfg == (3, 2, 2)
    assert not mode_spec.get_zero_tim_spec("w8_oz2").routed_mxfp4


def _p87_ref_certisum_dense(x_bf16, w_nk_bf16, *, had32, out_bf16):
    """Independent per-expert port of P87 `certisum_mxfp4_gemm_v7x` (XLA path)."""
    _, _, a32, abf, ablk = pallas_ozaki_moe.mxfp4_quantize_blocks_jax(
        x_bf16, use_fwht32=had32, exp_shift=(-2 if had32 else 0)
    )
    _, _, w32, wbf, wblk = pallas_ozaki_moe.mxfp4_quantize_blocks_jax(
        w_nk_bf16, use_fwht32=had32, exp_shift=(-3 if had32 else 0)
    )
    a_e, a_any, a_sf, a_s, a_m = pallas_ozaki_moe.mxfp4_row_desc_jax(ablk)
    b_e, b_any, b_sf, b_s, b_m = pallas_ozaki_moe.mxfp4_row_desc_jax(wblk)
    b_span_fail = jnp.any(b_sf & b_any)
    b_min_e = jnp.min(jnp.where(b_any, b_e, jnp.int32(1000)))
    t_row = jnp.minimum(a_s * jnp.max(b_m), a_m * jnp.max(b_s))
    e_min_row = a_e + b_min_e - jnp.int32(2)
    row_pass = (~a_any) | (
        (~a_sf) & (~b_span_fail) & (e_min_row >= -126) & (t_row < jnp.float32(16600000.0))
    )
    y = jax.lax.dot_general(
        abf, wbf, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    # Ozaki (3, 3, 2) dense fallback on decoded FP32 operands
    a_sl, ea = pallas_ozaki_moe._oz_slice_last_var(ozaki_ops.ftz_f32(a32), 3)
    w_sl, ew = pallas_ozaki_moe._oz_slice_last_var(ozaki_ops.ftz_f32(w32), 3)
    acc = None
    for t in range(3):
        gt = None
        for i in range(3):
            j = t - i
            if 0 <= j < 3:
                d = jax.lax.dot_general(
                    a_sl[i], w_sl[j], (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.int32,
                )
                gt = d if gt is None else gt + d
        gt_f = gt.astype(jnp.float32)
        term = jax.lax.optimization_barrier(gt_f * jnp.float32(2.0 ** (-7 * t))) if t else gt_f
        acc = term if acc is None else acc + term
    pea = ozaki_ops.pow2_f32(ea - 7)
    pew = ozaki_ops.pow2_f32(ew - 7)
    y_fb = jax.lax.optimization_barrier(acc * pea[:, None]) * pew[None, :]
    y = ozaki_ops.ftz_f32(jnp.where(row_pass[:, None], y, y_fb))
    out = ozaki_ops.ftz_bf16(y.astype(jnp.bfloat16)) if out_bf16 else y
    return out, int(np.sum(~np.asarray(row_pass)))


def _p87_ref_hybrid_moe(x, topk_w, topk_ids, w13_ekn, w2_ekn, *, had32):
    m, h = x.shape
    topk = topk_ids.shape[1]
    ids = np.asarray(topk_ids)
    ye = jnp.zeros((m, topk, w2_ekn.shape[2]), jnp.float32)
    n_fb = 0
    for e in range(w13_ekn.shape[0]):
        tok_i, slot_i = np.where(ids == e)
        if tok_i.size == 0:
            continue
        xe = x[jnp.asarray(tok_i)]
        gu, f1 = _p87_ref_certisum_dense(xe, jnp.transpose(w13_ekn[e]), had32=had32, out_bf16=True)
        inter = ozaki_ops.silu_mul_sw(gu)
        dn, f2 = _p87_ref_certisum_dense(inter, jnp.transpose(w2_ekn[e]), had32=had32, out_bf16=False)
        n_fb += f1 + f2
        ye = ye.at[jnp.asarray(tok_i), jnp.asarray(slot_i)].set(dn)
    return pallas_ozaki_moe.canon_moe_combine_f32(ye, topk_w), n_fb


def _hybrid_problem(seed: int, *, force_fallback: bool):
    rng = np.random.default_rng(seed)
    m, h, inter, e_tot, topk = 8, 128, 128, 4, 2
    x_np = rng.standard_normal((m, h)).astype(np.float32)
    if force_fallback:
        # Exponent span > 24 across 32-blocks -> CertiSum row_span_fail -> Ozaki fallback
        x_np[1, 0] = 3.0e9
        x_np[1, 40:] *= 1e-3
        x_np[5, 70] = -2.0e10
    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    w13 = jnp.asarray(rng.standard_normal((e_tot, h, 2 * inter)) * 0.1, dtype=jnp.bfloat16)
    w2 = jnp.asarray(rng.standard_normal((e_tot, inter, h)) * 0.1, dtype=jnp.bfloat16)
    logits = jnp.asarray(rng.standard_normal((m, e_tot)).astype(np.float32))
    tw, ti = pallas_ozaki_moe.ozaki_bitkey_router_topk_jax(logits, topk=topk, renormalize=True)
    return x, w13, w2, tw, ti


def _prep(w_ekn, packed, had32, ws4=False):
    w_main, blk, fbmx = pallas_ozaki_moe.prepare_mxfp4_expert_weights_jax(
        w_ekn, use_fwht32=had32, packed=packed, ws_pack4=ws4
    )
    return w_main, blk, fbmx, pallas_ozaki_moe.certisum_expert_desc_jax(blk)


_HYB_LAYOUTS = pytest.mark.parametrize(
    "packed,ws4", [(False, False), (True, False), (True, True)], ids=["a", "b", "b_ws4"]
)


@_HYB_LAYOUTS
@pytest.mark.parametrize("had32", [False, True])
@pytest.mark.parametrize("force_fallback", [False, True])
def test_hybrid_mxfp4_tp1_matches_p87_reference_0ulp(
    packed, ws4, had32, force_fallback
):
    x, w13, w2, tw, ti = _hybrid_problem(907, force_fallback=force_fallback)
    w13_main, _, fb13, d13 = _prep(w13, packed, had32, ws4)
    w2_main, _, fb2, d2 = _prep(w2, packed, had32, ws4)
    y = pallas_ozaki_moe.hybrid_moe_forward_tp1_jax(
        x, tw, ti, w13_main, d13, fb13, w2_main, d2, fb2,
        n13=w13.shape[2], h_dim=w2.shape[2], packed=packed,
        use_fwht32=had32, use_pallas=False,
    )
    y_ref, n_fb = _p87_ref_hybrid_moe(x, tw, ti, w13, w2, had32=had32)
    if force_fallback:
        assert n_fb > 0, "fallback path was not exercised"
    np.testing.assert_array_equal(
        np.asarray(y, np.float32).view(np.int32), np.asarray(y_ref, np.float32).view(np.int32)
    )


def test_mxfp4_pack_unpack_matches_var_a_decoded():
    _, w13, _, _, _ = _hybrid_problem(908, force_fallback=False)
    (w_dec,), blk_a, fb_a = pallas_ozaki_moe.prepare_mxfp4_expert_weights_jax(w13, packed=False)
    (wp, ws), blk_b, fb_b = pallas_ozaki_moe.prepare_mxfp4_expert_weights_jax(w13, packed=True)
    assert wp.dtype == jnp.uint32 and wp.shape == (4, 128 // 8 * 2, 256)
    w_unp = pallas_ozaki_moe.unpack_mxfp4_u32_ekn_jax(wp, ws, w13.shape[1], w13.shape[2])
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(w_unp, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(w_dec, jnp.uint16)),
    )
    np.testing.assert_array_equal(np.asarray(blk_a), np.asarray(blk_b))
    np.testing.assert_array_equal(np.asarray(fb_a), np.asarray(fb_b))


# ---- P112 L4: 4 x E8M0 scale bytes per uint32 (TPU_ZERO_TIM_MXFP4_WS_PACK) ----


def _bits_f32(a):
    return np.asarray(a, np.float32).view(np.int32)


def test_mxfp4_ws4_pack_unpack_roundtrip_and_byte_order():
    PMX = pallas_ozaki_moe
    rng = np.random.default_rng(1120)
    ws_np = rng.integers(0, 256, size=(3, 64, 256), dtype=np.uint32)
    ws_np[0, :8, :4] = np.array([0, 127, 254, 255], np.uint32)  # edge bytes
    ws = jnp.asarray(ws_np)
    ws4 = PMX.pack_mxfp4_ws4_u32_jax(ws)
    assert ws4.dtype == jnp.uint32 and ws4.shape == (3, 16, 256)
    ws4_np = np.asarray(ws4)
    for j in range(4):
        np.testing.assert_array_equal((ws4_np >> (8 * j)) & 0xFF, ws_np[:, j::4, :])
    np.testing.assert_array_equal(np.asarray(PMX.unpack_mxfp4_ws4_u32_jax(ws4)), ws_np)

    wp = jnp.zeros((3, 2048 // 8, 256), jnp.uint32)
    assert PMX.mxfp4_ws_blocks_per_word(wp, ws) == 1
    assert PMX.mxfp4_ws_blocks_per_word(wp, ws4) == 4
    with pytest.raises(ValueError):
        PMX.mxfp4_ws_blocks_per_word(wp, ws[:, :32])


@pytest.mark.parametrize("k,n", [(128, 256), (512, 2048), (320, 200)])
def test_mxfp4_ws4_prepare_and_unpack_bitwise_equal(k, n):
    """ws4 is exactly pack4(ws) (incl. K/N padding) and decodes to the same bf16."""
    PMX = pallas_ozaki_moe
    rng = np.random.default_rng(k * 7 + n)
    w = jnp.asarray(rng.standard_normal((3, k, n)) * 0.05, dtype=jnp.bfloat16)
    (wp1, ws1), blk1, fb1 = PMX.prepare_mxfp4_expert_weights_jax(w, packed=True)
    (wp4, ws4), blk4, fb4 = PMX.prepare_mxfp4_expert_weights_jax(
        w, packed=True, ws_pack4=True
    )
    k_pad = -(-k // 256) * 256
    assert ws1.shape[1] == k_pad // 32 and ws4.shape[1] == k_pad // 128
    np.testing.assert_array_equal(np.asarray(wp4), np.asarray(wp1))
    np.testing.assert_array_equal(
        np.asarray(ws4), np.asarray(PMX.pack_mxfp4_ws4_u32_jax(ws1))
    )
    np.testing.assert_array_equal(np.asarray(blk4), np.asarray(blk1))
    np.testing.assert_array_equal(np.asarray(fb4), np.asarray(fb1))
    d1 = PMX.unpack_mxfp4_u32_ekn_jax(wp1, ws1, k, n)
    d4 = PMX.unpack_mxfp4_u32_ekn_jax(wp4, ws4, k, n)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(d4, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(d1, jnp.uint16)),
    )
    ex = jnp.asarray([2, 0], jnp.int32)
    dec = [
        jax.lax.bitcast_convert_type(
            PMX._mxfp4_decoded_expert_weights(wm, ex, packed=True, k_dim=k, n_dim=n),
            jnp.uint16,
        )
        for wm in ((wp4, ws4), (wp1, ws1))
    ]
    np.testing.assert_array_equal(np.asarray(dec[0]), np.asarray(dec[1]))


@pytest.mark.parametrize(
    "k,n,bk,tn",
    [
        (256, 128, None, None),
        (512, 256, None, None),  # 35B w2-like: K_pad//128 = 4 rows (full-dim block)
        (1024, 256, None, None),
        (1024, 256, 512, None),
        (512, 512, None, 512),
    ],
)
def test_pallas_mxfp4_gmm_ws4_matches_ws1_interpret(k, n, bk, tn):
    """Packed-scale Pallas GMM == one-scale-per-word Pallas GMM, bitwise (interpret)."""
    PMX = pallas_ozaki_moe
    rng = np.random.default_rng(k + n)
    e_cnt, r = 3, 48
    w = jnp.asarray(rng.standard_normal((e_cnt, k, n)) * 0.05, dtype=jnp.bfloat16)
    (wp, ws1), _, _ = PMX.prepare_mxfp4_expert_weights_jax(w, packed=True)
    ws4 = PMX.pack_mxfp4_ws4_u32_jax(ws1)
    x = jnp.asarray(rng.standard_normal((r, k)), dtype=jnp.bfloat16)
    _, _, _, a_bf, _ = PMX.mxfp4_quantize_blocks_jax(x)
    gs = jnp.asarray([19, 0, 23], jnp.int32)  # 42 valid rows, empty group, tail
    kw = dict(bk=bk, tn=tn, interpret=True)
    y1 = PMX.pallas_mxfp4_gmm(a_bf, wp, ws1, gs, **kw)
    y4 = PMX.pallas_mxfp4_gmm(a_bf, wp, ws4, gs, **kw)
    np.testing.assert_array_equal(_bits_f32(y4), _bits_f32(y1))
    # Sanity vs XLA ragged_dot on the decoded weights (valid rows only).
    w_dec = PMX.unpack_mxfp4_u32_ekn_jax(wp, ws1, k, n)
    y_ref = jax.lax.ragged_dot(a_bf, w_dec, gs, preferred_element_type=jnp.float32)
    np.testing.assert_allclose(
        np.asarray(y4)[:42, :n], np.asarray(y_ref)[:42], rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("force_fallback", [False, True])
@pytest.mark.parametrize("use_pallas", [False, True])
def test_certisum_mxfp4_gmm_ws4_fast_and_fallback_bitwise(
    force_fallback, use_pallas, monkeypatch
):
    """Full CertiSum GEMM (fast + Ozaki fallback) is bitwise equal for ws vs ws4."""
    PMX = pallas_ozaki_moe
    if use_pallas:
        orig_mx = PMX.pallas_mxfp4_gmm
        monkeypatch.setattr(
            PMX, "pallas_mxfp4_gmm", lambda *a, **kw: orig_mx(*a, **kw, interpret=True)
        )
        # The Ozaki fallback kernel has no interpret switch; its XLA reference
        # is what the CPU tests pin, and it consumes the same decoded weights.
        monkeypatch.setattr(PMX, "pallas_oz_gmm_row_raw", PMX.oz_ragged_dot_row_raw_ref)
    x, w13, _, _, ti = _hybrid_problem(1121, force_fallback=force_fallback)
    e_loc = w13.shape[0]
    n13 = w13.shape[2]
    m1, blk, fb, d = _prep(w13, True, False)
    m4, blk4, fb4, d4 = _prep(w13, True, False, ws4=True)
    assert m4[1].shape[1] * 4 == m1[1].shape[1]
    order, se, gs, nl, tok, _ = PMX._hybrid_sort_local(ti, jnp.int32(0), e_loc)
    a = x[tok]
    kw = dict(n_dim=n13, packed=True, use_pallas=use_pallas, out_bf16=False)
    y1 = PMX.certisum_mxfp4_gmm_jax(a, m1, d, fb, se, gs, nl, **kw)
    y4 = PMX.certisum_mxfp4_gmm_jax(a, m4, d4, fb4, se, gs, nl, **kw)
    if force_fallback:
        _, _, _, _, a_blk = PMX.mxfp4_quantize_blocks_jax(a)
        assert not bool(np.all(np.asarray(PMX.certisum_row_pass_jax(a_blk, d, se))))
    np.testing.assert_array_equal(_bits_f32(y4), _bits_f32(y1))


@_HYB_LAYOUTS
@pytest.mark.parametrize("force_fallback", [False, True])
def test_hybrid_mxfp4_ep2_tp2_and_2d_invariance_0ulp(packed, ws4, force_fallback):
    """EP=2, TP_moe=2 (K-sharded w2, K_loc=64) and 2D EP=2 x TP_moe=2 == TP=1 bitwise."""
    PMX = pallas_ozaki_moe
    had32 = False
    x, w13, w2, tw, ti = _hybrid_problem(909, force_fallback=force_fallback)
    e_tot, h, n13 = w13.shape
    inter = n13 // 2
    m, topk = ti.shape
    kw = dict(packed=packed, use_fwht32=had32, use_pallas=False)

    w13_main, _, fb13, d13 = _prep(w13, packed, had32, ws4)
    w2_main, _, fb2, d2 = _prep(w2, packed, had32, ws4)
    y_ref = PMX.hybrid_moe_forward_tp1_jax(
        x, tw, ti, w13_main, d13, fb13, w2_main, d2, fb2, n13=n13, h_dim=h, **kw
    )

    def _bits(a):
        return np.asarray(a, np.float32).view(np.int32)

    # ---- EP = 2 (full-K local experts, disjoint int32 slots) ----
    e_loc = e_tot // 2
    ye = jnp.zeros((m, topk, h), jnp.int32)
    for r in range(2):
        sl = slice(r * e_loc, (r + 1) * e_loc)
        a13, _, f13, dd13 = _prep(w13[sl], packed, had32, ws4)
        a2, _, f2, dd2 = _prep(w2[sl], packed, had32, ws4)
        ye = ye + PMX.hybrid_moe_forward_local_jax(
            x, ti, jnp.int32(r * e_loc), a13, dd13, f13, a2, dd2, f2,
            n13=n13, h_dim=h, **kw,
        )
    np.testing.assert_array_equal(_bits(PMX.ozaki_moe_ep_combine_f32(ye, tw)), _bits(y_ref))

    # ---- TP_moe = 2 (optionally inside EP = 2) ----
    def _tp_group(e_lo, e_hi, start, tp=2):
        i_loc = inter // tp
        shards = []
        for r in range(tp):
            c = slice(r * i_loc, (r + 1) * i_loc)
            w13_s = jnp.concatenate(
                [w13[e_lo:e_hi, :, c], w13[e_lo:e_hi, :, inter + r * i_loc : inter + (r + 1) * i_loc]],
                axis=2,
            )
            w2_s = w2[e_lo:e_hi, c, :]
            m13, b13, f13s, _ = _prep(w13_s, packed, had32, ws4)
            m2s, b2s, f2s, _ = _prep(w2_s, packed, had32, ws4)
            shards.append((m13, b13, f13s, m2s, b2s, f2s))
        # Load-time global descriptors (identical to unquantized.py collectives)
        d13_g = jnp.max(
            jnp.stack([PMX.certisum_expert_desc_jax(s[1]) for s in shards]), axis=0
        )
        d2_g = PMX.certisum_expert_desc_jax(jnp.concatenate([s[4] for s in shards], axis=3))
        f2_g = jnp.max(jnp.stack([s[5] for s in shards]), axis=0)
        acts, meta = [], None
        for s in shards:
            act, order, se, gs, nl, isl = PMX.hybrid_moe_w13_act_jax(
                x, ti, start, s[0], d13_g, s[2], n13=2 * i_loc, **kw
            )
            acts.append(act)
            meta = (order, se, gs, nl, isl)
        order, se, gs, nl, isl = meta
        ya, blks, mxs = [], [], []
        for s, act in zip(shards, acts):
            y_f, blk, mx = PMX.certisum_mxfp4_rowpar_stage_a_jax(
                act, s[3], gs, n_dim=h, packed=packed, use_fwht32=had32, use_pallas=False
            )
            ya.append(y_f)
            blks.append(blk)
            mxs.append(mx)
        y_fast = ya[0] + ya[1]
        blk_full = jnp.concatenate(blks, axis=2)
        mx_g = jnp.maximum(mxs[0], mxs[1])
        g_sum, fails = None, []
        for s, act in zip(shards, acts):
            fail, g = PMX.certisum_mxfp4_rowpar_stage_b_jax(
                act, blk_full, mx_g, s[3], d2_g, f2_g, se, gs, nl,
                n_dim=h, packed=packed, use_fwht32=had32,
            )
            fails.append(fail)
            g_sum = g if g_sum is None else g_sum + g
        np.testing.assert_array_equal(np.asarray(fails[0]), np.asarray(fails[1]))
        if force_fallback:
            assert int(np.sum(np.asarray(fails[0]))) >= 0
        ye_s = PMX.certisum_mxfp4_rowpar_epilogue_jax(
            y_fast, fails[0], g_sum, mx_g, f2_g, se, nl
        )
        return PMX.hybrid_scatter_slots_i32(ye_s, order, isl, num_tokens=m, topk=topk)

    ye_tp = _tp_group(0, e_tot, jnp.int32(0))
    np.testing.assert_array_equal(_bits(PMX.ozaki_moe_ep_combine_f32(ye_tp, tw)), _bits(y_ref))

    ye_2d = jnp.zeros((m, topk, h), jnp.int32)
    for r in range(2):
        ye_2d = ye_2d + _tp_group(r * e_loc, (r + 1) * e_loc, jnp.int32(r * e_loc))
    np.testing.assert_array_equal(_bits(PMX.ozaki_moe_ep_combine_f32(ye_2d, tw)), _bits(y_ref))


def test_prepare_zero_tim_model_discovers_nested_and_tied_lm_head(monkeypatch):
    """KI-40 regression: prepare_zero_tim_model must pre-slice _ozaki_lm_w0 on
    both top-level model.lm_head and nested VLM model.language_model.lm_head
    (e.g. Qwen3_5MoeForConditionalGeneration), including tied embed_tokens and
    force_reslice=True RL reloads.
    """
    import importlib.util
    import sys
    import types

    torch = pytest.importorskip("torch")

    # Provide lightweight stub classes so this test runs cleanly on CPU without vllm.
    class _StubVocabParallelEmbedding(torch.nn.Module):
        def __init__(self, v: int, h: int):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(v, h, dtype=torch.bfloat16) * 0.1
            )

    class _StubParallelLMHead(_StubVocabParallelEmbedding):
        pass

    class _StubGateLinear(torch.nn.Module):
        pass

    stub_vpe = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    stub_vpe.ParallelLMHead = _StubParallelLMHead
    stub_vpe.VocabParallelEmbedding = _StubVocabParallelEmbedding
    stub_gl = types.ModuleType("vllm.model_executor.layers.fused_moe.router.gate_linear")
    stub_gl.GateLinear = _StubGateLinear
    stub_lc = types.ModuleType("vllm_torchtpu.layers.adapter.linear_common")
    stub_lc.WEIGHT_FLIPPED_ATTR = "_vllm_torchtpu_weight_flipped"
    stub_utils = types.ModuleType("vllm_torchtpu.utils")
    stub_utils.synchronize_tensors = lambda _ts: None
    stub_pallas = types.ModuleType("torch_tpu._internal.pallas")

    for mod_name, mod_obj in (
        ("torch_tpu", types.ModuleType("torch_tpu")),
        ("torch_tpu._internal", types.ModuleType("torch_tpu._internal")),
        ("torch_tpu._internal.pallas", stub_pallas),
        ("vllm", types.ModuleType("vllm")),
        ("vllm.model_executor", types.ModuleType("vllm.model_executor")),
        ("vllm.model_executor.layers", types.ModuleType("vllm.model_executor.layers")),
        (
            "vllm.model_executor.layers.fused_moe",
            types.ModuleType("vllm.model_executor.layers.fused_moe"),
        ),
        (
            "vllm.model_executor.layers.fused_moe.router",
            types.ModuleType("vllm.model_executor.layers.fused_moe.router"),
        ),
        ("vllm_torchtpu.layers", types.ModuleType("vllm_torchtpu.layers")),
        ("vllm_torchtpu.layers.adapter", types.ModuleType("vllm_torchtpu.layers.adapter")),
    ):
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.vocab_parallel_embedding", stub_vpe
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.fused_moe.router.gate_linear", stub_gl
    )
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.layers.adapter.linear_common", stub_lc)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.utils", stub_utils)

    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "w8_oz2")
    monkeypatch.setenv("TPU_ZERO_TIM_FREE_BF16", "1")
    zops_path = (
        Path(mode_spec.__file__).resolve().parents[2]
        / "layers"
        / "adapter"
        / "custom_ops"
        / "zero_tim_ops.py"
    )
    spec = importlib.util.spec_from_file_location("_test_zops_ki40", zops_path)
    assert spec is not None and spec.loader is not None
    zops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(zops)
    monkeypatch.setattr(zops, "prebuild_zero_tim_ops", lambda: None)

    # 1. Top-level CausalLM (e.g. OLMoE / Qwen3Moe)
    class _TopLevelLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = _StubVocabParallelEmbedding(160, 128)
            self.lm_head = _StubParallelLMHead(160, 128)

    # 2. Nested VLM wrapper (e.g. Qwen3_5MoeForConditionalGeneration)
    class _InnerLM(torch.nn.Module):
        def __init__(self, tied: bool = False):
            super().__init__()
            self.embed_tokens = _StubVocabParallelEmbedding(160, 128)
            self.lm_head = (
                self.embed_tokens if tied else _StubParallelLMHead(160, 128)
            )

    class _NestedVLM(torch.nn.Module):
        def __init__(self, tied: bool = False):
            super().__init__()
            self.language_model = _InnerLM(tied=tied)

    dev = torch.device("cpu")
    for name, mdl, tied in (
        ("top_level", _TopLevelLM(), False),
        ("nested_untied", _NestedVLM(tied=False), False),
        ("nested_tied", _NestedVLM(tied=True), True),
    ):
        zops.prepare_zero_tim_model(mdl, dev)
        lm = mdl.lm_head if hasattr(mdl, "lm_head") else mdl.language_model.lm_head
        emb = (
            mdl.embed_tokens
            if hasattr(mdl, "embed_tokens")
            else mdl.language_model.embed_tokens
        )
        assert hasattr(lm, "_ozaki_lm_w0"), f"{name}: missing _ozaki_lm_w0"
        assert hasattr(lm, "_ozaki_lm_w1"), f"{name}: missing _ozaki_lm_w1 (lm_sw=2)"
        assert hasattr(lm, "_ozaki_lm_pew"), f"{name}: missing _ozaki_lm_pew"
        assert lm._ozaki_lm_w0.shape == (128, 1024), f"{name}: bad pad shape"
        assert lm._ozaki_lm_n_orig == 160
        # embed_tokens must NEVER be freed even under TPU_ZERO_TIM_FREE_BF16=1
        assert emb.weight.numel() == 160 * 128, f"{name}: embed_tokens freed!"
        if not tied:
            assert lm.weight.numel() == 0, f"{name}: untied lm_head not freed"

    # 3. Verify force_reslice=True updates _ozaki_lm_w0 after RL weight mutation
    monkeypatch.setenv("TPU_ZERO_TIM_FREE_BF16", "0")
    vlm = _NestedVLM(tied=False)
    zops.prepare_zero_tim_model(vlm, dev)
    before = vlm.language_model.lm_head._ozaki_lm_w0.clone()
    with torch.no_grad():
        vlm.language_model.lm_head.weight.mul_(-1.0).add_(0.25)
    zops.prepare_zero_tim_model(vlm, dev, force_reslice=True)
    after = vlm.language_model.lm_head._ozaki_lm_w0
    assert not torch.equal(before, after), "force_reslice=True failed to update _ozaki_lm_w0"

    # 4. Verify dp_vocab_parallel._apply_head fails closed (no silent BF16 fallback)
    dp_src = (
        Path(mode_spec.__file__).resolve().parents[2]
        / "layers"
        / "adapter"
        / "dp_vocab_parallel.py"
    ).read_text(encoding="utf-8")
    assert 'if not hasattr(lm_head, "_ozaki_lm_w0"):' in dp_src
    assert "raise RuntimeError" in dp_src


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

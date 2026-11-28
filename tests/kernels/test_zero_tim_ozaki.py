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

from vllm_torchtpu.kernels.zero_tim import mode_spec, ozaki_ops, pallas_ozaki


def test_ozaki_ops_is_pure_jax_leaf():
    """kernels/zero_tim/{ozaki_ops,pallas_ozaki,mode_spec}.py must have zero vllm/torch_tpu imports."""
    forbidden = ("vllm", "torch", "torch_tpu")
    for mod in (ozaki_ops, pallas_ozaki, mode_spec):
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

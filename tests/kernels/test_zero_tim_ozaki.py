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

from vllm_torchtpu.kernels.zero_tim import ozaki_ops


def test_ozaki_ops_is_pure_jax_leaf():
    """kernels/zero_tim/ozaki_ops.py must have zero vllm/torch_tpu imports."""
    src_path = Path(ozaki_ops.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = ("vllm", "torch", "torch_tpu")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in forbidden, f"Forbidden import: {node.module}"


def test_envs_default_off_and_validation(monkeypatch):
    """TPU_ZERO_TIM_MODE defaults to 'off' and rejects unknown values."""
    from vllm_torchtpu import env_validation, envs

    monkeypatch.delenv("TPU_ZERO_TIM_MODE", raising=False)
    assert envs.TPU_ZERO_TIM_MODE == "off"

    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "d3x2t")
    assert envs.TPU_ZERO_TIM_MODE == "d3x2t"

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

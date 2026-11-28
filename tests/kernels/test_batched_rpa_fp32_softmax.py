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
"""CPU unit tests for VLLM_RPA_FP32_SOFTMAX in batched_rpa."""

from unittest.mock import MagicMock, patch

import jax.numpy as jnp

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper


def _mock_tpu_info(vmem_mb: int = 32):
    m = MagicMock()
    m.generation = 6
    m.chip_version = "v6e"
    m.num_lanes = 128
    m.num_sublanes = 8
    m.mxu_column_size = 128
    m.vmem_capacity_bytes = vmem_mb * 1024 * 1024
    m.fp8_ops_per_second = 2
    m.bf16_ops_per_second = 1
    return m


def test_serving_configs_dtype_acc_tracks_fp32_softmax():
    bf16_cfg = configs.ServingConfigs(
        num_seqs=4,
        total_q_tokens=4,
        num_page_indices=16,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.bfloat16,
        dtype_out=jnp.bfloat16,
        page_size=16,
        fp32_softmax=False,
    )
    fp32_cfg = configs.ServingConfigs(
        num_seqs=4,
        total_q_tokens=4,
        num_page_indices=16,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.bfloat16,
        dtype_out=jnp.bfloat16,
        page_size=16,
        fp32_softmax=True,
    )
    assert bf16_cfg.dtype_acc == jnp.bfloat16
    assert fp32_cfg.dtype_acc == jnp.float32


def test_calculate_block_sizes_clamps_under_fp32_softmax():
    model_cfgs = configs.ModelConfigs(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=128,
        mask_value=-0.7 * float(jnp.finfo(jnp.float32).max),
    )
    bf16_serve = configs.ServingConfigs(
        num_seqs=8,
        total_q_tokens=1024,
        num_page_indices=64,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.bfloat16,
        dtype_out=jnp.bfloat16,
        page_size=16,
        fp32_softmax=False,
    )
    fp32_serve = configs.ServingConfigs(
        num_seqs=8,
        total_q_tokens=1024,
        num_page_indices=64,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.bfloat16,
        dtype_out=jnp.bfloat16,
        page_size=16,
        fp32_softmax=True,
    )
    with patch(
        "vllm_torchtpu.kernels.experimental.batched_rpa.wrapper.pltpu.get_tpu_info",
        return_value=_mock_tpu_info(32),
    ):
        bf16_blk, _ = wrapper.calculate_block_sizes(
            model_cfgs, bf16_serve, 32 * 1024 * 1024
        )
        fp32_blk, _ = wrapper.calculate_block_sizes(
            model_cfgs, fp32_serve, 32 * 1024 * 1024
        )
    assert fp32_blk.bq_sz <= bf16_blk.bq_sz
    assert fp32_blk.bkv_sz <= bf16_blk.bkv_sz


def test_env_flag_registered_default_false(monkeypatch):
    monkeypatch.delenv("VLLM_RPA_FP32_SOFTMAX", raising=False)
    assert envs.VLLM_RPA_FP32_SOFTMAX is False
    monkeypatch.setenv("VLLM_RPA_FP32_SOFTMAX", "1")
    assert envs.VLLM_RPA_FP32_SOFTMAX is True

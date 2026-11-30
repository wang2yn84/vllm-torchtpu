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
"""Unit tests for per-layer `--kv-cache-dtype-skip-layers` on TPU."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)

from vllm_torchtpu.kv_cache_materializer import materialize_kv_cache_tensors
from vllm_torchtpu.kv_cache_spec_normalizer import normalize_kv_cache_specs_for_tpu
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend


def test_normalize_respects_per_layer_kv_cache_dtype():
    """Skipped layer 0 keeps bf16 dtype & page size while layer 1+ stays fp8."""
    block_size = 128
    num_kv_heads = 2
    head_size = 128
    specs = {
        "model.layers.0.self_attn.attn": FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
        ),
        "model.layers.1.self_attn.attn": FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.float8_e4m3fn,
        ),
    }
    norm = normalize_kv_cache_specs_for_tpu(
        specs,
        torch.float8_e4m3fn,
        attention_backend=PallasAttentionBackend,
        per_layer_kv_cache_dtype={
            "model.layers.0.self_attn.attn": torch.bfloat16,
            "model.layers.1.self_attn.attn": torch.float8_e4m3fn,
        },
    )
    l0 = norm["model.layers.0.self_attn.attn"]
    l1 = norm["model.layers.1.self_attn.attn"]
    assert l0.dtype == torch.bfloat16
    assert l1.dtype == torch.float8_e4m3fn
    assert l0.page_size_bytes == PallasAttentionBackend.get_kv_cache_page_size_bytes(
        block_size, num_kv_heads, head_size, torch.bfloat16
    )
    assert l1.page_size_bytes == PallasAttentionBackend.get_kv_cache_page_size_bytes(
        block_size, num_kv_heads, head_size, torch.float8_e4m3fn
    )
    assert l0.page_size_bytes == 2 * l1.page_size_bytes


def test_materialize_mixed_bf16_and_fp8_attention_layers():
    """Direct per-layer materializer allocates bf16 for layer 0 and fp8 for layer 1."""
    block_size = 128
    num_kv_heads = 2
    head_size = 128
    num_blocks = 4
    bf16_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        block_size, num_kv_heads, head_size, torch.bfloat16
    )
    fp8_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        block_size, num_kv_heads, head_size, torch.float8_e4m3fn
    )
    spec_l0 = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.bfloat16,
        page_size_padded=bf16_page,
    )
    spec_l1 = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.float8_e4m3fn,
        page_size_padded=bf16_page,
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks * bf16_page,
                layers=["model.layers.0.self_attn.attn"],
                layer_stride=num_blocks * bf16_page,
                block_stride=bf16_page,
                offset=0,
            ),
            KVCacheTensor(
                size=num_blocks * bf16_page,
                layers=["model.layers.1.self_attn.attn"],
                layer_stride=num_blocks * bf16_page,
                block_stride=bf16_page,
                offset=num_blocks * bf16_page,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["model.layers.0.self_attn.attn"],
                kv_cache_spec=spec_l0,
            ),
            KVCacheGroupSpec(
                layer_names=["model.layers.1.self_attn.attn"],
                kv_cache_spec=spec_l1,
            ),
        ],
    )
    # Build minimal AttentionGroup-like descriptors matching materialize_kv_cache_tensors.
    attn_groups = [
        [
            SimpleNamespace(
                kv_cache_group_id=0,
                kv_cache_spec=spec_l0,
                layer_names=["model.layers.0.self_attn.attn"],
                backend=PallasAttentionBackend,
            ),
            SimpleNamespace(
                kv_cache_group_id=1,
                kv_cache_spec=spec_l1,
                layer_names=["model.layers.1.self_attn.attn"],
                backend=PallasAttentionBackend,
            ),
        ]
    ]
    mat = materialize_kv_cache_tensors(
        kv_cache_config=config,
        attn_groups=attn_groups,
        kernel_block_sizes=[block_size, block_size],
        device=torch.device("cpu"),
        cache_dtype=torch.float8_e4m3fn,
    )
    c0 = mat.kv_caches["model.layers.0.self_attn.attn"]
    c1 = mat.kv_caches["model.layers.1.self_attn.attn"]
    assert c0.dtype == torch.bfloat16
    assert c1.dtype == torch.float8_e4m3fn
    assert tuple(c0.shape) == (num_blocks, block_size, 2, 2, head_size)
    assert tuple(c1.shape) == (num_blocks, block_size, 1, 4, head_size)
    assert c0.nbytes == num_blocks * bf16_page
    assert c1.nbytes == num_blocks * fp8_page

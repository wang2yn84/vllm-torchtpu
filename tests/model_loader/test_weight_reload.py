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
"""CPU unit tests for fast full and partial/delta TPU in-place weight reload."""

from __future__ import annotations

from contextlib import contextmanager
import json
import pathlib
import struct
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from vllm_torchtpu.weight_reload import (
    EXPERT_ORDER_ATTR,
    KEEP_VLLM_LAYOUT_ATTR,
    TPU_KERNEL_FORMAT_KEY,
    TPU_KERNEL_FORMAT_V1,
    WEIGHT_FLIPPED_ATTR,
    MappedSafetensorsReader,
    get_or_build_reload_plan,
    reload_weights_tpu,
)


def _write_safetensors(
    path: pathlib.Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a minimal valid safetensors file without needing the safetensors pkg."""
    dtype_codes = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
        torch.uint8: "U8",
        torch.int16: "I16",
        torch.int32: "I32",
        torch.int64: "I64",
    }
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for name, t in tensors.items():
        tc = t.detach().cpu().contiguous()
        raw = b"" if tc.numel() == 0 else tc.view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": dtype_codes[tc.dtype],
            "shape": list(tc.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


# --- Lightweight mock vLLM layer classes matching real attribute contracts ---


class VllmUnquantizedLinearMethod:
    pass


class VllmUnquantizedFusedMoEMethod:
    def __init__(self, activation_str: str = "silu") -> None:
        self._tpu_activation_str = activation_str


class QKVParallelLinear(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int,
        tp_rank: int,
        tp_size: int,
        *,
        flipped: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.quant_method = VllmUnquantizedLinearMethod()
        self.head_size = head_size
        self.v_head_size = head_size
        self.total_num_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.num_heads = total_num_heads // tp_size
        if total_num_kv_heads >= tp_size:
            self.num_kv_heads = total_num_kv_heads // tp_size
            self.num_kv_head_replicas = 1
        else:
            self.num_kv_heads = 1
            self.num_kv_head_replicas = tp_size // total_num_kv_heads
        n_loc = (self.num_heads + 2 * self.num_kv_heads) * head_size
        shape = (hidden_size, n_loc) if flipped else (n_loc, hidden_size)
        self.weight = nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
        self.bias = None
        if flipped:
            setattr(self, WEIGHT_FLIPPED_ATTR, True)


class MergedColumnParallelLinear(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        output_sizes: list[int],
        tp_rank: int,
        tp_size: int,
        *,
        flipped: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.quant_method = VllmUnquantizedLinearMethod()
        self.output_sizes = list(output_sizes)
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        n_loc = sum(s // tp_size for s in output_sizes)
        shape = (hidden_size, n_loc) if flipped else (n_loc, hidden_size)
        self.weight = nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
        self.bias = None
        if flipped:
            setattr(self, WEIGHT_FLIPPED_ATTR, True)


class RowParallelLinear(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        tp_rank: int,
        tp_size: int,
        *,
        flipped: bool = True,
        keep_vllm_layout: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.quant_method = VllmUnquantizedLinearMethod()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        k_loc = input_size // tp_size
        eff_flip = flipped and not keep_vllm_layout
        shape = (k_loc, output_size) if eff_flip else (output_size, k_loc)
        self.weight = nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
        self.bias = None
        if keep_vllm_layout:
            setattr(self, KEEP_VLLM_LAYOUT_ATTR, True)
        if flipped and not keep_vllm_layout:
            setattr(self, WEIGHT_FLIPPED_ATTR, True)


class ReplicatedLinear(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        flipped: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.quant_method = VllmUnquantizedLinearMethod()
        self.tp_rank = 0
        self.tp_size = 1
        shape = (input_size, output_size) if flipped else (output_size, input_size)
        self.weight = nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
        self.bias = None
        if flipped:
            setattr(self, WEIGHT_FLIPPED_ATTR, True)


class UnquantizedEmbeddingMethod:
    pass


class VocabParallelEmbedding(nn.Module):
    def __init__(
        self,
        org_vocab_size: int,
        hidden_size: int,
        tp_rank: int,
        tp_size: int,
        *,
        pad_rows: int = 0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.quant_method = UnquantizedEmbeddingMethod()
        self.org_vocab_size = org_vocab_size
        per_part = org_vocab_size // tp_size
        start = tp_rank * per_part
        end = start + per_part
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start,
            org_vocab_end_index=end,
            num_org_elements=per_part,
            num_org_elements_padded=per_part + pad_rows,
            added_vocab_start_index=org_vocab_size,
            added_vocab_end_index=org_vocab_size,
            num_added_elements=0,
        )
        self.weight = nn.Parameter(
            torch.full((per_part + pad_rows, hidden_size), 99.0, dtype=dtype),
            requires_grad=False,
        )


class RoutedExperts(nn.Module):
    def __init__(
        self,
        global_num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        ep_rank: int = 0,
        ep_size: int = 1,
        use_ep: bool = False,
        activation_str: str = "silu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.quant_method = VllmUnquantizedFusedMoEMethod(activation_str=activation_str)
        self.moe_config = SimpleNamespace(
            tp_rank=tp_rank,
            tp_size=tp_size,
            ep_rank=ep_rank,
            ep_size=ep_size,
            use_ep=use_ep,
        )
        self.global_num_experts = global_num_experts
        self.local_num_experts = (
            global_num_experts // ep_size if use_ep else global_num_experts
        )
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size // tp_size
        half = self.intermediate_size_per_partition
        aligned_half = (half + 127) // 128 * 128
        self.w13_weight = nn.Parameter(
            torch.zeros(
                (self.local_num_experts, hidden_size, 2 * aligned_half), dtype=dtype
            ),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.zeros((self.local_num_experts, aligned_half, hidden_size), dtype=dtype),
            requires_grad=False,
        )
        self.w13_bias = None
        self.w2_bias = None
        self._ep_start = ep_rank * self.local_num_experts if use_ep else 0
        if use_ep:
            self.register_buffer(
                "_experts_start",
                torch.tensor(self._ep_start, dtype=torch.int32),
                persistent=False,
            )

    def _map_global_expert_id_to_local_expert_id(self, global_eid: int) -> int:
        if not self.moe_config.use_ep:
            return global_eid
        loc = global_eid - self._ep_start
        return loc if 0 <= loc < self.local_num_experts else -1


def _reference_moe_kernel_weights(
    w1_all: list[torch.Tensor],
    w3_all: list[torch.Tensor],
    w2_all: list[torch.Tensor],
    *,
    tp_rank: int,
    tp_size: int,
    ep_start: int,
    local_num_experts: int,
    interleave: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference matching VllmUnquantizedFusedMoEMethod.process_weights_after_loading."""
    i_full = w1_all[0].shape[0]
    i_tp = i_full // tp_size
    w13_list, w2_list = [], []
    for loc in range(local_num_experts):
        e = ep_start + loc
        w1 = w1_all[e][tp_rank * i_tp : (tp_rank + 1) * i_tp]
        w3 = w3_all[e][tp_rank * i_tp : (tp_rank + 1) * i_tp]
        w2 = w2_all[e][:, tp_rank * i_tp : (tp_rank + 1) * i_tp]
        w13_list.append(torch.cat([w1, w3], dim=0))
        w2_list.append(w2)
    w13 = torch.stack(w13_list, dim=0)
    w2 = torch.stack(w2_list, dim=0)
    if interleave:
        w13 = torch.cat([w13[:, ::2, :], w13[:, 1::2, :]], dim=1)
    w13 = w13.transpose(1, 2).contiguous()
    w2 = w2.transpose(1, 2).contiguous()
    half = w13.shape[-1] // 2
    aligned_half = (half + 127) // 128 * 128
    if aligned_half != half:
        pad = w13.new_zeros((*w13.shape[:-1], aligned_half - half))
        w13 = torch.cat([w13[..., :half], pad, w13[..., half:], pad], dim=-1).contiguous()
        pad2 = w2.new_zeros((w2.shape[0], aligned_half - half, w2.shape[2]))
        w2 = torch.cat([w2, pad2], dim=1).contiguous()
    return w13, w2


class _TinyMoEModel(nn.Module):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        intermediate_size: int = 192,
        num_experts: int = 8,
        tp_rank: int = 1,
        tp_size: int = 2,
        ep_rank: int = 0,
        ep_size: int = 1,
        use_ep: bool = False,
        activation_str: str = "silu",
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = VocabParallelEmbedding(
            org_vocab_size=64,
            hidden_size=hidden_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            pad_rows=4,
        )
        layer0 = nn.Module()
        layer0.input_layernorm = nn.Module()
        layer0.input_layernorm.weight = nn.Parameter(
            torch.ones(hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        layer0.self_attn = nn.Module()
        # GQA with total_kv_heads=1 < tp_size=2 -> tests num_kv_head_replicas=2!
        layer0.self_attn.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=8,
            total_num_heads=4,
            total_num_kv_heads=1,
            tp_rank=tp_rank,
            tp_size=tp_size,
            flipped=True,
        )
        # Square o_proj [H, H] in (k, n) flipped layout
        layer0.self_attn.o_proj = RowParallelLinear(
            input_size=hidden_size,
            output_size=hidden_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            flipped=True,
        )
        # Raw-layout linear with KEEP_VLLM_LAYOUT_ATTR=True
        layer0.self_attn.raw_proj = RowParallelLinear(
            input_size=hidden_size,
            output_size=hidden_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            flipped=True,
            keep_vllm_layout=True,
        )
        layer0.mlp = nn.Module()
        layer0.mlp.gate = ReplicatedLinear(hidden_size, num_experts, flipped=True)
        layer0.mlp.shared_mlp = nn.Module()
        layer0.mlp.shared_mlp.gate_up_proj = MergedColumnParallelLinear(
            hidden_size=hidden_size,
            output_sizes=[64, 64],
            tp_rank=tp_rank,
            tp_size=tp_size,
            flipped=True,
        )
        moe_tp_rank = 0 if use_ep else tp_rank
        moe_tp_size = 1 if use_ep else tp_size
        layer0.mlp.experts = RoutedExperts(
            global_num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            tp_rank=moe_tp_rank,
            tp_size=moe_tp_size,
            ep_rank=ep_rank,
            ep_size=ep_size,
            use_ep=use_ep,
            activation_str=activation_str,
        )
        self.model.layers = nn.ModuleList([layer0])


def _make_hf_checkpoint(
    *,
    seed: int = 0,
    hidden_size: int = 32,
    intermediate_size: int = 192,
    num_experts: int = 8,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def _r(*shape):
        return torch.randn(shape, generator=g, dtype=torch.bfloat16)

    ckpt: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _r(64, hidden_size),
        "model.layers.0.input_layernorm.weight": _r(hidden_size),
        "model.layers.0.self_attn.q_proj.weight": _r(32, hidden_size),
        "model.layers.0.self_attn.k_proj.weight": _r(8, hidden_size),
        "model.layers.0.self_attn.v_proj.weight": _r(8, hidden_size),
        "model.layers.0.self_attn.o_proj.weight": _r(hidden_size, hidden_size),
        "model.layers.0.self_attn.raw_proj.weight": _r(hidden_size, hidden_size),
        "model.layers.0.mlp.gate.weight": _r(num_experts, hidden_size),
        "model.layers.0.mlp.shared_mlp.gate_proj.weight": _r(64, hidden_size),
        "model.layers.0.mlp.shared_mlp.up_proj.weight": _r(64, hidden_size),
    }
    for e in range(num_experts):
        ckpt[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = _r(
            intermediate_size, hidden_size
        )
        ckpt[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = _r(
            intermediate_size, hidden_size
        )
        ckpt[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = _r(
            hidden_size, intermediate_size
        )
    return ckpt


def test_full_reload_tp_padded_matches_cold_start_bitwise(tmp_path):
    """TP=2 padded (I_tp=96 -> 128): fast reload matches cold-start PWAL bit-for-bit."""
    model = _TinyMoEModel(tp_rank=1, tp_size=2, use_ep=False, intermediate_size=192)
    ckpt = _make_hf_checkpoint(seed=42, intermediate_size=192)
    _write_safetensors(tmp_path / "model-00001-of-00001.safetensors", ckpt)

    stats = reload_weights_tpu(None, model, weights_path=str(tmp_path))
    assert stats.n_fallback_tensors == 0
    assert stats.n_moe_layers_updated == 1
    assert stats.n_moe_experts_updated == 8
    assert not stats.is_partial

    # Verify vocab embedding (with 4 zero-padded rows)
    emb = model.model.embed_tokens.weight
    assert torch.equal(emb[:32], ckpt["model.embed_tokens.weight"][32:64])
    assert torch.equal(emb[32:], torch.zeros_like(emb[32:]))

    # Verify QKV with GQA num_kv_head_replicas=2 in (k, n) layout
    qkv = model.model.layers[0].self_attn.qkv_proj
    assert getattr(qkv, WEIGHT_FLIPPED_ATTR) is True
    exp_qkv = torch.cat(
        [
            ckpt["model.layers.0.self_attn.q_proj.weight"][16:32],
            ckpt["model.layers.0.self_attn.k_proj.weight"][0:8],
            ckpt["model.layers.0.self_attn.v_proj.weight"][0:8],
        ],
        dim=0,
    ).T.contiguous()
    assert torch.equal(qkv.weight, exp_qkv)

    # Verify square RowParallel o_proj (flipped) vs raw_proj (KEEP_VLLM_LAYOUT)
    o_proj = model.model.layers[0].self_attn.o_proj
    raw_proj = model.model.layers[0].self_attn.raw_proj
    assert torch.equal(
        o_proj.weight,
        ckpt["model.layers.0.self_attn.o_proj.weight"][:, 16:32].T.contiguous(),
    )
    assert torch.equal(
        raw_proj.weight,
        ckpt["model.layers.0.self_attn.raw_proj.weight"][:, 16:32].contiguous(),
    )

    # Verify MoE w13 & w2 padded 96 -> 128 bit-for-bit against cold-start PWAL
    w1_all = [ckpt[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(8)]
    w3_all = [ckpt[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] for e in range(8)]
    w2_all = [ckpt[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(8)]
    exp_w13, exp_w2 = _reference_moe_kernel_weights(
        w1_all, w3_all, w2_all, tp_rank=1, tp_size=2, ep_start=0, local_num_experts=8
    )
    moe = model.model.layers[0].mlp.experts
    assert torch.equal(moe.w13_weight, exp_w13)
    assert torch.equal(moe.w2_weight, exp_w2)
    # Explicit zero-padding check on lanes 96:128 and 224:256
    assert torch.count_nonzero(moe.w13_weight[:, :, 96:128]) == 0
    assert torch.count_nonzero(moe.w13_weight[:, :, 224:256]) == 0
    assert torch.count_nonzero(moe.w2_weight[:, 96:128, :]) == 0


def test_partial_delta_reload_preserves_untouched_experts_and_dense_shards(tmp_path):
    """Partial/delta reload updates ONLY dirty experts & q_proj without touching others."""
    model = _TinyMoEModel(tp_rank=0, tp_size=2, use_ep=False, intermediate_size=192)
    ckpt0 = _make_hf_checkpoint(seed=1, intermediate_size=192)
    dir0 = tmp_path / "full"
    dir0.mkdir()
    _write_safetensors(dir0 / "full.safetensors", ckpt0)
    reload_weights_tpu(None, model, weights_path=str(dir0))

    snap_qkv = model.model.layers[0].self_attn.qkv_proj.weight.detach().clone()
    snap_o = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    snap_w13 = model.model.layers[0].mlp.experts.w13_weight.detach().clone()
    snap_w2 = model.model.layers[0].mlp.experts.w2_weight.detach().clone()

    # Delta 1: contiguous experts {2, 3} + ONLY q_proj (not k_proj or v_proj!)
    ckpt1 = _make_hf_checkpoint(seed=99, intermediate_size=192)
    delta1_dir = tmp_path / "delta1"
    delta1_dir.mkdir()
    delta1 = {
        "model.layers.0.self_attn.q_proj.weight": ckpt1[
            "model.layers.0.self_attn.q_proj.weight"
        ],
    }
    for e in (2, 3):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            k = f"model.layers.0.mlp.experts.{e}.{proj}.weight"
            delta1[k] = ckpt1[k]
    _write_safetensors(delta1_dir / "delta.safetensors", delta1)

    stats = reload_weights_tpu(None, model, weights_path=str(delta1_dir))
    assert stats.is_partial is True
    assert stats.n_moe_experts_updated == 2

    # o_proj untouched & flip flag preserved
    assert getattr(model.model.layers[0].self_attn.o_proj, WEIGHT_FLIPPED_ATTR) is True
    assert torch.equal(model.model.layers[0].self_attn.o_proj.weight, snap_o)

    # qkv_proj: ONLY columns [0:16] (q) changed; k/v columns [16:32] bit-exact!
    qkv_w = model.model.layers[0].self_attn.qkv_proj.weight
    assert torch.equal(
        qkv_w[:, :16],
        ckpt1["model.layers.0.self_attn.q_proj.weight"][:16].T.contiguous(),
    )
    assert torch.equal(qkv_w[:, 16:], snap_qkv[:, 16:])

    # MoE: experts 2, 3 match ckpt1; experts 0,1,4,5,6,7 bit-exact to ckpt0!
    w1_1 = [ckpt1[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(8)]
    w3_1 = [ckpt1[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] for e in range(8)]
    w2_1 = [ckpt1[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(8)]
    exp1_w13, exp1_w2 = _reference_moe_kernel_weights(
        w1_1, w3_1, w2_1, tp_rank=0, tp_size=2, ep_start=0, local_num_experts=8
    )
    moe = model.model.layers[0].mlp.experts
    for e in range(8):
        if e in (2, 3):
            assert torch.equal(moe.w13_weight[e], exp1_w13[e])
            assert torch.equal(moe.w2_weight[e], exp1_w2[e])
        else:
            assert torch.equal(moe.w13_weight[e], snap_w13[e])
            assert torch.equal(moe.w2_weight[e], snap_w2[e])

    # Delta 2: sparse non-contiguous experts {0, 4, 6} + gate_proj-only (w1-only) on expert 7!
    snap_w13_mid = moe.w13_weight.detach().clone()
    delta2 = {
        "model.layers.0.mlp.experts.7.gate_proj.weight": ckpt1[
            "model.layers.0.mlp.experts.7.gate_proj.weight"
        ],
    }
    for e in (0, 4, 6):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            k = f"model.layers.0.mlp.experts.{e}.{proj}.weight"
            delta2[k] = ckpt1[k]
    reload_weights_tpu(None, model, weights_iterator=list(delta2.items()))
    for e in (0, 4, 6):
        assert torch.equal(moe.w13_weight[e], exp1_w13[e])
        assert torch.equal(moe.w2_weight[e], exp1_w2[e])
    # Expert 7: w1 half [:, :96] updated, w3 half [:, 128:] untouched!
    assert torch.equal(moe.w13_weight[7, :, :96], exp1_w13[7, :, :96])
    assert torch.equal(moe.w13_weight[7, :, 128:], snap_w13_mid[7, :, 128:])
    # Untouched experts 1, 5 still match ckpt0 bit-for-bit!
    assert torch.equal(moe.w13_weight[1], snap_w13[1])
    assert torch.equal(moe.w13_weight[5], snap_w13[5])


def test_ep_sharded_reload_skips_nonlocal_and_preserves_experts_start(tmp_path):
    """EP=2 skips non-local experts before read and preserves _experts_start buffer."""
    model = _TinyMoEModel(
        tp_rank=1,
        tp_size=2,
        ep_rank=1,
        ep_size=2,
        use_ep=True,
        intermediate_size=128,
    )
    ckpt = _make_hf_checkpoint(seed=7, intermediate_size=128)
    _write_safetensors(tmp_path / "shard.safetensors", ckpt)

    stats = reload_weights_tpu(None, model, weights_path=str(tmp_path))
    # 4 non-local experts x 3 projections = 12 tensors skipped!
    assert stats.n_skipped_nonlocal == 12
    assert stats.n_moe_experts_updated == 4

    moe = model.model.layers[0].mlp.experts
    # _experts_start non-persistent buffer MUST remain intact!
    assert "_experts_start" in moe._buffers
    assert int(moe._experts_start.item()) == 4

    w1_all = [ckpt[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(8)]
    w3_all = [ckpt[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] for e in range(8)]
    w2_all = [ckpt[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(8)]
    exp_w13, exp_w2 = _reference_moe_kernel_weights(
        w1_all, w3_all, w2_all, tp_rank=0, tp_size=1, ep_start=4, local_num_experts=4
    )
    assert torch.equal(moe.w13_weight, exp_w13)
    assert torch.equal(moe.w2_weight, exp_w2)


def test_swigluoai_interleave_and_fused_tpu_kernel_v1_and_partial_expert_ids(tmp_path):
    """Verify swigluoai de-interleave, fused tpu_kernel_v1 format, and partial expert_ids."""
    # 1. swigluoai interleave parity
    model_sw = _TinyMoEModel(
        tp_rank=0, tp_size=2, use_ep=False, intermediate_size=192, activation_str="swigluoai"
    )
    ckpt = _make_hf_checkpoint(seed=13, intermediate_size=192)
    reload_weights_tpu(None, model_sw, weights_iterator=list(ckpt.items()))
    w1_all = [ckpt[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(8)]
    w3_all = [ckpt[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] for e in range(8)]
    w2_all = [ckpt[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(8)]
    exp_w13, exp_w2 = _reference_moe_kernel_weights(
        w1_all,
        w3_all,
        w2_all,
        tp_rank=0,
        tp_size=2,
        ep_start=0,
        local_num_experts=8,
        interleave=True,
    )
    assert torch.equal(model_sw.model.layers[0].mlp.experts.w13_weight, exp_w13)
    assert torch.equal(model_sw.model.layers[0].mlp.experts.w2_weight, exp_w2)

    # 2. Pre-transposed fused tpu_kernel_v1 full reload (TP=2 padded)
    model_kn = _TinyMoEModel(tp_rank=1, tp_size=2, use_ep=False, intermediate_size=192)
    # Build global K-major fused tensors: w13 [E, H, 2*I], w2 [E, I, H]
    w13_kn = torch.cat(
        [
            torch.stack(w1_all, dim=0).transpose(1, 2),
            torch.stack(w3_all, dim=0).transpose(1, 2),
        ],
        dim=-1,
    ).contiguous()
    w2_kn = torch.stack(w2_all, dim=0).transpose(1, 2).contiguous()
    kn_dir = tmp_path / "kn_full"
    kn_dir.mkdir()
    _write_safetensors(
        kn_dir / "kn.safetensors",
        {
            "model.layers.0.mlp.experts.w13_tpu_kn": w13_kn,
            "model.layers.0.mlp.experts.w2_tpu_kn": w2_kn,
        },
        metadata={TPU_KERNEL_FORMAT_KEY: TPU_KERNEL_FORMAT_V1},
    )
    st = reload_weights_tpu(None, model_kn, weights_path=str(kn_dir))
    assert st.is_kernel_format is True
    exp_kn_w13, exp_kn_w2 = _reference_moe_kernel_weights(
        w1_all, w3_all, w2_all, tp_rank=1, tp_size=2, ep_start=0, local_num_experts=8
    )
    assert torch.equal(model_kn.model.layers[0].mlp.experts.w13_weight, exp_kn_w13)
    assert torch.equal(model_kn.model.layers[0].mlp.experts.w2_weight, exp_kn_w2)

    # 3. Partial fused tpu_kernel_v1 delta with expert_ids=[1, 5]!
    ckpt2 = _make_hf_checkpoint(seed=55, intermediate_size=192)
    w1_2 = [ckpt2[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(8)]
    w3_2 = [ckpt2[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] for e in range(8)]
    w2_2 = [ckpt2[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(8)]
    exp2_w13, exp2_w2 = _reference_moe_kernel_weights(
        w1_2, w3_2, w2_2, tp_rank=1, tp_size=2, ep_start=0, local_num_experts=8
    )
    sub_ids = [1, 5]
    sub_w13 = torch.cat(
        [
            torch.stack([w1_2[e] for e in sub_ids], dim=0).transpose(1, 2),
            torch.stack([w3_2[e] for e in sub_ids], dim=0).transpose(1, 2),
        ],
        dim=-1,
    ).contiguous()
    sub_w2 = torch.stack([w2_2[e] for e in sub_ids], dim=0).transpose(1, 2).contiguous()
    kn_delta_dir = tmp_path / "kn_delta"
    kn_delta_dir.mkdir()
    _write_safetensors(
        kn_delta_dir / "delta.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids": torch.tensor(sub_ids, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_tpu_kn": sub_w13,
            "model.layers.0.mlp.experts.w2_tpu_kn": sub_w2,
        },
        metadata={TPU_KERNEL_FORMAT_KEY: TPU_KERNEL_FORMAT_V1},
    )
    reload_weights_tpu(None, model_kn, weights_path=str(kn_delta_dir))
    for e in range(8):
        if e in sub_ids:
            assert torch.equal(model_kn.model.layers[0].mlp.experts.w13_weight[e], exp2_w13[e])
            assert torch.equal(model_kn.model.layers[0].mlp.experts.w2_weight[e], exp2_w2[e])
        else:
            assert torch.equal(model_kn.model.layers[0].mlp.experts.w13_weight[e], exp_kn_w13[e])
            assert torch.equal(model_kn.model.layers[0].mlp.experts.w2_weight[e], exp_kn_w2[e])


def test_eplb_placed_router_and_experts_permuted_on_reload():
    """Placed MoE layer (expert_placement) permutes both experts and (k, n) router."""
    model = _TinyMoEModel(tp_rank=0, tp_size=2, use_ep=False, intermediate_size=128)
    moe = model.model.layers[0].mlp.experts
    # Attach routed_experts alias & placement order matching vllm-torchtpu's contract
    model.model.layers[0].mlp.routed_experts = moe
    order = (7, 5, 3, 1, 6, 4, 2, 0)
    setattr(moe, EXPERT_ORDER_ATTR, order)

    ckpt = _make_hf_checkpoint(seed=21, intermediate_size=128)
    reload_weights_tpu(None, model, weights_iterator=list(ckpt.items()))

    # Router gate.weight is stored (k, n) = [H, E], so columns must follow `order`!
    exp_gate = ckpt["model.layers.0.mlp.gate.weight"][list(order)].T.contiguous()
    assert torch.equal(model.model.layers[0].mlp.gate.weight, exp_gate)

    # Physical slot s must hold logical expert order[s]!
    w1_all = [ckpt[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(8)]
    w3_all = [ckpt[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] for e in range(8)]
    w2_all = [ckpt[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(8)]
    ref_w13, ref_w2 = _reference_moe_kernel_weights(
        w1_all, w3_all, w2_all, tp_rank=0, tp_size=2, ep_start=0, local_num_experts=8
    )
    for phys_slot, logical_eid in enumerate(order):
        assert torch.equal(moe.w13_weight[phys_slot], ref_w13[logical_eid])
        assert torch.equal(moe.w2_weight[phys_slot], ref_w2[logical_eid])


def test_mmap_reader_closes_cleanly_and_only_files_filters_shards(tmp_path):
    """MappedSafetensorsReader closes all mmaps with zero leaked handles."""
    model = _TinyMoEModel(tp_rank=0, tp_size=2, use_ep=False, intermediate_size=128)
    ckpt = _make_hf_checkpoint(seed=3, intermediate_size=128)
    dense_only = {k: v for k, v in ckpt.items() if ".experts." not in k}
    exp_only = {k: v for k, v in ckpt.items() if ".experts." in k}
    _write_safetensors(tmp_path / "dense.safetensors", dense_only)
    _write_safetensors(tmp_path / "experts.safetensors", exp_only)

    with MappedSafetensorsReader(str(tmp_path), only_files=["dense.safetensors"]) as rdr:
        assert len(rdr.files) == 1
        assert len(rdr._mmaps) == 1
        assert all(".experts." not in e.name for e in rdr.entries)
        _ = rdr.view(rdr.entries[0])
    assert len(rdr._mmaps) == 0

    # Reload ONLY dense shard via only_files; cached plan reused across repeated calls!
    plan1 = get_or_build_reload_plan(model)
    st = reload_weights_tpu(
        None, model, weights_path=str(tmp_path), only_files=["dense.safetensors"]
    )
    plan2 = get_or_build_reload_plan(model)
    assert plan1 is plan2
    assert st.n_moe_layers_updated == 0
    assert st.is_partial is True
    assert torch.count_nonzero(model.model.layers[0].mlp.experts.w13_weight) == 0


def test_fallback_resets_only_dirty_module_and_restores_non_persistent_buffers():
    """Fallback path preserves _tpu_weight_flipped on untouched modules and _experts_start."""
    model = _TinyMoEModel(
        tp_rank=0, tp_size=2, ep_rank=1, ep_size=2, use_ep=True, intermediate_size=128
    )
    # Add a quantized/custom module that will be routed to fallback
    class _FakeFp8Method:
        pass

    quant_lin = ReplicatedLinear(32, 32, flipped=True)
    quant_lin.quant_method = _FakeFp8Method()
    model.model.layers[0].quant_proj = quant_lin

    moe = model.model.layers[0].mlp.experts
    assert "_experts_start" in moe._buffers
    seen_fallback: list[tuple[str, torch.Tensor]] = []
    flushed = []

    def _fake_stock_reload(vllm_config, m, weights_iter, is_checkpoint_format=True):
        # Untouched fast linear MUST still have _tpu_weight_flipped == True!
        assert getattr(m.model.layers[0].self_attn.o_proj, WEIGHT_FLIPPED_ATTR) is True
        # Dirty fallback linear MUST have had _tpu_weight_flipped cleared!
        assert getattr(m.model.layers[0].quant_proj, WEIGHT_FLIPPED_ATTR, False) is False
        seen_fallback.extend(list(weights_iter))
        # Simulate vLLM 0.32 layerwise bug stripping _experts_start!
        delattr(moe, "_experts_start")

    with (
        patch(
            "vllm.model_executor.model_loader.reload.inplace.reload_weights_from_iterator",
            side_effect=_fake_stock_reload,
            create=True,
        )
        if False
        else patch(
            "vllm_torchtpu.model_loader_patches.flush_and_reset_expert_stager",
            side_effect=lambda: flushed.append(1) or 0,
        )
    ):
        # Inject lightweight stub for vllm.model_executor.model_loader.reload.inplace
        import sys
        import types

        saved_mods = {}
        chain = [
            "vllm",
            "vllm.model_executor",
            "vllm.model_executor.model_loader",
            "vllm.model_executor.model_loader.reload",
            "vllm.model_executor.model_loader.reload.inplace",
        ]
        try:
            for mod_name in chain:
                saved_mods[mod_name] = sys.modules.get(mod_name)
                if mod_name not in sys.modules:
                    sys.modules[mod_name] = types.ModuleType(mod_name)
            sys.modules[chain[-1]].reload_weights_from_iterator = _fake_stock_reload

            w_new = torch.randn(32, 32, dtype=torch.bfloat16)
            st = reload_weights_tpu(
                None,
                model,
                weights_iterator=[("model.layers.0.quant_proj.weight", w_new)],
            )
            assert st.n_fallback_tensors == 1
            assert len(seen_fallback) == 1
            assert flushed == [1]
            # _experts_start MUST be restored even though stock reload deleted it!
            assert "_experts_start" in moe._buffers
            assert int(moe._experts_start.item()) == 4
        finally:
            for mod_name, prev in saved_mods.items():
                if prev is None:
                    sys.modules.pop(mod_name, None)
                else:
                    sys.modules[mod_name] = prev


def test_expert_order_sharded_files_match_layer_order_bitwise(tmp_path):
    """Expert-major sharding (one shard per expert + one dense shard) produces bit-identical weights to layer-major."""
    ckpt = _make_hf_checkpoint(seed=77, intermediate_size=192)
    layer_dir = tmp_path / "layer_order"
    expert_dir = tmp_path / "expert_order"
    layer_dir.mkdir()
    expert_dir.mkdir()

    _write_safetensors(layer_dir / "model-00001-of-00001.safetensors", ckpt)
    # Write 1 shard per expert + 1 dense shard (expert_order!)
    dense = {k: v for k, v in ckpt.items() if ".experts." not in k}
    _write_safetensors(expert_dir / "dense.safetensors", dense)
    for e in range(8):
        sub = {k: v for k, v in ckpt.items() if f".experts.{e}." in k}
        _write_safetensors(expert_dir / f"expert-{e:03d}.safetensors", sub)

    m_layer = _TinyMoEModel(tp_rank=1, tp_size=2, use_ep=False, intermediate_size=192)
    m_expert = _TinyMoEModel(tp_rank=1, tp_size=2, use_ep=False, intermediate_size=192)
    reload_weights_tpu(None, m_layer, weights_path=str(layer_dir))
    reload_weights_tpu(None, m_expert, weights_path=str(expert_dir))

    for (n1, p1), (n2, p2) in zip(
        m_layer.named_parameters(), m_expert.named_parameters()
    ):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Mismatch on {n1}"


def test_direct_kernel_format_is_checkpoint_format_false(tmp_path):
    """is_checkpoint_format=False copies exact-shape kernel params directly without flipping."""
    m_ref = _TinyMoEModel(tp_rank=0, tp_size=2, use_ep=False, intermediate_size=192)
    ckpt = _make_hf_checkpoint(seed=88, intermediate_size=192)
    reload_weights_tpu(None, m_ref, weights_iterator=list(ckpt.items()))

    # Export already-sharded kernel-format live parameters to safetensors
    kernel_tensors = {n: p.detach().clone() for n, p in m_ref.named_parameters()}
    _write_safetensors(tmp_path / "rank0_kernel.safetensors", kernel_tensors)

    m_dst = _TinyMoEModel(tp_rank=0, tp_size=2, use_ep=False, intermediate_size=192)
    st = reload_weights_tpu(
        None, m_dst, weights_path=str(tmp_path), is_checkpoint_format=False
    )
    assert st.is_kernel_format is True
    for (n1, p1), (n2, p2) in zip(
        m_ref.named_parameters(), m_dst.named_parameters()
    ):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Mismatch on {n1}"


def test_multimodal_language_model_prefix_and_mtp_vision_skip():
    """Models with .language_model rewrite model.layers.* and skip mtp.*/visual.*."""
    inner = _TinyMoEModel(
        tp_rank=0, tp_size=2, use_ep=False, intermediate_size=128
    )
    wrapper = nn.Module()
    wrapper.language_model = inner.model
    # Expose model.language_model.{layers,embed_tokens} matching Qwen3.5 VLM text tree
    outer = nn.Module()
    outer.model = wrapper
    outer.language_model = inner.model

    ckpt = _make_hf_checkpoint(seed=5, intermediate_size=128)
    # Add mtp.* and model.visual.* entries that must be dropped when language_model_only=True
    ckpt["mtp.fc.weight"] = torch.randn(32, 32, dtype=torch.bfloat16)
    ckpt["model.visual.patch_embed.weight"] = torch.randn(16, 16, dtype=torch.bfloat16)
    fake_cfg = SimpleNamespace(
        model_config=SimpleNamespace(language_model_only=True)
    )
    st = reload_weights_tpu(fake_cfg, outer, weights_iterator=list(ckpt.items()))
    assert st.n_fallback_tensors == 0
    assert st.n_moe_experts_updated == 8
    assert torch.equal(
        outer.model.language_model.layers[0].input_layernorm.weight,
        ckpt["model.layers.0.input_layernorm.weight"],
    )


def test_vllm_032_fused_moe_routed_experts_wrapper_hierarchy(tmp_path):
    """Matches live vLLM 0.32 Qwen3Moe hierarchy: `mlp.experts.routed_experts.{w13,w2}_weight`."""
    model = _TinyMoEModel(tp_rank=1, tp_size=2, use_ep=False, intermediate_size=192)
    # Wrap RoutedExperts inside an outer FusedMoE-like container under `.experts.routed_experts`
    inner_re = model.model.layers[0].mlp.experts
    fused_wrapper = nn.Module()
    fused_wrapper.routed_experts = inner_re
    model.model.layers[0].mlp.experts = fused_wrapper

    ckpt = _make_hf_checkpoint(seed=33, intermediate_size=192)
    _write_safetensors(tmp_path / "full.safetensors", ckpt)
    st = reload_weights_tpu(None, model, weights_path=str(tmp_path))
    assert st.n_fallback_tensors == 0
    assert st.n_moe_layers_updated == 1
    assert st.n_moe_experts_updated == 8
    assert st.is_partial is False

    w1_all = [ckpt[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(8)]
    w3_all = [ckpt[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] for e in range(8)]
    w2_all = [ckpt[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(8)]
    exp_w13, exp_w2 = _reference_moe_kernel_weights(
        w1_all, w3_all, w2_all, tp_rank=1, tp_size=2, ep_start=0, local_num_experts=8
    )
    assert torch.equal(inner_re.w13_weight, exp_w13)
    assert torch.equal(inner_re.w2_weight, exp_w2)


def test_vllm_032_weights_mapper_orig_to_new_stacked_preserves_shard_id(tmp_path):
    """vLLM 0.32 WeightsMapper(orig_to_new_stacked=...) must keep Q/K/V shard_id intact."""

    class _StackedWeightsMapper:
        """Minimal replica of vLLM 0.32 WeightsMapper with orig_to_new_stacked."""

        orig_to_new_stacked = {
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        }

        def _map_name_with_shard(self, key: str):
            for substr, (new_key, sid) in self.orig_to_new_stacked.items():
                if substr in key:
                    return key.replace(substr, new_key, 1), sid
            return key, None

        def apply_list(self, keys):
            # Reproduces vLLM 0.32 apply_list() which drops shard_id!
            return [self._map_name_with_shard(k)[0] for k in keys]

    model = _TinyMoEModel(tp_rank=1, tp_size=2, use_ep=False, intermediate_size=128)
    model.hf_to_vllm_mapper = _StackedWeightsMapper()

    ckpt = _make_hf_checkpoint(seed=55, intermediate_size=128)
    _write_safetensors(tmp_path / "full.safetensors", ckpt)
    st = reload_weights_tpu(None, model, weights_path=str(tmp_path))
    assert st.n_fallback_tensors == 0
    assert st.n_dense_params_updated > 0

    # Verify Q/K/V slices in (k, n) transposed layout match TP rank 1 exactly
    qkv = model.model.layers[0].self_attn.qkv_proj
    q_sz = qkv.num_heads * qkv.head_size
    k_sz = qkv.num_kv_heads * qkv.head_size
    kv_rank = qkv.tp_rank // qkv.num_kv_head_replicas
    exp_q = ckpt["model.layers.0.self_attn.q_proj.weight"][
        qkv.tp_rank * q_sz : (qkv.tp_rank + 1) * q_sz
    ]
    exp_k = ckpt["model.layers.0.self_attn.k_proj.weight"][
        kv_rank * k_sz : (kv_rank + 1) * k_sz
    ]
    exp_v = ckpt["model.layers.0.self_attn.v_proj.weight"][
        kv_rank * k_sz : (kv_rank + 1) * k_sz
    ]
    exp_qkv_kn = torch.cat([exp_q, exp_k, exp_v], dim=0).T.contiguous()
    assert torch.equal(qkv.weight, exp_qkv_kn)

    # Also verify partial q_proj-only delta reload through WeightsMapper!
    ckpt2 = _make_hf_checkpoint(seed=56, intermediate_size=128)
    delta_dir = tmp_path / "delta_q"
    delta_dir.mkdir()
    _write_safetensors(
        delta_dir / "q.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ckpt2["model.layers.0.self_attn.q_proj.weight"]},
    )
    st_d = reload_weights_tpu(None, model, weights_path=str(delta_dir))
    assert st_d.n_fallback_tensors == 0
    exp_q2 = ckpt2["model.layers.0.self_attn.q_proj.weight"][
        qkv.tp_rank * q_sz : (qkv.tp_rank + 1) * q_sz
    ]
    exp_qkv2_kn = torch.cat([exp_q2, exp_k, exp_v], dim=0).T.contiguous()
    assert torch.equal(qkv.weight, exp_qkv2_kn)


@contextmanager
def _stub_inplace_reload(fn):
    import sys
    import types

    chain = [
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.reload",
        "vllm.model_executor.model_loader.reload.inplace",
    ]
    saved = {m: sys.modules.get(m) for m in chain}
    try:
        for idx, mod_name in enumerate(chain):
            mod = types.ModuleType(mod_name)
            sys.modules[mod_name] = mod
            if idx > 0:
                setattr(sys.modules[chain[idx - 1]], mod_name.rsplit(".", 1)[-1], mod)
        sys.modules[chain[-1]].reload_weights_from_iterator = fn
        sys.modules[chain[-1]].reload_weights = fn
        yield
    finally:
        for mod_name, prev in saved.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev


def _load_tpu_runner_reload_weights_fn():
    """Extract the real TPUModelRunner.reload_weights method without importing torch_tpu/zmq."""
    import ast
    import pathlib

    runner_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "runner"
        / "tpu_runner.py"
    )
    src = runner_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(runner_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "TPUModelRunner":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "reload_weights":
                    # Assert the kill-switch never calls super().reload_weights.
                    method_src = ast.get_source_segment(src, item)
                    assert method_src is not None
                    assert "super().reload_weights" not in method_src
                    fn_tree = ast.Module(body=[item], type_ignores=[])
                    ast.fix_missing_locations(fn_tree)
                    ns: dict[str, Any] = {}
                    exec(compile(fn_tree, str(runner_path), "exec"), ns)
                    return ns["reload_weights"]
    raise AssertionError("TPUModelRunner.reload_weights not found")


def test_vllm_tpu_fast_reload_zero_kill_switch_and_runner_hooks(
    tmp_path, monkeypatch
):
    """VLLM_TPU_FAST_RELOAD=0 must invoke stock reload without AttributeError and reject only_files."""
    runner_reload_fn = _load_tpu_runner_reload_weights_fn()

    model = _TinyMoEModel(
        tp_rank=0, tp_size=1, use_ep=True, ep_rank=1, ep_size=2, intermediate_size=128
    )
    orig_experts_start = model.model.layers[0].mlp.experts._experts_start.clone()
    ckpt = _make_hf_checkpoint(seed=60, intermediate_size=128)
    _write_safetensors(tmp_path / "full.safetensors", ckpt)

    hooks_called = []

    class _DummyRunner:
        vllm_config = None

        def get_model(self):
            return model

        def on_target_weights_replaced(self):
            hooks_called.append("on_target_weights_replaced")

        def reset_encoder_cache(self):
            hooks_called.append("reset_encoder_cache")

        def reset_mm_cache(self):
            hooks_called.append("reset_mm_cache")

    runner = _DummyRunner()

    # Fast path (VLLM_TPU_FAST_RELOAD=1) runs reload_weights_tpu + all 3 runner hooks.
    monkeypatch.setenv("VLLM_TPU_FAST_RELOAD", "1")
    st_fast = runner_reload_fn(runner, weights_path=str(tmp_path))
    assert st_fast is not None and st_fast.n_fast_tensors > 0
    assert hooks_called == [
        "on_target_weights_replaced",
        "reset_encoder_cache",
        "reset_mm_cache",
    ]
    assert getattr(model.model.layers[0].self_attn.o_proj, WEIGHT_FLIPPED_ATTR, False)

    # Kill-switch (VLLM_TPU_FAST_RELOAD=0) must reject only_files cleanly.
    monkeypatch.setenv("VLLM_TPU_FAST_RELOAD", "0")
    with pytest.raises(ValueError, match="VLLM_TPU_FAST_RELOAD=1"):
        runner_reload_fn(
            runner, weights_path=str(tmp_path), only_files=["full.safetensors"]
        )

    # Kill-switch (VLLM_TPU_FAST_RELOAD=0) must reset _tpu_weight_flipped before
    # stock inplace reload (is_checkpoint_format=True), flush expert stager,
    # restore stripped non-persistent _experts_start buffers, and run hooks.
    legacy_calls = []
    flipped_seen_inside = []
    flush_calls = []

    def _fake_inplace_reload(vllm_config, m, weights_iter, *args, **kwargs):
        flipped_seen_inside.append(
            getattr(m.model.layers[0].self_attn.o_proj, WEIGHT_FLIPPED_ATTR, False)
        )
        # Simulate layerwise stripping non-persistent _experts_start buffer.
        m.model.layers[0].mlp.experts._buffers.pop("_experts_start", None)
        legacy_calls.append(len(list(weights_iter)))
        # Simulate process_weights_after_loading re-marking linear as flipped.
        setattr(m.model.layers[0].self_attn.o_proj, WEIGHT_FLIPPED_ATTR, True)

    hooks_called.clear()
    with (
        _stub_inplace_reload(_fake_inplace_reload),
        patch(
            "vllm_torchtpu.model_loader_patches.flush_and_reset_expert_stager",
            side_effect=lambda: flush_calls.append(1) or 0,
        ),
    ):
        res = runner_reload_fn(runner, weights_path=str(tmp_path))
    assert res is None
    assert legacy_calls == [len(ckpt)]
    assert flipped_seen_inside == [False]
    assert flush_calls == [1]
    assert "_experts_start" in model.model.layers[0].mlp.experts._buffers
    assert torch.equal(
        model.model.layers[0].mlp.experts._experts_start, orig_experts_start
    )
    assert hooks_called == [
        "on_target_weights_replaced",
        "reset_encoder_cache",
        "reset_mm_cache",
    ]

    # When is_checkpoint_format=False under VLLM_TPU_FAST_RELOAD=0, flip flags
    # must stay intact (weights are already in post-process kernel layout).
    flipped_seen_inside.clear()
    with (
        _stub_inplace_reload(_fake_inplace_reload),
        patch(
            "vllm_torchtpu.model_loader_patches.flush_and_reset_expert_stager",
            side_effect=lambda: flush_calls.append(1) or 0,
        ),
    ):
        runner_reload_fn(
            runner, weights_path=str(tmp_path), is_checkpoint_format=False
        )
    assert flipped_seen_inside == [True]
    assert flush_calls == [1, 1]


def test_custom_linear_subclass_gdn_routes_to_fallback(tmp_path):
    """Gdn* subclasses of MergedColumnParallelLinear must route to fallback, never fast slice."""
    from vllm_torchtpu.weight_reload import ModelReloadPlan, _linear_kind

    class GdnInterleavedColumnParallelLinear(MergedColumnParallelLinear):
        def weight_loader(self, param, loaded_weight):
            # Custom interleaved reorder differing from contiguous TP slice.
            reordered = torch.cat([loaded_weight[::2], loaded_weight[1::2]], dim=0)
            param.data.copy_(reordered)

    class VllmGatedDeltaNetAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = GdnInterleavedColumnParallelLinear(
                hidden_size=16, output_sizes=[8, 8], tp_rank=0, tp_size=1
            )
            self.conv1d = nn.Conv1d(8, 8, kernel_size=2, bias=False)

    class _GdnModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = VllmGatedDeltaNetAttention()

    model = _GdnModel()
    assert _linear_kind(model.attn.in_proj) is None
    plan = ModelReloadPlan(model)
    assert "attn.in_proj" not in plan.linear_targets
    assert id(model.attn.conv1d) in plan._collect_derived_buffer_modules()

    w_src = torch.arange(16 * 16, dtype=torch.bfloat16).reshape(16, 16)
    expected = torch.cat([w_src[::2], w_src[1::2]], dim=0)

    def _fake_fallback(vllm_config, m, weights_iter, *args, **kwargs):
        for name, t in weights_iter:
            if name == "attn.in_proj.weight":
                m.attn.in_proj.weight_loader(m.attn.in_proj.weight, t)

    with (
        _stub_inplace_reload(_fake_fallback),
        patch(
            "vllm_torchtpu.model_loader_patches.flush_and_reset_expert_stager",
            return_value=0,
        ),
    ):
        st = reload_weights_tpu(
            None, model, weights_iterator=[("attn.in_proj.weight", w_src)]
        )
    assert st.n_fallback_tensors == 1
    assert torch.equal(model.attn.in_proj.weight, expected)


def test_window_bytes_enforced_for_dense_models_path_and_iterator(
    tmp_path, monkeypatch
):
    """window_bytes must bound sync windows for dense linears/vocab/direct on all paths."""
    import vllm_torchtpu.weight_reload as wr_mod

    class _DenseOnlyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = VocabParallelEmbedding(64, 32, tp_rank=0, tp_size=1)
            self.layers = nn.ModuleList(
                [ReplicatedLinear(32, 32) for _ in range(6)]
            )
            self.norm_w = nn.Parameter(torch.ones(32, dtype=torch.bfloat16))

    model = _DenseOnlyModel()
    for lyr in model.layers:
        lyr.weight.data = lyr.weight.data.T.contiguous()
        setattr(lyr, WEIGHT_FLIPPED_ATTR, True)

    ckpt = {"embed.weight": torch.randn(64, 32, dtype=torch.bfloat16)}
    for i in range(6):
        ckpt[f"layers.{i}.weight"] = torch.randn(32, 32, dtype=torch.bfloat16)
    ckpt["norm_w"] = torch.randn(32, dtype=torch.bfloat16)
    _write_safetensors(tmp_path / "dense.safetensors", ckpt)

    # Also build kernel-format (is_checkpoint_format=False) directory.
    kn_dir = tmp_path / "kn_dense"
    kn_dir.mkdir()
    kn_ckpt = {
        "embed.weight": ckpt["embed.weight"],
        "norm_w": ckpt["norm_w"],
    }
    for i in range(6):
        kn_ckpt[f"layers.{i}.weight"] = ckpt[f"layers.{i}.weight"].T.contiguous()
    _write_safetensors(kn_dir / "dense.safetensors", kn_ckpt)

    sync_count = 0

    def _counting_sync(device):
        nonlocal sync_count
        sync_count += 1

    monkeypatch.setattr(wr_mod, "_sync_device", _counting_sync)
    # Each 32x32 bf16 weight is 2048 bytes -> budget=3000 forces multiple flushes!
    for mode, kwargs in [
        ("path_ckpt", {"weights_path": str(tmp_path), "is_checkpoint_format": True}),
        ("iter_ckpt", {"weights_iterator": list(ckpt.items()), "is_checkpoint_format": True}),
        ("path_kn", {"weights_path": str(kn_dir), "is_checkpoint_format": False}),
        ("iter_kn", {"weights_iterator": list(kn_ckpt.items()), "is_checkpoint_format": False}),
    ]:
        sync_count = 0
        reload_weights_tpu(None, model, window_bytes=3000, **kwargs)
        assert sync_count >= 3, f"{mode}: expected >=3 window syncs, got {sync_count}"
        assert torch.equal(model.embed.weight, ckpt["embed.weight"])
        assert torch.equal(model.norm_w, ckpt["norm_w"])
        for i in range(6):
            assert torch.equal(
                model.layers[i].weight, ckpt[f"layers.{i}.weight"].T.contiguous()
            )


def test_iterator_partial_fused_tpu_kernel_v1_delta_both_orders(tmp_path):
    """Streaming partial fused tpu_kernel_v1 deltas through weights_iterator must update exact expert_ids."""
    model = _TinyMoEModel(tp_rank=0, tp_size=2, use_ep=False, intermediate_size=128)
    ckpt1 = _make_hf_checkpoint(seed=70, intermediate_size=128)
    ckpt2 = _make_hf_checkpoint(seed=71, intermediate_size=128)
    _write_safetensors(tmp_path / "full1.safetensors", ckpt1)
    reload_weights_tpu(None, model, weights_path=str(tmp_path))
    w13_base = model.model.layers[0].mlp.experts.w13_weight.clone()
    w2_base = model.model.layers[0].mlp.experts.w2_weight.clone()

    # Build reference full ckpt2 in kernel layout on TP rank 0.
    ref_model = _TinyMoEModel(tp_rank=0, tp_size=2, use_ep=False, intermediate_size=128)
    full2_dir = tmp_path / "full2"
    full2_dir.mkdir()
    _write_safetensors(full2_dir / "full2.safetensors", ckpt2)
    reload_weights_tpu(None, ref_model, weights_path=str(full2_dir))
    w13_ref2 = ref_model.model.layers[0].mlp.experts.w13_weight.clone()
    w2_ref2 = ref_model.model.layers[0].mlp.experts.w2_weight.clone()

    delta_eids = [1, 5]
    w13_kn_list, w2_kn_list = [], []
    for e in delta_eids:
        g = ckpt2[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"]
        u = ckpt2[f"model.layers.0.mlp.experts.{e}.up_proj.weight"]
        d = ckpt2[f"model.layers.0.mlp.experts.{e}.down_proj.weight"]
        w13_kn_list.append(torch.cat([g, u], dim=0).T.contiguous())
        w2_kn_list.append(d.T.contiguous())
    eids_t = torch.tensor(delta_eids, dtype=torch.int32)
    w13_delta = torch.stack(w13_kn_list, dim=0)
    w2_delta = torch.stack(w2_kn_list, dim=0)

    items_eids_first = [
        ("model.layers.0.mlp.experts.expert_ids", eids_t),
        ("model.layers.0.mlp.experts.w13_tpu_kn", w13_delta),
        ("model.layers.0.mlp.experts.w2_tpu_kn", w2_delta),
    ]
    items_eids_last = [
        ("model.layers.0.mlp.experts.w13_tpu_kn", w13_delta),
        ("model.layers.0.mlp.experts.w2_tpu_kn", w2_delta),
        ("model.layers.0.mlp.experts.expert_ids", eids_t),
    ]

    for is_ckpt_fmt in (True, False):
        for items in (items_eids_first, items_eids_last):
            model.model.layers[0].mlp.experts.w13_weight.data.copy_(w13_base)
            model.model.layers[0].mlp.experts.w2_weight.data.copy_(w2_base)
            reload_weights_tpu(
                None,
                model,
                weights_iterator=items,
                is_checkpoint_format=is_ckpt_fmt,
            )
            for e in range(8):
                exp_w13 = w13_ref2[e] if e in delta_eids else w13_base[e]
                exp_w2 = w2_ref2[e] if e in delta_eids else w2_base[e]
                assert torch.equal(
                    model.model.layers[0].mlp.experts.w13_weight[e], exp_w13
                )
                assert torch.equal(
                    model.model.layers[0].mlp.experts.w2_weight[e], exp_w2
                )

    # Also verify mapped reader with is_checkpoint_format=False honors expert_ids.
    kn_delta_dir = tmp_path / "kn_delta"
    kn_delta_dir.mkdir()
    _write_safetensors(
        kn_delta_dir / "delta.safetensors",
        dict(items_eids_last),
        metadata={"vllm_torchtpu_format": "tpu_kernel_v1"},
    )
    model.model.layers[0].mlp.experts.w13_weight.data.copy_(w13_base)
    model.model.layers[0].mlp.experts.w2_weight.data.copy_(w2_base)
    reload_weights_tpu(
        None, model, weights_path=str(kn_delta_dir), is_checkpoint_format=False
    )
    for e in range(8):
        exp_w13 = w13_ref2[e] if e in delta_eids else w13_base[e]
        assert torch.equal(model.model.layers[0].mlp.experts.w13_weight[e], exp_w13)

    # Partial fused MoE tensor without expert_ids must fail fast.
    with pytest.raises(ValueError, match="expert_ids"):
        reload_weights_tpu(
            None,
            model,
            weights_iterator=[("model.layers.0.mlp.experts.w13_tpu_kn", w13_delta)],
        )


def test_eplb_tpu_kernel_v1_tp1_ep1_permutes_and_refreshes_router_order(tmp_path):
    """tpu_kernel_v1 at tp=1, ep=1, pad=0 must still permute experts under EPLB and refresh router_order."""
    order1 = [7, 6, 5, 4, 3, 2, 1, 0]
    order2 = [1, 0, 3, 2, 5, 4, 7, 6]
    model = _TinyMoEModel(tp_rank=0, tp_size=1, use_ep=False, intermediate_size=128)
    setattr(model.model.layers[0].mlp.experts, "_tpu_expert_order", order1)
    ckpt = _make_hf_checkpoint(seed=80, intermediate_size=128)
    w13_kn = torch.stack(
        [
            torch.cat(
                [
                    ckpt[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"],
                    ckpt[f"model.layers.0.mlp.experts.{e}.up_proj.weight"],
                ],
                dim=0,
            ).T.contiguous()
            for e in range(8)
        ],
        dim=0,
    )
    w2_kn = torch.stack(
        [
            ckpt[f"model.layers.0.mlp.experts.{e}.down_proj.weight"].T.contiguous()
            for e in range(8)
        ],
        dim=0,
    )
    kn_dir = tmp_path / "kn_eplb"
    kn_dir.mkdir()
    _write_safetensors(
        kn_dir / "kn.safetensors",
        {
            "model.layers.0.mlp.gate.weight": ckpt["model.layers.0.mlp.gate.weight"],
            "model.layers.0.mlp.experts.w13_tpu_kn": w13_kn,
            "model.layers.0.mlp.experts.w2_tpu_kn": w2_kn,
        },
        metadata={"vllm_torchtpu_format": "tpu_kernel_v1"},
    )
    reload_weights_tpu(None, model, weights_path=str(kn_dir))
    for phys_slot, logical_eid in enumerate(order1):
        assert torch.equal(
            model.model.layers[0].mlp.experts.w13_weight[phys_slot], w13_kn[logical_eid]
        )
        assert torch.equal(
            model.model.layers[0].mlp.experts.w2_weight[phys_slot], w2_kn[logical_eid]
        )
    assert torch.equal(
        model.model.layers[0].mlp.gate.weight,
        ckpt["model.layers.0.mlp.gate.weight"][order1].T.contiguous(),
    )

    # Update EPLB order dynamically on the live model and verify cached plan refreshes router_order!
    setattr(model.model.layers[0].mlp.experts, "_tpu_expert_order", order2)
    reload_weights_tpu(None, model, weights_path=str(kn_dir))
    assert torch.equal(
        model.model.layers[0].mlp.gate.weight,
        ckpt["model.layers.0.mlp.gate.weight"][order2].T.contiguous(),
    )
    for phys_slot, logical_eid in enumerate(order2):
        assert torch.equal(
            model.model.layers[0].mlp.experts.w13_weight[phys_slot], w13_kn[logical_eid]
        )


def test_mapped_reader_skips_tiny_file_and_prefused_qkv_bias_tp_split(tmp_path):
    """MappedSafetensorsReader keeps file_idx aligned after <8B file; pre-fused qkv bias splits across TP."""
    # Write a <8 byte dummy file alphabetically BEFORE the real shard.
    (tmp_path / "00_empty.safetensors").write_bytes(b"tiny")

    qkv = QKVParallelLinear(
        hidden_size=16,
        head_size=4,
        total_num_heads=4,
        total_num_kv_heads=2,
        tp_rank=1,
        tp_size=2,
    )
    qkv.bias = nn.Parameter(torch.zeros(qkv.weight.shape[0], dtype=torch.bfloat16))
    qkv.weight.data = qkv.weight.data.T.contiguous()
    setattr(qkv, WEIGHT_FLIPPED_ATTR, True)

    class _BiasModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = qkv

    model = _BiasModel()
    # Full pre-fused QKV weight [4*4 + 2*4 + 2*4 = 32, 16] and bias [32]
    full_w = torch.arange(32 * 16, dtype=torch.bfloat16).reshape(32, 16)
    full_b = torch.arange(32, dtype=torch.bfloat16)
    _write_safetensors(
        tmp_path / "01_real.safetensors",
        {"qkv_proj.weight": full_w, "qkv_proj.bias": full_b},
    )

    reload_weights_tpu(None, model, weights_path=str(tmp_path))
    # TP rank 1 gets Q[8:16], K[4:8] (offset 16+4=20..24), V[4:8] (offset 24+4=28..32).
    exp_b = torch.cat([full_b[8:16], full_b[20:24], full_b[28:32]], dim=0)
    assert torch.equal(model.qkv_proj.bias, exp_b)


def test_qwen35_gdn_column_tpu_row_and_partial_in_proj_qkv(tmp_path):
    """Qwen3.5 GdnColumnParallelLinear & TpuRowParallelLinear use fast path and support partial in_proj_qkv."""
    from vllm_torchtpu.weight_reload import ModelReloadPlan, _linear_kind

    class GdnColumnParallelLinear(MergedColumnParallelLinear):
        def __init__(self, hidden_size, ckpt_sizes, rep_factors, tp_rank, tp_size):
            self.checkpoint_sizes = list(ckpt_sizes)
            self.replication_factors = list(rep_factors)
            self.output_partition_sizes = [
                (sz * rep) // tp_size for sz, rep in zip(ckpt_sizes, rep_factors)
            ]
            super().__init__(
                hidden_size=hidden_size,
                output_sizes=[sz * rep for sz, rep in zip(ckpt_sizes, rep_factors)],
                tp_rank=tp_rank,
                tp_size=tp_size,
            )

    class TpuRowParallelLinear(RowParallelLinear):
        pass

    class _Qwen35GdnAttn(nn.Module):
        def __init__(self, tp_rank, tp_size):
            super().__init__()
            # Q=16, K=16, V=32, Z=32 (hidden=16), tp=2 -> local [8, 8, 16, 16] = 48
            self.in_proj_qkvz = GdnColumnParallelLinear(
                hidden_size=16,
                ckpt_sizes=[16, 16, 32, 32],
                rep_factors=[1, 1, 1, 1],
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
            self.in_proj_ba = MergedColumnParallelLinear(
                hidden_size=16, output_sizes=[8, 8], tp_rank=tp_rank, tp_size=tp_size
            )
            self.out_proj = TpuRowParallelLinear(
                input_size=32, output_size=16, tp_rank=tp_rank, tp_size=tp_size
            )
            # Mock linears above already default to flipped=True (K, N) layout.
            # TP-sharded 1D parameters with custom param.weight_loader (like A_log / dt_bias)
            self.A_log = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.dt_bias = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))

            def sharded_weight_loader(param, loaded_weight):
                sz = param.shape[0]
                param.data.copy_(loaded_weight.narrow(0, tp_rank * sz, sz))

            self.A_log.weight_loader = sharded_weight_loader
            self.dt_bias.weight_loader = sharded_weight_loader

    class _Qwen35Wrap(nn.Module):
        packed_modules_mapping = {
            "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
            "in_proj_ba": ["in_proj_b", "in_proj_a"],
        }

        class _Mapper:
            def apply_list(self, names):
                out = []
                for n in names:
                    if n.startswith("model.language_model."):
                        out.append("language_model.model." + n[len("model.language_model.") :])
                    else:
                        out.append(n)
                return out

        hf_to_vllm_mapper = _Mapper()

        def __init__(self, tp_rank, tp_size):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.model = nn.Module()
            self.language_model.model.layers = nn.ModuleList([nn.Module()])
            self.language_model.model.layers[0].linear_attn = _Qwen35GdnAttn(tp_rank, tp_size)

    model = _Qwen35Wrap(tp_rank=1, tp_size=2)
    la = model.language_model.model.layers[0].linear_attn
    assert _linear_kind(la.in_proj_qkvz) == "gdn_col"
    assert _linear_kind(la.out_proj) == "row"
    plan = ModelReloadPlan(model)
    assert "language_model.model.layers.0.linear_attn.in_proj_qkvz" in plan.linear_targets
    assert "language_model.model.layers.0.linear_attn.out_proj" in plan.linear_targets
    # A_log & dt_bias have custom sharded_weight_loader so MUST NOT enter direct_targets!
    assert "language_model.model.layers.0.linear_attn.A_log" not in plan.direct_targets
    assert "language_model.model.layers.0.linear_attn.dt_bias" not in plan.direct_targets

    gen = torch.Generator().manual_seed(91)
    qkv_w = torch.randn(64, 16, generator=gen, dtype=torch.bfloat16)
    z_w = torch.randn(32, 16, generator=gen, dtype=torch.bfloat16)
    b_w = torch.randn(8, 16, generator=gen, dtype=torch.bfloat16)
    a_w = torch.randn(8, 16, generator=gen, dtype=torch.bfloat16)
    out_w = torch.randn(16, 32, generator=gen, dtype=torch.bfloat16)
    a_log_w = torch.randn(8, generator=gen, dtype=torch.float32)
    dt_bias_w = torch.randn(8, generator=gen, dtype=torch.bfloat16)

    pfx = "model.language_model.layers.0.linear_attn"
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    _write_safetensors(
        full_dir / "full.safetensors",
        {
            f"{pfx}.in_proj_qkv.weight": qkv_w,
            f"{pfx}.in_proj_z.weight": z_w,
            f"{pfx}.in_proj_b.weight": b_w,
            f"{pfx}.in_proj_a.weight": a_w,
            f"{pfx}.out_proj.weight": out_w,
            f"{pfx}.A_log": a_log_w,
            f"{pfx}.dt_bias": dt_bias_w,
        },
    )

    fb_seen = []

    def _fake_fb(vllm_config, m, weights_iter, *args, **kwargs):
        for name, t in weights_iter:
            fb_seen.append(name)
            if name.endswith(".A_log"):
                la.A_log.weight_loader(la.A_log, t)
            elif name.endswith(".dt_bias"):
                la.dt_bias.weight_loader(la.dt_bias, t)

    with (
        _stub_inplace_reload(_fake_fb),
        patch(
            "vllm_torchtpu.model_loader_patches.flush_and_reset_expert_stager",
            return_value=0,
        ),
    ):
        st_full = reload_weights_tpu(None, model, weights_path=str(full_dir))
    assert st_full.n_fallback_tensors == 2
    assert set(fb_seen) == {f"{pfx}.A_log", f"{pfx}.dt_bias"}
    # Rank 1 expected slices: Q[8:16], K[8:16] (16+8:16+16), V[16:32] (32+16:32+32), Z[16:32]
    exp_qkvz = torch.cat(
        [qkv_w[8:16], qkv_w[24:32], qkv_w[48:64], z_w[16:32]], dim=0
    ).T.contiguous()
    assert torch.equal(la.in_proj_qkvz.weight, exp_qkvz)
    assert torch.equal(la.out_proj.weight, out_w[:, 16:32].T.contiguous())
    assert torch.equal(la.A_log, a_log_w[4:8])
    assert torch.equal(la.dt_bias, dt_bias_w[4:8])
    assert getattr(la.in_proj_qkvz, WEIGHT_FLIPPED_ATTR, False)

    # Partial in_proj_qkv-only reload (Socrates Q1!): updates Q/K/V columns in-place,
    # leaves Z columns bit-exact and _tpu_weight_flipped intact!
    qkv_w2 = torch.randn(64, 16, generator=gen, dtype=torch.bfloat16)
    part_dir = tmp_path / "part_qkv"
    part_dir.mkdir()
    _write_safetensors(
        part_dir / "delta.safetensors", {f"{pfx}.in_proj_qkv.weight": qkv_w2}
    )
    st_part = reload_weights_tpu(None, model, weights_path=str(part_dir))
    assert st_part.n_fallback_tensors == 0
    assert getattr(la.in_proj_qkvz, WEIGHT_FLIPPED_ATTR, False)
    exp_qkvz2 = torch.cat(
        [qkv_w2[8:16], qkv_w2[24:32], qkv_w2[48:64], z_w[16:32]], dim=0
    ).T.contiguous()
    assert torch.equal(la.in_proj_qkvz.weight, exp_qkvz2)


def test_multimodal_fallback_touched_prefixes_clears_mapped_flipped_and_refreshes_conv1d(
    tmp_path,
):
    """Fallback touched_prefixes must use mapped norm + packed names and refresh GDN conv1d."""
    class CustomFallbackLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(8, 16, dtype=torch.bfloat16))
            setattr(self, WEIGHT_FLIPPED_ATTR, True)

        def weight_loader(self, param, loaded):
            param.data.copy_(loaded)

    class VllmGatedDeltaNetAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkvz = CustomFallbackLinear()
            self.conv1d = nn.Conv1d(4, 4, kernel_size=2, bias=False)
            self.untouched = ReplicatedLinear(16, 16)
            self.untouched.weight.data = self.untouched.weight.data.T.contiguous()
            setattr(self.untouched, WEIGHT_FLIPPED_ATTR, True)

    class _MMModel(nn.Module):
        packed_modules_mapping = {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"]}

        class _Mapper:
            def apply_list(self, names):
                return [
                    "language_model.model." + n[len("model.language_model.") :]
                    if n.startswith("model.language_model.")
                    else n
                    for n in names
                ]

        hf_to_vllm_mapper = _Mapper()

        def __init__(self):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.model = nn.Module()
            self.language_model.model.layers = nn.ModuleList([nn.Module()])
            self.language_model.model.layers[0].linear_attn = (
                VllmGatedDeltaNetAttention()
            )

    model = _MMModel()
    la = model.language_model.model.layers[0].linear_attn
    seen_flipped_state = {}
    fresh_calls = []

    def _fake_fb(vllm_config, m, weights_iter, *args, **kwargs):
        seen_flipped_state["in_proj_qkvz"] = getattr(
            la.in_proj_qkvz, WEIGHT_FLIPPED_ATTR, False
        )
        seen_flipped_state["untouched"] = getattr(
            la.untouched, WEIGHT_FLIPPED_ATTR, False
        )
        list(weights_iter)
        setattr(la.in_proj_qkvz, WEIGHT_FLIPPED_ATTR, True)

    _write_safetensors(
        tmp_path / "fb.safetensors",
        {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.ones(
                16, 8, dtype=torch.bfloat16
            ),
            "model.language_model.layers.0.linear_attn.conv1d.weight": torch.ones(
                4, 4, 2, dtype=torch.bfloat16
            ),
        },
    )
    import sys, types

    fake_utils = types.ModuleType("vllm_torchtpu.utils")
    fake_utils.fresh_buffer = lambda w: (fresh_calls.append(tuple(w.shape)) or w.clone())
    with (
        _stub_inplace_reload(_fake_fb),
        patch.dict(sys.modules, {"vllm_torchtpu.utils": fake_utils}),
        patch(
            "vllm_torchtpu.model_loader_patches.flush_and_reset_expert_stager",
            return_value=0,
        ),
    ):
        st = reload_weights_tpu(None, model, weights_path=str(tmp_path))
    assert st.n_fallback_tensors == 2
    # Touched packed fallback module MUST have flip cleared; untouched fast module MUST stay flipped!
    assert seen_flipped_state == {"in_proj_qkvz": False, "untouched": True}
    # GDN conv1d MUST have fresh_buffer called using mapped norm prefix!
    assert fresh_calls == [(4, 4, 2)]


def test_ep_multichunk_tpu_kernel_v1_zero_copy_and_slot_union(tmp_path):
    """Multi-chunk .c0/.c1 tpu_kernel_v1 under EP skips non-local chunks and uses zero-copy exact path."""
    # EP=2, global=8, local=4 (rank 1 owns experts [4, 5, 6, 7]), pad_size=0!
    model = _TinyMoEModel(
        tp_rank=0, tp_size=1, use_ep=True, ep_rank=1, ep_size=2, intermediate_size=128
    )
    ckpt = _make_hf_checkpoint(seed=95, intermediate_size=128)
    w13_full = torch.stack(
        [
            torch.cat(
                [
                    ckpt[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"],
                    ckpt[f"model.layers.0.mlp.experts.{e}.up_proj.weight"],
                ],
                dim=0,
            ).T.contiguous()
            for e in range(8)
        ],
        dim=0,
    )
    w2_full = torch.stack(
        [
            ckpt[f"model.layers.0.mlp.experts.{e}.down_proj.weight"].T.contiguous()
            for e in range(8)
        ],
        dim=0,
    )
    # Emit 2 chunks (.c0 = experts 0..3, .c1 = experts 4..7) in separate files!
    for c, (lo, hi) in enumerate([(0, 4), (4, 8)]):
        _write_safetensors(
            tmp_path / f"layer0-c{c}.safetensors",
            {
                f"model.layers.0.mlp.experts.expert_ids.c{c}": torch.arange(
                    lo, hi, dtype=torch.int32
                ),
                f"model.layers.0.mlp.experts.w13_tpu_kn.c{c}": w13_full[lo:hi].contiguous(),
                f"model.layers.0.mlp.experts.w2_tpu_kn.c{c}": w2_full[lo:hi].contiguous(),
            },
            metadata={"vllm_torchtpu_format": "tpu_kernel_v1"},
        )
    st = reload_weights_tpu(None, model, weights_path=str(tmp_path))
    # Chunk c0 (w13 + w2 = 2 tensors) skipped as non-local; c1 updates all 4 local experts!
    assert st.n_skipped_nonlocal == 2
    assert st.n_moe_layers_updated == 1
    assert st.n_moe_experts_updated == 4
    assert torch.equal(model.model.layers[0].mlp.experts.w13_weight, w13_full[4:8])
    assert torch.equal(model.model.layers[0].mlp.experts.w2_weight, w2_full[4:8])


def _encode_sparse_xor_z(
    old_t: torch.Tensor, new_t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode BF16 XOR diff between old_t and new_t as zlib-compressed uint8 tensors."""
    import zlib

    old_i16 = old_t.detach().cpu().contiguous().view(torch.int16).reshape(-1)
    new_i16 = new_t.detach().cpu().contiguous().view(torch.int16).reshape(-1)
    xor_i16 = torch.bitwise_xor(old_i16, new_i16)
    nz = torch.nonzero(xor_i16, as_tuple=False).reshape(-1)
    if nz.numel() == 0:
        return torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.uint8)
    idx_bytes = nz.to(torch.int32).numpy().tobytes()
    val_bytes = xor_i16[nz].to(torch.int16).numpy().tobytes()
    idx_z = torch.frombuffer(bytearray(zlib.compress(idx_bytes, 1)), dtype=torch.uint8)
    val_z = torch.frombuffer(bytearray(zlib.compress(val_bytes, 1)), dtype=torch.uint8)
    return idx_z, val_z


def test_sparse_xor_v1_ep_moe_and_vocab_with_dense_overflow(tmp_path):
    """sparse_xor_v1 updates EP MoE + Vocab bit-exact, skips non-local chunks, and mixes with dense overflow."""
    from vllm_torchtpu.weight_reload import (
        BASE_STEP_ID_META_KEY,
        SPARSE_XOR_FORMAT_V1,
        STEP_ID_META_KEY,
    )

    # EP=2 (rank 1 owns experts [4..7]), vocab TP=2 (rank 1 owns rows [128..255]).
    model = _TinyMoEModel(
        tp_rank=1, tp_size=2, use_ep=True, ep_rank=1, ep_size=2, intermediate_size=256
    )
    moe = model.model.layers[0].mlp.experts
    emb = model.model.embed_tokens
    plan = get_or_build_reload_plan(model)
    assert plan.moe_targets["model.layers.0.mlp.experts"].pad_size == 0
    assert plan.vocab_targets["model.embed_tokens"].tp_rank == 1

    # Keyframe step_0: establish baseline weights via tpu_kernel_v1 + full vocab!
    gen = torch.Generator().manual_seed(101)
    w13_s0 = torch.randn(moe.w13_weight.shape, generator=gen, dtype=torch.bfloat16)
    w2_s0 = torch.randn(moe.w2_weight.shape, generator=gen, dtype=torch.bfloat16)
    emb_full_s0 = torch.randn(
        emb.org_vocab_size, emb.weight.shape[1], generator=gen, dtype=torch.bfloat16
    )
    step0_dir = tmp_path / "step0"
    step0_dir.mkdir()
    _write_safetensors(
        step0_dir / "kf.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c1": torch.arange(4, 8, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_tpu_kn.c1": w13_s0,
            "model.layers.0.mlp.experts.w2_tpu_kn.c1": w2_s0,
            "model.embed_tokens.weight": emb_full_s0,
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: TPU_KERNEL_FORMAT_V1,
            STEP_ID_META_KEY: "step_0",
        },
    )
    reload_weights_tpu(None, model, weights_path=str(step0_dir))
    assert plan.last_step_id == "step_0"
    assert torch.equal(moe.w13_weight, w13_s0)
    si = emb.shard_indices
    assert torch.equal(
        emb.weight[: si.num_org_elements],
        emb_full_s0[si.org_vocab_start_index : si.org_vocab_end_index],
    )
    emb_s0_loc = emb.weight.detach().clone()

    # Step 1: perturb ~10% of w13 & embed_tokens (sparse_xor_v1), and overflow w2 to dense!
    w13_s1 = w13_s0.clone()
    mask_w13 = torch.rand(w13_s1.shape, generator=gen) < 0.10
    w13_s1[mask_w13] = torch.randn(int(mask_w13.sum()), generator=gen, dtype=torch.bfloat16)
    w2_s1 = torch.randn(moe.w2_weight.shape, generator=gen, dtype=torch.bfloat16)
    emb_loc_s1 = emb_s0_loc.clone()
    mask_emb = torch.rand(emb_loc_s1.shape, generator=gen) < 0.08
    emb_loc_s1[mask_emb] = torch.randn(int(mask_emb.sum()), generator=gen, dtype=torch.bfloat16)

    w13_idx_z, w13_val_z = _encode_sparse_xor_z(w13_s0, w13_s1)
    emb_idx_z, emb_val_z = _encode_sparse_xor_z(emb_s0_loc, emb_loc_s1)

    step1_dir = tmp_path / "step1"
    step1_dir.mkdir()
    _write_safetensors(
        step1_dir / "delta.safetensors",
        {
            # Non-local chunk c0 (experts 0..3) + non-local vocab r0: MUST skip in O(1)!
            "model.layers.0.mlp.experts.expert_ids.c0": torch.arange(0, 4, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_xor_idx_z.c0": torch.tensor([1, 2, 3], dtype=torch.uint8),
            "model.layers.0.mlp.experts.w13_xor_val_z.c0": torch.tensor([1, 2, 3], dtype=torch.uint8),
            "model.embed_tokens.xor_idx_z.r0": torch.tensor([9, 9], dtype=torch.uint8),
            "model.embed_tokens.xor_val_z.r0": torch.tensor([9, 9], dtype=torch.uint8),
            # Local chunk c1: w13 is sparse_xor_v1, w2 overflows to dense tpu_kernel_v1!
            "model.layers.0.mlp.experts.expert_ids.c1": torch.arange(4, 8, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_xor_idx_z.c1": w13_idx_z,
            "model.layers.0.mlp.experts.w13_xor_val_z.c1": w13_val_z,
            "model.layers.0.mlp.experts.w2_tpu_kn.c1": w2_s1,
            # Local vocab r1: sparse_xor_v1!
            "model.embed_tokens.xor_idx_z.r1": emb_idx_z,
            "model.embed_tokens.xor_val_z.r1": emb_val_z,
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: SPARSE_XOR_FORMAT_V1,
            BASE_STEP_ID_META_KEY: "step_0",
            STEP_ID_META_KEY: "step_1",
        },
    )
    st1 = reload_weights_tpu(None, model, weights_path=str(step1_dir))
    # Skipped c0 (2) + r0 (2) = 4 non-local tensors (invalid zlib bytes untouched!).
    assert st1.n_skipped_nonlocal == 4
    assert st1.n_moe_layers_updated == 1
    assert st1.n_moe_experts_updated == 4
    assert plan.last_step_id == "step_1"
    assert torch.equal(moe.w13_weight, w13_s1)
    assert torch.equal(moe.w2_weight, w2_s1)
    assert torch.equal(emb.weight, emb_loc_s1)


def test_sparse_xor_v1_base_step_id_mismatch_is_atomic(tmp_path):
    """Mismatched base_step_id or untracked reload must reject delta with zero parameter mutation."""
    from vllm_torchtpu.weight_reload import (
        BASE_STEP_ID_META_KEY,
        SPARSE_XOR_FORMAT_V1,
        STEP_ID_META_KEY,
    )

    model = _TinyMoEModel(
        tp_rank=0, tp_size=1, use_ep=True, ep_rank=0, ep_size=2, intermediate_size=128
    )
    moe = model.model.layers[0].mlp.experts
    norm = model.model.layers[0].input_layernorm

    w13_0 = torch.randn(moe.w13_weight.shape, dtype=torch.bfloat16)
    norm_0 = torch.ones_like(norm.weight)
    kf_dir = tmp_path / "kf"
    kf_dir.mkdir()
    _write_safetensors(
        kf_dir / "kf.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c0": torch.arange(0, 4, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_tpu_kn.c0": w13_0,
            "model.layers.0.input_layernorm.weight": norm_0,
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: TPU_KERNEL_FORMAT_V1,
            STEP_ID_META_KEY: "step_5",
        },
    )
    reload_weights_tpu(None, model, weights_path=str(kf_dir))
    assert get_or_build_reload_plan(model).last_step_id == "step_5"

    # Attempt delta expecting step_4 alongside a dense norm update -> MUST fail atomically!
    w13_bad = w13_0 + 1.0
    idx_z, val_z = _encode_sparse_xor_z(w13_0, w13_bad)
    bad_dir = tmp_path / "bad_delta"
    bad_dir.mkdir()
    _write_safetensors(
        bad_dir / "delta.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c0": torch.arange(0, 4, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_xor_idx_z.c0": idx_z,
            "model.layers.0.mlp.experts.w13_xor_val_z.c0": val_z,
            "model.layers.0.input_layernorm.weight": torch.full_like(norm_0, 9.0),
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: SPARSE_XOR_FORMAT_V1,
            BASE_STEP_ID_META_KEY: "step_4",
            STEP_ID_META_KEY: "step_5",
        },
    )
    with pytest.raises(ValueError, match="base_step_id mismatch"):
        reload_weights_tpu(None, model, weights_path=str(bad_dir))
    assert torch.equal(moe.w13_weight, w13_0)
    assert torch.equal(norm.weight, norm_0)
    assert get_or_build_reload_plan(model).last_step_id == "step_5"

    # An untracked reload (no step_id metadata) must clear last_step_id so a
    # subsequent delta expecting step_5 cannot silently corrupt weights!
    untracked_dir = tmp_path / "untracked"
    untracked_dir.mkdir()
    _write_safetensors(
        untracked_dir / "norm.safetensors",
        {"model.layers.0.input_layernorm.weight": torch.full_like(norm_0, 2.0)},
    )
    reload_weights_tpu(None, model, weights_path=str(untracked_dir))
    assert get_or_build_reload_plan(model).last_step_id is None

    stale_dir = tmp_path / "stale_delta"
    stale_dir.mkdir()
    _write_safetensors(
        stale_dir / "delta.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c0": torch.arange(0, 4, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_xor_idx_z.c0": idx_z,
            "model.layers.0.mlp.experts.w13_xor_val_z.c0": val_z,
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: SPARSE_XOR_FORMAT_V1,
            BASE_STEP_ID_META_KEY: "step_5",
            STEP_ID_META_KEY: "step_6",
        },
    )
    with pytest.raises(ValueError, match="base_step_id mismatch"):
        reload_weights_tpu(None, model, weights_path=str(stale_dir))


def test_sparse_xor_v1_empty_and_uncompressed_delta(tmp_path):
    """Empty (0-nnz) compressed deltas and uncompressed sparse_xor_v1 tensors both apply cleanly."""
    from vllm_torchtpu.weight_reload import (
        BASE_STEP_ID_META_KEY,
        SPARSE_XOR_FORMAT_V1,
        STEP_ID_META_KEY,
    )

    model = _TinyMoEModel(
        tp_rank=0, tp_size=1, use_ep=True, ep_rank=0, ep_size=2, intermediate_size=128
    )
    moe = model.model.layers[0].mlp.experts
    w13_0 = torch.randn(moe.w13_weight.shape, dtype=torch.bfloat16)
    kf_dir = tmp_path / "kf"
    kf_dir.mkdir()
    _write_safetensors(
        kf_dir / "kf.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c0": torch.arange(0, 4, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_tpu_kn.c0": w13_0,
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: TPU_KERNEL_FORMAT_V1,
            STEP_ID_META_KEY: "s0",
        },
    )
    reload_weights_tpu(None, model, weights_path=str(kf_dir))

    # Empty compressed delta (0 changed elements): weights unchanged, step advances s0 -> s1!
    e_idx, e_val = _encode_sparse_xor_z(w13_0, w13_0)
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    _write_safetensors(
        empty_dir / "delta.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c0": torch.arange(0, 4, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_xor_idx_z.c0": e_idx,
            "model.layers.0.mlp.experts.w13_xor_val_z.c0": e_val,
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: SPARSE_XOR_FORMAT_V1,
            BASE_STEP_ID_META_KEY: "s0",
            STEP_ID_META_KEY: "s1",
        },
    )
    reload_weights_tpu(None, model, weights_path=str(empty_dir))
    assert torch.equal(moe.w13_weight, w13_0)
    assert get_or_build_reload_plan(model).last_step_id == "s1"

    # Uncompressed int32/int16 delta: s1 -> s2 bit-exact!
    w13_2 = w13_0.clone()
    flat = w13_2.reshape(-1)
    flat[[0, 7, 123, flat.numel() - 1]] = torch.tensor(
        [1.25, -2.5, 0.0, 42.0], dtype=torch.bfloat16
    )
    old_i16 = w13_0.view(torch.int16).reshape(-1)
    new_i16 = w13_2.view(torch.int16).reshape(-1)
    xor_i16 = torch.bitwise_xor(old_i16, new_i16)
    nz = torch.nonzero(xor_i16, as_tuple=False).reshape(-1)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_safetensors(
        raw_dir / "delta.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c0": torch.arange(0, 4, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_xor_idx.c0": nz.to(torch.int32),
            "model.layers.0.mlp.experts.w13_xor_val.c0": xor_i16[nz].to(torch.int16),
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: SPARSE_XOR_FORMAT_V1,
            BASE_STEP_ID_META_KEY: "s1",
            STEP_ID_META_KEY: "s2",
        },
    )
    reload_weights_tpu(None, model, weights_path=str(raw_dir))
    assert torch.equal(moe.w13_weight, w13_2)
    assert get_or_build_reload_plan(model).last_step_id == "s2"


def test_sparse_xor_v1_mid_apply_failure_poisons_step_id_against_retry(tmp_path):
    """Mid-apply decode failure after MoE XOR must poison last_step_id so retry cannot revert XOR."""
    import zlib

    from vllm_torchtpu.weight_reload import (
        BASE_STEP_ID_META_KEY,
        SPARSE_XOR_FORMAT_V1,
        STEP_ID_META_KEY,
    )

    model = _TinyMoEModel(
        tp_rank=1, tp_size=2, use_ep=True, ep_rank=1, ep_size=2, intermediate_size=256
    )
    moe = model.model.layers[0].mlp.experts
    emb = model.model.embed_tokens
    plan = get_or_build_reload_plan(model)

    gen = torch.Generator().manual_seed(303)
    w13_s0 = torch.randn(moe.w13_weight.shape, generator=gen, dtype=torch.bfloat16)
    emb_full_s0 = torch.randn(
        emb.org_vocab_size, emb.weight.shape[1], generator=gen, dtype=torch.bfloat16
    )
    kf_dir = tmp_path / "kf_s0"
    kf_dir.mkdir()
    _write_safetensors(
        kf_dir / "kf.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c1": torch.arange(4, 8, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_tpu_kn.c1": w13_s0,
            "model.embed_tokens.weight": emb_full_s0,
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: TPU_KERNEL_FORMAT_V1,
            STEP_ID_META_KEY: "step_0",
        },
    )
    reload_weights_tpu(None, model, weights_path=str(kf_dir))
    assert plan.last_step_id == "step_0"
    emb_s0_loc = emb.weight.detach().clone()

    # Construct a valid step_0 -> step_1 delta for both MoE w13 and vocab.
    w13_s1 = w13_s0.clone()
    w13_s1[0, 0, :16] = w13_s1[0, 0, :16] + 1.0
    emb_s1_loc = emb_s0_loc.clone()
    emb_s1_loc[0, :16] = emb_s1_loc[0, :16] - 0.5
    w13_idx_z, w13_val_z = _encode_sparse_xor_z(w13_s0, w13_s1)
    emb_idx_z, emb_val_z = _encode_sparse_xor_z(emb_s0_loc, emb_s1_loc)

    # Corrupt vocab xor_val_z so section 2b mutates MoE w13 BEFORE section 4b raises!
    delta_dir = tmp_path / "delta_s1"
    delta_dir.mkdir()
    _write_safetensors(
        delta_dir / "delta.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c1": torch.arange(4, 8, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_xor_idx_z.c1": w13_idx_z,
            "model.layers.0.mlp.experts.w13_xor_val_z.c1": w13_val_z,
            "model.embed_tokens.xor_idx_z.r1": emb_idx_z,
            "model.embed_tokens.xor_val_z.r1": torch.tensor([0xFF, 0x00, 0xAB], dtype=torch.uint8),
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: SPARSE_XOR_FORMAT_V1,
            BASE_STEP_ID_META_KEY: "step_0",
            STEP_ID_META_KEY: "step_1",
        },
    )
    with pytest.raises(zlib.error):
        reload_weights_tpu(None, model, weights_path=str(delta_dir))

    # MoE w13 was already mutated before vocab decode raised; last_step_id MUST be
    # poisoned (None) so retrying the restored delta cannot re-XOR and corrupt w13!
    assert torch.equal(moe.w13_weight, w13_s1)
    assert plan.last_step_id is None

    # Restore valid payload and retry: MUST reject with base_step_id mismatch!
    _write_safetensors(
        delta_dir / "delta.safetensors",
        {
            "model.layers.0.mlp.experts.expert_ids.c1": torch.arange(4, 8, dtype=torch.int32),
            "model.layers.0.mlp.experts.w13_xor_idx_z.c1": w13_idx_z,
            "model.layers.0.mlp.experts.w13_xor_val_z.c1": w13_val_z,
            "model.embed_tokens.xor_idx_z.r1": emb_idx_z,
            "model.embed_tokens.xor_val_z.r1": emb_val_z,
        },
        metadata={
            TPU_KERNEL_FORMAT_KEY: SPARSE_XOR_FORMAT_V1,
            BASE_STEP_ID_META_KEY: "step_0",
            STEP_ID_META_KEY: "step_1",
        },
    )
    with pytest.raises(ValueError, match="base_step_id mismatch"):
        reload_weights_tpu(None, model, weights_path=str(delta_dir))
    # Retrying must not have reverted w13_weight back to w13_s0!
    assert torch.equal(moe.w13_weight, w13_s1)
    assert plan.last_step_id is None

    # A full keyframe cleanly recovers the chain and re-establishes last_step_id.
    reload_weights_tpu(None, model, weights_path=str(kf_dir))
    assert plan.last_step_id == "step_0"
    assert torch.equal(moe.w13_weight, w13_s0)


def test_sparse_xor_bucketed_scatter_is_exact_with_duplicate_padding():
    """Bucketed scatter lengths stay bounded and padded duplicates stay exact."""
    from vllm_torchtpu.weight_reload import (
        _enqueue_sparse_xor_tpu,
        _sparse_xor_bucket_len,
    )

    assert _sparse_xor_bucket_len(0) == 0
    assert _sparse_xor_bucket_len(1) == 1024
    assert _sparse_xor_bucket_len(1024) == 1024
    assert _sparse_xor_bucket_len(1025) == 1536
    assert _sparse_xor_bucket_len(1536) == 1536
    assert _sparse_xor_bucket_len(1537) == 2048
    lens = {_sparse_xor_bucket_len(n) for n in range(1, 1 << 20, 997)}
    assert len(lens) <= 2 * 20
    for n in (1025, 3000, 70_001, 999_999):
        m = _sparse_xor_bucket_len(n)
        assert n <= m <= (3 * n) // 2 + 1

    gen = torch.Generator().manual_seed(7)
    base = torch.randn(64, 97, generator=gen, dtype=torch.bfloat16)
    target = base.clone()
    flat_t = target.reshape(-1)
    pos = torch.randperm(flat_t.numel(), generator=gen)[:1300].sort().values
    flat_t[pos] = torch.randn(pos.numel(), generator=gen, dtype=torch.bfloat16)
    xor_i16 = torch.bitwise_xor(
        base.view(torch.int16).reshape(-1), target.view(torch.int16).reshape(-1)
    )
    nz = torch.nonzero(xor_i16, as_tuple=False).reshape(-1)
    param = torch.nn.Parameter(base.clone(), requires_grad=False)
    holds: list[torch.Tensor] = []
    assert _enqueue_sparse_xor_tpu(
        param, nz.to(torch.int32), xor_i16[nz].contiguous(), holds
    )
    assert holds[0].numel() == _sparse_xor_bucket_len(nz.numel())
    assert torch.equal(param.data, target)








def test_p64_f2_window_bytes_and_hbm_staging_arena(tmp_path, monkeypatch):
    """Verify 256 MiB default window, env override, and _HbmStagingArena parity."""
    from vllm_torchtpu.weight_reload import (
        _HbmStagingArena,
        _resolve_arena_bytes,
        _resolve_window_bytes,
    )

    monkeypatch.delenv("VLLM_TPU_RELOAD_WINDOW_MB", raising=False)
    monkeypatch.delenv("VLLM_TPU_RELOAD_ARENA_MB", raising=False)
    assert _resolve_window_bytes(None) == 256 << 20
    assert _resolve_arena_bytes() == 0

    monkeypatch.setenv("VLLM_TPU_RELOAD_WINDOW_MB", "512")
    monkeypatch.setenv("VLLM_TPU_RELOAD_ARENA_MB", "1")
    assert _resolve_window_bytes(None) == 512 << 20
    assert _resolve_window_bytes(128 << 20) == 128 << 20
    assert _resolve_arena_bytes() == 1 << 20

    # Exercise _HbmStagingArena wrap-around flushes, oversized fallback, and release.
    flush_calls = []
    arena = _HbmStagingArena(
        torch.device("cpu"),
        arena_bytes=4096,
        flush_fn=lambda: flush_calls.append(1),
    )
    gen = torch.Generator().manual_seed(1234)
    p1 = nn.Parameter(torch.zeros((32, 32), dtype=torch.bfloat16))  # 2048 B
    p2 = nn.Parameter(torch.zeros((32, 32), dtype=torch.bfloat16))  # 2048 B
    p3 = nn.Parameter(torch.zeros((32, 32), dtype=torch.bfloat16))  # 2048 B -> triggers flush!
    p_big = nn.Parameter(torch.zeros((64, 64), dtype=torch.bfloat16))  # 8192 B > arena

    s1 = torch.randn((32, 32), generator=gen, dtype=torch.bfloat16)
    s2 = torch.randn((32, 32), generator=gen, dtype=torch.bfloat16)
    s3 = torch.randn((32, 32), generator=gen, dtype=torch.bfloat16)
    s_big = torch.randn((64, 64), generator=gen, dtype=torch.bfloat16)

    arena.copy_into(p1, s1)
    arena.copy_into(p2, s2)
    assert len(flush_calls) == 0
    arena.copy_into(p3, s3)
    assert len(flush_calls) == 1
    arena.copy_into(p_big, s_big)
    assert len(flush_calls) == 2
    arena.release()
    assert arena._buf is None
    assert arena.cursor == 0

    assert torch.equal(p1.data, s1)
    assert torch.equal(p2.data, s2)
    assert torch.equal(p3.data, s3)
    assert torch.equal(p_big.data, s_big)

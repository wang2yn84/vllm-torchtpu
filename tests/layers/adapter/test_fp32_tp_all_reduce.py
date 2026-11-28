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
"""CPU unit tests for TPU_FP32_TP_ALL_REDUCE across dense TP and MoE combine."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import pytest
import torch
import torch.nn.functional as F
import vllm.model_executor.layers.linear as vllm_linear_mod
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.runner import moe_runner as vllm_moe_runner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
from vllm.platforms import current_platform

import vllm_torchtpu.envs as envs
import vllm_torchtpu.kernels.megablox.gmm_v2 as gmm_v2_mod
import vllm_torchtpu.layers.adapter.fused_moe as fused_moe_mod
import vllm_torchtpu.layers.adapter.linear as tpu_linear_mod
import vllm_torchtpu.layers.adapter.moe_routing as moe_routing_mod
import vllm_torchtpu.layers.adapter.pipelined_fused_moe as pipe_mod
import vllm_torchtpu.layers.adapter.quantization.fp8 as fp8_mod
import vllm_torchtpu.layers.core.fused_moe_gmm as core_gmm_mod
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.layers.adapter.fused_moe_ep import FUSED_MOE_EP_OP_ATTR
from vllm_torchtpu.layers.adapter.linear import TpuRowParallelLinear
from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import pipelined_fused_moe_gmm
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8Config,
    VllmFp8LinearMethodTPU,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
    VllmUnquantizedLinearMethod,
)


def _make_unquant_row_layer(
    tp_rank: int,
    tp_size: int,
    w_nmajor: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    skip_bias_add: bool = False,
    reduce_results: bool = True,
    return_bias: bool = True,
    input_is_parallel: bool = True,
    keep_vllm_layout: bool = False,
) -> TpuRowParallelLinear:
    layer = TpuRowParallelLinear.__new__(TpuRowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.tp_rank = tp_rank
    layer.tp_size = tp_size
    layer.input_is_parallel = input_is_parallel
    layer.skip_bias_add = skip_bias_add
    layer.reduce_results = reduce_results
    layer.return_bias = return_bias
    layer.register_parameter(
        "weight", torch.nn.Parameter(w_nmajor.clone(), requires_grad=False)
    )
    bias_param = (
        torch.nn.Parameter(bias.clone(), requires_grad=False)
        if bias is not None
        else None
    )
    layer.register_parameter("bias", bias_param)
    if keep_vllm_layout:
        setattr(layer, KEEP_VLLM_LAYOUT_ATTR, True)
    method = VllmUnquantizedLinearMethod()
    method.process_weights_after_loading(layer)
    layer.quant_method = method
    return layer


def _run_simulated_tp(monkeypatch, layers, inputs):
    captured_dtypes: list[torch.dtype] = []
    partials: list[torch.Tensor] = []

    def capture_ar(tensor: torch.Tensor) -> torch.Tensor:
        captured_dtypes.append(tensor.dtype)
        partials.append(tensor.clone())
        return tensor

    for mod in (vllm_linear_mod, tpu_linear_mod):
        monkeypatch.setattr(mod, "tensor_model_parallel_all_reduce", capture_ar)
    first_pass = [layer(inp) for layer, inp in zip(layers, inputs, strict=True)]
    if not partials:
        return first_pass, captured_dtypes

    reduced = torch.stack(partials, dim=0).sum(dim=0)
    for mod in (vllm_linear_mod, tpu_linear_mod):
        monkeypatch.setattr(
            mod, "tensor_model_parallel_all_reduce", lambda _t: reduced.clone()
        )
    outputs = [layer(inp) for layer, inp in zip(layers, inputs, strict=True)]
    return outputs, captured_dtypes


def _assert_linear_outputs(
    outputs,
    expected_tensor: torch.Tensor,
    expected_bias: torch.Tensor | None,
) -> None:
    for item in outputs:
        out, out_bias = item if isinstance(item, tuple) else (item, None)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, expected_tensor)
        if expected_bias is None:
            assert out_bias is None
        else:
            assert out_bias is not None
            assert torch.equal(out_bias, expected_bias)


def _cpu_gmm_v2(
    lhs,
    rhs,
    group_sizes,
    rhs_scale=None,
    rhs_bias=None,
    group_offset=0,
    zero_initialize=False,
    fuse_act=None,
    preferred_element_type=None,
    maybe_quantize_lhs=True,
    rhs_quant_dtype=None,
):
    del rhs_scale, rhs_bias, group_offset, zero_initialize
    del maybe_quantize_lhs, rhs_quant_dtype
    out_dtype = preferred_element_type or lhs.dtype
    ends = jnp.cumsum(group_sizes)
    rows_idx = jnp.arange(lhs.shape[0])
    expert_ids = jnp.clip(
        jnp.sum(rows_idx[:, None] >= ends[None, :], axis=-1),
        0,
        rhs.shape[0] - 1,
    )
    proj = jnp.einsum(
        "mk,mkn->mn", lhs, rhs[expert_ids], preferred_element_type=jnp.float32
    )
    if fuse_act == "silu":
        half = proj.shape[-1] // 2
        proj = jax.nn.silu(proj[:, :half]) * proj[:, half:]
    valid = (rows_idx < ends[-1])[:, None]
    return jnp.where(valid, proj.astype(out_dtype), jnp.zeros(1, dtype=out_dtype))


def _cpu_gmm_wrapper(
    lhs,
    rhs,
    rhs_scale,
    rhs_bias,
    group_sizes,
    group_offset,
    zero_initialize=False,
    fuse_act=None,
    preferred_element_type=None,
    rhs_quant_dtype=None,
):
    del rhs_scale, rhs_bias, group_offset, zero_initialize, rhs_quant_dtype
    return _cpu_gmm_v2(
        lhs,
        rhs,
        group_sizes,
        fuse_act=fuse_act,
        preferred_element_type=preferred_element_type,
    )


def _simple_route(layer, x, router_logits, topk_weights_float32=False, **kw):
    del x, kw
    k = layer.moe_config.experts_per_token
    probs = torch.softmax(router_logits.float(), dim=-1)
    vals, ids = torch.topk(probs, k=k, dim=-1)
    vals = vals / vals.sum(dim=-1, keepdim=True)
    w_dtype = torch.float32 if topk_weights_float32 else torch.bfloat16
    return vals.to(w_dtype), ids.to(torch.int32)


def test_env_default_and_validation():
    assert envs.TPU_FP32_TP_ALL_REDUCE is False
    with (
        patch.dict(os.environ, {"TPU_FP32_TP_ALL_REDUCE": "invalid"}),
        pytest.raises(ValueError, match="TPU_FP32_TP_ALL_REDUCE"),
    ):
        _ = envs.TPU_FP32_TP_ALL_REDUCE


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("skip_bias_add", [False, True])
@pytest.mark.parametrize("return_bias", [False, True])
def test_unquantized_row_parallel_flag_off_and_on(
    monkeypatch, tp_size, has_bias, skip_bias_add, return_bias
):
    rng = torch.Generator().manual_seed(42 + tp_size)
    tokens, out_f, shard_in = 5, 16, 32
    in_f = shard_in * tp_size
    x = torch.randn(tokens, in_f, generator=rng, dtype=torch.bfloat16)
    w = torch.randn(out_f, in_f, generator=rng, dtype=torch.bfloat16)
    bias = (
        torch.randn(out_f, generator=rng, dtype=torch.bfloat16) if has_bias else None
    )

    x_shards = list(x.chunk(tp_size, dim=-1))
    w_shards = list(w.chunk(tp_size, dim=-1))
    layers = [
        _make_unquant_row_layer(
            r,
            tp_size,
            w_shards[r],
            bias=bias,
            skip_bias_add=skip_bias_add,
            return_bias=return_bias,
        )
        for r in range(tp_size)
    ]
    want_bias = bias if (return_bias and skip_bias_add and bias is not None) else None
    add_bias = bias is not None and not skip_bias_add

    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", "0")
    off_outs, off_ar_dtypes = _run_simulated_tp(monkeypatch, layers, x_shards)
    assert all(dt == torch.bfloat16 for dt in off_ar_dtypes)
    stock_sum = torch.stack(
        [F.linear(x_shards[r], w_shards[r]) for r in range(tp_size)], dim=0
    ).sum(dim=0)
    stock_expected = stock_sum + bias if add_bias else stock_sum
    _assert_linear_outputs(off_outs, stock_expected, want_bias)

    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", "1")
    on_outs, on_ar_dtypes = _run_simulated_tp(monkeypatch, layers, x_shards)
    assert len(on_ar_dtypes) == tp_size
    assert all(dt == torch.float32 for dt in on_ar_dtypes)
    fp32_sum = torch.stack(
        [F.linear(x_shards[r].float(), w_shards[r].float()) for r in range(tp_size)],
        dim=0,
    ).sum(dim=0)
    if add_bias:
        fp32_sum = fp32_sum + bias.float()
    fp32_expected = fp32_sum.to(torch.bfloat16)

    assert not torch.equal(fp32_expected, stock_expected)
    _assert_linear_outputs(on_outs, fp32_expected, want_bias)


def test_unquantized_keep_vllm_layout_and_split_input(monkeypatch):
    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", "1")
    rng = torch.Generator().manual_seed(7)
    tp_size = 4
    x = torch.randn(3, 16, generator=rng, dtype=torch.bfloat16)
    w = torch.randn(8, 16, generator=rng, dtype=torch.bfloat16)
    w_shards = list(w.chunk(tp_size, dim=-1))
    layers = [
        _make_unquant_row_layer(
            r,
            tp_size,
            w_shards[r],
            input_is_parallel=False,
            return_bias=False,
            keep_vllm_layout=True,
        )
        for r in range(tp_size)
    ]
    outs, ar_dtypes = _run_simulated_tp(monkeypatch, layers, [x] * tp_size)
    assert all(dt == torch.float32 for dt in ar_dtypes)
    expected = F.linear(x.float(), w.float()).to(torch.bfloat16)
    for out in outs:
        assert torch.equal(out, expected)


def test_tp1_delegates_without_fp32_all_reduce(monkeypatch):
    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", "1")
    rng = torch.Generator().manual_seed(11)
    x = torch.randn(4, 16, generator=rng, dtype=torch.bfloat16)
    w = torch.randn(8, 16, generator=rng, dtype=torch.bfloat16)
    layer = _make_unquant_row_layer(0, 1, w, return_bias=False)
    outs, ar_dtypes = _run_simulated_tp(monkeypatch, [layer], [x])
    assert ar_dtypes == []
    assert outs[0].dtype == torch.bfloat16
    assert torch.equal(outs[0], F.linear(x, w))


def _build_fp8_tp_layer(
    rank: int,
    tp_size: int,
    w_fp8: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    fp8_cfg: VllmFp8Config,
) -> TpuRowParallelLinear:
    layer = TpuRowParallelLinear.__new__(TpuRowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.tp_rank = rank
    layer.tp_size = tp_size
    layer.input_is_parallel = True
    layer.skip_bias_add = False
    layer.reduce_results = True
    layer.return_bias = False
    layer.register_parameter("weight", torch.nn.Parameter(w_fp8, requires_grad=False))
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(scale, requires_grad=False)
    )
    layer.register_parameter(
        "bias", torch.nn.Parameter(bias.clone(), requires_grad=False)
    )
    layer.quant_method = VllmFp8LinearMethodTPU(fp8_cfg)
    return layer


def test_fp8_quantized_guard_calls_quant_method_apply_once_and_reduces_fp32(
    monkeypatch,
):
    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", "1")
    rng = torch.Generator().manual_seed(99)
    tp_size = 4
    tokens, out_f, shard_in = 4, 16, 16
    x_shards = [
        torch.randn(tokens, shard_in, generator=rng, dtype=torch.bfloat16)
        for _ in range(tp_size)
    ]
    w_fp8_shards = [
        torch.randn(shard_in, out_f, generator=rng, dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        for _ in range(tp_size)
    ]
    scales = [
        torch.linspace(0.5, 1.5, out_f, dtype=torch.float32) for _ in range(tp_size)
    ]
    bias = torch.randn(out_f, generator=rng, dtype=torch.bfloat16)
    fp8_cfg = VllmFp8Config(
        is_checkpoint_fp8_serialized=True, activation_scheme="dynamic"
    )
    qm_calls: list[tuple[int, torch.dtype]] = []

    def fake_quantized_matmul(x, w_q, w_s, w8a16_max_rows=0):
        del w8a16_max_rows
        qm_calls.append((w_s.shape[0], w_q.dtype))
        return ((x.to(torch.float32) @ w_q.to(torch.float32)) * w_s).to(torch.bfloat16)

    monkeypatch.setattr(fp8_mod, "quantized_matmul", fake_quantized_matmul)
    layers = [
        _build_fp8_tp_layer(r, tp_size, w_fp8_shards[r], scales[r], bias, fp8_cfg)
        for r in range(tp_size)
    ]

    monkeypatch.setattr(tpu_linear_mod, "tensor_model_parallel_all_reduce", lambda t: t)
    single_rank_out = layers[0](x_shards[0])
    assert single_rank_out.dtype == torch.bfloat16
    assert qm_calls == [(out_f, torch.float8_e4m3fn)]

    qm_calls.clear()
    outs, ar_dtypes = _run_simulated_tp(monkeypatch, layers, x_shards)
    assert len(qm_calls) == 2 * tp_size
    assert all(dt == torch.float32 for dt in ar_dtypes)

    expected_partials = [
        ((x_shards[r].float() @ w_fp8_shards[r].float()) * scales[r])
        .to(torch.bfloat16)
        .to(torch.float32)
        for r in range(tp_size)
    ]
    expected = (
        torch.stack(expected_partials, dim=0).sum(dim=0) + bias.float()
    ).to(torch.bfloat16)
    for out in outs:
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, expected)


def test_weight_scale_attribute_blocks_apply_fp32(monkeypatch):
    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", "1")
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    w = torch.ones(4, 8, dtype=torch.bfloat16)
    layer = _make_unquant_row_layer(0, 2, w, return_bias=False)
    layer.weight_scale = torch.nn.Parameter(
        torch.full((4,), 2.0, dtype=torch.float32), requires_grad=False
    )
    apply_calls = []

    def spy_apply(lyr, inp, bias_):
        apply_calls.append((inp.dtype, bias_))
        return (inp @ lyr.weight) * lyr.weight_scale.to(inp.dtype)

    monkeypatch.setattr(layer.quant_method, "apply", spy_apply)
    monkeypatch.setattr(
        layer.quant_method,
        "apply_fp32",
        lambda *_a, **_k: pytest.fail(
            "apply_fp32 must not run when weight_scale exists"
        ),
    )
    monkeypatch.setattr(tpu_linear_mod, "tensor_model_parallel_all_reduce", lambda t: t)
    out = layer(x)
    assert len(apply_calls) == 1
    assert out.dtype == torch.bfloat16


def test_non_moe_unreduced_row_parallel_preserves_bfloat16(monkeypatch):
    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", "1")
    rng = torch.Generator().manual_seed(13)
    x = torch.randn(4, 16, generator=rng, dtype=torch.bfloat16)
    w = torch.randn(8, 16, generator=rng, dtype=torch.bfloat16)
    layer = _make_unquant_row_layer(0, 4, w, reduce_results=False, return_bias=False)
    assert layer._tpu_fp32_unreduced_pred is None
    out = layer(x)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, F.linear(x, w))


class _SharedMLP(torch.nn.Module):
    def __init__(
        self,
        w_gate_up: torch.Tensor,
        w_down: torch.Tensor,
        tp_rank: int,
        tp_size: int,
        gate_weight: torch.Tensor | None = None,
    ):
        super().__init__()
        self.w_gate_up = torch.nn.Parameter(w_gate_up, requires_grad=False)
        self.down_proj = _make_unquant_row_layer(
            tp_rank,
            tp_size,
            w_down,
            reduce_results=False,
            return_bias=True,
        )
        self.gate_weight = gate_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = F.linear(x, self.w_gate_up)
        half = gate_up.shape[-1] // 2
        act = F.silu(gate_up[..., :half].float()).to(x.dtype) * gate_up[..., half:]
        out, _ = self.down_proj(act)
        if self.gate_weight is not None:
            out = torch.sigmoid(F.linear(x, self.gate_weight)) * out
        return out


def _make_moe_tp_rank(
    monkeypatch,
    rank: int,
    tp_size: int,
    w13_shard: torch.Tensor,
    w2_shard: torch.Tensor,
    shared_mlp: _SharedMLP | None,
):
    moe_parallel_config = SimpleNamespace(
        tp_size=tp_size,
        ep_size=1,
        dp_size=1,
        pcp_size=1,
        sp_size=1,
        use_ep=False,
        is_sequence_parallel=False,
        use_all2all_kernels=False,
        use_fi_nvl_two_sided_kernels=False,
        enable_eplb=False,
        all2all_backend="allgather_reducescatter",
    )
    moe_config = SimpleNamespace(
        experts_per_token=2,
        hidden_dim=w2_shard.shape[1],
        hidden_dim_unpadded=w2_shard.shape[1],
        in_dtype=torch.bfloat16,
        has_bias=False,
        tp_size=tp_size,
        ep_size=1,
        dp_size=1,
        pcp_size=1,
        sp_size=1,
        use_ep=False,
        is_sequence_parallel=False,
        skip_final_all_reduce=False,
        moe_parallel_config=moe_parallel_config,
    )

    routed = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(routed)
    routed.moe_config = moe_config
    routed.activation = "silu"
    routed.scoring_func = "softmax"
    routed.renormalize = True
    routed.use_grouped_topk = False
    routed.num_expert_group = 1
    routed.topk_group = 1
    routed.e_score_correction_bias = None
    routed.custom_routing_function = None
    routed.routed_scaling_factor = 1.0
    routed.capture_fn = None
    routed.w13_weight = torch.nn.Parameter(w13_shard.clone(), requires_grad=False)
    routed.w2_weight = torch.nn.Parameter(w2_shard.clone(), requires_grad=False)

    monkeypatch.setattr(fused_moe_mod.envs, "USE_MOE_SPARSE_CORE", False, raising=False)
    monkeypatch.setattr(current_platform, "is_out_of_tree", lambda: True)
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: False)
    monkeypatch.setattr(
        vllm_moe_runner,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=None, all_moe_layers=None),
    )
    fake_cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(
            custom_ops=["all"],
            enabled_custom_ops=set(),
            disabled_custom_ops=set(),
            backend="eager",
        )
    )
    with set_current_vllm_config(fake_cfg):
        method = VllmUnquantizedFusedMoEMethod(moe_config)
    routed.quant_method = method

    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.layer_name = f"model.layers.0.mlp.experts.r{rank}"
    runner.moe_config = moe_config
    runner.router = None
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.routed_scaling_factor = 1.0
    runner.gate = None
    runner.shared_expert_gate = None
    runner.routed_experts = routed
    runner.enable_dbo = False
    runner._fse_fuse_gate = False
    runner._combined_gate_weight = None
    runner._shared_experts = (
        SharedExperts(
            shared_mlp,
            moe_config=moe_config,
            enable_dbo=False,
            mk_can_overlap_shared_experts=lambda: False,
        )
        if shared_mlp is not None
        else None
    )
    runner._take_over_moe_quant_config_init()
    runner._wire_fp32_tp_all_reduce()
    runner._forward_entry = (
        lambda hs, rl, sei, iids, _ln, _hdu, _r=runner: _r._forward_impl(
            hs, rl, sei, iids
        )
    )
    method.process_weights_after_loading(routed)
    return runner


def _run_moe_tp_pass(monkeypatch, runners, x, router_logits, flag_value: str):
    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", flag_value)
    ar_dtypes: list[torch.dtype] = []
    partials: list[torch.Tensor] = []

    def capture_ar(tensor: torch.Tensor) -> torch.Tensor:
        ar_dtypes.append(tensor.dtype)
        partials.append(tensor.clone())
        return tensor

    monkeypatch.setattr(vllm_moe_runner, "tensor_model_parallel_all_reduce", capture_ar)
    for runner in runners:
        _ = runner(x, router_logits)
    reduced = torch.stack(partials, dim=0).sum(dim=0)
    monkeypatch.setattr(
        vllm_moe_runner,
        "tensor_model_parallel_all_reduce",
        lambda _t: reduced.clone(),
    )
    outs = [runner(x, router_logits) for runner in runners]
    return outs, ar_dtypes, partials


@pytest.mark.parametrize("with_shared_experts", [False, True])
def test_moe_runner_fp32_tp_all_reduce_routed_and_shared(
    monkeypatch, with_shared_experts
):
    monkeypatch.setattr(gmm_v2_mod, "gmm_v2", _cpu_gmm_v2)
    monkeypatch.setattr(core_gmm_mod, "gmm_wrapper", _cpu_gmm_wrapper)
    monkeypatch.setattr(moe_routing_mod, "route", _simple_route)
    fused_moe_mod._fused_moe_kernel_cache.clear()

    rng = torch.Generator().manual_seed(2026)
    tp_size = 4
    tokens, experts, hidden, inter_per_rank = 6, 4, 32, 128
    x = torch.randn(tokens, hidden, generator=rng, dtype=torch.bfloat16)
    router_logits = torch.randn(tokens, experts, generator=rng, dtype=torch.bfloat16)

    w13_shards = [
        torch.randn(
            experts, 2 * inter_per_rank, hidden, generator=rng, dtype=torch.bfloat16
        )
        for _ in range(tp_size)
    ]
    w2_shards = [
        torch.randn(
            experts, hidden, inter_per_rank, generator=rng, dtype=torch.bfloat16
        )
        for _ in range(tp_size)
    ]
    shared_gate = torch.randn(1, hidden, generator=rng, dtype=torch.bfloat16)
    shared_mlps = [
        _SharedMLP(
            torch.randn(
                2 * inter_per_rank, hidden, generator=rng, dtype=torch.bfloat16
            ),
            torch.randn(hidden, inter_per_rank, generator=rng, dtype=torch.bfloat16),
            r,
            tp_size,
            gate_weight=shared_gate,
        )
        if with_shared_experts
        else None
        for r in range(tp_size)
    ]
    runners = [
        _make_moe_tp_rank(
            monkeypatch, r, tp_size, w13_shards[r], w2_shards[r], shared_mlps[r]
        )
        for r in range(tp_size)
    ]

    off_outs, off_ar_dtypes, _ = _run_moe_tp_pass(
        monkeypatch, runners, x, router_logits, "0"
    )
    assert all(dt == torch.bfloat16 for dt in off_ar_dtypes)
    assert all(o.dtype == torch.bfloat16 for o in off_outs)

    on_outs, on_ar_dtypes, on_partials = _run_moe_tp_pass(
        monkeypatch, runners, x, router_logits, "1"
    )
    assert all(dt == torch.float32 for dt in on_ar_dtypes)
    assert all(o.dtype == torch.bfloat16 for o in on_outs)

    expected_fp32_reduced = (
        torch.stack(on_partials, dim=0).sum(dim=0).to(torch.bfloat16)
    )
    for out in on_outs:
        assert torch.equal(out, expected_fp32_reduced)
    assert not torch.equal(on_outs[0], off_outs[0])


def test_pipelined_fused_moe_forwards_output_float32(monkeypatch):
    seen_flags: list[bool] = []

    def spy_gmm(**kwargs):
        seen_flags.append(kwargs["output_float32"])
        hs = kwargs["hidden_states"]
        return hs.float() if kwargs["output_float32"] else hs

    monkeypatch.setattr(pipe_mod, "fused_moe_gmm", spy_gmm)
    monkeypatch.setattr(pipe_mod, "_get_moe_collective_group", lambda: (None, "DP"))

    hs = torch.ones(2, 8, dtype=torch.bfloat16)
    w = torch.ones(2, 8, 8, dtype=torch.bfloat16)
    tw = torch.ones(2, 1, dtype=torch.bfloat16)
    ti = torch.zeros(2, 1, dtype=torch.int32)
    out = pipelined_fused_moe_gmm(
        hidden_states=hs,
        w1=w,
        w2=w,
        w1_scale=None,
        w2_scale=None,
        w1_bias=None,
        w2_bias=None,
        topk_weights=tw,
        topk_ids=ti,
        experts_start=None,
        topk=1,
        activation="silu",
        output_float32=True,
    )
    assert seen_flags == [True]
    assert out.dtype == torch.float32


def test_moe_runner_exclusion_guards(monkeypatch):
    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", "1")

    def make_runner(**cfg_overrides):
        cfg_dict = dict(
            tp_size=4,
            ep_size=1,
            dp_size=1,
            pcp_size=1,
            is_sequence_parallel=False,
            skip_final_all_reduce=False,
            in_dtype=torch.bfloat16,
        )
        cfg_dict.update(cfg_overrides)
        qm = SimpleNamespace(moe_kernel=None)
        runner = VllmMoERunner.__new__(VllmMoERunner)
        torch.nn.Module.__init__(runner)
        runner.moe_config = SimpleNamespace(**cfg_dict)
        runner.routed_experts = SimpleNamespace(quant_method=qm)
        runner.routed_output_transform = None
        runner._shared_experts = None
        runner._wire_fp32_tp_all_reduce()
        return runner

    base = make_runner()
    assert base._fp32_tp_all_reduce_enabled() is True
    assert make_runner(tp_size=1)._fp32_tp_all_reduce_enabled() is False
    assert make_runner(is_sequence_parallel=True)._fp32_tp_all_reduce_enabled() is False
    assert (
        make_runner(skip_final_all_reduce=True)._fp32_tp_all_reduce_enabled() is False
    )
    assert make_runner(dp_size=2)._fp32_tp_all_reduce_enabled() is False
    assert make_runner(pcp_size=2)._fp32_tp_all_reduce_enabled() is False

    with_xform = make_runner()
    with_xform.routed_output_transform = torch.nn.Identity()
    assert with_xform._fp32_tp_all_reduce_enabled() is False

    armed = make_runner()
    setattr(armed.routed_experts.quant_method, FUSED_MOE_EP_OP_ATTR, "op")
    with patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", True):
        assert armed._fp32_tp_all_reduce_enabled() is False

    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 128):
        assert base._fp32_tp_all_reduce_enabled() is False

    with patch.object(envs, "TPU_MOE_FP8_ALL_GATHER", True):
        assert base._fp32_tp_all_reduce_enabled() is False


def test_torch_compile_fullgraph_linear_and_fake_moe(monkeypatch):
    monkeypatch.setenv("TPU_FP32_TP_ALL_REDUCE", "1")
    torch._dynamo.reset()

    rng = torch.Generator().manual_seed(55)
    x = torch.randn(4, 16, generator=rng, dtype=torch.bfloat16)
    w = torch.randn(8, 16, generator=rng, dtype=torch.bfloat16)
    bias = torch.randn(8, generator=rng, dtype=torch.bfloat16)
    layer = _make_unquant_row_layer(0, 4, w, bias=bias, return_bias=False)

    ar_dtypes: list[torch.dtype] = []

    def fake_ar(t: torch.Tensor) -> torch.Tensor:
        ar_dtypes.append(t.dtype)
        return t * 2.0

    monkeypatch.setattr(tpu_linear_mod, "tensor_model_parallel_all_reduce", fake_ar)
    compiled_linear = torch.compile(layer.forward, backend="eager", fullgraph=True)
    out = compiled_linear(x)
    assert out.dtype == torch.bfloat16
    assert ar_dtypes == [torch.float32]
    expected = (F.linear(x.float(), w.float()) * 2.0 + bias.float()).to(torch.bfloat16)
    assert torch.equal(out, expected)

    registered_fakes = {}

    def capture_jax_op(name, fn, **kwargs):
        del fn, kwargs
        return SimpleNamespace(
            register_fake=lambda f: registered_fakes.setdefault(name, f)
        )

    monkeypatch.setattr(fused_moe_mod.pallas, "jax_op", capture_jax_op)
    op_bf16 = fused_moe_mod._build_fused_moe_custom_op(
        topk=2,
        activation="silu",
        use_ep=False,
        skip_padded_tokens=False,
        output_float32=False,
    )
    op_fp32 = fused_moe_mod._build_fused_moe_custom_op(
        topk=2,
        activation="silu",
        use_ep=False,
        skip_padded_tokens=False,
        output_float32=True,
    )
    assert op_bf16 is not op_fp32
    fakes = list(registered_fakes.values())
    assert fakes[0](x).dtype == torch.bfloat16
    assert fakes[1](x).dtype == torch.float32


def test_compile_cache_hash_and_runtime_key_paths():
    assert "vllm_torchtpu/layers/adapter/linear.py" in (
        tpu_compiler._RUNTIME_CACHE_KEY_PATHS
    )
    source_root = Path(tpu_compiler.__file__).resolve().parents[2]
    hashed_relpaths = {
        p.relative_to(source_root).as_posix()
        for p in tpu_compiler._iter_runtime_cache_key_files(source_root)
    }
    assert "vllm_torchtpu/layers/adapter/linear.py" in hashed_relpaths

    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.9,
            num_gpu_blocks=1024,
            num_gpu_blocks_override=None,
            mamba_cache_mode="none",
            mamba_block_size=3072,
            prefix_match_unit=None,
        ),
        model_config=SimpleNamespace(
            max_model_len=4096, architecture="Qwen3_5MoeForCausalLM"
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=16),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        speculative_config=None,
    )
    versions = {"torch-tpu": "1", "jax": "1", "jaxlib": "1", "libtpu": "1"}
    with (
        patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ),
        patch(
            "vllm_torchtpu.compilation.tpu_compiler.importlib_metadata.version",
            side_effect=versions.get,
        ),
        patch(
            "vllm_torchtpu.tpu_info.get_libtpu_cache_key",
            return_value="libtpu-test",
        ),
    ):
        with patch.dict(os.environ, {"TPU_FP32_TP_ALL_REDUCE": "0"}):
            h_off = tpu_compiler.compute_tpu_compilation_hash(cfg)
        with patch.dict(os.environ, {"TPU_FP32_TP_ALL_REDUCE": "1"}):
            h_on = tpu_compiler.compute_tpu_compilation_hash(cfg)
    assert h_off != h_on

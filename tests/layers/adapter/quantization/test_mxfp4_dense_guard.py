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
"""CPU unit tests for the TPU MXFP4 dense-model fail-closed guard."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase

from vllm_torchtpu.layers.adapter.quantization import validate_tpu_quantization
from vllm_torchtpu.layers.adapter.quantization.deepseek_v4_fp8 import (
    VllmDeepseekV4Fp8Config,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
from vllm_torchtpu.layers.adapter.quantization.mxfp4 import (
    VllmDeepseekV4Mxfp4MoEMethod,
    VllmMxfp4Config,
    VllmMxfp4MoEMethod,
    validate_mxfp4_quantization,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
    VllmUnquantizedLinearMethod,
)


def _bare_linear(quant_config: VllmMxfp4Config, prefix: str) -> LinearBase:
    """Create a bare LinearBase with quant_method resolved by quant_config."""
    layer = LinearBase.__new__(LinearBase)
    torch.nn.Module.__init__(layer)
    layer.input_size = 64
    layer.output_size = 32
    layer.quant_method = quant_config.get_quant_method(layer, prefix=prefix)
    return layer


def _bare_routed_experts(
    method_cls: type[VllmMxfp4MoEMethod] = VllmMxfp4MoEMethod,
) -> RoutedExperts:
    """Create a bare RoutedExperts with an MXFP4 MoE quant_method attached."""
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.quant_method = method_cls.__new__(method_cls)
    return layer


def _dense_model(quant_config: VllmMxfp4Config) -> torch.nn.Module:
    model = torch.nn.Module()
    model.qkv_proj = _bare_linear(quant_config, "model.layers.0.self_attn.qkv_proj")
    model.o_proj = _bare_linear(quant_config, "model.layers.0.self_attn.o_proj")
    model.down_proj = _bare_linear(quant_config, "model.layers.0.mlp.down_proj")
    return model


def _moe_model(
    quant_config: VllmMxfp4Config,
    method_cls: type[VllmMxfp4MoEMethod] = VllmMxfp4MoEMethod,
) -> torch.nn.Module:
    model = _dense_model(quant_config)
    model.experts = _bare_routed_experts(method_cls)
    return model


class TestMxfp4DenseGuard:
    def test_dense_model_fails_closed(self):
        cfg = VllmMxfp4Config.from_config({})
        model = _dense_model(cfg)
        assert isinstance(model.qkv_proj.quant_method, VllmUnquantizedLinearMethod)

        with pytest.raises(
            ValueError,
            match=r"0 MoE layers were quantized \(3 LinearBase layers fell back",
        ):
            validate_mxfp4_quantization(model, cfg)

    def test_empty_model_fails_closed(self):
        cfg = VllmMxfp4Config.from_config({})
        with pytest.raises(ValueError, match="0 MoE layers were quantized"):
            validate_mxfp4_quantization(torch.nn.Module(), cfg)

    @pytest.mark.parametrize(
        "method_cls",
        [VllmMxfp4MoEMethod, VllmDeepseekV4Mxfp4MoEMethod],
    )
    def test_moe_model_passes_and_preserves_unquantized_linear_fallback(
        self, method_cls
    ):
        cfg = VllmMxfp4Config.from_config({})
        model = _moe_model(cfg, method_cls=method_cls)
        assert isinstance(model.qkv_proj.quant_method, VllmUnquantizedLinearMethod)
        validate_mxfp4_quantization(model, cfg)

    @pytest.mark.parametrize(
        "config",
        [
            None,
            VllmUnquantizedConfig.from_config({}),
            VllmFp8Config.from_config(
                {"quant_method": "fp8", "activation_scheme": "dynamic"}
            ),
            VllmDeepseekV4Fp8Config.from_config(
                {"quant_method": "fp8", "activation_scheme": "dynamic"}
            ),
        ],
    )
    def test_non_mxfp4_configs_are_no_op(self, config):
        mxfp4_cfg = VllmMxfp4Config.from_config({})
        dense = _dense_model(mxfp4_cfg)
        validate_mxfp4_quantization(dense, config)

    def test_pp_hybrid_dense_stage_zero_passes_when_other_stage_has_moe(
        self, monkeypatch
    ):
        from vllm.distributed import parallel_state

        cfg = VllmMxfp4Config.from_config({})
        stage0_dense = _dense_model(cfg)
        fake_cpu_group = object()
        fake_pp_group = SimpleNamespace(world_size=2, cpu_group=fake_cpu_group)
        calls: list[tuple[int, object]] = []

        def fake_all_reduce(tensor, op=None, group=None):
            calls.append((int(tensor.item()), group))
            # Simulate rank 1 contributing 4 MXFP4 MoE layers.
            tensor.add_(4)

        monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
        monkeypatch.setattr(parallel_state, "get_pp_group", lambda: fake_pp_group)
        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        validate_mxfp4_quantization(stage0_dense, cfg)
        assert calls == [(0, fake_cpu_group)]

    def test_pp_dense_model_fails_closed_when_global_sum_is_zero(self, monkeypatch):
        from vllm.distributed import parallel_state

        cfg = VllmMxfp4Config.from_config({})
        stage0_dense = _dense_model(cfg)
        fake_cpu_group = object()
        fake_pp_group = SimpleNamespace(world_size=2, cpu_group=fake_cpu_group)

        def fake_all_reduce(tensor, op=None, group=None):
            assert group is fake_cpu_group
            # All stages are dense: sum remains 0.

        monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
        monkeypatch.setattr(parallel_state, "get_pp_group", lambda: fake_pp_group)
        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        with pytest.raises(ValueError, match="0 MoE layers were quantized"):
            validate_mxfp4_quantization(stage0_dense, cfg)

    def test_validate_tpu_quantization_dispatches_mxfp4_guard(self):
        cfg = VllmMxfp4Config.from_config({})
        dense = _dense_model(cfg)
        moe = _moe_model(cfg)

        validate_tpu_quantization(moe, cfg)
        with pytest.raises(ValueError, match="0 MoE layers were quantized"):
            validate_tpu_quantization(dense, cfg)

    def test_tpu_model_runner_load_model_rejects_dense_mxfp4(self, monkeypatch):
        from contextlib import nullcontext

        from vllm_torchtpu.runner import tpu_runner as tpu_runner_mod
        from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

        real_device = torch.device
        monkeypatch.setattr(
            torch,
            "device",
            lambda dev, *args, **kwargs: (
                real_device("cpu")
                if dev == "tpu"
                else real_device(dev, *args, **kwargs)
            ),
        )
        cfg = VllmMxfp4Config.from_config({})
        dense = _dense_model(cfg)

        monkeypatch.setattr(
            tpu_runner_mod,
            "get_tpu_quantization_config",
            lambda _vllm_config: cfg,
        )
        monkeypatch.setattr(
            tpu_runner_mod.expert_placement,
            "reset_model_state",
            lambda: None,
        )
        monkeypatch.setattr(
            tpu_runner_mod,
            "get_model_loader",
            lambda _load_config: SimpleNamespace(
                load_model=lambda **_kwargs: dense
            ),
        )
        monkeypatch.setattr(
            tpu_runner_mod,
            "set_vllm_model_wrapper_context",
            lambda **_kwargs: nullcontext(),
        )
        monkeypatch.setattr(
            tpu_runner_mod,
            "set_current_vllm_config",
            lambda _cfg: nullcontext(),
        )
        monkeypatch.setattr(
            tpu_runner_mod.moe_skip_policy,
            "bf16_policy_scope",
            lambda _policy: nullcontext(),
        )

        runner = SimpleNamespace(
            device_config=SimpleNamespace(device=real_device("cpu")),
            device=real_device("cpu"),
            vllm_config=SimpleNamespace(device_config=None, quant_config=None),
            model_config=SimpleNamespace(quantization="mxfp4", seed=42),
            load_config=SimpleNamespace(),
            mesh=None,
            is_pooling_model=True,
            _resolve_bf16_moe_skip_policy=lambda: SimpleNamespace(enabled=False),
        )

        with pytest.raises(ValueError, match="0 MoE layers were quantized"):
            TPUModelRunner.load_model(runner)

    def test_universal_adapter_load_vllm_model_rejects_dense_mxfp4(self, monkeypatch):
        from contextlib import nullcontext

        import vllm.config as vllm_config_mod
        import vllm.distributed as vllm_dist_mod
        from vllm_torchtpu.experimental.export import universal_adapter
        from vllm_torchtpu.layers.adapter import quantization as quant_pkg
        from vllm_torchtpu.models.vllm import (
            vllm_model_wrapper_context as wrapper_ctx_mod,
        )

        cfg = VllmMxfp4Config.from_config({})
        dense = _dense_model(cfg)
        monkeypatch.setattr(
            vllm_config_mod,
            "set_current_vllm_config",
            lambda _cfg: nullcontext(),
        )
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(
            vllm_dist_mod, "model_parallel_is_initialized", lambda: True
        )
        monkeypatch.setattr(
            universal_adapter, "_create_single_device_tpu_mesh", lambda: None
        )
        monkeypatch.setattr(
            quant_pkg, "get_tpu_quantization_config", lambda _vllm_cfg: cfg
        )
        monkeypatch.setattr(
            wrapper_ctx_mod,
            "set_vllm_model_wrapper_context",
            lambda **_kwargs: nullcontext(),
        )
        monkeypatch.setattr(
            universal_adapter, "run_model_loader", lambda _vllm_cfg: dense
        )

        vllm_cfg = SimpleNamespace(
            load_config=SimpleNamespace(load_format="auto"),
            device_config=SimpleNamespace(device=torch.device("cpu")),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            quant_config=None,
        )
        with pytest.raises(ValueError, match="0 MoE layers were quantized"):
            universal_adapter.load_vllm_model(vllm_cfg, load_format="dummy")


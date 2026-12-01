# Copyright 2025 Google LLC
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
"""
TPU-native unquantized (bfloat16/float16) support for vLLM.

This module provides TPU-compatible implementations for unquantized models
like Qwen3-Coder. It bypasses vLLM's default `torch_xla`-based TPU path
and uses our native TorchTPU + Pallas kernels.

== Supported Models ==
- Qwen3-Coder-30B-A3B (unquantized MoE)
- Any MoE model without quantization

== Key Classes ==
- VllmUnquantizedConfig: Quantization config for unquantized models
- VllmUnquantizedFusedMoEMethod: MoE forward pass using GMM kernel
- VllmUnquantizedLinearMethod: Linear layer using standard matmul

== Execution Flow ==
1. vLLM loads model with quantization=None (unquantized)
2. get_tpu_quantization_config() returns VllmUnquantizedConfig
3. For RoutedExperts layers, VllmUnquantizedFusedMoEMethod.apply() is called
4. apply() routes to our TPU Pallas local-topk MoE kernels
"""

from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import replace_parameter

from vllm_torchtpu.layers.adapter import moe_routing, moe_skip_policy, token_padding
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization.configs import (
    VllmQuantConfig,
    should_quantize_on_load,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8Config,
    VllmFp8LinearMethodTPU,
    VllmFp8MoEMethodTPU,
)
from vllm_torchtpu.layers.core.quant_methods import UNQUANTIZED, get_tpu_quant_method
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import (
        TpuLinear,
        TpuRoutedExperts,
    )

logger = init_logger(__name__)

_ZERO_TIM_MOE_TP_GROUPS: dict[tuple[int, int, tuple[int, ...]], Any] = {}


def zero_tim_moe_armed(quant_method: Any) -> bool:
    """True iff Zero-TIM is active and ``quant_method`` owns Zero-TIM MoE.

    Single None-safe predicate shared by ``supports_internal_mk``,
    ``VllmMoERunner._fused_output_is_reduced``, ``_uses_zero_tim_shared_expert``,
    and ``_forward_monolithic_tpu`` so collective ownership and execution cannot
    disagree across target models, BF16 self-draft/MTP layers, or CPU tests.
    """
    if quant_method is None:
        return False
    from vllm_torchtpu.kernels.zero_tim.mode_spec import is_zero_tim_active

    return is_zero_tim_active() and bool(
        getattr(quant_method, "_zero_tim_armed", False)
    )


def _resolve_zero_tim_moe_tp_group(layer: Any):
    """Return the process group spanning ranks that share ``layer``'s EP shard.

    - Pure TP MoE (``use_ep=False``): returns ``get_tp_group()`` when
      ``moe_tp_size <= tp_group.world_size``, or ``get_ep_group()`` when
      ``DP > 1`` flattened ``DP x TP`` into ``moe_config.tp_size``.
    - 2D ``TP_moe x EP`` (``use_ep=True`` and ``moe_tp_size > 1``): prefers
      ``get_intra_chip_group()`` when it matches ``moe_tp_size`` (e.g.
      ``TPU_MOE_HIERARCHICAL_EP=1`` on Ironwood), and otherwise builds and
      caches a sub-group partitioning ``get_ep_group()`` by ``ep_rank``.
    """
    from vllm.distributed import get_ep_group, get_tp_group

    use_ep = bool(layer.moe_config.moe_parallel_config.use_ep)
    moe_tp_size = int(layer.moe_config.tp_size)
    if not use_ep:
        tp_grp = get_tp_group()
        if moe_tp_size > int(tp_grp.world_size):
            ep_grp = get_ep_group()
            if int(ep_grp.world_size) == moe_tp_size:
                return ep_grp
        return tp_grp

    from vllm_torchtpu.distributed.intra_chip import get_intra_chip_group

    intra = get_intra_chip_group()
    if intra is not None and int(intra.world_size) == moe_tp_size:
        return intra

    ep_grp = get_ep_group()
    ep_size = int(layer.moe_config.ep_size)
    ep_rank = int(layer.moe_config.ep_rank)
    moe_tp_rank = int(layer.moe_config.tp_rank)
    ep_ranks = tuple(getattr(ep_grp, "ranks", ()))
    key = (ep_size, moe_tp_size, ep_ranks)
    cached = _ZERO_TIM_MOE_TP_GROUPS.get(key)
    if cached is not None:
        return cached

    import collections
    import torch.distributed as dist
    from vllm.distributed.parallel_state import (
        get_world_group,
        init_model_parallel_group,
    )

    world = get_world_group()
    gathered: list[tuple[int, int, int] | None] = [None] * ep_grp.world_size
    dist.all_gather_object(
        gathered,
        (int(world.rank), ep_rank, moe_tp_rank),
        group=ep_grp.cpu_group,
    )
    by_ep: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for item in gathered:
        assert item is not None
        g_rank, e_r, t_r = item
        by_ep[e_r].append((t_r, g_rank))
    rank_groups = [
        [g_rank for _, g_rank in sorted(by_ep[e_r])] for e_r in sorted(by_ep)
    ]
    backend = dist.get_backend(world.device_group)
    grp = init_model_parallel_group(
        rank_groups,
        world.local_rank,
        backend,
        group_name=f"zero_tim_moe_tp_{ep_size}x{moe_tp_size}",
    )
    _ZERO_TIM_MOE_TP_GROUPS[key] = grp
    return grp


def _bf16_gmm_moe_layout(
    w13: torch.Tensor, w2: torch.Tensor, *, interleave: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM `[E, N, K]` routed-expert weights -> BF16 fused-GMM `[E, K, N]` layout.

    Each w13 half (gate, up) is padded to a multiple of 128 so the fused GMM
    kernel's sub-view of the up half lands on a tile boundary; w2 gets the
    matching zero rows.
    """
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


class VllmUnquantizedLinearMethod(UnquantizedLinearMethod):
    """Dense linear on the canonical (k, n) weight layout.

    vLLM's stock `UnquantizedLinearMethod` runs `F.linear(x, W)` with `W`
    stored `[n_out, n_in]`, i.e. `(m, k) @ (n, k).T`. The transposed
    contraction is inefficient on TPU, so the weight is transposed once after
    loading and the forward pass becomes a plain `(m, k) @ (k, n)` matmul.
    This matches the layout the FP8 dense path and the MoE GMM kernels already
    use.

    `create_weights` is inherited unchanged on purpose: vLLM's loaders slice
    `[n_out, n_in]` using the parameter's `input_dim=1` / `output_dim=0`
    attributes to shard across TP ranks, so the transpose has to happen after
    loading rather than at creation.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm_torchtpu import envs
        from vllm_torchtpu.kernels.zero_tim.mode_spec import is_zero_tim_active

        layer = cast("TpuLinear", layer)
        if is_zero_tim_active():
            weight = layer.weight.data
            if weight.dim() != 2:
                return
            from torch.distributed import _functional_collectives as funcol
            from vllm.distributed import get_tp_group
            from vllm.model_executor.layers.fused_moe.router.gate_linear import (
                GateLinear,
            )
            from vllm.model_executor.layers.linear import RowParallelLinear
            from vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops import (
                ozaki_row_amax_ftz,
                prebuild_zero_tim_ops,
                preslice_weight_kn,
            )

            prebuild_zero_tim_ops()
            w_nk = (
                weight.transpose(0, 1).contiguous()
                if getattr(layer, WEIGHT_FLIPPED_ATTR, False)
                else weight.contiguous()
            )
            mx = ozaki_row_amax_ftz(w_nk)
            if (
                isinstance(layer, RowParallelLinear)
                and getattr(layer, "tp_size", 1) > 1
            ):
                if w_nk.device.type == "tpu":
                    mx = funcol.all_reduce(mx, "max", get_tp_group().device_group)
                    if isinstance(mx, funcol.AsyncCollectiveTensor):
                        mx = funcol.wait_tensor(mx)
                else:
                    torch.distributed.all_reduce(
                        mx, op=torch.distributed.ReduceOp.MAX, group=get_tp_group().cpu_group
                    )
            is_gate = isinstance(layer, GateLinear)
            bufs = preslice_weight_kn(
                layer, w_nk, mx, is_lm_head=False, is_gate=is_gate
            )
            if w_nk.device.type == "tpu":
                synchronize_tensors(bufs)
            if envs.TPU_ZERO_TIM_FREE_BF16:
                from vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops import (
                    _maybe_free_bf16_param,
                )

                _maybe_free_bf16_param(layer, "weight", protected_ids=set())
            return

        if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False):
            # A consumer reads this weight raw and expects [n_out, n_in];
            # `apply` below falls back to the stock contraction.
            return
        if getattr(layer, WEIGHT_FLIPPED_ATTR, False):
            return  # already flipped; reload paths re-enter this hook
        weight = layer.weight.data
        if weight.dim() != 2:
            # Not a plain dense weight; leave the stock behaviour alone.
            return
        weight = weight.transpose(0, 1).contiguous()
        replace_parameter(
            layer, "weight", torch.nn.Parameter(weight, requires_grad=False)
        )
        setattr(layer, WEIGHT_FLIPPED_ATTR, True)
        if layer.weight.device.type == "tpu":
            synchronize_tensors([layer.weight])

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm_torchtpu.kernels.zero_tim.mode_spec import is_zero_tim_active

        layer = cast("TpuLinear", layer)
        if is_zero_tim_active() and hasattr(layer, "_ozaki_w0"):
            from vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops import (
                ozaki_col_mm,
            )

            out = ozaki_col_mm(
                x,
                layer,
                out_fp32=False,
                is_lm_head=False,
            )
            if bias is not None:
                out = (out.to(torch.float32) + bias.to(torch.float32)).to(out.dtype)
            return out

        if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False):
            # Left in vLLM's [n_out, n_in] for a consumer that reads it raw.
            return super().apply(layer, x, bias)
        # layer.weight is [n_in, n_out], so this contracts x's trailing dim
        # against axis 0 with no transpose.
        weight = layer.weight
        if bias is None:
            return torch.matmul(x, weight)
        # Fuse the bias via addmm rather than `matmul(...) + bias`: the latter
        # rounds the product to the activation dtype before adding, which
        # diverges from F.linear's single rounding and would silently change
        # outputs for every bf16 model. addmm accumulates then rounds once,
        # keeping this bit-identical to vLLM's stock path.
        orig_out_shape = (*x.shape[:-1], weight.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        return torch.addmm(bias, x_2d, weight).reshape(orig_out_shape)


@register_quantization_config(get_tpu_quant_method(UNQUANTIZED))
class VllmUnquantizedConfig(QuantizationConfig, VllmQuantConfig):
    """
    TPU-specific configuration for unquantized models.

    This config is registered under "tpu-unquantized" and provides
    TPU-compatible methods for RoutedExperts and Linear layers.
    """

    # "unquantized" is not one of vLLM's QuantizationMethods names.
    @classmethod
    # pyrefly: ignore[bad-override]
    def get_name(cls) -> str:
        return UNQUANTIZED

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float32, torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0  # Always supported on TPU

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []  # No extra configs required

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "VllmUnquantizedConfig":
        return cls()

    # compressed-tensors also calls this with its own config as `self`.
    def get_quant_method(
        self: VllmQuantConfig,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        """
        Return the appropriate quantization method for a layer.

        Args:
            layer: The layer to handle.
            prefix: The parameter prefix (e.g., "model.layers.0.mlp").

        Returns:
            A QuantizeMethodBase implementation, or None to use defaults.
        """
        if isinstance(layer, (LinearBase, VocabParallelEmbedding)):
            # Skip kv_b_proj: MLAAttention slices W_UK_T/W_UV from unquantized
            # kv_b_proj.weight and quantizes them separately after loading.
            if should_quantize_on_load(prefix) and "kv_b_proj" not in prefix.split("."):
                fp8_config = VllmFp8Config(
                    is_checkpoint_fp8_serialized=False,
                    activation_scheme="dynamic",
                )
                linear_cfg = (
                    self.get_linear_config(layer)
                    if isinstance(layer, LinearBase)
                    else None
                )
                return VllmFp8LinearMethodTPU(fp8_config, linear_cfg, prefix=prefix)

            if isinstance(layer, LinearBase):
                # TPU-native dense linear: canonical (k, n) weight layout so the
                # forward pass is (m, k) @ (k, n) rather than vLLM's
                # (m, k) @ (n, k).T.
                return VllmUnquantizedLinearMethod()
            return None

        if isinstance(layer, RoutedExperts):
            # For MoE layers, use our custom TPU implementation
            moe_config = self.get_moe_config(layer)
            if should_quantize_on_load(prefix):
                if moe_config.has_bias:
                    raise NotImplementedError(
                        f"QUANTIZE_ON_LOAD_PREFIXES matched {prefix}, but FP8 MoE "
                        "on-load quantization does not support expert bias"
                    )
                # BF16 experts are quantized to the MOE_REQUANTIZE_* format
                # (per-channel FP8 by default) after loading.
                fp8_config = VllmFp8Config(
                    is_checkpoint_fp8_serialized=False,
                    activation_scheme="dynamic",
                )
                return VllmFp8MoEMethodTPU(fp8_config, moe_config)
            return VllmUnquantizedFusedMoEMethod(moe_config)

        if isinstance(layer, Attention):
            return None
        return None


class VllmUnquantizedFusedMoEMethod(TpuMoEActivationMixin, UnquantizedFusedMoEMethod):
    """
    TPU-native implementation of unquantized RoutedExperts.

    Uses is_monolithic=True so vLLM's DefaultMoERunner calls
    apply_monolithic(layer, x, router_logits) directly, bypassing the
    CUDA-only router.select_experts() path.
    """

    def __init__(self, moe: FusedMoEConfig):
        super().__init__(moe)
        # Parent sets _is_monolithic=False on TPU and skips wiring
        # apply_monolithic.  Override both after super().__init__().
        self.apply_monolithic = self._select_monolithic()
        self._zero_tim_armed: bool = False
        # TPUModelRunner publishes its padded-token skipping policy while it
        # builds the target and draft models. A layer built outside that scope
        # (only unit tests do) runs the stock path.
        policy = moe_skip_policy.get_active_bf16_policy()
        self._skip_padded_tokens = policy is not None and policy.enabled
        if policy is not None and policy.fallback_reason is not None:
            logger.warning_once(
                "TPU_MOE_SKIP_PADDED_TOKENS is not applied to the bf16 MoE "
                "(%s); falling back to the stock path.",
                policy.fallback_reason,
            )

    @property
    def is_monolithic(self) -> bool:
        return True

    @property
    def supports_internal_mk(self) -> bool:
        # Take control of DP/SP AllGather and ReduceScatter when:
        # - Zero-TIM MoE is armed on this layer (it performs its own bit-exact
        #   AllGather and int32 EP ReduceScatter/AllReduce; letting vLLM's naive
        #   combine run afterward would double-reduce by DP_SIZE); or
        # - collective/compute chunk pipelining is enabled.
        if zero_tim_moe_armed(self):
            return True
        return enable_pipelined_collective_and_compute()

    def _select_monolithic(self):
        return self._forward_monolithic_tpu

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)

        # Pre-compute activation string: layer.activation is a MoEActivation
        # enum in v0.17.1 but the Pallas kernel expects a plain string.
        # Resolve here, outside torch.compile.
        activation_str = self._set_tpu_activation(layer)

        from vllm_torchtpu import envs
        from vllm_torchtpu.kernels.zero_tim.mode_spec import is_zero_tim_active

        if is_zero_tim_active():
            if activation_str != "silu":
                raise NotImplementedError(
                    f"TPU_ZERO_TIM_MODE MoE requires silu activation, got {activation_str!r}."
                )
            if int(getattr(layer.moe_config, "pcp_size", 1)) > 1:
                raise NotImplementedError(
                    "TPU_ZERO_TIM_MODE MoE does not support prefill context "
                    "parallelism (pcp_size > 1)."
                )
            if layer.moe_config.moe_parallel_config.use_ep:
                moe_routing.validate_linear_ep_placement(layer)
            moe_routing.register_experts_start_buffer(
                layer, device=layer.w13_weight.device
            )

            # Keep layer.w13_weight / w2_weight / biases in vLLM's original
            # [E, N, K] / [E, N] loader layout by default so repeated stock
            # RL reload_weights / sync_weights + finalize_reload_zero_tim calls
            # are idempotent. Also accept K-major [E, K, N] weights written by
            # TPU fast-reload (`_ozaki_moe_k_major=True`).
            if getattr(layer, "_ozaki_moe_k_major", False):
                w13_raw = layer.w13_weight.data
                w2_raw = layer.w2_weight.data
                i_tp = int(
                    getattr(
                        layer,
                        "intermediate_size_per_partition",
                        w2_raw.shape[1],
                    )
                )
                aligned_half = int(w2_raw.shape[1])
                if aligned_half > i_tp:
                    w13_ekn = torch.cat(
                        [
                            w13_raw[:, :, :i_tp],
                            w13_raw[:, :, aligned_half : aligned_half + i_tp],
                        ],
                        dim=-1,
                    ).contiguous()
                    w2_ekn = w2_raw[:, :i_tp, :].contiguous()
                else:
                    w13_ekn = w13_raw.contiguous()
                    w2_ekn = w2_raw.contiguous()
            else:
                w13_ekn = layer.w13_weight.data.transpose(1, 2).contiguous()
                w2_ekn = layer.w2_weight.data.transpose(1, 2).contiguous()

            moe_tp_size = int(layer.moe_config.tp_size)
            from torch.distributed import _functional_collectives as funcol
            from vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops import (
                _active_spec,
                _maybe_free_bf16_param,
                ozaki_moe_w2_amax_ftz,
                prebuild_zero_tim_hybrid_moe_ops,
                prebuild_zero_tim_moe_ops,
                preslice_moe_hybrid_mxfp4_weights,
                preslice_moe_weights,
            )

            prebuild_zero_tim_moe_ops(
                topk=layer.moe_config.experts_per_token,
                renormalize=bool(layer.renormalize),
                scoring_func=str(layer.scoring_func),
                has_router_bias=(
                    getattr(layer, "e_score_correction_bias", None) is not None
                ),
                has_expert_bias=bool(self.moe.has_bias),
            )
            if _active_spec().routed_mxfp4:
                if self.moe.has_bias:
                    raise NotImplementedError(
                        "Hybrid MXFP4 Zero-TIM does not support routed expert biases."
                    )
                prebuild_zero_tim_hybrid_moe_ops(
                    topk=layer.moe_config.experts_per_token,
                    n13=int(w13_ekn.shape[2]),
                    h=int(w2_ekn.shape[2]),
                )
                moe_tp_grp = (
                    _resolve_zero_tim_moe_tp_group(layer) if moe_tp_size > 1 else None
                )
                bufs = preslice_moe_hybrid_mxfp4_weights(
                    layer, w13_ekn, w2_ekn, moe_tp_grp
                )
                if w13_ekn.device.type == "tpu":
                    synchronize_tensors(bufs)
                if envs.TPU_ZERO_TIM_FREE_BF16:
                    _maybe_free_bf16_param(layer, "w13_weight", protected_ids=set())
                    _maybe_free_bf16_param(layer, "w2_weight", protected_ids=set())
                self._zero_tim_armed = w13_ekn.device.type == "tpu"
                return
            mx_w2 = ozaki_moe_w2_amax_ftz(w2_ekn)
            if moe_tp_size > 1:
                moe_tp_grp = _resolve_zero_tim_moe_tp_group(layer)
                if w2_ekn.device.type == "tpu":
                    mx_w2 = funcol.all_reduce(
                        mx_w2, "max", moe_tp_grp.device_group
                    )
                    if isinstance(mx_w2, funcol.AsyncCollectiveTensor):
                        mx_w2 = funcol.wait_tensor(mx_w2)
                else:
                    torch.distributed.all_reduce(
                        mx_w2,
                        op=torch.distributed.ReduceOp.MAX,
                        group=moe_tp_grp.cpu_group,
                    )
            bufs = preslice_moe_weights(layer, w13_ekn, w2_ekn, mx_w2)
            if w13_ekn.device.type == "tpu":
                synchronize_tensors(bufs)
            if envs.TPU_ZERO_TIM_FREE_BF16:
                _maybe_free_bf16_param(layer, "w13_weight", protected_ids=set())
                _maybe_free_bf16_param(layer, "w2_weight", protected_ids=set())
            self._zero_tim_armed = w13_ekn.device.type == "tpu"
            return

        self._zero_tim_armed = False

        w13_weight, w2_weight = _bf16_gmm_moe_layout(
            layer.w13_weight.data,
            layer.w2_weight.data,
            interleave=activation_str == "swigluoai",
        )
        w13_interleave = activation_str == "swigluoai"
        half = layer.w13_weight.shape[1] // 2
        aligned_half = w2_weight.shape[1]

        layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)

        if self.moe.has_bias:
            assert layer.w13_bias is not None and layer.w2_bias is not None
            w13_bias = layer.w13_bias.data
            w2_bias = layer.w2_bias.data

            if w13_interleave:
                w1_bias = w13_bias[:, ::2]
                w3_bias = w13_bias[:, 1::2]
                w13_bias = torch.cat([w1_bias, w3_bias], dim=1)

            if aligned_half != half:
                bpad = w13_bias.new_zeros((*w13_bias.shape[:-1], aligned_half - half))
                w13_bias = torch.cat(
                    [w13_bias[..., :half], bpad, w13_bias[..., half:], bpad], dim=-1
                ).contiguous()

            layer.w13_bias = torch.nn.Parameter(
                w13_bias.unsqueeze(1).to(torch.float32),
                requires_grad=False,
            )
            layer.w2_bias = torch.nn.Parameter(
                w2_bias.unsqueeze(1).to(torch.float32),
                requires_grad=False,
            )

        if layer.w13_weight.device.type == "tpu":
            to_sync = [layer.w13_weight, layer.w2_weight]
            if self.moe.has_bias:
                assert layer.w13_bias is not None and layer.w2_bias is not None
                to_sync.append(layer.w13_bias)
                to_sync.append(layer.w2_bias)
            synchronize_tensors(to_sync)

        logger.info_once(
            "Unquantized weights transposed for GMM kernel: "
            f"w13={list(layer.w13_weight.shape)}, "
            f"w2={list(layer.w2_weight.shape)}"
        )
        if layer.moe_config.moe_parallel_config.use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)

        prebuild_fused_moe_kernel(
            topk_weights_float32=self._tpu_topk_weights_float32,
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=layer.moe_config.moe_parallel_config.use_ep,
            skip_padded_tokens=self._skip_padded_tokens,
            # Skipping filters by the valid-row count, passed as row_info.
            has_row_info=self._skip_padded_tokens,
        )

    def bind_bf16_self_draft(
        self, draft_layer: RoutedExperts, target_layer: RoutedExperts
    ) -> None:
        """Share a Zero-TIM target's routed-expert BF16 weights with its BF16 self-draft.

        The Zero-TIM target keeps `w13_weight` / `w2_weight` in vLLM's `[E, N, K]`
        layout (its forward reads the `_ozaki_*` / `_hyb_*` buffers). The first
        call flips them in place to the BF16 fused-GMM layout
        (`_bf16_gmm_moe_layout`) and sets `_ozaki_moe_k_major` so Zero-TIM reload
        still accepts them; the draft layer then aliases the same tensors
        (0 extra weight HBM) and gets the per-layer state the stock BF16
        `process_weights_after_loading` would have set.
        """
        target_layer = cast("TpuRoutedExperts", target_layer)
        self._zero_tim_armed = False
        if self.moe.has_bias:
            raise NotImplementedError(
                "BF16 self-draft of a Zero-TIM MoE does not support routed expert biases."
            )
        activation_str = self._set_tpu_activation(draft_layer)
        if activation_str == "swigluoai":
            raise NotImplementedError(
                "BF16 self-draft of a Zero-TIM MoE requires a non-interleaved activation."
            )
        if not getattr(target_layer, "_ozaki_moe_k_major", False):
            w13_kn, w2_kn = _bf16_gmm_moe_layout(
                target_layer.w13_weight.data, target_layer.w2_weight.data, interleave=False
            )
            replace_parameter(
                target_layer, "w13_weight", torch.nn.Parameter(w13_kn, requires_grad=False)
            )
            replace_parameter(
                target_layer, "w2_weight", torch.nn.Parameter(w2_kn, requires_grad=False)
            )
            target_layer._ozaki_moe_k_major = True
            if w13_kn.device.type == "tpu":
                synchronize_tensors([target_layer.w13_weight, target_layer.w2_weight])
        draft_layer.w13_weight = target_layer.w13_weight
        draft_layer.w2_weight = target_layer.w2_weight
        if "_experts_start" in target_layer._buffers:
            draft_layer.register_buffer(
                "_experts_start", target_layer._buffers["_experts_start"]
            )
        else:
            moe_routing.register_experts_start_buffer(
                draft_layer, device=target_layer.w13_weight.device
            )
        prebuild_fused_moe_kernel(
            topk_weights_float32=self._tpu_topk_weights_float32,
            topk=draft_layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=draft_layer.moe_config.moe_parallel_config.use_ep,
            skip_padded_tokens=self._skip_padded_tokens,
            has_row_info=self._skip_padded_tokens,
        )

    def _forward_monolithic_tpu(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass using TPU-native GMM kernel."""
        layer = cast("TpuRoutedExperts", layer)

        if (
            zero_tim_moe_armed(self)
            and x.device.type == "tpu"
            and (hasattr(layer, "_ozaki_w13_sl") or hasattr(layer, "_hyb_w13_a"))
        ):
            if int(getattr(layer.moe_config, "pcp_size", 1)) > 1:
                raise NotImplementedError(
                    "TPU_ZERO_TIM_MODE MoE does not support prefill context "
                    "parallelism (pcp_size > 1)."
                )
            from torch.distributed import _functional_collectives as funcol
            from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
            from vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops import (
                ZeroTimTokenDispatch,
                _ep_fixed_combine_mode,
                hybrid_moe_forward_local,
                hybrid_moe_forward_rowpar,
                ozaki_bitkey_router_topk,
                ozaki_moe_ep_reduce_and_combine,
                ozaki_moe_epilogue_combine_tp,
                ozaki_moe_epilogue_ep_tp,
                ozaki_moe_forward_ep_local,
                ozaki_moe_forward_tp1,
                ozaki_moe_w13_act_ep_tp,
                ozaki_moe_w13_act_tp,
                ozaki_moe_w2_raw_tp,
                slice_zero_tim_token_rows,
                zero_tim_all_gather,
            )

            topk_weights_loc, topk_ids_loc = ozaki_bitkey_router_topk(
                router_logits,
                topk=layer.moe_config.experts_per_token,
                renormalize=bool(layer.renormalize),
                scoring_func=str(layer.scoring_func),
                e_score_correction_bias=getattr(
                    layer, "e_score_correction_bias", None
                ),
            )

            use_ep = layer.moe_config.moe_parallel_config.use_ep
            moe_tp_size = int(layer.moe_config.tp_size)
            moe_tp_rank = int(layer.moe_config.tp_rank)
            ep_size = int(layer.moe_config.ep_size)
            dp_size = int(getattr(layer.moe_config, "dp_size", 1))
            is_sp = bool(getattr(layer.moe_config, "is_sequence_parallel", False))
            ep_active_flag = use_ep and ep_size > 1
            is_hyb = hasattr(layer, "_hyb_w13_a")

            tok_grp = (
                get_ep_group()
                if is_sp
                else (
                    get_dp_group()
                    if dp_size > 1 and (ep_active_flag or moe_tp_size > 1)
                    else None
                )
            )
            if tok_grp is not None and int(tok_grp.world_size) <= 1:
                tok_grp = None

            if not is_sp and layer.capture_fn is not None:
                # Non-SP: capture this rank's local [S, K] rows before DP gather,
                # matching TPURoutedExpertsCapturer(num_gathered_dp_ranks=1).
                layer.capture_fn(topk_ids_loc)

            local_rows = x.shape[0]
            dispatch: ZeroTimTokenDispatch | None = None
            topk_weights = topk_weights_loc
            topk_ids = topk_ids_loc
            if tok_grp is not None:
                dispatch = ZeroTimTokenDispatch(
                    tok_group=tok_grp,
                    local_rows=local_rows,
                    is_sequence_parallel=is_sp,
                    dp_size=dp_size,
                    tp_group=get_tp_group() if not is_sp else None,
                )
                x = zero_tim_all_gather(x, 0, tok_grp)
                topk_ids = zero_tim_all_gather(topk_ids_loc, 0, tok_grp)
                if is_sp and layer.capture_fn is not None:
                    # SP chunks input rows by TP before MoERunner, so reconstruct
                    # this DP engine's full [S_full, K] rows for the capturer.
                    if dp_size > 1:
                        tp_grp = get_tp_group()
                        tok_ranks = tuple(getattr(tok_grp, "ranks", ()))
                        tp_ranks = tuple(getattr(tp_grp, "ranks", ()))
                        if (
                            tok_ranks
                            and tp_ranks
                            and all(r in tok_ranks for r in tp_ranks)
                        ):
                            pos = [tok_ranks.index(r) for r in tp_ranks]
                            if pos == list(range(pos[0], pos[0] + len(pos))):
                                start = pos[0] * local_rows
                                layer.capture_fn(
                                    topk_ids[start : start + len(pos) * local_rows]
                                )
                            else:
                                layer.capture_fn(
                                    zero_tim_all_gather(topk_ids_loc, 0, tp_grp)
                                )
                        else:
                            dp_grp = get_dp_group()
                            s_full = topk_ids.shape[0] // dp_size
                            dp_start = int(dp_grp.rank_in_group) * s_full
                            layer.capture_fn(topk_ids[dp_start : dp_start + s_full])
                    else:
                        layer.capture_fn(topk_ids)
                need_gathered_weights = (
                    (not ep_active_flag and not is_hyb)
                    or (ep_active_flag and _ep_fixed_combine_mode() != "0")
                )
                if need_gathered_weights:
                    topk_weights = zero_tim_all_gather(topk_weights_loc, 0, tok_grp)
            elif is_sp and layer.capture_fn is not None:
                layer.capture_fn(topk_ids_loc)

            if is_hyb:
                # P87 Hybrid Zero-TIM 2.0 (CertiSum MXFP4 routed experts).
                ep_active = use_ep and ep_size > 1
                if ep_active:
                    assert layer._experts_start is not None
                    start = layer._experts_start
                else:
                    start = layer._hyb_zero_start
                if moe_tp_size > 1:
                    ye_i32 = hybrid_moe_forward_rowpar(
                        x,
                        topk_ids,
                        start,
                        layer,
                        _resolve_zero_tim_moe_tp_group(layer),
                    )
                    if ep_active and moe_tp_rank != 0:
                        ye_i32 = torch.zeros_like(ye_i32)
                else:
                    ye_i32 = hybrid_moe_forward_local(x, topk_ids, start, layer)
                return ozaki_moe_ep_reduce_and_combine(
                    ye_i32,
                    topk_weights,
                    ep_group=get_ep_group() if ep_active else None,
                    dispatch=dispatch,
                    local_topk_weights=topk_weights_loc,
                )

            if use_ep and ep_size > 1 and moe_tp_size > 1:
                assert layer._experts_start is not None
                (
                    act_loc,
                    mx_loc,
                    order,
                    sorted_local_e,
                    group_sizes,
                    n_local,
                    is_local_i32,
                ) = ozaki_moe_w13_act_ep_tp(
                    x, topk_ids, layer._experts_start, layer
                )
                moe_tp_dev = _resolve_zero_tim_moe_tp_group(layer).device_group
                mx_global = funcol.all_reduce(mx_loc, "max", moe_tp_dev)
                if isinstance(mx_global, funcol.AsyncCollectiveTensor):
                    mx_global = funcol.wait_tensor(mx_global)

                g_cat_loc, eh_dn = ozaki_moe_w2_raw_tp(
                    act_loc, mx_global, group_sizes, layer
                )
                g_cat_global = funcol.all_reduce(g_cat_loc, "sum", moe_tp_dev)
                if isinstance(g_cat_global, funcol.AsyncCollectiveTensor):
                    g_cat_global = funcol.wait_tensor(g_cat_global)

                ye_i32 = ozaki_moe_epilogue_ep_tp(
                    g_cat_global,
                    eh_dn,
                    sorted_local_e,
                    order,
                    n_local,
                    is_local_i32,
                    topk=layer.moe_config.experts_per_token,
                    layer=layer,
                )
                # Only moe_tp_rank==0 emits bitcast int32 for this ep_rank's
                # experts so EP reduction sums strictly disjoint expert
                # contributions (0-ULP == TP=1, EP=1).
                if moe_tp_rank != 0:
                    ye_i32 = torch.zeros_like(ye_i32)
                return ozaki_moe_ep_reduce_and_combine(
                    ye_i32,
                    topk_weights,
                    ep_group=get_ep_group(),
                    dispatch=dispatch,
                    local_topk_weights=topk_weights_loc,
                )

            if use_ep and ep_size > 1:
                assert layer._experts_start is not None
                ye_i32 = ozaki_moe_forward_ep_local(
                    x, topk_ids, layer._experts_start, layer
                )
                return ozaki_moe_ep_reduce_and_combine(
                    ye_i32,
                    topk_weights,
                    ep_group=get_ep_group(),
                    dispatch=dispatch,
                    local_topk_weights=topk_weights_loc,
                )

            if not use_ep and moe_tp_size > 1:
                act_loc, mx_loc, order, sorted_e, group_sizes = (
                    ozaki_moe_w13_act_tp(x, topk_ids, layer)
                )
                moe_tp_dev = _resolve_zero_tim_moe_tp_group(layer).device_group
                mx_global = funcol.all_reduce(mx_loc, "max", moe_tp_dev)
                if isinstance(mx_global, funcol.AsyncCollectiveTensor):
                    mx_global = funcol.wait_tensor(mx_global)

                g_cat_loc, eh_dn = ozaki_moe_w2_raw_tp(
                    act_loc, mx_global, group_sizes, layer
                )
                g_cat_global = funcol.all_reduce(g_cat_loc, "sum", moe_tp_dev)
                if isinstance(g_cat_global, funcol.AsyncCollectiveTensor):
                    g_cat_global = funcol.wait_tensor(g_cat_global)

                out = ozaki_moe_epilogue_combine_tp(
                    g_cat_global, eh_dn, sorted_e, order, topk_weights, layer
                )
                if dispatch is not None:
                    out = slice_zero_tim_token_rows(out, dispatch)
                return out

            out = ozaki_moe_forward_tp1(x, topk_weights, topk_ids, layer)
            if dispatch is not None:
                out = slice_zero_tim_token_rows(out, dispatch)
            return out

        activation_str = self._tpu_activation_str
        assert activation_str is not None, (
            "[moe] process_weights_after_loading did not run for this layer"
        )
        # Step 1: Routing
        # Quantization-independent routing decision (simulation override ->
        # custom_routing_function -> select_experts); shared across all TPU MoE
        # methods so the routing-simulation hook lives in exactly one place.
        topk_weights, topk_ids = moe_routing.route(
            layer,
            x,
            router_logits,
            topk_weights_float32=self._tpu_topk_weights_float32,
        )

        row_info = None
        if self._skip_padded_tokens:
            # Rows at index >= the local valid-token count are padding. The
            # runner allocates the count whenever it turns skipping on.
            row_info = token_padding.get_local_valid_tokens()
            assert row_info is not None, "TokenPaddingState tracks no valid tokens"
        kwargs: dict[str, Any] = {
            "topk_weights_float32": self._tpu_topk_weights_float32,
            "hidden_states": x,
            "w1": layer.w13_weight,
            "w2": layer.w2_weight,
            "w1_scale": None,
            "w2_scale": None,
            "w1_bias": getattr(layer, "w13_bias", None),
            "w2_bias": getattr(layer, "w2_bias", None),
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "experts_start": layer._experts_start,
            "topk": layer.moe_config.experts_per_token,
            "activation": activation_str,
            "skip_padded_tokens": self._skip_padded_tokens,
            "row_info": row_info,
        }
        if enable_pipelined_collective_and_compute():
            return pipelined_fused_moe_gmm(**kwargs)

        return fused_moe_gmm(**kwargs)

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
"""Standalone autoregressive BF16 draft-model proposer for TPU speculative decoding.

Supports two configurations under vLLM's ``speculative_config.method="draft_model"``:
1. **BF16 self-draft** (``draft_model == target_model`` and ``draft_tp == target_tp``):
   aliases all dense BF16 weights, embeddings, norms, and lm_head directly from
   the target model with zero extra weight HBM. Under ``TPU_ZERO_TIM_MODE != "off"``,
   the target runs Zero-TIM Ozaki int8-slice kernels (reading ``_ozaki_*`` buffers)
   while the draft runs standard BF16 kernels inside ``zero_tim_bypass()`` (reading
   the shared BF16 ``weight`` tensors in canonical ``[K, N]`` layout).
2. **Smaller same-family BF16 draft** (e.g. Qwen3-0.6B BF16 drafting for Qwen3-8B
   ``w8_oz2``): loads the separate draft checkpoint in BF16 inside
   ``zero_tim_bypass()``.

Both variants maintain delta-only draft KV caches (prefill ``L+1``, 1 token on
``a < K``, 2 tokens ``[d_K, bonus]`` on ``a == K``, then ``K-1`` 1-token BF16
decode steps), enforce exact ``DECODE`` vs ``MIXED`` RPA ``request_distribution``,
pad to fixed compile buckets for zero steady-state recompilation, and supply
exact FP32 ``draft_probs`` to ``RejectionSampler`` for non-greedy sampling.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import os
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.model_executor.utils import replace_parameter
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.kernels.zero_tim.mode_spec import zero_tim_bypass
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    SAMPLING_EPS,
    apply_temperature_fp32,
    apply_top_k_top_p,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.spec_decode.utils import (
    _force_draft_tp1,
    disable_ep_weight_filter_for_replicated_draft,
)
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)


def _static_shape_args(fn):
    """Strip Dynamo dynamic-dim stamps from tensor arguments before static compile."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        def unmark(a):
            if isinstance(a, torch.Tensor) and getattr(
                a, "_dynamo_dynamic_indices", None
            ):
                return a[:]
            return a

        return fn(
            *[unmark(a) for a in args], **{k: unmark(v) for k, v in kwargs.items()}
        )

    return wrapper


def _same_model_checkpoint(target_model_cfg: Any, draft_model_cfg: Any) -> bool:
    """True when target and draft resolve to the same checkpoint path/ID."""
    t_path = getattr(target_model_cfg, "model", None)
    d_path = getattr(draft_model_cfg, "model", None)
    if not t_path or not d_path:
        return False
    if t_path == d_path:
        return True
    try:
        return os.path.realpath(str(t_path)) == os.path.realpath(str(d_path))
    except OSError:
        return False


def compute_draft_catchup_slice(
    n_now: int,
    prev_committed_len: int | None,
    prev_kv_written_len: int,
    max_model_len: int,
) -> tuple[int, int]:
    """Compute half-open ``[start, end)`` token slice to feed draft step 0.

    Invariants:
    - First call for a request (``prev_committed_len is None``): ``start = 0``,
      feeding ``[prompt_0 .. prompt_{L-1}, t_0]`` (``L + 1`` tokens).
    - Subsequent verify call where target emitted ``m = n_now - prev_committed_len``
      committed tokens (``a = m - 1`` accepted drafts plus 1 recovered/bonus token):
      draft KV already holds valid K/V up to ``min(prev_committed_len + a,
      prev_kv_written_len)``. Thus:
        * ``a < K`` -> ``start = n_now - 1`` (1 token: ``[recovered]``)
        * ``a == K`` -> ``start = n_now - 2`` (2 tokens: ``[d_K, bonus]``)
    """
    end = min(int(n_now), int(max_model_len))
    if end <= 0:
        return 0, 0
    if prev_committed_len is None or prev_kv_written_len <= 0:
        return 0, end
    accepted = max(0, end - int(prev_committed_len) - 1)
    valid_prefix = min(int(prev_committed_len) + accepted, int(prev_kv_written_len))
    start = max(0, min(valid_prefix, end - 1))
    return start, end


def compute_draft_mamba_read_offset(
    *,
    start: int,
    prev_committed_len: int | None,
    stride: int,
) -> int:
    """Compute draft Mamba checkpoint read offset for Step 0 catchup.

    During the previous ``propose()``, draft Mamba wrote checkpoints for token
    prefixes ``prev_committed_len + s`` into slots ``base + s`` for
    ``s in 0 .. K-1``. On the next ``propose()``, Step 0 resumes at token index
    ``start`` and writes the updated committed state back to ``base + 0``, so
    it reads from ``base + (start - prev_committed_len)`` (0 on fresh prefill).
    """
    if prev_committed_len is None or start <= 0:
        return 0
    offset = int(start) - int(prev_committed_len)
    if offset < 0 or offset >= stride:
        raise ValueError(
            f"Invalid draft Mamba rollback offset {offset} "
            f"(start={start}, prev_committed_len={prev_committed_len}, stride={stride})."
        )
    return offset


def build_draft_mamba_loop_read_offsets(
    mamba_num_blocks: int,
    stride: int,
) -> np.ndarray:
    """Build static read-offset table for draft loop steps ``s = 1 .. K-1``.

    Slot 0 (null/sentinel) and every group base slot ``base + 0`` map to ``0``;
    speculative checkpoint slots ``base + 1 .. base + stride - 1`` map to
    ``-1`` so step ``s`` (with ``state_index = base + s``) reads ``base + s - 1``
    and writes ``base + s`` without mutating any shared offset buffer.
    """
    arr = np.zeros(int(mamba_num_blocks), dtype=np.int32)
    if stride > 1:
        for base in range(1, int(mamba_num_blocks), int(stride)):
            end = min(base + int(stride), int(mamba_num_blocks))
            if base + 1 < end:
                arr[base + 1 : end] = -1
    return arr


def alias_self_draft_weights(
    draft_model: torch.nn.Module,
    target_model: torch.nn.Module,
) -> dict[str, int]:
    """Alias all BF16 weights and non-Ozaki buffers from target into draft.

    Dense 2D ``LinearBase.weight`` tensors on target (kept in ``[N, K]`` under
    Zero-TIM while Zero-TIM kernels read ``_ozaki_w*``) are transposed once
    layer-by-layer into canonical ``[K, N]`` BF16 layout with
    ``WEIGHT_FLIPPED_ATTR = True`` set on both target and draft. Routed experts
    are flipped once to the BF16 fused-GMM layout by the MoE quant method
    (``bind_bf16_self_draft``). Embeddings, ``lm_head``, and norms are aliased
    in-place with zero extra weight HBM.
    """
    target_modules = dict(target_model.named_modules())
    flipped_linears = 0
    flipped_moe = 0
    aliased_params = 0
    aliased_buffers = 0

    for mod_name, draft_mod in draft_model.named_modules():
        target_mod = target_modules.get(mod_name)
        if target_mod is None:
            raise RuntimeError(
                f"Self-draft weight aliasing failed: module {mod_name!r} "
                "not found in target model."
            )
        if draft_mod is target_mod:
            # Shared singletons (e.g. cached RotaryEmbedding from get_rope())
            # are already identical objects; never strip target's _ozaki_*
            # buffers from them (runtime dispatch is gated by zero_tim_bypass()).
            continue

        if (
            isinstance(target_mod, LinearBase)
            and "weight" in target_mod._parameters
            and target_mod._parameters["weight"] is not None
            and target_mod._parameters["weight"].dim() == 2
            and not getattr(target_mod, KEEP_VLLM_LAYOUT_ATTR, False)
        ):
            if not getattr(target_mod, WEIGHT_FLIPPED_ATTR, False):
                w_kn = target_mod.weight.data.transpose(0, 1).contiguous()
                replace_parameter(
                    target_mod,
                    "weight",
                    torch.nn.Parameter(w_kn, requires_grad=False),
                )
                setattr(target_mod, WEIGHT_FLIPPED_ATTR, True)
                if target_mod.weight.device.type == "tpu":
                    synchronize_tensors([target_mod.weight])
                flipped_linears += 1
            setattr(draft_mod, WEIGHT_FLIPPED_ATTR, True)

        if isinstance(target_mod, RoutedExperts):
            w13 = target_mod._parameters.get("w13_weight")
            if w13 is None or w13.numel() == 0:
                raise RuntimeError(
                    f"Self-draft MoE {mod_name!r}: target BF16 expert weights are "
                    "absent (TPU_ZERO_TIM_FREE_BF16=1 is incompatible with BF16 self-draft)."
                )
            bind = getattr(draft_mod.quant_method, "bind_bf16_self_draft", None)
            if bind is None:
                raise RuntimeError(
                    f"Self-draft MoE {mod_name!r}: quant method "
                    f"{type(draft_mod.quant_method).__name__} cannot share BF16 experts."
                )
            was_k_major = bool(getattr(target_mod, "_ozaki_moe_k_major", False))
            bind(draft_mod, target_mod)
            flipped_moe += int(not was_k_major)

        for p_name in list(draft_mod._parameters.keys()):
            if p_name not in target_mod._parameters:
                raise RuntimeError(
                    f"Self-draft parameter mismatch at {mod_name}.{p_name}"
                )
            draft_mod._parameters[p_name] = target_mod._parameters[p_name]
            if target_mod._parameters[p_name] is not None:
                aliased_params += 1

        for b_name, buf in list(draft_mod._buffers.items()):
            if b_name.startswith("_ozaki_"):
                del draft_mod._buffers[b_name]
                continue
            if b_name in target_mod._buffers and target_mod._buffers[b_name] is not None:
                draft_mod._buffers[b_name] = target_mod._buffers[b_name]
                aliased_buffers += 1
            elif buf is not None and buf.is_meta:
                raise RuntimeError(
                    f"Self-draft buffer {mod_name}.{b_name} remained on meta device"
                )

    for p_name, param in draft_model.named_parameters():
        if param.is_meta:
            raise RuntimeError(f"Self-draft parameter {p_name} remained on meta device")
    for mod_name, mod in draft_model.named_modules():
        if hasattr(mod, "_ozaki_w0") or hasattr(mod, "_ozaki_lm_w0"):
            raise RuntimeError(
                f"Self-draft module {mod_name} unexpectedly carries _ozaki buffers"
            )

    return {
        "flipped_linears": flipped_linears,
        "flipped_moe": flipped_moe,
        "aliased_params": aliased_params,
        "aliased_buffers": aliased_buffers,
    }


def _greedy_from_selected_impl(
    draft_model: torch.nn.Module,
    selected: torch.Tensor,
) -> torch.Tensor:
    logits = cast(Any, draft_model).compute_logits(selected)
    return torch.argmax(logits, dim=-1).to(torch.int32)


def _select_and_greedy_impl(
    draft_model: torch.nn.Module,
    hidden: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    selected = torch.index_select(hidden, 0, indices)
    return _greedy_from_selected_impl(draft_model, selected)


def _prob_sample_from_selected_impl(
    draft_model: torch.nn.Module,
    selected: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    sample_u: torch.Tensor,
    apply_topk_topp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = cast(Any, draft_model).compute_logits(selected)
    is_greedy = temperatures.squeeze(-1) <= SAMPLING_EPS
    greedy_ids = torch.argmax(logits, dim=-1).to(torch.int32)
    scaled = apply_temperature_fp32(logits, temperatures)
    masked = apply_top_k_top_p(scaled, top_k, top_p, 0) if apply_topk_topp else scaled
    probs = torch.softmax(masked, dim=-1)
    safe_u = torch.clamp(
        sample_u,
        min=torch.finfo(probs.dtype).tiny,
        max=1.0 - torch.finfo(probs.dtype).eps,
    )
    exp_noise = -torch.log(safe_u)
    sampled_ids = torch.argmax(
        probs / (exp_noise + torch.finfo(probs.dtype).tiny), dim=-1
    ).to(torch.int32)
    tok_ids = torch.where(is_greedy, greedy_ids, sampled_ids)
    one_hot = torch.nn.functional.one_hot(
        greedy_ids.to(torch.int64), num_classes=probs.shape[-1]
    ).to(probs.dtype)
    probs = torch.where(is_greedy.unsqueeze(-1), one_hot, probs)
    return tok_ids, probs


def _select_and_prob_sample_impl(
    draft_model: torch.nn.Module,
    hidden: torch.Tensor,
    indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    sample_u: torch.Tensor,
    apply_topk_topp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    selected = torch.index_select(hidden, 0, indices)
    return _prob_sample_from_selected_impl(
        draft_model,
        selected,
        temperatures,
        top_k,
        top_p,
        sample_u,
        apply_topk_topp,
    )


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _gather_hidden_compiled(
    hidden: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return torch.index_select(hidden, 0, indices)


def _gather_draft_probs_impl(
    flat_draft_probs: torch.Tensor,
    src_indices: torch.Tensor,
) -> torch.Tensor:
    return torch.index_select(flat_draft_probs, 0, src_indices)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _gather_draft_probs_compiled(
    flat_draft_probs: torch.Tensor,
    src_indices: torch.Tensor,
) -> torch.Tensor:
    return _gather_draft_probs_impl(flat_draft_probs, src_indices)


def _pad_1d_zero_impl(x: torch.Tensor, target_len: int) -> torch.Tensor:
    n = x.shape[0]
    if target_len <= n:
        return x[:target_len]
    return torch.nn.functional.pad(x, (0, target_len - n))


def _loop_advance_impl(
    next_tokens: torch.Tensor,
    prev_positions: torch.Tensor,
    prev_seq_lens: torch.Tensor,
    active_mask: torch.Tensor,
    max_pos: int,
    loop_padded_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    next_positions = torch.where(
        active_mask,
        torch.clamp(prev_positions + 1, max=max_pos),
        torch.zeros_like(prev_positions),
    )
    next_seq_lens = torch.where(
        active_mask,
        torch.clamp(prev_seq_lens + 1, max=max_pos + 1),
        torch.zeros_like(prev_seq_lens),
    )
    padded_ids = _pad_1d_zero_impl(next_tokens, loop_padded_tokens)
    padded_pos = _pad_1d_zero_impl(next_positions, loop_padded_tokens)
    return padded_ids, padded_pos, next_positions, next_seq_lens


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _loop_advance_compiled(
    next_tokens: torch.Tensor,
    prev_positions: torch.Tensor,
    prev_seq_lens: torch.Tensor,
    active_mask: torch.Tensor,
    max_pos: int,
    loop_padded_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _loop_advance_impl(
        next_tokens,
        prev_positions,
        prev_seq_lens,
        active_mask,
        max_pos,
        loop_padded_tokens,
    )


class DraftModelProposer:
    """BF16 standalone autoregressive draft proposer (self-draft & small-draft)."""

    def __init__(
        self,
        runner: TPUModelRunner,
        vllm_config: VllmConfig,
    ):
        self.runner = runner
        self.vllm_config = vllm_config
        spec_cfg = vllm_config.speculative_config
        assert spec_cfg is not None
        self.speculative_config = spec_cfg
        self.num_speculative_tokens = int(spec_cfg.num_speculative_tokens)
        if self.num_speculative_tokens <= 0:
            raise ValueError(
                f"draft_model requires num_speculative_tokens >= 1, got {self.num_speculative_tokens}"
            )

        target_tp = int(vllm_config.parallel_config.tensor_parallel_size)
        draft_tp = spec_cfg.draft_tensor_parallel_size
        if draft_tp is None:
            draft_tp = target_tp
            spec_cfg.draft_tensor_parallel_size = draft_tp
        if draft_tp not in (1, target_tp):
            raise ValueError(
                f"draft_model draft_tensor_parallel_size={draft_tp} is unsupported "
                f"on TPU: must be 1 or {target_tp} (target tensor_parallel_size)."
            )
        self._draft_replicated = draft_tp == 1
        self._draft_tp_matches_target = draft_tp == target_tp
        self._self_draft = (
            self._draft_tp_matches_target
            and _same_model_checkpoint(
                vllm_config.model_config, spec_cfg.draft_model_config
            )
            and getattr(vllm_config.model_config, "quantization", None) is None
            and getattr(spec_cfg.draft_model_config, "quantization", None) is None
        )

        self.draft_model: torch.nn.Module | None = None
        self.draft_vllm_config: VllmConfig = vllm_config
        self._draft_attn_layer_names: set[str] | None = None
        self._draft_mamba_layer_names: set[str] = set()
        self._draft_kv_group_id: int | None = None
        self._draft_mamba_loop_read_offsets_dev: torch.Tensor | None = None
        self._draft_mamba_loop_read_offsets_key: tuple[int, int] | None = None

        # Delta-only draft KV tracking per active request.
        self._last_committed_len: dict[str, int] = {}
        self._draft_kv_written_len: dict[str, int] = {}

        # Non-greedy exact Leviathan rejection-sampling draft_probs state.
        # Stores [padded_nr * k, V] FP32 tensor from the most recent propose().
        self._draft_probs_flat: torch.Tensor | None = None
        self._draft_probs_k: int = 0
        self._last_draft_req_to_row: dict[str, int] = {}
        self._last_draft_had_probs: bool = False

        # Compiled wrappers bound after load_model().
        self._compiled_greedy: Any = None
        self._compiled_prob: Any = None
        self._compiled_stack_probs: Any = None

        # Lightweight profiling counters (sync barriers opt-in via env var).
        from vllm_torchtpu import envs

        self._sync_timing = bool(envs.VLLM_TPU_DRAFT_SYNC_TIMING)
        self.stats: dict[str, float | int] = {
            "propose_calls": 0,
            "step0_decode_calls": 0,
            "step0_mixed_calls": 0,
            "step0_tokens_total": 0,
            "step0_s": 0.0,
            "loop_s": 0.0,
            "d2h_s": 0.0,
            "self_draft": int(self._self_draft),
        }

        logger.info(
            "DraftModelProposer initialized: mode=%s, K=%d, draft_tp=%d (target_tp=%d)",
            "self-draft-bf16-shared" if self._self_draft else "separate-draft-bf16",
            self.num_speculative_tokens,
            draft_tp,
            target_tp,
        )

    @property
    def is_self_draft(self) -> bool:
        return self._self_draft

    def reset_stats(self) -> None:
        self.stats.update(
            {
                "propose_calls": 0,
                "step0_decode_calls": 0,
                "step0_mixed_calls": 0,
                "step0_tokens_total": 0,
                "step0_s": 0.0,
                "loop_s": 0.0,
                "d2h_s": 0.0,
            }
        )

    def discard_requests(self, req_ids: Iterable[str]) -> None:
        """Clear per-request draft KV and draft_probs bookkeeping on finish/preempt."""
        for req_id in req_ids:
            self._last_committed_len.pop(req_id, None)
            self._draft_kv_written_len.pop(req_id, None)
            self._last_draft_req_to_row.pop(req_id, None)

    def load_model(self, target_model: torch.nn.Module) -> None:
        """Build or load the BF16 draft model inside zero_tim_bypass()."""
        target_attn_layer_names = set(
            get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase).keys()
        )
        target_mamba_layer_names = set(
            get_layers_from_vllm_config(self.vllm_config, MambaBase).keys()
        )

        draft_tp1_ctx = (
            _force_draft_tp1()
            if (self._draft_replicated and not self._draft_tp_matches_target)
            else contextlib.nullcontext()
        )
        draft_vllm_config = copy.copy(self.vllm_config)
        if self._draft_replicated and not self._draft_tp_matches_target:
            disable_ep_weight_filter_for_replicated_draft(draft_vllm_config)

        draft_model_config = copy.copy(self.speculative_config.draft_model_config)
        draft_model_config.runner_type = "draft"
        draft_vllm_config.model_config = draft_model_config

        draft_compilation_config = copy.copy(self.vllm_config.compilation_config)
        draft_compilation_config.inductor_compile_config = copy.copy(
            self.vllm_config.compilation_config.inductor_compile_config
        )
        draft_compilation_config.inductor_compile_config["_vllm_model_tag"] = (
            "draft_model"
        )
        draft_vllm_config.compilation_config = draft_compilation_config
        self.draft_vllm_config = draft_vllm_config

        with (
            zero_tim_bypass(),
            set_model_tag("draft_model"),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
            ),
            set_current_vllm_config(self.draft_vllm_config),
            draft_tp1_ctx,
        ):
            if self._self_draft:
                self.draft_model = self._build_self_draft_model(
                    target_model, draft_model_config
                )
            else:
                model_loader = get_model_loader(self.vllm_config.load_config)
                self.draft_model = model_loader.load_model(
                    vllm_config=self.draft_vllm_config,
                    model_config=draft_model_config,
                    prefix="draft_model",
                )

        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config, AttentionLayerBase
        )
        all_mamba_layers = get_layers_from_vllm_config(self.vllm_config, MambaBase)
        draft_mamba_layer_names = set(all_mamba_layers.keys()) - target_mamba_layer_names
        draft_attn_layer_names = (
            set(all_attn_layers.keys()) - target_attn_layer_names
        ) - draft_mamba_layer_names
        if not draft_attn_layer_names and not draft_mamba_layer_names:
            raise RuntimeError(
                "DraftModelProposer failed to register distinct draft attention/Mamba "
                "layers (got 0 new layers in static_forward_context)."
            )
        if draft_mamba_layer_names and getattr(self.runner, "_unified_kv_layout", False):
            raise NotImplementedError(
                "DraftModelProposer with Mamba/GDN layers requires the compact Mamba "
                "layout (set TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0)."
            )
        for name in draft_attn_layer_names:
            all_attn_layers[name].is_draft_layer = True
        for name in draft_mamba_layer_names:
            all_mamba_layers[name].is_draft_layer = True
        self._draft_attn_layer_names = draft_attn_layer_names
        self._draft_mamba_layer_names = draft_mamba_layer_names
        self._bind_compiled_helpers()
        logger.info(
            "DraftModelProposer loaded (%s): %d draft attention layers, "
            "%d draft Mamba layers registered.",
            "self-draft" if self._self_draft else "separate-draft",
            len(draft_attn_layer_names),
            len(draft_mamba_layer_names),
        )

    def _build_self_draft_model(
        self,
        target_model: torch.nn.Module,
        draft_model_config: Any,
    ) -> torch.nn.Module:
        """Construct self-draft skeleton on meta device and alias target BF16 weights."""
        with set_default_torch_dtype(draft_model_config.dtype):
            try:
                with torch.device("meta"):
                    draft_model = cast(
                        torch.nn.Module,
                        initialize_model(
                            vllm_config=self.draft_vllm_config,
                            model_config=draft_model_config,
                            prefix="draft_model",
                        ),
                    )
            except Exception as exc:
                logger.warning(
                    "Meta-device self-draft init failed (%s); falling back to %s.",
                    exc,
                    self.runner.device,
                )
                with self.runner.device:
                    draft_model = cast(
                        torch.nn.Module,
                        initialize_model(
                            vllm_config=self.draft_vllm_config,
                            model_config=draft_model_config,
                            prefix="draft_model",
                        ),
                    )
        info = alias_self_draft_weights(draft_model, target_model)
        logger.info(
            "BF16 self-draft weight sharing active: flipped_linears=%d, flipped_moe=%d, "
            "aliased_params=%d, aliased_buffers=%d (0 extra weight HBM).",
            info["flipped_linears"],
            info["flipped_moe"],
            info["aliased_params"],
            info["aliased_buffers"],
        )
        return draft_model.eval()

    def _bind_compiled_helpers(self) -> None:
        draft_model = self.draft_model
        assert draft_model is not None

        @_static_shape_args
        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def _greedy(selected: torch.Tensor) -> torch.Tensor:
            with zero_tim_bypass():
                return _greedy_from_selected_impl(draft_model, selected)

        @_static_shape_args
        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def _prob(
            selected: torch.Tensor,
            temperatures: torch.Tensor,
            top_k: torch.Tensor,
            top_p: torch.Tensor,
            sample_u: torch.Tensor,
            apply_topk_topp: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            with zero_tim_bypass():
                return _prob_sample_from_selected_impl(
                    draft_model,
                    selected,
                    temperatures,
                    top_k,
                    top_p,
                    sample_u,
                    apply_topk_topp,
                )

        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def _stack_probs(*steps: torch.Tensor) -> torch.Tensor:
            stacked = torch.stack(steps, dim=1)
            return stacked.reshape(-1, stacked.shape[-1])

        self._compiled_greedy = _greedy
        self._compiled_prob = _prob
        self._compiled_stack_probs = _stack_probs

    def _resolve_draft_kv_group_id(self) -> int:
        if self._draft_kv_group_id is not None:
            return self._draft_kv_group_id
        assert self._draft_attn_layer_names is not None
        for group_list in self.runner.attn_groups:
            for group in group_list:
                if any(n in self._draft_attn_layer_names for n in group.layer_names):
                    self._draft_kv_group_id = int(group.kv_cache_group_id)
                    return self._draft_kv_group_id
        raise RuntimeError("Could not find KV cache group for draft attention layers.")

    def _get_draft_mamba_num_blocks(self) -> int:
        ro = getattr(self.runner, "mamba_slot_read_offsets", None)
        if ro is not None:
            return int(ro.shape[0])
        num_blocks = getattr(self.runner, "_mamba_num_blocks", None)
        if num_blocks is not None and int(num_blocks) > 0:
            return int(num_blocks)
        stride = int(
            getattr(self.runner, "_mamba_slot_stride", self.num_speculative_tokens + 1)
        )
        return int(self.runner.max_num_reqs) * stride + 1

    def _get_draft_mamba_loop_read_offsets(
        self, mamba_num_blocks: int, stride: int
    ) -> torch.Tensor:
        key = (int(mamba_num_blocks), int(stride))
        if (
            self._draft_mamba_loop_read_offsets_dev is None
            or self._draft_mamba_loop_read_offsets_key != key
        ):
            arr = build_draft_mamba_loop_read_offsets(*key)
            self._draft_mamba_loop_read_offsets_dev = torch.from_numpy(arr).to(
                self.runner.device
            )
            self._draft_mamba_loop_read_offsets_key = key
        return self._draft_mamba_loop_read_offsets_dev

    def _build_draft_attn_metadata(
        self,
        *,
        positions_dev: torch.Tensor,
        block_tables_dev: torch.Tensor,
        seq_lens_dev: torch.Tensor,
        query_start_loc_dev: torch.Tensor,
        request_distribution_dev: torch.Tensor,
        mamba_state_indices_dev: torch.Tensor | None = None,
        mamba_slot_read_offsets_dev: torch.Tensor | None = None,
    ) -> dict[str, AttentionMetadata]:
        assert self._draft_attn_layer_names is not None
        md = AttentionMetadata(
            input_positions=positions_dev,
            block_tables=block_tables_dev,
            seq_lens=seq_lens_dev,
            query_start_loc=query_start_loc_dev,
            request_distribution=request_distribution_dev,
            mamba_state_indices=mamba_state_indices_dev,
            mamba_slot_read_offsets=mamba_slot_read_offsets_dev,
        )
        all_names = self._draft_attn_layer_names | self._draft_mamba_layer_names
        return {name: md for name in all_names}

    def _run_draft_forward(
        self,
        input_ids_dev: torch.Tensor,
        positions_dev: torch.Tensor,
        attn_metadata: dict[str, AttentionMetadata],
    ) -> torch.Tensor:
        assert self.draft_model is not None
        num_tokens = int(input_ids_dev.shape[0])
        with (
            zero_tim_bypass(),
            set_model_tag("draft_model"),
            set_forward_context(
                attn_metadata,
                self.draft_vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=self.runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
            ),
        ):
            out = self.draft_model(input_ids=input_ids_dev, positions=positions_dev)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return out

    def _sample_draft_step(
        self,
        hidden: torch.Tensor,
        indices_dev: torch.Tensor,
        *,
        all_greedy: bool,
        temps_dev: torch.Tensor | None,
        top_k_dev: torch.Tensor | None,
        top_p_dev: torch.Tensor | None,
        apply_topk_topp: bool,
        sampling_generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        use_compiled = not self.runner.enforce_eager and hidden.device.type == "tpu"
        if all_greedy:
            if use_compiled:
                selected = _gather_hidden_compiled(hidden, indices_dev)
                tok_ids = self._compiled_greedy(selected)
            else:
                with zero_tim_bypass():
                    tok_ids = _select_and_greedy_impl(
                        cast(torch.nn.Module, self.draft_model), hidden, indices_dev
                    )
            return tok_ids, None

        assert temps_dev is not None and top_k_dev is not None and top_p_dev is not None
        sample_u = torch.rand(
            (int(indices_dev.shape[0]), int(self.runner.vocab_size)),
            dtype=torch.float32,
            device=hidden.device,
            generator=sampling_generator,
        )
        if use_compiled:
            selected = _gather_hidden_compiled(hidden, indices_dev)
            return self._compiled_prob(
                selected,
                temps_dev,
                top_k_dev,
                top_p_dev,
                sample_u,
                apply_topk_topp,
            )
        with zero_tim_bypass():
            return _select_and_prob_sample_impl(
                cast(torch.nn.Module, self.draft_model),
                hidden,
                indices_dev,
                temps_dev,
                top_k_dev,
                top_p_dev,
                sample_u,
                apply_topk_topp,
            )

    def _build_sampling_params_for_active(
        self,
        active_req_indices: list[int],
        padded_nr: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Stage padded [padded_nr, 1] sampling params for active draft rows."""
        ib = self.runner.input_batch
        vocab_size = int(self.runner.vocab_size)
        temps_cpu = torch.ones(padded_nr, dtype=torch.float32)
        top_k_cpu = torch.zeros(padded_nr, dtype=torch.int32)
        top_p_cpu = torch.ones(padded_nr, dtype=torch.float32)

        idx_t = torch.tensor(active_req_indices, dtype=torch.long)
        n_act = len(active_req_indices)
        temps_cpu[:n_act].copy_(ib.temperature_cpu_tensor.index_select(0, idx_t))
        raw_top_k = ib.top_k_cpu_tensor.index_select(0, idx_t)
        top_k_cpu[:n_act].copy_(
            torch.where(
                (raw_top_k <= 0) | (raw_top_k >= vocab_size),
                torch.zeros_like(raw_top_k),
                raw_top_k,
            )
        )
        top_p_cpu[:n_act].copy_(ib.top_p_cpu_tensor.index_select(0, idx_t))
        apply_topk_topp = bool(
            (top_k_cpu[:n_act] > 0).any().item()
            or (top_p_cpu[:n_act] < 1.0).any().item()
        )
        dev = self.runner.device
        return (
            temps_cpu.unsqueeze(1).to(dev, non_blocking=True),
            top_k_cpu.unsqueeze(1).to(dev, non_blocking=True),
            top_p_cpu.unsqueeze(1).to(dev, non_blocking=True),
            apply_topk_topp,
        )

    def _draft_attn_num_reqs(self) -> int:
        """Fixed request-table width for draft attention metadata (1 graph per token bucket)."""
        return max(
            int(getattr(self.runner, "num_reqs_max_model_len", self.runner.max_num_reqs)),
            int(self.runner.max_num_reqs),
        )

    def _stage_block_tables(
        self,
        active_req_indices: list[int],
        attn_nr: int,
    ) -> torch.Tensor:
        gid = self._resolve_draft_kv_group_id()
        bt_obj = self.runner.input_batch.block_table[gid]
        src_bt = bt_obj.get_cpu_tensor()
        max_blocks = int(bt_obj.max_num_blocks_per_req)
        bt_cpu = torch.zeros((attn_nr, max_blocks), dtype=torch.int32)
        for row, req_idx in enumerate(active_req_indices):
            bt_cpu[row].copy_(src_bt[req_idx, :max_blocks])
        return bt_cpu.reshape(-1).to(self.runner.device, non_blocking=True)

    @torch.no_grad()
    def propose(
        self,
        sampled_token_ids: list[list[int]],
        discard_sampled_tokens_req_indices: list[int] | None = None,
        scheduler_output: Any = None,
    ) -> list[list[int]]:
        """Propose ``K`` draft tokens per active request using the BF16 draft model."""
        from vllm_torchtpu.runner.tpu_runner import (
            _get_padded_num_reqs_with_upper_limit,
            _get_padded_token_len,
        )

        del sampled_token_ids  # Committed tokens already live in input_batch.token_ids_cpu
        runner = self.runner
        ib = runner.input_batch
        num_reqs = int(ib.num_reqs)
        k = self.num_speculative_tokens
        if scheduler_output is not None:
            sched_k = getattr(scheduler_output, "num_spec_tokens_to_schedule", None)
            if sched_k is not None and int(sched_k) < k:
                k = int(sched_k)
        if num_reqs == 0 or k <= 0:
            self._last_draft_had_probs = False
            self._last_draft_req_to_row.clear()
            return [[] for _ in range(num_reqs)]

        discard_set = set(discard_sampled_tokens_req_indices or ())
        max_model_len = int(runner.max_model_len)
        max_step_tokens = int(runner.num_tokens_paddings[-1])

        active_req_indices: list[int] = []
        active_req_ids: list[str] = []
        catchup_slices: list[tuple[int, int]] = []
        prev_committed_list: list[int | None] = []
        n_now_list: list[int] = []

        for req_idx in range(num_reqs):
            if req_idx in discard_set:
                continue
            req_id = cast(str, ib.req_ids[req_idx])
            n_now = int(ib.num_tokens_no_spec[req_idx])
            if n_now <= 0 or n_now >= max_model_len:
                continue
            prev_committed = self._last_committed_len.get(req_id)
            start, end = compute_draft_catchup_slice(
                n_now=n_now,
                prev_committed_len=prev_committed,
                prev_kv_written_len=self._draft_kv_written_len.get(req_id, 0),
                max_model_len=max_model_len,
            )
            if end <= start:
                continue
            active_req_indices.append(req_idx)
            active_req_ids.append(req_id)
            catchup_slices.append((start, end))
            prev_committed_list.append(prev_committed)
            n_now_list.append(end)

        if not active_req_indices:
            self._last_draft_had_probs = False
            self._last_draft_req_to_row.clear()
            return [[] for _ in range(num_reqs)]

        num_active = len(active_req_indices)
        padded_nr = _get_padded_num_reqs_with_upper_limit(
            num_active, int(runner.max_num_reqs)
        )
        attn_nr = self._draft_attn_num_reqs()
        dev = runner.device

        has_draft_mamba = bool(self._draft_mamba_layer_names)
        base_slots_list: list[int] = []
        step0_mamba_offsets: list[int] = []
        base_slots_cpu: np.ndarray | None = None
        mamba_num_blocks = 0
        mamba_stride = int(
            getattr(runner, "_mamba_slot_stride", self.num_speculative_tokens + 1)
        )
        if has_draft_mamba:
            slot_map = getattr(runner, "_mamba_slot_by_req_id", {})
            mamba_num_blocks = self._get_draft_mamba_num_blocks()
            base_slots_cpu = np.zeros(attn_nr, dtype=np.int32)
            for row, (req_id, (st, _), pcl) in enumerate(
                zip(active_req_ids, catchup_slices, prev_committed_list)
            ):
                base_slot = slot_map.get(req_id)
                if base_slot is None:
                    raise RuntimeError(
                        f"DraftModelProposer: missing Mamba slot for req_id={req_id!r}."
                    )
                base_slots_list.append(int(base_slot))
                base_slots_cpu[row] = int(base_slot)
                step0_mamba_offsets.append(
                    compute_draft_mamba_read_offset(
                        start=st, prev_committed_len=pcl, stride=mamba_stride
                    )
                )
        all_greedy = bool(ib.all_greedy)
        sampling_generator = None if all_greedy else runner._get_sampling_generator()
        temps_dev = top_k_dev = top_p_dev = None
        apply_topk_topp = False
        if not all_greedy:
            temps_dev, top_k_dev, top_p_dev, apply_topk_topp = (
                self._build_sampling_params_for_active(active_req_indices, padded_nr)
            )

        bt_all_dev = self._stage_block_tables(active_req_indices, attn_nr)
        token_ids_np = ib.token_ids_cpu

        # ----------------- Step 0: delta-only catchup forward -----------------
        t0 = time.perf_counter()
        total_catchup_tokens = sum(end - start for start, end in catchup_slices)
        self.stats["propose_calls"] = int(self.stats["propose_calls"]) + 1
        self.stats["step0_tokens_total"] = (
            int(self.stats["step0_tokens_total"]) + total_catchup_tokens
        )

        step0_last_hidden: torch.Tensor | None = None
        step0_last_indices_dev: torch.Tensor | None = None

        if total_catchup_tokens <= max_step_tokens:
            padded_toks = _get_padded_token_len(
                runner.num_tokens_paddings, total_catchup_tokens
            )
            ids_cpu = np.zeros(padded_toks, dtype=np.int32)
            pos_cpu = np.zeros(padded_toks, dtype=np.int32)
            seq_lens_cpu = np.zeros(attn_nr, dtype=np.int32)
            qsl_cpu = np.zeros(attn_nr + 1, dtype=np.int32)
            last_idx_cpu = np.zeros(padded_nr, dtype=np.int32)

            cursor = 0
            all_q1 = True
            for row, (req_idx, (start, end)) in enumerate(
                zip(active_req_indices, catchup_slices)
            ):
                q_len = end - start
                if q_len != 1:
                    all_q1 = False
                ids_cpu[cursor : cursor + q_len] = token_ids_np[req_idx, start:end]
                pos_cpu[cursor : cursor + q_len] = np.arange(
                    start, end, dtype=np.int32
                )
                seq_lens_cpu[row] = end
                qsl_cpu[row] = cursor
                last_idx_cpu[row] = cursor + q_len - 1
                cursor += q_len
            qsl_cpu[num_active:] = cursor

            if all_q1:
                req_dist_cpu = np.array(
                    [num_active, num_active, num_active], dtype=np.int32
                )
                self.stats["step0_decode_calls"] = (
                    int(self.stats["step0_decode_calls"]) + 1
                )
            else:
                req_dist_cpu = np.array([0, 0, num_active], dtype=np.int32)
                self.stats["step0_mixed_calls"] = (
                    int(self.stats["step0_mixed_calls"]) + 1
                )

            mamba_si_dev = None
            mamba_ro_dev = None
            if has_draft_mamba:
                assert base_slots_cpu is not None
                mamba_ro_cpu = np.zeros(mamba_num_blocks, dtype=np.int32)
                for b_slot, r_off in zip(base_slots_list, step0_mamba_offsets):
                    mamba_ro_cpu[b_slot] = r_off
                mamba_si_dev = torch.from_numpy(base_slots_cpu).to(
                    dev, non_blocking=True
                )
                mamba_ro_dev = torch.from_numpy(mamba_ro_cpu).to(dev, non_blocking=True)

            attn_md = self._build_draft_attn_metadata(
                positions_dev=torch.from_numpy(pos_cpu).to(dev, non_blocking=True),
                block_tables_dev=bt_all_dev,
                seq_lens_dev=torch.from_numpy(seq_lens_cpu).to(dev, non_blocking=True),
                query_start_loc_dev=torch.from_numpy(qsl_cpu).to(
                    dev, non_blocking=True
                ),
                request_distribution_dev=torch.from_numpy(req_dist_cpu).to(
                    dev, non_blocking=True
                ),
                mamba_state_indices_dev=mamba_si_dev,
                mamba_slot_read_offsets_dev=mamba_ro_dev,
            )
            step0_last_hidden = self._run_draft_forward(
                torch.from_numpy(ids_cpu).to(dev, non_blocking=True),
                cast(torch.Tensor, attn_md[next(iter(attn_md))].input_positions),
                attn_md,
            )
            step0_last_indices_dev = torch.from_numpy(last_idx_cpu).to(
                dev, non_blocking=True
            )
        else:
            # Rare chunked prefill catchup when sum(L+1) > max_num_batched_tokens.
            # Process requests in sub-batches (or sub-chunks for single long prompts)
            # and assemble [padded_nr, H] last-token hidden states.
            self.stats["step0_mixed_calls"] = (
                int(self.stats["step0_mixed_calls"]) + 1
            )
            hsize = int(self.draft_vllm_config.model_config.get_hidden_size())
            assembled_rows = _get_padded_token_len(
                runner.num_tokens_paddings, padded_nr
            )
            assembled_hidden = torch.zeros(
                (assembled_rows, hsize),
                dtype=runner._hidden_states_dtype,
                device=dev,
            )
            row = 0
            while row < num_active:
                req_idx = active_req_indices[row]
                start, end = catchup_slices[row]
                if end - start > max_step_tokens:
                    # Single request longer than max_step_tokens: chunk sequentially.
                    bt_single = self._stage_block_tables([req_idx], attn_nr)
                    chunk_start = start
                    last_h: torch.Tensor | None = None
                    while chunk_start < end:
                        chunk_end = min(chunk_start + max_step_tokens, end)
                        q_len = chunk_end - chunk_start
                        p_toks = _get_padded_token_len(
                            runner.num_tokens_paddings, q_len
                        )
                        ids_c = np.zeros(p_toks, dtype=np.int32)
                        pos_c = np.zeros(p_toks, dtype=np.int32)
                        ids_c[:q_len] = token_ids_np[req_idx, chunk_start:chunk_end]
                        pos_c[:q_len] = np.arange(chunk_start, chunk_end, dtype=np.int32)
                        sl_c = np.zeros(attn_nr, dtype=np.int32)
                        sl_c[0] = chunk_end
                        qsl_c = np.zeros(attn_nr + 1, dtype=np.int32)
                        qsl_c[1:] = q_len
                        rd_c = np.array([0, 0, 1], dtype=np.int32)
                        mamba_si_c_dev = None
                        mamba_ro_c_dev = None
                        if has_draft_mamba:
                            b_slot = base_slots_list[row]
                            mamba_si_c = np.zeros(attn_nr, dtype=np.int32)
                            mamba_si_c[0] = b_slot
                            mamba_ro_c = np.zeros(mamba_num_blocks, dtype=np.int32)
                            # Reset rollback offset to 0 on chunks >= 1 so each
                            # continuation chunk reads base + 0 from the prior chunk.
                            mamba_ro_c[b_slot] = (
                                step0_mamba_offsets[row] if chunk_start == start else 0
                            )
                            mamba_si_c_dev = torch.from_numpy(mamba_si_c).to(
                                dev, non_blocking=True
                            )
                            mamba_ro_c_dev = torch.from_numpy(mamba_ro_c).to(
                                dev, non_blocking=True
                            )
                        pos_d = torch.from_numpy(pos_c).to(dev, non_blocking=True)
                        md_c = self._build_draft_attn_metadata(
                            positions_dev=pos_d,
                            block_tables_dev=bt_single,
                            seq_lens_dev=torch.from_numpy(sl_c).to(
                                dev, non_blocking=True
                            ),
                            query_start_loc_dev=torch.from_numpy(qsl_c).to(
                                dev, non_blocking=True
                            ),
                            request_distribution_dev=torch.from_numpy(rd_c).to(
                                dev, non_blocking=True
                            ),
                            mamba_state_indices_dev=mamba_si_c_dev,
                            mamba_slot_read_offsets_dev=mamba_ro_c_dev,
                        )
                        h_c = self._run_draft_forward(
                            torch.from_numpy(ids_c).to(dev, non_blocking=True),
                            pos_d,
                            md_c,
                        )
                        last_h = h_c[q_len - 1]
                        chunk_start = chunk_end
                    assert last_h is not None
                    assembled_hidden[row] = last_h
                    row += 1
                else:
                    # Pack as many requests as fit into max_step_tokens.
                    sub_rows: list[int] = []
                    sub_toks = 0
                    while row < num_active:
                        q_len = catchup_slices[row][1] - catchup_slices[row][0]
                        if sub_rows and sub_toks + q_len > max_step_tokens:
                            break
                        sub_rows.append(row)
                        sub_toks += q_len
                        row += 1
                    sub_n = len(sub_rows)
                    p_toks = _get_padded_token_len(
                        runner.num_tokens_paddings, sub_toks
                    )
                    ids_c = np.zeros(p_toks, dtype=np.int32)
                    pos_c = np.zeros(p_toks, dtype=np.int32)
                    sl_c = np.zeros(attn_nr, dtype=np.int32)
                    qsl_c = np.zeros(attn_nr + 1, dtype=np.int32)
                    last_i_c = np.zeros(sub_n, dtype=np.int32)
                    cur = 0
                    for local_r, global_r in enumerate(sub_rows):
                        r_idx = active_req_indices[global_r]
                        st, en = catchup_slices[global_r]
                        ql = en - st
                        ids_c[cur : cur + ql] = token_ids_np[r_idx, st:en]
                        pos_c[cur : cur + ql] = np.arange(st, en, dtype=np.int32)
                        sl_c[local_r] = en
                        qsl_c[local_r] = cur
                        last_i_c[local_r] = cur + ql - 1
                        cur += ql
                    qsl_c[sub_n:] = cur
                    rd_c = np.array([0, 0, sub_n], dtype=np.int32)
                    mamba_si_sub_dev = None
                    mamba_ro_sub_dev = None
                    if has_draft_mamba:
                        mamba_si_sub = np.zeros(attn_nr, dtype=np.int32)
                        mamba_ro_sub = np.zeros(mamba_num_blocks, dtype=np.int32)
                        for local_r, global_r in enumerate(sub_rows):
                            b_slot = base_slots_list[global_r]
                            mamba_si_sub[local_r] = b_slot
                            mamba_ro_sub[b_slot] = step0_mamba_offsets[global_r]
                        mamba_si_sub_dev = torch.from_numpy(mamba_si_sub).to(
                            dev, non_blocking=True
                        )
                        mamba_ro_sub_dev = torch.from_numpy(mamba_ro_sub).to(
                            dev, non_blocking=True
                        )
                    bt_sub = self._stage_block_tables(
                        [active_req_indices[r] for r in sub_rows], attn_nr
                    )
                    pos_d = torch.from_numpy(pos_c).to(dev, non_blocking=True)
                    md_c = self._build_draft_attn_metadata(
                        positions_dev=pos_d,
                        block_tables_dev=bt_sub,
                        seq_lens_dev=torch.from_numpy(sl_c).to(dev, non_blocking=True),
                        query_start_loc_dev=torch.from_numpy(qsl_c).to(
                            dev, non_blocking=True
                        ),
                        request_distribution_dev=torch.from_numpy(rd_c).to(
                            dev, non_blocking=True
                        ),
                        mamba_state_indices_dev=mamba_si_sub_dev,
                        mamba_slot_read_offsets_dev=mamba_ro_sub_dev,
                    )
                    h_c = self._run_draft_forward(
                        torch.from_numpy(ids_c).to(dev, non_blocking=True),
                        pos_d,
                        md_c,
                    )
                    idx_d = torch.from_numpy(last_i_c).to(dev, non_blocking=True)
                    assembled_hidden[sub_rows[0] : sub_rows[-1] + 1] = torch.index_select(
                        h_c, 0, idx_d
                    )
            step0_last_hidden = assembled_hidden
            step0_last_indices_dev = torch.arange(
                padded_nr, dtype=torch.int32, device=dev
            )

        assert step0_last_hidden is not None and step0_last_indices_dev is not None
        d0_dev, p0_dev = self._sample_draft_step(
            step0_last_hidden,
            step0_last_indices_dev,
            all_greedy=all_greedy,
            temps_dev=temps_dev,
            top_k_dev=top_k_dev,
            top_p_dev=top_p_dev,
            apply_topk_topp=apply_topk_topp,
            sampling_generator=sampling_generator,
        )
        if self._sync_timing and dev.type == "tpu":
            synchronize_tensors([d0_dev], wait=True)
        t1 = time.perf_counter()
        self.stats["step0_s"] = float(self.stats["step0_s"]) + (t1 - t0)

        draft_tokens_steps: list[torch.Tensor] = [d0_dev]
        draft_probs_steps: list[torch.Tensor] = []
        if p0_dev is not None:
            draft_probs_steps.append(p0_dev)

        # ----------------- Steps 1..K-1: 1-token BF16 decode loop -----------------
        if k > 1:
            loop_padded_tokens = _get_padded_token_len(
                runner.num_tokens_paddings, padded_nr
            )
            prev_pos_cpu = np.zeros(attn_nr, dtype=np.int32)
            prev_sl_cpu = np.zeros(attn_nr, dtype=np.int32)
            active_mask_cpu = np.zeros(attn_nr, dtype=np.bool_)
            for row, n_now in enumerate(n_now_list):
                prev_pos_cpu[row] = n_now - 1
                prev_sl_cpu[row] = n_now
                active_mask_cpu[row] = True

            cur_pos_dev = torch.from_numpy(prev_pos_cpu).to(dev, non_blocking=True)
            cur_sl_dev = torch.from_numpy(prev_sl_cpu).to(dev, non_blocking=True)
            active_mask_dev = torch.from_numpy(active_mask_cpu).to(
                dev, non_blocking=True
            )

            loop_qsl_cpu = np.zeros(attn_nr + 1, dtype=np.int32)
            loop_qsl_cpu[: num_active + 1] = np.arange(num_active + 1, dtype=np.int32)
            loop_qsl_cpu[num_active + 1 :] = num_active
            loop_qsl_dev = torch.from_numpy(loop_qsl_cpu).to(dev, non_blocking=True)
            loop_rd_dev = torch.from_numpy(
                np.array([num_active, num_active, num_active], dtype=np.int32)
            ).to(dev, non_blocking=True)
            loop_sel_idx_dev = torch.arange(padded_nr, dtype=torch.int32, device=dev)

            use_compiled_adv = not runner.enforce_eager and dev.type == "tpu"
            prev_tok_dev = d0_dev
            max_pos = max_model_len - 1

            loop_mamba_ro_dev = (
                self._get_draft_mamba_loop_read_offsets(mamba_num_blocks, mamba_stride)
                if has_draft_mamba
                else None
            )

            for _step in range(1, k):
                if use_compiled_adv:
                    (
                        loop_ids_dev,
                        loop_pos_dev,
                        cur_pos_dev,
                        cur_sl_dev,
                    ) = _loop_advance_compiled(
                        prev_tok_dev,
                        cur_pos_dev,
                        cur_sl_dev,
                        active_mask_dev,
                        max_pos,
                        loop_padded_tokens,
                    )
                else:
                    (
                        loop_ids_dev,
                        loop_pos_dev,
                        cur_pos_dev,
                        cur_sl_dev,
                    ) = _loop_advance_impl(
                        prev_tok_dev,
                        cur_pos_dev,
                        cur_sl_dev,
                        active_mask_dev,
                        max_pos,
                        loop_padded_tokens,
                    )
                loop_mamba_si_dev = None
                if has_draft_mamba:
                    assert base_slots_cpu is not None
                    step_si_cpu = np.where(
                        base_slots_cpu > 0, base_slots_cpu + _step, 0
                    ).astype(np.int32)
                    loop_mamba_si_dev = torch.from_numpy(step_si_cpu).to(
                        dev, non_blocking=True
                    )
                loop_md = self._build_draft_attn_metadata(
                    positions_dev=loop_pos_dev,
                    block_tables_dev=bt_all_dev,
                    seq_lens_dev=cur_sl_dev,
                    query_start_loc_dev=loop_qsl_dev,
                    request_distribution_dev=loop_rd_dev,
                    mamba_state_indices_dev=loop_mamba_si_dev,
                    mamba_slot_read_offsets_dev=loop_mamba_ro_dev,
                )
                loop_hidden = self._run_draft_forward(
                    loop_ids_dev, loop_pos_dev, loop_md
                )
                ds_dev, ps_dev = self._sample_draft_step(
                    loop_hidden,
                    loop_sel_idx_dev,
                    all_greedy=all_greedy,
                    temps_dev=temps_dev,
                    top_k_dev=top_k_dev,
                    top_p_dev=top_p_dev,
                    apply_topk_topp=apply_topk_topp,
                    sampling_generator=sampling_generator,
                )
                draft_tokens_steps.append(ds_dev)
                if ps_dev is not None:
                    draft_probs_steps.append(ps_dev)
                prev_tok_dev = ds_dev

        if self._sync_timing and dev.type == "tpu" and k > 1:
            synchronize_tensors([draft_tokens_steps[-1]], wait=True)
        t2 = time.perf_counter()
        self.stats["loop_s"] = float(self.stats["loop_s"]) + (t2 - t1)

        # Store FP32 draft_probs in a single [padded_nr * k, V] stack (no repeated
        # full-buffer copies) for exact Leviathan rejection sampling on next verify.
        self._last_draft_req_to_row.clear()
        if draft_probs_steps:
            use_compiled_stack = not runner.enforce_eager and dev.type == "tpu"
            if use_compiled_stack:
                self._draft_probs_flat = self._compiled_stack_probs(*draft_probs_steps)
            else:
                stacked_p = torch.stack(draft_probs_steps, dim=1)
                self._draft_probs_flat = stacked_p.reshape(-1, stacked_p.shape[-1])
            self._draft_probs_k = len(draft_probs_steps)
            for row, req_id in enumerate(active_req_ids):
                self._last_draft_req_to_row[req_id] = row
            self._last_draft_had_probs = True
        else:
            self._draft_probs_flat = None
            self._draft_probs_k = 0
            self._last_draft_had_probs = False

        # Single D2H transfer of [padded_nr, K] drafted token IDs.
        stacked_dev = torch.stack(draft_tokens_steps, dim=1)  # [padded_nr, k]
        stacked_cpu = stacked_dev.to("cpu").numpy()
        t3 = time.perf_counter()
        self.stats["d2h_s"] = float(self.stats["d2h_s"]) + (t3 - t2)

        result: list[list[int]] = [[] for _ in range(num_reqs)]
        for row, (req_idx, req_id, n_now) in enumerate(
            zip(active_req_indices, active_req_ids, n_now_list)
        ):
            # Cap drafts so positions never exceed max_model_len.
            avail = max(0, max_model_len - n_now)
            n_emit = min(k, avail)
            result[req_idx] = [int(x) for x in stacked_cpu[row, :n_emit]]
            # Record exact draft KV state after this propose:
            # Step 0 wrote up to n_now - 1; loop steps 1..k-1 wrote n_now .. n_now + k - 2.
            self._last_committed_len[req_id] = n_now
            self._draft_kv_written_len[req_id] = min(
                n_now + max(0, k - 1), max_model_len
            )

        return result

    def get_verify_draft_probs(
        self,
        chunk_req_ids: list[str],
        segment_ids_cpu: np.ndarray,
        group_indices_cpu: np.ndarray,
        padded_logits_length: int,
    ) -> torch.Tensor | None:
        """Return ``[padded_logits_length, V]`` FP32 draft_probs aligned to verify rows."""
        if not self._last_draft_had_probs or self._draft_probs_flat is None:
            return None
        k_stored = self._draft_probs_k
        if k_stored <= 0:
            return None
        num_chunk_reqs = len(chunk_req_ids)
        src_idx = np.zeros(padded_logits_length, dtype=np.int64)
        for j in range(padded_logits_length):
            seg = int(segment_ids_cpu[j])
            if 0 <= seg < num_chunk_reqs:
                req_id = chunk_req_ids[seg]
                row = self._last_draft_req_to_row.get(req_id)
                slot = int(group_indices_cpu[j])
                if row is None or slot < 0 or slot >= k_stored:
                    return None
                src_idx[j] = row * k_stored + slot
        idx_dev = torch.from_numpy(src_idx).to(self.runner.device, non_blocking=True)
        if not self.runner.enforce_eager and self.runner.device.type == "tpu":
            return _gather_draft_probs_compiled(self._draft_probs_flat, idx_dev)
        return _gather_draft_probs_impl(self._draft_probs_flat, idx_dev)

    @torch.no_grad()
    def precompile(self) -> None:
        """Warm BF16 draft backbone and sampling/gather subgraphs across buckets."""
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        runner = self.runner
        if runner.enforce_eager or self.draft_model is None:
            return
        dev = runner.device
        gid = self._resolve_draft_kv_group_id()
        bt_obj = runner.input_batch.block_table[gid]
        max_blocks = int(bt_obj.max_num_blocks_per_req)
        max_reqs = int(runner.max_num_reqs)
        attn_nr = self._draft_attn_num_reqs()
        k = self.num_speculative_tokens
        vocab_size = int(runner.vocab_size)
        hsize = int(self.draft_vllm_config.model_config.get_hidden_size())

        logger.info("Precompiling BF16 DraftModelProposer subgraphs...")
        start = time.perf_counter()

        # 1. Draft backbone: 1 graph per token bucket using fixed attn_nr.
        bt_dev = torch.zeros(attn_nr * max_blocks, dtype=torch.int32, device=dev)
        sl_dev = torch.zeros(attn_nr, dtype=torch.int32, device=dev)
        qsl_dev = torch.zeros(attn_nr + 1, dtype=torch.int32, device=dev)
        rd_dev = torch.tensor([0, 0, 0], dtype=torch.int32, device=dev)
        pre_mamba_si_dev = None
        pre_mamba_ro_dev = None
        if self._draft_mamba_layer_names:
            mamba_stride = int(
                getattr(runner, "_mamba_slot_stride", self.num_speculative_tokens + 1)
            )
            mamba_num_blocks = self._get_draft_mamba_num_blocks()
            pre_mamba_si_dev = torch.zeros(attn_nr, dtype=torch.int32, device=dev)
            pre_mamba_ro_dev = self._get_draft_mamba_loop_read_offsets(
                mamba_num_blocks, mamba_stride
            )
        for num_tokens in runner.num_tokens_paddings:
            ids_dev = torch.zeros(num_tokens, dtype=torch.int32, device=dev)
            pos_dev = torch.zeros(num_tokens, dtype=torch.int32, device=dev)
            md = self._build_draft_attn_metadata(
                positions_dev=pos_dev,
                block_tables_dev=bt_dev,
                seq_lens_dev=sl_dev,
                query_start_loc_dev=qsl_dev,
                request_distribution_dev=rd_dev,
                mamba_state_indices_dev=pre_mamba_si_dev,
                mamba_slot_read_offsets_dev=pre_mamba_ro_dev,
            )
            out = self._run_draft_forward(ids_dev, pos_dev, md)
            synchronize_tensors([out])

        # 2. Compiled hidden gather (tiny, per (num_tokens, num_reqs)) and
        #    LM-head + greedy/probabilistic draft samplers (per num_reqs only!).
        for num_tokens in runner.num_tokens_paddings:
            dummy_h = torch.zeros(
                (num_tokens, hsize),
                dtype=runner._hidden_states_dtype,
                device=dev,
            )
            for num_reqs in runner.num_reqs_paddings:
                if num_reqs > max_reqs or num_reqs > num_tokens:
                    continue
                idx_dev = torch.zeros(num_reqs, dtype=torch.int32, device=dev)
                gathered_h = _gather_hidden_compiled(dummy_h, idx_dev)
                synchronize_tensors([gathered_h])

        for num_reqs in runner.num_reqs_paddings:
            if num_reqs > max_reqs:
                continue
            selected_h = torch.zeros(
                (num_reqs, hsize),
                dtype=runner._hidden_states_dtype,
                device=dev,
            )
            g_out = self._compiled_greedy(selected_h)
            synchronize_tensors([g_out])

            temps_dev = torch.ones((num_reqs, 1), dtype=torch.float32, device=dev)
            top_k_dev = torch.zeros((num_reqs, 1), dtype=torch.int32, device=dev)
            top_p_dev = torch.ones((num_reqs, 1), dtype=torch.float32, device=dev)
            u_dev = torch.full(
                (num_reqs, vocab_size), 0.5, dtype=torch.float32, device=dev
            )
            for apply_tt in (False, True):
                p_tok, p_pr = self._compiled_prob(
                    selected_h,
                    temps_dev,
                    top_k_dev,
                    top_p_dev,
                    u_dev,
                    apply_tt,
                )
                synchronize_tensors([p_tok, p_pr])

        # 3. Loop advance helper across num_reqs_paddings (distinct pos/seq_len!).
        if k > 1:
            z_pos = torch.zeros(attn_nr, dtype=torch.int32, device=dev)
            z_sl = torch.zeros(attn_nr, dtype=torch.int32, device=dev)
            z_bool = torch.zeros(attn_nr, dtype=torch.bool, device=dev)
            for num_reqs in runner.num_reqs_paddings:
                if num_reqs > max_reqs:
                    continue
                loop_toks = _get_padded_token_len(runner.num_tokens_paddings, num_reqs)
                z_tok = torch.zeros(num_reqs, dtype=torch.int32, device=dev)
                res = _loop_advance_compiled(
                    z_tok, z_pos, z_sl, z_bool, int(runner.max_model_len) - 1, loop_toks
                )
                synchronize_tensors(list(res))

        # 4. draft_probs stack & verify-gather helpers across buckets (distinct tensors!).
        max_logits_len = _get_padded_token_len(
            runner.num_tokens_paddings,
            min(max_reqs * (k + 1), int(runner.num_tokens_paddings[-1])),
        )
        for num_reqs in runner.num_reqs_paddings:
            if num_reqs > max_reqs:
                continue
            step_ps = [
                torch.zeros((num_reqs, vocab_size), dtype=torch.float32, device=dev)
                for _ in range(k)
            ]
            stacked_p = self._compiled_stack_probs(*step_ps)
            synchronize_tensors([stacked_p])
            for num_tokens in runner.num_tokens_paddings:
                if num_tokens > max_logits_len:
                    break
                if num_tokens < num_reqs:
                    continue
                src_idx = torch.zeros(num_tokens, dtype=torch.int64, device=dev)
                gathered = _gather_draft_probs_compiled(stacked_p, src_idx)
                synchronize_tensors([gathered])

        logger.info(
            "BF16 DraftModelProposer precompile finished in %.2f [secs].",
            time.perf_counter() - start,
        )
        runner._update_num_xla_graphs("draft_model_proposer")

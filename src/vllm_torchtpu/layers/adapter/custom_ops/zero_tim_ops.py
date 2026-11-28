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
"""TorchTPU ``pallas.jax_op`` wrappers for Zero-TIM (Ozaki int8-slice) kernels.

All ops are built once outside ``torch.compile`` tracing (via
``prebuild_zero_tim_ops``) so Dynamo traces them as opaque custom ops with
exact fake-tensor shapes and dtypes.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.zero_tim import ozaki_ops as OZ

_ops: dict[Any, Any] = {}


def _is_tpu(x: torch.Tensor) -> bool:
    return x.device.type == "tpu"


def prebuild_zero_tim_ops(eps_values: tuple[float, ...] = (1e-6, 1e-5)) -> None:
    """Build and cache all Zero-TIM pallas.jax_op wrappers outside tracing."""
    if "col_mm_bf16" not in _ops:
        op_col_bf16 = pallas.jax_op(
            "pallas::ozaki_col_mm_bf16", OZ.oz3_col_mm_bf16
        )
        op_col_bf16.register_fake(
            lambda x, w0, w1, w2, ew: torch.empty(
                (x.shape[0], w0.shape[0]), device=x.device, dtype=torch.bfloat16
            )
        )
        _ops["col_mm_bf16"] = op_col_bf16

    if "col_mm_fp32" not in _ops:
        op_col_fp32 = pallas.jax_op(
            "pallas::ozaki_col_mm_fp32", OZ.oz3_col_mm_fp32
        )
        op_col_fp32.register_fake(
            lambda x, w0, w1, w2, ew: torch.empty(
                (x.shape[0], w0.shape[0]), device=x.device, dtype=torch.float32
            )
        )
        _ops["col_mm_fp32"] = op_col_fp32

    if "row_amax_ftz" not in _ops:
        def _row_amax_ftz(x: jax.Array) -> jax.Array:
            xf = OZ.ftz_bf16(x).astype(jnp.float32)
            return jnp.max(jnp.abs(xf), axis=-1)

        op_amax = pallas.jax_op("pallas::ozaki_row_amax_ftz", _row_amax_ftz)
        op_amax.register_fake(
            lambda x: torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
        )
        _ops["row_amax_ftz"] = op_amax

    if "row_gemm_raw3" not in _ops:
        op_raw3 = pallas.jax_op(
            "pallas::ozaki_row_gemm_raw3", OZ.oz3_row_gemm_raw3
        )
        op_raw3.register_fake(
            lambda x, mx, w0, w1, w2: (
                torch.empty(
                    (3, x.shape[0], w0.shape[0]),
                    device=x.device,
                    dtype=torch.int32,
                ),
                torch.empty((x.shape[0],), device=x.device, dtype=torch.int32),
            )
        )
        _ops["row_gemm_raw3"] = op_raw3

    if "epilogue_bf16" not in _ops:
        op_epi = pallas.jax_op(
            "pallas::ozaki_epilogue_bf16", OZ.oz3_epilogue_bf16
        )
        op_epi.register_fake(
            lambda g_cat, eh, ew: torch.empty(
                (g_cat.shape[1], g_cat.shape[2]),
                device=g_cat.device,
                dtype=torch.bfloat16,
            )
        )
        _ops["epilogue_bf16"] = op_epi

    if "slice_w_with_mx" not in _ops:
        def _slice_w_with_mx(
            w_bf16: jax.Array, mx: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return OZ.oz3_slice_with_mx(
                OZ.ftz_bf16(w_bf16).astype(jnp.float32), mx
            )

        op_sw = pallas.jax_op("pallas::ozaki_slice_w_with_mx", _slice_w_with_mx)
        op_sw.register_fake(
            lambda w, mx: (
                torch.empty(w.shape, device=w.device, dtype=torch.int8),
                torch.empty(w.shape, device=w.device, dtype=torch.int8),
                torch.empty(w.shape, device=w.device, dtype=torch.int8),
                torch.empty((w.shape[0],), device=w.device, dtype=torch.int32),
            )
        )
        _ops["slice_w_with_mx"] = op_sw

    if "ftz_bf16" not in _ops:
        op_ftz = pallas.jax_op("pallas::ozaki_ftz_bf16", OZ.ftz_bf16)
        op_ftz.register_fake(lambda x: torch.empty_like(x))
        _ops["ftz_bf16"] = op_ftz

    if "silu_mul" not in _ops:
        op_silu = pallas.jax_op("pallas::ozaki_silu_mul", OZ.silu_mul_sw)
        op_silu.register_fake(
            lambda x: torch.empty(
                (*x.shape[:-1], x.shape[-1] // 2),
                device=x.device,
                dtype=torch.bfloat16,
            )
        )
        _ops["silu_mul"] = op_silu

    if "rope_neox" not in _ops:
        op_rope = pallas.jax_op("pallas::ozaki_rope_neox", OZ.rope_neox_sw)
        op_rope.register_fake(lambda x, c, s: torch.empty_like(x))
        _ops["rope_neox"] = op_rope

    if "vocab_log_norm" not in _ops:
        op_vln = pallas.jax_op(
            "pallas::ozaki_vocab_log_norm", OZ.ozaki_vocab_log_normalizer
        )
        op_vln.register_fake(
            lambda logits: (
                torch.empty(
                    (logits.shape[0], 1),
                    device=logits.device,
                    dtype=torch.float32,
                ),
                torch.empty(
                    (logits.shape[0], 1),
                    device=logits.device,
                    dtype=torch.float32,
                ),
            )
        )
        _ops["vocab_log_norm"] = op_vln

    for eps in eps_values:
        _ensure_rmsnorm_ops(float(eps))


def _ensure_rmsnorm_ops(eps: float) -> None:
    key_rms = ("rmsnorm", eps)
    if key_rms not in _ops:
        eps_tag = f"{eps:.1e}".replace("-", "m").replace(".", "p")

        def _rms_fn(x: jax.Array, w: jax.Array) -> jax.Array:
            return OZ.rms_norm_sw(x, w, eps=eps)

        op_rms = pallas.jax_op(f"pallas::ozaki_rmsnorm_{eps_tag}", _rms_fn)
        op_rms.register_fake(lambda x, w: torch.empty_like(x))
        _ops[key_rms] = op_rms

    key_add = ("add_rmsnorm", eps)
    if key_add not in _ops:
        eps_tag = f"{eps:.1e}".replace("-", "m").replace(".", "p")

        def _add_rms_fn(
            x: jax.Array, res: jax.Array, w: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return OZ.add_rms_norm_sw(x, res, w, eps=eps)

        op_add = pallas.jax_op(f"pallas::ozaki_add_rmsnorm_{eps_tag}", _add_rms_fn)
        op_add.register_fake(
            lambda x, res, w: (torch.empty_like(x), torch.empty_like(res))
        )
        _ops[key_add] = op_add


def build_ozaki_rpa_op(sm_scale: float) -> Any:
    """Build and cache a donated-KV 5D Ozaki ragged paged attention op."""
    key = ("rpa_5d", float(sm_scale))
    if key in _ops:
        return _ops[key]

    scale_tag = f"{float(sm_scale):.8f}".replace(".", "p")

    def _wrapped_rpa(
        kv_cache: jax.Array,
        query: jax.Array,
        key_t: jax.Array,
        value: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return OZ.ozaki_ragged_paged_attn_5d(
            kv_cache=kv_cache,
            query=query,
            key=key_t,
            value=value,
            seq_lens=seq_lens,
            block_tables=block_tables,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            sm_scale=float(sm_scale),
        )

    op = pallas.jax_op(
        f"pallas::ozaki_rpa_5d_{scale_tag}",
        _wrapped_rpa,
        donate_argnums=(0,),
    )
    op.register_fake(
        lambda kv_cache, query, *args: (
            torch.empty_like(kv_cache),
            torch.empty_like(query),
        )
    )
    _ops[key] = op
    return op


# ========================== High-Level Torch APIs ============================


def ozaki_ftz_bf16(x: torch.Tensor) -> torch.Tensor:
    if not _is_tpu(x):
        xb = x.view(torch.int16)
        return torch.where(((xb >> 7) & 0xFF) == 0, torch.zeros_like(xb), xb).view(
            torch.bfloat16
        )
    prebuild_zero_tim_ops()
    return _ops["ftz_bf16"](x)


def ozaki_row_amax_ftz(x: torch.Tensor) -> torch.Tensor:
    if not _is_tpu(x):
        return ozaki_ftz_bf16(x).float().abs().amax(dim=-1)
    prebuild_zero_tim_ops()
    return _ops["row_amax_ftz"](x)


def ozaki_slice_weight_with_mx(
    w_bf16: torch.Tensor, mx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice [N, K] bf16 weight into (w0, w1, w2) int8 + ew int32 using mx [N]."""
    if not _is_tpu(w_bf16):
        wf = ozaki_ftz_bf16(w_bf16).float()
        mx_s = torch.where(mx > 0.0, mx, torch.ones_like(mx))
        ew = ((mx_s.view(torch.int32) >> 23) & 0xFF) - 126
        sc = ((7 - ew + 127) << 23).view(torch.float32)[:, None]
        y = wf * sc
        q0 = torch.trunc(y)
        y1 = (y - q0) * 128.0
        q1 = torch.trunc(y1)
        y2 = (y1 - q1) * 128.0
        q2 = torch.trunc(y2)
        return q0.to(torch.int8), q1.to(torch.int8), q2.to(torch.int8), ew
    prebuild_zero_tim_ops()
    return _ops["slice_w_with_mx"](w_bf16, mx)


def ozaki_col_mm(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    ew: torch.Tensor,
    *,
    out_fp32: bool = False,
) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1])
    if not _is_tpu(x):
        # CPU fallback via JAX for unit tests
        w_n = w0.shape[0]
        x_j = jnp.asarray(x_2d.float().cpu().numpy(), dtype=jnp.bfloat16)
        out_j = OZ.oz3_col_mm_fp32(
            x_j,
            jnp.asarray(w0.cpu().numpy()),
            jnp.asarray(w1.cpu().numpy()),
            jnp.asarray(w2.cpu().numpy()),
            jnp.asarray(ew.cpu().numpy()),
        )
        out = torch.from_numpy(jax.device_get(out_j).copy()).to(x.device)
        out = out if out_fp32 else out.to(torch.bfloat16)
        return out.reshape(*orig_shape, w_n)
    op = _ops["col_mm_fp32"] if out_fp32 else _ops["col_mm_bf16"]
    return op(x_2d, w0, w1, w2, ew).reshape(*orig_shape, w0.shape[0])


def ozaki_row_gemm_raw3(
    x_loc: torch.Tensor,
    mx_global: torch.Tensor,
    w0_loc: torch.Tensor,
    w1_loc: torch.Tensor,
    w2_loc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_2d = x_loc.reshape(-1, x_loc.shape[-1])
    mx_1d = mx_global.reshape(-1)
    return _ops["row_gemm_raw3"](x_2d, mx_1d, w0_loc, w1_loc, w2_loc)


def ozaki_epilogue_bf16(
    g_cat: torch.Tensor, eh: torch.Tensor, ew: torch.Tensor
) -> torch.Tensor:
    return _ops["epilogue_bf16"](g_cat, eh, ew)


def ozaki_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    key = ("rmsnorm", float(eps))
    if key not in _ops:
        _ensure_rmsnorm_ops(float(eps))
    return _ops[key](x, weight)


def ozaki_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    key = ("add_rmsnorm", float(eps))
    if key not in _ops:
        _ensure_rmsnorm_ops(float(eps))
    return _ops[key](x, residual, weight)


def ozaki_silu_mul(x: torch.Tensor) -> torch.Tensor:
    return _ops["silu_mul"](x)


def ozaki_rope_neox(
    x: torch.Tensor, cos_full: torch.Tensor, sin_full: torch.Tensor
) -> torch.Tensor:
    return _ops["rope_neox"](x, cos_full, sin_full)


def ozaki_vocab_log_norm(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops["vocab_log_norm"](logits)


def prepare_zero_tim_model(model: torch.nn.Module, device: torch.device) -> None:
    """Prebuild all Zero-TIM pallas.jax_ops and static buffers outside tracing.

    Called at the end of TPUModelRunner.load_model() (and safe to re-call after
    weight reloads) so Dynamo never sees buffer creation or NumPy table init.
    """
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm_torchtpu.kernels.zero_tim.ozaki_ops import rope_tables_sw_np
    from vllm_torchtpu.utils import synchronize_tensors

    prebuild_zero_tim_ops()
    to_sync: list[torch.Tensor] = []

    for module in model.modules():
        if isinstance(module, RotaryEmbedding) and getattr(
            module, "is_neox_style", False
        ):
            base = float(getattr(module, "base", 1000000.0))
            max_pos = int(module.cos_sin_cache.shape[0])
            c_np, s_np = rope_tables_sw_np(max_pos, module.rotary_dim, base)
            c_t = torch.from_numpy(c_np).to(dtype=torch.bfloat16, device=device)
            s_t = torch.from_numpy(s_np).to(dtype=torch.bfloat16, device=device)
            module.register_buffer("_ozaki_cos_full", c_t, persistent=False)
            module.register_buffer("_ozaki_sin_full", s_t, persistent=False)
            to_sync.extend([c_t, s_t])

        impl = getattr(module, "impl", None)
        if impl is not None and hasattr(impl, "scale") and hasattr(impl, "_kernel_registry"):
            build_ozaki_rpa_op(float(impl.scale))

    # Pre-slice lm_head (including tied embed_tokens) into separate buffers.
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, (ParallelLMHead, VocabParallelEmbedding)):
        w_nk = lm_head.weight.data.contiguous()
        mx = ozaki_row_amax_ftz(w_nk)
        w0, w1, w2, ew = ozaki_slice_weight_with_mx(w_nk, mx)
        lm_head.register_buffer("_ozaki_lm_w0", w0, persistent=False)
        lm_head.register_buffer("_ozaki_lm_w1", w1, persistent=False)
        lm_head.register_buffer("_ozaki_lm_w2", w2, persistent=False)
        lm_head.register_buffer("_ozaki_lm_ew", ew, persistent=False)
        setattr(lm_head, "_ozaki_lm_ver", getattr(lm_head.weight, "_version", 0))
        to_sync.extend([w0, w1, w2, ew])

    if to_sync and device.type == "tpu":
        synchronize_tensors(to_sync)

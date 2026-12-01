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
"""TorchTPU ``pallas.jax_op`` wrappers and mode dispatch for Zero-TIM Ozaki kernels.

All ops are built once outside ``torch.compile`` tracing (via
``prebuild_zero_tim_ops``) so Dynamo traces them as opaque custom ops with
exact fake-tensor shapes and dtypes.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.zero_tim import ozaki_ops as OZ
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki as PO
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki_kv as PK
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki_moe as PM
from vllm_torchtpu.kernels.zero_tim.mode_spec import (
    ZeroTimModeSpec,
    get_zero_tim_spec,
    is_zero_tim_active,
    zero_tim_bypass,
)

_ops: dict[Any, Any] = {}


def _is_tpu(x: torch.Tensor) -> bool:
    return x.device.type == "tpu"


def _active_spec() -> ZeroTimModeSpec:
    return get_zero_tim_spec(envs.TPU_ZERO_TIM_MODE)


def _l5_flags(*, dedup: bool) -> tuple[bool, bool]:
    """(TPU_ZERO_TIM_PALLAS_SILU, TPU_ZERO_TIM_CERTISUM_DEDUP) for op builders."""
    psilu = bool(envs.TPU_ZERO_TIM_PALLAS_SILU)
    return psilu, (bool(envs.TPU_ZERO_TIM_CERTISUM_DEDUP) if dedup else False)


def _l5_colfb() -> bool:
    """TPU_ZERO_TIM_CERTISUM_COLFB (hybrid MXFP4 column-subset fallback)."""
    return bool(envs.TPU_ZERO_TIM_CERTISUM_COLFB)


def _l5_key(psilu: bool, dedup: bool) -> tuple[str, ...]:
    return (("psilu",) if psilu else ()) + (("dedup",) if dedup else ())


def _l5_tag(psilu: bool, dedup: bool) -> str:
    """Op-name suffix; empty when both flags are off (names unchanged)."""
    return ("_psilu" if psilu else "") + ("_dd" if dedup else "")


def _ensure_gemm_ops(
    sa: int, sw: int, mo: int, *, use_pallas: bool, out_fp32: bool
) -> Any:
    key = ("col_mm", sa, sw, mo, use_pallas, out_fp32)
    if key in _ops:
        return _ops[key]

    tag = f"s{sa}x{sw}_m{mo}_{'pal' if use_pallas else 'xla'}_{'f32' if out_fp32 else 'bf16'}"
    out_torch_dt = torch.float32 if out_fp32 else torch.bfloat16

    if sw == 1:
        def _fn1(x: jax.Array, w0: jax.Array, pew: jax.Array) -> jax.Array:
            return PO.pallas_oz_gemm(
                x, (w0,), pew, sa=sa, sw=1, mo=mo, out_bf16=not out_fp32
            )

        op = pallas.jax_op(f"pallas::ozaki_col_mm_{tag}", _fn1)
        op.register_fake(
            lambda x, w0, pew: torch.empty(
                (x.shape[0], w0.shape[1]), device=x.device, dtype=out_torch_dt
            )
        )
    elif sw == 2:
        def _fn2(
            x: jax.Array, w0: jax.Array, w1: jax.Array, pew: jax.Array
        ) -> jax.Array:
            return PO.pallas_oz_gemm(
                x, (w0, w1), pew, sa=sa, sw=2, mo=mo, out_bf16=not out_fp32
            )

        op = pallas.jax_op(f"pallas::ozaki_col_mm_{tag}", _fn2)
        op.register_fake(
            lambda x, w0, w1, pew: torch.empty(
                (x.shape[0], w0.shape[1]), device=x.device, dtype=out_torch_dt
            )
        )
    else:
        assert sw == 3
        if use_pallas:
            def _fn3(
                x: jax.Array,
                w0: jax.Array,
                w1: jax.Array,
                w2: jax.Array,
                pew: jax.Array,
            ) -> jax.Array:
                return PO.pallas_oz_gemm(
                    x,
                    (w0, w1, w2),
                    pew,
                    sa=sa,
                    sw=3,
                    mo=mo,
                    out_bf16=not out_fp32,
                )
        else:
            def _fn3(
                x: jax.Array,
                w0: jax.Array,
                w1: jax.Array,
                w2: jax.Array,
                pew: jax.Array,
            ) -> jax.Array:
                # XLA reference expects [N, K] weights and ew int32; reconstruct via [K, N].T
                ew_i32 = (
                    (
                        (
                            jax.lax.bitcast_convert_type(pew, jnp.int32)
                            >> jnp.int32(23)
                        )
                        & jnp.int32(0xFF)
                    )
                    - jnp.int32(120)
                )
                fn = OZ.oz3_col_mm_fp32 if out_fp32 else OZ.oz3_col_mm_bf16
                return fn(x, w0.T, w1.T, w2.T, ew_i32)

        op = pallas.jax_op(f"pallas::ozaki_col_mm_{tag}", _fn3)
        op.register_fake(
            lambda x, w0, w1, w2, pew: torch.empty(
                (x.shape[0], w0.shape[1]), device=x.device, dtype=out_torch_dt
            )
        )

    _ops[key] = op
    return op


def _ensure_row_raw_op(sa: int, sw: int, mo: int, *, use_pallas: bool) -> Any:
    key = ("row_raw", sa, sw, mo, use_pallas)
    if key in _ops:
        return _ops[key]

    n_terms = mo + 1
    tag = f"s{sa}x{sw}_m{mo}_{'pal' if use_pallas else 'xla'}"

    if sw == 1:
        def _r1(
            x: jax.Array, mx: jax.Array, w0: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return PO.pallas_oz_row_raw(x, mx, (w0,), sa=sa, sw=1, mo=mo)

        op = pallas.jax_op(f"pallas::ozaki_row_raw_{tag}", _r1)
        op.register_fake(
            lambda x, mx, w0: (
                torch.empty(
                    (n_terms, x.shape[0], w0.shape[1]),
                    device=x.device,
                    dtype=torch.int32,
                ),
                torch.empty((x.shape[0],), device=x.device, dtype=torch.int32),
            )
        )
    elif sw == 2:
        def _r2(
            x: jax.Array, mx: jax.Array, w0: jax.Array, w1: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return PO.pallas_oz_row_raw(x, mx, (w0, w1), sa=sa, sw=2, mo=mo)

        op = pallas.jax_op(f"pallas::ozaki_row_raw_{tag}", _r2)
        op.register_fake(
            lambda x, mx, w0, w1: (
                torch.empty(
                    (n_terms, x.shape[0], w0.shape[1]),
                    device=x.device,
                    dtype=torch.int32,
                ),
                torch.empty((x.shape[0],), device=x.device, dtype=torch.int32),
            )
        )
    else:
        assert sw == 3
        if use_pallas:
            def _r3(
                x: jax.Array,
                mx: jax.Array,
                w0: jax.Array,
                w1: jax.Array,
                w2: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                return PO.pallas_oz_row_raw(
                    x, mx, (w0, w1, w2), sa=sa, sw=3, mo=mo
                )
        else:
            def _r3(
                x: jax.Array,
                mx: jax.Array,
                w0: jax.Array,
                w1: jax.Array,
                w2: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                return OZ.oz3_row_gemm_raw3(x, mx, w0.T, w1.T, w2.T)

        op = pallas.jax_op(f"pallas::ozaki_row_raw_{tag}", _r3)
        op.register_fake(
            lambda x, mx, w0, w1, w2: (
                torch.empty(
                    (n_terms, x.shape[0], w0.shape[1]),
                    device=x.device,
                    dtype=torch.int32,
                ),
                torch.empty((x.shape[0],), device=x.device, dtype=torch.int32),
            )
        )

    _ops[key] = op
    return op


def _ensure_slice_w_op(sw: int, pad_n_align: int) -> Any:
    key = ("slice_w_kn", sw, pad_n_align)
    if key in _ops:
        return _ops[key]

    def _pad_n(w_kn: jax.Array, pew: jax.Array) -> tuple[jax.Array, jax.Array]:
        n_orig = w_kn.shape[1]
        n_pad = ((n_orig + pad_n_align - 1) // pad_n_align) * pad_n_align
        if n_pad == n_orig:
            return w_kn, pew
        return (
            jnp.pad(w_kn, ((0, 0), (0, n_pad - n_orig))),
            jnp.pad(pew, (0, n_pad - n_orig)),
        )

    def _pad_shape(w: torch.Tensor) -> tuple[int, int]:
        n_orig, k = w.shape
        n_pad = ((n_orig + pad_n_align - 1) // pad_n_align) * pad_n_align
        return (k, n_pad)

    if sw == 1:
        def _sw1(
            w_nk: jax.Array, mx: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            (w0,), pew = PO.slice_w_oz_kn_jax(w_nk, sw=1, mx_global=mx)
            w0, pew = _pad_n(w0, pew)
            return w0, pew

        op = pallas.jax_op(f"pallas::ozaki_slice_w1_kn_a{pad_n_align}", _sw1)
        op.register_fake(
            lambda w, mx: (
                torch.empty(_pad_shape(w), device=w.device, dtype=torch.int8),
                torch.empty(
                    (_pad_shape(w)[1],), device=w.device, dtype=torch.float32
                ),
            )
        )
    elif sw == 2:
        def _sw2(
            w_nk: jax.Array, mx: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            (w0, w1), pew = PO.slice_w_oz_kn_jax(w_nk, sw=2, mx_global=mx)
            w0, pew = _pad_n(w0, pew)
            w1, _ = _pad_n(w1, pew[: w1.shape[1]])
            return w0, w1, pew

        op = pallas.jax_op(f"pallas::ozaki_slice_w2_kn_a{pad_n_align}", _sw2)
        op.register_fake(
            lambda w, mx: (
                torch.empty(_pad_shape(w), device=w.device, dtype=torch.int8),
                torch.empty(_pad_shape(w), device=w.device, dtype=torch.int8),
                torch.empty(
                    (_pad_shape(w)[1],), device=w.device, dtype=torch.float32
                ),
            )
        )
    else:
        assert sw == 3

        def _sw3(
            w_nk: jax.Array, mx: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            (w0, w1, w2), pew = PO.slice_w_oz_kn_jax(w_nk, sw=3, mx_global=mx)
            n_orig = w0.shape[1]
            n_pad = ((n_orig + pad_n_align - 1) // pad_n_align) * pad_n_align
            if n_pad != n_orig:
                w0 = jnp.pad(w0, ((0, 0), (0, n_pad - n_orig)))
                w1 = jnp.pad(w1, ((0, 0), (0, n_pad - n_orig)))
                w2 = jnp.pad(w2, ((0, 0), (0, n_pad - n_orig)))
                pew = jnp.pad(pew, (0, n_pad - n_orig))
            return w0, w1, w2, pew

        op = pallas.jax_op(f"pallas::ozaki_slice_w3_kn_a{pad_n_align}", _sw3)
        op.register_fake(
            lambda w, mx: (
                torch.empty(_pad_shape(w), device=w.device, dtype=torch.int8),
                torch.empty(_pad_shape(w), device=w.device, dtype=torch.int8),
                torch.empty(_pad_shape(w), device=w.device, dtype=torch.int8),
                torch.empty(
                    (_pad_shape(w)[1],), device=w.device, dtype=torch.float32
                ),
            )
        )

    _ops[key] = op
    return op


def prebuild_zero_tim_ops(eps_values: tuple[float, ...] = (1e-6, 1e-5)) -> None:
    """Build and cache all Zero-TIM pallas.jax_op wrappers outside tracing."""
    spec = _active_spec()
    _ensure_gemm_ops(*spec.lin_cfg, use_pallas=spec.use_pallas, out_fp32=False)
    _ensure_gemm_ops(*spec.lin_cfg, use_pallas=spec.use_pallas, out_fp32=True)
    _ensure_gemm_ops(*spec.lm_cfg, use_pallas=spec.use_pallas, out_fp32=True)
    _ensure_gemm_ops(
        *spec.effective_gate_cfg, use_pallas=spec.use_pallas, out_fp32=True
    )
    _ensure_row_raw_op(*spec.lin_cfg, use_pallas=spec.use_pallas)
    _ensure_slice_w_op(spec.lin_sw, 128)
    _ensure_slice_w_op(spec.lm_sw, 1024)
    _ensure_slice_w_op(spec.gate_sw, 128)

    if "row_amax_ftz" not in _ops:
        def _row_amax_ftz(x: jax.Array) -> jax.Array:
            xf = OZ.ftz_bf16(x).astype(jnp.float32)
            return jnp.max(jnp.abs(xf), axis=-1)

        op_amax = pallas.jax_op("pallas::ozaki_row_amax_ftz", _row_amax_ftz)
        op_amax.register_fake(
            lambda x: torch.empty(
                x.shape[:-1], device=x.device, dtype=torch.float32
            )
        )
        _ops["row_amax_ftz"] = op_amax

    if "epilogue_bf16" not in _ops:
        op_epi = pallas.jax_op(
            "pallas::ozaki_epilogue_bf16_pew", PO.oz_epilogue_bf16
        )
        op_epi.register_fake(
            lambda g_cat, eh, pew: torch.empty(
                (g_cat.shape[1], g_cat.shape[2]),
                device=g_cat.device,
                dtype=torch.bfloat16,
            )
        )
        _ops["epilogue_bf16"] = op_epi

    if "epilogue_f32" not in _ops:
        op_epi_f32 = pallas.jax_op(
            "pallas::ozaki_epilogue_f32_pew", PO.oz_epilogue_f32
        )
        op_epi_f32.register_fake(
            lambda g_cat, eh, pew: torch.empty(
                (g_cat.shape[1], g_cat.shape[2]),
                device=g_cat.device,
                dtype=torch.float32,
            )
        )
        _ops["epilogue_f32"] = op_epi_f32

    if "sigmoid_gate_mul_bf16" not in _ops:
        op_sgm_bf = pallas.jax_op(
            "pallas::ozaki_sigmoid_gate_mul_bf16", OZ.sigmoid_gate_mul_sw
        )
        op_sgm_bf.register_fake(lambda x, g: torch.empty_like(x))
        _ops["sigmoid_gate_mul_bf16"] = op_sgm_bf

    if "sigmoid_gate_mul_f32" not in _ops:
        op_sgm_f32 = pallas.jax_op(
            "pallas::ozaki_sigmoid_gate_mul_f32", OZ.sigmoid_gate_mul_sw
        )
        op_sgm_f32.register_fake(
            lambda x, g: torch.empty(x.shape, device=x.device, dtype=torch.float32)
        )
        _ops["sigmoid_gate_mul_f32"] = op_sgm_f32

    if "ftz_bf16" not in _ops:
        op_ftz = pallas.jax_op("pallas::ozaki_ftz_bf16", OZ.ftz_bf16)
        op_ftz.register_fake(lambda x: torch.empty_like(x))
        _ops["ftz_bf16"] = op_ftz

    if "silu_mul" not in _ops:
        if bool(envs.TPU_ZERO_TIM_PALLAS_SILU):
            op_silu = pallas.jax_op(
                "pallas::ozaki_silu_mul_psilu", PO.pallas_silu_mul_sw
            )
        else:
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
        p29_logsm = _active_spec().uses_p29_logsm(bool(envs.TPU_ZERO_TIM_PRESLICED_KV))
        op_vln = pallas.jax_op(
            "pallas::ozaki_vocab_log_norm" + ("_p29" if p29_logsm else ""),
            OZ.p29_vocab_log_normalizer if p29_logsm else OZ.ozaki_vocab_log_normalizer,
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
            lambda x, res, w: (torch.empty_like(res), torch.empty_like(res))
        )
        _ops[key_add] = op_add

    key_gated = ("rmsnorm_gated", eps)
    if key_gated not in _ops:
        eps_tag = f"{eps:.1e}".replace("-", "m").replace(".", "p")

        def _rms_gated_fn(
            x: jax.Array, z: jax.Array, w: jax.Array
        ) -> jax.Array:
            return OZ.rms_norm_gated_sw(x, z, w, eps=eps)

        op_gated = pallas.jax_op(
            f"pallas::ozaki_rmsnorm_gated_{eps_tag}", _rms_gated_fn
        )
        op_gated.register_fake(
            lambda x, z, w: torch.empty(
                x.shape, device=x.device, dtype=torch.bfloat16
            )
        )
        _ops[key_gated] = op_gated


def build_ozaki_rpa_op(sm_scale: float) -> Any:
    """Build and cache a donated-KV 5D Ozaki ragged paged attention op."""
    spec = _active_spec()
    presliced = bool(envs.TPU_ZERO_TIM_PRESLICED_KV)
    key = ("rpa_5d", spec.name, float(sm_scale), presliced)
    if key in _ops:
        return _ops[key]

    scale_tag = f"{float(sm_scale):.8f}".replace(".", "p")
    mode_tag = spec.name + ("_kv8" if presliced else "")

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
        if presliced:
            if not spec.use_pallas:
                raise ValueError("TPU_ZERO_TIM_PRESLICED_KV requires a Pallas mode")
            return PK.pallas_ozaki_rpa_presliced(
                kv_cache=kv_cache,
                query=query,
                key=key_t,
                value=value,
                seq_lens=seq_lens,
                block_tables=block_tables,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
                sm_scale=float(sm_scale),
                qk_cfg=spec.qk_cfg,
                pv_cfg=spec.pv_cfg,
                open_page_mode=spec.attention_open_page_mode(presliced_kv=True),
            )
        if spec.use_pallas:
            return PO.pallas_ozaki_rpa_5d(
                kv_cache=kv_cache,
                query=query,
                key=key_t,
                value=value,
                seq_lens=seq_lens,
                block_tables=block_tables,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
                sm_scale=float(sm_scale),
                qk_cfg=spec.qk_cfg,
                pv_cfg=spec.pv_cfg,
                open_page_mode=spec.open_page_mode,
            )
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
        f"pallas::ozaki_rpa_5d_{mode_tag}_{scale_tag}",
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


def _set_or_copy_buffer(
    module: torch.nn.Module, name: str, tensor: torch.Tensor
) -> torch.Tensor:
    """Update an existing Zero-TIM buffer in-place so torch.compile keeps live weights."""
    existing = module._buffers.get(name)
    if (
        existing is not None
        and existing.shape == tensor.shape
        and existing.dtype == tensor.dtype
        and existing.device == tensor.device
    ):
        existing.copy_(tensor)
        return existing
    module.register_buffer(name, tensor, persistent=False)
    return tensor


def preslice_weight_kn(
    module: torch.nn.Module,
    w_nk: torch.Tensor,
    mx_global: torch.Tensor,
    *,
    is_lm_head: bool = False,
    is_gate: bool = False,
) -> list[torch.Tensor]:
    """Pre-slice [N, K] bf16 weight into canonical [K, N_pad] int8 buffers + pew.

    Single SSOT for linear, gate, and lm_head weight preparation (Socrates Q6).
    """
    spec = _active_spec()
    if is_lm_head:
        sw = spec.lm_sw
        pad_n_align = 1024
        prefix = "_ozaki_lm_"
    elif is_gate:
        sw = spec.gate_sw
        pad_n_align = 128
        prefix = "_ozaki_gate_"
    else:
        sw = spec.lin_sw
        pad_n_align = 128
        prefix = "_ozaki_"
    n_orig = int(w_nk.shape[0])

    if _is_tpu(w_nk):
        prebuild_zero_tim_ops()
        op = _ensure_slice_w_op(sw, pad_n_align)
        res = op(w_nk, mx_global)
        w_slices = res[:-1]
        pew = res[-1]
    else:
        w_j = jnp.asarray(w_nk.float().cpu().numpy(), dtype=jnp.bfloat16)
        mx_j = jnp.asarray(mx_global.float().cpu().numpy(), dtype=jnp.float32)
        sl_j, pew_j = PO.slice_w_oz_kn_jax(w_j, sw=sw, mx_global=mx_j)
        n_pad = ((n_orig + pad_n_align - 1) // pad_n_align) * pad_n_align
        w_slices = tuple(
            torch.from_numpy(
                jax.device_get(
                    jnp.pad(s, ((0, 0), (0, n_pad - n_orig)))
                    if n_pad != n_orig
                    else s
                ).copy()
            ).to(w_nk.device)
            for s in sl_j
        )
        pew = torch.from_numpy(
            jax.device_get(
                jnp.pad(pew_j, (0, n_pad - n_orig))
                if n_pad != n_orig
                else pew_j
            ).copy()
        ).to(w_nk.device)

    bufs: list[torch.Tensor] = []
    for idx, ws in enumerate(w_slices):
        bufs.append(_set_or_copy_buffer(module, f"{prefix}w{idx}", ws))
    bufs.append(_set_or_copy_buffer(module, f"{prefix}pew", pew))
    setattr(module, f"{prefix}n_orig", n_orig)
    setattr(module, f"{prefix}sw", sw)
    return bufs


def ozaki_col_mm(
    x: torch.Tensor,
    layer: torch.nn.Module,
    *,
    out_fp32: bool = False,
    is_lm_head: bool = False,
    is_gate: bool = False,
) -> torch.Tensor:
    spec = _active_spec()
    if is_lm_head:
        cfg = spec.lm_cfg
        prefix = "_ozaki_lm_"
    elif is_gate:
        cfg = spec.effective_gate_cfg
        prefix = "_ozaki_gate_"
    else:
        cfg = spec.lin_cfg
        prefix = "_ozaki_"
    sa, sw, mo = cfg
    w_slices = tuple(getattr(layer, f"{prefix}w{i}") for i in range(sw))
    pew = getattr(layer, f"{prefix}pew")
    n_orig = int(getattr(layer, f"{prefix}n_orig", w_slices[0].shape[1]))

    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1])
    op = _ensure_gemm_ops(
        sa, sw, mo, use_pallas=spec.use_pallas, out_fp32=out_fp32
    )
    out = op(x_2d, *w_slices, pew)
    if out.shape[-1] != n_orig:
        out = out[:, :n_orig]
    return out.reshape(*orig_shape, n_orig)


def ozaki_row_gemm_raw(
    x_loc: torch.Tensor,
    mx_global: torch.Tensor,
    layer: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    spec = _active_spec()
    sa, sw, mo = spec.lin_cfg
    w_slices = tuple(getattr(layer, f"_ozaki_w{i}") for i in range(sw))
    x_2d = x_loc.reshape(-1, x_loc.shape[-1])
    mx_1d = mx_global.reshape(-1)
    op = _ensure_row_raw_op(sa, sw, mo, use_pallas=spec.use_pallas)
    return op(x_2d, mx_1d, *w_slices)


def ozaki_epilogue_bf16(
    g_cat: torch.Tensor, eh: torch.Tensor, pew: torch.Tensor
) -> torch.Tensor:
    return _ops["epilogue_bf16"](g_cat, eh, pew)


def ozaki_epilogue_f32(
    g_cat: torch.Tensor, eh: torch.Tensor, pew: torch.Tensor
) -> torch.Tensor:
    return _ops["epilogue_f32"](g_cat, eh, pew)


def ozaki_sigmoid_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    key = (
        "sigmoid_gate_mul_f32"
        if x.dtype == torch.float32
        else "sigmoid_gate_mul_bf16"
    )
    return _ops[key](x, gate)


def ozaki_rms_norm_gated(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    key = ("rmsnorm_gated", float(eps))
    if key not in _ops:
        _ensure_rmsnorm_ops(float(eps))
    return _ops[key](x, z, weight)


def ozaki_shared_expert_forward_f32(
    x: torch.Tensor,
    shared_experts: torch.nn.Module,
    *,
    extra_gate: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Canonical Zero-TIM shared expert + optional gate returning exact reduced FP32.

    Used inside VllmMoERunner so Qwen3MoeMLP.forward stays BF16 for dense layers
    while MoE layers avoid lossy BF16 TP all-reduce on shared_output.
    """
    from torch.distributed import _functional_collectives as funcol
    from vllm.distributed import get_tp_group

    gate_up = ozaki_col_mm(x, shared_experts.gate_up_proj, out_fp32=False)
    act = ozaki_silu_mul(gate_up)
    down = shared_experts.down_proj
    tp_size = int(getattr(down, "tp_size", 1))
    if tp_size > 1:
        orig_shape = act.shape[:-1]
        mx_loc = ozaki_row_amax_ftz(act)
        tp_dev_group = get_tp_group().device_group
        mx_global = funcol.all_reduce(mx_loc, "max", tp_dev_group)
        if isinstance(mx_global, funcol.AsyncCollectiveTensor):
            mx_global = funcol.wait_tensor(mx_global)
        g_cat_loc, eh = ozaki_row_gemm_raw(act, mx_global, down)
        g_cat_global = funcol.all_reduce(g_cat_loc, "sum", tp_dev_group)
        if isinstance(g_cat_global, funcol.AsyncCollectiveTensor):
            g_cat_global = funcol.wait_tensor(g_cat_global)
        pew = getattr(down, "_ozaki_pew")
        n_orig = int(getattr(down, "_ozaki_n_orig", pew.shape[0]))
        out_f32 = ozaki_epilogue_f32(g_cat_global, eh, pew)
        if out_f32.shape[-1] != n_orig:
            out_f32 = out_f32[:, :n_orig]
        out_f32 = out_f32.reshape(*orig_shape, n_orig)
    else:
        out_f32 = ozaki_col_mm(act, down, out_fp32=True)

    expert_gate = getattr(shared_experts, "expert_gate", None) or extra_gate
    if expert_gate is not None:
        gate_logits = ozaki_col_mm(x, expert_gate, out_fp32=True, is_gate=True)
        out_f32 = ozaki_sigmoid_gate_mul(out_f32, gate_logits)
    return out_f32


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


def _maybe_free_bf16_param(
    module: torch.nn.Module, param_name: str, *, protected_ids: set[int]
) -> None:
    """Release dead BF16 weight storage when TPU_ZERO_TIM_FREE_BF16=1 (reload-safe)."""
    if not envs.TPU_ZERO_TIM_FREE_BF16:
        return
    param = getattr(module, param_name, None)
    if not isinstance(param, torch.nn.Parameter) or param.numel() == 0:
        return
    if id(param) in protected_ids:
        return
    meta = getattr(module, "_ozaki_orig_weight_meta", None)
    if meta is None:
        meta = {}
        setattr(module, "_ozaki_orig_weight_meta", meta)
    meta[param_name] = (tuple(param.shape), param.dtype, param.device)
    param.data = torch.empty(0, dtype=param.dtype, device=param.device)


def prepare_for_reload_zero_tim(model: torch.nn.Module) -> None:
    """Restore empty BF16 parameters freed by TPU_ZERO_TIM_FREE_BF16 before load_weights."""
    for module in model.modules():
        meta = getattr(module, "_ozaki_orig_weight_meta", None)
        if not meta:
            continue
        for param_name, (shape, dtype, device) in meta.items():
            param = getattr(module, param_name, None)
            if isinstance(param, torch.nn.Parameter) and param.numel() == 0:
                param.data = torch.empty(shape, dtype=dtype, device=device)


def prepare_zero_tim_model(
    model: torch.nn.Module, device: torch.device, *, force_reslice: bool = False
) -> None:
    """Prebuild all Zero-TIM pallas.jax_ops and static buffers outside tracing.

    Called at the end of TPUModelRunner.load_model() and after weight reloads
    (`force_reslice=True`) so Dynamo never sees buffer creation or NumPy table init.
    """
    if not is_zero_tim_active():
        return
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm_torchtpu.kernels.zero_tim.ozaki_ops import rope_tables_sw_np
    from vllm_torchtpu.utils import synchronize_tensors

    prebuild_zero_tim_ops()
    to_sync: list[torch.Tensor] = []

    # Never free embed_tokens weights even if lm_head ties to them.
    protected_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, VocabParallelEmbedding) and not isinstance(
            module, ParallelLMHead
        ):
            w = getattr(module, "weight", None)
            if w is not None:
                protected_ids.add(id(w))

    for module in model.modules():
        if (
            hasattr(module, "cos_sin_cache")
            and hasattr(module, "rotary_dim")
            and getattr(module, "is_neox_style", False)
        ):
            if not hasattr(module, "_ozaki_cos_full"):
                base = float(getattr(module, "base", 1000000.0))
                max_pos = max(
                    int(module.cos_sin_cache.shape[0]),
                    int(getattr(module, "max_position_embeddings", 0)),
                )
                if max_pos > 0:
                    c_np, s_np = rope_tables_sw_np(max_pos, module.rotary_dim, base)
                    c_t = torch.from_numpy(c_np).to(
                        dtype=torch.bfloat16, device=device
                    )
                    s_t = torch.from_numpy(s_np).to(
                        dtype=torch.bfloat16, device=device
                    )
                    module.register_buffer("_ozaki_cos_full", c_t, persistent=False)
                    module.register_buffer("_ozaki_sin_full", s_t, persistent=False)
                    to_sync.extend([c_t, s_t])

        impl = getattr(module, "impl", None)
        if impl is not None and hasattr(impl, "scale") and hasattr(impl, "_kernel_registry"):
            build_ozaki_rpa_op(float(impl.scale))

    # Pre-slice GateLinear and shared_expert_gate modules that bypassed
    # VllmUnquantizedLinearMethod (e.g. quant_config=None).
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    gate_modules: list[torch.nn.Module] = []
    seen_gate_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, GateLinear) and id(module) not in seen_gate_ids:
            gate_modules.append(module)
            seen_gate_ids.add(id(module))
        for attr in ("shared_expert_gate", "expert_gate"):
            g = getattr(module, attr, None)
            if (
                g is not None
                and hasattr(g, "weight")
                and id(g) not in seen_gate_ids
            ):
                gate_modules.append(g)
                seen_gate_ids.add(id(g))

    for module in gate_modules:
        if force_reslice or not hasattr(module, "_ozaki_gate_w0"):
            w = module.weight.data
            if w.dim() == 2 and w.numel() > 0:
                w_nk = (
                    w.transpose(0, 1).contiguous()
                    if getattr(module, WEIGHT_FLIPPED_ATTR, False)
                    else w.contiguous()
                )
                mx = ozaki_row_amax_ftz(w_nk)
                to_sync.extend(preslice_weight_kn(module, w_nk, mx, is_gate=True))
                _maybe_free_bf16_param(module, "weight", protected_ids=protected_ids)

    # Pre-slice all lm_head modules (top-level or nested under e.g.
    # model.language_model.lm_head on VLM wrappers like
    # Qwen3_5MoeForConditionalGeneration, including tied embed_tokens) into
    # separate [K, N_pad] buffers.
    lm_head_modules: list[torch.nn.Module] = []
    seen_lm_ids: set[int] = set()
    for module in model.modules():
        if (
            isinstance(module, ParallelLMHead)
            and id(module) not in seen_lm_ids
        ):
            lm_head_modules.append(module)
            seen_lm_ids.add(id(module))
        cand = getattr(module, "lm_head", None)
        if (
            isinstance(cand, (ParallelLMHead, VocabParallelEmbedding))
            and id(cand) not in seen_lm_ids
        ):
            lm_head_modules.append(cand)
            seen_lm_ids.add(id(cand))

    for lm_head in lm_head_modules:
        if force_reslice or not hasattr(lm_head, "_ozaki_lm_w0"):
            w = lm_head.weight.data
            if w.dim() == 2 and w.numel() > 0:
                w_nk = w.contiguous()
                mx = ozaki_row_amax_ftz(w_nk)
                to_sync.extend(
                    preslice_weight_kn(lm_head, w_nk, mx, is_lm_head=True)
                )
                _maybe_free_bf16_param(
                    lm_head, "weight", protected_ids=protected_ids
                )

    if to_sync and device.type == "tpu":
        synchronize_tensors(to_sync)


def finalize_reload_zero_tim(model: torch.nn.Module, device: torch.device) -> None:
    """Re-slice ALL Zero-TIM linear, MoE, gate, and lm_head buffers after RL weight reload."""
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedFusedMoEMethod,
        VllmUnquantizedLinearMethod,
    )

    for module in model.modules():
        qm = getattr(module, "quant_method", None)
        if isinstance(
            qm, (VllmUnquantizedLinearMethod, VllmUnquantizedFusedMoEMethod)
        ):
            qm.process_weights_after_loading(module)
    prepare_zero_tim_model(model, device, force_reslice=True)


# ============================ MoE Zero-TIM Ops ===============================


def _ensure_moe_w2_amax_op() -> Any:
    key = "moe_w2_amax"
    if key not in _ops:
        def _amax(w_ekn: jax.Array) -> jax.Array:
            wf = OZ.ftz_bf16(w_ekn.astype(jnp.bfloat16)).astype(jnp.float32)
            return jnp.max(jnp.abs(wf), axis=1)

        op = pallas.jax_op("pallas::ozaki_moe_w2_amax_ftz", _amax)
        op.register_fake(
            lambda w: torch.empty(
                (w.shape[0], w.shape[2]), device=w.device, dtype=torch.float32
            )
        )
        _ops[key] = op
    return _ops[key]


def _ensure_slice_moe_w_op(sw: int) -> Any:
    key = ("slice_moe_w", sw)
    if key in _ops:
        return _ops[key]

    def _sm(w_ekn: jax.Array, mx: jax.Array) -> tuple[jax.Array, jax.Array]:
        w_sl, pew = PM.slice_moe_w_oz_ekn_jax(w_ekn, sw=sw, mx_global=mx)
        return jnp.stack(w_sl, axis=0), pew

    op = pallas.jax_op(f"pallas::ozaki_slice_moe_w{sw}", _sm)
    op.register_fake(
        lambda w, mx: (
            torch.empty((sw, *w.shape), device=w.device, dtype=torch.int8),
            torch.empty(
                (w.shape[0], w.shape[2]),
                device=w.device,
                dtype=torch.float32,
            ),
        )
    )
    _ops[key] = op
    return op


def _ensure_moe_router_op(
    topk: int, renormalize: bool, scoring_func: str, *, has_bias: bool = False
) -> Any:
    key = ("moe_router", int(topk), bool(renormalize), str(scoring_func), bool(has_bias))
    if key in _ops:
        return _ops[key]

    tag = f"k{topk}_r{int(renormalize)}_{scoring_func}{'_b' if has_bias else ''}"
    if has_bias:
        def _route_b(
            router_logits: jax.Array, e_score_correction_bias: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return PM.ozaki_bitkey_router_topk_jax(
                router_logits,
                topk=int(topk),
                renormalize=bool(renormalize),
                scoring_func=str(scoring_func),
                e_score_correction_bias=e_score_correction_bias,
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_router_{tag}", _route_b)
        op.register_fake(
            lambda lg, bias: (
                torch.empty(
                    (lg.shape[0], int(topk)), device=lg.device, dtype=torch.float32
                ),
                torch.empty(
                    (lg.shape[0], int(topk)), device=lg.device, dtype=torch.int32
                ),
            )
        )
    else:
        def _route(router_logits: jax.Array) -> tuple[jax.Array, jax.Array]:
            return PM.ozaki_bitkey_router_topk_jax(
                router_logits,
                topk=int(topk),
                renormalize=bool(renormalize),
                scoring_func=str(scoring_func),
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_router_{tag}", _route)
        op.register_fake(
            lambda lg: (
                torch.empty(
                    (lg.shape[0], int(topk)), device=lg.device, dtype=torch.float32
                ),
                torch.empty(
                    (lg.shape[0], int(topk)), device=lg.device, dtype=torch.int32
                ),
            )
        )
    _ops[key] = op
    return op


def _ep_fixed_combine_mode() -> str:
    return str(envs.TPU_ZERO_TIM_EP_FIXED_COMBINE)


def _ensure_moe_tp1_op(
    lin_cfg: tuple[int, int, int],
    down_cfg: tuple[int, int, int],
    use_pallas: bool,
    *,
    has_bias: bool = False,
) -> Any:
    psilu, dedup = _l5_flags(dedup=False)
    fc_mode = _ep_fixed_combine_mode()
    key = (
        "moe_tp1",
        lin_cfg,
        down_cfg,
        use_pallas,
        bool(has_bias),
        fc_mode,
    ) + _l5_key(psilu, dedup)
    if key in _ops:
        return _ops[key]

    sw_lin = lin_cfg[1]
    sw_dn = down_cfg[1]
    tag = (
        f"l{lin_cfg[0]}x{sw_lin}m{lin_cfg[2]}_"
        f"d{down_cfg[0]}x{sw_dn}m{down_cfg[2]}_"
        f"{'pal' if use_pallas else 'xla'}{'_b' if has_bias else ''}"
        f"{f'_fc{fc_mode}' if fc_mode != '0' else ''}"
    )
    tag += _l5_tag(psilu, dedup)

    if has_bias:
        def _fn_b(
            x: jax.Array,
            topw: jax.Array,
            topi: jax.Array,
            w13_sl: jax.Array,
            w13_pew: jax.Array,
            w2_sl: jax.Array,
            w2_pew: jax.Array,
            w13_bias: jax.Array,
            w2_bias: jax.Array,
        ) -> jax.Array:
            return PM.ozaki_moe_forward_tp1(
                x,
                topw,
                topi,
                tuple(w13_sl[i] for i in range(sw_lin)),
                w13_pew,
                tuple(w2_sl[i] for i in range(sw_dn)),
                w2_pew,
                lin_cfg=lin_cfg,
                down_cfg=down_cfg,
                use_pallas=use_pallas,
                pallas_silu=psilu,
                w13_bias=w13_bias,
                w2_bias=w2_bias,
                fixed_combine=fc_mode,
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_tp1_{tag}", _fn_b)
        op.register_fake(
            lambda x, topw, topi, w13_sl, w13_pew, w2_sl, w2_pew, b13, b2: torch.empty(
                (x.shape[0], x.shape[1]), device=x.device, dtype=torch.float32
            )
        )
    else:
        def _fn(
            x: jax.Array,
            topw: jax.Array,
            topi: jax.Array,
            w13_sl: jax.Array,
            w13_pew: jax.Array,
            w2_sl: jax.Array,
            w2_pew: jax.Array,
        ) -> jax.Array:
            return PM.ozaki_moe_forward_tp1(
                x,
                topw,
                topi,
                tuple(w13_sl[i] for i in range(sw_lin)),
                w13_pew,
                tuple(w2_sl[i] for i in range(sw_dn)),
                w2_pew,
                lin_cfg=lin_cfg,
                down_cfg=down_cfg,
                use_pallas=use_pallas,
                pallas_silu=psilu,
                fixed_combine=fc_mode,
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_tp1_{tag}", _fn)
        op.register_fake(
            lambda x, topw, topi, w13_sl, w13_pew, w2_sl, w2_pew: torch.empty(
                (x.shape[0], x.shape[1]), device=x.device, dtype=torch.float32
            )
        )
    _ops[key] = op
    return op


def _ensure_moe_w13_act_tp_op(
    lin_cfg: tuple[int, int, int], use_pallas: bool, *, has_bias: bool = False
) -> Any:
    psilu, dedup = _l5_flags(dedup=False)
    key = ("moe_w13_act_tp", lin_cfg, use_pallas, bool(has_bias)) + _l5_key(
        psilu, dedup
    )
    if key in _ops:
        return _ops[key]

    sw_lin = lin_cfg[1]
    tag = f"l{lin_cfg[0]}x{sw_lin}m{lin_cfg[2]}_{'pal' if use_pallas else 'xla'}{'_b' if has_bias else ''}"
    tag += _l5_tag(psilu, dedup)

    def _fake(x, topi, w13_sl, w13_pew, *extra):
        del w13_pew, extra
        return (
            torch.empty(
                (x.shape[0] * topi.shape[1], w13_sl.shape[3] // 2),
                device=x.device,
                dtype=torch.bfloat16,
            ),
            torch.empty(
                (x.shape[0] * topi.shape[1],),
                device=x.device,
                dtype=torch.float32,
            ),
            torch.empty(
                (x.shape[0] * topi.shape[1],),
                device=x.device,
                dtype=torch.int32,
            ),
            torch.empty(
                (x.shape[0] * topi.shape[1],),
                device=x.device,
                dtype=torch.int32,
            ),
            torch.empty(
                (w13_sl.shape[1],), device=x.device, dtype=torch.int32
            ),
        )

    if has_bias:
        def _fn_b(
            x: jax.Array,
            topi: jax.Array,
            w13_sl: jax.Array,
            w13_pew: jax.Array,
            w13_bias: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            return PM.ozaki_moe_w13_act_tp(
                x,
                topi,
                tuple(w13_sl[i] for i in range(sw_lin)),
                w13_pew,
                lin_cfg=lin_cfg,
                use_pallas=use_pallas,
                pallas_silu=psilu,
                w13_bias=w13_bias,
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_w13_act_tp_{tag}", _fn_b)
    else:
        def _fn(
            x: jax.Array,
            topi: jax.Array,
            w13_sl: jax.Array,
            w13_pew: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            return PM.ozaki_moe_w13_act_tp(
                x,
                topi,
                tuple(w13_sl[i] for i in range(sw_lin)),
                w13_pew,
                lin_cfg=lin_cfg,
                use_pallas=use_pallas,
                pallas_silu=psilu,
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_w13_act_tp_{tag}", _fn)
    op.register_fake(_fake)
    _ops[key] = op
    return op


def _ensure_moe_w2_raw_tp_op(
    down_cfg: tuple[int, int, int], use_pallas: bool
) -> Any:
    key = ("moe_w2_raw_tp", down_cfg, use_pallas)
    if key in _ops:
        return _ops[key]

    sw_dn = down_cfg[1]
    n_terms = down_cfg[2] + 1
    tag = f"d{down_cfg[0]}x{sw_dn}m{down_cfg[2]}_{'pal' if use_pallas else 'xla'}"

    def _fn(
        act_loc: jax.Array,
        mx_global: jax.Array,
        group_sizes: jax.Array,
        w2_sl: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return PM.ozaki_moe_w2_raw_tp(
            act_loc,
            mx_global,
            tuple(w2_sl[i] for i in range(sw_dn)),
            group_sizes,
            down_cfg=down_cfg,
            use_pallas=use_pallas,
        )

    op = pallas.jax_op(f"pallas::ozaki_moe_w2_raw_tp_{tag}", _fn)
    op.register_fake(
        lambda act_loc, mx_global, group_sizes, w2_sl: (
            torch.empty(
                (n_terms, act_loc.shape[0], w2_sl.shape[3]),
                device=act_loc.device,
                dtype=torch.int32,
            ),
            torch.empty(
                (act_loc.shape[0],), device=act_loc.device, dtype=torch.int32
            ),
        )
    )
    _ops[key] = op
    return op


def _ensure_moe_epi_combine_tp_op(*, has_bias: bool = False) -> Any:
    fc_mode = _ep_fixed_combine_mode()
    key = ("moe_epi_combine_tp", bool(has_bias), fc_mode)
    if key not in _ops:
        fc_tag = f"_fc{fc_mode}" if fc_mode != "0" else ""
        if has_bias:
            def _epi_b(
                g_cat: jax.Array,
                eh: jax.Array,
                pew: jax.Array,
                sorted_e: jax.Array,
                order: jax.Array,
                topw: jax.Array,
                w2_bias: jax.Array,
            ) -> jax.Array:
                return PM.ozaki_moe_epilogue_combine_tp(
                    g_cat,
                    eh,
                    pew,
                    sorted_e,
                    order,
                    topw,
                    w2_bias=w2_bias,
                    fixed_combine=fc_mode,
                )

            op = pallas.jax_op(f"pallas::ozaki_moe_epi_combine_tp_b{fc_tag}", _epi_b)
            op.register_fake(
                lambda g_cat, eh, pew, sorted_e, order, topw, w2_bias: torch.empty(
                    (topw.shape[0], g_cat.shape[2]),
                    device=g_cat.device,
                    dtype=torch.float32,
                )
            )
        else:
            def _epi(
                g_cat: jax.Array,
                eh: jax.Array,
                pew: jax.Array,
                sorted_e: jax.Array,
                order: jax.Array,
                topw: jax.Array,
            ) -> jax.Array:
                return PM.ozaki_moe_epilogue_combine_tp(
                    g_cat,
                    eh,
                    pew,
                    sorted_e,
                    order,
                    topw,
                    fixed_combine=fc_mode,
                )

            op = pallas.jax_op(f"pallas::ozaki_moe_epi_combine_tp{fc_tag}", _epi)
            op.register_fake(
                lambda g_cat, eh, pew, sorted_e, order, topw: torch.empty(
                    (topw.shape[0], g_cat.shape[2]),
                    device=g_cat.device,
                    dtype=torch.float32,
                )
            )
        _ops[key] = op
    return _ops[key]


def _ensure_moe_ep_local_op(
    lin_cfg: tuple[int, int, int],
    down_cfg: tuple[int, int, int],
    use_pallas: bool,
    *,
    has_bias: bool = False,
) -> Any:
    psilu, dedup = _l5_flags(dedup=False)
    key = ("moe_ep_local", lin_cfg, down_cfg, use_pallas, bool(has_bias)) + _l5_key(
        psilu, dedup
    )
    if key in _ops:
        return _ops[key]

    sw_lin = lin_cfg[1]
    sw_dn = down_cfg[1]
    tag = (
        f"l{lin_cfg[0]}x{sw_lin}m{lin_cfg[2]}_"
        f"d{down_cfg[0]}x{sw_dn}m{down_cfg[2]}_"
        f"{'pal' if use_pallas else 'xla'}{'_b' if has_bias else ''}"
    )
    tag += _l5_tag(psilu, dedup)

    if has_bias:
        def _fn_b(
            x: jax.Array,
            topi: jax.Array,
            experts_start: jax.Array,
            w13_sl: jax.Array,
            w13_pew: jax.Array,
            w2_sl: jax.Array,
            w2_pew: jax.Array,
            w13_bias: jax.Array,
            w2_bias: jax.Array,
        ) -> jax.Array:
            return PM.ozaki_moe_forward_ep_local(
                x,
                topi,
                experts_start,
                tuple(w13_sl[i] for i in range(sw_lin)),
                w13_pew,
                tuple(w2_sl[i] for i in range(sw_dn)),
                w2_pew,
                lin_cfg=lin_cfg,
                down_cfg=down_cfg,
                use_pallas=use_pallas,
                pallas_silu=psilu,
                w13_bias=w13_bias,
                w2_bias=w2_bias,
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_ep_local_{tag}", _fn_b)
        op.register_fake(
            lambda x, topi, experts_start, w13_sl, w13_pew, w2_sl, w2_pew, b13, b2: torch.empty(
                (x.shape[0], topi.shape[1], x.shape[1]),
                device=x.device,
                dtype=torch.int32,
            )
        )
    else:
        def _fn(
            x: jax.Array,
            topi: jax.Array,
            experts_start: jax.Array,
            w13_sl: jax.Array,
            w13_pew: jax.Array,
            w2_sl: jax.Array,
            w2_pew: jax.Array,
        ) -> jax.Array:
            return PM.ozaki_moe_forward_ep_local(
                x,
                topi,
                experts_start,
                tuple(w13_sl[i] for i in range(sw_lin)),
                w13_pew,
                tuple(w2_sl[i] for i in range(sw_dn)),
                w2_pew,
                lin_cfg=lin_cfg,
                down_cfg=down_cfg,
                use_pallas=use_pallas,
                pallas_silu=psilu,
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_ep_local_{tag}", _fn)
        op.register_fake(
            lambda x, topi, experts_start, w13_sl, w13_pew, w2_sl, w2_pew: torch.empty(
                (x.shape[0], topi.shape[1], x.shape[1]),
                device=x.device,
                dtype=torch.int32,
            )
        )
    _ops[key] = op
    return op


def _ensure_moe_w13_act_ep_tp_op(
    lin_cfg: tuple[int, int, int], use_pallas: bool, *, has_bias: bool = False
) -> Any:
    psilu, dedup = _l5_flags(dedup=False)
    key = ("moe_w13_act_ep_tp", lin_cfg, use_pallas, bool(has_bias)) + _l5_key(
        psilu, dedup
    )
    if key in _ops:
        return _ops[key]

    sw_lin = lin_cfg[1]
    tag = f"l{lin_cfg[0]}x{sw_lin}m{lin_cfg[2]}_{'pal' if use_pallas else 'xla'}{'_b' if has_bias else ''}"
    tag += _l5_tag(psilu, dedup)

    def _fake(x, topi, experts_start, w13_sl, w13_pew, *extra):
        del experts_start, w13_pew, extra
        mk = x.shape[0] * topi.shape[1]
        return (
            torch.empty(
                (mk, w13_sl.shape[3] // 2), device=x.device, dtype=torch.bfloat16
            ),
            torch.empty((mk,), device=x.device, dtype=torch.float32),
            torch.empty((mk,), device=x.device, dtype=torch.int32),
            torch.empty((mk,), device=x.device, dtype=torch.int32),
            torch.empty((w13_sl.shape[1],), device=x.device, dtype=torch.int32),
            torch.empty((), device=x.device, dtype=torch.int32),
            torch.empty((mk,), device=x.device, dtype=torch.int32),
        )

    if has_bias:
        def _fn_b(
            x: jax.Array,
            topi: jax.Array,
            experts_start: jax.Array,
            w13_sl: jax.Array,
            w13_pew: jax.Array,
            w13_bias: jax.Array,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ]:
            return PM.ozaki_moe_w13_act_ep_tp(
                x,
                topi,
                experts_start,
                tuple(w13_sl[i] for i in range(sw_lin)),
                w13_pew,
                lin_cfg=lin_cfg,
                use_pallas=use_pallas,
                pallas_silu=psilu,
                w13_bias=w13_bias,
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_w13_act_ep_tp_{tag}", _fn_b)
    else:
        def _fn(
            x: jax.Array,
            topi: jax.Array,
            experts_start: jax.Array,
            w13_sl: jax.Array,
            w13_pew: jax.Array,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ]:
            return PM.ozaki_moe_w13_act_ep_tp(
                x,
                topi,
                experts_start,
                tuple(w13_sl[i] for i in range(sw_lin)),
                w13_pew,
                lin_cfg=lin_cfg,
                use_pallas=use_pallas,
                pallas_silu=psilu,
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_w13_act_ep_tp_{tag}", _fn)
    op.register_fake(_fake)
    _ops[key] = op
    return op


def _ensure_moe_epi_ep_tp_op(topk: int, *, has_bias: bool = False) -> Any:
    key = ("moe_epi_ep_tp", int(topk), bool(has_bias))
    if key not in _ops:
        tag = f"k{topk}{'_b' if has_bias else ''}"
        if has_bias:
            def _fn_b(
                g_cat: jax.Array,
                eh: jax.Array,
                pew: jax.Array,
                sorted_e: jax.Array,
                order: jax.Array,
                n_local: jax.Array,
                is_local: jax.Array,
                w2_bias: jax.Array,
            ) -> jax.Array:
                return PM.ozaki_moe_epilogue_ep_tp(
                    g_cat,
                    eh,
                    pew,
                    sorted_e,
                    order,
                    n_local,
                    is_local,
                    num_tokens=g_cat.shape[1] // int(topk),
                    topk=int(topk),
                    w2_bias=w2_bias,
                )

            op = pallas.jax_op(f"pallas::ozaki_moe_epi_ep_tp_{tag}", _fn_b)
            op.register_fake(
                lambda g_cat, eh, pew, sorted_e, order, n_local, is_local, w2_bias: torch.empty(
                    (g_cat.shape[1] // int(topk), int(topk), g_cat.shape[2]),
                    device=g_cat.device,
                    dtype=torch.int32,
                )
            )
        else:
            def _fn(
                g_cat: jax.Array,
                eh: jax.Array,
                pew: jax.Array,
                sorted_e: jax.Array,
                order: jax.Array,
                n_local: jax.Array,
                is_local: jax.Array,
            ) -> jax.Array:
                return PM.ozaki_moe_epilogue_ep_tp(
                    g_cat,
                    eh,
                    pew,
                    sorted_e,
                    order,
                    n_local,
                    is_local,
                    num_tokens=g_cat.shape[1] // int(topk),
                    topk=int(topk),
                )

            op = pallas.jax_op(f"pallas::ozaki_moe_epi_ep_tp_{tag}", _fn)
            op.register_fake(
                lambda g_cat, eh, pew, sorted_e, order, n_local, is_local: torch.empty(
                    (g_cat.shape[1] // int(topk), int(topk), g_cat.shape[2]),
                    device=g_cat.device,
                    dtype=torch.int32,
                )
            )
        _ops[key] = op
    return _ops[key]


def _ensure_moe_ep_combine_op() -> Any:
    key = "moe_ep_combine"
    if key not in _ops:
        op = pallas.jax_op(
            "pallas::ozaki_moe_ep_combine", PM.ozaki_moe_ep_combine_f32
        )
        op.register_fake(
            lambda ye_i32, topw: torch.empty(
                (ye_i32.shape[0], ye_i32.shape[2]),
                device=ye_i32.device,
                dtype=torch.float32,
            )
        )
        _ops[key] = op
    return _ops[key]


def _ensure_moe_ep_fixed_scale_op(per_channel: bool) -> Any:
    key = ("moe_ep_fixed_scale", bool(per_channel))
    if key not in _ops:
        tag = "ch" if per_channel else "tok"

        def _scale(ye_i32: jax.Array, topw: jax.Array) -> tuple[jax.Array, jax.Array]:
            return PM.fixed_moe_ep_local_scale_f32(
                ye_i32, topw, per_channel=per_channel
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_ep_fixed_scale_{tag}", _scale)
        if per_channel:
            op.register_fake(
                lambda ye_i32, topw: (
                    torch.empty(
                        ye_i32.shape, device=ye_i32.device, dtype=torch.float32
                    ),
                    torch.empty(
                        (ye_i32.shape[0], ye_i32.shape[2]),
                        device=ye_i32.device,
                        dtype=torch.bfloat16,
                    ),
                )
            )
        else:
            op.register_fake(
                lambda ye_i32, topw: (
                    torch.empty(
                        ye_i32.shape, device=ye_i32.device, dtype=torch.float32
                    ),
                    torch.empty(
                        (ye_i32.shape[0],),
                        device=ye_i32.device,
                        dtype=torch.float32,
                    ),
                )
            )
        _ops[key] = op
    return _ops[key]


def _ensure_moe_ep_fixed_quant_op(per_channel: bool) -> Any:
    key = ("moe_ep_fixed_quant", bool(per_channel))
    if key not in _ops:
        tag = "ch" if per_channel else "tok"

        def _quant(wy_f32: jax.Array, scale_glob: jax.Array) -> jax.Array:
            return PM.fixed_moe_ep_quantize_local_i32(
                wy_f32, scale_glob, per_channel=per_channel
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_ep_fixed_quant_{tag}", _quant)
        op.register_fake(
            lambda wy_f32, scale_glob: torch.empty(
                (wy_f32.shape[0], wy_f32.shape[2]),
                device=wy_f32.device,
                dtype=torch.int32,
            )
        )
        _ops[key] = op
    return _ops[key]


def _ensure_moe_ep_fixed_dequant_op(topk: int, per_channel: bool) -> Any:
    key = ("moe_ep_fixed_dequant", int(topk), bool(per_channel))
    if key not in _ops:
        tag = f"k{int(topk)}_{'ch' if per_channel else 'tok'}"

        def _dequant(q_glob: jax.Array, scale_glob: jax.Array) -> jax.Array:
            return PM.fixed_moe_ep_dequant_f32(
                q_glob, scale_glob, topk=int(topk), per_channel=per_channel
            )

        op = pallas.jax_op(f"pallas::ozaki_moe_ep_fixed_dequant_{tag}", _dequant)
        op.register_fake(
            lambda q_glob, scale_glob: torch.empty(
                q_glob.shape, device=q_glob.device, dtype=torch.float32
            )
        )
        _ops[key] = op
    return _ops[key]


def _prebuild_fixed_ep_combine_ops(topk: int) -> None:
    for per_channel in (False, True):
        _ensure_moe_ep_fixed_scale_op(per_channel)
        _ensure_moe_ep_fixed_quant_op(per_channel)
        _ensure_moe_ep_fixed_dequant_op(topk, per_channel)


def prebuild_zero_tim_moe_ops(
    *,
    topk: int,
    renormalize: bool,
    scoring_func: str,
    has_router_bias: bool = False,
    has_expert_bias: bool = False,
) -> None:
    """Prebuild all MoE Zero-TIM custom ops outside torch.compile tracing."""
    spec = _active_spec()
    prebuild_zero_tim_ops()
    _ensure_moe_w2_amax_op()
    _ensure_slice_moe_w_op(spec.lin_sw)
    _ensure_slice_moe_w_op(spec.down_sw)
    _ensure_moe_router_op(
        topk, renormalize, scoring_func, has_bias=has_router_bias
    )
    _ensure_moe_tp1_op(
        spec.lin_cfg,
        spec.effective_down_cfg,
        spec.use_pallas,
        has_bias=has_expert_bias,
    )
    _ensure_moe_w13_act_tp_op(
        spec.lin_cfg, spec.use_pallas, has_bias=has_expert_bias
    )
    _ensure_moe_w2_raw_tp_op(spec.effective_down_cfg, spec.use_pallas)
    _ensure_moe_epi_combine_tp_op(has_bias=has_expert_bias)
    _ensure_moe_ep_local_op(
        spec.lin_cfg,
        spec.effective_down_cfg,
        spec.use_pallas,
        has_bias=has_expert_bias,
    )
    _ensure_moe_w13_act_ep_tp_op(
        spec.lin_cfg, spec.use_pallas, has_bias=has_expert_bias
    )
    _ensure_moe_epi_ep_tp_op(topk, has_bias=has_expert_bias)
    _ensure_moe_ep_combine_op()
    _prebuild_fixed_ep_combine_ops(topk)


def ozaki_moe_w2_amax_ftz(w2_ekn: torch.Tensor) -> torch.Tensor:
    if not _is_tpu(w2_ekn):
        return ozaki_ftz_bf16(w2_ekn).float().abs().amax(dim=1)
    return _ensure_moe_w2_amax_op()(w2_ekn)


def preslice_moe_weights(
    layer: torch.nn.Module,
    w13_ekn: torch.Tensor,
    w2_ekn: torch.Tensor,
    mx_w2_global: torch.Tensor,
) -> list[torch.Tensor]:
    """Pre-slice [E, K, N] w13 and w2 into stacked [sw, E, K, N] int8 + pew buffers."""
    spec = _active_spec()
    bufs: list[torch.Tensor] = []

    def _slice_one(
        w_ekn: torch.Tensor, mx: torch.Tensor, sw: int, prefix: str
    ) -> None:
        if _is_tpu(w_ekn):
            op = _ensure_slice_moe_w_op(sw)
            w_sl, pew = op(w_ekn, mx)
        else:
            w_j = jnp.asarray(w_ekn.float().cpu().numpy(), dtype=jnp.bfloat16)
            mx_j = jnp.asarray(mx.float().cpu().numpy(), dtype=jnp.float32)
            sl_j, pew_j = PM.slice_moe_w_oz_ekn_jax(w_j, sw=sw, mx_global=mx_j)
            w_sl = torch.from_numpy(
                jax.device_get(jnp.stack(sl_j, axis=0)).copy()
            ).to(w_ekn.device)
            pew = torch.from_numpy(jax.device_get(pew_j).copy()).to(w_ekn.device)
        bufs.append(_set_or_copy_buffer(layer, f"{prefix}sl", w_sl))
        bufs.append(_set_or_copy_buffer(layer, f"{prefix}pew", pew))
        setattr(layer, f"{prefix}sw", sw)

    mx_w13 = ozaki_moe_w2_amax_ftz(w13_ekn)
    _slice_one(w13_ekn, mx_w13, spec.lin_sw, "_ozaki_w13_")
    _slice_one(w2_ekn, mx_w2_global, spec.down_sw, "_ozaki_w2_")
    return bufs


def ozaki_bitkey_router_topk(
    router_logits: torch.Tensor,
    *,
    topk: int,
    renormalize: bool = False,
    scoring_func: str = "softmax",
    e_score_correction_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    has_bias = e_score_correction_bias is not None
    op = _ensure_moe_router_op(
        topk, renormalize, scoring_func, has_bias=has_bias
    )
    if has_bias:
        return op(router_logits, e_score_correction_bias)
    return op(router_logits)


def ozaki_moe_forward_tp1(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    layer: torch.nn.Module,
) -> torch.Tensor:
    spec = _active_spec()
    w13_bias = getattr(layer, "w13_bias", None)
    w2_bias = getattr(layer, "w2_bias", None)
    has_bias = w13_bias is not None or w2_bias is not None
    op = _ensure_moe_tp1_op(
        spec.lin_cfg, spec.effective_down_cfg, spec.use_pallas, has_bias=has_bias
    )
    args: list[Any] = [
        x,
        topk_weights,
        topk_ids,
        getattr(layer, "_ozaki_w13_sl"),
        getattr(layer, "_ozaki_w13_pew"),
        getattr(layer, "_ozaki_w2_sl"),
        getattr(layer, "_ozaki_w2_pew"),
    ]
    if has_bias:
        b13 = (
            w13_bias
            if w13_bias is not None
            else torch.zeros(
                getattr(layer, "_ozaki_w13_pew").shape,
                dtype=torch.float32,
                device=x.device,
            )
        )
        b2 = (
            w2_bias
            if w2_bias is not None
            else torch.zeros(
                getattr(layer, "_ozaki_w2_pew").shape,
                dtype=torch.float32,
                device=x.device,
            )
        )
        args.extend([b13, b2])
    return op(*args)


def ozaki_moe_w13_act_tp(
    x: torch.Tensor, topk_ids: torch.Tensor, layer: torch.nn.Module
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    spec = _active_spec()
    w13_bias = getattr(layer, "w13_bias", None)
    has_bias = w13_bias is not None
    op = _ensure_moe_w13_act_tp_op(
        spec.lin_cfg, spec.use_pallas, has_bias=has_bias
    )
    if has_bias:
        return op(
            x,
            topk_ids,
            getattr(layer, "_ozaki_w13_sl"),
            getattr(layer, "_ozaki_w13_pew"),
            w13_bias,
        )
    return op(
        x,
        topk_ids,
        getattr(layer, "_ozaki_w13_sl"),
        getattr(layer, "_ozaki_w13_pew"),
    )


def ozaki_moe_w2_raw_tp(
    act_sorted_loc: torch.Tensor,
    mx_act_global: torch.Tensor,
    group_sizes: torch.Tensor,
    layer: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    spec = _active_spec()
    op = _ensure_moe_w2_raw_tp_op(spec.effective_down_cfg, spec.use_pallas)
    return op(
        act_sorted_loc,
        mx_act_global,
        group_sizes,
        getattr(layer, "_ozaki_w2_sl"),
    )


def ozaki_moe_epilogue_combine_tp(
    g_cat_global: torch.Tensor,
    eh_dn: torch.Tensor,
    sorted_e: torch.Tensor,
    order: torch.Tensor,
    topk_weights: torch.Tensor,
    layer: torch.nn.Module,
) -> torch.Tensor:
    w2_pew = getattr(layer, "_ozaki_w2_pew")
    w2_bias = getattr(layer, "w2_bias", None)
    has_bias = w2_bias is not None
    op = _ensure_moe_epi_combine_tp_op(has_bias=has_bias)
    if has_bias:
        return op(g_cat_global, eh_dn, w2_pew, sorted_e, order, topk_weights, w2_bias)
    return op(g_cat_global, eh_dn, w2_pew, sorted_e, order, topk_weights)


def ozaki_moe_forward_ep_local(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor,
    layer: torch.nn.Module,
) -> torch.Tensor:
    spec = _active_spec()
    w13_bias = getattr(layer, "w13_bias", None)
    w2_bias = getattr(layer, "w2_bias", None)
    has_bias = w13_bias is not None or w2_bias is not None
    op = _ensure_moe_ep_local_op(
        spec.lin_cfg, spec.effective_down_cfg, spec.use_pallas, has_bias=has_bias
    )
    args: list[Any] = [
        x,
        topk_ids,
        experts_start,
        getattr(layer, "_ozaki_w13_sl"),
        getattr(layer, "_ozaki_w13_pew"),
        getattr(layer, "_ozaki_w2_sl"),
        getattr(layer, "_ozaki_w2_pew"),
    ]
    if has_bias:
        b13 = (
            w13_bias
            if w13_bias is not None
            else torch.zeros(
                getattr(layer, "_ozaki_w13_pew").shape,
                dtype=torch.float32,
                device=x.device,
            )
        )
        b2 = (
            w2_bias
            if w2_bias is not None
            else torch.zeros(
                getattr(layer, "_ozaki_w2_pew").shape,
                dtype=torch.float32,
                device=x.device,
            )
        )
        args.extend([b13, b2])
    return op(*args)


def ozaki_moe_w13_act_ep_tp(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor,
    layer: torch.nn.Module,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    spec = _active_spec()
    w13_bias = getattr(layer, "w13_bias", None)
    has_bias = w13_bias is not None
    op = _ensure_moe_w13_act_ep_tp_op(
        spec.lin_cfg, spec.use_pallas, has_bias=has_bias
    )
    if has_bias:
        return op(
            x,
            topk_ids,
            experts_start,
            getattr(layer, "_ozaki_w13_sl"),
            getattr(layer, "_ozaki_w13_pew"),
            w13_bias,
        )
    return op(
        x,
        topk_ids,
        experts_start,
        getattr(layer, "_ozaki_w13_sl"),
        getattr(layer, "_ozaki_w13_pew"),
    )


def ozaki_moe_epilogue_ep_tp(
    g_cat_tp_global: torch.Tensor,
    eh_dn: torch.Tensor,
    sorted_local_e: torch.Tensor,
    order: torch.Tensor,
    n_local: torch.Tensor,
    is_local_i32: torch.Tensor,
    *,
    topk: int,
    layer: torch.nn.Module,
) -> torch.Tensor:
    w2_pew = getattr(layer, "_ozaki_w2_pew")
    w2_bias = getattr(layer, "w2_bias", None)
    has_bias = w2_bias is not None
    op = _ensure_moe_epi_ep_tp_op(topk, has_bias=has_bias)
    if has_bias:
        return op(
            g_cat_tp_global,
            eh_dn,
            w2_pew,
            sorted_local_e,
            order,
            n_local,
            is_local_i32,
            w2_bias,
        )
    return op(
        g_cat_tp_global,
        eh_dn,
        w2_pew,
        sorted_local_e,
        order,
        n_local,
        is_local_i32,
    )


def ozaki_moe_ep_combine(
    ye_slots_i32: torch.Tensor, topk_weights: torch.Tensor
) -> torch.Tensor:
    op = _ensure_moe_ep_combine_op()
    return op(ye_slots_i32, topk_weights)


class ZeroTimTokenDispatch(NamedTuple):
    """Token-sharding collective plan for Zero-TIM MoE under DP>1 or SP."""

    tok_group: Any
    local_rows: Any
    is_sequence_parallel: bool
    dp_size: int
    tp_group: Any | None = None


def zero_tim_all_gather(t: torch.Tensor, dim: int, grp: Any) -> torch.Tensor:
    """Bit-exact all-gather across ``grp`` along ``dim`` (TPU funcol or CPU)."""
    if t.device.type == "tpu":
        from torch.distributed import _functional_collectives as funcol

        out = funcol.all_gather_tensor(t.contiguous(), dim, grp.device_group)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = funcol.wait_tensor(out)
        return out
    if hasattr(grp, "all_gather"):
        return grp.all_gather(t.contiguous(), dim=dim)
    parts = [torch.empty_like(t) for _ in range(int(grp.world_size))]
    torch.distributed.all_gather(parts, t.contiguous(), group=grp.cpu_group)
    return torch.cat(parts, dim=dim)


def _zero_tim_all_reduce(
    t: torch.Tensor, op: str, grp: Any | None = None, *, dev_group: Any | None = None
) -> torch.Tensor:
    """All-reduce ``t`` with ``op`` (`"sum"` or `"max"`) over ``grp`` or ``dev_group``."""
    if t.device.type == "tpu":
        from torch.distributed import _functional_collectives as funcol

        pg = dev_group if dev_group is not None else grp.device_group
        out = funcol.all_reduce(t, op, pg)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = funcol.wait_tensor(out)
        return out
    if grp is not None and hasattr(grp, "all_reduce_op"):
        return grp.all_reduce_op(t, op)
    if grp is not None and op == "sum" and hasattr(grp, "all_reduce"):
        return grp.all_reduce(t)
    out = t.clone()
    red = (
        torch.distributed.ReduceOp.MAX
        if op == "max"
        else torch.distributed.ReduceOp.SUM
    )
    pg = grp.cpu_group if grp is not None else dev_group
    torch.distributed.all_reduce(out, op=red, group=pg)
    return out


def _zero_tim_reduce_scatter_sum_i32(t: torch.Tensor, grp: Any) -> torch.Tensor:
    """Exact int32 ``reduce_scatter(SUM, dim=0)`` across ``grp``.

    Flattens 3D `[G*S, K, H]` inputs to 2D `[G*S, K*H]` before the collective
    so TPU `reduce_scatter_tensor` always lowers as a standard 2D dim-0
    collective, then restores `[S, K, H]`.
    """
    orig_shape = t.shape
    world_size = int(grp.world_size)
    flat = t.reshape(orig_shape[0], -1).contiguous() if t.ndim > 2 else t.contiguous()
    if flat.device.type == "tpu":
        from torch.distributed import _functional_collectives as funcol

        out = funcol.reduce_scatter_tensor(flat, "sum", 0, grp.device_group)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = funcol.wait_tensor(out)
    elif hasattr(grp, "reduce_scatter"):
        out = grp.reduce_scatter(flat, dim=0)
    else:
        out = torch.empty(
            (flat.shape[0] // world_size, *flat.shape[1:]),
            dtype=flat.dtype,
            device=flat.device,
        )
        torch.distributed.reduce_scatter_tensor(
            out, flat, op=torch.distributed.ReduceOp.SUM, group=grp.cpu_group
        )
    if t.ndim > 2:
        return out.reshape(orig_shape[0] // world_size, *orig_shape[1:])
    return out


def slice_zero_tim_token_rows(
    t: torch.Tensor, dispatch: ZeroTimTokenDispatch
) -> torch.Tensor:
    """Slice this rank's local token rows using ``tok_group.rank_in_group``."""
    rank = int(dispatch.tok_group.rank_in_group)
    start = rank * dispatch.local_rows
    return t[start : start + dispatch.local_rows]


def _is_orthogonal_2d_ep(tok_grp: Any, tp_grp: Any, ep_grp: Any) -> bool:
    """True when ``ep_grp`` is the exact Cartesian product ``tok_grp x tp_grp``."""
    tok_ranks = tuple(getattr(tok_grp, "ranks", ()))
    tp_ranks = tuple(getattr(tp_grp, "ranks", ()))
    ep_ranks = tuple(getattr(ep_grp, "ranks", ()))
    if not tok_ranks or not tp_ranks or not ep_ranks:
        return False
    if len(tok_ranks) * len(tp_ranks) != len(ep_ranks):
        return False
    tok_set = set(tok_ranks)
    tp_set = set(tp_ranks)
    ep_set = set(ep_ranks)
    return (
        tok_set.issubset(ep_set)
        and tp_set.issubset(ep_set)
        and len(tok_set & tp_set) == 1
    )


def _reduce_and_scatter_ep_i32(
    t: torch.Tensor,
    *,
    ep_group: Any | None,
    ep_dev_group: Any | None,
    dispatch: ZeroTimTokenDispatch | None,
) -> torch.Tensor:
    """Exact int32 EP reduction returning local token rows without double-reduce.

    - ``dispatch is None`` (`DP=1, not SP`): standard ``AllReduce(SUM, int32)``
      over ``ep_group`` / ``ep_dev_group``.
    - ``tok_group.ranks == ep_group.ranks`` (e.g. ``DP=4 TP=1 EP=4`` or SP with
      ``EP = DP * TP``): single ``reduce_scatter_tensor(SUM, int32)`` over
      ``ep_group`` (halves ICI bytes vs AllReduce and avoids any post-combine).
    - Orthogonal 2D ``DP x TP == EP`` (e.g. ``DP=2 TP=2 EP=4``, ``not SP``):
      ``reduce_scatter_tensor(SUM, int32)`` over ``dp_group`` followed by
      ``AllReduce(SUM, int32)`` over ``tp_group`` on local rows only.
    - Any other subgroup topology: ``AllReduce(SUM, int32)`` over ``ep_group``
      followed by local slice via ``tok_group.rank_in_group``.
    """
    if dispatch is None:
        return _zero_tim_all_reduce(t, "sum", ep_group, dev_group=ep_dev_group)

    tok_grp = dispatch.tok_group
    ep_ranks = tuple(getattr(ep_group, "ranks", ())) if ep_group is not None else ()
    tok_ranks = tuple(getattr(tok_grp, "ranks", ()))
    if ep_group is not None and ep_ranks and tok_ranks == ep_ranks:
        return _zero_tim_reduce_scatter_sum_i32(t, ep_group)

    tp_grp = dispatch.tp_group
    if (
        ep_group is not None
        and not dispatch.is_sequence_parallel
        and tp_grp is not None
        and int(tp_grp.world_size) > 1
        and _is_orthogonal_2d_ep(tok_grp, tp_grp, ep_group)
    ):
        local_partial = _zero_tim_reduce_scatter_sum_i32(t, tok_grp)
        return _zero_tim_all_reduce(local_partial, "sum", tp_grp)

    reduced = _zero_tim_all_reduce(t, "sum", ep_group, dev_group=ep_dev_group)
    return slice_zero_tim_token_rows(reduced, dispatch)


def ozaki_moe_ep_reduce_and_combine(
    ye_slots_i32: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    ep_group: Any | None = None,
    ep_dev_group: Any | None = None,
    dispatch: ZeroTimTokenDispatch | None = None,
    local_topk_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """EP int32 reduce/scatter + combine honoring `TPU_ZERO_TIM_EP_FIXED_COMBINE`.

    - `"0"` (default): exact int32 EP reduction (`reduce_scatter` when token
      rows are sharded across DP/SP, else `all_reduce`) on `[M, topk, H]` +
      binary-tree FP32 combine on local `[S, topk, H]`.
    - `"1"`: token-scalar AllReduce(MAX, f32) `[M]` + fixed-point int32 EP
      reduction/scatter `[M, H] -> [S, H]` + dequant on local rows.
    - `"2"`: per-channel AllReduce(MAX, bf16) `[M, H]` + fixed-point int32 EP
      reduction/scatter `[M, H] -> [S, H]` + dequant on local rows.
    """
    fc_mode = _ep_fixed_combine_mode()
    has_ep = (
        ep_group is not None and int(ep_group.world_size) > 1
    ) or ep_dev_group is not None

    if fc_mode == "0":
        if has_ep:
            ye_local = _reduce_and_scatter_ep_i32(
                ye_slots_i32,
                ep_group=ep_group,
                ep_dev_group=ep_dev_group,
                dispatch=dispatch,
            )
        elif dispatch is not None:
            ye_local = slice_zero_tim_token_rows(ye_slots_i32, dispatch)
        else:
            ye_local = ye_slots_i32

        if local_topk_weights is not None:
            tw_local = local_topk_weights
        elif dispatch is not None:
            tw_local = slice_zero_tim_token_rows(topk_weights, dispatch)
        else:
            tw_local = topk_weights
        return ozaki_moe_ep_combine(ye_local, tw_local)

    per_channel = fc_mode == "2"
    if not has_ep:
        ye_local = (
            slice_zero_tim_token_rows(ye_slots_i32, dispatch)
            if dispatch is not None
            else ye_slots_i32
        )
        tw_local = (
            local_topk_weights
            if local_topk_weights is not None
            else (
                slice_zero_tim_token_rows(topk_weights, dispatch)
                if dispatch is not None
                else topk_weights
            )
        )
        topk = int(tw_local.shape[1])
        wy_loc, scale_loc = _ensure_moe_ep_fixed_scale_op(per_channel)(
            ye_local, tw_local
        )
        q_loc = _ensure_moe_ep_fixed_quant_op(per_channel)(wy_loc, scale_loc)
        return _ensure_moe_ep_fixed_dequant_op(topk, per_channel)(q_loc, scale_loc)

    topk = int(topk_weights.shape[1])
    wy_loc, scale_loc = _ensure_moe_ep_fixed_scale_op(per_channel)(
        ye_slots_i32, topk_weights
    )
    scale_glob = _zero_tim_all_reduce(
        scale_loc, "max", ep_group, dev_group=ep_dev_group
    )
    q_loc = _ensure_moe_ep_fixed_quant_op(per_channel)(wy_loc, scale_glob)
    q_local = _reduce_and_scatter_ep_i32(
        q_loc,
        ep_group=ep_group,
        ep_dev_group=ep_dev_group,
        dispatch=dispatch,
    )
    scale_local = (
        slice_zero_tim_token_rows(scale_glob, dispatch)
        if dispatch is not None
        else scale_glob
    )
    return _ensure_moe_ep_fixed_dequant_op(topk, per_channel)(q_local, scale_local)


# ================= P87 Hybrid Zero-TIM 2.0 (CertiSum MXFP4 experts) ===========
#
# Routed-expert weights are stored as a fixed operand pair (w_a, w_b):
#   Var A (BF16 weight cache):   w_a = decoded bf16 [E, K, N], w_b = dummy [1] u32
#   Var B (4.25-bit packed HBM): w_a = wp u32 [E, K_pad//8, N_pad],
#                                w_b = ws u32 [E, K_pad//32, N_pad]
#     TPU_ZERO_TIM_MXFP4_WS_PACK=1:  w_b = ws4 u32 [E, K_pad//128, N_pad]
#                                (4 E8M0 bytes per word; kernels detect the
#                                layout from the shapes, outputs bitwise equal)
# so every hybrid op has one signature for both variants and never copies
# weights per call.


def _hyb_flags(spec: ZeroTimModeSpec) -> tuple[bool, str, bool, bool]:
    return (
        bool(spec.mxfp4_packed),
        str(spec.mxfp4_scale_mode),
        bool(spec.mxfp4_had32),
        bool(spec.use_pallas),
    )


def _hyb_w_main(w_a: jax.Array, w_b: jax.Array, packed: bool) -> tuple[jax.Array, ...]:
    return (w_a, w_b) if packed else (w_a,)


def _hyb_ws_pack4(packed: bool) -> bool:
    """Var B only: store 4 E8M0 scale bytes per uint32 (TPU_ZERO_TIM_MXFP4_WS_PACK)."""
    return bool(packed and envs.TPU_ZERO_TIM_MXFP4_WS_PACK)


def _hyb_large_tile(packed: bool) -> bool:
    """Var B only: bk=512/tn=512 Pallas GMM tiles (TPU_ZERO_TIM_MXFP4_LARGE_TILE)."""
    return bool(packed and envs.TPU_ZERO_TIM_MXFP4_LARGE_TILE)


def _hyb_ws_rows(k_pad: int, ws_pack4: bool) -> int:
    return k_pad // (PM.MXFP4_BLOCK * (PM.MXFP4_WS_PACK if ws_pack4 else 1))


def _ensure_hyb_prep_op(
    packed: bool, scale_mode: str, had32: bool, ws_pack4: bool = False
) -> Any:
    key = ("hyb_prep", packed, scale_mode, had32, ws_pack4)
    if key in _ops:
        return _ops[key]
    tag = (
        f"{'p' if packed else 'a'}_{scale_mode}{'_h32' if had32 else ''}"
        f"{'_ws4' if ws_pack4 else ''}"
    )

    def _fn(w_ekn: jax.Array) -> tuple[jax.Array, ...]:
        w_main, blk, fbmx = PM.prepare_mxfp4_expert_weights_jax(
            w_ekn,
            scale_mode=scale_mode,
            use_fwht32=had32,
            packed=packed,
            ws_pack4=ws_pack4,
        )
        if packed:
            return w_main[0], w_main[1], blk, fbmx
        return w_main[0], jnp.zeros((1,), jnp.uint32), blk, fbmx

    def _fake(w):
        e, k, n = w.shape
        nb = k // PM.MXFP4_BLOCK
        if packed:
            kp = -(-k // PM.MXFP4_K_ALIGN) * PM.MXFP4_K_ALIGN
            np_ = -(-n // PM.MXFP4_N_ALIGN) * PM.MXFP4_N_ALIGN
            wa = torch.empty((e, kp // 8, np_), device=w.device, dtype=torch.uint32)
            wb = torch.empty(
                (e, _hyb_ws_rows(kp, ws_pack4), np_),
                device=w.device,
                dtype=torch.uint32,
            )
        else:
            wa = torch.empty((e, k, n), device=w.device, dtype=torch.bfloat16)
            wb = torch.empty((1,), device=w.device, dtype=torch.uint32)
        return (
            wa,
            wb,
            torch.empty((4, e, n, nb), device=w.device, dtype=torch.int32),
            torch.empty((e, n), device=w.device, dtype=torch.float32),
        )

    op = pallas.jax_op(f"pallas::ozaki_hyb_prep_{tag}", _fn)
    op.register_fake(_fake)
    _ops[key] = op
    return op


def _ensure_hyb_desc_op() -> Any:
    key = "hyb_desc"
    if key not in _ops:
        op = pallas.jax_op("pallas::ozaki_hyb_desc", PM.certisum_expert_desc_jax)
        op.register_fake(
            lambda blk: torch.empty(
                (4, blk.shape[1]), device=blk.device, dtype=torch.float32
            )
        )
        _ops[key] = op
    return _ops[key]


def _ensure_hyb_local_op(
    packed: bool, scale_mode: str, had32: bool, use_pallas: bool, n13: int, h: int
) -> Any:
    psilu, dedup = _l5_flags(dedup=True)
    colfb = _l5_colfb()
    ltile = _hyb_large_tile(packed)
    key = ("hyb_local", packed, scale_mode, had32, use_pallas, n13, h) + _l5_key(
        psilu, dedup
    )
    key += ("colfb",) if colfb else ()
    key += ("ltile",) if ltile else ()
    if key in _ops:
        return _ops[key]
    tag = (
        f"{'p' if packed else 'a'}_{scale_mode}{'_h32' if had32 else ''}_"
        f"{'pal' if use_pallas else 'xla'}_n{n13}_h{h}"
    )
    tag += _l5_tag(psilu, dedup) + ("_cf" if colfb else "") + ("_lt" if ltile else "")

    def _impl(
        x: jax.Array,
        topi: jax.Array,
        experts_start: jax.Array,
        w13_a: jax.Array,
        w13_b: jax.Array,
        w13_desc: jax.Array,
        w13_fbmx: jax.Array,
        w2_a: jax.Array,
        w2_b: jax.Array,
        w2_desc: jax.Array,
        w2_fbmx: jax.Array,
        w13_colfb: tuple[jax.Array, jax.Array] | None,
        w2_colfb: tuple[jax.Array, jax.Array] | None,
    ) -> jax.Array:
        return PM.hybrid_moe_forward_local_jax(
            x,
            topi,
            experts_start,
            _hyb_w_main(w13_a, w13_b, packed),
            w13_desc,
            w13_fbmx,
            _hyb_w_main(w2_a, w2_b, packed),
            w2_desc,
            w2_fbmx,
            n13=n13,
            h_dim=h,
            packed=packed,
            scale_mode=scale_mode,
            use_fwht32=had32,
            use_pallas=use_pallas,
            pallas_silu=psilu,
            certisum_dedup=dedup,
            w13_colfb=w13_colfb,
            w2_colfb=w2_colfb,
            large_tile=ltile,
        )

    if colfb:

        def _fn_cf(
            x: jax.Array,
            topi: jax.Array,
            experts_start: jax.Array,
            w13_a: jax.Array,
            w13_b: jax.Array,
            w13_desc: jax.Array,
            w13_fbmx: jax.Array,
            w2_a: jax.Array,
            w2_b: jax.Array,
            w2_desc: jax.Array,
            w2_fbmx: jax.Array,
            w13_cdesc: jax.Array,
            w13_cols: jax.Array,
            w2_cdesc: jax.Array,
            w2_cols: jax.Array,
        ) -> jax.Array:
            return _impl(
                x, topi, experts_start, w13_a, w13_b, w13_desc, w13_fbmx,
                w2_a, w2_b, w2_desc, w2_fbmx,
                (w13_cdesc, w13_cols), (w2_cdesc, w2_cols),
            )

        op = pallas.jax_op(f"pallas::ozaki_hyb_local_{tag}", _fn_cf)
    else:

        def _fn(
            x: jax.Array,
            topi: jax.Array,
            experts_start: jax.Array,
            w13_a: jax.Array,
            w13_b: jax.Array,
            w13_desc: jax.Array,
            w13_fbmx: jax.Array,
            w2_a: jax.Array,
            w2_b: jax.Array,
            w2_desc: jax.Array,
            w2_fbmx: jax.Array,
        ) -> jax.Array:
            return _impl(
                x, topi, experts_start, w13_a, w13_b, w13_desc, w13_fbmx,
                w2_a, w2_b, w2_desc, w2_fbmx, None, None,
            )

        op = pallas.jax_op(f"pallas::ozaki_hyb_local_{tag}", _fn)
    op.register_fake(
        lambda x, topi, *rest: torch.empty(
            (x.shape[0], topi.shape[1], h), device=x.device, dtype=torch.int32
        )
    )
    _ops[key] = op
    return op


def _ensure_hyb_w13_act_op(
    packed: bool, scale_mode: str, had32: bool, use_pallas: bool, n13: int
) -> Any:
    psilu, dedup = _l5_flags(dedup=True)
    colfb = _l5_colfb()
    ltile = _hyb_large_tile(packed)
    key = ("hyb_w13_act", packed, scale_mode, had32, use_pallas, n13) + _l5_key(
        psilu, dedup
    )
    key += ("colfb",) if colfb else ()
    key += ("ltile",) if ltile else ()
    if key in _ops:
        return _ops[key]
    tag = (
        f"{'p' if packed else 'a'}_{scale_mode}{'_h32' if had32 else ''}_"
        f"{'pal' if use_pallas else 'xla'}_n{n13}"
    )
    tag += _l5_tag(psilu, dedup) + ("_cf" if colfb else "") + ("_lt" if ltile else "")

    def _impl(
        x: jax.Array,
        topi: jax.Array,
        experts_start: jax.Array,
        w13_a: jax.Array,
        w13_b: jax.Array,
        w13_desc: jax.Array,
        w13_fbmx: jax.Array,
        w13_colfb: tuple[jax.Array, jax.Array] | None,
    ) -> tuple[jax.Array, ...]:
        return PM.hybrid_moe_w13_act_jax(
            x,
            topi,
            experts_start,
            _hyb_w_main(w13_a, w13_b, packed),
            w13_desc,
            w13_fbmx,
            n13=n13,
            packed=packed,
            scale_mode=scale_mode,
            use_fwht32=had32,
            use_pallas=use_pallas,
            pallas_silu=psilu,
            certisum_dedup=dedup,
            w13_colfb=w13_colfb,
            large_tile=ltile,
        )

    def _fake(x, topi, experts_start, w13_a, w13_b, w13_desc, w13_fbmx, *extra):
        del experts_start, w13_a, w13_b, w13_fbmx, extra
        r = x.shape[0] * topi.shape[1]
        dev = x.device
        return (
            torch.empty((r, n13 // 2), device=dev, dtype=torch.bfloat16),
            torch.empty((r,), device=dev, dtype=torch.int32),
            torch.empty((r,), device=dev, dtype=torch.int32),
            torch.empty((w13_desc.shape[1],), device=dev, dtype=torch.int32),
            torch.empty((), device=dev, dtype=torch.int32),
            torch.empty((r,), device=dev, dtype=torch.int32),
        )

    if colfb:

        def _fn_cf(
            x: jax.Array,
            topi: jax.Array,
            experts_start: jax.Array,
            w13_a: jax.Array,
            w13_b: jax.Array,
            w13_desc: jax.Array,
            w13_fbmx: jax.Array,
            w13_cdesc: jax.Array,
            w13_cols: jax.Array,
        ) -> tuple[jax.Array, ...]:
            return _impl(
                x, topi, experts_start, w13_a, w13_b, w13_desc, w13_fbmx,
                (w13_cdesc, w13_cols),
            )

        op = pallas.jax_op(f"pallas::ozaki_hyb_w13_act_{tag}", _fn_cf)
    else:

        def _fn(
            x: jax.Array,
            topi: jax.Array,
            experts_start: jax.Array,
            w13_a: jax.Array,
            w13_b: jax.Array,
            w13_desc: jax.Array,
            w13_fbmx: jax.Array,
        ) -> tuple[jax.Array, ...]:
            return _impl(
                x, topi, experts_start, w13_a, w13_b, w13_desc, w13_fbmx, None
            )

        op = pallas.jax_op(f"pallas::ozaki_hyb_w13_act_{tag}", _fn)
    op.register_fake(_fake)
    _ops[key] = op
    return op


def _ensure_hyb_w2_a_op(
    packed: bool, scale_mode: str, had32: bool, use_pallas: bool, h: int
) -> Any:
    _, dedup = _l5_flags(dedup=True)
    ltile = _hyb_large_tile(packed)
    key = ("hyb_w2_a", packed, scale_mode, had32, use_pallas, h) + _l5_key(False, dedup)
    key += ("ltile",) if ltile else ()
    if key in _ops:
        return _ops[key]
    tag = (
        f"{'p' if packed else 'a'}_{scale_mode}{'_h32' if had32 else ''}_"
        f"{'pal' if use_pallas else 'xla'}_h{h}"
    )
    tag += _l5_tag(False, dedup) + ("_lt" if ltile else "")

    def _fn(
        act: jax.Array, gs: jax.Array, w2_a: jax.Array, w2_b: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return PM.certisum_mxfp4_rowpar_stage_a_jax(
            act,
            _hyb_w_main(w2_a, w2_b, packed),
            gs,
            n_dim=h,
            packed=packed,
            scale_mode=scale_mode,
            use_fwht32=had32,
            use_pallas=use_pallas,
            certisum_dedup=dedup,
            large_tile=ltile,
        )

    def _fake(act, gs, w2_a, w2_b):
        del gs, w2_a, w2_b
        r, k = act.shape
        dev = act.device
        return (
            torch.empty((r, h), device=dev, dtype=torch.float32),
            torch.empty((4, r, k // PM.MXFP4_BLOCK), device=dev, dtype=torch.int32),
            torch.empty((r,), device=dev, dtype=torch.float32),
        )

    op = pallas.jax_op(f"pallas::ozaki_hyb_w2_a_{tag}", _fn)
    op.register_fake(_fake)
    _ops[key] = op
    return op


def _ensure_hyb_w2_b_op(packed: bool, scale_mode: str, had32: bool, h: int) -> Any:
    _, dedup = _l5_flags(dedup=True)
    key = ("hyb_w2_b", packed, scale_mode, had32, h) + _l5_key(False, dedup)
    if key in _ops:
        return _ops[key]
    tag = f"{'p' if packed else 'a'}_{scale_mode}{'_h32' if had32 else ''}_h{h}"
    tag += _l5_tag(False, dedup)

    def _fn(
        act: jax.Array,
        blk_full: jax.Array,
        mx_g: jax.Array,
        w2_a: jax.Array,
        w2_b: jax.Array,
        w2_desc: jax.Array,
        w2_fbmx: jax.Array,
        sorted_e: jax.Array,
        gs: jax.Array,
        n_local: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return PM.certisum_mxfp4_rowpar_stage_b_jax(
            act,
            blk_full,
            mx_g,
            _hyb_w_main(w2_a, w2_b, packed),
            w2_desc,
            w2_fbmx,
            sorted_e,
            gs,
            n_local,
            n_dim=h,
            packed=packed,
            scale_mode=scale_mode,
            use_fwht32=had32,
            use_pallas=True,
            certisum_dedup=dedup,
        )

    def _fake(
        act, blk_full, mx_g, w2_a, w2_b, w2_desc, w2_fbmx, sorted_e, gs, n_local
    ):
        del blk_full, mx_g, w2_a, w2_b, w2_desc, w2_fbmx, sorted_e, gs, n_local
        r = act.shape[0]
        dev = act.device
        return (
            torch.empty((r,), device=dev, dtype=torch.int32),
            torch.empty(
                (PM.MXFP4_FB_CFG[2] + 1, r, h), device=dev, dtype=torch.int32
            ),
        )

    op = pallas.jax_op(f"pallas::ozaki_hyb_w2_b_{tag}", _fn)
    op.register_fake(_fake)
    _ops[key] = op
    return op


def _ensure_hyb_w2_epi_op(topk: int) -> Any:
    key = ("hyb_w2_epi", int(topk))
    if key in _ops:
        return _ops[key]

    def _fn(
        y_fast: jax.Array,
        fail: jax.Array,
        g_fb: jax.Array,
        mx_g: jax.Array,
        w2_fbmx: jax.Array,
        sorted_e: jax.Array,
        n_local: jax.Array,
        order: jax.Array,
        is_local: jax.Array,
    ) -> jax.Array:
        ye = PM.certisum_mxfp4_rowpar_epilogue_jax(
            y_fast, fail, g_fb, mx_g, w2_fbmx, sorted_e, n_local, out_bf16=False
        )
        return PM.hybrid_scatter_slots_i32(
            ye,
            order,
            is_local,
            num_tokens=y_fast.shape[0] // int(topk),
            topk=int(topk),
        )

    op = pallas.jax_op(f"pallas::ozaki_hyb_w2_epi_k{topk}", _fn)
    op.register_fake(
        lambda y_fast, fail, g_fb, mx_g, w2_fbmx, sorted_e, n_local, order, is_local: torch.empty(
            (y_fast.shape[0] // int(topk), int(topk), y_fast.shape[1]),
            device=y_fast.device,
            dtype=torch.int32,
        )
    )
    _ops[key] = op
    return op


def _hyb_all_reduce(t: torch.Tensor, op: str, grp: Any) -> torch.Tensor:
    from torch.distributed import _functional_collectives as funcol

    if _is_tpu(t):
        out = funcol.all_reduce(t, op, grp.device_group)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = funcol.wait_tensor(out)
        return out
    red = {
        "max": torch.distributed.ReduceOp.MAX,
        "sum": torch.distributed.ReduceOp.SUM,
    }[op]
    out = t.clone()
    torch.distributed.all_reduce(out, op=red, group=grp.cpu_group)
    return out


def _hyb_all_gather(t: torch.Tensor, dim: int, grp: Any) -> torch.Tensor:
    from torch.distributed import _functional_collectives as funcol

    if _is_tpu(t):
        out = funcol.all_gather_tensor(t, dim, grp.device_group)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = funcol.wait_tensor(out)
        return out
    parts = [torch.empty_like(t) for _ in range(grp.world_size)]
    torch.distributed.all_gather(parts, t.contiguous(), group=grp.cpu_group)
    return torch.cat(parts, dim=dim)


def _hyb_prep_cpu(
    w_ekn: torch.Tensor,
    packed: bool,
    scale_mode: str,
    had32: bool,
    ws_pack4: bool = False,
) -> tuple[torch.Tensor, ...]:
    w_j = jnp.asarray(w_ekn.float().cpu().numpy(), dtype=jnp.bfloat16)
    w_main, blk, fbmx = PM.prepare_mxfp4_expert_weights_jax(
        w_j, scale_mode=scale_mode, use_fwht32=had32, packed=packed, ws_pack4=ws_pack4
    )

    def _t(a: jax.Array) -> torch.Tensor:
        arr = jax.device_get(a)
        if arr.dtype == jnp.bfloat16:
            return torch.from_numpy(arr.astype("float32").copy()).to(
                device=w_ekn.device, dtype=torch.bfloat16
            )
        if str(arr.dtype) == "uint32":
            return torch.from_numpy(arr.view("int32").copy()).view(torch.uint32).to(
                w_ekn.device
            )
        return torch.from_numpy(arr.copy()).to(w_ekn.device)

    wa = _t(w_main[0])
    wb = _t(w_main[1]) if packed else torch.zeros(
        (1,), dtype=torch.uint32, device=w_ekn.device
    )
    return wa, wb, _t(blk), _t(fbmx)


def _hyb_desc(blk: torch.Tensor) -> torch.Tensor:
    if _is_tpu(blk):
        return _ensure_hyb_desc_op()(blk)
    d = PM.certisum_expert_desc_jax(jnp.asarray(blk.cpu().numpy()))
    return torch.from_numpy(jax.device_get(d).copy()).to(blk.device)


def _ensure_hyb_colfb_desc_op() -> Any:
    key = "hyb_colfb_desc"
    if key not in _ops:

        def _fn(blk: jax.Array, fbmx: jax.Array) -> tuple[jax.Array, jax.Array]:
            cdesc = PM.certisum_col_desc_jax(blk)
            cand = PM.certisum_colfb_candidates_jax(cdesc, fbmx)
            return cdesc, cand.astype(jnp.int32)

        op = pallas.jax_op("pallas::ozaki_hyb_colfb_desc", _fn)
        op.register_fake(
            lambda blk, fbmx: (
                torch.empty(
                    (5, blk.shape[1], blk.shape[2]),
                    device=blk.device,
                    dtype=torch.float32,
                ),
                torch.empty((blk.shape[2],), device=blk.device, dtype=torch.int32),
            )
        )
        _ops[key] = op
    return _ops[key]


def _hyb_colfb(
    blk: torch.Tensor, fbmx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(col_desc [5, E, N] f32, static column subset S [S_pad] int32) for COLFB."""
    if _is_tpu(blk):
        cdesc, cand = _ensure_hyb_colfb_desc_op()(blk, fbmx)
        cand_np = cand.cpu().numpy()
    else:
        cd = PM.certisum_col_desc_jax(jnp.asarray(blk.cpu().numpy()))
        cand_np = jax.device_get(
            PM.certisum_colfb_candidates_jax(cd, jnp.asarray(fbmx.cpu().numpy()))
        )
        cdesc = torch.from_numpy(jax.device_get(cd).copy()).to(blk.device)
    cols = PM.certisum_colfb_cols_np(cand_np)
    return cdesc, torch.from_numpy(cols).to(blk.device)


def preslice_moe_hybrid_mxfp4_weights(
    layer: torch.nn.Module,
    w13_ekn: torch.Tensor,
    w2_ekn: torch.Tensor,
    moe_tp_grp: Any | None,
) -> list[torch.Tensor]:
    """Quantize routed experts to CertiSum MXFP4 + global certificate descriptors.

    `moe_tp_grp` (when `moe_tp_size > 1`): w13 is column-parallel, so its
    per-expert descriptor is AllReduced (MAX); w2 is row-parallel (K-sharded),
    so its block descriptors are AllGathered along K and its fallback column
    amax is AllReduced (MAX). The certificate is thus identical to TP=1.

    Var B HBM per local expert (K_pad = ceil(K/256)*256, N_pad = ceil(N/128)*128):
    wp = K_pad*N_pad/2 bytes; ws = K_pad*N_pad/8 bytes (one E8M0 per uint32) or
    K_pad*N_pad/32 bytes with TPU_ZERO_TIM_MXFP4_WS_PACK=1 (5 -> 4.25 bit/weight).
    """
    spec = _active_spec()
    packed, scale_mode, had32, _ = _hyb_flags(spec)
    ws_pack4 = _hyb_ws_pack4(packed)

    def _prep(w: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if _is_tpu(w):
            return _ensure_hyb_prep_op(packed, scale_mode, had32, ws_pack4)(w)
        return _hyb_prep_cpu(w, packed, scale_mode, had32, ws_pack4)

    w13_a, w13_b, blk13, fb13 = _prep(w13_ekn)
    w2_a, w2_b, blk2, fb2 = _prep(w2_ekn)
    desc13 = _hyb_desc(blk13)
    if moe_tp_grp is not None and int(moe_tp_grp.world_size) > 1:
        desc13 = _hyb_all_reduce(desc13, "max", moe_tp_grp)
        blk2 = _hyb_all_gather(blk2, 3, moe_tp_grp)
        fb2 = _hyb_all_reduce(fb2, "max", moe_tp_grp)
    desc2 = _hyb_desc(blk2)
    colfb_bufs: tuple[tuple[str, torch.Tensor], ...] = ()
    if _l5_colfb():
        # Column-local: w13 shards need no collective; w2 uses the K-gathered
        # blocks + global amax (only the full-K local path consumes it).
        cd13, cols13 = _hyb_colfb(blk13, fb13)
        cd2, cols2 = _hyb_colfb(blk2, fb2)
        colfb_bufs = (
            ("_hyb_w13_cdesc", cd13),
            ("_hyb_w13_cols", cols13),
            ("_hyb_w2_cdesc", cd2),
            ("_hyb_w2_cols", cols2),
        )

    bufs: list[torch.Tensor] = []
    for name, t in (
        ("_hyb_w13_a", w13_a),
        ("_hyb_w13_b", w13_b),
        ("_hyb_w13_desc", desc13),
        ("_hyb_w13_fbmx", fb13),
        ("_hyb_w2_a", w2_a),
        ("_hyb_w2_b", w2_b),
        ("_hyb_w2_desc", desc2),
        ("_hyb_w2_fbmx", fb2),
        (
            "_hyb_zero_start",
            torch.zeros((), dtype=torch.int32, device=w13_ekn.device),
        ),
        *colfb_bufs,
    ):
        bufs.append(_set_or_copy_buffer(layer, name, t))
    layer._hyb_n13 = int(w13_ekn.shape[2])
    layer._hyb_h = int(w2_ekn.shape[2])
    return bufs


def prebuild_zero_tim_hybrid_moe_ops(*, topk: int, n13: int, h: int) -> None:
    spec = _active_spec()
    packed, scale_mode, had32, use_pallas = _hyb_flags(spec)
    _ensure_hyb_prep_op(packed, scale_mode, had32, _hyb_ws_pack4(packed))
    _ensure_hyb_desc_op()
    _ensure_hyb_local_op(packed, scale_mode, had32, use_pallas, n13, h)
    _ensure_hyb_w13_act_op(packed, scale_mode, had32, use_pallas, n13)
    _ensure_hyb_w2_a_op(packed, scale_mode, had32, use_pallas, h)
    _ensure_hyb_w2_b_op(packed, scale_mode, had32, h)
    _ensure_hyb_w2_epi_op(topk)
    _ensure_moe_ep_combine_op()
    _prebuild_fixed_ep_combine_ops(topk)


def _hyb_w13_args(layer: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    return (
        layer._hyb_w13_a,
        layer._hyb_w13_b,
        layer._hyb_w13_desc,
        layer._hyb_w13_fbmx,
    )


def _hyb_w2_args(layer: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    return (layer._hyb_w2_a, layer._hyb_w2_b, layer._hyb_w2_desc, layer._hyb_w2_fbmx)


def hybrid_moe_forward_local(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor,
    layer: torch.nn.Module,
) -> torch.Tensor:
    """Full-K local experts (TP=1 or 1D EP) -> disjoint int32 `[M, topk, H]`."""
    packed, scale_mode, had32, use_pallas = _hyb_flags(_active_spec())
    op = _ensure_hyb_local_op(
        packed, scale_mode, had32, use_pallas, layer._hyb_n13, layer._hyb_h
    )
    extra = (
        (layer._hyb_w13_cdesc, layer._hyb_w13_cols, layer._hyb_w2_cdesc,
         layer._hyb_w2_cols)
        if _l5_colfb()
        else ()
    )
    return op(
        x, topk_ids, experts_start, *_hyb_w13_args(layer), *_hyb_w2_args(layer),
        *extra,
    )


def hybrid_moe_forward_rowpar(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor,
    layer: torch.nn.Module,
    moe_tp_grp: Any,
) -> torch.Tensor:
    """TP_moe > 1 (non-EP TP or 2D TP_moe x EP) -> int32 `[M, topk, H]` slots.

    Collectives over `moe_tp_grp` are unconditional and shape-static:
    AllGather(block desc), AllReduce(MAX, amax), AllReduce(SUM, f32 fast
    partials; exact for certified rows), AllReduce(SUM, int32 fallback partials).
    """
    packed, scale_mode, had32, use_pallas = _hyb_flags(_active_spec())
    h = layer._hyb_h
    act, order, sorted_e, gs, n_local, is_local = _ensure_hyb_w13_act_op(
        packed, scale_mode, had32, use_pallas, layer._hyb_n13
    )(
        x, topk_ids, experts_start, *_hyb_w13_args(layer),
        *((layer._hyb_w13_cdesc, layer._hyb_w13_cols) if _l5_colfb() else ()),
    )
    y_fast, blk, mx_a = _ensure_hyb_w2_a_op(
        packed, scale_mode, had32, use_pallas, h
    )(act, gs, layer._hyb_w2_a, layer._hyb_w2_b)
    blk = _hyb_all_gather(blk, 2, moe_tp_grp)
    mx_a = _hyb_all_reduce(mx_a, "max", moe_tp_grp)
    y_fast = _hyb_all_reduce(y_fast, "sum", moe_tp_grp)
    fail, g_fb = _ensure_hyb_w2_b_op(packed, scale_mode, had32, h)(
        act, blk, mx_a, *_hyb_w2_args(layer), sorted_e, gs, n_local
    )
    g_fb = _hyb_all_reduce(g_fb, "sum", moe_tp_grp)
    return _ensure_hyb_w2_epi_op(int(topk_ids.shape[1]))(
        y_fast, fail, g_fb, mx_a, layer._hyb_w2_fbmx, sorted_e, n_local, order,
        is_local,
    )

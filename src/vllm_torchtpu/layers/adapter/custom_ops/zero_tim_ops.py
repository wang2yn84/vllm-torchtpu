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

from typing import Any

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
)

_ops: dict[Any, Any] = {}


def _is_tpu(x: torch.Tensor) -> bool:
    return x.device.type == "tpu"


def _active_spec() -> ZeroTimModeSpec:
    return get_zero_tim_spec(envs.TPU_ZERO_TIM_MODE)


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
        module.register_buffer(f"{prefix}w{idx}", ws, persistent=False)
        bufs.append(ws)
    module.register_buffer(f"{prefix}pew", pew, persistent=False)
    bufs.append(pew)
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

    # Pre-slice GateLinear modules that bypassed VllmUnquantizedLinearMethod
    # (e.g. OlmoeMoE constructs GateLinear with quant_config=None).
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    for module in model.modules():
        if isinstance(module, GateLinear) and not hasattr(module, "_ozaki_gate_w0"):
            w = module.weight.data
            if w.dim() == 2:
                w_nk = (
                    w.transpose(0, 1).contiguous()
                    if getattr(module, WEIGHT_FLIPPED_ATTR, False)
                    else w.contiguous()
                )
                mx = ozaki_row_amax_ftz(w_nk)
                to_sync.extend(preslice_weight_kn(module, w_nk, mx, is_gate=True))

    # Pre-slice lm_head (including tied embed_tokens) into separate [K, N_pad] buffers.
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, (ParallelLMHead, VocabParallelEmbedding)):
        w_nk = lm_head.weight.data.contiguous()
        mx = ozaki_row_amax_ftz(w_nk)
        to_sync.extend(
            preslice_weight_kn(lm_head, w_nk, mx, is_lm_head=True)
        )

    if to_sync and device.type == "tpu":
        synchronize_tensors(to_sync)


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
    topk: int, renormalize: bool, scoring_func: str
) -> Any:
    key = ("moe_router", int(topk), bool(renormalize), str(scoring_func))
    if key in _ops:
        return _ops[key]

    def _route(router_logits: jax.Array) -> tuple[jax.Array, jax.Array]:
        return PM.ozaki_bitkey_router_topk_jax(
            router_logits,
            topk=int(topk),
            renormalize=bool(renormalize),
            scoring_func=str(scoring_func),
        )

    tag = f"k{topk}_r{int(renormalize)}_{scoring_func}"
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


def _ensure_moe_tp1_op(
    lin_cfg: tuple[int, int, int],
    down_cfg: tuple[int, int, int],
    use_pallas: bool,
) -> Any:
    key = ("moe_tp1", lin_cfg, down_cfg, use_pallas)
    if key in _ops:
        return _ops[key]

    sw_lin = lin_cfg[1]
    sw_dn = down_cfg[1]
    tag = (
        f"l{lin_cfg[0]}x{sw_lin}m{lin_cfg[2]}_"
        f"d{down_cfg[0]}x{sw_dn}m{down_cfg[2]}_"
        f"{'pal' if use_pallas else 'xla'}"
    )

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
    lin_cfg: tuple[int, int, int], use_pallas: bool
) -> Any:
    key = ("moe_w13_act_tp", lin_cfg, use_pallas)
    if key in _ops:
        return _ops[key]

    sw_lin = lin_cfg[1]
    tag = f"l{lin_cfg[0]}x{sw_lin}m{lin_cfg[2]}_{'pal' if use_pallas else 'xla'}"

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
        )

    op = pallas.jax_op(f"pallas::ozaki_moe_w13_act_tp_{tag}", _fn)
    op.register_fake(
        lambda x, topi, w13_sl, w13_pew: (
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
    )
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


def _ensure_moe_epi_combine_tp_op() -> Any:
    key = "moe_epi_combine_tp"
    if key not in _ops:
        op = pallas.jax_op(
            "pallas::ozaki_moe_epi_combine_tp", PM.ozaki_moe_epilogue_combine_tp
        )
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
) -> Any:
    key = ("moe_ep_local", lin_cfg, down_cfg, use_pallas)
    if key in _ops:
        return _ops[key]

    sw_lin = lin_cfg[1]
    sw_dn = down_cfg[1]
    tag = (
        f"l{lin_cfg[0]}x{sw_lin}m{lin_cfg[2]}_"
        f"d{down_cfg[0]}x{sw_dn}m{down_cfg[2]}_"
        f"{'pal' if use_pallas else 'xla'}"
    )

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


def prebuild_zero_tim_moe_ops(
    *, topk: int, renormalize: bool, scoring_func: str
) -> None:
    """Prebuild all MoE Zero-TIM custom ops outside torch.compile tracing."""
    spec = _active_spec()
    prebuild_zero_tim_ops()
    _ensure_moe_w2_amax_op()
    _ensure_slice_moe_w_op(spec.lin_sw)
    _ensure_slice_moe_w_op(spec.down_sw)
    _ensure_moe_router_op(topk, renormalize, scoring_func)
    _ensure_moe_tp1_op(spec.lin_cfg, spec.effective_down_cfg, spec.use_pallas)
    _ensure_moe_w13_act_tp_op(spec.lin_cfg, spec.use_pallas)
    _ensure_moe_w2_raw_tp_op(spec.effective_down_cfg, spec.use_pallas)
    _ensure_moe_epi_combine_tp_op()
    _ensure_moe_ep_local_op(
        spec.lin_cfg, spec.effective_down_cfg, spec.use_pallas
    )
    _ensure_moe_ep_combine_op()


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
        layer.register_buffer(f"{prefix}sl", w_sl, persistent=False)
        layer.register_buffer(f"{prefix}pew", pew, persistent=False)
        bufs.extend([w_sl, pew])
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
) -> tuple[torch.Tensor, torch.Tensor]:
    op = _ensure_moe_router_op(topk, renormalize, scoring_func)
    return op(router_logits)


def ozaki_moe_forward_tp1(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    layer: torch.nn.Module,
) -> torch.Tensor:
    spec = _active_spec()
    op = _ensure_moe_tp1_op(
        spec.lin_cfg, spec.effective_down_cfg, spec.use_pallas
    )
    return op(
        x,
        topk_weights,
        topk_ids,
        getattr(layer, "_ozaki_w13_sl"),
        getattr(layer, "_ozaki_w13_pew"),
        getattr(layer, "_ozaki_w2_sl"),
        getattr(layer, "_ozaki_w2_pew"),
    )


def ozaki_moe_w13_act_tp(
    x: torch.Tensor, topk_ids: torch.Tensor, layer: torch.nn.Module
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    spec = _active_spec()
    op = _ensure_moe_w13_act_tp_op(spec.lin_cfg, spec.use_pallas)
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
    op = _ensure_moe_epi_combine_tp_op()
    return op(g_cat_global, eh_dn, w2_pew, sorted_e, order, topk_weights)


def ozaki_moe_forward_ep_local(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor,
    layer: torch.nn.Module,
) -> torch.Tensor:
    spec = _active_spec()
    op = _ensure_moe_ep_local_op(
        spec.lin_cfg, spec.effective_down_cfg, spec.use_pallas
    )
    return op(
        x,
        topk_ids,
        experts_start,
        getattr(layer, "_ozaki_w13_sl"),
        getattr(layer, "_ozaki_w13_pew"),
        getattr(layer, "_ozaki_w2_sl"),
        getattr(layer, "_ozaki_w2_pew"),
    )


def ozaki_moe_ep_combine(
    ye_slots_i32: torch.Tensor, topk_weights: torch.Tensor
) -> torch.Tensor:
    op = _ensure_moe_ep_combine_op()
    return op(ye_slots_i32, topk_weights)

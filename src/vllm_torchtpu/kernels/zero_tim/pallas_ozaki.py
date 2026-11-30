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
"""Fused Mosaic Pallas Zero-TIM Ozaki kernels (pure-JAX leaf, 0 vLLM/torch_tpu deps).

Implements:
1. Fused Mosaic Pallas slice GEMMs (`pallas_oz_gemm`, `pallas_oz_row_raw`) supporting
   both lossless D3x2t (sa=3, sw=3, mo=2) and W8-Oz2 (sa=2, sw=1, mo=1) with
   Ironwood v7x K<=1024 MRB chunking and zero M-padding on decode buckets.
2. Fused Mosaic Pallas 5D-packed ragged paged attention (`pallas_ozaki_rpa_5d`)
   with async DMA page loading, decode bq=1 (no 128-token padding waste),
   stale-KV-tail masking, and both [A23] block-level and P7 per-token open-page V.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.zero_tim import ozaki_ops as OZ

VMEM_LIMIT_BYTES = 56 * 1024 * 1024
IRONWOOD_MAX_INT8_K = 1024

# Exact IEEE-754 float32 constants (imported from ozaki_ops SSOT)
_LN2_HI = OZ.LN2_HI
_LN2_LO = OZ.LN2_LO
_LOG2E = OZ.LOG2E
_EXP_P = OZ.EXP_P
INV_127_F32 = np.float32(1.0 / 127.0)


# ==================== Mosaic-Safe Scalar / VPU Primitives ====================


def _mosaic_ftz_f32(xf: jax.Array) -> jax.Array:
    """Flush float32 subnormals (and bf16 subnormals widened to f32) to +0.0."""
    bits = lax.bitcast_convert_type(xf, jnp.int32)
    return jnp.where(
        jnp.bitwise_and(jnp.right_shift(bits, jnp.int32(23)), jnp.int32(0xFF))
        == jnp.int32(0),
        jnp.float32(0.0),
        xf,
    )


def _mosaic_pow2_f32(n: jax.Array) -> jax.Array:
    biased = jnp.minimum(
        jnp.maximum(n.astype(jnp.int32) + jnp.int32(127), jnp.int32(0)),
        jnp.int32(255),
    )
    return lax.bitcast_convert_type(
        jnp.left_shift(biased, jnp.int32(23)),
        jnp.float32,
    )


def _mosaic_oz_scale_7_minus_e(xf: jax.Array, e: jax.Array) -> jax.Array:
    """Mosaic-safe exact xf * 2^(7 - e) without overflow for e in [-126, -121]."""
    tiny = e < jnp.int32(-120)
    k1 = jnp.where(tiny, -e, jnp.int32(7) - e)
    s2 = jnp.where(tiny, jnp.float32(128.0), jnp.float32(1.0))
    return (xf * _mosaic_pow2_f32(k1)) * s2


def _mosaic_sw_exp(x: jax.Array, *, neginf_to_zero: bool = False) -> jax.Array:
    """Canonical IEEE-754 float32 exp inside Mosaic Pallas.

    With ``neginf_to_zero=True`` matches ``OZ.sw_exp`` bit-for-bit on every input
    including ``-inf`` (``-> +0.0`` instead of ``NaN``); the default keeps the
    original graph unchanged for existing kernels.
    """
    if neginf_to_zero:
        is_neginf = x == jnp.float32(-np.inf)
        xc = jnp.where(
            x > jnp.float32(87.0), jnp.float32(87.0) + x * jnp.float32(0.0), x
        )
        xc = jnp.where(
            xc < jnp.float32(-87.0),
            jnp.where(
                is_neginf,
                jnp.float32(-87.0),
                jnp.float32(-87.0) + x * jnp.float32(0.0),
            ),
            xc,
        )
    else:
        xc = jnp.where(
            x > jnp.float32(87.0), jnp.float32(87.0) + x * jnp.float32(0.0), x
        )
        xc = jnp.where(
            xc < jnp.float32(-87.0), jnp.float32(-87.0) + x * jnp.float32(0.0), xc
        )
    n = jnp.rint(xc * jnp.float32(_LOG2E))
    r = (xc - (n * jnp.float32(_LN2_HI))) - (n * jnp.float32(_LN2_LO))
    p = jnp.float32(_EXP_P[-1])
    for cf in reversed(_EXP_P[:-1]):
        p = (p * r) + jnp.float32(cf)
    y = p * _mosaic_pow2_f32(n.astype(jnp.int32))
    if neginf_to_zero:
        return jnp.where(
            x < jnp.float32(-87.0),
            jnp.where(is_neginf, jnp.float32(0.0), x * jnp.float32(0.0)),
            y,
        )
    return jnp.where(x < jnp.float32(-87.0), x * jnp.float32(0.0), y)


def _mosaic_sw_recip(b: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 reciprocal (magic + 4 Newton steps)."""
    y = lax.bitcast_convert_type(
        jnp.int32(0x7EF311C3) - lax.bitcast_convert_type(b, jnp.int32),
        jnp.float32,
    )
    for _ in range(4):
        t = b * y
        t = jnp.float32(2.0) - t
        y = y * t
    return y


def _mosaic_ftz_bf16_from_f32(xf: jax.Array) -> jax.Array:
    """Cast float32 -> bfloat16 with FTZ inside Mosaic Pallas."""
    return _mosaic_ftz_f32(_mosaic_ftz_f32(xf).astype(jnp.bfloat16).astype(jnp.float32)).astype(
        jnp.bfloat16
    )


def _mosaic_sw_rsqrt(x: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 rsqrt (magic + 4 Newton steps) inside Mosaic."""
    y = lax.bitcast_convert_type(
        jnp.int32(0x5F3759DF)
        - jnp.right_shift(lax.bitcast_convert_type(x, jnp.int32), jnp.int32(1)),
        jnp.float32,
    )
    for _ in range(4):
        t = x * y
        t = t * y
        t = jnp.float32(1.5) - (jnp.float32(0.5) * t)
        y = y * t
    return y


def _mosaic_sw_log(x: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 natural log inside Mosaic Pallas."""
    bits = lax.bitcast_convert_type(x, jnp.int32)
    e = (
        jnp.bitwise_and(jnp.right_shift(bits, jnp.int32(23)), jnp.int32(0xFF))
        - jnp.int32(126)
    )
    m = lax.bitcast_convert_type(
        jnp.bitwise_or(
            jnp.bitwise_and(bits, jnp.int32(0x007FFFFF)),
            jnp.int32(126 << 23),
        ),
        jnp.float32,
    )
    small = m < jnp.float32(OZ.SQRT_HALF)
    m = jnp.where(small, m * jnp.float32(2.0), m)
    ef = e.astype(jnp.float32) - jnp.where(
        small, jnp.float32(1.0), jnp.float32(0.0)
    )
    f = m - jnp.float32(1.0)
    s = f * _mosaic_sw_recip(f + jnp.float32(2.0))
    z = s * s
    p = jnp.float32(2.0 / 11.0)
    for cf in (2.0 / 9.0, 2.0 / 7.0, 2.0 / 5.0, 2.0 / 3.0, 2.0):
        p = (p * z) + jnp.float32(cf)
    return (ef * jnp.float32(_LN2_HI)) + ((s * p) + (ef * jnp.float32(_LN2_LO)))


def _mosaic_sw_sigmoid(x: jax.Array, *, neginf_to_zero: bool = False) -> jax.Array:
    """Sign-stable canonical sigmoid inside Mosaic Pallas."""
    ax = jnp.abs(x)
    e = _mosaic_sw_exp(-ax, neginf_to_zero=neginf_to_zero)
    inv = _mosaic_sw_recip(jnp.float32(1.0) + e)
    return jnp.where(x >= jnp.float32(0.0), inv, e * inv)


def _mosaic_sw_softplus(u: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 softplus inside Mosaic Pallas."""
    pos = jnp.where(u > jnp.float32(0.0), u, jnp.zeros_like(u))
    return _mosaic_ftz_f32(
        pos + _mosaic_sw_log(jnp.float32(1.0) + _mosaic_sw_exp(-jnp.abs(u)))
    )


def _mosaic_tree_sum_128_lanes(x: jax.Array) -> jax.Array:
    """Exact 7-level pairwise tree sum over last axis of size 128, broadcast.

    Because FP32 addition is commutative, after all 7 cyclic-shift butterfly
    stages every lane 0..127 holds the bit-identical outer-halves-first binary
    tree sum, avoiding any sub-128 lane slicing inside Mosaic.
    """
    ax = x.ndim - 1
    for half in (64, 32, 16, 8, 4, 2, 1):
        x = x + pltpu.roll(x, 128 - half, ax)
    return x


def _mosaic_tree_sum_128_rows(x: jax.Array) -> jax.Array:
    """Exact 7-level pairwise tree sum over axis -2 of size 128 -> [..., 1, N]."""
    for half in (64, 32, 16, 8):
        x = x[..., :half, :] + x[..., half:, :]
    ax = x.ndim - 2
    for k in (4, 6, 7):
        x = x + pltpu.roll(x, k, ax)
    return _mosaic_ftz_f32(x[..., 0:1, :])


def _mosaic_tree_sum_128_cols(x: jax.Array) -> jax.Array:
    """Exact 7-level pairwise binary tree sum over last axis of size 128 -> [M, 1]."""
    s = x[:, :64] + x[:, 64:]
    s = s[:, :32] + s[:, 32:]
    s = s[:, :16] + s[:, 16:]
    s = s[:, :8] + s[:, 8:]
    s = s[:, :4] + s[:, 4:]
    s = s[:, :2] + s[:, 2:]
    return s[:, 0:1] + s[:, 1:2]


def _mosaic_oz_slice_2d(
    xf: jax.Array, s: int
) -> tuple[tuple[jax.Array, ...], jax.Array, jax.Array]:
    """Slice float32 [bm, bk] in VMEM into s int8 slices + pea [bm, 1] + e [bm, 1]."""
    mx = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
    mx_s = jnp.where(mx > jnp.float32(0.0), mx, jnp.float32(1.0))
    e = (
        jnp.bitwise_and(
            jnp.right_shift(
                lax.bitcast_convert_type(mx_s, jnp.int32), jnp.int32(23)
            ),
            jnp.int32(0xFF),
        )
        - jnp.int32(126)
    )
    pea = _mosaic_pow2_f32(e - jnp.int32(7))
    y = _mosaic_oz_scale_7_minus_e(xf, e)
    sl = []
    for r in range(s):
        q = jnp.trunc(y)
        sl.append(q.astype(jnp.int8))
        if r + 1 < s:
            y = (y - q) * jnp.float32(128.0)
    return tuple(sl), pea, e


def _mosaic_oz_slice_with_mx(
    xf: jax.Array, mx_col: jax.Array, s: int
) -> tuple[tuple[jax.Array, ...], jax.Array, jax.Array]:
    """Slice float32 [bm, bk] using precomputed full-K per-row amax mx_col [bm, 1]."""
    mx_s = jnp.where(mx_col > jnp.float32(0.0), mx_col, jnp.float32(1.0))
    e = (
        jnp.bitwise_and(
            jnp.right_shift(
                lax.bitcast_convert_type(mx_s, jnp.int32), jnp.int32(23)
            ),
            jnp.int32(0xFF),
        )
        - jnp.int32(126)
    )
    pea = _mosaic_pow2_f32(e - jnp.int32(7))
    y = _mosaic_oz_scale_7_minus_e(xf, e)
    sl = []
    for r in range(s):
        q = jnp.trunc(y)
        sl.append(q.astype(jnp.int8))
        if r + 1 < s:
            y = (y - q) * jnp.float32(128.0)
    return tuple(sl), pea, e


def _dot_i8_k_checked(a: jax.Array, b: jax.Array) -> jax.Array:
    assert a.shape[1] <= IRONWOOD_MAX_INT8_K, (
        f"K={a.shape[1]} > {IRONWOOD_MAX_INT8_K} rounds on Ironwood FP32 MRB"
    )
    return jnp.dot(a, b, preferred_element_type=jnp.int32)


# ==================== Canonical Weight Quantization Helpers ====================


def quantize_w8_canonical_jax(
    w_nk: jax.Array, mx_global: jax.Array | None = None
) -> tuple[jax.Array, jax.Array]:
    """Canonical per-channel symmetric int8 quantization matching P29/P61 0-ULP.

    w_nk: [N, K] bf16/fp32
    mx_global: optional [N] fp32 global row amax (for RowParallel TP > 1).
    Returns: (w_q_kn [K, N] int8, s_w [N] fp32).
    """
    w = OZ.ftz_bf16(w_nk.astype(jnp.bfloat16)).astype(jnp.float32)
    mx = jnp.max(jnp.abs(w), axis=1) if mx_global is None else mx_global
    is_zero = mx == jnp.float32(0.0)
    mx_s = jnp.where(is_zero, jnp.float32(127.0), mx)
    s_w = mx_s * jnp.float32(INV_127_F32)
    inv_sw = OZ.sw_recip(s_w)
    q_i = jnp.clip(
        jnp.rint(w * inv_sw[:, None]), jnp.float32(-127.0), jnp.float32(127.0)
    ).astype(jnp.int8)
    s_w = jnp.where(is_zero, jnp.float32(1.0), s_w)
    return jnp.transpose(q_i, (1, 0)), s_w


def slice_w_oz_kn_jax(
    w_nk: jax.Array,
    sw: int,
    mx_global: jax.Array | None = None,
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """Pre-slice [N, K] weight into sw [K, N] int8 slices + pew [N] fp32."""
    if sw == 1:
        wq_kn, s_w = quantize_w8_canonical_jax(w_nk, mx_global=mx_global)
        return (wq_kn,), s_w
    wf = OZ.ftz_bf16(w_nk.astype(jnp.bfloat16)).astype(jnp.float32)
    mx = jnp.max(jnp.abs(wf), axis=1) if mx_global is None else mx_global
    mx_s = jnp.where(mx > jnp.float32(0.0), mx, jnp.float32(1.0))
    ew = (
        jnp.bitwise_and(
            jnp.right_shift(
                lax.bitcast_convert_type(mx_s, jnp.int32), jnp.int32(23)
            ),
            jnp.int32(0xFF),
        )
        - jnp.int32(126)
    )
    y = OZ.oz_scale_pow2_7_minus_e(wf, ew[:, None])
    sl = []
    for r in range(sw):
        q = jnp.trunc(y)
        sl.append(jnp.transpose(q.astype(jnp.int8), (1, 0)))
        if r + 1 < sw:
            y = (y - q) * jnp.float32(128.0)
    pew = OZ.pow2_f32(ew - jnp.int32(7))
    return tuple(sl), pew


# ==================== 1. Fused Mosaic Pallas Slice GEMM ====================


def _pick_bk(k: int) -> int:
    """Pick largest bk <= 1024 dividing k (multiple of 128)."""
    for cand in (1024, 512, 256, 128):
        if k % cand == 0:
            return cand
    raise ValueError(f"K={k} must be a multiple of 128 for Mosaic Pallas GEMM")


def _pick_bn(n: int) -> int:
    """Pick largest bn <= 1024 dividing n (multiple of 128)."""
    for cand in (1024, 512, 256, 128):
        if n % cand == 0:
            return cand
    raise ValueError(f"N={n} must be a multiple of 128 for Mosaic Pallas GEMM")


def _pick_bm(m: int) -> int:
    """Pick Mosaic-safe bm dividing m (avoids bm=64 KI-21(b) aliasing if m>=128)."""
    for cand in (256, 128, 64, 32, 16, 8):
        if m % cand == 0:
            return cand
    return 8


def pallas_oz_gemm(
    x_bf16: jax.Array,
    w_sl_kn: tuple[jax.Array, ...],
    pew_n: jax.Array,
    *,
    sa: int,
    sw: int,
    mo: int,
    out_bf16: bool = True,
    bm_override: int | None = None,
) -> jax.Array:
    """Fused Mosaic Pallas Ozaki slice GEMM: [M, K] bf16 @ sw*[K, N] int8 -> [M, N].

    Supports arbitrary K (multiple of 128, including 768, 1536, 2048, 3072) by
    precomputing full-K per-row amax outside when n_k > 1 (or in-kernel when n_k == 1)
    and chunking K in tiles of bk <= 1024 (Ironwood FP32 MRB guard).
    Supports non-128-multiple N (e.g. lm_head at TP=2/4) via caller N-padding or
    auto-padding.
    """
    m_orig, k_orig = x_bf16.shape
    _, n_orig = w_sl_kn[0].shape
    assert len(w_sl_kn) >= sw
    k_pad = ((k_orig + 127) // 128) * 128
    bk = _pick_bk(k_pad)
    n_k = k_pad // bk

    # Pad M to multiple of 8 (or bm_override) and K to multiple of 128 (e.g. TP=8 K=64).
    bm = bm_override if bm_override is not None else _pick_bm(max(8, ((m_orig + 7) // 8) * 8))
    m_pad = ((m_orig + bm - 1) // bm) * bm
    if m_pad != m_orig or k_pad != k_orig:
        x_in = jnp.pad(x_bf16, ((0, m_pad - m_orig), (0, k_pad - k_orig)))
    else:
        x_in = x_bf16

    # Pad N to multiple of 1024 for large vocab/projections (e.g. lm_head) so
    # bn=1024 instead of bn=128 (8x fewer grid iterations); otherwise 128.
    n_align = 1024 if n_orig > 4096 else 128
    n_pad = ((n_orig + n_align - 1) // n_align) * n_align
    if n_pad != n_orig or k_pad != k_orig:
        w_in = tuple(
            jnp.pad(w, ((0, k_pad - k_orig), (0, n_pad - n_orig)))
            for w in w_sl_kn[:sw]
        )
        pew_in = (
            jnp.pad(pew_n, (0, n_pad - n_orig)) if n_pad != n_orig else pew_n
        )
    else:
        w_in = w_sl_kn[:sw]
        pew_in = pew_n

    bn = _pick_bn(n_pad)
    pew_8n = jnp.broadcast_to(pew_in[None, :], (8, n_pad))
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    if n_k == 1:
        def kernel_1k(x_ref, *rest):
            w_refs = rest[:sw]
            pew_ref = rest[sw]
            o_ref = rest[sw + 1]
            a_scs = rest[sw + 2 : sw + 2 + sa]
            pea_sc = rest[sw + 2 + sa]
            gt_sc = rest[sw + 3 + sa]

            @pl.when(pl.program_id(1) == 0)
            def _slice_a():
                xf = _mosaic_ftz_f32(x_ref[...].astype(jnp.float32))
                asl, pea, _ = _mosaic_oz_slice_2d(xf, sa)
                for idx in range(sa):
                    a_scs[idx][...] = asl[idx]
                pea_sc[...] = jnp.broadcast_to(pea, (bm, 128))

            asl = tuple(sc[...] for sc in a_scs)
            wsl = tuple(wr[...] for wr in w_refs)
            acc = None
            for t in range(mo + 1):
                has_pair = False
                for i in range(sa):
                    j = t - i
                    if 0 <= j < sw:
                        d = _dot_i8_k_checked(asl[i], wsl[j])
                        gt_sc[...] = d if not has_pair else (gt_sc[...] + d)
                        has_pair = True
                if has_pair:
                    gt_f = gt_sc[...].astype(jnp.float32)
                    term = (
                        gt_f * jnp.float32(2.0 ** (-7 * t)) if t > 0 else gt_f
                    )
                    acc = term if acc is None else (acc + term)
            o_ref[...] = ((acc * pea_sc[:, 0:1]) * pew_ref[0:1, :]).astype(
                out_dt
            )

        in_specs = [
            pl.BlockSpec((bm, k_pad), lambda i, j: (i, 0)),
            *[pl.BlockSpec((k_pad, bn), lambda i, j: (0, j)) for _ in range(sw)],
            pl.BlockSpec((8, bn), lambda i, j: (0, j)),
        ]
        scratch_shapes = [
            *[pltpu.VMEM((bm, k_pad), jnp.int8) for _ in range(sa)],
            pltpu.VMEM((bm, 128), jnp.float32),
            pltpu.VMEM((bm, bn), jnp.int32),
        ]
        out = pl.pallas_call(
            kernel_1k,
            out_shape=jax.ShapeDtypeStruct((m_pad, n_pad), out_dt),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=in_specs,
                out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
                grid=(m_pad // bm, n_pad // bn),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary"),
                vmem_limit_bytes=VMEM_LIMIT_BYTES,
            ),
        )(x_in, *w_in, pew_8n)
    else:
        # External full-K amax (handles any K=768, 1536, 2048, 3072, 12288 without
        # holding full [bm, K] in VMEM at once).
        xf_full = OZ.ftz_bf16(x_in).astype(jnp.float32)
        mx_m = jnp.max(jnp.abs(xf_full), axis=1, keepdims=True)
        mx_m128 = jnp.broadcast_to(mx_m, (m_pad, 128))

        def kernel_mk(x_ref, mx_ref, *rest):
            idx = 0
            w_refs = rest[idx : idx + sw]
            idx += sw
            pew_ref = rest[idx]
            idx += 1
            o_ref = rest[idx]
            idx += 1
            gt_scs = rest[idx : idx + mo + 1]

            ki = pl.program_id(2)

            @pl.when(ki == 0)
            def _zero_gt():
                for t in range(mo + 1):
                    gt_scs[t][...] = jnp.zeros((bm, bn), jnp.int32)

            xf_k = _mosaic_ftz_f32(x_ref[...].astype(jnp.float32))
            asl_k, pea_k, _ = _mosaic_oz_slice_with_mx(
                xf_k, mx_ref[:, 0:1], sa
            )
            wsl_k = tuple(wr[...] for wr in w_refs)
            for t in range(mo + 1):
                for i in range(sa):
                    j = t - i
                    if 0 <= j < sw:
                        gt_scs[t][...] = gt_scs[t][...] + _dot_i8_k_checked(
                            asl_k[i], wsl_k[j]
                        )

            @pl.when(ki == n_k - 1)
            def _epilogue():
                acc = None
                for t in range(mo + 1):
                    if any(0 <= (t - i) < sw for i in range(sa)):
                        gt_f = gt_scs[t][...].astype(jnp.float32)
                        term = (
                            gt_f * jnp.float32(2.0 ** (-7 * t))
                            if t > 0
                            else gt_f
                        )
                        acc = term if acc is None else (acc + term)
                o_ref[...] = ((acc * pea_k) * pew_ref[0:1, :]).astype(out_dt)

        in_specs = [
            pl.BlockSpec((bm, bk), lambda i, j, ki: (i, ki)),
            pl.BlockSpec((bm, 128), lambda i, j, ki: (i, 0)),
            *[pl.BlockSpec((bk, bn), lambda i, j, ki: (ki, j)) for _ in range(sw)],
            pl.BlockSpec((8, bn), lambda i, j, ki: (0, j)),
        ]
        scratch_shapes = [pltpu.VMEM((bm, bn), jnp.int32) for _ in range(mo + 1)]
        out = pl.pallas_call(
            kernel_mk,
            out_shape=jax.ShapeDtypeStruct((m_pad, n_pad), out_dt),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=in_specs,
                out_specs=pl.BlockSpec((bm, bn), lambda i, j, ki: (i, j)),
                grid=(m_pad // bm, n_pad // bn, n_k),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary"),
                vmem_limit_bytes=VMEM_LIMIT_BYTES,
            ),
        )(x_in, mx_m128, *w_in, pew_8n)

    if m_pad != m_orig or n_pad != n_orig:
        return out[:m_orig, :n_orig]
    return out


def pallas_oz_row_raw(
    x_loc: jax.Array,
    mx_global: jax.Array,
    w_sl_kn: tuple[jax.Array, ...],
    *,
    sa: int,
    sw: int,
    mo: int,
    bm_override: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Fused Mosaic Pallas RowParallel local GEMM -> (g_cat [mo+1, M, N] i32, eh [M] i32).

    Caller AllReduces mx_global (MAX) before this op, and AllReduces g_cat (SUM, int32)
    after this op before calling oz_epilogue_bf16.
    """
    m_orig, k_orig = x_loc.shape
    _, n_orig = w_sl_kn[0].shape
    k_pad = ((k_orig + 127) // 128) * 128
    bk = _pick_bk(k_pad)
    n_k = k_pad // bk
    bm = bm_override if bm_override is not None else _pick_bm(max(8, ((m_orig + 7) // 8) * 8))
    m_pad = ((m_orig + bm - 1) // bm) * bm
    n_pad = ((n_orig + 127) // 128) * 128
    bn = _pick_bn(n_pad)

    x_in = (
        jnp.pad(x_loc, ((0, m_pad - m_orig), (0, k_pad - k_orig)))
        if (m_pad != m_orig or k_pad != k_orig)
        else x_loc
    )
    mx_in = (
        jnp.pad(mx_global, (0, m_pad - m_orig))
        if m_pad != m_orig
        else mx_global
    )
    mx_m128 = jnp.broadcast_to(mx_in[:, None], (m_pad, 128))
    w_in = (
        tuple(
            jnp.pad(w, ((0, k_pad - k_orig), (0, n_pad - n_orig)))
            for w in w_sl_kn[:sw]
        )
        if (n_pad != n_orig or k_pad != k_orig)
        else w_sl_kn[:sw]
    )

    # Compute global eh [m_orig] int32 directly from mx_global
    mx_s = jnp.where(mx_global > jnp.float32(0.0), mx_global, jnp.float32(1.0))
    eh = (
        jnp.bitwise_and(
            jnp.right_shift(
                lax.bitcast_convert_type(mx_s, jnp.int32), jnp.int32(23)
            ),
            jnp.int32(0xFF),
        )
        - jnp.int32(126)
    )

    n_terms = mo + 1

    def kernel_row(x_ref, mx_ref, *rest):
        idx = 0
        w_refs = rest[idx : idx + sw]
        idx += sw
        o_refs = rest[idx : idx + n_terms]
        idx += n_terms
        gt_scs = rest[idx : idx + n_terms]

        ki = pl.program_id(2)

        @pl.when(ki == 0)
        def _zero_gt():
            for t in range(n_terms):
                gt_scs[t][...] = jnp.zeros((bm, bn), jnp.int32)

        xf_k = _mosaic_ftz_f32(x_ref[...].astype(jnp.float32))
        asl_k, _, _ = _mosaic_oz_slice_with_mx(xf_k, mx_ref[:, 0:1], sa)
        wsl_k = tuple(wr[...] for wr in w_refs)
        for t in range(n_terms):
            for i in range(sa):
                j = t - i
                if 0 <= j < sw:
                    gt_scs[t][...] = gt_scs[t][...] + _dot_i8_k_checked(
                        asl_k[i], wsl_k[j]
                    )

        @pl.when(ki == n_k - 1)
        def _store():
            for t in range(n_terms):
                o_refs[t][...] = gt_scs[t][...]

    in_specs = [
        pl.BlockSpec((bm, bk), lambda i, j, ki: (i, ki)),
        pl.BlockSpec((bm, 128), lambda i, j, ki: (i, 0)),
        *[pl.BlockSpec((bk, bn), lambda i, j, ki: (ki, j)) for _ in range(sw)],
    ]
    out_shapes = [
        jax.ShapeDtypeStruct((m_pad, n_pad), jnp.int32) for _ in range(n_terms)
    ]
    out_specs = [
        pl.BlockSpec((bm, bn), lambda i, j, ki: (i, j)) for _ in range(n_terms)
    ]
    scratch_shapes = [pltpu.VMEM((bm, bn), jnp.int32) for _ in range(n_terms)]

    g_list = pl.pallas_call(
        kernel_row,
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=(m_pad // bm, n_pad // bn, n_k),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=VMEM_LIMIT_BYTES,
        ),
    )(x_in, mx_m128, *w_in)

    g_cat = jnp.stack([g[:m_orig, :n_orig] for g in g_list], axis=0)
    return g_cat, eh


def oz_epilogue_f32(
    g_cat: jax.Array, eh: jax.Array, pew_n: jax.Array
) -> jax.Array:
    """Reconstruct exact fp32 from int32 [n_terms, M, N] partials (FTZ fp32)."""
    n_terms = g_cat.shape[0]
    acc = g_cat[0].astype(jnp.float32)
    for t in range(1, n_terms):
        acc = acc + lax.optimization_barrier(
            g_cat[t].astype(jnp.float32) * jnp.float32(2.0 ** (-7 * t))
        )
    acc = OZ.ftz_f32(acc * OZ.pow2_f32(eh - jnp.int32(7))[:, None])
    return OZ.ftz_f32(acc * pew_n[None, :])


def oz_epilogue_bf16(
    g_cat: jax.Array, eh: jax.Array, pew_n: jax.Array
) -> jax.Array:
    """Reconstruct exact fp32 from int32 [n_terms, M, N] partials and cast to bf16."""
    n_terms = g_cat.shape[0]
    acc = g_cat[0].astype(jnp.float32)
    for t in range(1, n_terms):
        acc = acc + lax.optimization_barrier(
            g_cat[t].astype(jnp.float32) * jnp.float32(2.0 ** (-7 * t))
        )
    acc = acc * OZ.pow2_f32(eh - jnp.int32(7))[:, None]
    acc = acc * pew_n[None, :]
    return acc.astype(jnp.bfloat16)


# ==================== 1b. Fused Mosaic Pallas SwiGLU ====================

_SILU_BM_CANDS = (256, 128, 64, 32, 16)
_SILU_BI_CANDS = (512, 384, 256, 128)


def _mosaic_silu_mul_block(g_bf16: jax.Array, u_bf16: jax.Array) -> jax.Array:
    """Canonical SwiGLU on one VMEM tile; bit-identical to ``OZ.silu_mul_sw``.

    ``OZ.ftz_bf16`` maps every bf16 with a zero exponent field (subnormals and
    ``-0.0``) to ``+0.0``; widening to f32 keeps the exponent field zero, so
    ``_mosaic_ftz_f32`` after the widen is the same flush. ``g * sigmoid(g)`` is
    rounded to bf16 (no FTZ, like the reference) before the ``* u`` multiply.
    """
    g = _mosaic_ftz_f32(g_bf16.astype(jnp.float32))
    u = _mosaic_ftz_f32(u_bf16.astype(jnp.float32))
    sig = _mosaic_sw_sigmoid(g, neginf_to_zero=True)
    s = (g * sig).astype(jnp.bfloat16).astype(jnp.float32)
    return (s * u).astype(jnp.bfloat16)


def _pick_silu_bm(r: int, cap: int) -> int | None:
    if r <= cap:
        return r  # full-dim block: no (16, 128) alignment requirement
    for cand in _SILU_BM_CANDS:
        if cand <= cap and r % cand == 0:
            return cand
    return None


def _pick_silu_bi(i_pad: int, cap: int) -> int:
    for cand in _SILU_BI_CANDS:
        if cand <= cap and i_pad % cand == 0:
            return cand
    return 128


def pallas_silu_mul_sw(
    gate_up: jax.Array,
    *,
    interpret: bool | None = None,
    block_rows: int = 256,
    block_cols: int = 512,
) -> jax.Array:
    """Fused Mosaic Pallas SwiGLU on ``[..., 2*I]`` bf16 -> ``[..., I]`` bf16.

    Bit-identical (0-ULP) drop-in for ``OZ.silu_mul_sw`` (including bf16 FTZ of
    both halves, ``-inf``/``NaN``/``+-87`` clamps of ``sw_exp``) without the XLA
    ``optimization_barrier`` chain that serializes the reference on TPU.
    Arbitrary row counts are handled with full-dim or divisor row blocks (rows
    padded to a multiple of 16 only when neither exists); ``I`` that is not a
    multiple of 128 is lane-padded with zeros and sliced off.
    Non-bf16 inputs fall back to ``OZ.silu_mul_sw``.
    """
    if gate_up.dtype != jnp.bfloat16:
        return OZ.silu_mul_sw(gate_up)
    if interpret is None:
        interpret = jax.default_backend() != "tpu"
    lead = gate_up.shape[:-1]
    two_i = gate_up.shape[-1]
    assert two_i % 2 == 0, f"SwiGLU needs an even last dim, got {two_i}"
    i_dim = two_i // 2
    r = math.prod(lead) if lead else 1
    if r == 0 or i_dim == 0:
        return jnp.zeros((*lead, i_dim), dtype=jnp.bfloat16)
    x2 = gate_up.reshape(r, two_i)

    bm = _pick_silu_bm(r, block_rows)
    r_pad = r
    if bm is None:
        r_pad = ((r + 15) // 16) * 16
        bm = _pick_silu_bm(r_pad, block_rows) or 16

    if i_dim % 128 == 0:
        i_pad = i_dim
        bi = _pick_silu_bi(i_pad, block_cols)
        n_i = i_pad // bi
        x_in = jnp.pad(x2, ((0, r_pad - r), (0, 0))) if r_pad != r else x2
        operands = (x_in, x_in)
        in_specs = [
            pl.BlockSpec((bm, bi), lambda i, j: (i, j)),
            pl.BlockSpec((bm, bi), lambda i, j, n_i=n_i: (i, j + n_i)),
        ]
    else:
        i_pad = ((i_dim + 127) // 128) * 128
        bi = _pick_silu_bi(i_pad, block_cols)
        n_i = i_pad // bi
        pad_cfg = ((0, r_pad - r), (0, i_pad - i_dim))
        g_in = jnp.pad(x2[:, :i_dim], pad_cfg)
        u_in = jnp.pad(x2[:, i_dim:], pad_cfg)
        operands = (g_in, u_in)
        in_specs = [
            pl.BlockSpec((bm, bi), lambda i, j: (i, j)),
            pl.BlockSpec((bm, bi), lambda i, j: (i, j)),
        ]

    def kernel(g_ref, u_ref, o_ref):
        o_ref[...] = _mosaic_silu_mul_block(g_ref[...], u_ref[...])

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((r_pad, i_pad), jnp.bfloat16),
        grid=(r_pad // bm, n_i),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bm, bi), lambda i, j: (i, j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
    )(*operands)
    if r_pad != r or i_pad != i_dim:
        out = out[:r, :i_dim]
    return out.reshape(*lead, i_dim)


def silu_mul_sw_dispatch(gate_up: jax.Array, *, use_pallas: bool) -> jax.Array:
    """Canonical SwiGLU: fused Mosaic kernel when ``use_pallas``, else ``OZ``."""
    if use_pallas:
        return pallas_silu_mul_sw(gate_up)
    return OZ.silu_mul_sw(gate_up)


# ==================== 2. Fused Mosaic Pallas Paged Attention ====================


def _scatter_kv_vectorized(
    kv_flat: jax.Array,
    k_clean: jax.Array,
    v_clean: jax.Array,
    seq_lens: jax.Array,
    bt_2d: jax.Array,
    query_start_loc: jax.Array,
    num_reqs: jax.Array,
) -> jax.Array:
    """Vectorized scatter of new K/V tokens into 5D-flattened KV cache.

    Eliminates the nested O(num_reqs * q_len) lax.fori_loop from P62.
    kv_flat: [num_blocks, 128, kv_slots, D] bf16
    k_clean, v_clean: [T_pad, H_KV, D] bf16
    """
    t_pad, h_kv, d = k_clean.shape
    kv_slots = kv_flat.shape[2]
    max_num_seqs = seq_lens.shape[0]

    # Map each token index t in [0, T_pad) to its owning request r via searchsorted.
    # query_start_loc has shape [max_num_seqs + 1], non-decreasing.
    t_ar = jnp.arange(t_pad, dtype=jnp.int32)
    # Valid tokens have t < query_start_loc[num_reqs]
    total_valid_toks = query_start_loc[num_reqs]
    valid_tok = t_ar < total_valid_toks

    # vllm-torchtpu pads query_start_loc[num_reqs + 1:] with 0s, so replace
    # inactive tail entries with total_valid_toks to keep it monotonically sorted.
    r_ar = jnp.arange(max_num_seqs, dtype=jnp.int32)
    q_ends = jnp.where(r_ar < num_reqs, query_start_loc[1:], total_valid_toks)
    r_of_t = jnp.searchsorted(q_ends, t_ar, side="right").astype(jnp.int32)
    r_safe = jnp.clip(r_of_t, jnp.int32(0), jnp.int32(max_num_seqs - 1))

    q_s = query_start_loc[r_safe]
    q_e = query_start_loc[r_safe + 1]
    q_len = q_e - q_s
    kv_len = seq_lens[r_safe]
    pos = (kv_len - q_len) + (t_ar - q_s)
    p_idx = jnp.clip(pos // jnp.int32(128), jnp.int32(0), jnp.int32(bt_2d.shape[1] - 1))
    p_off = jnp.clip(pos % jnp.int32(128), jnp.int32(0), jnp.int32(127))
    blk_id = bt_2d[r_safe, p_idx]

    # Interleave K and V -> [T_pad, kv_slots, D]
    kv_tok = jnp.stack([k_clean, v_clean], axis=2).reshape(t_pad, 2 * h_kv, d)
    if kv_slots > 2 * h_kv:
        kv_tok = jnp.concatenate(
            [
                kv_tok,
                jnp.zeros((t_pad, kv_slots - 2 * h_kv, d), dtype=kv_tok.dtype),
            ],
            axis=1,
        )

    # For invalid/padded tokens, write back existing value at (blk_id=0, p_off=0)
    # or scatter with valid_tok mask: use mode='drop' by sending invalid tokens
    # to out-of-bounds index num_blocks!
    num_blocks = kv_flat.shape[0]
    blk_scatter = jnp.where(valid_tok, blk_id, jnp.int32(num_blocks))
    return kv_flat.at[blk_scatter, p_off].set(kv_tok, mode="drop")


def pallas_ozaki_rpa_5d(
    kv_cache: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sm_scale: float,
    *,
    qk_cfg: tuple[int, int, int] = (3, 3, 2),
    pv_cfg: tuple[int, int, int] = (3, 3, 2),
    open_page_mode: str = "a23_block",
) -> tuple[jax.Array, jax.Array]:
    """Fused Mosaic Pallas ragged paged Ozaki attention on 5D HEAD_ALONG_SUBLANE KV cache.

    Args:
      kv_cache: [num_blocks, 128, kv_groups, kv_pack, D] bf16
      query:    [T_pad, H_Q, D] bf16
      key:      [T_pad, H_KV, D] bf16
      value:    [T_pad, H_KV, D] bf16
      seq_lens: [max_num_seqs] int32
      block_tables: [max_num_seqs * pages_per_seq] int32
      query_start_loc: [max_num_seqs + 1] int32
      request_distribution: [3] int32 (decode_end, prefill_end, total_reqs)
      sm_scale: float
      qk_cfg: (sq, sk, mo_qk) e.g. (3, 3, 2) for D3x2t or (2, 2, 2) for W8-Oz2
      pv_cfg: (sp, sv, mo_pv) e.g. (3, 3, 2) for D3x2t or (3, 2, 2) for W8-Oz2
      open_page_mode: "a23_block" (matches [A23] sha1=a97deace3c98660a) or
                      "p7_per_token" (strict Prefill[t] == PagedDecode[t] on open page)
    """
    num_blocks, page_size, kv_groups, kv_pack, d = kv_cache.shape
    assert page_size == 128, f"Zero-TIM requires block_size=128, got {page_size}"
    assert d in (128, 256), f"Fused Mosaic RPA supports head_dim in (128, 256), got {d}"
    t_pad, h_q, d_q = query.shape
    h_kv = key.shape[1]
    assert d_q == d
    gqa = h_q // h_kv
    sq, sk, mo_qk = qk_cfg
    sp, sv, mo_pv = pv_cfg
    sc = float(np.float32(sm_scale))

    max_num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    bt_2d = block_tables.reshape(max_num_seqs, pages_per_seq)
    num_reqs = request_distribution[2]
    kv_slots = kv_groups * kv_pack

    q_clean = OZ.ftz_bf16(query)
    k_clean = OZ.ftz_bf16(key)
    v_clean = OZ.ftz_bf16(value)

    # Step 1: Vectorized KV scatter into donated 5D cache
    kv_flat = kv_cache.reshape(num_blocks, page_size, kv_slots, d)
    kv_flat = _scatter_kv_vectorized(
        kv_flat, k_clean, v_clean, seq_lens, bt_2d, query_start_loc, num_reqs
    )

    is_decode_bucket = t_pad <= 64
    bq_tok = 1 if is_decode_bucket else 16

    # Keep native 5D shape [num_blocks, 128, kv_groups, kv_pack, 128] so Mosaic
    # DMAs full pages directly into 5D VMEM and slices head h via VMEM ref
    # indexing (zero strided vector.extract_strided_slice). Add +1 stride pad on
    # power-of-2 kv_groups >= 4 to avoid VMEM bank conflicts (matches RPA v3).
    kv_5d = kv_flat.reshape(num_blocks, page_size, kv_groups, kv_pack, d)
    bkv_stride = kv_groups + 1 if (kv_groups >= 4 and kv_groups % 2 == 0) else kv_groups

    # Pad GQA dim to multiple of 8 so every token occupies gqa_pad >= 8 rows:
    # guarantees q_row_start and write_rows are exact multiples of 8 with zero
    # cross-request overlap in decode, prefill, and mixed batches.
    gqa_pad = ((gqa + 7) // 8) * 8
    q_padded_gqa = jnp.pad(
        q_clean.reshape(t_pad, h_kv, gqa, d),
        ((0, 0), (0, 0), (0, gqa_pad - gqa), (0, 0)),
    )
    q_hmd_aligned = jnp.transpose(q_padded_gqa, (1, 0, 2, 3)).reshape(
        h_kv, t_pad * gqa_pad, d
    )
    bm_q_aligned = bq_tok * gqa_pad
    q_hmd_aligned = jnp.pad(q_hmd_aligned, ((0, 0), (0, bm_q_aligned), (0, 0)))
    t_gqa_aligned = q_hmd_aligned.shape[1]

    def _dot_oz_vmem(a_sl, pea, b_sl, peb, sa_l, sb_l, mo_l):
        """Fused Ozaki dot in VMEM: a_sl[i] [bm, K] @ b_sl[j].T [K, 128] -> [bm, 128] fp32."""
        acc_d = None
        for t in range(mo_l + 1):
            gt = None
            for i in range(sa_l):
                j = t - i
                if 0 <= j < sb_l:
                    d_ij = jnp.dot(
                        a_sl[i],
                        b_sl[j].T,
                        preferred_element_type=jnp.int32,
                    )
                    gt = d_ij if gt is None else (gt + d_ij)
            if gt is not None:
                gt_f = gt.astype(jnp.float32)
                term = (
                    gt_f * jnp.float32(2.0 ** (-7 * t)) if t > 0 else gt_f
                )
                acc_d = term if acc_d is None else (acc_d + term)
        return (acc_d * pea) * peb

    def rpa_kernel_aligned(
        seq_lens_ref,
        bt_ref,
        q_start_ref,
        dist_ref,
        q_hbm_ref,  # [H_KV, t_gqa_aligned, 128] bf16
        kv_hbm_ref,  # [num_blocks, 128, kv_groups, kv_pack, 128] bf16
        o_hbm_ref,  # [H_KV, t_gqa_aligned, 128] bf16
        kv_buf_ref,  # [2, 128, kv_groups, kv_pack, 128] bf16
        q_vmem_ref,  # [H_KV, bm_q_aligned, 128] bf16
        o_vmem_ref,  # [H_KV, bm_q_aligned, 128] bf16
        m_ref,  # [H_KV, bm_q_aligned, 128] fp32
        l_ref,  # [H_KV, bm_q_aligned, 128] fp32
        acc_ref,  # [H_KV, bm_q_aligned, 128] fp32
        kv_sems,  # [2]
        qo_sem,  # [1]
    ):
        req_idx = pl.program_id(0)
        n_reqs = dist_ref[2]

        @pl.when(req_idx < n_reqs)
        def _run_req():
            q_s = q_start_ref[req_idx]
            q_e = q_start_ref[req_idx + 1]
            q_len = q_e - q_s
            kv_len = seq_lens_ref[req_idx]
            pos0 = kv_len - q_len
            num_q_blks = (q_len + bq_tok - 1) // bq_tok

            row_iota = lax.broadcasted_iota(jnp.int32, (bm_q_aligned, 128), 0)
            tok_in_blk = row_iota // gqa_pad
            col_iota = lax.broadcasted_iota(jnp.int32, (bm_q_aligned, 128), 1)
            k_slot_iota = lax.broadcasted_iota(jnp.int32, (128, d), 0)

            def _q_blk_body(qb, _):
                q_off = qb * bq_tok
                q_tok_cnt = jnp.minimum(bq_tok, q_len - q_off)
                max_q_pos = pos0 + q_off + q_tok_cnt - 1
                num_kv_blks = (max_q_pos // 128) + 1
                q_row_start = (q_s + q_off) * gqa_pad

                cp_q = pltpu.make_async_copy(
                    q_hbm_ref.at[:, pl.ds(q_row_start, bm_q_aligned), :],
                    q_vmem_ref,
                    qo_sem.at[0],
                )
                cp_q.start()

                blk0 = bt_ref[req_idx, 0]
                pltpu.make_async_copy(
                    kv_hbm_ref.at[blk0],
                    kv_buf_ref.at[0, :, :kv_groups, :, :],
                    kv_sems.at[0],
                ).start()

                for h in range(h_kv):
                    m_ref[h] = jnp.full((bm_q_aligned, 128), jnp.float32(-1.0e30))
                    l_ref[h] = jnp.zeros((bm_q_aligned, 128), jnp.float32)
                    acc_ref[h] = jnp.zeros((bm_q_aligned, d), jnp.float32)

                cp_q.wait()

                q_slices = []
                q_peas = []
                for h in range(h_kv):
                    qf = _mosaic_ftz_f32(q_vmem_ref[h].astype(jnp.float32))
                    qsl, peq, _ = _mosaic_oz_slice_2d(qf, sq)
                    q_slices.append(qsl)
                    q_peas.append(peq)

                q_pos_2d = (pos0 + q_off) + tok_in_blk

                def _kv_blk_body(kb, _):
                    cur_slot = kb % 2
                    nxt_slot = 1 - cur_slot

                    @pl.when(kb + 1 < num_kv_blks)
                    def _prefetch_nxt():
                        nxt_blk = bt_ref[req_idx, kb + 1]
                        pltpu.make_async_copy(
                            kv_hbm_ref.at[nxt_blk],
                            kv_buf_ref.at[nxt_slot, :, :kv_groups, :, :],
                            kv_sems.at[nxt_slot],
                        ).start()

                    pltpu.make_async_copy(
                        kv_hbm_ref.at[bt_ref[req_idx, kb]],
                        kv_buf_ref.at[cur_slot, :, :kv_groups, :, :],
                        kv_sems.at[cur_slot],
                    ).wait()

                    ks_2d = kb * 128 + col_iota
                    valid_qk = ks_2d <= q_pos_2d
                    valid_v_row = (kb * 128 + k_slot_iota) < kv_len

                    is_open_p7 = (open_page_mode == "p7_per_token") and (
                        bq_tok > 1
                    )

                    for h in range(h_kv):
                        k_slot = 2 * h
                        v_slot = 2 * h + 1
                        k_h = kv_buf_ref[
                            cur_slot, :, k_slot // kv_pack, k_slot % kv_pack, :
                        ]
                        v_h = kv_buf_ref[
                            cur_slot, :, v_slot // kv_pack, v_slot % kv_pack, :
                        ]

                        # K and V were already FTZ'd on write into kv_cache; mask stale tail on V.
                        vf = jnp.where(
                            valid_v_row,
                            v_h.astype(jnp.float32),
                            jnp.float32(0.0),
                        )
                        kf = k_h.astype(jnp.float32)
                        ksl, pek, _ = _mosaic_oz_slice_2d(kf, sk)

                        s = (
                            _dot_oz_vmem(
                                q_slices[h],
                                q_peas[h],
                                ksl,
                                pek.T,
                                sq,
                                sk,
                                mo_qk,
                            )
                            * jnp.float32(sc)
                        )
                        s = jnp.where(valid_qk, s, jnp.float32(-1.0e30))

                        m_prev = m_ref[h]
                        m_blk = jnp.broadcast_to(
                            jnp.max(s, axis=1, keepdims=True), (bm_q_aligned, 128)
                        )
                        m_new = jnp.maximum(m_prev, m_blk)
                        m_ref[h] = m_new

                        alpha = _mosaic_sw_exp(m_prev - m_new)
                        p = jnp.where(
                            valid_qk,
                            _mosaic_sw_exp(s - m_new),
                            jnp.float32(0.0),
                        )
                        l_blk = jnp.broadcast_to(
                            _mosaic_tree_sum_128_cols(p), (bm_q_aligned, 128)
                        )
                        l_ref[h] = (l_ref[h] * alpha) + l_blk

                        if not is_open_p7:
                            vtf = vf.T
                            vtsl, pev, _ = _mosaic_oz_slice_2d(vtf, sv)
                            psl, pep, _ = _mosaic_oz_slice_2d(p, sp)
                            pv = _dot_oz_vmem(
                                psl, pep, vtsl, pev.T, sp, sv, mo_pv
                            )
                        else:
                            min_q_blk = (pos0 + q_off) // 128
                            is_sealed = kb < min_q_blk

                            def _sealed_pv():
                                vtf = vf.T
                                vtsl, pev, _ = _mosaic_oz_slice_2d(vtf, sv)
                                psl, pep, _ = _mosaic_oz_slice_2d(p, sp)
                                return _dot_oz_vmem(
                                    psl, pep, vtsl, pev.T, sp, sv, mo_pv
                                )

                            def _open_p7_pv():
                                pv_rows = []
                                vtf_full = vf.T
                                k_col_iota = lax.broadcasted_iota(
                                    jnp.int32, (d, 128), 1
                                )
                                for ti in range(bq_tok):
                                    t_pos = pos0 + q_off + ti
                                    v_mask_t = (kb * 128 + k_col_iota) <= t_pos
                                    vtf_t = jnp.where(
                                        v_mask_t, vtf_full, jnp.float32(0.0)
                                    )
                                    vtsl_t, pev_t, _ = _mosaic_oz_slice_2d(
                                        vtf_t, sv
                                    )
                                    p_t = p[
                                        ti * gqa_pad : (ti + 1) * gqa_pad, :
                                    ]
                                    psl_t, pep_t, _ = _mosaic_oz_slice_2d(
                                        p_t, sp
                                    )
                                    pv_t = _dot_oz_vmem(
                                        psl_t,
                                        pep_t,
                                        vtsl_t,
                                        pev_t.T,
                                        sp,
                                        sv,
                                        mo_pv,
                                    )
                                    pv_rows.append(pv_t)
                                return jnp.concatenate(pv_rows, axis=0)

                            pv = lax.cond(is_sealed, _sealed_pv, _open_p7_pv)

                        alpha_d = (
                            alpha
                            if d == 128
                            else jnp.broadcast_to(alpha[:, 0:1], (bm_q_aligned, d))
                        )
                        acc_ref[h] = (acc_ref[h] * alpha_d) + pv

                    return None

                lax.fori_loop(0, num_kv_blks, _kv_blk_body, None)

                for h in range(h_kv):
                    l_d = (
                        l_ref[h]
                        if d == 128
                        else jnp.broadcast_to(l_ref[h][:, 0:1], (bm_q_aligned, d))
                    )
                    inv_l = _mosaic_sw_recip(l_d)
                    o_vmem_ref[h] = (acc_ref[h] * inv_l).astype(jnp.bfloat16)

                # Write exact q_tok_cnt * gqa_pad rows (always multiple of 8, never clobbers next req!)
                write_rows = q_tok_cnt * gqa_pad
                cp_o = pltpu.make_async_copy(
                    o_vmem_ref.at[:, pl.ds(0, write_rows), :],
                    o_hbm_ref.at[:, pl.ds(q_row_start, write_rows), :],
                    qo_sem.at[0],
                )
                cp_o.start()
                cp_o.wait()
                return None

            lax.fori_loop(0, num_q_blks, _q_blk_body, None)

    o_hmd = pl.pallas_call(
        rpa_kernel_aligned,
        out_shape=jax.ShapeDtypeStruct((h_kv, t_gqa_aligned, d), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(max_num_seqs,),
            scratch_shapes=[
                pltpu.VMEM((2, page_size, bkv_stride, kv_pack, d), jnp.bfloat16),
                pltpu.VMEM((h_kv, bm_q_aligned, d), jnp.bfloat16),
                pltpu.VMEM((h_kv, bm_q_aligned, d), jnp.bfloat16),
                pltpu.VMEM((h_kv, bm_q_aligned, 128), jnp.float32),
                pltpu.VMEM((h_kv, bm_q_aligned, 128), jnp.float32),
                pltpu.VMEM((h_kv, bm_q_aligned, d), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=VMEM_LIMIT_BYTES,
        ),
    )(
        seq_lens,
        bt_2d,
        query_start_loc,
        request_distribution,
        q_hmd_aligned,
        kv_5d,
    )

    # Unpad [H_KV, T_pad * gqa_pad, D] -> [T_pad, H_Q, D]
    o_unpad = o_hmd[:, : t_pad * gqa_pad, :].reshape(h_kv, t_pad, gqa_pad, d)[
        :, :, :gqa, :
    ]
    out_fin = jnp.transpose(o_unpad, (1, 0, 2, 3)).reshape(t_pad, h_q, d)
    return kv_flat.reshape(kv_cache.shape), out_fin

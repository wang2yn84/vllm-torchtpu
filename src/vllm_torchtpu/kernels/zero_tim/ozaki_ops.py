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
"""Pure-JAX Zero-TIM Ozaki int8-slice primitives (zero vLLM/torch_tpu deps).

Implements the canonical [A23] (cross_hw_zero_tim) forward contract:
- BF16 subnormal FTZ
- IEEE-754 float32 software transcendentals (sw_exp, sw_recip, sw_rsqrt, sw_log,
  sw_sigmoid, Cody-Waite sw_sincos)
- 3-slice triangular Ozaki int8 GEMMs (6 int8xint8->int32 MMAs) with Ironwood
  v7x K<=1024 MRB chunking guard so int32 accumulation is bit-exact at any K
- Canonical RMSNorm, residual add+RMSNorm, NeoX RoPE, SwiGLU
- Canonical 5D-packed ragged paged attention (block_size=128 == BN=128)
- Canonical 8-block vocab log_softmax (152,064 = 8 x 19,008 for Qwen3)

This leaf module has zero vLLM or torch_tpu imports so trainer-side (P61) and
serving-side (P62) code can share the exact same mathematical contract.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

# Exact IEEE-754 float32 constants matching cross_hw_zero_tim/scripts/xz_ops.py
LN2_HI = np.float32(0.693145751953125)
LN2_LO = np.float32(1.428606765330187e-06)
LOG2E = np.float32(1.4426950408889634)
SQRT_HALF = np.float32(0.7071067811865476)
TWO_OVER_PI = np.float32(0.6366197723675814)
PIO2_1 = np.float32(1.5703125)
PIO2_2 = np.float32(4.83751296997070312e-04)
PIO2_3 = np.float32(7.54978995489188216e-08)
SIN_P = (1.0, -1.0 / 6.0, 1.0 / 120.0, -1.0 / 5040.0, 1.0 / 362880.0)
COS_P = (
    1.0,
    -0.5,
    1.0 / 24.0,
    -1.0 / 720.0,
    1.0 / 40320.0,
    -1.0 / 3628800.0,
)
EXP_P = (
    1.0,
    1.0,
    0.5,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5040.0,
)

# Ironwood (TPU v7x) FP32 MXU Reduction Buffer rounds int8xint8->int32 dots
# when contraction K > 1024. Always chunk K <= 1024 and sum in int32.
IRONWOOD_MAX_INT8_K = 1024


def ftz_bf16(x: jax.Array) -> jax.Array:
    """Flush bfloat16 subnormals to +0.0 (aligns B200 with TPU hardware FTZ)."""
    xb = lax.bitcast_convert_type(x, jnp.uint16)
    is_sub = ((xb >> jnp.uint16(7)) & jnp.uint16(0xFF)) == jnp.uint16(0)
    return jnp.where(is_sub, jnp.zeros_like(x), x)


def ftz_f32(x: jax.Array) -> jax.Array:
    """Flush float32 subnormals and -0.0 to +0.0 (aligns B200 with TPU FTZ)."""
    bits = lax.bitcast_convert_type(x, jnp.int32)
    return jnp.where(
        jnp.bitwise_and(jnp.right_shift(bits, jnp.int32(23)), jnp.int32(0xFF))
        == jnp.int32(0),
        jnp.float32(0.0),
        x,
    )


def ftz_bf16_from_f32(x: jax.Array) -> jax.Array:
    """Cast float32 -> bfloat16 with FTZ on both ends (matches P16/B200)."""
    return ftz_bf16(ftz_f32(x).astype(jnp.bfloat16))


def pow2_f32(n: jax.Array) -> jax.Array:
    """Exact FTZ IEEE-754 2^n in float32 via clamped exponent bitcast.

    For n in [-126, 127], returns exact 2^n (0-ULP identical to (n + 127) << 23).
    For n < -126 (e.g. e - 7 when e <= -120), flushes to +0.0 (matching B200/TPU
    hardware FTZ) instead of wrapping into negative huge floats / -inf.
    For n > 127 (overflow), saturates to +inf instead of wrapping into the sign bit.
    """
    biased = jnp.minimum(
        jnp.maximum(n.astype(jnp.int32) + jnp.int32(127), jnp.int32(0)),
        jnp.int32(255),
    )
    return lax.bitcast_convert_type(
        jnp.left_shift(biased, jnp.int32(23)),
        jnp.float32,
    )


def oz_scale_pow2_7_minus_e(xf: jax.Array, e: jax.Array) -> jax.Array:
    """Compute exact xf * 2^(7 - e) without float32 exponent overflow for e <= -121.

    For tiny rows with e in [-126, -121] (such as near-zero weight rows in
    Qwen3.5-35B L00 with e=-122..-125), 7 - e >= 128 overflows pow2_f32 into
    +inf/NaN or sign-bit-wrapped values. Splitting tiny rows into
    (xf * 2^(-e)) * 128.0 keeps every exponent strictly inside [-121, 126]
    while remaining 0-ULP bit-identical to xf * 2^(7 - e) for all e >= -120
    (including huge rows with e = 127, 128).
    """
    tiny = e < jnp.int32(-120)
    k1 = jnp.where(tiny, -e, jnp.int32(7) - e)
    s2 = jnp.where(tiny, jnp.float32(128.0), jnp.float32(1.0))
    return (xf * pow2_f32(k1)) * s2


def sw_exp(x: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 exp matching [A23] xz_l2_tpu._sw_exp.

    Handles ``-inf`` without NaN (``sw_exp(-inf) == +0.0``) while keeping every
    finite input and ``NaN`` bit-identical to the unmodified polynomial path.
    """
    is_neginf = jnp.isneginf(x)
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
    n = jnp.round(xc * jnp.float32(LOG2E))
    r = (xc - lax.optimization_barrier(n * jnp.float32(LN2_HI))) - lax.optimization_barrier(
        n * jnp.float32(LN2_LO)
    )
    p = jnp.float32(EXP_P[-1])
    for cf in reversed(EXP_P[:-1]):
        p = lax.optimization_barrier(p * r) + jnp.float32(cf)
    y = p * pow2_f32(n)
    return jnp.where(
        x < jnp.float32(-87.0),
        jnp.where(is_neginf, jnp.float32(0.0), x * jnp.float32(0.0)),
        y,
    )


def sw_recip(b: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 reciprocal (magic + 4 Newton steps)."""
    y = lax.bitcast_convert_type(
        jnp.int32(0x7EF311C3) - lax.bitcast_convert_type(b, jnp.int32),
        jnp.float32,
    )
    for _ in range(4):
        t = lax.optimization_barrier(b * y)
        t = jnp.float32(2.0) - t
        y = y * t
    return y


def sw_rsqrt(x: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 rsqrt (magic + 4 Newton steps)."""
    y = lax.bitcast_convert_type(
        jnp.int32(0x5F3759DF)
        - jnp.right_shift(lax.bitcast_convert_type(x, jnp.int32), jnp.int32(1)),
        jnp.float32,
    )
    for _ in range(4):
        t = x * y
        t = t * y
        t = jnp.float32(1.5) - lax.optimization_barrier(jnp.float32(0.5) * t)
        y = y * t
    return y


def sw_log(x: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 natural log matching [A23] xz_l2_tpu._sw_log."""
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
    small = m < jnp.float32(SQRT_HALF)
    m = jnp.where(small, m * jnp.float32(2.0), m)
    ef = e.astype(jnp.float32) - jnp.where(
        small, jnp.float32(1.0), jnp.float32(0.0)
    )
    f = m - jnp.float32(1.0)
    s = f * sw_recip(f + jnp.float32(2.0))
    z = s * s
    p = jnp.float32(2.0 / 11.0)
    for cf in (2.0 / 9.0, 2.0 / 7.0, 2.0 / 5.0, 2.0 / 3.0, 2.0):
        p = lax.optimization_barrier(p * z) + jnp.float32(cf)
    return lax.optimization_barrier(ef * jnp.float32(LN2_HI)) + (
        lax.optimization_barrier(s * p)
        + lax.optimization_barrier(ef * jnp.float32(LN2_LO))
    )


def sw_sigmoid(x: jax.Array) -> jax.Array:
    """Sign-stable canonical sigmoid (prevents overflow at x < -88)."""
    ax = jnp.abs(x)
    e = sw_exp(-ax)
    inv = sw_recip(jnp.float32(1.0) + e)
    return jnp.where(x >= jnp.float32(0.0), inv, e * inv)


def sw_softplus(u: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 softplus matching P16/P87 B200 & TPU 0-ULP."""
    pos = jnp.where(u > jnp.float32(0.0), u, jnp.zeros_like(u))
    return ftz_f32(pos + sw_log(jnp.float32(1.0) + sw_exp(-jnp.abs(u))))


def sw_silu(x: jax.Array) -> jax.Array:
    """Canonical IEEE-754 float32 SiLU (x * sw_sigmoid(x)) with FTZ."""
    xf = ftz_f32(x.astype(jnp.float32))
    return ftz_f32(xf * sw_sigmoid(xf))


def sw_sincos_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canonical 3-part Cody-Waite float32 sin/cos matching [A23] xz_ops.sw_sincos."""
    xf = x.astype(np.float32)
    k = np.rint(xf * TWO_OVER_PI).astype(np.float32)
    r = ((xf - k * PIO2_1) - k * PIO2_2) - k * PIO2_3
    z = r * r
    p_s = np.float32(SIN_P[-1])
    for cf in reversed(SIN_P[:-1]):
        p_s = p_s * z + np.float32(cf)
    s = r * p_s
    p_c = np.float32(COS_P[-1])
    for cf in reversed(COS_P[:-1]):
        p_c = p_c * z + np.float32(cf)
    cc = p_c
    q = np.remainder(k.astype(np.int32), np.int32(4))
    sin_v = np.where(q == 0, s, np.where(q == 1, cc, np.where(q == 2, -s, -cc)))
    cos_v = np.where(q == 0, cc, np.where(q == 1, -s, np.where(q == 2, -cc, s)))
    return sin_v.astype(np.float32), cos_v.astype(np.float32)


def rope_tables_sw_np(
    max_position: int, head_dim: int, rope_theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact [A23] RoPE cos/sin tables [max_position, head_dim] in float32.

    Matches cross_hw_zero_tim/scripts/xz_ops.py:rope_tables_sw:
    inv_freq computed in fp64, cast to fp32, then Cody-Waite sw_sincos,
    and duplicated along last dim ([cos_half, cos_half]).
    """
    inv = (
        1.0
        / (
            np.float64(rope_theta)
            ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim))
        )
    ).astype(np.float32)
    pos = np.arange(max_position, dtype=np.float32)[:, None]
    ang = pos * inv[None, :]
    s, c = sw_sincos_np(ang)
    # Cast to bf16 via uint16 truncation/RNE matching JAX/PyTorch bf16 table
    # (caller converts to torch.bfloat16)
    cos_full = np.concatenate([c, c], axis=-1)
    sin_full = np.concatenate([s, s], axis=-1)
    return cos_full, sin_full


def tree_sum_pow2(x: jax.Array, levels: int) -> jax.Array:
    """Fixed power-of-2 pairwise tree reduction along the last axis."""
    for _ in range(levels):
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x


def tree8_sum(t8: jax.Array) -> jax.Array:
    """Fixed 3-level binary tree sum over leading axis of size 8."""
    s4 = t8[:4] + t8[4:]
    s2 = s4[:2] + s4[2:]
    return s2[0] + s2[1]


# ========================= Ozaki int8 Slicing & GEMM =========================


def oz3_slice_2d(
    xf: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Slice float32 [..., K] into 3 exact int8 slices + row exponent int32."""
    mx = jnp.max(jnp.abs(xf), axis=-1)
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
    y = oz_scale_pow2_7_minus_e(xf, e[..., None])
    q0 = jnp.trunc(y)
    y = (y - q0) * jnp.float32(128.0)
    q1 = jnp.trunc(y)
    y = (y - q1) * jnp.float32(128.0)
    q2 = jnp.trunc(y)
    return q0.astype(jnp.int8), q1.astype(jnp.int8), q2.astype(jnp.int8), e


def oz3_slice_with_mx(
    xf: jax.Array, mx: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Slice float32 [M, K] using externally synced per-row amax mx [M]."""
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
    y = oz_scale_pow2_7_minus_e(xf, e[:, None])
    q0 = jnp.trunc(y)
    y = (y - q0) * jnp.float32(128.0)
    q1 = jnp.trunc(y)
    y = (y - q1) * jnp.float32(128.0)
    q2 = jnp.trunc(y)
    return q0.astype(jnp.int8), q1.astype(jnp.int8), q2.astype(jnp.int8), e


def dot_i8_k_chunked(a: jax.Array, b: jax.Array) -> jax.Array:
    """Exact int8 [M, K] @ int8 [N, K].T -> int32 [M, N] with K<=1024 chunking.

    Prevents TPU v7x (Ironwood) FP32 MRB rounding when K > 1024.
    """
    k = a.shape[1]
    if k <= IRONWOOD_MAX_INT8_K:
        return lax.dot_general(
            a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32
        )
    acc = None
    for k0 in range(0, k, IRONWOOD_MAX_INT8_K):
        k1 = min(k0 + IRONWOOD_MAX_INT8_K, k)
        part = lax.dot_general(
            a[:, k0:k1],
            b[:, k0:k1],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        acc = part if acc is None else (acc + part)
    assert acc is not None
    return acc


def oz3_col_mm_fp32(
    x_bf16: jax.Array,
    w0: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    ew: jax.Array,
) -> jax.Array:
    """Ozaki 3-slice triangular GEMM: x [M, K] bf16 @ W [N, K].T -> [M, N] fp32."""
    a0, a1, a2, ea = oz3_slice_2d(ftz_bf16(x_bf16).astype(jnp.float32))
    g0 = dot_i8_k_chunked(a0, w0)
    g1 = dot_i8_k_chunked(a0, w1) + dot_i8_k_chunked(a1, w0)
    g2 = (
        dot_i8_k_chunked(a0, w2)
        + dot_i8_k_chunked(a1, w1)
        + dot_i8_k_chunked(a2, w0)
    )
    acc = (
        g0.astype(jnp.float32)
        + lax.optimization_barrier(g1.astype(jnp.float32) * jnp.float32(2.0**-7))
    ) + lax.optimization_barrier(g2.astype(jnp.float32) * jnp.float32(2.0**-14))
    acc = acc * pow2_f32(ea - jnp.int32(7))[:, None]
    acc = acc * pow2_f32(ew - jnp.int32(7))[None, :]
    return acc


def oz3_col_mm_bf16(
    x_bf16: jax.Array,
    w0: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    ew: jax.Array,
) -> jax.Array:
    """Ozaki 3-slice triangular GEMM returning bfloat16."""
    return oz3_col_mm_fp32(x_bf16, w0, w1, w2, ew).astype(jnp.bfloat16)


def oz3_row_gemm_raw3(
    x_loc: jax.Array,
    mx_global: jax.Array,
    w0_loc: jax.Array,
    w1_loc: jax.Array,
    w2_loc: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """RowParallel local GEMM returning stacked [3, M, N] int32 + eh [M] int32.

    Caller AllReduces mx_global with MAX before this op, and AllReduces g_cat
    with SUM (exact int32) after this op before calling oz3_epilogue_bf16.
    """
    xf = ftz_bf16(x_loc).astype(jnp.float32)
    a0, a1, a2, eh = oz3_slice_with_mx(xf, mx_global)
    g0 = dot_i8_k_chunked(a0, w0_loc)
    g1 = dot_i8_k_chunked(a0, w1_loc) + dot_i8_k_chunked(a1, w0_loc)
    g2 = (
        dot_i8_k_chunked(a0, w2_loc)
        + dot_i8_k_chunked(a1, w1_loc)
        + dot_i8_k_chunked(a2, w0_loc)
    )
    g_cat = jnp.stack([g0, g1, g2], axis=0)
    return g_cat, eh


def oz3_epilogue_bf16(
    g_cat: jax.Array, eh: jax.Array, ew: jax.Array
) -> jax.Array:
    """Reconstruct exact fp32 from int32 [3, M, N] partials and cast to bf16."""
    acc = (
        g_cat[0].astype(jnp.float32)
        + lax.optimization_barrier(g_cat[1].astype(jnp.float32) * jnp.float32(2.0**-7))
    ) + lax.optimization_barrier(g_cat[2].astype(jnp.float32) * jnp.float32(2.0**-14))
    acc = acc * pow2_f32(eh - jnp.int32(7))[:, None]
    acc = acc * pow2_f32(ew - jnp.int32(7))[None, :]
    return acc.astype(jnp.bfloat16)


# ===================== RMSNorm, SwiGLU, RoPE Primitives =====================


def rms_norm_sw(
    x: jax.Array, w: jax.Array, eps: float = 1e-6
) -> jax.Array:
    """Canonical power-of-2 tree RMSNorm.

    When ``w`` is bfloat16 (standard ``RMSNorm``, [A23] Qwen3/OLMoE contract),
    casts ``y`` to bf16 before multiplying ``w`` to match [A23] bit-for-bit.
    When ``w`` is float32 (``GemmaRMSNorm`` passing ``self.weight.float() + 1.0``,
    Qwen3.5/P16 contract), multiplies ``yn * ftz_f32(w)`` in FP32 and rounds
    once via ``ftz_bf16_from_f32`` (0-ULP match to P16 ``canon_rms_zc_jax``).
    """
    d = x.shape[-1]
    levels = (d - 1).bit_length()
    d_pad = 1 << levels
    xf = ftz_bf16(x).astype(jnp.float32)
    sq = xf * xf
    if d_pad != d:
        pad_shape = (*sq.shape[:-1], d_pad - d)
        sq = jnp.concatenate([sq, jnp.zeros(pad_shape, dtype=jnp.float32)], axis=-1)
    inv_n = jnp.float32(1.0 / float(d))
    v = lax.optimization_barrier(tree_sum_pow2(sq, levels) * inv_n)
    yn = xf * sw_rsqrt(v + jnp.float32(eps))
    if w.dtype == jnp.float32:
        return ftz_bf16_from_f32(yn * ftz_f32(w))
    y = yn.astype(jnp.bfloat16).astype(jnp.float32)
    return (ftz_bf16(w).astype(jnp.float32) * y).astype(jnp.bfloat16)


def rms_norm_gated_sw(
    x: jax.Array, z: jax.Array, w: jax.Array, eps: float = 1e-6
) -> jax.Array:
    """Canonical GDN RMSNormGated (norm_before_gate=True, SiLU gate) matching P16."""
    d = x.shape[-1]
    levels = (d - 1).bit_length()
    d_pad = 1 << levels
    cf = ftz_bf16(x.astype(jnp.bfloat16)).astype(jnp.float32)
    zf = ftz_bf16(z.astype(jnp.bfloat16)).astype(jnp.float32)
    wf = (
        ftz_f32(w)
        if w.dtype == jnp.float32
        else ftz_bf16(w.astype(jnp.bfloat16)).astype(jnp.float32)
    )
    sq = cf * cf
    if d_pad != d:
        pad_shape = (*sq.shape[:-1], d_pad - d)
        sq = jnp.concatenate([sq, jnp.zeros(pad_shape, dtype=jnp.float32)], axis=-1)
    v = lax.optimization_barrier(tree_sum_pow2(sq, levels) * jnp.float32(1.0 / float(d)))
    yn = ftz_f32(cf * sw_rsqrt(v + jnp.float32(eps)))
    silu_z = ftz_f32(zf * sw_sigmoid(zf))
    return ftz_bf16_from_f32(ftz_f32(yn * wf) * silu_z)


def sigmoid_gate_mul_sw(x: jax.Array, gate: jax.Array) -> jax.Array:
    """Canonical output-gate multiply: ftz_bf16_from_f32(ftz(x) * sw_sigmoid(ftz(gate)))."""
    xf = ftz_f32(x) if x.dtype == jnp.float32 else ftz_bf16(x).astype(jnp.float32)
    gf = ftz_f32(gate) if gate.dtype == jnp.float32 else ftz_bf16(gate).astype(jnp.float32)
    out = ftz_f32(xf * sw_sigmoid(gf))
    return out if x.dtype == jnp.float32 else ftz_bf16_from_f32(out)


def add_rms_norm_sw(
    x: jax.Array, residual: jax.Array, w: jax.Array, eps: float = 1e-6
) -> tuple[jax.Array, jax.Array]:
    """Canonical FP32 residual add -> bf16 cast, then canonical RMSNorm.

    When ``x`` is already float32 (e.g. Zero-TIM MoE combine output), sums in
    FP32 directly without premature BF16 truncation (matching P19/P61 0-ULP).
    """
    xf = ftz_f32(x) if x.dtype == jnp.float32 else ftz_bf16(x).astype(jnp.float32)
    rf = (
        ftz_f32(residual)
        if residual.dtype == jnp.float32
        else ftz_bf16(residual).astype(jnp.float32)
    )
    new_res = ftz_bf16((xf + rf).astype(jnp.bfloat16))
    return rms_norm_sw(new_res, w, eps=eps), new_res


def silu_mul_sw(gate_up: jax.Array) -> jax.Array:
    """Canonical SwiGLU on concatenated [..., 2*I] matching xz_l2_tpu._silu_mul_sw."""
    half = gate_up.shape[-1] // 2
    g = ftz_bf16(gate_up[..., :half]).astype(jnp.float32)
    u = ftz_bf16(gate_up[..., half:]).astype(jnp.float32)
    s = (g * sw_sigmoid(g)).astype(jnp.bfloat16).astype(jnp.float32)
    return (s * u).astype(jnp.bfloat16)


def rope_neox_sw(
    x: jax.Array, cos_full: jax.Array, sin_full: jax.Array
) -> jax.Array:
    """Canonical NeoX RoPE matching [A23] / P16 (supports partial rotary_dim <= head_dim).

    x: [T, H, D] bf16; cos_full/sin_full: [T, R] bf16 (R <= D, concatenated [half, half]).
    """
    rot_dim = cos_full.shape[-1]
    head_dim = x.shape[-1]
    x_rot = x[..., :rot_dim] if rot_dim < head_dim else x
    half = rot_dim // 2
    xf = ftz_bf16(x_rot).astype(jnp.float32)
    rx = jnp.concatenate([-xf[..., half:], xf[..., :half]], axis=-1)
    c = cos_full[:, None, :].astype(jnp.float32)
    s = sin_full[:, None, :].astype(jnp.float32)
    t1 = ftz_bf16((xf * c).astype(jnp.bfloat16)).astype(jnp.float32)
    t2 = ftz_bf16((rx * s).astype(jnp.bfloat16)).astype(jnp.float32)
    y_rot = ftz_bf16_from_f32(t1 + t2)
    if rot_dim < head_dim:
        return jnp.concatenate([y_rot, x[..., rot_dim:]], axis=-1)
    return y_rot


# ======================= Canonical GDN Reference Ops =========================


def gdn_conv1d_silu_sw(
    qkv_in: jax.Array,
    conv_state_in: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Canonical causal conv1d (exact binary-tree 4-tap sum + sw_silu) matching P16.

    Args:
        qkv_in: `[B, W, C]` bf16/f32 incoming QKV stream.
        conv_state_in: `[B, K-1, C]` bf16/f32 prior conv state.
        conv_weight: `[C, K]` bf16/f32 depthwise conv weights.
        conv_bias: Optional `[C]` bf16/f32 bias.

    Returns:
        (conv_out `[B, W, C]` bf16, new_conv_state `[B, K-1, C]` f32).
    """
    w_len = qkv_in.shape[1]
    k_sz = conv_weight.shape[1]
    prev_k = k_sz - 1
    cat_f = jnp.concatenate(
        [
            ftz_bf16(conv_state_in.astype(jnp.bfloat16)).astype(jnp.float32),
            ftz_bf16(qkv_in.astype(jnp.bfloat16)).astype(jnp.float32),
        ],
        axis=1,
    )
    wf = ftz_bf16(conv_weight.astype(jnp.bfloat16)).astype(jnp.float32)
    if k_sz == 4:
        p0 = ftz_f32(lax.optimization_barrier(cat_f[:, 0:w_len, :] * wf[:, 0][None, None, :]))
        p1 = ftz_f32(lax.optimization_barrier(cat_f[:, 1 : w_len + 1, :] * wf[:, 1][None, None, :]))
        p2 = ftz_f32(lax.optimization_barrier(cat_f[:, 2 : w_len + 2, :] * wf[:, 2][None, None, :]))
        p3 = ftz_f32(lax.optimization_barrier(cat_f[:, 3 : w_len + 3, :] * wf[:, 3][None, None, :]))
        s = ftz_f32(ftz_f32(p0 + p1) + ftz_f32(p2 + p3))
    else:
        s = jnp.zeros((qkv_in.shape[0], w_len, qkv_in.shape[2]), dtype=jnp.float32)
        for k in range(k_sz):
            prod = ftz_f32(
                lax.optimization_barrier(cat_f[:, k : w_len + k, :] * wf[:, k][None, None, :])
            )
            s = ftz_f32(s + prod)
    if conv_bias is not None:
        bf = ftz_bf16(conv_bias.astype(jnp.bfloat16)).astype(jnp.float32)
        s = ftz_f32(s + bf[None, None, :])
    out_bf16 = ftz_bf16_from_f32(s * sw_sigmoid(s))
    new_state = cat_f[:, w_len : w_len + prev_k, :]
    return out_bf16, new_state


def gdn_rec_f32_sw(
    q_bhwd: jax.Array,
    k_bhwd: jax.Array,
    v_bhwd: jax.Array,
    g_bhw: jax.Array,
    beta_bhw: jax.Array,
    s_in: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Canonical pure-FP32 tree-sum GDN recurrence matching P16/P87 B200 0-ULP.

    Args:
        q_bhwd, k_bhwd, v_bhwd: `[BH, W, D]` float32 (D power-of-2, e.g. 128).
        g_bhw, beta_bhw: `[BH, W]` float32 log-decay and update step.
        s_in: `[BH, D, D]` float32 initial recurrent state.

    Returns:
        (out_bhwd `[BH, W, D]` bf16, s_out `[BH, D, D]` float32).
    """
    _, w_len, d = q_bhwd.shape
    levels = (d - 1).bit_length()
    assert (1 << levels) == d, f"gdn_rec_f32_sw requires power-of-2 D, got {d}"
    s_cur = ftz_f32(s_in.astype(jnp.float32))
    outs = []
    for t in range(w_len):
        q_t = ftz_f32(q_bhwd[:, t, :])
        k_t = ftz_f32(k_bhwd[:, t, :])
        v_t = ftz_f32(v_bhwd[:, t, :])
        g_t = ftz_f32(g_bhw[:, t])
        b_t = ftz_f32(beta_bhw[:, t])
        gamma = sw_exp(g_t)[:, None, None]
        s_dec = ftz_f32(s_cur * gamma)
        prod_ks = jnp.transpose(ftz_f32(k_t[:, :, None] * s_dec), (0, 2, 1))
        v_pred = ftz_f32(tree_sum_pow2(prod_ks, levels)[:, :, 0])
        delta = ftz_f32(ftz_f32(v_t - v_pred) * b_t[:, None])
        s_cur = ftz_f32(s_dec + ftz_f32(k_t[:, :, None] * delta[:, None, :]))
        prod_qs = jnp.transpose(ftz_f32(q_t[:, :, None] * s_cur), (0, 2, 1))
        y_t = ftz_f32(tree_sum_pow2(prod_qs, levels)[:, :, 0])
        outs.append(ftz_bf16_from_f32(y_t))
    return jnp.stack(outs, axis=1), s_cur


# =============== Canonical 5D-Packed Ragged Paged Attention ==================


def _dot_i8_3d(a: jax.Array, b: jax.Array) -> jax.Array:
    """Exact int8 [H_KV, M, K] @ [H_KV, N, K].T -> int32 [H_KV, M, N]."""
    return lax.dot_general(
        a, b, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.int32
    )


def _oz3_mm_slices_3d(
    a0: jax.Array,
    a1: jax.Array,
    a2: jax.Array,
    ea: jax.Array,
    b0: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    eb: jax.Array,
) -> jax.Array:
    g0 = _dot_i8_3d(a0, b0)
    g1 = _dot_i8_3d(a0, b1) + _dot_i8_3d(a1, b0)
    g2 = (
        _dot_i8_3d(a0, b2)
        + _dot_i8_3d(a1, b1)
        + _dot_i8_3d(a2, b0)
    )
    acc = (
        g0.astype(jnp.float32)
        + lax.optimization_barrier(g1.astype(jnp.float32) * jnp.float32(2.0**-7))
    ) + lax.optimization_barrier(g2.astype(jnp.float32) * jnp.float32(2.0**-14))
    acc = acc * pow2_f32(ea - jnp.int32(7))[:, :, None]
    acc = acc * pow2_f32(eb - jnp.int32(7))[:, None, :]
    return acc


def ozaki_ragged_paged_attn_5d(
    kv_cache: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sm_scale: float,
) -> tuple[jax.Array, jax.Array]:
    """Canonical Ozaki ragged paged attention on vllm-torchtpu's 5D KV cache.

    Supports both prefill and decode (and mixed batches) using exact sequential
    BN=128 page blocks so Prefill[t] == PagedDecode[t] == [A23] at 0 ULP.

    kv_cache: [num_blocks, 128, cdiv(2*H_KV, p), p, D] bf16 (HEAD_ALONG_SUBLANE)
    query:    [T_pad, H_Q, D] bf16
    key:      [T_pad, H_KV, D] bf16
    value:    [T_pad, H_KV, D] bf16
    seq_lens: [max_num_seqs] int32
    block_tables: [max_num_seqs * pages_per_seq] int32 (flat)
    query_start_loc: [max_num_seqs + 1] int32
    request_distribution: [3] int32 (request_distribution[2] == total active reqs)
    """
    num_blocks, page_size, kv_groups, kv_pack, d = kv_cache.shape
    assert page_size == 128, f"Zero-TIM requires block_size=128, got {page_size}"
    t_pad, h_q, d_q = query.shape
    h_kv = key.shape[1]
    assert d_q == d
    gqa = h_q // h_kv
    sc = jnp.float32(np.float32(sm_scale))
    max_num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    bt_2d = block_tables.reshape(max_num_seqs, pages_per_seq)
    num_reqs = request_distribution[2]

    # Flatten KV head-packing dims for clean K/V interleaving:
    # vllm-torchtpu HEAD_ALONG_SUBLANE packs [K0, V0, K1, V1, ...] across
    # (kv_groups, kv_pack) -> [num_blocks, 128, kv_groups * kv_pack, D].
    kv_slots = kv_groups * kv_pack
    kv_flat = kv_cache.reshape(num_blocks, page_size, kv_slots, d)

    q_clean = ftz_bf16(query)
    k_clean = ftz_bf16(key)
    v_clean = ftz_bf16(value)

    # Step 1: Scatter active requests' new K/V tokens into 5D KV cache.
    # For request r: tokens [q_s, q_e) have positions [kv_len - q_len, kv_len).
    def write_req_kv(r, kv_buf):
        q_s = query_start_loc[r]
        q_e = query_start_loc[r + 1]
        q_len = q_e - q_s
        kv_len = seq_lens[r]
        pos0 = kv_len - q_len

        def write_tok(i, buf):
            t_idx = q_s + i
            pos = pos0 + i
            p_idx = pos // jnp.int32(128)
            p_off = pos % jnp.int32(128)
            blk_id = bt_2d[r, p_idx]
            # Interleave K and V along [2*H_KV]
            kv_tok = jnp.stack([k_clean[t_idx], v_clean[t_idx]], axis=1).reshape(
                2 * h_kv, d
            )
            if kv_slots > 2 * h_kv:
                kv_tok = jnp.concatenate(
                    [kv_tok, jnp.zeros((kv_slots - 2 * h_kv, d), dtype=kv_tok.dtype)],
                    axis=0,
                )
            return buf.at[blk_id, p_off].set(kv_tok)

        return lax.fori_loop(0, q_len, write_tok, kv_buf)

    kv_flat = lax.fori_loop(0, num_reqs, write_req_kv, kv_flat)

    # Step 2: Canonical Ozaki BN=128 sequential paged attention per request.
    # Process each request's queries in 128-token blocks (M_TILE = GQA * 128)
    # for MXU saturation on prefill, and exact 1-token slice for decode.
    rn = jnp.arange(128, dtype=jnp.int32)
    out_init = jnp.zeros((t_pad, h_q, d), dtype=jnp.bfloat16)

    def attn_one_req(r, out_buf):
        q_s = query_start_loc[r]
        q_e = query_start_loc[r + 1]
        q_len = q_e - q_s
        kv_len = seq_lens[r]
        pos0 = kv_len - q_len
        num_q_blks = (q_len + jnp.int32(127)) // jnp.int32(128)

        def q_blk_body(qb, obuf):
            q_off = qb * jnp.int32(128)
            # Gather 128 query tokens (clamped to valid range, masked below)
            q_local = q_off + rn
            q_valid = q_local < q_len
            q_idx = jnp.minimum(q_s + q_local, jnp.int32(t_pad - 1))
            q_pos = pos0 + q_local  # [128]
            max_q_pos = jnp.minimum(pos0 + q_off + jnp.int32(127), kv_len - jnp.int32(1))
            num_kv_blks = (max_q_pos // jnp.int32(128)) + jnp.int32(1)

            # [128, H_Q, D] -> [H_KV, GQA*128, D]
            q_tile = q_clean[q_idx].reshape(128, h_kv, gqa, d)
            qf = jnp.transpose(q_tile, (1, 2, 0, 3)).reshape(h_kv, gqa * 128, d).astype(jnp.float32)
            q0, q1, q2, eq = oz3_slice_2d(qf)

            rm_m = jnp.tile(q_pos, (gqa,))  # [GQA*128]
            m0 = jnp.full((h_kv, gqa * 128), jnp.float32(-1.0e30), dtype=jnp.float32)
            l0 = jnp.zeros((h_kv, gqa * 128), dtype=jnp.float32)
            acc0 = jnp.zeros((h_kv, gqa * 128, d), dtype=jnp.float32)

            def kv_blk_body(kb, carry):
                m_prev, l_prev, acc = carry
                blk_id = bt_2d[r, kb]
                page = kv_flat[blk_id]  # [128, kv_slots, D]
                k_blk = page[:, 0 : 2 * h_kv : 2, :]  # [128, H_KV, D]
                v_blk = page[:, 1 : 2 * h_kv : 2, :]  # [128, H_KV, D]
                # Mask unwritten/stale tail slots >= kv_len to 0.0 so V^T row
                # exponents (ev) are invariant to recycled KV cache blocks.
                valid_kv = (kb * jnp.int32(128) + rn) < kv_len
                v_blk = jnp.where(
                    valid_kv[:, None, None], v_blk, jnp.zeros_like(v_blk)
                )

                kf = jnp.transpose(k_blk, (1, 0, 2)).astype(jnp.float32)  # [H_KV, 128, D]
                vtf = jnp.transpose(v_blk, (1, 2, 0)).astype(jnp.float32)  # [H_KV, D, 128]
                k0, k1, k2, ek = oz3_slice_2d(kf)
                vt0, vt1, vt2, ev = oz3_slice_2d(vtf)

                s = _oz3_mm_slices_3d(q0, q1, q2, eq, k0, k1, k2, ek) * sc
                ks = kb * jnp.int32(128) + rn  # [128]
                valid = (ks[None, :] <= rm_m[:, None])[None, :, :]  # [1, M, 128]
                s = jnp.where(valid, s, jnp.float32(-1.0e30))

                m_blk = jnp.max(s, axis=-1)
                m_new = jnp.maximum(m_prev, m_blk)
                alpha = sw_exp(m_prev - m_new)
                p = jnp.where(valid, sw_exp(s - m_new[..., None]), jnp.float32(0.0))
                l_blk = tree_sum_pow2(p, 7)[..., 0]
                l_new = lax.optimization_barrier(l_prev * alpha) + l_blk

                p0, p1, p2, ep = oz3_slice_2d(p)
                pv = _oz3_mm_slices_3d(p0, p1, p2, ep, vt0, vt1, vt2, ev)
                acc_new = lax.optimization_barrier(acc * alpha[..., None]) + pv
                return (m_new, l_new, acc_new)

            _, l_fin, acc_fin = lax.fori_loop(
                0, num_kv_blks, kv_blk_body, (m0, l0, acc0)
            )
            oq = (acc_fin * sw_recip(l_fin)[..., None]).astype(jnp.bfloat16)
            # [H_KV, GQA*128, D] -> [128, H_Q, D]
            oq_128 = jnp.transpose(
                oq.reshape(h_kv, gqa, 128, d), (2, 0, 1, 3)
            ).reshape(128, h_q, d)

            # Write valid rows back to obuf without duplicate-index clobber at t_pad - 1
            q_idx_scatter = jnp.where(q_valid, q_s + q_local, jnp.int32(t_pad))
            return obuf.at[q_idx_scatter].set(oq_128, mode="drop")

        return lax.fori_loop(0, num_q_blks, q_blk_body, out_buf)

    out_fin = lax.fori_loop(0, num_reqs, attn_one_req, out_init)
    return kv_flat.reshape(kv_cache.shape), out_fin


# ================= Canonical 8-Block Vocab Log-Softmax =======================


def ozaki_vocab_log_softmax_gather(
    logits_f32: jax.Array, token_ids: jax.Array
) -> jax.Array:
    """Canonical 8-block vocab log_softmax matching [A23] vocab_canon_logsm_tp.

    logits_f32: [M, V_real] float32 (from Ozaki lm_head)
    token_ids:  [M, 1] int64/int32 target token indices
    Returns:    [M, 1] float32 exact [A23] target logprobs.
    """
    _, v_real = logits_f32.shape
    gm, log_gs = ozaki_vocab_log_normalizer(logits_f32)
    idx = jnp.clip(token_ids.astype(jnp.int32), 0, v_real - 1)
    picked = jnp.take_along_axis(logits_f32.astype(jnp.float32), idx, axis=-1)
    return (picked - gm) - log_gs


def ozaki_vocab_log_normalizer(logits_f32: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return canonical (gm [M, 1], log_gs [M, 1]) for gather_logprobs."""
    m, v_real = logits_f32.shape
    # Match [A23] canonical 8-block partition: V_blk = ceil(V_real / 8 / 64) * 64
    # For Qwen3 V_real=151,936 -> V_blk=19,008, V_pad=152,064, pow2=32,768 (15 lvls)
    v_blk = ((v_real + 7) // 8 + 63) // 64 * 64
    v_pad = 8 * v_blk
    blk_levels = (v_blk - 1).bit_length()
    blk_pow2 = 1 << blk_levels

    if v_pad > v_real:
        pad = jnp.full((m, v_pad - v_real), jnp.float32(-1.0e30), dtype=jnp.float32)
        lg_all = jnp.concatenate([logits_f32.astype(jnp.float32), pad], axis=-1)
    else:
        lg_all = logits_f32.astype(jnp.float32)

    cols = jnp.arange(v_pad, dtype=jnp.int32)
    valid_all = (cols < jnp.int32(v_real)).reshape(8, v_blk)
    lg_8 = lg_all.reshape(m, 8, v_blk)

    m_list = []
    s_list = []
    for c in range(8):
        lg_c = lg_8[:, c, :]
        # Exclude -inf (top-k/top-p masked logits in processed_logprobs) so empty
        # blocks contribute 0.0 and all-masked rows stay finite without NaN.
        val_c = valid_all[c][None, :] & (~jnp.isneginf(lg_c))
        lg_m = jnp.where(val_c, lg_c, jnp.float32(-1.0e30))
        mc = jnp.max(lg_m, axis=-1, keepdims=True)
        ec = jnp.where(val_c, sw_exp(lg_m - mc), jnp.float32(0.0))
        if blk_pow2 > v_blk:
            ec = jnp.concatenate(
                [ec, jnp.zeros((m, blk_pow2 - v_blk), dtype=jnp.float32)], axis=-1
            )
        sc = tree_sum_pow2(ec, blk_levels)[:, 0]
        m_list.append(mc[:, 0])
        s_list.append(sc)

    m8 = jnp.stack(m_list, axis=0)
    s8 = jnp.stack(s_list, axis=0)
    gm = jnp.max(m8, axis=0, keepdims=True)
    s8_rescaled = lax.optimization_barrier(s8 * sw_exp(m8 - gm))
    gs = tree8_sum(s8_rescaled)
    log_gs = jnp.where(gs == jnp.float32(0.0), jnp.float32(0.0), sw_log(gs))
    return gm[0, :, None], log_gs[:, None]


def p29_vocab_log_normalizer(logits_f32: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Canonical (gm [M, 1], log_gs [M, 1]) of the P29/P61 Zero-TIM trainer.

    Matches P29 `canon_logsm_stats_tpu` / B200 `k_canon_logsm_stats` (W8-Oz
    trainer lineage): one global max, sw_exp, zero-pad to 262,144 columns,
    fold [16, 16, 1024] by pairwise halves, then sw_log. Differs from the [A23]
    8-block form (`ozaki_vocab_log_normalizer`) in the last bits.
    """
    m, v_real = logits_f32.shape
    assert v_real <= 262144, f"V_real={v_real} exceeds the 262144 fold width"
    lg = logits_f32.astype(jnp.float32)
    neg_inf = jnp.isneginf(lg)
    all_masked = jnp.all(neg_inf, axis=-1, keepdims=True)
    lg_for_max = jnp.where(all_masked, jnp.float32(-1.0e30), lg)
    gm = jnp.max(lg_for_max, axis=-1, keepdims=True)
    # Exclude -inf (top-k/top-p masked logits in processed_logprobs) and guard
    # all-masked rows (where gm would otherwise be -inf -> (-inf)-(-inf)=NaN).
    # Finite rows take the unmodified sw_exp(lg - gm) branch.
    lg_safe = jnp.where(neg_inf, gm, lg)
    e = jnp.where(neg_inf, jnp.float32(0.0), sw_exp(lg_safe - gm))
    if v_real < 262144:
        e = jnp.concatenate([e, jnp.zeros((m, 262144 - v_real), jnp.float32)], axis=-1)
    x = e.reshape(m, 16, 16, 1024)
    for h in (8, 4, 2, 1):
        x = x[:, :h] + x[:, h:]
    x = x[:, 0]
    for h in (8, 4, 2, 1):
        x = x[:, :h] + x[:, h:]
    x = x[:, 0]
    for h in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        x = x[:, :h] + x[:, h:]
    gs = x[:, 0]
    log_gs = jnp.where(gs == jnp.float32(0.0), jnp.float32(0.0), sw_log(gs))
    return gm, log_gs[:, None]

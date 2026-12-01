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
"""Pure-JAX Zero-TIM Ozaki MoE kernels (0 vLLM / torch / torch_tpu deps).

Implements the P19/P61 cross-hardware 0-ULP MoE contract on TPU v7x (Ironwood):
1. Canonical power-of-2 binary-tree softmax + signed-int32 IEEE-754 bit-key
   stable top-k router (lowest expert ID wins ties; optional binary-tree
   renormalization for Qwen3-MoE).
2. Per-expert Ozaki int8 weight pre-slicing (`slice_moe_w_oz_ekn_jax`, supports
   sw in {1, 2, 3} and global TP row-amax synchronization for w2).
3. Fused Mosaic Pallas grouped Ozaki int8 GEMM (`pallas_oz_gmm`, zero int32 HBM)
   and raw int32-partial variant (`pallas_oz_gmm_row_raw` for TP > 1 exact
   int32 AllReduce(SUM)), with dynamic Ironwood `tk <= 1024` MRB chunking and
   `M >= 2 * tm` metadata guard.
4. Pure-JAX `lax.ragged_dot` reference (`oz_ragged_dot_gmm_ref`, `k_split_1024`)
   for CPU verification and `d3x2t_xla` fallback.
5. Exact fixed-slot binary-tree weighted expert combine returning FP32 `[M, H]`
   so the subsequent `add_rms_norm_sw` sums `x_mid + moe` in FP32 before a
   single BF16 cast (0-ULP match to P19/P61).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.zero_tim import ozaki_ops as OZ
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki as PO

VMEM_LIMIT_BYTES = PO.VMEM_LIMIT_BYTES
IRONWOOD_MAX_INT8_K = PO.IRONWOOD_MAX_INT8_K


# ==================== Weight Pre-Slicing & Activation Slicing ================


def _oz_slice_last_var(
    xf: jax.Array, s: int, mx_global: jax.Array | None = None
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """Slice float32 [..., K] into s int8 slices + row exponent int32 [...]."""
    xf = OZ.ftz_f32(xf)
    mx = jnp.max(jnp.abs(xf), axis=-1) if mx_global is None else mx_global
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
    y = OZ.oz_scale_pow2_7_minus_e(xf, e[..., None])
    sl = []
    for r in range(s):
        q = jnp.trunc(y)
        sl.append(q.astype(jnp.int8))
        if r + 1 < s:
            y = (y - q) * jnp.float32(128.0)
    return tuple(sl), e


def slice_moe_w_oz_ekn_jax(
    w_ekn: jax.Array,
    sw: int,
    mx_global: jax.Array | None = None,
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """Pre-slice [E, K, N] bf16 expert weights into sw [E, K, N] int8 + pew [E, N] f32.

    Args:
        w_ekn: Expert weight tensor `[E, K, N]` (already transposed to K-first).
        sw: Number of weight int8 slices (1 = canonical W8, 2/3 = Ozaki).
        mx_global: Optional `[E, N]` fp32 global amax over K (for TP-sharded w2).
    """
    wf = OZ.ftz_bf16(w_ekn.astype(jnp.bfloat16)).astype(jnp.float32)
    mx = jnp.max(jnp.abs(wf), axis=1) if mx_global is None else mx_global  # [E, N]
    if sw == 1:
        is_zero = mx == jnp.float32(0.0)
        mx_s = jnp.where(is_zero, jnp.float32(127.0), mx)
        s_w = mx_s * jnp.float32(PO.INV_127_F32)
        inv_sw = OZ.sw_recip(s_w)
        q_i = jnp.clip(
            jnp.rint(wf * inv_sw[:, None, :]),
            jnp.float32(-127.0),
            jnp.float32(127.0),
        ).astype(jnp.int8)
        s_w = jnp.where(is_zero, jnp.float32(1.0), s_w)
        return (q_i,), s_w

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
    y = OZ.oz_scale_pow2_7_minus_e(wf, ew[:, None, :])
    sl = []
    for r in range(sw):
        q = jnp.trunc(y)
        sl.append(q.astype(jnp.int8))
        if r + 1 < sw:
            y = (y - q) * jnp.float32(128.0)
    pew = OZ.pow2_f32(ew - jnp.int32(7))
    return tuple(sl), pew


# ==================== Canonical Bit-Key Stable Top-K Router ==================


def ozaki_bitkey_router_topk_jax(
    router_logits: jax.Array,
    topk: int,
    *,
    renormalize: bool = False,
    scoring_func: str = "softmax",
    e_score_correction_bias: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact power-of-2 binary-tree softmax + signed-int32 bit-key stable top-k.

    Matches P19/P61 `bitkey_router_topk64_jax` bit-for-bit on E=64 (OLMoE) and
    generalizes cleanly to any E (e.g. E=128 Qwen3-30B-A3B, E=256 Qwen3.5-35B-A3B),
    with optional biased routing (`e_score_correction_bias` added to selection
    scores while `topk_weights` are gathered from unbiased `probs`). Lowest expert
    ID deterministically wins ties.

    Returns:
        (topk_weights [M, topk] float32, topk_ids [M, topk] int32)
    """
    lg = router_logits.astype(jnp.float32)
    num_experts = lg.shape[-1]

    if scoring_func == "softmax":
        mx = jnp.max(lg, axis=-1, keepdims=True)
        e = OZ.sw_exp(lg - mx)
        levels = (num_experts - 1).bit_length()
        e_pow2 = 1 << levels
        if e_pow2 != num_experts:
            e_pad = jnp.concatenate(
                [e, jnp.zeros((*e.shape[:-1], e_pow2 - num_experts), jnp.float32)],
                axis=-1,
            )
        else:
            e_pad = e
        sm = OZ.tree_sum_pow2(e_pad, levels)  # [M, 1]
        probs = OZ.ftz_f32(e * OZ.sw_recip(sm))
    elif scoring_func == "sigmoid":
        probs = OZ.ftz_f32(OZ.sw_sigmoid(lg))
    else:
        raise ValueError(
            f"Unsupported Zero-TIM MoE scoring_func={scoring_func!r}; "
            "expected 'softmax' or 'sigmoid'."
        )

    if e_score_correction_bias is not None:
        bias_f = OZ.ftz_f32(e_score_correction_bias.astype(jnp.float32))
        scores_for_choice = OZ.ftz_f32(probs + bias_f[None, :])
    else:
        scores_for_choice = probs

    safe_p = jnp.where(
        jnp.isnan(scores_for_choice), jnp.float32(-jnp.inf), scores_for_choice
    )
    bits = lax.bitcast_convert_type(safe_p, jnp.int32)
    cur_keys = jnp.where(
        bits < jnp.int32(0), jnp.bitwise_xor(bits, jnp.int32(0x7FFFFFFF)), bits
    )
    sentinel = jnp.int32(-2147483648)
    iota = jnp.arange(num_experts, dtype=jnp.int32)[None, :]

    sel_ids = []
    sel_vals = []
    for _ in range(topk):
        max_k = jnp.max(cur_keys, axis=-1, keepdims=True)
        idx = jnp.min(
            jnp.where(cur_keys == max_k, iota, jnp.int32(num_experts)), axis=-1
        )
        val = jnp.take_along_axis(probs, idx[:, None], axis=-1)[:, 0]
        sel_ids.append(idx)
        sel_vals.append(val)
        cur_keys = jnp.where(iota == idx[:, None], sentinel, cur_keys)

    topk_ids = jnp.stack(sel_ids, axis=-1).astype(jnp.int32)
    topk_weights = jnp.stack(sel_vals, axis=-1).astype(jnp.float32)

    if renormalize:
        k_levels = (topk - 1).bit_length()
        k_pow2 = 1 << k_levels
        if k_pow2 != topk:
            w_pad = jnp.concatenate(
                [
                    topk_weights,
                    jnp.zeros((*topk_weights.shape[:-1], k_pow2 - topk), jnp.float32),
                ],
                axis=-1,
            )
        else:
            w_pad = topk_weights
        w_sum = OZ.tree_sum_pow2(w_pad, k_levels)
        w_sum = jnp.maximum(w_sum, jnp.float32(1e-20))
        topk_weights = OZ.ftz_f32(topk_weights * OZ.sw_recip(w_sum))

    return topk_weights, topk_ids


# ==================== Megablox Group Tile Metadata ===========================


def make_group_metadata(
    group_sizes: jax.Array, m: int, tm: int
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], jax.Array]:
    """Megablox-style group tile schedule (requires tiles_m = m // tm >= 2)."""
    assert m % tm == 0 and (m // tm) >= 2, (
        f"m={m}, tm={tm} must satisfy tiles_m >= 2"
    )
    num_groups = group_sizes.shape[0]
    tiles_m = m // tm

    group_ends = jnp.cumsum(group_sizes)
    group_offsets = jnp.concatenate([jnp.zeros(1, dtype=jnp.int32), group_ends])
    group_starts = jnp.concatenate(
        [jnp.zeros(1, dtype=jnp.int32), group_ends[:-1]]
    )

    rounded_group_ends = ((group_ends + tm - 1) // tm * tm).astype(jnp.int32)
    rounded_group_starts = (group_starts // tm) * tm
    rounded_group_sizes = jnp.where(
        group_sizes == 0, 0, rounded_group_ends - rounded_group_starts
    )
    group_tiles = rounded_group_sizes // tm

    total_len = tiles_m + num_groups - 1
    group_ids = jnp.repeat(
        jnp.arange(num_groups, dtype=jnp.int32),
        group_tiles,
        total_repeat_length=total_len,
    )

    partial_tile_mask = jnp.logical_or(
        (group_offsets[:-1] % tm) == 0, group_sizes == 0
    )
    partial_tile_ids = jnp.where(
        partial_tile_mask, tiles_m, group_offsets[:-1] // tm
    )
    tile_visits = (
        jnp.histogram(partial_tile_ids, bins=tiles_m, range=(0, tiles_m - 1))[0]
        + 1
    )
    m_tile_ids = jnp.repeat(
        jnp.arange(tiles_m, dtype=jnp.int32),
        tile_visits.astype(jnp.int32),
        total_repeat_length=total_len,
    )
    num_active_tiles = group_tiles.sum()
    return (group_offsets, group_ids, m_tile_ids), num_active_tiles


def _pick_gmm_tm(m_orig: int) -> int:
    if m_orig <= 64:
        return 16
    if m_orig <= 256:
        return 32
    if m_orig <= 1024:
        return 64
    return 128


# ==================== Mosaic Pallas Grouped Ozaki GEMM =======================


def pallas_oz_gmm(
    a_sl: tuple[jax.Array, ...],
    pea_1d: jax.Array,
    w_sl_ekn: tuple[jax.Array, ...],
    peb_en: jax.Array,
    group_sizes: jax.Array,
    *,
    sa: int,
    sw: int,
    mo: int,
    tm: int | None = None,
    out_bf16: bool = False,
    bias_en: jax.Array | None = None,
) -> jax.Array:
    """Fused Mosaic Pallas Grouped Ozaki int8 GEMM (zero int32 HBM, bk <= 1024).

    Args:
        a_sl: Tuple of `sa` activation int8 slices `[M_orig, K]`.
        pea_1d: Activation scale `2^(ea - 7)` `[M_orig]` float32.
        w_sl_ekn: Tuple of `sw` expert weight int8 slices `[E, K, N]`.
        peb_en: Weight scale `[E, N]` float32.
        group_sizes: `[E]` int32 token counts per expert (`sum <= M_orig`).
        bias_en: Optional per-expert FP32/BF16 output bias `[E, N]`.
    """
    m_orig, k_orig = a_sl[0].shape
    e_cnt, kw, n_orig = w_sl_ekn[0].shape
    assert kw == k_orig and group_sizes.shape == (e_cnt,)
    k_pad = ((k_orig + 127) // 128) * 128
    n_pad = ((n_orig + 127) // 128) * 128
    tk = PO._pick_bk(k_pad)
    tn = PO._pick_bn(n_pad)
    tm_val = _pick_gmm_tm(m_orig) if tm is None else tm

    # Guard tiles_m >= 2 so make_group_metadata's histogram is always valid.
    m_min = max(m_orig, 2 * tm_val)
    m_pad_tot = ((m_min + tm_val - 1) // tm_val) * tm_val
    pad_m = m_pad_tot - m_orig
    pad_k = k_pad - k_orig
    pad_n = n_pad - n_orig

    pea_m128 = jnp.broadcast_to(pea_1d[:, None], (m_orig, 128))
    if pad_m > 0 or pad_k > 0:
        a_sl_pad = tuple(
            jnp.pad(s, ((0, pad_m), (0, pad_k))) for s in a_sl[:sa]
        )
    else:
        a_sl_pad = a_sl[:sa]
    if pad_m > 0:
        pea_m128 = jnp.pad(pea_m128, ((0, pad_m), (0, 0)), constant_values=1.0)

    if pad_k > 0 or pad_n > 0:
        w_sl_pad = tuple(
            jnp.pad(w, ((0, 0), (0, pad_k), (0, pad_n))) for w in w_sl_ekn[:sw]
        )
    else:
        w_sl_pad = w_sl_ekn[:sw]
    peb_pad = jnp.pad(peb_en, ((0, 0), (0, pad_n))) if pad_n > 0 else peb_en
    peb_e8n = jnp.broadcast_to(peb_pad[:, None, :], (e_cnt, 8, n_pad))

    has_bias = bias_en is not None
    if has_bias:
        b_f = OZ.ftz_f32(bias_en.astype(jnp.float32))
        b_pad = jnp.pad(b_f, ((0, 0), (0, pad_n))) if pad_n > 0 else b_f
        bias_e8n = jnp.broadcast_to(b_pad[:, None, :], (e_cnt, 8, n_pad))
    else:
        bias_e8n = None

    tiles_k = k_pad // tk
    tiles_n = n_pad // tn
    group_metadata, num_active_tiles = make_group_metadata(
        group_sizes, m_pad_tot, tm_val
    )
    out_dtype = jnp.bfloat16 if out_bf16 else jnp.float32

    def _run_pallas(_):
        def kernel(group_metadata_ref, *refs):
            group_offsets, group_ids, m_tile_ids = group_metadata_ref
            idx = 0
            a_refs = refs[idx : idx + sa]
            idx += sa
            pea_ref = refs[idx]
            idx += 1
            w_refs = refs[idx : idx + sw]
            idx += sw
            peb_ref = refs[idx]
            idx += 1
            bias_ref = refs[idx] if has_bias else None
            if has_bias:
                idx += 1
            o_ref = refs[idx]
            idx += 1
            g_scs = refs[idx : idx + mo + 1]

            grid_id = pl.program_id(1)
            k_i = pl.program_id(2)

            @pl.when(k_i == 0)
            def _zero_acc():
                z = jnp.zeros((tm_val, tn), dtype=jnp.int32)
                for t in range(mo + 1):
                    g_scs[t][...] = z

            a_tiles = [ar[...] for ar in a_refs]
            w_tiles = [wr[...] for wr in w_refs]
            for t in range(mo + 1):
                for i in range(sa):
                    j = t - i
                    if 0 <= j < sw:
                        d = PO._dot_i8_k_checked(a_tiles[i], w_tiles[j])
                        g_scs[t][...] = g_scs[t][...] + d

            @pl.when(k_i == tiles_k - 1)
            def _epilogue():
                acc = None
                for t in range(mo + 1):
                    if any(0 <= (t - i) < sw for i in range(sa)):
                        gt_f = g_scs[t][...].astype(jnp.float32)
                        term = (
                            gt_f * jnp.float32(2.0 ** (-7 * t))
                            if t > 0
                            else gt_f
                        )
                        acc = term if acc is None else (acc + term)
                y = PO._mosaic_ftz_f32(
                    PO._mosaic_ftz_f32(acc * pea_ref[:, 0:1]) * peb_ref[0:1, :]
                )
                if bias_ref is not None:
                    y = PO._mosaic_ftz_f32(y + bias_ref[0:1, :])
                if out_bf16:
                    y = PO._mosaic_ftz_f32(
                        y.astype(jnp.bfloat16).astype(jnp.float32)
                    )

                group_id = group_ids[grid_id]
                group_start = group_offsets[group_id]
                group_end = group_offsets[group_id + 1]
                m_base = m_tile_ids[grid_id] * tm_val
                row_idx = lax.broadcasted_iota(jnp.int32, (tm_val, tn), 0) + m_base
                store_mask = jnp.logical_and(
                    row_idx >= group_start, row_idx < group_end
                )

                prev_grid_id = jnp.where(grid_id > 0, grid_id - 1, jnp.int32(0))
                first_visit = jnp.logical_or(
                    grid_id == 0,
                    m_tile_ids[grid_id] != m_tile_ids[prev_grid_id],
                )
                prev_out = jnp.where(
                    first_visit,
                    jnp.zeros((tm_val, tn), dtype=jnp.float32),
                    o_ref[...].astype(jnp.float32),
                )
                o_ref[...] = jax.lax.select(store_mask, y, prev_out).astype(
                    out_dtype
                )

        def a_idx(n_i, grid_id, k_i, gm):
            del n_i
            return gm[2][grid_id], k_i

        def pea_idx(n_i, grid_id, k_i, gm):
            del n_i, k_i
            return gm[2][grid_id], 0

        def w_idx(n_i, grid_id, k_i, gm):
            return gm[1][grid_id], k_i, n_i

        def peb_idx(n_i, grid_id, k_i, gm):
            del k_i
            return gm[1][grid_id], 0, n_i

        def o_idx(n_i, grid_id, k_i, gm):
            del k_i
            return gm[2][grid_id], n_i

        in_specs = (
            [pl.BlockSpec((tm_val, tk), a_idx) for _ in range(sa)]
            + [pl.BlockSpec((tm_val, 128), pea_idx)]
            + [pl.BlockSpec((None, tk, tn), w_idx) for _ in range(sw)]
            + [pl.BlockSpec((None, 8, tn), peb_idx)]
        )
        call_args = [
            group_metadata,
            *(lax.optimization_barrier(s) for s in a_sl_pad),
            lax.optimization_barrier(pea_m128),
            *w_sl_pad,
            peb_e8n,
        ]
        if has_bias:
            in_specs.append(pl.BlockSpec((None, 8, tn), peb_idx))
            call_args.append(bias_e8n)
        scratch_shapes = [pltpu.VMEM((tm_val, tn), jnp.int32) for _ in range(mo + 1)]
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((m_pad_tot, n_pad), out_dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=in_specs,
                out_specs=pl.BlockSpec((tm_val, tn), o_idx),
                grid=(tiles_n, num_active_tiles, tiles_k),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary", "arbitrary"),
                vmem_limit_bytes=VMEM_LIMIT_BYTES,
            ),
        )(*call_args)

    out = lax.cond(
        num_active_tiles > 0,
        _run_pallas,
        lambda _: jnp.zeros((m_pad_tot, n_pad), dtype=out_dtype),
        None,
    )
    return out[:m_orig, :n_orig] if (pad_m > 0 or pad_n > 0) else out


def pallas_oz_gmm_row_raw(
    a_sl: tuple[jax.Array, ...],
    w_sl_ekn: tuple[jax.Array, ...],
    group_sizes: jax.Array,
    *,
    sa: int,
    sw: int,
    mo: int,
    tm: int | None = None,
) -> jax.Array:
    """Fused Mosaic Pallas Grouped Ozaki GEMM returning raw int32 `[mo+1, M_orig, N]`.

    Used for TP > 1 RowParallel MoE down-projection (`w2`) where local int32
    partials are summed exactly via `AllReduce(SUM, int32)` before the FP32
    epilogue.
    """
    m_orig, k_orig = a_sl[0].shape
    e_cnt, kw, n_orig = w_sl_ekn[0].shape
    assert kw == k_orig and group_sizes.shape == (e_cnt,)
    k_pad = ((k_orig + 127) // 128) * 128
    n_pad = ((n_orig + 127) // 128) * 128
    tk = PO._pick_bk(k_pad)
    tn = PO._pick_bn(n_pad)
    tm_val = _pick_gmm_tm(m_orig) if tm is None else tm

    m_min = max(m_orig, 2 * tm_val)
    m_pad_tot = ((m_min + tm_val - 1) // tm_val) * tm_val
    pad_m = m_pad_tot - m_orig
    pad_k = k_pad - k_orig
    pad_n = n_pad - n_orig

    if pad_m > 0 or pad_k > 0:
        a_sl_pad = tuple(
            jnp.pad(s, ((0, pad_m), (0, pad_k))) for s in a_sl[:sa]
        )
    else:
        a_sl_pad = a_sl[:sa]
    if pad_k > 0 or pad_n > 0:
        w_sl_pad = tuple(
            jnp.pad(w, ((0, 0), (0, pad_k), (0, pad_n))) for w in w_sl_ekn[:sw]
        )
    else:
        w_sl_pad = w_sl_ekn[:sw]

    tiles_k = k_pad // tk
    tiles_n = n_pad // tn
    n_terms = mo + 1
    group_metadata, num_active_tiles = make_group_metadata(
        group_sizes, m_pad_tot, tm_val
    )

    def _run_pallas(_):
        def kernel(group_metadata_ref, *refs):
            group_offsets, group_ids, m_tile_ids = group_metadata_ref
            idx = 0
            a_refs = refs[idx : idx + sa]
            idx += sa
            w_refs = refs[idx : idx + sw]
            idx += sw
            o_refs = refs[idx : idx + n_terms]
            idx += n_terms
            g_scs = refs[idx : idx + n_terms]

            grid_id = pl.program_id(1)
            k_i = pl.program_id(2)

            @pl.when(k_i == 0)
            def _zero_acc():
                z = jnp.zeros((tm_val, tn), dtype=jnp.int32)
                for t in range(n_terms):
                    g_scs[t][...] = z

            a_tiles = [ar[...] for ar in a_refs]
            w_tiles = [wr[...] for wr in w_refs]
            for t in range(n_terms):
                for i in range(sa):
                    j = t - i
                    if 0 <= j < sw:
                        d = PO._dot_i8_k_checked(a_tiles[i], w_tiles[j])
                        g_scs[t][...] = g_scs[t][...] + d

            @pl.when(k_i == tiles_k - 1)
            def _store():
                group_id = group_ids[grid_id]
                group_start = group_offsets[group_id]
                group_end = group_offsets[group_id + 1]
                m_base = m_tile_ids[grid_id] * tm_val
                row_idx = lax.broadcasted_iota(jnp.int32, (tm_val, tn), 0) + m_base
                store_mask = jnp.logical_and(
                    row_idx >= group_start, row_idx < group_end
                )
                prev_grid_id = jnp.where(grid_id > 0, grid_id - 1, jnp.int32(0))
                first_visit = jnp.logical_or(
                    grid_id == 0,
                    m_tile_ids[grid_id] != m_tile_ids[prev_grid_id],
                )
                for t in range(n_terms):
                    prev_o = jnp.where(
                        first_visit,
                        jnp.zeros((tm_val, tn), dtype=jnp.int32),
                        o_refs[t][...],
                    )
                    o_refs[t][...] = jax.lax.select(
                        store_mask, g_scs[t][...], prev_o
                    )

        def a_idx(n_i, grid_id, k_i, gm):
            del n_i
            return gm[2][grid_id], k_i

        def w_idx(n_i, grid_id, k_i, gm):
            return gm[1][grid_id], k_i, n_i

        def o_idx(n_i, grid_id, k_i, gm):
            del k_i
            return gm[2][grid_id], n_i

        in_specs = [pl.BlockSpec((tm_val, tk), a_idx) for _ in range(sa)] + [
            pl.BlockSpec((None, tk, tn), w_idx) for _ in range(sw)
        ]
        out_specs = [pl.BlockSpec((tm_val, tn), o_idx) for _ in range(n_terms)]
        out_shapes = [
            jax.ShapeDtypeStruct((m_pad_tot, n_pad), jnp.int32)
            for _ in range(n_terms)
        ]
        scratch_shapes = [
            pltpu.VMEM((tm_val, tn), jnp.int32) for _ in range(n_terms)
        ]
        outs = pl.pallas_call(
            kernel,
            out_shape=out_shapes,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=in_specs,
                out_specs=out_specs,
                grid=(tiles_n, num_active_tiles, tiles_k),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary", "arbitrary"),
                vmem_limit_bytes=VMEM_LIMIT_BYTES,
            ),
        )(
            group_metadata,
            *(lax.optimization_barrier(s) for s in a_sl_pad),
            *w_sl_pad,
        )
        return jnp.stack(outs, axis=0)

    g_cat = lax.cond(
        num_active_tiles > 0,
        _run_pallas,
        lambda _: jnp.zeros((n_terms, m_pad_tot, n_pad), dtype=jnp.int32),
        None,
    )
    return g_cat[:, :m_orig, :n_orig] if (pad_m > 0 or pad_n > 0) else g_cat


# ==================== Pure-JAX Reference (CPU / XLA Fallback) ================


def _ragged_dot_i8_exact(
    a_mk: jax.Array, w_ekn: jax.Array, group_sizes: jax.Array
) -> jax.Array:
    """Ironwood-exact int8->int32 lax.ragged_dot (k_split <= 1024 + barrier)."""
    k = a_mk.shape[1]
    if k <= IRONWOOD_MAX_INT8_K:
        return lax.optimization_barrier(
            lax.ragged_dot(
                a_mk, w_ekn, group_sizes, preferred_element_type=jnp.int32
            )
        )
    acc = lax.optimization_barrier(
        lax.ragged_dot(
            a_mk[:, :IRONWOOD_MAX_INT8_K],
            w_ekn[:, :IRONWOOD_MAX_INT8_K, :],
            group_sizes,
            preferred_element_type=jnp.int32,
        )
    )
    for k0 in range(IRONWOOD_MAX_INT8_K, k, IRONWOOD_MAX_INT8_K):
        k1 = min(k, k0 + IRONWOOD_MAX_INT8_K)
        part = lax.optimization_barrier(
            lax.ragged_dot(
                a_mk[:, k0:k1],
                w_ekn[:, k0:k1, :],
                group_sizes,
                preferred_element_type=jnp.int32,
            )
        )
        acc = lax.optimization_barrier(acc + part)
    return acc


def oz_ragged_dot_row_raw_ref(
    a_sl: tuple[jax.Array, ...],
    w_sl_ekn: tuple[jax.Array, ...],
    group_sizes: jax.Array,
    *,
    sa: int,
    sw: int,
    mo: int,
) -> jax.Array:
    """Pure-JAX reference returning raw int32 `[mo+1, M, N]` partials."""
    m = a_sl[0].shape[0]
    n = w_sl_ekn[0].shape[2]
    terms = []
    for t in range(mo + 1):
        gt = None
        for i in range(sa):
            j = t - i
            if 0 <= j < sw:
                d = _ragged_dot_i8_exact(a_sl[i], w_sl_ekn[j], group_sizes)
                gt = d if gt is None else lax.optimization_barrier(gt + d)
        if gt is None:
            gt = jnp.zeros((m, n), dtype=jnp.int32)
        terms.append(gt)
    return jnp.stack(terms, axis=0)


def oz_gmm_epilogue_f32(
    g_cat: jax.Array,
    eh: jax.Array,
    pew_en: jax.Array,
    sorted_eids: jax.Array,
    *,
    out_bf16: bool = False,
    bias_en: jax.Array | None = None,
) -> jax.Array:
    """Canonical FP32 epilogue for grouped Ozaki raw int32 partials."""
    n_terms = g_cat.shape[0]
    acc = g_cat[0].astype(jnp.float32)
    for t in range(1, n_terms):
        term = lax.optimization_barrier(
            g_cat[t].astype(jnp.float32) * jnp.float32(2.0 ** (-7 * t))
        )
        acc = acc + term
    pea = OZ.pow2_f32(eh - jnp.int32(7))[:, None]
    pew = pew_en[sorted_eids]
    y = OZ.ftz_f32(OZ.ftz_f32(acc * pea) * pew)
    if bias_en is not None:
        b = OZ.ftz_f32(bias_en.astype(jnp.float32))[sorted_eids]
        y = OZ.ftz_f32(y + b)
    return OZ.ftz_bf16(y.astype(jnp.bfloat16)) if out_bf16 else y


def oz_ragged_dot_gmm_ref(
    a_sl: tuple[jax.Array, ...],
    ea: jax.Array,
    w_sl_ekn: tuple[jax.Array, ...],
    pew_en: jax.Array,
    sorted_eids: jax.Array,
    group_sizes: jax.Array,
    *,
    sa: int,
    sw: int,
    mo: int,
    out_bf16: bool = False,
    bias_en: jax.Array | None = None,
) -> jax.Array:
    """Pure-JAX Ironwood-exact Ozaki GMM reference (0-ULP == pallas_oz_gmm)."""
    g_cat = oz_ragged_dot_row_raw_ref(
        a_sl, w_sl_ekn, group_sizes, sa=sa, sw=sw, mo=mo
    )
    return oz_gmm_epilogue_f32(
        g_cat, ea, pew_en, sorted_eids, out_bf16=out_bf16, bias_en=bias_en
    )


# ==================== Exact Binary-Tree Expert Combine =======================


def canon_moe_combine_f32(
    ye_slots_f32: jax.Array, topk_weights_f32: jax.Array
) -> jax.Array:
    """Exact fixed-slot binary-tree weighted expert combine -> `[M, H]` fp32.

    Matches `p19_tpu_sampler.py:canon_moe_combine8_res_jax` for topk=8 (3-level
    binary tree) and generalizes via zero-padding to any topk. Returns FP32 so
    the next layer's `add_rms_norm_sw` sums `x_mid + moe` in FP32 before a
    single BF16 cast.
    """
    wy = OZ.ftz_f32(ye_slots_f32 * topk_weights_f32[:, :, None])  # [M, K, H]
    k = wy.shape[1]
    levels = (k - 1).bit_length()
    k_pow2 = 1 << levels
    if k_pow2 != k:
        wy = jnp.concatenate(
            [wy, jnp.zeros((wy.shape[0], k_pow2 - k, wy.shape[2]), jnp.float32)],
            axis=1,
        )
    s = wy
    for _ in range(levels):
        h = s.shape[1] // 2
        s = s[:, :h, :] + s[:, h:, :]
    return OZ.ftz_f32(s[:, 0, :])


# ==================== Fixed-Point EP Pre-Combine (0-ULP) =====================


def _fixed_combine_q_bits(topk: int) -> int:
    """Fractional bits relative to 2^e_raw guaranteeing |sum_k q_k| <= 2^30.

    Each weighted slot satisfies |wy| < 2^(e_raw + 1), so scaling by
    2^(q_bits - e_raw) yields |q_slot| <= 2^(q_bits + 1), and summing at most
    `topk <= 2^ceil_log2` slots yields |q_sum| <= 2^(q_bits + 1 + ceil_log2)
    <= 2^30 < INT32_MAX (zero int32 overflow across all EP splits).
    """
    ceil_log2 = max(1, (int(topk) - 1).bit_length())
    return 29 - ceil_log2


def _two_step_pow2_scale(x: jax.Array, shift_i32: jax.Array) -> jax.Array:
    """Multiply `x` by `2**shift_i32` without intermediate overflow/FTZ.

    Splitting `shift` in `[-152, +152]` into `s1 = shift >> 1` and
    `s2 = shift - s1` keeps both exponents inside `[-76, +76]`, strictly within
    normal IEEE-754 float32 power-of-2 range even for `e_raw = -126` rows.
    """
    s1 = jnp.right_shift(shift_i32, jnp.int32(1))
    s2 = shift_i32 - s1
    return (x * OZ.pow2_f32(s1)) * OZ.pow2_f32(s2)


def _decode_fixed_scale(
    scale_global: jax.Array, *, q_bits: int, per_channel: bool
) -> tuple[jax.Array, jax.Array]:
    """Decode `AllReduce(MAX)` scale into `(nz_mask, shift_i32)`."""
    if per_channel:
        e_biased = scale_global.astype(jnp.int32)
    else:
        bits = lax.bitcast_convert_type(scale_global.astype(jnp.float32), jnp.int32)
        e_biased = jnp.bitwise_and(
            jnp.right_shift(bits, jnp.int32(23)), jnp.int32(0xFF)
        )
    nz = e_biased > jnp.int32(0)
    e_raw = jnp.where(nz, e_biased - jnp.int32(127), jnp.int32(0))
    shift = jnp.where(nz, jnp.int32(q_bits) - e_raw, jnp.int32(0))
    return nz, shift


def fixed_moe_ep_local_scale_f32(
    ye_slots_i32: jax.Array,
    topk_weights_f32: jax.Array,
    *,
    per_channel: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """EP fixed-point combine stage 1: weight local slots + local scale max.

    Returns `(wy_local [M, K, H] f32, scale_local)` where `scale_local` is
    `[M]` float32 (`per_channel=False`) or `[M, H]` bfloat16 biased IEEE
    exponents `0..255` (`per_channel=True`; every integer in `[0, 255]` is
    represented exactly in bfloat16 for portable reduction).
    """
    ye_f32 = lax.bitcast_convert_type(ye_slots_i32, jnp.float32)
    wy = OZ.ftz_f32(ye_f32 * topk_weights_f32[:, :, None])
    if per_channel:
        amax = jnp.max(jnp.abs(wy), axis=1)  # [M, H]
        eb = jnp.bitwise_and(
            jnp.right_shift(lax.bitcast_convert_type(amax, jnp.int32), jnp.int32(23)),
            jnp.int32(0xFF),
        )
        return wy, eb.astype(jnp.bfloat16)
    return wy, jnp.max(jnp.abs(wy), axis=(1, 2))


def fixed_moe_ep_quantize_local_i32(
    wy_local_f32: jax.Array,
    scale_global: jax.Array,
    *,
    per_channel: bool = False,
) -> jax.Array:
    """EP fixed-point combine stage 2: quantize & pre-sum local slots -> `[M, H]` int32."""
    topk = wy_local_f32.shape[1]
    q_bits = _fixed_combine_q_bits(topk)
    nz, shift = _decode_fixed_scale(
        scale_global, q_bits=q_bits, per_channel=per_channel
    )
    shift_3d = shift[:, None, :] if per_channel else shift[:, None, None]
    nz_3d = nz[:, None, :] if per_channel else nz[:, None, None]
    scaled = _two_step_pow2_scale(wy_local_f32, shift_3d)
    q_slots = jnp.where(nz_3d, jnp.rint(scaled).astype(jnp.int32), jnp.int32(0))
    return jnp.sum(q_slots, axis=1, dtype=jnp.int32)


def fixed_moe_ep_dequant_f32(
    q_global_i32: jax.Array,
    scale_global: jax.Array,
    *,
    topk: int,
    per_channel: bool = False,
) -> jax.Array:
    """EP fixed-point combine stage 3: dequantize summed `[M, H]` int32 -> `[M, H]` f32."""
    q_bits = _fixed_combine_q_bits(topk)
    nz, shift = _decode_fixed_scale(
        scale_global, q_bits=q_bits, per_channel=per_channel
    )
    shift_2d = shift if per_channel else shift[:, None]
    nz_2d = nz if per_channel else nz[:, None]
    out = _two_step_pow2_scale(q_global_i32.astype(jnp.float32), -shift_2d)
    return jnp.where(nz_2d, OZ.ftz_f32(out), jnp.float32(0.0))


def canon_moe_combine_fixed_f32(
    ye_slots_f32: jax.Array,
    topk_weights_f32: jax.Array,
    *,
    per_channel: bool = False,
) -> jax.Array:
    """Single-rank fixed-point MoE combine (0-ULP identical to EP>1 fixed combine)."""
    ye_i32 = lax.bitcast_convert_type(OZ.ftz_f32(ye_slots_f32), jnp.int32)
    wy, scale = fixed_moe_ep_local_scale_f32(
        ye_i32, topk_weights_f32, per_channel=per_channel
    )
    q_sum = fixed_moe_ep_quantize_local_i32(wy, scale, per_channel=per_channel)
    return fixed_moe_ep_dequant_f32(
        q_sum, scale, topk=ye_slots_f32.shape[1], per_channel=per_channel
    )


def _dispatch_moe_combine_f32(
    ye_slots_f32: jax.Array,
    topk_weights_f32: jax.Array,
    *,
    fixed_combine: str = "0",
) -> jax.Array:
    if fixed_combine == "0":
        return canon_moe_combine_f32(ye_slots_f32, topk_weights_f32)
    if fixed_combine in ("1", "2"):
        return canon_moe_combine_fixed_f32(
            ye_slots_f32, topk_weights_f32, per_channel=(fixed_combine == "2")
        )
    raise ValueError(f"Unknown fixed_combine={fixed_combine!r}")


# ==================== End-to-End MoE Forward Building Blocks =================


def ozaki_moe_forward_tp1(
    x_bf16: jax.Array,
    topk_weights_f32: jax.Array,
    topk_ids_i32: jax.Array,
    w13_sl: tuple[jax.Array, ...],
    w13_pew: jax.Array,
    w2_sl: tuple[jax.Array, ...],
    w2_pew: jax.Array,
    *,
    lin_cfg: tuple[int, int, int],
    down_cfg: tuple[int, int, int],
    use_pallas: bool = True,
    w13_bias: jax.Array | None = None,
    w2_bias: jax.Array | None = None,
    pallas_silu: bool = False,
    fixed_combine: str = "0",
) -> jax.Array:
    """Fused TP=1 non-EP Zero-TIM MoE forward returning `[M, H]` float32."""
    m = x_bf16.shape[0]
    topk = topk_ids_i32.shape[1]
    num_experts = w13_sl[0].shape[0]
    sa_lin, sw_lin, mo_lin = lin_cfg
    sa_dn, sw_dn, mo_dn = down_cfg

    flat_e = topk_ids_i32.reshape(-1)
    order = jnp.argsort(flat_e, stable=True).astype(jnp.int32)
    sorted_e = flat_e[order]
    group_sizes = jnp.bincount(sorted_e, length=num_experts).astype(jnp.int32)
    tok_idx = (order // jnp.int32(topk)).astype(jnp.int32)

    a_h, eh = _oz_slice_last_var(
        OZ.ftz_bf16(x_bf16).astype(jnp.float32), sa_lin
    )
    a_gu_sorted = tuple(a_h[r][tok_idx] for r in range(sa_lin))
    eh_gu_sorted = eh[tok_idx]

    if use_pallas:
        pea_gu = OZ.pow2_f32(eh_gu_sorted - jnp.int32(7))
        gu_sorted = pallas_oz_gmm(
            a_gu_sorted,
            pea_gu,
            w13_sl,
            w13_pew,
            group_sizes,
            sa=sa_lin,
            sw=sw_lin,
            mo=mo_lin,
            out_bf16=True,
            bias_en=w13_bias,
        )
    else:
        gu_sorted = oz_ragged_dot_gmm_ref(
            a_gu_sorted,
            eh_gu_sorted,
            w13_sl,
            w13_pew,
            sorted_e,
            group_sizes,
            sa=sa_lin,
            sw=sw_lin,
            mo=mo_lin,
            out_bf16=True,
            bias_en=w13_bias,
        )

    act_sorted = PO.silu_mul_sw_dispatch(gu_sorted, use_pallas=pallas_silu)
    a_dn_sorted, eh_dn_sorted = _oz_slice_last_var(
        OZ.ftz_bf16(act_sorted).astype(jnp.float32), sa_dn
    )

    if use_pallas:
        pea_dn = OZ.pow2_f32(eh_dn_sorted - jnp.int32(7))
        ye_sorted = pallas_oz_gmm(
            a_dn_sorted,
            pea_dn,
            w2_sl,
            w2_pew,
            group_sizes,
            sa=sa_dn,
            sw=sw_dn,
            mo=mo_dn,
            out_bf16=False,
            bias_en=w2_bias,
        )
    else:
        ye_sorted = oz_ragged_dot_gmm_ref(
            a_dn_sorted,
            eh_dn_sorted,
            w2_sl,
            w2_pew,
            sorted_e,
            group_sizes,
            sa=sa_dn,
            sw=sw_dn,
            mo=mo_dn,
            out_bf16=False,
            bias_en=w2_bias,
        )

    ye_slots = (
        jnp.empty_like(ye_sorted)
        .at[order]
        .set(ye_sorted)
        .reshape(m, topk, ye_sorted.shape[-1])
    )
    return _dispatch_moe_combine_f32(
        ye_slots, topk_weights_f32, fixed_combine=fixed_combine
    )


def ozaki_moe_w13_act_tp(
    x_bf16: jax.Array,
    topk_ids_i32: jax.Array,
    w13_sl: tuple[jax.Array, ...],
    w13_pew: jax.Array,
    *,
    lin_cfg: tuple[int, int, int],
    use_pallas: bool = True,
    w13_bias: jax.Array | None = None,
    pallas_silu: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """TP > 1 stage 1: w13 GMM + SwiGLU + local row amax for w2 AllReduce(MAX)."""
    topk = topk_ids_i32.shape[1]
    num_experts = w13_sl[0].shape[0]
    sa_lin, sw_lin, mo_lin = lin_cfg

    flat_e = topk_ids_i32.reshape(-1)
    order = jnp.argsort(flat_e, stable=True).astype(jnp.int32)
    sorted_e = flat_e[order]
    group_sizes = jnp.bincount(sorted_e, length=num_experts).astype(jnp.int32)
    tok_idx = (order // jnp.int32(topk)).astype(jnp.int32)

    a_h, eh = _oz_slice_last_var(
        OZ.ftz_bf16(x_bf16).astype(jnp.float32), sa_lin
    )
    a_gu_sorted = tuple(a_h[r][tok_idx] for r in range(sa_lin))
    eh_gu_sorted = eh[tok_idx]

    if use_pallas:
        pea_gu = OZ.pow2_f32(eh_gu_sorted - jnp.int32(7))
        gu_sorted = pallas_oz_gmm(
            a_gu_sorted,
            pea_gu,
            w13_sl,
            w13_pew,
            group_sizes,
            sa=sa_lin,
            sw=sw_lin,
            mo=mo_lin,
            out_bf16=True,
            bias_en=w13_bias,
        )
    else:
        gu_sorted = oz_ragged_dot_gmm_ref(
            a_gu_sorted,
            eh_gu_sorted,
            w13_sl,
            w13_pew,
            sorted_e,
            group_sizes,
            sa=sa_lin,
            sw=sw_lin,
            mo=mo_lin,
            out_bf16=True,
            bias_en=w13_bias,
        )

    act_sorted = PO.silu_mul_sw_dispatch(gu_sorted, use_pallas=pallas_silu)
    mx_act_loc = jnp.max(
        jnp.abs(OZ.ftz_bf16(act_sorted).astype(jnp.float32)), axis=-1
    )
    return act_sorted, mx_act_loc, order, sorted_e, group_sizes


def ozaki_moe_w2_raw_tp(
    act_sorted_loc: jax.Array,
    mx_act_global: jax.Array,
    w2_sl: tuple[jax.Array, ...],
    group_sizes: jax.Array,
    *,
    down_cfg: tuple[int, int, int],
    use_pallas: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """TP > 1 stage 2: slice act with global amax -> raw int32 w2 partials."""
    sa_dn, sw_dn, mo_dn = down_cfg
    a_dn_sorted, eh_dn_sorted = _oz_slice_last_var(
        OZ.ftz_bf16(act_sorted_loc).astype(jnp.float32),
        sa_dn,
        mx_global=mx_act_global,
    )
    if use_pallas:
        g_cat = pallas_oz_gmm_row_raw(
            a_dn_sorted,
            w2_sl,
            group_sizes,
            sa=sa_dn,
            sw=sw_dn,
            mo=mo_dn,
        )
    else:
        g_cat = oz_ragged_dot_row_raw_ref(
            a_dn_sorted,
            w2_sl,
            group_sizes,
            sa=sa_dn,
            sw=sw_dn,
            mo=mo_dn,
        )
    return g_cat, eh_dn_sorted


def ozaki_moe_epilogue_combine_tp(
    g_cat_global: jax.Array,
    eh_dn: jax.Array,
    w2_pew_en: jax.Array,
    sorted_e: jax.Array,
    order: jax.Array,
    topk_weights_f32: jax.Array,
    *,
    w2_bias: jax.Array | None = None,
    fixed_combine: str = "0",
) -> jax.Array:
    """TP > 1 stage 3: exact FP32 epilogue on summed int32 partials + combine."""
    m, topk = topk_weights_f32.shape
    ye_sorted = oz_gmm_epilogue_f32(
        g_cat_global,
        eh_dn,
        w2_pew_en,
        sorted_e,
        out_bf16=False,
        bias_en=w2_bias,
    )
    ye_slots = (
        jnp.empty_like(ye_sorted)
        .at[order]
        .set(ye_sorted)
        .reshape(m, topk, ye_sorted.shape[-1])
    )
    return _dispatch_moe_combine_f32(
        ye_slots, topk_weights_f32, fixed_combine=fixed_combine
    )


def ozaki_moe_forward_ep_local(
    x_bf16: jax.Array,
    topk_ids_i32: jax.Array,
    experts_start_i32: jax.Array,
    w13_sl: tuple[jax.Array, ...],
    w13_pew: jax.Array,
    w2_sl: tuple[jax.Array, ...],
    w2_pew: jax.Array,
    *,
    lin_cfg: tuple[int, int, int],
    down_cfg: tuple[int, int, int],
    use_pallas: bool = True,
    w13_bias: jax.Array | None = None,
    w2_bias: jax.Array | None = None,
    pallas_silu: bool = False,
) -> jax.Array:
    """EP stage 1: compute local experts only -> bitcast int32 `[M, topk, H]`.

    Non-local `(token, slot)` entries are strictly 0 (int32). Because experts
    are disjoint across EP ranks, `AllReduce(SUM, int32)` across EP reconstructs
    the exact TP=1 `[M, topk, H]` float32 tensor bit-for-bit before the
    binary-tree weighted combine.
    """
    m = x_bf16.shape[0]
    topk = topk_ids_i32.shape[1]
    e_loc = w13_sl[0].shape[0]
    h_dim = w2_sl[0].shape[2]
    sa_lin, sw_lin, mo_lin = lin_cfg
    sa_dn, sw_dn, mo_dn = down_cfg

    flat_e = topk_ids_i32.reshape(-1)
    local_e = flat_e - experts_start_i32
    is_local = (local_e >= jnp.int32(0)) & (local_e < jnp.int32(e_loc))
    # Map non-local slots to sentinel bucket e_loc so argsort packs all local
    # slots contiguously in [0, n_local).
    bucket_e = jnp.where(is_local, local_e, jnp.int32(e_loc))
    order = jnp.argsort(bucket_e, stable=True).astype(jnp.int32)
    sorted_bucket = bucket_e[order]
    counts = jnp.bincount(sorted_bucket, length=e_loc + 1).astype(jnp.int32)
    group_sizes = counts[:e_loc]
    n_local = jnp.sum(group_sizes)
    sorted_local_e = jnp.minimum(sorted_bucket, jnp.int32(e_loc - 1))
    tok_idx = (order // jnp.int32(topk)).astype(jnp.int32)

    a_h, eh = _oz_slice_last_var(
        OZ.ftz_bf16(x_bf16).astype(jnp.float32), sa_lin
    )
    a_gu_sorted = tuple(a_h[r][tok_idx] for r in range(sa_lin))
    eh_gu_sorted = eh[tok_idx]

    if use_pallas:
        pea_gu = OZ.pow2_f32(eh_gu_sorted - jnp.int32(7))
        gu_sorted = pallas_oz_gmm(
            a_gu_sorted,
            pea_gu,
            w13_sl,
            w13_pew,
            group_sizes,
            sa=sa_lin,
            sw=sw_lin,
            mo=mo_lin,
            out_bf16=True,
            bias_en=w13_bias,
        )
    else:
        gu_sorted = oz_ragged_dot_gmm_ref(
            a_gu_sorted,
            eh_gu_sorted,
            w13_sl,
            w13_pew,
            sorted_local_e,
            group_sizes,
            sa=sa_lin,
            sw=sw_lin,
            mo=mo_lin,
            out_bf16=True,
            bias_en=w13_bias,
        )

    act_sorted = PO.silu_mul_sw_dispatch(gu_sorted, use_pallas=pallas_silu)
    a_dn_sorted, eh_dn_sorted = _oz_slice_last_var(
        OZ.ftz_bf16(act_sorted).astype(jnp.float32), sa_dn
    )

    if use_pallas:
        pea_dn = OZ.pow2_f32(eh_dn_sorted - jnp.int32(7))
        ye_sorted = pallas_oz_gmm(
            a_dn_sorted,
            pea_dn,
            w2_sl,
            w2_pew,
            group_sizes,
            sa=sa_dn,
            sw=sw_dn,
            mo=mo_dn,
            out_bf16=False,
            bias_en=w2_bias,
        )
    else:
        ye_sorted = oz_ragged_dot_gmm_ref(
            a_dn_sorted,
            eh_dn_sorted,
            w2_sl,
            w2_pew,
            sorted_local_e,
            group_sizes,
            sa=sa_dn,
            sw=sw_dn,
            mo=mo_dn,
            out_bf16=False,
            bias_en=w2_bias,
        )

    valid_row = jnp.arange(m * topk, dtype=jnp.int32) < n_local
    ye_sorted = jnp.where(valid_row[:, None], OZ.ftz_f32(ye_sorted), jnp.float32(0.0))
    ye_slots = (
        jnp.zeros((m * topk, h_dim), dtype=jnp.float32)
        .at[order]
        .set(ye_sorted)
        .reshape(m, topk, h_dim)
    )
    # Zero non-local slots strictly as int32 0 before bitcast AllReduce(SUM).
    local_mask_3d = is_local.reshape(m, topk, 1)
    ye_i32 = lax.bitcast_convert_type(OZ.ftz_f32(ye_slots), jnp.int32)
    return jnp.where(local_mask_3d, ye_i32, jnp.int32(0))


def ozaki_moe_w13_act_ep_tp(
    x_bf16: jax.Array,
    topk_ids_i32: jax.Array,
    experts_start_i32: jax.Array,
    w13_sl: tuple[jax.Array, ...],
    w13_pew: jax.Array,
    *,
    lin_cfg: tuple[int, int, int],
    use_pallas: bool = True,
    w13_bias: jax.Array | None = None,
    pallas_silu: bool = False,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
]:
    """2D mixed TP_moe x EP stage 1: local experts w13 + SwiGLU + local amax.

    Caller AllReduces `mx_act_loc` with MAX over `moe_tp_group`, then runs
    `ozaki_moe_w2_raw_tp` -> `AllReduce(SUM, int32)` over `moe_tp_group` ->
    `ozaki_moe_epilogue_ep_tp` -> `AllReduce(SUM, int32)` over `ep_group` ->
    `ozaki_moe_ep_combine_f32`. Guarantees 0-ULP == TP=1, EP=1.
    """
    topk = topk_ids_i32.shape[1]
    e_loc = w13_sl[0].shape[0]
    sa_lin, sw_lin, mo_lin = lin_cfg

    flat_e = topk_ids_i32.reshape(-1)
    local_e = flat_e - experts_start_i32
    is_local = (local_e >= jnp.int32(0)) & (local_e < jnp.int32(e_loc))
    bucket_e = jnp.where(is_local, local_e, jnp.int32(e_loc))
    order = jnp.argsort(bucket_e, stable=True).astype(jnp.int32)
    sorted_bucket = bucket_e[order]
    counts = jnp.bincount(sorted_bucket, length=e_loc + 1).astype(jnp.int32)
    group_sizes = counts[:e_loc]
    n_local = jnp.sum(group_sizes).astype(jnp.int32)
    sorted_local_e = jnp.minimum(sorted_bucket, jnp.int32(e_loc - 1))
    tok_idx = (order // jnp.int32(topk)).astype(jnp.int32)

    a_h, eh = _oz_slice_last_var(
        OZ.ftz_bf16(x_bf16).astype(jnp.float32), sa_lin
    )
    a_gu_sorted = tuple(a_h[r][tok_idx] for r in range(sa_lin))
    eh_gu_sorted = eh[tok_idx]

    if use_pallas:
        pea_gu = OZ.pow2_f32(eh_gu_sorted - jnp.int32(7))
        gu_sorted = pallas_oz_gmm(
            a_gu_sorted,
            pea_gu,
            w13_sl,
            w13_pew,
            group_sizes,
            sa=sa_lin,
            sw=sw_lin,
            mo=mo_lin,
            out_bf16=True,
            bias_en=w13_bias,
        )
    else:
        gu_sorted = oz_ragged_dot_gmm_ref(
            a_gu_sorted,
            eh_gu_sorted,
            w13_sl,
            w13_pew,
            sorted_local_e,
            group_sizes,
            sa=sa_lin,
            sw=sw_lin,
            mo=mo_lin,
            out_bf16=True,
            bias_en=w13_bias,
        )

    act_sorted = PO.silu_mul_sw_dispatch(gu_sorted, use_pallas=pallas_silu)
    valid_row = jnp.arange(flat_e.shape[0], dtype=jnp.int32) < n_local
    act_sorted = jnp.where(
        valid_row[:, None], act_sorted, jnp.zeros_like(act_sorted)
    )
    mx_act_loc = jnp.max(
        jnp.abs(OZ.ftz_bf16(act_sorted).astype(jnp.float32)), axis=-1
    )
    return (
        act_sorted,
        mx_act_loc,
        order,
        sorted_local_e,
        group_sizes,
        n_local,
        is_local.astype(jnp.int32),
    )


def ozaki_moe_epilogue_ep_tp(
    g_cat_tp_global: jax.Array,
    eh_dn: jax.Array,
    w2_pew_en: jax.Array,
    sorted_local_e: jax.Array,
    order: jax.Array,
    n_local: jax.Array,
    is_local_i32: jax.Array,
    *,
    num_tokens: int,
    topk: int,
    w2_bias: jax.Array | None = None,
) -> jax.Array:
    """2D mixed TP_moe x EP stage 3: FP32 epilogue -> disjoint bitcast int32 [M, K, H]."""
    h_dim = g_cat_tp_global.shape[2]
    ye_sorted = oz_gmm_epilogue_f32(
        g_cat_tp_global,
        eh_dn,
        w2_pew_en,
        sorted_local_e,
        out_bf16=False,
        bias_en=w2_bias,
    )
    valid_row = jnp.arange(num_tokens * topk, dtype=jnp.int32) < n_local
    ye_sorted = jnp.where(
        valid_row[:, None], OZ.ftz_f32(ye_sorted), jnp.float32(0.0)
    )
    ye_slots = (
        jnp.zeros((num_tokens * topk, h_dim), dtype=jnp.float32)
        .at[order]
        .set(ye_sorted)
        .reshape(num_tokens, topk, h_dim)
    )
    local_mask_3d = is_local_i32.reshape(num_tokens, topk, 1) != jnp.int32(0)
    ye_i32 = lax.bitcast_convert_type(OZ.ftz_f32(ye_slots), jnp.int32)
    return jnp.where(local_mask_3d, ye_i32, jnp.int32(0))


def ozaki_moe_ep_combine_f32(
    ye_slots_i32: jax.Array, topk_weights_f32: jax.Array
) -> jax.Array:
    """EP stage 2: bitcast summed int32 disjoint slots -> float32 + tree combine."""
    ye_slots_f32 = lax.bitcast_convert_type(ye_slots_i32, jnp.float32)
    return canon_moe_combine_f32(ye_slots_f32, topk_weights_f32)


# =============================================================================
# P87 Hybrid Zero-TIM 2.0: CertiSum MXFP4 routed experts (pure JAX + Pallas)
# =============================================================================
#
# Contract (P87 [A-P87], 0-ULP B200 <-> v7x):
#   1. Live bit-exact IEEE-754 int32 BF16 -> OCP MXFP4 (E2M1 + E8M0 block-32)
#      quantization of activations and weights (optional butterfly FWHT32 with
#      the 2^-5 scale folded into E8M0: -2 on A, -3 on W).
#   2. Exact O(R + N) CertiSum `B_row` row certificate. A certified row's
#      dot product is computed exactly by any FP32-accumulating BF16 MXU, so
#      the fast path is order-, tiling-, TP- and EP-invariant.
#   3. Uncertified rows use a canonical Ozaki (3, 3, 2) GEMM on the decoded FP32
#      operands, computed on device under `lax.cond` (no host sync).
#
# TP invariance: block-level activation descriptors are all-gathered and
# per-expert weight descriptors are reduced (MAX) across `moe_tp` at load, so
# the certificate is always evaluated on the full K and N exactly as at TP=1.
# The fallback runs on raw int32 Ozaki partials with full-K amax, which can be
# summed exactly with int32 AllReduce(SUM).

MXFP4_BLOCK = 32
MXFP4_K_ALIGN = 256
MXFP4_N_ALIGN = 128
CERTISUM_T_THRESH = 16600000.0
MXFP4_FB_CFG = (3, 3, 2)
MXFP4_FB_EXPERT_CHUNK = 4
# Column-subset fallback (TPU_ZERO_TIM_CERTISUM_COLFB): static candidate rule
# threshold on per-column block exponents, and the largest subset S kept.
MXFP4_COLFB_EMIN_THRESH = -100
MXFP4_COLFB_MAX_COLS = 512
# Activation row-exponent window [EA_MIN, EA_MAX] for `certisum_elem_pass_jax`:
# EA_MIN keeps `pea = pow2_f32(ea - 7)` normal (not FTZ-clamped to +0.0), and
# EA_MAX (scaled down by ceil(log2(K / 2048)) for K > 2048) keeps `acc * pea`
# strictly finite so the epilogue cannot form `inf * 0 = NaN`.
MXFP4_ELEM_EA_MIN = -119
MXFP4_ELEM_EA_MAX_2048 = 100
# Packed padding scale (E8M0 127 == 2^0) for zero code blocks.
_MXFP4_PAD_SCALE_U8 = 127
# Optional Var B ws layout: E8M0 bytes of 4 consecutive K-blocks per uint32.
MXFP4_WS_PACK = 4
_E2M1_HI_POS = (0, 1, 2, 3, 4, 6, 8, 12)
_E2M1_VAL_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fwht32_unnorm_jax(x: jax.Array) -> jax.Array:
    """Exact 5-stage butterfly unnormalized FWHT over 32-blocks of the last dim."""
    orig = x.shape
    v = OZ.ftz_f32(x.astype(jnp.float32)).reshape(-1, 32)
    for stage in range(5):
        step = 1 << stage
        v = v.reshape(-1, 16 // step, 2, step)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        v = jnp.stack([a + b, a - b], axis=2).reshape(-1, 32)
    return OZ.ftz_f32(v.reshape(orig))


def mxfp4_quantize_blocks_jax(
    x_bf16: jax.Array,
    *,
    scale_mode: str = "noclip",
    use_fwht32: bool = False,
    exp_shift: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Bit-exact live BF16 -> MXFP4 on `[R, K]` (K % 32 == 0).

    Returns:
        codes `[R, K]` uint8 (sign | E2M1 magnitude index), scale_u8 `[R, K//32]`,
        decoded_f32 `[R, K]`, decoded_bf16 `[R, K]`, and block descriptors
        `[4, R, K//32]` int32 = (l1_hi, max_hi, e_eff, block_nz).
    """
    xf = OZ.ftz_bf16(x_bf16.astype(jnp.bfloat16)).astype(jnp.float32)
    if use_fwht32:
        xf = fwht32_unnorm_jax(xf)
    r, k = xf.shape
    assert k % MXFP4_BLOCK == 0, f"MXFP4 requires K % 32 == 0, got K={k}"
    nb = k // MXFP4_BLOCK
    xb = xf.reshape(r, nb, MXFP4_BLOCK)
    amax = jnp.max(jnp.abs(xb), axis=-1)
    bits = lax.bitcast_convert_type(amax, jnp.int32)
    nz = bits > jnp.int32(0)
    exp_raw = jnp.bitwise_and(jnp.right_shift(bits, jnp.int32(23)), jnp.int32(0xFF))
    mant = jnp.bitwise_and(bits, jnp.int32(0x7FFFFF))
    e_max = exp_raw - jnp.int32(127)
    if scale_mode == "ocp_v1":
        e_scale = e_max - jnp.int32(2)
    elif scale_mode == "noclip":
        e_scale = (
            e_max - jnp.int32(2) + (mant > jnp.int32(0x400000)).astype(jnp.int32)
        )
    else:
        raise ValueError(f"Unknown MXFP4 scale_mode={scale_mode!r}")
    e_scale_c = jnp.clip(e_scale, jnp.int32(-126), jnp.int32(126))
    inv_scale = jnp.where(nz, OZ.pow2_f32(-e_scale_c), jnp.zeros_like(amax))
    s = xb * inv_scale[:, :, None]

    ax = jnp.abs(s)
    neg = s < jnp.float32(0.0)
    mag = jnp.zeros(ax.shape, dtype=jnp.int32)
    mag = jnp.where(ax > jnp.float32(0.25), jnp.int32(1), mag)
    mag = jnp.where(ax >= jnp.float32(0.75), jnp.int32(2), mag)
    mag = jnp.where(ax > jnp.float32(1.25), jnp.int32(3), mag)
    mag = jnp.where(ax >= jnp.float32(1.75), jnp.int32(4), mag)
    mag = jnp.where(ax > jnp.float32(2.50), jnp.int32(5), mag)
    mag = jnp.where(ax >= jnp.float32(3.50), jnp.int32(6), mag)
    mag = jnp.where(ax > jnp.float32(5.00), jnp.int32(7), mag)
    sign_bit = jnp.where(neg & (mag > jnp.int32(0)), jnp.int32(8), jnp.int32(0))
    codes = (sign_bit | mag).astype(jnp.uint8).reshape(r, k)

    hi_tab = jnp.asarray(_E2M1_HI_POS, dtype=jnp.int32)
    val_tab = jnp.asarray(_E2M1_VAL_POS, dtype=jnp.float32)
    mag_hi = hi_tab[mag]
    q_mag = val_tab[mag]
    q_vals = jnp.where(neg & (mag > jnp.int32(0)), -q_mag, q_mag)

    e_eff = jnp.clip(
        e_scale_c + jnp.int32(exp_shift), jnp.int32(-126), jnp.int32(126)
    )
    block_nz = jnp.any(mag_hi > jnp.int32(0), axis=-1)
    scale_u8 = jnp.where(
        block_nz, e_eff + jnp.int32(127), jnp.int32(_MXFP4_PAD_SCALE_U8)
    ).astype(jnp.uint8)
    scale_f32 = jnp.where(block_nz, OZ.pow2_f32(e_eff), jnp.zeros_like(amax))
    decoded_f32 = (q_vals * scale_f32[:, :, None]).reshape(r, k)
    decoded_bf16 = decoded_f32.astype(jnp.bfloat16)

    l1_hi = jnp.sum(mag_hi, axis=-1).astype(jnp.int32)
    max_hi = jnp.max(mag_hi, axis=-1).astype(jnp.int32)
    blk = jnp.stack(
        [l1_hi, max_hi, e_eff.astype(jnp.int32), block_nz.astype(jnp.int32)],
        axis=0,
    )
    return codes, scale_u8, decoded_f32, decoded_bf16, blk


def mxfp4_quantize_live_jax(
    x_bf16: jax.Array,
    *,
    scale_mode: str = "noclip",
    use_fwht32: bool = False,
    exp_shift: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Live-forward `mxfp4_quantize_blocks_jax`: (decoded_f32, decoded_bf16, blk).

    Bit-identical to the corresponding outputs of `mxfp4_quantize_blocks_jax`
    but skips the unused `codes` / `scale_u8` and replaces the 8-entry
    `_E2M1_HI_POS[mag]` / `_E2M1_VAL_POS[mag]` dynamic gathers with a select
    chain on `mag_hi` (= 2 * E2M1 magnitude, an exact small integer) and the
    exact product `mag_hi * 0.5`.
    """
    xf = OZ.ftz_bf16(x_bf16.astype(jnp.bfloat16)).astype(jnp.float32)
    if use_fwht32:
        xf = fwht32_unnorm_jax(xf)
    r, k = xf.shape
    assert k % MXFP4_BLOCK == 0, f"MXFP4 requires K % 32 == 0, got K={k}"
    nb = k // MXFP4_BLOCK
    xb = xf.reshape(r, nb, MXFP4_BLOCK)
    amax = jnp.max(jnp.abs(xb), axis=-1)
    bits = lax.bitcast_convert_type(amax, jnp.int32)
    nz = bits > jnp.int32(0)
    exp_raw = jnp.bitwise_and(jnp.right_shift(bits, jnp.int32(23)), jnp.int32(0xFF))
    mant = jnp.bitwise_and(bits, jnp.int32(0x7FFFFF))
    e_max = exp_raw - jnp.int32(127)
    if scale_mode == "ocp_v1":
        e_scale = e_max - jnp.int32(2)
    elif scale_mode == "noclip":
        e_scale = (
            e_max - jnp.int32(2) + (mant > jnp.int32(0x400000)).astype(jnp.int32)
        )
    else:
        raise ValueError(f"Unknown MXFP4 scale_mode={scale_mode!r}")
    e_scale_c = jnp.clip(e_scale, jnp.int32(-126), jnp.int32(126))
    inv_scale = jnp.where(nz, OZ.pow2_f32(-e_scale_c), jnp.zeros_like(amax))
    s = xb * inv_scale[:, :, None]

    ax = jnp.abs(s)
    neg = s < jnp.float32(0.0)
    mag_hi = jnp.zeros(ax.shape, dtype=jnp.int32)
    for thr, inclusive, hi in (
        (0.25, False, 1),
        (0.75, True, 2),
        (1.25, False, 3),
        (1.75, True, 4),
        (2.50, False, 6),
        (3.50, True, 8),
        (5.00, False, 12),
    ):
        hit = ax >= jnp.float32(thr) if inclusive else ax > jnp.float32(thr)
        mag_hi = jnp.where(hit, jnp.int32(hi), mag_hi)
    q_mag = mag_hi.astype(jnp.float32) * jnp.float32(0.5)
    q_vals = jnp.where(neg & (mag_hi > jnp.int32(0)), -q_mag, q_mag)

    e_eff = jnp.clip(
        e_scale_c + jnp.int32(exp_shift), jnp.int32(-126), jnp.int32(126)
    )
    block_nz = jnp.any(mag_hi > jnp.int32(0), axis=-1)
    scale_f32 = jnp.where(block_nz, OZ.pow2_f32(e_eff), jnp.zeros_like(amax))
    decoded_f32 = (q_vals * scale_f32[:, :, None]).reshape(r, k)
    decoded_bf16 = decoded_f32.astype(jnp.bfloat16)

    l1_hi = jnp.sum(mag_hi, axis=-1).astype(jnp.int32)
    max_hi = jnp.max(mag_hi, axis=-1).astype(jnp.int32)
    blk = jnp.stack(
        [l1_hi, max_hi, e_eff.astype(jnp.int32), block_nz.astype(jnp.int32)],
        axis=0,
    )
    return decoded_f32, decoded_bf16, blk


def mxfp4_row_desc_jax(
    blk: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact CertiSum row descriptors from block descriptors `[4, ..., nb]`.

    Returns (row_e_min, row_has_nz, row_span_fail, row_S, row_M), each `[...]`.
    """
    l1_hi, max_hi, e_eff, block_nz_i = blk[0], blk[1], blk[2], blk[3]
    block_nz = block_nz_i != jnp.int32(0)
    nb = l1_hi.shape[-1]
    e_for_min = jnp.where(block_nz, e_eff, jnp.int32(1000))
    row_e_min = jnp.min(e_for_min, axis=-1)
    row_has_nz = jnp.any(block_nz, axis=-1)
    row_e_min_safe = jnp.where(row_has_nz, row_e_min, jnp.int32(0))
    shift = jnp.where(
        block_nz,
        jnp.clip(e_eff - row_e_min_safe[..., None], 0, 60),
        jnp.int32(0),
    )
    row_span_fail = jnp.any(shift >= jnp.int32(24), axis=-1)
    shift_c = jnp.clip(shift, 0, 23)
    nb_levels = (nb - 1).bit_length()
    nb_pad = 1 << nb_levels
    zero = jnp.zeros(l1_hi.shape, dtype=jnp.float32)
    s_terms = jnp.where(
        block_nz, l1_hi.astype(jnp.float32) * OZ.pow2_f32(shift_c), zero
    )
    if nb_pad != nb:
        pad_cfg = [(0, 0)] * (s_terms.ndim - 1) + [(0, nb_pad - nb)]
        s_terms = jnp.pad(s_terms, pad_cfg)
    row_s = OZ.tree_sum_pow2(s_terms, nb_levels)[..., 0]
    m_terms = jnp.where(
        block_nz, max_hi.astype(jnp.float32) * OZ.pow2_f32(shift_c), zero
    )
    row_m = jnp.max(m_terms, axis=-1)
    return row_e_min_safe, row_has_nz, row_span_fail, row_s, row_m


def certisum_expert_desc_jax(blk_w_enb: jax.Array) -> jax.Array:
    """Per-expert weight certificate aggregate `[4, E]` float32.

    Rows = (span_fail, -min_e, max_M, max_S); every field reduces with MAX, so a
    single AllReduce(MAX) over `moe_tp` yields the global (TP=1) descriptor for
    column-parallel shards.
    """
    e_min, has_nz, span_fail, row_s, row_m = mxfp4_row_desc_jax(blk_w_enb)
    b_span_fail = jnp.any(span_fail & has_nz, axis=-1)
    b_min_e = jnp.min(jnp.where(has_nz, e_min, jnp.int32(1000)), axis=-1)
    return jnp.stack(
        [
            b_span_fail.astype(jnp.float32),
            (-b_min_e).astype(jnp.float32),
            jnp.max(row_m, axis=-1),
            jnp.max(row_s, axis=-1),
        ],
        axis=0,
    )


def certisum_row_pass_jax(
    a_blk: jax.Array, exp_desc: jax.Array, sorted_eids: jax.Array
) -> jax.Array:
    """CertiSum `B_row` mask `[R]` bool for sorted rows vs. their experts."""
    return certisum_row_pass_from_desc_jax(
        mxfp4_row_desc_jax(a_blk), exp_desc, sorted_eids
    )


def certisum_row_pass_from_desc_jax(
    a_desc: tuple[jax.Array, ...], exp_desc: jax.Array, sorted_eids: jax.Array
) -> jax.Array:
    """`certisum_row_pass_jax` on precomputed `mxfp4_row_desc_jax` row descriptors."""
    a_e_min, a_any, a_span_fail, a_s, a_m = a_desc
    d = exp_desc[:, sorted_eids]
    b_span_fail = d[0] > jnp.float32(0.0)
    b_min_e = (-d[1]).astype(jnp.int32)
    b_max_m = d[2]
    b_max_s = d[3]
    t_row = jnp.minimum(a_s * b_max_m, a_m * b_max_s)
    e_min_row = a_e_min + b_min_e - jnp.int32(2)
    return (~a_any) | (
        (~a_span_fail)
        & (~b_span_fail)
        & (e_min_row >= jnp.int32(-126))
        & (t_row < jnp.float32(CERTISUM_T_THRESH))
    )


def certisum_col_desc_jax(blk_w_enb: jax.Array) -> jax.Array:
    """Per-(expert, column) weight descriptors `[5, E, N]` float32.

    Rows = (e_min, has_nz, span_fail, S, M) of `mxfp4_row_desc_jax` per weight
    row (= output column). All values are small integers or exact sums, so the
    float32 storage is lossless. Column-local: no collective needed for
    column-parallel shards.
    """
    return jnp.stack(
        [d.astype(jnp.float32) for d in mxfp4_row_desc_jax(blk_w_enb)], axis=0
    )


def _oz3_slices_needed(f: jax.Array) -> jax.Array:
    """Ozaki int8 slices needed for exact slicing when the lowest set bit of the
    `2^(7 - e)`-scaled operand is `2^-f` (99 = not exact with 3 slices)."""
    return jnp.where(
        f <= 0,
        jnp.int32(1),
        jnp.where(f <= 7, jnp.int32(2), jnp.where(f <= 14, jnp.int32(3), jnp.int32(99))),
    )


def certisum_colfb_candidates_jax(
    col_desc: jax.Array,
    w_fb_mx: jax.Array,
    *,
    emin_thresh: int = MXFP4_COLFB_EMIN_THRESH,
) -> jax.Array:
    """Static `[N]` bool: columns (union over experts) that may need the fallback.

    A column is a candidate if, for some expert, it span-fails, has a block
    exponent below `emin_thresh` (dead blocks, e.g. e_eff = -125), or needs 3
    Ozaki slices. Only a heuristic for the column subset S; exactness never
    depends on it (see `certisum_elem_pass_jax` and the runtime guard).
    """
    w_e = col_desc[0].astype(jnp.int32)
    has = col_desc[1] > jnp.float32(0.0)
    sf = col_desc[2] > jnp.float32(0.0)
    ew = _row_exponent_from_amax(w_fb_mx)
    nw = _oz3_slices_needed(ew - w_e - jnp.int32(6))
    bad = has & (sf | (w_e < jnp.int32(emin_thresh)) | (nw >= jnp.int32(3)))
    return jnp.any(bad, axis=0)


def certisum_colfb_cols_np(
    cand: np.ndarray,
    *,
    align: int = MXFP4_N_ALIGN,
    max_cols: int = MXFP4_COLFB_MAX_COLS,
) -> np.ndarray:
    """Host-side padded static column subset S `[S_pad]` int32 from candidates.

    Padded (to a multiple of `align`) by repeating a member, so duplicate
    writes are identical. Empty S, or more than `max_cols` candidates, yields
    `[0] * align` (S = {0}): still exact, it only means any failing element
    outside column 0 takes the full fallback.
    """
    idx = np.nonzero(np.asarray(cand).reshape(-1))[0].astype(np.int32)
    if idx.size == 0 or idx.size > max_cols:
        return np.zeros((align,), np.int32)
    s_pad = _round_up(int(idx.size), align)
    return np.concatenate([idx, np.full((s_pad - idx.size,), idx[0], np.int32)])


def certisum_elem_ea_max(k_dim: int) -> int:
    """Upper bound `EA_MAX` on activation row exponent `ea` for reduction size `k_dim`.

    Returns `100` for `k_dim <= 2048` and `100 - ceil(log2(k_dim / 2048))` for
    `k_dim > 2048`.
    """
    if k_dim <= 2048:
        return MXFP4_ELEM_EA_MAX_2048
    return MXFP4_ELEM_EA_MAX_2048 - ((k_dim - 1).bit_length() - 11)


def certisum_elem_pass_jax(
    a_desc: tuple[jax.Array, ...],
    mx_a: jax.Array,
    col_desc: jax.Array,
    w_fb_mx: jax.Array,
    sorted_eids: jax.Array,
    *,
    k_dim: int = 2048,
) -> jax.Array:
    """`[R, N]` bool: fast-path output provably equals the Ozaki (3,3,2) fallback.

    With `u = 2^(a_emin + w_emin - 2)` (the unit of every product of the row's
    and the column's decoded MXFP4 values `mag_hi * 2^(e_eff - 1)`), it requires
    the per-(row, column) CertiSum certificate (no span fail, `u >= 2^-126`,
    `T = min(a_S * w_M, a_M * w_S) < CERTISUM_T_THRESH`), so the fast FP32 dot
    is exact, plus conditions under which the fallback is exact too:
    both operands slice exactly into `na`, `nw` int8 slices with
    `na + nw <= 4` (no term dropped by `mo = 2`), no FTZ of decoded operands
    (`e_min >= -125`), and no underflow / overflow of `pea = 2^(ea - 7)` or
    `acc * pea` (`ea in [MXFP4_ELEM_EA_MIN, certisum_elem_ea_max(k_dim)]`).
    Every fallback partial and partial sum is a multiple of `U = u * 2^(14 -
    ea - ew)` bounded by `T * U < 2^24 * U`, so each FP32 step of the epilogue
    is exact. Both paths then return the exact dot product.
    """
    a_e, a_any, a_sf, a_s, a_m = a_desc
    d = col_desc[:, sorted_eids]  # [5, R, N]
    w_e = d[0].astype(jnp.int32)
    w_any = d[1] > jnp.float32(0.0)
    w_sf = d[2] > jnp.float32(0.0)
    w_s, w_m = d[3], d[4]
    ew = _row_exponent_from_amax(w_fb_mx)[sorted_eids]  # [R, N]
    ea = _row_exponent_from_amax(mx_a)[:, None]
    a_e2 = a_e[:, None]
    t = jnp.minimum(a_s[:, None] * w_m, a_m[:, None] * w_s)
    na = _oz3_slices_needed(ea - a_e2 - jnp.int32(6))
    nw = _oz3_slices_needed(ew - w_e - jnp.int32(6))
    ea_max = certisum_elem_ea_max(k_dim)
    # Guard `ea in [EA_MIN, EA_MAX]` for the two-stage fallback epilogue
    # `(acc * pow2_f32(ea - 7)) * pow2_f32(ew - 7)` in `mxfp4_fb_epilogue_jax`:
    # (a) Lower bound (`ea >= -119`): for `ea <= -120`, `ea - 7 <= -127 < -126`,
    #     so `pea = pow2_f32(ea - 7)` FTZ-clamps to `+0.0` before `pew` is
    #     applied (making the fallback return `+0.0`), while the fast FP32 dot
    #     returns a nonzero normal `~2^-120` result whenever `a_e + w_e - 2 >= -126`.
    #     Counterexample: `a_e = -125, ea = -122, w_e = ew = +5` satisfies every
    #     other inequality (`a_e + w_e - 2 = -122`, `na + nw = 2`, `a_e + w_e - ew
    #     + 5 = -120`), yet `pea = pow2_f32(-129) = +0.0` so fallback != fast.
    # (b) Upper bound (`ea <= 100 - ceil(log2(max(K, 2048) / 2048))`): `a_e <= 98`
    #     alone allows `ea` up to 124 on wide-span rows; bounding `ea` keeps
    #     `|acc * pea| < K * 127^2 * 1.02 * 2^(ea - 7) < 2^118.1 << 2^128`
    #     strictly finite, preventing `inf * 0 = NaN` in the epilogue when `pew`
    #     is zero or FTZ-clamped.
    ok = (
        (~a_sf)[:, None]
        & (~w_sf)
        & (a_e2 + w_e - jnp.int32(2) >= jnp.int32(-126))
        & (t < jnp.float32(CERTISUM_T_THRESH))
        & (a_e2 >= jnp.int32(-125))
        & (w_e >= jnp.int32(-125))
        & (a_e2 <= jnp.int32(98))
        & (ea >= jnp.int32(MXFP4_ELEM_EA_MIN))
        & (ea <= jnp.int32(ea_max))
        & (na + nw <= jnp.int32(4))
        & (a_e2 + w_e - ew + jnp.int32(5) >= jnp.int32(-126))
    )
    return (~a_any)[:, None] | (~w_any) | ok


def _round_up(v: int, m: int) -> int:
    return ((v + m - 1) // m) * m


def pack_mxfp4_ws4_u32_jax(ws: jax.Array) -> jax.Array:
    """`[..., K_pad//32, N]` one-E8M0-per-word scales -> `[..., K_pad//128, N]`.

    Byte `j` (bits `8j..8j+7`) of word row `i` holds K-block `4*i + j`.
    """
    nb = ws.shape[-2]
    assert nb % MXFP4_WS_PACK == 0, f"K_pad//32={nb} not divisible by 4"
    ws4 = ws[..., 0::MXFP4_WS_PACK, :]
    for j in range(1, MXFP4_WS_PACK):
        ws4 = jnp.bitwise_or(
            ws4, jnp.left_shift(ws[..., j::MXFP4_WS_PACK, :], jnp.uint32(8 * j))
        )
    return ws4


def unpack_mxfp4_ws4_u32_jax(ws4: jax.Array) -> jax.Array:
    """Exact inverse of `pack_mxfp4_ws4_u32_jax` (one E8M0 byte per uint32)."""
    planes = [
        jnp.bitwise_and(jnp.right_shift(ws4, jnp.uint32(8 * j)), jnp.uint32(0xFF))
        for j in range(MXFP4_WS_PACK)
    ]
    out = jnp.stack(planes, axis=-2)
    return out.reshape(
        ws4.shape[:-2] + (ws4.shape[-2] * MXFP4_WS_PACK, ws4.shape[-1])
    )


def mxfp4_ws_blocks_per_word(wp: jax.Array, ws: jax.Array) -> int:
    """E8M0 per ws word: 1 (`[.., K_pad//32, N]`) or 4 (`[.., K_pad//128, N]`)."""
    k_pad = wp.shape[-2] * 8
    rows = ws.shape[-2]
    if rows * MXFP4_BLOCK == k_pad:
        return 1
    if rows * MXFP4_BLOCK * MXFP4_WS_PACK == k_pad:
        return MXFP4_WS_PACK
    raise ValueError(
        f"MXFP4 ws rows={rows} match neither K_pad//32 nor K_pad//128 (K_pad={k_pad})"
    )


def pack_mxfp4_u32_ekn_jax(
    codes_enk: jax.Array, scale_u8_enb: jax.Array, *, ws_pack4: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Pack `[E, N, K]` codes + `[E, N, K//32]` scales into Var B HBM layout.

    Returns wp `[E, K_pad//8, N_pad]` uint32 (8 nibbles per word along K) and
    ws `[E, K_pad//32, N_pad]` uint32, with `K_pad = ceil(K/256)*256` and
    `N_pad = ceil(N/128)*128` (zero codes, scale 2^0 padding). With
    `ws_pack4`, ws is `[E, K_pad//128, N_pad]` holding 4 consecutive K-block
    E8M0 bytes per word (see `pack_mxfp4_ws4_u32_jax`); every consumer
    detects the layout from the shapes (`mxfp4_ws_blocks_per_word`).
    """
    e_cnt, n_dim, k_dim = codes_enk.shape
    k_pad = _round_up(k_dim, MXFP4_K_ALIGN)
    n_pad = _round_up(n_dim, MXFP4_N_ALIGN)
    c = codes_enk.astype(jnp.uint32)
    sc = scale_u8_enb.astype(jnp.uint32)
    if k_pad != k_dim or n_pad != n_dim:
        c = jnp.pad(c, ((0, 0), (0, n_pad - n_dim), (0, k_pad - k_dim)))
        sc = jnp.pad(
            sc,
            ((0, 0), (0, n_pad - n_dim), (0, (k_pad - k_dim) // MXFP4_BLOCK)),
            constant_values=jnp.uint32(_MXFP4_PAD_SCALE_U8),
        )
    c_ekn = jnp.transpose(c, (0, 2, 1))
    wp = c_ekn[:, 0::8, :]
    for s_i in range(1, 8):
        wp = jnp.bitwise_or(
            wp, jnp.left_shift(c_ekn[:, s_i::8, :], jnp.uint32(4 * s_i))
        )
    ws = jnp.transpose(sc, (0, 2, 1))
    if ws_pack4:
        ws = pack_mxfp4_ws4_u32_jax(ws)
    return wp, ws


def _mxfp4_decode_nibble_f32(c_u32: jax.Array) -> jax.Array:
    """Exact E2M1 nibble -> float32 via IEEE-754 bit assembly (P87 contract)."""
    sign_bit = jnp.left_shift(jnp.bitwise_and(c_u32, jnp.uint32(8)), jnp.uint32(28))
    e = jnp.bitwise_and(jnp.right_shift(c_u32, jnp.uint32(1)), jnp.uint32(3))
    m = jnp.bitwise_and(c_u32, jnp.uint32(1))
    norm_bits = (
        sign_bit
        | jnp.left_shift(e + jnp.uint32(126), jnp.uint32(23))
        | jnp.left_shift(m, jnp.uint32(22))
    )
    sub_bits = jnp.where(
        m != jnp.uint32(0),
        sign_bit | jnp.left_shift(jnp.uint32(126), jnp.uint32(23)),
        jnp.uint32(0),
    )
    return lax.bitcast_convert_type(
        jnp.where(e == jnp.uint32(0), sub_bits, norm_bits), jnp.float32
    )


def unpack_mxfp4_u32_ekn_jax(
    wp: jax.Array, ws: jax.Array, k_dim: int, n_dim: int
) -> jax.Array:
    """Inverse of `pack_mxfp4_u32_ekn_jax` -> decoded bf16 `[E, K, N]`."""
    e_cnt, k8, n_pad = wp.shape
    k_pad = k8 * 8
    if mxfp4_ws_blocks_per_word(wp, ws) != 1:
        ws = unpack_mxfp4_ws4_u32_jax(ws)
    nibbles = [
        _mxfp4_decode_nibble_f32(
            jnp.bitwise_and(jnp.right_shift(wp, jnp.uint32(4 * s)), jnp.uint32(0xF))
        )
        for s in range(8)
    ]
    w_q = jnp.stack(nibbles, axis=2).reshape(e_cnt, k_pad // 32, 32, n_pad)
    sc = lax.bitcast_convert_type(jnp.left_shift(ws, jnp.uint32(23)), jnp.float32)
    w = (w_q * sc[:, :, None, :]).reshape(e_cnt, k_pad, n_pad)
    return w[:, :k_dim, :n_dim].astype(jnp.bfloat16)


def _prepare_mxfp4_expert_chunk_jax(
    w_ekn: jax.Array,
    *,
    scale_mode: str,
    use_fwht32: bool,
    packed: bool,
    ws_pack4: bool = False,
) -> tuple[tuple[jax.Array, ...], jax.Array, jax.Array]:
    e_cnt, k_dim, n_dim = w_ekn.shape
    w_enk = jnp.transpose(w_ekn.astype(jnp.bfloat16), (0, 2, 1)).reshape(
        e_cnt * n_dim, k_dim
    )
    codes, scale_u8, dec_f32, dec_bf16, blk = mxfp4_quantize_blocks_jax(
        w_enk,
        scale_mode=scale_mode,
        use_fwht32=use_fwht32,
        exp_shift=(-3 if use_fwht32 else 0),
    )
    nb = k_dim // MXFP4_BLOCK
    blk_w = jnp.transpose(blk.reshape(4, e_cnt, n_dim, nb), (1, 0, 2, 3))
    w_fb_mx = jnp.max(
        jnp.abs(OZ.ftz_f32(dec_f32)), axis=-1
    ).reshape(e_cnt, n_dim)
    if packed:
        wp, ws = pack_mxfp4_u32_ekn_jax(
            codes.reshape(e_cnt, n_dim, k_dim),
            scale_u8.reshape(e_cnt, n_dim, nb),
            ws_pack4=ws_pack4,
        )
        w_main: tuple[jax.Array, ...] = (wp, ws)
    else:
        w_main = (
            jnp.transpose(dec_bf16.reshape(e_cnt, n_dim, k_dim), (0, 2, 1)),
        )
    return w_main, blk_w, w_fb_mx


def prepare_mxfp4_expert_weights_jax(
    w_ekn: jax.Array,
    *,
    scale_mode: str = "noclip",
    use_fwht32: bool = False,
    packed: bool = False,
    ws_pack4: bool = False,
) -> tuple[tuple[jax.Array, ...], jax.Array, jax.Array]:
    """Quantize `[E, K, N]` bf16 expert weights to CertiSum MXFP4.

    Chunks along the expert axis with `lax.scan` when `E > 8` so XLA HLO
    temporaries stay bounded (< 2 GiB) even at TP=1 (E=256).

    Returns:
        w_main: `(w_dec_bf16 [E, K, N],)` for Var A or `(wp, ws)` for Var B
            (ws `[E, K_pad//128, N_pad]` 4-bytes-per-word when `ws_pack4`).
        blk_w: weight block descriptors `[4, E, N, K//32]` int32.
        w_fb_mx: `[E, N]` float32 amax over K of decoded weights (Ozaki fallback).
    """
    e_cnt, k_dim, n_dim = w_ekn.shape
    chunk = 8
    if e_cnt <= chunk:
        w_main, blk_e, w_fb_mx = _prepare_mxfp4_expert_chunk_jax(
            w_ekn, scale_mode=scale_mode, use_fwht32=use_fwht32, packed=packed,
            ws_pack4=ws_pack4,
        )
        return w_main, jnp.transpose(blk_e, (1, 0, 2, 3)), w_fb_mx

    n_chunks = (e_cnt + chunk - 1) // chunk
    e_pad = n_chunks * chunk
    if e_pad != e_cnt:
        w_in = jnp.pad(w_ekn, ((0, e_pad - e_cnt), (0, 0), (0, 0)))
    else:
        w_in = w_ekn
    w_chunks = w_in.reshape(n_chunks, chunk, k_dim, n_dim)

    def _scan_body(_, w_c):
        return None, _prepare_mxfp4_expert_chunk_jax(
            w_c, scale_mode=scale_mode, use_fwht32=use_fwht32, packed=packed,
            ws_pack4=ws_pack4,
        )

    _, (w_main_c, blk_c, fb_c) = lax.scan(_scan_body, None, w_chunks)
    w_main_out = tuple(
        t.reshape((e_pad,) + t.shape[2:])[:e_cnt] for t in w_main_c
    )
    blk_e = blk_c.reshape((e_pad,) + blk_c.shape[2:])[:e_cnt]
    blk_w = jnp.transpose(blk_e, (1, 0, 2, 3))
    w_fb_mx = fb_c.reshape(e_pad, n_dim)[:e_cnt]
    return w_main_out, blk_w, w_fb_mx


def pallas_mxfp4_gmm(
    a_bf16: jax.Array,
    wp: jax.Array,
    ws: jax.Array,
    group_sizes: jax.Array,
    *,
    tm: int | None = None,
    bk: int | None = None,
    tn: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Grouped Mosaic Pallas MXFP4 VMEM-unpack GMM (1x BF16 MXU).

    a_bf16 `[R, K_pad]` (decoded MXFP4 activations), wp `[E, K_pad//8, N_pad]`,
    ws `[E, K_pad//32, N_pad]` (one E8M0 per word) or `[E, K_pad//128, N_pad]`
    (4 E8M0 bytes per word, 4.25 bit/weight) -> `[R, N_pad]` float32. Both ws
    layouts decode to the same f32 scales `bitcast(u8 << 23)` and run the
    same per-k-tile dots, so their outputs are bitwise identical. Rows outside
    `sum(group_sizes)` are unspecified; callers mask them.

    `bk` / `tn` override the K / N tile (defaults 256 / 256-or-128). They
    change the f32 accumulation order, which is exact only for CertiSum
    certified rows (the only rows callers keep from this kernel).
    """
    m_orig, k_pad = a_bf16.shape
    e_cnt, k8, n_pad = wp.shape
    assert k8 * 8 == k_pad and k_pad % MXFP4_K_ALIGN == 0
    assert n_pad % MXFP4_N_ALIGN == 0 and group_sizes.shape == (e_cnt,)
    ws_pack = mxfp4_ws_blocks_per_word(wp, ws)
    bk = MXFP4_K_ALIGN if bk is None else int(bk)
    if tn is None:
        tn = 256 if n_pad % 256 == 0 else 128
    assert bk % MXFP4_K_ALIGN == 0 and k_pad % bk == 0, (bk, k_pad)
    assert tn % MXFP4_N_ALIGN == 0 and n_pad % tn == 0, (tn, n_pad)
    nb_tile = bk // MXFP4_BLOCK
    ws_rows_tile = nb_tile // ws_pack
    tm_val = _pick_gmm_tm(m_orig) if tm is None else tm
    m_min = max(m_orig, 2 * tm_val)
    m_pad_tot = _round_up(m_min, tm_val)
    pad_m = m_pad_tot - m_orig
    a_pad = jnp.pad(a_bf16, ((0, pad_m), (0, 0))) if pad_m > 0 else a_bf16
    tiles_k = k_pad // bk
    tiles_n = n_pad // tn
    group_metadata, num_active_tiles = make_group_metadata(
        group_sizes, m_pad_tot, tm_val
    )

    def _run_pallas(_):
        def kernel(group_metadata_ref, a_ref, wp_ref, ws_ref, o_ref, acc_ref):
            group_offsets, group_ids, m_tile_ids = group_metadata_ref
            grid_id = pl.program_id(1)
            k_i = pl.program_id(2)

            @pl.when(k_i == 0)
            def _zero_acc():
                acc_ref[...] = jnp.zeros((tm_val, tn), dtype=jnp.float32)

            wp_tile = wp_ref[...]
            nibbles = [
                _mxfp4_decode_nibble_f32(
                    jnp.bitwise_and(
                        jnp.right_shift(wp_tile, jnp.uint32(4 * s)), jnp.uint32(0xF)
                    )
                )
                for s in range(8)
            ]
            w_q = jnp.stack(nibbles, axis=1).reshape(nb_tile, 32, tn)
            if ws_pack == 1:
                sc = lax.bitcast_convert_type(
                    jnp.left_shift(ws_ref[...], jnp.uint32(23)), jnp.float32
                )[:, None, :]
            else:
                # ws_ref holds the full-K packed column of this expert / N
                # tile; word row k_i * ws_rows_tile + r, byte j -> block 4r + j.
                sc_rows = []
                for r in range(ws_rows_tile):
                    word = ws_ref[pl.ds(k_i * ws_rows_tile + r, 1), :]
                    for j in range(ws_pack):
                        byte = jnp.bitwise_and(
                            jnp.right_shift(word, jnp.uint32(8 * j)),
                            jnp.uint32(0xFF),
                        )
                        sc_rows.append(
                            lax.bitcast_convert_type(
                                jnp.left_shift(byte, jnp.uint32(23)), jnp.float32
                            )
                        )
                sc = jnp.stack(sc_rows, axis=0)
            w_bf16 = (w_q * sc).reshape(bk, tn).astype(jnp.bfloat16)
            acc_ref[...] = acc_ref[...] + jnp.dot(
                a_ref[...], w_bf16, preferred_element_type=jnp.float32
            )

            @pl.when(k_i == tiles_k - 1)
            def _store():
                y = acc_ref[...]
                group_id = group_ids[grid_id]
                group_start = group_offsets[group_id]
                group_end = group_offsets[group_id + 1]
                m_base = m_tile_ids[grid_id] * tm_val
                row_idx = lax.broadcasted_iota(jnp.int32, (tm_val, tn), 0) + m_base
                store_mask = jnp.logical_and(
                    row_idx >= group_start, row_idx < group_end
                )
                prev_grid_id = jnp.where(grid_id > 0, grid_id - 1, jnp.int32(0))
                first_visit = jnp.logical_or(
                    grid_id == 0, m_tile_ids[grid_id] != m_tile_ids[prev_grid_id]
                )
                prev_out = jnp.where(
                    first_visit, jnp.zeros((tm_val, tn), jnp.float32), o_ref[...]
                )
                o_ref[...] = lax.select(store_mask, y, prev_out)

        def a_idx(n_i, grid_id, k_i, gm):
            del n_i
            return gm[2][grid_id], k_i

        def wp_idx(n_i, grid_id, k_i, gm):
            return gm[1][grid_id], k_i, n_i

        def ws_full_k_idx(n_i, grid_id, k_i, gm):
            # Constant across k_i: the pipeline fetches it once per (n, m) tile.
            del k_i
            return gm[1][grid_id], 0, n_i

        def o_idx(n_i, grid_id, k_i, gm):
            del k_i
            return gm[2][grid_id], n_i

        if ws_pack == 1:
            ws_spec = pl.BlockSpec((None, nb_tile, tn), wp_idx)
        else:
            # (bk//128, tn) uint32 blocks violate the (8, 128) tiling, so the
            # whole K_pad//128 column (full dim) is the block instead.
            ws_spec = pl.BlockSpec((None, ws.shape[1], tn), ws_full_k_idx)

        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((m_pad_tot, n_pad), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[
                    pl.BlockSpec((tm_val, bk), a_idx),
                    pl.BlockSpec((None, bk // 8, tn), wp_idx),
                    ws_spec,
                ],
                out_specs=pl.BlockSpec((tm_val, tn), o_idx),
                grid=(tiles_n, num_active_tiles, tiles_k),
                scratch_shapes=[pltpu.VMEM((tm_val, tn), jnp.float32)],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary", "arbitrary"),
                vmem_limit_bytes=VMEM_LIMIT_BYTES,
            ),
            interpret=interpret,
        )(group_metadata, a_pad, wp, ws)

    out = lax.cond(
        num_active_tiles > 0,
        _run_pallas,
        lambda _: jnp.zeros((m_pad_tot, n_pad), dtype=jnp.float32),
        None,
    )
    return out[:m_orig]


def pallas_bf16_gmm(
    a_bf16: jax.Array,
    w_bf16: jax.Array,
    group_sizes: jax.Array,
    *,
    tm: int | None = None,
) -> jax.Array:
    """Grouped Mosaic Pallas BF16 -> FP32 GMM for CertiSum Var A (no mhlo.ragged_dot).

    a_bf16 `[R, K]`, w_bf16 `[E, K, N]`, group_sizes `[E]` -> `[R, N]` float32.
    Pads K to a multiple of 128 (or 64 for K=64) and N to a multiple of 128.
    """
    m_orig, k_orig = a_bf16.shape
    e_cnt, k_w, n_orig = w_bf16.shape
    assert k_w == k_orig and group_sizes.shape == (e_cnt,)
    bk = 256 if k_orig >= 256 else (128 if k_orig >= 128 else 64)
    k_pad = _round_up(k_orig, bk)
    n_pad = _round_up(n_orig, MXFP4_N_ALIGN)
    tn = 256 if n_pad % 256 == 0 else 128
    tm_val = _pick_gmm_tm(m_orig) if tm is None else tm
    m_min = max(m_orig, 2 * tm_val)
    m_pad_tot = _round_up(m_min, tm_val)
    pad_m = m_pad_tot - m_orig
    pad_k = k_pad - k_orig
    pad_n = n_pad - n_orig
    a_pad = (
        jnp.pad(a_bf16, ((0, pad_m), (0, pad_k)))
        if (pad_m or pad_k)
        else a_bf16
    )
    w_pad = (
        jnp.pad(w_bf16, ((0, 0), (0, pad_k), (0, pad_n)))
        if (pad_k or pad_n)
        else w_bf16
    )
    tiles_k = k_pad // bk
    tiles_n = n_pad // tn
    group_metadata, num_active_tiles = make_group_metadata(
        group_sizes, m_pad_tot, tm_val
    )

    def _run_pallas(_):
        def kernel(group_metadata_ref, a_ref, w_ref, o_ref, acc_ref):
            group_offsets, group_ids, m_tile_ids = group_metadata_ref
            grid_id = pl.program_id(1)
            k_i = pl.program_id(2)

            @pl.when(k_i == 0)
            def _zero_acc():
                acc_ref[...] = jnp.zeros((tm_val, tn), dtype=jnp.float32)

            acc_ref[...] = acc_ref[...] + jnp.dot(
                a_ref[...], w_ref[...], preferred_element_type=jnp.float32
            )

            @pl.when(k_i == tiles_k - 1)
            def _store():
                y = acc_ref[...]
                group_id = group_ids[grid_id]
                group_start = group_offsets[group_id]
                group_end = group_offsets[group_id + 1]
                m_base = m_tile_ids[grid_id] * tm_val
                row_idx = lax.broadcasted_iota(jnp.int32, (tm_val, tn), 0) + m_base
                store_mask = jnp.logical_and(
                    row_idx >= group_start, row_idx < group_end
                )
                prev_grid_id = jnp.where(grid_id > 0, grid_id - 1, jnp.int32(0))
                first_visit = jnp.logical_or(
                    grid_id == 0, m_tile_ids[grid_id] != m_tile_ids[prev_grid_id]
                )
                prev_out = jnp.where(
                    first_visit, jnp.zeros((tm_val, tn), jnp.float32), o_ref[...]
                )
                o_ref[...] = lax.select(store_mask, y, prev_out)

        def a_idx(n_i, grid_id, k_i, gm):
            del n_i
            return gm[2][grid_id], k_i

        def w_idx(n_i, grid_id, k_i, gm):
            return gm[1][grid_id], k_i, n_i

        def o_idx(n_i, grid_id, k_i, gm):
            del k_i
            return gm[2][grid_id], n_i

        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((m_pad_tot, n_pad), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[
                    pl.BlockSpec((tm_val, bk), a_idx),
                    pl.BlockSpec((None, bk, tn), w_idx),
                ],
                out_specs=pl.BlockSpec((tm_val, tn), o_idx),
                grid=(tiles_n, num_active_tiles, tiles_k),
                scratch_shapes=[pltpu.VMEM((tm_val, tn), jnp.float32)],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary", "arbitrary"),
                vmem_limit_bytes=VMEM_LIMIT_BYTES,
            ),
        )(group_metadata, a_pad, w_pad)

    out = lax.cond(
        num_active_tiles > 0,
        _run_pallas,
        lambda _: jnp.zeros((m_pad_tot, n_pad), dtype=jnp.float32),
        None,
    )
    return out[:m_orig, :n_orig]


def mxfp4_fast_gmm_jax(
    a_dec_bf16: jax.Array,
    w_main: tuple[jax.Array, ...],
    group_sizes: jax.Array,
    *,
    packed: bool,
    use_pallas: bool,
    n_dim: int,
    large_tile: bool = False,
) -> jax.Array:
    """CertiSum fast path: exact for certified rows on any FP32-accumulating MXU."""
    k_dim = a_dec_bf16.shape[1]
    if packed:
        wp, ws = w_main
        if use_pallas:
            k_pad = wp.shape[1] * 8
            n_pad = wp.shape[2]
            a_in = (
                jnp.pad(a_dec_bf16, ((0, 0), (0, k_pad - k_dim)))
                if k_pad != k_dim
                else a_dec_bf16
            )
            bk = 512 if (large_tile and k_pad % 512 == 0) else None
            tn = 512 if (large_tile and n_pad % 512 == 0) else None
            return pallas_mxfp4_gmm(
                a_in, wp, ws, group_sizes, bk=bk, tn=tn
            )[:, :n_dim]
        w_dec = unpack_mxfp4_u32_ekn_jax(wp, ws, k_dim, n_dim)
    else:
        (w_dec,) = w_main
        if use_pallas:
            return pallas_bf16_gmm(a_dec_bf16, w_dec, group_sizes)[:, :n_dim]
    return lax.ragged_dot(
        a_dec_bf16, w_dec, group_sizes, preferred_element_type=jnp.float32
    )


def _mxfp4_decoded_expert_weights(
    w_main: tuple[jax.Array, ...],
    ex: jax.Array,
    *,
    packed: bool,
    k_dim: int,
    n_dim: int,
    cols: jax.Array | None = None,
) -> jax.Array:
    """Decoded bf16 `[len(ex), K, N]` (or `[len(ex), K, len(cols)]` with `cols`)."""
    if packed:
        wp, ws = w_main
        wp_e, ws_e = wp[ex], ws[ex]
        if cols is not None:
            wp_e, ws_e = wp_e[:, :, cols], ws_e[:, :, cols]
            n_dim = cols.shape[0]
        return unpack_mxfp4_u32_ekn_jax(wp_e, ws_e, k_dim, n_dim)
    (w_dec,) = w_main
    w_e = w_dec[ex]
    return w_e if cols is None else w_e[:, :, cols]


def _row_exponent_from_amax(mx: jax.Array) -> jax.Array:
    mx_s = jnp.where(mx > jnp.float32(0.0), mx, jnp.float32(1.0))
    return (
        jnp.bitwise_and(
            jnp.right_shift(lax.bitcast_convert_type(mx_s, jnp.int32), jnp.int32(23)),
            jnp.int32(0xFF),
        )
        - jnp.int32(126)
    )


def mxfp4_fb_raw_jax(
    a_dec_f32: jax.Array,
    mx_a: jax.Array,
    w_main: tuple[jax.Array, ...],
    w_fb_mx: jax.Array,
    sorted_eids: jax.Array,
    group_sizes: jax.Array,
    fail: jax.Array,
    *,
    packed: bool,
    n_dim: int,
    use_pallas: bool = False,
    expert_chunk: int = MXFP4_FB_EXPERT_CHUNK,
    cols: jax.Array | None = None,
) -> jax.Array:
    """Raw int32 Ozaki (3, 3, 2) partials `[3, R, N]` for experts with failing rows.

    With `cols` `[S]` int32 only those output columns are computed (`[3, R, S]`);
    every element is bit-identical to the same element of the full-N call.

    Only experts owning at least one failing row are sliced (on the fly, in
    chunks of `expert_chunk`), so the fallback never materializes int8 slices of
    all experts. Rows of other experts get exact zeros. Uses full-K amax
    (`mx_a`, `w_fb_mx`), so partials are exactly summable across K shards.
    """
    r_dim, k_dim = a_dec_f32.shape
    e_cnt = group_sizes.shape[0]
    sa, sw, mo = MXFP4_FB_CFG
    c = int(expert_chunk)
    n_out = n_dim if cols is None else cols.shape[0]
    a_sl, _ = _oz_slice_last_var(OZ.ftz_f32(a_dec_f32), sa, mx_global=mx_a)

    has_fail = (
        jnp.bincount(
            jnp.where(fail, sorted_eids, jnp.int32(e_cnt)), length=e_cnt + 1
        )[:e_cnt]
        > 0
    )
    n_fe = jnp.sum(has_fail).astype(jnp.int32)
    (fail_ex,) = jnp.nonzero(has_fail, size=e_cnt, fill_value=e_cnt)
    fail_ex = jnp.concatenate(
        [fail_ex.astype(jnp.int32), jnp.full((c,), e_cnt, dtype=jnp.int32)]
    )
    g_offsets = jnp.concatenate(
        [jnp.zeros((1,), jnp.int32), jnp.cumsum(group_sizes).astype(jnp.int32)]
    )
    n_chunks = (n_fe + jnp.int32(c - 1)) // jnp.int32(c)

    def body(ci, g_acc):
        ex = lax.dynamic_slice(fail_ex, (ci * jnp.int32(c),), (c,))
        ex_valid = ex < jnp.int32(e_cnt)
        ex_safe = jnp.where(ex_valid, ex, jnp.int32(0))
        starts = jnp.where(ex_valid, g_offsets[ex_safe], jnp.int32(0))
        ends = jnp.where(ex_valid, g_offsets[ex_safe + 1], jnp.int32(0))
        # Invalid (padding) experts collapse to empty groups at the last end.
        prev_end = jnp.int32(0)
        sizes = []
        for j in range(c):
            s_j = jnp.where(ex_valid[j], starts[j], prev_end)
            e_j = jnp.where(ex_valid[j], ends[j], prev_end)
            sizes.append(s_j - prev_end)  # zero-weight gap group
            sizes.append(e_j - s_j)  # chunk expert group
            prev_end = e_j
        sizes.append(jnp.int32(r_dim) - prev_end)  # zero-weight tail group
        gs = jnp.stack(sizes).astype(jnp.int32)

        w_dec = _mxfp4_decoded_expert_weights(
            w_main, ex_safe, packed=packed, k_dim=k_dim, n_dim=n_dim, cols=cols
        )
        w_mx = w_fb_mx[ex_safe] if cols is None else w_fb_mx[ex_safe][:, cols]
        w_sl, _ = slice_moe_w_oz_ekn_jax(w_dec, sw=sw, mx_global=w_mx)
        zero_w = jnp.zeros((1, k_dim, n_out), dtype=jnp.int8)
        w_stack = []
        for s_w in w_sl:
            parts = []
            for j in range(c):
                parts.append(zero_w)
                parts.append(s_w[j : j + 1])
            parts.append(zero_w)
            w_stack.append(jnp.concatenate(parts, axis=0))
        if use_pallas:
            raw = pallas_oz_gmm_row_raw(
                a_sl, tuple(w_stack), gs, sa=sa, sw=sw, mo=mo
            )
        else:
            raw = oz_ragged_dot_row_raw_ref(
                a_sl, tuple(w_stack), gs, sa=sa, sw=sw, mo=mo
            )
        return g_acc + raw

    g0 = jnp.zeros((mo + 1, r_dim, n_out), dtype=jnp.int32)
    return lax.fori_loop(jnp.int32(0), n_chunks, body, g0)


def mxfp4_fb_epilogue_jax(
    g_cat: jax.Array,
    mx_a: jax.Array,
    w_fb_mx: jax.Array,
    sorted_eids: jax.Array,
) -> jax.Array:
    """P87-exact Ozaki (3, 3, 2) FP32 epilogue (matches `ozaki_gemm_v7x`)."""
    acc = None
    for t in range(g_cat.shape[0]):
        gt_f = g_cat[t].astype(jnp.float32)
        term = (
            lax.optimization_barrier(gt_f * jnp.float32(2.0 ** (-7 * t)))
            if t > 0
            else gt_f
        )
        acc = term if acc is None else (acc + term)
    pea = OZ.pow2_f32(_row_exponent_from_amax(mx_a) - jnp.int32(7))
    pew_en = OZ.pow2_f32(_row_exponent_from_amax(w_fb_mx) - jnp.int32(7))
    return lax.optimization_barrier(acc * pea[:, None]) * pew_en[sorted_eids]


def _mxfp4_finish(
    y: jax.Array,
    valid: jax.Array,
    sorted_eids: jax.Array,
    *,
    out_bf16: bool,
    bias_en: jax.Array | None,
) -> jax.Array:
    y = OZ.ftz_f32(y)
    if bias_en is not None:
        y = OZ.ftz_f32(y + OZ.ftz_f32(bias_en.astype(jnp.float32))[sorted_eids])
    y = jnp.where(valid[:, None], y, jnp.float32(0.0))
    return OZ.ftz_bf16(y.astype(jnp.bfloat16)) if out_bf16 else y


def certisum_mxfp4_gmm_jax(
    a_bf16: jax.Array,
    w_main: tuple[jax.Array, ...],
    exp_desc: jax.Array,
    w_fb_mx: jax.Array,
    sorted_eids: jax.Array,
    group_sizes: jax.Array,
    n_valid: jax.Array,
    *,
    n_dim: int,
    packed: bool,
    scale_mode: str = "noclip",
    use_fwht32: bool = False,
    use_pallas: bool = True,
    out_bf16: bool = False,
    bias_en: jax.Array | None = None,
    certisum_dedup: bool = False,
    colfb: tuple[jax.Array, jax.Array] | None = None,
    large_tile: bool = False,
) -> jax.Array:
    """Full-K grouped CertiSum MXFP4 GEMM (TP=1, EP, or column-parallel shards).

    `certisum_dedup` (TPU_ZERO_TIM_CERTISUM_DEDUP) switches to the bit-identical
    live quantizer `mxfp4_quantize_live_jax` (no codes / scales / table gathers).
    `colfb` (TPU_ZERO_TIM_CERTISUM_COLFB): see `_certisum_mxfp4_gmm_from_quant`.
    """
    if certisum_dedup or colfb is not None:
        q = mxfp4_live_act_quant_jax(
            a_bf16, scale_mode=scale_mode, use_fwht32=use_fwht32
        )
        return _certisum_mxfp4_gmm_from_quant(
            *q, w_main, exp_desc, w_fb_mx, sorted_eids, group_sizes, n_valid,
            n_dim=n_dim, packed=packed, use_pallas=use_pallas,
            out_bf16=out_bf16, bias_en=bias_en, colfb=colfb,
            large_tile=large_tile,
        )
    r_dim = a_bf16.shape[0]
    _, _, a_f32, a_bf, a_blk = mxfp4_quantize_blocks_jax(
        a_bf16,
        scale_mode=scale_mode,
        use_fwht32=use_fwht32,
        exp_shift=(-2 if use_fwht32 else 0),
    )
    valid = jnp.arange(r_dim, dtype=jnp.int32) < n_valid
    row_pass = certisum_row_pass_jax(a_blk, exp_desc, sorted_eids)
    fail = valid & (~row_pass)
    y_fast = mxfp4_fast_gmm_jax(
        a_bf, w_main, group_sizes, packed=packed, use_pallas=use_pallas,
        n_dim=n_dim, large_tile=large_tile,
    )
    mx_a = jnp.max(jnp.abs(OZ.ftz_f32(a_f32)), axis=-1)

    def _with_fb(_):
        g = mxfp4_fb_raw_jax(
            a_f32, mx_a, w_main, w_fb_mx, sorted_eids, group_sizes, fail,
            packed=packed, n_dim=n_dim, use_pallas=use_pallas,
        )
        y_fb = mxfp4_fb_epilogue_jax(g, mx_a, w_fb_mx, sorted_eids)
        return jnp.where(fail[:, None], y_fb, y_fast)

    y = lax.cond(jnp.any(fail), _with_fb, lambda _: y_fast, None)
    return _mxfp4_finish(
        y, valid, sorted_eids, out_bf16=out_bf16, bias_en=bias_en
    )


def mxfp4_live_act_quant_jax(
    a_bf16: jax.Array, *, scale_mode: str = "noclip", use_fwht32: bool = False
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, ...], jax.Array]:
    """Per-row live activation quantization + CertiSum row certificate inputs.

    Returns (a_f32 `[R, K]`, a_bf `[R, K]`, row_desc (5 x `[R]`), mx_a `[R]`).
    Every output is row-local, so `f(x)[idx] == f(x[idx])` bit-for-bit; callers
    may quantize the M unique token rows once and gather the `R = M * topk`
    sorted rows afterwards.
    """
    a_f32, a_bf, a_blk = mxfp4_quantize_live_jax(
        a_bf16,
        scale_mode=scale_mode,
        use_fwht32=use_fwht32,
        exp_shift=(-2 if use_fwht32 else 0),
    )
    mx_a = jnp.max(jnp.abs(OZ.ftz_f32(a_f32)), axis=-1)
    return a_f32, a_bf, mxfp4_row_desc_jax(a_blk), mx_a


def _certisum_mxfp4_gmm_from_quant(
    a_f32: jax.Array,
    a_bf: jax.Array,
    a_desc: tuple[jax.Array, ...],
    mx_a: jax.Array,
    w_main: tuple[jax.Array, ...],
    exp_desc: jax.Array,
    w_fb_mx: jax.Array,
    sorted_eids: jax.Array,
    group_sizes: jax.Array,
    n_valid: jax.Array,
    *,
    n_dim: int,
    packed: bool,
    use_pallas: bool,
    out_bf16: bool,
    bias_en: jax.Array | None,
    a_f32_idx: jax.Array | None = None,
    colfb: tuple[jax.Array, jax.Array] | None = None,
    large_tile: bool = False,
) -> jax.Array:
    """`certisum_mxfp4_gmm_jax` body on pre-quantized sorted rows.

    `a_bf`, `a_desc`, `mx_a` are per sorted row `[R]`. `a_f32` is per sorted row
    too unless `a_f32_idx` `[R]` is given, in which case it holds unique rows
    and is gathered lazily inside the (rarely taken) Ozaki fallback branch.

    `colfb = (col_desc [5, E, N], cols [S] int32)` (TPU_ZERO_TIM_CERTISUM_COLFB):
    inside the fallback branch, elements of failing rows for which
    `certisum_elem_pass_jax` proves fast == fallback keep the fast value; the
    fallback is computed only on the static column subset `cols`. If any
    element that still needs the fallback lies outside `cols`, a `lax.cond`
    takes the full fallback. Output is bit-identical to `colfb=None`.
    """
    r_dim = a_bf.shape[0]
    valid = jnp.arange(r_dim, dtype=jnp.int32) < n_valid
    row_pass = certisum_row_pass_from_desc_jax(a_desc, exp_desc, sorted_eids)
    fail = valid & (~row_pass)
    y_fast = mxfp4_fast_gmm_jax(
        a_bf, w_main, group_sizes, packed=packed, use_pallas=use_pallas,
        n_dim=n_dim, large_tile=large_tile,
    )

    def _full_fb(_):
        a_rows = a_f32 if a_f32_idx is None else a_f32[a_f32_idx]
        g = mxfp4_fb_raw_jax(
            a_rows, mx_a, w_main, w_fb_mx, sorted_eids, group_sizes, fail,
            packed=packed, n_dim=n_dim, use_pallas=use_pallas,
        )
        y_fb = mxfp4_fb_epilogue_jax(g, mx_a, w_fb_mx, sorted_eids)
        return jnp.where(fail[:, None], y_fb, y_fast)

    if colfb is None:
        _with_fb = _full_fb
    else:
        col_desc, cols = colfb

        def _with_fb(_):
            ok = certisum_elem_pass_jax(
                a_desc, mx_a, col_desc, w_fb_mx, sorted_eids,
                k_dim=a_bf.shape[1],
            )
            need = fail[:, None] & (~ok)
            in_s = jnp.zeros((n_dim,), jnp.bool_).at[cols].set(True)
            outside = jnp.any(need & (~in_s)[None, :])

            def _col_fb(_):
                need_s = need[:, cols]
                fail_s = jnp.any(need_s, axis=-1)
                a_rows = a_f32 if a_f32_idx is None else a_f32[a_f32_idx]
                g = mxfp4_fb_raw_jax(
                    a_rows, mx_a, w_main, w_fb_mx, sorted_eids, group_sizes, fail_s,
                    packed=packed, n_dim=n_dim, use_pallas=use_pallas, cols=cols,
                )
                y_fb_s = mxfp4_fb_epilogue_jax(g, mx_a, w_fb_mx[:, cols], sorted_eids)
                return y_fast.at[:, cols].set(
                    jnp.where(need_s, y_fb_s, y_fast[:, cols])
                )

            return lax.cond(outside, _full_fb, _col_fb, None)

    y = lax.cond(jnp.any(fail), _with_fb, lambda _: y_fast, None)
    return _mxfp4_finish(
        y, valid, sorted_eids, out_bf16=out_bf16, bias_en=bias_en
    )


# ---------------- K-sharded (row-parallel) w2 stages for TP_moe > 1 -----------


def certisum_mxfp4_rowpar_stage_a_jax(
    a_bf16_loc: jax.Array,
    w_main: tuple[jax.Array, ...],
    group_sizes: jax.Array,
    *,
    n_dim: int,
    packed: bool,
    scale_mode: str = "noclip",
    use_fwht32: bool = False,
    use_pallas: bool = True,
    certisum_dedup: bool = False,
    large_tile: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Local K-shard: fast partial `[R, N]` f32, block desc `[4, R, nb_loc]`, amax `[R]`.

    Caller: AllGather(blk, dim=-1), AllReduce(MAX, amax), AllReduce(SUM, y_fast)
    over `moe_tp`. Certified partials are exact, so their FP32 sum is exact.
    """
    qkw = dict(
        scale_mode=scale_mode,
        use_fwht32=use_fwht32,
        exp_shift=(-2 if use_fwht32 else 0),
    )
    if certisum_dedup:
        a_f32, a_bf, a_blk = mxfp4_quantize_live_jax(a_bf16_loc, **qkw)
    else:
        _, _, a_f32, a_bf, a_blk = mxfp4_quantize_blocks_jax(a_bf16_loc, **qkw)
    y_fast = mxfp4_fast_gmm_jax(
        a_bf, w_main, group_sizes, packed=packed, use_pallas=use_pallas,
        n_dim=n_dim, large_tile=large_tile,
    )
    mx_a = jnp.max(jnp.abs(OZ.ftz_f32(a_f32)), axis=-1)
    return y_fast, a_blk, mx_a


def certisum_mxfp4_rowpar_stage_b_jax(
    a_bf16_loc: jax.Array,
    a_blk_full: jax.Array,
    mx_a_global: jax.Array,
    w_main: tuple[jax.Array, ...],
    exp_desc: jax.Array,
    w_fb_mx: jax.Array,
    sorted_eids: jax.Array,
    group_sizes: jax.Array,
    n_valid: jax.Array,
    *,
    n_dim: int,
    packed: bool,
    scale_mode: str = "noclip",
    use_fwht32: bool = False,
    use_pallas: bool = False,
    certisum_dedup: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Global certificate + local raw int32 fallback partials.

    Returns fail `[R]` int32 (identical on all `moe_tp` ranks) and
    `[3, R, N]` int32 partials (zeros when no row fails). Caller AllReduces the
    partials with SUM unconditionally (consistent collectives across ranks).
    """
    r_dim = a_bf16_loc.shape[0]
    qkw = dict(
        scale_mode=scale_mode,
        use_fwht32=use_fwht32,
        exp_shift=(-2 if use_fwht32 else 0),
    )
    if certisum_dedup:
        a_f32, _, _ = mxfp4_quantize_live_jax(a_bf16_loc, **qkw)
    else:
        _, _, a_f32, _, _ = mxfp4_quantize_blocks_jax(a_bf16_loc, **qkw)
    valid = jnp.arange(r_dim, dtype=jnp.int32) < n_valid
    row_pass = certisum_row_pass_jax(a_blk_full, exp_desc, sorted_eids)
    fail = valid & (~row_pass)
    zeros = jnp.zeros((MXFP4_FB_CFG[2] + 1, r_dim, n_dim), dtype=jnp.int32)
    g = lax.cond(
        jnp.any(fail),
        lambda _: mxfp4_fb_raw_jax(
            a_f32, mx_a_global, w_main, w_fb_mx, sorted_eids, group_sizes, fail,
            packed=packed, n_dim=n_dim, use_pallas=use_pallas,
        ),
        lambda _: zeros,
        None,
    )
    return fail.astype(jnp.int32), g


def certisum_mxfp4_rowpar_epilogue_jax(
    y_fast_global: jax.Array,
    fail_i32: jax.Array,
    g_fb_global: jax.Array,
    mx_a_global: jax.Array,
    w_fb_mx: jax.Array,
    sorted_eids: jax.Array,
    n_valid: jax.Array,
    *,
    out_bf16: bool = False,
    bias_en: jax.Array | None = None,
) -> jax.Array:
    r_dim = y_fast_global.shape[0]
    valid = jnp.arange(r_dim, dtype=jnp.int32) < n_valid
    fail = fail_i32 != jnp.int32(0)
    y_fb = mxfp4_fb_epilogue_jax(g_fb_global, mx_a_global, w_fb_mx, sorted_eids)
    y = jnp.where(fail[:, None], y_fb, y_fast_global)
    return _mxfp4_finish(
        y, valid, sorted_eids, out_bf16=out_bf16, bias_en=bias_en
    )


# ---------------- Hybrid MoE forward building blocks --------------------------


def _hybrid_sort_local(
    topk_ids_i32: jax.Array, experts_start_i32: jax.Array, e_loc: int
) -> tuple[jax.Array, ...]:
    topk = topk_ids_i32.shape[1]
    flat_e = topk_ids_i32.reshape(-1)
    local_e = flat_e - experts_start_i32
    is_local = (local_e >= jnp.int32(0)) & (local_e < jnp.int32(e_loc))
    bucket_e = jnp.where(is_local, local_e, jnp.int32(e_loc))
    order = jnp.argsort(bucket_e, stable=True).astype(jnp.int32)
    sorted_bucket = bucket_e[order]
    counts = jnp.bincount(sorted_bucket, length=e_loc + 1).astype(jnp.int32)
    group_sizes = counts[:e_loc]
    n_local = jnp.sum(group_sizes).astype(jnp.int32)
    sorted_local_e = jnp.minimum(sorted_bucket, jnp.int32(e_loc - 1))
    tok_idx = (order // jnp.int32(topk)).astype(jnp.int32)
    return order, sorted_local_e, group_sizes, n_local, tok_idx, is_local


def hybrid_moe_w13_act_jax(
    x_bf16: jax.Array,
    topk_ids_i32: jax.Array,
    experts_start_i32: jax.Array,
    w13_main: tuple[jax.Array, ...],
    w13_desc: jax.Array,
    w13_fb_mx: jax.Array,
    *,
    n13: int,
    packed: bool,
    scale_mode: str = "noclip",
    use_fwht32: bool = False,
    use_pallas: bool = True,
    w13_bias: jax.Array | None = None,
    pallas_silu: bool = False,
    certisum_dedup: bool = False,
    w13_colfb: tuple[jax.Array, jax.Array] | None = None,
    large_tile: bool = False,
) -> tuple[jax.Array, ...]:
    """Local experts: CertiSum w13 -> canonical SwiGLU.

    `certisum_dedup` quantizes / certifies the M token rows once and gathers the
    `R = M * topk` sorted rows afterwards (bit-identical: every quantity is
    row-local). `pallas_silu` uses the fused Mosaic SwiGLU (bit-identical).

    Returns (act_sorted bf16 `[R, I_loc]` with invalid rows zeroed, order,
    sorted_local_e, group_sizes, n_local, is_local int32 `[R]`).
    """
    e_loc = w13_desc.shape[1]
    order, sorted_e, group_sizes, n_local, tok_idx, is_local = _hybrid_sort_local(
        topk_ids_i32, experts_start_i32, e_loc
    )
    if certisum_dedup:
        x_f32, x_bf, x_desc, x_mx = mxfp4_live_act_quant_jax(
            OZ.ftz_bf16(x_bf16), scale_mode=scale_mode, use_fwht32=use_fwht32
        )
        gu = _certisum_mxfp4_gmm_from_quant(
            x_f32, x_bf[tok_idx], tuple(d[tok_idx] for d in x_desc), x_mx[tok_idx],
            w13_main, w13_desc, w13_fb_mx, sorted_e, group_sizes, n_local,
            n_dim=n13, packed=packed, use_pallas=use_pallas, out_bf16=True,
            bias_en=w13_bias, a_f32_idx=tok_idx, colfb=w13_colfb,
            large_tile=large_tile,
        )
    else:
        a_sorted = OZ.ftz_bf16(x_bf16)[tok_idx]
        gu = certisum_mxfp4_gmm_jax(
            a_sorted, w13_main, w13_desc, w13_fb_mx, sorted_e, group_sizes, n_local,
            n_dim=n13, packed=packed, scale_mode=scale_mode, use_fwht32=use_fwht32,
            use_pallas=use_pallas, out_bf16=True, bias_en=w13_bias, colfb=w13_colfb,
            large_tile=large_tile,
        )
    act = PO.silu_mul_sw_dispatch(gu, use_pallas=pallas_silu)
    valid = jnp.arange(act.shape[0], dtype=jnp.int32) < n_local
    act = jnp.where(valid[:, None], act, jnp.zeros_like(act))
    return act, order, sorted_e, group_sizes, n_local, is_local.astype(jnp.int32)


def hybrid_scatter_slots_i32(
    ye_sorted_f32: jax.Array,
    order: jax.Array,
    is_local_i32: jax.Array,
    *,
    num_tokens: int,
    topk: int,
) -> jax.Array:
    """Scatter sorted expert rows to disjoint bitcast int32 `[M, topk, H]` slots."""
    h_dim = ye_sorted_f32.shape[-1]
    ye_slots = (
        jnp.zeros((num_tokens * topk, h_dim), dtype=jnp.float32)
        .at[order]
        .set(OZ.ftz_f32(ye_sorted_f32))
        .reshape(num_tokens, topk, h_dim)
    )
    mask = is_local_i32.reshape(num_tokens, topk, 1) != jnp.int32(0)
    ye_i32 = lax.bitcast_convert_type(OZ.ftz_f32(ye_slots), jnp.int32)
    return jnp.where(mask, ye_i32, jnp.int32(0))


def hybrid_moe_forward_local_jax(
    x_bf16: jax.Array,
    topk_ids_i32: jax.Array,
    experts_start_i32: jax.Array,
    w13_main: tuple[jax.Array, ...],
    w13_desc: jax.Array,
    w13_fb_mx: jax.Array,
    w2_main: tuple[jax.Array, ...],
    w2_desc: jax.Array,
    w2_fb_mx: jax.Array,
    *,
    n13: int,
    h_dim: int,
    packed: bool,
    scale_mode: str = "noclip",
    use_fwht32: bool = False,
    use_pallas: bool = True,
    w13_bias: jax.Array | None = None,
    w2_bias: jax.Array | None = None,
    pallas_silu: bool = False,
    certisum_dedup: bool = False,
    w13_colfb: tuple[jax.Array, jax.Array] | None = None,
    w2_colfb: tuple[jax.Array, jax.Array] | None = None,
    large_tile: bool = False,
) -> jax.Array:
    """Full-K local-expert Hybrid MoE (TP=1 or EP) -> disjoint int32 `[M, topk, H]`.

    For TP=1 (`experts_start=0`, all experts local) callers bitcast and combine
    directly; for EP they AllReduce(SUM, int32) across EP first.
    """
    m = x_bf16.shape[0]
    topk = topk_ids_i32.shape[1]
    act, order, sorted_e, group_sizes, n_local, is_local = hybrid_moe_w13_act_jax(
        x_bf16, topk_ids_i32, experts_start_i32, w13_main, w13_desc, w13_fb_mx,
        n13=n13, packed=packed, scale_mode=scale_mode, use_fwht32=use_fwht32,
        use_pallas=use_pallas, w13_bias=w13_bias, pallas_silu=pallas_silu,
        certisum_dedup=certisum_dedup, w13_colfb=w13_colfb,
        large_tile=large_tile,
    )
    ye = certisum_mxfp4_gmm_jax(
        act, w2_main, w2_desc, w2_fb_mx, sorted_e, group_sizes, n_local,
        n_dim=h_dim, packed=packed, scale_mode=scale_mode, use_fwht32=use_fwht32,
        use_pallas=use_pallas, out_bf16=False, bias_en=w2_bias,
        certisum_dedup=certisum_dedup, colfb=w2_colfb,
        large_tile=large_tile,
    )
    return hybrid_scatter_slots_i32(ye, order, is_local, num_tokens=m, topk=topk)


def hybrid_moe_forward_tp1_jax(
    x_bf16: jax.Array,
    topk_weights_f32: jax.Array,
    topk_ids_i32: jax.Array,
    w13_main: tuple[jax.Array, ...],
    w13_desc: jax.Array,
    w13_fb_mx: jax.Array,
    w2_main: tuple[jax.Array, ...],
    w2_desc: jax.Array,
    w2_fb_mx: jax.Array,
    *,
    fixed_combine: str = "0",
    **kwargs,
) -> jax.Array:
    """TP=1 non-EP Hybrid Zero-TIM 2.0 MoE -> `[M, H]` float32 (P87 contract)."""
    ye_i32 = hybrid_moe_forward_local_jax(
        x_bf16, topk_ids_i32, jnp.int32(0), w13_main, w13_desc, w13_fb_mx,
        w2_main, w2_desc, w2_fb_mx, **kwargs,
    )
    ye_f32 = lax.bitcast_convert_type(ye_i32, jnp.float32)
    return _dispatch_moe_combine_f32(
        ye_f32, topk_weights_f32, fixed_combine=fixed_combine
    )

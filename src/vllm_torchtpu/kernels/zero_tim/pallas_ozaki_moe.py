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

    act_sorted = OZ.silu_mul_sw(gu_sorted)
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
    return canon_moe_combine_f32(ye_slots, topk_weights_f32)


def ozaki_moe_w13_act_tp(
    x_bf16: jax.Array,
    topk_ids_i32: jax.Array,
    w13_sl: tuple[jax.Array, ...],
    w13_pew: jax.Array,
    *,
    lin_cfg: tuple[int, int, int],
    use_pallas: bool = True,
    w13_bias: jax.Array | None = None,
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

    act_sorted = OZ.silu_mul_sw(gu_sorted)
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
    return canon_moe_combine_f32(ye_slots, topk_weights_f32)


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

    act_sorted = OZ.silu_mul_sw(gu_sorted)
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

    act_sorted = OZ.silu_mul_sw(gu_sorted)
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

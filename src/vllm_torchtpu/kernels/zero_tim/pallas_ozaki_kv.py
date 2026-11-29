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
"""Pre-sliced Ozaki KV cache for Zero-TIM paged attention (pure-JAX leaf).

The P63 kernel (`pallas_ozaki.pallas_ozaki_rpa_5d`) re-slices every bf16 K/V
page into Ozaki int8 slices on every step. Here a page is sliced ONCE, when it
is sealed (the step that writes its slot 127), and its bf16 K/V tiles are then
overwritten in place by the slices:

  open page   (tokens still arriving):  token t = 16-row group t of the first
                                        R = 16 * ceil(2H / 16) slots, rows
                                        (K_0, V_0, K_1, V_1, ...) in bf16
  sealed page (all 128 tokens final):   slot h*sk + j        = K^T slice j [d, tok]
                                        slot E = H*sk        = exponents (row h: e_k[tok],
                                                               row H + h: e_v[d])
                                        slot E + 1 + h*sv + j = V slice j [tok, d]

Every slot is one 128x128 bf16 tile of the `[num_blocks, n_slots, 1, 128, 128]`
cache (n_slots = max(H * (sk + sv) + 1, R)); slice values |q| <= 127 and exponents are
exact bf16 integers. One step of one layer is:

  1. write the new tokens' bf16 K/V rows (open view),
  2. attention: pages sealed BEFORE this step ((kb + 1) * 128 <= kv_len - q_len)
     read slices; every other page (open, or filled during this step) runs the
     exact P63 bf16 path ([A23] masked block V, or P7 per-token V), so
     Prefill[t] == Decode[t] semantics are unchanged,
  3. seal: pages whose slot 127 was written in this step are sliced from their
     bf16 tiles and overwritten (Pallas, in place, ordered after step 2).

`open_page_mode="p29_trainer"` (W8-Oz modes with the pre-sliced cache) instead
follows the P29/P61 Zero-TIM trainer attention (`p7_causal_attn_var_tpu`): the
query's own page uses an exact FP32 per-token P x V tree (no Ozaki), pages
before it use the sealed Ozaki slices, and keys are merged per 512-token
segment (online softmax restarts every 4 pages; segments are merged at the end).

Slicing is exact (amax, power-of-two scale, trunc), so stored slices equal the
P63 in-kernel slices bit for bit, and bf16 x bf16 -> f32 MXU dots of |q| <= 127
over K = 128 (summed over <= 3 slice pairs) stay exact integers < 2^24, equal to
the int8 -> int32 reference. Stale rows of recycled pages are only touched by
the bf16 path, which masks them exactly like P63.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.zero_tim import ozaki_ops as OZ
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki as PO
from vllm_torchtpu.kernels.zero_tim.mode_spec import presliced_kv_n_slots

PAGE = 128


def open_rows_per_token(h_kv: int) -> int:
    """bf16 rows per token in the open-page view: K_h/V_h interleaved, padded to 16.

    16 bf16 rows = one (16, 128) HBM tile row-group, so one token's K/V is one
    word-aligned scatter window (no sub-word writes, no relayout) and, in VMEM,
    K_h and V_h share one uint32 row.
    """
    return -(-2 * h_kv // 16) * 16


@dataclasses.dataclass(frozen=True)
class PreslicedKVLayout:
    """Slot map of one pre-sliced KV page (see module docstring)."""

    h_kv: int
    sk: int
    sv: int
    # Keep the bf16 open view when sealing: the slices go after it instead of
    # over it. Required by speculative decoding, where a draft may write slot
    # 127 (sealing the page) and then be rejected: the page is open again and
    # must still hold its bf16 K/V (see `mode_spec.presliced_kv_n_slots`).
    keep_open: bool = False

    @classmethod
    def for_n_slots(cls, h_kv: int, sk: int, sv: int, n_slots: int) -> "PreslicedKVLayout":
        """The layout whose page has `n_slots` slots (raises if neither fits)."""
        for keep_open in (False, True):
            if presliced_kv_n_slots(h_kv, sk, sv, keep_open_view=keep_open) == n_slots:
                return cls(h_kv, sk, sv, keep_open)
        raise ValueError(f"no pre-sliced KV layout with {n_slots} slots ({h_kv=}, {sk=}, {sv=})")

    @property
    def rows_tok(self) -> int:
        return open_rows_per_token(self.h_kv)

    @property
    def slices0(self) -> int:
        """First slot of the sealed slices (K^T slices, exponent, V slices)."""
        return self.rows_tok if self.keep_open else 0

    @property
    def slot_e(self) -> int:
        return self.slices0 + self.h_kv * self.sk

    @property
    def vs0(self) -> int:
        return self.slot_e + 1

    @property
    def n_slots(self) -> int:
        end = self.vs0 + self.h_kv * self.sv
        n = end if self.keep_open else max(end, self.rows_tok)
        assert n == presliced_kv_n_slots(
            self.h_kv, self.sk, self.sv, keep_open_view=self.keep_open
        )
        return n

    def kt(self, h: int, j: int) -> int:
        return self.slices0 + h * self.sk + j

    def vs(self, h: int, j: int) -> int:
        return self.vs0 + h * self.sv + j


# ============================ XLA-side helpers ===============================


def _exp_of_amax(mx: jax.Array) -> jax.Array:
    mx_s = jnp.where(mx > jnp.float32(0.0), mx, jnp.float32(1.0))
    return (
        jnp.bitwise_and(
            jnp.right_shift(lax.bitcast_convert_type(mx_s, jnp.int32), jnp.int32(23)),
            jnp.int32(0xFF),
        )
        - jnp.int32(126)
    )


def slice_along(xf: jax.Array, s: int, axis: int) -> tuple[list[jax.Array], jax.Array]:
    """Exact Ozaki slicing of f32 `xf` with one exponent per line along `axis`.

    Bitwise identical to `pallas_ozaki._mosaic_oz_slice_2d` / `ozaki_ops.oz3_slice_2d`
    applied to lines along `axis`. Returns s exact-integer f32 slices and the
    int32 exponent (axis kept with size 1).
    """
    mx = jnp.max(jnp.abs(xf), axis=axis, keepdims=True)
    e = _exp_of_amax(mx)
    y = OZ.oz_scale_pow2_7_minus_e(xf, e)
    sl = []
    for r in range(s):
        q = jnp.trunc(y)
        sl.append(q)
        if r + 1 < s:
            y = (y - q) * jnp.float32(128.0)
    return sl, e


def token_positions(seq_lens, bt_2d, query_start_loc, num_reqs, t_pad):
    """Per-token (valid, blk_id, p_off) for the ragged batch (P63 contract)."""
    max_num_seqs = seq_lens.shape[0]
    t_ar = jnp.arange(t_pad, dtype=jnp.int32)
    total_valid_toks = query_start_loc[num_reqs]
    valid_tok = t_ar < total_valid_toks
    r_ar = jnp.arange(max_num_seqs, dtype=jnp.int32)
    q_ends = jnp.where(r_ar < num_reqs, query_start_loc[1:], total_valid_toks)
    r_of_t = jnp.searchsorted(q_ends, t_ar, side="right").astype(jnp.int32)
    r_safe = jnp.clip(r_of_t, jnp.int32(0), jnp.int32(max_num_seqs - 1))
    q_s = query_start_loc[r_safe]
    q_len = query_start_loc[r_safe + 1] - q_s
    pos = (seq_lens[r_safe] - q_len) + (t_ar - q_s)
    p_idx = jnp.clip(pos // jnp.int32(PAGE), 0, bt_2d.shape[1] - 1)
    p_off = jnp.clip(pos % jnp.int32(PAGE), 0, PAGE - 1)
    blk_id = bt_2d[r_safe, p_idx]
    return valid_tok, blk_id, p_off


def write_tokens(kv, k_clean, v_clean, valid, blk_id, p_off, lay: PreslicedKVLayout):
    """Write new tokens' bf16 K/V into the open-page view (one full row-group per token).

    kv: [nb, n_slots, 1, 128, 128]; viewed as [nb, n_slots * 128 / R, R, 128] (a
    bitcast: R = 16 bf16 rows is one HBM tile row-group) so the scatter has one
    index per token and a full minor window, like P63's `_scatter_kv_vectorized`.
    """
    nb, n_slots, _, page, d = kv.shape
    t_pad, h, _ = k_clean.shape
    r = lay.rows_tok
    blk_w = jnp.where(valid, blk_id, jnp.int32(nb))  # OOB -> dropped
    kv_tok = jnp.stack([k_clean, v_clean], axis=2).reshape(t_pad, 2 * h, d)  # K0 V0 K1 V1 ..
    if r > 2 * h:
        kv_tok = jnp.pad(kv_tok, ((0, 0), (0, r - 2 * h), (0, 0)))
    kvg = kv.reshape(nb, n_slots * page // r, r, d)
    kvg = kvg.at[blk_w, p_off].set(kv_tok, mode="drop")
    return kvg.reshape(kv.shape)


def open_view_xla(kv: jax.Array, lay: PreslicedKVLayout) -> tuple[jax.Array, jax.Array]:
    """(K, V) [nb, H, tok, d] of the open-page view (meaningful for open pages only)."""
    nb, n_slots, _, page, d = kv.shape
    r = lay.rows_tok
    g = kv.reshape(nb, n_slots * page // r, r, d)[:, :PAGE]  # [nb, tok, R, d]
    k = jnp.transpose(g[:, :, 0 : 2 * lay.h_kv : 2], (0, 2, 1, 3))
    v = jnp.transpose(g[:, :, 1 : 2 * lay.h_kv : 2], (0, 2, 1, 3))
    return k, v


def seal_list(valid, blk_id, p_off, t_pad: int, max_num_seqs: int, num_blocks: int):
    """Block ids whose slot 127 was written this step, padded with -1 (static size)."""
    n_seal = int(min(t_pad, t_pad // PAGE + max_num_seqs))
    (idx,) = jnp.nonzero(valid & (p_off == PAGE - 1), size=n_seal, fill_value=t_pad)
    return jnp.where(idx < t_pad, blk_id[jnp.minimum(idx, t_pad - 1)], jnp.int32(-1))


def seal_pages_xla(kv: jax.Array, blk: jax.Array, lay: PreslicedKVLayout) -> jax.Array:
    """Reference (pure XLA) seal of pages `blk` [S] (-1 = none). Used by tests."""
    num_blocks, _, _, _, d = kv.shape
    h = lay.h_kv
    safe = jnp.clip(blk, 0, num_blocks - 1)
    k_all, v_all = open_view_xla(kv[safe], lay)
    ksl, ek = slice_along(k_all.astype(jnp.float32), lay.sk, axis=3)  # ek [S, H, tok, 1]
    vsl, ev = slice_along(v_all.astype(jnp.float32), lay.sv, axis=2)  # ev [S, H, 1, d]
    n = blk.shape[0]
    if d == PAGE:
        kt = jnp.stack([jnp.swapaxes(q, 2, 3) for q in ksl], axis=2).reshape(
            n, h * lay.sk, PAGE, d
        )
    else:
        # For d=256, keep K slices non-transposed [tok=128, d=256] and read with _BNT.
        kt = jnp.stack(ksl, axis=2).reshape(n, h * lay.sk, PAGE, d)
    vs = jnp.stack(vsl, axis=2).reshape(n, h * lay.sv, PAGE, d)
    e = jnp.zeros((n, PAGE, d), jnp.float32)
    e = e.at[:, 0:h, :PAGE].set(ek[..., 0].astype(jnp.float32))
    e = e.at[:, h : 2 * h, :].set(ev[:, :, 0, :].astype(jnp.float32))
    page = jnp.concatenate([kt, e[:, None], vs], axis=1)
    n_out = lay.n_slots - lay.slices0
    if page.shape[1] < n_out:
        page = jnp.pad(page, ((0, 0), (0, n_out - page.shape[1]), (0, 0), (0, 0)))
    page = page.astype(kv.dtype)  # [S, n_slots - slices0, 128, d]
    blk_d = jnp.where(blk >= 0, blk, num_blocks)
    return kv.at[blk_d, lay.slices0 :, 0].set(page, mode="drop")


def presliced_from_bf16_cache(kv5d: jax.Array, sealed: jax.Array, lay: PreslicedKVLayout) -> jax.Array:
    """Test/bench helper: P63 5D bf16 cache -> pre-sliced cache with `sealed` [nb] pages sealed.

    Unsealed pages keep the bf16 open view; everything else holds 100.0 garbage.
    """
    nb, page, g, p, d = kv5d.shape
    h = lay.h_kv
    flat = kv5d.reshape(nb, page, g * p, d)
    k = jnp.transpose(flat[:, :, 0 : 2 * h : 2, :], (0, 2, 1, 3))  # [nb, H, tok, d]
    v = jnp.transpose(flat[:, :, 1 : 2 * h : 2, :], (0, 2, 1, 3))
    r = lay.rows_tok
    out = jnp.full((nb, lay.n_slots * page // r, r, d), 100.0, jnp.bfloat16)
    kv_tok = jnp.stack([jnp.transpose(k, (0, 2, 1, 3)), jnp.transpose(v, (0, 2, 1, 3))], axis=3)
    out = out.at[:, :PAGE, 0 : 2 * h].set(kv_tok.reshape(nb, page, 2 * h, d))
    out = out.reshape(nb, lay.n_slots, 1, page, d)
    blk = jnp.where(sealed, jnp.arange(nb, dtype=jnp.int32), -1)
    return seal_pages_xla(out, blk, lay)


# ============================ Mosaic helpers =================================


def _pe_from_e(e: jax.Array) -> jax.Array:
    return PO._mosaic_pow2_f32(e - jnp.int32(7))


def _slice_with_amax(xf, mx, s):
    mx_s = jnp.where(mx > jnp.float32(0.0), mx, jnp.float32(1.0))
    e = (
        jnp.bitwise_and(
            jnp.right_shift(lax.bitcast_convert_type(mx_s, jnp.int32), jnp.int32(23)),
            jnp.int32(0xFF),
        )
        - jnp.int32(126)
    )
    y = PO._mosaic_oz_scale_7_minus_e(xf, e)
    sl = []
    for r in range(s):
        q = jnp.trunc(y)
        sl.append(q)
        if r + 1 < s:
            y = (y - q) * jnp.float32(128.0)
    return sl, e


def _tree_sum_128_lanes(x: jax.Array) -> jax.Array:
    """`pallas_ozaki._mosaic_tree_sum_128_cols` on full vregs, broadcast to all lanes.

    Level k adds lane i + 64/2^k into lane i (same pairs, same order as the
    halving slices), so lane 0 holds the bitwise-identical pairwise sum.
    """
    ax = x.ndim - 1
    for half in (64, 32, 16, 8, 4, 2, 1):
        x = x + pltpu.roll(x, PAGE - half, ax)
    return jnp.broadcast_to(x[..., 0:1], x.shape)


SEG_PAGES = 4  # P29/P61 trainer K_SEG = 512 tokens


def _tree_sum_128_rows(x: jax.Array) -> jax.Array:
    """P29 `_tree_sum_128_axis0` over axis -2 (128 rows) -> [..., 1, N] (same pairs and order)."""
    for half in (64, 32, 16, 8):
        x = x[..., :half, :] + x[..., half:, :]
    ax = x.ndim - 2
    for k in (4, 6, 7):  # rows i + 4, i + 2, i + 1 within the last 8-row tile
        x = x + pltpu.roll(x, k, ax)
    return x[..., 0:1, :]


# In a (16, 128) bf16 VMEM tile, rows 2i and 2i + 1 share uint32 sublane row i;
# the even row is the low half.
_EVEN_ROW_LOW = True


def _open_kv_f32(u32_ref, h: int, lay: PreslicedKVLayout, n_d: int = 1):
    """(K_h, V_h) [tok, d] f32 of an open page from its uint32 VMEM view.

    u32_ref: [n_d, >= rows_tok, 64, 128] uint32 view of the page's first slots,
    split into `n_d = d // 128` contiguous 128-lane slices so the base VMEM
    memref always has minor dim 128 (required by Mosaic `bitcast`).
    Token t / head h lives in uint32 row (t % tps) * (R / 2) + h of slot t // tps.
    """
    r = lay.rows_tok
    tps = PAGE // r
    k_cols, v_cols = [], []
    for c in range(n_d):
        parts = [u32_ref[c, s, pl.ds(h, tps, stride=r // 2), :] for s in range(r)]
        u = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)  # [tok, 128]
        lo = lax.bitcast_convert_type(jnp.left_shift(u, jnp.uint32(16)), jnp.float32)
        hi = lax.bitcast_convert_type(jnp.bitwise_and(u, jnp.uint32(0xFFFF0000)), jnp.float32)
        kc, vc = (lo, hi) if _EVEN_ROW_LOW else (hi, lo)
        k_cols.append(kc)
        v_cols.append(vc)
    if n_d == 1:
        return k_cols[0], v_cols[0]
    return jnp.concatenate(k_cols, axis=-1), jnp.concatenate(v_cols, axis=-1)


def _stack_rows(sl_f32, rows: int, valid_rows=None):
    """Place slice i's first `rows` rows at rows [i*rows, (i+1)*rows) of one tile.

    Rows >= `rows` of every slice must be zero (or are zeroed via `valid_rows`), so
    the rolled slices do not overlap and the sum is an exact placement.
    """
    out = None
    for i, q in enumerate(sl_f32):
        if valid_rows is not None:
            q = jnp.where(valid_rows, q, jnp.float32(0.0))
        if i:
            q = pltpu.roll(q, i * rows, q.ndim - 2)
        out = q if out is None else out + q
    return out.astype(jnp.bfloat16)


_BNN = (((2,), (1,)), ((0,), (0,)))  # [B, m, k] x [B, k, n]
_BNT = (((2,), (2,)), ((0,), (0,)))  # [B, m, k] x [B, n, k]


def _combine_stacked(g, sa: int, rows: int, mo: int, pea, peb):
    """g: [H, nb, R, N] = A_stack @ B_j. Canonical term sums with block i rolled to rows [0, rows)."""
    m = g.shape[2]
    acc = None
    for t in range(mo + 1):
        gt = None
        for i in range(sa):
            j = t - i
            if 0 <= j < g.shape[1]:
                x = g[:, j]
                if i:
                    x = pltpu.roll(x, (m - i * rows) % m, x.ndim - 2)
                gt = x if gt is None else gt + x
        if gt is not None:
            term = gt * jnp.float32(2.0 ** (-7 * t)) if t > 0 else gt
            acc = term if acc is None else acc + term
    return (acc * pea) * peb


def _combine_pairs(g, sa: int, sb: int, mo: int, pea, peb):
    """g[(i, j)] = A_i @ B_j (f32 exact ints). Canonical term order, then (*pea)*peb."""
    acc = None
    for t in range(mo + 1):
        gt = None
        for i in range(sa):
            j = t - i
            if 0 <= j < sb and (i, j) in g:
                gt = g[i, j] if gt is None else gt + g[i, j]
        if gt is not None:
            term = gt * jnp.float32(2.0 ** (-7 * t)) if t > 0 else gt
            acc = term if acc is None else acc + term
    return (acc * pea) * peb


# ============================ Seal kernel ====================================


def seal_pages_pallas(kv: jax.Array, blk: jax.Array, lay: PreslicedKVLayout, after: jax.Array) -> jax.Array:
    """Seal pages `blk` [S] (-1 = none) in place. `after` only orders this op after its producer."""
    num_blocks, n_slots, _, page, d = kv.shape
    n_d = d // PAGE
    h = lay.h_kv
    r = lay.rows_tok
    n = blk.shape[0]

    def kernel(blk_ref, after_ref, kv_in_ref, kv_out_ref, in_buf, out_buf, e_buf, sem):
        del after_ref, kv_in_ref

        def body(i, _):
            b = blk_ref[i]

            @pl.when(b >= 0)
            def _seal():
                cps_in = [
                    pltpu.make_async_copy(
                        kv_out_ref.at[b, pl.ds(0, r), 0, :, pl.ds(c * PAGE, PAGE)],
                        in_buf.at[c],
                        sem.at[c],
                    )
                    for c in range(n_d)
                ]
                for cp in cps_in:
                    cp.start()
                for cp in cps_in:
                    cp.wait()
                e_buf[...] = jnp.zeros((PAGE, d), jnp.float32)
                out_buf[...] = jnp.zeros(out_buf.shape, out_buf.dtype)
                in_u32 = in_buf.bitcast(jnp.uint32)
                for hh in range(h):
                    kf, vf = _open_kv_f32(in_u32, hh, lay, n_d)  # [tok, d]
                    ksl, ek = _slice_with_amax(kf, jnp.max(jnp.abs(kf), axis=1, keepdims=True), lay.sk)
                    for j in range(lay.sk):
                        out_buf[lay.kt(hh, j), 0] = (
                            ksl[j].T.astype(jnp.bfloat16)
                            if d == PAGE
                            else ksl[j].astype(jnp.bfloat16)
                        )
                    e_buf[pl.ds(hh, 1), pl.ds(0, PAGE)] = ek.astype(jnp.float32).T
                    vsl, ev = _slice_with_amax(vf, jnp.max(jnp.abs(vf), axis=0, keepdims=True), lay.sv)
                    for j in range(lay.sv):
                        out_buf[lay.vs(hh, j), 0] = vsl[j].astype(jnp.bfloat16)
                    e_buf[pl.ds(h + hh, 1), :] = ev.astype(jnp.float32)
                out_buf[lay.slot_e, 0] = e_buf[...].astype(jnp.bfloat16)
                n_out = n_slots - lay.slices0
                cp_out = pltpu.make_async_copy(
                    out_buf.at[pl.ds(lay.slices0, n_out)],
                    kv_out_ref.at[b, pl.ds(lay.slices0, n_out)],
                    sem.at[n_d],
                )
                cp_out.start()
                cp_out.wait()

            return None

        lax.fori_loop(0, n, body, None)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(kv.shape, kv.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((n_d, r, page, PAGE), kv.dtype),
                pltpu.VMEM((n_slots, 1, page, d), kv.dtype),
                pltpu.VMEM((PAGE, d), jnp.float32),
                pltpu.SemaphoreType.DMA((n_d + 1,)),
            ],
        ),
        input_output_aliases={2: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=PO.VMEM_LIMIT_BYTES,
        ),
    )(blk, after, kv)


# ============================ Attention kernel ===============================


def pallas_ozaki_rpa_presliced(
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
    skip_write: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Ragged paged Ozaki attention on the pre-sliced KV cache (write, attend, seal).

    Bitwise identical to `pallas_ozaki_rpa_5d` / `ozaki_ragged_paged_attn_5d`.
    kv_cache: [num_blocks, n_slots, 1, 128, 128] bf16 (PreslicedKVLayout).
    """
    num_blocks, n_slots, _, page_size, d = kv_cache.shape
    assert page_size == PAGE and d in (PAGE, 2 * PAGE), (
        f"Pre-sliced RPA supports page_size=128 and head_dim in (128, 256), got {page_size=}, {d=}"
    )
    n_d = d // PAGE
    t_pad, h_q, _ = query.shape
    h_kv = key.shape[1]
    gqa = h_q // h_kv
    sq, sk, mo_qk = qk_cfg
    sp, sv, mo_pv = pv_cfg
    lay = PreslicedKVLayout.for_n_slots(h_kv, sk, sv, n_slots)
    sc = float(np.float32(sm_scale))

    max_num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    bt_2d = block_tables.reshape(max_num_seqs, pages_per_seq)
    num_reqs = request_distribution[2]

    q_clean = OZ.ftz_bf16(query)
    valid, blk_id, p_off = token_positions(seq_lens, bt_2d, query_start_loc, num_reqs, t_pad)
    if not skip_write:
        kv_cache = write_tokens(
            kv_cache, OZ.ftz_bf16(key), OZ.ftz_bf16(value), valid, blk_id, p_off, lay
        )

    is_decode_bucket = t_pad <= 64
    # Speculative verify buckets (64 < t_pad <= 512) carry short per-request
    # query chunks (K+1 <= 8): bq_tok=8 keeps one KV-page scan per request while
    # halving padded VPU/MXU rows vs bq_tok=16 (-25% kernel latency, 0-ULP).
    if is_decode_bucket:
        bq_tok = 1
    elif lay.keep_open and t_pad <= 512:
        bq_tok = 8
    else:
        bq_tok = 16
    # "p29_trainer": the P29/P61 Zero-TIM trainer attention (W8-Oz modes): the
    # query's own page uses an exact FP32 per-token P x V tree (no Ozaki) in
    # decode and prefill, and keys are merged per 512-token segment.
    trainer = open_page_mode == "p29_trainer"
    is_open_p7 = open_page_mode == "p7_per_token" and bq_tok > 1

    gqa_pad = ((gqa + 7) // 8) * 8
    # Decode: stack the Q / P slices of one token-head along M (one 8-row tile).
    stack = bq_tok == 1 and max(sq, sp) * gqa <= gqa_pad
    q_padded = jnp.pad(
        q_clean.reshape(t_pad, h_kv, gqa, d), ((0, 0), (0, 0), (0, gqa_pad - gqa), (0, 0))
    )
    q_hmd = jnp.transpose(q_padded, (1, 0, 2, 3)).reshape(h_kv, t_pad * gqa_pad, d)
    bm = bq_tok * gqa_pad
    q_hmd = jnp.pad(q_hmd, ((0, 0), (0, bm), (0, 0)))
    t_gqa = q_hmd.shape[1]
    n_open = lay.rows_tok

    def kernel(
        seq_lens_ref,
        bt_ref,
        q_start_ref,
        dist_ref,
        q_hbm_ref,
        kv_hbm_ref,
        o_hbm_ref,
        kv_buf_ref,  # [2, n_slots, 1, 128, 128] bf16
        q_vmem_ref,  # [2, H, bm, d]
        o_vmem_ref,  # [2, H, bm, d]
        m_ref,
        l_ref,
        acc_ref,
        mg_ref,  # trainer: merged stats of finished 512-token segments
        lg_ref,
        accg_ref,
        p_scr,  # trainer: P staging for the per-row FP32 P x V tree
        pvo_scr,
        kv_sems,
        q_sems,
        o_sems,
        ctr_ref,  # SMEM i32[6]: page ctr, q-block ctr, o rows[2], o row start[2]
    ):
        # Work items (request, q block, kv page) run back to back across grid
        # steps: every DMA (next page, next q block, previous output) overlaps
        # compute; scratch and SMEM counters persist across the sequential grid.
        req_idx = pl.program_id(0)
        n_reqs = dist_ref[2]
        kv_u32 = kv_buf_ref.bitcast(jnp.uint32)

        def _req_geom(r):
            qs_r = q_start_ref[r]
            ql_r = q_start_ref[r + 1] - qs_r
            return qs_r, ql_r, seq_lens_ref[r] - ql_r

        def _pre_r(r, kb):
            # Sealed before this step: slices are in HBM. Pages filled during
            # this step still hold bf16 K/V until the seal pass.
            return (kb + 1) * PAGE <= _req_geom(r)[2]

        def _kv_copies(r, kb, slot, sealed: bool):
            src = kv_hbm_ref.at[bt_ref[r, kb]]
            sl_ds = (
                pl.ds(lay.slices0, n_slots - lay.slices0)
                if sealed
                else pl.ds(0, n_open)
            )
            return [
                pltpu.make_async_copy(
                    src.at[sl_ds, 0, :, pl.ds(c * PAGE, PAGE)],
                    kv_buf_ref.at[slot, c, sl_ds],
                    kv_sems.at[slot, c],
                )
                for c in range(n_d)
            ]

        def _kv_start(r, kb, slot):
            def _s(sealed):
                for cp in _kv_copies(r, kb, slot, sealed):
                    cp.start()

            pl.when(_pre_r(r, kb))(lambda: _s(True))
            pl.when(jnp.logical_not(_pre_r(r, kb)))(lambda: _s(False))

        def _kv_wait(r, kb, slot):
            def _w(sealed):
                for cp in _kv_copies(r, kb, slot, sealed):
                    cp.wait()

            pl.when(_pre_r(r, kb))(lambda: _w(True))
            pl.when(jnp.logical_not(_pre_r(r, kb)))(lambda: _w(False))

        def _q_copy(r, qb, qslot):
            row0 = (_req_geom(r)[0] + qb * bq_tok) * gqa_pad
            return pltpu.make_async_copy(
                q_hbm_ref.at[:, pl.ds(row0, bm), :], q_vmem_ref.at[qslot], q_sems.at[qslot]
            )

        def _o_copy(slot, row0, rows):
            row0 = pl.multiple_of(row0, 8)  # (token index) * gqa_pad, gqa_pad % 8 == 0
            rows = pl.multiple_of(rows, 8)
            return pltpu.make_async_copy(
                o_vmem_ref.at[slot, :, pl.ds(0, rows), :],
                o_hbm_ref.at[:, pl.ds(row0, rows), :],
                o_sems.at[slot],
            )

        def _o_drain(slot):
            @pl.when(ctr_ref[2 + slot] > 0)
            def _():
                _o_copy(slot, ctr_ref[4 + slot], ctr_ref[2 + slot]).wait()
                ctr_ref[2 + slot] = 0

        @pl.when(req_idx == 0)
        def _first():
            for i in range(6):
                ctr_ref[i] = 0

            @pl.when(n_reqs > 0)
            def _():
                _q_copy(0, 0, 0).start()
                _kv_start(0, 0, 0)

        @pl.when(req_idx < n_reqs)
        def _run_req():
            q_s = q_start_ref[req_idx]
            q_len = q_start_ref[req_idx + 1] - q_s
            kv_len = seq_lens_ref[req_idx]
            pos0 = kv_len - q_len
            num_q_blks = (q_len + bq_tok - 1) // bq_tok

            row_iota = lax.broadcasted_iota(jnp.int32, (bm, PAGE), 0)
            tok_in_blk = row_iota // gqa_pad
            col_iota = lax.broadcasted_iota(jnp.int32, (bm, PAGE), 1)
            row3 = lax.broadcasted_iota(jnp.int32, (1, bm, PAGE), 1)
            tok_row3 = lax.broadcasted_iota(jnp.int32, (1, PAGE, d), 1)
            key_col3 = lax.broadcasted_iota(jnp.int32, (1, PAGE, 1), 1)

            def _pre(kb):
                return _pre_r(req_idx, kb)

            def _q_blk_body(qb, _):
                q_off = qb * bq_tok
                q_tok_cnt = jnp.minimum(bq_tok, q_len - q_off)
                max_q_pos = pos0 + q_off + q_tok_cnt - 1
                num_kv_blks = (max_q_pos // PAGE) + 1
                q_row_start = (q_s + q_off) * gqa_pad
                min_q_blk = (pos0 + q_off) // PAGE

                qslot = ctr_ref[1] % 2
                pctr0 = ctr_ref[0]
                m_ref[...] = jnp.full((h_kv, bm, PAGE), jnp.float32(-1.0e30))
                l_ref[...] = jnp.zeros((h_kv, bm, PAGE), jnp.float32)
                acc_ref[...] = jnp.zeros((h_kv, bm, d), jnp.float32)
                if trainer:
                    mg_ref[...] = jnp.full((h_kv, bm, PAGE), jnp.float32(-1.0e30))
                    lg_ref[...] = jnp.zeros((h_kv, bm, PAGE), jnp.float32)
                    accg_ref[...] = jnp.zeros((h_kv, bm, d), jnp.float32)
                _q_copy(req_idx, qb, qslot).wait()  # started by the previous work item

                # All heads are processed as one batch ([H, rows, d] arrays and
                # head-batched MXU ops): independent heads give the VPU/MXU the
                # parallelism a per-head dependency chain lacks.
                qf = PO._mosaic_ftz_f32(q_vmem_ref[qslot].astype(jnp.float32))  # [H, bm, d]
                q_sl_f, q_e = _slice_with_amax(qf, jnp.max(jnp.abs(qf), axis=-1, keepdims=True), sq)
                q_pe = _pe_from_e(q_e)  # [H, bm, 1]
                if stack:
                    # Padded GQA rows are zero, so their slices are zero too.
                    q_st = _stack_rows(q_sl_f, gqa)  # [H, 8, d]
                else:
                    q_bf = tuple(x.astype(jnp.bfloat16) for x in q_sl_f)
                q_pos_2d = (pos0 + q_off) + tok_in_blk

                def _bcast_d(x):
                    return x if d == PAGE else jnp.broadcast_to(x[..., 0:1], (h_kv, bm, d))

                def _qk(b_tiles, nb_sl, pek, nt: bool):
                    """b_tiles: [H * nb_sl, 128, d] (head-major); pek: [H, 1, tok]."""
                    dn = _BNT if nt else _BNN
                    if stack:
                        a = jnp.broadcast_to(q_st[:, None], (h_kv, nb_sl, bm, d)).reshape(h_kv * nb_sl, bm, d)
                        g = lax.dot_general(a, b_tiles, dn, preferred_element_type=jnp.float32)
                        g = g.reshape(h_kv, nb_sl, bm, PAGE)
                        return _combine_stacked(g, sq, gqa, mo_qk, q_pe, pek)
                    b4 = b_tiles.reshape(h_kv, nb_sl, PAGE, d)
                    g = {}
                    for i in range(sq):
                        for j in range(nb_sl):
                            if i + j <= mo_qk:
                                g[i, j] = lax.dot_general(q_bf[i], b4[:, j], dn, preferred_element_type=jnp.float32)
                    return _combine_pairs(g, sq, nb_sl, mo_qk, q_pe, pek)

                def _pv(p, v_tiles, nv_sl, pev):
                    """p: [H, bm, tok] f32; v_tiles: [H * nv_sl, tok, d]; pev: [H, 1, d]."""
                    p_sl_f, p_e = _slice_with_amax(p, jnp.max(jnp.abs(p), axis=-1, keepdims=True), sp)
                    pep = _pe_from_e(p_e)
                    if stack:
                        p_st = _stack_rows(p_sl_f, gqa, valid_rows=row3 < gqa)
                        a = jnp.broadcast_to(p_st[:, None], (h_kv, nv_sl, bm, PAGE)).reshape(h_kv * nv_sl, bm, PAGE)
                        g = lax.dot_general(a, v_tiles, _BNN, preferred_element_type=jnp.float32)
                        return _combine_stacked(g.reshape(h_kv, nv_sl, bm, d), sp, gqa, mo_pv, pep, pev)
                    p_bf = tuple(x.astype(jnp.bfloat16) for x in p_sl_f)
                    v4 = v_tiles.reshape(h_kv, nv_sl, PAGE, d)
                    g = {}
                    for i in range(sp):
                        for j in range(nv_sl):
                            if i + j <= mo_pv:
                                g[i, j] = lax.dot_general(p_bf[i], v4[:, j], _BNN, preferred_element_type=jnp.float32)
                    return _combine_pairs(g, sp, nv_sl, mo_pv, pep, pev)

                def _merge_segment():
                    """P29 cross-segment merge of the current segment into the global stats."""
                    m_c, l_c, a_c = m_ref[...], l_ref[...], acc_ref[...]
                    m_g, l_g, a_g = mg_ref[...], lg_ref[...], accg_ref[...]
                    has = l_c > jnp.float32(0.0)
                    mn = jnp.where(has, jnp.maximum(m_g, m_c), m_g)
                    a0 = PO._mosaic_sw_exp(m_g - mn)
                    a1 = PO._mosaic_sw_exp(m_c - mn)
                    lg_ref[...] = jnp.where(has, (l_g * a0) + (l_c * a1), l_g)
                    has_d = _bcast_d(has)
                    accg_ref[...] = jnp.where(has_d, (a_g * _bcast_d(a0)) + (a_c * _bcast_d(a1)), a_g)
                    mg_ref[...] = mn

                def _trainer_open_pv(kb, p, vbf, v_full):
                    """P29 open page: exact FP32 sum_k (P[r, k] * V[k, :]) with the canonical
                    128-key pairwise tree, per query row; rows whose own page is later
                    (a q block straddling a page boundary) take the full-page Ozaki V."""
                    p_scr[...] = p
                    pvo_scr[...] = jnp.zeros((h_kv, bm, d), jnp.float32)

                    def _tok(ti, _):
                        t_pos = pos0 + q_off + ti
                        kvalid = (kb * PAGE + key_col3) <= t_pos  # [1, keys, 1]
                        for g in range(gqa):
                            row = ti * gqa_pad + g
                            p_col = jnp.swapaxes(p_scr[:, pl.ds(row, 1), :], 1, 2)  # [H, keys, 1]
                            prod = jnp.where(kvalid, p_col * vbf, jnp.float32(0.0))  # [H, keys, d]
                            pvo_scr[:, pl.ds(row, 1), :] = _tree_sum_128_rows(prod)
                        return None

                    lax.fori_loop(0, q_tok_cnt, _tok, None)
                    pv_open = pvo_scr[...]
                    last_pg = (pos0 + q_off + q_tok_cnt - 1) // PAGE
                    tok_pg = (pos0 + q_off + row3 // gqa_pad) // PAGE  # [1, bm, PAGE]
                    tok_pg_d = (
                        tok_pg
                        if d == PAGE
                        else jnp.broadcast_to(tok_pg[..., 0:1], (1, bm, d))
                    )
                    return lax.cond(
                        kb < last_pg,
                        lambda: jnp.where(tok_pg_d > kb, v_full(), pv_open),
                        lambda: pv_open,
                    )

                def _kv_blk_body(kb, _):
                    cur = (pctr0 + kb) % 2

                    @pl.when(kb + 1 < num_kv_blks)
                    def _prefetch_page():
                        _kv_start(req_idx, kb + 1, 1 - cur)

                    @pl.when((kb + 1 == num_kv_blks) & (qb + 1 < num_q_blks))
                    def _prefetch_next_qblk():
                        _kv_start(req_idx, 0, 1 - cur)
                        _q_copy(req_idx, qb + 1, 1 - qslot).start()

                    @pl.when((kb + 1 == num_kv_blks) & (qb + 1 == num_q_blks) & (req_idx + 1 < n_reqs))
                    def _prefetch_next_req():
                        _kv_start(req_idx + 1, 0, 1 - cur)
                        _q_copy(req_idx + 1, 0, 1 - qslot).start()

                    _kv_wait(req_idx, kb, cur)
                    valid_qk = ((kb * PAGE + col_iota) <= q_pos_2d)[None]  # [1, bm, tok]

                    if trainer:

                        @pl.when((kb > 0) & (kb % SEG_PAGES == 0))
                        def _next_segment():
                            _merge_segment()
                            m_ref[...] = jnp.full((h_kv, bm, PAGE), jnp.float32(-1.0e30))
                            l_ref[...] = jnp.zeros((h_kv, bm, PAGE), jnp.float32)
                            acc_ref[...] = jnp.zeros((h_kv, bm, d), jnp.float32)

                    def _softmax(s):
                        s = jnp.where(valid_qk, s, jnp.float32(-1.0e30))
                        m_prev = m_ref[...]
                        m_new = jnp.maximum(
                            m_prev, jnp.broadcast_to(jnp.max(s, axis=-1, keepdims=True), s.shape)
                        )
                        m_ref[...] = m_new
                        alpha = PO._mosaic_sw_exp(m_prev - m_new)
                        p = jnp.where(valid_qk, PO._mosaic_sw_exp(s - m_new), jnp.float32(0.0))
                        l_ref[...] = (l_ref[...] * alpha) + _tree_sum_128_lanes(p)
                        return p, alpha

                    def _read_kv_d(slot, sl_idx):
                        if n_d == 1:
                            return kv_buf_ref[slot, 0, sl_idx]
                        return jnp.concatenate(
                            [kv_buf_ref[slot, c, sl_idx] for c in range(n_d)],
                            axis=-1,
                        )

                    def _sealed_heads():
                        e_f = _read_kv_d(cur, lay.slot_e).astype(jnp.float32).astype(jnp.int32)
                        pek = _pe_from_e(jnp.stack([e_f[h : h + 1, :PAGE] for h in range(h_kv)], axis=0))
                        pev = _pe_from_e(
                            jnp.stack([e_f[h_kv + h : h_kv + h + 1, :] for h in range(h_kv)], axis=0)
                        )
                        kt = _read_kv_d(cur, pl.ds(lay.slices0, h_kv * sk))  # [H*sk, 128, d]
                        s = _qk(kt, sk, pek, nt=(d != PAGE)) * jnp.float32(sc)
                        p, alpha = _softmax(s)
                        vs = _read_kv_d(cur, pl.ds(lay.vs0, h_kv * sv))  # [H*sv, tok, d]
                        acc_ref[...] = (acc_ref[...] * _bcast_d(alpha)) + _pv(p, vs, sv, pev)

                    def _bf16_heads():
                        kvs = [_open_kv_f32(kv_u32.at[cur], h, lay, n_d) for h in range(h_kv)]
                        kf = jnp.stack([x[0] for x in kvs], axis=0)  # [H, tok, d]
                        vbf = jnp.stack([x[1] for x in kvs], axis=0)
                        k_sl_f, k_e = _slice_with_amax(kf, jnp.max(jnp.abs(kf), axis=-1, keepdims=True), sk)
                        pek = jnp.swapaxes(_pe_from_e(k_e), 1, 2)  # [H, 1, tok]
                        k_tiles = jnp.stack([x.astype(jnp.bfloat16) for x in k_sl_f], axis=1)
                        s = _qk(k_tiles.reshape(h_kv * sk, PAGE, d), sk, pek, nt=True) * jnp.float32(sc)
                        p, alpha = _softmax(s)

                        def _v_full(vbf=vbf, p=p):
                            vf = jnp.where(kb * PAGE + tok_row3 < kv_len, vbf, 0.0)
                            v_sl_f, v_e = _slice_with_amax(vf, jnp.max(jnp.abs(vf), axis=-2, keepdims=True), sv)
                            v_tiles = jnp.stack([x.astype(jnp.bfloat16) for x in v_sl_f], axis=1)
                            return _pv(p, v_tiles.reshape(h_kv * sv, PAGE, d), sv, _pe_from_e(v_e))

                        if trainer:
                            pv = lax.cond(
                                kb < min_q_blk,
                                _v_full,
                                lambda vbf=vbf, p=p: _trainer_open_pv(kb, p, vbf, _v_full),
                            )
                        elif not is_open_p7:
                            pv = _v_full()
                        else:
                            # Full pages before the query block: [A23] full-page V
                            # (all rows valid); others: P7 per-token V.
                            def _per_tok(vbf=vbf, p=p):
                                rows = []
                                for ti in range(bq_tok):
                                    t_pos = pos0 + q_off + ti
                                    vf = jnp.where(kb * PAGE + tok_row3 <= t_pos, vbf, 0.0)
                                    v_sl_f, v_e = _slice_with_amax(
                                        vf, jnp.max(jnp.abs(vf), axis=-2, keepdims=True), sv
                                    )
                                    p_t = p[:, ti * gqa_pad : (ti + 1) * gqa_pad, :]
                                    p_sl_f, p_e = _slice_with_amax(
                                        p_t, jnp.max(jnp.abs(p_t), axis=-1, keepdims=True), sp
                                    )
                                    v4 = [x.astype(jnp.bfloat16) for x in v_sl_f]
                                    p_bf = [x.astype(jnp.bfloat16) for x in p_sl_f]
                                    g = {}
                                    for i in range(sp):
                                        for j in range(sv):
                                            if i + j <= mo_pv:
                                                g[i, j] = lax.dot_general(
                                                    p_bf[i], v4[j], _BNN, preferred_element_type=jnp.float32
                                                )
                                    rows.append(
                                        _combine_pairs(g, sp, sv, mo_pv, _pe_from_e(p_e), _pe_from_e(v_e))
                                    )
                                return jnp.concatenate(rows, axis=1)

                            pv = lax.cond(kb < min_q_blk, _v_full, _per_tok)
                        acc_ref[...] = (acc_ref[...] * _bcast_d(alpha)) + pv

                    pl.when(_pre(kb))(_sealed_heads)
                    pl.when(jnp.logical_not(_pre(kb)))(_bf16_heads)
                    return None

                lax.fori_loop(0, num_kv_blks, _kv_blk_body, None)
                ctr_ref[0] = pctr0 + num_kv_blks
                ctr_ref[1] = ctr_ref[1] + 1

                # Output slot qslot was last used two q blocks ago: drain it first.
                for sl_ in range(2):
                    pl.when(qslot == sl_)(lambda sl_=sl_: _o_drain(sl_))
                if trainer:
                    _merge_segment()
                    o_vmem_ref[qslot] = (accg_ref[...] * PO._mosaic_sw_recip(_bcast_d(lg_ref[...]))).astype(jnp.bfloat16)
                else:
                    o_vmem_ref[qslot] = (acc_ref[...] * PO._mosaic_sw_recip(_bcast_d(l_ref[...]))).astype(jnp.bfloat16)
                write_rows = q_tok_cnt * gqa_pad  # multiple of 8, never clobbers the next request
                _o_copy(qslot, q_row_start, write_rows).start()
                ctr_ref[2 + qslot] = write_rows
                ctr_ref[4 + qslot] = q_row_start

                @pl.when((qb + 1 == num_q_blks) & (req_idx + 1 == n_reqs))
                def _drain_all():
                    _o_drain(0)
                    _o_drain(1)

                return None

            lax.fori_loop(0, num_q_blks, _q_blk_body, None)

    o_hmd = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((h_kv, t_gqa, d), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(max_num_seqs,),
            scratch_shapes=[
                pltpu.VMEM((2, n_d, n_slots, PAGE, PAGE), jnp.bfloat16),
                pltpu.VMEM((2, h_kv, bm, d), jnp.bfloat16),
                pltpu.VMEM((2, h_kv, bm, d), jnp.bfloat16),
                pltpu.VMEM((h_kv, bm, PAGE), jnp.float32),
                pltpu.VMEM((h_kv, bm, PAGE), jnp.float32),
                pltpu.VMEM((h_kv, bm, d), jnp.float32),
                pltpu.VMEM((h_kv, bm, PAGE), jnp.float32),
                pltpu.VMEM((h_kv, bm, PAGE), jnp.float32),
                pltpu.VMEM((h_kv, bm, d), jnp.float32),
                pltpu.VMEM((h_kv, bm, PAGE), jnp.float32),
                pltpu.VMEM((h_kv, bm, d), jnp.float32),
                pltpu.SemaphoreType.DMA((2, n_d)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SMEM((6,), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=PO.VMEM_LIMIT_BYTES,
        ),
    )(seq_lens, bt_2d, query_start_loc, request_distribution, q_hmd, kv_cache)

    if not skip_write:
        blk_s = seal_list(valid, blk_id, p_off, t_pad, max_num_seqs, num_blocks)
        kv_cache = seal_pages_pallas(kv_cache, blk_s, lay, o_hmd[0, 0:8, :])

    o_unpad = o_hmd[:, : t_pad * gqa_pad, :].reshape(h_kv, t_pad, gqa_pad, d)[:, :, :gqa, :]
    out = jnp.transpose(o_unpad, (1, 0, 2, 3)).reshape(t_pad, h_q, d)
    return kv_cache, out

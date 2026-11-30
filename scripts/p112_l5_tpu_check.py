#!/usr/bin/env python3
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
"""TPU v7x 0-ULP + timing check for the Zero-TIM MoE speedups (P112 lever L5).

Run on a single TPU host (no vLLM / torch needed):

    PYTHONPATH=src python3 scripts/p112_l5_tpu_check.py [--iters 50] [--quick]

Sections (each prints into one JSON document on stdout):

* ``silu``: ``pallas_silu_mul_sw`` (Mosaic) vs ``ozaki_ops.silu_mul_sw`` (XLA)
  - exhaustive bf16 bit patterns in each half, then decode shapes
  ``R = M * topk`` for ``I`` in {512, 1024, 768}; bitwise mismatch counts,
  median times, and a block-size sweep.
* ``hybrid``: ``hybrid_moe_w13_act_jax`` and ``hybrid_moe_forward_local_jax``
  with ``(certisum_dedup, pallas_silu, colfb)`` in {000, 100, 010, 110, 001,
  111} vs the 000 baseline (colfb = column-subset fallback; ``colfb_S13`` /
  ``colfb_S2`` report the static subset sizes) at 35B (H=2048,
  I_loc=512/1024) and 30B (H=2048, I=768) decode
  shapes, E_loc=32, topk=8, M in {1, 16, 64, 512}; includes a forced-fallback
  activation and dead weight blocks so the Ozaki fallback branch runs.
* ``l5c``: per-column CertiSum certificate gate probe on TPU (fast Pallas MXU
  path vs current Ozaki fallback on newly certified elements).

Exit code is 1 if any bitwise mismatch is found in ``silu`` or ``hybrid``.
"""

from __future__ import annotations

import argparse
import functools
import json
import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.kernels.zero_tim import ozaki_ops as OZ
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki as PO
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki_moe as PM

# Off-TPU (CPU smoke run) the Mosaic GMMs fall back to their XLA references;
# the SwiGLU kernel runs in Pallas interpret mode.
_ON_TPU = jax.default_backend() == "tpu"


def _bits(a: jax.Array) -> np.ndarray:
    a = jax.device_get(a)
    a = np.asarray(a)
    if a.dtype == jnp.bfloat16:
        return a.view(np.uint16)
    if a.dtype == np.float32:
        return a.view(np.int32)
    return a


def _mismatch(a, b) -> int:
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb)
    return int(sum(int(np.sum(_bits(x) != _bits(y))) for x, y in zip(la, lb)))


def _time(fn, *args, iters: int) -> float:
    out = fn(*args)
    jax.block_until_ready(out)
    for _ in range(2):
        jax.block_until_ready(fn(*args))
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e6  # us


def _bf16_bits(bits: np.ndarray) -> jax.Array:
    return jax.lax.bitcast_convert_type(jnp.asarray(bits, jnp.uint16), jnp.bfloat16)


# --------------------------------- SwiGLU ------------------------------------


def check_silu(iters: int, quick: bool) -> dict:
    res: dict = {"exhaustive": {}, "shapes": [], "sweep": []}
    ref_fn = jax.jit(OZ.silu_mul_sw)
    rng = np.random.default_rng(0)
    allv = np.arange(65536, dtype=np.uint16)
    for which in ("gate", "up"):
        other = rng.permutation(allv)
        g, u = (allv, other) if which == "gate" else (other, allv)
        gu = jnp.concatenate(
            [_bf16_bits(g.reshape(512, 128)), _bf16_bits(u.reshape(512, 128))], -1
        )
        got = jax.jit(PO.pallas_silu_mul_sw)(gu)
        res["exhaustive"][which] = _mismatch(got, ref_fn(gu))

    shapes = [(8, 512), (128, 512), (512, 512), (4096, 512)]
    shapes += [(8, 1024), (128, 1024), (512, 1024), (4096, 1024)]
    shapes += [(8, 768), (128, 768), (512, 768), (4096, 768), (37, 96)]
    if quick:
        shapes = [(8, 512), (512, 1024), (128, 768)]
    for r, i_dim in shapes:
        scale = np.exp(rng.uniform(-8, 4, size=(r, 2 * i_dim))).astype(np.float32)
        x = jnp.asarray(rng.standard_normal((r, 2 * i_dim)) * scale, jnp.bfloat16)
        new_fn = jax.jit(PO.pallas_silu_mul_sw)
        mm = _mismatch(new_fn(x), ref_fn(x))
        t_old = _time(ref_fn, x, iters=iters)
        t_new = _time(new_fn, x, iters=iters)
        res["shapes"].append(
            {
                "rows": r,
                "I": i_dim,
                "mismatch": mm,
                "xla_us": round(t_old, 2),
                "pallas_us": round(t_new, 2),
                "speedup": round(t_old / t_new, 2),
            }
        )

    sweep_shapes = [(512, 1024), (4096, 1024)] if not quick else [(512, 1024)]
    for r, i_dim in sweep_shapes:
        x = jnp.asarray(rng.standard_normal((r, 2 * i_dim)) * 3, jnp.bfloat16)
        ref = ref_fn(x)
        for br in (64, 128, 256, 512):
            for bc in (128, 256, 512, 1024):
                fn = jax.jit(
                    lambda v, br=br, bc=bc: PO.pallas_silu_mul_sw(
                        v, block_rows=br, block_cols=bc
                    )
                )
                try:
                    mm = _mismatch(fn(x), ref)
                    t = _time(fn, x, iters=max(5, iters // 2))
                    res["sweep"].append(
                        {
                            "rows": r,
                            "I": i_dim,
                            "br": br,
                            "bc": bc,
                            "mismatch": mm,
                            "us": round(t, 2),
                        }
                    )
                except Exception as e:  # noqa: BLE001 - report and continue
                    res["sweep"].append(
                        {
                            "rows": r,
                            "I": i_dim,
                            "br": br,
                            "bc": bc,
                            "error": f"{type(e).__name__}: {str(e)[:200]}",
                        }
                    )
    return res


# --------------------------------- Hybrid ------------------------------------


def _weights(rng, e_loc, k, n, *, dead_blocks: int):
    w = (rng.standard_normal((e_loc, k, n)) * 0.02).astype(np.float32)
    nb = k // 32
    for ei in range(min(e_loc, 4)):
        for c in rng.choice(n, size=dead_blocks, replace=False):
            b = int(rng.integers(nb))
            blk = rng.uniform(-1.0, 1.0, size=32).astype(np.float32)
            w[ei, b * 32 : (b + 1) * 32, c] = (
                blk / np.max(np.abs(blk)) * np.float32(1.5 * 2.0**-123)
            )
    return jnp.asarray(w, jnp.bfloat16)


_HYB_STATIC = ("n13", "packed", "dd", "ps")


@functools.partial(jax.jit, static_argnames=_HYB_STATIC)
def _w13_act(x, topi, m13, d13, f13, cf13, *, n13, packed, dd, ps):
    return PM.hybrid_moe_w13_act_jax(
        x,
        topi,
        jnp.int32(0),
        m13,
        d13,
        f13,
        n13=n13,
        packed=packed,
        use_pallas=_ON_TPU,
        certisum_dedup=dd,
        pallas_silu=ps,
        w13_colfb=cf13,
    )


@functools.partial(jax.jit, static_argnames=(*_HYB_STATIC, "h_dim"))
def _local(
    x, topi, m13, d13, f13, m2, d2, f2, cf13, cf2, *, n13, h_dim, packed, dd, ps
):
    return PM.hybrid_moe_forward_local_jax(
        x,
        topi,
        jnp.int32(0),
        m13,
        d13,
        f13,
        m2,
        d2,
        f2,
        n13=n13,
        h_dim=h_dim,
        packed=packed,
        use_pallas=_ON_TPU,
        certisum_dedup=dd,
        pallas_silu=ps,
        w13_colfb=cf13,
        w2_colfb=cf2,
    )


@functools.partial(jax.jit, static_argnames=("packed",))
def _prep_dev(w, *, packed):
    m, b, f = PM.prepare_mxfp4_expert_weights_jax(w, packed=packed)
    cd = PM.certisum_col_desc_jax(b)
    return (
        m,
        f,
        PM.certisum_expert_desc_jax(b),
        cd,
        PM.certisum_colfb_candidates_jax(cd, f),
    )


def _prep(w, *, packed):
    """-> (w_main, fbmx, exp_desc, colfb=(col_desc, cols), |S|)."""
    m, f, d, cd, cand = _prep_dev(w, packed=packed)
    cand = np.asarray(jax.device_get(cand))
    cols = jnp.asarray(PM.certisum_colfb_cols_np(cand))
    return m, f, d, (cd, cols), int(cand.sum())


def check_hybrid(iters: int, quick: bool, packed: bool) -> dict:
    rng = np.random.default_rng(1)
    h, e_loc, topk = 2048, 32, 8
    models = [("35B_I512", 512), ("35B_I1024", 1024), ("30B_I768", 768)]
    ms = [1, 16, 64, 512]
    if quick:
        models, ms = [("35B_I512", 512)], [1, 64]
    out = []
    for name, i_loc in models:
        for dead in (0, 2):
            m13, f13, d13, cfb13, s13 = _prep(
                _weights(rng, e_loc, h, 2 * i_loc, dead_blocks=dead), packed=packed
            )
            m2, f2, d2, cfb2, s2 = _prep(
                _weights(rng, e_loc, i_loc, h, dead_blocks=dead), packed=packed
            )
            for m in ms:
                for force_fb in (False, True):
                    x_np = rng.standard_normal((m, h)).astype(np.float32)
                    if force_fb:
                        x_np[0, 0] = 3.0e9
                        x_np[0, 40:] *= 1e-3
                    x = jnp.asarray(x_np, jnp.bfloat16)
                    ids = np.stack(
                        [rng.choice(e_loc, size=topk, replace=False) for _ in range(m)]
                    ).astype(np.int32)
                    topi = jnp.asarray(ids)
                    row = {
                        "model": name,
                        "M": m,
                        "dead_blocks": dead,
                        "force_fallback": force_fb,
                        "colfb_S13": s13,
                        "colfb_S2": s2,
                        "w13_act": {},
                        "local": {},
                    }
                    variants = (
                        (0, 0, 0),
                        (1, 0, 0),
                        (0, 1, 0),
                        (1, 1, 0),
                        (0, 0, 1),
                        (1, 1, 1),
                    )
                    for stage in ("w13_act", "local"):
                        base = None
                        for dd, ps, cf in variants:
                            kw = dict(
                                n13=2 * i_loc, packed=packed, dd=bool(dd), ps=bool(ps)
                            )
                            c13 = cfb13 if cf else None
                            c2 = cfb2 if cf else None
                            if stage == "w13_act":
                                fn = functools.partial(_w13_act, **kw)
                                args = (x, topi, m13, d13, f13, c13)
                            else:
                                fn = functools.partial(_local, h_dim=h, **kw)
                                args = (x, topi, m13, d13, f13, m2, d2, f2, c13, c2)
                            y = fn(*args)
                            if base is None:
                                base = y
                            t = _time(fn, *args, iters=iters)
                            row[stage][f"dd{dd}_ps{ps}_cf{cf}"] = {
                                "mismatch": _mismatch(y, base),
                                "us": round(t, 2),
                            }
                    out.append(row)
    return {"packed": packed, "rows": out}


# ---------------------------------- L5c --------------------------------------


def check_l5c() -> dict:
    rng = np.random.default_rng(35)
    res = []
    for name, k, n, act in (
        ("w13_k2048", 2048, 1024, "rms"),
        ("w2_k512", 512, 2048, "swiglu"),
        ("w13_outlier", 2048, 1024, "outlier"),
    ):
        e, rows_per_e = 8, 16
        w = _weights(rng, e, k, n, dead_blocks=3)
        r = e * rows_per_e
        a_np = rng.standard_normal((r, k)).astype(np.float32)
        if act == "outlier":
            blk_scale = np.exp2(rng.integers(-3, 4, size=(r, k // 32, 1)))
            a_np = (a_np.reshape(r, k // 32, 32) * blk_scale).reshape(r, k)
        a = jnp.asarray(a_np, jnp.bfloat16)
        if act == "swiglu":
            a = OZ.silu_mul_sw(jnp.concatenate([a, a[::-1]], -1))
        se = jnp.asarray(np.repeat(np.arange(e, dtype=np.int32), rows_per_e))
        gs = jnp.full((e,), rows_per_e, jnp.int32)
        (wd,), blk_w, fbmx = PM.prepare_mxfp4_expert_weights_jax(w, packed=False)
        exp_desc = PM.certisum_expert_desc_jax(blk_w)
        a_f32, a_bf, a_desc, mx_a = PM.mxfp4_live_act_quant_jax(a)
        row_pass = np.asarray(PM.certisum_row_pass_from_desc_jax(a_desc, exp_desc, se))
        a_e, a_any, a_sf, a_s, a_m = a_desc
        w_e, w_any, w_sf, w_s, w_m = (d[se] for d in PM.mxfp4_row_desc_jax(blk_w))
        t = jnp.minimum(a_s[:, None] * w_m, a_m[:, None] * w_s)
        e_ok = (a_e[:, None] + w_e - 2 >= -126) | (~w_any)
        cp = np.asarray(
            (~a_any)[:, None]
            | (
                (~a_sf)[:, None]
                & ~(w_sf & w_any)
                & e_ok
                & (t < jnp.float32(PM.CERTISUM_T_THRESH))
            )
        )
        y_fast = PM.mxfp4_fast_gmm_jax(
            a_bf, (wd,), gs, packed=False, use_pallas=_ON_TPU, n_dim=n
        )
        g = PM.mxfp4_fb_raw_jax(
            a_f32,
            mx_a,
            (wd,),
            fbmx,
            se,
            gs,
            jnp.ones((r,), bool),
            packed=False,
            n_dim=n,
            use_pallas=_ON_TPU,
        )
        y_fb = PM.mxfp4_fb_epilogue_jax(g, mx_a, fbmx, se)
        ff = np.asarray(OZ.ftz_f32(y_fast)).view(np.int32)
        fb = np.asarray(OZ.ftz_f32(y_fb)).view(np.int32)
        new_el = (~row_pass)[:, None] & cp
        new_rows = (~row_pass) & cp.all(1)
        res.append(
            {
                "case": name,
                "rows": r,
                "rows_fail_expert_wide": int((~row_pass).sum()),
                "rows_newly_pass_all_cols": int(new_rows.sum()),
                "elems_newly_pass": int(new_el.sum()),
                "elems_newly_pass_f32_mismatch": int((new_el & (ff != fb)).sum()),
                "elems_fail_per_col": int(((~row_pass)[:, None] & ~cp).sum()),
                "elems_fail_per_col_f32_mismatch": int(
                    ((~row_pass)[:, None] & ~cp & (ff != fb)).sum()
                ),
            }
        )
    return {"cases": res}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--unpacked", action="store_true", help="Var A weights")
    ap.add_argument("--skip", default="", help="comma list of silu,hybrid,l5c")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))
    report: dict = {
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()[:1]],
        "device_kind": jax.devices()[0].device_kind,
    }
    bad = 0
    if "silu" not in skip:
        report["silu"] = check_silu(args.iters, args.quick)
        bad += sum(report["silu"]["exhaustive"].values())
        bad += sum(s["mismatch"] for s in report["silu"]["shapes"])
        bad += sum(s.get("mismatch", 0) for s in report["silu"]["sweep"])
    if "hybrid" not in skip:
        report["hybrid"] = check_hybrid(args.iters, args.quick, not args.unpacked)
        for row in report["hybrid"]["rows"]:
            for stage in ("w13_act", "local"):
                bad += sum(v["mismatch"] for v in row[stage].values())
    if "l5c" not in skip:
        try:
            report["l5c"] = check_l5c()
        except Exception as e:  # noqa: BLE001 - probe only
            report["l5c"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    report["total_mismatch"] = bad
    print(json.dumps(report, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

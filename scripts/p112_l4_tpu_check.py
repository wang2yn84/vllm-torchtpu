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
"""TPU v7x check for 4 x E8M0 packed MXFP4 scales (TPU_ZERO_TIM_MXFP4_WS_PACK).

For each decode GMM shape (Qwen3.5-35B-A3B and Qwen3-30B-A3B routed experts at
E_loc=32) and rows R in {8, 128, 512} this:
  1. checks `pallas_mxfp4_gmm` with ws4 `[E, K_pad//128, N]` is bitwise equal
     (all rows, raw f32) to ws `[E, K_pad//32, N]` at the default tiling;
  2. checks the full CertiSum GEMM (`certisum_mxfp4_gmm_jax`, fast path +
     on-device Ozaki fallback) is bitwise equal for ws vs ws4;
  3. evaluates bk=512 / tn=512 tiles: bitwise vs the default tiling on
     CertiSum-certified rows (required for 0-ULP) and reports how many
     uncertified rows differ (discarded by the fallback select);
  4. times every variant (median of per-iteration time inside a jitted
     fori_loop, so host dispatch does not dominate the small decode kernels).

Prints one JSON document to stdout. Usage:

    python3 scripts/p112_l4_tpu_check.py [--iters 200] [--out result.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.zero_tim import pallas_ozaki_moe as PMX

# (name, K, N): w13 is K=H -> N=2*I, w2 is K=I -> N=H.
SHAPES = (
    ("q35_w13", 2048, 1024),
    ("q35_w2", 512, 2048),
    ("q30_w13", 2048, 1536),
    ("q30_w2", 768, 2048),
)
E_LOC = 32
ROWS = (8, 128, 512)
_INTERPRET = False  # --interpret: CPU smoke test of this script only


def _group_sizes(rng: np.random.Generator, rows: int) -> np.ndarray:
    eids = rng.integers(0, E_LOC, size=rows)
    return np.bincount(eids, minlength=E_LOC).astype(np.int32)


def _bits(a: jax.Array) -> np.ndarray:
    return np.asarray(a, np.float32).view(np.int32)


def _time_us(fn, args, iters: int, trials: int) -> float:
    """Median per-iteration microseconds of `fn(*args)` repeated in a fori_loop."""

    a0 = args[0]

    @jax.jit
    def loop(*xs):
        def body(_, carry):
            # Data dependency on the carry keeps XLA from hoisting the call.
            a_i = xs[0] + (carry[0, 0] * jnp.float32(0.0)).astype(xs[0].dtype)
            y = fn(a_i, *xs[1:])
            return carry + y[:1, :1]

        return lax.fori_loop(0, iters, body, jnp.zeros((1, 1), jnp.float32))

    loop(a0, *args[1:]).block_until_ready()
    samples = []
    for _ in range(trials):
        t0 = time.perf_counter()
        loop(a0, *args[1:]).block_until_ready()
        samples.append((time.perf_counter() - t0) * 1e6 / iters)
    return statistics.median(samples)


def _run_shape(name, k, n, rows, iters, trials, seed):
    rng = np.random.default_rng(seed)
    w = jnp.asarray(rng.standard_normal((E_LOC, k, n)) * 0.02, dtype=jnp.bfloat16)
    (wp, ws1), blk, fbmx = PMX.prepare_mxfp4_expert_weights_jax(w, packed=True)
    (wp4, ws4), _, _ = PMX.prepare_mxfp4_expert_weights_jax(
        w, packed=True, ws_pack4=True
    )
    assert bool(jnp.all(wp4 == wp))
    desc = PMX.certisum_expert_desc_jax(blk)
    gs_np = _group_sizes(rng, rows)
    gs = jnp.asarray(gs_np)
    sorted_e = jnp.asarray(np.repeat(np.arange(E_LOC, dtype=np.int32), gs_np))
    x = jnp.asarray(rng.standard_normal((rows, k)), dtype=jnp.bfloat16)
    _, _, _, a_bf, a_blk = PMX.mxfp4_quantize_blocks_jax(x)
    k_pad, n_pad = wp.shape[1] * 8, wp.shape[2]
    a_in = jnp.pad(a_bf, ((0, 0), (0, k_pad - k))) if k_pad != k else a_bf
    certified = np.asarray(PMX.certisum_row_pass_jax(a_blk, desc, sorted_e))

    res = {
        "shape": name,
        "K": k,
        "N": n,
        "K_pad": k_pad,
        "N_pad": n_pad,
        "E_loc": E_LOC,
        "rows": rows,
        "certified_rows": int(certified.sum()),
        "hbm_bytes": {
            "wp": int(wp.size * 4),
            "ws_1perword": int(ws1.size * 4),
            "ws_4perword": int(ws4.size * 4),
        },
        "variants": [],
    }

    tilings = [(None, None)]
    if k_pad % 512 == 0:
        tilings.append((512, None))
    if n_pad % 512 == 0:
        tilings.append((None, 512))
    if k_pad % 512 == 0 and n_pad % 512 == 0:
        tilings.append((512, 512))

    base = None
    for bk, tn in tilings:
        outs = {}
        for layout, ws in (("ws1", ws1), ("ws4", ws4)):
            fn = jax.jit(
                lambda a, p, s, g, bk=bk, tn=tn: PMX.pallas_mxfp4_gmm(
                    a, p, s, g, bk=bk, tn=tn, interpret=_INTERPRET
                )
            )
            entry = {"layout": layout, "bk": bk or 256, "tn": tn or "default"}
            try:
                y = fn(a_in, wp, ws, gs)
                y.block_until_ready()
                outs[layout] = y
                entry["us"] = round(_time_us(fn, (a_in, wp, ws, gs), iters, trials), 3)
                entry["weight_GBps"] = round(
                    (wp.size * 4 + ws.size * 4) / (entry["us"] * 1e3), 1
                )
            except Exception as exc:  # report compile / lowering failures
                entry["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
            res["variants"].append(entry)
        valid = int(gs_np.sum())
        if "ws1" in outs and "ws4" in outs:
            mism = int(np.sum(_bits(outs["ws1"]) != _bits(outs["ws4"])))
            res["variants"][-1]["ws4_vs_ws1_mismatch_elems"] = mism
        if bk is None and tn is None:
            base = outs.get("ws1")
        elif base is not None:
            for layout, y in outs.items():
                diff = np.any(_bits(y)[:valid] != _bits(base)[:valid], axis=-1)
                cert = certified[:valid]
                tag = f"bk{bk or 256}_tn{tn or 'd'}_{layout}_vs_default"
                res[tag] = {
                    "certified_rows_differing": int(np.sum(diff & cert)),
                    "uncertified_rows_differing": int(np.sum(diff & ~cert)),
                }

    # Full CertiSum GEMM (fast path + Ozaki fallback), ws vs ws4.
    full = {}
    for layout, wm in (("ws1", (wp, ws1)), ("ws4", (wp, ws4))):
        fn = jax.jit(
            lambda a, p, s, g: PMX.certisum_mxfp4_gmm_jax(
                a,
                (p, s),
                desc,
                fbmx,
                sorted_e,
                g,
                jnp.int32(rows),
                n_dim=n,
                packed=True,
                use_pallas=True,
                out_bf16=False,
            )
        )
        try:
            y = fn(x, *wm, gs)
            y.block_until_ready()
            full[layout] = y
            res[f"certisum_{layout}_us"] = round(
                _time_us(fn, (x, *wm, gs), max(iters // 4, 10), trials), 3
            )
        except Exception as exc:
            res[f"certisum_{layout}_error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
    if len(full) == 2:
        res["certisum_ws4_vs_ws1_mismatch_elems"] = int(
            np.sum(_bits(full["ws1"]) != _bits(full["ws4"]))
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--out", default="")
    ap.add_argument("--shapes", default=",".join(s[0] for s in SHAPES))
    ap.add_argument("--rows", default=",".join(str(r) for r in ROWS))
    ap.add_argument(
        "--interpret",
        action="store_true",
        help="CPU smoke test: Pallas interpret mode + XLA Ozaki fallback reference",
    )
    args = ap.parse_args()
    if args.interpret:
        global _INTERPRET
        _INTERPRET = True
        orig = PMX.pallas_mxfp4_gmm
        PMX.pallas_mxfp4_gmm = lambda *a, **kw: orig(*a, **{**kw, "interpret": True})
        PMX.pallas_oz_gmm_row_raw = PMX.oz_ragged_dot_row_raw_ref
    want = set(args.shapes.split(","))
    rows_list = [int(r) for r in args.rows.split(",")]

    results = []
    for si, (name, k, n) in enumerate(SHAPES):
        if name not in want:
            continue
        for rows in rows_list:
            results.append(
                _run_shape(name, k, n, rows, args.iters, args.trials, 1000 * si + rows)
            )

    def _ok(r):
        m = [v.get("ws4_vs_ws1_mismatch_elems", 0) for v in r["variants"]]
        cert = [
            v["certified_rows_differing"]
            for kk, v in r.items()
            if kk.endswith("_vs_default")
        ]
        errs = [v for v in r["variants"] if "error" in v]
        return (
            not errs
            and sum(m) == 0
            and r.get("certisum_ws4_vs_ws1_mismatch_elems", 1) == 0
            and sum(cert) == 0
        )

    doc = {
        "device": str(jax.devices()[0].device_kind),
        "jax": jax.__version__,
        "all_0ulp": all(_ok(r) for r in results),
        "results": results,
    }
    text = json.dumps(doc, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()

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
"""Zero-TIM MoE speedups: fused Pallas SwiGLU and CertiSum dedup are 0-ULP.

CPU-only: Pallas kernels run with ``interpret=True`` (auto off-TPU).

The ``_mosaic_*`` helpers rely on Mosaic's per-op IEEE semantics instead of the
reference's ``optimization_barrier`` chain. XLA:CPU's LLVM backend contracts
``a * b + c`` into FMA, which Mosaic does not, so tests that run a Mosaic body
on CPU re-run themselves in a subprocess with
``--xla_backend_optimization_level=0`` (per-op IEEE, no contraction).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.zero_tim import ozaki_ops as OZ
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki as PO
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki_moe as PM

_STRICT_FLAG = "--xla_backend_optimization_level=0"


def _strict_ieee_or_rerun(request: pytest.FixtureRequest) -> bool:
    """Return True when the caller should run its body in this process.

    On CPU without ``_STRICT_FLAG`` the test is re-run (same node id) in a child
    process with the flag and this returns False after asserting it passed.
    """
    if jax.default_backend() != "cpu" or _STRICT_FLAG in os.environ.get(
        "XLA_FLAGS", ""
    ):
        return True
    env = dict(os.environ)
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + _STRICT_FLAG).strip()
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            request.node.nodeid,
        ],
        cwd=str(request.config.rootpath),
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-2000:]
    return False


def _u16(a: jax.Array) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))


def _i32(a: jax.Array) -> np.ndarray:
    return np.asarray(a, np.float32).view(np.int32)


def _bf16_from_bits(bits: np.ndarray) -> jax.Array:
    return jax.lax.bitcast_convert_type(jnp.asarray(bits, jnp.uint16), jnp.bfloat16)


def _all_bf16(shape=(512, 128)) -> jax.Array:
    return _bf16_from_bits(np.arange(65536, dtype=np.uint16).reshape(shape))


_SPECIAL_F32 = np.array(
    [
        0.0,
        -0.0,
        np.inf,
        -np.inf,
        np.nan,
        -np.nan,
        87.0,
        -87.0,
        87.5,
        -87.5,
        88.0,
        -88.0,
        86.9999,
        -86.9999,
        1e-45,
        -1e-45,
        1.1754942e-38,
        -1.1754942e-38,
        1.17549435e-38,
        3.4028235e38,
        -3.4028235e38,
        1.0,
        -1.0,
        0.5,
        -0.5,
        20.0,
        -20.0,
    ],
    dtype=np.float32,
)


# ------------------------------ L5b: SwiGLU ---------------------------------


def test_mosaic_sw_exp_neginf_matches_oz_bitwise(request):
    if not _strict_ieee_or_rerun(request):
        return
    rng = np.random.default_rng(5)
    xs = np.concatenate(
        [
            _SPECIAL_F32,
            np.asarray(_all_bf16().astype(jnp.float32)).reshape(-1),
            (rng.standard_normal(4096) * 60).astype(np.float32),
        ]
    )
    x = jnp.asarray(xs)
    got = jax.jit(lambda v: PO._mosaic_sw_exp(v, neginf_to_zero=True))(x)
    ref = jax.jit(OZ.sw_exp)(x)
    np.testing.assert_array_equal(_i32(got), _i32(ref))
    assert float(got[3]) == 0.0  # sw_exp(-inf) == +0.0, not NaN
    # Default graph keeps the legacy (-inf -> NaN) behaviour for existing kernels.
    assert np.isnan(float(jax.jit(PO._mosaic_sw_exp)(x)[3]))


@pytest.mark.parametrize("exhaustive", ["gate", "up"])
def test_pallas_silu_mul_exhaustive_bf16_bitwise(request, exhaustive):
    """Every bf16 bit pattern (subnormals, +-0, +-inf, NaNs, +-87) in each half."""
    if not _strict_ieee_or_rerun(request):
        return
    rng = np.random.default_rng(11)
    allv = np.arange(65536, dtype=np.uint16)
    other = rng.permutation(allv)
    g_bits, u_bits = (allv, other) if exhaustive == "gate" else (other, allv)
    gate_up = jnp.concatenate(
        [
            _bf16_from_bits(g_bits.reshape(512, 128)),
            _bf16_from_bits(u_bits.reshape(512, 128)),
        ],
        axis=-1,
    )
    got = PO.pallas_silu_mul_sw(gate_up, interpret=True)
    ref = jax.jit(OZ.silu_mul_sw)(gate_up)
    assert got.shape == (512, 128) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(_u16(got), _u16(ref))


@pytest.mark.parametrize(
    "lead,i_dim",
    [
        ((1,), 128),
        ((8,), 512),  # 35B decode M=1, topk=8, I_loc=512
        ((8,), 768),  # 30B I=768 (6 x 128 lanes)
        ((37,), 96),  # I not a multiple of 128, odd rows
        ((300,), 128),  # rows > block, no 16-divisor -> row pad
        ((272,), 1024),  # rows > block, 16-divisor
        ((2, 3), 64),  # leading dims
        ((0,), 128),  # empty
    ],
)
def test_pallas_silu_mul_shapes_bitwise(request, lead, i_dim):
    if not _strict_ieee_or_rerun(request):
        return
    rng = np.random.default_rng(sum(lead) + i_dim)
    scale = np.exp(rng.uniform(-12, 5, size=(*lead, 2 * i_dim))).astype(np.float32)
    x = (rng.standard_normal((*lead, 2 * i_dim)) * scale).astype(np.float32)
    gate_up = jnp.asarray(x, jnp.bfloat16)
    got = PO.pallas_silu_mul_sw(gate_up, interpret=True)
    ref = OZ.silu_mul_sw(gate_up)
    assert got.shape == ref.shape == (*lead, i_dim)
    np.testing.assert_array_equal(_u16(got), _u16(ref))


def test_pallas_silu_mul_small_blocks_bitwise(request):
    """Multi-block grids in both axes (block overrides) stay bit-identical."""
    if not _strict_ieee_or_rerun(request):
        return
    rng = np.random.default_rng(3)
    gate_up = jnp.asarray(rng.standard_normal((96, 2 * 384)) * 4, jnp.bfloat16)
    got = PO.pallas_silu_mul_sw(gate_up, interpret=True, block_rows=32, block_cols=128)
    np.testing.assert_array_equal(_u16(got), _u16(OZ.silu_mul_sw(gate_up)))


def test_silu_dispatch_both_paths_bitwise(request):
    if not _strict_ieee_or_rerun(request):
        return
    x = jnp.ones((4, 256), jnp.bfloat16)
    np.testing.assert_array_equal(
        _u16(PO.silu_mul_sw_dispatch(x, use_pallas=True)),
        _u16(PO.silu_mul_sw_dispatch(x, use_pallas=False)),
    )


def _ozaki_moe_problem(seed=6868):
    rng = np.random.default_rng(seed)
    e, k_top, h, i_full, m = 8, 4, 32, 64, 6
    x = jnp.asarray(rng.standard_normal((m, h)), jnp.bfloat16) * 0.5
    r_lg = jnp.asarray(rng.standard_normal((m, e)), jnp.float32)
    w13 = jnp.asarray(rng.standard_normal((e, h, 2 * i_full)), jnp.bfloat16) * 0.2
    w2 = jnp.asarray(rng.standard_normal((e, i_full, h)), jnp.bfloat16) * 0.2
    topw, topi = PM.ozaki_bitkey_router_topk_jax(r_lg, k_top)
    return x, w13, w2, topw, topi


def test_ozaki_moe_call_sites_pallas_silu_bitwise(request):
    if not _strict_ieee_or_rerun(request):
        return
    x, w13, w2, topw, topi = _ozaki_moe_problem()
    lin_cfg, down_cfg = (2, 1, 1), (2, 1, 1)
    s13, p13 = PM.slice_moe_w_oz_ekn_jax(w13, lin_cfg[1])
    s2, p2 = PM.slice_moe_w_oz_ekn_jax(w2, down_cfg[1])
    kw = dict(lin_cfg=lin_cfg, use_pallas=False)

    def tp1(ps):
        return PM.ozaki_moe_forward_tp1(
            x, topw, topi, s13, p13, s2, p2, down_cfg=down_cfg, pallas_silu=ps, **kw
        )

    def w13_tp(ps):
        return PM.ozaki_moe_w13_act_tp(x, topi, s13, p13, pallas_silu=ps, **kw)

    def ep_local(ps):
        return PM.ozaki_moe_forward_ep_local(
            x,
            topi,
            jnp.int32(4),
            tuple(s[4:] for s in s13),
            p13[4:],
            tuple(s[4:] for s in s2),
            p2[4:],
            down_cfg=down_cfg,
            pallas_silu=ps,
            **kw,
        )

    def w13_ep_tp(ps):
        return PM.ozaki_moe_w13_act_ep_tp(
            x,
            topi,
            jnp.int32(4),
            tuple(s[4:] for s in s13),
            p13[4:],
            pallas_silu=ps,
            **kw,
        )

    for fn in (tp1, w13_tp, ep_local, w13_ep_tp):
        a, b = jax.tree.leaves(fn(False)), jax.tree.leaves(fn(True))
        assert len(a) == len(b)
        for u, v in zip(a, b):
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(u, jnp.uint16))
                if u.dtype == jnp.bfloat16
                else np.asarray(u),
                np.asarray(jax.lax.bitcast_convert_type(v, jnp.uint16))
                if v.dtype == jnp.bfloat16
                else np.asarray(v),
            )


# ------------------------------ L5a: dedup ----------------------------------


@pytest.mark.parametrize("had32", [False, True])
@pytest.mark.parametrize("scale_mode", ["noclip", "ocp_v1"])
def test_mxfp4_quantize_live_matches_blocks_bitwise(had32, scale_mode):
    rng = np.random.default_rng(17)
    x = rng.standard_normal((64, 256)).astype(np.float32)
    x *= np.exp(rng.uniform(-30, 30, size=(64, 8, 1))).repeat(32, -1).reshape(64, 256)
    x[0, :32] = 0.0
    xb_bits = np.array(_u16(jnp.asarray(x, jnp.bfloat16)))
    xb_bits[1, :] = np.arange(256, dtype=np.uint16)  # subnormals + tiny
    xb_bits[2, :] = np.arange(65536 - 256, 65536, dtype=np.uint16)  # -inf / NaN
    xbf = _bf16_from_bits(xb_bits)
    kw = dict(scale_mode=scale_mode, use_fwht32=had32, exp_shift=(-2 if had32 else 0))
    _, _, f_ref, b_ref, blk_ref = PM.mxfp4_quantize_blocks_jax(xbf, **kw)
    f_new, b_new, blk_new = PM.mxfp4_quantize_live_jax(xbf, **kw)
    np.testing.assert_array_equal(_i32(f_new), _i32(f_ref))
    np.testing.assert_array_equal(_u16(b_new), _u16(b_ref))
    np.testing.assert_array_equal(np.asarray(blk_new), np.asarray(blk_ref))


def _hybrid_problem(seed, *, force_fallback, e_tot=4, m=8, h=128, inter=128, topk=2):
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((m, h)).astype(np.float32)
    if force_fallback:
        x_np[1, 0] = 3.0e9
        x_np[1, 40:] *= 1e-3
        x_np[5, 70] = -2.0e10
    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    w13 = jnp.asarray(rng.standard_normal((e_tot, h, 2 * inter)) * 0.1, jnp.bfloat16)
    w2 = jnp.asarray(rng.standard_normal((e_tot, inter, h)) * 0.1, jnp.bfloat16)
    logits = jnp.asarray(rng.standard_normal((m, e_tot)).astype(np.float32))
    tw, ti = PM.ozaki_bitkey_router_topk_jax(logits, topk=topk, renormalize=True)
    return x, w13, w2, tw, ti


def _prep(w_ekn, packed, had32):
    w_main, blk, fbmx = PM.prepare_mxfp4_expert_weights_jax(
        w_ekn, use_fwht32=had32, packed=packed
    )
    return w_main, blk, fbmx, PM.certisum_expert_desc_jax(blk)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("had32", [False, True])
@pytest.mark.parametrize("force_fallback", [False, True])
def test_hybrid_dedup_and_pallas_silu_bitwise(request, packed, had32, force_fallback):
    if not _strict_ieee_or_rerun(request):
        return
    x, w13, w2, tw, ti = _hybrid_problem(907, force_fallback=force_fallback)
    w13_main, _, fb13, d13 = _prep(w13, packed, had32)
    w2_main, _, fb2, d2 = _prep(w2, packed, had32)
    kw = dict(
        n13=w13.shape[2],
        h_dim=w2.shape[2],
        packed=packed,
        use_fwht32=had32,
        use_pallas=False,
    )
    args = (x, tw, ti, w13_main, d13, fb13, w2_main, d2, fb2)
    y_ref = PM.hybrid_moe_forward_tp1_jax(*args, **kw)
    for dd, ps in ((True, False), (False, True), (True, True)):
        y = PM.hybrid_moe_forward_tp1_jax(
            *args, certisum_dedup=dd, pallas_silu=ps, **kw
        )
        np.testing.assert_array_equal(_i32(y), _i32(y_ref))


@pytest.mark.parametrize("force_fallback", [False, True])
def test_hybrid_w13_act_ep_dedup_bitwise(request, force_fallback):
    """EP rank with non-local slots (invalid tail rows) + per-shard TP w13."""
    if not _strict_ieee_or_rerun(request):
        return
    x, w13, _, _, ti = _hybrid_problem(
        909, force_fallback=force_fallback, e_tot=8, m=16, topk=4
    )
    m13, _, f13, d13 = _prep(w13[4:], True, False)
    kw = dict(n13=w13.shape[2], packed=True, use_pallas=False)
    ref = PM.hybrid_moe_w13_act_jax(x, ti, jnp.int32(4), m13, d13, f13, **kw)
    got = PM.hybrid_moe_w13_act_jax(
        x,
        ti,
        jnp.int32(4),
        m13,
        d13,
        f13,
        certisum_dedup=True,
        pallas_silu=True,
        **kw,
    )
    np.testing.assert_array_equal(_u16(got[0]), _u16(ref[0]))
    for a, b in zip(got[1:], ref[1:]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_certisum_gmm_dedup_flag_bitwise_with_bias():
    x, w13, _, _, ti = _hybrid_problem(910, force_fallback=True)
    w_main, _, fb, d = _prep(w13, False, False)
    order, se, gs, nl, tok_idx, _ = PM._hybrid_sort_local(ti, jnp.int32(0), 4)
    a = OZ.ftz_bf16(x)[tok_idx]
    bias = jnp.asarray(
        np.random.default_rng(0).standard_normal((4, w13.shape[2])), jnp.bfloat16
    )
    kw = dict(n_dim=w13.shape[2], packed=False, use_pallas=False, bias_en=bias)
    for out_bf16 in (False, True):
        ref = PM.certisum_mxfp4_gmm_jax(
            a, w_main, d, fb, se, gs, nl, out_bf16=out_bf16, **kw
        )
        got = PM.certisum_mxfp4_gmm_jax(
            a, w_main, d, fb, se, gs, nl, out_bf16=out_bf16, certisum_dedup=True, **kw
        )
        np.testing.assert_array_equal(
            np.asarray(
                jax.lax.bitcast_convert_type(got, jnp.uint16 if out_bf16 else jnp.int32)
            ),
            np.asarray(
                jax.lax.bitcast_convert_type(ref, jnp.uint16 if out_bf16 else jnp.int32)
            ),
        )


# ------------------------------ wiring --------------------------------------


def test_l5_env_flags_default_off(monkeypatch):
    from vllm_torchtpu import envs

    for name in (
        "TPU_ZERO_TIM_PALLAS_SILU",
        "TPU_ZERO_TIM_CERTISUM_DEDUP",
        "TPU_ZERO_TIM_CERTISUM_COLFB",
    ):
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) is False
        monkeypatch.setenv(name, "1")
        assert getattr(envs, name) is True


def test_l5_op_tags_unchanged_when_off():
    zto = pytest.importorskip("vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops")
    assert zto._l5_tag(False, False) == "" and zto._l5_key(False, False) == ()
    assert zto._l5_tag(True, True) == "_psilu_dd"


# ---------------- L5c gate probe: per-column CertiSum certificate ------------


def _per_column_pass(a_desc, w_desc_en, sorted_eids):
    """Per-(row, column) CertiSum certificate `[R, N]` (column = weight row n)."""
    a_e, a_any, a_sf, a_s, a_m = a_desc
    w_e, w_any, w_sf, w_s, w_m = (d[sorted_eids] for d in w_desc_en)  # [R, N]
    t = jnp.minimum(a_s[:, None] * w_m, a_m[:, None] * w_s)
    e_ok = (a_e[:, None] + w_e - jnp.int32(2) >= jnp.int32(-126)) | (~w_any)
    return (~a_any)[:, None] | (
        (~a_sf)[:, None]
        & ~(w_sf & w_any)
        & e_ok
        & (t < jnp.float32(PM.CERTISUM_T_THRESH))
    )


def _l5c_fixture(seed, *, k, n, e, rows_per_e, n_dead, act):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((e, k, n)) * 0.02).astype(np.float32)
    nb = k // 32
    dead_cols = []
    for ei in range(e):
        for c in rng.choice(n, size=n_dead, replace=False):
            b = int(rng.integers(nb))
            # amax == 1.5 * 2^-123 -> noclip e_scale == -125 ("dead" block).
            blk = rng.uniform(-1.0, 1.0, size=32).astype(np.float32)
            blk = blk / np.max(np.abs(blk)) * np.float32(1.5 * 2.0**-123)
            w[ei, b * 32 : (b + 1) * 32, c] = blk
            dead_cols.append((ei, int(c)))
    r = e * rows_per_e
    a = rng.standard_normal((r, k)).astype(np.float32)
    if act == "outlier":
        # Per-32-block magnitudes spread over 2^-3 .. 2^3 (row span < 24, so the
        # activation side alone never span-fails) stress the Ozaki fallback.
        blk_scale = np.exp2(rng.integers(-3, 4, size=(r, k // 32, 1)))
        a = (a.reshape(r, k // 32, 32) * blk_scale).reshape(r, k).astype(np.float32)
    if act == "swiglu":
        a = np.asarray(
            OZ.silu_mul_sw(jnp.asarray(np.concatenate([a, a[::-1]], -1), jnp.bfloat16)),
            np.float32,
        )
    sorted_eids = np.repeat(np.arange(e, dtype=np.int32), rows_per_e)
    gs = np.full((e,), rows_per_e, np.int32)
    return (
        jnp.asarray(a, jnp.bfloat16),
        jnp.asarray(w, jnp.bfloat16),
        jnp.asarray(sorted_eids),
        jnp.asarray(gs),
        dead_cols,
    )


def _l5c_probe(cfg):
    a_bf16, w_ekn, se, gs, _ = _l5c_fixture(**cfg)
    e, k, n = w_ekn.shape
    w_main, blk_w, fbmx = PM.prepare_mxfp4_expert_weights_jax(w_ekn, packed=False)
    exp_desc = PM.certisum_expert_desc_jax(blk_w)
    a_f32, a_bf, a_desc, mx_a = PM.mxfp4_live_act_quant_jax(a_bf16)
    row_pass = PM.certisum_row_pass_from_desc_jax(a_desc, exp_desc, se)
    w_desc_en = PM.mxfp4_row_desc_jax(blk_w)  # 5 x [E, N]
    col_pass = _per_column_pass(a_desc, w_desc_en, se)
    y_fast = PM.mxfp4_fast_gmm_jax(
        a_bf, w_main, gs, packed=False, use_pallas=False, n_dim=n
    )
    all_rows = jnp.ones((a_bf.shape[0],), bool)
    g = PM.mxfp4_fb_raw_jax(
        a_f32, mx_a, w_main, fbmx, se, gs, all_rows, packed=False, n_dim=n
    )
    y_fb = PM.mxfp4_fb_epilogue_jax(g, mx_a, fbmx, se)
    fast_f = np.asarray(OZ.ftz_f32(y_fast))
    fb_f = np.asarray(OZ.ftz_f32(y_fb))
    fast_b = _u16(OZ.ftz_bf16(jnp.asarray(fast_f).astype(jnp.bfloat16)))
    fb_b = _u16(OZ.ftz_bf16(jnp.asarray(fb_f).astype(jnp.bfloat16)))
    rp = np.asarray(row_pass)
    cp = np.asarray(col_pass)
    new_el = (~rp)[:, None] & cp
    new_rows = (~rp) & cp.all(axis=1)
    eq_f = fast_f.view(np.int32) == fb_f.view(np.int32)
    eq_b = fast_b == fb_b
    return {
        "cfg": {kk: v for kk, v in cfg.items() if kk != "seed"},
        "rows": int(rp.size),
        "rows_fail_expert_wide": int((~rp).sum()),
        "rows_newly_pass_all_cols": int(new_rows.sum()),
        "elems_newly_pass": int(new_el.sum()),
        "elems_newly_pass_f32_mismatch": int((new_el & ~eq_f).sum()),
        "elems_newly_pass_bf16_mismatch": int((new_el & ~eq_b).sum()),
        "rows_newly_pass_f32_mismatch": int((new_rows[:, None] & ~eq_f).any(1).sum()),
        "elems_fail_per_col": int((~rp[:, None] & ~cp).sum()),
        "elems_fail_per_col_f32_mismatch": int((~rp[:, None] & ~cp & ~eq_f).sum()),
        "max_abs_diff_newly_pass": float(
            np.max(np.abs(fast_f - fb_f)[new_el]) if new_el.any() else 0.0
        ),
    }


@pytest.mark.parametrize(
    "cfg",
    [
        # 35B w13-like: K = H = 2048 contraction, N = 2 * I_loc slice.
        dict(seed=35, k=2048, n=256, e=4, rows_per_e=16, n_dead=3, act="rms"),
        # 35B w2-like: K = I_loc = 512 contraction on SwiGLU activations.
        dict(seed=36, k=512, n=256, e=4, rows_per_e=16, n_dead=3, act="swiglu"),
        # w13-like with block-wise activation outliers.
        dict(seed=37, k=2048, n=256, e=4, rows_per_e=16, n_dead=3, act="outlier"),
    ],
    ids=["w13_k2048", "w2_k512", "w13_outlier"],
)
def test_l5c_per_column_certificate_gate_probe(cfg):
    """Gate probe only (no runtime change): would a per-column certificate be 0-ULP?

    Dead weight blocks (e_eff = -125) drag the expert-wide `b_min_e` so that
    `e_min_row < -126` fails (nearly) every row into the Ozaki fallback. A
    per-column certificate keeps only the dead columns failing. Reports whether
    the fast-path output equals the current fallback output on every newly
    certified element / row.
    """
    res = _l5c_probe(cfg)
    print("L5C_GATE " + json.dumps(res, sort_keys=True))
    assert res["rows_fail_expert_wide"] > 0, "dead blocks did not trip e_min_row"
    assert res["elems_newly_pass"] > 0, "per-column certificate certified nothing"
    # Gate result on CPU: every newly certified element is already bit-identical
    # between the fast path and the current Ozaki fallback.
    assert res["elems_newly_pass_f32_mismatch"] == 0, res


# ------------- L5c runtime: column-subset fallback (CERTISUM_COLFB) ----------


def _colfb_prep(w_ekn, packed):
    w_main, blk, fbmx = PM.prepare_mxfp4_expert_weights_jax(w_ekn, packed=packed)
    col_desc = PM.certisum_col_desc_jax(blk)
    cols = PM.certisum_colfb_cols_np(
        np.asarray(PM.certisum_colfb_candidates_jax(col_desc, fbmx))
    )
    return w_main, fbmx, PM.certisum_expert_desc_jax(blk), (col_desc, jnp.asarray(cols))


def test_colfb_cols_np_padding():
    cand = np.zeros(1024, bool)
    assert PM.certisum_colfb_cols_np(cand).tolist() == [0] * 128
    cand[[5, 700, 701]] = True
    cols = PM.certisum_colfb_cols_np(cand)
    assert cols.shape == (128,) and cols[:3].tolist() == [5, 700, 701]
    assert set(cols[3:].tolist()) == {5}
    cand[:600] = True
    assert PM.certisum_colfb_cols_np(cand).tolist() == [0] * 128  # > max_cols


@pytest.mark.parametrize("packed", [False, True])
def test_fb_raw_column_subset_matches_full(packed):
    a_bf16, w_ekn, se, gs, _ = _l5c_fixture(
        seed=40, k=256, n=256, e=4, rows_per_e=8, n_dead=2, act="rms"
    )
    w_main, fbmx, _, _ = _colfb_prep(w_ekn, packed)
    a_f32, _, _, mx_a = PM.mxfp4_live_act_quant_jax(a_bf16)
    fail = jnp.asarray(np.arange(a_bf16.shape[0]) % 3 == 0)
    cols = jnp.asarray(np.array([7, 3, 255, 128, 7] + [0] * 123, np.int32))
    kw = dict(packed=packed, n_dim=256)
    g_full = PM.mxfp4_fb_raw_jax(a_f32, mx_a, w_main, fbmx, se, gs, fail, **kw)
    g_sub = PM.mxfp4_fb_raw_jax(
        a_f32, mx_a, w_main, fbmx, se, gs, fail, cols=cols, **kw
    )
    np.testing.assert_array_equal(np.asarray(g_sub), np.asarray(g_full)[:, :, cols])


def _colfb_branch_stats(a_bf16, w_main, fbmx, desc, colfb, se, n_valid):
    a_f32, a_bf, a_desc, mx_a = PM.mxfp4_live_act_quant_jax(a_bf16)
    valid = jnp.arange(a_bf16.shape[0]) < n_valid
    fail = valid & ~PM.certisum_row_pass_from_desc_jax(a_desc, desc, se)
    ok = PM.certisum_elem_pass_jax(a_desc, mx_a, colfb[0], fbmx, se)
    need = np.asarray(fail[:, None] & ~ok)
    in_s = np.zeros(need.shape[1], bool)
    in_s[np.asarray(colfb[1])] = True
    return {
        "fail_rows": int(np.asarray(fail).sum()),
        "need_elems": int(need.sum()),
        "outside": bool((need & ~in_s[None, :]).any()),
        "s_size": int(np.unique(np.asarray(colfb[1])).size),
    }


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "case", ["dead_cols", "dead_cols_swiglu", "act_outlier", "no_fail"]
)
def test_certisum_colfb_bitwise(packed, case):
    act = {"dead_cols_swiglu": "swiglu"}.get(case, "rms")
    a_bf16, w_ekn, se, gs, _ = _l5c_fixture(
        seed=41,
        k=512,
        n=256,
        e=4,
        rows_per_e=16,
        n_dead=0 if case == "no_fail" else 3,
        act=act,
    )
    if case == "act_outlier":  # activation span fail -> full-fallback branch
        a_np = np.array(a_bf16.astype(jnp.float32))
        a_np[1, 0], a_np[1, 40:] = 3.0e9, a_np[1, 40:] * 1e-3
        a_bf16 = jnp.asarray(a_np, jnp.bfloat16)
    w_main, fbmx, desc, colfb = _colfb_prep(w_ekn, packed)
    n_valid = jnp.int32(a_bf16.shape[0] - 3)
    st = _colfb_branch_stats(a_bf16, w_main, fbmx, desc, colfb, se, n_valid)
    if case.startswith("dead_cols"):
        assert st["fail_rows"] > 0 and st["need_elems"] > 0 and not st["outside"], st
    if case == "act_outlier":
        assert st["outside"], st
    if case == "no_fail":
        assert st["fail_rows"] == 0, st
    bias = jnp.asarray(np.random.default_rng(1).standard_normal((4, 256)), jnp.bfloat16)
    for out_bf16 in (False, True):
        kw = dict(n_dim=256, packed=packed, use_pallas=False, out_bf16=out_bf16)
        args = (a_bf16, w_main, desc, fbmx, se, gs, n_valid)
        ref = PM.certisum_mxfp4_gmm_jax(*args, bias_en=bias, **kw)
        got = PM.certisum_mxfp4_gmm_jax(*args, bias_en=bias, colfb=colfb, **kw)
        dt = jnp.uint16 if out_bf16 else jnp.int32
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(got, dt)),
            np.asarray(jax.lax.bitcast_convert_type(ref, dt)),
        )


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("force_fallback", [False, True])
def test_hybrid_colfb_bitwise(request, packed, force_fallback):
    """TP=1 hybrid MoE with dead weight columns: colfb (+dedup, +psilu) == base."""
    if not _strict_ieee_or_rerun(request):
        return
    x, _, _, tw, ti = _hybrid_problem(
        912, force_fallback=force_fallback, e_tot=4, m=8, h=256, topk=2
    )
    w13 = jnp.asarray(
        _l5c_fixture(43, k=256, n=256, e=4, rows_per_e=1, n_dead=3, act="rms")[1]
    )
    w2 = jnp.asarray(
        _l5c_fixture(44, k=128, n=256, e=4, rows_per_e=1, n_dead=3, act="rms")[1]
    )
    m13, f13, d13, cf13 = _colfb_prep(w13, packed)
    m2, f2, d2, cf2 = _colfb_prep(w2, packed)
    kw = dict(n13=256, h_dim=256, packed=packed, use_pallas=False)
    args = (x, tw, ti, m13, d13, f13, m2, d2, f2)
    y_ref = PM.hybrid_moe_forward_tp1_jax(*args, **kw)
    for dd, ps in ((False, False), (True, True)):
        y = PM.hybrid_moe_forward_tp1_jax(
            *args,
            w13_colfb=cf13,
            w2_colfb=cf2,
            certisum_dedup=dd,
            pallas_silu=ps,
            **kw,
        )
        np.testing.assert_array_equal(_i32(y), _i32(y_ref))


@pytest.mark.parametrize("packed", [False, True])
def test_rowpar_stages_dedup_bitwise(packed):
    x, w13, w2, _, ti = _hybrid_problem(913, force_fallback=True)
    w2_main, blk2, fb2, d2 = _prep(w2, packed, False)
    order, se, gs, nl, tok_idx, _ = PM._hybrid_sort_local(ti, jnp.int32(0), 4)
    act = jnp.asarray(
        np.random.default_rng(2).standard_normal((tok_idx.shape[0], w2.shape[1])),
        jnp.bfloat16,
    )
    kw = dict(n_dim=w2.shape[2], packed=packed, use_pallas=False)
    ra = PM.certisum_mxfp4_rowpar_stage_a_jax(act, w2_main, gs, **kw)
    da = PM.certisum_mxfp4_rowpar_stage_a_jax(
        act, w2_main, gs, certisum_dedup=True, **kw
    )
    for u, v in zip(ra, da):
        np.testing.assert_array_equal(np.asarray(u), np.asarray(v))
    bargs = (act, ra[1], ra[2], w2_main, d2, fb2, se, gs, nl)
    rb = PM.certisum_mxfp4_rowpar_stage_b_jax(*bargs, **kw)
    db = PM.certisum_mxfp4_rowpar_stage_b_jax(*bargs, certisum_dedup=True, **kw)
    for u, v in zip(rb, db):
        np.testing.assert_array_equal(np.asarray(u), np.asarray(v))


def test_colfb_s_sizes_35b_like():
    """Reports S for 35B-like shapes (E_loc=32, w13 N=1024 K=2048, w2 N=2048 K=512)."""
    out = {}
    for name, k, n in (("w13", 2048, 1024), ("w2", 512, 2048)):
        for n_dead in (0, 1, 3):
            _, w_ekn, _, _, _ = _l5c_fixture(
                seed=50 + n_dead, k=k, n=n, e=32, rows_per_e=1, n_dead=n_dead, act="rms"
            )
            _, blk, fbmx = PM.prepare_mxfp4_expert_weights_jax(w_ekn, packed=False)
            cand = np.asarray(
                PM.certisum_colfb_candidates_jax(PM.certisum_col_desc_jax(blk), fbmx)
            )
            cols = PM.certisum_colfb_cols_np(cand)
            out[f"{name}_dead{n_dead}"] = {
                "S": int(cand.sum()),
                "S_pad": int(cols.size),
            }
            if n_dead:
                assert int(cand.sum()) <= 32 * n_dead
    print("L5C_S_SIZES " + json.dumps(out, sort_keys=True))


def test_zero_tim_ops_hyb_colfb_cpu_buffers():
    zto = pytest.importorskip("vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops")
    torch = pytest.importorskip("torch")
    _, w_ekn, _, _, _ = _l5c_fixture(
        seed=60, k=256, n=256, e=4, rows_per_e=1, n_dead=2, act="rms"
    )
    _, blk, fbmx = PM.prepare_mxfp4_expert_weights_jax(w_ekn, packed=True)
    cdesc, cols = zto._hyb_colfb(
        torch.from_numpy(np.asarray(blk)), torch.from_numpy(np.asarray(fbmx))
    )
    assert tuple(cdesc.shape) == (5, 4, 256) and cdesc.dtype == torch.float32
    assert cols.dtype == torch.int32 and cols.numel() % 128 == 0
    cd_ref = PM.certisum_col_desc_jax(blk)
    np.testing.assert_array_equal(cdesc.numpy(), np.asarray(cd_ref))
    cand = np.asarray(PM.certisum_colfb_candidates_jax(cd_ref, fbmx))
    assert 0 < cand.sum() <= 8
    assert set(cols.numpy().tolist()) == set(np.nonzero(cand)[0].tolist())


def _split_ep_fixed_combine(ye_f32: jax.Array, topw: jax.Array, ep: int, per_channel: bool):
    """Simulate EP-rank disjoint expert split + AllReduce(MAX) + AllReduce(SUM, i32)."""
    m, topk, h = ye_f32.shape
    ye_i32 = jax.lax.bitcast_convert_type(OZ.ftz_f32(ye_f32), jnp.int32)
    owners = (jnp.arange(m * topk, dtype=jnp.int32).reshape(m, topk)) % ep
    wys = []
    scales = []
    for r in range(ep):
        mask = (owners == r)[:, :, None]
        ye_loc = jnp.where(mask, ye_i32, jnp.int32(0))
        wy_r, sc_r = PM.fixed_moe_ep_local_scale_f32(
            ye_loc, topw, per_channel=per_channel
        )
        wys.append(wy_r)
        scales.append(sc_r)
    scale_glob = scales[0]
    for sc_r in scales[1:]:
        scale_glob = jnp.maximum(scale_glob, sc_r)
    q_glob = jnp.zeros((m, h), dtype=jnp.int32)
    for wy_r in wys:
        q_glob = q_glob + PM.fixed_moe_ep_quantize_local_i32(
            wy_r, scale_glob, per_channel=per_channel
        )
    return PM.fixed_moe_ep_dequant_f32(
        q_glob, scale_glob, topk=topk, per_channel=per_channel
    )


@pytest.mark.parametrize("mode,per_channel", [("1", False), ("2", True)])
def test_fixed_ep_combine_0ulp_ep_invariance_and_edge_cases(mode, per_channel):
    """0-ULP across EP=1/2/4/8, Prefill==Decode, tiny e=-125, huge e=+120, outliers, zeros."""
    rng = np.random.default_rng(118)
    m, topk, h = 8, 8, 64
    topw = jnp.asarray(rng.dirichlet(np.ones(topk), size=m), dtype=jnp.float32)

    cases = {
        "normal": jnp.asarray(rng.normal(0.0, 1.5, size=(m, topk, h)), jnp.float32),
        "tiny_e_m125": jnp.asarray(
            rng.uniform(-1.5, 1.5, size=(m, topk, h)) * (2.0**-124), jnp.float32
        ),
        "large_e_p120": jnp.asarray(
            rng.uniform(-1.5, 1.5, size=(m, topk, h)) * (2.0**119), jnp.float32
        ),
        "same_sign_max": jnp.full((m, topk, h), jnp.float32(1.9999998)),
        "zeros_mixed": jnp.asarray(
            np.where(np.arange(m)[:, None, None] < 2, 0.0, rng.normal(0.0, 1.0, (m, topk, h))),
            jnp.float32,
        ),
    }
    out_arr = rng.normal(0.0, 1e-3, size=(m, topk, h)).astype(np.float32)
    out_arr[:, :, 0] = rng.normal(0.0, 1e3, size=(m, topk)).astype(np.float32)
    cases["outlier_1e6"] = jnp.asarray(out_arr, jnp.float32)

    for cname, ye in cases.items():
        w = jnp.ones((m, topk), jnp.float32) if cname == "same_sign_max" else topw
        ref_tp1 = PM.canon_moe_combine_fixed_f32(ye, w, per_channel=per_channel)
        assert bool(jnp.all(jnp.isfinite(ref_tp1))), cname
        for ep in (1, 2, 4, 8):
            got_ep = _split_ep_fixed_combine(ye, w, ep=ep, per_channel=per_channel)
            np.testing.assert_array_equal(
                np.asarray(got_ep).view(np.uint32),
                np.asarray(ref_tp1).view(np.uint32),
                err_msg=f"EP={ep} mismatch for mode={mode} case={cname}",
            )
        # Prefill == Decode (slice row 0 vs B=1)
        got_b1 = _split_ep_fixed_combine(ye[:1], w[:1], ep=4, per_channel=per_channel)
        np.testing.assert_array_equal(
            np.asarray(got_b1).view(np.uint32),
            np.asarray(ref_tp1[:1]).view(np.uint32),
            err_msg=f"P!=D mismatch for mode={mode} case={cname}",
        )
        if cname == "outlier_1e6" and per_channel:
            canon = PM.canon_moe_combine_f32(ye, w)
            diff = np.abs(np.asarray(ref_tp1[:, 1:], np.float64) - np.asarray(canon[:, 1:], np.float64))
            rel = np.linalg.norm(diff) / np.linalg.norm(np.asarray(canon[:, 1:], np.float64))
            assert rel < 1e-6


@pytest.mark.parametrize("fc_mode", ["1", "2"])
def test_ozaki_and_hybrid_moe_tp1_vs_ep_fixed_combine_0ulp(fc_mode):
    """End-to-end w8_oz2 & hybrid MXFP4 TP=1 vs EP=2 fixed combine stays 0-ULP."""
    x, w13, w2, topw, topi = _ozaki_moe_problem(seed=1180)
    per_ch = fc_mode == "2"
    lin_cfg, down_cfg = (2, 1, 1), (2, 1, 1)
    s13, p13 = PM.slice_moe_w_oz_ekn_jax(w13, lin_cfg[1])
    s2, p2 = PM.slice_moe_w_oz_ekn_jax(w2, down_cfg[1])

    y_tp1 = PM.ozaki_moe_forward_tp1(
        x, topw, topi, s13, p13, s2, p2,
        lin_cfg=lin_cfg, down_cfg=down_cfg, use_pallas=False,
        fixed_combine=fc_mode,
    )
    ye_r0 = PM.ozaki_moe_forward_ep_local(
        x, topi, jnp.int32(0),
        tuple(s[:4] for s in s13), p13[:4], tuple(s[:4] for s in s2), p2[:4],
        lin_cfg=lin_cfg, down_cfg=down_cfg, use_pallas=False,
    )
    ye_r1 = PM.ozaki_moe_forward_ep_local(
        x, topi, jnp.int32(4),
        tuple(s[4:] for s in s13), p13[4:], tuple(s[4:] for s in s2), p2[4:],
        lin_cfg=lin_cfg, down_cfg=down_cfg, use_pallas=False,
    )
    wy0, sc0 = PM.fixed_moe_ep_local_scale_f32(ye_r0, topw, per_channel=per_ch)
    wy1, sc1 = PM.fixed_moe_ep_local_scale_f32(ye_r1, topw, per_channel=per_ch)
    sc_g = jnp.maximum(sc0, sc1)
    q_g = PM.fixed_moe_ep_quantize_local_i32(wy0, sc_g, per_channel=per_ch) + (
        PM.fixed_moe_ep_quantize_local_i32(wy1, sc_g, per_channel=per_ch)
    )
    y_ep2 = PM.fixed_moe_ep_dequant_f32(
        q_g, sc_g, topk=topw.shape[1], per_channel=per_ch
    )
    np.testing.assert_array_equal(
        np.asarray(y_ep2).view(np.uint32), np.asarray(y_tp1).view(np.uint32)
    )


def _synth_elem_pass(a_e: int, ea: int, w_e: int, ew: int, *, k_dim: int | None = None) -> bool:
    """Call `certisum_elem_pass_jax` on a 1x1 synthetic descriptor."""
    a_desc = (
        jnp.array([a_e], dtype=jnp.int32),
        jnp.array([True], dtype=jnp.bool_),
        jnp.array([False], dtype=jnp.bool_),
        jnp.array([32.0], dtype=jnp.float32),
        jnp.array([2.0], dtype=jnp.float32),
    )
    # _row_exponent_from_amax(2^(e - 1)) == e for e in [-125, 127].
    mx_a = jnp.array([2.0 ** (ea - 1)], dtype=jnp.float32)
    col_desc = jnp.array(
        [[[float(w_e)]], [[1.0]], [[0.0]], [[32.0]], [[2.0]]], dtype=jnp.float32
    )
    w_fb_mx = jnp.array([[2.0 ** (ew - 1)]], dtype=jnp.float32)
    se = jnp.array([0], dtype=jnp.int32)
    if k_dim is None:
        ok = PM.certisum_elem_pass_jax(a_desc, mx_a, col_desc, w_fb_mx, se)
    else:
        ok = PM.certisum_elem_pass_jax(
            a_desc, mx_a, col_desc, w_fb_mx, se, k_dim=k_dim
        )
    return bool(np.asarray(ok)[0, 0])


def test_certisum_elem_pass_tiny_ea_counterexample():
    """Counterexample a_e=-125, ea=-122, w_e=ew=+5 must be rejected (and stay 0-ULP)."""
    # 1. Direct certificate check on the exact counterexample.
    assert not _synth_elem_pass(a_e=-125, ea=-122, w_e=5, ew=5), (
        "ea=-122 flushes fallback pea=pow2_f32(-129) to +0.0 while fast dot != 0"
    )

    # 2. End-to-end bitwise check: colfb vs colfb=None on a real tiny-activation row.
    k_dim, n_dim = 256, 128
    a_bf16 = jnp.full((1, k_dim), jnp.bfloat16(2.0 ** -123))  # a_e=-125, ea=-122
    w_np = np.zeros((1, k_dim, n_dim), dtype=np.float32)
    w_np[0, :, 0] = 128.0  # live col: w_e=+5, ew=+8 -> fast dot = 2^-108 != 0
    w_np[0, :, 1] = 2.0 ** -124  # dead col: triggers row_pass failure
    w_ekn = jnp.asarray(w_np, jnp.bfloat16)
    w_main, fbmx, desc, colfb = _colfb_prep(w_ekn, packed=True)
    se = jnp.array([0], dtype=jnp.int32)
    gs = jnp.array([1], dtype=jnp.int32)
    n_valid = jnp.int32(1)
    kw = dict(n_dim=n_dim, packed=True, use_pallas=False, out_bf16=False)
    ref = PM.certisum_mxfp4_gmm_jax(a_bf16, w_main, desc, fbmx, se, gs, n_valid, **kw)
    got = PM.certisum_mxfp4_gmm_jax(
        a_bf16, w_main, desc, fbmx, se, gs, n_valid, colfb=colfb, **kw
    )
    # Fallback flushes col 0 to +0.0; colfb must match bit-for-bit.
    assert float(np.asarray(ref)[0, 0]) == 0.0
    np.testing.assert_array_equal(_i32(got), _i32(ref))


def test_certisum_elem_pass_ea_boundaries():
    """Verify exact lower (-119/-120) and K-scaled upper (EA_MAX/EA_MAX+1) bounds."""
    # Lower boundary: ea=-119 passes, ea=-120 fails (with a_e=-122, w_e=ew=+5).
    assert _synth_elem_pass(a_e=-122, ea=-119, w_e=5, ew=5)
    assert not _synth_elem_pass(a_e=-122, ea=-120, w_e=5, ew=5)

    # Upper boundary: EA_MAX = 100 - ceil(log2(K / 2048)) for K > 2048, else 100.
    for k_dim, ea_max in ((256, 100), (2048, 100), (2049, 99), (4096, 99), (8192, 98)):
        # Pick a_e = ea_max - 2 (<= 98), w_e = ew = 0 -> na=1, nw=1, all other checks pass.
        a_e = ea_max - 2
        assert _synth_elem_pass(a_e=a_e, ea=ea_max, w_e=0, ew=0, k_dim=k_dim), (
            f"Expected PASS at K={k_dim}, ea={ea_max}"
        )
        assert not _synth_elem_pass(a_e=a_e, ea=ea_max + 1, w_e=0, ew=0, k_dim=k_dim), (
            f"Expected FAIL at K={k_dim}, ea={ea_max + 1}"
        )


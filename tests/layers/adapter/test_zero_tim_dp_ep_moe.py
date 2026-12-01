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
"""Unit tests for Zero-TIM MoE under DP>1, EP>1, and sequence parallelism."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.zero_tim import mode_spec
from vllm_torchtpu.kernels.zero_tim import pallas_ozaki_moe as PM
from vllm_torchtpu.layers.adapter.custom_ops import zero_tim_ops as zops
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.layers.adapter.quantization import unquantized as unq
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
    _resolve_zero_tim_moe_tp_group,
    zero_tim_moe_armed,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.routed_experts import _gathered_dp_rows


def _j2t(arr: jax.Array, dtype: torch.dtype | None = None) -> torch.Tensor:
    np_arr = np.asarray(jax.device_get(arr))
    if str(np_arr.dtype) == "bfloat16":
        t = torch.from_numpy(np_arr.astype(np.float32).copy()).to(torch.bfloat16)
    else:
        t = torch.from_numpy(np_arr.copy())
    return t.to(dtype) if dtype is not None else t


def _t2j(t: torch.Tensor) -> jax.Array:
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().cpu().numpy(), dtype=jnp.bfloat16)
    return jnp.asarray(t.cpu().numpy())


class _StepMailbox:
    """Thread-synchronized multi-rank collective simulator for CPU unit tests."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.calls: list[tuple[str, str, tuple[int, ...], tuple[int, ...]]] = []

    def exec_collective_sequence(
        self,
        rank_groups: dict[int, dict[str, tuple[int, ...]]],
        fn_per_rank,
    ) -> dict[int, torch.Tensor]:
        """Run identical collective DAG across ranks using per-call step replay.

        Every rank runs a generator or step-recorded callable; since Zero-TIM's
        collectives are unconditional and shape-static, we execute via threads
        synchronized on a per-(group_ranks, call_idx) barrier.
        """
        import threading

        barriers: dict[tuple[tuple[int, ...], int], threading.Barrier] = {}
        buffers: dict[tuple[tuple[int, ...], int], dict[int, torch.Tensor]] = defaultdict(
            dict
        )
        lock = threading.Lock()

        def _get_barrier(grp_ranks: tuple[int, ...], seq: int) -> threading.Barrier:
            key = (grp_ranks, seq)
            with lock:
                b = barriers.get(key)
                if b is None:
                    b = threading.Barrier(len(grp_ranks))
                    barriers[key] = b
                return b

        class _LiveGroup:
            def __init__(self, name: str, ranks: tuple[int, ...], rank: int):
                self.name = name
                self.ranks = tuple(ranks)
                self.world_size = len(self.ranks)
                self.rank = rank
                self.rank_in_group = self.ranks.index(rank)
                self.device_group = self
                self.cpu_group = self
                self._seq = 0

            def _exchange(self, kind: str, t: torch.Tensor) -> dict[int, torch.Tensor]:
                seq = self._seq
                self._seq += 1
                key = (self.ranks, seq)
                b = _get_barrier(self.ranks, seq)
                with lock:
                    buffers[key][self.rank] = t.clone()
                    self_calls.append((kind, self.name, self.ranks, tuple(t.shape)))
                b.wait()
                with lock:
                    snapshot = dict(buffers[key])
                b.wait()
                return snapshot

            def all_gather(self, t: torch.Tensor, dim: int = 0) -> torch.Tensor:
                snap = self._exchange("all_gather", t)
                return torch.cat([snap[r] for r in self.ranks], dim=dim)

            def all_reduce_op(self, t: torch.Tensor, op: str) -> torch.Tensor:
                snap = self._exchange(f"all_reduce_{op}", t)
                acc = snap[self.ranks[0]].clone()
                for r in self.ranks[1:]:
                    if op == "sum":
                        acc = acc + snap[r]
                    elif op == "max":
                        acc = torch.maximum(acc, snap[r])
                    else:
                        raise ValueError(op)
                return acc

            def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
                return self.all_reduce_op(t, "sum")

            def reduce_scatter(self, t: torch.Tensor, dim: int = 0) -> torch.Tensor:
                snap = self._exchange("reduce_scatter", t)
                acc = snap[self.ranks[0]].clone()
                for r in self.ranks[1:]:
                    acc = acc + snap[r]
                chunks = torch.chunk(acc, self.world_size, dim=dim)
                return chunks[self.rank_in_group].clone()

        self_calls = self.calls
        results: dict[int, torch.Tensor] = {}
        errors: list[BaseException] = []

        def _worker(rank: int) -> None:
            try:
                grps = {
                    name: _LiveGroup(name, ranks, rank)
                    for name, ranks in rank_groups[rank].items()
                }
                results[rank] = fn_per_rank(rank, grps)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            threading.Thread(target=_worker, args=(r,), daemon=True)
            for r in range(self.world_size)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=30.0)
            assert not th.is_alive(), "Simulated collective deadlocked!"
        if errors:
            raise errors[0]
        return results


def _make_moe_method(*, armed: bool = False) -> VllmUnquantizedFusedMoEMethod:
    m = VllmUnquantizedFusedMoEMethod.__new__(VllmUnquantizedFusedMoEMethod)
    torch.nn.Module.__init__(m)
    m._zero_tim_armed = armed
    m._skip_padded_tokens = False
    m._tpu_activation_str = "silu"
    m._tpu_topk_weights_float32 = True
    m.moe = SimpleNamespace(has_bias=False)
    return m


# ---------------------------------------------------------------------------
# 1. Platform env propagation (Q4)
# ---------------------------------------------------------------------------


def test_tpu_platform_additional_env_vars_includes_all_zero_tim_envs():
    """Every TPU_ZERO_TIM_* env var in envs.py must propagate to Ray/MP workers."""
    zero_tim_vars = {
        name for name in envs.environment_variables if name.startswith("TPU_ZERO_TIM_")
    }
    assert zero_tim_vars, "Expected TPU_ZERO_TIM_* entries in envs.py"
    propagated = set(TpuPlatform.additional_env_vars)
    missing = sorted(zero_tim_vars - propagated)
    assert not missing, f"Missing TPU_ZERO_TIM_* env vars in TpuPlatform: {missing}"


# ---------------------------------------------------------------------------
# 2. Single predicate zero_tim_moe_armed & supports_internal_mk (Q6)
# ---------------------------------------------------------------------------


def test_zero_tim_moe_armed_and_supports_internal_mk_matrix(monkeypatch):
    """supports_internal_mk tracks armed Zero-TIM state without breaking fget(None)
    or BF16 self-draft / MTP / bypassed layers."""
    prop = VllmUnquantizedFusedMoEMethod.supports_internal_mk

    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "w8_oz2")
    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0):
        # Class-level / None probe (test_pipelined_fused_moe.py compatibility).
        assert zero_tim_moe_armed(None) is False
        assert prop.fget(None) is False

        # Unarmed instance (e.g. BF16 draft, MTP, CPU test, pre-load).
        unarmed = _make_moe_method(armed=False)
        assert zero_tim_moe_armed(unarmed) is False
        assert unarmed.supports_internal_mk is False

        # Armed Zero-TIM instance claims internal dispatch/combine.
        armed = _make_moe_method(armed=True)
        assert zero_tim_moe_armed(armed) is True
        assert armed.supports_internal_mk is True

        # Bypass disables Zero-TIM ownership cleanly.
        with mode_spec.zero_tim_bypass():
            assert zero_tim_moe_armed(armed) is False
            assert armed.supports_internal_mk is False
        assert armed.supports_internal_mk is True

    # Chunk pipelining still enables supports_internal_mk when chunk_size > 0.
    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384):
        assert prop.fget(None) is True
        assert _make_moe_method(armed=False).supports_internal_mk is True

    # Mode off disables Zero-TIM ownership even if armed bit was set.
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "off")
    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0):
        assert _make_moe_method(armed=True).supports_internal_mk is False


@pytest.mark.parametrize(
    ("ztim_mode", "armed", "skip_final_ar", "expected"),
    [
        ("off", False, False, False),
        ("off", True, False, False),
        ("w8_oz2", False, False, False),
        ("w8_oz2", True, False, True),
        ("w8_oz2", True, True, False),
    ],
)
def test_moe_runner_fused_output_is_reduced_tracks_armed_under_compile(
    monkeypatch, ztim_mode, armed, skip_final_ar, expected
):
    """VllmMoERunner._fused_output_is_reduced matches zero_tim_moe_armed under
    fullgraph torch.compile."""
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", ztim_mode)
    method = _make_moe_method(armed=armed)
    method.moe_kernel = None
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace(quant_method=method)
    runner.moe_config = SimpleNamespace(skip_final_all_reduce=skip_final_ar)

    def probe(x):
        return x if runner._fused_output_is_reduced else x * 2

    x = torch.ones(2)
    with patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", False):
        torch._dynamo.reset()
        compiled = torch.compile(probe, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), x if expected else x * 2)


def test_bind_bf16_self_draft_clears_zero_tim_armed(monkeypatch):
    """BF16 self-draft binding must leave _zero_tim_armed=False."""
    method = _make_moe_method(armed=True)
    w13 = torch.randn(2, 16, 8, dtype=torch.bfloat16)
    w2 = torch.randn(2, 8, 8, dtype=torch.bfloat16)
    moe_cfg = SimpleNamespace(
        experts_per_token=2,
        moe_parallel_config=SimpleNamespace(use_ep=False),
    )
    target = torch.nn.Module()
    target.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
    target.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
    target.moe_config = moe_cfg
    draft = torch.nn.Module()
    draft.moe_config = moe_cfg
    draft.activation = "silu"

    monkeypatch.setattr(unq, "prebuild_fused_moe_kernel", lambda **kwargs: None)
    method.bind_bf16_self_draft(draft, target)
    assert method._zero_tim_armed is False


# ---------------------------------------------------------------------------
# 3. Fail-closed on pcp_size > 1 & non-EP DP>1 TP group resolution (Q3)
# ---------------------------------------------------------------------------


def test_zero_tim_pcp_gt_1_fails_closed(monkeypatch):
    """pcp_size > 1 under Zero-TIM must raise NotImplementedError."""
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "w8_oz2")
    method = _make_moe_method(armed=True)

    layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            pcp_size=2,
            experts_per_token=2,
            moe_parallel_config=SimpleNamespace(use_ep=True),
        ),
        _ozaki_w13_sl=torch.zeros(1),
    )
    # _forward_monolithic_tpu guard (simulated TPU device check via fake tensor).
    x = SimpleNamespace(device=SimpleNamespace(type="tpu"))
    with pytest.raises(NotImplementedError, match="pcp_size > 1"):
        method._forward_monolithic_tpu(layer, x, None)


def test_resolve_zero_tim_moe_tp_group_dp_non_ep(monkeypatch):
    """When use_ep=False and DP>1 expands moe_config.tp_size to DP*TP,
    _resolve_zero_tim_moe_tp_group must return get_ep_group()."""
    tp_grp = SimpleNamespace(world_size=2, ranks=(0, 1))
    ep_grp = SimpleNamespace(world_size=4, ranks=(0, 1, 2, 3))

    import vllm.distributed as vdist

    monkeypatch.setattr(vdist, "get_tp_group", lambda: tp_grp)
    monkeypatch.setattr(vdist, "get_ep_group", lambda: ep_grp)

    layer_dp_non_ep = SimpleNamespace(
        moe_config=SimpleNamespace(
            tp_size=4,
            moe_parallel_config=SimpleNamespace(use_ep=False),
        )
    )
    assert _resolve_zero_tim_moe_tp_group(layer_dp_non_ep) is ep_grp

    layer_pure_tp = SimpleNamespace(
        moe_config=SimpleNamespace(
            tp_size=2,
            moe_parallel_config=SimpleNamespace(use_ep=False),
        )
    )
    assert _resolve_zero_tim_moe_tp_group(layer_pure_tp) is tp_grp


# ---------------------------------------------------------------------------
# 4. Multi-rank _reduce_and_scatter_ep_i32 & ozaki_moe_ep_reduce_and_combine
# ---------------------------------------------------------------------------


def _patch_cpu_combine_ops(monkeypatch) -> None:
    """Wire Zero-TIM EP combine custom ops to their exact JAX reference helpers."""
    monkeypatch.setattr(
        zops,
        "_ensure_moe_ep_combine_op",
        lambda: lambda ye, tw: _j2t(
            PM.ozaki_moe_ep_combine_f32(_t2j(ye), _t2j(tw)), torch.float32
        ),
    )
    monkeypatch.setattr(
        zops,
        "_ensure_moe_ep_fixed_scale_op",
        lambda per_channel: lambda ye, tw: tuple(
            _j2t(a)
            for a in PM.fixed_moe_ep_local_scale_f32(
                _t2j(ye), _t2j(tw), per_channel=per_channel
            )
        ),
    )
    monkeypatch.setattr(
        zops,
        "_ensure_moe_ep_fixed_quant_op",
        lambda per_channel: lambda wy, sc: _j2t(
            PM.fixed_moe_ep_quantize_local_i32(
                _t2j(wy), _t2j(sc), per_channel=per_channel
            ),
            torch.int32,
        ),
    )
    monkeypatch.setattr(
        zops,
        "_ensure_moe_ep_fixed_dequant_op",
        lambda topk, per_channel: lambda q, sc: _j2t(
            PM.fixed_moe_ep_dequant_f32(
                _t2j(q), _t2j(sc), topk=topk, per_channel=per_channel
            ),
            torch.float32,
        ),
    )


def _make_disjoint_ep_slots(
    num_tokens: int, topk: int, hidden: int, ep_size: int, seed: int = 0
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Generate per-EP-rank disjoint bitcast-int32 `[M, K, H]` tensors + global sum."""
    g = torch.Generator().manual_seed(seed)
    owner = torch.randint(0, ep_size, (num_tokens, topk), generator=g)
    vals_f32 = torch.randn(num_tokens, topk, hidden, generator=g, dtype=torch.float32)
    vals_i32 = vals_f32.view(torch.int32)
    per_rank = []
    for r in range(ep_size):
        mask = (owner == r).unsqueeze(-1)
        per_rank.append(torch.where(mask, vals_i32, torch.zeros_like(vals_i32)))
    weights = torch.softmax(
        torch.randn(num_tokens, topk, generator=g, dtype=torch.float32), dim=-1
    )
    return per_rank, vals_i32, weights


@pytest.mark.parametrize("fc_mode", ["0", "1", "2"])
@pytest.mark.parametrize(
    "topology",
    ["dp4_tp1_ep4", "dp2_tp2_ep4", "sp_dp2_tp2_ep4", "non_ortho_fallback"],
)
def test_ozaki_moe_ep_reduce_and_combine_dp_ep_0ulp(monkeypatch, fc_mode, topology):
    """Bitwise 0-ULP parity across all 4 ranks for DP=4/TP=1/EP=4, DP=2/TP=2/EP=4,
    SP DP=2/TP=2/EP=4, and Strategy C fallback vs DP=1/TP=4/EP=4 across fc0/1/2."""
    _patch_cpu_combine_ops(monkeypatch)
    monkeypatch.setenv("TPU_ZERO_TIM_EP_FIXED_COMBINE", fc_mode)

    ep_size = 4
    k, h = 4, 16
    s_total = 12  # divisible by 4 and 2
    per_rank_ye, full_ye_i32, full_weights = _make_disjoint_ep_slots(
        s_total, k, h, ep_size, seed=132 + int(fc_mode)
    )

    # Reference: DP=1, TP=4, EP=4 (dispatch=None).
    ref_mb = _StepMailbox(ep_size)
    ref_grps = {r: {"ep": (0, 1, 2, 3)} for r in range(ep_size)}
    ref_out = ref_mb.exec_collective_sequence(
        ref_grps,
        lambda r, grps: zops.ozaki_moe_ep_reduce_and_combine(
            per_rank_ye[r], full_weights, ep_group=grps["ep"]
        ),
    )
    for r in range(1, ep_size):
        assert torch.equal(ref_out[0].view(torch.int32), ref_out[r].view(torch.int32))
    ref_full = ref_out[0]

    # Target topology under test.
    mb = _StepMailbox(ep_size)
    if topology == "dp4_tp1_ep4":
        rank_grps = {
            r: {"ep": (0, 1, 2, 3), "tok": (0, 1, 2, 3), "tp": (r,)}
            for r in range(ep_size)
        }
        local_rows = s_total // 4
        is_sp, dp_size = False, 4
        slice_of_rank = lambda r: slice(r * local_rows, (r + 1) * local_rows)
    elif topology == "dp2_tp2_ep4":
        # dp_rank = r // 2, tp_rank = r % 2
        rank_grps = {
            0: {"ep": (0, 1, 2, 3), "tok": (0, 2), "tp": (0, 1)},
            1: {"ep": (0, 1, 2, 3), "tok": (1, 3), "tp": (0, 1)},
            2: {"ep": (0, 1, 2, 3), "tok": (0, 2), "tp": (2, 3)},
            3: {"ep": (0, 1, 2, 3), "tok": (1, 3), "tp": (2, 3)},
        }
        local_rows = s_total // 2
        is_sp, dp_size = False, 2
        slice_of_rank = lambda r: slice((r // 2) * local_rows, (r // 2 + 1) * local_rows)
    elif topology == "sp_dp2_tp2_ep4":
        rank_grps = {
            r: {"ep": (0, 1, 2, 3), "tok": (0, 1, 2, 3)} for r in range(ep_size)
        }
        local_rows = s_total // 4
        is_sp, dp_size = True, 2
        slice_of_rank = lambda r: slice(r * local_rows, (r + 1) * local_rows)
    else:
        # Strategy C fallback: tp_group omitted so orthogonal 2D fast-path is bypassed.
        rank_grps = {
            0: {"ep": (0, 1, 2, 3), "tok": (0, 2)},
            1: {"ep": (0, 1, 2, 3), "tok": (1, 3)},
            2: {"ep": (0, 1, 2, 3), "tok": (0, 2)},
            3: {"ep": (0, 1, 2, 3), "tok": (1, 3)},
        }
        local_rows = s_total // 2
        is_sp, dp_size = False, 2
        slice_of_rank = lambda r: slice((r // 2) * local_rows, (r // 2 + 1) * local_rows)

    def _run_rank(r: int, grps: dict[str, object]) -> torch.Tensor:
        dispatch = zops.ZeroTimTokenDispatch(
            tok_group=grps["tok"],
            local_rows=local_rows,
            is_sequence_parallel=is_sp,
            dp_size=dp_size,
            tp_group=grps.get("tp"),
        )
        tw_loc = full_weights[slice_of_rank(r)]
        tw_arg = tw_loc if fc_mode == "0" else full_weights
        return zops.ozaki_moe_ep_reduce_and_combine(
            per_rank_ye[r],
            tw_arg,
            ep_group=grps["ep"],
            dispatch=dispatch,
            local_topk_weights=tw_loc,
        )

    out = mb.exec_collective_sequence(rank_grps, _run_rank)

    # Bitwise 0-ULP check on EVERY rank.
    for r in range(ep_size):
        expected = ref_full[slice_of_rank(r)]
        assert out[r].shape == expected.shape
        assert torch.equal(
            out[r].view(torch.int32), expected.view(torch.int32)
        ), f"Bit mismatch on rank {r} for {topology} fc={fc_mode}"

    # Collective-structure verification: exact minimal collectives per strategy.
    kinds_by_group = [(kind, name) for kind, name, _, _ in mb.calls]
    if topology in ("dp4_tp1_ep4", "sp_dp2_tp2_ep4"):
        # Strategy A: single reduce_scatter over ep; NO all_reduce_sum!
        assert ("reduce_scatter", "ep") in kinds_by_group
        assert ("all_reduce_sum", "ep") not in kinds_by_group
    elif topology == "dp2_tp2_ep4":
        # Strategy B: reduce_scatter over tok (DP) + all_reduce_sum over tp!
        assert ("reduce_scatter", "tok") in kinds_by_group
        assert ("all_reduce_sum", "tp") in kinds_by_group
        assert ("all_reduce_sum", "ep") not in kinds_by_group
    else:
        # Strategy C fallback: all_reduce_sum over ep + local slice.
        assert ("all_reduce_sum", "ep") in kinds_by_group
        assert ("reduce_scatter", "ep") not in kinds_by_group


@pytest.mark.parametrize("fc_mode", ["0", "1", "2"])
def test_ozaki_moe_ep_reduce_and_combine_non_ep_dispatch_0ulp(monkeypatch, fc_mode):
    """Non-EP path (has_ep=False, e.g. hybrid MXFP4 with DP>1) slices local rows
    with 0-ULP parity across fc0/1/2."""
    _patch_cpu_combine_ops(monkeypatch)
    monkeypatch.setenv("TPU_ZERO_TIM_EP_FIXED_COMBINE", fc_mode)

    _, full_ye_i32, full_weights = _make_disjoint_ep_slots(8, 4, 16, 4, seed=7)
    ref = zops.ozaki_moe_ep_reduce_and_combine(
        full_ye_i32, full_weights, ep_group=None
    )
    for rank in range(4):
        tok_grp = SimpleNamespace(world_size=4, rank_in_group=rank, ranks=(0, 1, 2, 3))
        dispatch = zops.ZeroTimTokenDispatch(
            tok_group=tok_grp,
            local_rows=2,
            is_sequence_parallel=False,
            dp_size=4,
        )
        tw_loc = full_weights[rank * 2 : (rank + 1) * 2]
        out = zops.ozaki_moe_ep_reduce_and_combine(
            full_ye_i32,
            tw_loc,
            ep_group=None,
            dispatch=dispatch,
            local_topk_weights=tw_loc,
        )
        assert torch.equal(
            out.view(torch.int32), ref[rank * 2 : (rank + 1) * 2].view(torch.int32)
        )


def test_slice_zero_tim_token_rows_uses_rank_in_group_not_dp_rank():
    """Slicing must index by tok_group.rank_in_group (safe under non-zero offset)."""
    t = torch.arange(24, dtype=torch.int32).reshape(8, 3)
    # Ranks (4, 5, 6, 7) -> rank_in_group=2 must take rows [4:6], not [6*2:].
    tok_grp = SimpleNamespace(world_size=4, rank_in_group=2, ranks=(4, 5, 6, 7))
    dispatch = zops.ZeroTimTokenDispatch(
        tok_group=tok_grp, local_rows=2, is_sequence_parallel=False, dp_size=4
    )
    sliced = zops.slice_zero_tim_token_rows(t, dispatch)
    assert torch.equal(sliced, t[4:6])


# ---------------------------------------------------------------------------
# 5. MoERunner contract: NO naive dispatch/combine when Zero-TIM is armed
# ---------------------------------------------------------------------------


class _ForbiddenCommunicator:
    """Fails immediately if upstream MoERunner triggers naive dispatch or combine."""

    def dispatch_router_logits(self, *args, **kwargs):
        raise AssertionError("Naive dispatch_router_logits must not run for Zero-TIM")

    def dispatch(self, *args, **kwargs):
        raise AssertionError("Naive dispatch must not run for Zero-TIM")

    def combine(self, *args, **kwargs):
        raise AssertionError("Naive combine must not run for Zero-TIM (would 4x output)")


@pytest.mark.parametrize("is_sp", [False, True])
def test_moe_runner_dp_ep_skips_naive_dispatch_and_combine(monkeypatch, is_sp):
    """Armed Zero-TIM MoE sets do_naive_dispatch_combine=False, skips
    TpuDeviceCommunicator.combine(), and reports num_gathered_dp_ranks=1."""
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "w8_oz2")
    method = _make_moe_method(armed=True)
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.layer_name = "model.layers.0.mlp.experts"
    runner.routed_experts = SimpleNamespace(quant_method=method)
    runner._shared_experts = None
    runner.moe_config = SimpleNamespace(
        dp_size=4,
        dp_rank=2,
        ep_size=4,
        tp_size=1,
        pcp_size=1,
        is_sequence_parallel=is_sp,
        use_ep=True,
        moe_parallel_config=SimpleNamespace(
            use_ep=True,
            dp_size=4,
            ep_size=4,
            tp_size=1,
            is_sequence_parallel=is_sp,
            use_all2all_kernels=False,
        ),
    )

    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0):
        assert runner.do_naive_dispatch_combine is False
        assert _gathered_dp_rows(runner) == (1, 0)

        x = torch.randn(4, 8)
        logits = torch.randn(4, 16)
        ep_stub = SimpleNamespace(device_communicator=_ForbiddenCommunicator())
        import vllm.distributed as vdist

        monkeypatch.setattr(vdist, "get_ep_group", lambda: ep_stub)
        x_d, l_d = runner._maybe_dispatch(x, logits)
        assert x_d is x and l_d is logits
        y_c = runner._maybe_combine(None, x)
        assert y_c is x


# ---------------------------------------------------------------------------
# 6. End-to-end _forward_monolithic_tpu routing, capture_fn, and collectives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fc_mode", ["0", "1"])
@pytest.mark.parametrize(
    "scenario",
    ["dp4_ep4", "sp_dp2_tp2_ep4", "dp4_non_ep_tp4", "dp4_non_ep_replicated"],
)
def test_forward_monolithic_tpu_dispatch_capture_and_0ulp(
    monkeypatch, fc_mode, scenario
):
    """End-to-end _forward_monolithic_tpu across all 4 ranks verifying:
    - exact 0-ULP match vs single-rank reference;
    - fc0 skips topk_weights all_gather while fc1 gathers it;
    - capture_fn receives local [S, K] (non-SP) or engine-local [S_full, K] (SP);
    - non-EP DP>1 uses ep_group and slices output back to [S, H].
    """
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "w8_oz2")
    monkeypatch.setenv("TPU_ZERO_TIM_EP_FIXED_COMBINE", fc_mode)
    _patch_cpu_combine_ops(monkeypatch)

    world_size = 4
    k, h, num_experts = 4, 16, 8
    s_total = 12
    g = torch.Generator().manual_seed(2026)
    x_all = torch.randn(s_total, h, generator=g, dtype=torch.bfloat16)
    logits_all = torch.randn(s_total, num_experts, generator=g, dtype=torch.float32)

    # Deterministic bit-exact synthetic expert table E[e] -> linear scale on x.
    expert_scales = torch.linspace(0.5, 2.25, num_experts, dtype=torch.float32)

    def _fake_router(router_logits, *, topk, **kwargs):
        vals, ids = torch.topk(router_logits, k=topk, dim=-1)
        return torch.softmax(vals, dim=-1).to(torch.float32), ids.to(torch.int32)

    def _fake_ep_local(x, topk_ids, experts_start, layer):
        start = int(experts_start.item())
        end = start + (num_experts // world_size)
        m = x.shape[0]
        out_f32 = torch.zeros((m, k, h), dtype=torch.float32)
        xf = x.to(torch.float32)
        for ki in range(k):
            eids = topk_ids[:, ki]
            mask = (eids >= start) & (eids < end)
            sc = expert_scales[eids.clamp(0, num_experts - 1)].unsqueeze(-1)
            out_f32[:, ki, :] = torch.where(mask.unsqueeze(-1), xf * sc, 0.0)
        return out_f32.view(torch.int32)

    def _fake_tp1(x, topk_weights, topk_ids, layer):
        m = x.shape[0]
        xf = x.to(torch.float32)
        ye_f32 = torch.zeros((m, k, h), dtype=torch.float32)
        for ki in range(k):
            sc = expert_scales[topk_ids[:, ki]].unsqueeze(-1)
            ye_f32[:, ki, :] = xf * sc
        return _j2t(
            PM.ozaki_moe_ep_combine_f32(
                _t2j(ye_f32.view(torch.int32)), _t2j(topk_weights)
            ),
            torch.float32,
        )

    # Fake non-EP TP=4 path splitting experts across K (summing 4 equal quarters).
    def _fake_w13_act_tp(x, topk_ids, layer):
        return x, torch.ones(x.shape[0]), None, topk_ids, None

    def _fake_w2_raw_tp(act_loc, mx_global, group_sizes, layer):
        # Return quarter contribution in int32-scaled form (exact sum across 4 ranks).
        return act_loc.to(torch.float32) * 0.25, None

    def _fake_epi_combine_tp(g_cat, eh_dn, sorted_e, order, topk_weights, layer):
        return _fake_tp1(g_cat.to(torch.bfloat16), topk_weights, sorted_e, layer)

    # Compute exact single-rank reference output (matching fc_mode for EP paths).
    tw_all, tid_all = _fake_router(logits_all, topk=k)
    full_ye = torch.zeros((s_total, k, h), dtype=torch.float32)
    for ki in range(k):
        full_ye[:, ki, :] = x_all.to(torch.float32) * expert_scales[tid_all[:, ki]].unsqueeze(-1)
    if scenario in ("dp4_ep4", "sp_dp2_tp2_ep4"):
        ref_full = zops.ozaki_moe_ep_reduce_and_combine(
            full_ye.view(torch.int32), tw_all, ep_group=None
        )
    else:
        ref_full = _fake_tp1(x_all, tw_all, tid_all, None)

    monkeypatch.setattr(zops, "ozaki_bitkey_router_topk", _fake_router)
    monkeypatch.setattr(zops, "ozaki_moe_forward_ep_local", _fake_ep_local)
    monkeypatch.setattr(zops, "ozaki_moe_forward_tp1", _fake_tp1)
    monkeypatch.setattr(zops, "ozaki_moe_w13_act_tp", _fake_w13_act_tp)
    monkeypatch.setattr(zops, "ozaki_moe_w2_raw_tp", _fake_w2_raw_tp)
    monkeypatch.setattr(zops, "ozaki_moe_epilogue_combine_tp", _fake_epi_combine_tp)

    # Allow _forward_monolithic_tpu's `x.device.type == "tpu"` gate to run on CPU
    # by wrapping x with a thin subclass or patching funcol in non-EP TP path.
    import torch.distributed._functional_collectives as funcol

    monkeypatch.setattr(
        funcol,
        "all_reduce",
        lambda t, op, pg: pg.all_reduce_op(t, op),
    )

    class _FakeTpuTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def device(self):
            return SimpleNamespace(type="tpu")

    # Ensure zero_tim_ops sees CPU tensors so simulated group methods run cleanly.
    monkeypatch.setattr(
        zops,
        "zero_tim_all_gather",
        lambda t, dim, grp: grp.all_gather(t.as_subclass(torch.Tensor), dim=dim),
    )
    monkeypatch.setattr(
        zops,
        "_zero_tim_all_reduce",
        lambda t, op, grp=None, *, dev_group=None: (grp or dev_group).all_reduce_op(
            t.as_subclass(torch.Tensor), op
        ),
    )
    monkeypatch.setattr(
        zops,
        "_zero_tim_reduce_scatter_sum_i32",
        lambda t, grp: (
            grp.reduce_scatter(
                t.as_subclass(torch.Tensor).reshape(t.shape[0], -1), dim=0
            ).reshape(t.shape[0] // grp.world_size, *t.shape[1:])
            if t.ndim > 2
            else grp.reduce_scatter(t.as_subclass(torch.Tensor), dim=0)
        ),
    )

    import threading
    import vllm.distributed as vdist

    tls = threading.local()
    monkeypatch.setattr(vdist, "get_dp_group", lambda: tls.grps["dp"])
    monkeypatch.setattr(vdist, "get_ep_group", lambda: tls.grps["ep"])
    monkeypatch.setattr(vdist, "get_tp_group", lambda: tls.grps["tp"])

    mb = _StepMailbox(world_size)
    captured: dict[int, list[torch.Tensor]] = {r: [] for r in range(world_size)}
    local_rows = s_total // 4

    if scenario == "dp4_ep4":
        rank_grps = {
            r: {"ep": (0, 1, 2, 3), "dp": (0, 1, 2, 3), "tp": (r,)}
            for r in range(world_size)
        }
        use_ep, ep_size, moe_tp_size, dp_size, is_sp = True, 4, 1, 4, False
    elif scenario == "sp_dp2_tp2_ep4":
        rank_grps = {
            0: {"ep": (0, 1, 2, 3), "dp": (0, 2), "tp": (0, 1)},
            1: {"ep": (0, 1, 2, 3), "dp": (1, 3), "tp": (0, 1)},
            2: {"ep": (0, 1, 2, 3), "dp": (0, 2), "tp": (2, 3)},
            3: {"ep": (0, 1, 2, 3), "dp": (1, 3), "tp": (2, 3)},
        }
        use_ep, ep_size, moe_tp_size, dp_size, is_sp = True, 4, 1, 2, True
    elif scenario == "dp4_non_ep_tp4":
        rank_grps = {
            r: {"ep": (0, 1, 2, 3), "dp": (0, 1, 2, 3), "tp": (r,)}
            for r in range(world_size)
        }
        use_ep, ep_size, moe_tp_size, dp_size, is_sp = False, 1, 4, 4, False
    else:
        rank_grps = {
            r: {"ep": (0, 1, 2, 3), "dp": (0, 1, 2, 3), "tp": (r,)}
            for r in range(world_size)
        }
        use_ep, ep_size, moe_tp_size, dp_size, is_sp = False, 1, 1, 4, False

    def _run(r: int, grps: dict[str, object]) -> torch.Tensor:
        tls.grps = grps
        method = _make_moe_method(armed=True)
        layer = SimpleNamespace(
            moe_config=SimpleNamespace(
                experts_per_token=k,
                tp_size=moe_tp_size,
                tp_rank=0,
                ep_size=ep_size,
                ep_rank=r if use_ep else 0,
                dp_size=dp_size,
                dp_rank=r if dp_size == 4 else r // 2,
                pcp_size=1,
                is_sequence_parallel=is_sp,
                moe_parallel_config=SimpleNamespace(use_ep=use_ep),
            ),
            renormalize=True,
            scoring_func="softmax",
            e_score_correction_bias=None,
            _experts_start=torch.tensor(r * (num_experts // world_size), dtype=torch.int32),
            _ozaki_w13_sl=torch.zeros(1),
            capture_fn=lambda ids: captured[r].append(ids.clone()),
        )
        sl = slice(r * local_rows, (r + 1) * local_rows)
        return method._forward_monolithic_tpu(
            layer, _FakeTpuTensor(x_all[sl]), logits_all[sl]
        )

    out = mb.exec_collective_sequence(rank_grps, _run)

    # 1. Bitwise 0-ULP output on every rank.
    for r in range(world_size):
        sl = slice(r * local_rows, (r + 1) * local_rows)
        assert torch.equal(out[r].view(torch.int32), ref_full[sl].view(torch.int32))

    # 2. Routed-experts capture shape & values.
    for r in range(world_size):
        assert len(captured[r]) == 1
        if is_sp:
            # DP engine r//2 owns rows [ (r//2)*6 : (r//2 + 1)*6 ].
            s_full = s_total // dp_size
            eng = r // 2
            assert torch.equal(
                captured[r][0], tid_all[eng * s_full : (eng + 1) * s_full]
            )
        else:
            sl = slice(r * local_rows, (r + 1) * local_rows)
            assert torch.equal(captured[r][0], tid_all[sl])

    # 3. Collective economy checks.
    ag_calls_per_rank = (
        sum(1 for kind, _, _, _ in mb.calls if kind == "all_gather") // world_size
    )
    if scenario == "dp4_non_ep_replicated":
        assert len(mb.calls) == 0, "Replicated non-EP DP must run zero collectives"
    elif scenario in ("dp4_ep4", "sp_dp2_tp2_ep4"):
        # fc0 gathers ONLY x and topk_ids (2 gathers); fc1 also gathers topk_weights (3).
        expected_ag = 2 if fc_mode == "0" else 3
        assert ag_calls_per_rank == expected_ag


def test_routed_experts_capturer_sp_check_forward_passes(monkeypatch):
    """Under sequence parallelism with DP=2 TP=2, TPURoutedExpertsCapturer(1, 0)
    accepts the engine-local [S_full, K] slice emitted by Zero-TIM MoE."""
    from vllm.forward_context import set_forward_context
    from vllm.platforms import current_platform

    from tests.layers.adapter.routed_experts_test_utils import (
        TOPK,
        make_capturer,
        make_vllm_config,
        use_host_events,
    )

    monkeypatch.setattr(current_platform, "device_type", "cpu")
    use_host_events(monkeypatch)
    capturer = make_capturer(moe_layer_ids=(0,), num_gathered_dp_ranks=1)

    s_full = 16
    ids_dp0 = torch.randint(0, 64, (s_full, TOPK), dtype=torch.int32)
    ids_dp1 = torch.randint(0, 64, (s_full, TOPK), dtype=torch.int32)
    ids_gathered = torch.cat([ids_dp0, ids_dp1], dim=0)

    # DP engine 1 (tp_ranks=(2, 3) inside ep_ranks=(0, 1, 2, 3)) slices rows [16:32].
    with set_forward_context(None, make_vllm_config(), num_tokens=s_full):
        capturer.capture(0, ids_gathered[s_full : 2 * s_full])
    table = capturer.check_forward(s_full)
    assert table.shape == (s_full, 3, TOPK)
    assert torch.equal(table[:, 0].to(torch.int32), ids_dp1)


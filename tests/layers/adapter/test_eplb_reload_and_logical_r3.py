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
"""CPU unit tests for EPLB reload router reset, (k,n) gate permute, and logical R3 remap."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_torchtpu.layers.adapter import expert_placement, routed_experts_capturer
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.routed_experts_capturer import HostSnapshot


class _FakePlacedMoE(torch.nn.Module):
    def __init__(self, order: tuple[int, ...], flipped: bool = False):
        super().__init__()
        num_experts = len(order)
        self.routed_experts = SimpleNamespace(
            layer_name="layers.0.mlp",
            global_num_experts=num_experts,
            e_score_correction_bias=None,
        )
        setattr(self.routed_experts, expert_placement.EXPERT_ORDER_ATTR, order)
        self.gate = torch.nn.Module()
        if flipped:
            # (k, n) layout: [hidden, num_experts]
            w = torch.arange(4 * num_experts, dtype=torch.float32).reshape(4, num_experts)
            self.gate.weight = torch.nn.Parameter(w)
            setattr(self.gate, WEIGHT_FLIPPED_ATTR, True)
        else:
            # [num_experts, hidden]
            w = torch.arange(num_experts * 4, dtype=torch.float32).reshape(num_experts, 4)
            self.gate.weight = torch.nn.Parameter(w)


def test_repermute_placed_routers_after_sync_handles_flipped_and_partial(monkeypatch):
    order = (3, 0, 2, 1)
    model = torch.nn.Module()
    model.moe0 = _FakePlacedMoE(order, flipped=False)
    model.moe1 = _FakePlacedMoE(order, flipped=True)
    orig0 = model.moe0.gate.weight.detach().clone()
    orig1 = model.moe1.gate.weight.detach().clone()

    # Register placed MoE layers the same way load-time placement does.
    monkeypatch.setattr(
        expert_placement,
        "_APPLIED_LAYERS",
        {"layers.0.mlp": order},
    )

    # Initial permute
    expert_placement.permute_routers(model)
    assert torch.equal(model.moe0.gate.weight, orig0[list(order)])
    assert torch.equal(model.moe1.gate.weight, orig1[:, list(order)])

    # Simulate partial online RL sync updating ONLY moe1 with fresh logical weights
    model.moe1.gate.weight.data.copy_(orig1 * 2.0)
    cleared = expert_placement.repermute_placed_routers_after_sync(
        model, updated_keys={"moe1.gate.weight"}
    )
    assert cleared == 1
    # moe0 must NOT be double-permuted; moe1 must be re-permuted once on columns
    assert torch.equal(model.moe0.gate.weight, orig0[list(order)])
    assert torch.equal(model.moe1.gate.weight, (orig1 * 2.0)[:, list(order)])


def test_host_snapshot_wait_remaps_physical_to_logical_idempotently():
    order = (3, 0, 2, 1)
    phys_ids = torch.tensor([[[0, 1], [2, 3]]], dtype=torch.int32)  # [1, 2, 2]
    fake_copy = SimpleNamespace(num_tokens=1, host_table=phys_ids)

    class _FakeEvent:
        def record(self):
            pass

        def synchronize(self):
            pass

    with patch.object(routed_experts_capturer, "TpuEvent", _FakeEvent):
        snap = HostSnapshot(
            [fake_copy],
            num_tokens=1,
            shape_per_token=(2, 2),
            dtype=torch.int32,
            placed_slot_tables={0: torch.tensor(order, dtype=torch.long)},
        )

    snap.wait()
    # Column 0 remapped via `order`: [0, 1] -> [3, 0]; Column 1 untouched: [2, 3]
    assert snap.rows[0, 0].tolist() == [3, 0]
    assert snap.rows[0, 1].tolist() == [2, 3]

    # Second wait() must be idempotent (must not remap [3, 0] again!)
    snap.wait()
    assert snap.rows[0, 0].tolist() == [3, 0]
    assert snap.rows[0, 1].tolist() == [2, 3]

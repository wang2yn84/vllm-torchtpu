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
"""Unit tests for min_p and synchronous speculative repetition_penalty."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    RejectionSampler,
    gather_spec_sampling_params_with_min_p,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    apply_min_p_mask,
    apply_temperature_fp32,
    apply_top_k_top_p,
    reconstruct_processed_logits,
    should_apply_top_k_top_p,
)
from vllm_torchtpu.runner.repetition_penalty import RepetitionPenaltyTracker


def _ref_min_p_probs(logits: torch.Tensor, temp: float, min_p: float) -> torch.Tensor:
    scaled = logits.to(torch.float32) / temp
    probs = torch.softmax(scaled, dim=-1)
    if min_p > 0.0:
        thr = probs.amax(dim=-1, keepdim=True) * min_p
        scaled = torch.where(probs >= thr, scaled, torch.full_like(scaled, float("-inf")))
    return torch.softmax(scaled, dim=-1)


def test_apply_min_p_mask_matches_softmax_reference():
    torch.manual_seed(0)
    logits = torch.randn(4, 256, dtype=torch.bfloat16) * 3.0
    temps = torch.tensor([[0.7], [0.7], [1.0], [0.0]], dtype=torch.float32)
    min_p = torch.tensor([[0.05], [0.2], [0.0], [0.2]], dtype=torch.float32)
    scaled = apply_temperature_fp32(logits, temps)
    masked = apply_min_p_mask(scaled, min_p)
    proc = reconstruct_processed_logits(scaled, masked, True, temperatures=temps)
    got_probs = torch.softmax(proc, dim=-1)

    for row, (t, mp) in enumerate([(0.7, 0.05), (0.7, 0.2), (1.0, 0.0)]):
        ref = _ref_min_p_probs(logits[row : row + 1], t, mp)
        tvd = 0.5 * torch.abs(got_probs[row : row + 1] - ref).sum().item()
        assert tvd < 1e-6, f"row {row}: TVD={tvd}"
    # Greedy row (T=0.0) stays completely unmasked.
    assert torch.isfinite(proc[3]).all()
    assert should_apply_top_k_top_p(True, True, False) is True
    assert should_apply_top_k_top_p(True, True, True) is False


def test_rejection_sampler_min_p_processed_logits_and_full_bucket_gather():
    torch.manual_seed(7)
    vocab = 128
    # Full bucket B=2, K=2 -> 4 draft tokens; segment_ids has out-of-range pad=2.
    req_temps = torch.tensor([[0.7], [0.8]], dtype=torch.float32)
    req_top_k = torch.tensor([[0], [20]], dtype=torch.int32)
    req_top_p = torch.tensor([[1.0], [0.95]], dtype=torch.float32)
    req_min_p = torch.tensor([[0.1], [0.05]], dtype=torch.float32)
    seg_ids = torch.tensor([0, 0, 1, 2], dtype=torch.int32)

    tok_t, tok_k, tok_p, tok_mp = gather_spec_sampling_params_with_min_p(
        req_temps, req_top_k, req_top_p, req_min_p, seg_ids
    )
    assert tok_mp[3, 0].item() == 0.0  # Out-of-range slot gets neutral 0.0
    assert tok_mp[0, 0].item() == pytest.approx(0.1)

    target_logits = torch.randn(4, vocab, dtype=torch.bfloat16) * 2.5
    draft_ids = torch.tensor([1, 2, 3, -1], dtype=torch.int32)
    num_draft = torch.tensor([2, 1], dtype=torch.int32)
    bonus_ids = torch.tensor([4, 5], dtype=torch.int32)
    group_idx = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
    accept_u = torch.full((4,), 0.5, dtype=torch.float32)
    recover_u = torch.full((4, vocab), 0.5, dtype=torch.float32)

    sampler = RejectionSampler()
    with torch.compiler.set_stance("force_eager"):
        selected, proc_logits = sampler(
            draft_token_ids=draft_ids,
            num_draft_tokens=num_draft,
            target_logits=target_logits,
            bonus_token_ids=bonus_ids,
            segment_ids=seg_ids,
            group_indices=group_idx,
            max_draft_tokens=2,
            temperatures=tok_t,
            top_k=tok_k,
            top_p=tok_p,
            min_p=tok_mp,
            accept_u=accept_u,
            recover_u=recover_u,
            do_sampling=True,
            apply_topk_topp=True,
            return_processed_logits=True,
        )
    assert selected.shape == (2, 3)
    # Row 0: min_p=0.1 alone (top_k=0, top_p=1.0) must match reference TVD < 1e-6.
    ref0 = _ref_min_p_probs(target_logits[0:1], 0.7, 0.1)
    got0 = torch.softmax(proc_logits[0:1], dim=-1)
    assert 0.5 * torch.abs(got0 - ref0).sum().item() < 1e-6


def test_sync_spec_repetition_penalty_causal_draft_prefix():
    vocab = 64
    tracker = RepetitionPenaltyTracker(
        max_num_reqs=4,
        vocab_size=vocab,
        async_scheduling=False,
        speculative_decoding=True,
    )
    assert tracker.supported is True

    # Request 0: prompt=[2], output=[5], penalty=2.0, K=2 drafts=[7, 9].
    # Verify row 0 sees {2, 5}; row 1 sees {2, 5, 7}; row 2 (bonus) sees {2, 5, 7, 9}.
    # Request 1: unpenalized, K=1 draft=[11].
    input_batch = SimpleNamespace(
        req_id_to_index={"r0": 0, "r1": 1},
        req_ids=["r0", "r1"],
        repetition_penalties_reqs={"r0"},
        repetition_penalties_cpu=np.array([2.0, 1.0], dtype=np.float32),
        req_output_token_ids=[[5], [1]],
    )
    requests = {
        "r0": SimpleNamespace(prompt_token_ids=[2]),
        "r1": SimpleNamespace(prompt_token_ids=[3]),
    }
    logits = torch.full((6, vocab), 4.0, dtype=torch.float32)
    with torch.compiler.set_stance("force_eager"):
        out = tracker.apply_verify(
            logits,
            input_batch,
            requests,
            start=0,
            end=2,
            draft_lengths=[2, 1],
            draft_token_ids_cpu=np.array([7, 9, 11], dtype=np.int32),
        )
    # Row 0: tokens 2, 5 penalized (4.0 / 2.0 = 2.0); tokens 7, 9 NOT yet seen!
    assert out[0, 2].item() == pytest.approx(2.0)
    assert out[0, 5].item() == pytest.approx(2.0)
    assert out[0, 7].item() == pytest.approx(4.0)
    assert out[0, 9].item() == pytest.approx(4.0)
    # Row 1: token 7 now seen (2.0); token 9 NOT yet seen (4.0)!
    assert out[1, 7].item() == pytest.approx(2.0)
    assert out[1, 9].item() == pytest.approx(4.0)
    # Row 2 (bonus): tokens 2, 5, 7, 9 all seen (2.0); unseen token 12 untouched (4.0).
    assert out[2, 7].item() == pytest.approx(2.0)
    assert out[2, 9].item() == pytest.approx(2.0)
    assert out[2, 12].item() == pytest.approx(4.0)
    # Request 1 rows (rows 3, 4) and padding row 5 untouched (4.0).
    assert torch.all(out[3:] == 4.0)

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
"""Processed logprobs helpers for speculative decoding verify chunks."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.outputs import LogprobsTensors

from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID

if TYPE_CHECKING:
    from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata


@dataclass(frozen=True)
class SpecVerifyLogprobs:
    """Post-processing logits captured during one speculative verify chunk.

    Either `full_logits` (all-greedy chunks without grammar or processors, where
    the post-min_tokens verify logits already represent processed logits) or the
    `(target_logits, bonus_logits, bonus_tokens)` triple is populated.
    """

    full_logits: torch.Tensor | None = None
    target_logits: torch.Tensor | None = None
    bonus_logits: torch.Tensor | None = None
    bonus_tokens: torch.Tensor | None = None


def _real_req_mask(
    bonus_logits_indices: torch.Tensor, draft_lengths: torch.Tensor
) -> torch.Tensor:
    """Identify real (non-padded) request rows without a host scalar count.

    Padded requests carry bonus index 0 and draft length 0, so their start row
    is 0, whereas every real request after index 0 starts past the rows of
    earlier requests.
    """
    bonus_rows = bonus_logits_indices.to(torch.int64)
    lengths = draft_lengths.to(torch.int64)
    start = bonus_rows - lengths
    req = torch.arange(start.shape[0], device=start.device, dtype=torch.int64)
    return (req == 0) | (start > 0)


def _valid_target_slot_mask(
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    draft_lengths: torch.Tensor,
    real_req: torch.Tensor,
) -> torch.Tensor:
    """Identify real (non-padded) draft positions in `target_logits`."""
    num_reqs = draft_lengths.shape[0]
    seg = segment_ids.to(torch.int64)
    grp = group_indices.to(torch.int64)
    lengths = draft_lengths.to(torch.int64)
    in_req = (seg >= 0) & (seg < num_reqs)
    safe_seg = seg.clamp(min=0, max=num_reqs - 1)
    return in_req & real_req[safe_seg] & (grp >= 0) & (grp < lengths[safe_seg])


def _spec_target_row_tokens_impl(
    next_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    draft_lengths: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
) -> torch.Tensor:
    """Token chosen at each `target_logits` row, shaped `[num_tokens, 1]` int64.

    Accepted draft slots take their draft token; the first rejected slot takes
    its recovered token; discarded and padded slots take token 0 (the host
    drops those rows).
    """
    num_reqs, num_slots = next_tokens.shape
    real_req = _real_req_mask(bonus_logits_indices, draft_lengths)
    valid_slot = _valid_target_slot_mask(
        segment_ids, group_indices, draft_lengths, real_req
    )
    safe_seg = segment_ids.to(torch.int64).clamp(min=0, max=num_reqs - 1)
    safe_grp = group_indices.to(torch.int64).clamp(min=0, max=num_slots - 1)
    chosen = next_tokens[safe_seg, safe_grp].to(torch.int64)
    valid = valid_slot & (chosen != INVALID_TOKEN_ID) & (chosen >= 0)
    return torch.where(valid, chosen, torch.zeros_like(chosen)).unsqueeze(-1)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _spec_target_row_tokens_compiled(
    next_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    draft_lengths: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
) -> torch.Tensor:
    return _spec_target_row_tokens_impl(
        next_tokens, segment_ids, group_indices, draft_lengths, bonus_logits_indices
    )


def spec_target_row_tokens(
    next_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    draft_lengths: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
) -> torch.Tensor:
    """Dispatch `spec_target_row_tokens` (compiled on TPU, eager on CPU)."""
    fn = (
        _spec_target_row_tokens_compiled
        if next_tokens.device.type == "tpu"
        else _spec_target_row_tokens_impl
    )
    return fn(
        next_tokens, segment_ids, group_indices, draft_lengths, bonus_logits_indices
    )


def _merge_spec_logprobs_impl(
    target_token_ids: torch.Tensor,
    target_logprobs: torch.Tensor,
    target_ranks: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    bonus_logprobs: torch.Tensor,
    bonus_ranks: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    draft_lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter gathered target and bonus logprobs into verify-logits row order.

    Merging after `gather_logprobs` operates on `[num_tokens + 1, 1 + K_lp]`
    tensors rather than full-vocab `[num_tokens + 1, V]` logits. Padded target
    and bonus rows route to the extra sink row at index `num_tokens`, which is
    sliced off so pad-0 sentinels never overwrite row 0.
    """
    num_tokens, width = target_logprobs.shape
    device = target_logprobs.device

    real_req = _real_req_mask(bonus_logits_indices, draft_lengths)
    valid_target = _valid_target_slot_mask(
        segment_ids, group_indices, draft_lengths, real_req
    )

    target_rows = target_logits_indices.to(torch.int64)
    valid_target = valid_target & (target_rows >= 0) & (target_rows < num_tokens)
    target_dst = torch.where(
        valid_target, target_rows, torch.full_like(target_rows, num_tokens)
    )

    bonus_rows = bonus_logits_indices.to(torch.int64)
    valid_bonus = real_req & (bonus_rows >= 0) & (bonus_rows < num_tokens)
    bonus_dst = torch.where(
        valid_bonus, bonus_rows, torch.full_like(bonus_rows, num_tokens)
    )

    merged_ids = torch.zeros(
        (num_tokens + 1, width), dtype=target_token_ids.dtype, device=device
    )
    merged_ids = merged_ids.index_copy(0, target_dst, target_token_ids)
    merged_ids = merged_ids.index_copy(0, bonus_dst, bonus_token_ids)

    merged_lps = torch.zeros(
        (num_tokens + 1, width), dtype=target_logprobs.dtype, device=device
    )
    merged_lps = merged_lps.index_copy(0, target_dst, target_logprobs)
    merged_lps = merged_lps.index_copy(0, bonus_dst, bonus_logprobs)

    merged_ranks = torch.zeros(
        (num_tokens + 1,), dtype=target_ranks.dtype, device=device
    )
    merged_ranks = merged_ranks.index_copy(0, target_dst, target_ranks)
    merged_ranks = merged_ranks.index_copy(0, bonus_dst, bonus_ranks)

    return merged_ids[:num_tokens], merged_lps[:num_tokens], merged_ranks[:num_tokens]


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _merge_spec_logprobs_compiled(
    target_token_ids: torch.Tensor,
    target_logprobs: torch.Tensor,
    target_ranks: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    bonus_logprobs: torch.Tensor,
    bonus_ranks: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    draft_lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _merge_spec_logprobs_impl(
        target_token_ids,
        target_logprobs,
        target_ranks,
        bonus_token_ids,
        bonus_logprobs,
        bonus_ranks,
        target_logits_indices,
        bonus_logits_indices,
        segment_ids,
        group_indices,
        draft_lengths,
    )


def merge_spec_logprobs(
    target_lp: LogprobsTensors,
    bonus_lp: LogprobsTensors,
    target_logits_indices: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    draft_lengths: torch.Tensor,
) -> LogprobsTensors:
    """Merge target-row and bonus-row `LogprobsTensors` into verify-row order."""
    fn = (
        _merge_spec_logprobs_compiled
        if target_lp.logprobs.device.type == "tpu"
        else _merge_spec_logprobs_impl
    )
    ids, lps, ranks = fn(
        target_lp.logprob_token_ids,
        target_lp.logprobs,
        target_lp.selected_token_ranks,
        bonus_lp.logprob_token_ids,
        bonus_lp.logprobs,
        bonus_lp.selected_token_ranks,
        target_logits_indices,
        bonus_logits_indices,
        segment_ids,
        group_indices,
        draft_lengths,
    )
    return LogprobsTensors(
        logprob_token_ids=ids,
        logprobs=lps,
        selected_token_ranks=ranks,
    )


def gather_spec_processed_logprobs(
    gather_logprobs_fn: Callable[[torch.Tensor, torch.Tensor], LogprobsTensors],
    spec_row_tokens_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
    ],
    next_tokens: torch.Tensor,
    md: "SpecDecodeMetadata",
    lp_state: SpecVerifyLogprobs,
) -> LogprobsTensors:
    """Compute verify-row `LogprobsTensors` from captured processed logits."""
    if lp_state.full_logits is not None:
        row_tokens = spec_row_tokens_fn(
            next_tokens,
            md.bonus_logits_indices,
            md.draft_lengths,
            md.final_logits_indices,
        )
        return gather_logprobs_fn(lp_state.full_logits, row_tokens)
    assert (
        lp_state.target_logits is not None
        and lp_state.bonus_logits is not None
        and lp_state.bonus_tokens is not None
    )
    target_row_tokens = spec_target_row_tokens(
        next_tokens,
        md.segment_ids,
        md.group_indices,
        md.draft_lengths,
        md.bonus_logits_indices,
    )
    target_lp = gather_logprobs_fn(lp_state.target_logits, target_row_tokens)
    bonus_lp = gather_logprobs_fn(lp_state.bonus_logits, lp_state.bonus_tokens)
    return merge_spec_logprobs(
        target_lp,
        bonus_lp,
        md.target_logits_indices,
        md.bonus_logits_indices,
        md.segment_ids,
        md.group_indices,
        md.draft_lengths,
    )


def precompile_spec_processed_logprobs(
    runner,
    num_tokens: int,
    reachable_reqs: list[int],
    k: int,
    row_tokens: torch.Tensor,
    synchronize_fn: Callable[[object], None],
    *,
    raw_logits_dtype: torch.dtype | None = None,
) -> None:
    """Warm fp32 `gather_logprobs` and target+bonus merge graphs for one bucket."""
    device = runner.device
    base_dtype = (
        raw_logits_dtype
        if raw_logits_dtype is not None
        else runner._hidden_states_dtype
    )
    if base_dtype != torch.float32:
        fp32_logits = torch.zeros(
            (num_tokens, runner.vocab_size), dtype=torch.float32, device=device
        )
        out_fp32 = runner.gather_logprobs(fp32_logits, row_tokens)
        synchronize_fn(out_fp32.logprobs)

    width = 1 + max(0, int(runner.model_config.max_logprobs))
    target_logits_indices = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    segment_ids = torch.zeros(num_tokens, dtype=torch.int64, device=device)
    group_indices = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    dummy_target_lp = LogprobsTensors(
        logprob_token_ids=torch.zeros((num_tokens, width), dtype=torch.int32, device=device),
        logprobs=torch.zeros((num_tokens, width), dtype=torch.float32, device=device),
        selected_token_ranks=torch.zeros(num_tokens, dtype=torch.int32, device=device),
    )
    for num_reqs in reachable_reqs:
        next_tokens = torch.zeros((num_reqs, k + 1), dtype=torch.int32, device=device)
        draft_lengths = torch.zeros(num_reqs, dtype=torch.int32, device=device)
        bonus_logits_indices = torch.zeros(num_reqs, dtype=torch.int32, device=device)
        target_tokens = spec_target_row_tokens(
            next_tokens, segment_ids, group_indices, draft_lengths, bonus_logits_indices
        )
        dummy_bonus_lp = LogprobsTensors(
            logprob_token_ids=torch.zeros(
                (num_reqs, width), dtype=torch.int32, device=device
            ),
            logprobs=torch.zeros((num_reqs, width), dtype=torch.float32, device=device),
            selected_token_ranks=torch.zeros(num_reqs, dtype=torch.int32, device=device),
        )
        merged = merge_spec_logprobs(
            dummy_target_lp,
            dummy_bonus_lp,
            target_logits_indices,
            bonus_logits_indices,
            segment_ids,
            group_indices,
            draft_lengths,
        )
        synchronize_fn((target_tokens, merged.logprobs))

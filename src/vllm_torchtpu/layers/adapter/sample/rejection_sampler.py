# Copyright 2025 Google LLC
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
"""Torch-based rejection sampler for speculative decoding on TPU."""

from typing import TYPE_CHECKING, Literal, overload

import torch
from vllm.v1.spec_decode.utils import unconditional_to_conditional_rates

from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    SAMPLING_EPS,
    apply_temperature_fp32,
    apply_top_k_top_p,
    reconstruct_processed_logits,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

logger = init_logger(__name__)

# Placeholder token ID for rejected tokens
PLACEHOLDER_TOKEN_ID = -1


def _gather_spec_sampling_params_impl(
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    segment_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather per-request sampling params onto per-draft-token rows.

    Padding positions carry `segment_ids == num_reqs`, which equals
    `temperatures.shape[0]` when the batch fills its request bucket. Clamp the
    index and fill out-of-range slots with neutral values (T=1, k=0, p=1) so
    the gather is always in-bounds and never aliases the last request.
    """
    num_reqs = temperatures.shape[0]
    valid = ((segment_ids >= 0) & (segment_ids < num_reqs)).unsqueeze(-1)
    safe_ids = segment_ids.to(torch.int64).clamp(min=0, max=num_reqs - 1)
    tok_temps = torch.where(
        valid,
        torch.index_select(temperatures, 0, safe_ids),
        torch.ones(1, 1, dtype=temperatures.dtype, device=temperatures.device),
    )
    tok_top_k = torch.where(
        valid,
        torch.index_select(top_k, 0, safe_ids),
        torch.zeros(1, 1, dtype=top_k.dtype, device=top_k.device),
    )
    tok_top_p = torch.where(
        valid,
        torch.index_select(top_p, 0, safe_ids),
        torch.ones(1, 1, dtype=top_p.dtype, device=top_p.device),
    )
    return tok_temps, tok_top_k, tok_top_p


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _gather_spec_sampling_params_compiled(
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    segment_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _gather_spec_sampling_params_impl(temperatures, top_k, top_p, segment_ids)


def _gather_spec_sampling_params_with_min_p_impl(
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    min_p: torch.Tensor,
    segment_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tok_temps, tok_top_k, tok_top_p = _gather_spec_sampling_params_impl(
        temperatures, top_k, top_p, segment_ids
    )
    num_reqs = temperatures.shape[0]
    valid = ((segment_ids >= 0) & (segment_ids < num_reqs)).unsqueeze(-1)
    safe_ids = segment_ids.to(torch.int64).clamp(min=0, max=num_reqs - 1)
    tok_min_p = torch.where(
        valid,
        torch.index_select(min_p, 0, safe_ids),
        torch.zeros(1, 1, dtype=min_p.dtype, device=min_p.device),
    )
    return tok_temps, tok_top_k, tok_top_p, tok_min_p


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _gather_spec_sampling_params_with_min_p_compiled(
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    min_p: torch.Tensor,
    segment_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _gather_spec_sampling_params_with_min_p_impl(
        temperatures, top_k, top_p, min_p, segment_ids
    )


def gather_spec_sampling_params_with_min_p(
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    min_p: torch.Tensor,
    segment_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch per-draft-token sampling param gather including min_p."""
    fn = (
        _gather_spec_sampling_params_with_min_p_compiled
        if temperatures.device.type == "tpu"
        else _gather_spec_sampling_params_with_min_p_impl
    )
    return fn(temperatures, top_k, top_p, min_p, segment_ids)


def gather_spec_sampling_params(
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    segment_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch per-draft-token sampling param gather (compiled on TPU)."""
    fn = (
        _gather_spec_sampling_params_compiled
        if temperatures.device.type == "tpu"
        else _gather_spec_sampling_params_impl
    )
    return fn(temperatures, top_k, top_p, segment_ids)


class RejectionSampler:
    """Torch-based rejection sampler for speculative decoding on TPU."""

    def __init__(
        self,
        speculative_config: "SpeculativeConfig | None" = None,
        device: torch.device | None = None,
    ):
        self.synthetic_conditional_rates: torch.Tensor | None = None
        if (
            speculative_config is not None
            and speculative_config.rejection_sample_method == "synthetic"
        ):
            rates = speculative_config.synthetic_acceptance_rates
            assert rates is not None
            self.synthetic_conditional_rates = torch.tensor(
                unconditional_to_conditional_rates(rates),
                dtype=torch.float32,
                device=device,
            )
        self.synthetic_mode = self.synthetic_conditional_rates is not None

    @overload
    def __call__(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        return_processed_logits: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def __call__(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        *,
        return_processed_logits: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def __call__(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        return_processed_logits: bool = False,
        min_p: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.forward(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens,
            target_logits=target_logits,
            bonus_token_ids=bonus_token_ids,
            segment_ids=segment_ids,
            group_indices=group_indices,
            max_draft_tokens=max_draft_tokens,
            temperatures=temperatures,
            top_k=top_k,
            top_p=top_p,
            accept_u=accept_u,
            recover_u=recover_u,
            do_sampling=do_sampling,
            topk_candidates=topk_candidates,
            target_argmax=target_argmax,
            apply_topk_topp=apply_topk_topp,
            draft_probs=draft_probs,
            return_processed_logits=return_processed_logits,
            min_p=min_p,
        )

    @overload
    def forward(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        return_processed_logits: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        *,
        return_processed_logits: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        return_processed_logits: bool = False,
        min_p: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Performs rejection sampling for speculative decoding.

        This function is intended to be torch.compiled for efficiency on TPU.

        Args:
          draft_token_ids: The token IDs from the draft model.
          num_draft_tokens: The number of draft tokens per sequence in the batch.
          target_logits: The logits from the target model.
          bonus_token_ids: The bonus token IDs to append if all draft tokens are
            accepted.
          segment_ids: Segment IDs to group tokens by batch item.
          group_indices: Indices within each segment.
          max_draft_tokens: The maximum number of draft tokens.
          temperatures: Per-draft-token temperatures, padded to target_logits.
          top_k: Per-draft-token top-k values, padded to target_logits.
          top_p: Per-draft-token top-p values, padded to target_logits.
          accept_u: Uniform random values for draft accept/reject decisions.
          recover_u: Uniform random values used to sample recovered tokens.
          do_sampling: Whether to use probabilistic rejection sampling. False
            keeps the existing greedy rejection path.
          topk_candidates: Candidate vocab blocks for small top-k; 0 searches
            the full vocab. See `apply_top_k_top_p_candidates`.
          target_argmax: The target's greedy token per row, standing in for
            target_logits on the greedy path (TPU_GREEDY_TOP_TOKENS).
          apply_topk_topp: False skips `apply_top_k_top_p` on the non-greedy
            path. The caller passes False only when no request sets top-k or
            top-p, where the two 32-step bisections over the vocabulary are
            the identity (7.5 ms per 512 rows on Flash). A separate graph.
          draft_probs: float32 distribution each draft token was sampled
            from (probabilistic drafting), shaped like target_logits. None
            treats the draft as one-hot (greedy drafting). Used by the
            non-greedy path; the greedy and synthetic decisions ignore it.
          return_processed_logits: When True, also return the post-temperature
            and post-top-k/top-p float32 target logits (with `-inf` on masked
            entries and unmasked float32 logits on greedy rows) for
            `processed_logprobs` / `processed_logits` modes.

        Returns:
          A tensor of shape [batch_size, max_draft_tokens + 1] containing the
          accepted tokens and bonus tokens, padded with PLACEHOLDER_TOKEN_ID
          (or `(selected_tokens, processed_logits)` when
          `return_processed_logits=True`).
        """
        if do_sampling:
            if target_argmax is not None or target_logits is None:
                raise ValueError(
                    "Non-greedy rejection sampling needs target_logits, not "
                    "target_argmax."
                )
            if (
                temperatures is None
                or top_k is None
                or top_p is None
                or accept_u is None
                or recover_u is None
            ):
                raise ValueError(
                    "Non-greedy rejection sampling requires temperatures, "
                    "top_k, top_p, accept_u, and recover_u."
                )
            # Checked eagerly: a mismatched q otherwise fails inside the
            # compiled graph with an opaque tracing error, or, e.g. [rows, 1],
            # broadcasts in p - q and returns wrong tokens.
            if draft_probs is not None and draft_probs.shape != target_logits.shape:
                raise ValueError(
                    f"draft_probs shape {tuple(draft_probs.shape)} does not "
                    f"match target_logits shape {tuple(target_logits.shape)}."
                )
            if draft_probs is not None and self.synthetic_mode:
                # As upstream, the synthetic schedule decides acceptance; q
                # only shapes the recovery distribution.
                logger.warning_once(
                    "Synthetic rejection sampling ignores draft_probs for the "
                    "accept decision."
                )
            if return_processed_logits:
                return _random_rejection_sample_with_processed_logits(
                    draft_token_ids,
                    target_logits,
                    num_draft_tokens,
                    bonus_token_ids,
                    segment_ids,
                    group_indices,
                    max_draft_tokens,
                    temperatures,
                    top_k,
                    top_p,
                    accept_u,
                    recover_u,
                    self.synthetic_conditional_rates,
                    self.synthetic_mode,
                    topk_candidates,
                    apply_topk_topp,
                    draft_probs,
                    min_p,
                )
            return _random_rejection_sample_with_segment(
                draft_token_ids,
                target_logits,
                num_draft_tokens,
                bonus_token_ids,
                segment_ids,
                group_indices,
                max_draft_tokens,
                temperatures,
                top_k,
                top_p,
                accept_u,
                recover_u,
                self.synthetic_conditional_rates,
                self.synthetic_mode,
                topk_candidates,
                apply_topk_topp,
                draft_probs,
                min_p,
            )
        if draft_probs is not None:
            # As upstream, greedy verification is an argmax match; q plays no
            # part, and computing it for an all-greedy batch is wasted work.
            logger.warning_once(
                "draft_probs passed to the greedy rejection path is ignored."
            )
        if self.synthetic_mode and accept_u is None:
            raise ValueError("Synthetic rejection sampling requires accept_u.")
        if target_argmax is not None:
            if return_processed_logits:
                raise ValueError(
                    "return_processed_logits requires target_logits, not "
                    "target_argmax."
                )
            return _greedy_rejection_sample_from_argmax(
                draft_token_ids,
                target_argmax,
                num_draft_tokens,
                bonus_token_ids,
                segment_ids,
                group_indices,
                max_draft_tokens,
                accept_u,
                self.synthetic_conditional_rates,
                self.synthetic_mode,
            )
        if target_logits is None:
            raise ValueError(
                "Greedy rejection sampling needs target_logits or target_argmax."
            )
        selected = _greedy_rejection_sample_with_segment(
            draft_token_ids,
            target_logits,
            num_draft_tokens,
            bonus_token_ids,
            segment_ids,
            group_indices,
            max_draft_tokens,
            accept_u,
            self.synthetic_conditional_rates,
            self.synthetic_mode,
        )
        if return_processed_logits:
            return selected, target_logits
        return selected


def _get_segment_info(num_draft_tokens: torch.Tensor, total_tokens: int):
    """Helper to create segment IDs and per-segment indices."""
    batch_size = num_draft_tokens.shape[0]
    device = num_draft_tokens.device

    # segment_ids assigns a unique ID to each token.
    # In Torch, we can use repeat_interleave.
    segment_ids = torch.repeat_interleave(
        torch.arange(batch_size, device=device),
        num_draft_tokens,
    )

    # group_indices creates a within-segment index for each token.
    # E.g., [0, 1, 2, 0, 1, 0, 1, 2, 3] for sequences [3, 2, 4].
    # We can use cumsum and subtraction.
    cum_draft_tokens = torch.cumsum(num_draft_tokens, dim=0)
    segment_starts = torch.cat(
        [
            torch.zeros(1, dtype=num_draft_tokens.dtype, device=device),
            cum_draft_tokens[:-1],
        ]
    )
    broadcast_starts = torch.repeat_interleave(segment_starts, num_draft_tokens)
    group_indices = (torch.arange(total_tokens, device=device) - broadcast_starts).to(
        torch.int32
    )
    return segment_ids, group_indices


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _greedy_rejection_sample_with_segment(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
) -> torch.Tensor:
    """Vectorized greedy speculative decoding validation in Torch."""
    return _greedy_rejection_sample(
        draft_token_ids,
        torch.argmax(target_logits, dim=-1).to(torch.int32),
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        synthetic_mode,
    )


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _greedy_rejection_sample_from_argmax(
    draft_token_ids: torch.Tensor,
    target_argmax: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
) -> torch.Tensor:
    """Greedy validation from the target's argmax tokens, without logits."""
    return _greedy_rejection_sample(
        draft_token_ids,
        target_argmax.to(torch.int32),
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        synthetic_mode,
    )


def _greedy_rejection_sample(
    draft_token_ids: torch.Tensor,
    target_logits_argmax: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
) -> torch.Tensor:
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device

    draft_token_ids = draft_token_ids.to(torch.int32)

    # Find the first mismatch index per segment using matrix masking.
    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    # Only declared draft slots may participate in rejection sampling.
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )

    # Large value for positions with no mismatches
    # Create an array where mismatched positions hold their `group_index`
    # and matched positions hold a large value.
    large_value = total_tokens

    if total_tokens > 0:
        if synthetic_mode:
            if accept_u is None or synthetic_conditional_rates is None:
                raise ValueError(
                    "synthetic rejection sampling requires accept_u and "
                    "synthetic_conditional_rates"
                )
            conditional_rates = synthetic_conditional_rates[
                group_indices.to(torch.int64)
            ]
            accepted = (accept_u < conditional_rates) & (draft_token_ids >= 0)
        else:
            # A -1 (grammar-invalidated) draft never equals an argmax token.
            accepted = draft_token_ids == target_logits_argmax
        mismatch_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )

        masked_mismatch_indices = torch.where(
            match_mask,
            mismatch_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_mismatch_idx_per_segment = torch.min(
            masked_mismatch_indices, dim=1
        ).values
    else:
        first_mismatch_idx_per_segment = torch.full(
            (batch_size,), large_value, dtype=torch.int32, device=device
        )

    # Step 3: Broadcast Mismatch Info and Generate Main Token Output
    if total_tokens > 0:
        # Clamp padding segment sentinels for a safe gather.
        safe_segment_ids = segment_ids.clamp(min=0, max=batch_size - 1)
        first_mismatch_idx_broadcast = first_mismatch_idx_per_segment[safe_segment_ids]

        before_mismatch = valid_slot_mask & (
            group_indices < first_mismatch_idx_broadcast
        )
        at_mismatch = valid_slot_mask & (group_indices == first_mismatch_idx_broadcast)
        main_tokens = torch.where(
            before_mismatch,
            draft_token_ids,
            torch.where(
                at_mismatch,
                target_logits_argmax,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    # Step 4: Handle Bonus Tokens
    all_accepted = first_mismatch_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    # Step 5: Arrange into a [batch_size, max_draft_tokens + 1] matrix
    # Route padding positions to an extra sink row for a safe scatter.
    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    # Ensure all indices are uniformly int64 to prevent stablehlo.concatenate
    # type errors
    segment_ids = segment_ids.to(torch.int64)
    group_indices = group_indices.to(torch.int64)
    scatter_segment_ids = torch.where(
        valid_slot_mask,
        segment_ids,
        torch.full_like(segment_ids, batch_size),
    )
    scatter_group_indices = torch.where(
        valid_slot_mask, group_indices, torch.zeros_like(group_indices)
    )

    # Place main tokens at their exact per-request positions
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    # Place bonus tokens immediately after the accepted draft sequence
    # ONLY if all tokens were accepted or there were no draft tokens.
    # If a mismatch occurred at k, the request's selected_tokens[k] already
    # contains target_logits_argmax[k].
    accepted_count = torch.where(
        first_mismatch_idx_per_segment == large_value,
        num_draft_tokens,
        first_mismatch_idx_per_segment,
    ).to(torch.int64)

    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count

    return selected_tokens[:batch_size]


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _random_rejection_sample_with_segment(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    draft_probs: torch.Tensor | None = None,
    min_p: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized non-greedy speculative decoding validation in Torch."""
    selected, _ = _random_rejection_sample_impl(
        draft_token_ids,
        target_logits,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temperatures,
        top_k,
        top_p,
        accept_u,
        recover_u,
        synthetic_conditional_rates,
        synthetic_mode,
        topk_candidates,
        apply_topk_topp,
        draft_probs,
        min_p=min_p,
        return_processed_logits=False,
    )
    return selected


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _random_rejection_sample_with_processed_logits(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    draft_probs: torch.Tensor | None = None,
    min_p: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-greedy rejection sampling returning FP32 processed target logits."""
    selected, processed_logits = _random_rejection_sample_impl(
        draft_token_ids,
        target_logits,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temperatures,
        top_k,
        top_p,
        accept_u,
        recover_u,
        synthetic_conditional_rates,
        synthetic_mode,
        topk_candidates,
        apply_topk_topp,
        draft_probs,
        min_p=min_p,
        return_processed_logits=True,
    )
    assert processed_logits is not None
    return selected, processed_logits


def _random_rejection_sample_impl(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    topk_candidates: int,
    apply_topk_topp: bool,
    draft_probs: torch.Tensor | None,
    *,
    min_p: torch.Tensor | None = None,
    return_processed_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Shared FP32 speculative rejection sampler implementation.

    With `draft_probs` (the distribution q each draft token x was sampled
    from) this is standard speculative sampling: accept iff u < p(x) / q(x),
    recover from the residual max(0, p - q). Without it the draft is treated
    as one-hot at x: accept iff u < p(x), recover from p with x removed.
    Both are exact for the target distribution p.
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    vocab_size = target_logits.shape[-1]

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0
    safe_draft_token_ids = draft_token_ids.clamp(min=0)
    is_greedy = temperatures.squeeze(-1) <= SAMPLING_EPS
    target_logits_argmax = torch.argmax(target_logits, dim=-1).to(torch.int32)

    # Scale in FP32 while leaving greedy rows unscaled; greedy decisions below
    # use the original logits' first argmax, as in the all-greedy path.
    scaled_logits = apply_temperature_fp32(target_logits, temperatures)
    if apply_topk_topp:
        masked_logits = apply_top_k_top_p(
            scaled_logits, top_k, top_p, topk_candidates, min_p=min_p
        )
    else:
        masked_logits = scaled_logits
    target_probs = torch.softmax(masked_logits, dim=-1)
    processed_logits: torch.Tensor | None = None
    if return_processed_logits:
        processed_logits = reconstruct_processed_logits(
            scaled_logits, masked_logits, apply_topk_topp, temperatures
        )

    # Accept test is the Leviathan ratio min(1, p(x) / q(x)).
    # Greedy drafting (draft_probs None) has q one-hot at the drafted token
    # x, so the ratio collapses to p(x). Accept iff u < p(x): torch.rand can
    # return exactly 0.0, and u <= p(x) would then accept a token with
    # p(x) == 0, e.g. one top-k masked out. With draft_probs the same test
    # reads u * q(x) < p(x); q(x) == 0 (a draft q could not have produced)
    # rejects rather than divide by zero, as upstream does.
    target_token_probs = target_probs.gather(
        -1, safe_draft_token_ids.unsqueeze(-1)
    ).squeeze(-1)
    draft_probs_f32 = (
        draft_probs.to(target_probs.dtype) if draft_probs is not None else None
    )
    if draft_probs_f32 is not None:
        draft_token_probs = draft_probs_f32.gather(
            -1, safe_draft_token_ids.unsqueeze(-1)
        ).squeeze(-1)
        random_accept = (draft_token_probs > 0) & (
            accept_u * draft_token_probs < target_token_probs
        )
    else:
        random_accept = accept_u < target_token_probs
    if synthetic_mode:
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        accepted = torch.where(
            is_greedy,
            draft_token_ids == target_logits_argmax,
            random_accept,
        )
    accepted = accepted & valid_draft_token_ids

    # On rejection, resample from the residual max(0, p - q). Placeholder
    # drafts have no q mass to subtract, so their recovery distribution
    # remains the full target distribution.
    if draft_probs_f32 is not None:
        recovered_dist = torch.where(
            valid_draft_token_ids.unsqueeze(-1),
            torch.clamp(target_probs - draft_probs_f32, min=0.0),
            target_probs,
        )
    else:
        # With q a delta at x, subtracting q only touches entry x, so the
        # residual is just p with the drafted token zeroed out. Do not let
        # the safe clamp above accidentally mask vocabulary token 0.
        draft_token_mask = torch.nn.functional.one_hot(
            safe_draft_token_ids, num_classes=vocab_size
        ).to(torch.bool)
        draft_token_mask = draft_token_mask & valid_draft_token_ids.unsqueeze(-1)
        recovered_dist = torch.where(
            draft_token_mask,
            torch.tensor(0.0, dtype=target_probs.dtype, device=device),
            target_probs,
        )
    recover_u = torch.clamp(
        recover_u,
        min=torch.finfo(target_probs.dtype).tiny,
        max=1.0 - torch.finfo(target_probs.dtype).eps,
    )
    exp_noise = -torch.log(recover_u)
    recovered_token_ids = torch.argmax(
        recovered_dist / (exp_noise + torch.finfo(target_probs.dtype).tiny),
        dim=-1,
    ).to(torch.int32)
    # Greedy rows recover the target argmax. Synthetic rejection can also leave
    # a random row with no residual mass: its target is one-hot at the draft,
    # so the draft is that row's unique argmax, which it recovers as well.
    has_recovery_mass = torch.any(recovered_dist > 0, dim=-1)
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
    )

    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    # Only declared draft slots may participate in rejection sampling.
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    large_value = total_tokens

    if total_tokens > 0:
        rejection_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        masked_rejection_indices = torch.where(
            match_mask,
            rejection_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_rejection_idx_per_segment = torch.min(
            masked_rejection_indices, dim=1
        ).values
    else:
        first_rejection_idx_per_segment = torch.full(
            (batch_size,),
            large_value,
            dtype=torch.int32,
            device=device,
        )

    if total_tokens > 0:
        # Clamp padding segment sentinels for a safe gather.
        safe_segment_ids = segment_ids.clamp(min=0, max=batch_size - 1)
        first_rejection_idx_broadcast = first_rejection_idx_per_segment[
            safe_segment_ids
        ]
        before_rejection = valid_slot_mask & (
            group_indices < first_rejection_idx_broadcast
        )
        at_rejection = valid_slot_mask & (
            group_indices == first_rejection_idx_broadcast
        )
        main_tokens = torch.where(
            before_rejection,
            draft_token_ids.to(torch.int32),
            torch.where(
                at_rejection,
                recovered_token_ids,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    all_accepted = first_rejection_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    # Route padding positions to an extra sink row for a safe scatter.
    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    segment_ids = segment_ids.to(torch.int64)
    group_indices = group_indices.to(torch.int64)
    scatter_segment_ids = torch.where(
        valid_slot_mask,
        segment_ids,
        torch.full_like(segment_ids, batch_size),
    )
    scatter_group_indices = torch.where(
        valid_slot_mask, group_indices, torch.zeros_like(group_indices)
    )
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    accepted_count = torch.where(
        all_accepted,
        num_draft_tokens,
        first_rejection_idx_per_segment,
    ).to(torch.int64)

    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count

    return selected_tokens[:batch_size], processed_logits

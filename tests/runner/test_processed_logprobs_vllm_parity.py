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
"""Parity of TPUModelRunner logprobs modes against vLLM's v1 Sampler on CPU."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams, SamplingType
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    RejectionSampler,
    gather_spec_sampling_params,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    MASKED_LOGIT_VALUE,
    SAMPLING_EPS,
    apply_top_k_top_p,
)
from vllm_torchtpu.runner import min_tokens, repetition_penalty, spec_logprobs, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    LogprobsChunk,
    logprobs_lists,
)

VOCAB = 2 * CANDIDATE_BLOCK
PADDED_ROWS = 16
MODES = ("processed_logprobs", "processed_logits")
ALL_MODES = ("raw_logprobs", "raw_logits", "processed_logprobs", "processed_logits")


@pytest.fixture(autouse=True)
def _eager_kernels():
    """Run ``@torch.compile(backend="tpu")`` helpers (including vLLM's) eagerly on CPU."""
    with torch.compiler.set_stance("force_eager"):
        yield


def _requests(params: list[dict], vocab: int) -> SimpleNamespace:
    """Per-row temperature/top_k/top_p as vLLM stores them in InputBatch."""
    sampling_params = [SamplingParams(**p) for p in params]
    greedy = [sp.sampling_type == SamplingType.GREEDY for sp in sampling_params]
    return SimpleNamespace(
        temperature=torch.tensor(
            [0.0 if g else sp.temperature for g, sp in zip(greedy, sampling_params)],
            dtype=torch.float32,
        ),
        top_k=torch.tensor(
            [sp.top_k if 0 < sp.top_k < vocab else vocab for sp in sampling_params],
            dtype=torch.int32,
        ),
        top_p=torch.tensor([sp.top_p for sp in sampling_params], dtype=torch.float32),
        greedy=torch.tensor(greedy),
    )


def _vllm_sampling_metadata(
    reqs: SimpleNamespace,
    vocab: int,
    *,
    max_num_logprobs: int | None = 0,
    no_penalties: bool = True,
    prompt_token_ids: torch.Tensor | None = None,
    repetition_penalties: torch.Tensor | None = None,
    output_token_ids: list[list[int]] | None = None,
    logitsprocs: LogitsProcessors | None = None,
) -> SamplingMetadata:
    n = reqs.temperature.shape[0]
    return SamplingMetadata(
        temperature=reqs.temperature.clone(),
        all_greedy=bool(reqs.greedy.all()),
        all_random=not bool(reqs.greedy.any()),
        top_p=None if bool((reqs.top_p >= 1.0).all()) else reqs.top_p.clone(),
        top_k=None if bool((reqs.top_k >= vocab).all()) else reqs.top_k.clone(),
        generators={},
        max_num_logprobs=max_num_logprobs,
        no_penalties=no_penalties,
        prompt_token_ids=prompt_token_ids,
        frequency_penalties=torch.zeros(n),
        presence_penalties=torch.zeros(n),
        repetition_penalties=(
            torch.ones(n) if repetition_penalties is None else repetition_penalties
        ),
        output_token_ids=(
            [[] for _ in range(n)] if output_token_ids is None else output_token_ids
        ),
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=LogitsProcessors() if logitsprocs is None else logitsprocs,
    )


def _vllm_processed(
    logits: torch.Tensor, reqs: SimpleNamespace, mode: str
) -> torch.Tensor:
    """vLLM's `Sampler.sample` processed logits/logprobs."""
    metadata = _vllm_sampling_metadata(reqs, logits.shape[1])
    _, processed = Sampler(logprobs_mode=mode).sample(logits.clone().float(), metadata)
    assert processed is not None
    return processed.float()


def _tpu_runner(reqs: SimpleNamespace, mode: str, vocab: int) -> SimpleNamespace:
    runner = SimpleNamespace(
        vocab_size=vocab,
        speculative_config=None,
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=reqs.temperature,
            top_k_cpu_tensor=reqs.top_k,
            top_p_cpu_tensor=reqs.top_p,
            no_top_k=bool((reqs.top_k >= vocab).all()),
            no_top_p=bool((reqs.top_p >= 1.0).all()),
        ),
        model_config=SimpleNamespace(logprobs_mode=mode, max_logprobs=4),
    )
    for name in (
        "_apply_temperature",
        "_build_padded_sampling_params",
        "_sampler_applies_topk_topp",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner


def _tpu_sample(
    logits: torch.Tensor,
    reqs: SimpleNamespace,
    mode: str,
    topk_candidates: int = 0,
    seed: int = 0,
    apply_topk_topp: bool | None = None,
):
    """Sampled tokens, processed logits, uniform noise, and gathered logprobs
    of the TPU sampler on a batch padded to PADDED_ROWS."""
    n, vocab = logits.shape
    runner = _tpu_runner(reqs, mode, vocab)
    padded = torch.zeros(PADDED_ROWS, vocab, dtype=logits.dtype)
    padded[:n] = logits
    temperatures, top_k, top_p = runner._build_padded_sampling_params(0, n, padded)
    if apply_topk_topp is None:
        apply_topk_topp = runner._sampler_applies_topk_topp()
    u = torch.rand(
        padded.shape,
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(seed),
    )
    with torch.compiler.set_stance("force_eager"):
        tokens, processed = TPUModelRunner.sample_with_processed_logits(
            runner,
            padded,
            temperatures,
            u,
            top_k,
            top_p,
            topk_candidates=topk_candidates,
            apply_topk_topp=apply_topk_topp,
        )
        gathered = TPUModelRunner.gather_logprobs(runner, processed, tokens)
    return tokens[:n], processed[:n], u[:n], gathered


def _as_mode(processed: torch.Tensor, mode: str) -> torch.Tensor:
    if mode.endswith("_logprobs"):
        return processed.log_softmax(dim=-1, dtype=torch.float32)
    return processed.to(torch.float32)


def _assert_matches_vllm(
    tpu: torch.Tensor,
    vllm: torch.Tensor,
    mode: str,
    logits: torch.Tensor,
    reqs: SimpleNamespace,
) -> None:
    """`tpu` (processed logits) matches vLLM's processed logits/logprobs."""
    temperature = torch.where(reqs.greedy, 1.0, reqs.temperature).unsqueeze(1)
    scaled = logits.float() / temperature
    tpu_masked = torch.isneginf(tpu)
    vllm_masked = torch.isneginf(vllm)
    assert not bool((tpu_masked & ~vllm_masked).any()), "TPU masks a kept entry"
    extra = vllm_masked & ~tpu_masked
    if bool(extra.any()):
        assert bool((reqs.top_p.unsqueeze(1).expand_as(extra)[extra] >= 1.0).all())
        assert torch.equal(tpu[extra], scaled[extra]), "masked to a finite value"
        tpu_probs = tpu.softmax(dim=-1, dtype=torch.float32)
        assert bool((tpu_probs[extra] == 0).all()), "vLLM masks an entry with mass"
    kept = ~vllm_masked
    if mode == "processed_logits":
        torch.testing.assert_close(tpu[kept], vllm[kept], rtol=0, atol=0)
    else:
        torch.testing.assert_close(
            _as_mode(tpu, mode)[kept], vllm[kept], rtol=1e-6, atol=1e-5
        )


def _pick(options: list, generator: torch.Generator):
    idx = int(torch.randint(len(options), (1,), generator=generator))
    return options[idx]


def _random_params(generator: torch.Generator, rows: int, vocab: int) -> list[dict]:
    params: list[dict] = []
    any_random = False
    for _ in range(rows):
        if _pick([True, False, False], generator):
            params.append({"temperature": 0.0})
            continue
        any_random = True
        params.append(
            {
                "temperature": _pick([0.3, 0.7, 1.0, 1.6], generator),
                "top_k": _pick(
                    [-1, 0, 1, 2, 7, 50, vocab - 1, vocab, vocab + 13], generator
                ),
                "top_p": _pick([1.0, 1.0, 0.99, 0.9, 0.6, 0.2], generator),
            }
        )
    if not any_random:
        params[0] = {"temperature": 0.8, "top_k": 5, "top_p": 0.9}
    return params


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", range(40))
def test_mixed_batch_matches_vllm_sampler(seed: int, mode: str) -> None:
    """Random batches of greedy and random rows with mixed settings match vLLM."""
    generator = torch.Generator().manual_seed(seed)
    rows = int(torch.randint(1, 13, (1,), generator=generator))
    logits = 3.0 * torch.randn(rows, VOCAB, generator=generator)
    reqs = _requests(_random_params(generator, rows, VOCAB), VOCAB)

    tokens, processed, u, gathered = _tpu_sample(logits, reqs, mode, seed=seed)

    _assert_matches_vllm(
        processed, _vllm_processed(logits, reqs, mode), mode, logits, reqs
    )
    greedy = reqs.greedy
    assert torch.equal(tokens[greedy], logits[greedy].argmax(-1, keepdim=True))
    assert bool(torch.isfinite(processed.gather(-1, tokens)).all())
    finfo = torch.finfo(u.dtype)
    gumbel = -torch.log(-torch.log(u.clamp(finfo.tiny, 1.0 - finfo.eps)))
    winners = (processed + gumbel).argmax(-1, keepdim=True)
    assert torch.equal(tokens[~greedy], winners[~greedy])
    expected = _as_mode(processed, mode).gather(-1, tokens)
    torch.testing.assert_close(gathered.logprobs[:rows, :1], expected)


@pytest.mark.parametrize("mode", MODES)
def test_greedy_rows_in_mixed_batch_match_vllm(mode: str) -> None:
    """Greedy rows in a mixed batch keep their unscaled, unmasked logits."""
    logits = torch.randn(3, VOCAB, generator=torch.Generator().manual_seed(1))
    reqs = _requests(
        [
            {"temperature": 0.0, "top_k": 3, "top_p": 0.5},
            {"temperature": 0.9, "top_k": 4, "top_p": 0.8},
            {"temperature": 0.0},
        ],
        VOCAB,
    )
    assert reqs.top_k.tolist() == [VOCAB, 4, VOCAB]
    _, processed, _, _ = _tpu_sample(logits, reqs, mode)
    vllm = _vllm_processed(logits, reqs, mode)
    _assert_matches_vllm(processed, vllm, mode, logits, reqs)
    for row in (0, 2):
        torch.testing.assert_close(processed[row], logits[row], rtol=0, atol=0)
        torch.testing.assert_close(
            _as_mode(processed, mode)[row], vllm[row], rtol=1e-6, atol=1e-6
        )


@pytest.mark.parametrize("mode", MODES)
def test_all_greedy_batch_matches_vllm(mode: str) -> None:
    """An all-greedy batch returns the logits unscaled and unmasked via TPU runner."""
    logits = torch.randn(4, VOCAB, generator=torch.Generator().manual_seed(2))
    reqs = _requests([{"temperature": 0.0}] * 4, VOCAB)
    runner = _tpu_runner(reqs, mode, VOCAB)
    runner._greedy_sample = lambda x: torch.argmax(x, dim=-1, keepdim=True)
    _, _, processed = TPUModelRunner._sample_chunk_logits(
        runner,
        logits,
        cur_start_idx=0,
        cur_end_idx=4,
        all_greedy=True,
        grammar_output=None,
        sampling_generator=None,
        need_processed_logits=True,
    )
    assert processed is not None
    _assert_matches_vllm(
        processed, _vllm_processed(logits, reqs, mode), mode, logits, reqs
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("top_k", "expected_kept"),
    [(-1, VOCAB), (0, VOCAB), (VOCAB, VOCAB), (VOCAB + 100, VOCAB), (2, 4)],
)
def test_top_k_edges_and_ties_match_vllm(
    mode: str, top_k: int, expected_kept: int
) -> None:
    """top_k -1 / 0 / >= vocab keeps every token; ties at the k-th logit stay."""
    logits = torch.linspace(-4.0, 0.0, VOCAB).unsqueeze(0).repeat(2, 1)
    logits[:, 7] = 5.0
    logits[:, [11, 40, 99]] = 3.0
    reqs = _requests(
        [{"temperature": 1.0, "top_k": top_k}, {"temperature": 0.0}], VOCAB
    )
    _, processed, _, _ = _tpu_sample(logits, reqs, mode)
    _assert_matches_vllm(
        processed, _vllm_processed(logits, reqs, mode), mode, logits, reqs
    )
    assert int(torch.isfinite(processed[0]).sum()) == expected_kept


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("top_p", [1.0, 0.999, 0.5, 1e-6])
def test_top_p_edges_match_vllm(mode: str, top_p: float) -> None:
    """top_p 1 keeps everything; a tiny top_p keeps only the argmax."""
    logits = torch.randn(2, VOCAB, generator=torch.Generator().manual_seed(3))
    reqs = _requests(
        [{"temperature": 0.7, "top_p": top_p}, {"temperature": 1.2, "top_p": 0.9}],
        VOCAB,
    )
    _, processed, _, _ = _tpu_sample(logits, reqs, mode)
    _assert_matches_vllm(
        processed, _vllm_processed(logits, reqs, mode), mode, logits, reqs
    )
    if top_p == 1e-6:
        assert int(torch.isfinite(processed[0]).sum()) == 1


def test_top_p_one_zero_mass_entries_are_the_only_difference() -> None:
    """Entries 200 nats below the max have float32 probability 0: vLLM's top-p
    op masks them at top_p=1 when another row sets top_p, while TPU skips top-p."""
    logits = torch.zeros(2, VOCAB)
    logits[:, 0] = 200.0
    reqs = _requests(
        [{"temperature": 1.0, "top_p": 1.0}, {"temperature": 1.0, "top_p": 0.5}],
        VOCAB,
    )
    _, processed, _, _ = _tpu_sample(logits, reqs, "processed_logits")
    vllm = _vllm_processed(logits, reqs, "processed_logits")
    assert int(torch.isfinite(vllm[0]).sum()) == 1
    assert int(torch.isfinite(processed[0]).sum()) == VOCAB
    _assert_matches_vllm(processed, vllm, "processed_logits", logits, reqs)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", range(8))
def test_candidate_path_matches_vllm(mode: str, seed: int) -> None:
    """The candidate-block top-k path returns the same processed logits as vLLM."""
    vocab = 8 * CANDIDATE_BLOCK
    generator = torch.Generator().manual_seed(seed)
    rows = 6
    logits = 2.0 * torch.randn(rows, vocab, generator=generator)
    params = [
        {"temperature": t, "top_k": k, "top_p": p}
        for t, k, p in zip(
            [0.5, 1.0, 1.4, 0.8, 1.0, 0.6],
            [1, 2, 2, 1, 2, 2],
            [1.0, 0.9, 0.5, 1.0, 0.99, 0.7],
        )
    ]
    reqs = _requests(params, vocab)
    tokens, processed, _, _ = _tpu_sample(logits, reqs, mode, topk_candidates=4)
    _assert_matches_vllm(
        processed, _vllm_processed(logits, reqs, mode), mode, logits, reqs
    )
    assert bool(torch.isfinite(processed.gather(-1, tokens)).all())


def test_sample_from_logits_draws_the_same_tokens() -> None:
    """`sample_with_processed_logits` and `sample_from_logits` draw identical tokens."""
    generator = torch.Generator().manual_seed(4)
    logits = torch.randn(PADDED_ROWS, VOCAB, generator=generator)
    reqs = _requests(_random_params(generator, PADDED_ROWS, VOCAB), VOCAB)
    tokens, _, _, _ = _tpu_sample(logits, reqs, "processed_logprobs", seed=4)
    runner = _tpu_runner(reqs, "processed_logprobs", VOCAB)
    temperatures, top_k, top_p = runner._build_padded_sampling_params(
        0, PADDED_ROWS, logits
    )
    u = torch.rand(logits.shape, generator=torch.Generator().manual_seed(4))
    with torch.compiler.set_stance("force_eager"):
        plain = TPUModelRunner.sample_from_logits(
            runner,
            logits,
            temperatures,
            u,
            top_k,
            top_p,
            apply_topk_topp=runner._sampler_applies_topk_topp(),
        )
    assert torch.equal(tokens, plain)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("apply_topk_topp", [False, True])
def test_bfloat16_large_offset_t07_no_topk_topp_matches_vllm(
    mode: str, apply_topk_topp: bool
) -> None:
    """Regression test for bfloat16 T=0.7 vocab-wiping and quantization drift
    at large logit offsets (20-35) with top_k=-1, top_p=1.0."""
    gen = torch.Generator().manual_seed(7)
    rows = 8
    logits = (25.0 + 3.0 * torch.randn(rows, VOCAB, generator=gen)).to(torch.bfloat16)
    reqs = _requests([{"temperature": 0.7, "top_k": -1, "top_p": 1.0}] * rows, VOCAB)

    runner = _tpu_runner(reqs, mode, VOCAB)
    assert not runner._sampler_applies_topk_topp()
    padded = torch.zeros(PADDED_ROWS, VOCAB, dtype=torch.bfloat16)
    padded[:rows] = logits
    temps, _, _ = runner._build_padded_sampling_params(0, rows, padded)
    assert temps.dtype == torch.float32
    torch.testing.assert_close(
        temps[:rows], torch.full((rows, 1), 0.7, dtype=torch.float32), rtol=0, atol=0
    )

    tokens, processed, _, gathered = _tpu_sample(
        logits, reqs, mode, seed=7, apply_topk_topp=apply_topk_topp
    )
    assert processed.dtype == torch.float32
    assert bool(torch.isfinite(processed).all())
    assert int(torch.isneginf(processed).sum()) == 0
    assert bool(torch.isfinite(gathered.logprobs[:rows]).all())

    vllm = _vllm_processed(logits, reqs, mode)
    _assert_matches_vllm(processed, vllm, mode, logits, reqs)
    expected_sampled = vllm.gather(-1, tokens)
    torch.testing.assert_close(
        gathered.logprobs[:rows, :1], expected_sampled, rtol=1e-6, atol=1e-5
    )


def _assert_bf16_matches_vllm_allowing_topp_ties(
    tpu: torch.Tensor,
    vllm: torch.Tensor,
    mode: str,
    logits: torch.Tensor,
    reqs: SimpleNamespace,
) -> None:
    """Checks `tpu` (processed logits) against vLLM's `Sampler` for bfloat16
    logits where ties at a `top_p < 1` cutoff are common."""
    temperature = torch.where(reqs.greedy, 1.0, reqs.temperature).unsqueeze(1)
    scaled = logits.float() / temperature
    tpu_kept = ~torch.isneginf(tpu)
    vllm_kept = ~torch.isneginf(vllm)
    assert int((~tpu_kept & vllm_kept).sum()) == 0, "TPU masked a vLLM-kept entry"
    torch.testing.assert_close(tpu[tpu_kept], scaled[tpu_kept], rtol=0, atol=0)
    tpu_mode = _as_mode(tpu, mode)
    rtol = 0.0 if mode == "processed_logits" else 1e-6
    atol = 0.0 if mode == "processed_logits" else 1e-5
    non_tie_rows = 0
    for r in range(tpu.shape[0]):
        extra = tpu_kept[r] & ~vllm_kept[r]
        if bool(extra.any()):
            min_vllm = scaled[r, vllm_kept[r]].min()
            assert bool((scaled[r, extra] == min_vllm).all()), (
                "extra kept token is not a top_p cutoff tie"
            )
            continue
        non_tie_rows += 1
        torch.testing.assert_close(
            tpu_mode[r, vllm_kept[r]], vllm[r, vllm_kept[r]], rtol=rtol, atol=atol
        )
    assert non_tie_rows > 0


@pytest.mark.parametrize("mode", MODES)
def test_bfloat16_large_offset_t07_active_topk_topp_matches_vllm(mode: str) -> None:
    """bfloat16 logits at Qwen3.5 scale (20-35) with T=0.7 and active
    top_k=50, top_p=0.9 (and top_k=50, top_p=1.0): zero -inf on surviving
    tokens and < 1e-5 parity with vLLM's v1 Sampler."""
    gen = torch.Generator().manual_seed(11)
    rows = 8
    logits = (25.0 + 3.0 * torch.randn(rows, VOCAB, generator=gen)).to(torch.bfloat16)

    reqs_k = _requests([{"temperature": 0.7, "top_k": 50, "top_p": 1.0}] * rows, VOCAB)
    tokens_k, processed_k, _, gathered_k = _tpu_sample(logits, reqs_k, mode, seed=11)
    vllm_k = _vllm_processed(logits, reqs_k, mode)
    _assert_matches_vllm(processed_k, vllm_k, mode, logits, reqs_k)
    torch.testing.assert_close(
        gathered_k.logprobs[:rows, :1],
        vllm_k.gather(-1, tokens_k),
        rtol=1e-6,
        atol=1e-5,
    )

    reqs = _requests([{"temperature": 0.7, "top_k": 50, "top_p": 0.9}] * rows, VOCAB)
    runner = _tpu_runner(reqs, mode, VOCAB)
    assert runner._sampler_applies_topk_topp()

    tokens, processed, _, gathered = _tpu_sample(logits, reqs, mode, seed=11)
    assert processed.dtype == torch.float32
    assert bool(torch.isfinite(processed.gather(-1, tokens)).all())
    assert bool(torch.isfinite(gathered.logprobs[:rows, :1]).all())

    vllm = _vllm_processed(logits, reqs, mode)
    _assert_bf16_matches_vllm_allowing_topp_ties(processed, vllm, mode, logits, reqs)
    expected_self = _as_mode(processed, mode).gather(-1, tokens)
    torch.testing.assert_close(
        gathered.logprobs[:rows, :1], expected_self, rtol=1e-6, atol=1e-5
    )


@pytest.mark.parametrize(
    "params",
    [
        {"temperature": 0.7, "top_k": -1, "top_p": 1.0},
        {"temperature": 0.7, "top_k": 50, "top_p": 0.9},
    ],
)
def test_div_vs_rcp_ulp_stress_no_false_neginf(monkeypatch, params: dict) -> None:
    """Simulates TPU XLA rematerialization where `logits / T` vs `logits * rcp(T)`
    differs by 1 ULP across `apply_top_k_top_p`."""
    gen = torch.Generator().manual_seed(19)
    rows = 8
    logits = (25.0 + 3.0 * torch.randn(rows, VOCAB, generator=gen)).to(torch.bfloat16)
    reqs = _requests([params] * rows, VOCAB)
    _, clean_processed, _, _ = _tpu_sample(
        logits, reqs, "processed_logprobs", seed=19, apply_topk_topp=True
    )
    clean_kept = ~torch.isneginf(clean_processed)
    clean_logprobs = _as_mode(clean_processed, "processed_logprobs")

    def ulp_drifted_top_k_top_p(scaled, top_k, top_p, topk_candidates=0):
        masked = apply_top_k_top_p(scaled, top_k, top_p, topk_candidates)
        kept = masked > MASKED_LOGIT_VALUE
        drifted = torch.nextafter(masked, torch.full_like(masked, float("inf")))
        return torch.where(kept, drifted, masked)

    monkeypatch.setattr(tpu_runner, "apply_top_k_top_p", ulp_drifted_top_k_top_p)
    tokens, processed, _, gathered = _tpu_sample(
        logits, reqs, "processed_logprobs", seed=19, apply_topk_topp=True
    )
    assert torch.equal(~torch.isneginf(processed), clean_kept)
    assert int(torch.isneginf(processed[clean_kept]).sum()) == 0
    assert bool(torch.isfinite(processed.gather(-1, tokens)).all())
    assert bool(torch.isfinite(gathered.logprobs[:rows, :1]).all())
    torch.testing.assert_close(
        _as_mode(processed, "processed_logprobs")[clean_kept],
        clean_logprobs[clean_kept],
        rtol=1e-5,
        atol=1e-5,
    )

    if params["top_k"] == -1 and params["top_p"] == 1.0:
        ref_vllm = _vllm_processed(logits, reqs, "processed_logprobs")

        def _must_not_call(*_args, **_kwargs):
            raise AssertionError("apply_top_k_top_p called on no-op fast path")

        monkeypatch.setattr(tpu_runner, "apply_top_k_top_p", _must_not_call)
        tokens_fast, processed_fast, _, gathered_fast = _tpu_sample(
            logits, reqs, "processed_logprobs", seed=19
        )
        assert bool(torch.isfinite(processed_fast).all())
        assert bool(torch.isfinite(gathered_fast.logprobs[:rows]).all())
        _assert_matches_vllm(
            processed_fast, ref_vllm, "processed_logprobs", logits, reqs
        )
        assert torch.equal(tokens_fast, tokens)


@pytest.mark.parametrize("seed", range(8))
def test_bfloat16_mixed_batch_sampling_and_logprobs_parity(seed: int) -> None:
    """bfloat16 Qwen-scale mixed batches keep 100% sampling parity with
    `sample_from_logits` and finite processed_logprobs matching vLLM."""
    gen = torch.Generator().manual_seed(100 + seed)
    rows = 8
    logits = (25.0 + 3.0 * torch.randn(rows, VOCAB, generator=gen)).to(torch.bfloat16)
    reqs = _requests(
        [
            {"temperature": 0.0},
            {"temperature": 0.7, "top_k": -1, "top_p": 1.0},
            {"temperature": 0.7, "top_k": 50, "top_p": 0.9},
            {"temperature": 1.0, "top_k": -1, "top_p": 1.0},
            {"temperature": 0.7, "top_k": 20, "top_p": 1.0},
            {"temperature": 0.7, "top_k": -1, "top_p": 0.95},
            {"temperature": 0.0},
            {"temperature": 0.5, "top_k": 50, "top_p": 0.9},
        ],
        VOCAB,
    )
    tokens, processed, _, gathered = _tpu_sample(
        logits, reqs, "processed_logprobs", seed=seed
    )
    runner = _tpu_runner(reqs, "processed_logprobs", VOCAB)
    padded = torch.zeros(PADDED_ROWS, VOCAB, dtype=torch.bfloat16)
    padded[:rows] = logits
    temperatures, top_k, top_p = runner._build_padded_sampling_params(0, rows, padded)
    u = torch.rand(
        padded.shape,
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(seed),
    )
    with torch.compiler.set_stance("force_eager"):
        plain = TPUModelRunner.sample_from_logits(
            runner,
            padded,
            temperatures,
            u,
            top_k,
            top_p,
            apply_topk_topp=runner._sampler_applies_topk_topp(),
        )
    assert torch.equal(tokens, plain[:rows])
    assert bool(torch.isfinite(processed.gather(-1, tokens)).all())
    assert bool(torch.isfinite(gathered.logprobs[:rows, :1]).all())
    vllm = _vllm_processed(logits, reqs, "processed_logprobs")
    for row in (0, 1, 3, 6):
        assert int(torch.isneginf(processed[row]).sum()) == 0
        torch.testing.assert_close(
            _as_mode(processed[row], "processed_logprobs"),
            vllm[row],
            rtol=1e-6,
            atol=1e-5,
        )


def _plain_chunk_runner(
    reqs: SimpleNamespace,
    mode: str,
    vocab: int,
    *,
    stop_token: int,
    rep_penalty: float,
    blocked_token: int,
) -> tuple[SimpleNamespace, min_tokens.MinTokensState]:
    runner = _tpu_runner(reqs, mode, vocab)
    runner._stage_timing = MagicMock()
    runner._greedy_sample = lambda x: torch.argmax(x, dim=-1, keepdim=True)
    runner._sampler_topk_candidates = lambda *_a: 0
    runner.structured_decoding_manager = SimpleNamespace(
        mask_logits=lambda x, *_a: x.clone().index_fill_(
            1, torch.tensor([blocked_token]), float("-inf")
        )
    )
    min_tracker = min_tokens.MinTokensTracker()
    min_tracker.add("r0", SamplingParams(min_tokens=4, stop_token_ids=[stop_token]))
    min_state = min_tracker.batch_state({"r0": 0}, lambda _rid: 0)
    rep_tracker = repetition_penalty.RepetitionPenaltyTracker(
        vocab, PADDED_ROWS, async_scheduling=False, speculative_decoding=False
    )
    runner._repetition_penalty = rep_tracker
    runner.requests = {"r0": SimpleNamespace(prompt_token_ids=[5], output_token_ids=[])}
    runner.input_batch.req_ids = ["r0"]
    runner.input_batch.req_id_to_index = {"r0": 0}
    runner.input_batch.req_output_token_ids = [[]]
    runner.input_batch.repetition_penalties_reqs = (
        {"r0"} if rep_penalty != 1.0 else set()
    )
    runner.input_batch.repetition_penalties_cpu = np.array(
        [rep_penalty], dtype=np.float32
    )
    for name in (
        "_mask_min_tokens",
        "_sample_chunk_logits",
        "_sample_plain_chunk",
        "sample_from_logits",
        "sample_with_processed_logits",
        "gather_logprobs",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    runner.sample_from_logits_func = runner.sample_from_logits
    return runner, min_state


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("all_greedy", [True, False], ids=["greedy", "random"])
def test_four_modes_plain_chunk_with_grammar_min_tokens_and_rep_pen_match_vllm(
    monkeypatch, mode: str, all_greedy: bool
) -> None:
    """All 4 logprobs_mode values across greedy and random (T=0.7, top_k=4)
    with grammar, min_tokens, and repetition_penalty match vLLM's Sampler."""
    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)
    monkeypatch.setattr(
        "vllm.v1.sample.ops.penalties.is_pin_memory_available",
        lambda: False,
        raising=False,
    )
    vocab = 32
    raw = torch.linspace(-2.0, 4.0, vocab, dtype=torch.float32).unsqueeze(0)
    # 31 is grammar-blocked, 30 is stop (below min_tokens), 5 is penalized.
    raw[0, 31], raw[0, 30], raw[0, 5], raw[0, 12] = 12.0, 10.0, 8.0, 6.0
    params = (
        [{"temperature": 0.0}]
        if all_greedy
        else [{"temperature": 0.7, "top_k": 4, "top_p": 1.0}]
    )
    reqs = _requests(params, vocab)
    runner, min_state = _plain_chunk_runner(
        reqs, mode, vocab, stop_token=30, rep_penalty=2.0, blocked_token=31
    )
    padded = torch.zeros(8, vocab, dtype=torch.float32)
    padded[0] = raw[0]
    rep_active = runner._repetition_penalty.begin_step(runner.input_batch)

    with torch.compiler.set_stance("force_eager"):
        selected, lp_logits = runner._sample_plain_chunk(
            padded,
            cur_start_idx=0,
            cur_end_idx=1,
            top_tokens=False,
            all_greedy=all_greedy,
            sampling_generator=torch.Generator().manual_seed(0),
            grammar_output=object(),
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            is_spec_step=False,
            min_toks=min_state,
            rep_pen=rep_active,
            need_processed_logits=mode in MODES,
        )
        tpu_lp = runner.gather_logprobs(lp_logits[:1], selected[:1])

    # Post-grammar logits fed to vLLM's Sampler (grammar runs before Sampler in vLLM).
    post_grammar = raw.clone()
    post_grammar[0, 31] = float("-inf")

    class _MinTokensProc:
        def apply(self, x: torch.Tensor) -> torch.Tensor:
            x[:, 30] = float("-inf")
            return x

    procs = LogitsProcessors()
    procs.non_argmax_invariant.append(_MinTokensProc())
    vllm_meta = _vllm_sampling_metadata(
        reqs,
        vocab,
        max_num_logprobs=4,
        no_penalties=False,
        prompt_token_ids=torch.tensor([[5]], dtype=torch.int64),
        repetition_penalties=torch.tensor([2.0]),
        logitsprocs=procs,
    )
    vllm_out = Sampler(logprobs_mode=mode).forward(post_grammar.clone(), vllm_meta)
    assert vllm_out.logprobs_tensors is not None

    # Compare top-4 logprobs/indices and sampled token score against vLLM.
    torch.testing.assert_close(
        tpu_lp.logprobs[0, 1:],
        vllm_out.logprobs_tensors.logprobs[0, 1:],
        rtol=1e-6,
        atol=1e-5,
    )
    assert torch.equal(
        tpu_lp.logprob_token_ids[0, 1:],
        vllm_out.logprobs_tensors.logprob_token_ids[0, 1:],
    )
    tok = int(selected[0, 0].item())
    assert tok not in (30, 31)
    vllm_full_meta = _vllm_sampling_metadata(
        reqs,
        vocab,
        max_num_logprobs=-1,
        no_penalties=False,
        prompt_token_ids=torch.tensor([[5]], dtype=torch.int64),
        repetition_penalties=torch.tensor([2.0]),
        logitsprocs=procs,
    )
    vllm_full = Sampler(logprobs_mode=mode).forward(
        post_grammar.clone(), vllm_full_meta
    )
    assert vllm_full.logprobs_tensors is not None
    torch.testing.assert_close(
        tpu_lp.logprobs[0, 0],
        vllm_full.logprobs_tensors.logprobs[0, tok],
        rtol=1e-6,
        atol=1e-5,
    )


def test_raw_logprobs_keeps_logits_dtype_temperature_staging() -> None:
    """Default raw_logprobs keeps BF16 temperature staging so default path is unchanged."""
    logits = torch.zeros(PADDED_ROWS, VOCAB, dtype=torch.bfloat16)
    reqs = _requests([{"temperature": 0.7}] * 4, VOCAB)
    raw_runner = _tpu_runner(reqs, "raw_logprobs", VOCAB)
    raw_temps, _, _ = raw_runner._build_padded_sampling_params(0, 4, logits)
    assert raw_temps.dtype == torch.bfloat16
    proc_runner = _tpu_runner(reqs, "processed_logprobs", VOCAB)
    proc_temps, _, _ = proc_runner._build_padded_sampling_params(0, 4, logits)
    assert proc_temps.dtype == torch.float32


def _build_spec_verify_metadata(
    draft_lengths: list[int],
    draft_tokens: list[int],
    padded_num_reqs: int,
    padded_num_tokens: int,
) -> SimpleNamespace:
    """Build SpecDecodeMetadata matching SpeculativeDecodingManager padding."""
    dl = np.asarray(draft_lengths, dtype=np.int32)
    num_sampled = dl + 1
    cu_sampled = np.cumsum(num_sampled)
    bonus_idx = cu_sampled - 1
    target_idx = (
        np.repeat(cu_sampled - num_sampled, dl)
        + np.concatenate([np.arange(n, dtype=np.int32) for n in dl])
        if dl.any()
        else np.array([], dtype=np.int32)
    )
    seg = np.repeat(np.arange(len(dl), dtype=np.int64), dl)
    grp = (
        np.concatenate([np.arange(n, dtype=np.int32) for n in dl])
        if dl.any()
        else np.array([], dtype=np.int32)
    )

    p_bonus = np.zeros(padded_num_reqs, dtype=np.int32)
    p_bonus[: len(bonus_idx)] = bonus_idx
    p_dl = np.zeros(padded_num_reqs, dtype=np.int32)
    p_dl[: len(dl)] = dl
    p_draft = np.zeros(padded_num_tokens, dtype=np.int32)
    p_draft[: len(draft_tokens)] = draft_tokens
    p_target = np.zeros(padded_num_tokens, dtype=np.int32)
    p_target[: len(target_idx)] = target_idx
    p_seg = np.full(padded_num_tokens, len(dl), dtype=np.int64)
    p_seg[: len(seg)] = seg
    p_grp = np.zeros(padded_num_tokens, dtype=np.int32)
    p_grp[: len(grp)] = grp

    return SimpleNamespace(
        draft_token_ids=torch.from_numpy(p_draft),
        draft_lengths=torch.from_numpy(p_dl),
        draft_lengths_cpu=dl,
        target_logits_indices=torch.from_numpy(p_target),
        bonus_logits_indices=torch.from_numpy(p_bonus),
        final_logits_indices=torch.arange(padded_num_tokens, dtype=torch.int32),
        segment_ids=torch.from_numpy(p_seg),
        group_indices=torch.from_numpy(p_grp),
    )


def _spec_verify_runner(
    reqs: SimpleNamespace,
    mode: str,
    vocab: int,
    max_draft_tokens: int,
    *,
    max_logprobs: int = 4,
    stop_token: int | None = None,
    blocked_token: int | None = None,
    structured: bool = False,
) -> tuple[SimpleNamespace, dict]:
    """Minimal runner capable of exercising `_sample_spec_verify_chunk`."""
    runner = _tpu_runner(reqs, mode, vocab)
    runner.device = torch.device("cpu")
    runner.model_config.max_logprobs = max_logprobs
    runner.speculative_config = SimpleNamespace(
        method="ngram",
        num_speculative_tokens=max_draft_tokens,
        rejection_sample_method="standard",
        synthetic_acceptance_rates=None,
    )
    runner.rejection_sampler = RejectionSampler(
        runner.speculative_config, torch.device("cpu")
    )
    runner._topk_candidate_blocks = lambda: 0
    runner._greedy_sample = lambda x: torch.argmax(x, dim=-1, keepdim=True)
    runner._stage_timing = MagicMock()
    runner.sample_from_logits_func = TPUModelRunner.sample_from_logits.__get__(runner)

    def _mask_spec_logits(
        target_logits,
        bonus_logits,
        _grammar_output,
        _sched_spec,
        _draft_lens_cpu,
        _start,
        _end,
    ):
        if blocked_token is not None:
            if target_logits is not None:
                target_logits = target_logits.clone()
                target_logits[:, blocked_token] = float("-inf")
            if bonus_logits is not None:
                bonus_logits = bonus_logits.clone()
                bonus_logits[:, blocked_token] = float("-inf")
        return target_logits, bonus_logits

    def _mask_invalid_drafts(draft_token_ids, *_args, **_kwargs):
        if blocked_token is None:
            return draft_token_ids
        return torch.where(
            draft_token_ids == blocked_token,
            torch.full_like(draft_token_ids, INVALID_TOKEN_ID),
            draft_token_ids,
        )

    runner.structured_decoding_manager = SimpleNamespace(
        mask_spec_logits=_mask_spec_logits,
        mask_invalid_draft_tokens=_mask_invalid_drafts,
    )
    for name in (
        "_sampling_temp_dtype",
        "_sampler_topk_candidates",
        "_sample_chunk_logits",
        "_sample_plain_chunk",
        "_sample_spec_verify_chunk",
        "_mask_min_tokens",
        "sample_with_processed_logits",
        "spec_bonus_and_target_logits",
        "spec_gather_bonus_and_target_logits",
        "spec_logprob_row_tokens",
        "gather_logprobs",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))

    min_state = (
        {0: (max_draft_tokens + 2, 0, (stop_token,), structured)}
        if stop_token is not None
        else {}
    )
    return runner, min_state


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize(
    "preset",
    [
        "mixed_temp_topkp",
        "all_greedy_min_tokens",
        "all_greedy_grammar_min_tokens",
        "non_greedy_grammar_min_tokens_proc",
        "full_bucket_no_oob",
    ],
)
def test_spec_verify_chunk_logprobs_match_vllm(mode: str, preset: str) -> None:
    """Spec-verify logprobs match vLLM Sampler across modes, masks, and full buckets."""
    vocab = 32
    max_k = 3
    gen = torch.Generator().manual_seed(17)
    stop_token = None
    blocked_token = None
    proc_boost_token = None
    grammar_output = None

    if preset == "mixed_temp_topkp":
        params = [
            {"temperature": 0.7},
            {"temperature": 0.6, "top_k": 5},
            {"temperature": 0.8, "top_p": 0.85},
            {"temperature": 0.0},
        ]
        draft_lengths = [3, 2, 1, 0]
        padded_reqs, padded_tokens = 8, 16
    elif preset == "all_greedy_min_tokens":
        params = [{"temperature": 0.0}, {"temperature": 0.0}]
        draft_lengths = [2, 1]
        padded_reqs, padded_tokens = 4, 8
        stop_token = 30
    elif preset == "all_greedy_grammar_min_tokens":
        params = [{"temperature": 0.0}, {"temperature": 0.0}]
        draft_lengths = [2, 1]
        padded_reqs, padded_tokens = 4, 8
        stop_token = 30
        blocked_token = 31
        grammar_output = object()
    elif preset == "non_greedy_grammar_min_tokens_proc":
        params = [{"temperature": 0.7, "top_k": 6}, {"temperature": 0.6}]
        draft_lengths = [2, 1]
        padded_reqs, padded_tokens = 4, 8
        stop_token = 30
        blocked_token = 31
        proc_boost_token = 12
        grammar_output = object()
    else:
        # Socrates Q3 regression: num_reqs == padded_num_reqs == 8, so padded
        # segment_ids hold sentinel 8 == params.temperatures.shape[0].
        params = [
            {"temperature": 0.7, "top_k": 6} if i % 2 == 0 else {"temperature": 0.6}
            for i in range(8)
        ]
        draft_lengths = [3, 2, 3, 1, 2, 0, 3, 2]
        padded_reqs, padded_tokens = 8, 32

    total_verify_rows = sum(d + 1 for d in draft_lengths)
    raw_logits = torch.randn(total_verify_rows, vocab, generator=gen, dtype=torch.float32)
    if blocked_token is not None:
        raw_logits[:, blocked_token] = 12.0
    if stop_token is not None:
        raw_logits[:, stop_token] = 10.0

    # Pick realistic drafts (some matching argmax so both accept & recover occur).
    draft_tokens: list[int] = []
    cursor = 0
    for r, dl in enumerate(draft_lengths):
        for g in range(dl):
            row = raw_logits[cursor + g]
            tok = int(torch.argmax(row).item()) if g % 2 == 0 else (g + r + 3) % 20
            draft_tokens.append(tok)
        cursor += dl + 1

    reqs = _requests(params, vocab)
    runner, min_state = _spec_verify_runner(
        reqs,
        mode,
        vocab,
        max_k,
        max_logprobs=4,
        stop_token=stop_token,
        blocked_token=blocked_token,
        structured=grammar_output is not None,
    )
    md = _build_spec_verify_metadata(
        draft_lengths, draft_tokens, padded_reqs, padded_tokens
    )
    padded_logits = torch.zeros(padded_tokens, vocab, dtype=torch.float32)
    padded_logits[:total_verify_rows] = raw_logits

    class _BoostProc:
        def prepare_logits(
            self, target_l, bonus_l, draft_ids, _seg, _grp, _max_k
        ):
            target_l = target_l.clone()
            bonus_l = bonus_l.clone()
            target_l[:, proc_boost_token] += 1.5
            bonus_l[:, proc_boost_token] += 1.5
            return target_l, bonus_l, draft_ids

        def finish(self, _next_tokens):
            pass

    processors = (_BoostProc(),) if proc_boost_token is not None else ()
    need_processed = mode in MODES
    lp_out: list[spec_logprobs.SpecVerifyLogprobs] = []

    with torch.compiler.set_stance("force_eager"):
        next_tokens = runner._sample_spec_verify_chunk(
            padded_logits,
            md,
            grammar_output,
            SimpleNamespace(scheduled_spec_decode_tokens={}),
            0,
            len(params),
            bool(reqs.greedy.all()),
            torch.Generator().manual_seed(23),
            False,
            min_state,
            processors,
            processed_out=lp_out if need_processed else None,
        )
        if need_processed:
            lp_tensors = spec_logprobs.gather_spec_processed_logprobs(
                runner.gather_logprobs,
                runner.spec_logprob_row_tokens,
                next_tokens,
                md,
                lp_out[0],
            )
        else:
            row_tokens = runner.spec_logprob_row_tokens(
                next_tokens,
                md.bonus_logits_indices,
                md.draft_lengths,
                md.final_logits_indices,
            )
            lp_tensors = runner.gather_logprobs(padded_logits, row_tokens)

    emitted_per_req = [
        [int(t) for t in next_tokens[r].tolist() if t != INVALID_TOKEN_ID]
        for r in range(len(params))
    ]
    gen_lens = [len(toks) for toks in emitted_per_req]
    row_starts = np.concatenate(([0], np.cumsum(md.draft_lengths_cpu + 1)[:-1]))
    collected = logprobs_lists([LogprobsChunk(lp_tensors, row_starts)], gen_lens)

    # Compare every emitted token across every request against vLLM Sampler.
    row_offset = 0
    for r, (param, dl, emitted) in enumerate(zip(params, draft_lengths, emitted_per_req)):
        req_lp = collected.slice_request(r, len(emitted))
        single_req = _requests([param], vocab)
        for slot_idx, tok in enumerate(emitted):
            row_logits = raw_logits[row_offset + slot_idx : row_offset + slot_idx + 1].clone()
            if need_processed:
                if blocked_token is not None:
                    row_logits[:, blocked_token] = float("-inf")
                if stop_token is not None and r == 0:
                    row_logits[:, stop_token] = float("-inf")
                if proc_boost_token is not None:
                    row_logits[:, proc_boost_token] += 1.5
            vllm_meta = _vllm_sampling_metadata(single_req, vocab, max_num_logprobs=4)
            vllm_out = Sampler(logprobs_mode=mode).forward(row_logits.clone(), vllm_meta)
            assert vllm_out.logprobs_tensors is not None
            vllm_full_meta = _vllm_sampling_metadata(
                single_req, vocab, max_num_logprobs=-1
            )
            vllm_full = Sampler(logprobs_mode=mode).forward(
                row_logits.clone(), vllm_full_meta
            )
            assert vllm_full.logprobs_tensors is not None

            assert int(req_lp.logprob_token_ids[slot_idx, 0]) == tok
            torch.testing.assert_close(
                torch.tensor(req_lp.logprobs[slot_idx, 0], dtype=torch.float32),
                vllm_full.logprobs_tensors.logprobs[0, tok],
                rtol=1e-6,
                atol=1e-5,
            )
            torch.testing.assert_close(
                torch.tensor(req_lp.logprobs[slot_idx, 1:], dtype=torch.float32),
                vllm_out.logprobs_tensors.logprobs[0, 1:],
                rtol=1e-6,
                atol=1e-5,
            )
            if not torch.isinf(vllm_out.logprobs_tensors.logprobs[0, 1:]).any():
                assert (
                    req_lp.logprob_token_ids[slot_idx, 1:].tolist()
                    == vllm_out.logprobs_tensors.logprob_token_ids[0, 1:].tolist()
                )
        row_offset += dl + 1


def test_spec_step_plain_chunk_uses_processed_logprobs() -> None:
    """Draft-less chunk in a spec step passes need_processed_logits."""
    vocab = 32
    raw = torch.linspace(-1.0, 4.0, vocab, dtype=torch.float32).unsqueeze(0)
    reqs = _requests([{"temperature": 0.6, "top_k": 4}], vocab)
    runner, _ = _spec_verify_runner(reqs, "processed_logprobs", vocab, max_draft_tokens=2)
    runner._repetition_penalty = SimpleNamespace(begin_step=lambda _b: False)
    padded = torch.zeros(4, vocab, dtype=torch.float32)
    padded[0] = raw[0]

    with torch.compiler.set_stance("force_eager"):
        selected, lp_logits = runner._sample_plain_chunk(
            padded,
            cur_start_idx=0,
            cur_end_idx=1,
            top_tokens=False,
            all_greedy=False,
            sampling_generator=torch.Generator().manual_seed(0),
            grammar_output=None,
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            is_spec_step=True,
            min_toks={},
            rep_pen=False,
            need_processed_logits=True,
        )
        tpu_lp = runner.gather_logprobs(lp_logits[:1], selected[:1])

    vllm_meta = _vllm_sampling_metadata(reqs, vocab, max_num_logprobs=4)
    vllm_out = Sampler(logprobs_mode="processed_logprobs").forward(raw.clone(), vllm_meta)
    assert vllm_out.logprobs_tensors is not None
    torch.testing.assert_close(
        tpu_lp.logprobs[0, 1:], vllm_out.logprobs_tensors.logprobs[0, 1:], rtol=1e-6, atol=1e-5
    )
    assert torch.isinf(lp_logits[0]).sum().item() == vocab - 4


def test_spec_merge_pad0_never_clobbers_row0() -> None:
    """Padded target/bonus rows carrying index 0 route to the sink, not row 0."""
    from vllm.v1.outputs import LogprobsTensors

    num_tokens, num_reqs, width = 8, 4, 3
    target_lp = LogprobsTensors(
        logprob_token_ids=torch.full((num_tokens, width), 999, dtype=torch.int32),
        logprobs=torch.full((num_tokens, width), -99.0, dtype=torch.float32),
        selected_token_ranks=torch.full((num_tokens,), 99, dtype=torch.int32),
    )
    target_lp.logprob_token_ids[0] = torch.tensor([11, 12, 13], dtype=torch.int32)
    target_lp.logprobs[0] = torch.tensor([-0.1, -0.2, -0.3], dtype=torch.float32)
    target_lp.selected_token_ranks[0] = 1
    target_lp.logprob_token_ids[1] = torch.tensor([21, 22, 23], dtype=torch.int32)
    target_lp.logprobs[1] = torch.tensor([-0.4, -0.5, -0.6], dtype=torch.float32)
    target_lp.selected_token_ranks[1] = 2

    bonus_lp = LogprobsTensors(
        logprob_token_ids=torch.full((num_reqs, width), 777, dtype=torch.int32),
        logprobs=torch.full((num_reqs, width), -77.0, dtype=torch.float32),
        selected_token_ranks=torch.full((num_reqs,), 77, dtype=torch.int32),
    )
    bonus_lp.logprob_token_ids[0] = torch.tensor([31, 32, 33], dtype=torch.int32)
    bonus_lp.logprobs[0] = torch.tensor([-0.7, -0.8, -0.9], dtype=torch.float32)
    bonus_lp.selected_token_ranks[0] = 3

    # 1 real request with 2 drafts -> rows 0, 1 (target), row 2 (bonus);
    # padded target rows [2..7] and padded bonus rows [1..3] all carry index 0.
    md = _build_spec_verify_metadata([2], [11, 21], num_reqs, num_tokens)
    merged = spec_logprobs.merge_spec_logprobs(
        target_lp,
        bonus_lp,
        md.target_logits_indices,
        md.bonus_logits_indices,
        md.segment_ids,
        md.group_indices,
        md.draft_lengths,
    )
    assert merged.logprob_token_ids[0].tolist() == [11, 12, 13]
    assert merged.logprob_token_ids[1].tolist() == [21, 22, 23]
    assert merged.logprob_token_ids[2].tolist() == [31, 32, 33]
    assert merged.selected_token_ranks[:3].tolist() == [1, 2, 3]


def test_rejection_sampler_bf16_draft_probs_and_eps_greedy_guard() -> None:
    """BF16 draft_probs upcasts to FP32 and T<=SAMPLING_EPS keeps unmasked FP32 logits."""
    sampler = RejectionSampler()
    vocab = 32
    gen = torch.Generator().manual_seed(0)
    logits_bf16 = (25.0 + 3.0 * torch.randn(2, vocab, generator=gen)).to(torch.bfloat16)
    draft_probs_bf16 = torch.softmax(
        torch.randn(2, vocab, generator=gen), dim=-1
    ).to(torch.bfloat16)
    temps = torch.tensor([[SAMPLING_EPS * 0.5], [0.7]], dtype=torch.float32)
    top_k = torch.tensor([[4], [4]], dtype=torch.int32)
    top_p = torch.tensor([[0.5], [1.0]], dtype=torch.float32)

    with torch.compiler.set_stance("force_eager"):
        tokens, proc = sampler(
            draft_token_ids=torch.tensor([0, 1], dtype=torch.int32),
            num_draft_tokens=torch.tensor([1, 1], dtype=torch.int32),
            target_logits=logits_bf16,
            bonus_token_ids=torch.tensor([2, 3], dtype=torch.int32),
            segment_ids=torch.tensor([0, 1], dtype=torch.int64),
            group_indices=torch.tensor([0, 0], dtype=torch.int32),
            max_draft_tokens=1,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            accept_u=torch.tensor([0.5, 0.5], dtype=torch.float32),
            recover_u=torch.full((2, vocab), 0.5, dtype=torch.float32),
            do_sampling=True,
            draft_probs=draft_probs_bf16,
            return_processed_logits=True,
        )
    assert tokens.shape == (2, 2)
    assert proc.dtype == torch.float32
    # Row 0 (T <= SAMPLING_EPS) must stay unmasked FP32 despite top_k=4, top_p=0.5.
    torch.testing.assert_close(proc[0], logits_bf16[0].float(), rtol=0.0, atol=0.0)
    # Row 1 (T = 0.7, top_k = 4) must scale in exact FP32 and mask vocab - 4 entries.
    assert torch.isinf(proc[1]).sum().item() == vocab - 4
    finite = torch.isfinite(proc[1])
    torch.testing.assert_close(
        proc[1][finite], logits_bf16[1].float()[finite] / 0.7, rtol=1e-6, atol=1e-5
    )


def test_precompile_warms_fp32_temps_and_ngram_spec_logprobs(monkeypatch) -> None:
    """Precompile aligns temperature dtype, trims duplicate graphs per logprobs_mode, and covers ngram."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda _x: None)
    seen_sample_calls: list[tuple[torch.dtype, bool]] = []
    seen_gather_dtypes: list[tuple[int, torch.dtype]] = []
    seen_rej_calls: list[tuple[torch.dtype, bool]] = []

    for mode, expected_dtype in (
        ("raw_logprobs", torch.bfloat16),
        ("raw_logits", torch.bfloat16),
        ("processed_logprobs", torch.float32),
        ("processed_logits", torch.float32),
    ):
        is_processed = mode in ("processed_logprobs", "processed_logits")
        seen_sample_calls.clear()
        seen_gather_dtypes.clear()
        seen_rej_calls.clear()

        class _RecSampler:
            synthetic_mode = False

            def __call__(self, **kwargs):
                if kwargs.get("do_sampling"):
                    seen_rej_calls.append(
                        (
                            kwargs["temperatures"].dtype,
                            bool(kwargs.get("return_processed_logits", False)),
                        )
                    )
                return kwargs["draft_token_ids"]

        runner = SimpleNamespace(
            _is_async_drafter=False,
            speculative_config=SimpleNamespace(
                method="ngram", num_speculative_tokens=2
            ),
            model_config=SimpleNamespace(logprobs_mode=mode, max_logprobs=4),
            rejection_sampler=_RecSampler(),
            num_tokens_paddings=[8],
            num_reqs_paddings=[2],
            max_num_reqs=2,
            vocab_size=16,
            _hidden_states_dtype=torch.bfloat16,
            device=torch.device("cpu"),
            _greedy_head_owner=None,
            _topk_candidate_blocks=lambda: 0,
            _precompile_timed=lambda _name: patch.dict("os.environ", {}),
            _dummy_logits=lambda n: torch.zeros(n, 16, dtype=torch.bfloat16),
            spec_bonus_and_target_logits=lambda x, b, _t: (b, x),
            spec_gather_bonus_and_target_logits=lambda x, b, _t: (x[: b.shape[0]], x),
            spec_logprob_row_tokens=lambda nt, b, d, f: torch.zeros(
                (f.shape[0], 1), dtype=torch.int64
            ),
            sample_from_logits_func=lambda _l, t, *_a, **kw: seen_sample_calls.append(
                (t.dtype, bool(kw.get("all_greedy", False)))
            ),
            gather_logprobs=lambda x, tok: (
                seen_gather_dtypes.append((x.shape[0], x.dtype))
                or SimpleNamespace(logprobs=torch.zeros(x.shape[0], 5))
            ),
        )
        runner._spec_verify_bucket_reachable = (
            TPUModelRunner._spec_verify_bucket_reachable.__get__(runner)
        )
        TPUModelRunner._precompile_sample_from_logits(runner)  # type: ignore[arg-type]
        TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
        TPUModelRunner._precompile_spec_logprobs(runner)  # type: ignore[arg-type]

        assert seen_sample_calls and all(
            dt == expected_dtype for dt, _ in seen_sample_calls
        )
        # Under processed_* modes, non-greedy sampling routes through
        # sample_with_processed_logits so _precompile_sample_from_logits only
        # warms all_greedy=True; raw_* modes warm both non-greedy and greedy.
        non_greedy_sample_calls = [g for _, g in seen_sample_calls if not g]
        assert (len(non_greedy_sample_calls) == 0) == is_processed

        # Rejection sampler warms exactly one ret_proc family per mode:
        # True only for processed_*, False only for raw_*.
        assert seen_rej_calls and all(dt == expected_dtype for dt, _ in seen_rej_calls)
        assert all(rp is is_processed for _, rp in seen_rej_calls)

        assert (8, torch.bfloat16) in seen_gather_dtypes
        assert ((8, torch.float32) in seen_gather_dtypes) == is_processed


def test_processed_mode_lp_none_routes_single_graph_family() -> None:
    """Under processed_logprobs, lp=None uses the single processed graph family and returns None."""
    reqs = _requests([{"temperature": 0.7, "top_k": 4, "top_p": 0.9}], 16)
    runner, _ = _spec_verify_runner(reqs, "processed_logprobs", 16, max_draft_tokens=2)

    chunk_calls: list[str] = []
    orig_swp = runner.sample_with_processed_logits

    def _rec_swp(*args, **kwargs):
        chunk_calls.append("sample_with_processed_logits")
        return orig_swp(*args, **kwargs)

    runner.sample_with_processed_logits = _rec_swp
    runner.sample_from_logits_func = lambda *a, **kw: chunk_calls.append(
        "sample_from_logits_func"
    )

    rej_ret_procs: list[bool] = []
    orig_rej = runner.rejection_sampler

    def _rec_rej(*args, **kwargs):
        if kwargs.get("do_sampling"):
            rej_ret_procs.append(bool(kwargs.get("return_processed_logits", False)))
        return orig_rej(*args, **kwargs)

    runner.rejection_sampler = _rec_rej
    runner.rejection_sampler.synthetic_mode = False

    logits = torch.randn(4, 16, dtype=torch.bfloat16)
    md = _build_spec_verify_metadata([2], [0], 2, 4)
    # Call with processed_out=None (need_processed_logits=False, i.e. logprobs=None).
    next_tokens = runner._sample_spec_verify_chunk(
        logits,
        md,
        None,
        SimpleNamespace(scheduled_spec_decode_tokens={}),
        0,
        1,
        False,
        None,
        top_tokens=False,
        processed_out=None,
    )
    assert next_tokens.shape == (2, 3)
    assert chunk_calls == ["sample_with_processed_logits"]
    assert rej_ret_procs == [True]

    # Direct _sample_chunk_logits with need_processed_logits=False discards processed_logits.
    toks, _params, proc = runner._sample_chunk_logits(
        logits[:1],
        cur_start_idx=0,
        cur_end_idx=1,
        all_greedy=False,
        grammar_output=None,
        sampling_generator=None,
        need_processed_logits=False,
    )
    assert toks.shape == (1, 1)
    assert proc is None


def test_ngram_propose_preserves_torch_num_threads() -> None:
    """SpeculativeDecodingManager restores torch.get_num_threads() across NgramProposer.propose."""
    from vllm_torchtpu.runner.speculative_decoding_manager import (
        SpeculativeDecodingManager,
    )
    from vllm_torchtpu.runner.vllm_v1.spec_decode.ngram_proposer import NgramProposer

    class _MutatingNgram(NgramProposer):
        def __init__(self, raise_after: bool = False):
            self.raise_after = raise_after

        def propose(self, *_args, **_kwargs):
            torch.set_num_threads(torch.get_num_threads() + 1)
            if self.raise_after:
                raise RuntimeError("boom")
            return [[1, 2]]

    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for should_raise in (False, True):
            runner = SimpleNamespace(
                _is_async_drafter=False,
                speculative_config=SimpleNamespace(method="ngram"),
                drafter=_MutatingNgram(raise_after=should_raise),
                input_batch=SimpleNamespace(
                    num_reqs=1, num_tokens_no_spec=[1], token_ids_cpu=[[0]]
                ),
            )
            mgr = SpeculativeDecodingManager.__new__(SpeculativeDecodingManager)
            mgr.runner = runner
            mgr._draft_token_ids = []
            sched_out = SimpleNamespace(num_spec_tokens_to_schedule=2)
            if should_raise:
                with pytest.raises(RuntimeError, match="boom"):
                    mgr.propose_draft_token_ids(
                        sampled_token_ids=[[3]],
                        scheduler_output=sched_out,
                    )
            else:
                mgr.propose_draft_token_ids(
                    sampled_token_ids=[[3]],
                    scheduler_output=sched_out,
                )
                assert mgr._draft_token_ids == [[1, 2]]
            assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(prev_threads)


def test_top_tokens_with_processed_out_raises() -> None:
    """Requesting processed logits on the top_tokens path fails loudly."""
    reqs = _requests([{"temperature": 0.0}], 16)
    runner, _ = _spec_verify_runner(reqs, "processed_logprobs", 16, max_draft_tokens=1)
    md = _build_spec_verify_metadata([1], [0], 2, 4)
    with pytest.raises(ValueError, match="top_tokens"):
        runner._sample_spec_verify_chunk(
            torch.zeros(4, 1, dtype=torch.int64),
            md,
            None,
            SimpleNamespace(scheduled_spec_decode_tokens={}),
            0,
            1,
            True,
            None,
            top_tokens=True,
            processed_out=[],
        )


def test_gather_spec_sampling_params_clamps_full_bucket() -> None:
    """gather_spec_sampling_params handles segment_ids == num_reqs neutrally."""
    temps = torch.tensor([[0.6], [0.7]], dtype=torch.float32)
    top_k = torch.tensor([[4], [8]], dtype=torch.int32)
    top_p = torch.tensor([[0.8], [0.9]], dtype=torch.float32)
    segment_ids = torch.tensor([0, 1, 2, 2], dtype=torch.int64)
    t_out, k_out, p_out = gather_spec_sampling_params(temps, top_k, top_p, segment_ids)
    assert t_out.flatten().tolist() == pytest.approx([0.6, 0.7, 1.0, 1.0])
    assert k_out.flatten().tolist() == [4, 8, 0, 0]
    assert p_out.flatten().tolist() == pytest.approx([0.8, 0.9, 1.0, 1.0])

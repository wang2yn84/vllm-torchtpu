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
"""CPU unit tests for Barron exclude-target gather_logprobs."""

from types import SimpleNamespace

import torch

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _make_runner(max_logprobs: int = 0) -> TPUModelRunner:
    runner = object.__new__(TPUModelRunner)
    runner.model_config = SimpleNamespace(max_logprobs=max_logprobs)
    return runner


def test_gather_logprobs_barron_avoids_high_margin_zero_underflow():
    runner = _make_runner(max_logprobs=2)
    # At margin m=25.0, standard FP32 z_t - logsumexp(z) rounds to 0.0.
    logits = torch.tensor(
        [[25.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32
    )
    sampled = torch.tensor([[0], [3]], dtype=torch.int32)
    with torch.compiler.set_stance("force_eager"):
        out = runner.gather_logprobs(logits, sampled)

    # Row 0 (margin 25.0): exact FP64 is -log1p(3 * exp(-25)) ~= -4.166e-11
    expected_r0 = float(-torch.log1p(torch.tensor(3.0) * torch.exp(torch.tensor(-25.0, dtype=torch.float64))))
    assert out.logprobs[0, 0].item() < 0.0
    assert abs(out.logprobs[0, 0].item() - expected_r0) < 1e-13

    # Row 1 (normal margin): matches FP64 log_softmax
    expected_r1 = torch.log_softmax(logits[1].double(), dim=-1)[3].item()
    assert abs(out.logprobs[1, 0].item() - expected_r1) < 1e-6


def test_gather_logprobs_barron_single_unmasked_token_exact_zero():
    runner = _make_runner(max_logprobs=0)
    logits = torch.tensor(
        [[5.0, float("-inf"), float("-inf"), float("-inf")]], dtype=torch.float32
    )
    sampled = torch.tensor([[0]], dtype=torch.int32)
    with torch.compiler.set_stance("force_eager"):
        out = runner.gather_logprobs(logits, sampled)
    assert out.logprobs[0, 0].item() == 0.0

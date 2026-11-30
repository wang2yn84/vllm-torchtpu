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
"""CPU unit tests for BF16 DraftModelProposer (self-draft & small-draft)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from vllm.model_executor.layers.linear import LinearBase

from vllm_torchtpu.kernels.zero_tim.mode_spec import is_zero_tim_active
from vllm_torchtpu.layers.adapter.quantization.unquantized import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    _random_rejection_sample_impl,
)
from vllm_torchtpu.spec_decode.draft_model import (
    DraftModelProposer,
    alias_self_draft_weights,
    compute_draft_catchup_slice,
)


def test_compute_draft_catchup_slice_invariants():
    # Prefill: prompt len 10 + first target token t0 -> n_now=11, feed [0, 11)
    assert compute_draft_catchup_slice(11, None, 0, 2048) == (0, 11)

    # K=3: after prefill, prev_committed=11, prev_kv_written=11+(3-1)=13
    # a=0 (recovered r1): n_now=12 -> feed [11, 12) (1 token)
    assert compute_draft_catchup_slice(12, 11, 13, 2048) == (11, 12)
    # a=1 (d1 accepted + r2): n_now=13 -> feed [12, 13) (1 token)
    assert compute_draft_catchup_slice(13, 11, 13, 2048) == (12, 13)
    # a=2 (d1,d2 accepted + r3): n_now=14 -> feed [13, 14) (1 token)
    assert compute_draft_catchup_slice(14, 11, 13, 2048) == (13, 14)
    # a=3=K (d1,d2,d3 accepted + bonus): n_now=15 -> feed [13, 15) (2 tokens: [d3, bonus])
    assert compute_draft_catchup_slice(15, 11, 13, 2048) == (13, 15)

    # K=1: after prefill, prev_committed=11, prev_kv_written=11
    # a=0 -> [11, 12) (1 tok); a=1 -> [11, 13) (2 toks)
    assert compute_draft_catchup_slice(12, 11, 11, 2048) == (11, 12)
    assert compute_draft_catchup_slice(13, 11, 11, 2048) == (11, 13)

    # max_model_len clamping
    assert compute_draft_catchup_slice(2050, 2046, 2048, 2048) == (2047, 2048)


class _DummyLinear(LinearBase):
    def __init__(self, in_f: int, out_f: int):
        nn.Module.__init__(self)
        self.weight = nn.Parameter(
            torch.randn(out_f, in_f, dtype=torch.bfloat16), requires_grad=False
        )
        self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.weight)


class _DummyLM(nn.Module):
    def __init__(self, hidden: int, vocab: int, *, tie: bool):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        self.proj = _DummyLinear(hidden, hidden)
        self.norm_w = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.register_buffer("cos_sin_cache", torch.zeros(16, 8, dtype=torch.bfloat16))
        if tie:
            self.lm_head = self.embed
        else:
            self.lm_head = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)


@pytest.mark.parametrize("tie", [True, False])
def test_alias_self_draft_weights_zero_extra_hbm(tie: bool):
    target = _DummyLM(16, 32, tie=tie)
    # Simulate Zero-TIM presliced buffers on target linear & lm_head.
    target.proj.register_buffer("_ozaki_w0", torch.zeros(16, 16, dtype=torch.int8), persistent=False)
    target.lm_head.register_buffer("_ozaki_lm_w0", torch.zeros(16, 32, dtype=torch.int8), persistent=False)
    w_orig_nk = target.proj.weight.data.clone()

    with torch.device("meta"):
        draft = _DummyLM(16, 32, tie=tie)

    info = alias_self_draft_weights(draft, target)
    assert info["flipped_linears"] == 1
    assert getattr(target.proj, WEIGHT_FLIPPED_ATTR) is True
    assert getattr(draft.proj, WEIGHT_FLIPPED_ATTR) is True
    # Transposed to canonical [K, N] and aliased identically (0 extra weight HBM).
    assert torch.equal(target.proj.weight.data, w_orig_nk.transpose(0, 1))
    assert draft.proj.weight.data_ptr() == target.proj.weight.data_ptr()
    assert draft.embed.weight.data_ptr() == target.embed.weight.data_ptr()
    assert draft.lm_head.weight.data_ptr() == target.lm_head.weight.data_ptr()
    assert draft.cos_sin_cache.data_ptr() == target.cos_sin_cache.data_ptr()
    # Target retains _ozaki buffers; draft carries none.
    assert hasattr(target.proj, "_ozaki_w0")
    assert hasattr(target.lm_head, "_ozaki_lm_w0")
    assert not hasattr(draft.proj, "_ozaki_w0")
    assert not hasattr(draft.lm_head, "_ozaki_lm_w0")
    assert all(not p.is_meta for p in draft.parameters())


def test_alias_self_draft_preserves_shared_singleton_buffers():
    """Shared singletons (e.g. cached RotaryEmbedding) must keep target _ozaki_* buffers."""
    shared_rope = nn.Module()
    shared_rope.register_buffer("_ozaki_cos_full", torch.ones(8, 4), persistent=False)

    target = _DummyLM(16, 32, tie=True)
    target.rotary_emb = shared_rope
    with torch.device("meta"):
        draft = _DummyLM(16, 32, tie=True)
    draft.rotary_emb = shared_rope

    alias_self_draft_weights(draft, target)
    assert target.rotary_emb._ozaki_cos_full is not None
    assert target.rotary_emb._ozaki_cos_full.shape == (8, 4)


def _moe_quant_method():
    from vllm_torchtpu.layers.adapter.quantization import unquantized as uq

    qm = object.__new__(uq.VllmUnquantizedFusedMoEMethod)
    if isinstance(qm, nn.Module):
        nn.Module.__init__(qm)
    qm.moe = SimpleNamespace(has_bias=False)
    qm._skip_padded_tokens = False

    def _set_act(layer):
        qm._tpu_topk_weights_float32 = True
        return "silu"

    qm._set_tpu_activation = _set_act
    return qm


def _make_moe_layer(e: int, inter: int, hidden: int, *, meta: bool):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    cls = type("_DummyRoutedExperts", (RoutedExperts,), {"forward": lambda self, x: x})
    layer = object.__new__(cls)
    nn.Module.__init__(layer)
    dev = torch.device("meta") if meta else torch.device("cpu")
    layer.w13_weight = nn.Parameter(
        torch.randn(e, 2 * inter, hidden, dtype=torch.bfloat16, device=dev), requires_grad=False
    )
    layer.w2_weight = nn.Parameter(
        torch.randn(e, hidden, inter, dtype=torch.bfloat16, device=dev), requires_grad=False
    )
    if not meta:
        layer.register_buffer("_experts_start", torch.zeros((), dtype=torch.int32, device=dev))
    layer.moe_config = SimpleNamespace(
        experts_per_token=2, moe_parallel_config=SimpleNamespace(use_ep=True)
    )
    layer.quant_method = _moe_quant_method()
    return layer


@pytest.mark.parametrize("inter", [96, 128])
def test_alias_self_draft_moe_shares_bf16_gmm_layout(monkeypatch, inter: int):
    """Zero-TIM target experts are flipped once to the BF16 GMM layout and aliased."""
    from vllm_torchtpu.layers.adapter.quantization import unquantized as uq

    prebuilt: list[dict] = []
    monkeypatch.setattr(uq, "prebuild_fused_moe_kernel", lambda **kw: prebuilt.append(kw))
    e, hidden = 4, 64
    target = nn.Module()
    target.experts = _make_moe_layer(e, inter, hidden, meta=False)
    target.experts.register_buffer(
        "_ozaki_w13_sl", torch.zeros(1, dtype=torch.int8), persistent=False
    )
    w13_nk = target.experts.w13_weight.data.clone()
    w2_nk = target.experts.w2_weight.data.clone()
    draft = nn.Module()
    draft.experts = _make_moe_layer(e, inter, hidden, meta=True)

    info = alias_self_draft_weights(draft, target)

    aligned = (inter + 127) // 128 * 128
    t13, t2 = target.experts.w13_weight.data, target.experts.w2_weight.data
    assert info["flipped_moe"] == 1
    assert target.experts._ozaki_moe_k_major is True
    assert t13.shape == (e, hidden, 2 * aligned) and t2.shape == (e, aligned, hidden)
    # Exactly the stock BF16 layout: gate | pad | up | pad, w2 rows zero-padded.
    assert torch.equal(t13[..., :inter], w13_nk[:, :inter, :].transpose(1, 2))
    assert torch.equal(t13[..., aligned : aligned + inter], w13_nk[:, inter:, :].transpose(1, 2))
    assert torch.equal(t2[:, :inter, :], w2_nk.transpose(1, 2))
    if aligned != inter:
        assert not t13[..., inter:aligned].any() and not t13[..., aligned + inter :].any()
        assert not t2[:, inter:, :].any()
    # Zero extra weight HBM; draft carries no Ozaki buffers; BF16 MoE op prebuilt.
    assert draft.experts.w13_weight.data_ptr() == t13.data_ptr()
    assert draft.experts.w2_weight.data_ptr() == t2.data_ptr()
    assert draft.experts._experts_start.data_ptr() == target.experts._experts_start.data_ptr()
    assert not hasattr(draft.experts, "_ozaki_w13_sl")
    assert prebuilt and prebuilt[-1]["activation"] == "silu" and prebuilt[-1]["use_ep"] is True

    # A second draft (e.g. re-load) does not flip again.
    draft2 = nn.Module()
    draft2.experts = _make_moe_layer(e, inter, hidden, meta=True)
    assert alias_self_draft_weights(draft2, target)["flipped_moe"] == 0
    assert draft2.experts.w13_weight.data_ptr() == t13.data_ptr()


def test_alias_self_draft_moe_rejects_freed_bf16(monkeypatch):
    from vllm_torchtpu.layers.adapter.quantization import unquantized as uq

    monkeypatch.setattr(uq, "prebuild_fused_moe_kernel", lambda **kw: None)
    target = nn.Module()
    target.experts = _make_moe_layer(2, 128, 64, meta=False)
    target.experts.w13_weight = nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
    draft = nn.Module()
    draft.experts = _make_moe_layer(2, 128, 64, meta=True)
    with pytest.raises(RuntimeError, match="FREE_BF16"):
        alias_self_draft_weights(draft, target)


class _FakeDraftLM(nn.Module):
    """Deterministic stub draft LM checking zero_tim_bypass() on every call."""

    def __init__(self, vocab: int, hidden: int):
        super().__init__()
        self.vocab = vocab
        self.hidden = hidden
        self.calls: list[dict] = []
        self.active_flags: list[bool] = []

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        self.active_flags.append(is_zero_tim_active())
        # Encode (input_id + 1) % vocab in column 0 so compute_logits is predictable.
        h = torch.zeros(
            (input_ids.shape[0], self.hidden), dtype=torch.float32, device=input_ids.device
        )
        h[:, 0] = ((input_ids.to(torch.int64) + 1) % self.vocab).to(torch.float32)
        return h

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        self.active_flags.append(is_zero_tim_active())
        n = hidden.shape[0]
        logits = torch.full((n, self.vocab), -2.0, dtype=torch.float32, device=hidden.device)
        peaks = hidden[:, 0].to(torch.int64).clamp(0, self.vocab - 1)
        logits[torch.arange(n), peaks] = 4.0
        return logits


def _make_stub_proposer(
    *,
    k: int = 3,
    vocab: int = 16,
    max_num_reqs: int = 8,
    max_model_len: int = 64,
    all_greedy: bool = True,
    temperature: float = 0.0,
) -> tuple[DraftModelProposer, _FakeDraftLM, list[dict]]:
    fake_lm = _FakeDraftLM(vocab=vocab, hidden=8)
    recorded_forwards: list[dict] = []

    spec_cfg = SimpleNamespace(
        method="draft_model",
        num_speculative_tokens=k,
        draft_tensor_parallel_size=1,
        draft_model_config=SimpleNamespace(
            model="/models/draft",
            quantization=None,
            dtype=torch.bfloat16,
            get_hidden_size=lambda: 8,
        ),
    )
    vllm_config = SimpleNamespace(
        speculative_config=spec_cfg,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        model_config=SimpleNamespace(
            model="/models/target",
            quantization=None,
            dtype=torch.bfloat16,
            get_hidden_size=lambda: 8,
        ),
        compilation_config=SimpleNamespace(inductor_compile_config={}),
    )

    bt_tensor = torch.zeros((max_num_reqs, 4), dtype=torch.int32)
    bt_obj = SimpleNamespace(
        max_num_blocks_per_req=4,
        get_cpu_tensor=lambda: bt_tensor,
    )
    input_batch = SimpleNamespace(
        num_reqs=0,
        req_ids=[None] * max_num_reqs,
        num_tokens_no_spec=np.zeros(max_num_reqs, dtype=np.int32),
        token_ids_cpu=np.zeros((max_num_reqs, max_model_len), dtype=np.int32),
        all_greedy=all_greedy,
        temperature_cpu_tensor=torch.full((max_num_reqs,), temperature, dtype=torch.float32),
        top_k_cpu_tensor=torch.zeros(max_num_reqs, dtype=torch.int32),
        top_p_cpu_tensor=torch.ones(max_num_reqs, dtype=torch.float32),
        block_table=[bt_obj],
    )
    gen = torch.Generator(device="cpu").manual_seed(42)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        enforce_eager=True,
        max_num_reqs=max_num_reqs,
        num_reqs_max_model_len=max_num_reqs,
        max_model_len=max_model_len,
        vocab_size=vocab,
        num_tokens_paddings=[8, 16, 32, 64],
        num_reqs_paddings=[8],
        _hidden_states_dtype=torch.float32,
        input_batch=input_batch,
        attn_groups=[[SimpleNamespace(layer_names=["draft.0"], kv_cache_group_id=0)]],
        _get_sampling_generator=lambda: gen,
        _dp_num_tokens_across_dp=lambda n: None,
        mesh=None,
    )

    proposer = DraftModelProposer(runner, vllm_config)  # type: ignore[arg-type]
    proposer.draft_model = fake_lm
    proposer._draft_attn_layer_names = {"draft.0"}

    def _recording_forward(input_ids_dev, positions_dev, attn_metadata):
        md = attn_metadata["draft.0"]
        recorded_forwards.append(
            {
                "input_ids": input_ids_dev.tolist(),
                "positions": positions_dev.tolist(),
                "seq_lens": md.seq_lens.tolist(),
                "qsl": md.query_start_loc.tolist(),
                "req_dist": md.request_distribution.tolist(),
            }
        )
        from vllm_torchtpu.kernels.zero_tim.mode_spec import zero_tim_bypass

        with zero_tim_bypass():
            return fake_lm(input_ids_dev, positions_dev)

    proposer._run_draft_forward = _recording_forward  # type: ignore[method-assign]
    return proposer, fake_lm, recorded_forwards


def test_propose_delta_catchup_and_request_distribution(monkeypatch):
    """Verify prefill (MIXED), a<K (DECODE), a==K (MIXED), and zero_tim_bypass()."""
    monkeypatch.setenv("TPU_ZERO_TIM_MODE", "w8_oz2")
    proposer, fake_lm, fwds = _make_stub_proposer(k=3, vocab=16, all_greedy=True)
    ib = proposer.runner.input_batch

    # Step 0: Prefill 2 requests (len 4 + t0 -> n_now=5; len 3 + t0 -> n_now=4)
    ib.num_reqs = 2
    ib.req_ids[:2] = ["r0", "r1"]
    ib.token_ids_cpu[0, :5] = [1, 2, 3, 4, 5]
    ib.num_tokens_no_spec[0] = 5
    ib.token_ids_cpu[1, :4] = [7, 8, 9, 10]
    ib.num_tokens_no_spec[1] = 4

    assert is_zero_tim_active() is True
    drafts0 = proposer.propose([[5], [10]])
    assert is_zero_tim_active() is True
    assert all(flag is False for flag in fake_lm.active_flags)
    # Predicts (last + 1, +2, +3) % 16
    assert drafts0 == [[6, 7, 8], [11, 12, 13]]
    # Step 0 prefill catchup must use MIXED [0, 0, 2]; loop steps 1, 2 use DECODE [2, 2, 2].
    assert len(fwds) == 3
    assert fwds[0]["req_dist"] == [0, 0, 2]
    assert fwds[0]["qsl"][:3] == [0, 5, 9]
    assert fwds[1]["req_dist"] == [2, 2, 2]
    assert fwds[2]["req_dist"] == [2, 2, 2]

    # Step 1: Both requests had a < K (r0: a=1 -> n_now=7; r1: a=0 -> n_now=5)
    fwds.clear()
    ib.token_ids_cpu[0, 5:7] = [6, 12]
    ib.num_tokens_no_spec[0] = 7
    ib.token_ids_cpu[1, 4:5] = [14]
    ib.num_tokens_no_spec[1] = 5
    drafts1 = proposer.propose([[6, 12], [14]])
    assert drafts1 == [[13, 14, 15], [15, 0, 1]]
    # Both q_len == 1 -> Step 0 catchup takes fast DECODE [2, 2, 2]!
    assert fwds[0]["req_dist"] == [2, 2, 2]
    assert fwds[0]["qsl"][:3] == [0, 1, 2]
    assert fwds[0]["input_ids"][:2] == [12, 14]
    assert fwds[0]["positions"][:2] == [6, 4]

    # Step 2: r0 accepts ALL K=3 + bonus (n_now=11, q_len=2), r1 rejects all (n_now=6, q_len=1)
    fwds.clear()
    ib.token_ids_cpu[0, 7:11] = [13, 14, 15, 2]
    ib.num_tokens_no_spec[0] = 11
    ib.token_ids_cpu[1, 5:6] = [3]
    ib.num_tokens_no_spec[1] = 6
    drafts2 = proposer.propose([[13, 14, 15, 2], [3]])
    assert drafts2 == [[3, 4, 5], [4, 5, 6]]
    # Any q_len >= 2 forces MIXED [0, 0, 2] on step 0!
    assert fwds[0]["req_dist"] == [0, 0, 2]
    assert fwds[0]["qsl"][:3] == [0, 2, 3]
    assert fwds[0]["input_ids"][:3] == [15, 2, 3]
    assert fwds[0]["positions"][:3] == [9, 10, 5]

    # Finish cleanup
    proposer.discard_requests(["r0"])
    assert "r0" not in proposer._last_committed_len
    assert "r1" in proposer._last_committed_len


def test_propose_probabilistic_draft_probs_leviathan_exact():
    """When p == q (self-draft exact match), passing draft_probs yields 100% acceptance."""
    proposer, fake_lm, _ = _make_stub_proposer(
        k=3, vocab=16, all_greedy=False, temperature=1.0
    )
    ib = proposer.runner.input_batch
    ib.num_reqs = 2
    ib.req_ids[:2] = ["reqA", "reqB"]
    ib.token_ids_cpu[0, :3] = [1, 2, 3]
    ib.num_tokens_no_spec[0] = 3
    ib.token_ids_cpu[1, :3] = [4, 5, 6]
    ib.num_tokens_no_spec[1] = 3

    drafts = proposer.propose([[3], [6]])
    assert len(drafts) == 2 and all(len(d) == 3 for d in drafts)

    # Align draft_probs to verify metadata for the 2 requests x 3 drafts = 6 slots (padded to 8).
    seg_cpu = np.array([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int64)
    grp_cpu = np.array([0, 1, 2, 0, 1, 2, 0, 0], dtype=np.int32)
    dp = proposer.get_verify_draft_probs(["reqA", "reqB"], seg_cpu, grp_cpu, 8)
    assert dp is not None and dp.shape == (8, 16) and dp.dtype == torch.float32
    # Every active row is a valid probability distribution summing to 1.
    np.testing.assert_allclose(dp[:6].sum(dim=-1).numpy(), 1.0, atol=1e-5)

    # Verify with identical target logits (log(dp)) -> Leviathan min(1, p/q) == 1 -> 100% accept!
    target_logits = torch.log(dp.clamp(min=1e-12))
    draft_toks = torch.tensor(
        drafts[0] + drafts[1] + [0, 0], dtype=torch.int32
    )
    out, _ = _random_rejection_sample_impl(
        draft_token_ids=draft_toks,
        target_logits=target_logits,
        num_draft_tokens=torch.tensor([3, 3, 0, 0, 0, 0, 0, 0], dtype=torch.int32),
        bonus_token_ids=torch.tensor([9, 10, 0, 0, 0, 0, 0, 0], dtype=torch.int32),
        segment_ids=torch.from_numpy(seg_cpu),
        group_indices=torch.from_numpy(grp_cpu),
        max_draft_tokens=3,
        temperatures=torch.ones((8, 1), dtype=torch.float32),
        top_k=torch.zeros((8, 1), dtype=torch.int32),
        top_p=torch.ones((8, 1), dtype=torch.float32),
        accept_u=torch.full((8,), 0.9999, dtype=torch.float32),
        recover_u=torch.full((8, 16), 0.5, dtype=torch.float32),
        synthetic_conditional_rates=None,
        synthetic_mode=False,
        topk_candidates=0,
        apply_topk_topp=False,
        draft_probs=dp,
        return_processed_logits=False,
    )
    assert out[0].tolist() == drafts[0] + [9]
    assert out[1].tolist() == drafts[1] + [10]


def test_draft_mamba_rollback_offsets_and_loop_checkpoints():
    """Verify Step 0 rollback offsets, loop -1 reads, null slot 0, and chunked reset."""
    from vllm_torchtpu.spec_decode.draft_model import (
        build_draft_mamba_loop_read_offsets,
        compute_draft_mamba_read_offset,
    )

    # Pure helper checks (stride = K + 1 = 4)
    assert compute_draft_mamba_read_offset(start=0, prev_committed_len=None, stride=4) == 0
    assert compute_draft_mamba_read_offset(start=10, prev_committed_len=10, stride=4) == 0
    assert compute_draft_mamba_read_offset(start=11, prev_committed_len=10, stride=4) == 1
    assert compute_draft_mamba_read_offset(start=12, prev_committed_len=10, stride=4) == 2
    with pytest.raises(ValueError, match="Invalid draft Mamba rollback offset"):
        compute_draft_mamba_read_offset(start=14, prev_committed_len=10, stride=4)

    loop_ro = build_draft_mamba_loop_read_offsets(mamba_num_blocks=9, stride=4)
    assert loop_ro.tolist() == [0, 0, -1, -1, -1, 0, -1, -1, -1]

    # Full proposer wiring with draft Mamba layers + compact slot pool
    proposer, _, _ = _make_stub_proposer(
        k=3, vocab=16, max_num_reqs=4, max_model_len=64, all_greedy=True
    )
    proposer._draft_mamba_layer_names = {"draft.mamba.0"}
    proposer.runner._mamba_slot_stride = 4
    proposer.runner._mamba_num_blocks = 17  # 4 * 4 + 1
    proposer.runner.mamba_slot_read_offsets = torch.zeros(17, dtype=torch.int32)
    proposer.runner._mamba_slot_by_req_id = {"r0": 1, "r1": 5}
    proposer.runner.num_tokens_paddings = [8, 16]  # force chunked prefill if > 16

    mamba_calls: list[dict] = []

    def _recording_mamba_forward(input_ids_dev, positions_dev, attn_metadata):
        assert "draft.mamba.0" in attn_metadata
        md = attn_metadata["draft.mamba.0"]
        mamba_calls.append(
            {
                "si": md.mamba_state_indices.tolist(),
                "ro": md.mamba_slot_read_offsets.tolist(),
                "ro_id": id(md.mamba_slot_read_offsets),
                "seq_lens": md.seq_lens.tolist(),
                "qsl": md.query_start_loc.tolist(),
            }
        )
        return proposer.draft_model(input_ids_dev, positions_dev)

    proposer._run_draft_forward = _recording_mamba_forward  # type: ignore[method-assign]
    ib = proposer.runner.input_batch

    # 1. Fresh prefill (r0 len 5, r1 len 4) -> Step 0 offsets=0, loop s=1,2 read -1
    ib.num_reqs = 2
    ib.req_ids[:2] = ["r0", "r1"]
    ib.token_ids_cpu[0, :5] = [1, 2, 3, 4, 5]
    ib.num_tokens_no_spec[0] = 5
    ib.token_ids_cpu[1, :4] = [7, 8, 9, 10]
    ib.num_tokens_no_spec[1] = 4
    proposer.propose([[5], [10]])
    assert len(mamba_calls) == 3
    # Step 0: base slots [1, 5, 0, 0], offsets all 0
    assert mamba_calls[0]["si"] == [1, 5, 0, 0]
    assert mamba_calls[0]["ro"][0] == 0
    assert mamba_calls[0]["ro"][1] == 0 and mamba_calls[0]["ro"][5] == 0
    # Loop step 1: slots [2, 6, 0, 0], loop ro[0]==0, ro[2]==-1, ro[6]==-1
    assert mamba_calls[1]["si"] == [2, 6, 0, 0]
    assert mamba_calls[1]["ro"][0] == 0
    assert mamba_calls[1]["ro"][2] == -1 and mamba_calls[1]["ro"][6] == -1
    # Loop step 2: slots [3, 7, 0, 0], same immutable loop offset buffer
    assert mamba_calls[2]["si"] == [3, 7, 0, 0]
    assert mamba_calls[2]["ro_id"] == mamba_calls[1]["ro_id"]
    assert mamba_calls[2]["ro"][3] == -1 and mamba_calls[2]["ro"][7] == -1

    # 2. Mixed acceptance: r0 accepts a=2 (n_now=8 -> start=7, off=2), r1 accepts a=0 (n_now=5 -> start=4, off=0)
    mamba_calls.clear()
    ib.token_ids_cpu[0, 5:8] = [6, 7, 12]
    ib.num_tokens_no_spec[0] = 8
    ib.token_ids_cpu[1, 4:5] = [14]
    ib.num_tokens_no_spec[1] = 5
    proposer.propose([[6, 7, 12], [14]])
    assert mamba_calls[0]["si"] == [1, 5, 0, 0]
    assert mamba_calls[0]["ro"][1] == 2
    assert mamba_calls[0]["ro"][5] == 0
    assert mamba_calls[0]["ro"][0] == 0

    # 3. Full accept a=K=3 on r0 (n_now=12 -> start=10, q_len=2, off=2) and a=1 on r1 (n_now=7 -> start=6, off=1)
    mamba_calls.clear()
    ib.token_ids_cpu[0, 8:12] = [13, 14, 15, 2]
    ib.num_tokens_no_spec[0] = 12
    ib.token_ids_cpu[1, 5:7] = [15, 3]
    ib.num_tokens_no_spec[1] = 7
    proposer.propose([[13, 14, 15, 2], [15, 3]])
    assert mamba_calls[0]["ro"][1] == 2
    assert mamba_calls[0]["ro"][5] == 1

    # 4. Single long-prompt chunked prefill (> max_step_tokens=16): chunk 0 & chunk 1 both offset 0
    proposer.discard_requests(["r0", "r1"])
    mamba_calls.clear()
    proposer.runner._mamba_slot_by_req_id["r_long"] = 9
    ib.num_reqs = 1
    ib.req_ids[0] = "r_long"
    ib.token_ids_cpu[0, :20] = np.arange(20, dtype=np.int32)
    ib.num_tokens_no_spec[0] = 20
    proposer.propose([[19]])
    # 2 prefill chunks + 2 loop steps = 4 forwards
    assert len(mamba_calls) == 4
    assert mamba_calls[0]["si"] == [9, 0, 0, 0] and mamba_calls[0]["ro"][9] == 0
    assert mamba_calls[1]["si"] == [9, 0, 0, 0] and mamba_calls[1]["ro"][9] == 0
    assert mamba_calls[2]["si"] == [10, 0, 0, 0] and mamba_calls[2]["ro"][10] == -1
    assert mamba_calls[3]["si"] == [11, 0, 0, 0] and mamba_calls[3]["ro"][11] == -1

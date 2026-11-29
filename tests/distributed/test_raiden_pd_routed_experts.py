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
"""End-to-end and unit tests for Raiden P/D routed-experts (R3) preservation."""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from collections import deque
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from transformers import LlamaConfig
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputSchedulerConnector,
)
from vllm.distributed.aux_output_connector.routed_experts import (
    RoutedExpertsBuffer,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorWorkerMetadata,
)
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.layers.adapter.routed_experts_test_utils import (
    BLOCK_SIZE,
    NUM_LAYERS,
    PADDING,
    TOKEN_PADDINGS,
    TOPK,
    make_capturer,
    make_moe_model,
    make_vllm_connector,
    model_forward,
    use_host_events,
)
from tests.platforms.same_step_prefix_hits_test_utils import (
    apply_patch as apply_same_step_patch,
)
from vllm_torchtpu.core.raiden_pd import _ProducerCompletion
from vllm_torchtpu.core.raiden_pd_routed_experts import (
    PD_ROUTED_EXPERTS_PARAM,
    _PdRoutedExpertsProducer,
    decode_pd_routed_experts,
    encode_pd_routed_experts,
    patch_pd_routed_experts,
)
from vllm_torchtpu.distributed import aux_output_connector
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
    RaidenSendOutcome,
    RaidenSendResults,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPURaidenConnectorScheduler,
    TPURaidenConnectorWorker,
)
from vllm_torchtpu.platforms.tpu_platform import _validate_routed_experts_config

ROW_SHAPE = (NUM_LAYERS, TOPK)
REJECTED = PADDING - 1
MAX_MODEL_LEN = 256
EOS_TOKEN_ID = 127


def _known_row(tokens: list[int]) -> np.ndarray:
    digest = hashlib.sha256(np.asarray(tokens, dtype=np.int64).tobytes()).digest()
    base = int.from_bytes(digest[:4], "little")
    return ((base + np.arange(np.prod(ROW_SHAPE))) % REJECTED).reshape(ROW_SHAPE)


def _next_token(seed: int, pos: int) -> int:
    # Avoid EOS_TOKEN_ID (127).
    return 1 + ((seed * 7919 + pos * 104729) % 120)


@pytest.fixture(autouse=True)
def _setup_patches(monkeypatch):
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_QWEN35_ADMISSION", "1")
    use_host_events(monkeypatch)
    patch_pd_routed_experts()
    apply_same_step_patch(monkeypatch)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    model_dir = tmp_path_factory.mktemp("tiny-llama-pd-r3")
    LlamaConfig(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=MAX_MODEL_LEN,
    ).save_pretrained(model_dir)
    init_none_hash(sha256)
    return str(model_dir)


# ---------------------------------------------------------------------------
# 1. Wire codec tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["uint8", "uint16", "int16", "int32"])
def test_codec_round_trip(dtype_name: str):
    rng = np.random.default_rng(123)
    rows = rng.integers(0, 128, size=(37, 4, 8), dtype=np.dtype(dtype_name))
    encoded = encode_pd_routed_experts(5, rows)
    assert isinstance(encoded, str)
    assert encoded.startswith("v1:5:42:")
    decoded = decode_pd_routed_experts(encoded)
    assert decoded is not None
    assert decoded.token_start == 5
    assert decoded.token_end == 42
    assert decoded.rows.dtype == np.dtype(dtype_name)
    assert np.array_equal(decoded.rows, rows)


def test_codec_empty_slice_and_large_payload():
    empty = np.zeros((0, 4, 8), dtype=np.int16)
    dec_empty = decode_pd_routed_experts(encode_pd_routed_experts(16, empty))
    assert dec_empty is not None
    assert dec_empty.token_start == 16
    assert dec_empty.token_end == 16
    assert dec_empty.rows.shape == (0, 4, 8)

    # Realistic 4K prompt x 48 layers x top-8 experts (uint8) payload.
    rng = np.random.default_rng(42)
    large = rng.integers(0, 128, size=(4096, 48, 8), dtype=np.uint8)
    encoded = encode_pd_routed_experts(0, large)
    # 4096*48*8 = 1.57 MB raw; zlib level 1 + b64 stays bounded & flat ASCII.
    assert encoded.isascii()
    decoded = decode_pd_routed_experts(encoded)
    assert decoded is not None
    assert np.array_equal(decoded.rows, large)


@pytest.mark.parametrize(
    "bad_raw",
    [
        None,
        123,
        {"nested": "dict"},
        "v2:0:1:uint8:1,2:eJw=",
        "v1:0:1:float32:1,2:eJw=",
        "v1:-1:1:uint8:2,1:eJw=",
        "v1:5:2:uint8:0,1:eJw=",
        "v1:0:2:uint8:3,1:eJw=",
        "v1:0:1:uint8:1,1:!!!not-base64!!!",
        "v1:0:1:uint8:1,1:" + base64.b64encode(b"not-zlib").decode("ascii"),
        "v1:0:2:uint8:2,2:"
        + base64.b64encode(zlib.compress(b"123")).decode("ascii"),
    ],
)
def test_codec_rejects_malformed_payloads(bad_raw: Any):
    assert decode_pd_routed_experts(bad_raw) is None


def test_codec_rejects_unsupported_dtype_on_encode():
    with pytest.raises(ValueError, match="Unsupported routed_experts dtype"):
        encode_pd_routed_experts(0, np.zeros((2, 2), dtype=np.float32))


# ---------------------------------------------------------------------------
# 2. Platform validation & pure-FA Raiden admission
# ---------------------------------------------------------------------------


def _make_routed_experts_vllm_config(
    *,
    kv_connector: str | None = None,
    kv_connector_extra_config: dict[str, Any] | None = None,
    kv_offloading_size: float | None = None,
):
    kv_transfer_config = (
        SimpleNamespace(
            kv_connector=kv_connector,
            kv_connector_extra_config=kv_connector_extra_config or {},
        )
        if kv_connector is not None
        else None
    )
    return SimpleNamespace(
        aux_output_config=SimpleNamespace(
            enabled=True, enable_return_routed_experts=True
        ),
        model_config=SimpleNamespace(is_moe_model=True),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        speculative_config=None,
        kv_transfer_config=kv_transfer_config,
        cache_config=SimpleNamespace(kv_offloading_size=kv_offloading_size),
    )


@pytest.mark.parametrize("connector_name", ["TPURaidenConnector", "TPUConnector"])
def test_validate_routed_experts_allows_raiden_pd_connectors(connector_name: str):
    cfg = _make_routed_experts_vllm_config(kv_connector=connector_name)
    _validate_routed_experts_config(cfg)


def test_validate_routed_experts_allows_multi_connector_with_raiden():
    cfg = _make_routed_experts_vllm_config(
        kv_connector="TPUMultiConnector",
        kv_connector_extra_config={
            "connectors": [{"kv_connector": "TPURaidenConnector"}]
        },
    )
    _validate_routed_experts_config(cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kv_connector": "TPURaidenOffloadingConnector"},
        {"kv_connector": "NixlConnector"},
        {
            "kv_connector": "TPUMultiConnector",
            "kv_connector_extra_config": {
                "connectors": [
                    {"kv_connector": "TPURaidenConnector"},
                    {"kv_connector": "TPURaidenOffloadingConnector"},
                ]
            },
        },
        {"kv_offloading_size": 10.0},
    ],
)
def test_validate_routed_experts_still_rejects_offloading_and_other_connectors(kwargs):
    cfg = _make_routed_experts_vllm_config(**kwargs)
    with pytest.raises(NotImplementedError, match="enable-return-routed-experts"):
        _validate_routed_experts_config(cfg)


def test_stage3_aux_output_releases_producer_when_external_hit_is_zero():
    """When cap_external_hit cancels remote KV (num_external=0), Stage-3
    consumer immediately releases the producer's pinned KV blocks."""
    cfg = MagicMock()
    cfg.speculative_config = None
    cfg.additional_config = {}
    cfg.aux_output_config = SimpleNamespace(enabled=True)
    cfg.kv_transfer_config.kv_role = "kv_consumer"
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    cfg.kv_transfer_config.is_kv_producer = False
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    cfg.cache_config.block_size = 16
    cfg.cache_config.enable_prefix_caching = False
    cfg.model_config.max_model_len = 64
    cfg.model_config.architecture = None
    cfg.parallel_config.data_parallel_rank = 0
    cfg.parallel_config.data_parallel_size = 1
    cfg.parallel_config.tensor_parallel_size = 1
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.cp_kv_cache_interleave_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1

    consumer = TPURaidenConnectorScheduler(cfg)
    consumer._stage3_prefix_aware_load_enabled = False
    req = Request("decode-req", [1] * 33, SamplingParams(max_tokens=8), None)
    req.kv_transfer_params = {
        "req_id": "prefill-req",
        "uuid": 99,
        "num_tokens": 32,
        "src_controller_address": "127.0.0.1:27000",
        "src_job_name": "prefill",
        "src_engine_id": "prefill-engine",
        "src_data_replica_idx": 0,
        "src_parallelism": 1,
        "dst_tp_size": 1,
        "dst_dcp_size": 1,
    }
    blocks = KVCacheBlocks(([KVCacheBlock(10), KVCacheBlock(11)],))
    consumer.update_state_after_alloc(req, blocks, num_external_tokens=0)
    meta = consumer.build_connector_meta()
    assert "decode-req" in meta.reqs_to_load
    assert meta.reqs_to_load["decode-req"].release_only is True
    assert meta.reqs_to_load["decode-req"].source_req_id == "prefill-req"


def test_raiden_qwen35_admission_supports_pure_fa_moe_without_gdn(monkeypatch):
    """Pure-FA MoE models (Qwen3-30B-A3B, OLMoE) have no Mamba/GDN groups and
    must not fail calling _gdn_head_geometry() under TPU_RAIDEN_QWEN35_ADMISSION."""
    monkeypatch.setenv("TPU_RAIDEN_CONTROLLER_ADDRESS", "127.0.0.1:27000")
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "1")
    fa_spec = FullAttentionSpec(
        block_size=128, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.self_attn"], fa_spec)],
    )
    cfg = MagicMock()
    cfg.speculative_config = None
    cfg.additional_config = {}
    cfg.kv_transfer_config.kv_role = "kv_producer"
    cfg.kv_transfer_config.is_kv_producer = True
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    cfg.model_config.hf_config = SimpleNamespace(
        num_key_value_heads=4, num_hidden_layers=1
    )
    cfg.model_config.hf_text_config = cfg.model_config.hf_config
    cfg.model_config.architecture = "Qwen3MoeForCausalLM"
    cfg.parallel_config.data_parallel_rank = 0
    cfg.parallel_config.data_parallel_size = 4
    cfg.parallel_config.tensor_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.cp_kv_cache_interleave_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.cache_config.block_size = 128
    cfg.cache_config.cache_dtype = "auto"

    mod = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"
    with (
        patch(f"{mod}.get_tensor_model_parallel_rank", return_value=0),
        patch(f"{mod}.get_tensor_model_parallel_world_size", return_value=1),
        patch(f"{mod}.dist_utils.get_kv_transfer_port", return_value=9100),
    ):
        worker = TPURaidenConnectorWorker(cfg)
    worker.is_producer = True
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.dp_rank = 0
    worker.dp_size = 4
    fake_fa_tensor = torch.empty((64, 128, 2, 4, 128), dtype=torch.bfloat16)
    worker.named_kv_caches = {"model.layers.0.self_attn": fake_fa_tensor}

    runner = SimpleNamespace(
        kv_cache_config=kv_cache_config,
        kv_cache_raw_tensors=[fake_fa_tensor],
        bm_pool_layout=None,
        drafter=None,
    )
    captured: dict[str, Any] = {}

    def _fake_build_manifest(**kwargs):
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            pools=[SimpleNamespace(name="fa_0")],
            storages=[],
            binding="direct",
            tag_counts=lambda: {"fa": 1},
            geometry_by_tag=lambda: {},
            pools_of_class=lambda tag: [SimpleNamespace(name="fa_0")] if tag == "fa" else [],
        )

    with (
        patch.object(
            worker,
            "_gdn_head_geometry",
            side_effect=AssertionError("pure-FA must not call _gdn_head_geometry"),
        ),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.tpu_connector._raiden_seq_on_lane_layout",
            return_value=False,
        ),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest.build_qwen35_pool_manifest",
            side_effect=_fake_build_manifest,
        ),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest.verify_storage_binding",
            return_value=[],
        ),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest.materialize_storages",
        ),
        patch.object(
            worker, "_construct_raiden_transfer_engine", return_value=MagicMock()
        ),
        patch.object(worker, "_register_raiden_pools", return_value={}),
        patch.object(
            worker, "_register_raiden_stage3_work_unit", return_value={"ok": True}
        ) as mock_reg,
    ):
        worker._admit_raiden_hybrid_kv_cache(runner)

    assert mock_reg.called
    gdn_geom = captured["kwargs"]["gdn_geometry"]
    assert (gdn_geom.local_key_heads, gdn_geom.local_value_heads) == (0, 0)
    assert captured["kwargs"]["mamba_group_ordinal_by_layer"] is None


# ---------------------------------------------------------------------------
# 3. Real Scheduler / AsyncScheduler + AuxOutputWorkerConnector 1P1D harness
# ---------------------------------------------------------------------------


class _FakePDConnector(KVConnectorBase_V1, SupportsHMA):
    """Minimal real-vLLM-scheduler-compatible P/D KV connector for R3 tests."""

    def __init__(
        self,
        *,
        is_producer: bool,
        p_side_truncate: bool = False,
        async_load: bool = True,
        fail_load_req_ids: set[str] | None = None,
        pending_completion: bool = False,
    ) -> None:
        self.is_producer = is_producer
        self._kv_transfer_config = SimpleNamespace(is_kv_producer=is_producer)
        self._kv_cache_config = SimpleNamespace(prefix_cacheable_group_ids=(0,))
        self.p_side_truncate = p_side_truncate
        self.async_load = async_load
        self.fail_load_req_ids = set(fail_load_req_ids or ())
        self.pending_completion = pending_completion
        self.external_hits: dict[str, int] = {}
        self.released_reqs: list[str] = []
        self._pending_loads: list[str] = []

    def on_new_request(self, request: Request) -> None:
        if (
            self.is_producer
            and self.p_side_truncate
            and request.num_prompt_tokens > 1
            and isinstance(request.kv_transfer_params, dict)
            and request.kv_transfer_params.get("do_remote_decode")
            and not request.kv_transfer_params.get("_p_side_truncated")
        ):
            dropped = request.prompt_token_ids.pop()
            request._all_token_ids.pop()
            request.num_prompt_tokens -= 1
            request.kv_transfer_params["_p_side_truncated"] = True
            request.kv_transfer_params["_p_side_next_prompt_token_id"] = dropped

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if self.is_producer:
            return 0, False
        params = request.kv_transfer_params
        if not isinstance(params, dict) or params.get("_remote_kv_processed"):
            return 0, False
        transfer_tokens = int(params.get("num_tokens", 0))
        count = max(min(transfer_tokens, request.num_prompt_tokens - 1) - num_computed_tokens, 0)
        return count, bool(count > 0 and self.async_load)

    def update_state_after_alloc(
        self, request: Request, blocks: Any, num_external_tokens: int
    ) -> None:
        if self.is_producer:
            return
        params = request.kv_transfer_params
        if not isinstance(params, dict) or params.get("_remote_kv_processed"):
            return
        self.external_hits[request.request_id] = num_external_tokens
        params["_remote_kv_processed"] = True
        if num_external_tokens <= 0:
            self.released_reqs.append(request.request_id)
        elif self.async_load:
            self._pending_loads.append(request.request_id)

    def pop_async_load_results(self) -> tuple[set[str], set[str]]:
        done, failed = set(), set()
        while self._pending_loads:
            rid = self._pending_loads.pop(0)
            if rid in self.fail_load_req_ids:
                failed.add(rid)
            else:
                done.add(rid)
        return done, failed

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        return KVConnectorMetadata()

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self.is_producer:
            return False, None
        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            return False, None
        computed = int(request.num_computed_tokens)
        p_trunc = isinstance(request.kv_transfer_params, dict) and bool(
            request.kv_transfer_params.get("_p_side_truncated")
        )
        num_tokens = (
            min(computed, request.num_prompt_tokens)
            if p_trunc
            else min(computed, request.num_prompt_tokens - 1)
        )
        if num_tokens <= 0:
            return False, {}
        params: dict[str, Any] = {
            "req_id": request.request_id,
            "uuid": 42,
            "num_tokens": num_tokens,
            "src_controller_address": "127.0.0.1:27000",
        }
        if self.pending_completion:
            params["kv_transfer_pending"] = True
        return True, params

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        return None

    def wait_for_layer_load(self, layer_name: str) -> None:
        return None

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
        return None

    def wait_for_save(self) -> None:
        return None


class _MockEngine:
    """Drives a real vLLM Scheduler/AsyncScheduler + real AuxOutputWorkerConnector."""

    def __init__(
        self,
        monkeypatch,
        tiny_model: str,
        scheduler_cls: type[Scheduler],
        *,
        kv_role: str | None = None,
        connector_name: str = "TPURaidenConnector",
        enable_prefix_caching: bool = True,
        max_num_batched_tokens: int = MAX_MODEL_LEN,
        p_side_truncate: bool = False,
        async_load: bool = True,
        fail_load_req_ids: set[str] | None = None,
        pending_completion: bool = False,
    ) -> None:
        model_config = ModelConfig(
            model=tiny_model,
            tokenizer=tiny_model,
            dtype="float16",
            skip_tokenizer_init=True,
        )
        scheduler_config = SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=MAX_MODEL_LEN,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            disable_hybrid_kv_cache_manager=True,
            watermark=0.0,
            async_scheduling=scheduler_cls is AsyncScheduler,
        )
        cache_config = CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=enable_prefix_caching,
        )
        cache_config.num_gpu_blocks = 64
        kv_transfer_config = (
            KVTransferConfig(
                kv_connector=connector_name,
                kv_role=kv_role,
                kv_load_failure_policy="recompute",
            )
            if kv_role is not None
            else None
        )
        vllm_config = VllmConfig(
            model_config=model_config,
            scheduler_config=scheduler_config,
            cache_config=cache_config,
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )
        vllm_config.kv_transfer_config = kv_transfer_config
        vllm_config.aux_output_config.enable_return_routed_experts = True
        register_all_kvcache_specs(vllm_config)
        kv_cache_config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["layer"],
                    FullAttentionSpec(
                        block_size=BLOCK_SIZE,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ],
        )
        self.connector: _FakePDConnector | None = None
        if kv_role is not None:
            self.connector = _FakePDConnector(
                is_producer=(kv_role == "kv_producer"),
                p_side_truncate=p_side_truncate,
                async_load=async_load,
                fail_load_req_ids=fail_load_req_ids,
                pending_completion=pending_completion,
            )

        with patch(
            "vllm.v1.core.sched.scheduler.KVConnectorFactory.create_connector",
            side_effect=lambda *a, **kw: self.connector,
        ):
            self.scheduler = scheduler_cls(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                block_size=BLOCK_SIZE,
                log_stats=False,
                structured_output_manager=StructuredOutputManager(vllm_config),
            )
        if pending_completion:
            self.producer_completion = _ProducerCompletion(self.scheduler)
        else:
            self.producer_completion = None
        self.capturer = make_capturer()
        self.model = make_moe_model()
        self.worker_aux = make_vllm_connector(monkeypatch, self.capturer, self.model)
        self.hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
        self.max_in_flight = 2 if scheduler_cls is AsyncScheduler else 1

    def close(self) -> None:
        self.worker_aux.close()

    def run_request(
        self,
        req_id: str,
        prompt: list[int],
        *,
        max_tokens: int,
        seed: int = 1,
        prompt_start: int = 0,
        kv_transfer_params: dict[str, Any] | None = None,
        complete_send_after_finish: bool = False,
    ) -> dict[str, Any]:
        sp = SamplingParams(
            ignore_eos=True,
            max_tokens=max_tokens,
            routed_experts_prompt_start=prompt_start,
        )
        sp.update_from_generation_config({}, EOS_TOKEN_ID)
        req = Request(
            req_id,
            list(prompt),
            sp,
            None,
            block_hasher=self.hasher,
        )
        if kv_transfer_params is not None:
            req.kv_transfer_params = dict(kv_transfer_params)
        if self.connector is not None:
            self.connector.on_new_request(req)
            # Recompute hashes if P-side truncation shortened the prompt.
            req.block_hashes.clear()
            req.update_block_hashes()
        self.scheduler.add_request(req)

        # Keep full deterministic token sequence (prompt + generated) so worker
        # forward produces the exact known row for every position, even when
        # async scheduling overlaps two steps.
        full_tokens = list(req.prompt_token_ids)
        for j in range(max_tokens + 4):
            full_tokens.append(_next_token(seed, len(req.prompt_token_ids) + j))

        in_flight: deque[dict[str, Any]] = deque()
        out_tokens: list[int] = []
        r3_chunks: list[np.ndarray] = []
        final_kv_params: dict[str, Any] | None = None
        first_kv_params: dict[str, Any] | None = None
        req_device_pos: dict[str, int] = {}

        for _ in range(MAX_MODEL_LEN * 2):
            if not (self.scheduler.has_unfinished_requests() or in_flight):
                break
            if self.scheduler.has_unfinished_requests():
                sched_out = self.scheduler.schedule()
                self.worker_aux.begin_step(sched_out.aux_output_connector_metadata)

                # Resolve starts per scheduled request from SchedulerOutput.
                starts: dict[str, int] = {}
                for nr in sched_out.scheduled_new_reqs:
                    starts[nr.req_id] = int(nr.num_computed_tokens)
                cached = sched_out.scheduled_cached_reqs
                for idx, rid in enumerate(cached.req_ids):
                    starts[rid] = int(cached.num_computed_tokens[idx])

                rids = list(sched_out.num_scheduled_tokens.keys())
                sampled_by_req: dict[str, list[int]] = {}
                pending_aux = None
                snapshot = None
                if rids:
                    total_rows = sum(sched_out.num_scheduled_tokens[r] for r in rids)
                    bucket = next(b for b in TOKEN_PADDINGS if b >= total_rows)
                    ids = np.full((bucket, *ROW_SHAPE), PADDING, dtype=np.int32)
                    row = 0
                    for rid in rids:
                        start = starts[rid]
                        n = int(sched_out.num_scheduled_tokens[rid])
                        for i in range(n):
                            ids[row + i] = _known_row(full_tokens[: start + i + 1])
                        row += n
                        end = start + n
                        req_device_pos[rid] = end
                        if end >= req.num_prompt_tokens:
                            sampled_by_req[rid] = [full_tokens[end]]
                        else:
                            sampled_by_req[rid] = []
                    model_forward(self.model, torch.from_numpy(ids))
                    self.capturer.take_forward(bucket, total_rows)
                    batch = SimpleNamespace(
                        req_ids=rids,
                        query_start_loc_np=np.cumsum(
                            [0, *(int(sched_out.num_scheduled_tokens[r]) for r in rids)]
                        ),
                        num_computed_tokens_np=np.array([starts[r] for r in rids]),
                    )
                    pending_aux = self.worker_aux.prepare_output(batch)
                    snapshot = self.capturer.take_snapshot()

                done_recv, failed_recv = (
                    self.connector.pop_async_load_results()
                    if self.connector is not None
                    else (set(), set())
                )
                in_flight.append(
                    {
                        "sched_out": sched_out,
                        "rids": rids,
                        "sampled": sampled_by_req,
                        "pending_aux": pending_aux,
                        "snapshot": snapshot,
                        "done_recv": done_recv,
                        "failed_recv": failed_recv,
                    }
                )

            if len(in_flight) == self.max_in_flight or not self.scheduler.has_unfinished_requests():
                step = in_flight.popleft()
                aux_out = None
                if step["pending_aux"] is not None:
                    step["snapshot"].wait()
                    num_sampled = np.array(
                        [len(step["sampled"][r]) for r in step["rids"]], dtype=np.int64
                    )
                    num_rejected = np.zeros(len(step["rids"]), dtype=np.int64)
                    step["pending_aux"].enqueue_cpu_copy(num_sampled, num_rejected)
                    aux_out = step["pending_aux"].process_output()
                kv_out = None
                if step["done_recv"] or step["failed_recv"]:
                    kv_out = KVConnectorOutput(
                        finished_recving=step["done_recv"],
                        invalid_block_ids=set(),
                    )
                    if step["failed_recv"]:
                        # Signal load failure through the vLLM KVConnectorOutput path.
                        kv_out.finished_recving = set()
                        kv_out.failed_recving = step["failed_recv"]
                        # In vLLM v0.33.0 failed loads use invalid_block_ids on
                        # finished_recving or explicit failure handling; simulate
                        # exact scheduler reload by resetting via invalid_block_ids.
                        req_blocks = self.scheduler.kv_cache_manager.get_blocks(req_id)
                        kv_out.invalid_block_ids = {
                            b.block_id for b in req_blocks.blocks[0]
                        }
                        kv_out.finished_recving = step["failed_recv"]

                mro = ModelRunnerOutput(
                    req_ids=step["rids"],
                    req_id_to_index={r: i for i, r in enumerate(step["rids"])},
                    sampled_token_ids=[step["sampled"][r] for r in step["rids"]],
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                    kv_connector_output=kv_out,
                    aux_output_connector_output=aux_out,
                )
                engine_outs = self.scheduler.update_from_output(step["sched_out"], mro)
                for batch_out in engine_outs.values():
                    for out in batch_out.outputs:
                        if out.request_id != req_id:
                            continue
                        out_tokens.extend(out.new_token_ids)
                        if out.routed_experts is not None:
                            r3_chunks.append(out.routed_experts.copy())
                        if out.kv_transfer_params is not None:
                            if first_kv_params is None:
                                first_kv_params = dict(out.kv_transfer_params)
                            final_kv_params = dict(out.kv_transfer_params)

                if (
                    complete_send_after_finish
                    and self.producer_completion is not None
                    and req_id in self.producer_completion.pending_responses
                ):
                    empty_sched = self.scheduler.schedule()
                    self.worker_aux.begin_step(empty_sched.aux_output_connector_metadata)
                    send_mro = ModelRunnerOutput(
                        req_ids=[],
                        req_id_to_index={},
                        sampled_token_ids=[],
                        logprobs=None,
                        prompt_logprobs_dict={},
                        pooler_output=[],
                        kv_connector_output=KVConnectorOutput(
                            finished_sending={req_id},
                            kv_connector_worker_meta=MultiKVConnectorWorkerMetadata(
                                metadata=(
                                    RaidenSendResults(
                                        {req_id: RaidenSendOutcome.SUCCESS}
                                    ),
                                    None,
                                )
                            ),
                        ),
                    )
                    done_outs = self.scheduler.update_from_output(empty_sched, send_mro)
                    for batch_out in done_outs.values():
                        for out in batch_out.outputs:
                            if out.request_id == req_id and out.kv_transfer_params:
                                final_kv_params = dict(out.kv_transfer_params)

        # Flush one empty schedule so worker processes terminal events.
        tail_sched = self.scheduler.schedule()
        self.worker_aux.begin_step(tail_sched.aux_output_connector_metadata)

        routed = (
            np.concatenate(r3_chunks, axis=0)
            if r3_chunks
            else np.zeros((0, *ROW_SHAPE), dtype=np.int16)
        )
        return {
            "out_tokens": out_tokens,
            "routed_experts": routed,
            "first_kv_params": first_kv_params,
            "kv_transfer_params": final_kv_params,
            "external_hit": (
                self.connector.external_hits.get(req_id, 0)
                if self.connector is not None
                else 0
            ),
            "released": (
                req_id in self.connector.released_reqs
                if self.connector is not None
                else False
            ),
        }


def _expected_rows(prompt: list[int], out_tokens: list[int], prompt_start: int = 0) -> np.ndarray:
    tokens = prompt + out_tokens
    start = min(prompt_start, len(prompt))
    end = len(tokens) - 1
    if start >= end:
        return np.zeros((0, *ROW_SHAPE), dtype=np.int16)
    return np.stack([_known_row(tokens[: p + 1]) for p in range(start, end)])


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("prompt_len", "max_tokens", "prompt_start", "p_side_truncate", "p_max_tokens"),
    [
        (3, 1, 0, False, 1),       # P < B (B=4), max_tokens=1
        (3, 12, 0, False, 1),      # P < B (B=4), multi-step crossing blocks
        (4, 10, 0, False, 1),      # P == B (mid-block T_xfer=3)
        (5, 10, 0, False, 1),      # P == B + 1 (block-aligned T_xfer=4)
        (9, 1, 0, False, 1),       # P > B (aligned T_xfer=8), max_tokens=1
        (9, 20, 0, False, 1),      # P > B (aligned T_xfer=8), multi-step
        (16, 10, 0, False, 1),     # P == 4*B (mid-block T_xfer=15)
        (17, 10, 0, False, 1),     # P == 4*B + 1 (block-aligned T_xfer=16)
        (27, 18, 0, False, 1),     # P > B (mid-block T_xfer=26)
        (1, 5, 0, False, 1),       # P == 1 (T_xfer=0, Decode local)
        (27, 10, 4, False, 1),     # routed_experts_prompt_start > 0
        (27, 10, 26, False, 1),    # prompt_start == P - 1 (no prefill payload needed)
        (27, 10, 27, False, 1),    # prompt_start == P
        (27, 12, 0, True, 1),      # GDN/SWA P-side prompt truncation (Qwen3.5-35B)
        (27, 12, 0, False, 3),     # Producer max_tokens > 1 multi-step accumulation (Q4)
    ],
)
def test_1p1d_matches_colocated_routed_experts_100_percent(
    monkeypatch,
    tiny_model: str,
    scheduler_cls: type[Scheduler],
    prompt_len: int,
    max_tokens: int,
    prompt_start: int,
    p_side_truncate: bool,
    p_max_tokens: int,
):
    prompt = list(range(1, prompt_len + 1))
    prefill = _MockEngine(
        monkeypatch,
        tiny_model,
        scheduler_cls,
        kv_role="kv_producer",
        p_side_truncate=p_side_truncate,
    )
    decode = _MockEngine(
        monkeypatch,
        tiny_model,
        scheduler_cls,
        kv_role="kv_consumer",
    )
    colocated = _MockEngine(monkeypatch, tiny_model, scheduler_cls, kv_role=None)
    try:
        p_res = prefill.run_request(
            "req-1",
            prompt,
            max_tokens=p_max_tokens,
            seed=7,
            prompt_start=prompt_start,
            kv_transfer_params={"do_remote_decode": True},
        )
        kv_params = p_res["kv_transfer_params"]
        if prompt_len > 1:
            assert isinstance(kv_params, dict)
            assert kv_params["num_tokens"] == prompt_len - 1
            if prompt_start < prompt_len - 1:
                assert PD_ROUTED_EXPERTS_PARAM in kv_params
            else:
                assert PD_ROUTED_EXPERTS_PARAM not in kv_params

        d_res = decode.run_request(
            "req-1",
            prompt,
            max_tokens=max_tokens,
            seed=7,
            prompt_start=prompt_start,
            kv_transfer_params=kv_params,
        )
        c_res = colocated.run_request(
            "req-1",
            prompt,
            max_tokens=max_tokens,
            seed=7,
            prompt_start=prompt_start,
        )

        # Verify remote KV transfer actually occurred (not silent local recompute).
        if prompt_len > 1:
            assert d_res["external_hit"] == prompt_len - 1
        else:
            assert d_res["external_hit"] == 0

        expected = _expected_rows(prompt, c_res["out_tokens"], prompt_start)
        assert d_res["out_tokens"] == c_res["out_tokens"]
        assert d_res["routed_experts"].shape == expected.shape
        assert np.array_equal(d_res["routed_experts"], c_res["routed_experts"])
        assert np.array_equal(d_res["routed_experts"], expected)
    finally:
        prefill.close()
        decode.close()
        colocated.close()


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler], ids=["sync", "async"])
def test_repeat_prompt_after_midblock_decode_has_no_store_error(
    monkeypatch, tiny_model: str, scheduler_cls: type[Scheduler]
):
    """Socrates Q2 regression: repeat prompt after a mid-block 1P1D decode
    (P=18, B=16, max_tokens=20) must never hit rowless blocks or raise
    BlockObjectStoreError on either sync Scheduler or AsyncScheduler."""
    prompt = list(range(1, 19))  # P = 18 -> T_xfer = 17 (mid-block for B=16)
    prefill = _MockEngine(
        monkeypatch, tiny_model, scheduler_cls, kv_role="kv_producer"
    )
    decode = _MockEngine(
        monkeypatch, tiny_model, scheduler_cls, kv_role="kv_consumer"
    )
    try:
        # Request 1: cold P and cold D; Decode populates KV blocks 0, 1, 2
        # where block 0 was remote-only and block 1 started mid-block at 17.
        p1 = prefill.run_request(
            "r1", prompt, max_tokens=1, seed=11, kv_transfer_params={"do_remote_decode": True}
        )
        d1 = decode.run_request(
            "r1", prompt, max_tokens=20, seed=11, kv_transfer_params=p1["kv_transfer_params"]
        )
        assert d1["external_hit"] == 17
        assert np.array_equal(d1["routed_experts"], _expected_rows(prompt, d1["out_tokens"]))

        # Request 2: exact same prompt! P hits warm prefix cache; D has KV
        # blocks resident from r1, which MUST be tagged _rowless so D does NOT
        # attempt to read missing rows from its local BlockObjectStore.
        p2 = prefill.run_request(
            "r2", prompt, max_tokens=1, seed=12, kv_transfer_params={"do_remote_decode": True}
        )
        d2 = decode.run_request(
            "r2", prompt, max_tokens=20, seed=12, kv_transfer_params=p2["kv_transfer_params"]
        )
        assert d2["external_hit"] == 17
        assert np.array_equal(d2["routed_experts"], _expected_rows(prompt, d2["out_tokens"]))

        # Request 3: local-only repeat (no kv_transfer_params) on Decode must
        # also see _rowless blocks and recompute cleanly instead of crashing.
        d3 = decode.run_request("r3", prompt, max_tokens=20, seed=13)
        assert np.array_equal(d3["routed_experts"], _expected_rows(prompt, d3["out_tokens"]))
    finally:
        prefill.close()
        decode.close()


def test_missing_or_corrupt_payload_fails_closed_and_releases(monkeypatch, tiny_model: str):
    prompt = list(range(1, 25))
    prefill = _MockEngine(monkeypatch, tiny_model, Scheduler, kv_role="kv_producer")
    decode = _MockEngine(monkeypatch, tiny_model, Scheduler, kv_role="kv_consumer")
    try:
        p_res = prefill.run_request(
            "r-bad", prompt, max_tokens=1, seed=3, kv_transfer_params={"do_remote_decode": True}
        )
        bad_params = dict(p_res["kv_transfer_params"])
        bad_params[PD_ROUTED_EXPERTS_PARAM] = "v1:0:23:uint8:23,1:CORRUPT!!!"
        d_res = decode.run_request(
            "r-bad", prompt, max_tokens=6, seed=3, kv_transfer_params=bad_params
        )
        assert d_res["external_hit"] == 0
        assert d_res["released"] is True
        assert np.array_equal(d_res["routed_experts"], _expected_rows(prompt, d_res["out_tokens"]))

        missing_params = dict(p_res["kv_transfer_params"])
        missing_params.pop(PD_ROUTED_EXPERTS_PARAM, None)
        d_miss = decode.run_request(
            "r-miss", prompt, max_tokens=6, seed=4, kv_transfer_params=missing_params
        )
        assert d_miss["external_hit"] == 0
        assert d_miss["released"] is True
        assert np.array_equal(
            d_miss["routed_experts"], _expected_rows(prompt, d_miss["out_tokens"])
        )
    finally:
        prefill.close()
        decode.close()


def test_kv_load_failure_falls_back_cleanly_without_duplicate_prefix(
    monkeypatch, tiny_model: str
):
    prompt = list(range(1, 25))
    prefill = _MockEngine(monkeypatch, tiny_model, Scheduler, kv_role="kv_producer")
    decode = _MockEngine(
        monkeypatch,
        tiny_model,
        Scheduler,
        kv_role="kv_consumer",
        fail_load_req_ids={"r-fail"},
    )
    try:
        p_res = prefill.run_request(
            "r-fail", prompt, max_tokens=1, seed=5, kv_transfer_params={"do_remote_decode": True}
        )
        d_res = decode.run_request(
            "r-fail",
            prompt,
            max_tokens=6,
            seed=5,
            kv_transfer_params=p_res["kv_transfer_params"],
        )
        assert d_res["external_hit"] == 23
        assert np.array_equal(d_res["routed_experts"], _expected_rows(prompt, d_res["out_tokens"]))
    finally:
        prefill.close()
        decode.close()


def test_producer_completion_preserves_r3_across_send_barrier(
    monkeypatch, tiny_model: str
):
    """With raiden_pd_send_completion=True, _PdRoutedExpertsProducer must run
    before _ProducerCompletion snapshots kv_transfer_params so pkg1 and pkg2
    both carry _tpu_pd_routed_experts."""
    prompt = list(range(1, 25))
    prefill = _MockEngine(
        monkeypatch,
        tiny_model,
        Scheduler,
        kv_role="kv_producer",
        pending_completion=True,
    )
    try:
        p_res = prefill.run_request(
            "r-comp",
            prompt,
            max_tokens=1,
            seed=9,
            kv_transfer_params={"do_remote_decode": True},
            complete_send_after_finish=True,
        )
        assert p_res["first_kv_params"]["kv_transfer_pending"] is True
        assert PD_ROUTED_EXPERTS_PARAM in p_res["first_kv_params"]
        assert p_res["kv_transfer_params"]["kv_transfer_done"] is True
        assert (
            p_res["kv_transfer_params"][PD_ROUTED_EXPERTS_PARAM]
            == p_res["first_kv_params"][PD_ROUTED_EXPERTS_PARAM]
        )
        decoded = decode_pd_routed_experts(
            p_res["kv_transfer_params"][PD_ROUTED_EXPERTS_PARAM]
        )
        assert decoded is not None
        assert (decoded.token_start, decoded.token_end) == (0, 23)
    finally:
        prefill.close()


def test_tpu_connector_alias_works_identically(monkeypatch, tiny_model: str):
    prompt = list(range(1, 21))
    prefill = _MockEngine(
        monkeypatch,
        tiny_model,
        Scheduler,
        kv_role="kv_producer",
        connector_name="TPUConnector",
    )
    decode = _MockEngine(
        monkeypatch,
        tiny_model,
        Scheduler,
        kv_role="kv_consumer",
        connector_name="TPUConnector",
    )
    try:
        p_res = prefill.run_request(
            "r-alias", prompt, max_tokens=1, seed=21, kv_transfer_params={"do_remote_decode": True}
        )
        assert PD_ROUTED_EXPERTS_PARAM in p_res["kv_transfer_params"]
        d_res = decode.run_request(
            "r-alias",
            prompt,
            max_tokens=8,
            seed=21,
            kv_transfer_params=p_res["kv_transfer_params"],
        )
        assert d_res["external_hit"] == 19
        assert np.array_equal(d_res["routed_experts"], _expected_rows(prompt, d_res["out_tokens"]))
    finally:
        prefill.close()
        decode.close()


def test_midblock_routed_experts_buffer_capture_straddling_spec_decode():
    """RoutedExpertsBuffer mid-block patch handles a request starting mid-block
    at T_xfer=19 (B=16) and straddling the block boundary with spec drafts."""
    block_size = 16
    buf = RoutedExpertsBuffer(
        dtype=np.dtype("int16"),
        shape_per_token=ROW_SHAPE,
        block_size=block_size,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        max_concurrent_batches=2,
    )
    # Start at 19 -> buffer_start = 32. First 13 rows [19..32) skipped.
    rows1 = np.arange(15 * np.prod(ROW_SHAPE), dtype=np.int16).reshape(15, *ROW_SHAPE)
    # Spans [19..34): skips [19..32), captures [32..34) into tail at block_start=32.
    completed1 = buf.capture("req-spec", 19, rows1)
    assert completed1 == []
    # Next step adds [34..48) -> completes full block [32..48).
    rows2 = np.arange(14 * np.prod(ROW_SHAPE), dtype=np.int16).reshape(14, *ROW_SHAPE)
    completed2 = buf.capture("req-spec", 34, rows2)
    assert len(completed2) == 1
    assert completed2[0][0] == 32
    assert np.array_equal(completed2[0][1][:2], rows1[13:])
    assert np.array_equal(completed2[0][1][2:], rows2)
    buf.release_block(completed2[0][1])
    buf.discard("req-spec")


def test_oob_routed_experts_roundtrip_and_handle_size(monkeypatch):
    from vllm_torchtpu.core.raiden_pd_routed_experts import (
        decode_pd_routed_experts,
        encode_pd_routed_experts_oob,
    )

    monkeypatch.setenv("TPU_RAIDEN_ADVERTISE_HOST", "127.0.0.1")
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 128, size=(129, 48, 8), dtype=np.uint8)
    handle = encode_pd_routed_experts_oob(16, rows)
    assert handle.startswith("v2oob:127.0.0.1:")
    assert len(handle) < 128
    decoded = decode_pd_routed_experts(handle)
    assert decoded is not None
    assert decoded.token_start == 16
    assert decoded.token_end == 16 + 129
    assert np.array_equal(decoded.resolve(), rows)
    # Single-fetch pop semantics: second fetch fails closed (returns None).
    assert decode_pd_routed_experts(handle) is None

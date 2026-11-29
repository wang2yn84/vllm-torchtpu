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
"""Preserves MoE routed experts (R3) across Raiden Stage-3 P/D disaggregation.

In vLLM + TPURaidenConnector 1P1D serving:
  1. Prefill (kv_producer) runs prompt tokens [0, P) (or [0, P - 1) under
     GDN/SWA P-side prompt truncation), transfers KV for [0, T_xfer) where
     T_xfer <= P - 1, and returns `kv_transfer_params` to the proxy/router.
  2. Decode (kv_consumer) loads KV for [0, T_xfer) via Raiden, computes the
     final prompt token P - 1 (producing output token 0) locally, and decodes
     subsequent tokens.

Without P->D routed-experts handoff, `AuxOutputSchedulerConnector.cap_external_hit`
cancels the entire remote KV load (forcing full local prefill on Decode), and
in vLLM v0.33.0 mid-block decode starts crash `RoutedExpertsBuffer.capture` and
leave remote-KV blocks untagged as rowless.

This module bridges the producer and consumer cleanly at the engine boundary:
  - Producer: encodes prefill routed experts covering [S_eff, T_xfer) into a
    single flat ASCII string key `_tpu_pd_routed_experts` inside
    `kv_transfer_params` (transparent to both `toy_proxy_server.py` and
    `vllm-router`).
  - Consumer: accepts the remote KV hit in `cap_external_hit` iff the decoded
    prefill rows cover [S, num_hit) (fail-closed otherwise), tracks remote and
    mid-block blocks in `_rowless` (sync & async safe), aligns worker
    `emit_start` and mid-block `RoutedExpertsBuffer.capture`, and prepends the
    prefill rows to Decode's first emitted routed-experts chunk so the client
    receives 100% of tokens [S, P + M - 1) identically to colocated serving.
"""

from __future__ import annotations

import base64
import dataclasses
import math
import time
import zlib
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from functools import wraps
from itertools import islice
from typing import Any

import numpy as np

from vllm_torchtpu.distributed.kv_transfer.connector_names import (
    RAIDEN_PD_CONNECTOR_NAMES,
    kv_connector_names,
)
from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Single flat string key inside `kv_transfer_params` so proxies and Rust
# `vllm-router` forward it verbatim without nested-object handling.
PD_ROUTED_EXPERTS_PARAM = "_tpu_pd_routed_experts"
_WIRE_VERSION = "v1"
_ALLOWED_DTYPES = frozenset({"uint8", "uint16", "int16", "int32"})


@dataclass(frozen=True, slots=True)
class PrefillRoutedExperts:
    """Decoded prefill routed-experts slice covering [token_start, token_end)."""

    token_start: int
    token_end: int
    rows: np.ndarray


def encode_pd_routed_experts(token_start: int, rows: np.ndarray) -> str:
    """Serialize prefill routed-experts rows into a compact flat ASCII string."""
    arr = np.ascontiguousarray(rows)
    dtype_name = arr.dtype.name
    if dtype_name not in _ALLOWED_DTYPES:
        raise ValueError(f"Unsupported routed_experts dtype: {dtype_name!r}")
    if token_start < 0:
        raise ValueError(f"token_start must be non-negative, got {token_start}")
    if arr.ndim < 1:
        raise ValueError(f"routed_experts must have at least 1 dim, got {arr.shape}")
    token_end = token_start + int(arr.shape[0])
    shape_csv = ",".join(str(int(d)) for d in arr.shape)
    compressed = zlib.compress(arr.tobytes(order="C"), level=1)
    payload_b64 = base64.b64encode(compressed).decode("ascii")
    return f"{_WIRE_VERSION}:{token_start}:{token_end}:{dtype_name}:{shape_csv}:{payload_b64}"


def decode_pd_routed_experts(raw: Any) -> PrefillRoutedExperts | None:
    """Decode and strictly validate a serialized prefill routed-experts payload.

    Returns None on any malformed input so consumers fail closed.
    """
    if not isinstance(raw, str):
        return None
    parts = raw.split(":", 5)
    if len(parts) != 6 or parts[0] != _WIRE_VERSION:
        logger.warning("Ignoring malformed %s payload (bad header)", PD_ROUTED_EXPERTS_PARAM)
        return None
    _, start_s, end_s, dtype_name, shape_csv, payload_b64 = parts
    if dtype_name not in _ALLOWED_DTYPES:
        logger.warning(
            "Ignoring %s payload with unsupported dtype %r",
            PD_ROUTED_EXPERTS_PARAM,
            dtype_name,
        )
        return None
    try:
        token_start = int(start_s)
        token_end = int(end_s)
        shape = tuple(int(d) for d in shape_csv.split(",") if d != "")
        if (
            token_start < 0
            or token_end < token_start
            or not shape
            or any(d < 0 for d in shape)
            or shape[0] != token_end - token_start
        ):
            raise ValueError("invalid token range or shape")
        raw_bytes = zlib.decompress(base64.b64decode(payload_b64.encode("ascii"), validate=True))
        dtype = np.dtype(dtype_name)
        expected_nbytes = math.prod(shape) * dtype.itemsize
        if len(raw_bytes) != expected_nbytes:
            raise ValueError(
                f"byte length mismatch: got {len(raw_bytes)}, expected {expected_nbytes}"
            )
        rows = np.frombuffer(raw_bytes, dtype=dtype).reshape(shape).copy()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ignoring invalid %s payload: %s", PD_ROUTED_EXPERTS_PARAM, exc)
        return None
    return PrefillRoutedExperts(token_start=token_start, token_end=token_end, rows=rows)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _round_up(a: int, b: int) -> int:
    return _cdiv(a, b) * b


def _req_prompt_start(request: Any) -> int:
    sampling_params = getattr(request, "sampling_params", None)
    if sampling_params is None:
        return 0
    return min(
        int(getattr(sampling_params, "routed_experts_prompt_start", 0)),
        int(request.num_prompt_tokens),
    )


def _is_raiden_pd_config(vllm_config: Any) -> bool:
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    if kv_cfg is None:
        return False
    names = kv_connector_names(kv_cfg)
    return bool(names) and all(name in RAIDEN_PD_CONNECTOR_NAMES for name in names)


class _PdRoutedExpertsProducer:
    """Attaches prefill routed experts to producer `kv_transfer_params` on finish."""

    def __init__(self, scheduler: Any) -> None:
        self.original_update = scheduler.update_from_output
        self.original_finish = scheduler.finish_requests
        # req_id -> (first_token_start, list of emitted routed_experts chunks)
        self._accumulated: dict[str, tuple[int, list[np.ndarray]]] = {}
        scheduler.update_from_output = self.update_from_output
        scheduler.finish_requests = self.finish_requests

    def update_from_output(self, scheduler_output: Any, model_runner_output: Any):
        aux_outputs = getattr(model_runner_output, "aux_output_connector_output", None)
        worker_starts: dict[str, int] = {}
        if isinstance(aux_outputs, dict):
            for req_id, aux_req_out in aux_outputs.items():
                worker_starts[req_id] = int(aux_req_out.token_start)

        outputs = self.original_update(scheduler_output, model_runner_output)
        for batch in outputs.values():
            for output in batch.outputs:
                req_id = output.request_id
                if output.routed_experts is not None:
                    entry = self._accumulated.get(req_id)
                    if entry is None:
                        first_start = worker_starts.get(req_id, 0)
                        self._accumulated[req_id] = (first_start, [output.routed_experts])
                    else:
                        entry[1].append(output.routed_experts)

                if output.finish_reason is not None:
                    entry = self._accumulated.pop(req_id, None)
                    params = output.kv_transfer_params
                    if not isinstance(params, dict):
                        continue
                    num_tokens = params.get("num_tokens")
                    if not isinstance(num_tokens, int) or num_tokens <= 0:
                        continue
                    if entry is None:
                        continue
                    first_start, chunks = entry
                    if first_start >= num_tokens:
                        # Caller requested routed_experts starting at/after
                        # the transferred KV boundary; Decode computes all
                        # requested positions locally.
                        continue
                    full_rows = (
                        chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
                    )
                    needed = num_tokens - first_start
                    if len(full_rows) < needed:
                        raise RuntimeError(
                            "Producer routed_experts shorter than KV transfer extent: "
                            f"req_id={req_id}, first_start={first_start}, "
                            f"num_tokens={num_tokens}, captured_rows={len(full_rows)}"
                        )
                    t_enc = time.perf_counter()
                    params[PD_ROUTED_EXPERTS_PARAM] = encode_pd_routed_experts(
                        first_start, full_rows[:needed]
                    )
                    if tpu_envs.TPU_PD_R3_TIMING_LOG:
                        logger.info(
                            "[pd-r3-timing] encode req_id=%s rows=%d raw_bytes=%d "
                            "wire_bytes=%d chunks=%d ms=%.3f",
                            req_id,
                            needed,
                            int(full_rows[:needed].nbytes),
                            len(params[PD_ROUTED_EXPERTS_PARAM]),
                            len(chunks),
                            (time.perf_counter() - t_enc) * 1000.0,
                        )
        return outputs

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: Any
    ):
        if request_ids is None:
            self._accumulated.clear()
        else:
            ids = (request_ids,) if isinstance(request_ids, str) else tuple(request_ids)
            for req_id in ids:
                self._accumulated.pop(req_id, None)
        return self.original_finish(request_ids, finished_status)


def _patch_scheduler_producer() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    if Scheduler.__dict__.get("_tpu_pd_routed_experts_patch", False):
        return
    original_init = Scheduler.__init__

    @wraps(original_init)
    def init(self, vllm_config, *args, **kwargs):
        original_init(self, vllm_config, *args, **kwargs)
        if (
            self.aux_output_connector is not None
            and self.connector is not None
            and _is_raiden_pd_config(vllm_config)
            and bool(vllm_config.kv_transfer_config.is_kv_producer)
        ):
            _PdRoutedExpertsProducer(self)
            logger.info(
                "Enabled Raiden P/D routed-experts producer handoff on %s",
                type(self).__name__,
            )

    Scheduler.__init__ = init
    Scheduler._tpu_pd_routed_experts_patch = True


def _patch_aux_output_scheduler_connector() -> None:
    from vllm.distributed.aux_output_connector.connector import (
        AuxOutputSchedulerConnector,
    )
    from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

    if getattr(AuxOutputSchedulerConnector, "_tpu_pd_routed_experts_patch", False):
        return

    original_build_meta = AuxOutputSchedulerConnector.build_connector_meta
    original_take_output = AuxOutputSchedulerConnector.take_output
    original_reset = AuxOutputSchedulerConnector.reset

    def _rowless(self: Any) -> dict[Any, Any]:
        d = self.__dict__.get("_rowless")
        if d is None:
            d = {}
            self._rowless = d
        return d

    def _computed_from(self: Any) -> dict[str, int]:
        d = self.__dict__.get("_computed_from")
        if d is None:
            d = {}
            self._computed_from = d
        return d

    def _pd_prefill_r3(self: Any) -> dict[str, PrefillRoutedExperts]:
        d = self.__dict__.get("_tpu_pd_prefill_r3")
        if d is None:
            d = {}
            self._tpu_pd_prefill_r3 = d
        return d

    def max_cache_hit(self: Any, request: Any) -> int:
        rowless = _rowless(self)
        num_blocks = 0
        for block, keys in self._kv_blocks(request.block_hashes):
            if block in self._kv_cached:
                self._kv_cached.move_to_end(block)
            elif block in rowless or not self._gpu_cached(keys[-1]):
                break
            num_blocks += 1
        num_hit = max(num_blocks * self._block_size, _req_prompt_start(request))
        return min(num_hit, request.num_tokens - 1)

    def _mark_external_rowless(
        self: Any, request: Any, num_local: int, num_hit: int
    ) -> None:
        rowless = _rowless(self)
        for block, keys in islice(
            self._kv_blocks(request.block_hashes),
            num_local // self._block_size,
            _cdiv(num_hit, self._block_size),
        ):
            if block not in self._kv_cached:
                rowless[block] = keys[-1]

    def cap_external_hit(
        self: Any, request: Any, num_local: int, num_external: int
    ) -> int:
        if num_external <= 0:
            return 0
        num_hit = num_local + num_external
        # A mid-block external hit leaves a partial block that cannot be
        # materialized from the local block store if Decode requires multiple
        # chunked-prefill steps before sampling. Standard 1P1D always hands off
        # at P - 1 (single token left on Decode) or on a block boundary.
        if (
            num_hit % self._block_size != 0
            and num_hit < request.num_prompt_tokens - 1
        ):
            logger.warning(
                "Rejecting unaligned partial remote KV hit for req_id=%s "
                "(num_hit=%d, block_size=%d, prompt_tokens=%d)",
                request.request_id,
                num_hit,
                self._block_size,
                request.num_prompt_tokens,
            )
            return 0
        req_start = _req_prompt_start(request)
        if num_hit <= req_start:
            _mark_external_rowless(self, request, num_local, num_hit)
            return num_external

        params = getattr(request, "kv_transfer_params", None)
        if isinstance(params, dict) and PD_ROUTED_EXPERTS_PARAM in params:
            t_dec = time.perf_counter()
            pd_r3 = decode_pd_routed_experts(params.get(PD_ROUTED_EXPERTS_PARAM))
            if tpu_envs.TPU_PD_R3_TIMING_LOG:
                calls = self.__dict__.setdefault("_tpu_pd_r3_decode_calls", {})
                calls[request.request_id] = calls.get(request.request_id, 0) + 1
                raw_param = params.get(PD_ROUTED_EXPERTS_PARAM)
                logger.info(
                    "[pd-r3-timing] decode req_id=%s call=%d wire_bytes=%d ms=%.3f",
                    request.request_id,
                    calls[request.request_id],
                    len(raw_param) if isinstance(raw_param, str) else -1,
                    (time.perf_counter() - t_dec) * 1000.0,
                )
            if (
                pd_r3 is not None
                and pd_r3.token_start <= req_start
                and pd_r3.token_end >= num_hit
            ):
                _mark_external_rowless(self, request, num_local, num_hit)
                _pd_prefill_r3(self)[request.request_id] = pd_r3
                return num_external
            logger.warning(
                "Rejecting remote KV hit for req_id=%s: %s does not cover "
                "[%d, %d); falling back to local prefill",
                request.request_id,
                PD_ROUTED_EXPERTS_PARAM,
                req_start,
                num_hit,
            )
            return 0

        if num_hit % self._block_size == 0 and num_hit <= self.max_cache_hit(request):
            return num_external
        return 0

    def request_loading(self: Any, request: Any, num_tokens: int) -> None:
        blocks = islice(
            self._kv_blocks(request.block_hashes),
            _cdiv(num_tokens, self._block_size),
        )
        self._loading[request.request_id] = {block for block, _ in blocks}

    @wraps(original_build_meta)
    def build_connector_meta(self: Any, scheduler_output: Any, requests: dict[str, Any]):
        computed_from = _computed_from(self)
        for request_id in scheduler_output.num_scheduled_tokens:
            computed_from.setdefault(
                request_id, int(requests[request_id].num_computed_tokens)
            )
        metadata = original_build_meta(self, scheduler_output, requests)
        pd_map = _pd_prefill_r3(self)
        if pd_map:
            for request_id, emit_start in list(metadata.requests.items()):
                pd_r3 = pd_map.get(request_id)
                if pd_r3 is None:
                    continue
                request = requests[request_id]
                if request.num_output_tokens:
                    continue
                cf = computed_from.get(request_id, 0)
                req_start = _req_prompt_start(request)
                if (
                    cf > req_start
                    and pd_r3.token_start <= req_start
                    and pd_r3.token_end >= cf
                ):
                    metadata.requests[request_id] = max(emit_start, cf)
        return metadata

    @wraps(original_take_output)
    def take_output(self: Any, request: Any, output: Any):
        request_id = request.request_id
        cf = _computed_from(self).get(request_id, 0)
        index, offset = divmod(cf, self._block_size)
        if offset:
            # Mark any mid-block where this engine started computing as rowless
            # unconditionally (do not gate on `_sent_hash_counts <= last`, which
            # is already False under synchronous Scheduler because `schedule()`
            # hashes and sends the block before `take_output()` runs).
            last = (index + 1) * (self._block_size // self._hash_block_size) - 1
            if last < len(request.block_hashes):
                block_hash = request.block_hashes[last]
                block = maybe_convert_block_hash(block_hash)
                if block not in self._kv_cached:
                    _rowless(self)[block] = block_hash

        rows = original_take_output(self, request, output)
        if rows is None:
            return None
        pd_r3 = _pd_prefill_r3(self).pop(request_id, None)
        if pd_r3 is None:
            return rows
        req_start = _req_prompt_start(request)
        if cf <= req_start:
            # Remote KV load fell back to local prefill (or caller omitted the
            # transferred prefix): Decode already produced [req_start, ...).
            return rows
        lo = req_start - pd_r3.token_start
        hi = cf - pd_r3.token_start
        prefix = pd_r3.rows[lo:hi]
        if len(prefix) != cf - req_start:
            raise RuntimeError(
                "Prefill routed_experts slice mismatch: "
                f"req_id={request_id}, expected={cf - req_start}, got={len(prefix)}"
            )
        if prefix.shape[1:] != rows.shape[1:] or prefix.dtype != rows.dtype:
            raise ValueError(
                "Prefill and decode routed_experts formats differ: "
                f"prefill=({prefix.shape[1:]}, {prefix.dtype}) vs "
                f"decode=({rows.shape[1:]}, {rows.dtype})"
            )
        return np.concatenate((prefix, rows), axis=0)

    def _prune_rowless(self: Any) -> None:
        rowless = _rowless(self)
        if len(rowless) <= self._capacity:
            return
        loading = set().union(*self._loading.values()) if self._loading else set()
        self._rowless = {
            block: block_hash
            for block, block_hash in rowless.items()
            if block in loading or self._gpu_cached(block_hash)
        }

    def request_finished(self: Any, request: Any) -> None:
        request_id = request.request_id
        self._loading.pop(request_id, None)
        _pd_prefill_r3(self).pop(request_id, None)
        if request_id in self._sent_hash_counts:
            self._finished_requests[request_id] = self._take_new_hashes(
                request, request.num_computed_tokens
            )
            del self._sent_hash_counts[request_id]
        cf = _computed_from(self).pop(request_id, request.num_tokens)
        rowless = _rowless(self)
        num_blocks = request.num_computed_tokens // self._block_size
        blocks = islice(self._kv_blocks(request.block_hashes), num_blocks)
        for index, (block, keys) in enumerate(blocks):
            if index * self._block_size >= cf:
                rowless.pop(block, None)
            if (
                block not in self._kv_cached
                and block not in rowless
                and self._gpu_cached(keys[-1])
            ):
                self._kv_cached[block] = keys
                self._retained_hashes.extend(keys)
        _prune_rowless(self)
        self._release_unheld()

    @wraps(original_reset)
    def reset(self: Any) -> None:
        _pd_prefill_r3(self).clear()
        _computed_from(self).clear()
        _rowless(self).clear()
        original_reset(self)

    AuxOutputSchedulerConnector.max_cache_hit = max_cache_hit
    AuxOutputSchedulerConnector.cap_external_hit = cap_external_hit
    AuxOutputSchedulerConnector.request_loading = request_loading
    AuxOutputSchedulerConnector.build_connector_meta = build_connector_meta
    AuxOutputSchedulerConnector.take_output = take_output
    AuxOutputSchedulerConnector.request_finished = request_finished
    AuxOutputSchedulerConnector.reset = reset
    AuxOutputSchedulerConnector._tpu_pd_routed_experts_patch = True


def _patch_routed_experts_buffer_midblock() -> None:
    """Port upstream vLLM's mid-block start skip for vLLM v0.33.0 workers."""
    from vllm.distributed.aux_output_connector.routed_experts import (
        RoutedExpertsBuffer,
    )
    from vllm.distributed.aux_output_connector.worker import _WorkerRequestState

    if any(f.name == "buffer_start" for f in dataclasses.fields(_WorkerRequestState)):
        return
    if getattr(RoutedExpertsBuffer, "_tpu_pd_midblock_patch", False):
        return

    original_capture = RoutedExpertsBuffer.capture
    original_discard = RoutedExpertsBuffer.discard
    original_reset = RoutedExpertsBuffer.reset

    def _buffer_starts(self: Any) -> dict[Hashable, int]:
        d = self.__dict__.get("_tpu_buffer_starts")
        if d is None:
            d = {}
            self._tpu_buffer_starts = d
        return d

    @wraps(original_capture)
    def capture(self: Any, request_id: Hashable, token_start: int, rows: np.ndarray):
        starts = _buffer_starts(self)
        buffer_start = starts.get(request_id)
        if buffer_start is None:
            buffer_start = _round_up(int(token_start), int(self.block_size))
            starts[request_id] = buffer_start
        skip = max(buffer_start - int(token_start), 0)
        if skip >= len(rows):
            return []
        if skip > 0:
            return original_capture(self, request_id, int(token_start) + skip, rows[skip:])
        return original_capture(self, request_id, token_start, rows)

    @wraps(original_discard)
    def discard(self: Any, request_id: Hashable) -> None:
        _buffer_starts(self).pop(request_id, None)
        original_discard(self, request_id)

    @wraps(original_reset)
    def reset(self: Any) -> None:
        _buffer_starts(self).clear()
        original_reset(self)

    RoutedExpertsBuffer.capture = capture
    RoutedExpertsBuffer.discard = discard
    RoutedExpertsBuffer.reset = reset
    RoutedExpertsBuffer._tpu_pd_midblock_patch = True


def patch_pd_routed_experts() -> None:
    """Install all scheduler and worker patches for Raiden P/D routed experts."""
    _patch_scheduler_producer()
    _patch_aux_output_scheduler_connector()
    _patch_routed_experts_buffer_midblock()

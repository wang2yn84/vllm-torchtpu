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
"""Fast, bitwise-exact full and partial/delta in-place HBM weight reload for TPU.

Stock vLLM ``reload_weights`` runs a CUDA-oriented layerwise path that:
  1. Dry-runs every tensor through ``CopyCounter`` + ``inspect.signature.bind``
     on ``meta`` tensors (~1.5 s for an 18,867-tensor MoE checkpoint).
  2. Re-enters ``AutoWeightsLoader`` / ``RoutedExperts.load_weights`` up to
     thousands of times under expert-major shard ordering (~4.1 s).
  3. Runs single-threaded per-expert CPU slicing (~3.1 s) and synchronous
     ``ExpertParamStager.flush`` uploads (~1.7 s).
  4. Breaks partial/delta reloads because global ``_tpu_weight_flipped`` resets
     clear untouched linears, ``materialize_layer`` allocates full zero MoE
     tensors, and ``ExpertParamStager`` leaves unflushed stand-ins or
     uninitialized experts.

This module replaces that path for TPU workers with a cached ``ModelReloadPlan``
built once per model:
  - Maps checkpoint tensor names to live TPU parameters in O(1), independent of
    on-disk shard order (layer-major or expert-major).
  - Skips non-local EP experts before touching mmap pages.
  - Gathers local expert shards in parallel on CPU threads, pipelines async
    ``non_blocking=True`` H2D transfers with batched on-TPU ``transpose`` and
    128-tile padding, and synchronizes in bounded host-memory windows.
  - Supports pre-transposed / fused kernel-layout checkpoints
    (``vllm_torchtpu_format="tpu_kernel_v1"`` or ``is_checkpoint_format=False``)
    for near-roofline H2D bandwidth.
  - Supports partial/delta reloads cleanly: untouched modules keep their live
    weights and ``_tpu_weight_flipped`` state, partial dense shards (e.g.
    ``q_proj`` inside ``qkv_proj``) slice-write directly in ``(k, n)`` layout,
    and partial MoE updates write only dirty expert slots via contiguous range
    copies or batched ``index_copy_`` without rebuilding untouched experts.
  - Routes quantized or custom modules (FP8, MXFP4, NVFP4, MLA ``kv_b_proj``,
    GDN ``conv1d``) safely through a per-module fallback with proper
    ``ExpertParamStager`` flushing and derived-buffer refresh.
"""

from __future__ import annotations

import atexit
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import json
import math
import mmap
import os
import pathlib
import struct
import threading
import time
from typing import Any
import warnings
import zlib

import torch
import torch.nn as nn

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Mirror attribute constants from linear_common.py / expert_placement.py without
# importing vllm_torchtpu.layers.adapter at module import time (keeps this
# module importable in CPU-only environments without torch_tpu).
KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_weight_layout"
WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
EXPERT_ORDER_ATTR = "_tpu_expert_order"

# Optional safetensors __metadata__ tag indicating pre-transposed / fused TPU
# kernel-layout weights (e.g. from RL trainers like Tunix/TorchTitan).
TPU_KERNEL_FORMAT_KEY = "vllm_torchtpu_format"
TPU_KERNEL_FORMAT_V1 = "tpu_kernel_v1"
SPARSE_XOR_FORMAT_V1 = "sparse_xor_v1"
STEP_ID_META_KEY = "vllm_torchtpu_step_id"
BASE_STEP_ID_META_KEY = "vllm_torchtpu_base_step_id"

# Bound peak HBM & host staging memory while keeping async H2D DMA saturated.
# 256 MiB/rank caps reload HBM spike to <= 1.0x single-wave (~3% of 35B weights)
# while fitting an entire MoE layer (w13 + w2 = ~201 MiB @ EP=8) per sync.
# Override via VLLM_TPU_RELOAD_WINDOW_MB (e.g. 2048 for legacy 2 GiB window).
_DEFAULT_WINDOW_BYTES = 256 << 20
_MAX_GATHER_THREADS = 8
# Contiguous-run threshold before switching sparse MoE updates to index_copy_.
_SPARSE_RUN_THRESHOLD = 4


def _resolve_window_bytes(window_bytes: int | None) -> int:
    """Resolve async H2D sync window budget (env VLLM_TPU_RELOAD_WINDOW_MB)."""
    if window_bytes is not None:
        return max(1, int(window_bytes))
    raw = os.environ.get("VLLM_TPU_RELOAD_WINDOW_MB", "").strip()
    if raw:
        try:
            mb = int(raw)
            if mb > 0:
                return mb << 20
        except ValueError:
            pass
    return _DEFAULT_WINDOW_BYTES


def _resolve_arena_bytes() -> int:
    """Resolve optional pre-allocated HBM staging arena size in bytes (0 = off)."""
    raw = os.environ.get("VLLM_TPU_RELOAD_ARENA_MB", "").strip()
    if raw:
        try:
            mb = int(raw)
            if mb > 0:
                return mb << 20
        except ValueError:
            pass
    return 0


class _HbmStagingArena:
    """Pre-allocated flat 1D HBM staging arena for zero-spike sliced H2D copies.

    Slices 256-byte-aligned views from a single reusable device buffer so
    heterogeneous tensor shapes never fragment the device allocator. Flushes
    and resets the cursor whenever a tensor would overflow the arena, and
    releases the buffer in ``release()`` so steady-state KV-cache HBM overhead
    is zero.
    """

    def __init__(
        self,
        device: torch.device,
        arena_bytes: int,
        flush_fn: Callable[[], None],
    ) -> None:
        self.device = device
        self.arena_bytes = max(4096, int(arena_bytes))
        self._flush_fn = flush_fn
        self._buf: torch.Tensor | None = torch.empty(
            (self.arena_bytes,), dtype=torch.uint8, device=device
        )
        self.cursor = 0
        self.flushes = 0
        self.copies = 0

    def copy_into(self, dst_param: nn.Parameter, cpu_src: torch.Tensor) -> None:
        """Copy contiguous ``cpu_src`` into ``dst_param`` via a sliced arena view."""
        nbytes = int(cpu_src.numel()) * int(cpu_src.element_size())
        if nbytes == 0:
            return
        if self._buf is None or nbytes > self.arena_bytes:
            # Oversized single tensor: flush arena first, then direct copy.
            if self.cursor > 0:
                self.flush_and_reset()
            dst_param.data.copy_(cpu_src, non_blocking=True)
            self.copies += 1
            return
        aligned = (nbytes + 255) & ~255
        if self.cursor + aligned > self.arena_bytes:
            self.flush_and_reset()
        slot_u8 = self._buf.narrow(0, self.cursor, nbytes)
        slot_view = slot_u8.view(cpu_src.dtype).view(cpu_src.shape)
        slot_view.copy_(cpu_src, non_blocking=True)
        dst_param.data.copy_(slot_view, non_blocking=True)
        self.cursor += aligned
        self.copies += 1

    def flush_and_reset(self) -> None:
        self._flush_fn()
        self.cursor = 0
        self.flushes += 1

    def release(self) -> None:
        self._buf = None
        self.cursor = 0


def fast_reload_enabled() -> bool:
    """Whether TPU-native fast in-place weight reload is enabled (default True)."""
    return bool(envs.VLLM_TPU_FAST_RELOAD)

_SAFETENSORS_DTYPE_MAP: Mapping[str, str] = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "I16": "int16",
    "U16": "uint16",
    "I32": "int32",
    "I64": "int64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
}

_GATHER_POOL_LOCK = threading.Lock()
_GATHER_POOL: ThreadPoolExecutor | None = None


def _get_gather_pool() -> ThreadPoolExecutor:
    global _GATHER_POOL
    with _GATHER_POOL_LOCK:
        if _GATHER_POOL is None:
            n_threads = max(1, min(_MAX_GATHER_THREADS, os.cpu_count() or 4))
            _GATHER_POOL = ThreadPoolExecutor(
                max_workers=n_threads,
                thread_name_prefix="vtpu-reload",
            )
            atexit.register(_shutdown_gather_pool)
        return _GATHER_POOL


def _shutdown_gather_pool() -> None:
    global _GATHER_POOL
    with _GATHER_POOL_LOCK:
        if _GATHER_POOL is not None:
            _GATHER_POOL.shutdown(wait=False)
            _GATHER_POOL = None


def _sync_device(device: torch.device) -> None:
    if device.type == "cpu":
        return
    accel = getattr(torch, "accelerator", None)
    if accel is not None:
        try:
            accel.synchronize()
            return
        except Exception:
            pass
    if device.type == "tpu":
        from vllm_torchtpu.utils import synchronize_tensors

        synchronize_tensors([], wait=True)


def _torch_dtype_from_st(code: str) -> torch.dtype:
    attr = _SAFETENSORS_DTYPE_MAP.get(code)
    if attr is None:
        raise ValueError(f"Unsupported safetensors dtype code: {code!r}")
    return getattr(torch, attr)


@dataclass
class FastReloadStats:
    """Timing and accounting summary returned by ``reload_weights_tpu``."""

    total_s: float = 0.0
    t_plan_s: float = 0.0
    t_header_s: float = 0.0
    t_cpu_gather_s: float = 0.0
    t_tpu_h2d_xform_s: float = 0.0
    t_sync_s: float = 0.0
    t_fallback_s: float = 0.0
    n_fast_tensors: int = 0
    n_skipped_nonlocal: int = 0
    n_fallback_tensors: int = 0
    n_moe_layers_updated: int = 0
    n_moe_experts_updated: int = 0
    n_dense_params_updated: int = 0
    is_partial: bool = False
    is_kernel_format: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_s": round(self.total_s, 4),
            "t_plan_s": round(self.t_plan_s, 4),
            "t_header_s": round(self.t_header_s, 4),
            "t_cpu_gather_s": round(self.t_cpu_gather_s, 4),
            "t_tpu_h2d_xform_s": round(self.t_tpu_h2d_xform_s, 4),
            "t_sync_s": round(self.t_sync_s, 4),
            "t_fallback_s": round(self.t_fallback_s, 4),
            "n_fast_tensors": self.n_fast_tensors,
            "n_skipped_nonlocal": self.n_skipped_nonlocal,
            "n_fallback_tensors": self.n_fallback_tensors,
            "n_moe_layers_updated": self.n_moe_layers_updated,
            "n_moe_experts_updated": self.n_moe_experts_updated,
            "n_dense_params_updated": self.n_dense_params_updated,
            "is_partial": self.is_partial,
            "is_kernel_format": self.is_kernel_format,
        }


@dataclass(frozen=True)
class _TensorRef:
    """Zero-copy tensor location inside an open mmap safetensors shard."""

    name: str
    file_idx: int
    offset: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int


class MappedSafetensorsReader:
    """Context-managed zero-copy mmap reader for a directory of safetensors.

    Unlike naive ``mmap`` iterators that leave mappings open until GC, exiting
    this context releases all mappings deterministically (retrying once after
    ``gc.collect()`` if any view lingered in a reference cycle).
    """

    def __init__(
        self,
        weights_dir: str,
        *,
        only_files: Sequence[str] | None = None,
        advise_willneed: bool = True,
    ) -> None:
        self.weights_dir = weights_dir
        self.only_files = only_files
        self.advise_willneed = advise_willneed
        self._mmaps: list[mmap.mmap] = []
        self.entries: list[_TensorRef] = []
        self.metadata: dict[str, str] = {}
        self.files: list[str] = []

    @property
    def is_tpu_kernel_format(self) -> bool:
        return self.metadata.get(TPU_KERNEL_FORMAT_KEY) in (
            TPU_KERNEL_FORMAT_V1,
            SPARSE_XOR_FORMAT_V1,
        )

    def __enter__(self) -> MappedSafetensorsReader:
        root = pathlib.Path(self.weights_dir)
        if self.only_files is not None:
            resolved: list[str] = []
            for f in self.only_files:
                p = pathlib.Path(f)
                if not p.is_absolute():
                    p = root / p
                if not p.exists():
                    raise FileNotFoundError(f"Safetensors shard not found: {p}")
                resolved.append(str(p))
            self.files = resolved
        else:
            self.files = sorted(str(p) for p in root.glob("*.safetensors"))

        for fp in self.files:
            with open(fp, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                if size < 8:
                    continue
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if self.advise_willneed:
                try:
                    mm.madvise(mmap.MADV_WILLNEED)
                except (AttributeError, OSError):
                    pass
            f_idx = len(self._mmaps)
            self._mmaps.append(mm)
            (hlen,) = struct.unpack("<Q", mm[:8])
            hdr = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
            meta = hdr.pop("__metadata__", None)
            if isinstance(meta, dict):
                for k, v in meta.items():
                    self.metadata[str(k)] = str(v)
            base = 8 + hlen
            for tname, info in sorted(
                hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]
            ):
                start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                shape = tuple(int(d) for d in info["shape"])
                dtype = _torch_dtype_from_st(str(info["dtype"]))
                self.entries.append(
                    _TensorRef(
                        name=tname,
                        file_idx=f_idx,
                        offset=base + start,
                        shape=shape,
                        dtype=dtype,
                        nbytes=end - start,
                    )
                )
        return self

    def view(self, ref: _TensorRef) -> torch.Tensor:
        """Return a zero-copy CPU tensor view backed by the shard mmap."""
        if ref.nbytes == 0:
            return torch.empty(ref.shape, dtype=ref.dtype)
        mm = self._mmaps[ref.file_idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            flat = torch.frombuffer(
                mm,
                dtype=ref.dtype,
                offset=ref.offset,
                count=math.prod(ref.shape),
            )
        return flat.reshape(ref.shape)

    def raw_bytes(self, ref: _TensorRef) -> memoryview:
        """Return a zero-copy read-only byte memoryview into the shard mmap.

        Callers must release the returned memoryview (e.g. via ``with``) before
        ``close()`` is called so the underlying ``mmap`` unmaps deterministically.
        """
        if ref.nbytes == 0:
            return memoryview(b"")
        mm = self._mmaps[ref.file_idx]
        return memoryview(mm)[ref.offset : ref.offset + ref.nbytes]

    def close(self) -> None:
        if not self._mmaps:
            return
        pending: list[mmap.mmap] = []
        for mm in self._mmaps:
            try:
                mm.close()
            except BufferError:
                pending.append(mm)
        if pending:
            gc.collect()
            for mm in pending:
                try:
                    mm.close()
                except BufferError:
                    logger.warning(
                        "[tpu-fast-reload] Deferred mmap close; an external "
                        "buffer view is still referenced."
                    )
        self._mmaps.clear()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


@contextmanager
def iter_safetensors_dir(
    weights_dir: str,
    *,
    only_files: Sequence[str] | None = None,
) -> Iterator[Iterator[tuple[str, torch.Tensor]]]:
    """Context manager yielding ``(name, cpu_tensor_view)`` and closing mmaps."""
    with MappedSafetensorsReader(weights_dir, only_files=only_files) as reader:

        def _gen() -> Iterator[tuple[str, torch.Tensor]]:
            for ref in reader.entries:
                t = reader.view(ref)
                yield ref.name, t
                del t

        yield _gen()


def _is_unquantized_linear_method(quant_method: Any) -> bool:
    if quant_method is None:
        return True
    cls_name = type(quant_method).__name__
    return cls_name in ("VllmUnquantizedLinearMethod", "UnquantizedLinearMethod")


def _is_unquantized_embedding_method(quant_method: Any) -> bool:
    if quant_method is None:
        return True
    cls_name = type(quant_method).__name__
    return cls_name in (
        "UnquantizedEmbeddingMethod",
        "VllmUnquantizedEmbeddingMethod",
        "VllmUnquantizedLinearMethod",
        "UnquantizedLinearMethod",
    )


def _is_unquantized_moe_method(quant_method: Any) -> bool:
    if quant_method is None:
        return False
    cls_name = type(quant_method).__name__
    return cls_name in ("VllmUnquantizedFusedMoEMethod", "UnquantizedFusedMoEMethod")


def _is_routed_experts(module: nn.Module) -> bool:
    cls_names = {c.__name__ for c in type(module).__mro__}
    return "RoutedExperts" in cls_names or (
        hasattr(module, "w13_weight")
        and hasattr(module, "w2_weight")
        and hasattr(module, "global_num_experts")
        and hasattr(module, "local_num_experts")
    )


def _is_vocab_parallel_embedding(module: nn.Module) -> bool:
    cls_names = {c.__name__ for c in type(module).__mro__}
    return "VocabParallelEmbedding" in cls_names or (
        hasattr(module, "shard_indices")
        and hasattr(module, "org_vocab_size")
        and hasattr(module, "weight")
    )


def _linear_kind(module: nn.Module) -> str | None:
    # Match exact standard linear classes plus TPU-safe subclasses whose weight
    # storage and sharding match the standard loader. Custom interleaved/quantized
    # subclasses (e.g. GdnInterleavedColumnParallelLinear) still route to fallback.
    cls_name = type(module).__name__
    if cls_name == "QKVParallelLinear":
        return "qkv"
    if cls_name == "GdnColumnParallelLinear":
        return "gdn_col"
    if cls_name == "MergedColumnParallelLinear":
        return "merged_col"
    if cls_name == "ColumnParallelLinear":
        return "col"
    if cls_name in ("RowParallelLinear", "TpuRowParallelLinear"):
        return "row"
    if cls_name == "ReplicatedLinear":
        return "replicated"
    return None


@dataclass
class _MoETarget:
    """Fast-reload target for one unquantized TPU ``RoutedExperts`` layer."""

    prefix: str
    module: nn.Module
    w13_weight: nn.Parameter
    w2_weight: nn.Parameter
    w13_bias: nn.Parameter | None
    w2_bias: nn.Parameter | None
    tp_rank: int
    tp_size: int
    global_num_experts: int
    local_num_experts: int
    intermediate_size_per_partition: int
    hidden_size: int
    aligned_half: int
    pad_size: int
    w13_interleave: bool
    global_to_local: dict[int, list[int]] = field(default_factory=dict)

    def refresh_expert_map(self) -> None:
        """Build logical global expert_id -> list of local physical slots."""
        mapping: dict[int, list[int]] = {}
        order = getattr(self.module, EXPERT_ORDER_ATTR, None)

        map_fn = getattr(self.module, "_map_global_expert_id_to_local_expert_id", None)
        if order is not None and map_fn is not None:
            moe_cfg = getattr(self.module, "moe_config", None)
            par_cfg = getattr(moe_cfg, "moe_parallel_config", None)
            ep_size = int(
                getattr(moe_cfg, "ep_size", getattr(par_cfg, "ep_size", 1))
            )
            use_ep = bool(
                getattr(moe_cfg, "use_ep", getattr(par_cfg, "use_ep", False))
            )
            if not use_ep or ep_size <= 1:
                for phys_slot, logical_eid in enumerate(order):
                    if phys_slot < self.local_num_experts:
                        mapping.setdefault(int(logical_eid), []).append(phys_slot)
                self.global_to_local = mapping
                return

        if map_fn is not None:
            for eid in range(self.global_num_experts):
                loc = int(map_fn(eid))
                if 0 <= loc < self.local_num_experts:
                    mapping.setdefault(eid, []).append(loc)
        else:
            for eid in range(min(self.global_num_experts, self.local_num_experts)):
                mapping[eid] = [eid]
        self.global_to_local = mapping


@dataclass
class _LinearTarget:
    """Fast-reload target for one unquantized dense ``LinearBase`` layer."""

    prefix: str
    module: nn.Module
    kind: str  # "qkv", "merged_col", "col", "row", "replicated"
    weight: nn.Parameter
    bias: nn.Parameter | None
    is_flipped: bool
    tp_rank: int
    tp_size: int
    # For "qkv": shard_id ("q"/"k"/"v") -> (dst_off, dst_sz, src_off, src_sz)
    # For "merged_col": shard_idx (0/1/...) -> (dst_off, dst_sz, src_off, src_sz)
    shards: dict[Any, tuple[int, int, int, int]] = field(default_factory=dict)
    # Expected shard keys for full assembly (e.g. ("q", "k", "v") or (0, 1))
    all_shard_keys: tuple[Any, ...] = ()
    # Optional EPLB router row permutation (logical -> slot order)
    router_order: tuple[int, ...] | None = None
    # Whether parent module has derived buffers that must be refreshed on write
    has_derived_buffers: bool = False
    # For "gdn_col": checkpoint output segment sizes (e.g. [2048, 2048, 4096, 4096])
    gdn_checkpoint_sizes: tuple[int, ...] = ()


@dataclass
class _VocabEmbedTarget:
    """Fast-reload target for ``VocabParallelEmbedding`` / ``ParallelLMHead``."""

    prefix: str
    module: nn.Module
    weight: nn.Parameter
    org_start: int
    org_end: int
    num_org: int
    num_org_padded: int
    added_start: int
    added_end: int
    num_added: int
    org_vocab_size: int
    tp_rank: int = 0
    tp_size: int = 1


@dataclass
class _DirectCopyTarget:
    """Exact-shape parameter (norms, biases, router correction bias, etc.)."""

    name: str
    param: nn.Parameter
    router_order: tuple[int, ...] | None = None


@dataclass
class _ResolvedCheckpointKey:
    """O(1) dispatch entry for a normalized checkpoint tensor name."""

    kind: str  # "moe_expert", "moe_fused", "linear", "linear_bias", "vocab", "direct"
    target: Any
    shard_key: Any = None
    global_eid: int | None = None
    is_bias: bool = False
    chunk_tag: str | None = None


def _contiguous_runs(indices: list[int]) -> list[tuple[int, int, int]]:
    """Split sorted indices into ``(lo, hi_excl, src_offset)`` contiguous runs."""
    if not indices:
        return []
    runs: list[tuple[int, int, int]] = []
    start = indices[0]
    prev = indices[0]
    src_off = 0
    for i in range(1, len(indices)):
        cur = indices[i]
        if cur == prev + 1:
            prev = cur
        else:
            runs.append((start, prev + 1, src_off))
            src_off = i
            start = prev = cur
    runs.append((start, prev + 1, src_off))
    return runs


def _write_expert_slots_inplace(
    param: nn.Parameter,
    local_slots: list[int],
    transformed: torch.Tensor,
    *,
    sparse_run_threshold: int = _SPARSE_RUN_THRESHOLD,
) -> None:
    """Write ``transformed`` ``[k, ...]`` into ``param.data`` at ``local_slots``."""
    e_loc = param.shape[0]
    k = len(local_slots)
    if k == 0:
        return
    if k == e_loc and local_slots[0] == 0 and local_slots[-1] == e_loc - 1:
        # Full parameter replacement in-place.
        param.data.copy_(transformed, non_blocking=True)
        return

    runs = _contiguous_runs(local_slots)
    if len(runs) <= sparse_run_threshold or param.device.type == "cpu":
        for lo, hi, src_off in runs:
            length = hi - lo
            param.data[lo:hi].copy_(
                transformed[src_off : src_off + length], non_blocking=True
            )
        return

    idx_tpu = torch.tensor(local_slots, dtype=torch.long).to(
        param.device, non_blocking=True
    )
    param.data.index_copy_(0, idx_tpu, transformed)


def _write_w13_half_slots_inplace(
    param: nn.Parameter,
    local_slots: list[int],
    transformed_half: torch.Tensor,
    *,
    col_start: int,
    col_end: int,
) -> None:
    """Write only gate (``w1``) or up (``w3``) half of ``w13_weight`` in-place."""
    if not local_slots:
        return
    runs = _contiguous_runs(local_slots)
    for lo, hi, src_off in runs:
        length = hi - lo
        param.data[lo:hi, :, col_start:col_end].copy_(
            transformed_half[src_off : src_off + length], non_blocking=True
        )


def _transform_moe_w13_on_device(
    staged_cpu: torch.Tensor,
    device: torch.device,
    *,
    target_dtype: torch.dtype,
    i_tp: int,
    pad_size: int,
    w13_interleave: bool,
) -> torch.Tensor:
    """Move ``[k, 2*I_tp, H]`` to TPU and apply interleave + transpose + 128-pad."""
    d = staged_cpu
    if d.dtype != target_dtype:
        d = d.to(dtype=target_dtype)
    d = d.to(device, non_blocking=True)
    if w13_interleave:
        d = torch.cat([d[:, ::2, :], d[:, 1::2, :]], dim=1)
    d = d.transpose(1, 2).contiguous()
    if pad_size > 0:
        pad = d.new_zeros((d.shape[0], d.shape[1], pad_size))
        d = torch.cat([d[..., :i_tp], pad, d[..., i_tp:], pad], dim=-1).contiguous()
    return d


def _transform_moe_w2_on_device(
    staged_cpu: torch.Tensor,
    device: torch.device,
    *,
    target_dtype: torch.dtype,
    pad_size: int,
) -> torch.Tensor:
    """Move ``[k, H, I_tp]`` to TPU and apply transpose + 128-pad."""
    d = staged_cpu
    if d.dtype != target_dtype:
        d = d.to(dtype=target_dtype)
    d = d.to(device, non_blocking=True)
    d = d.transpose(1, 2).contiguous()
    if pad_size > 0:
        pad2 = d.new_zeros((d.shape[0], pad_size, d.shape[2]))
        d = torch.cat([d, pad2], dim=1).contiguous()
    return d


def _slice_tp_w1_or_w3(
    src: torch.Tensor, tp_rank: int, tp_size: int, i_tp: int
) -> torch.Tensor:
    """Extract this TP rank's ``[I_tp, H]`` slice from ``[I, H]`` (or already sharded)."""
    if tp_size <= 1 or src.shape[0] == i_tp:
        return src
    start = tp_rank * i_tp
    return src.narrow(0, start, i_tp)


def _slice_tp_w2(
    src: torch.Tensor, tp_rank: int, tp_size: int, i_tp: int
) -> torch.Tensor:
    """Extract this TP rank's ``[H, I_tp]`` slice from ``[H, I]`` (or already sharded)."""
    if tp_size <= 1 or src.shape[1] == i_tp:
        return src
    start = tp_rank * i_tp
    return src.narrow(1, start, i_tp)


def _gather_moe_layer_cpu(
    target: _MoETarget,
    w13_pairs: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]],
    w2_items: dict[int, torch.Tensor],
    w13_bias_pairs: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]],
    w2_bias_items: dict[int, torch.Tensor],
) -> dict[str, Any]:
    """Gather all dirty local expert slices for one MoE layer on CPU."""
    i_tp = target.intermediate_size_per_partition
    h_dim = target.hidden_size
    tp_rank = target.tp_rank
    tp_size = target.tp_size
    w13_dtype = target.w13_weight.dtype
    w2_dtype = target.w2_weight.dtype

    result: dict[str, Any] = {}

    # Split w13 dirty experts into complete (both w1 & w3), w1-only, and w3-only.
    full_w13_slots: list[int] = []
    w1_only_slots: list[int] = []
    w3_only_slots: list[int] = []
    for loc_slot in sorted(w13_pairs):
        t_w1, t_w3 = w13_pairs[loc_slot]
        if t_w1 is not None and t_w3 is not None:
            full_w13_slots.append(loc_slot)
        elif t_w1 is not None:
            w1_only_slots.append(loc_slot)
        elif t_w3 is not None:
            w3_only_slots.append(loc_slot)

    if full_w13_slots:
        buf = torch.empty((len(full_w13_slots), 2 * i_tp, h_dim), dtype=w13_dtype)
        for idx, loc_slot in enumerate(full_w13_slots):
            t_w1, t_w3 = w13_pairs[loc_slot]
            assert t_w1 is not None and t_w3 is not None
            buf[idx, :i_tp].copy_(_slice_tp_w1_or_w3(t_w1, tp_rank, tp_size, i_tp))
            buf[idx, i_tp:].copy_(_slice_tp_w1_or_w3(t_w3, tp_rank, tp_size, i_tp))
        result["w13_full"] = (full_w13_slots, buf)

    if w1_only_slots:
        buf = torch.empty((len(w1_only_slots), i_tp, h_dim), dtype=w13_dtype)
        for idx, loc_slot in enumerate(w1_only_slots):
            t_w1 = w13_pairs[loc_slot][0]
            assert t_w1 is not None
            buf[idx].copy_(_slice_tp_w1_or_w3(t_w1, tp_rank, tp_size, i_tp))
        result["w1_only"] = (w1_only_slots, buf)

    if w3_only_slots:
        buf = torch.empty((len(w3_only_slots), i_tp, h_dim), dtype=w13_dtype)
        for idx, loc_slot in enumerate(w3_only_slots):
            t_w3 = w13_pairs[loc_slot][1]
            assert t_w3 is not None
            buf[idx].copy_(_slice_tp_w1_or_w3(t_w3, tp_rank, tp_size, i_tp))
        result["w3_only"] = (w3_only_slots, buf)

    if w2_items:
        w2_slots = sorted(w2_items)
        buf2 = torch.empty((len(w2_slots), h_dim, i_tp), dtype=w2_dtype)
        for idx, loc_slot in enumerate(w2_slots):
            buf2[idx].copy_(_slice_tp_w2(w2_items[loc_slot], tp_rank, tp_size, i_tp))
        result["w2"] = (w2_slots, buf2)

    if w13_bias_pairs and target.w13_bias is not None:
        b_full_slots = [
            s
            for s in sorted(w13_bias_pairs)
            if w13_bias_pairs[s][0] is not None and w13_bias_pairs[s][1] is not None
        ]
        if b_full_slots:
            bbuf = torch.empty((len(b_full_slots), 2 * i_tp), dtype=torch.float32)
            for idx, loc_slot in enumerate(b_full_slots):
                b1, b3 = w13_bias_pairs[loc_slot]
                assert b1 is not None and b3 is not None
                s1 = b1.narrow(0, tp_rank * i_tp, i_tp) if tp_size > 1 and b1.shape[0] != i_tp else b1
                s3 = b3.narrow(0, tp_rank * i_tp, i_tp) if tp_size > 1 and b3.shape[0] != i_tp else b3
                bbuf[idx, :i_tp].copy_(s1)
                bbuf[idx, i_tp:].copy_(s3)
            result["w13_bias"] = (b_full_slots, bbuf)

    if w2_bias_items and target.w2_bias is not None:
        b2_slots = sorted(w2_bias_items)
        bbuf2 = torch.empty((len(b2_slots), h_dim), dtype=torch.float32)
        for idx, loc_slot in enumerate(b2_slots):
            bbuf2[idx].copy_(w2_bias_items[loc_slot])
        result["w2_bias"] = (b2_slots, bbuf2)

    return result


class ModelReloadPlan:
    """Cached O(1) mapping from checkpoint tensor names to TPU live targets."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.has_language_model = hasattr(model, "language_model")
        self.hf_to_vllm_mapper = getattr(model, "hf_to_vllm_mapper", None)
        self.moe_targets: dict[str, _MoETarget] = {}
        self.linear_targets: dict[str, _LinearTarget] = {}
        self.vocab_targets: dict[str, _VocabEmbedTarget] = {}
        self.direct_targets: dict[str, _DirectCopyTarget] = {}
        # Fast O(1) lookup from normalized checkpoint name -> _ResolvedCheckpointKey
        self.exact_map: dict[str, _ResolvedCheckpointKey] = {}
        # Known module prefixes whose weights must go to fallback (e.g. FP8/MLA/GDN)
        self.fallback_prefixes: set[str] = set()
        # Reverse packed module leaf map (e.g. "in_proj_qkv" -> "in_proj_qkvz")
        # for accurate touched_prefixes computation on fallback reloads.
        self.reverse_packed_map: dict[str, set[str]] = {}
        # Parameter ids covered by the fast plan (to avoid duplicate direct mapping)
        self._claimed_param_ids: set[int] = set()
        # Expert shard name mapping per MoE prefix: e.g. {"gate_proj": "w1", ...}
        self._expert_proj_to_shard: dict[str, str] = {
            "gate_proj": "w1",
            "w1": "w1",
            "up_proj": "w3",
            "w3": "w3",
            "down_proj": "w2",
            "w2": "w2",
        }
        # Track param ids so we detect if model parameters were replaced
        self._param_id_signature: tuple[int, ...] = ()
        # Optional monotonic step id tracked across full/delta reloads for
        # crash-safe sparse_xor_v1 delta chain validation.
        self.last_step_id: str | None = None
        self._build()

    def is_valid_for(self, model: nn.Module) -> bool:
        if model is not self.model:
            return False
        sig = tuple(id(p) for _, p in model.named_parameters())
        return sig == self._param_id_signature

    def refresh_dynamic_state(self) -> None:
        """Refresh expert_map / router_order in case EPLB updated placements."""
        for moe in self.moe_targets.values():
            moe.refresh_expert_map()
        router_orders = self._collect_router_orders()
        for lt in self.linear_targets.values():
            lt.router_order = router_orders.get(id(lt.weight))
        for dt in self.direct_targets.values():
            dt.router_order = router_orders.get(id(dt.param))

    def _collect_packed_mappings(self) -> dict[str, list[str]]:
        packed: dict[str, list[str]] = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "gate_up_proj": ["gate_proj", "up_proj"],
        }
        for obj in (self.model, getattr(self.model, "language_model", None)):
            if obj is None:
                continue
            m = getattr(obj, "packed_modules_mapping", None)
            if isinstance(m, Mapping):
                for k, v in m.items():
                    if isinstance(v, (list, tuple)):
                        packed[str(k)] = [str(x) for x in v]
        return packed

    def _collect_router_orders(self) -> dict[int, tuple[int, ...]]:
        """Map ``id(router_param)`` -> slot order for placed MoE layers."""
        orders: dict[int, tuple[int, ...]] = {}
        for module in self.model.modules():
            re_layer = getattr(module, "routed_experts", None)
            if re_layer is None:
                experts_mod = getattr(module, "experts", None)
                if experts_mod is not None:
                    re_layer = getattr(experts_mod, "routed_experts", experts_mod)
            if re_layer is None:
                continue
            order = getattr(re_layer, EXPERT_ORDER_ATTR, None)
            if order is None:
                continue
            order_t = tuple(int(x) for x in order)
            gate = getattr(module, "gate", None)
            if gate is not None:
                gw = getattr(gate, "weight", None)
                if gw is not None:
                    orders[id(gw)] = order_t
                gb = getattr(gate, "bias", None)
                if gb is not None:
                    orders[id(gb)] = order_t
            cb = getattr(re_layer, "e_score_correction_bias", None)
            if cb is not None:
                orders[id(cb)] = order_t
        return orders

    def _collect_derived_buffer_modules(self) -> set[int]:
        """Return ``id(module)`` of linears whose weights feed derived buffers."""
        derived: set[int] = set()
        for mod_name, module in self.model.named_modules():
            cls_name = type(module).__name__
            # MLA attention derives W_UK_T / W_UV from kv_b_proj in PWAL.
            if "MLA" in cls_name or hasattr(module, "W_UK_T"):
                kv_b = getattr(module, "kv_b_proj", None)
                if kv_b is not None:
                    derived.add(id(kv_b))
            # GDN conv1d requires fresh_buffer on conv1d.weight.
            conv1d = getattr(module, "conv1d", None)
            if conv1d is not None and (
                "GatedDeltaNet" in cls_name or "Gdn" in cls_name
            ):
                derived.add(id(conv1d))
            # Shared-expert decode kernels register non-persistent _fmd_* /
            # _moe_tp_decode_* buffers referencing shared-expert weights.
            bufs = getattr(module, "_buffers", None)
            if isinstance(bufs, Mapping) and any(
                k.startswith(("_fmd_", "_moe_tp_decode_")) for k in bufs
            ):
                derived.add(id(module))
            _ = mod_name
        return derived

    def _build(self) -> None:
        packed_map = self._collect_packed_mappings()
        for packed_leaf, sub_leaves in packed_map.items():
            for sub in sub_leaves:
                self.reverse_packed_map.setdefault(sub, set()).add(packed_leaf)
        router_orders = self._collect_router_orders()
        derived_ids = self._collect_derived_buffer_modules()

        # Pass 1: Register RoutedExperts, LinearBase, and VocabParallelEmbedding.
        for prefix, module in self.model.named_modules():
            if not prefix:
                continue

            if _is_routed_experts(module):
                qm = getattr(module, "quant_method", None)
                if not _is_unquantized_moe_method(qm):
                    self.fallback_prefixes.add(prefix)
                    continue
                w13 = getattr(module, "w13_weight", None)
                w2 = getattr(module, "w2_weight", None)
                if w13 is None or w2 is None or w13.ndim != 3 or w2.ndim != 3:
                    self.fallback_prefixes.add(prefix)
                    continue
                moe_cfg = getattr(module, "moe_config", None)
                par_cfg = getattr(moe_cfg, "moe_parallel_config", None)
                tp_rank = int(
                    getattr(moe_cfg, "tp_rank", getattr(par_cfg, "tp_rank", 0))
                )
                tp_size = int(
                    getattr(moe_cfg, "tp_size", getattr(par_cfg, "tp_size", 1))
                )
                e_glob = int(getattr(module, "global_num_experts", w13.shape[0]))
                e_loc = int(w13.shape[0])
                h_dim = int(getattr(module, "hidden_size", w13.shape[1]))
                i_tp = int(
                    getattr(module, "intermediate_size_per_partition", w2.shape[1])
                )
                aligned_half = int(w2.shape[1])
                if w13.shape != (e_loc, h_dim, 2 * aligned_half) or w2.shape != (
                    e_loc,
                    aligned_half,
                    h_dim,
                ):
                    # Not in standard TPU K-major [E, H, 2*aligned] / [E, aligned, H]
                    self.fallback_prefixes.add(prefix)
                    continue
                pad_size = aligned_half - i_tp
                if pad_size < 0:
                    self.fallback_prefixes.add(prefix)
                    continue
                act_str = getattr(qm, "_tpu_activation_str", "")
                # In vLLM 0.32+, FusedMoE wraps RoutedExperts as
                # `<layer>.mlp.experts.routed_experts`, whereas checkpoints use
                # `<layer>.mlp.experts.<eid>.<proj>.weight`. Register both!
                canonical_prefix = (
                    prefix[: -len(".routed_experts")]
                    if prefix.endswith(".routed_experts")
                    else prefix
                )
                target = _MoETarget(
                    prefix=canonical_prefix,
                    module=module,
                    w13_weight=w13,
                    w2_weight=w2,
                    w13_bias=getattr(module, "w13_bias", None),
                    w2_bias=getattr(module, "w2_bias", None),
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    global_num_experts=e_glob,
                    local_num_experts=e_loc,
                    intermediate_size_per_partition=i_tp,
                    hidden_size=h_dim,
                    aligned_half=aligned_half,
                    pad_size=pad_size,
                    w13_interleave=(act_str == "swigluoai"),
                )
                target.refresh_expert_map()
                self.moe_targets[canonical_prefix] = target
                if canonical_prefix != prefix:
                    self.moe_targets[prefix] = target
                self._claimed_param_ids.add(id(w13))
                self._claimed_param_ids.add(id(w2))
                if target.w13_bias is not None:
                    self._claimed_param_ids.add(id(target.w13_bias))
                if target.w2_bias is not None:
                    self._claimed_param_ids.add(id(target.w2_bias))
                # Register fused 3D checkpoint and kernel-format names in exact_map
                for pfx_alias in (
                    (canonical_prefix, prefix)
                    if canonical_prefix != prefix
                    else (canonical_prefix,)
                ):
                    for fused_suffix, shard_key in (
                        ("gate_up_proj", "fused_w13"),
                        ("gate_up_proj.weight", "fused_w13"),
                        ("w13_weight", "fused_w13"),
                        ("down_proj", "fused_w2"),
                        ("down_proj.weight", "fused_w2"),
                        ("w2_weight", "fused_w2"),
                        ("w13_tpu_kn", "kernel_w13"),
                        ("w2_tpu_kn", "kernel_w2"),
                        ("w13_tpu_kn.weight", "kernel_w13"),
                        ("w2_tpu_kn.weight", "kernel_w2"),
                        ("expert_ids", "expert_ids"),
                    ):
                        self.exact_map[f"{pfx_alias}.{fused_suffix}"] = (
                            _ResolvedCheckpointKey(
                                kind="moe_fused", target=target, shard_key=shard_key
                            )
                        )
                continue

            if _is_vocab_parallel_embedding(module):
                qm = getattr(module, "quant_method", None)
                if not _is_unquantized_embedding_method(qm) or getattr(
                    module, WEIGHT_FLIPPED_ATTR, False
                ):
                    self.fallback_prefixes.add(prefix)
                    continue
                weight = getattr(module, "weight", None)
                si = getattr(module, "shard_indices", None)
                if weight is None or si is None:
                    self.fallback_prefixes.add(prefix)
                    continue
                num_org_val = int(si.num_org_elements)
                org_start_val = int(si.org_vocab_start_index)
                org_vocab_val = int(module.org_vocab_size)
                inferred_tp_rank = (
                    org_start_val // num_org_val if num_org_val > 0 else 0
                )
                inferred_tp_size = (
                    max(1, (org_vocab_val + num_org_val - 1) // num_org_val)
                    if num_org_val > 0
                    else 1
                )
                vt = _VocabEmbedTarget(
                    prefix=prefix,
                    module=module,
                    weight=weight,
                    org_start=org_start_val,
                    org_end=int(si.org_vocab_end_index),
                    num_org=num_org_val,
                    num_org_padded=int(si.num_org_elements_padded),
                    added_start=int(si.added_vocab_start_index),
                    added_end=int(si.added_vocab_end_index),
                    num_added=int(si.num_added_elements),
                    org_vocab_size=org_vocab_val,
                    tp_rank=int(getattr(module, "tp_rank", inferred_tp_rank)),
                    tp_size=int(getattr(module, "tp_size", inferred_tp_size)),
                )
                self.vocab_targets[prefix] = vt
                self._claimed_param_ids.add(id(weight))
                self.exact_map[f"{prefix}.weight"] = _ResolvedCheckpointKey(
                    kind="vocab", target=vt
                )
                continue

            kind = _linear_kind(module)
            if kind is not None:
                qm = getattr(module, "quant_method", None)
                if (
                    id(module) in derived_ids
                    or not _is_unquantized_linear_method(qm)
                    or getattr(module, "weight", None) is None
                ):
                    self.fallback_prefixes.add(prefix)
                    continue
                weight = module.weight
                if weight.ndim != 2:
                    self.fallback_prefixes.add(prefix)
                    continue
                is_flipped = bool(
                    getattr(module, WEIGHT_FLIPPED_ATTR, False)
                    and not getattr(module, KEEP_VLLM_LAYOUT_ATTR, False)
                )
                tp_rank = int(getattr(module, "tp_rank", 0))
                tp_size = int(getattr(module, "tp_size", 1))
                bias = getattr(module, "bias", None)
                lt = _LinearTarget(
                    prefix=prefix,
                    module=module,
                    kind=kind,
                    weight=weight,
                    bias=bias,
                    is_flipped=is_flipped,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    router_order=router_orders.get(id(weight)),
                )
                if not self._populate_linear_shards(lt, prefix, packed_map):
                    self.fallback_prefixes.add(prefix)
                    continue
                self.linear_targets[prefix] = lt
                self._claimed_param_ids.add(id(weight))
                if bias is not None:
                    self._claimed_param_ids.add(id(bias))
                continue

            # Any remaining module with a custom weight_loader / quant_method or
            # derived buffers (e.g. GdnColumnParallelLinear, GdnInterleavedColumnParallelLinear,
            # VllmGatedDeltaNetAttention.conv1d, custom quantized layers) must
            # route to fallback rather than falling into Pass 2 direct-copy.
            if (
                id(module) in derived_ids
                or callable(getattr(module, "weight_loader", None))
                or callable(getattr(module, "weight_loader_v2", None))
                or getattr(module, "quant_method", None) is not None
            ):
                self.fallback_prefixes.add(prefix)

        # Pass 2: Register remaining exact-shape parameters (RMSNorm, QK norm,
        # e_score_correction_bias, etc.) not owned by a fallback prefix and
        # without a custom sharded weight_loader (e.g. GDN A_log / dt_bias).
        for name, param in self.model.named_parameters():
            if id(param) in self._claimed_param_ids:
                continue
            if any(
                name == fp or name.startswith(fp + ".")
                for fp in self.fallback_prefixes
            ):
                continue
            p_wl = getattr(param, "weight_loader", None)
            if callable(p_wl) and getattr(p_wl, "__name__", "") != "default_weight_loader":
                self.fallback_prefixes.add(name)
                continue
            dt = _DirectCopyTarget(
                name=name,
                param=param,
                router_order=router_orders.get(id(param)),
            )
            self.direct_targets[name] = dt
            self.exact_map[name] = _ResolvedCheckpointKey(kind="direct", target=dt)

        self._param_id_signature = tuple(
            id(p) for _, p in self.model.named_parameters()
        )

    def _populate_linear_shards(
        self,
        lt: _LinearTarget,
        prefix: str,
        packed_map: dict[str, list[str]],
    ) -> bool:
        module = lt.module
        parent, _, leaf = prefix.rpartition(".")
        p_dot = f"{parent}." if parent else ""
        # Always allow direct fused name (e.g. qkv_proj.weight, o_proj.weight)
        self.exact_map[f"{prefix}.weight"] = _ResolvedCheckpointKey(
            kind="linear", target=lt, shard_key=None, is_bias=False
        )
        if lt.bias is not None:
            self.exact_map[f"{prefix}.bias"] = _ResolvedCheckpointKey(
                kind="linear_bias", target=lt, shard_key=None, is_bias=True
            )

        if lt.kind == "qkv":
            head_size = int(getattr(module, "head_size"))
            v_head_size = int(getattr(module, "v_head_size", head_size))
            num_heads = int(getattr(module, "num_heads"))
            num_kv_heads = int(getattr(module, "num_kv_heads"))
            kv_replicas = int(getattr(module, "num_kv_head_replicas", 1))
            q_sz = num_heads * head_size
            k_sz = num_kv_heads * head_size
            v_sz = num_kv_heads * v_head_size
            kv_rank = lt.tp_rank // kv_replicas
            lt.shards = {
                "q": (0, q_sz, lt.tp_rank * q_sz, q_sz),
                "k": (q_sz, k_sz, kv_rank * k_sz, k_sz),
                "v": (q_sz + k_sz, v_sz, kv_rank * v_sz, v_sz),
            }
            lt.all_shard_keys = ("q", "k", "v")
            sub_names = packed_map.get(leaf, ["q_proj", "k_proj", "v_proj"])
            if len(sub_names) != 3:
                return False
            for sub, sid in zip(sub_names, ("q", "k", "v")):
                self.exact_map[f"{p_dot}{sub}.weight"] = _ResolvedCheckpointKey(
                    kind="linear", target=lt, shard_key=sid, is_bias=False
                )
                if lt.bias is not None:
                    self.exact_map[f"{p_dot}{sub}.bias"] = _ResolvedCheckpointKey(
                        kind="linear_bias", target=lt, shard_key=sid, is_bias=True
                    )
            return True

        if lt.kind == "gdn_col":
            ckpt_sizes = [int(x) for x in getattr(module, "checkpoint_sizes", ())]
            rep_factors = [int(x) for x in getattr(module, "replication_factors", ())]
            part_sizes = [int(x) for x in getattr(module, "output_partition_sizes", ())]
            if (
                not ckpt_sizes
                or len(ckpt_sizes) != len(rep_factors)
                or len(ckpt_sizes) != len(part_sizes)
            ):
                return False
            off = 0
            keys = []
            for idx, (full_sz, rep, loc_sz) in enumerate(
                zip(ckpt_sizes, rep_factors, part_sizes)
            ):
                if rep <= 0 or loc_sz <= 0 or full_sz % loc_sz != 0:
                    return False
                src_rank = lt.tp_rank // rep
                if (src_rank + 1) * loc_sz > full_sz:
                    return False
                lt.shards[idx] = (off, loc_sz, src_rank * loc_sz, loc_sz)
                off += loc_sz
                keys.append(idx)
            lt.all_shard_keys = tuple(keys)
            lt.gdn_checkpoint_sizes = tuple(ckpt_sizes)
            sub_names = packed_map.get(leaf, [])
            if len(sub_names) == len(ckpt_sizes):
                for sub, idx in zip(sub_names, keys):
                    self.exact_map[f"{p_dot}{sub}.weight"] = _ResolvedCheckpointKey(
                        kind="linear", target=lt, shard_key=idx, is_bias=False
                    )
                    if lt.bias is not None:
                        self.exact_map[f"{p_dot}{sub}.bias"] = _ResolvedCheckpointKey(
                            kind="linear_bias", target=lt, shard_key=idx, is_bias=True
                        )
            elif (
                len(sub_names) == 2
                and len(ckpt_sizes) == 4
                and sub_names[0].endswith("qkv")
            ):
                # Qwen3.5 GDN in_proj_qkvz: in_proj_qkv packs (Q, K, V) = (0, 1, 2),
                # in_proj_z packs Z = 3.
                self.exact_map[f"{p_dot}{sub_names[0]}.weight"] = _ResolvedCheckpointKey(
                    kind="linear", target=lt, shard_key=(0, 1, 2), is_bias=False
                )
                self.exact_map[f"{p_dot}{sub_names[1]}.weight"] = _ResolvedCheckpointKey(
                    kind="linear", target=lt, shard_key=3, is_bias=False
                )
                if lt.bias is not None:
                    self.exact_map[f"{p_dot}{sub_names[0]}.bias"] = _ResolvedCheckpointKey(
                        kind="linear_bias", target=lt, shard_key=(0, 1, 2), is_bias=True
                    )
                    self.exact_map[f"{p_dot}{sub_names[1]}.bias"] = _ResolvedCheckpointKey(
                        kind="linear_bias", target=lt, shard_key=3, is_bias=True
                    )
            return True

        if lt.kind == "merged_col":
            output_sizes = list(getattr(module, "output_sizes", ()))
            if not output_sizes:
                return False
            sub_names = packed_map.get(leaf, [])
            off = 0
            keys = []
            for idx, full_sz in enumerate(output_sizes):
                if full_sz % lt.tp_size != 0:
                    return False
                loc_sz = full_sz // lt.tp_size
                lt.shards[idx] = (off, loc_sz, lt.tp_rank * loc_sz, loc_sz)
                off += loc_sz
                keys.append(idx)
            lt.all_shard_keys = tuple(keys)
            if len(sub_names) == len(output_sizes):
                for sub, idx in zip(sub_names, keys):
                    self.exact_map[f"{p_dot}{sub}.weight"] = _ResolvedCheckpointKey(
                        kind="linear", target=lt, shard_key=idx, is_bias=False
                    )
                    if lt.bias is not None:
                        self.exact_map[f"{p_dot}{sub}.bias"] = _ResolvedCheckpointKey(
                            kind="linear_bias", target=lt, shard_key=idx, is_bias=True
                        )
            return True

        return True

    def _normalize_prefix_only(
        self,
        raw_name: str,
        *,
        drop_vision_weights: bool = False,
    ) -> str | None:
        """Apply multimodal / MTP prefix normalization without ``hf_to_vllm_mapper``."""
        name = raw_name
        if name.startswith("mtp.") and not hasattr(self.model, "mtp"):
            return None
        if drop_vision_weights and name.startswith(("model.visual.", "visual.")):
            return None
        if self.has_language_model and name.startswith(
            ("model.layers.", "model.embed_tokens.", "model.norm.")
        ):
            name = "model.language_model." + name[len("model.") :]
        return name

    def normalize_name_and_shard(
        self,
        raw_name: str,
        *,
        drop_vision_weights: bool = False,
    ) -> tuple[str, str, Any] | None:
        """Normalize checkpoint name, preserving ``WeightsMapper`` stacked ``shard_id``.

        Returns:
            ``(fallback_name, mapped_name, shard_id)`` or ``None`` if dropped.
            ``fallback_name`` has multimodal prefix normalization applied but has
            NOT run through ``hf_to_vllm_mapper`` so ``model.load_weights()`` does
            not double-apply the mapper on fallback tensors.
        """
        base_name = self._normalize_prefix_only(
            raw_name, drop_vision_weights=drop_vision_weights
        )
        if base_name is None:
            return None
        if self.hf_to_vllm_mapper is None:
            return base_name, base_name, None
        map_with_shard = getattr(
            self.hf_to_vllm_mapper, "_map_name_with_shard", None
        )
        if map_with_shard is not None:
            res = map_with_shard(base_name)
            if res is None:
                return None
            mapped_name, shard_id = res
            return base_name, mapped_name, shard_id
        mapped = self.hf_to_vllm_mapper.apply_list([base_name])
        if not mapped:
            return None
        return base_name, mapped[0], None

    def normalize_name(
        self,
        raw_name: str,
        *,
        drop_vision_weights: bool = False,
    ) -> str | None:
        """Apply vLLM / multimodal prefix normalization; return None if skipped."""
        res = self.normalize_name_and_shard(
            raw_name, drop_vision_weights=drop_vision_weights
        )
        return None if res is None else res[1]

    def resolve(
        self,
        norm_name: str,
        *,
        mapped_shard_id: Any = None,
    ) -> _ResolvedCheckpointKey | None:
        """Resolve a normalized checkpoint tensor name in O(1)."""
        if isinstance(mapped_shard_id, (list, tuple)):
            # Multi-shard broadcast weights defer safely to stock fallback.
            return None
        hit = self.exact_map.get(norm_name)
        if hit is not None:
            if (
                mapped_shard_id is not None
                and hit.kind in ("linear", "linear_bias")
                and hit.shard_key is None
            ):
                if mapped_shard_id in hit.target.shards:
                    return _ResolvedCheckpointKey(
                        kind=hit.kind,
                        target=hit.target,
                        shard_key=mapped_shard_id,
                        is_bias=hit.is_bias,
                    )
                return None
            return hit
        # Per-expert MoE pattern: "<moe_prefix>.<eid>.<proj>.<weight|bias>"
        # or chunked fused MoE pattern: "<moe_prefix>.<w13_tpu_kn|w2_tpu_kn|expert_ids|gate_up_proj|down_proj>.c<k>"
        marker = ".experts."
        idx = norm_name.find(marker)
        if idx >= 0:
            moe_prefix = norm_name[: idx + len(".experts")]
            moe = self.moe_targets.get(moe_prefix)
            if moe is not None:
                rest = norm_name[idx + len(marker) :]
                parts = rest.split(".")
                if len(parts) == 3 and parts[0].isdigit():
                    eid = int(parts[0])
                    shard_id = self._expert_proj_to_shard.get(parts[1])
                    attr = parts[2]
                    if shard_id is not None and attr in ("weight", "bias"):
                        return _ResolvedCheckpointKey(
                            kind="moe_expert",
                            target=moe,
                            shard_key=shard_id,
                            global_eid=eid,
                            is_bias=(attr == "bias"),
                        )
                elif len(parts) == 2 and parts[1].startswith("c") and parts[1][1:].isdigit():
                    chunk_map = {
                        "w13_tpu_kn": "kernel_w13",
                        "w2_tpu_kn": "kernel_w2",
                        "expert_ids": "expert_ids",
                        "gate_up_proj": "fused_w13",
                        "down_proj": "fused_w2",
                    }
                    skey = chunk_map.get(parts[0])
                    if skey is not None:
                        return _ResolvedCheckpointKey(
                            kind="moe_fused",
                            target=moe,
                            shard_key=skey,
                            chunk_tag=parts[1],
                        )
                    xor_map = {
                        "w13_xor_idx_z": ("w13", "idx_z"),
                        "w13_xor_val_z": ("w13", "val_z"),
                        "w2_xor_idx_z": ("w2", "idx_z"),
                        "w2_xor_val_z": ("w2", "val_z"),
                        "w13_xor_idx": ("w13", "idx"),
                        "w13_xor_val": ("w13", "val"),
                        "w2_xor_idx": ("w2", "idx"),
                        "w2_xor_val": ("w2", "val"),
                    }
                    xkey = xor_map.get(parts[0])
                    if xkey is not None:
                        return _ResolvedCheckpointKey(
                            kind="moe_sparse_xor",
                            target=moe,
                            shard_key=xkey,
                            chunk_tag=parts[1],
                        )
        # Per-rank sparse XOR on vocab embeddings/lm_head: "<vocab_prefix>.xor_<idx|val>[_z].r<rank>"
        for v_sfx, v_kind in (
            (".xor_idx_z.r", "idx_z"),
            (".xor_val_z.r", "val_z"),
            (".xor_idx.r", "idx"),
            (".xor_val.r", "val"),
        ):
            v_pos = norm_name.rfind(v_sfx)
            if v_pos > 0:
                v_pfx = norm_name[:v_pos]
                r_str = norm_name[v_pos + len(v_sfx) :]
                if r_str.isdigit() and v_pfx in self.vocab_targets:
                    return _ResolvedCheckpointKey(
                        kind="vocab_sparse_xor",
                        target=self.vocab_targets[v_pfx],
                        shard_key=v_kind,
                        chunk_tag=f"r{r_str}",
                    )
        return None


def get_or_build_reload_plan(model: nn.Module) -> ModelReloadPlan:
    """Fetch cached ``ModelReloadPlan`` attached to ``model``, building once."""
    plan = getattr(model, "_tpu_fast_reload_plan", None)
    if isinstance(plan, ModelReloadPlan) and plan.is_valid_for(model):
        plan.refresh_dynamic_state()
        return plan
    plan = ModelReloadPlan(model)
    setattr(model, "_tpu_fast_reload_plan", plan)
    return plan


def _apply_linear_target(
    lt: _LinearTarget,
    weight_shards: dict[Any, torch.Tensor],
    bias_shards: dict[Any, torch.Tensor],
    hold_cpu_refs: list[torch.Tensor],
) -> int:
    """Write dirty shards of one dense linear directly into live TPU layout."""
    updated = 0
    device = lt.weight.device
    w_dtype = lt.weight.dtype

    if weight_shards:
        if lt.gdn_checkpoint_sizes and any(isinstance(k, tuple) for k in weight_shards):
            expanded_w: dict[Any, torch.Tensor] = {}
            for sid, src in weight_shards.items():
                if isinstance(sid, tuple):
                    off = 0
                    for sub_id in sid:
                        sz = lt.gdn_checkpoint_sizes[sub_id]
                        expanded_w[sub_id] = src.narrow(0, off, sz)
                        off += sz
                else:
                    expanded_w[sid] = src
            weight_shards = expanded_w
        if None in weight_shards:
            # Whole (or pre-fused) weight matrix arrived under module's own name.
            src = weight_shards[None]
            if lt.kind == "col":
                loc_out = lt.weight.shape[1] if lt.is_flipped else lt.weight.shape[0]
                if lt.tp_size > 1 and src.shape[0] != loc_out:
                    src = src.narrow(0, lt.tp_rank * loc_out, loc_out)
            elif lt.kind == "row":
                loc_in = lt.weight.shape[0] if lt.is_flipped else lt.weight.shape[1]
                if lt.tp_size > 1 and src.shape[1] != loc_in:
                    src = src.narrow(1, lt.tp_rank * loc_in, loc_in)
            elif lt.kind in ("qkv", "merged_col", "gdn_col"):
                # Pre-fused checkpoint [N_full, K] -> split per shard & reassemble.
                parts = []
                cur = 0
                for sid in lt.all_shard_keys:
                    dst_off, dst_sz, src_off, src_sz = lt.shards[sid]
                    _ = dst_off
                    if lt.kind == "qkv":
                        if sid == "q":
                            full_sz = int(lt.module.total_num_heads * lt.module.head_size)
                        elif sid == "k":
                            full_sz = int(lt.module.total_num_kv_heads * lt.module.head_size)
                        else:
                            full_sz = int(
                                lt.module.total_num_kv_heads
                                * getattr(lt.module, "v_head_size", lt.module.head_size)
                            )
                    elif lt.kind == "gdn_col":
                        full_sz = int(lt.gdn_checkpoint_sizes[sid])
                    else:
                        full_sz = int(lt.module.output_sizes[sid])
                    sub = src.narrow(0, cur, full_sz)
                    cur += full_sz
                    parts.append(sub.narrow(0, src_off, src_sz))
                src = torch.cat(parts, dim=0)
            if lt.router_order is not None:
                # Re-permute logical expert rows before (k, n) transpose!
                src = src[list(lt.router_order)]
            if src.dtype != w_dtype:
                src = src.to(dtype=w_dtype)
            # Transpose on CPU for flipped dense linears to avoid 2x temporary
            # HBM allocations (src.to(device).transpose().contiguous()).
            if lt.is_flipped:
                src = src.transpose(0, 1).contiguous()
            elif not src.is_contiguous():
                src = src.contiguous()
            hold_cpu_refs.append(src)
            lt.weight.data.copy_(src, non_blocking=True)
            updated += 1
        elif lt.all_shard_keys and all(k in weight_shards for k in lt.all_shard_keys):
            # All sub-shards (e.g. q+k+v or gate+up) arrived -> single whole write!
            n_loc = lt.weight.shape[1] if lt.is_flipped else lt.weight.shape[0]
            k_dim = lt.weight.shape[0] if lt.is_flipped else lt.weight.shape[1]
            assembled = torch.empty((n_loc, k_dim), dtype=w_dtype)
            for sid in lt.all_shard_keys:
                dst_off, dst_sz, src_off, src_sz = lt.shards[sid]
                src = weight_shards[sid]
                if src.shape[0] != src_sz:
                    src = src.narrow(0, src_off, src_sz)
                assembled[dst_off : dst_off + dst_sz].copy_(src)
            if lt.is_flipped:
                assembled = assembled.transpose(0, 1).contiguous()
            hold_cpu_refs.append(assembled)
            lt.weight.data.copy_(assembled, non_blocking=True)
            updated += 1
        else:
            # Partial dense update (e.g. only q_proj updated in qkv_proj)!
            # Slice-write ONLY the updated columns (flipped) or rows (unflipped),
            # keeping untouched shards bit-exact and _tpu_weight_flipped intact.
            for sid, src in weight_shards.items():
                dst_off, dst_sz, src_off, src_sz = lt.shards[sid]
                if src.shape[0] != src_sz:
                    src = src.narrow(0, src_off, src_sz)
                if src.dtype != w_dtype:
                    src = src.to(dtype=w_dtype)
                if lt.is_flipped:
                    src = src.transpose(0, 1).contiguous()
                    hold_cpu_refs.append(src)
                    lt.weight.data[:, dst_off : dst_off + dst_sz].copy_(
                        src, non_blocking=True
                    )
                else:
                    if not src.is_contiguous():
                        src = src.contiguous()
                    hold_cpu_refs.append(src)
                    lt.weight.data[dst_off : dst_off + dst_sz, :].copy_(
                        src, non_blocking=True
                    )
            updated += 1

    if bias_shards and lt.bias is not None:
        b_dtype = lt.bias.dtype
        if None in bias_shards:
            src = bias_shards[None]
            if lt.kind == "col":
                loc_out = lt.bias.shape[0]
                if lt.tp_size > 1 and src.shape[0] != loc_out:
                    src = src.narrow(0, lt.tp_rank * loc_out, loc_out)
            elif lt.kind in ("qkv", "merged_col") and lt.tp_size > 1:
                loc_out = lt.bias.shape[0]
                if src.shape[0] != loc_out:
                    parts = []
                    cur = 0
                    for sid in lt.all_shard_keys:
                        _, _, src_off, src_sz = lt.shards[sid]
                        if lt.kind == "qkv":
                            if sid == "q":
                                full_sz = int(
                                    lt.module.total_num_heads * lt.module.head_size
                                )
                            elif sid == "k":
                                full_sz = int(
                                    lt.module.total_num_kv_heads * lt.module.head_size
                                )
                            else:
                                full_sz = int(
                                    lt.module.total_num_kv_heads
                                    * getattr(
                                        lt.module, "v_head_size", lt.module.head_size
                                    )
                                )
                        else:
                            full_sz = int(lt.module.output_sizes[sid])
                        sub = src.narrow(0, cur, full_sz)
                        cur += full_sz
                        parts.append(sub.narrow(0, src_off, src_sz))
                    src = torch.cat(parts, dim=0)
            elif lt.kind == "row":
                if lt.tp_rank != 0:
                    src = torch.zeros_like(lt.bias, device="cpu")
            elif lt.router_order is not None:
                src = src[list(lt.router_order)]
            if src.dtype != b_dtype or not src.is_contiguous():
                src = src.to(dtype=b_dtype).contiguous()
            hold_cpu_refs.append(src)
            lt.bias.data.copy_(src, non_blocking=True)
            updated += 1
        else:
            for sid, src in bias_shards.items():
                dst_off, dst_sz, src_off, src_sz = lt.shards[sid]
                if src.shape[0] != src_sz:
                    src = src.narrow(0, src_off, src_sz)
                if src.dtype != b_dtype or not src.is_contiguous():
                    src = src.to(dtype=b_dtype).contiguous()
                hold_cpu_refs.append(src)
                lt.bias.data[dst_off : dst_off + dst_sz].copy_(src, non_blocking=True)
            updated += 1

    return updated


def _apply_vocab_target(
    vt: _VocabEmbedTarget,
    src: torch.Tensor,
    hold_cpu_refs: list[torch.Tensor],
) -> None:
    """Write ``VocabParallelEmbedding`` / ``ParallelLMHead`` shard in-place."""
    w_dtype = vt.weight.dtype
    total_rows, hidden = vt.weight.shape
    if (
        vt.num_added == 0
        and vt.num_org == total_rows
        and src.shape[0] >= vt.org_end
    ):
        part = src.narrow(0, vt.org_start, vt.num_org)
        if part.dtype != w_dtype or not part.is_contiguous():
            part = part.to(dtype=w_dtype).contiguous()
        hold_cpu_refs.append(part)
        vt.weight.data.copy_(part, non_blocking=True)
        return

    buf = torch.zeros((total_rows, hidden), dtype=w_dtype)
    if vt.num_org > 0:
        buf[: vt.num_org].copy_(src.narrow(0, vt.org_start, vt.num_org))
    if vt.num_added > 0 and src.shape[0] >= vt.added_end:
        buf[vt.num_org_padded : vt.num_org_padded + vt.num_added].copy_(
            src.narrow(0, vt.added_start, vt.num_added)
        )
    hold_cpu_refs.append(buf)
    vt.weight.data.copy_(buf, non_blocking=True)


def _is_identity_expert_map(moe: _MoETarget) -> bool:
    e_loc = moe.local_num_experts
    if moe.global_num_experts != e_loc or len(moe.global_to_local) != e_loc:
        return False
    return all(moe.global_to_local.get(i) == [i] for i in range(e_loc))


def _prepare_fused_moe_cpu(
    moe: _MoETarget,
    shard_key: str,
    src: torch.Tensor,
    *,
    is_kernel_format: bool,
    expert_ids: Sequence[int] | None = None,
) -> tuple[str, torch.Tensor, list[int]] | None:
    """Slice/stage one fused 3D MoE tensor on CPU (safe for ThreadPoolExecutor)."""
    e_loc = moe.local_num_experts
    i_tp = moe.intermediate_size_per_partition
    h_dim = moe.hidden_size
    tp_rank = moe.tp_rank
    tp_size = moe.tp_size

    if shard_key in ("kernel_w13", "kernel_w2") or is_kernel_format:
        is_w13 = shard_key in ("kernel_w13", "fused_w13")
        param = moe.w13_weight if is_w13 else moe.w2_weight
        if (
            expert_ids is None
            and tuple(src.shape) == tuple(param.shape)
            and _is_identity_expert_map(moe)
        ):
            if src.dtype != param.dtype or not src.is_contiguous():
                src = src.to(dtype=param.dtype).contiguous()
            return ("kernel_exact_w13" if is_w13 else "kernel_exact_w2"), src, list(range(e_loc))

        local_src, local_slots = _select_local_experts_3d(
            moe, src, expert_ids=expert_ids
        )
        if local_src is None:
            return None
        k = local_src.shape[0]
        if is_w13:
            i_full = local_src.shape[2] // 2
            if tp_size > 1 and i_full != i_tp:
                staged = torch.empty((k, h_dim, 2 * i_tp), dtype=param.dtype)
                staged[:, :, :i_tp].copy_(
                    local_src[:, :, tp_rank * i_tp : (tp_rank + 1) * i_tp]
                )
                staged[:, :, i_tp:].copy_(
                    local_src[:, :, i_full + tp_rank * i_tp : i_full + (tp_rank + 1) * i_tp]
                )
            else:
                staged = local_src
                if staged.dtype != param.dtype or not staged.is_contiguous():
                    staged = staged.to(dtype=param.dtype).contiguous()
                if (
                    moe.pad_size == 0
                    and len(local_slots) == e_loc
                    and local_slots[0] == 0
                    and local_slots[-1] == e_loc - 1
                    and tuple(staged.shape) == tuple(param.shape)
                ):
                    return "kernel_exact_w13", staged, local_slots
            return "kernel_w13", staged, local_slots
        else:
            if tp_size > 1 and local_src.shape[1] != i_tp:
                staged = torch.empty((k, i_tp, h_dim), dtype=param.dtype)
                staged.copy_(local_src[:, tp_rank * i_tp : (tp_rank + 1) * i_tp, :])
            else:
                staged = local_src
                if staged.dtype != param.dtype or not staged.is_contiguous():
                    staged = staged.to(dtype=param.dtype).contiguous()
                if (
                    moe.pad_size == 0
                    and len(local_slots) == e_loc
                    and local_slots[0] == 0
                    and local_slots[-1] == e_loc - 1
                    and tuple(staged.shape) == tuple(param.shape)
                ):
                    return "kernel_exact_w2", staged, local_slots
            return "kernel_w2", staged, local_slots

    local_src, local_slots = _select_local_experts_3d(
        moe, src, expert_ids=expert_ids
    )
    if local_src is None:
        return None
    k = local_src.shape[0]
    if shard_key == "fused_w13":
        i_full = local_src.shape[1] // 2
        if moe.w13_interleave:
            g_all = local_src[:, ::2, :]
            u_all = local_src[:, 1::2, :]
        else:
            g_all = local_src[:, :i_full, :]
            u_all = local_src[:, i_full:, :]
        if tp_size > 1 and i_full != i_tp:
            staged = torch.empty((k, 2 * i_tp, h_dim), dtype=moe.w13_weight.dtype)
            staged[:, :i_tp, :].copy_(g_all[:, tp_rank * i_tp : (tp_rank + 1) * i_tp, :])
            staged[:, i_tp:, :].copy_(u_all[:, tp_rank * i_tp : (tp_rank + 1) * i_tp, :])
        elif moe.w13_interleave:
            staged = torch.empty((k, 2 * i_full, h_dim), dtype=moe.w13_weight.dtype)
            staged[:, :i_full, :].copy_(g_all)
            staged[:, i_full:, :].copy_(u_all)
        else:
            staged = local_src.contiguous()
        return "hf_w13", staged, local_slots

    if shard_key == "fused_w2":
        if tp_size > 1 and local_src.shape[2] != i_tp:
            staged = torch.empty((k, h_dim, i_tp), dtype=moe.w2_weight.dtype)
            staged.copy_(local_src[:, :, tp_rank * i_tp : (tp_rank + 1) * i_tp])
        else:
            staged = local_src.contiguous()
        return "hf_w2", staged, local_slots

    return None


def _enqueue_fused_moe_tpu(
    moe: _MoETarget,
    prepared: tuple[str, torch.Tensor, list[int]] | None,
    hold_cpu_refs: list[torch.Tensor],
    *,
    arena: _HbmStagingArena | None = None,
) -> int:
    """Enqueue async H2D + optional TPU transpose/128-pad for one prepared fused MoE tensor."""
    if prepared is None:
        return 0
    mode, staged, local_slots = prepared
    device = moe.w13_weight.device
    i_tp = moe.intermediate_size_per_partition
    h_dim = moe.hidden_size

    hold_cpu_refs.append(staged)
    if mode == "kernel_exact_w13":
        if arena is not None:
            arena.copy_into(moe.w13_weight, staged)
        else:
            moe.w13_weight.data.copy_(staged, non_blocking=True)
        return len(local_slots)
    if mode == "kernel_exact_w2":
        if arena is not None:
            arena.copy_into(moe.w2_weight, staged)
        else:
            moe.w2_weight.data.copy_(staged, non_blocking=True)
        return len(local_slots)
    if mode == "kernel_w13":
        d = staged.to(device, non_blocking=True)
        if moe.pad_size > 0 and d.shape[2] == 2 * i_tp:
            pad = d.new_zeros((d.shape[0], h_dim, moe.pad_size))
            d = torch.cat([d[..., :i_tp], pad, d[..., i_tp:], pad], dim=-1).contiguous()
        _write_expert_slots_inplace(moe.w13_weight, local_slots, d)
        return len(local_slots)
    if mode == "kernel_w2":
        d = staged.to(device, non_blocking=True)
        if moe.pad_size > 0 and d.shape[1] == i_tp:
            pad2 = d.new_zeros((d.shape[0], moe.pad_size, h_dim))
            d = torch.cat([d, pad2], dim=1).contiguous()
        _write_expert_slots_inplace(moe.w2_weight, local_slots, d)
        return len(local_slots)
    if mode == "hf_w13":
        d = _transform_moe_w13_on_device(
            staged,
            device,
            target_dtype=moe.w13_weight.dtype,
            i_tp=i_tp,
            pad_size=moe.pad_size,
            w13_interleave=False,
        )
        _write_expert_slots_inplace(moe.w13_weight, local_slots, d)
        return len(local_slots)
    if mode == "hf_w2":
        d = _transform_moe_w2_on_device(
            staged,
            device,
            target_dtype=moe.w2_weight.dtype,
            pad_size=moe.pad_size,
        )
        _write_expert_slots_inplace(moe.w2_weight, local_slots, d)
        return len(local_slots)
    return 0


def _apply_fused_moe_tensor(
    moe: _MoETarget,
    shard_key: str,
    src: torch.Tensor,
    *,
    is_kernel_format: bool,
    hold_cpu_refs: list[torch.Tensor],
    expert_ids: Sequence[int] | None = None,
) -> int:
    """Write a fused 3D MoE tensor (HF 3D or pre-transposed TPU kernel format)."""
    prepared = _prepare_fused_moe_cpu(
        moe,
        shard_key,
        src,
        is_kernel_format=is_kernel_format,
        expert_ids=expert_ids,
    )
    return _enqueue_fused_moe_tpu(moe, prepared, hold_cpu_refs)


def _decode_sparse_xor_pair(
    reader: MappedSafetensorsReader,
    idx_ref: _TensorRef,
    val_ref: _TensorRef,
    *,
    idx_compressed: bool,
    val_compressed: bool,
    n_elem: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode and validate one ``sparse_xor_v1`` ``(idx, xor_val)`` pair on CPU.

    Returns contiguous ``(idx_t, val_i16)`` tensors. When ``n_elem < 2**31``,
    ``idx_t`` is kept as ``int32`` to halve H2D PCIe bandwidth and widened to
    ``int64`` on TPU right before ``index_select``/``index_copy``.
    """
    use_i32_h2d = n_elem < (1 << 31)
    if idx_compressed:
        if idx_ref.nbytes == 0:
            return torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int16)
        with reader.raw_bytes(idx_ref) as mv:
            raw_idx = zlib.decompress(mv)
        if not raw_idx:
            return torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int16)
        if len(raw_idx) % 4 != 0:
            raise ValueError(
                f"Corrupt sparse_xor_v1 idx payload length {len(raw_idx)} "
                f"for {idx_ref.name!r}."
            )
        if use_i32_h2d:
            idx_t = torch.frombuffer(bytearray(raw_idx), dtype=torch.int32)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                idx_t = torch.frombuffer(raw_idx, dtype=torch.int32).to(torch.int64) & 0xFFFFFFFF
    else:
        idx_view = reader.view(idx_ref).reshape(-1)
        if idx_view.numel() == 0:
            return torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int16)
        if use_i32_h2d and idx_view.dtype == torch.int32:
            idx_t = idx_view.contiguous()
        elif use_i32_h2d:
            idx_t = idx_view.to(torch.int32).contiguous()
        else:
            idx_t = idx_view.to(torch.int64).contiguous()

    nnz = int(idx_t.numel())
    if val_compressed:
        if val_ref.nbytes == 0:
            raw_val = b""
        else:
            with reader.raw_bytes(val_ref) as mv:
                raw_val = zlib.decompress(mv)
        if len(raw_val) != nnz * 2:
            raise ValueError(
                f"sparse_xor_v1 val byte length {len(raw_val)} != 2 * nnz "
                f"({nnz * 2}) for {val_ref.name!r}."
            )
        val_i16 = torch.frombuffer(bytearray(raw_val), dtype=torch.int16)
    else:
        val_view = reader.view(val_ref).reshape(-1)
        if val_view.element_size() != 2:
            raise ValueError(
                f"sparse_xor_v1 val tensor {val_ref.name!r} must have 2-byte "
                f"elements, got {val_view.dtype}."
            )
        if int(val_view.numel()) != nnz:
            raise ValueError(
                f"sparse_xor_v1 val len {int(val_view.numel())} != idx len {nnz} "
                f"for {val_ref.name!r}."
            )
        val_i16 = val_view.view(torch.int16).contiguous()

    if nnz > 0:
        lo = int(idx_t.min())
        hi = int(idx_t.max())
        if lo < 0 or hi >= n_elem:
            raise ValueError(
                f"sparse_xor_v1 index range [{lo}, {hi}] out of bounds for "
                f"numel={n_elem} ({idx_ref.name!r})."
            )
    return idx_t, val_i16


def _sparse_xor_bucket_len(n: int) -> int:
    """Rounds ``n`` up to ``{1024, 2^k, 1.5 * 2^k}`` scatter lengths.

    Real per-step deltas give every (layer, chunk) a different nnz. Padding to a
    small fixed set of lengths keeps TPU ``index_select``/``index_copy`` on a
    bounded number of compiled shapes (reused across steps) at <= 50% padding.
    """
    if n <= 0:
        return 0
    if n <= 1024:
        return 1024
    p = 1 << (n - 1).bit_length()
    three_quarter = (p >> 1) + (p >> 2)
    return three_quarter if n <= three_quarter else p


def _enqueue_sparse_xor_tpu(
    param: nn.Parameter,
    idx_t: torch.Tensor,
    val_i16: torch.Tensor,
    hold_cpu_refs: list[torch.Tensor],
) -> bool:
    """Apply an in-place 16-bit sparse XOR scatter to a 2-byte live parameter."""
    n = idx_t.numel()
    if n == 0:
        return False
    m = _sparse_xor_bucket_len(n)
    if m > n:
        # Pad by repeating the last (idx, xor) pair: duplicate writes carry the
        # identical new value, so the scatter result stays exact and order-free.
        idx_t = torch.cat([idx_t, idx_t[-1:].expand(m - n)])
        val_i16 = torch.cat([val_i16, val_i16[-1:].expand(m - n)])
    device = param.device
    hold_cpu_refs.append(idx_t)
    hold_cpu_refs.append(val_i16)
    idx_d = idx_t.to(device, non_blocking=True)
    if idx_d.dtype != torch.int64:
        idx_d = idx_d.to(torch.int64)
    val_d = val_i16.to(device, non_blocking=True)
    flat_i16 = param.data.view(torch.int16).reshape(-1)
    new_vals = torch.bitwise_xor(flat_i16.index_select(0, idx_d), val_d)
    updated = flat_i16.index_copy(0, idx_d, new_vals)
    param.data.copy_(
        updated.reshape(param.shape).view(param.dtype), non_blocking=True
    )
    return True


def _select_local_experts_3d(
    moe: _MoETarget,
    src: torch.Tensor,
    *,
    expert_ids: Sequence[int] | None = None,
) -> tuple[torch.Tensor | None, list[int]]:
    """Slice global (or partial ``expert_ids``) ``[k, ...]`` to local slots."""
    e_src = src.shape[0]
    if expert_ids is not None:
        if len(expert_ids) != e_src:
            raise ValueError(
                f"expert_ids length {len(expert_ids)} != tensor dim0 {e_src} for {moe.prefix}"
            )
        slot_to_src_idx: dict[int, int] = {}
        for src_i, g_eid in enumerate(expert_ids):
            for ls in moe.global_to_local.get(int(g_eid), ()):
                slot_to_src_idx[ls] = src_i
        if not slot_to_src_idx:
            return None, []
        local_slots = sorted(slot_to_src_idx)
        src_order = [slot_to_src_idx[ls] for ls in local_slots]
        if src_order[-1] - src_order[0] + 1 == len(src_order) and all(
            src_order[i] == src_order[0] + i for i in range(len(src_order))
        ):
            return src.narrow(0, src_order[0], len(src_order)), local_slots
        return src[src_order], local_slots

    if e_src == moe.local_num_experts and moe.local_num_experts == moe.global_num_experts:
        is_identity = all(
            moe.global_to_local.get(e) == [e] for e in range(e_src)
        )
        if is_identity:
            return src, list(range(e_src))

    slot_to_global: dict[int, int] = {}
    for g_eid, loc_slots in moe.global_to_local.items():
        if g_eid < e_src:
            for ls in loc_slots:
                slot_to_global[ls] = g_eid
    if not slot_to_global:
        return None, []
    local_slots = sorted(slot_to_global)
    global_order = [slot_to_global[ls] for ls in local_slots]
    if global_order[-1] - global_order[0] + 1 == len(global_order) and all(
        global_order[i] == global_order[0] + i for i in range(len(global_order))
    ):
        return src.narrow(0, global_order[0], len(global_order)), local_slots
    return src[global_order], local_slots


def _enqueue_moe_layer_tpu(
    target: _MoETarget,
    gathered: dict[str, Any],
    hold_cpu_refs: list[torch.Tensor],
) -> int:
    """Enqueue async H2D + TPU transpose/pad + in-place writes for one MoE layer."""
    device = target.w13_weight.device
    i_tp = target.intermediate_size_per_partition
    pad_size = target.pad_size
    n_experts = 0

    if "w13_full" in gathered:
        slots, buf = gathered["w13_full"]
        hold_cpu_refs.append(buf)
        d = _transform_moe_w13_on_device(
            buf,
            device,
            target_dtype=target.w13_weight.dtype,
            i_tp=i_tp,
            pad_size=pad_size,
            w13_interleave=target.w13_interleave,
        )
        _write_expert_slots_inplace(target.w13_weight, slots, d)
        n_experts = max(n_experts, len(slots))

    if "w1_only" in gathered:
        slots, buf = gathered["w1_only"]
        hold_cpu_refs.append(buf)
        d = buf.to(device, non_blocking=True).transpose(1, 2).contiguous()
        _write_w13_half_slots_inplace(
            target.w13_weight, slots, d, col_start=0, col_end=i_tp
        )
        n_experts = max(n_experts, len(slots))

    if "w3_only" in gathered:
        slots, buf = gathered["w3_only"]
        hold_cpu_refs.append(buf)
        d = buf.to(device, non_blocking=True).transpose(1, 2).contiguous()
        _write_w13_half_slots_inplace(
            target.w13_weight,
            slots,
            d,
            col_start=target.aligned_half,
            col_end=target.aligned_half + i_tp,
        )
        n_experts = max(n_experts, len(slots))

    if "w2" in gathered:
        slots, buf2 = gathered["w2"]
        hold_cpu_refs.append(buf2)
        d2 = _transform_moe_w2_on_device(
            buf2,
            device,
            target_dtype=target.w2_weight.dtype,
            pad_size=pad_size,
        )
        _write_expert_slots_inplace(target.w2_weight, slots, d2)
        n_experts = max(n_experts, len(slots))

    if "w13_bias" in gathered and target.w13_bias is not None:
        slots, bbuf = gathered["w13_bias"]
        hold_cpu_refs.append(bbuf)
        db = bbuf.to(device, non_blocking=True)
        if target.w13_interleave:
            db = torch.cat([db[:, ::2], db[:, 1::2]], dim=1)
        if pad_size > 0:
            bpad = db.new_zeros((db.shape[0], pad_size))
            db = torch.cat([db[:, :i_tp], bpad, db[:, i_tp:], bpad], dim=-1).contiguous()
        db = db.unsqueeze(1).to(torch.float32)
        _write_expert_slots_inplace(target.w13_bias, slots, db)

    if "w2_bias" in gathered and target.w2_bias is not None:
        slots, bbuf2 = gathered["w2_bias"]
        hold_cpu_refs.append(bbuf2)
        db2 = bbuf2.to(device, non_blocking=True).unsqueeze(1).to(torch.float32)
        _write_expert_slots_inplace(target.w2_bias, slots, db2)

    return n_experts


def _invoke_guarded_inplace_reload(
    vllm_config: Any,
    model: nn.Module,
    weights_iter: Iterable[tuple[str, torch.Tensor]],
    *,
    is_checkpoint_format: bool,
    touched_prefixes: set[str] | None = None,
) -> None:
    """Invoke vLLM stock inplace reload with flip-state, stager, and buffer guards.

    When ``touched_prefixes`` is ``None`` (full legacy reload), flip/FP8 flags
    are cleared across the entire model for ``is_checkpoint_format=True``;
    otherwise only dirty fallback modules are reset so untouched fast-path
    modules keep their ``_tpu_weight_flipped`` state. Non-persistent buffers
    (e.g. ``_experts_start`` under EP) are snapshotted and restored, and
    ``flush_and_reset_expert_stager()`` runs deterministically in ``finally``.
    """
    saved_non_persistent: list[tuple[nn.Module, str, torch.Tensor | None]] = []
    for mod_name, mod in model.named_modules():
        for bname in list(getattr(mod, "_non_persistent_buffers_set", ())):
            if bname in mod._buffers:
                saved_non_persistent.append((mod, bname, mod._buffers[bname]))
        if not is_checkpoint_format:
            continue
        is_touched = touched_prefixes is None or any(
            mod_name == tp or tp.startswith(mod_name + ".")
            for tp in touched_prefixes
        )
        if is_touched:
            if getattr(mod, WEIGHT_FLIPPED_ATTR, False):
                delattr(mod, WEIGHT_FLIPPED_ATTR)
            if getattr(mod, "_tpu_online_fp8_processed", False):
                mod._tpu_online_fp8_processed = False

    from vllm_torchtpu.model_loader_patches import flush_and_reset_expert_stager

    try:
        from vllm.model_executor.model_loader.reload import inplace as _inplace_mod

        fn_iter = getattr(_inplace_mod, "reload_weights_from_iterator", None)
        if fn_iter is not None:
            fn_iter(
                vllm_config,
                model,
                iter(weights_iter),
                is_checkpoint_format=is_checkpoint_format,
            )
        else:
            _inplace_mod.reload_weights(
                vllm_config,
                model,
                iter(weights_iter),
                None,
                is_checkpoint_format,
            )
    finally:
        flush_and_reset_expert_stager()
        for mod, bname, buf in saved_non_persistent:
            if bname not in mod._buffers or (
                buf is not None and mod._buffers[bname] is None
            ):
                mod.register_buffer(bname, buf, persistent=False)


def _expand_touched_prefixes(
    norm_names: Iterable[str],
    reverse_packed_map: Mapping[str, set[str]] | None = None,
) -> set[str]:
    """Compute live module prefixes touched by normalized fallback tensor names."""
    touched: set[str] = set()
    for name in norm_names:
        if "." not in name:
            continue
        mod_pfx = name.rpartition(".")[0]
        touched.add(mod_pfx)
        if reverse_packed_map:
            parent, sep, leaf = mod_pfx.rpartition(".")
            for packed_leaf in reverse_packed_map.get(leaf, ()):
                touched.add(f"{parent}{sep}{packed_leaf}" if sep else packed_leaf)
    return touched


def _run_fallback_weights(
    vllm_config: Any,
    model: nn.Module,
    fallback_weights: list[tuple[str, torch.Tensor]],
    *,
    is_checkpoint_format: bool,
    touched_prefixes: set[str] | None = None,
) -> None:
    """Safely reload quantized/custom weights via per-module reset + stock reload."""
    if not fallback_weights:
        return
    # Identify ONLY the modules touched by fallback_weights so we never wipe
    # _tpu_weight_flipped or _tpu_online_fp8_processed on untouched modules.
    if touched_prefixes is None:
        touched_prefixes = {
            name.rpartition(".")[0] for name, _ in fallback_weights if "." in name
        }
    _invoke_guarded_inplace_reload(
        vllm_config,
        model,
        fallback_weights,
        is_checkpoint_format=is_checkpoint_format,
        touched_prefixes=touched_prefixes,
    )


def _refresh_derived_buffers(
    model: nn.Module,
    dirty_prefixes: set[str],
) -> None:
    """Re-sync derived buffers (GDN conv1d fresh_buffer, fused MoE decode shared)."""
    if not dirty_prefixes:
        return
    fresh_buffer_fn = None
    for mod_name, mod in model.named_modules():
        if not any(
            dp == mod_name or dp.startswith(mod_name + ".")
            for dp in dirty_prefixes
        ):
            continue
        # GDN conv1d requires fresh_buffer backing to avoid tt_jit_as_strided.
        # Refresh only when conv1d itself was updated (not unrelated GDN linears).
        conv1d = getattr(mod, "conv1d", None)
        mod_cls = type(mod).__name__
        if conv1d is not None and ("GatedDeltaNet" in mod_cls or "Gdn" in mod_cls):
            conv1d_pfx = f"{mod_name}.conv1d" if mod_name else "conv1d"
            if any(
                dp == conv1d_pfx or dp.startswith(conv1d_pfx + ".")
                for dp in dirty_prefixes
            ):
                w = getattr(conv1d, "weight", None)
                if w is not None:
                    if fresh_buffer_fn is None:
                        from vllm_torchtpu.utils import fresh_buffer as fresh_buffer_fn
                    w.data = fresh_buffer_fn(w)


def _infer_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def _reload_from_mapped_reader(
    vllm_config: Any,
    model: nn.Module,
    plan: ModelReloadPlan,
    reader: MappedSafetensorsReader,
    *,
    is_checkpoint_format: bool,
    drop_vision_weights: bool,
    window_bytes: int,
    stats: FastReloadStats,
) -> None:
    effective_kernel_fmt = (not is_checkpoint_format) or reader.is_tpu_kernel_format
    stats.is_kernel_format = effective_kernel_fmt
    device = _infer_model_device(model)
    budget = max(1, window_bytes)
    base_step_id = reader.metadata.get(BASE_STEP_ID_META_KEY)
    step_id = reader.metadata.get(STEP_ID_META_KEY)
    if base_step_id is not None and plan.last_step_id != base_step_id:
        raise ValueError(
            f"Delta reload base_step_id mismatch: checkpoint requires "
            f"{base_step_id!r}, live model is at {plan.last_step_id!r}. "
            "Perform a full keyframe reload to re-establish baseline."
        )

    def _commit_step_id() -> None:
        if step_id is not None:
            plan.last_step_id = step_id
        elif base_step_id is None:
            plan.last_step_id = None

    # Pure pre-sharded kernel-format directory (is_checkpoint_format=False):
    # copy exact-shape live parameters directly with non_blocking=True + 1 sync!
    if not is_checkpoint_format:
        param_map = dict(model.named_parameters())
        hold_refs: list[torch.Tensor] = []
        held_b = 0
        dirty_pfxs: set[str] = set()
        kernel_eids: dict[str, list[int]] = {}
        # Pre-scan optional expert_ids tensors so partial kernel deltas work
        # regardless of tensor order inside the safetensors file.
        for ref in reader.entries:
            norm = plan.normalize_name(
                ref.name, drop_vision_weights=drop_vision_weights
            )
            if norm is None:
                continue
            resolved = plan.resolve(norm)
            if (
                resolved is not None
                and resolved.kind == "moe_fused"
                and resolved.shard_key == "expert_ids"
            ):
                kernel_eids[resolved.target.prefix] = [
                    int(x) for x in reader.view(ref).reshape(-1).tolist()
                ]
        # Poison last_step_id before the first live parameter mutation so a
        # mid-apply failure cannot leave a stale step_id accepting delta retries.
        plan.last_step_id = None
        for ref in reader.entries:
            norm = plan.normalize_name(
                ref.name, drop_vision_weights=drop_vision_weights
            )
            if norm is None:
                continue
            p = param_map.get(norm)
            if p is not None and ref.shape == tuple(p.shape):
                src = reader.view(ref)
                if src.dtype != p.dtype or not src.is_contiguous():
                    src = src.to(dtype=p.dtype).contiguous()
                hold_refs.append(src)
                held_b += int(src.numel()) * int(src.element_size())
                p.data.copy_(src, non_blocking=True)
                stats.n_fast_tensors += 1
                stats.n_dense_params_updated += 1
                dirty_pfxs.add(norm.rpartition(".")[0])
                if held_b >= budget:
                    t_s0 = time.perf_counter()
                    _sync_device(device)
                    stats.t_sync_s += time.perf_counter() - t_s0
                    hold_refs.clear()
                    held_b = 0
                continue
            resolved = plan.resolve(norm)
            if resolved is not None and resolved.kind == "moe_fused":
                if resolved.shard_key == "expert_ids":
                    stats.n_fast_tensors += 1
                    continue
                src = reader.view(ref)
                prev_len = len(hold_refs)
                n_exp = _apply_fused_moe_tensor(
                    resolved.target,
                    resolved.shard_key,
                    src,
                    is_kernel_format=True,
                    hold_cpu_refs=hold_refs,
                    expert_ids=kernel_eids.get(resolved.target.prefix),
                )
                for t in hold_refs[prev_len:]:
                    held_b += int(t.numel()) * int(t.element_size())
                stats.n_fast_tensors += 1
                if n_exp > 0:
                    stats.n_moe_layers_updated += 1
                    stats.n_moe_experts_updated += n_exp
                    dirty_pfxs.add(resolved.target.prefix)
                if held_b >= budget:
                    t_s0 = time.perf_counter()
                    _sync_device(device)
                    stats.t_sync_s += time.perf_counter() - t_s0
                    hold_refs.clear()
                    held_b = 0
        if hold_refs:
            t_s0 = time.perf_counter()
            _sync_device(device)
            stats.t_sync_s += time.perf_counter() - t_s0
            hold_refs.clear()
        _refresh_derived_buffers(model, dirty_pfxs)
        _commit_step_id()
        return

    # Group tensor refs by target in O(N) without touching tensor data yet!
    moe_w13_refs: dict[str, dict[int, list[_TensorRef | None]]] = {}
    moe_w2_refs: dict[str, dict[int, _TensorRef]] = {}
    moe_w13_b_refs: dict[str, dict[int, list[_TensorRef | None]]] = {}
    moe_w2_b_refs: dict[str, dict[int, _TensorRef]] = {}
    moe_fused_refs: list[tuple[_MoETarget, str, str | None, _TensorRef]] = []
    moe_fused_expert_ids_refs: dict[tuple[int, str, str | None], _TensorRef] = {}
    moe_fused_expert_ids_by_tag: dict[tuple[str, str | None], _TensorRef] = {}
    moe_xor_groups: dict[tuple[str, str | None, str], dict[str, _TensorRef]] = {}
    moe_xor_targets: dict[tuple[str, str | None, str], _MoETarget] = {}
    linear_w_refs: dict[str, dict[Any, _TensorRef]] = {}
    linear_b_refs: dict[str, dict[Any, _TensorRef]] = {}
    vocab_refs: list[tuple[_VocabEmbedTarget, _TensorRef]] = []
    vocab_xor_groups: dict[tuple[str, str], dict[str, _TensorRef]] = {}
    vocab_xor_targets: dict[str, _VocabEmbedTarget] = {}
    direct_refs: list[tuple[_DirectCopyTarget, str, str, _TensorRef]] = []
    fallback_refs: list[tuple[str, str, _TensorRef]] = []

    for ref in reader.entries:
        norm_res = plan.normalize_name_and_shard(
            ref.name, drop_vision_weights=drop_vision_weights
        )
        if norm_res is None:
            continue
        fb_name, norm, mapped_sid = norm_res
        resolved = plan.resolve(norm, mapped_shard_id=mapped_sid)
        if resolved is None:
            fallback_refs.append((fb_name, norm, ref))
            continue
        if resolved.kind == "moe_expert":
            moe: _MoETarget = resolved.target
            assert resolved.global_eid is not None
            local_slots = moe.global_to_local.get(resolved.global_eid)
            if not local_slots:
                stats.n_skipped_nonlocal += 1
                continue
            stats.n_fast_tensors += 1
            sid = resolved.shard_key
            if not resolved.is_bias:
                if sid in ("w1", "w3"):
                    slot_map = moe_w13_refs.setdefault(moe.prefix, {})
                    slot_idx = 0 if sid == "w1" else 1
                    for loc in local_slots:
                        pair = slot_map.setdefault(loc, [None, None])
                        pair[slot_idx] = ref
                elif sid == "w2":
                    slot_map2 = moe_w2_refs.setdefault(moe.prefix, {})
                    for loc in local_slots:
                        slot_map2[loc] = ref
            else:
                if sid in ("w1", "w3"):
                    slot_map_b = moe_w13_b_refs.setdefault(moe.prefix, {})
                    slot_idx = 0 if sid == "w1" else 1
                    for loc in local_slots:
                        pair = slot_map_b.setdefault(loc, [None, None])
                        pair[slot_idx] = ref
                elif sid == "w2":
                    slot_map_b2 = moe_w2_b_refs.setdefault(moe.prefix, {})
                    for loc in local_slots:
                        slot_map_b2[loc] = ref
        elif resolved.kind == "moe_fused":
            stats.n_fast_tensors += 1
            if resolved.shard_key == "expert_ids":
                moe_fused_expert_ids_refs[
                    (ref.file_idx, resolved.target.prefix, resolved.chunk_tag)
                ] = ref
                moe_fused_expert_ids_by_tag[
                    (resolved.target.prefix, resolved.chunk_tag)
                ] = ref
            else:
                moe_fused_refs.append(
                    (resolved.target, resolved.shard_key, resolved.chunk_tag, ref)
                )
        elif resolved.kind == "moe_sparse_xor":
            which, sub_kind = resolved.shard_key
            gkey = (resolved.target.prefix, resolved.chunk_tag, which)
            moe_xor_groups.setdefault(gkey, {})[sub_kind] = ref
            moe_xor_targets[gkey] = resolved.target
        elif resolved.kind == "linear":
            stats.n_fast_tensors += 1
            linear_w_refs.setdefault(resolved.target.prefix, {})[
                resolved.shard_key
            ] = ref
        elif resolved.kind == "linear_bias":
            stats.n_fast_tensors += 1
            linear_b_refs.setdefault(resolved.target.prefix, {})[
                resolved.shard_key
            ] = ref
        elif resolved.kind == "vocab":
            stats.n_fast_tensors += 1
            vocab_refs.append((resolved.target, ref))
        elif resolved.kind == "vocab_sparse_xor":
            assert resolved.chunk_tag is not None
            vkey = (resolved.target.prefix, resolved.chunk_tag)
            vocab_xor_groups.setdefault(vkey, {})[resolved.shard_key] = ref
            vocab_xor_targets[resolved.target.prefix] = resolved.target
        elif resolved.kind == "direct":
            stats.n_fast_tensors += 1
            direct_refs.append((resolved.target, fb_name, norm, ref))

    # Pre-resolve expert_ids and validate sparse_xor_v1 contracts atomically
    # BEFORE mutating any parameter so mismatched/malformed deltas leave live
    # weights untouched.
    fused_eids_by_file: dict[tuple[int, str, str | None], list[int]] = {
        k: [int(x) for x in reader.view(eref).tolist()]
        for k, eref in moe_fused_expert_ids_refs.items()
    }
    fused_eids_by_tag: dict[tuple[str, str | None], list[int]] = {
        k: [int(x) for x in reader.view(eref).tolist()]
        for k, eref in moe_fused_expert_ids_by_tag.items()
    }

    def _lookup_eids(
        moe_i: _MoETarget, ctag: str | None, ref_i: _TensorRef
    ) -> list[int] | None:
        eids = fused_eids_by_file.get((ref_i.file_idx, moe_i.prefix, ctag))
        if eids is not None:
            return eids
        eids = fused_eids_by_tag.get((moe_i.prefix, ctag))
        if eids is not None or ctag is None:
            return eids
        return fused_eids_by_file.get((ref_i.file_idx, moe_i.prefix, None))

    local_moe_xor_items: list[
        tuple[_MoETarget, nn.Parameter, _TensorRef, _TensorRef, bool, bool]
    ] = []
    for (pfx, ctag, which), ref_map in sorted(moe_xor_groups.items()):
        moe_i = moe_xor_targets[(pfx, ctag, which)]
        sample_ref = next(iter(ref_map.values()))
        eids_i = _lookup_eids(moe_i, ctag, sample_ref)
        if eids_i is not None and not any(
            int(e) in moe_i.global_to_local for e in eids_i
        ):
            stats.n_skipped_nonlocal += len(ref_map)
            continue
        idx_ref = ref_map.get("idx_z") or ref_map.get("idx")
        val_ref = ref_map.get("val_z") or ref_map.get("val")
        if idx_ref is None or val_ref is None:
            raise ValueError(
                f"Incomplete sparse_xor_v1 pair for {pfx}.{which}.{ctag}: "
                f"keys={sorted(ref_map)}"
            )
        param_i = moe_i.w13_weight if which == "w13" else moe_i.w2_weight
        if param_i.element_size() != 2:
            raise ValueError(
                f"sparse_xor_v1 requires 2-byte MoE weight, got {param_i.dtype} "
                f"for {pfx}.{which}."
            )
        if moe_i.pad_size != 0:
            raise ValueError(
                f"sparse_xor_v1 requires pad_size==0 for {pfx}, got {moe_i.pad_size}."
            )
        if eids_i is not None:
            expected_slots = [[i] for i in range(moe_i.local_num_experts)]
            actual_slots = [moe_i.global_to_local.get(int(e)) for e in eids_i]
            if (
                len(eids_i) != moe_i.local_num_experts
                or actual_slots != expected_slots
            ):
                raise ValueError(
                    f"sparse_xor_v1 expert_ids layout mismatch for {pfx}.{ctag}; "
                    "perform a full keyframe reload."
                )
        elif not _is_identity_expert_map(moe_i):
            raise ValueError(
                f"sparse_xor_v1 missing expert_ids for non-identity MoE map {pfx}."
            )
        stats.n_fast_tensors += 2
        local_moe_xor_items.append(
            (
                moe_i,
                param_i,
                idx_ref,
                val_ref,
                "idx_z" in ref_map,
                "val_z" in ref_map,
            )
        )

    local_vocab_xor_items: list[
        tuple[_VocabEmbedTarget, _TensorRef, _TensorRef, bool, bool]
    ] = []
    for (pfx, ctag), ref_map in sorted(vocab_xor_groups.items()):
        vt_i = vocab_xor_targets[pfx]
        rank_k = int(ctag[1:])
        if rank_k != vt_i.tp_rank:
            stats.n_skipped_nonlocal += len(ref_map)
            continue
        idx_ref = ref_map.get("idx_z") or ref_map.get("idx")
        val_ref = ref_map.get("val_z") or ref_map.get("val")
        if idx_ref is None or val_ref is None:
            raise ValueError(
                f"Incomplete sparse_xor_v1 vocab pair for {pfx}.{ctag}: "
                f"keys={sorted(ref_map)}"
            )
        if vt_i.weight.element_size() != 2:
            raise ValueError(
                f"sparse_xor_v1 requires 2-byte vocab weight, got "
                f"{vt_i.weight.dtype} for {pfx}."
            )
        stats.n_fast_tensors += 2
        local_vocab_xor_items.append(
            (vt_i, idx_ref, val_ref, "idx_z" in ref_map, "val_z" in ref_map)
        )

    dirty_prefixes: set[str] = set()
    dirty_moe_layers: set[str] = set()
    hold_cpu_refs: list[torch.Tensor] = []
    held_bytes = 0

    def _track_held(prev_len: int) -> None:
        nonlocal held_bytes
        for t in hold_cpu_refs[prev_len:]:
            held_bytes += int(t.numel()) * int(t.element_size())

    def _flush_window() -> None:
        nonlocal held_bytes
        if not hold_cpu_refs:
            return
        t_s0 = time.perf_counter()
        _sync_device(device)
        stats.t_sync_s += time.perf_counter() - t_s0
        hold_cpu_refs.clear()
        held_bytes = 0

    # All pre-mutation validations (base_step_id, sparse_xor_v1 layout/pairs)
    # have passed. Poison last_step_id BEFORE the first live parameter mutation
    # so any mid-apply error (e.g. corrupt zlib payload after partial XOR apply)
    # forces callers onto a full keyframe instead of retrying non-idempotent XOR.
    plan.last_step_id = None

    # 1. Pipelined MoE per-expert gather (CPU thread pool) + async TPU upload/transform!
    dirty_moe_prefixes = sorted(
        set(moe_w13_refs)
        | set(moe_w2_refs)
        | set(moe_w13_b_refs)
        | set(moe_w2_b_refs)
    )
    if dirty_moe_prefixes:
        pool = _get_gather_pool()

        def _estimate_layer_bytes(pfx: str) -> int:
            moe = plan.moe_targets[pfx]
            n13 = len(moe_w13_refs.get(pfx, ()))
            n2 = len(moe_w2_refs.get(pfx, ()))
            es = moe.w13_weight.element_size()
            return (
                n13 * 2 * moe.intermediate_size_per_partition * moe.hidden_size * es
                + n2 * moe.hidden_size * moe.intermediate_size_per_partition * es
            )

        def _gather_layer_from_reader(pfx: str) -> dict[str, Any]:
            moe = plan.moe_targets[pfx]
            w13_p = {
                loc: (
                    reader.view(pair[0]) if pair[0] is not None else None,
                    reader.view(pair[1]) if pair[1] is not None else None,
                )
                for loc, pair in moe_w13_refs.get(pfx, {}).items()
            }
            w2_i = {
                loc: reader.view(r)
                for loc, r in moe_w2_refs.get(pfx, {}).items()
            }
            w13_bp = {
                loc: (
                    reader.view(pair[0]) if pair[0] is not None else None,
                    reader.view(pair[1]) if pair[1] is not None else None,
                )
                for loc, pair in moe_w13_b_refs.get(pfx, {}).items()
            }
            w2_bi = {
                loc: reader.view(r)
                for loc, r in moe_w2_b_refs.get(pfx, {}).items()
            }
            return _gather_moe_layer_cpu(moe, w13_p, w2_i, w13_bp, w2_bi)

        # Group layers into byte-budgeted windows (~2 GiB/rank): full 48L uses ~4
        # syncs while 16-expert delta across all 48L fits in a single sync window!
        windows: list[list[str]] = []
        cur_win: list[str] = []
        cur_bytes = 0
        budget = max(1, window_bytes)
        for pfx in dirty_moe_prefixes:
            est = max(1, _estimate_layer_bytes(pfx))
            if cur_win and cur_bytes + est > budget:
                windows.append(cur_win)
                cur_win = []
                cur_bytes = 0
            cur_win.append(pfx)
            cur_bytes += est
        if cur_win:
            windows.append(cur_win)

        # Double-buffer windows: submit window w+1 CPU gather BEFORE flushing
        # window w so host slicing overlaps TPU DMA/transpose/sync!
        cur_futs: list[tuple[str, Future[dict[str, Any]]]] = [
            (pfx, pool.submit(_gather_layer_from_reader, pfx))
            for pfx in windows[0]
        ]
        for w_idx in range(len(windows)):
            t_g0 = time.perf_counter()
            for pfx, fut in cur_futs:
                gathered = fut.result()
                stats.t_cpu_gather_s += time.perf_counter() - t_g0
                t_x0 = time.perf_counter()
                moe = plan.moe_targets[pfx]
                prev_len = len(hold_cpu_refs)
                n_exp = _enqueue_moe_layer_tpu(moe, gathered, hold_cpu_refs)
                _track_held(prev_len)
                stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
                dirty_moe_layers.add(pfx)
                stats.n_moe_experts_updated += n_exp
                dirty_prefixes.add(pfx)
                t_g0 = time.perf_counter()
            if w_idx + 1 < len(windows):
                cur_futs = [
                    (pfx, pool.submit(_gather_layer_from_reader, pfx))
                    for pfx in windows[w_idx + 1]
                ]
            _flush_window()

    # 2. Fused 3D MoE tensors (HF 3D or pre-transposed TPU kernel format)
    # Parallelize CPU TP-slicing across `_get_gather_pool()` + double-buffer windows!
    dirty_fused_slots: dict[str, set[int]] = {}
    if moe_fused_refs:
        pool = _get_gather_pool()

        # Pre-filter non-local chunks BEFORE staging/windowing so EP=8 ranks
        # skip 7/8 of chunks in O(1) without ever touching their tensor bytes!
        local_fused_refs: list[
            tuple[_MoETarget, str, str | None, _TensorRef, list[int] | None]
        ] = []
        for moe_i, skey_i, ctag_i, ref_i in moe_fused_refs:
            eids_i = _lookup_eids(moe_i, ctag_i, ref_i)
            if eids_i is not None and not any(
                int(e) in moe_i.global_to_local for e in eids_i
            ):
                stats.n_skipped_nonlocal += 1
                continue
            local_fused_refs.append((moe_i, skey_i, ctag_i, ref_i, eids_i))

        budget = max(1, window_bytes)
        f_windows: list[
            list[tuple[_MoETarget, str, str | None, _TensorRef, list[int] | None]]
        ] = []
        cur_fw: list[
            tuple[_MoETarget, str, str | None, _TensorRef, list[int] | None]
        ] = []
        cur_fb = 0
        for item in local_fused_refs:
            moe_i, skey_i, ctag_i, ref_i, _ = item
            est = max(1, ref_i.nbytes // max(1, moe_i.tp_size))
            if cur_fw and cur_fb + est > budget:
                f_windows.append(cur_fw)
                cur_fw = []
                cur_fb = 0
            cur_fw.append(item)
            cur_fb += est
        if cur_fw:
            f_windows.append(cur_fw)

        def _prep_fused(
            item: tuple[_MoETarget, str, str | None, _TensorRef, list[int] | None],
        ) -> tuple[_MoETarget, tuple[str, torch.Tensor, list[int]] | None]:
            moe_i, skey_i, _, ref_i, eids_i = item
            src = reader.view(ref_i)
            return moe_i, _prepare_fused_moe_cpu(
                moe_i,
                skey_i,
                src,
                is_kernel_format=effective_kernel_fmt,
                expert_ids=eids_i,
            )

        if f_windows:
            arena_bytes = _resolve_arena_bytes()
            hbm_arena = (
                _HbmStagingArena(device, arena_bytes, _flush_window)
                if arena_bytes > 0
                else None
            )
            try:
                cur_ffuts = [pool.submit(_prep_fused, item) for item in f_windows[0]]
                for fw_idx in range(len(f_windows)):
                    t_g0 = time.perf_counter()
                    for fut in cur_ffuts:
                        moe_i, prepared = fut.result()
                        stats.t_cpu_gather_s += time.perf_counter() - t_g0
                        t_x0 = time.perf_counter()
                        prev_len = len(hold_cpu_refs)
                        n_exp = _enqueue_fused_moe_tpu(
                            moe_i, prepared, hold_cpu_refs, arena=hbm_arena
                        )
                        _track_held(prev_len)
                        stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
                        if n_exp > 0 and prepared is not None:
                            dirty_moe_layers.add(moe_i.prefix)
                            dirty_fused_slots.setdefault(moe_i.prefix, set()).update(
                                prepared[2]
                            )
                            dirty_prefixes.add(moe_i.prefix)
                        t_g0 = time.perf_counter()
                    if fw_idx + 1 < len(f_windows):
                        cur_ffuts = [
                            pool.submit(_prep_fused, item)
                            for item in f_windows[fw_idx + 1]
                        ]
                    if hbm_arena is not None:
                        hbm_arena.flush_and_reset()
                    else:
                        _flush_window()
            finally:
                if hbm_arena is not None:
                    hbm_arena.release()

    # 2b. Sparse 16-bit XOR MoE deltas (``sparse_xor_v1``)
    if local_moe_xor_items:
        pool = _get_gather_pool()
        x_windows: list[
            list[tuple[_MoETarget, nn.Parameter, _TensorRef, _TensorRef, bool, bool]]
        ] = []
        cur_xw: list[
            tuple[_MoETarget, nn.Parameter, _TensorRef, _TensorRef, bool, bool]
        ] = []
        cur_xb = 0
        for x_item in local_moe_xor_items:
            _, _, idx_r, val_r, idx_c, val_c = x_item
            # Conservatively estimate uncompressed host buffer size (~4x compressed).
            est = max(
                1,
                idx_r.nbytes * (4 if idx_c else 1) + val_r.nbytes * (4 if val_c else 1),
            )
            if cur_xw and cur_xb + est > budget:
                x_windows.append(cur_xw)
                cur_xw = []
                cur_xb = 0
            cur_xw.append(x_item)
            cur_xb += est
        if cur_xw:
            x_windows.append(cur_xw)

        def _prep_moe_xor(
            x_item: tuple[_MoETarget, nn.Parameter, _TensorRef, _TensorRef, bool, bool],
        ) -> tuple[_MoETarget, nn.Parameter, torch.Tensor, torch.Tensor]:
            moe_i, param_i, idx_r, val_r, idx_c, val_c = x_item
            idx_t, val_i16 = _decode_sparse_xor_pair(
                reader,
                idx_r,
                val_r,
                idx_compressed=idx_c,
                val_compressed=val_c,
                n_elem=int(param_i.numel()),
            )
            return moe_i, param_i, idx_t, val_i16

        cur_xfuts = [pool.submit(_prep_moe_xor, it) for it in x_windows[0]]
        for xw_idx in range(len(x_windows)):
            t_g0 = time.perf_counter()
            for fut in cur_xfuts:
                moe_i, param_i, idx_t, val_i16 = fut.result()
                stats.t_cpu_gather_s += time.perf_counter() - t_g0
                t_x0 = time.perf_counter()
                prev_len = len(hold_cpu_refs)
                mutated = _enqueue_sparse_xor_tpu(
                    param_i, idx_t, val_i16, hold_cpu_refs
                )
                _track_held(prev_len)
                stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
                dirty_moe_layers.add(moe_i.prefix)
                dirty_fused_slots.setdefault(moe_i.prefix, set()).update(
                    range(moe_i.local_num_experts)
                )
                if mutated:
                    dirty_prefixes.add(moe_i.prefix)
                t_g0 = time.perf_counter()
            if xw_idx + 1 < len(x_windows):
                cur_xfuts = [
                    pool.submit(_prep_moe_xor, it) for it in x_windows[xw_idx + 1]
                ]
            _flush_window()

    for slots_set in dirty_fused_slots.values():
        stats.n_moe_experts_updated += len(slots_set)

    stats.n_moe_layers_updated = len(dirty_moe_layers)

    # 3. Dense linear layers (QKV, MergedColumn, Column, Row, Replicated)
    dirty_linears = sorted(set(linear_w_refs) | set(linear_b_refs))
    if dirty_linears:
        for pfx in dirty_linears:
            t_x0 = time.perf_counter()
            lt = plan.linear_targets[pfx]
            w_sh = {
                sid: reader.view(r)
                for sid, r in linear_w_refs.get(pfx, {}).items()
            }
            b_sh = {
                sid: reader.view(r)
                for sid, r in linear_b_refs.get(pfx, {}).items()
            }
            prev_len = len(hold_cpu_refs)
            stats.n_dense_params_updated += _apply_linear_target(
                lt, w_sh, b_sh, hold_cpu_refs
            )
            _track_held(prev_len)
            stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
            dirty_prefixes.add(pfx)
            if held_bytes >= budget:
                _flush_window()

    # 4. Vocab embeddings / LM head
    if vocab_refs:
        for vt, ref in vocab_refs:
            t_x0 = time.perf_counter()
            prev_len = len(hold_cpu_refs)
            _apply_vocab_target(vt, reader.view(ref), hold_cpu_refs)
            _track_held(prev_len)
            stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
            stats.n_dense_params_updated += 1
            dirty_prefixes.add(vt.prefix)
            if held_bytes >= budget:
                _flush_window()

    # 4b. Sparse 16-bit XOR vocab deltas (``sparse_xor_v1``)
    if local_vocab_xor_items:
        pool = _get_gather_pool()

        def _prep_vocab_xor(
            v_item: tuple[_VocabEmbedTarget, _TensorRef, _TensorRef, bool, bool],
        ) -> tuple[_VocabEmbedTarget, torch.Tensor, torch.Tensor]:
            vt_i, idx_r, val_r, idx_c, val_c = v_item
            idx_t, val_i16 = _decode_sparse_xor_pair(
                reader,
                idx_r,
                val_r,
                idx_compressed=idx_c,
                val_compressed=val_c,
                n_elem=int(vt_i.weight.numel()),
            )
            return vt_i, idx_t, val_i16

        vfuts = [pool.submit(_prep_vocab_xor, it) for it in local_vocab_xor_items]
        t_g0 = time.perf_counter()
        for fut in vfuts:
            vt_i, idx_t, val_i16 = fut.result()
            stats.t_cpu_gather_s += time.perf_counter() - t_g0
            t_x0 = time.perf_counter()
            prev_len = len(hold_cpu_refs)
            _enqueue_sparse_xor_tpu(vt_i.weight, idx_t, val_i16, hold_cpu_refs)
            _track_held(prev_len)
            stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
            stats.n_dense_params_updated += 1
            dirty_prefixes.add(vt_i.prefix)
            if held_bytes >= budget:
                _flush_window()
            t_g0 = time.perf_counter()

    # 5. Direct-copy parameters (norms, biases, etc.)
    if direct_refs:
        for dt, fb_name, norm, ref in direct_refs:
            t_x0 = time.perf_counter()
            src = reader.view(ref)
            if dt.router_order is not None:
                src = src[list(dt.router_order)]
            if tuple(src.shape) != tuple(dt.param.shape):
                # Defensive fallback if a custom sharded 1D param slipped into direct_targets.
                stats.n_fast_tensors -= 1
                fallback_refs.append((fb_name, norm, ref))
                continue
            if src.dtype != dt.param.dtype or not src.is_contiguous():
                src = src.to(dtype=dt.param.dtype).contiguous()
            prev_len = len(hold_cpu_refs)
            hold_cpu_refs.append(src)
            dt.param.data.copy_(src, non_blocking=True)
            _track_held(prev_len)
            stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
            stats.n_dense_params_updated += 1
            dirty_prefixes.add(dt.name.rpartition(".")[0])
            if held_bytes >= budget:
                _flush_window()

    _flush_window()

    # 6. Fallback weights (quantized / custom modules)
    if fallback_refs:
        t_f0 = time.perf_counter()
        fb_materialized = [
            (fb_name, reader.view(ref).clone()) for fb_name, _, ref in fallback_refs
        ]
        fb_touched = _expand_touched_prefixes(
            (norm for _, norm, _ in fallback_refs), plan.reverse_packed_map
        )
        stats.n_fallback_tensors = len(fb_materialized)
        _run_fallback_weights(
            vllm_config,
            model,
            fb_materialized,
            is_checkpoint_format=is_checkpoint_format,
            touched_prefixes=fb_touched,
        )
        dirty_prefixes.update(fb_touched)
        stats.t_fallback_s += time.perf_counter() - t_f0

    _refresh_derived_buffers(model, dirty_prefixes)
    _commit_step_id()

    # Detect whether this reload was partial
    total_model_params = len(plan.linear_targets) + len(plan.vocab_targets) + len(
        plan.direct_targets
    )
    if plan.moe_targets:
        unique_moes = {id(m): m for m in plan.moe_targets.values()}.values()
        expected_moe_experts = sum(m.local_num_experts for m in unique_moes)
        if (
            stats.n_moe_experts_updated < expected_moe_experts
            or stats.n_dense_params_updated < total_model_params
        ):
            stats.is_partial = True
    elif stats.n_dense_params_updated < total_model_params:
        stats.is_partial = True


def _reload_from_iterator(
    vllm_config: Any,
    model: nn.Module,
    plan: ModelReloadPlan,
    weights_iterator: Iterable[tuple[str, torch.Tensor]],
    *,
    is_checkpoint_format: bool,
    drop_vision_weights: bool,
    window_bytes: int,
    stats: FastReloadStats,
) -> None:
    """Fast streaming reload from an arbitrary ``(name, tensor)`` iterator."""
    plan.last_step_id = None
    device = _infer_model_device(model)
    stats.is_kernel_format = not is_checkpoint_format
    hold_cpu_refs: list[torch.Tensor] = []
    held_bytes = 0
    dirty_prefixes: set[str] = set()
    dirty_moe_layers: set[str] = set()
    budget = max(1, window_bytes)

    def _track_held(prev_len: int) -> None:
        nonlocal held_bytes
        for t in hold_cpu_refs[prev_len:]:
            held_bytes += int(t.numel()) * int(t.element_size())

    def _flush_window() -> None:
        nonlocal held_bytes
        if not hold_cpu_refs:
            return
        t_s0 = time.perf_counter()
        _sync_device(device)
        stats.t_sync_s += time.perf_counter() - t_s0
        hold_cpu_refs.clear()
        held_bytes = 0

    if not is_checkpoint_format:
        # Fast direct kernel-format iterator path with bounded window_bytes
        # and order-independent expert_ids pairing for partial fused MoE deltas.
        param_map = dict(model.named_parameters())
        iter_kernel_eids: dict[str, list[int]] = {}
        iter_kernel_pending: dict[str, list[tuple[_MoETarget, str, torch.Tensor]]] = {}

        def _apply_iter_kernel_moe(
            moe_t: _MoETarget,
            skey: str,
            ten: torch.Tensor,
            eids: list[int] | None,
        ) -> None:
            t_x0 = time.perf_counter()
            prev_len = len(hold_cpu_refs)
            n_exp = _apply_fused_moe_tensor(
                moe_t,
                skey,
                ten,
                is_kernel_format=True,
                hold_cpu_refs=hold_cpu_refs,
                expert_ids=eids,
            )
            _track_held(prev_len)
            stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
            if n_exp > 0:
                if moe_t.prefix not in dirty_moe_layers:
                    dirty_moe_layers.add(moe_t.prefix)
                    stats.n_moe_experts_updated += n_exp
                dirty_prefixes.add(moe_t.prefix)
            if held_bytes >= budget:
                _flush_window()

        for raw_name, tensor in weights_iterator:
            norm = plan.normalize_name(
                raw_name, drop_vision_weights=drop_vision_weights
            )
            if norm is None:
                continue
            p = param_map.get(norm)
            if p is not None and tuple(tensor.shape) == tuple(p.shape):
                src = tensor if tensor.is_contiguous() else tensor.contiguous()
                if src.dtype != p.dtype:
                    src = src.to(dtype=p.dtype)
                prev_len = len(hold_cpu_refs)
                hold_cpu_refs.append(src)
                p.data.copy_(src, non_blocking=True)
                _track_held(prev_len)
                stats.n_fast_tensors += 1
                stats.n_dense_params_updated += 1
                dirty_prefixes.add(norm.rpartition(".")[0])
                if held_bytes >= budget:
                    _flush_window()
                continue
            resolved = plan.resolve(norm)
            if resolved is not None and resolved.kind == "moe_fused":
                stats.n_fast_tensors += 1
                pfx = resolved.target.prefix
                if resolved.shard_key == "expert_ids":
                    eids = [int(x) for x in tensor.reshape(-1).tolist()]
                    iter_kernel_eids[pfx] = eids
                    for m_t, sk, pend_t in iter_kernel_pending.pop(pfx, ()):
                        _apply_iter_kernel_moe(m_t, sk, pend_t, eids)
                    continue
                if pfx in iter_kernel_eids:
                    _apply_iter_kernel_moe(
                        resolved.target,
                        resolved.shard_key,
                        tensor,
                        iter_kernel_eids[pfx],
                    )
                elif tensor.shape[0] < resolved.target.global_num_experts:
                    # Partial fused delta arrived before its expert_ids tensor.
                    iter_kernel_pending.setdefault(pfx, []).append(
                        (resolved.target, resolved.shard_key, tensor.clone())
                    )
                else:
                    _apply_iter_kernel_moe(
                        resolved.target, resolved.shard_key, tensor, None
                    )
        for pfx, pending_list in iter_kernel_pending.items():
            eids = iter_kernel_eids.get(pfx)
            if eids is None:
                raise ValueError(
                    f"Partial fused MoE tensor for {pfx!r} streamed without "
                    "matching expert_ids tensor."
                )
            for m_t, sk, pend_t in pending_list:
                _apply_iter_kernel_moe(m_t, sk, pend_t, eids)
        _flush_window()
        stats.n_moe_layers_updated = len(dirty_moe_layers)
        _refresh_derived_buffers(model, dirty_prefixes)
        return

    # Checkpoint-format streaming iterator: stage per-MoE-layer on CPU and
    # flush each MoE layer as soon as all its local experts land (or at end).
    moe_w13_bufs: dict[str, dict[int, list[torch.Tensor | None]]] = {}
    moe_w2_bufs: dict[str, dict[int, torch.Tensor]] = {}
    moe_w13_b_bufs: dict[str, dict[int, list[torch.Tensor | None]]] = {}
    moe_w2_b_bufs: dict[str, dict[int, torch.Tensor]] = {}
    moe_w13_complete: dict[str, int] = {}
    moe_w2_complete: dict[str, int] = {}
    moe_fused_eids: dict[str, list[int]] = {}
    moe_fused_pending: dict[str, list[tuple[_MoETarget, str, torch.Tensor]]] = {}
    linear_w_bufs: dict[str, dict[Any, torch.Tensor]] = {}
    linear_b_bufs: dict[str, dict[Any, torch.Tensor]] = {}
    fallback_weights: list[tuple[str, torch.Tensor]] = []
    fallback_norms: list[str] = []

    def _apply_iter_fused_moe(
        moe_t: _MoETarget,
        skey: str,
        ten: torch.Tensor,
        eids: list[int] | None,
    ) -> None:
        is_kn = skey in ("kernel_w13", "kernel_w2")
        if is_kn:
            stats.is_kernel_format = True
        t_x0 = time.perf_counter()
        prev_len = len(hold_cpu_refs)
        n_exp = _apply_fused_moe_tensor(
            moe_t,
            skey,
            ten,
            is_kernel_format=is_kn,
            hold_cpu_refs=hold_cpu_refs,
            expert_ids=eids,
        )
        _track_held(prev_len)
        stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
        if n_exp > 0:
            if moe_t.prefix not in dirty_moe_layers:
                dirty_moe_layers.add(moe_t.prefix)
                stats.n_moe_experts_updated += n_exp
            dirty_prefixes.add(moe_t.prefix)
        if held_bytes >= budget:
            _flush_window()

    def _flush_moe_w13(pfx: str) -> None:
        pairs = moe_w13_bufs.pop(pfx, None)
        bpairs = moe_w13_b_bufs.pop(pfx, {})
        moe_w13_complete.pop(pfx, None)
        if not pairs and not bpairs:
            return
        moe = plan.moe_targets[pfx]
        t_g0 = time.perf_counter()
        gathered = _gather_moe_layer_cpu(
            moe,
            {loc: (p[0], p[1]) for loc, p in (pairs or {}).items()},
            {},
            {loc: (p[0], p[1]) for loc, p in bpairs.items()},
            {},
        )
        stats.t_cpu_gather_s += time.perf_counter() - t_g0
        t_x0 = time.perf_counter()
        prev_len = len(hold_cpu_refs)
        n_exp = _enqueue_moe_layer_tpu(moe, gathered, hold_cpu_refs)
        _track_held(prev_len)
        stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
        if pfx not in dirty_moe_layers:
            dirty_moe_layers.add(pfx)
            stats.n_moe_experts_updated += n_exp
        dirty_prefixes.add(pfx)
        if held_bytes >= budget:
            _flush_window()

    def _flush_moe_w2(pfx: str) -> None:
        items = moe_w2_bufs.pop(pfx, None)
        bitems = moe_w2_b_bufs.pop(pfx, {})
        moe_w2_complete.pop(pfx, None)
        if not items and not bitems:
            return
        moe = plan.moe_targets[pfx]
        t_g0 = time.perf_counter()
        gathered = _gather_moe_layer_cpu(moe, {}, items or {}, {}, bitems)
        stats.t_cpu_gather_s += time.perf_counter() - t_g0
        t_x0 = time.perf_counter()
        prev_len = len(hold_cpu_refs)
        n_exp = _enqueue_moe_layer_tpu(moe, gathered, hold_cpu_refs)
        _track_held(prev_len)
        stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
        if pfx not in dirty_moe_layers:
            dirty_moe_layers.add(pfx)
            stats.n_moe_experts_updated += n_exp
        dirty_prefixes.add(pfx)
        if held_bytes >= budget:
            _flush_window()

    for raw_name, tensor in weights_iterator:
        norm_res = plan.normalize_name_and_shard(
            raw_name, drop_vision_weights=drop_vision_weights
        )
        if norm_res is None:
            continue
        fb_name, norm, mapped_sid = norm_res
        resolved = plan.resolve(norm, mapped_shard_id=mapped_sid)
        if resolved is None:
            fallback_weights.append((fb_name, tensor))
            fallback_norms.append(norm)
            continue

        if resolved.kind == "moe_expert":
            moe = resolved.target
            assert resolved.global_eid is not None
            local_slots = moe.global_to_local.get(resolved.global_eid)
            if not local_slots:
                stats.n_skipped_nonlocal += 1
                continue
            stats.n_fast_tensors += 1
            sid = resolved.shard_key
            pfx = moe.prefix
            if not resolved.is_bias:
                if sid in ("w1", "w3"):
                    slot_map = moe_w13_bufs.setdefault(pfx, {})
                    idx_h = 0 if sid == "w1" else 1
                    sl = _slice_tp_w1_or_w3(
                        tensor,
                        moe.tp_rank,
                        moe.tp_size,
                        moe.intermediate_size_per_partition,
                    ).clone()
                    for loc in local_slots:
                        pair = slot_map.setdefault(loc, [None, None])
                        was_both = pair[0] is not None and pair[1] is not None
                        pair[idx_h] = sl
                        if not was_both and pair[0] is not None and pair[1] is not None:
                            moe_w13_complete[pfx] = moe_w13_complete.get(pfx, 0) + 1
                    if moe_w13_complete.get(pfx, 0) >= moe.local_num_experts:
                        _flush_moe_w13(pfx)
                elif sid == "w2":
                    slot_map2 = moe_w2_bufs.setdefault(pfx, {})
                    sl = _slice_tp_w2(
                        tensor,
                        moe.tp_rank,
                        moe.tp_size,
                        moe.intermediate_size_per_partition,
                    ).clone()
                    for loc in local_slots:
                        if loc not in slot_map2:
                            moe_w2_complete[pfx] = moe_w2_complete.get(pfx, 0) + 1
                        slot_map2[loc] = sl
                    if moe_w2_complete.get(pfx, 0) >= moe.local_num_experts:
                        _flush_moe_w2(pfx)
            else:
                if sid in ("w1", "w3"):
                    slot_map_b = moe_w13_b_bufs.setdefault(pfx, {})
                    idx_h = 0 if sid == "w1" else 1
                    for loc in local_slots:
                        pair = slot_map_b.setdefault(loc, [None, None])
                        pair[idx_h] = tensor.clone()
                elif sid == "w2":
                    slot_map_b2 = moe_w2_b_bufs.setdefault(pfx, {})
                    for loc in local_slots:
                        slot_map_b2[loc] = tensor.clone()
        elif resolved.kind == "moe_fused":
            stats.n_fast_tensors += 1
            pfx = resolved.target.prefix
            if resolved.shard_key == "expert_ids":
                eids = [int(x) for x in tensor.reshape(-1).tolist()]
                moe_fused_eids[pfx] = eids
                for m_t, sk, pend_t in moe_fused_pending.pop(pfx, ()):
                    _apply_iter_fused_moe(m_t, sk, pend_t, eids)
                continue
            if pfx in moe_fused_eids:
                _apply_iter_fused_moe(
                    resolved.target,
                    resolved.shard_key,
                    tensor,
                    moe_fused_eids[pfx],
                )
            elif tensor.shape[0] < resolved.target.global_num_experts:
                moe_fused_pending.setdefault(pfx, []).append(
                    (resolved.target, resolved.shard_key, tensor.clone())
                )
            else:
                _apply_iter_fused_moe(
                    resolved.target, resolved.shard_key, tensor, None
                )
        elif resolved.kind == "linear":
            stats.n_fast_tensors += 1
            lt = resolved.target
            if resolved.shard_key is None or not lt.all_shard_keys:
                t_x0 = time.perf_counter()
                prev_len = len(hold_cpu_refs)
                stats.n_dense_params_updated += _apply_linear_target(
                    lt, {resolved.shard_key: tensor}, {}, hold_cpu_refs
                )
                _track_held(prev_len)
                stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
                dirty_prefixes.add(lt.prefix)
                if held_bytes >= budget:
                    _flush_window()
            else:
                wmap = linear_w_bufs.setdefault(lt.prefix, {})
                wmap[resolved.shard_key] = tensor.clone()
                if all(k in wmap for k in lt.all_shard_keys):
                    t_x0 = time.perf_counter()
                    prev_len = len(hold_cpu_refs)
                    stats.n_dense_params_updated += _apply_linear_target(
                        lt, linear_w_bufs.pop(lt.prefix), {}, hold_cpu_refs
                    )
                    _track_held(prev_len)
                    stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
                    dirty_prefixes.add(lt.prefix)
                    if held_bytes >= budget:
                        _flush_window()
        elif resolved.kind == "linear_bias":
            stats.n_fast_tensors += 1
            lt = resolved.target
            linear_b_bufs.setdefault(lt.prefix, {})[
                resolved.shard_key
            ] = tensor.clone()
        elif resolved.kind == "vocab":
            stats.n_fast_tensors += 1
            t_x0 = time.perf_counter()
            prev_len = len(hold_cpu_refs)
            _apply_vocab_target(resolved.target, tensor, hold_cpu_refs)
            _track_held(prev_len)
            stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
            stats.n_dense_params_updated += 1
            dirty_prefixes.add(resolved.target.prefix)
            if held_bytes >= budget:
                _flush_window()
        elif resolved.kind == "direct":
            dt = resolved.target
            src = tensor[list(dt.router_order)] if dt.router_order is not None else tensor
            if tuple(src.shape) != tuple(dt.param.shape):
                fallback_weights.append((fb_name, tensor))
                fallback_norms.append(norm)
                continue
            stats.n_fast_tensors += 1
            t_x0 = time.perf_counter()
            if src.dtype != dt.param.dtype or not src.is_contiguous():
                src = src.to(dtype=dt.param.dtype).contiguous()
            prev_len = len(hold_cpu_refs)
            hold_cpu_refs.append(src)
            dt.param.data.copy_(src, non_blocking=True)
            _track_held(prev_len)
            stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
            stats.n_dense_params_updated += 1
            dirty_prefixes.add(dt.name.rpartition(".")[0])
            if held_bytes >= budget:
                _flush_window()

    # Flush any remaining partial MoE layers & partial dense shards!
    for pfx, pending_list in moe_fused_pending.items():
        eids = moe_fused_eids.get(pfx)
        if eids is None:
            raise ValueError(
                f"Partial fused MoE tensor for {pfx!r} streamed without "
                "matching expert_ids tensor."
            )
        for m_t, sk, pend_t in pending_list:
            _apply_iter_fused_moe(m_t, sk, pend_t, eids)
    for pfx in sorted(set(moe_w13_bufs) | set(moe_w13_b_bufs)):
        _flush_moe_w13(pfx)
    for pfx in sorted(set(moe_w2_bufs) | set(moe_w2_b_bufs)):
        _flush_moe_w2(pfx)
    for pfx in sorted(set(linear_w_bufs) | set(linear_b_bufs)):
        lt = plan.linear_targets[pfx]
        t_x0 = time.perf_counter()
        prev_len = len(hold_cpu_refs)
        stats.n_dense_params_updated += _apply_linear_target(
            lt,
            linear_w_bufs.pop(pfx, {}),
            linear_b_bufs.pop(pfx, {}),
            hold_cpu_refs,
        )
        _track_held(prev_len)
        stats.t_tpu_h2d_xform_s += time.perf_counter() - t_x0
        dirty_prefixes.add(pfx)
        if held_bytes >= budget:
            _flush_window()

    _flush_window()
    stats.n_moe_layers_updated = len(dirty_moe_layers)

    if fallback_weights:
        t_f0 = time.perf_counter()
        stats.n_fallback_tensors = len(fallback_weights)
        fb_touched = _expand_touched_prefixes(fallback_norms, plan.reverse_packed_map)
        _run_fallback_weights(
            vllm_config,
            model,
            fallback_weights,
            is_checkpoint_format=is_checkpoint_format,
            touched_prefixes=fb_touched,
        )
        dirty_prefixes.update(fb_touched)
        stats.t_fallback_s += time.perf_counter() - t_f0

    _refresh_derived_buffers(model, dirty_prefixes)


def reload_weights_tpu(
    vllm_config: Any,
    model: nn.Module,
    weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
    weights_path: str | None = None,
    is_checkpoint_format: bool = True,
    *,
    only_files: Sequence[str] | None = None,
    window_bytes: int | None = None,
) -> FastReloadStats:
    """Fast in-place full or partial/delta HBM weight reload for TPU models.

    Args:
        vllm_config: Active ``VllmConfig`` (may be ``None`` in unit tests).
        model: Live vLLM model whose parameters reside in TPU HBM (or CPU in
            unit tests) in post-``process_weights_after_loading`` kernel layout.
        weights_iterator: Optional iterable of ``(name, cpu_tensor)`` pairs.
            If ``None``, weights are read from ``weights_path`` (or
            ``vllm_config.model_config.model``).
        weights_path: Local directory of ``.safetensors`` shards or remote
            loader path when ``weights_iterator`` is ``None``.
        is_checkpoint_format: ``True`` for standard HF checkpoint layout;
            ``False`` for pre-transposed / kernel-layout tensors. When reading
            a local safetensors directory, ``__metadata__["vllm_torchtpu_format"]
            == "tpu_kernel_v1"`` automatically activates the kernel-layout path.
        only_files: Optional subset of shard filenames/paths inside
            ``weights_path`` for delta-shard reloads.
        window_bytes: Maximum host staging bytes buffered per async H2D sync
            window (default 2 GiB/rank).

    Returns:
        ``FastReloadStats`` with phase timings and tensor counts.
    """
    t0 = time.perf_counter()
    stats = FastReloadStats()
    window_bytes = _resolve_window_bytes(window_bytes)
    model_config = getattr(vllm_config, "model_config", None)
    drop_vision = bool(getattr(model_config, "language_model_only", False))

    with torch.no_grad():
        t_p0 = time.perf_counter()
        plan = get_or_build_reload_plan(model)
        stats.t_plan_s = time.perf_counter() - t_p0

        if weights_iterator is not None:
            _reload_from_iterator(
                vllm_config,
                model,
                plan,
                weights_iterator,
                is_checkpoint_format=is_checkpoint_format,
                drop_vision_weights=drop_vision,
                window_bytes=window_bytes,
                stats=stats,
            )
        else:
            resolved_path = weights_path or (
                getattr(model_config, "model", None) if model_config is not None else None
            )
            if not resolved_path:
                raise ValueError(
                    "reload_weights_tpu requires either weights_iterator or weights_path."
                )
            if os.path.isdir(resolved_path):
                t_h0 = time.perf_counter()
                with MappedSafetensorsReader(
                    resolved_path, only_files=only_files
                ) as reader:
                    stats.t_header_s = time.perf_counter() - t_h0
                    _reload_from_mapped_reader(
                        vllm_config,
                        model,
                        plan,
                        reader,
                        is_checkpoint_format=is_checkpoint_format,
                        drop_vision_weights=drop_vision,
                        window_bytes=window_bytes,
                        stats=stats,
                    )
            else:
                # Non-local path (e.g. gs:// URI): stream through vLLM's model loader.
                from vllm.model_executor.model_loader import get_model_loader

                assert vllm_config is not None and model_config is not None
                orig_model = model_config.model
                orig_weights = model_config.model_weights
                orig_revision = model_config.revision
                model_config.model = resolved_path
                model_config.model_weights = ""
                model_config.revision = None
                try:
                    loader = get_model_loader(vllm_config.load_config)
                    raw_iter = loader.get_all_weights(model_config, model)
                    _reload_from_iterator(
                        vllm_config,
                        model,
                        plan,
                        raw_iter,
                        is_checkpoint_format=is_checkpoint_format,
                        drop_vision_weights=drop_vision,
                        window_bytes=window_bytes,
                        stats=stats,
                    )
                finally:
                    model_config.model = orig_model
                    model_config.model_weights = orig_weights
                    model_config.revision = orig_revision

    stats.total_s = time.perf_counter() - t0
    return stats


def reload_weights_legacy(
    vllm_config: Any,
    model: nn.Module,
    weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
    weights_path: str | None = None,
    is_checkpoint_format: bool = True,
) -> None:
    """Legacy full-model reload used when ``VLLM_TPU_FAST_RELOAD=0``."""
    cached_plan = getattr(model, "_tpu_fast_reload_plan", None)
    if isinstance(cached_plan, ModelReloadPlan):
        cached_plan.last_step_id = None

    def _invoke(it: Iterable[tuple[str, torch.Tensor]]) -> None:
        _invoke_guarded_inplace_reload(
            vllm_config,
            model,
            it,
            is_checkpoint_format=is_checkpoint_format,
            touched_prefixes=None,
        )

    if weights_iterator is not None:
        _invoke(weights_iterator)
        return

    model_config = getattr(vllm_config, "model_config", None)
    resolved_path = weights_path or (
        getattr(model_config, "model", None) if model_config is not None else None
    )
    if not resolved_path:
        raise ValueError(
            "reload_weights requires either weights_iterator or weights_path."
        )
    if os.path.isdir(resolved_path):
        with iter_safetensors_dir(resolved_path) as it:
            _invoke(it)
        return

    from vllm.model_executor.model_loader import get_model_loader

    assert vllm_config is not None and model_config is not None
    orig_model = model_config.model
    orig_weights = model_config.model_weights
    orig_revision = model_config.revision
    model_config.model = resolved_path
    model_config.model_weights = ""
    model_config.revision = None
    try:
        loader = get_model_loader(vllm_config.load_config)
        _invoke(loader.get_all_weights(model_config, model))
    finally:
        model_config.model = orig_model
        model_config.model_weights = orig_weights
        model_config.revision = orig_revision

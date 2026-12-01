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
"""Rank -> TPU device binding for vLLM workers.

``LOCAL_RANK`` selects which physical chip a worker opens: torch_tpu copies it
verbatim into ``TPU_VISIBLE_CHIPS``, libtpu turns that into
``--deepsea_hal_included_devs``, and resolves it against its device list. It is
a device-binding index and nothing else.

This module deliberately does **not** permute it. An earlier design remapped
``LOCAL_RANK`` so consecutive PCP ranks would land on ICI-adjacent chips, but
that was wrong in two ways:

  * It solved a data-placement problem in the device-binding layer. The PCP
    ring order is the mesh axis order built by ``get_or_create_pcp_mesh``,
    which follows PCP-group rank order. Reordering data is expressible there;
    moving chips underneath the ranks is not the same thing.
  * ``LOCAL_RANK`` restarts at 0 on every host, so a remap can permute chips
    within a host but can never move a rank across one -- and the
    configurations where ring ordering actually matters are multi-host.

Measured on tpu7x (ICI hops between consecutive PCP ranks, lower is better):

    2x2x1, pcp=8     native 4 (max 1)    legacy remap 6 (max 2)
    2x2x2, pcp=16    native 10 (max 2)   create_device_mesh 10 (max 2)

The remap never beat the native binding, and on a single host it made it
strictly worse. Removing it is both a simplification and a fix.

The native binding is not *guaranteed* optimal -- it follows PCI bus
enumeration order, which nothing promises will track ICI adjacency. It is used
because it measures at least as well as every alternative on every topology
tested. ``RANK_DEVICE_MAP`` in tpu_worker logs the resulting placement so a bad
ordering is visible rather than silent; if one ever appears, the fix belongs in
the PCP group's rank order, not here.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Multihost DP: the Ray executor owns the placement group, so it is the only
# component that knows which host each slice-global rank landed on. It hands
# every worker its own placement through these env vars instead of letting the
# worker re-derive it from the single-host "one contiguous chip block per DP
# engine" layout, which does not hold once the slice spans hosts.
SLICE_RANK_ENV = "TORCH_TPU_SLICE_RANK"
SLICE_LOCAL_RANK_ENV = "TORCH_TPU_SLICE_LOCAL_RANK"
SLICE_WORLD_SIZE_ENV = "TORCH_TPU_SLICE_WORLD_SIZE"
SLICE_LOCAL_WORLD_SIZE_ENV = "TORCH_TPU_SLICE_LOCAL_WORLD_SIZE"
LOCAL_RANK_OFFSET_ENV = "TPU_LOCAL_RANK_OFFSET"
DEBUG_LOCAL_RANK_OFFSET_ENV = "DEBUG_TPU_LOCAL_RANK_OFFSET"

_SLICE_BINDING_ENV_VARS = (
    SLICE_RANK_ENV,
    SLICE_LOCAL_RANK_ENV,
    SLICE_WORLD_SIZE_ENV,
    SLICE_LOCAL_WORLD_SIZE_ENV,
)


def _get_int_env(env: Mapping[str, str], name: str, default: int) -> int:
    try:
        return int(env.get(name, "") or default)
    except ValueError:
        return default


def _parse_nonnegative_int_env(env: Mapping[str, str], name: str) -> int | None:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a non-negative integer, got {raw!r}."
        ) from exc
    if value < 0:
        raise ValueError(
            f"{name} must be a non-negative integer, got {value}."
        )
    return value


def resolve_local_rank_offset(env: Mapping[str, str]) -> int:
    """Resolve and validate the TPU local-rank offset from env.

    Both ``TPU_LOCAL_RANK_OFFSET`` and legacy ``DEBUG_TPU_LOCAL_RANK_OFFSET``
    are parsed strictly. Non-integers, negative offsets, and conflicting values
    when both variables are set fail closed with ``ValueError``.
    """
    primary = _parse_nonnegative_int_env(env, LOCAL_RANK_OFFSET_ENV)
    debug = _parse_nonnegative_int_env(env, DEBUG_LOCAL_RANK_OFFSET_ENV)
    if primary is not None and debug is not None and primary != debug:
        raise ValueError(
            f"Conflicting rank offsets: {LOCAL_RANK_OFFSET_ENV}={primary} "
            f"and {DEBUG_LOCAL_RANK_OFFSET_ENV}={debug}. Set both to the "
            "same value or set only TPU_LOCAL_RANK_OFFSET."
        )
    if primary is not None:
        return primary
    if debug is not None:
        return debug
    return 0


def parse_device_order(order: str) -> tuple[int, ...]:
    """Parse and validate ``VLLM_TPU_DEVICE_ORDER``."""
    stripped = order.strip()
    if not stripped:
        return ()
    parts = [part.strip() for part in stripped.split(",")]
    if any(not part for part in parts):
        raise ValueError(
            f"VLLM_TPU_DEVICE_ORDER contains an empty entry: {order!r}."
        )
    devices: list[int] = []
    seen: set[int] = set()
    for part in parts:
        try:
            dev = int(part)
        except ValueError as exc:
            raise ValueError(
                "VLLM_TPU_DEVICE_ORDER must be a comma-separated list of "
                f"non-negative integers, got {order!r}."
            ) from exc
        if dev < 0:
            raise ValueError(
                "VLLM_TPU_DEVICE_ORDER entries must be non-negative, got "
                f"{dev} in {order!r}."
            )
        if dev in seen:
            raise ValueError(
                f"VLLM_TPU_DEVICE_ORDER contains duplicate device {dev}: "
                f"{order!r}."
            )
        seen.add(dev)
        devices.append(dev)
    return tuple(devices)


def resolve_device_for_local_rank(
    order: str,
    local_rank: int,
    *,
    local_world_size: int | None = None,
) -> int | None:
    """Resolve physical device index for ``local_rank`` under ``order``."""
    devices = parse_device_order(order)
    if not devices:
        return None
    if local_rank < 0:
        raise ValueError(
            f"local_rank must be non-negative, got {local_rank}."
        )
    if local_world_size is not None and local_world_size > len(devices):
        raise ValueError(
            f"VLLM_TPU_DEVICE_ORDER={order!r} has only {len(devices)} entries, "
            f"but local_world_size={local_world_size} requires at least "
            f"{local_world_size} entries."
        )
    if local_rank >= len(devices):
        raise ValueError(
            f"VLLM_TPU_DEVICE_ORDER={order!r} has only {len(devices)} entries, "
            f"cannot index local_rank={local_rank}."
        )
    return devices[local_rank]


def validate_local_rank_offset_bounds(
    offset: int,
    local_world: int,
    *,
    host_device_count: int | None = None,
    device_order: str = "",
) -> None:
    """Fail closed when rank offset or device order exceeds local host bounds."""
    if offset < 0:
        raise ValueError(
            f"{LOCAL_RANK_OFFSET_ENV} must be non-negative, got {offset}."
        )
    if local_world <= 0:
        raise ValueError(
            f"local_world must be positive, got {local_world}."
        )
    end_rank = offset + local_world
    devices = parse_device_order(device_order) if device_order else ()
    if devices:
        if end_rank > len(devices):
            raise ValueError(
                f"VLLM_TPU_DEVICE_ORDER={device_order!r} has {len(devices)} "
                f"entries, which cannot cover local ranks [{offset}, {end_rank}) "
                f"(offset={offset}, local_world={local_world})."
            )
        if host_device_count is not None and host_device_count > 0:
            oob = [d for d in devices if d >= host_device_count]
            if oob:
                raise ValueError(
                    f"VLLM_TPU_DEVICE_ORDER={device_order!r} references "
                    f"out-of-range device(s) {oob} for host with "
                    f"{host_device_count} TPU devices."
                )
    if host_device_count is not None and host_device_count > 0:
        if end_rank > host_device_count:
            raise ValueError(
                f"{LOCAL_RANK_OFFSET_ENV}={offset} with local_world="
                f"{local_world} binds local ranks [{offset}, {end_rank}), "
                f"exceeding the {host_device_count} TPU devices on this host."
            )


def _format_recommended_device_order(
    device_ids: Sequence[int],
    local_ranks: Sequence[int],
    *,
    local_rank_offset: int,
) -> str | None:
    """Compute a single-host VLLM_TPU_DEVICE_ORDER value that restores ascending
    TPU global device IDs across the EP group, or None when multi-host."""
    if len(local_ranks) != len(device_ids):
        return None
    if len(set(local_ranks)) != len(local_ranks):
        return None
    # Sort local ranks by their observed global device id so rank i opens the
    # i-th ascending physical device.
    ordered_slice = [
        int(lr) for _, lr in sorted(zip(device_ids, local_ranks), key=lambda p: p[0])
    ]
    total = max(max(local_ranks) + 1, local_rank_offset + len(ordered_slice))
    full_order = list(range(total))
    for lr, phys in zip(sorted(local_ranks), ordered_slice):
        full_order[lr] = phys
    return ",".join(str(d) for d in full_order)


def validate_ep_device_order(
    device_ids: Sequence[int],
    *,
    local_rank_offset: int = 0,
    local_ranks: Sequence[int] | None = None,
    strict: bool = False,
    log_warning: bool = True,
) -> tuple[int, ...] | None:
    """Validate an EP collective group's rank -> TPU global device ID order.

    Duplicate device IDs always raise ``ValueError`` (two EP workers bound to
    the same TPU core). Non-ascending device IDs (e.g. ``[2, 3, 0, 1]`` under
    ``TPU_LOCAL_RANK_OFFSET=4`` on TPU v7x ``2x2x1``) disable XLA's N-dim
    collective offload (``use_n_dimension_strategy=false``), shifting BF16
    ``reduce-scatter`` reduction order and causing Layer-1+ router/logprob
    divergence relative to ``TPU_LOCAL_RANK_OFFSET=0``:

    * ``strict=True`` (``TPU_EP_STRICT_DEVICE_ORDER=1``): raises ``ValueError``.
    * ``strict=False`` with ``local_rank_offset > 0``: logs an actionable
      warning with the computed ``VLLM_TPU_DEVICE_ORDER`` remediation.
    * ``strict=False`` with ``local_rank_offset == 0`` (e.g. full-host EP=8):
      logs at debug level so native PCI cycle bindings remain undisturbed.

    Returns the sorted device-id tuple if non-ascending (diagnostic), else None.
    """
    ids = tuple(int(d) for d in device_ids)
    if len(ids) <= 1:
        return None
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"Duplicate TPU global device IDs in EP group: {list(ids)}. "
            "Check TPU_LOCAL_RANK_OFFSET / VLLM_TPU_DEVICE_ORDER so each "
            "worker binds a distinct TPU device."
        )
    expected = tuple(sorted(ids))
    if ids == expected:
        return None

    remediation = ""
    if local_ranks is not None:
        suggested = _format_recommended_device_order(
            ids, local_ranks, local_rank_offset=local_rank_offset
        )
        if suggested is not None:
            remediation = f" Set VLLM_TPU_DEVICE_ORDER={suggested} to match ascending device order."
    msg = (
        f"Non-ascending TPU global device IDs in EP group: observed={list(ids)} "
        f"(expected ascending {list(expected)}) with "
        f"{LOCAL_RANK_OFFSET_ENV}={local_rank_offset}. Non-ascending device "
        "order disables XLA's N-dim reduce-scatter offload, changing BF16 "
        "reduction order and causing Layer-1+ MoE routing/logprob drift vs "
        f"{LOCAL_RANK_OFFSET_ENV}=0.{remediation}"
    )
    if strict:
        raise ValueError(msg)
    if local_rank_offset > 0:
        if log_warning:
            logger.warning(msg)
    elif log_warning:
        logger.debug(msg)
    return expected


@dataclass
class TpuWorkerBinding:
    rank: int
    local_rank: int
    world_size: int
    local_world_size: int
    init_rank: int
    init_world_size: int
    init_local_rank: int
    native_local_rank: int
    dp_rank: int = 0
    dp_size: int = 1
    local_rank_offset: int = 0

    def as_env(self) -> dict[str, str]:
        return {
            "RANK": str(self.rank),
            "LOCAL_RANK": str(self.local_rank),
            "WORLD_SIZE": str(self.world_size),
            "LOCAL_WORLD_SIZE": str(self.local_world_size),
        }


def _get_spawned_pcp_local_rank(
    *,
    env: Mapping[str, str],
    local_rank_offset: int,
    local_world: int,
) -> int:
    """LOCAL_RANK a spawned PCP worker was handed by its parent."""
    local_rank_env = _get_int_env(env, "LOCAL_RANK", local_rank_offset)
    local_rank = local_rank_env - local_rank_offset
    if not 0 <= local_rank < local_world:
        raise ValueError(
            f"LOCAL_RANK={local_rank_env} is out of range for PCP local "
            f"world {local_world} with offset {local_rank_offset}."
        )
    return local_rank


def slice_binding_env(
    *,
    rank: int,
    local_rank: int,
    world_size: int,
    local_world_size: int,
) -> dict[str, str]:
    """Return env describing an executor-assigned slice-global placement.

    `rank`/`world_size` address the whole DP*TP TorchTPU slice, while
    `local_rank`/`local_world_size` address the chips of that slice on the
    worker's own host.
    """
    return {
        SLICE_RANK_ENV: str(rank),
        SLICE_LOCAL_RANK_ENV: str(local_rank),
        SLICE_WORLD_SIZE_ENV: str(world_size),
        SLICE_LOCAL_WORLD_SIZE_ENV: str(local_world_size),
    }


def _slice_binding_from_env(
    env: Mapping[str, str],
    *,
    parallel_config,
    rank: int,
    dp_rank: int,
    dp_size: int,
    pcp_size: int,
    local_rank_offset: int,
) -> TpuWorkerBinding | None:
    """Return the executor-assigned binding, or None when none was supplied."""
    present = [name for name in _SLICE_BINDING_ENV_VARS if env.get(name)]
    if not present:
        return None
    if len(present) != len(_SLICE_BINDING_ENV_VARS):
        missing = [name for name in _SLICE_BINDING_ENV_VARS if not env.get(name)]
        raise ValueError(
            "Executor-assigned TPU slice binding is incomplete: missing "
            f"{missing}. Set all of {list(_SLICE_BINDING_ENV_VARS)} or none."
        )
    if pcp_size > 1:
        raise NotImplementedError(
            "Prefill context parallelism is not supported together with "
            "multihost data parallelism."
        )

    world_size = parallel_config.world_size
    slice_rank = int(env[SLICE_RANK_ENV])
    slice_local_rank = int(env[SLICE_LOCAL_RANK_ENV])
    slice_world = int(env[SLICE_WORLD_SIZE_ENV])
    slice_local_world = int(env[SLICE_LOCAL_WORLD_SIZE_ENV])

    expected_world = world_size * dp_size
    if slice_world != expected_world:
        raise ValueError(
            f"{SLICE_WORLD_SIZE_ENV}={slice_world} does not match "
            f"world_size ({world_size}) x data_parallel_size ({dp_size}) "
            f"= {expected_world}."
        )
    if not 0 <= slice_rank < slice_world:
        raise ValueError(
            f"{SLICE_RANK_ENV}={slice_rank} is out of range for "
            f"slice world size {slice_world}."
        )
    if not 0 < slice_local_world <= slice_world:
        raise ValueError(
            f"{SLICE_LOCAL_WORLD_SIZE_ENV}={slice_local_world} is out of "
            f"range for slice world size {slice_world}."
        )
    if not 0 <= slice_local_rank < slice_local_world:
        raise ValueError(
            f"{SLICE_LOCAL_RANK_ENV}={slice_local_rank} is out of range for "
            f"slice local world size {slice_local_world}."
        )

    return TpuWorkerBinding(
        rank=slice_rank,
        local_rank=local_rank_offset + slice_local_rank,
        world_size=slice_world,
        local_world_size=local_rank_offset + slice_local_world,
        init_rank=rank,
        init_world_size=world_size,
        init_local_rank=slice_local_rank,
        native_local_rank=slice_local_rank,
        dp_rank=dp_rank,
        dp_size=dp_size,
        local_rank_offset=local_rank_offset,
    )


def get_tpu_worker_binding(
    parallel_config,
    rank: int,
    local_rank: int,
    *,
    env: Mapping[str, str],
    use_spawned_pcp_local_rank: bool = False,
) -> TpuWorkerBinding:
    world_size = parallel_config.world_size
    pcp_size = parallel_config.prefill_context_parallel_size
    dp_size = (
        _get_int_env(env, "TORCH_TPU_DP_SIZE", 0) or parallel_config.data_parallel_size
    )
    local_rank_offset = resolve_local_rank_offset(env)

    rank = int(rank)
    local_rank = int(local_rank)
    if dp_size > 1 and parallel_config.enable_expert_parallel:
        dp_rank = parallel_config.data_parallel_index
        assert dp_rank is not None, (
            "ParallelConfig.data_parallel_index must be resolved when "
            "data_parallel_size > 1"
        )

        executor_binding = _slice_binding_from_env(
            env,
            parallel_config=parallel_config,
            rank=rank,
            dp_rank=dp_rank,
            dp_size=dp_size,
            pcp_size=pcp_size,
            local_rank_offset=local_rank_offset,
        )
        if executor_binding is not None:
            return executor_binding

        # dp_rank is the *global* DP replica index (0..dp_size-1), spanning
        # every host under multi-host DP (vLLM's --data-parallel-start-rank
        # hybrid-LB launch). native_local_rank pins this worker to a
        # physical chip (see tpu_worker.py's TPU_VISIBLE_CHIPS), which is
        # numbered locally on *this* host (0..data_parallel_size_local-1), so
        # it must use this host's local DP index, not the raw global one --
        # otherwise a second host's ranks (e.g. 8-15) get pinned to chip
        # indices that don't exist there. data_parallel_rank_local is set by
        # CoreEngineProcManager/run_engine_core (vllm/v1/engine/{utils,core}
        # .py) directly from the process-spawn-time-known local slot -- the
        # same field GPU's worker.py reads for the identical purpose -- so no
        # TPU-specific plumbing is needed to get it here. The modulo is only
        # a defensive fallback for contexts where that never ran; it assumes
        # a contiguous host-major rank layout (true for --data-parallel-
        # start-rank, e.g. host 0 = ranks 0-7 and host 1 = ranks 8-15), unlike
        # the authoritative field.
        num_hosts = _get_int_env(env, "TPU_NUM_HOSTS", 1)
        if num_hosts > 1 and dp_size % num_hosts == 0:
            dp_size_local = dp_size // num_hosts
        elif parallel_config.data_parallel_size == dp_size:
            dp_size_local = parallel_config.data_parallel_size_local or dp_size
        else:
            dp_size_local = dp_size
        dp_rank_local = parallel_config.data_parallel_rank_local
        if dp_rank_local is None:
            dp_rank_local = dp_rank % dp_size_local
        native_local_rank = dp_rank_local * world_size + local_rank
        global_rank = dp_rank * world_size + rank
        global_world = world_size * dp_size
        local_world = world_size * dp_size_local
        if pcp_size > 1 and use_spawned_pcp_local_rank and bool(env.get("LOCAL_RANK")):
            tpu_local_rank = _get_spawned_pcp_local_rank(
                env=env,
                local_rank_offset=local_rank_offset,
                local_world=local_world,
            )
        else:
            tpu_local_rank = native_local_rank
        return TpuWorkerBinding(
            rank=global_rank,
            local_rank=local_rank_offset + tpu_local_rank,
            world_size=global_world,
            local_world_size=local_rank_offset + local_world,
            init_rank=rank,
            init_world_size=world_size,
            init_local_rank=tpu_local_rank,
            native_local_rank=native_local_rank,
            dp_rank=dp_rank,
            dp_size=dp_size,
            local_rank_offset=local_rank_offset,
        )

    dp_rank = parallel_config.data_parallel_index or 0
    native_local_rank = dp_rank * world_size + local_rank
    if pcp_size > 1 and use_spawned_pcp_local_rank and bool(env.get("LOCAL_RANK")):
        tpu_local_rank = _get_spawned_pcp_local_rank(
            env=env,
            local_rank_offset=local_rank_offset,
            local_world=world_size,
        )
    else:
        # LOCAL_RANK stays replica-local; native_local_rank carries the
        # dp offset because it is the physical chip ordinal, and two dense
        # DP replicas must not resolve to the same chip.
        tpu_local_rank = local_rank
    # Ray sets per-host LOCAL_WORLD_SIZE without setting LOCAL_RANK; multiproc
    # parent/child reuse env after as_env() has already added local_rank_offset
    # into LOCAL_WORLD_SIZE (alongside LOCAL_RANK), so only read it when
    # LOCAL_RANK is absent.
    local_chip_count = (
        parallel_config.local_world_size
        if env.get("LOCAL_RANK")
        else _get_int_env(env, "LOCAL_WORLD_SIZE", parallel_config.local_world_size)
    )
    return TpuWorkerBinding(
        rank=rank,
        local_rank=local_rank_offset + tpu_local_rank,
        world_size=world_size,
        local_world_size=local_rank_offset + local_chip_count,
        init_rank=rank,
        init_world_size=world_size,
        init_local_rank=tpu_local_rank,
        native_local_rank=native_local_rank,
        dp_rank=dp_rank,
        dp_size=dp_size,
        local_rank_offset=local_rank_offset,
    )

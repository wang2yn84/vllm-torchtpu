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
"""TPU microbenchmark for BF16 vs FP32 TensorCore TP all-reduce and RowParallelLinear.

Exercises vllm-torchtpu's production collective path (`tpu_dist` +
`@torch.compile(backend="tpu")` with `env_override.py`'s 64 MiB SparseCore
offload threshold on TPU v7x) across realistic per-layer shapes (64 KB – 128 MB)
and `RowParallelLinear` (`apply_fp32` GEMM + AR + cast vs BF16 GEMM + AR).

Usage (single-host TPU v7x with 4 chips / 8 devices):
    python3 benchmarks/bench_fp32_tp_all_reduce.py --tp 4
    python3 benchmarks/bench_fp32_tp_all_reduce.py --tp 8
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import time


def _run_worker() -> None:
    import torch
    import torch.distributed as dist
    import torch_tpu  # noqa: F401

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    tp_size = int(os.environ["WORLD_SIZE"])

    dist.init_process_group(backend="tpu_dist")
    torch.empty((1,), device="tpu").cpu()

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
        tensor_model_parallel_all_reduce,
    )

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=tp_size,
            rank=rank,
            local_rank=local_rank,
            distributed_init_method="env://",
            backend="tpu_dist",
        )
        initialize_model_parallel(tensor_model_parallel_size=tp_size)

    device = torch.device("tpu")

    ar_cases = [
        ("64 KB (32x1024)", 32, 1024),
        ("256 KB (32x4096)", 32, 4096),
        ("1 MB (256x2048)", 256, 2048),
        ("2 MB (256x4096)", 256, 4096),
        ("4 MB (512x4096)", 512, 4096),
        ("8 MB (1024x4096)", 1024, 4096),
        ("16 MB (2048x4096)", 2048, 4096),
        ("32 MB (4096x4096)", 4096, 4096),
        ("64 MB (8192x4096)", 8192, 4096),
        ("128 MB (8192x8192)", 8192, 8192),
    ]

    if rank == 0:
        print(
            f"\n=== TensorCore All-Reduce (TP={tp_size}, SC_min=64MiB, backend=tpu_dist) ===",
            flush=True,
        )
        print(
            f"{'Shape (BF16 size)':>20} | {'BF16 (us)':>10} | {'FP32 (us)':>10} | "
            f"{'FP32/BF16':>9} | {'Delta (us)':>10}",
            flush=True,
        )
        print("-" * 72, flush=True)

    for label, rows, hidden in ar_cases:
        bf16_bytes = rows * hidden * 2
        x_bf16 = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device)
        x_fp32 = x_bf16.to(torch.float32)
        n_inner = 20 if bf16_bytes <= 8 * 1024 * 1024 else (10 if bf16_bytes <= 64 * 1024 * 1024 else 4)

        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def _ar_loop(t: torch.Tensor) -> torch.Tensor:
            y = t
            for _ in range(n_inner):
                y = tensor_model_parallel_all_reduce(y)
            return y

        def _bench(inp: torch.Tensor) -> float:
            for _ in range(5):
                out = _ar_loop(inp)
            torch.accelerator.synchronize()
            times = []
            for _ in range(25):
                t0 = time.perf_counter()
                out = _ar_loop(inp)
                torch.accelerator.synchronize()
                times.append((time.perf_counter() - t0) * 1e6 / n_inner)
            _ = float(out[0, 0].cpu())
            return statistics.median(times)

        t_bf16 = _bench(x_bf16)
        t_fp32 = _bench(x_fp32)
        if rank == 0:
            print(
                f"{label:>20} | {t_bf16:>10.1f} | {t_fp32:>10.1f} | "
                f"{t_fp32 / t_bf16:>8.3f}x | {t_fp32 - t_bf16:>+10.1f}",
                flush=True,
            )
        del x_bf16, x_fp32
        torch._dynamo.reset()

    rpl_cases = [
        ("4B decode T=32", 32, 9728, 2560),
        ("4B decode T=256", 256, 9728, 2560),
        ("4B prefill T=2048", 2048, 9728, 2560),
        ("4B prefill T=8192", 8192, 9728, 2560),
        ("8B decode T=32", 32, 12288, 4096),
        ("8B decode T=256", 256, 12288, 4096),
        ("8B prefill T=2048", 2048, 12288, 4096),
        ("8B prefill T=8192", 8192, 12288, 4096),
    ]

    if rank == 0:
        print(
            f"\n=== RowParallelLinear (BF16 GEMM+AR vs apply_fp32 GEMM+AR+cast, TP={tp_size}) ===",
            flush=True,
        )
        print(
            f"{'Case':>18} | {'BF16 (us)':>10} | {'apply_fp32 (us)':>15} | {'Ratio':>8} | {'Delta (us)':>10}",
            flush=True,
        )
        print("-" * 74, flush=True)

    for name, tokens, k_full, hidden in rpl_cases:
        k_local = k_full // tp_size
        x = torch.randn((tokens, k_local), dtype=torch.bfloat16, device=device)
        w = torch.randn((k_local, hidden), dtype=torch.bfloat16, device=device)
        n_inner = 10 if tokens <= 2048 else 4

        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def _rpl_bf16(inp: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
            acc = None
            for _ in range(n_inner):
                y = tensor_model_parallel_all_reduce(torch.matmul(inp, wt))
                acc = y if acc is None else (acc + y)
            return acc

        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def _rpl_fp32(inp: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
            acc = None
            for _ in range(n_inner):
                y = torch.matmul(inp.to(torch.float32), wt.to(torch.float32))
                y = tensor_model_parallel_all_reduce(y).to(torch.bfloat16)
                acc = y if acc is None else (acc + y)
            return acc

        def _bench2(fn) -> float:
            for _ in range(5):
                out = fn(x, w)
            torch.accelerator.synchronize()
            times = []
            for _ in range(20):
                t0 = time.perf_counter()
                out = fn(x, w)
                torch.accelerator.synchronize()
                times.append((time.perf_counter() - t0) * 1e6 / n_inner)
            _ = float(out[0, 0].cpu())
            return statistics.median(times)

        t_bf16 = _bench2(_rpl_bf16)
        t_fp32 = _bench2(_rpl_fp32)
        if rank == 0:
            print(
                f"{name:>18} | {t_bf16:>10.1f} | {t_fp32:>15.1f} | "
                f"{t_fp32 / t_bf16:>7.3f}x | {t_fp32 - t_bf16:>+10.1f}",
                flush=True,
            )
        del x, w
        torch._dynamo.reset()

    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--tp", type=int, default=4, choices=[4, 8])
    args = parser.parse_args()

    if args.worker:
        _run_worker()
        return

    import torch
    import torch_tpu  # noqa: F401

    for k in (
        "TORCH_TPU_XPROF_SESSION_ID",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
    ):
        os.environ.pop(k, None)
    torch.tpu.distributed.set_tpu_launch_env(nproc_per_node=args.tp)
    env = os.environ.copy()
    env["LIBTPU_INIT_ARGS"] = (
        "--xla_tpu_use_dynamic_smem_negotiation=true "
        "--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=67108864 "
        "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=67108864"
    )
    env["TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS"] = "false"
    env["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "0"
    env["VLLM_USE_AOT_COMPILE"] = "0"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={args.tp}",
            __file__,
            "--worker",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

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

from collections.abc import Callable

import torch
from torch.nn import Parameter
from vllm.distributed import (
    split_tensor_along_last_dim,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import RowParallelLinear

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedLinearMethod,
)

_UNQUANT_FP32_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@RowParallelLinear.register_oot
class TpuRowParallelLinear(RowParallelLinear):
    """RowParallelLinear that defers bias addition and supports FP32 TP all-reduce.

    Upstream fuses the bias into the GEMM on rank 0 only, so the per-rank FX
    graphs differ and the torch_tpu XLA backend hands the all_reduce mismatched
    channel IDs, breaking the collective. The bias is replicated on every rank,
    so adding it afterwards sums the same terms in a different order and keeps
    the graphs identical.

    When ``TPU_FP32_TP_ALL_REDUCE`` is enabled (or on an unreduced MoE
    shared-expert ``down_proj`` whose runner reduces in float32), local partial
    outputs stay in float32 across the TP ``all_reduce`` and optional bias add
    before rounding once back to the activation dtype.
    """

    _tpu_fp32_unreduced_pred: Callable[[], bool] | None = None

    def _fp32_mode_active(self) -> bool:
        if self.reduce_results:
            return envs.TPU_FP32_TP_ALL_REDUCE
        pred = self._tpu_fp32_unreduced_pred
        return bool(pred is not None and pred())

    def _apply_local_fp32(
        self, input_parallel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.dtype]:
        weight = getattr(self, "weight", None)
        if (
            isinstance(self.quant_method, VllmUnquantizedLinearMethod)
            and not hasattr(self, "weight_scale")
            and isinstance(weight, torch.Tensor)
            and weight.dtype in _UNQUANT_FP32_DTYPES
        ):
            return (
                self.quant_method.apply_fp32(self, input_parallel),
                input_parallel.dtype,
            )
        raw_parallel = self.quant_method.apply(self, input_parallel, None)
        return raw_parallel.to(torch.float32), raw_parallel.dtype

    def _forward_fp32(
        self, input_parallel: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        output_parallel, orig_dtype = self._apply_local_fp32(input_parallel)
        if not self.reduce_results:
            output = output_parallel
        else:
            output_f32 = tensor_model_parallel_all_reduce(output_parallel)
            if self.bias is not None and not self.skip_bias_add:
                output_f32 = output_f32 + self.bias.to(torch.float32)
            output = output_f32.to(orig_dtype)
        if not self.return_bias:
            return output
        return output, (self.bias if self.skip_bias_add else None)

    def forward(
        self,
        input_,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if self.tp_size <= 1:
            return super().forward(input_)

        fp32_mode = self._fp32_mode_active()
        defer_bias = (
            self.reduce_results and not self.skip_bias_add and self.bias is not None
        )
        if not fp32_mode and not defer_bias:
            return super().forward(input_)

        input_parallel = (
            input_
            if self.input_is_parallel
            else split_tensor_along_last_dim(input_, num_partitions=self.tp_size)[
                self.tp_rank
            ].contiguous()
        )
        if fp32_mode:
            return self._forward_fp32(input_parallel)

        output_parallel = self.quant_method.apply(self, input_parallel, None)
        output = tensor_model_parallel_all_reduce(output_parallel) + self.bias
        return (output, None) if self.return_bias else output

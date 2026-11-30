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

import torch
from torch.distributed import _functional_collectives as funcol
from torch.nn import Parameter
from vllm.distributed import (
    get_tp_group,
    split_tensor_along_last_dim,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import RowParallelLinear

from vllm_torchtpu.kernels.zero_tim.mode_spec import is_zero_tim_active


@RowParallelLinear.register_oot
class TpuRowParallelLinear(RowParallelLinear):
    """RowParallelLinear that adds the bias after the TP all-reduce.

    Upstream fuses the bias into the GEMM on rank 0 only, so the per-rank FX
    graphs differ and the torch_tpu XLA backend hands the all_reduce mismatched
    channel IDs, breaking the collective. The bias is replicated on every rank,
    so adding it afterwards sums the same terms in a different order and keeps
    the graphs identical.

    When ``TPU_ZERO_TIM_MODE != "off"``, executes the canonical Ozaki int8-slice
    RowParallel contract: AllReduce(MAX) on per-row activation amax -> local
    int8xint8->int32 [3, M, N] partials -> exact int32 AllReduce(SUM) -> FP32
    epilogue -> BF16 cast.
    """

    def forward(
        self,
        input_,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if (
            is_zero_tim_active()
            and input_.device.type == "tpu"
            and hasattr(self, "_ozaki_w0")
        ):
            from vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops import (
                ozaki_col_mm,
                ozaki_epilogue_bf16,
                ozaki_row_amax_ftz,
                ozaki_row_gemm_raw,
            )

            if self.input_is_parallel:
                input_parallel = input_
            else:
                split_input = split_tensor_along_last_dim(
                    input_, num_partitions=self.tp_size
                )
                input_parallel = split_input[self.tp_rank].contiguous()

            if not (self.reduce_results and self.tp_size > 1):
                # TP=1 fast path: single fused Mosaic Pallas GEMM + epilogue
                output = ozaki_col_mm(
                    input_parallel, self, out_fp32=False, is_lm_head=False
                )
            else:
                orig_shape = input_parallel.shape[:-1]
                x_2d = input_parallel.reshape(-1, input_parallel.shape[-1])
                mx = ozaki_row_amax_ftz(x_2d)
                tp_dev_group = get_tp_group().device_group
                mx = funcol.all_reduce(mx, "max", tp_dev_group)
                if isinstance(mx, funcol.AsyncCollectiveTensor):
                    mx = funcol.wait_tensor(mx)

                g_cat, eh = ozaki_row_gemm_raw(x_2d, mx, self)
                g_cat = funcol.all_reduce(g_cat, "sum", tp_dev_group)
                if isinstance(g_cat, funcol.AsyncCollectiveTensor):
                    g_cat = funcol.wait_tensor(g_cat)

                n_orig = int(getattr(self, "_ozaki_n_orig", self._ozaki_w0.shape[1]))
                output = ozaki_epilogue_bf16(g_cat, eh, self._ozaki_pew)[
                    :, :n_orig
                ].reshape(*orig_shape, n_orig)
            output_bias = self.bias if self.skip_bias_add else None
            if not self.skip_bias_add and self.bias is not None:
                output = (output.to(torch.float32) + self.bias.to(torch.float32)).to(
                    output.dtype
                )
            if not self.return_bias:
                return output
            return output, output_bias

        defer_bias = (
            self.reduce_results
            and self.tp_size > 1
            and not self.skip_bias_add
            and self.bias is not None
        )
        if not defer_bias:
            return super().forward(input_)

        if self.input_is_parallel:
            input_parallel = input_
        else:
            split_input = split_tensor_along_last_dim(
                input_, num_partitions=self.tp_size
            )
            input_parallel = split_input[self.tp_rank].contiguous()

        output_parallel = self.quant_method.apply(self, input_parallel, None)
        output = tensor_model_parallel_all_reduce(output_parallel)
        output = output + self.bias

        # skip_bias_add is False here, so there is no bias left to return.
        if not self.return_bias:
            return output
        return output, None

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
"""TPU out-of-tree GateLinear hook for Zero-TIM Ozaki FP32 router logits."""

from __future__ import annotations

import torch
from torch.nn.parameter import Parameter
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

from vllm_torchtpu.kernels.zero_tim.mode_spec import is_zero_tim_active


@GateLinear.register_oot
class TpuGateLinear(GateLinear):
    """Delegates to stock GateLinear unless TPU_ZERO_TIM_MODE is active."""

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if (
            is_zero_tim_active()
            and x.device.type == "tpu"
            and hasattr(self, "_ozaki_gate_w0")
        ):
            from vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops import (
                ozaki_col_mm,
            )

            out = ozaki_col_mm(x, self, out_fp32=True, is_gate=True)
            if self.bias is not None and not self.skip_bias_add:
                out = out + self.bias.to(torch.float32)
            if not self.return_bias:
                return out
            output_bias = self.bias if self.skip_bias_add else None
            return out, output_bias
        return super().forward(x)

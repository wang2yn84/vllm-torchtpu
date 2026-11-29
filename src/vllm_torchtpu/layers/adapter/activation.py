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
"""TPU out-of-tree SiluAndMul hook for Zero-TIM canonical SwiGLU."""

from __future__ import annotations

import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.activation import SiluAndMul

from vllm_torchtpu.kernels.zero_tim.mode_spec import is_zero_tim_active


@CustomOp.register_oot(name="SiluAndMul")
class TpuSiluAndMul(SiluAndMul):
    """Delegates to stock SiluAndMul unless TPU_ZERO_TIM_MODE is active."""

    def forward_oot(self, x: torch.Tensor) -> torch.Tensor:  # pyrefly: ignore[bad-override]
        if is_zero_tim_active() and x.device.type == "tpu":
            from vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops import (
                ozaki_silu_mul,
            )

            return ozaki_silu_mul(x)
        return self.forward_native(x)

    forward_tpu = forward_oot  # pyrefly: ignore[bad-override]

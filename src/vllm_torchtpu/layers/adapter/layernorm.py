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
"""TPU out-of-tree RMSNormGated hook for Zero-TIM canonical GDN output norm."""

from __future__ import annotations

import torch
from vllm.model_executor.layers.layernorm import RMSNormGated

from vllm_torchtpu.kernels.zero_tim.mode_spec import is_zero_tim_active


@RMSNormGated.register_oot
class TpuRMSNormGated(RMSNormGated):
    """Delegates to stock RMSNormGated unless TPU_ZERO_TIM_MODE is active."""

    def forward_oot(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            is_zero_tim_active()
            and x.device.type == "tpu"
            and z is not None
            and self.norm_before_gate
            and self.group_size is None
            and self.activation in ("swish", "silu")
        ):
            from vllm_torchtpu.layers.adapter.custom_ops.zero_tim_ops import (
                ozaki_rms_norm_gated,
            )

            return ozaki_rms_norm_gated(x, z, self.weight, float(self.eps))
        return self.forward_native(x, z)

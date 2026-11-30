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
"""Zero-dependency specification of Zero-TIM Ozaki serving modes (SSOT)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class ZeroTimModeSpec:
    """Complete mathematical & kernel dispatch spec for a TPU_ZERO_TIM_MODE."""

    name: str
    # (sa, sw, mo) for dense linears (qkv, o, gate_up, down)
    lin_cfg: tuple[int, int, int]
    # (sa, sw, mo) for lm_head
    lm_cfg: tuple[int, int, int]
    # (sq, sk, mo_qk) and (sp, sv, mo_pv) for paged attention
    qk_cfg: tuple[int, int, int]
    pv_cfg: tuple[int, int, int]
    # Open-page V slicing mode: "a23_block" (exact [A23] sha1=a97deace3c98660a)
    # or "p7_per_token" (strict Prefill[t] == PagedDecode[t] on partial pages)
    open_page_mode: str
    # Whether to use fused Mosaic Pallas kernels (True) or pure-JAX reference (False)
    use_pallas: bool = True
    # P29/P61 Zero-TIM trainer canonical forms (W8-Oz lineage), applied with the
    # pre-sliced KV cache: own-page exact FP32 P x V tree + 512-token segment
    # merge in attention, and the global-max 262,144-fold log-softmax. Without
    # it (and for the bf16-KV P63 kernels) the mode keeps P63's P7 Ozaki open
    # page and the [A23] 8-block log-softmax.
    p29_trainer: bool = False
    # Optional (sa, sw, mo) overrides for MoE down-projection (w2) and router gate.
    # Defaults to lin_cfg when None (P19/P61 moe_d3x2t uses (3, 2, 2)).
    down_cfg: tuple[int, int, int] | None = None
    gate_cfg: tuple[int, int, int] | None = None
    # P87 Hybrid Zero-TIM 2.0: keep Ozaki dense spine + router gate, quantize
    # routed MoE experts to bit-exact OCP MXFP4 with CertiSum B_row certificate
    # and pure on-device lax.cond Ozaki (3,3,2) fallback.
    routed_mxfp4: bool = False
    # False = Var A (BF16 weight-cache ragged_dot, 1x BF16 MXU);
    # True  = Var B (HBM-packed 4.25-bit grouped Mosaic Pallas VMEM-unpack GMM).
    mxfp4_packed: bool = False
    # "noclip" (ceil(log2(amax/6))) or "ocp_v1" (floor(log2(amax))-2).
    mxfp4_scale_mode: str = "noclip"
    # Apply 5-stage butterfly FWHT32 before MXFP4 quant (folds 2^-5 into E8M0).
    mxfp4_had32: bool = False

    def attention_open_page_mode(self, presliced_kv: bool) -> str:
        return "p29_trainer" if (presliced_kv and self.p29_trainer) else self.open_page_mode

    def uses_p29_logsm(self, presliced_kv: bool) -> bool:
        return presliced_kv and self.p29_trainer

    @property
    def effective_down_cfg(self) -> tuple[int, int, int]:
        return self.down_cfg if self.down_cfg is not None else self.lin_cfg

    @property
    def effective_gate_cfg(self) -> tuple[int, int, int]:
        return self.gate_cfg if self.gate_cfg is not None else self.lin_cfg

    @property
    def down_sw(self) -> int:
        return self.effective_down_cfg[1]

    @property
    def gate_sw(self) -> int:
        return self.effective_gate_cfg[1]

    @property
    def lin_n_terms(self) -> int:
        return self.lin_cfg[2] + 1

    @property
    def lin_sw(self) -> int:
        return self.lin_cfg[1]

    @property
    def lm_sw(self) -> int:
        return self.lm_cfg[1]


ZERO_TIM_MODE_SPECS: dict[str, ZeroTimModeSpec] = {
    # Exact [A23] lossless 3-slice triangular Ozaki (fused Mosaic Pallas)
    "d3x2t": ZeroTimModeSpec(
        name="d3x2t",
        lin_cfg=(3, 3, 2),
        lm_cfg=(3, 3, 2),
        qk_cfg=(3, 3, 2),
        pv_cfg=(3, 3, 2),
        open_page_mode="a23_block",
        use_pallas=True,
    ),
    # Lossless 3-slice with P7 per-token open-page V (strict Prefill[-1]==Decode)
    "d3x2t_p7": ZeroTimModeSpec(
        name="d3x2t_p7",
        lin_cfg=(3, 3, 2),
        lm_cfg=(3, 3, 2),
        qk_cfg=(3, 3, 2),
        pv_cfg=(3, 3, 2),
        open_page_mode="p7_per_token",
        use_pallas=True,
    ),
    # P61/P29 fast production W8-Oz2 (lin=(2,1,1), lm=(2,2,2), qk=(2,2,2), pv=(3,2,2), P7)
    "w8_oz2": ZeroTimModeSpec(
        name="w8_oz2",
        lin_cfg=(2, 1, 1),
        lm_cfg=(2, 2, 2),
        qk_cfg=(2, 2, 2),
        pv_cfg=(3, 2, 2),
        open_page_mode="p7_per_token",
        use_pallas=True,
        p29_trainer=True,
    ),
    # P61 W8-Oz2_All (lin=(2,1,1), lm=(2,1,1), qk=(2,2,2), pv=(3,2,2), P7)
    "w8_oz2_all": ZeroTimModeSpec(
        name="w8_oz2_all",
        lin_cfg=(2, 1, 1),
        lm_cfg=(2, 1, 1),
        qk_cfg=(2, 2, 2),
        pv_cfg=(3, 2, 2),
        open_page_mode="p7_per_token",
        use_pallas=True,
        p29_trainer=True,
    ),
    # P19/P61 MoE trainer-exact D3x2t (sw=2 everywhere, down/gate=(3,2,2), P7+512-seg)
    "moe_d3x2t": ZeroTimModeSpec(
        name="moe_d3x2t",
        lin_cfg=(2, 2, 2),
        lm_cfg=(2, 2, 2),
        qk_cfg=(2, 2, 2),
        pv_cfg=(3, 2, 2),
        open_page_mode="p7_per_token",
        use_pallas=True,
        p29_trainer=True,
        down_cfg=(3, 2, 2),
        gate_cfg=(3, 2, 2),
    ),
    # P19/P61 MoE trainer-exact L2x2f (lin/down/gate/lm/qk=(2,2,2), pv=(3,2,2))
    "l2x2f": ZeroTimModeSpec(
        name="l2x2f",
        lin_cfg=(2, 2, 2),
        lm_cfg=(2, 2, 2),
        qk_cfg=(2, 2, 2),
        pv_cfg=(3, 2, 2),
        open_page_mode="p7_per_token",
        use_pallas=True,
        p29_trainer=True,
    ),
    # P87 Hybrid Zero-TIM 2.0 Var A: w8_oz2 dense spine + CertiSum MXFP4 BF16-cache
    "hybrid_mxfp4_a": ZeroTimModeSpec(
        name="hybrid_mxfp4_a",
        lin_cfg=(2, 1, 1),
        lm_cfg=(2, 2, 2),
        qk_cfg=(2, 2, 2),
        pv_cfg=(3, 2, 2),
        open_page_mode="p7_per_token",
        use_pallas=True,
        p29_trainer=True,
        gate_cfg=(3, 2, 2),
        routed_mxfp4=True,
        mxfp4_packed=False,
        mxfp4_scale_mode="noclip",
        mxfp4_had32=False,
    ),
    # P87 Hybrid Zero-TIM 2.0 Var B: w8_oz2 spine + 4.25b Pallas VMEM-unpack MXFP4
    "hybrid_mxfp4_b": ZeroTimModeSpec(
        name="hybrid_mxfp4_b",
        lin_cfg=(2, 1, 1),
        lm_cfg=(2, 2, 2),
        qk_cfg=(2, 2, 2),
        pv_cfg=(3, 2, 2),
        open_page_mode="p7_per_token",
        use_pallas=True,
        p29_trainer=True,
        gate_cfg=(3, 2, 2),
        routed_mxfp4=True,
        mxfp4_packed=True,
        mxfp4_scale_mode="noclip",
        mxfp4_had32=False,
    ),
    # P87 Hybrid Zero-TIM 2.0 Var B + butterfly FWHT32 (for outlier-heavy layers)
    "hybrid_mxfp4_b_had32": ZeroTimModeSpec(
        name="hybrid_mxfp4_b_had32",
        lin_cfg=(2, 1, 1),
        lm_cfg=(2, 2, 2),
        qk_cfg=(2, 2, 2),
        pv_cfg=(3, 2, 2),
        open_page_mode="p7_per_token",
        use_pallas=True,
        p29_trainer=True,
        gate_cfg=(3, 2, 2),
        routed_mxfp4=True,
        mxfp4_packed=True,
        mxfp4_scale_mode="noclip",
        mxfp4_had32=True,
    ),
    # Pure-JAX XLA reference fallback (P62 baseline for ablation / debugging)
    "d3x2t_xla": ZeroTimModeSpec(
        name="d3x2t_xla",
        lin_cfg=(3, 3, 2),
        lm_cfg=(3, 3, 2),
        qk_cfg=(3, 3, 2),
        pv_cfg=(3, 3, 2),
        open_page_mode="a23_block",
        use_pallas=False,
    ),
}


def presliced_kv_n_slots(h_kv: int, sk: int, sv: int, keep_open_view: bool = False) -> int:
    """Slots (128x128 bf16 tiles) per pre-sliced KV page.

    A sealed page holds sk K^T + sv V slices per head + 1 exponent slot; an open
    page holds its bf16 K/V token-major in the first 16 * ceil(2 * h_kv / 16)
    slots, which sealing overwrites (see kernels/zero_tim/pallas_ozaki_kv.py).
    With `keep_open_view` (speculative decoding) the slices follow the open
    view instead: a rejected draft can un-fill a page that its write sealed,
    and the page must then still be readable as bf16.

    Single owner of the layout size used by both the KV allocator
    (`PallasAttentionBackend.get_kv_cache_shape`) and the kernels
    (`pallas_ozaki_kv.PreslicedKVLayout`).
    """
    if not 0 < 2 * h_kv <= 128:
        raise ValueError(f"pre-sliced KV exponent slot holds 1..64 KV heads, got {h_kv}")
    if sk + sv < 2:
        raise ValueError(f"pre-sliced KV needs sk + sv >= 2, got {sk=} {sv=}")
    sealed = h_kv * (sk + sv) + 1
    open_rows = -(-2 * h_kv // 16) * 16
    return open_rows + sealed if keep_open_view else max(sealed, open_rows)


def get_zero_tim_spec(mode: str) -> ZeroTimModeSpec:
    """Return the ZeroTimModeSpec for a validated non-'off' TPU_ZERO_TIM_MODE."""
    spec = ZERO_TIM_MODE_SPECS.get(mode)
    if spec is None:
        raise ValueError(
            f"Unknown Zero-TIM mode {mode!r}. "
            f"Valid active modes: {sorted(ZERO_TIM_MODE_SPECS)}."
        )
    return spec


_ZERO_TIM_BYPASS_DEPTH: int = 0


def is_zero_tim_active() -> bool:
    """True when TPU_ZERO_TIM_MODE != 'off' and not inside zero_tim_bypass()."""
    if _ZERO_TIM_BYPASS_DEPTH != 0:
        return False
    from vllm_torchtpu import envs

    return envs.TPU_ZERO_TIM_MODE != "off"


@contextlib.contextmanager
def zero_tim_bypass() -> Iterator[None]:
    """Temporarily suspend Zero-TIM dispatch (e.g. for BF16 draft models).

    Nested calls are reference-counted so inner scopes cannot prematurely
    re-enable Zero-TIM. Uses a module-level integer counter so TorchDynamo
    specializes each compiled model (target vs draft) cleanly without graph
    breaks.
    """
    global _ZERO_TIM_BYPASS_DEPTH
    _ZERO_TIM_BYPASS_DEPTH += 1
    try:
        yield
    finally:
        _ZERO_TIM_BYPASS_DEPTH -= 1

# Design Note: Integrating Zero-TIM (Ozaki int8-Slice GEMMs + int32 AllReduce) into `vllm-torchtpu`

**Status**: Implemented Design & Measured Verification Note
**Scope**: `vllm-torchtpu` serving path (`tpu-inference` out of scope). Covers dense `Qwen3-0.6B`, sparse MoE (`OLMoE-1B-7B`, `Qwen3-30B-A3B`), and hybrid GDN+MoE (`Qwen3.5-35B-A3B`) `0-ULP` parity across `TP`/`EP` and cross-hardware trainers + compiled serving throughput vs native BF16.

---

## 1. Selection & Activation Contract (Default Off)

Zero-TIM is strictly **opt-in and default off** so stock `vllm-torchtpu` BF16/FP8 serving has zero graph, memory, or latency regression:

- **Env flag** in `src/vllm_torchtpu/envs.py`:
  - `TPU_ZERO_TIM_MODE: str = "off"` — allowed values:
    - `"off"` (default): completely bypassed; zero extra buffers, zero custom ops, stock `VllmUnquantizedLinearMethod` / `TpuRowParallelLinear` / `PallasAttentionBackendImpl` / `RMSNorm` / `SiluAndMul` / `RotaryEmbedding` / `gather_logprobs`.
    - `"d3x2t"` / `"oz3_tri"` (alias `"a23"`): exact `[A23]` lossless 3-slice triangular Ozaki (`s=3, tri`, 6 `int8×int8→int32` MMAs, `0` accuracy loss vs BF16) matching `cross_hw_zero_tim` `xz_l3_full28_{gpu,tpu}.py` (`sha1 = a97deace3c98660a`).
    - `"w8_oz2"` *(optional follow-up / shared with P61)*: 1-slice `int8` weights + 2-slice Ozaki activations (`lin=(2,1,1), down=(2,1,1), qk=(2,2,2), pv=(3,2,2), lm=(2,2,2)` per P29 `VARIANT_SPECS["W8_Oz2"]`).
- **Compiler & Precision Pin** in `src/vllm_torchtpu/env_override.py`:
  - When `envs.TPU_ZERO_TIM_MODE != "off"`, **append** `--xla_allow_excess_precision=false` to `os.environ["XLA_FLAGS"]` (never `setdefault`, so pre-existing container `XLA_FLAGS` do not silently mask it) and assert its presence before `torch_tpu` / `jax` initializes.
  - Require `block_size == 128` (matches `BN=128` page contract; raise `ValueError` if mismatched) and `cache_dtype == "auto"` / `"bfloat16"` (fail closed on FP8 KV cache).
  - Compatible with `VLLM_ENABLE_V1_MULTIPROCESSING=0` and `logprobs_mode="processed_logprobs"`.

---

## 2. Layer-by-Layer Integration Map in `vllm-torchtpu`

All canonical floating-point primitives live in a single leaf module `src/vllm_torchtpu/kernels/zero_tim/ozaki_ops.py` (shared contract with the canonical trainer kernels: `ftz_bf16`, `_pow2`, `_sw_exp`, `_sw_recip`, `_sw_rsqrt`, `_sw_log`, `_tree_sum_pow2`, `_oz3_slice_2d`, `_dot_i8_k_checked` with Ironwood `K <= 1024` MRB chunking guard) and are exposed to `torch.compile(backend="tpu", fullgraph=True)` via `torch_tpu._internal.pallas.jax_op` (same pattern as `fp32_matmul_op.py` and `optimization_barrier_op.py`), prebuilt outside Dynamo tracing.

| # | Model Op / Layer | `vllm-torchtpu` Hook Point | Canonical Zero-TIM Replacement (`pallas.jax_op`) | Ironwood / TP Contract |
|---|---|---|---|---|
| 1 | **ColumnParallel / QKV / GateUp / Replicated Linears** (`qkv_proj`, `gate_up_proj`) | `layers/adapter/quantization/unquantized.py`: `VllmUnquantizedLinearMethod.{process_weights_after_loading, apply}` | On weight load (and weight reload): `ftz_bf16(W)` → pre-slice into `(w0, w1, w2)` `int8 [N, K]` + `ew` `int32 [N]` registered as buffers. Forward: `pallas::ozaki_col_mm_bf16` (slice `ftz_bf16(x)` → 6 chunked `int8×int8→int32` dots → canonical `fp32` epilogue → RNE `bf16`). | `K > 1024` chunked in `bk <= 1024` tiles (`int32` sum) to prevent Ironwood FP32 MRB rounding (`p29_tpu_kernels.py:181`). |
| 2 | **RowParallel Linears** (`o_proj`, `down_proj`) | `layers/adapter/linear.py`: `TpuRowParallelLinear.forward` + `unquantized.py` weight load | **Weight load (`TP > 1`)**: local `mx_w = max(|ftz(W_loc)|, dim=-1)` → `AllReduce(MAX)` across TP → global `ew [N_out]` → slice `W_loc` with `ew`. **Forward**: §3 contract (`AllReduce(MAX)` on `mx_x` → `pallas::ozaki_row_gemm_raw3` → `AllReduce(SUM, int32)` on `[3, M, N_out]` → `pallas::ozaki_epilogue` → optional `+ bias`). | Exact associative `int32` sum across any `TP ∈ {1, 2, 4, 8}`; `bk <= 1024` chunking. |
| 3 | **RMSNorm + Residual Add** (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `model.norm`) | New `@RMSNorm.register_oot` in `layers/adapter/layernorm.py` (registered via `patch_registry.py`; delegates to `super()` when `off`) | `pallas::ozaki_rmsnorm` (and `pallas::ozaki_add_rmsnorm` when `residual is not None`): `(x.fp32 + res.fp32).bf16` residual update, `tree_sum_pow2(xf*xf, log2(D)) * (1/D)` → `_sw_rsqrt(v + eps)` → `(xf * rsqrt).bf16.fp32 * w.fp32 → bf16`. | Exact match to `xz_l2_tpu.py:_rms_sw_pow2` (handles `D=1024` `levels=10` and `D=128` `levels=7`). |
| 4 | **RoPE** (`rotary_emb`) | `layers/adapter/rotary_embedding.py` (already patched in `patch_registry.py`) | Replace `cos_sin_cache` with `[A23]` `fp64` `inv_freq` + Cody-Waite `sw_sincos` (`rope_tables_sw`) stored as `bf16`; override forward with `pallas::ozaki_rope_neox`: `(xf * cos).bf16.fp32 + (rot(x) * sin).bf16.fp32 → bf16`. | Matches `xz_l2_tpu.py:_rope_bs`. |
| 5 | **SwiGLU Activation** (`act_fn`) | New `@SiluAndMul.register_oot` in `layers/adapter/activation.py` (delegates to `super()` when `off`) | `pallas::ozaki_silu_mul`: sign-stable `_sw_sigmoid(g)` (`_sw_exp(-|g|)` + `_sw_recip(1+e)`) → `(g * sig).bf16.fp32 * u.fp32 → bf16`. | Matches `xz_l2_tpu.py:_silu_mul_sw`. |
| 6 | **Paged Attention (Prefill & Decode)** (`attn`) | `layers/adapter/attention.py`: `PallasAttentionBackendImpl.forward` (or registered `--attention-backend zero_tim` / auto-dispatched when `TPU_ZERO_TIM_MODE != "off"`) | `pallas::ozaki_ragged_paged_attn`: (a) scatter `ftz_bf16(K), ftz_bf16(V)` into standard vLLM paged `kv_cache` (`block_size=128`) using `attn_metadata.{seq_lens, block_tables, query_start_loc, request_distribution}`; (b) per request, iterate pages `blk = 0 .. (kv_len-1)//128` in fixed sequential `BN=128` order using `3-slice tri` Ozaki `QK` + `_sw_exp` + `tree_sum_pow2(p, 7)` + `3-slice tri` Ozaki `PV` + `_sw_recip(l)`. | Page size `128 == BN=128` makes **Prefill[t] == PagedDecode[t] == `[A23]`** at `0 ULP`. Head-sharded cleanly across `TP=1/2/4` (`H_Q=16/TP, H_KV=8/TP`). |
| 7 | **`lm_head` + `log_softmax`** (`lm_head`, `LogitsProcessor`, `gather_logprobs`) | `VllmUnquantizedLinearMethod` (for `ParallelLMHead` returning `fp32`) + `runner/tpu_runner.py:gather_logprobs` | `lm_head` runs Ozaki `pallas::ozaki_col_mm_fp32` on `ParallelLMHead` (returning `fp32` logits). `gather_logprobs` runs `pallas::ozaki_vocab_log_softmax`: splits vocab into fixed `C=8` canonical blocks of `V_blk = ceil(V/8 / 128)*128` (`19,008` for `V=151,936`), masks `>= V_real` to `-1e30`, computes per-block `(m_c, s_c)` via `_sw_exp` + `tree_sum_pow2(..., 15)`, combines 8 blocks via `lax.optimization_barrier(s8 * _sw_exp(m8 - gm))` + `tree8_sum` + `_sw_log`, returns `(picked - gm) - log_gs`. | Identical to `[A23]` `vocab_canon_logsm_tp` at all `TP ∈ {1, 2, 4, 8}`. (Vocab-parallel `(m_c, s_c)` `AllGather` avoids full-logit gather as Phase-2 opt.) |
| 8 | **Embedding & Unchanged Infra** | `VocabParallelEmbedding`, scheduler, KV block allocator, token gather | Apply `ftz_bf16` to embedding weights on load; integer gather, page table, scheduler, and ICI transport stay untouched. | `0` changes to vLLM scheduler or KV allocator. |

---

## 3. Exact RowParallel Collective Contract (`AllReduce(MAX)` + `int32` `psum`)

For `TpuRowParallelLinear` (`O`, `Down`) when `TPU_ZERO_TIM_MODE != "off"`:
1. **Weight Load (`process_weights_after_loading`)**:
   - Local shard `W_loc: [N_out, K_loc]` (`bf16`).
   - `mx_w = ftz_bf16(W_loc).float().abs().amax(dim=1)` (`[N_out] fp32`).
   - If `tp_size > 1`: `mx_w = funcol.wait_tensor(funcol.all_reduce(mx_w, "max", tp_group.device_group))`.
   - Compute global `ew = ((bitcast_i32(where(mx_w > 0, mx_w, 1.0)) >> 23) & 0xFF) - 126`.
   - Slice `W_loc` into `(w0_loc, w1_loc, w2_loc)` (`int8 [N_out, K_loc]`) using `ew` and store buffers.
2. **Forward (`TpuRowParallelLinear.forward`)**:
   - Compute local `mx_x = ftz_bf16(x_loc).float().abs().amax(dim=-1)` (`[M] fp32`).
   - If `tp_size > 1`: `mx_x = funcol.wait_tensor(funcol.all_reduce(mx_x, "max", tp_group.device_group))`.
   - `g_cat, eh = pallas::ozaki_row_gemm_raw3(x_loc, mx_x, w0_loc, w1_loc, w2_loc)` → `g_cat: [3, M, N_out] int32`, `eh: [M] int32` (with `bk <= 1024` K-chunking inside).
   - If `tp_size > 1`: `g_cat = funcol.wait_tensor(funcol.all_reduce(g_cat, "sum", tp_group.device_group))`.
   - `out = pallas::ozaki_epilogue(g_cat, eh, ew)` → `bf16 [M, N_out]` (exact `((g0 + g1*2^-7) + g2*2^-14) * 2^(eh-7) * 2^(ew-7)`).
   - Defer bias add after epilogue if `self.bias is not None`.
- **Collective Invariant**: `funcol.all_reduce(..., "max", ...)` on `fp32` and `funcol.all_reduce(..., "sum", ...)` on `int32` are both strictly associative and identical across all ranks, keeping `torch.compile(fullgraph=True)` SPMD graphs identical on every rank (`TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false`).

---

## 4. Verification & Benchmark Plan (TPU v7x)

- **Environment**: Single-host 4-chip TPU v7x (`2x2x1`, `8` TensorCores) running the `vllm/vllm-torchtpu` container image.
- **Gate 1 (Unit & CPU / 1-layer TPU Smoke)**: Verify `funcol.all_reduce(int32, "sum")` and `funcol.all_reduce(fp32, "max")` compile cleanly under `torch_tpu` SPMD + `0-ULP` match on Layer 27 + `lm_head` vs reference `v7x_tp1_l27_logprobs.npy` (`sha1 = 8a033e4f6e32bc74`).
- **Gate 2 (Full 28-Layer `Qwen3-0.6B` `0-ULP` Logprobs at `TP=1, 2, 4`)**:
  - Run `vllm-torchtpu` (`LLM(..., tensor_parallel_size=TP, block_size=128, dtype="bfloat16", max_model_len=1280)`) with `TPU_ZERO_TIM_MODE=d3x2t` on the 512-trajectory GSM8K replay set (`106,884` response tokens, `sha256=70b29f3477a0c35f`) via `prompt_logprobs=1` (prefill scoring) AND autoregressive decode verification (`Prefill[-1] == PagedDecode` on a 16-prompt subset).
  - Assert **`100.0000%` `0-ULP` (`max_ulp == 0`, `sha1 == a97deace3c98660a`)** against BOTH:
    - TPU v7x reference (`v7x_tp{1,2,4}_full28_06b.npz`)
    - NVIDIA B200 Zero-TIM trainer reference (`gpu_tp{1,2,4}_full28_06b.npz`)
- **Gate 3 (Apples-to-Apples Serving Throughput vs Native BF16 at `TP=1, 2, 4`)**:
  - Same host, same `vllm-torchtpu` container, same `Qwen3-0.6B` weights, same `block_size=128`, same warmup, toggling ONLY `TPU_ZERO_TIM_MODE=off` vs `d3x2t`:
    - Measure prefill throughput (`tok/s` on 512-traj replay scoring, `106,884` tok) and autoregressive decode TPOT (`ms/tok` & `tok/s` at `B ∈ {1, 16, 64}`, `prompt=256, max_tokens=128`).

---

## 5. MoE Follow-Up Scope (After Dense `0.6B` Passes)

Once dense `Qwen3-0.6B` hits `0-ULP` across `TP=1/2/4`, MoE (`OLMoE-1B-7B`, `Qwen3-30B-A3B`) requires 3 additional `vllm-torchtpu` hooks (no scheduler/allocator changes):
1. **Router gate + stable top-k (`layers/adapter/moe_routing.py`)**: Ozaki `int8` gate projection + `fp32` bit-key stable `argsort` (lowest expert ID wins ties) + ascending expert ID sort (`RECIPE.md` item 7).
2. **Expert GMM (`VllmUnquantizedFusedMoEMethod` in `unquantized.py` + `layers/adapter/fused_moe.py`)**: Per-expert Ozaki `int8` `gate_up` (`w13`) + canonical `SwiGLU` + Ozaki `int8` `down` (`w2`) with `K <= 1024` MRB chunking + binary-tree weighted expert combine (`top_k` in `fp32`).
3. **MoE TP/EP Collectives**: Under TP-sharded experts, `w2` uses the exact same `AllReduce(MAX)` + `int32` `AllReduce(SUM)` contract as `TpuRowParallelLinear`; under EP, each expert is owned by one rank so `AllToAll` / `AllReduce(SUM)` on disjoint expert outputs is exact in `int32` before epilogue.
4. **Shared `p61-ozaki-trainer-perf` Kernels**: `ozaki_ops.py` primitives (`_oz3_slice_2d`, `_dot_i8_k_checked`, `_sw_*`, `W8-Oz2` quantization) are designed as pure JAX functions with zero vLLM dependency so both P61 (trainer) and P62 (`vllm-torchtpu` sampler) share one SSOT.


---

## 7. Measured Verification & Serving Throughput (TPU v7x, Qwen3-0.6B)

All measurements below were run on compiled (`enforce_eager=False`, `compile_sizes=[8, 16, 64, 512, 1280, 2048]`, `max_model_len=1408`, `block_size=128`, `max_num_seqs=64`, `max_num_batched_tokens=2048`) `vllm-torchtpu` (`aa710ea` + `feat/zero-tim-ozaki`, image `vllm/vllm-torchtpu:nightly-20261127-534c65a-v0.33.0`) on TPU v7x (4 chips / 8 TensorCores).

### 7.1 Bitwise 0-ULP Verification (512 GSM8K Trajectories, 106,884 Response Tokens) — **Measured**

| Mode | TP | Exact vs `[A23]` TPU v7x | Exact vs B200 Trainer | `max_ulp` | `max_abs` | `mean_abs` | SHA-1 (ref `a97deace3c98660a`) |
| :--- | :-: | :---: | :---: | :-: | :---: | :---: | :--- |
| `d3x2t` | 1 | **106,884 / 106,884 (100.0000%)** | **106,884 / 106,884 (100.0000%)** | **0** | **0.0** | **0.0** | `a97deace3c98660a` (MATCH) |
| `d3x2t` | 2 | **106,884 / 106,884 (100.0000%)** | **106,884 / 106,884 (100.0000%)** | **0** | **0.0** | **0.0** | `a97deace3c98660a` (MATCH) |
| `d3x2t` | 4 | **106,884 / 106,884 (100.0000%)** | **106,884 / 106,884 (100.0000%)** | **0** | **0.0** | **0.0** | `a97deace3c98660a` (MATCH) |
| `off` (BF16) | 1 | 951 / 106,884 (0.8898%) | 951 / 106,884 (0.8898%) | 1.28e9 | 1.1875 | 0.01439 | `d0032cd2892bab98` |
| `off` (BF16) | 2 | 951 / 106,884 (0.8898%) | 951 / 106,884 (0.8898%) | 1.28e9 | 1.1280 | 0.01419 | `f8d8c468d337a413` |
| `off` (BF16) | 4 | 951 / 106,884 (0.8898%) | 951 / 106,884 (0.8898%) | 1.28e9 | 1.0283 | 0.01462 | `caff01ee8c8f5926` |

### 7.2 Serving Throughput Cost (`d3x2t` vs Native BF16 `off`) — **Measured**

| TP | Workload | `d3x2t` (Zero-TIM) | `off` (Native BF16) | Slowdown (`BF16 / d3x2t`) |
| :-: | :--- | ---: | ---: | :-: |
| 1 | Prefill 512 trajs (279,808 pad tok) | 3,436.1 tok/s (81.43 s) | 29,693.5 tok/s (9.42 s) | **8.64×** |
| 2 | Prefill 512 trajs (279,808 pad tok) | 3,806.5 tok/s (73.51 s) | 46,543.5 tok/s (6.01 s) | **12.23×** |
| 4 | Prefill 512 trajs (279,808 pad tok) | 3,715.7 tok/s (75.30 s) | 40,868.0 tok/s (6.85 s) | **11.00×** |
| 1 | Decode `B=1` (`P=256, G=128`) | 25.9 tok/s (38.56 ms/step) | 415.8 tok/s (2.41 ms/step) | **16.05×** |
| 1 | Decode `B=16` (`P=256, G=128`) | 200.5 tok/s (79.79 ms/step) | 5,466.2 tok/s (2.93 ms/step) | **27.26×** |
| 1 | Decode `B=64` (`P=256, G=128`) | 298.8 tok/s (214.17 ms/step) | 12,163.5 tok/s (5.26 ms/step) | **40.71×** |
| 2 | Decode `B=1` (`P=256, G=128`) | 28.2 tok/s (35.40 ms/step) | 370.4 tok/s (2.70 ms/step) | **13.13×** |
| 2 | Decode `B=16` (`P=256, G=128`) | 231.5 tok/s (69.10 ms/step) | 6,174.6 tok/s (2.59 ms/step) | **26.67×** |
| 2 | Decode `B=64` (`P=256, G=128`) | 357.9 tok/s (178.81 ms/step) | 16,608.1 tok/s (3.85 ms/step) | **46.40×** |
| 4 | Decode `B=1` (`P=256, G=128`) | 28.3 tok/s (35.33 ms/step) | 381.8 tok/s (2.62 ms/step) | **13.49×** |
| 4 | Decode `B=16` (`P=256, G=128`) | 242.8 tok/s (65.90 ms/step) | 5,536.8 tok/s (2.89 ms/step) | **22.80×** |
| 4 | Decode `B=64` (`P=256, G=128`) | 384.6 tok/s (166.41 ms/step) | 14,794.1 tok/s (4.33 ms/step) | **38.47×** |

### 7.3 Key Empirical Findings & Optimization Roadmap

1. **`libtpu 0.0.50` FMA Contraction (Measured)**: Even with `XLA_FLAGS=--xla_allow_excess_precision=false`, `libtpu 0.0.50` (`jax 0.11.2`) contracts `a * b + c` into FMA inside software transcendentals (`sw_exp`, `sw_recip`, `sw_rsqrt`, `sw_log`), `rms_norm_sw`, Ozaki epilogue, and attention accumulation. Inserting `lax.optimization_barrier(...)` around intermediate products restores exact IEEE-754 `0-ULP` parity.
2. **Stale KV Cache Tail Invariance (Measured)**: Recycled 128-token KV pages in `vllm-torchtpu` hold non-zero stale values at slots `>= kv_len`. Explicitly masking `v_blk` to `(kb * 128 + rn) < kv_len` before computing `V^T` row exponents guarantees `0-ULP` invariance (`test_rpa_5d_stale_kv_tail_invariance` PASS).
3. **Open-Page `Prefill[-1] == PagedDecode` Subtlety (Measured)**: Under `[A23]`'s block-level `V^T` slicing across `BN=128`, appending a new decode token to a partially filled page changes `ev` for that page (`diff = 8.9e-6` at decode step 1 vs re-prefill; step 0 is `0.0`). Strict `Prefill[t] == PagedDecode[t]` across all decode steps on an open partial page requires per-token causal `V` on `kb == q_blk` (the `P7` contract in `p29_tpu_kernels.py`), which is the recommended production mode alongside `W8-Oz2`.
4. **Why Prototype Decode Is `13–46×` Slower & Path to Production Speed (Inferred)**:
   - Decode slowdown grows linearly with batch size (`13–16×` at `B=1` → `38–46×` at `B=64`) because `ozaki_ragged_paged_attn_5d` is a pure-JAX `lax.fori_loop` over active requests rather than a fused Mosaic Pallas kernel parallelized across `(req, head)` in VMEM.
   - Pure-XLA stacked `D3x2t` GEMMs (`6` `int8` MMAs) carry `5–17×` overhead on Ironwood v7x vs Pallas-fused `W8-Oz2` (`2.4×`, `3` MMAs, per P61).
   - **Next engineering phase**: (a) fuse `ozaki_ragged_paged_attn_5d` into a Mosaic Pallas kernel on `HEAD_ALONG_SUBLANE` 5D KV cache (switching open-page `kb == q_blk` to P7 per-token `V`), (b) fuse `W8-Oz2` GEMM + epilogue in Pallas, and (c) wire MoE (`VllmUnquantizedFusedMoEMethod`, §6).

---

## 8. Fused Mosaic Pallas Serving Results & Roofline (TPU v7x, Qwen3-0.6B)

All measurements below were run on compiled (`enforce_eager=False`, `compile_sizes=[8, 16, 64, 512, 1280, 2048]`, `max_model_len=1408`, `block_size=128`, `max_num_seqs=64`, `max_num_batched_tokens=2048`) `vllm-torchtpu` (`feat/zero-tim-pallas`, image `vllm/vllm-torchtpu:nightly-20261127-534c65a-v0.33.0`) on TPU v7x (4 chips / 8 TensorCores).

### 8.1 Kernel Architecture & Verification

- **Module layout**: `kernels/zero_tim/mode_spec.py` (0-dep `ZeroTimModeSpec` SSOT for `d3x2t`, `d3x2t_p7`, `w8_oz2`, `w8_oz2_all`, `d3x2t_xla`), `kernels/zero_tim/pallas_ozaki.py` (pure-JAX Mosaic Pallas leaf: `pallas_oz_gemm`, `pallas_oz_row_raw`, `pallas_ozaki_rpa_5d`), `kernels/zero_tim/ozaki_ops.py` (zero-dispatch pure-JAX reference), and `layers/adapter/custom_ops/zero_tim_ops.py` (single dispatch + `preslice_weight_kn` owner).
- **Fused Mosaic Pallas GEMM (`pallas_oz_gemm` / `pallas_oz_row_raw`)**:
  - Canonical `[K, N]` pre-sliced weights (`lm_head` pre-padded to `1024`-multiple `N` at load time so `bn=1024`), Ironwood `bk <= 1024` MRB guard (`K ∈ {768, 1024, 1536, 2048, 3072}`), zero M-padding on decode buckets `M ∈ {8, 16, 64}`, and `TP=1` RowParallel fast path (1 fused kernel instead of 3).
  - Microbench (36/36 shapes `0-ULP` vs `ozaki_ops.py`): decode `M ∈ {8, 16, 64}` `qkv`/`o`/`gu`/`dn` run at **`0.80–1.20×` BF16** (`D3x2t`) and **`0.75–1.10×` BF16** (`W8-Oz2`); prefill `M=2048` runs at **`1.24–2.20×`** (`D3x2t`) and **`1.20–1.50×`** (`W8-Oz2`).
- **Fused Mosaic Pallas Paged Attention (`pallas_ozaki_rpa_5d`)**:
  - Vectorized KV scatter (handles zero-padded `query_start_loc` tail), native 5D `HEAD_ALONG_SUBLANE` double-buffered async DMA (`bkv_stride` bank-conflict padding), `bq_tok=1` for decode (eliminating P62's `128×` decode query padding), stale-KV-tail masking, and both `[A23]` block-level (`d3x2t`) and P7 per-token open-page `V` (`w8_oz2`, `d3x2t_p7`).
  - Q1 Mosaic FMA probe: `0 / 16,384` diffs (`max_ulp=0`) on `sw_exp`, `sw_recip`, `acc * alpha + pv`. Q5 500-step `B=64` recycled-KV stress: `0` failures (`0-ULP`).

### 8.2 Bitwise 0-ULP Verification (512 GSM8K Trajectories, 106,884 Response Tokens) — **Measured**

| Mode | TP | Exact vs `[A23]` TPU v7x | Exact vs B200 Trainer | `max_ulp` | SHA-1 (ref `a97deace3c98660a`) | Open-Page `Decode==Prefill` (16 tok) |
| :--- | :-: | :---: | :---: | :-: | :--- | :---: |
| `d3x2t` (Pallas) | 1 | **106,884 / 106,884 (100.0000%)** | **106,884 / 106,884 (100.0000%)** | **0** | `a97deace3c98660a` (MATCH) | `0/16` (`a23_block`) |
| `d3x2t` (Pallas) | 2 | **106,884 / 106,884 (100.0000%)** | **106,884 / 106,884 (100.0000%)** | **0** | `a97deace3c98660a` (MATCH) | `0/16` (`a23_block`) |
| `d3x2t` (Pallas) | 4 | **106,884 / 106,884 (100.0000%)** | **106,884 / 106,884 (100.0000%)** | **0** | `a97deace3c98660a` (MATCH) | `0/16` (`a23_block`) |
| `w8_oz2` (Pallas+P7) | 1/2/4 | TP=1==2==4 (`cf3a57e355e49b39`) | TP=1==2==4 (`cf3a57e355e49b39`) | — | `cf3a57e355e49b39` (TP-INV) | **16 / 16 (100.0%, `max_ulp=0`)** |
| `off` (BF16) | 1/2/4 | 951 / 106,884 (0.8897%) | 951 / 106,884 (0.8897%) | 1.28e9 | 3 distinct SHA-1s across TP | — |

### 8.3 Serving Throughput vs Native BF16 (`off`) & Speedup over P62 — **Measured**

| TP | Workload | `off` (BF16) | P62 `d3x2t` (XLA) | P63 `d3x2t` (Pallas) | P63 `w8_oz2` (Pallas) | `d3x2t` vs BF16 | `w8_oz2` vs BF16 | Speedup vs P62 |
| :-: | :--- | ---: | ---: | ---: | ---: | :-: | :-: | :-: |
| 1 | Prefill 512 (209,664 pad tok) | 25,021 tok/s (8.38s) | 81.43s | **8,576 tok/s (24.45s)** | 6,702 tok/s (31.29s) | **2.92×** | 3.73× | **3.33×** |
| 2 | Prefill 512 (209,664 pad tok) | 44,421 tok/s (4.72s) | 73.51s | **14,481 tok/s (14.48s)** | 11,835 tok/s (17.72s) | **3.07×** | 3.75× | **5.08×** |
| 4 | Prefill 512 (209,664 pad tok) | 39,992 tok/s (5.24s) | 75.30s | **14,374 tok/s (14.59s)** | 13,650 tok/s (15.36s) | **2.78×** | 2.93× | **5.16×** |
| 1 | Decode `B=1` (`P=256, G=128`) | 453.9 tok/s (2.20ms) | 25.9 tok/s | **329.9 tok/s (3.03ms)** | **399.4 tok/s (2.50ms)** | **1.38×** | **1.14×** (`1.06×` pure) | **12.7× / 15.4×** |
| 1 | Decode `B=16` (`P=256, G=128`) | 5,832 tok/s (2.74ms) | 200.5 tok/s | 1,159 tok/s (13.81ms) | 1,187 tok/s (13.48ms) | 5.03× (`4.80×` pure) | 4.91× (`4.31×` pure) | **5.78× / 5.92×** |
| 1 | Decode `B=64` (`P=256, G=128`) | 12,177 tok/s (5.26ms) | 298.8 tok/s | 1,279 tok/s (50.04ms) | 1,240 tok/s (51.61ms) | 9.52× (`9.62×` pure) | 9.82× (`9.15×` pure) | **4.28× / 4.15×** |
| 2 | Decode `B=1` (`P=256, G=128`) | 389.3 tok/s (2.57ms) | 28.2 tok/s | **370.7 tok/s (2.70ms)** | **373.2 tok/s (2.68ms)** | **1.05×** | **1.04×** (`1.00×` pure) | **13.1× / 13.2×** |
| 2 | Decode `B=16` (`P=256, G=128`) | 5,757 tok/s (2.78ms) | 231.5 tok/s | **2,011 tok/s (7.95ms)** | **2,052 tok/s (7.80ms)** | **2.86×** (`2.62×` pure) | **2.81×** (`2.40×` pure) | **8.69× / 8.86×** |
| 2 | Decode `B=64` (`P=256, G=128`) | 15,642 tok/s (4.09ms) | 357.9 tok/s | 2,363 tok/s (27.09ms) | 2,324 tok/s (27.54ms) | 6.62× (`6.30×` pure) | 6.73× (`5.95×` pure) | **6.60× / 6.49×** |
| 4 | Decode `B=1` (`P=256, G=128`) | 370.9 tok/s (2.70ms) | 28.3 tok/s | **336.4 tok/s (2.97ms)** | **324.2 tok/s (3.08ms)** | **1.10×** | **1.14×** (`1.12×` pure) | **11.9× / 11.5×** |
| 4 | Decode `B=16` (`P=256, G=128`) | 5,262 tok/s (3.04ms) | 242.8 tok/s | **2,491 tok/s (6.42ms)** | **2,560 tok/s (6.25ms)** | **2.11×** (`1.87×` pure) | **2.06×** (`1.78×` pure) | **10.3× / 10.5×** |
| 4 | Decode `B=64` (`P=256, G=128`) | 15,226 tok/s (4.20ms) | 384.6 tok/s | 3,236 tok/s (19.78ms) | 3,308 tok/s (19.35ms) | 4.71× (**`4.31×`** pure) | 4.60× (**`4.09×`** pure) | **8.41× / 8.60×** |

### 8.4 Honest Roofline Assessment vs `≤ 4× BF16` Decode Target

- **Target MET (`≤ 4× BF16`)** across:
  - **All Prefill** (`2.78–3.07×` for `d3x2t`, `2.93–3.75×` for `w8_oz2`, vs P62 `8.64–12.23×`),
  - **All `B=1` Decode** (`1.05–1.38×` for `d3x2t`, `1.04–1.14×` for `w8_oz2`),
  - **`TP=2` & `TP=4` `B=16` Decode** (`2.11–2.86×` for `d3x2t`, `2.06–2.81×` for `w8_oz2`),
  - **`TP=4` `B=64` pure decode** is right at the boundary (`4.09×` `w8_oz2`, `4.31×` `d3x2t`).
- **Why `B=64` at `TP=1` (`9.15–9.62×`) and `TP=2` (`5.95–6.30×`) exceeds `4×` (Roofline Floor)**:
  - Dense GEMMs are already at **`0.80–1.20×` BF16** (`B=1` total step is `2.50–3.03 ms` vs BF16 `2.20 ms`).
  - The entire `B=1 → B=64` growth (`+41 ms` at `TP=1`, `+20 ms` at `TP=2`, `+12 ms` at `TP=4`, scaling linearly with `H_KV/TP`) comes from **re-slicing sealed `bf16` KV cache pages into `int8` slices on every decode step** (`64 req × 3 pages × H_KV` per layer × 28 layers = `43,008` `128×128` Ozaki slice decompositions + `516K` `[8, 128] @ [128, 128]` emulated-`int8` MXU dots at `TP=1`).
  - Breaking `≤ 4×` at `B=64, TP=1` requires **pre-sliced `int8` KV cache storage** (storing sealed `k_sl, pek, vt_sl, pev` once when a 128-token page fills, instead of re-slicing `bf16` KV on every decode step) — a KV-cache layout change scoped for the next phase.

---

## 9. P67 Pre-Sliced Ozaki KV Cache (`TPU_ZERO_TIM_PRESLICED_KV=1`)

**Goal**: remove P63's per-step re-slicing of every bf16 K/V page (§8.4) while keeping every output bitwise identical to P63 (`d3x2t`: `[A23]` `sha1=a97deace3c98660a`; `w8_oz2`: P7 open-page `Prefill[t]==Decode[t]`, `sha1=cf3a57e355e49b39`). Opt-in, default off; only active with a Pallas Zero-TIM mode.

### 9.1 Design

- **What is stored once.** Ozaki slicing is exact (amax, power-of-two scale, `trunc`), so a slice computed outside the attention kernel equals the in-kernel slice bit for bit.
  - **K**: per-token exponent over `head_dim` → final as soon as the token is written.
  - **V**: per-(page, channel) exponent over all 128 tokens of the page → final only when the page is **sealed** (the step that writes slot 127).
- **Page layout** (`kernels/zero_tim/pallas_ozaki_kv.py`; cache shape `[num_blocks, n_slots, 1, 128, 128]` bf16, one 128×128 tile per slot; slice values `|q| ≤ 127` and exponents are exact bf16 integers):
  - *open page*: token `t` = 16-row group `t` of the first `R = 16·⌈2H/16⌉` slots, rows `(K_0, V_0, K_1, V_1, …)` → one word-aligned XLA scatter window per token (same cost as P63's `_scatter_kv_vectorized`, no relayout), and `K_h`/`V_h` share one `uint32` VMEM row (strided load + 16-bit unpack in-kernel);
  - *sealed page*: `sk` K^T slices `[d, tok]` + `sv` V slices `[tok, d]` per head + 1 exponent tile (row `h` = `e_k[tok]`, row `H+h` = `e_v[d]`). Sealing **overwrites the open view in place**, so `n_slots = max(H·(sk+sv)+1, R)`.
- **One layer step** = (1) write the new tokens' bf16 K/V (open view); (2) attention: pages sealed *before* this step (`(kb+1)·128 ≤ kv_len − q_len`) read slices; every other page (open, or filled during this step) runs the exact P63 bf16 path (`[A23]` masked block V, or P7 per-token V); (3) a Pallas seal kernel (`input_output_aliases`, data-ordered after (2)) slices the pages whose slot 127 was written in this step.
- **Kernel** (`pallas_ozaki_rpa_presliced`): heads are processed as one batch (`[H, rows, 128]` arrays + head-batched MXU ops); in the decode bucket the `sq` Q slices (and `sp` P slices) of a token-head are stacked into one 8-row tile so QK/PV cost `sk`/`sv` MXU passes instead of the `i+j ≤ mo` pair triangle (bf16×bf16→f32 dots of `|q| ≤ 127` over `K=128`, ≤3 pairs summed, stay exact integers `< 2^24`); work items `(request, q block, page)` are DMA-pipelined across grid steps (next page, next q block, previous output in flight).
- **Memory accounting.** `PallasAttentionBackend.get_kv_cache_shape` returns the inflated page when the flag is on, so `get_kv_cache_page_size_bytes` / `customize_spec` publish the real page bytes and vLLM budgets fewer blocks (no hidden allocation). `mode_spec.presliced_kv_n_slots` is the single owner of the slot count.

### 9.2 Semantics (seal / eviction / prefix cache / recycled pages)

- **Seal trigger** = a valid token written to slot 127 (any step type: decode, chunked prefill, full prefill). The kernel reads slices only for pages fully written *before* the current step; a page filled in the current step is still computed from bf16 and sealed after attention, which is exactly what P7 prefill blocks inside that page need.
- **Recycled / evicted pages**: a new owner only reads slices after it has itself written slot 127 (re-sealing); stale rows of a recycled page are only touched by the bf16 path, which masks them exactly like P63 (validated with 100.0 poison in K/V rows, 77.0 stale slices and NaN-pattern padding rows: Q5 500-step stress 0 fails).
- **Prefix cache**: only full pages are shared; their slices were written by the original owner from identical tokens, so the reader sees the same bits. Page copies / KV offload move whole pages, so slices travel with them.
- **Preemption + recompute, speculative-decode rollback**: positions are always (re)written in order, so slot 127 of a page is rewritten (and the page re-sealed) after any of its earlier slots; the "sealed before this step" test uses `kv_len − q_len`.
- **Fail-fast guards**: non-Pallas Zero-TIM modes (`d3x2t_xla`), `head_size != 128`, `block_size != 128`, and KV-cache sharing (`kv_sharing_target_layer_name`) raise `ValueError` when the flag is on.

### 9.3 Microbench vs Roofline (Stage 1, kernel-only, TPU v7x, 1 TensorCore) — **Measured**

Per attention call, donated & threaded KV, `kv_len=320` (2 sealed + 1 open page), `ms`; "with write" = token write + attention + seal pass.

| Step (TP=1, `B=64`, `d3x2t`) | Kernel ms | Finding |
| :--- | ---: | :--- |
| P63 `pallas_ozaki_rpa_5d` | 1.483 | baseline (×28 layers ≈ the +41 ms of §8.4) |
| v1: pre-sliced K/V, per-head loop | 1.666 | **not faster**: slicing was not the bottleneck (initial hypothesis falsified) |
| + one branch per page (not per head) | 0.883 | per-head `lax.cond` serialized the unrolled head loop |
| + Q/P slice stacking (3+3 MXU passes, not 6+6) | 0.850 | −4% |
| + head-batched math (`[H, rows, 128]`, batched dots) | 0.405 | −52%: per-head dependency chains were latency-bound (sealed ≈ open page cost) |
| + cross-request DMA pipelining (q / page / output) | **0.292** | −28% (the kernel's DMA/latency floor) |
| BF16 RPA v3 | 0.110 | — |

Writer: an XLA scatter of K/V *rows into 128×128 tiles* made XLA relayout the whole cache (2 full-cache copies, +1.3 ms); the token-major open view (one full 16-row group per token) brings the write back to P63's cost (0.046 ms). Stage-1 `with write` totals (P67 vs P63 vs BF16): TP1 `B=64` **0.347 / 1.483 / 0.110 ms**, TP2 0.299 / 0.754 / 0.083, TP4 0.280 / 0.460 / 0.069; `B=1` 0.049 / 0.056 / 0.045. A step where all 64 sequences seal a page costs +0.22 ms (sequential per-page seal DMAs; once per 128 decode steps per sequence).

### 9.4 Bitwise Verification — **Measured**

- **Kernel (Stage 1)**: 0/22 mismatching cases vs P63 `pallas_ozaki_rpa_5d` (and vs the P62 pure-JAX reference for `d3x2t`) at TP=1/4 × `{d3x2t, w8_oz2}`: stateful decode `B=1` (140 steps crossing 2 seals) / `B=16,64` (6 steps crossing a seal); ragged / chunked prefill (`[512]`, `[1280]`, `[200,300,77]+ctx`, `[129,255]+ctx`, mixed decode bucket `[1,5,1,20,3]+ctx`) plus the following decode step; all with 100.0-poisoned K/V rows, 77.0 stale slices and NaN-pattern padding rows.
- **Q5 500-step `B=64` poisoned recycled-KV stress**: **0/4 checks failed** for `d3x2t` (vs P62 reference) and `w8_oz2` (vs P63).
- **E2E (512 GSM8K trajs, 106,884 tok)**: `d3x2t` + pre-sliced KV **106,884/106,884 (100.0000%, `max_ulp=0`, `sha1=a97deace3c98660a`) vs both `[A23]` TPU v7x and B200 at TP=1/2/4**; `w8_oz2` + pre-sliced KV `sha1=cf3a57e355e49b39` at TP=1/2/4 (bitwise equal to P63 `w8_oz2`) and P7 open-page `Decode==Prefill` **16/16 (`max_ulp=0`)**. (`d3x2t` open-page check is `0/16` by design of `a23_block`, as in P63; the `w8_oz2` P61 cross-HW check reads `0/508`, `sha1=6979f3deab7a9643`, identical to P63's run.)
- **CPU pytest**: `tests/kernels/test_zero_tim_ozaki.py` 22/22 (11 P63 + 11 new).

### 9.5 Serving Throughput vs Native BF16 (same session, `Qwen3-0.6B`, `P=256, G=128`) — **Measured**

Decode `ms/step` total (pure decode) and ratio vs `off`:

| TP | B | `off` (BF16) | P67 `d3x2t` | ×BF16 | P67 `w8_oz2` | ×BF16 | P63 `d3x2t` (§8.3) |
| :-: | :-: | ---: | ---: | :-: | ---: | :-: | ---: |
| 1 | 1 | 2.18 (2.16) | 2.69 (2.57) | 1.23× (1.19×) | 2.47 (2.35) | 1.13× (1.09×) | 3.03 |
| 1 | 16 | 2.72 (2.55) | 5.63 (4.44) | 2.07× (1.74×) | 5.08 (3.74) | 1.87× (1.47×) | 13.81 |
| 1 | 64 | 5.26 (4.60) | 16.70 (12.03) | **3.17× (2.62×)** | 16.13 (10.80) | **3.07× (2.35×)** | 50.04 |
| 2 | 1 | 2.50 (2.48) | 2.81 (2.72) | 1.12× (1.10×) | 2.51 (2.42) | 1.00× (0.98×) | 2.70 |
| 2 | 16 | 2.72 (2.61) | 4.66 (3.85) | 1.71× (1.48×) | 4.36 (3.49) | 1.60× (1.34×) | 7.95 |
| 2 | 64 | 3.90 (3.52) | 13.27 (10.07) | **3.40× (2.86×)** | 12.43 (9.04) | **3.19× (2.57×)** | 27.09 |
| 4 | 1 | 2.74 (2.72) | 2.78 (2.66) | 1.01× (0.98×) | 2.67 (2.56) | 0.97× (0.94×) | 2.97 |
| 4 | 16 | 2.96 (2.82) | 5.17 (4.22) | 1.75× (1.50×) | 4.84 (3.97) | 1.64× (1.41×) | 6.42 |
| 4 | 64 | 4.13 (3.64) | 14.16 (10.41) | **3.43× (2.86×)** | 12.91 (9.46) | **3.13× (2.60×)** | 19.78 |

- **`≤ 4× BF16` decode target: met at every `B ∈ {1,16,64}` and `TP ∈ {1,2,4}`** (worst 3.43× total / 2.86× pure, `d3x2t` TP=4 `B=64`); `B=64` is 3.0× / 2.0× / 1.4× faster than P63 at TP=1/2/4.
- Prefill 512 trajs (209,664 pad tok): `d3x2t` 20.94 / 12.83 / 14.15 s vs `off` 8.29 / 4.70 / 5.25 s (2.53× / 2.73× / 2.70×; P63 24.45 / 14.48 / 14.59 s); `w8_oz2` 21.31 / 12.88 / 13.59 s.

### 9.6 KV Memory Cost — **Measured** (`gpu_memory_utilization=0.80`, `max_model_len=1408`)

| TP | bytes/token/layer: `off` → `d3x2t` / `w8_oz2` | `num_gpu_blocks`: `off` / `d3x2t` / `w8_oz2` | max concurrent 1408-tok seqs |
| :-: | :--- | :--- | :--- |
| 1 | 4,096 → 12,544 (3.06×) / 8,448 (2.06×) | 5,456 / 1,740 / 2,619 | 496 / 158 / 238 |
| 2 | 2,048 → 6,400 (3.13×) / 4,352 (2.13×) | 10,992 / 3,476 / 5,145 | 999 / 316 / 467 |
| 4 | 1,024 → 4,096 (4.00×) / 4,096 (4.00×) | 22,066 / 5,483 / 5,500 | 2,006 / 498 / 500 |

At TP=4 (`H_KV=2`) the 16-row open-view group, not the slices, sets the page size. *Inferred* follow-ups: packing slices as int8 (two per bf16 lane pair) would cut `d3x2t` to `3H+1` slots (1.56× at TP=1) and `w8_oz2` to `2H+1` (≈1.06×); packing two tokens per 16-row group would remove the TP=4 padding.

### 9.7 W8-Oz Serving vs the P29/P61 Trainer (`p29_trainer`) — **Measured**

P63/P67 `w8_oz2` matched P61's cross-HW trainer reference on **0/508** logprobs (`sha1=6979f3deab7a9643` in both P63 and P67), although it matched itself across TP and Prefill/Decode. Root cause (code read of P61's reference generator `p61_tpu_attn_and_ref.py` → P29 `make_canon_prefill_var_tpu`, then confirmed op by op on TPU v7x against the P29 code):

| Op | P29/P61 trainer (W8-Oz lineage) | P63 serving `w8_oz2` | Status |
| :--- | :--- | :--- | :--- |
| Linears (sa=2, sw=1), lm_head (2,2,2), RMSNorm, q/k-norm + RoPE tables, SwiGLU, residual FTZ | same formulas and order | same | equal (code read; confirmed by the 508/508 E2E) |
| Attention, the query's own page, P x V | **exact FP32 per-token tree** `sum_k P[r,k]·V[k,:]` (128-key pairwise tree, no Ozaki), in decode **and** prefill | Ozaki slices of P (sp=3) and per-token-masked V (sv=2) (P7), and in decode the [A23] masked block V | **different** (first divergence: layer 0 attention) |
| Attention, key segmentation | online softmax restarts every 512 tokens (4 pages); segments merged at the end | one online softmax over all pages | **different** for positions ≥ 512 |
| Log-softmax | global max, `sw_exp`, zero-pad to 262,144, `[16,16,1024]` pairwise fold, `sw_log` | [A23] 8-block (per-block max/sum, rescale, tree of 8) | **different** (8/16 random rows differ) |

**Fix (pre-sliced KV path):** `ZeroTimModeSpec.p29_trainer=True` for `w8_oz2`/`w8_oz2_all` selects `open_page_mode="p29_trainer"` in `pallas_ozaki_rpa_presliced` (own page → exact FP32 tree; earlier pages → sealed Ozaki slices; 512-token segment merge) and `ozaki_ops.p29_vocab_log_normalizer`. `d3x2t` (the [A23] lineage) is unchanged; without `TPU_ZERO_TIM_PRESLICED_KV=1`, `w8_oz2` keeps P63's spec (documented as not trainer-exact).

**Verification (TPU v7x):**
- Kernel vs P29 `p7_causal_attn_var_tpu` (W8-Oz2 attention), bitwise: prefill `B=2,S=256` 512/512 rows + 3/3 decode steps; `S=300` 300/300 + **130/130** decode steps (crossing a seal); `S=1024` 1024/1024 + 2/2 (2 segments); `B=2,S=1100` 2200/2200 + 4/4 (3 segments). Log-softmax vs P29 `canon_logsm_stats_tpu`: bitwise (the [A23] 8-block form differs on 8/16 rows).
- E2E `w8_oz2` + pre-sliced KV: **P61 cross-HW 508/508 (`max_ulp=0`, `sha1=e608ca28640ba3c5` == reference) at TP=1, 2 and 4**, P7 open-page `Decode==Prefill` 16/16 at TP=1/2/4; `d3x2t` re-run unchanged (106,884/106,884, `sha1=a97deace3c98660a`); Stage-1 kernel checks 22/22; CPU pytest 23/23.
- Cost of the trainer-exact open page, decode total ms/step (× BF16 `off` of §9.5) — supersedes the `w8_oz2` column of §9.5, which used P63's open page:

| TP | `B=1` | `B=16` | `B=64` | Prefill 512 |
| :-: | :-: | :-: | :-: | :-: |
| 1 | 2.40 (1.10×) | 5.84 (2.15×) | 18.98 (**3.61×**) | 24.57 s (2.96×) |
| 2 | 2.65 (1.06×) | 4.85 (1.78×) | 14.32 (**3.67×**) | 14.56 s (3.10×) |
| 4 | 2.86 (1.04×) | 5.17 (1.75×) | 14.23 (**3.45×**) | 14.69 s (2.80×) |

The `≤ 4×` decode target still holds at every B and TP; the exact FP32 own-page tree costs +0.3 to +2.9 ms/step at `B=64` relative to the Ozaki open page.

---

## 10. P69 Speculative Decoding + Zero-TIM (`feat/zero-tim-spec`)

Combines P67 trainer-exact Zero-TIM serving (`feat/zero-tim-int8-kv` @ `87a3fe8`) with P66 exact FP32 speculative rejection sampling and `processed_logprobs` (`feat/tpu-spec-processed-logprobs` @ `3163373`, stacked on PR #3866 `97d5825`). Builds directly on the standalone coupled speculative Zero-TIM verification design of P16 (`[A29]`, 40L 35B MoE+GDN) and P29 (`[A32]`, `W8-Oz2` coupled BF16 draft, 92.7–96.2% accept) — reusing `Prefill[t] == Decode[t]` open-page invariance (`p29_trainer`), coupled verify semantics (fast draft, trainer-exact canonical target), and the single-source pure-JAX `kernels/zero_tim/ozaki_ops.py` leaf shared with the trainer.

### 10.1 Integration Fixes & Kernel Specialization

1. **Merge (`tpu_runner.gather_logprobs`)**: Honors `logprobs_mode` (`raw_logits` / `processed_logits` skip normalization) while dispatching normalized Zero-TIM modes through `ozaki_vocab_log_norm` (P29 normalizer for `w8_oz2`), automatically covering plain, prompt, and `spec_logprobs.gather_spec_processed_logprobs` verify rows.
2. **Keep-Open-View Pre-Sliced KV Layout (`mode_spec.py`, `pallas_ozaki_kv.py`, `attention.py`)**: Under speculative decoding, a draft that writes slot 127 seals the page in place; if that draft is then rejected, `seq_lens` rolls back (`kv_len - q_len < (kb+1)*128`) and the next step reads the BF16 open view, which the default overlapping layout had overwritten with Ozaki slices. Measured rollback probe on TPU v7x (`w8_oz2` & `d3x2t`, `t_pad ∈ {8, 128}`): default layout fails `0/3` rows (`max |diff| = 127.02`); `keep_open_view=True` stores slices in `[rows_tok, n_slots)` (`w8_oz2` `33 -> 49` slots/page at `H_KV=8`, `num_gpu_blocks 2,618 -> 1,763`), giving **`3/3` bitwise-equal rows (`max |diff| = 0.0`)** on both modes and buckets, with a fail-fast guard in `PallasAttentionBackendImpl`.
3. **`-inf` Masking in Canonical Vocab Normalizers (`ozaki_ops.py`)**: Under `logprobs_mode="processed_logprobs"` with `top_k`/`top_p`, `reconstruct_processed_logits` emits `-inf` for filtered vocab entries. Previously `sw_exp(-inf)` computed `(-inf) * 0.0 = NaN`, which `sw_log(NaN)` bitcast (`0x7FC00000`) to finite **`+89.1283`** — silently corrupting every logprob by `-87.48 nats`. Masking `-inf` (`~jnp.isneginf`) in `ozaki_log_softmax_gather`, `ozaki_vocab_log_normalizer`, and `p29_vocab_log_normalizer` fixes `top_k`/`top_p` (`1.646612` vs FP64 `1.646612`, E2E `512/512` finite, `0` corrupt, `max_topk_prob_sum = 1.0`) while leaving finite inputs bit-identical.
4. **Spec-Verify Kernel Specialization (`pallas_ozaki_kv.py`)**: For `keep_open=True`, sealed-page DMA copies only `[slices0, n_slots)` (33 slots instead of 49), and verify buckets (`64 < t_pad <= 512`, `q_len <= 8`) use `bq_tok=8` (`bm=64`) instead of `bq_tok=16` (`bm=128`): single KV scan per request for `K <= 7` with half the padded VPU/MXU rows — **Measured** TPU v7x `w8_oz2` TP=1 kernel latency drops `-11.6%` at `B=16 q=6` (`0.806 -> 0.712 ms`), `-24.7%` at `B=64 q=4` (`1.591 -> 1.199 ms`), and `-25.1%` at `B=64 q=6` (`1.683 -> 1.260 ms`), bitwise equal (`eq=True`) on all shapes.
5. **Known MTP Blocker (Documented)**: `Qwen3-0.6B` has no trained MTP head. Testing `Qwen3_5ForCausalLM` + `Qwen3_5MTP` (`method="mtp"`, `load_format="dummy"`, 4L) succeeds on BF16 (`1,116` XLA graphs, `11,849.6 pure tok/s` at `B=64, α=0.90`, self-consistency `95/128 = 74.2%`, `max_ulp=64`), whereas `TPU_ZERO_TIM_PRESLICED_KV=1` fails fast during executor init because `tpu_block_size_utils._pool_row_tokens` (`tpu_block_size_utils.py:148`) probes `get_kv_cache_shape(block_size=2)` to test token-linearity (`attention.py:660` requires `block_size in (1, 128)`). Follow-up: handle `block_size` linearity probing for pre-sliced pages and run the MTP drafter in native BF16 (as in P16/P29) while keeping only target verify in Zero-TIM `w8_oz2`.

### 10.2 Bitwise 0-ULP Verification (`Qwen3-0.6B`, TP=1, TPU v7x) — **Measured**

All `w8_oz2` serving logprobs compared against the P29/P61 Zero-TIM trainer (`make_canon_prefill_var_tpu`, `W8_Oz2`, sanity `508/508` `sha1=e608ca28640ba3c5`):

| Verification Suite | Mode / Spec | Matched / Compared | `max_ulp` | Notes |
| :--- | :--- | ---: | ---: | :--- |
| P61 Prefill (508 tok) | `w8_oz2` no-spec | **508 / 508 (100%)** | **0** | `sha1=e608ca28640ba3c5` |
| P62 GSM8K Prefill (512 trajs) | `w8_oz2` no-spec | **106,884 / 106,884 (100%)** | **0** | `sha1=d75a1d505809aba4` |
| P61 Teacher-Forced Spec (`K=5`, 2-pass union) | `w8_oz2` spec | **504 / 504 (100%)** | **0** | 4/508 boundary prefill tokens unlogged |
| P62 GSM8K Teacher-Forced Spec (`K=5`, 2-pass union) | `w8_oz2` spec | **106,883 / 106,883 (100%)** | **0** | Pass 1: `106,689/106,689` (`prefill/draft/bonus/decode`) |
| Live Natural `ngram K=3` Greedy (64 seqs) | `w8_oz2` spec | **12,476 / 12,476 (100%)** | **0** | `64/64` seqs bit-identical to no-spec |
| Live Natural `ngram K=3` `T=1.0` (64 seqs) | `w8_oz2` spec | **13,113 / 13,113 (100%)** | **0** | All 5 row types incl. `recovered` `2,553/2,553` |
| Live Natural `ngram K=5` Greedy / `T=1.0` (64 seqs) | `w8_oz2` spec | **12,476/12,476** & **12,436/12,436** | **0** | `64/64` greedy seqs bit-identical to no-spec |
| Negative Control: `d3x2t` TF Spec (`K=5`, 64 trajs) | `d3x2t` (`a23_block`) | **690 / 12,560 (5.49%)** | 1.28e9 | `max_abs=0.421`; proves `p29_trainer` open page required |

Unit tests: `tests/kernels/test_zero_tim_ozaki.py` **30/30 PASS** (CPU); TPU pytest (`-m tpu_test`) **87/87 PASS**; `VLLM_XLA_CHECK_RECOMPILATION=1` **`steady_new_xla_graphs = 0`** across all steady-state `ngram` sweeps (`offns`, `offk3`, `offk5`, `w8ns`, `w8k3`, `w8k5`, `nb_w8k3`, `nb_offk3`, `fixed_w8ns`, `fixed_offns`).

### 10.3 Serving Throughput & Acceptance Break-Even (`Qwen3-0.6B`, TP=1, TPU v7x) — **Measured**

1. **Natural `ngram` on GSM8K (`[8,16,64,128,256,512,2048]` buckets + `bq_tok=8`)**: Acceptance is only `30.5–33.9%` (`1.23–1.32 tok/step`), below break-even for both stacks at `B >= 16`: `w8_oz2 K=3` gets `308.9 / 1,593.3 / 2,721.8 tok/s` (`B=1/16/64`; up `+54.7%` at `B=64` vs missing `[128,256]` buckets `1,759.7`) vs `w8ns` `330.0 / 2,424.6 / 4,237.8`, BF16 `offk3` `443.5 / 3,008.1 / 6,934.7`, BF16 `offns` `355.9 / 2,961.7 / 8,468.0`.
2. **High-Acceptance Natural `ngram K=3` (structured/code-copy prompts, `81–89%` accept, `2.61–3.07 tok/step`)**: `w8_oz2` hits **`564.9 / 2,848.0 / 5,213.8 tok/s`** at `B=1/16/64` (`1.59× / 0.96× / 0.62×` BF16 no-spec; `+71% / +17% / +23%` over `w8ns`; `1.55× / 2.37× / 2.37×` slower than BF16 `offk3`).
3. **Controlled Acceptance-Rate Sweep (`K=5`, fixed `P=256, G=128`, `ignore_eos=True`, pure decode `tok/s`, zero-draft-cost upper bound — `Single-knob synthetic-drafter sweep`)**:

| Regime | `tok/step` | `B=1` `w8_oz2` vs BF16 (×) | `B=16` `w8_oz2` vs BF16 (×) | `B=64` `w8_oz2` vs BF16 (×) |
| :--- | ---: | ---: | ---: | ---: |
| No-spec (`fixed_ns`) | 1.00 | 327.8 vs 382.4 (1.17×) | 3,894.2 vs 5,527.7 (1.42×) | 5,310.0 vs 13,865.6 (2.61×) |
| `K=5, α=0.50` (`acc=19.7%`) | 1.95 | 395.1 vs 576.7 (1.46×) | 2,348.3 vs 6,172.5 (2.63×) | 1,354.0 vs 4,519.8 (3.34×) |
| `K=5, α=0.75` (`acc=46.2%`) | 3.21 | 734.1 vs 1,131.9 (1.54×) | 3,749.1 vs 9,769.2 (2.61×) | 5,058.2 vs 13,296.3 (2.63×) |
| `K=5, α=0.90` (`acc=73.1%`) | 4.46 | **1,069.9** vs 1,732.6 (1.62×) | **5,704.7** vs 14,756.7 (2.59×) | **6,848.7** vs 16,936.9 (2.47×) |
| `K=5, α=0.96` (`acc=88.7%`) | 5.16 | **1,200.4** vs 1,887.1 (1.57×) | **6,777.9** vs 17,118.8 (2.53×) | **8,052.3** vs 19,848.6 (2.46×) |

**Conclusion**: Spec decoding + `w8_oz2` delivers **100% 0-ULP trainer-exact serving**, beats BF16 no-spec at `B=1` (`2.8–3.1×`) and `B=16` (`1.03–1.23×` for `α >= 0.90`), and speeds up `w8_oz2` `B=64` pure decode by `+52%` (`5,310 -> 8,052 tok/s`), **but cannot beat BF16 no-spec at `B=64` (`1.72×` slower) or narrow the `w8_oz2 vs BF16 spec` gap below `~2.46×` on TPU v7x**, because TPU v7x's emulated INT8 MXU (`0.96×` BF16, P3/P61) imposes a hard `~2.45×` batched compute floor once `B*(K+1) >= 96`. (*Inferred* from P7/P61: on NVIDIA B200 with native 2× INT8 TensorCores, where batched `W8-Oz2` GEMMs run at `0.90–1.16×` BF16, high-acceptance spec decode shifts work into the native-INT8 regime.)

---

## 11. P68 MoE Zero-TIM (`VllmUnquantizedFusedMoEMethod`, `TpuGateLinear`, TP & EP)

**Base**: `87a3fe8` (P67 trainer-exact `p29_trainer` pre-sliced KV). **Scope**: Real `vllm-torchtpu` serving path for sparse MoE (`OLMoE-1B-7B` 64E top-8 and `Qwen3-30B-A3B` 128E top-8); `tpu-inference` out of scope. Default off (`TPU_ZERO_TIM_MODE=off`).

### 11.1 Exhaustive Exactness Map (Every Matmul & Reduction in an MoE Layer)

For cross-hardware `0-ULP` parity, **every** matmul and reduction on the forward path must be canonical/Ozaki (plain FP32 matmul is not bitwise cross-HW):

| # | Op / Reduction | Hook Point | Canonical Exact Implementation | TP / EP Contract |
|---|---|---|---|---|
| 1 | **Attention QKV / O** | `VllmUnquantizedLinearMethod`, `TpuRowParallelLinear` | `pallas_oz_gemm` (`lin_cfg`); `o_proj` uses `AllReduce(MAX)` + `int32 AllReduce(SUM)` | Exact across `TP ∈ {1, 2, 4}` |
| 2 | **QK-Norm, LayerNorm & Residual Add** | `ir_ops.py` (`rms_norm`, `fused_add_rms_norm`) | `rms_norm_sw` (power-of-2 tree sum + `sw_rsqrt`); `add_rms_norm_sw` accepts FP32 MoE output (`ftz_f32(x) + ftz_bf16(res)`) before single BF16 cast | OLMoE full-dim 2048 QK-Norm is AllGathered by vLLM before `q_norm`/`k_norm` |
| 3 | **Router Gate Matmul** | `layers/adapter/gate_linear.py` (`@GateLinear.register_oot` `TpuGateLinear`) + `prepare_zero_tim_model` | `ozaki_col_mm(..., out_fp32=True, is_gate=True)` using `spec.effective_gate_cfg` (`(3,2,2)` for `moe_d3x2t`, `(2,2,2)` for `l2x2f`, `(2,1,1)` for `w8_oz2`; `N` padded to 128) | Replicated on all ranks; covers both `quant_config=None` (`OlmoeMoE`) and quantized configs (`Qwen3Moe`) |
| 4 | **Router Softmax & Top-K** | `pallas_ozaki_moe.py:ozaki_bitkey_router_topk_jax` | Power-of-2 binary-tree softmax (`sw_exp`, `tree_sum_pow2`, `sw_recip`, `ftz_f32`) + signed-int32 IEEE-754 bit-key stable top-k (lowest expert ID wins ties) + optional binary-tree renormalization (`Qwen3-MoE`) | Identical `topk_ids` / `topk_weights` on all ranks; calls `layer.capture_fn(topk_ids)` |
| 5 | **Expert `w13` (gate+up) GMM** | `VllmUnquantizedFusedMoEMethod` → `pallas_ozaki_moe.py:pallas_oz_gmm` | Fused Mosaic Pallas grouped int8 GEMM (`lin_cfg`, dynamic `tk <= 1024` Ironwood MRB guard, dynamic `tn ∈ {128..1024}`, `M >= 2*tm` metadata guard) → BF16 | TP: column-sharded `2*I_loc`; EP: local experts only (`[experts_start, experts_start + E_loc)`) |
| 6 | **Expert SwiGLU** | `ozaki_ops.py:silu_mul_sw` | Sign-stable `sw_sigmoid(g)` → `(g * sig).bf16.f32 * u.f32 → bf16` | Elementwise on local `I_loc` |
| 7 | **Expert `w2` (down) GMM & TP/EP Collectives** | `VllmUnquantizedFusedMoEMethod` + `VllmMoERunner._fused_output_is_reduced=True` | **TP=1**: fused `pallas_oz_gmm(..., out_bf16=False)` (0 int32 HBM). **TP>1**: load-time `AllReduce(MAX)` on `w2` row amax; runtime `AllReduce(MAX)` on `act_sorted_loc` amax → `pallas_oz_gmm_row_raw` (`[mo+1, M*K, H]` int32) → exact `int32 AllReduce(SUM)` → FP32 epilogue. **EP>1**: local-expert-only `pallas_oz_gmm` → disjoint `[M, topk, H]` bitcast-int32 (0 for non-local slots) → exact `int32 AllReduce(SUM)` → bitcast-fp32 | `VllmMoERunner._fused_output_is_reduced=True` suppresses lossy BF16 TP all-reduce; hybrid TP+EP fails closed |
| 8 | **Weighted Expert Combine** | `pallas_ozaki_moe.py:canon_moe_combine_f32` | Fixed-slot power-of-2 binary-tree sum of `ftz_f32(ye_slots * topw)` → returns **FP32** `[M, H]` to next layer's `add_rms_norm_sw` | Exact 3-level tree for `topk=8` |
| 9 | **Shared Experts (if present)** | `MergedColumnParallelLinear` / `RowParallelLinear` | Existing P63/P67 Ozaki linear path | Exact across TP |
| 10 | **`lm_head` & Log-Softmax** | `ParallelLMHead` + `ozaki_ops.py:p29_vocab_log_normalizer` | Ozaki `lm_cfg` → FP32 logits → global-max 262,144-fold (bitwise equal to P19 65,536-fold at `V=50,304`) | Exact across TP |

New modes in `mode_spec.py`: `moe_d3x2t` (`lin=(2,2,2), down=(3,2,2), gate=(3,2,2), qk=(2,2,2), pv=(3,2,2), lm=(2,2,2), p29_trainer=True`, matching P19/P61 `D3x2t`) and `l2x2f` (`(2,2,2)` with `pv=(3,2,2), p29_trainer=True`, matching P61 `L2x2f`). Existing `d3x2t` and `w8_oz2` modes also run on MoE unchanged.

### 11.2 Stage-1 Kernel Verification & Roofline Microbench (TPU v7x, 1 TC) — **Measured**

- **Bitwise Verification (`pallas_oz_gmm` vs `oz_ragged_dot_gmm_ref`)**: **8/8 shapes `0 / 65,536` diffs (`max_abs=0.0`)** across `OLMoE` TP=1/2 (`moe_d3x2t`, `l2x2f`, `w8_oz2`, `d3x2t`) and `Qwen3-30B-A3B` TP=1/2/4 (`w8_oz2`). Full MoE block parity: `TP=1 == TP=2 == EP=2` **`0` diffs** for both `moe_d3x2t` and `w8_oz2`. CPU pytest: **28/28 PASS** (`test_zero_tim_ozaki.py`).
- **Kernel Microbench vs Native BF16 `lax.ragged_dot` & Weight-HBM Roofline (3.7 TB/s)**:

| Model | M (active E) | BF16 (ms) | HBM Roof (ms) | `moe_d3x2t` (ms) | ×BF16 | `w8_oz2` (ms) | ×BF16 |
| :--- | :--- | ---: | ---: | ---: | :-: | ---: | :-: |
| `OLMoE-1B-7B` (64E) | 1 (8) | 0.191 | 0.027 | 0.298 | **1.57×** | 0.249 | **1.30×** |
| `OLMoE-1B-7B` (64E) | 16 (54) | 0.436 | 0.184 | 0.917 | **2.10×** | 0.640 | **1.47×** |
| `OLMoE-1B-7B` (64E) | 64 (64) | 0.627 | 0.218 | 1.201 | **1.92×** | 0.843 | **1.35×** |
| `OLMoE-1B-7B` (64E) | 512 (64) | 0.923 | 0.218 | 1.940 | **2.10×** | 1.565 | **1.69×** |
| `OLMoE-1B-7B` (64E) | 2048 (64) | 1.797 | 0.218 | 4.856 | **2.70×** | 4.093 | **2.28×** |
| `Qwen3-30B-A3B` (128E) | 1 (8) | 0.171 | 0.020 | 0.310 | **1.81×** | 0.286 | **1.67×** |
| `Qwen3-30B-A3B` (128E) | 16 (79) | 0.457 | 0.201 | 1.282 | **2.81×** | 1.029 | **2.25×** |
| `Qwen3-30B-A3B` (128E) | 64 (122) | 0.685 | 0.311 | 2.003 | **2.92×** | 1.598 | **2.33×** |
| `Qwen3-30B-A3B` (128E) | 512 (128) | 0.932 | 0.326 | 2.891 | **3.10×** | 2.422 | **2.60×** |
| `Qwen3-30B-A3B` (128E) | 2048 (128) | 1.628 | 0.326 | 5.848 | **3.59×** | 5.099 | **3.13×** |

### 11.3 Stage-2 E2E Verification & Serving Throughput (`vllm-torchtpu`, TPU v7x) — **Measured**

All runs compiled (`enforce_eager=False`, `compile_sizes=[8,16,64,512,1280,2048]`, `block_size=128`, `max_model_len=1408`, `max_num_seqs=64`, `logprobs_mode="processed_logprobs"`, `tpu_moe_topk_weights_float32=True`, `TPU_ZERO_TIM_PRESLICED_KV=1` for Zero-TIM modes).

#### Bitwise 0-ULP & 0-Router-Flip Verification

| Model | Mode | Parallel | vs P61 B200 Ref (508 tok) | vs TP=1 / TP=2 (508 tok) | Router Flips (`131,072` slots) | P7 `Decode==Prefill` |
| :--- | :--- | :-: | :--- | :--- | :---: | :---: |
| `OLMoE-1B-7B` | `moe_d3x2t` | TP=1 | **508/508 (100%, `max_ulp=0`, `6c4f61df6979d794`)** | ref (`4031be652f1053cf`) | **0 / 131,072** | **16/16 (`0 ULP`)** |
| `OLMoE-1B-7B` | `l2x2f` | TP=1 | **508/508 (100%, `max_ulp=0`, `84032d7f2d2b1ca4`)** | — | **0 / 131,072** | **16/16 (`0 ULP`)** |
| `OLMoE-1B-7B` | `moe_d3x2t` | TP=2 | **508/508 (transitive via TP=1)** | **508/508 (`0 ULP`, `4031be652f1053cf`)** | **0 / 131,072** | **16/16 (`0 ULP`)** |
| `OLMoE-1B-7B` | `moe_d3x2t` | EP=2 | **508/508 (transitive via TP=1)** | **508/508 (`0 ULP`, `4031be652f1053cf`)** | **0 / 131,072** | **16/16 (`0 ULP`)** |
| `OLMoE-1B-7B` | `w8_oz2` | TP=1/2, EP=2 | *(W8 recipe)* | **508/508 (`0 ULP`, `f6b24d4733481c67` across all 3)** | **0 TP/EP flips** | **16/16 (`0 ULP`)** |
| `OLMoE-1B-7B` | `off` (BF16) | TP=2 / EP=2 | — | — | 15,078 / 15,797 | 2/16, 1/16 |
| `Qwen3-30B-A3B` | `w8_oz2` | TP=2 / EP=2 | — | **508/508 (`0 ULP`, `548b14c84fa38a26`)** | — | **16/16 (`0 ULP`)** |
| `Qwen3-30B-A3B` | `off` (BF16) | TP=2 / EP=2 | — | 0/508 (`max_ulp=617,574`) | — | 1/16 (`max_abs=0.22`) |

#### Serving Throughput vs Native BF16 (`off`) — Decode `ms/step` Total (Pure) & Prefill `64×512`

| Model | Parallel | Mode | Prefill `64×512` (s / ×BF16) | Decode `B=1` | Decode `B=16` | Decode `B=64` |
| :--- | :-: | :--- | :--- | :--- | :--- | :--- |
| `OLMoE-1B-7B` | TP=2 | `off` (BF16) | 0.587s (55,820 tok/s) | 2.62 (2.57) ms | 3.27 (3.09) ms | 5.65 (5.06) ms |
| `OLMoE-1B-7B` | TP=2 | `w8_oz2` | 2.421s (**4.12×**) | 4.07 (3.87) ms (**1.55×**) | 7.81 (6.90) ms (**2.39×**) | 17.40 (13.87) ms (**3.08× / 2.74× pure**) |
| `OLMoE-1B-7B` | TP=2 | `moe_d3x2t` | 2.753s (**4.69×**) | 10.12 (9.89) ms (**3.86×**) | 13.64 (12.61) ms (**4.17×**) | 24.73 (20.59) ms (**4.38× / 4.07× pure**) |
| `OLMoE-1B-7B` | EP=2 | `off` (BF16) | 0.570s (57,512 tok/s) | 2.46 (2.41) ms | 3.07 (2.89) ms | 5.65 (5.08) ms |
| `OLMoE-1B-7B` | EP=2 | `w8_oz2` | 2.419s (**4.24×**) | 4.51 (4.31) ms (**1.83×**) | 7.68 (6.78) ms (**2.50×**) | 16.65 (13.12) ms (**2.95× / 2.58× pure**) |
| `OLMoE-1B-7B` | EP=2 | `moe_d3x2t` | 2.633s (**4.62×**) | 10.37 (10.13) ms (**4.22×**) | 13.70 (12.73) ms (**4.46×**) | 23.92 (20.02) ms (**4.23× / 3.94× pure**) |
| `Qwen3-30B-A3B` | TP=2 | `off` (BF16) | 1.322s (24,787 tok/s) | 4.72 (4.56) ms | 7.56 (7.23) ms | 14.24 (12.98) ms |
| `Qwen3-30B-A3B` | TP=2 | `w8_oz2` | 7.160s (**5.42×**) | 16.47 (15.61) ms (**3.49×**) | 34.22 (31.57) ms (**4.53×**) | 74.48 (63.52) ms (**5.23× / 4.89× pure**) |
| `Qwen3-30B-A3B` | EP=2 | `off` (BF16) | 1.288s (25,438 tok/s) | 4.65 (4.51) ms | 7.06 (6.75) ms | 12.70 (11.51) ms |
| `Qwen3-30B-A3B` | EP=2 | `w8_oz2` | 6.530s (**5.07×**) | 15.22 (14.55) ms (**3.27×**) | 27.21 (24.79) ms (**3.85×**) | 59.33 (49.43) ms (**4.67× / 4.29× pure**) |

*Note*: Stock BF16 `OLMoE` at `TP=1` hits an upstream RPA v3 VMEM OOM on `H_KV=16` (`RPAm-p_128-bq_1024_1024-bkv_1408_512`), whereas Zero-TIM `pallas_ozaki_rpa_presliced` fits cleanly in 56 MiB VMEM at `TP=1` (`w8_oz2` `4.95 / 10.54 / 23.28 ms/step` at `B=1/16/64`; `moe_d3x2t` `17.66 / 22.23 / 38.28 ms/step`). Under `EP=2`, `Qwen3-30B-A3B` `w8_oz2` is **20–26% faster than `TP=2`** because each rank executes only its local half of the 128 experts without materializing `[mo+1, M*K, H]` int32 partials.


---

## 12. P90 Production Completion: `Qwen3.5-35B-A3B` (GDN, Shared/Biased Experts, TP×EP, Hybrid Zero-TIM 2.0 MXFP4, & `KI-40`)

**Branch**: `feat/zero-tim-35b` stacked on `d31deb2` (`feat/zero-tim-moe` + `pow2_f32` underflow/overflow guard). **CPU Unit Suite**: `59/59` PASS (`tests/kernels/test_zero_tim_ozaki.py`).

### 12.1 Architecture & Integration Map (`Qwen3.5-35B-A3B`: 30 GDN + 10 Full-Attn, 256E Top-8 + Shared Expert)

| # | Component | Hook / Source File | Canonical Zero-TIM Implementation | Notes / Contracts |
|---|---|---|---|---|
| 1 | **30× GatedDeltaNet (GDN) Layers** | `kernels/gdn/v3/{compute_conv1d,compute_gdn,wrapper,config}.py`, `layers/core/gdn_attention.py`, `gdn_pool_layout.py` | Reuses P16/P20 canonical `rec_f32` recurrence (`ftz_bf16`, `sw_exp`, `sw_rsqrt`, `tree_sum_pow2`) in pure FP32 for both prefill (`pallas::ozaki_gdn_prefill`) and decode (`pallas::ozaki_gdn_decode`), plus canonical depthwise `conv1d` + `sw_silu` + `TpuRMSNormGated` (`layers/adapter/layernorm.py`, preserving exact `eps`) | Forces non-pooled GDN state layout (`pool_gdn=False`) and suppresses GDN prefix caching (`tpu_platform.py`) so Prefill[t] == Decode[t] at `0 ULP` |
| 2 | **Partial/Multimodal RoPE (`MRotaryEmbedding`)** | `layers/adapter/rotary_embedding.py`, `models/vllm/qwen3_next_patch.py` | Discovers `MRotaryEmbedding` subclasses in addition to `RotaryEmbedding`; generates Cody-Waite `sw_sincos` tables in FP64→BF16 with `rotary_dim` partial-slice support | Exact `0 ULP` match across full-attention layers (`L3,7,...,39`) |
| 3 | **Biased Routing, Shared Expert & Mixed `TP × EP`** | `layers/adapter/quantization/unquantized.py`, `layers/adapter/custom_ops/moe_runner.py`, `kernels/zero_tim/pallas_ozaki_moe.py` | Supports optional `e_score_correction_bias` (applied in FP32 for expert selection while keeping unbiased renormalized weights), shared expert (`MergedColumnParallelLinear` + `RowParallelLinear` + `shared_expert_gate` sigmoid via `sw_sigmoid`), and 2D `TP_moe × EP` collective math (`AllReduce(MAX)` + `int32 AllReduce(SUM)` over `intra_chip` + disjoint bitcast-`int32` sum over `ep_group`) | 2D `TP_moe × EP` math is unit-verified `0-ULP`; see §12.2 for upstream TorchTPU `device_assignment_pipeline.cc:160` subgroup caveat on 8-core `2x2x1` |
| 4 | **P87 Hybrid Zero-TIM 2.0 (`hybrid_mxfp4_a` / `hybrid_mxfp4_b`)** | `envs.py`, `mode_spec.py`, `kernels/zero_tim/pallas_ozaki_moe.py`, `layers/adapter/custom_ops/zero_tim_ops.py` | `w8_oz2` dense spine (~4.1% params: attention, GDN, router gate, shared expert, `lm_head`) + CertiSum MXFP4 (`E2M1` + `E8M0` per-32 block) routed experts (~95.9% params) with exact integer-accumulator CertiSum certification (`sum_k |x_k w_k|` bound) & `w8_oz2` fallback for uncertified rows. **Var A** (`hybrid_mxfp4_a`): BF16-materialized GMM (`0` nibble unpack). **Var B** (`hybrid_mxfp4_b`): 4.25-bit nibble-packed (`uint32`, 8 nibbles/word) with in-VMEM Mosaic Pallas unpack (`n_d = d // 128` bitcast contract). Optional `TPU_ZERO_TIM_FREE_BF16=1` frees duplicate BF16 weights post-quantization | `Var A == Var B` at `0 ULP` across all 40 layers (`c651e0de1501d440`); supports optional `had32` Walsh-Hadamard-32 rotation |
| 5 | **Nested `lm_head` Discovery & Fail-Closed Guard (`397e3cf`)** | `layers/adapter/custom_ops/zero_tim_ops.py:929-958`, `layers/adapter/dp_vocab_parallel.py:254-264` | Walks `model.modules()` for `ParallelLMHead` / nested `lm_head` (fixing silent BF16 `lm_head` fallback on VLM wrappers like `Qwen3_5MoeForConditionalGeneration` even under `language_model_only=True`); `TpuLogitsProcessor._apply_head` raises `RuntimeError` if `TPU_ZERO_TIM_MODE != "off"` and `_ozaki_lm_w0` is missing | Caught by cross-engine 40L audit; Ozaki `(2,2,2)` `lm_head` adds only `+0.3%–1.1%` decode latency and `+0.12 GiB` HBM |

### 12.2 Upstream TorchTPU Caveat: 2D Hierarchical EP (`TPU_MOE_HIERARCHICAL_EP=1`)

In upstream `vllm-torchtpu`, `hierarchical_moe_parallel_config()` is only wired into `kimi_k3/moe.py`; passing `--hier` on `Qwen3.5-35B-A3B` is therefore a no-op matching flat `EP=8`. Our `unquantized.py` 2D `TP_moe × EP` collective path is unit-verified `0-ULP` in `tests/kernels/test_zero_tim_ozaki.py`, but wiring `hierarchical_moe_parallel_config()` directly into `tpu_runner.py` on an 8-core `2x2x1` Ironwood host triggers an upstream TorchTPU collective hang at `device_assignment_pipeline.cc:160` (`[0,1,4,5,2,3,6,7] != [0,1,4,5,6,7,2,3]`) when mixing 2-rank `intra_chip` and 8-rank `ep_group` collectives in one compiled graph. The experimental `tpu_runner.py` hook was reverted so `feat/zero-tim-35b` stays clean on `397e3cf`; flat `EP=8` (`TP=8, enable_expert_parallel=True`) is the production-verified path.

### 12.3 Stage 2A & 2B Bitwise Verification (`Qwen3.5-35B-A3B`, TPU v7x) — **Measured**

1. **Stage 2A Cross-HW (`B200 ↔ TPU v7x`) Layer-0 & Kernel Parity**:
   - **B200 ↔ v7x Layer-0 (`GDN + 256E MoE + shared expert`)**: `5/5` variants (`p87_ref+gdn_p87`, `p87_ref+gdn_p90`, `p90_var_a+gdn_p90`, `p90_var_b_xla+gdn_p90`, `p90_var_b+gdn_p90`) hit **`100.0%` `0-ULP`** (`max_ulp=0`, `0/64` router flips, SHA-256 `ce4c58cee4cf2037...`) against P87's archived B200 reference.
   - **On-TPU v7x Kernel Suite (`v7x_kernel_parity.json`)**: `ALL_ZERO_ULP=True` across GDN prefill/decode (`n_kq∈{2,16}`, `n_v∈{4,32}`, lengths `1..133`), `pallas_oz_gmm` (`196,608/196,608` `0-ULP`), and 7 Hybrid MXFP4 shapes (`E∈{16,256}`, `M∈{8,64,512}`, `packed∈{False,True}`, `had32∈{False,True}`, `force_fb∈{False,True}`, up to `1,048,576/1,048,576` `0-ULP`).
2. **Stage 2B Full 40-Layer `vllm-torchtpu` Engine Parity (`21/21` archived JSONs, 8 prompts × 32 decode tokens = 256 tokens)**:
   - **Post-`KI-40` (`397e3cf`, Ozaki `(2,2,2)` `lm_head` + fail-closed)**:
     - `w8_oz2` (`TP=1`, `TP=8`, `TP=8 EP=8`): **3/3 identical `0-ULP`** (`sha1_gen_declp=8102b92f33614984`, `256/256` `Prefill==Decode`).
     - `hybrid_mxfp4_{a,b}` (`Var A EP=8`, `Var B TP=8`, `Var B EP=8`): **3/3 identical `0-ULP`** (`sha1_gen_declp=c651e0de1501d440`, `Var A == Var B`, `256/256` `Prefill==Decode`).
   - **Pre-`KI-40` (`bb6f788`, 40L Zero-TIM backbone + BF16 `lm_head`)**: `8/8` `w8_oz2` (`TP∈{1,2,4,8}`, `TP=4 EP=4`, `TP=8 EP=8` eager & compiled) = `7ea9b5bd0b32c684`, `256/256` `P==D`; `5/5` `hybrid_mxfp4_{a,b}` (`TP=1`, `TP=8`, `EP=8`) = `ce17e476a11859c3`, `256/256` `P==D`.
   - **Stock BF16 (`off`)**: `TP=8` (`4d8a09ed01c7f2ac`, `103/256` `P==D`) vs `TP=8 EP=8` (`6bf167dbd455f752`, `98/256` `P==D`) diverge across both parallelism and prefill-vs-decode.
   - **Independent Cross-Engine & 1P1D Confirmation on `397e3cf`**: Cross-engine 40-layer MaxText-ZeroTIM trainer ↔ `vllm-torchtpu` rollout proved `256/256` `0-ULP` (`8102b92f33614984`, `0/51,200` router flips) and `435,434/435,434` live RL tokens `0-ULP`; 1P1D disaggregated PD serving proved `0/583,680` R3 mismatches & `233/233` `f32` `0-ULP` on `Qwen3.5-35B-A3B`.

### 12.4 Stage 2B Compiled Serving Throughput & HBM (`TP=8, EP=8, P=256, G=128`, TPU v7x) — **Measured**

All runs compiled (`enforce_eager=False`, `block_size=128`, `gpu_memory_utilization=0.85` [`0.78` for `hybrid_mxfp4_b --free-bf16`]).

| Mode | `--free-bf16` | HBM Used / Rank | KV Blocks | Prefill `B=64` (tok/s) | Decode `B=1` (tok/s / ms) | Decode `B=16` (tok/s / ms) | Decode `B=64` (tok/s / ms) |
| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` (BF16) | No | `8.29 GiB` | 27,848 | 75,558 | 296.0 (3.38 ms) | 4,018.0 (3.98 ms) | 9,594.2 (6.67 ms) |
| `w8_oz2` (`397e3cf`, KI-40) | No | `12.45 GiB` (+50.2%) | 6,920 | 7,650 | 106.6 (9.38 ms) | 1,248.0 (12.82 ms) | 2,704.9 (23.66 ms) |
| `w8_oz2` (`--free-bf16`) | **Yes** | **`4.44 GiB` (-46.4%)** | 7,739 | 7,638 | 107.3 (9.32 ms) | 1,252.8 (12.77 ms) | 2,734.6 (23.40 ms) |
| `hybrid_mxfp4_a` (BF16 GMM) | No | `17.99 GiB` (+117%) | 6,352 | 3,741 | 38.2 (26.17 ms) | 559.6 (28.59 ms) | 1,179.8 (54.25 ms) |
| `hybrid_mxfp4_b` (4.25b VMEM) | No | `12.84 GiB` (+54.9%) | 6,880 | 3,649 | 38.0 (26.33 ms) | 531.4 (30.11 ms) | 1,117.9 (57.25 ms) |
| `hybrid_mxfp4_b` (`--free-bf16`) | **Yes** | **`4.96 GiB` (-40.2%)** | 7,008 | 3,650 | 37.9 (26.38 ms) | 529.8 (30.20 ms) | 1,110.7 (57.62 ms) |

- **Var A vs Var B Bottleneck Finding**: `hybrid_mxfp4_a` (zero nibble unpacking) runs `54.25 ms/step` at `B=64` vs `hybrid_mxfp4_b` `57.25 ms/step` (`+5.5%`), falsifying the hypothesis that VPU 4.25-bit nibble unpacking drives the `2.4×` gap vs `w8_oz2` (`23.66 ms/step`). The bottleneck is CertiSum certification + per-group dispatch/fallback overhead on small `E_loc=32` (`2048×512`) experts; 4.25-bit VMEM unpack adds only `0.6%–5.5%` latency while cutting per-rank weight HBM `-40.2%` (`4.96 GiB`; `ws` stored as `uint32` consumes `3.75 GiB` vs `0.94 GiB` if 4×E8M0-packed).

### 12.5 Stage 3 Live All-TPU Closed-Loop RL (`Qwen3.5-35B-A3B`, DAPO-Math-17k, `seed=42`) — **Measured**

Disaggregated `1H (2x2x1)` MaxText `FSDP=8` BF16 trainer (`cond_fwd_bwd`, FP32 master + host-offloaded AdamW, `token_mean`, `R3 + recompute + TIS(C=2)`, `lr=2e-6`, `B=32`, `P=512`, `C=1024`, file-based weight sync) ↔ `1H (2x2x1)` `vllm-torchtpu TP=8 EP=8` (`397e3cf`):

| Arm (`TPU_ZERO_TIM_MODE`) | Steps | Val@0 → Val@30 (`n=128` greedy) | Mean Step Wall / Gen / Reload | `KI-01` Step-1 Move | Collapse | Notes |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| `off` (BF16) | **30/30** | `14.06% (18/128)` → **`53.12% (68/128)`** (`+39.06 pp`) | `58.54s / 21.66s / 14.49s` | `44/53` bf16 | No | `dlogp_r3: 0.0044→0.0073` |
| `w8_oz2` (`397e3cf`) | **30/30** | `14.84% (19/128)` → **`60.16% (77/128)`** (`+45.31 pp`) | `108.10s / 68.34s / 14.94s` | `44/53` bf16, `12/12` ztim | No | Paired McNemar vs `off`: `+7.03 pp` (`n01=17, n10=8`, 95% CI `[-0.53, +14.59]`, `p=0.1078`; `n=1`, n.s.) |
| `hybrid_mxfp4_b` (`397e3cf`) | **15/30** *(spot preempted at st20)* | `14.84% (19/128)` → *(no val30)* | `252.79s / 200.10s / 15.47s` | `44/53` bf16, `11/14` ztim | No | Train rew `0.094 → 0.500` (`last5=0.625`), `trunc 0.91→0.22–0.50`, `dlogp_r3=0.038–0.042`; stopped after 2nd preemption per budget guard |

### 12.6 Follow-Ups

1. **D4 (deferred)**: MTP pre-sliced KV `block_size=2` fix and §9.6 int8-compressed KV cache.
2. **4×E8M0 Scale Packing for `hybrid_mxfp4_b`** (implemented, opt-in `TPU_ZERO_TIM_MXFP4_WS_PACK=1`, bitwise-identical outputs): `ws` becomes `[E, K_pad//128, N_pad]` `uint32` with byte `j` of row `i` = K-block `4i+j` (5 → 4.25 bit/weight). For Qwen3.5-35B-A3B (`E=256`, `H=2048`, `I=512`, 40 layers) `ws` shrinks from `3.75 GiB` to `0.94 GiB` summed over all experts, i.e. `480 MiB → 120 MiB` per rank at `E_loc=32` (`EP=8`); `wp` (`15 GiB` total) is unchanged.
3. **CertiSum Kernel Fusion**: Fusing activation quantization + CertiSum certification + routed MXFP4 GMM to close the `2.4×` gap between `hybrid_mxfp4_b` (`57.25 ms`) and `w8_oz2` (`23.66 ms`) on `E_loc=32`.
4. **Upstream TorchTPU 2D Subgroup Collective Fix**: Resolve `device_assignment_pipeline.cc:160` subgroup ordering mismatch to unlock true 2D `TP_moe × EP` graphs on 8-core hosts.
5. **Multi-Seed `w8_oz2` STE Bias Gate**: Tracked separately by P106 (`n=3 × 60` steps, `val n=256`, per-layer gradient cosine probe).

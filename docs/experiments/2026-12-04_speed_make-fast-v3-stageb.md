---
date: 2026-12-04
line: speed
arm: make-fast-v3-stageb
status: completed
topics: speed, kaggle-serving, forward-model, omni
result: "32q unsealed H1 force_fp16=True interleaved A/B: SpecUni 6m 3.65x (288.5s->79.0s, 2.57 GiB alloc), E2E-v2 6.00x mean / 6.77x warm (63.9s->10.7s / 9.2s, 5.21 GiB alloc, 0/32 Top-25 flips), Forward-v5 2.51x (94.3s->37.5s, 3.28 GiB), Forward-v4.5 2.67x (76.1s->28.5s, 1.69 GiB); combined Stage-B 3.36x (522.8s->155.7s), 0/32 Top-1 flips across all 4 engines"
---

## 2026-12-04: make-fast-v3-stageb (speed)

### Question
Live `force_fp16=True` Stage-B serving (emulating Kaggle `2×T4` SM75 on an RTX 5090) took `66.3 min` across the 4 neural engines on `406q` (`SpecUni 6m` `2,259s = 37.6 min`, `E2E-v2` `1,070s = 17.8 min`, `Forward-v5` `393s = 6.5 min`, `Forward-v4.5` `254s = 4.2 min`) — risking Kaggle's 9-hour limit on a `2,000–4,000q` hidden test set. What exact-parity, T4-safe (`<= 6.0 GiB` live VRAM, SM75 FP16) optimizations close the gap toward the hardware floor?

### Baseline Profile & Analytic Minimum (Unsealed H1 `32q` / `8q`, `force_fp16=True`)
Profiled strictly on unsealed H1 (`32q`, `3,072` rows, `mlq 32289` and `8q` submodule deep profile `mlq 32293`; ZERO sealed H2 access):

1. **Unifying Root Cause #1 — SM75 FP16 `FragmentCascadeBlock` Fallback Across ALL 4 Engines:**
   - Under `force_fp16=True` (and real Kaggle T4 SM75), `_can_flex_cascade(device)` is `False`.
   - `SpecUni` & `E2E-v2` (`exact_dag=False`) fell back to `_build_packed_sdpa_plan` (Python host-sync bucketing) + `_packed_run_sdpa` (Math SDPA on padded runs): **`~60%` of `SpecUni` `encode_molecules_once`** (`275 ms/chunk` -> `3,928 ms` on 3 chunks: `build_sdpa_plan` `2,832 ms` + `packed_run_sdpa` `969 ms`) and **`85.5%` of `E2E-v2`** (`78.0s / 91.2s` in `encode_e2e_structure`: `packed_run_sdpa` `8,166 ms` + `build_sdpa_plan` `2,493 ms` on 8q).
   - `Forward-v5` & `Forward-v4.5` (`exact_dag="hybrid"`) fell back to `_packed_dag_sdpa` (materializing `(R, H, L, L)` bool masks + Math SDPA): **`48.3s / 80.7s (60%)`** of `Forward-v5` and **`35.0s / 61.6s (57%)`** of `Forward-v4.5` (and forced `pair_budget` clamping to `128k` on `<= 20.5 GiB` GPUs).
2. **Root Cause #2 — Deterministic `index_put` Padding-Collision Serialization in `E2E-v2` (`gpumatch.expand`):**
   - `E2E-v2` sets `torch.use_deterministic_algorithms(True)` (`configure_fp16`). In `casmi.e2s.gpumatch.expand`, `_put` wrote `~400k` empty padding slots per query to the SAME throwaway sentinel slot `n` (`out[:n]`), causing PyTorch's deterministic CUDA `index_put` to sort/serialize those padding collisions 12 times per query (**`882 ms / query`**, `65.6%` of post-cascade `encode_e2e_structure`!).
3. **Root Cause #3 — Redundant TTA Work & Kernel Register Spills:**
   - `SpecUni` Head-1 `_ln_gelu_out_cap_kernel` (`block_ln=32` for `D=256`) spilled registers to local memory (`53.15 ms` vs `21.43 ms` at `block_ln=16` — `2.48×` gap).
   - `SpecUni` Head-2 TTA recomputed weight-independent 54-channel FP64 neutral-loss features and static `TreeCrossAxialLayer` biases (`p2a_bias`, `a2p_bias`, `bond_bias`, `cand_attn_bias`, `frag_tree_bias`) across all 3 views.
   - `E2E-v2` TTA materialized full `EdgeTable` + bilateral/veto on decoupled LL-only views, recomputed `capture_stock_anchor` separately, and recomputed `net.query` for `llonly_sig3_ppmm2`.
4. **Analytic Minimum (RTX 5090 / Kaggle T4 FP16):**
   - `SpecUni`: ~`0.30 TFLOP/q/model` -> ~`15 ms/q/m` realistic 5090 floor (`~25–50 ms/q/m` T4) vs baseline `917 ms/q/m` on 406q.
   - `E2E-v2`: one `Omni` structure trunk + 4 lightweight IsoFormer views -> ~`0.20–0.25 s/q` 5090 floor (`~0.7–1.0 s/q` T4) vs baseline `2.64 s/q` on 406q.
   - `Forward-v5` / `Forward-v4.5`: full `512k` pair tiles with zero-mask Flash DAG attention -> ~`0.8–1.0 s/q` (`v5` with 5-point latent-CE grid) and ~`0.6–0.8 s/q` (`v4.5`).

### Treatments (Exact-Parity, T4-Safe)
1. **SM75+ Zero-Copy Deterministic Triton Flash Run/DAG Attention** (`src/casmi/kernels/dag_run_attention.py`, `src/casmi/forward/cascade.py`, `src/casmi/omni/structure.py`):
   - Single zero-allocation (0 MiB attention matrix VRAM), zero-sync, bitwise-deterministic Triton FlashAttention kernel supporting `exact_dag=False` (`DAG_MODE=0`), `True` (`DAG_MODE=1`), and `"hybrid"` (`DAG_MODE=2`) on SM75+ (`FP16` on SM75 T4; `FP16`/`BF16` on SM80+).
   - Zero-copy `(H, N, HD).transpose(0, 1)` stride handling (eliminates 3 × ~150 MB copies per layer, saving ~0.9 GiB VRAM on `E2E-v2`), `RunTilePlan` zero-sync `query_tile <= BLOCK_M` guard, SM75 `num_stages=1` for `HD=128`, env escape hatch `CASMI_CASCADE_TRITON_RUN=0`.
   - Verified **strictly closer to true FP32** than PyTorch Math FP16 SDPA on real `SpecUni v26` batches (`Layer-0` max diff vs FP32: Triton `0.00129` vs Math FP16 `0.00142`; `spec_ll` max diff vs FP32: Triton `0.00160` vs Math FP16 `0.00241`).
2. **Zero-Collision Deterministic Triton Scatter for `gpumatch.expand`** (`src/casmi/kernels/scatter_unique.py`, `src/casmi/e2s/gpumatch.py`):
   - Drops out-of-range (`idx < 0` or `idx >= n_out`) padding writes in registers without touching a sentinel slot; exact `0.0 ULP` bitwise deterministic under `torch.use_deterministic_algorithms(True)` (cuts `expand()` from `882 ms/q` to `< 5 ms/q`!).
3. **SpecUni Head-1 Register-Pressure Fix & Head-2 TTA/NL Static Feature Caching** (`src/casmi/forward/physics_v5.py`, `src/casmi/treecross/model.py`, `src/casmi/specuni/{data,eval,model,tta}.py`):
   - `block_ln = 16` for `D >= 256` in `_ln_gelu_out_cap_kernel` (`2.48×` faster `run_head1_forward`: `53.15 ms -> 21.43 ms`).
   - Precompute 54-channel FP64->FP32 `NeutralLossPairBias.compute_static_features` once per chunk in `prepare_shared_chunk_gpu`; reuse static `x_static_pre`/`comp_flat`, `frag_tree_bias`, `cand_attn_bias`, and `<= 512 MiB`-capped `TreeCrossAxialLayer` biases across TTA views with `(dtype, B_q, C, P, A)` + object-identity `peak_valid` validation (`0.0 ULP` exact even on active non-zero weights!).
4. **E2E-v2 TTA Zero-Recompute & Shape-Bucket Tuning** (`src/casmi/isoformer/tta.py`, `src/casmi/isoformer/serve.py`):
   - Skip `EdgeTable`/bilateral/veto on decoupled LL-only views (`need_table=False`), capture `E2EStockAnchor` + `q_stock` inline during stock pass, reuse `q_stock` on `llonly_sig3_ppmm2` (`0.0 ULP` exact).
   - Eager `bucket_count = 6` for `cands <= 128` (vs `3` previously; cuts padding while keeping cold Triton `tl.constexpr` compile to `~2.8s` vs `26.4s` at `16` buckets).
5. **Forward-v5 & Forward-v4.5 Full `512k` Tile Budget Unlock on T4** (`src/casmi/v8_unify/serve_engines.py`, `src/casmi/v10_native/serve.py`):
   - Unlocks `pair_budget=512_000` on `<= 20.5 GiB` GPUs whenever SM75+ Triton Flash DAG attention (0 MiB mask VRAM) is active, cutting `Forward-v4.5` batches by ~4× while keeping peak VRAM at `1.69 GiB` alloc / `1.97 GiB` res. (Reverted an attempted fused Triton energy detour in `_V5PackedModule` after 2×2 ablation `mlq 32311` proved `_V5PackedModule`'s existing `@compiled` energy step was `3.7×` faster on static 512k batches: `7.86s` vs `29.51s`.)

### Evaluation — Interleaved Single-Process `A B A B` (Unsealed H1 `32q`, `3,072` rows, `force_fp16=True`)
Receipts: `data/tmp/makefast_v3_20261204/bench_stageb_abab_32q.json` (`mlq 32313`, peak host RSS `4.80 GB`) and `data/tmp/makefast_v3_20261204/confirm_e2e_b6_32q.json` (`mlq 32322`, post-red-team `bucket_count=6` confirmation).

| Engine (`32q`, `3,072` rows, `force_fp16=True`) | Baseline A (mean) | Make-Fast v3 B (mean / warm) | Speedup (mean / warm) | Peak VRAM B (alloc / res) | Score Parity (mean / p99 / max) | Top-1 / Top-25 Flips |
|---|---:|---:|---:|---:|---:|---:|
| **`SpecUni 6m`** (TTA=True, `bq=2`, `ck=32`) | `288.51s` | `78.98s` (`72.9s`/`85.0s`) | **`3.65×`** | `2.566 / 2.896 GiB` | `5.3e-4` / `7.2e-3` / `6.7e-2` (`p_absent`: `1.5e-4`) | `0/32` / `1/32` (`fwd`: `0/32`) |
| **`E2E-v2`** (`fast_v1`, `max_units=1`, `b=6`) | `63.91s` | `10.65s` / `9.24s` | **`6.00×` / `6.77×`** | `5.208 GiB` alloc (`5.73 GiB` res at `b=16`, `7.33 GiB` cached pool on 32G 5090 at `b=6`) | `1.3e-3` / `7.1e-3` / `1.5e-2` (`p_absent`: `9.5e-5`) | **`0/32` / `0/32`** |
| **`Forward-v5`** (`latent_ce=True`, `512k`) | `94.30s` | `37.53s` | **`2.51×`** | `3.277 / 3.955 GiB` | `7.1e-4` / `4.8e-3` / `1.2e-2` (`lce`: `1.4e-5`) | **`0/32` / `0/32`** |
| **`Forward-v4.5`** (`A=128k` vs `B=512k`) | `76.05s` | `28.50s` | **`2.67×`** | `1.687 / 1.973 GiB` | `2.0e-3` / `1.2e-2` / `3.0e-2` | `0/32` / `1/32` (`ex`: `0/32`) |
| **Combined Stage-B Total (`32q`)** | **`522.77s`** | **`155.66s` / `154.25s`** | **`3.36×` / `3.39×`** | **All `<= 5.21 GiB` alloc** | **All `< 2e-3` mean diff** | **`0/32` Top-1 across all 4** |

### Projected Savings (`406q` Live 5090 & `2,000q` Kaggle `2×T4`)
- **406q RTX 5090 (`force_fp16=True`)**: `3,976s (66.3 min)` -> **`~1,027s (~17.1 min)`** (**~3.87× faster, saving ~49.2 min per 406q run**; `SpecUni 6m` `37.6 -> 10.3 min`, `E2E-v2` `17.8 -> 2.6 min`, `Forward-v5` `6.5 -> 2.6 min`, `Forward-v4.5` `4.2 -> 1.6 min`).
- **2,000q Kaggle `2×T4`** (scaling 5090 wall by `1.5–2.0×` for 2 parallel T4 shards): `~8.2–10.8 h` (would exceed 9h Kaggle cap) -> **`~2.1–2.8 h`** (**saves ~6–8 hours**; even `4,000q` fits in `~4.2–5.7 h`).

### Tests & Red-Team Verification
- Independent read-only red-team review caught and fixed 8 edge cases before final commit: `bucket_count=6` T4 cold-compile bound (verified `26.4s -> 2.8s`), `tta_h2_cache` non-zero `PeakCompHead` associativity (`0.0 ULP` verified on active perturbed weights), zero-sync `peak_valid is ref` + `(dtype, B_q, C, P, A)` invalidation, `<= 512 MiB` `layer_caches` T4 cap + `try/finally` cleanup, SM75 BF16 & `HD=128` `num_stages=1` smem guard, `RunTilePlan.query_tile <= BLOCK_M` check, `use_disj` genuine disjoint-pair GPU test coverage, and CPU `Forward-v5` `128k` clamp.
- GPU tests (`mlq 32317`, `tests/test_dag_run_attention.py`): **15/15 passed** (`HD in {16,32,64,128} × exact_dag in {False,True,"hybrid"}`, bit-63 negative masks, genuine disjoint pairs, zero-copy views, `scatter_unique_into` deterministic parity).
- CPU tests (`tests/test_makefast_v3.py`, `test_makefast_serve.py`, `test_e2e_tta.py`, `test_e2e_stepped_ce_readout.py`, `test_forward_v5_latent_ce.py`, `test_forward_cascade.py`, `test_isoformer_serve.py`): **73/73 passed** (`ruff check` clean).

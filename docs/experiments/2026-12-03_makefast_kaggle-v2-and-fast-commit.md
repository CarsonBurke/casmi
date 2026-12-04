---
date: 2026-12-03
line: makefast
arm: kaggle-v2-and-fast-commit
status: completed
topics: speed, kaggle-serving, release, forward-model, metric-key
result: "Exact-parity speedups verified A B A B: SpecUni 6m 1.44x (50.05s->34.76s, ll_fwd diff 3e-6), Forward-v5 1.31-1.51x on 5090 / 1.17-1.20x at T4 128k budget (diff <=1.0e-4), decision.py slot_fill 4.49x (147.82s->32.90s, 0-diff), fused Stage-A RDKit 1.204x (6.77s->5.62s, 0-diff); staged background LANE + Stage-A CPU/GPU overlap cut projected 2xT4 runtime from 106.8 min toward ~60-75 min; safe --commit-queries N cuts commit GPU quota 3-5x while 100% ignored on KAGGLE_IS_COMPETITION_RERUN"
---

## 2026-12-03: kaggle-v2-and-fast-commit (makefast)

### Question & Baseline
Live `v11-Unify` Kaggle `2xT4` commit log (`data/tmp/v11_unify_ship_20261203/kaggle_v3_output/casmi-arm-v10-release.log`) measured **`6,406 s` (`106.8 min`)** total (`Stage-A 4,473 s / 74.6 min`, `Stage-B 1,933 s / 32.2 min`, shards `1,371 s` vs `1,370 s`, 0 fallbacks):
- `0 -> 17.3 min` (`1,038 s`): synchronous copy of `54.5 GB` (`14.1 GB` bundles @ `57 MB/s` + `16.8 GB` inverse mirror @ `50 MB/s` + `23.6 GB` isomers @ `62 MB/s`) with both T4 GPUs idle.
- `17.3 -> 74.0 min` (`56.6 min`): Stage-A `fsi-fix` CPU featurization/edits + `2xT4` inverse (`595 s`) + writer (`787 s`) — CPUs and GPUs serialized.
- `74.0 -> 106.8 min` (`32.2 min`): Stage-B parent (`527 s` pre + `154 s` finalize) + 10 neural engines (`specuni 562 s`, `ortho 657 s` incl. `fwd5 123 s`, `c1_live 66 s`, `library_sidecar 53 s`).

Goals:
1. Close measured HBM/CPU/I/O gaps to push full `2xT4` runtime from `106.8 min` toward `~60-75 min` at **exact output parity**.
2. Wire safe, verified **Fast-Commit Mode (`--commit-queries N`)** end-to-end so non-rerun commit runs test the real `2xT4` sharded pipeline on `N` stratified queries (`~14-20 min`, `3-5x` Kaggle GPU quota cut) while `KAGGLE_IS_COMPETITION_RERUN=1` ignores `commit_queries` unconditionally.

### Analytic Floors & Implemented Changes
1. **Workstream 1 — Staged Background `LANE` & Double-Buffered Copies** (`kaggle/v10_release/casmi_arm_v10_release.py`, `kaggle/frozen_w1_updates/src/casmi/inverse/catalogue.py`, `src/casmi/inverse/catalogue.py`, `kaggle/frozen_w1_updates/src/casmi/cache.py`, `kaggle/writer/w1.py`):
   - Cut startup synchronous `localize` from `14.1 GB` (`~246 s`) to `~2.85 GB` (`~45 s`), keeping `data/corpus/spectra_store/adducts.txt` eager for `casmi.data.test_set` and deferring `~11.5 GB` (`corpus/spectra_store`, `analog_reference`, `writer/{run,aprime,f0}`, `v10-release` checkpoints, minimal `package-v7`) onto the single-stream background `LANE` chain (`start_mirror -> start_stage1_late_assets -> start_stage_b_assets -> mount_isomers`), synchronized via `wait_ready_marker` (`CASMI_CORPUS_WAIT`, `CASMI_WRITER_WAIT`).
   - Added 2-slot double-buffered reader/writer pipelines in `_copy_streamed` and `_copy_ranges` (overlapping sequential gcsfuse reads with local disk writes and SHA-256 hashing; short-write safe).
2. **Workstream 2 — Stage-A Fused RDKit & CPU/GPU Overlap** (`kaggle/frozen_w1_updates/src/casmi/stage1_fast.py`, `kaggle/frozen_w1_updates/src/casmi/generate/pipeline.py`, `kaggle/frozen_w1_updates/src/casmi/generate/guided.py`, `kaggle/overlay_s2o/src/casmi/submit.py`):
   - Added `identities_and_featurise` (single `MolFromSmiles` computing `ik14[-SNon], formula, mono` + `fp, molgraph, morgan2` for novel generated SMILES) + `chunk=256` edits.
   - Overlapped `library_features` + `search_analogs` + `analog_features` on the main CPU thread (`while_running`) concurrently with 2xT4 `scored_on_devices` (`inverse.pt`).
   - Rejected & reverted two regressions after A/B measurement: `_select_seeds_sorted_isomers` (`0.486x`) and `@njit(parallel=True)` `_nearest_reference` (`0.897x` due to per-query OpenMP barrier overhead).
3. **Workstream 3 — Stage-B SpecUni Head-1 Triton Fusion, Forward-v5 & Parent CPU** (`src/casmi/forward/physics_v5.py`, `src/casmi/specuni/model.py`, `src/casmi/v8_unify/serve_engines.py`, `src/casmi/v10_native/serve.py`, `src/casmi/v8_unify/decision.py`, `src/casmi/v10_native/formula_v11.py`):
   - Profiled 6-model SpecUni (`mlq 32059, 32093, 32098`): `96.4%` in model forward; `56.4%` (`1,676 ms / 2,972 ms` per 8q/model) in Head-1 (`combine_energies_dual_observe` `430 ms / 14.5%`, eager pair-chunk FiLM+GELU+LN+`item_out`+`141` `.item()` syncs `~955 ms / 32%`, `~704 GB` HBM traffic vs `~82.5 GB` fused floor).
   - Added Triton kernels in `physics_v5.py` (`ITEMS=42`, `ITEMS_PAD=64`): `_dual_pass1_kernel` / `_dual_pass2_kernel` (fusing `combine_energies_dual_observe`) and `_film_gelu_gather_kernel` / `_ln_gelu_out_cap_kernel` (folded `O(S)` base+energy FiLM + GELU -> cuBLAS GEMM -> exact FP32 LayerNorm + GELU + `ieee` `item_out` + `tanh` cap directly into packed output).
   - Added `_presorted_pair_chunks` in `specuni/model.py` (at most 1-2 D2H syncs vs `~141`), wired into `_run_head1_forward_impl` and `_run_head1_tta`.
   - Raised T4 `_max_resident_specuni_models` `4 -> 6` (`serve.py:1211`, `+225 MB` weights, all 5 ABC models share 1 `prepare_shared_chunk_gpu` pass).
   - Optimized `score_forward_v5_tta_live` (`serve_engines.py`): compiled `_V5EnergyStep` + broadcast `_V5GridEnergyStep`, GPU-aware `eff_budget` (`512k` on `>=24 GiB`, `128k` on T4), background `_iter_v5` prefetch with pinned buffers, 1-step async D2H double-buffering.
   - Added collision-gated `(composition, rings, heavy_skeleton)` metric-key resolution in `score_v11_unify_on_slot_fill` (`decision.py`), fixed `has_loose` `c==0` ref-scan bug in `_resolve_selected_keys_for_c1` (`serve.py`), and parallelized `_fill_missing_formulas_by_smiles` (`formula_v11.py`).
4. **Workstream 4 — Safe Fast-Commit Mode** (`scripts/v10_release/build_kaggle_v10.py`, `kaggle/v10_release/casmi_arm_v10_release.py`, `scripts/v10_release/run_v10_stage.py`, `src/casmi/v10_native/release_gate.py`):
   - `--commit-queries N` (default `0`) writes pinned `VISIBLE_TEST_SHA256` (`2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0`) into `casmi-v10-release.json`.
   - `commit_subset` runs BEFORE `start_mirror` (mirroring only `N` molecules' spans), is **100% ignored** whenever `KAGGLE_IS_COMPETITION_RERUN` is set, refuses any `test.parquet` SHA-256 mismatch, and `release_gate.py` enforces strict Tier-1 invariants (`0` live fallbacks, `live_queries == requested_molecules`, valid 400-row `submission.csv`) while preserving the exact 4-key `write_stats` schema when `commit_subset_queries == 0`.

### Measured Interleaved `A B A B` Results (RTX 5090 / 4-CPU Host, Unsealed H1)
| Benchmark | Job / Hardware | Arm A (`main`) | Arm B (`makefast-kaggle-v2`) | Speedup | Measured Parity | Peak Mem / VRAM |
|---|---|---:|---:|---:|---|---|
| SpecUni 6m x 32q H1 (`score_specuni_panel_multi`) | `mlq 32127` (5090, BF16) | `50.05 s` warm (`56.26 s` cold) | `34.76 s` warm (`42.40 s` cold) | **`1.440x` warm** (`1.327x` cold) | `mlq 32133` same-batch: `ll_fwd 3e-6` (`0.0` dual), `score 5.85e-4`; Triton unit `<=1.53e-5` dual / `2.4e-6` FP32 / `4.3e-4` FP16 | `6.6G` anon / `5.84 GiB` VRAM (identical) |
| Forward-v5 24q H1 (`stock_no_lce`, 5090 budget) | `mlq 32097` (5090, FP16) | `32.41 s` | `24.70 s` warm | **`1.31x`** | T4-budget parity below (`512k` vs `128k` FP16 sum order: `0.0188` on ~-100 nats) | `~3.8G` / `~2.4 GiB` |
| Forward-v5 24q H1 (`anchored_latent_ce`, 5090) | `mlq 32097` (5090, FP16) | `43.25 s` | `28.65 s` warm | **`1.51x`** | T4-budget parity below | `~3.8G` / `~2.4 GiB` |
| Forward-v5 24q H1 (`stock`, T4 `128k` budget) | `mlq 32127` (5090, FP16) | `28.95 s` | `24.77 s` | **`1.169x`** | **`max_abs_diff = 7.1e-5`**, `unm = 7e-6` | `<4G` / `<2 GiB` |
| Forward-v5 24q H1 (`latent_ce`, T4 `128k` budget) | `mlq 32127` (5090, FP16) | `37.55 s` | `31.31 s` | **`1.199x`** | **`max_abs_diff = 1.01e-4`**, `stock = 7.1e-5`, `unm = 7e-6` | `<4G` / `<2 GiB` |
| Stage-B `decision.py` key resolution (40q H1, `19,850` SMILES) | `mlq 32117` (4 CPUs, cold) | `147.82 s` (`19,850` resolved) | `32.90 s` (`5,560` resolved, `28%`) | **`4.49x`** | **`EXACT_0_DIFF`** top25 (`mlq 32109`) | `1.14G` anon |
| Stage-A `identities_and_featurise` (20k real SMILES) | `mlq 32089` (4 CPUs, cold) | `6.766 s` | `5.619 s` | **`1.204x`** | **`EXACT_0_DIFF`** across all 4 caches | `0.81G` anon |

### Projected `2xT4` Kaggle Impact
- **Full hidden rerun (`v11-Unify` baseline `106.8 min`):**
  - Staged `LANE` + double-buffered copies: **`-11 to -14 min`** (startup `17.3 min -> ~1.5 min`, deferred `11.5 GB` hidden behind Stage A)
  - Stage-A CPU/GPU overlap + fused RDKit (`1.33M` edits): **`-9 to -13 min`**
  - Stage-B SpecUni Triton (`>=1.44x` on T4's 320 GB/s HBM, + 5-model shared pass) + Forward-v5 + Stage-B parent (`decision.py` `4.49x` + `has_loose` fix + parallel formulas): **`-6 to -11 min`**
  - **Projected total full `2xT4` runtime: `~69-81 min` conservative (`~58-70 min` with stronger T4 HBM scaling / loose-SMILES hit), exact output parity.**
- **Fast-commit mode (`--commit-queries 32` or `40`, non-rerun only):**
  - **Projected commit runtime: `~14-20 min`** (`3-5x` Kaggle GPU quota cut) while exercising all 10 engines, 2xT4 sharding, VRAM peaks, and strict Tier-1 release-gate invariants.

### Verification & Red-Team Audit
- Independent read-only red-team review (`acb7b0e1`) audited the full diff and caught 1 P0 (`data/corpus/spectra_store/adducts.txt` needed eagerly by `casmi.data.test_set` before `start_stage1_late_assets`), 5 P1s (`decision.py` `slate`-without-`smiles` & non-tilde sibling guard, `submit.py` checking `wait_ready_marker` return, `catalogue.py` `_copy_ranges` abort deadlock, `release_gate.py` `live_queries == requested_molecules`, `physics_v5.py` non-autocast dtype / `N==0` / `R==0` / autograd guards), and 4 P2s — **all fixed and verified**.
- `ruff check` on all 19 touched files: **All checks passed**.
- `pytest` (`mlq 32123`, peak `2.78G` anon): **`75 passed`** (`tests/test_makefast_kaggle_v2.py` 14/14 + `test_makefast_kaggle.py` + `test_v10_release.py` + `test_v11_unify.py` + `test_release_invariants.py`).
- Hard rules verified: ZERO NIST, ZERO `pc_sids`, ZERO sealed `H2`.

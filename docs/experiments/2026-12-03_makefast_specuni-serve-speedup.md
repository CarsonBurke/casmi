---
date: 2026-12-03
line: makefast
arm: specuni-serve-speedup
status: running
topics: speed, kaggle-serving, forward-model, library-matching, metric-key
result: "CPU A/B+parity verified (real 2m SpecUni 0.0 ULP exact, 1.90x inc/960x warm cache, 9.5x C1 pair skip, 93x worktree cache fix; cold-slate skeleton 0.71x-0.95x reverted); GPU A/B pending host NVML recovery"
---

## 2026-12-03: specuni-serve-speedup (makefast)

### Question
Why do local 6-model `SpecUni` / `v11` evals crawl at `180–225 W` on our RTX 5090 (575 W) and take `40–85 min` (`su6m_h1` 3,642s, `su6m_w1` 4,808s), while Kaggle `2×T4` `v10.6` takes `117.3 min` (`93.1 min` Stage-A + `23.9 min` Stage-B) for `400q`? What exact-parity (`0.0 ULP` FP32 / `< 1e-4` FP16, `<= 5.5 GiB` T4 VRAM) optimizations close the gap toward the hardware floor?

### Baseline Measurements & Analytic Minimum
- **32q NP500 Detailed Profile (`mlq` 31734, RTX 5090, `bq=2, ck=32`, eager):**
  - Per-chunk (`B=2, C=96`): `v26_physics_sev2_pf3` = `619.2 ms` wall (`514.9 ms` GPU); `data10x_v1_sev2_pf3` = `536.5 ms` wall (`448.0 ms` GPU).
  - Breakdown (`v26`): `08_head1_forward` **256.59 ms (41.4%)**, `12_head2_cross` **96.92 ms (15.7%)**, `06_encode_molecules_once` **64.47 ms (10.4%)**, `02_h2d` **38.86 ms (6.3%)**, `13_head3_duel` **35.00 ms (5.7%)**, `01_pack_cpu` **25.34 ms (4.1%)**, `10_build_head2_frags` **23.62 ms (3.8%)**, `15_unified_glue` **21.38 ms (3.5%)**, `07_compute_wl` **15.50 ms (2.5%)**, `05_mol_graph_aux` **13.48 ms (2.2%)**, `11_encode_spectrum_once` **6.92 ms (1.1%)**, `03_expand` **5.85 ms (0.9%)**, `14_head4_absent` **5.41 ms (0.9%)**, `04_peak_feat` **5.17 ms (0.8%)**, `09_align_indices` **4.67 ms (0.8%)**.
  - Naive `bq=4, ck=64` eager (`27.18s`, `5.02G` VRAM) and `sdpON` eager (`29.00s`) gave **zero speedup** vs baseline (`25.97s`, `2.81G` VRAM). Full `_maybe_compile_model` stalled >270s compiling dynamic ragged shapes.
- **Analytic Minimum:** One `SpecUni` chunk (`B=2, C=96, P=160, A=80, d=256`) requires `~0.60 TFLOP` (`~0.30 TFLOP/q`: Head-2 `~473 GFLOP`, Head-1 `~82 GFLOP`, Head-3 `~33 GFLOP`).
  - RTX 5090 (209.5 TFLOPS FP16 / 1.79 TB/s): pure compute floor `1.43 ms/q`, realistic memory+compute floor (~30%) `~10–15 ms/q` (`30–45s` for `500q × 6m`).
  - T4 (65 TFLOPS FP16 / 320 GB/s): pure compute floor `4.6 ms/q`, realistic floor `~25–50 ms/q` (currently `496 ms/q` on Kaggle T4 `200q × 4m`).
- **Kaggle `2×T4` `v10.6` Breakdown (`data/tmp/v106_clean_fusion_20261203/kaggle_out_v2/casmi-arm-v10-release.log`):**
  - Stage-A (`5583.7s = 93.1 min`): bundle/catalogue copy `1179.7s` (19.7m), Stage-1 `2159s` (36.0m: `inverse 5.6M` 650s, `fp_morgan3` 373s, `morgan2` 333s, `molgraph` 240s, `analogs` 226s, `pool_gen` 219s, `metric_keys` 154s), guided `771s` (12.9m), Stage-2 `583s` (9.7m), writer `846s` (14.1m).
  - Stage-B (`1435.8s = 23.9 min`): parent `select_v10_native_slate` (`metric_keys_s14`, 1,591 batches) **`272s` (4.5m)**; per-shard `200q` (`1114.8s = 18.6m`): `orthogonal_physics` `590.9s` (`fp_sidecar` 48.3s, `e2e_tta` 341.4s, `treecross_tta` 118.9s, `fwd40_tta` 82.1s), `specuni` 4m `396.7s`, `c1_live` **`64.4s`**, `library_sidecar` `42.9s`, `pack` `10.0s`.
- **Worktree Shadow Cache Bug:** Worktrees without a `data` symlink silently created empty `data/cache/` dirs (`src/casmi/cache.py:48`), slowing H1 `select_v10_native_slate` from `1.16s` to `108.02s` (`93×`).

### Treatments (Exact-Parity Speedups)
1. **Head-1 (`src/casmi/specuni/model.py`, `src/casmi/forward/physics_v5.py`, `src/casmi/kernels/match_lik.py`):**
   - Align `pair_chunk` to `pair_row` boundaries, pass `presorted=True, all_finite=True`, slice `segment_lse_2d` to `[r_lo:r_hi+1]` across batched `K_E` (eliminates `K_E * n_chunks` `torch.sort(400k)` + full-`R` `searchsorted` + full-`R` `logaddexp`, and matches unchunked `segment_lse_2d` bit-for-bit!).
   - Precompute `1 + tanh(gamma_base)` and `1 + tanh(gamma_e)` on `(S, d)` instead of `(n_pairs, d)`.
   - Split `_compact_op` (`compact_match`) so `(iv, ep, ei, dm, mz, info)` runs ONCE per chunk across all `M` models (and across TTA `delta_ppm` views!), and fuse `combine_energies_and_observe` for `(all_bits, iv)` sharing `trans`, `live`, `log_pi`, and skipping dead `k` / trailing padding rows.
2. **Cross-Model Shared-Chunk Execution (`src/casmi/v10_native/serve.py`, `src/casmi/specuni/eval.py`, `src/casmi/specuni/data.py`):**
   - Invert multi-model `pack_sig` groups to **chunk-outer, models-inner**: load models in the group (`~0.67 GiB` weights for 6 models, guarded by `max_resident_models`), pack each chunk ONCE on a background thread with `pin=True`, async CUDA stream H2D prefetch, run `expand` + `peak_feat` + `mol_graph_aux` + `WL` + `compact_match` + `align_indices` + `form_atoms` + `MolGraphormer SPD/arom` **ONCE** per chunk, score all `M` models sequentially on that chunk, and drop the 900 MB CPU `prepacked_cache`!
3. **Head-2 & Head-3 Inference Fast-Paths (`src/casmi/treecross/model.py`, `src/casmi/specuni/model.py`):**
   - Replace one-hot + `bmm` embedding lookups in `BondNeighborAttn` and `_head2_pre` (`frag_code_emb`) with direct `nn.Embedding` / `F.embedding` in inference (`not torch.is_grad_enabled()`), pre-transpose `frag_mask_t` once across layers, and fuse `p2a/a2p` bias masking.
4. **`C1PeakFormer` Pre-Filter (`src/casmi/isoformer/c1_peakformer.py`):**
   - Move `grouped` (`_pre` top-`m_max` selection) BEFORE `encode_scans`/`encode_scan_pairs`, and skip `c1_max_n_matched == 0` bags (`0.0 ULP` exact).
5. **`casmi.cache` Worktree Resolution & `select_v10_native_slate` (`src/casmi/cache.py`, `src/casmi/v10_native/serve.py`):**
   - Resolve default cache in git worktrees to main repo `data/cache` when `CASMI_CACHE_ROOT` is unset.
   - Use `casmi.chem.key_duplicates` (skeleton-filtered) during `select_v10_native_slate` dedup/backfill, resolving `metric_keys` only on final selected rows + intra-qid skeleton collisions.
6. **Smart Per-Model Score Cache (`scripts/v10_native/eval_h1_np500_w1.py`):**
   - Content-addressed per-model cache keyed by `(ckpt_sha256, slate_digest, sidecar_digest, c1_digest, eval_cfg_sig)` so evaluating 1 new model alongside 5 existing trunks scores only 1 model (`6×` iteration speedup).

### Predictions (Pre-Run)
- **Single-process `A B A B` 6-model `SpecUni` scoring (NP500 & H1):** `2.5×–4.5×` wall speedup on 6-model full-panel scoring (plus `6×` on 1-new-model incremental eval via smart cache -> `15×–25×` effective iteration speedup), peak VRAM `<= 4.0 GiB` (T4-safe `<= 5.5 GiB`), peak RSS `-800 MB` lower (no 900 MB prepacked cache), FP32 parity `max_abs_diff <= 1e-5` (0.0 ULP where exact), FP16 parity `max_abs_diff <= 1e-4` with **0** Top-1 / MRR@25 flips.
- **`C1PeakFormer` (`score_candidate_pairs_peakformer`):** `3×–20×` speedup with `0.0` `max_abs_diff` (`0.0 ULP`).
- **Cold-cache `select_v10_native_slate`:** `3×–4×` speedup (`272s -> ~70s` on Kaggle 400q) with exact row & `metric_key` parity.
- **Benchmark compute budget:** Single-process `A B A B` GPU benchmark on 64q NP500 + 64q H1 (6 models): predicted wall `< 3.5 min`, `< 4.5 GiB` VRAM, `< 6.5 GiB` RSS (analytic floor `~20s`).

### 2026-12-03 Update: CPU A/B Receipts, Red-Team Audit & Host NVML Blocker
- **Host GPU Blocker:** Host currently has an NVIDIA driver/library mismatch (`NVRM kernel 620.70.06` vs `NVML userspace 620.85`), causing `nvidia-smi` to fail (exit 18) and `mlqd` to hold GPU admission (`mlq 31736` held). Ready-to-run single-process GPU interleaved `A B A B` benchmark script is prepared at `data/tmp/makefast_serve_20261203/bench_gpu_abab.py` (64q NP500 + 64q H1 × 6 `sev2_pf3` models + 4-model Kaggle `DEFAULT_SPECUNI_CKPTS` T4 VRAM check `<= 5.5 GiB`).
- **Measured CPU A/B & Real-Checkpoint Parity (`mlq 31752`, `data/tmp/makefast_serve_20261203/bench_cpu_abab_receipt.json`, peak anon `3.66 GiB`):**
  - **Real 2-Model `SpecUni` (`v26_physics_sev2_pf3` + `data10x_v1_sev2_pf3`, unsealed NP500 4q = 384 rows, CPU FP32):**
    - `shared_chunk_multi_model=False`: `47.30s`; `shared_chunk_multi_model=True`: `44.91s` (`1.05×` on CPU where dense matmuls are 95% of wall time; GPU speedup driven by eliminating `6×` H2D/prep/compact_match/form_atoms/SPD + Head-1 aligned chunking + fused dual observe).
    - **Exact numerical parity:** `max_abs_diff = 0.0` (`0.0 ULP`) across ALL 4 outputs (`rag`, `norag`, `fwd`, `p_absent`).
    - **Per-model score cache (`data/cache/specuni_eval_scores/`):** incremental `1 cached + 1 new` = `23.70s` (`1.90×` on 2m; projects to `~5.5×–6×` on 6m incremental `5 cached + 1 new`); full warm hit = `0.049s` (**`960×`**); `cache_bit_exact = True`.
  - **`C1PeakFormer` pre-filter (`score_candidate_pairs_peakformer`, `m_max=8`, multi-scan H1-like distribution):** `9,120 -> 960` encoded pairs (**`9.50×` fewer scan pairs**, `0.0 ULP` exact parity).
  - **Honest A/B Revert — Cold-Cache `select_v10_native_slate` Skeleton Detour:**
    - True isolated cold-cache `A B A B` against exact `main` baseline (`select_v10_native_slate`, Pass-1 `k + buf = 104` rows/query):
      - Unsealed H1 16q (`8,209 -> 1,536` rows): `A = 32.53s` vs `B = 34.38s` (`0.95×`, slower).
      - Unsealed NP500 32q (`17,204 -> 3,072` rows): `A = 8.62s` vs `B = 12.20s` (`0.71×`, 41% slower).
    - **Cause:** Because `96/104` (`92%`) of Pass-1 candidates survive into the final slate and STILL require exact `metric_key` (`InChIKey-14`) for slot allocation, running `skeletons` + `key_duplicates` first paid extra RDKit parses + forkserver overhead while skipping only ~8% of `resolve_metric_keys` calls. **Reverted cleanly** back to `main`'s simpler, faster `select_v10_native_slate`.
- **Adversarial Red-Team Review & Hardening (all 7 confirmed findings + 6 risks resolved before commit):**
  1. Hardened `model_cache_dir` digest (`su_v2`): hashes ALL files in `packed_dir` (including `packed.json`, `.npy` payloads, compact `fragpart/*`) and `spectra_dir` (`domain_id.npy`, `carrier_mass.npy`, `carrier_h.npy`, `lib_id.npy`, `feat.npy`, `adducts.txt`), all `LibrarySidecar` arrays (`scan_sizes`, `peak_valid`, `direct`, `donor_present`, `topology`), `batch_queries`, per-process `_inference_code_digest()` across 11 inference modules, honors `CASMI_CACHE_ROOT`, registered in `docs/data.md`, and uses UUID temp files for concurrent atomic writes.
  2. Wrapped `score_specuni_panel_multi` chunk loop in `try/finally: h2d_stream.synchronize()` to prevent pinned-buffer use-after-free on exception unwind, added `len(c1_stores) == len(models)` validation, synced `cur_stream` before FP32 fallback retry, and capped `_max_resident_specuni_models` to `4` on `12–20 GiB` GPUs (T4 = `15 GiB`) to guarantee `<= 5.5 GiB` VRAM headroom.
  3. Added `& torch.isfinite(term_k[0])` guard to `K == 1` shortcuts in `physics_v5.py` (exact parity with `safe_dim_lse`).
  4. Added geometry & `precomputed_match` shape/device/`edges`/contiguity validation in `match_lik.py`.
  5. Added `.contiguous()` to `BondNeighborAttn` inference bias, autocast-aware `act_dt` in `TreeCrossAxialLayer`, `p_end <= p` guard on `presorted=True` chunk loops in `specuni/model.py`, `pair_spec` check in `can_compress_pad`, and `not (data_dir / "cache").exists()` in `_default_cache_root`.
- **Verification:** Rebased cleanly onto `main` (`ae1b0e524`, incorporating `redteam-gates` + `specgen-v4-live`); `ruff check` 0 errors; `pytest tests/test_makefast_serve.py tests/test_v10_native.py tests/test_c1_peakformer.py tests/test_cache.py tests/test_release_invariants.py -q` **77/77 passed** in `15.43s` (`0` unmarked tests over 2 CPU-s budget).
- **Next Command Once NVML Is Restored:**
  ```bash
  mlq submit --priority 2 --name makefast-gpu-abab --memory 10G --vram 5.5G --cpus 4 --time-limit 15m -- \
    scripts/host/gpuscope --mem 9.5G --vram 5.5 -- \
    /home/marvin/Documents/repositories/casmi/.venv/bin/python \
    /home/marvin/Documents/repositories/casmi/data/tmp/makefast_serve_20261203/bench_gpu_abab.py
  ```

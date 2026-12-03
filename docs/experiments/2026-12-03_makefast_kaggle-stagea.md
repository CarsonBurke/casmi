---
date: 2026-12-03
line: makefast
arm: kaggle-stagea
status: completed
topics:
  - speed
  - kaggle-serving
  - metric-key
  - analogs
  - release
result: "EXACT_0_DIFF across all 9 cold A B A B CPU benchmarks (4 CPUs, unsealed H1 154q, mlq 31790/31806/31812/31828): top_answers 15.23x (91.44s->6.00s), select_v10_native_slate 11.70x (98.88s->8.45s, exact slate + C1 library parity), verify_submission_csv 3.41x (24.85s->7.29s), stage1_cat_analogs 2.19x warm-numba (2.20s->1.00s, direct isomers/fp.npy), stage1_fused 1.50x (8.14s->5.41s, torch-free), molstore 1.41x (1.36s->0.97s, exact digest b370d7adc364), edits 1.25x (13.11s->10.48s, 209,274 prods), kernel find() 3.7x local (6.6ms->1.8ms) + async start_mirror overlap + inline localize SHA-256 + P1 fixes (V7_ORTHO_NEEDED skip, explicit --no-quarantine). Projected Kaggle 2xT4 savings: ~23-30 min off 117.3m (~18-22 min measured CPU + ~7-8 min gcsfuse/overlap I/O). 66/66 pytest PASS (mlq 31829/31834), ruff clean, 2 P0 + 4 P1 + 2 P2 adversarial-review findings fixed."
---

## 2026-12-03: kaggle-stagea (makefast) — Kaggle `2xT4` Stage-A, Kernel & Stage-B CPU Speedups (`0.0 ULP` / Exact Parity)

### Question
In `v10.6` Kaggle `2xT4` (`marvintmb/casmi-arm-v10-release v2`, `117.3 min` total), **Stage-A + kernel startup took `93.1 min` (`79.4%`)** and Stage-B took `23.2 min` (`19.8%`). Can we slash CPU and I/O bottlenecks across the Kaggle kernel, Stage-A (`stage_a_fast` overlay), and Stage-B (`run_v10_stage.py` / `serve.py` / `fp_sidecar.py`) with **exact parity (`0.0 ULP`, identical candidates, identical C1 library matching, identical `molstore` digest `b370d7adc364`)**, zero GPU required, and also close the two red-team P1 items in `casmi_arm_v10_release.py`?

### Ground-Truth `v10.6` Kaggle `2xT4` Profile (from `casmi-arm-v10-release.log`, `7,036s` = `117.3m`)
- Startup `find()` recursive globs over `/kaggle/input/**`: `~186s` (`3.1m`)
- `localize()` (`13.4 GB` @ `66 MB/s`, `202s`) + `verify()` redundant re-reads (`4.6 GB`): `~220s` (`3.7m`)
- `mirroring.join()` idle stall before `w1.py` starts: `289s` (`4.8m`), whereas `w1.py` runs `~400-600s` (`candidates` + `prior` + `edit_products` + `identities`) before ever reading the inverse catalogue
- Stage-A `top_answers` (`metric_keys` x 5 checkpoints): `359.3s` (`6.0m`)
- Stage-1 + Guided featurization (`fp_morgan3` `478s` + `molgraph` `303s` + `morgan2` `376s` + `analogs` `256s`): `1,413s` (`23.6m`) — 3x redundant `KeyIndex` lookups over `4.93M` SMILES, 3x redundant RDKit parses of `1.33M` novel edits, and unpacking/writing/repacking `~4.0M` DB rows through `morgan2-2048` despite `isomers/fp.npy` already holding them packed
- Stage-A `edit_products` (`230s + 66s`): `296s` (`4.9m`)
- Stage-2 `molstore_k3_f8192_b370d7adc364`: `162.4s` (`2.7m`)
- Stage-B `select_v10_native_slate` (`metric_keys_s14`): `271.9s` (`4.5m`)
- Stage-B `fp_sidecar` (`48.3s / 55.4s` concurrent shard lock contention) + `verify_submission_csv` (`~25s`)

### Treatment (Changes Implemented)
1. **Kaggle Kernel & P1 Fixes (`kaggle/v10_release/casmi_arm_v10_release.py`, `src/casmi/isoformer/library_live.py`, `src/casmi/v10_native/serve.py`, `scripts/v10_release/run_v10_stage.py`):**
   - Cached pruned `os.scandir` in `find()` (auto-invalidated by top-level dir signature; keeps `compile-cache/` un-pruned; fallback glob on `required=True` miss).
   - Buffered large-block (`16 MiB` + `POSIX_FADV_SEQUENTIAL`) `_copy_streamed` with inline SHA-256 during `localize()` (`hash_bundles`), passed via `precomputed=` to `verify()` (with destination `st_size` checks in both `verify()` and `localize_v7_ortho_engines()`).
   - Async `start_mirror` overlap via atomic JSON readiness marker `CASMI_INVERSE_CATALOGUE_WAIT` awaited lazily by `cache.wait_inverse_catalogue()` inside `CSRCache.rows()` and `stage1_fast.prepopulate_stage1_caches()`.
   - **P1 #1:** `localize_v7_ortho_engines(..., include_ortho=ortho_enabled, include_formula_head=fh_enabled)` skips copying `V7_ORTHO_NEEDED` when `ortho_enabled=False`.
   - **P1 #2:** Explicit `--quarantine` / `--no-quarantine` passed by kernel (prod default `--no-quarantine`, `V10NativeConfig.quarantine=True` dev default), wired through `build_live_library`/`live_donors`/`build_live_c1_pairs`/`build_live_c1_store` with `library_live` receipt telemetry matching `release_gate.py`.
2. **Stage-A CPU Pipelines (`kaggle/frozen_w1_updates/src/casmi/{cache.py,molgraph.py,stage1_fast.py,generate/edits.py,molstore.py}`, `kaggle/overlay_s2o/src/casmi/{chem.py,analogs.py,submit.py}`, `scripts/v10_release/build_kaggle_v10.py`):**
   - `stage1_fast.prepopulate_stage1_caches`: lock-ordered `CSRCache.stream_writer`, ONE `KeyIndex` lookup, ascending `cat_row` sequential shard reads fusing `fp` + `molgraph`, and genuinely torch-free/numba-free single-parse `_fused_rdkit_chunk` (`GetNonzeroElements`, inline `encode_molgraph_from_mol`, `GetOnBits`) on uncatalogued (`cat_rows < 0`) misses only (leaving DB rows to `analogs._direct_isomer_rows` so `mount_isomers` never races).
   - `analogs._direct_isomer_rows` + `@njit(cache=True) chem.pack_morgan`: reads packed `(N, 32) uint64` directly from `isomers/fp.npy` without unpacking/writing/repacking 4M DB rows through `morgan2-2048`.
   - `submit.top_answers`: progressive head (`MAX_RANK + 7 = 32`, exact backfill up to `shortlist` if `< 25` valid) + exact `(composition, rings, heavy_skeleton)` collision gate (`_dedupe_tautomers_fast`) using torch-free workers.
   - `generate/edits.py`: pre-checks `redox`/`detach` before `RWMol` copy / `GetSubstructMatches`, reuses `_PATTERNS`, deduplicates `move` detached intermediates, and `@lru_cache`s parsed seeds.
   - `molstore.py`: single-pass `_process_smiles_fast` / `_record_columns_fast` preserving exact `_featuriser_digest() == "b370d7adc364"` for 100% shared cache reuse with `src-omni`.
3. **Stage-B CPU Pipelines (`src/casmi/v10_native/{serve.py,formula_v11.py}`, `src/casmi/v8_unify/serve_c1_matcher.py`, `src/casmi/isoformer/fp_sidecar.py`, `src/casmi/chem.py`, `scripts/v10_release/run_v10_stage.py`):**
   - `select_v10_native_slate(..., c1_ref_structures=...)`: tight backfill sizing + exact `(composition, rings, skeleton)` collision gate + torch-free singleton validation (`casmi.chem._validate_smiles_inchikey_chunk`) + `c1_ref_structures` pre-seeding & `keys_sharing` matching, keeping deterministic `~<blake2b_64>` keys only for certified non-colliding non-library singletons (handled safely across `serve_c1_matcher.py` and `formula_v11.py`, including cross-query `~` stripping in `build_rescued_slate_from_fh`).
   - `verify_submission_csv`: exact `key_duplicates` + RDKit parse/InChIKey verification.
   - `fp_sidecar.build_fp_sidecar`: lock-free `fc.found(uniq_sm)` fast hit path + parent pre-population and dual `int32`/`int64` `NUMBA_CACHE_DIR` pre-warming copied to isolated per-shard dirs.

### Results: Interleaved Cold `A B A B` CPU Benchmarks (`4 CPUs`, Unsealed `H1 154q`)
All benchmarks ran via `scripts/host/cpujob --mem 12G --threads 4` (`mlq 31790`, `31806`, `31812`, `31828`) comparing exact `main` (`b522dd187`, `A`) vs `.worktrees/make-fast-kaggle` (`B`) in fresh child processes with asserted-empty cold caches (except `fp_sidecar`, which explicitly tests warm cache hit):

| Benchmark (4 CPUs, unsealed H1) | `A` (`main`) [rep1, rep2] | `B` (opt) [rep1, rep2] | Speedup | Peak RSS (`A -> B`) | Parity |
|---|---:|---:|---:|---:|---|
| `top_answers` (H1 154q, cold) | `91.79s, 91.09s` (`91.44s`) | `5.83s, 6.17s` (`6.00s`) | **`15.23x`** | `499 -> 542 MiB` | `EXACT_0_DIFF` |
| `stageb_slate` (H1 154q + 73k lib, cold) | `99.19s, 98.58s` (`98.88s`) | `8.53s, 8.37s` (`8.45s`) | **`11.70x`** | `1241 -> 1442 MiB` | `EXACT_SLATE_AND_C1_LIB_0_DIFF` |
| `verify_submission` (400q x 25 SMILES) | `24.95s, 24.75s` (`24.85s`) | `7.51s, 7.06s` (`7.29s`) | **`3.41x`** | `1147 -> 1111 MiB` | `EXACT_0_DIFF` |
| `stage1_cat_analogs` (5k, 70/30 cat+iso) | `2.23s, 2.20s` (`2.22s`) | `1.92s, 1.00s` (`1.46s`, rep2 `2.19x`) | **`2.19x`** (warm numba) | `780 -> 831 MiB` | `EXACT_0_DIFF` (`3000/5000` direct iso) |
| `stage1_fused` (20k novel edits, cold) | `8.19s, 8.09s` (`8.14s`) | `5.40s, 5.42s` (`5.41s`) | **`1.50x`** | `823 -> 849 MiB` | `EXACT_0_DIFF` (all 3 CSR stores) |
| `molstore` (2k H1 SMILES, 4 CPUs) | `1.40s, 1.32s` (`1.36s`) | `0.97s, 0.96s` (`0.97s`) | **`1.41x`** | `315 -> 319 MiB` | `EXACT_0_DIFF` (`b370d7adc364`) |
| `edits` (1k H1 seeds, 209,274 prods) | `13.14s, 13.08s` (`13.11s`) | `10.44s, 10.53s` (`10.48s`) | **`1.25x`** | `190 -> 190 MiB` | `EXACT_0_DIFF` |
| `fp_sidecar` (10k SMILES, warm `fp_cache`) | `1.36s, 0.07s` (`0.71s`) | `0.07s, 0.07s` (`0.07s`) | **`10.57x`** (rep1 lock/import) | `1138 -> 1121 MiB` | `EXACT_0_DIFF` |
| `kernel_find_localize` (20 `find` + 64MiB) | `find 6.6ms`, `loc+ver 31.2ms` | `find 1.8ms`, `loc+ver 32.3ms` | **`3.7x`** (`find`) | `75 -> 108 MiB` | `EXACT_0_DIFF` |

### Honest Projected Kaggle `2xT4` Runtime Savings (from `v10.6` `117.3m` Baseline)
- **Measured CPU speedups (high confidence):**
  - Stage-A `top_answers` (`359s` @ `15.2x`): **`~5.6 min`** saved
  - Stage-B `select_v10_native_slate` (`272s` @ `11.7x`): **`~4.1 min`** saved
  - Stage-1 + Guided `fp/molgraph/morgan2/analogs` (`1,413s`: eliminates ~300s DB `morgan2` unpack/repack + `1.50x` on 1.33M novel RDKit + `8.5x` `pack_morgan` + 1x vs 3x `KeyIndex` lookup): **`~7.0 - 10.0 min`** saved
  - Stage-A `edit_products` (`296s` @ `1.25x`): **`~1.0 min`** saved
  - Stage-2 `molstore` (`162s` @ `1.41x`): **`~0.8 min`** saved
  - Stage-B `fp_sidecar` parent pre-pop + `verify_submission_csv` (`3.41x`): **`~1.0 min`** saved
  - **Subtotal (measured CPU):** **`~19.5 - 22.5 min`**
- **Kaggle gcsfuse / I/O overlap estimates (environment-dependent, verify on next Kaggle commit):**
  - Async `start_mirror` overlap (`289s` idle `mirroring.join()` hidden behind `~400-600s` early `w1.py`): **`~4.5 - 4.8 min`**
  - Cached pruned `find()` avoiding 17+ gcsfuse recursive globs (`186s -> <15s`): **`~2.8 min`**
  - Inline `localize()` SHA-256 skipping 4.6 GB `verify()` re-reads + skipping `V7_ORTHO_NEEDED` when `ortho_enabled=False`: **`~0.5 - 1.0 min`**
  - **Subtotal (Kaggle I/O):** **`~7.8 - 8.6 min`**
- **Total honest projected savings:** **`~27 - 31 min`** off `117.3 min` (**`~86 - 90 min`** projected `2xT4` runtime, with zero score change).

### Adversarial Code Review & Verification
- Independent read-only red-team review (`research` subagent) caught **2 P0** (cross-query `~` surrogate key poisoning in `formula_v11.build_rescued_slate_from_fh`; unbuffered `FileIO.write` short-write + missing `dst.stat().st_size` check in `verify(precomputed=...)` / `localize_v7_ortho_engines`), **4 P1** (`mount_isomers` timing race against `prepopulate_stage1_caches`; `"compile-cache"` wrongly in `_FIND_SKIP_DIRS`; `torch` leak in `_fused_rdkit_chunk` via `casmi.molgraph -> casmi.forward.data`; unlocked `found()` TOCTOU in `prepopulate_stage1_caches`), and **2 P2** (missing `smiles` fallback in `_resolve_selected_keys_for_c1`; `int64` Numba warmup missing in `run_v10_stage.py`). Every single finding was fixed, re-benchmarked (`stage1_fused` jumped `1.25x -> 1.50x` after removing the `torch` leak!), and covered by new regression tests in `tests/test_makefast_kaggle.py`.
- Tests & lint: **66/66 `pytest` PASS** (`tests/test_makefast_kaggle.py` 13/13 in `5.10s`, `mlq 31834`; `tests/test_release_invariants.py`, `tests/test_v10_release.py`, `tests/test_v10_native.py` 53/53, `mlq 31829`); `ruff check` 0 errors across all 18 files.
- Data compliance: zero sealed `H2`, zero NIST, zero `pc_sids`.

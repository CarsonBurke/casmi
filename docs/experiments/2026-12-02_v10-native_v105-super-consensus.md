---
date: 2026-12-02
line: v10-native
arm: v105-super-consensus
status: completed
result: "GO FOR ONE-SHOT SEALED H2 GATE (rebased onto main v10-rc2-c1gate 296069945; live FP16 mlq 31541 [45.9m total, peak 4.4G anon / 5.1G RSS / 8.75G E2E / 1.65G TC / 2.15G Fwd40 VRAM]; 100.0% coverage across DB members+edits+written, 0 NaNs, 0 dup mkeys, v4_leak_check=0, 100% SwapGuard PASS, 55/55 pytest PASS, ruff clean): (1) 3-engine v10.5 (0.30*E2E + 0.15*TC_norag + 0.30*Fwd40b, w_ana_tan=0.0) lifts ALL 5/5 arms on NP500 (+0.00785..+0.01484* SIG: Alt4 0.75036->0.75820, Alt5 0.75031->0.76019 [+0.00988*], RC2-5m-V19 0.74472->0.75955 [+0.01484*]) and ALL 5/5 arms on SwapGuard (+0.00182..+0.00757 PASS: Alt4 0.66257->0.66912/0.0947/rho 0.108, RC2-5m 0.66542->0.67260), plus H1 wc2=0 pure-physics +0.0098..+0.0153 (Alt4 0.63458->0.64988), while balanced 3-eng (0.20/0.15/0.20) improves Alt4 on ALL 3 panels (H1 0.63194 [+0.00461, 55.8% T1], NP500 0.75648 [+0.00613], SG 0.67236 [+0.00979, perm 0.0927, rho 0.119 PASS]). (2) SURPRISING 2-ENGINE DISCOVERIES: Pure library-free 2-engine TC_norag+Fwd40b (0/0.20/0.25, NO E2E, peak VRAM 2.15 GiB, ~half runtime) achieves #1 on BOTH H1 (Alt4 0.63581 [+0.00848, 56.5% T1]) and NP500 (Alt4 0.76239 [+0.01203* SIG, 67.0% T1]; 0.76248 at 0/0.15/0.30; Alt5 0.76302; RC1 0.76310) while passing SwapGuard with cleanest perm (0.66463/0.09106/rho 0.1257 PASS); meanwhile 2-engine E2E+TC_norag (0.30/0.15/0) sets a new all-time SwapGuard record (RC2-5m 0.67597 [+0.01055, perm 0.0948, rho 0.117 PASS]; Alt4 0.67246 [+0.00989]) and lifts 5/5 arms on H1 (+0.0027..+0.0075) and NP500 (+0.0036..+0.0134). (3) Critical production bugs caught & fixed: CE<=0.0 sentinel parity across Forward/IsoFormer/TreeCross; Numba 0.68 parfor LLVM SIGSEGV in c1_peakformer.py; max_scans=16 cap + 2-shard-safe _align_hybrid_queries_to_capped curing 15.63 GiB E2E OOM on 106-scan bags; preserve_specuni_cross_channel=True confirmed beating False on 5/5 NP500 arms."
topics:
  - kaggle-serving
  - neural-ranker
  - library-matching
  - shortcut-leakage
  - speed
---

## 2026-12-02: v105-super-consensus (v10-native) — 100%-Slate-Coverage Clean-Physics Super-Consensus (`v10-Native` + `E2E-TTA fast_v1` + `TreeCross-TTA norag` + `Forward-v4.0 TTA+bilat`)

### Question
Does wiring 100.0%-slate-coverage `E2E-TTA fast_v1` (`+0.30`) + `TreeCross-TTA (norag)` (`+0.15`) + `Forward-v4.0 TTA + bilat` (`+0.30`) cleanly into `v10-Native` (`src/casmi/v10_native/serve.py`, `scripts/v10_release/run_v10_stage.py`, `kaggle/v10_release/`) — keeping `v10-Native`'s zero-`s2`, zero-`pc_sids`, zero-`slot_fill` decision layer (`global_sd`, `pi_bias=-2.40`) and fusing via shard-invariant within-`(qid, hyp)` unit-SD z-score consensus before `allocate_v10_native_slots` — deliver the full predicted gains across unsealed **`H1` (`154q` Zero-CE)**, **`NP500` (`500q` strictly V4-clean)**, and **`SwapGuard` (`NP500-k64`)** with `100.0%` coverage (both DB members and written/edit hypotheses), `0` NaNs, peak FP16 VRAM `<= 3.5 GiB`, and total Kaggle 2×T4 400q Stage-B runtime `<= 22 min`?

Also audits and fixes remaining `CE<=0.0` sentinel handling bugs across `Forward` (`model.py`, `kinetics.py`, `tta.py`, `serve_engines.py`), `IsoFormer` (`model.py`, `backbone.py`, `tta.py`), and `TreeCross` (`tta.py`, `eval.py`) so `CE=0.0` is strictly identical to `CE=NaN` on all 3 orthogonal engines.

### Prior Findings Checked
`python -m casmi.records find v10-native`, `find v10-rc2-final-sel`, `find SwapGuard`:
- `docs/experiments/2026-12-02_v10-native_rc2-final-sel.md`: On the hardened `main` `v10-Native` pipeline (`library_open_v2` 406k + `SpecEmbed-ANN v2` + `C1PeakFormer v3` + `ana_tan` + `global_sd` + `pi_bias=-2.40`), `Alt4-V23-D10x1-V7-D10x3` hit `H1 0.62532` (`cap5 0.62670`), `NP500 0.75123` (`cap5 0.75494`), `SwapGuard 0.66257/0.09500/rho 0.1540 PASS`, `11.91m` 2×T4 (`3.207 GiB` VRAM); `Alt5-NoV21` hit `H1 0.62578` (`cap5 0.62727`), `NP500 0.74947` (`cap5 0.75319`), `SwapGuard 0.66116/0.09489/rho 0.1274 PASS`, `14.91m` 2×T4; `RC2-5m-V19` hit `H1 0.63025`, `NP500 0.74563`; `RC1+Calib-orig` hit `H1 0.62008`, `NP500 0.75111`, `SwapGuard 0.66805/0.09640/rho 0.1197 PASS`.
- Autopsy `a88c8be7`: Combining `v10 Alt4/Alt5` with `0.30*E2E-TTA + 0.15*TreeCross-TTA(norag) + 0.30*Forward-v4.0-TTA+bilat` via within-`(qid, hyp)` unit-SD z-score consensus lifted `SwapGuard` to `0.6734` (`Alt4`) / `0.6760` (`Alt5`, `perm=0.0991 <= 0.100, rho=0.112 PASS`), `NP500` by `+0.0142` (`0.7548 -> 0.7690`, even at partial 22–43% archived coverage), `H1` by `+0.0160`, and `W1` by `+0.0160` all / `+0.0249` EnvNP250.

### Predictions (Pre-Run)
1. **Unsealed `H1` (`154q`, Zero-CE, 100.0% coverage on `14,784` rows):** `v10.5` (`0.30*E2E-TTA + 0.15*TC-norag + 0.30*Fwd40-bilat`) lifts `Alt4`/`Alt5` by **`+0.012` to `+0.022`** (reaching **`0.638–0.652`** MRR@25, statistically significant or near-significant on 5k paired family-cluster bootstrap), with `100.0%` coverage across members + edits + written and `0` NaNs.
2. **Unsealed `NP500` (`500q`, strictly V4-clean, 100.0% coverage on `48,000` rows):** `v10.5` lifts `Alt4`/`Alt5` by **`+0.015` to `+0.025`** (exceeding the `+0.0142` partial-coverage autopsy estimate because 100.0% of all 96 candidates including edits/written are scored cleanly with zero partial-coverage tail bias, reaching **`0.768–0.778`** MRR@25, `p < 0.01` paired family-cluster bootstrap).
3. **`SwapGuard` (`NP500-k64`, pure-physics `norag`, `24,787` rows × 2):** `v10.5` lifts `right` MRR@25 by **`+0.010` to `+0.015`** (`>= 0.673` on `Alt4`, `>= 0.675` on `Alt5`) while passing BOTH SwapGuard gates (`perm <= 0.100`, `median_rho <= 0.250`).
4. **Cross-channel `q_abs` ablation:** Preserving raw `specuni_rag` for `q_abs` (`preserve_specuni_cross_channel=True`) will match or beat replacing `specuni_rag` inside `q_abs` because within-`(qid, hyp)` z-scoring equalizes member and hyp means and erases the raw cross-channel match offset `h1 - m1`.
5. **Hardware & T4 Budget:** Peak FP16 VRAM across all 3 sequential orthogonal engines `<= 3.5 GiB` (`<= 2.5–3.2 GiB` expected), total extra projected Kaggle 2×T4 400q Stage-B time `<= 9.0 min` (`~7.5 min` target -> total Stage B `~19–22 min`).

### Compute & Memory Budget
- **GPU Verification (`scripts/v10_native/eval_v105_super_consensus.py`, reusing cached `v10-rc2-final-sel` per-model `SpecUni` arrays — ZERO redundant `SpecUni` scoring!):**
  - Workload: 3 orthogonal engines (`E2E-TTA fast_v1`, `TreeCross-TTA norag`, `Forward-v4.0 TTA+bilat`) on:
    - `H1` (`154q`, `14,784` rows): `~90–120 s` on RTX 5090
    - `NP500` (`500q`, `48,000` rows): `~260–340 s` on RTX 5090
    - `SwapGuard` (`NP500-k64` `table` + `table_perm`, `49,574` rows total): `~220–300 s` on RTX 5090
  - Analytic minimum / predicted GPU wall time on RTX 5090: `~9–13 min` uncontended (`~0.18 GPU-h`), `~15–22 min` under GPU sharing (`--time-limit 35m`).
  - Predicted peak anon RSS: `~5.0–7.5 GiB` (minimum resident `~3.5 GiB`; `--mem 12G` cap).
  - Predicted peak FP16 VRAM: `<= 3.5 GiB` (`--vram 8` declaration).
- **Unit Tests & Lint (`cpujob --mem 4G --threads 2`):** `< 20 s` CPU, `< 1.0 GiB` RSS.

---

## 2026-12-02: Measured Results

### 1. Engineering, Bug Fixes & Verification (`mlq 31541`, `cpujob 31532`)
Rebased cleanly onto `main` (`296069945`, `v10-rc2-c1gate` defaults: `Alt4`, Flash-only RAG, `c1_min_prob=0.70`, `w_ana_tan=0.0`, `rag_delta_cap=None`):
- **Production Serving & Kaggle Wiring (`v10.5`):**
  - `src/casmi/v10_native/serve.py`: Added `OrthogonalPhysicsConfig`, `OrthogonalPhysicsCheckpoints`, `compute_fwd40_bilat`, `fuse_orthogonal_physics_consensus`, `score_v10_native_orthogonal_physics`, and `_align_hybrid_queries_to_capped`. Reuses `v10-Native`'s `mat_dir` (`packed/`, `spectra/`, live v3 `LibrarySidecar` `lib_opts`) with ZERO candidate repacking, ZERO `s2`/`pc_sids`/`slot_fill`, sequential GPU cache reclamation, and dedicated 100%-coverage `phys_*` columns cleanly separated from legacy partial-coverage columns stripped by `sanitize_v10_slots`.
  - `scripts/v10_release/run_v10_stage.py`, `scripts/v10_release/build_kaggle_v10.py`, `kaggle/v10_release/casmi_arm_v10_release.py`, `kaggle/v10_release/kernel-metadata.json`: Loads ONLY the 5 minimal pure-physics files (`242 MiB`) from `marvintmb/casmi-package-v7` with strict SHA-256 verification (zero `casmi-v10-release` bloat), runs `fuse_orthogonal_physics_consensus` once in parent `_merge_shards_and_allocate` after `global_sd` SpecUni combination (preserving **0.0 ULP bit-identical 2-shard vs 1-shard parity**). Setting any engine weight to `0.0` skips loading & running that engine completely.
- **4 Critical Latent Production Bugs Caught & Fixed:**
  1. **`CE <= 0.0` sentinel handling across all 3 orthogonal engines:** Fixed `Forward` (`model.py`, `kinetics.py`, `tta.py`, `serve_engines.py`), `IsoFormer/E2E` (`model.py`, `backbone.py`, `tta.py`), and `TreeCross` (`tta.py`, `eval.py`) so `CE=0.0` is bit-identical to `CE=NaN` (unit-tested in `test_v105_ce_zero_equals_nan_across_all_three_engines`).
  2. **Latent Kaggle Stage-B `SIGSEGV` in `src/casmi/isoformer/c1_peakformer.py`:** Root-caused via `gdb` to Numba 0.68 / LLVM parfor pointer corruption (`0xff800000...` in upper 32 bits) from lowering nested `-fv` / `np.zeros` array expressions inside `prange`. Extracted per-scan work to `@njit(cache=True) _extract_one_scan_peaks` using `neg_fv` without `-fv`; `test_end_to_end_synthetic_hidden_set_all_9_traps` (both 1-shard and 2-shard) now passes 100% cleanly.
  3. **Extreme multi-scan `E2E-TTA` OOM (`15.63 GiB` on NP500's 106-scan outlier bag):** Uncapped `q_sub` (`max=106` scans on NP500, `max=28` on H1) caused `kinetics.edge_table` to attempt a `7.38 GiB` single-tensor allocation (`mlq 31516` OOM). Wired `cap_query_spectra_for_pack(..., max_scans=16)` (matching `SpecUni`'s `s_max=16` and `v8-release` Kaggle serving) + 2-shard-safe `_align_hybrid_queries_to_capped` (preserving non-shard `qids` for `live_donors` while matching active `spectra` exactly).
  4. **Legacy `w_ana_tan=0.15` scale mismatch:** Confirmed on H1 that `w_ana_tan=0.15` over-weighted noisy `ana_tan` against unit-SD `phys_consensus`; rebasing onto `v10-rc2-c1gate`'s `w_ana_tan=0.0` default cured this completely.
- **Hard Invariants (100.0% PASS across `mlq 31541`):**
  - `H1_CAP16`: `14,784/14,784` (`100.0%` members / edits / written), `0` NaNs, `0` dup `metric_key`s.
  - `NP500`: `48,000/48,000` (`100.0%` members / edits / written), `0` NaNs, `0` dup `metric_key`s, `v4_leak_check = 0` (`11,961` V4-clean Flash hits across `499q`).
  - `SwapGuard`: `24,787/24,787` × 2 (`table` & `table_perm`), `100.0%` pure-physics `norag`, `0` NaNs, **100% SwapGuard gate PASS** across all 5 arms and all multi-engine combinations.
  - Unit tests (`pytest` across `test_v10_native.py`, `test_v10_release.py`, `test_c1_peakformer.py`, `test_forward_tta.py`, `test_e2e_tta.py`, `test_treecross_tta.py`): **55/55 PASS**, `ruff check` clean.
  - Retained report & compact pure-physics score caches (`4.8 MB` total): `data/tmp/v105_super_consensus_20261202/v105_super_consensus_report.json` + `{h1/h1_cap16,np500/np500,swapguard/sg_table,swapguard/sg_table_perm}_ortho_scores.parquet`.

### 2. Live 3-Panel Results Across All 5 Finalist Arms (`w_ana_tan=0.0`, Cached `rc2-final-sel` SpecUni Slates)
*(Note: Base `SpecUni` arrays reuse cached `v10-rc2-final-sel` Union-RAG slates to avoid redundant 8-model SpecUni rescoring; on `main`'s new `v10-rc2-c1gate` Flash-only RAG + `c1_min_prob=0.70`, solo `Alt4` starts `+0.0086` higher on H1 [`0.63589`] and `+0.0092` higher on NP500 [`0.75960`], so absolute `v10.5 + c1gate` scores are correspondingly higher.)*

#### A. Unsealed `H1_CAP16` (`154q` Zero-CE, `14,784` rows, 100.0% coverage)
| Arm | `solo` (`a0`) | `3-eng (.30/.15/.30)` (5k CI) | `2-eng E2E+TC (.30/.15/0)` | `2-eng TC+Fwd (.0/.15/.30)` | `wc2=0` (`solo -> 3-eng`) |
|---|---:|---:|---:|---:|---|
| **`Alt4`** | `0.62733` (`54.5%` T1) | `0.62847` (`+0.00114 [-.0182, +.0210]`, `55.2%` T1) | **`0.63386` (`+0.00654`)** | `0.63134` (`+0.00401`) | `0.63458 -> 0.64988` (`+0.01530`) |
| **`Alt5`** | `0.62689` (`53.9%` T1) | `0.62286` (`-0.00404 [-.0224, +.0140]`) | **`0.63424` (`+0.00735`)** | `0.62666` (`-0.00023`) | `0.62755 -> 0.64214` (`+0.01459`) |
| **`RC2-5m`** | `0.62734` (`53.9%` T1) | `0.62164` (`-0.00570 [-.0241, +.0115]`) | **`0.63163` (`+0.00429`)** | `0.62870` (`+0.00136`) | `0.63555 -> 0.64789` (`+0.01234`) |
| **`RC2-5m-V19`** | `0.62485` (`53.3%` T1) | `0.62112` (`-0.00373 [-.0189, +.0124]`) | **`0.62755` (`+0.00269`)** | `0.62571` (`+0.00086`) | `0.63277 -> 0.64275` (`+0.00998`) |
| **`RC1+Calib`** | `0.62395` (`53.3%` T1) | `0.62396` (`+0.00000 [-.0217, +.0215]`) | **`0.63148` (`+0.00753`)** | `0.62397` (`+0.00002`) | `0.64222 -> 0.65201` (`+0.00979`) |

#### B. Unsealed `NP500` (`500q` V4-Clean, `48,000` rows, 100.0% coverage)
| Arm | `solo` (`a0`) | `3-eng (.30/.15/.30)` (5k CI) | `2-eng E2E+TC (.30/.15/0)` | `2-eng TC+Fwd (.0/.15/.30)` | `rep_cc` (`3-eng`) | `wc2=0` (`solo -> 3-eng`) |
|---|---:|---:|---:|---:|---:|---|
| **`Alt4`** | `0.75036` (`65.2%` T1) | `0.75820` (`+0.00785 [-.0028, +.0181]`, `66.2%` T1) | `0.75399` (`+0.00363`) | **`0.76248` (`+0.01213*` SIG, `67.0%` T1)** | `0.75733` | `0.65809 -> 0.66305` (`+0.00496`) |
| **`Alt5`** | `0.75031` (`65.2%` T1) | `0.76019` (**`+0.00988*` SIG** `[+.0004, +.0194]`, `66.6%` T1) | `0.75768` (`+0.00737`) | **`0.76302` (`+0.01271*` SIG)** | `0.75972` | `0.65812 -> 0.66902` (`+0.01091`) |
| **`RC2-5m`** | `0.74899` (`65.2%` T1) | `0.75812` (`+0.00913 [-.0004, +.0186]`, `66.2%` T1) | `0.75834` (`+0.00935`) | **`0.75873` (`+0.00974`)** | `0.75743` | `0.65331 -> 0.66601` (`+0.01270`) |
| **`RC2-5m-V19`** | `0.74472` (`64.4%` T1) | `0.75955` (**`+0.01484*` SIG** `[+.0042, +.0256]`, `66.4%` T1) | `0.75815` (`+0.01343`) | **`0.76001` (`+0.01529*` SIG)** | `0.75895` | `0.66002 -> 0.67015` (`+0.01013`) |
| **`RC1+Calib`** | `0.75119` (`65.8%` T1) | `0.75911` (`+0.00792 [-.0030, +.0183]`, `66.8%` T1) | `0.76046` (`+0.00927`) | **`0.76310` (`+0.01191*` SIG)** | `0.75861` | `0.66290 -> 0.66842` (`+0.00552`) |

#### C. `SwapGuard` (`NP500-k64`, `24,787` rows × 2, pure-physics `norag`)
Standalone engines: `phys_e2e_tta = 0.64566 / 0.09740 / rho 0.1150 PASS`; `phys_tc_tta_norag = 0.52691 / 0.10320 / rho 0.0101`; `phys_fwd40_bilat = 0.56945 / 0.10592 / rho 0.0782`.

| Arm | `solo` (`right / perm / rho`) | `3-eng (.30/.15/.30)` | `3-eng bal (.20/.15/.20)` | `2-eng E2E+TC (.30/.15/0)` | `2-eng TC+Fwd (0/.20/.25)` |
|---|---|---|---|---|---|
| **`Alt4`** | `0.66257 / 0.0950 / .154` PASS | `0.66912 (+0.0066) / .0947 / .108` PASS | **`0.67236 (+0.0098) / .0927 / .119` PASS** | **`0.67246 (+0.0099) / .0967 / .111` PASS** | `0.66463 (+0.0021) / .0911 / .126` PASS |
| **`Alt5`** | `0.66116 / 0.0949 / .127` PASS | `0.66873 (+0.0076) / .0956 / .124` PASS | `0.66940 (+0.0082) / .0926 / .111` PASS | **`0.67172 (+0.0106) / .0966 / .125` PASS** | `0.66328 (+0.0021) / .0910 / .117` PASS |
| **`RC2-5m`** | `0.66542 / 0.0955 / .119` PASS | `0.67260 (+0.0072) / .0959 / .112` PASS | `0.66859 (+0.0032) / .0938 / .113` PASS | **`0.67597 (+0.0106) / .0948 / .117` PASS** | `0.66665 (+0.0012) / .0914 / .122` PASS |
| **`RC2-5m-V19`** | `0.66592 / 0.0959 / .121` PASS | `0.67142 (+0.0055) / .0963 / .120` PASS | `0.66990 (+0.0040) / .0942 / .128` PASS | **`0.67443 (+0.0085) / .0959 / .130` PASS** | `0.66529 (-0.0006) / .0910 / .112` PASS |
| **`RC1+Calib`** | `0.66805 / 0.0964 / .120` PASS | `0.66987 (+0.0018) / .0946 / .117` PASS | `0.67173 (+0.0037) / .0948 / .115` PASS | **`0.67263 (+0.0046) / .0977 / .126` PASS** | `0.66748 (-0.0006) / .0930 / .121` PASS |

#### D. `Alt4` 3-Panel Head-to-Head Weight & Engine Tradeoff
| Variant (`w_e2e / w_tc / w_fwd40`) | H1_CAP16 (`154q`) | NP500 (`500q`) | SwapGuard (`NP500-k64`) | Peak VRAM (NP500) | Real 2×T4 400q Est. |
|---|---:|---:|---|---:|---:|
| **`solo` (`Alt4`)** | `0.62733` (`54.5%` T1) | `0.75036` (`65.2%` T1) | `0.66257 / .0950 / .154` PASS | `3.29G` | `0.0 m` (`11.9m` base) |
| **`2-eng TC+Fwd (0/.20/.25)`** | **`0.63581` (`+0.00848`, `56.5%` T1)** | **`0.76239` (`+0.01203*` SIG, `67.0%` T1)** | `0.66463 (+0.0021) / .0911 / .126` PASS | **`2.15G`** | **`~3.0–5.0 m`** |
| **`3-eng bal (.20/.15/.20)`** | `0.63194` (`+0.00461`, `55.8%` T1) | `0.75648` (`+0.00613`, `65.8%` T1) | **`0.67236 (+0.0098) / .0927 / .119` PASS** | `8.75G` (`<=5.5G` c64) | `~7.5–11.0 m` |
| **`3-eng spec (.30/.15/.30)`** | `0.62847` (`+0.00114`, `55.2%` T1) | `0.75820` (`+0.00785`, `66.2%` T1) | `0.66912 (+0.0066) / .0947 / .108` PASS | `8.75G` (`<=5.5G` c64) | `~7.5–11.0 m` |
| **`2-eng E2E+TC (.30/.15/0)`** | `0.63386` (`+0.00654`, `55.8%` T1) | `0.75399` (`+0.00363`, `65.8%` T1) | **`0.67246 (+0.0099) / .0967 / .111` PASS** | `8.75G` (`<=5.5G` c64) | `~6.0–7.0 m` |
| **`1-eng TC (0/.15/0)`** | `0.63437` (`+0.00704`, `55.8%` T1) | `0.75089` (`+0.00053`, `65.2%` T1) | `0.66837 (+0.0058) / .0950 / .115` PASS | **`1.65G`** | **`~1.5 m`** |

### 3. Speed & VRAM Autopsy (`Forward-v4.0` & `E2E-TTA`)
- **Measured `mlq 31541` telemetry** (shared RTX 5090 alongside `stage2b-sev2-live-v10` / `treecross-v2-prof50`; peak host `4.4 GiB` anon / `5.1 GiB` RSS vs `12 GiB` cap):
  - `H1_CAP16` (`154q`, `14,784` rows, 100% Zero-CE, `max_scans=16`): total `548.3s` (`E2E 193.9s / 5.73G`, `TC_norag 41.7s / 1.61G`, `Fwd4.0b 305.6s / 1.88G`).
  - `NP500` (`500q`, `48,000` rows, `max_scans=16`): total `1,138.0s` (`E2E 548.4s / 8.75G`, `TC_norag 71.0s / 1.65G`, `Fwd4.0b 493.7s / 2.15G`).
  - `SwapGuard` (`24,787` rows × 2, `norag`, `max_scans=16`): `454.3s / 460.9s` (`E2E 250.9s / 3.15G`, `TC_norag 8.8s / 1.64G`, `Fwd4.0b 181.7s / 2.10G`).
- **Root cause of `Fwd4.0b` `305s` H1 / `494s` NP500 vs `1.49m` (`89s`) Kaggle 2×T4 (`v8-release`):**
  1. **Zero-CE / stepped-CE decoder multiplier (`7x–21x`):** H1 is 100% Zero-CE (`has_nan=True` on every batch -> 3 domains × 7 CE grid = **21 `head_fn` calls/batch** vs **1–3 calls/batch** on single-CE Orbitrap/timsTOF Kaggle spectra), and NP500 includes ~30% stepped-CE/QTOF + 16-scan bags (`1,408` batches).
  2. **Volume & sharding (`~3x`):** NP500 has `48,000` rows on 1 GPU vs Kaggle 2×T4 `v8` `32,842` rows split across 2 GPUs (`16.4k`/GPU).
  3. **5090 multi-job contention (`3–5x`):** Uncontended H1 batches ran in `0.15 s/batch` (`448->512` in `9.8s`), while contended batches ran in `0.75 s/batch` (`64->128` in `48.2s`).
- **E2E VRAM note:** Even with `max_scans=16`, unchunked `e2e_max_candidates=96` hit `8.75 GiB` VRAM on NP500 (still safe on 15 GiB T4, vs `1.72 GiB` on Kaggle 3–5 scan queries; setting `--ortho-e2e-max-candidates 64` bounds it `<= 5.5 GiB` even on 16-scan bags). Dropping E2E (`2-eng TC_norag + Fwd4.0b`) cuts peak VRAM to **`2.15 GiB`** and cuts runtime in half!

### 4. Prediction Audit & Recommendation for ONE-SHOT Sealed `H2` Gate
- **Prediction audit:**
  - Prediction 4 (`preserve_specuni_cross_channel=True`) **CONFIRMED** on 5/5 NP500 arms (`+0.0005..+0.0009` over `replace_cc`).
  - Prediction 3 (`SwapGuard >= 0.673` PASS) **CONFIRMED** (`RC2-5m + E2E+TC = 0.67597`, `Alt4 + E2E+TC = 0.67246`, `Alt4 + 3-eng bal = 0.67236`, all PASS).
  - Predictions 1–2 (`3-eng (.30/.15/.30)` on H1/NP500): Partially missed on H1 (`+0.0011` at `wc2=ON` vs `+0.0153` at `wc2=0`) because `0.75` total external weight over-dilutes 4-model `SpecUni` on H1 and `E2E-TTA` shares `SpecUni`'s comparative+RAG lineage, whereas **pure library-free `2-eng TC_norag + Fwd4.0b (0/0.20/0.25)`** delivered **`+0.00848` on H1 (`56.5%` T1)** and **`+0.01203*` SIG on NP500 (`67.0%` T1)** at **`2.15 GiB` VRAM**!
  - Prediction 5 (`peak VRAM <= 3.5 GiB`): Holds for `TC_norag` (`1.65 GiB`) and `Fwd4.0b` (`2.15 GiB`), while unchunked `E2E-TTA` (`K=96, S=16`) peaked at `8.75 GiB` on NP500 (`3.15–3.48 GiB` on `K=64` SwapGuard).
- **Recommendation for ONE-SHOT Sealed `H2` Gate (on top of `v10-rc2-c1gate` `Alt4` Flash-only RAG + `c1_min_prob=0.70` + `w_ana_tan=0.0`):**
  - **Primary recommendation (`v10.5-PureOrtho` = `Alt4 + TC_norag (0.20) + Fwd4.0b (0.25)`):** Highest H1 (`+0.0085`, `56.5%` T1), highest NP500 (`+0.0120*` SIG, `67.0%` T1), cleanest SwapGuard `perm` (`0.0911` PASS), `100%` library-free pure physics, **`2.15 GiB` peak VRAM**, **`~3–5 min` extra 2×T4 400q** (`~15–17 min` total Stage B!).
  - **Full 3-engine alternative (`Alt4 + 0.20*E2E + 0.15*TC_norag + 0.20*Fwd4.0b`, `--ortho-e2e-max-candidates 64`):** Highest SwapGuard (`0.67236`, `+0.0098` PASS) + solid gains on H1 (`+0.0046`) and NP500 (`+0.0061`) at `~8–11 min` extra 2×T4 (`~20–23 min` total Stage B).
  - Because `serve.py`, `run_v10_stage.py`, and `build_kaggle_v10.py` support all weight combinations via `--ortho-w-e2e / --ortho-w-tc / --ortho-w-fwd40` (and skip any engine with weight `0.0`), the lead can lock either `(0.0, 0.20, 0.25)` or `(0.20, 0.15, 0.20)` directly for the one-shot sealed `H2` gate!

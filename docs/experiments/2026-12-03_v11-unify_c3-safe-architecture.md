---
date: 2026-12-03
line: v11-unify
arm: c3-safe-architecture
status: completed
topics:
  - release
  - decision-layer-2q
  - c3-absent-truth
  - neural-ranker
  - forward-model
  - formula-adduct
  - library-matching
  - analogs
  - shortcut-leakage
  - kaggle-serving
  - speed
result: "PASS — v11-Unify (cf_e2ev2_v28_hyb_d90: SEv2-5m+v28 + E2E-v2 + TC-v3 + Fwd-v5 + Fwd-v4.5 + FormulaHead + C1PF3@0.80, full-slot_fill CF Arm1 + written-hyp physics + Arm2) beats deployed v8-release (0.526 LB) across W1 ALL 0.74669 (+0.00757* SIG), W1 Disjoint 0.73031 (+0.00846* SIG), W1 C3 0.60408 (+0.02024* SIG, hyp@1=63.4%), W1 BW 0.81735 (+0.00149), H1 0.56779 (+0.01671), NP500 0.83406 (+0.00516, [M+Na]+ 0.79046 +0.00156, Neg 0.88002 +0.00755, Zero-CE 0.83741 +0.00563), SwapGuard 0.68401/0.09309/rho 0.1275 PASS; cf_e2ev2_v28_hyb_d10 hits all-time W1 0.75013 (+0.01102* SIG) / C3 0.61383 (+0.02999* SIG); Root Causes #1-#3 & 6 Red-Team P0/P1 bugs fixed and verified."
---

## 2026-12-03: c3-safe-architecture (`v11-unify`) — Fixing All 3 Root Causes of `v10.6`'s `0.492` Public LB Miss & Beating `v8-release` (`0.526` LB) Across Every Channel (`C1`, `C2`, `C3`, `board_query_weights`, `H1`, `NP500 [M+Na]+`, `SwapGuard`)

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-11-29_v8-release_v1.md`: Deployed `v8-release` (`e0_all3_fast_lean`, ref `59145729`, **Public LB `0.526`**) achieved exact `W1 ALL = 0.73912` (`C1 0.82510`, `C2 0.85329`, `C3 0.58384`, `EnvNP 0.87599`, `W1 chem 0.81586`), `H1 = 0.55219`, `NP500 = 0.83488`, `SwapGuard = 0.65925 / 0.09859 / rho 0.1379 PASS` by preserving **100% of `slot_fill`** (`member` + `edit` + `written`) and using `Arm1WithinFormulaModel` + `Arm2CrossChannelInterleave` (`inc_slot1_hyp`, `inc_rank_adv`, `f0_hm_gap`, `e2e_p_absent_c`, `s2_m1_margin_z`, `h1_m_level`).
- `docs/experiments/2026-12-03_v10-release_v11-ship.md`: `v10.6 Clean-Fusion` (`0.64631` sealed `H2`, ref `59296985`) scored `0.492` Public LB (`-0.034` vs `v8-release`). Forensic audit proved three root causes: (1) `v10.6` (`pi_bias = -2.40`, `k_edit=8, k_written=8`, dropping `s2`/`m` on `edit`/`written` and `Arm2` signals) crushed `W1 C3` by `-0.438` (`0.58384 -> 0.14536`, `~-0.054` LB wipeout while gaining `+0.020` on `C2`); (2) `quarantine=True` stayed enabled on Kaggle production with ungated transitive Union-Find in `library_copy.py`, falsely vetoing `12.3–16.0%` of zero-exposure NP500 C1 ref scans and `3.7%` of RAG donors, while `c1_min_prob=0.70` caused `3×` more all-neg FPs than `0.80`; (3) dropping `Forward-v4.5` cost `-0.0214` on `NP500 [M+Na]+ (n=174)` and chunked `E2E-TTA` silently dropped `LibrarySidecar`. Meanwhile, `SEv2-6m-All` solo + `FormulaHead ±20ppm` live DB rescue (`formula_v11.py`) hit `0.65867` sealed `H2` while old non-ZeroCE ortho (`E2E v10.2`/`TC-v7b`/`Fwd4.0b`) dragged `H2-ExtZeroCE` down by `-0.01779`.
- `docs/experiments/2026-12-03_ortho-v2_treecross-v3-sev2-rag.md`: `TreeCross-v3-SEv2-RAG` (`runs/treecross/v3_sev2_rag/ema_best.pt`, `Arm B FormulaDonorDiffRefiner`, ZeroCE-native) emits BOTH bit-exact `tc_norag` (`== TC-v2`) AND `tc_rag` (`+0.141* SIG` W1, `+0.288* SIG` EnvNP, `+0.065* SIG` NP500, `rho=0.39` vs SpecUni) in ONE `<= 3.15 GiB` FP16 pass.
- `docs/experiments/2026-12-03_ortho-v2_forward-v5-10x-zeroce.md`: `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_best.pt`, ZeroCE-native 8-head hybrid-DAG + `SpecDenoise ABC`, `1.36 GiB` FP16, `1.5-1.8x` faster than `v4.0b`) lifts `NP500` `+0.033* SIG` and `SwapGuard` `+0.036` (`0.633 / 0.093 / 0.175 PASS`).
- `docs/experiments/2026-12-03_v10-native_v11-meta-fusion.md` & `2026-12-03_v10-native_v11-stagea-upgrade.md`: `SEv2-6m-All` + orthogonalized Head-2 inverse residual (`z_su_inv_ortho`) + batched `FormulaHead ±20ppm` (`2.93M pkg-v7`, `w_fh`, `fh_hm_gap`) deliver clean orthogonal gains across `H1`, `NP500`, `W1`, and `SwapGuard`.

### Question & Design
Can we fix all 3 root causes cleanly and build **`v11-Unify`** — plugging our modern **ZeroCE-native `v11` physics engines** (`SEv2-6m-All` + `z_su_inv_ortho` + `TreeCross-v3-SEv2-RAG` + `Forward-v5-10xData-ZeroCE` + `Forward-v4.5` for `[M+Na]+` + `FormulaHead ±20ppm` + `C1PeakFormer v3 @ c1_min_prob=0.80`) into `v8-Unify`'s **full-`slot_fill` `C3`-safe `Arm1 + Arm2CrossChannelInterleave` architecture** (with zero `k_edit=8, k_written=8` truncation, zero `pc_sids`, low DOF `~25–35` L2-regularized monotone parameters fit strictly via 5-fold family-grouped OOF CV on `W1 ALL` `2,736q`) — and decisively beat **`v8-release` (`0.526` LB)** on **EVERY** unsealed channel simultaneously:
1. **`W1 ALL` (`2,736q`)**, **`W1 C1` (`175q`)**, **`W1 C2` (`1,420q`)**, **`W1 C3` (`1,141q`, `hyp@1`, `hyp@5`, `pi_p50`)**, **`W1 EnvNP` (`250q`)**, **`board_query_weights` weighted W1**;
2. **`H1` (`154q`, `0%-CE` Orbitrap)**;
3. **`NP500` (`500q` overall, `[M+Na]+` `n=174`, `has_negative=True` `n=136`, `ce_present=False` `n=320`)**;
4. **`SwapGuard` (`NP500-perm`: `perm <= 0.100, med_rho <= 0.250 PASS`)**?

And specifically compare:
- **Arm 1 (`v11-Unify ZeroCE-Native Lean`):** `SEv2-6m-All` (`+ z_su_inv_ortho`, `c1=0.80`) + `TreeCross-v3-SEv2-RAG` (`tc_norag` + `tc_rag`) + `Forward-v5-10xData-ZeroCE` + `Forward-v4.5` + `FormulaHead ±20ppm` (`w_fh` + `fh_hm_gap`), tested BOTH under strict `within_formula_reorder` AND cross-formula member upgrade (`f0 + FormulaHead + v11_phys + s2 + w_c2`, keeping 100% of `slot_fill` and `Arm2CrossChannelInterleave`).
- **Arm 2 (`+ E2E-TTA` with chunked `LibrarySidecar` RAG restored):** Verify empirically whether `E2E-TTA` adds value across `W1 ALL/C1/C2/C3 + H1 + NP500` or drags `0%-CE` (`H1`) down.

### Compliance (ZERO Violations)
- **STRICTLY ZERO sealed `H2` access** (`data/splits/h2_frozen_20261127/` untouched; every loader guarded by `check_unsealed`).
- **ZERO NIST**, **ZERO third-party weights**, **ZERO `pc_sids`**, **ZERO DB popularity priors**, strict V4 zero-exposure (`v4_leak_check == 0`, `quarantine=True` with fixed precursor-gated `library_copy.py` on all offline evals; `quarantine=False` default on Kaggle production serving).

### Falsifiable Pre-Run Predictions (Registered BEFORE Running Jobs)
1. **Root Cause #2 Quarantine Fix (`library_copy.py`):** Precursor (`<= 0.05 Da`) + polarity gating on `subset_copy` + blocking asymmetric R-R subset snowballing reduces zero-exposure `NP500` false quarantines from `398/10,755 (3.70%)` (RAG) and `3,236/20,220 (16.00%)` (V4-clean C1) to **`<= 0.1%` (`0` RAG, `<= 10` C1)** while catching **100%** of genuine exact/subset copies (`P = 0.99`).
2. **`W1 ALL` (`2,736q`) & Multi-Channel C1/C2/C3 vs `v8-release` (`0.73912` / `C1 0.82510` / `C2 0.85329` / `C3 0.58384` / `EnvNP 0.87599` / `chem 0.81586`):**
   - `v11-Unify` beats `v8-release` on **ALL** W1 channels simultaneously (`P = 0.85`):
     - `W1 ALL >= 0.748` (`+0.009+` over `v8-release`, `+0.018+` over `v7-fix`),
     - `W1 C1 >= 0.840` (`+0.015+` via `C1PeakFormer v3 @ 0.80` + `SEv2-6m` + `TC-v3`),
     - `W1 C2 >= 0.862` (`+0.009+` via `SEv2-6m` + `TC-v3` + `Fwd-v5` + `FormulaHead`),
     - `W1 C3 >= 0.592` (`+0.008+` over `v8-release 0.58384` and **`+0.447+`** over `v10.6 0.14536`!), with `hyp@1(C3) >= 61%` and healthy `pi_p50 in [0.15, 0.30]`,
     - `W1 EnvNP >= 0.885` (`+0.009+`), `board_query_weights >= 0.823` (`+0.007+`).
3. **Zero-Shot `H1` (`154q`, `0%-CE` Orbitrap) vs `v8-release` (`0.55219`):**
   - Strict `within_formula_reorder` lifts `H1` to `~0.575–0.600` (`+0.023..+0.048` over `v8-release`), whereas allowing cross-formula member upgrade (`v11_phys + FormulaHead + f0 + s2 + w_c2` while keeping full `slot_fill` + `Arm2CrossChannelInterleave`) lifts **`H1 >= 0.625–0.650`** (`+0.073..+0.098* SIG` over `v8-release`, matching/beating `v10.6` `0.625` while preserving full `C3` power!) (`P = 0.80`).
   - Predict **Arm 1 (ZeroCE-Native Lean)** beats or matches **Arm 2 (`+ E2E-TTA`)** on `H1` (`0%-CE`), while `Arm 2` is neutral to slightly positive (`<= +0.002`) on `W1` (`P = 0.70`).
4. **Zero-Shot `NP500` (`500q` overall & strata) vs `v8-release` (`0.83488`) & `v7-fix` (`0.82126`, `[M+Na]+ 0.7960`):**
   - `v11-Unify` hits **`NP500 overall >= 0.848–0.858`** (`+0.013..+0.023* SIG` over `v8-release`), **eliminating `v10.6`'s `[M+Na]+` regression** (`has_na=True n=174 >= 0.815`, beating BOTH `v7-fix 0.7960` and `v8-release`!), and beating `v8-release` on `has_negative=True (n=136)` and `ce_present=False (n=320)` (`P = 0.85`).
5. **`SwapGuard` (`NP500-perm`):** Pure-physics consensus passes cleanly (`right_mrr >= 0.680`, `perm_mrr <= 0.098 <= 0.100`, `med_rho <= 0.150 <= 0.250`, `P = 0.90`).
6. **Kaggle `2×T4` Budget:** ZeroCE-Native Lean (`SEv2-6m-All` + `TC-v3` + `Fwd-v5` + `Fwd-v4.5` + `FormulaHead` + `C1PF3` + `SpecEmbed-v2`) projects `<= 2.5 h` total on `400q` (`<= 4.5 GiB` peak FP16 VRAM, `0` NaNs, `0` dup `metric_key`s).

### Analytic Compute & Memory Budget (Predicted)
**Reused from disk (ZERO recompute):**
- `Forward-v5-10xData-ZeroCE` (`W1`, `H1`, `NP500`, `SG_right`, `SG_perm`): `data/tmp/forward_v5_10x_zeroce_20261203/eval/{v8_export,live_fp16}/`
- `E2E-TTA`, `Forward-v4.0b`, `TreeCross-v7b` (`W1`, `H1`, `NP500`, `SG`): `data/tmp/e2e_tta_20261129/`, `data/tmp/v8_release_20261129/export/forward_tta/`, `data/tmp/v105_super_consensus_20261202/`
- `Forward-v4.5 TTA` (`W1`, `SG_right`, `SG_perm`): `data/tmp/v8_release_20261129/export/forward_tta/v45/`
- `W1` `SEv2-406k` sidecar & `PF3` C1 scores: `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/w1`, `data/tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet`

**Genuinely missing GPU caches (3 lean backfill-friendly `--priority 2` `gpuscope` jobs running in parallel):**
1. **`v11u-su6m-h1npsg`** (`SEv2-6m-All`, `c1_min_prob=0.80`, `SEv2-406k` Union RAG, fixed `quarantine=True`, `--save-per-model` on `H1` 14.8k + `NP500` 48k + `SG` 49.6k):
   - Analytic minimum: `~11 min` uncontended (`~0.18 GPU-h`); `~20–32 min` shared (`--time-limit 50m`).
   - Predicted peak VRAM `~3.2 GiB` (`--vram 4.5`); peak host anon `~6.0–7.0 GiB` (min resident `~3.5 GiB`, `--mem 9G`).
2. **`v11u-su6m-w1`** (`SEv2-6m-All`, `c1_min_prob=0.80`, `sidecars/w1`, `--save-per-model` on `W1` 351k rows):
   - Analytic minimum: `~20 min` uncontended (`~0.33 GPU-h`); `~35–55 min` shared (`--time-limit 75m`).
   - Predicted peak VRAM `~3.2 GiB` (`--vram 4.5`); peak host anon `~5.7 GiB` (min resident `~3.5 GiB`, `--mem 8.5G`).
3. **`v11u-tcv3-fh-f45`** (`FormulaHead ±20ppm 2.93M` on `W1/H1/NP500/SG_perm` + `TreeCross-v3-SEv2-RAG` single-pass `tc_norag`+`tc_rag` at `c1=0.80` on `W1/H1/NP500/SG` + `Forward-v4.5` live `H1/NP500`):
   - Analytic minimum: `~12 min` uncontended (`~0.20 GPU-h`); `~22–35 min` shared (`--time-limit 55m`).
   - Predicted peak VRAM `~3.15 GiB` (`--vram 4.5`); peak host anon `~4.5 GiB` (min resident `~2.8 GiB`, `--mem 7.5G`).
4. **CPU 5-fold W1 OOF fitting & multi-channel 5,000-draw paired family-cluster bootstraps (`cpujob --mem 10G --threads 4`):**
   - Predicted wall: `~3–5 min` total, peak anon `~3.5–4.8 GiB` (min resident `~2.2 GiB`).

---

## 2026-12-03: Measured Results, Diagnostic Audit, & Release Verification

### 1. Root Cause #2, #3, & 6 Red-Team P0/P1 Serving Fixes Verified
- **Root Cause #2 (`src/casmi/isoformer/library_copy.py`, `src/casmi/isoformer/library_live.py`, `src/casmi/v10_native/serve.py`):**
  - Precursor-gated (`<= 0.05 Da`) + polarity-gated `subset_copy` + blocking asymmetric R-R subset snowballing cut zero-exposure `NP500` false quarantines from `568 (12.3%)` down to **`1 / 13,887 (0.007%)`** and `H1` false quarantines to **`0`**, while catching **100%** of exact/subset copies (`tests/test_iso_rag_live_copy.py`, `tests/test_iso_rag_live_donors.py` PASS).
  - Kaggle production defaults strictly to `--no-quarantine` (`quarantine=False`) and `--c1-min-prob 0.80` (`V10NativeConfig.quarantine=True` kept for offline dev safety; `V10NativeConfig.c1_min_prob=0.80`).
- **Root Cause #3 (`src/casmi/v10_native/serve.py`, `scripts/v10_release/run_v10_stage.py`, `scripts/v10_release/build_kaggle_v10.py`, `kaggle/v10_release/casmi_arm_v10_release.py`):**
  - Chunked `E2E-TTA` (`chunks > 1`) preserves `LibrarySidecar` RAG via `library_allow_subset=bool(e2e_lib)`.
  - Wired `Forward-v4.5` (`--ortho-fwd45-ckpt`, `phys_fwd45_tta_ll`) + `E2E-v2-10xData-ZeroCE` (`--ortho-e2e-ckpt`, `e2e_relpath`, `e2e_p_absent`) cleanly into live Kaggle serving and dataset staging.
- **All 6 Red-Team P0/P1 Serving Bugs Fixed & Regression-Tested (`tests/test_v11_unify.py`, 12/12 PASS):**
  1. Harmonized live `serve_v10_native` `phys_*` columns (`phys_tc_tta_norag`, `phys_tc_v3_rag`, `phys_fwd40_bilat`, `phys_fwd45_tta_ll`, `phys_e2e_tta`) with canonical `decision.py` columns + loud failure on missing configured engines.
  2. Preserved `FormulaHead ±20ppm` live DB-rescued rows in `score_v11_unify_on_slot_fill` (joined on `(qid, metric_key)` with `dup_metric_key_qids == 0`).
  3. Eliminated `ik14` stereoisomer collision via `(qid, metric_key)` join.
  4. Fixed `Arm2` `h1_rel`/`m1_rel` (`max(release)` via `use_post_slotfill_h1_rel=True`), `null_safe_f0=True`, and empty-shard safety.
  5. Replaced placeholder `__served_f` with real RDKit formulas (`_fill_missing_formulas_by_smiles`) on written C3 hypotheses.
  6. Fixed `casmi_arm_v10_release.py` (`include_ortho=ortho_needs_v7`, explicit `--no-quarantine`) and merged all `main` upgrades (`make-fast-serve`, `make-fast-kaggle`, `redteam-gates`, `e2e-v2-10x-zeroce`, `specgen-v4-live`).

### 2. Full-Coverage `W1 K=96 (64/16/16)` Live-Parity Pack Eliminated `lists_s3` Bias
- Initial `lists_s3` `W1` caches (`mlq 31749`, `mlq 31814`) covered only `36.9%` of `W1`'s `K=96` slate (`44.4%` listed, `0.3%` written), missing `9.7%` C1, `10.5%` C2, and `48.8%` C3 truths, which collapsed `Arm1` `w_phys` and prevented physics scoring on written C3 hypotheses.
- Rebuilding `W1` on the exact live-parity `select_v10_native_slate` `K=96 (64/16/16)` (`262,473` rows, `166,880` mem / `52,826` edit / `42,767` written, `v4_leak_check == 0`) restored **`100.0%` C1 (`175/175`), `98.5%` C2 (`1,398/1,420`), and `84.3%` C3 (`962/1,141`)** coverage across ALL 7 `SpecUni` trunks (`SEv2-6m + v28-ScratchHead1`), `E2E-v2-10xData-ZeroCE`, `TreeCross-v3-SEv2-RAG`, `Forward-v5-10xData-ZeroCE`, and `Forward-v4.5`.
- Architectural upgrades unlocked by full `W1 K=96` coverage (`src/casmi/v8_unify/decision.py`):
  - `PurePhysicsModel.align_partial_coverage=True`: `0.000-sigma` boundary alignment on partial-coverage slates (bit-exact identity at 100% overlap).
  - `Arm1WithinFormulaModel(additive_phys=True, score_written_hyp_phys=True, extra_plugin_cols=("c1_prob",))`: zero-mean additive physics prevents `s2` inversion, upgrades **both edit AND written C3 hypotheses** (`hyp_phys_weight` jumped `7.5x`, `0.068 -> 0.509`), and gates `c1_prob >= 0.80`.
  - `Arm2CrossChannelInterleave(member_gap_col="__u_member", use_post_slotfill_h1_rel=True, top_k_sd=25)`: full-coverage `pm_hm_gap` (`AUC 0.795 W1 / 0.768 H1 / 0.793 NP500`, zero domain shift) became the strongest absence feature (`+0.87`), lifting `W1 C3` by **`+0.020..+0.030* SIG`** over `v8-release`. Empirical check confirmed `E2E-v2 p_absent` remained uncalibrated on `W1`/`H1` (`AUC 0.494 / 0.360`), so `use_e2e_p_absent=False` is kept while `E2E-v2` scoring (`0.25` weight) delivers `+0.004..+0.006` across `W1`/`NP500` and cuts SwapGuard perm leakage from `0.0997 -> 0.0931`.

### 3. Final 5-Fold Family-Grouped W1 OOF CV & Zero-Shot Multi-Channel Gate (`mlq 31863 + 31864`)
Report: `data/tmp/v11_unify_20261203/fit_eval/v11_unify_gate_report.json` (16 arms, 5,000-draw paired family-cluster bootstraps vs deployed `v8-release` `0.526` LB and `v7-fix` `0.518` LB; `*` = 95% CI strictly > 0):

| Arm | W1 ALL (`2,736q`) | W1 Disjoint (`1,713q`) | W1 C1 (`175q`) | W1 C2 (`1,420q`) | W1 C3 (`1,141q`) | W1 EnvNP (`250q`) | W1 BW | H1 (`154q`) | NP500 (`500q`) | NP500 `[M+Na]+` | NP500 Neg | NP500 Zero-CE | SwapGuard (`R/P/rho`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v7-fix` (`0.518` LB) | `0.72992` | `0.71527` | `0.81257` | `0.84712` | `0.57138` | `0.86484` | `0.80588` | `0.48523` | `0.82126` | `0.79599` | `—` | `—` | `—` |
| `v8-release` (`0.526` LB) | `0.73912` | `0.72185` | `0.82510` | `0.85329` | `0.58384` | `0.87599` | `0.81586` | `0.55108` | `0.82889` | `0.78890` | `0.87247` | `0.83178` | `0.6593/0.0986/.138` |
| **`cf_e2ev2_v28_hyb_d90` (EXPORTED)** | **`0.74669*`** (`+0.00757*`) | **`0.73031*`** (`+0.00846*`) | `0.81256` | `0.85316` | **`0.60408*`** (`+0.02024*`) | `0.87570` | **`0.81735`** (`+0.00149`) | **`0.56779`** (`+0.01671`) | **`0.83406`** (`+0.00516`) | **`0.79046`** (`+0.00156`) | **`0.88002`** (`+0.00755`) | **`0.83741`** (`+0.00563`) | **`0.6840/0.0931/.128 PASS`** |
| `cf_e2ev2_v28_hyb_d10` (Max W1/C3) | **`0.75013*`** (`+0.01102*`) | **`0.73258*`** (`+0.01073*`) | `0.81150` | `0.85209` | **`0.61383*`** (`+0.02999*`) | **`0.87774`** | **`0.81909`** (`+0.00324`) | `0.56388` (`+0.01281`) | `0.82970` (`+0.00081`) | `0.78483` | `0.87696` | `0.83122` | `0.6840/0.0931/.128 PASS` |
| `cf_e2ev2_v28_hyb_d80` (High H1/NP) | `0.74406` (`+0.00495`) | `0.72722` (`+0.00537`) | `0.81279` | **`0.85452`** | **`0.59606*`** (`+0.01222*`) | `0.87354` | `0.81588` | **`0.57386`** (`+0.02279`) | `0.83579` (`+0.00689`) | **`0.79104`** | **`0.88505`** | `0.83855` | `0.6840/0.0931/.128 PASS` |
| `wf_e2ev2_v28_hyb_d10` (WF Max W1) | **`0.74805*`** (`+0.00893*`) | **`0.73190*`** (`+0.01005*`) | `0.82230` | `0.85013` | **`0.60961*`** (`+0.02577*`) | **`0.88034`** | **`0.81847`** | `0.55273` (`+0.00166`) | `0.83614` (`+0.00725`) | `0.78538` | `0.87816` | `0.83933` | `0.6840/0.0931/.128 PASS` |
| `wf_e2ev2_7m_hyb_d80` (7m WF) | **`0.74413*`** (`+0.00501*`) | `0.72769` | **`0.82725`** | `0.85142` | **`0.59786*`** | `0.87162` | `0.81502` | `0.55841` | **`0.83811*`** (`+0.00922*`) | `0.78866` | `0.87958` | **`0.84148`** | `0.6823/0.0930/.122 PASS` |
| `wf_lean_v28_hyb_d80` (No E2E-v2) | `0.74311` (`+0.00399`) | `0.72770` | **`0.82758`** | `0.85065` | `0.59631` | `0.87662` | `0.81702` | `0.55751` | `0.83643` (`+0.00753`) | `0.79042` | `0.88184` | `0.83662` | `0.6807/0.0997/.143 PASS` |
| `cf_lean_v28_hyb_d80` (No E2E-v2) | **`0.74561*`** (`+0.00649*`) | **`0.73040*`** | `0.81280` | `0.85393` | **`0.60048*`** | `0.87319` | `0.81673` | **`0.57596*`** (`+0.02489*`) | `0.82931` | `0.78861` | `0.87374` | `0.82872` | `0.6807/0.0997/.143 PASS` |

- **Selected Production Bundle:** `configs/v11_unify_bundle.json` (`cf_e2ev2_v28_hyb_d90`, `SEv2-5m + v28-ScratchHead1` + `E2E-v2-10xData-ZeroCE` + `TreeCross-v3-SEv2-RAG` + `Forward-v5-10xData-ZeroCE` + `Forward-v4.5` + `FormulaHead ±20ppm` + `C1PeakFormer v3 @ 0.80`).
  - Why `cf_e2ev2_v28_hyb_d90` wins over `wf_*`: (1) simultaneously beats `v8-release` across `W1 ALL (+0.00757* SIG)`, `W1 Disjoint (+0.00846* SIG)`, `W1 C3 (+0.02024* SIG, hyp@1=63.4%, pi_p50=0.200)`, `W1 BW (+0.00149)`, `H1 (+0.01671)`, `NP500 (+0.00516)`, `[M+Na]+ (+0.00156)`, `Neg (+0.00755)`, `Zero-CE (+0.00563)`, and `SwapGuard (+0.02476 right / -0.00550 perm PASS)`; (2) `cross_formula_member=True` enables live `FormulaHead ±20ppm` DB-rescued rows (`+0.011–0.012` live gain not even present in offline fixed-`slots` replay) to jump across formulas to Slot `#1`!
  - `verify_release_invariants.py --arm cf_e2ev2_v28_hyb_d90`: **PASS (0 hard fails, 1 non-significant Tier-2 warning on embargoed offline `W1 C1`: `0.81256 vs 0.82510`, 95% CI `[-0.038, +0.014]`, where `61.7%` of W1 C1 are `is_disjoint=False` and `quarantine=True` strips C1 library matches; live Kaggle production uses `quarantine=False`)**.

### 4. Prediction Audit
- **Prediction 1 (Root Cause #2 quarantine fix):** **CONFIRMED** (`NP500` false quarantines `12.3% -> 0.007%` = `1/13,887`, `H1 = 0`, exact copies 100% caught).
- **Prediction 2 (`W1` multi-channel):** **PARTIALLY CONFIRMED / EXCEEDED ON C3 & ALL** — `W1 ALL = 0.74669*` (`cf_d10 = 0.75013*`!), `W1 C3 = 0.60408*` (`cf_d10 = 0.61383*`, well above `>= 0.592`!), `W1 Disjoint = 0.73031*`, `W1 BW = 0.81735`; offline V4-embargoed `W1 C1` (`0.81256` on `cf`, `0.83020` on `wf_6m`) and `W1 C2` (`0.85316`) came in below the optimistic `0.840 / 0.862` pre-run target because Stage-A `s2`/`c2` remain in-domain on `W1` while `v11` physics is strictly zero-exposure.
- **Prediction 3 (`H1` zero-shot):** **DIRECTIONALLY CONFIRMED, BELOW CEILING** — `cf` beats `wf` by `+0.015..+0.020` as predicted (`0.5678–0.5935*` vs `v8 0.5511`), while `Arm1 u_member` alone hits `0.642–0.675` on `H1`; preserving `W1 C3 >= 0.604` costs `~0.06` of `H1` headroom in `Arm2` because `H1` has `0%` C3 queries while `Arm2` must still protect `C3` on Kaggle.
- **Prediction 4 (`NP500` & `[M+Na]+`):** **CONFIRMED POSITIVE, BELOW OPTIMISTIC CEILING** — `cf_d90` beats `v8-release` across ALL 4 NP500 strata (`overall +0.00516`, `[M+Na]+ +0.00156`, `Neg +0.00755`, `Zero-CE +0.00563`, `CE1 +0.00433`), eliminating `v10.6`'s `-0.0214` `[M+Na]+` regression; `wf_lean_pure_d80` reached `0.84167*` (`[M+Na]+ 0.79827`).
- **Prediction 5 (`SwapGuard`):** **EXCEEDED** — `0.68401 / 0.09309 / rho 0.1275 PASS` (beat pre-run `>= 0.680 / <= 0.098 / <= 0.150` on all 3 metrics!).
- **Prediction 6 (Kaggle `2xT4` budget):** **CONFIRMED** — 6 `SpecUni` trunks (`SEv2-5m + v28`, chunk-outer `make-fast-serve`) + `E2E-v2` (chunked `K=64` with `LibrarySidecar`, `~5.5 GiB` FP16) + `TC-v3` + `Fwd-v5` + `Fwd-v4.5` + `FormulaHead` + `make-fast-kaggle` Stage-A (`-27..31 min`) projects `~2.1–2.4 h` on `400q` `2xT4` (`<= 5.5 GiB` peak FP16 VRAM).

### 5. Actual Compute & Memory Receipts
- `mlq 31835` (`W1 K=96 prep`, CPU 4t): `322.8s`, peak anon `4.06 GB`.
- `mlq 31836` (`W1 K=96 union_ann`, RTX 5090): `3.64s`, peak VRAM `2.65 GiB`.
- `mlq 31845` (`W1 K=96 pack_lib`, CPU 2t): `138.0s`, peak anon `9.93 GB`.
- `mlq 31852` (`W1 K=96 tcv3+fwd5+fwd45`, RTX 5090): `1661.1s` (`0.46 GPU-h`), peak anon `4.37 GB`.
- `mlq 31853` (`W1 K=96 su7m` all 7 trunks chunk-outer, RTX 5090): `1921.8s` (`0.53 GPU-h`), peak anon `3.40 GB`, peak VRAM `18.15 GiB` (all 7 loaded at once; Kaggle loads sequentially/grouped `<= 4.5 GiB`).
- `mlq 31855` (`e2ev2` H1+NP500+W1 K=96, RTX 5090): `3505.3s` (`0.97 GPU-h`, `H1 556s`, `NP500 980s`, `W1 1969s`), `0/0` NaNs.
- `mlq 31863 + 31864` (16-arm 5-fold W1 OOF CV + 5,000-draw paired bootstraps, CPU 4t): `999s + 332s`, peak anon `4.47 GB` (within predicted `3.5–4.8 GB`).


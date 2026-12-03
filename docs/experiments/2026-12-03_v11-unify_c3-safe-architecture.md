---
date: 2026-12-03
line: v11-unify
arm: c3-safe-architecture
status: running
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
result: unknown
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

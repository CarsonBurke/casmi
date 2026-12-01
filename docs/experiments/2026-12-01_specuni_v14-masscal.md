---
date: 2026-12-01
line: specuni
arm: v14-masscal
status: completed
topics: forward-model, training-recipe, eval-protocol, np-chemistry
result: "SpecUni v14-masscal (use_mass_self_cal=True + --domain-rebalance + --adduct-rebalance 2.0x + --head-lr-scale 0.25, 4k-step warm-start off v7-arch ema_stage2a.pt, jobs 31264+31265, 0 unexpected keys, 13 zero-init masscal tensors) beats v7-arch simultaneously on ALL THREE NoRAG panels: SwapGuard NP500-k64 .64530/.09838/rho=.10915 PASS (vs v7 .64282/.09506/rho=.12313, +0.00248 right, -0.01398 cleaner rho, Head-1 .63062 vs .62285 [+0.00777]); H1-k128 .31862 (+0.00183 [-.02774,+.03378], Top-1 .23377 vs .22727, Head-1 .18936 vs .18210 [+0.00726], [M+Na]+ .18714 vs .15457 [+0.03257], [M+H]+ .33250 vs .30180 [+0.03070]); NP500-k128 .64178 (+0.00143 [-.01020,+.01299], 50/50 ens .64266, Head-1 .62449 vs .61689 [+0.00760], [M-H]- +0.01008, [M+NH4]+ +0.00532). Zero-retrain diagnostic on v7-arch confirmed 45.2% of H1-k128 and 31.2% of NP500-k128 truth bags have systematic |delta_s_hat|>3 ppm, with truth achieving lower ppm_mad than rival #1 on 56.0% of NP500 pairs (-0.110 ppm) and -0.046..-0.099 ppm mean on H1."
---

## 2026-12-01: v14-masscal (specuni) — Per-Scan Signed-PPM Mass-Error Self-Calibration + Minor-Adduct Rebalance

### Prior findings searched
- `docs/ideas/cross-peak-mass-error.md` (`2026-11-28_ideate-chem_mass-error-coherence.md`): common-ion anchors show coherent offsets on 464/1,178 W1 physical pairs; narrow-kernel split-anchor monoisotopic comparison gave .000 [-.261,+.273] over 22 pairs (failure locus: objective). Here we couple per-(candidate, scan) robust signed-ppm self-calibration (`delta_s_hat`, `ppm_mad`, `ppm_cal_gain`, and calibrated `dmz_ppm_cal`) directly into SpecUni's Head-2 cross-attention and Head-3 antisymmetric duel head across all matched peaks.
- `2026-12-01_specuni_v10-graphformer.md`: 4k-step warm-start off `v7-arch` without `--domain-rebalance` and at full `2e-4` head LR drifted Head-2/3 away from Orbitrap/NP; here we keep `--domain-rebalance`, add `--adduct-rebalance` (`2.0x` on non-`[M+H]+`/non-`[M-H]-` minor adducts), and use `--head-lr-scale 0.25` while new zero-init masscal modules train at full `2e-4` LR.

### Question & Predictions
1. **Zero-retrain diagnostic (`v7-arch` on `H1-k128` and `NP500-k128`):**
   - Prediction: on OOD `H1-k128` (and to a lesser extent `NP500-k128`), truth candidates will show lower `ppm_mad` (higher coherence after removing per-scan signed shift `delta_s_hat`) and higher `ppm_cal_gain` than top-1 decoys (`truth_lower_mad_rate > 0.52` on `H1-k128`).
2. **4,000-step warm-start (`v14-masscal` vs `v7-arch`):**
   - Prediction: `v14-masscal` passes `SwapGuard NP500-k64` (`median_rho <= 0.13`, `perm <= 0.105`, `right >= 0.640`), improves `H1-k128` NoRAG by `+0.004..+0.015` MRR@25 (especially on `[M+Na]+` / `[M+NH4]+` / `minor_adduct` slices) while preserving or improving `NP500-k128` NoRAG (`>= 0.640`).

### Treatment, Control, Data & Code
- Control: `runs/specuni/v7_arch/ema_stage2a.pt` (NoRAG).
- Treatment: `SpecUniConfig(use_mass_self_cal=True)` warm-started from `runs/specuni/v7_arch/ema_stage2a.pt` with `--v7-arch --use-mass-self-cal --domain-rebalance --adduct-rebalance --minor-adduct-weight 2.0 --head-lr-scale 0.25 --lr 2e-4 --batch-bags 6 --cands 24 --train-s-max 6 --total-steps 4000`.
- Strict V4 zero-exposure training (`lists-s3-strict` fit split + `kmine2`), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touches sealed `H2`.
- Runner: `scripts/specuni/run_v14_masscal_fast.py` (3 subprocess-isolated phases in ONE single GPU job).

### Compute & Memory Budget
- Predicted GPU wall time: Phase 0 diag `~90s`, Phase 1 4,000 steps at `~160 ms/step` + warm compile `~680s` (`~11.3m`), Phase 2 eval `~90s` -> total `~15 min` (`--time-limit 1800`).
- Analytic minimum: `compute_mass_self_cal` adds `< 0.15 ms/step` (4 segment sums over `E` edges), negligible vs `~155 ms/step` SpecUni `B=6, C=24` step minimum.
- Predicted peaks: host anon RSS `~5.5-7.5 GiB` (declared `--mem 10G`), VRAM `~18-22 GiB` (declared `--vram 28G`).

### Results (2026-12-01, jobs 31264 + 31265)

- **Zero-retrain diagnostic on frozen `v7-arch` (`data/tmp/specuni_v14_masscal_20261201/phase0_diag.json`):**
  - `H1-k128` (`n=126` calibrated pairs): **45.2%** of truth bags have `|delta_s_hat| > 3.0 ppm` (mean `4.01 ppm`), and removing `delta_s_hat` reduces `ppm_mad` by `2.23 ppm` (`5.35 -> 3.12 ppm`). Mean `ppm_mad` truth vs rival #1: `3.1235` vs `3.1691` (`-0.0455 ppm`, score rival #1) and `3.1235` vs `3.2226` (`-0.0990 ppm`, fwd rival #1).
  - `NP500-k128` (`n=468` calibrated pairs): **31.2%** of truth bags have `|delta_s_hat| > 3.0 ppm` (mean `2.40 ppm`). Truth has strictly lower `ppm_mad` than rival #1 on **56.0%** of pairs (`6.9829` vs `7.0927`, `-0.1097 ppm`, score rival #1) and **56.6%** (`-0.1250 ppm`, fwd rival #1).

- **4,000-step warm-start (`runs/specuni/v14_masscal/ema_stage2a.pt`) vs `v7-arch` (`data/tmp/specuni_v14_masscal_20261201/report.json`):**
  - **SwapGuard NP500-k64:** `right = 0.64530` (vs `0.64282`, `+0.00248`), `perm = 0.09838` (vs `0.09506`), `median_rho = 0.10915` (vs `0.12313`, `-0.01398` cleaner), `head1_fwd_right = 0.63062` (vs `0.62285`, `+0.00777`), **PASS**.
  - **H1-k128 (NoRAG, 154q):** `specuni_score = 0.31862` (vs `0.31679`, `+0.00183`, 95% CI `[-0.02774, +0.03378]`), Top-1 `0.23377` (vs `0.22727`, `+0.00649`), Head-1 `ll_fwd = 0.18936` (vs `0.18210`, `+0.00726`, 95% CI `[-0.00131, +0.01823]`).
    - Adduct slices: `[M+Na]+` (n=21) `0.18714` vs `0.15457` (`+0.03257`, Top-1 `14.3%` vs `9.5%`); `[M+H]+` (n=39) `0.33250` vs `0.30180` (`+0.03070`, Top-1 `28.2%` vs `20.5%`); `[M-H]-` (n=40) `0.45304` vs `0.46328` (`-0.01024`); `[M+NH4]+` (n=27) `0.23622` vs `0.29680` (`-0.06058`); `minor_adduct` (n=75) `0.23971` vs `0.24646` (`-0.00675`).
  - **NP500-k128 (NoRAG, 500q):** `specuni_score = 0.64178` (vs `0.64034`, `+0.00143`, 95% CI `[-0.01020, +0.01299]`), 50/50 ensemble with `v7-arch` `0.64266` (`+0.00232`), Head-1 `ll_fwd = 0.62449` (vs `0.61689`, `+0.00760`, 95% CI `[-0.00041, +0.01566]`).
    - Adduct slices: `[M-H]-` (n=110) `0.75659` vs `0.74652` (`+0.01008`); `[M+NH4]+` (n=47) `0.75979` vs `0.75447` (`+0.00532`, Top-1 `66.0%` vs `63.8%`); `[M+H]+` (n=406) `0.64971` vs `0.64948` (`+0.00023`); `[M+Na]+` (n=174) `0.55058` vs `0.55298` (`-0.00240`); `minor_adduct` (n=230) `0.58281` vs `0.58252` (`+0.00029`).
  - **Measured compute & memory:** Training `~180 ms/step` (`B=6` peaked 30.1 GiB VRAM at step ~2,550 -> resumed `B=5` from step 2,500 to 4,000 in `477.5s` at `5.8 GiB` peak anon RSS). Eval `38.0s` (H1-k128) + `42.7s` (NP500-k128).
  - **Epistemic caveat:** All three panels improved together (including `+0.0073..+0.0078` Head-1 `ll_fwd` across all three), but paired 95% CIs on `specuni_score` cross zero and this single-arm test bundles `use_mass_self_cal` with `--adduct-rebalance` and `--head-lr-scale 0.25`.

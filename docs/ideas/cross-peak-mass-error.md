---
idea: cross-peak-mass-error
title: Use independently anchored mass error to resolve fragment assignments
status: open
since: 2026-11-28
pitch: condition all product-ion assignments on one scan calibration constrained by independent ions, then use held products to compare physical paths
topics: forward-model, np-chemistry, eval-protocol
---

# Use independently anchored mass error to resolve fragment assignments

## Claim

A measured spectrum contains a common calibration state that couples all product-ion masses. Infer that state from independent shared ions or lock masses, then ask whether each candidate can jointly explain the held ions without moving the calibration to suit itself. This transfers across scaffolds, separates nearly isobaric product hypotheses, and prevents a permissive fragment vocabulary from winning by independent loose matches. Couple continuous mass residuals to charge and reaction paths in a spectrum likelihood.

## Attempts

### 2026-11-28: split-anchor monoisotopic comparison

Common-ion anchors show coherent offsets on 464/1,178 W1
physical pairs. Correcting the shared shift produces zero
truth-directed sign changes on the signed native loss rosters.
NP500 right-versus-signed-wrong gain is .000 [−.261,+.273]
over the 22 jointly calibrated physical owners, and reversing
the correction performs at least as well. The result bounds
this specific narrow-kernel margin. [Assay](../experiments/2026-11-28_ideate-chem_mass-error-coherence.md)

Failure locus: objective


### 2026-12-01: SpecUni v14-masscal per-(candidate, scan) signed-ppm self-calibration

Implemented flag-gated `use_mass_self_cal` (`compute_mass_self_cal` in `src/casmi/specuni/model.py`) computing detached per-(candidate, scan) intensity-and-probability-weighted signed shift `delta_s_hat`, calibrated per-peak residual `dmz_ppm_cal`, coherence `ppm_mad`, and `ppm_cal_gain`, injected via zero-init residual projections into Head-2 peak/bag features and Head-3 `SpecUniDuelHead` obs/scan features. Zero-retrain diagnostic on `v7-arch` showed 45.2% of `H1-k128` and 31.2% of `NP500-k128` truth bags have `|delta_s_hat| > 3 ppm`, with truth beating rival #1 on `ppm_mad` on 56.0% of NP500 pairs (`-0.110 ppm`) and `-0.046..-0.099 ppm` mean on H1. A 4,000-step warm-start off `v7-arch` (`--domain-rebalance --adduct-rebalance --head-lr-scale 0.25`) improved all three NoRAG panels simultaneously: SwapGuard NP500-k64 `.64530/.09838/rho=.10915` PASS (`+0.00248` right, `-0.01398` rho), H1-k128 `.31862` (`+0.00183 [-.02774,+.03378]`, Head-1 `+0.00726`), NP500-k128 `.64178` (`+0.00143 [-.01020,+.01299]`, 50/50 ens `.64266`, Head-1 `+0.00760`). [Record](../experiments/2026-12-01_specuni_v14-masscal.md)

Failure locus: none (positive signal across all 3 panels; paired CIs cross zero; bundled with adduct-rebalance warm-start)


### 2026-12-03: Zero-training candidate-independent per-scan sub-ppm coherence on `v11`/`v12` Top-8 finalists

[Record](../experiments/2026-12-03_physics_ionize-and-ppm-coherence.md). Evaluated zero-training per-scan calibration shift `delta_scan` (candidate-independent consensus `delta_cons`, MS1 precursor lock-mass `delta_prec`, diagnostic `delta_self`, `0 ppm` raw control, and `-delta_scan` sign-reversed placebo) on `v11`/`v12` Top-8 finalists (`same-formula` and `overall`) across `W1 EnvNP`, `W1 C2/C3 timsTOF`, `H1`, `NP500`, and `SwapGuard`:
- Per-scan systematic calibration drift is large and real: `70.6%` of `W1` (`n=5,517`), `51.8%` of `H1` (`n=1,531`), and `72.9%` of `NP500` (`n=2,127`) scans have `|delta_cons| > 1.5 ppm`; subtracting `delta_cons` slashes product MAD by `68.8%` on `W1` (`3.480 -> 1.085 ppm`), `50.1%` on `H1`, `48.7%` on `NP500`, with MS1-MS2 `delta_prec` vs `delta_cons` Spearman `r = +0.5537` (`W1`) and `+0.3627` (`H1`).
- On heteroatom-rich OOD panels, calibrated dispersion `s_mad_cons` beats both raw `0 ppm` and `-delta_scan` placebo (`NP500` Overall Top-8 AUC `0.5546` vs `0.5136` raw / `0.4943` flip, `miss_vs_r1 = 16/22 (0.727)`, SwapGuard `fused_0p05` `0.68326 / 0.09865 / rho=0.1161 PASS`; `H1` `0.5364` vs `0.5033` raw / `0.5173` flip).
- However, on CHO-rich `W1 EnvNP` (`s_mad_cons = 0.5000`, `s_ll_cons = 0.4485 < 0.50`), pure CHO subformulas lack `1–15 ppm` near-isobars (`CH4` vs `O` = `36.4 mDa`) and unweighted `k<=3` graph-cut combs favor permissive branched decoys over fused NPs. On `W1` misses, `-delta_scan` flip (`0.577`) beat `+delta_scan` (`0.551`), and Top-8 reranking gave null/negative paired lifts on both `v11` (`W1 OOF -0.00030..-0.00096`) and `v12` (`W1 OOF -0.00075..+0.00000`, `EnvNP -0.00400..+0.00000`). Confirms `delta_scan` belongs inside learned peak-probability scorers (`SpecUni` `compute_mass_self_cal`), not unweighted post-hoc fragment combs.

Failure locus: objective (unweighted `k<=3` graph-cut mass comb on CHO-rich spectra lacks `1–15 ppm` near-isobars and rewards permissive branched decoys).

### 2026-12-12: Independent anchors for between-formula scoring

[Charge calibration](../experiments/2026-12-12_discovery_charge-calibration.md) tests recurring products and exact losses as anchors before chemical ranking instead of recalibrating a frozen set of graph cuts.

Failure locus: pending

### 2026-12-12: Cross-formula measurements and sign control

[39760 and 39765](../experiments/2026-12-12_discovery_charge-calibration.md) measured 1.811→1.771 ppm median absolute precursor error on 1,297 historical timsTOF scans with recurring drift correction, versus 1.547 ppm from a small CHNO mass grid. On 109 heavy historical scans .087→.659 ppm. These are discrepancies to the nominal declared precursor. An ion inferred from the query formula during public data curation can be immune to measured product drift.

Failure locus: inputs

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

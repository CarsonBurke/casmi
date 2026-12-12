---
date: 2026-12-12
line: discovery
arm: yield-reader
status: completed
result: "39313–14 combined .743288 supplied (+.004827 [.002445,.007208]), joint .779269. 39338–39 upstream .720473 (+.00241 [−.00657,.01139]), history .47895 (−.00225 [−.01601,.01151]), heavier cross-formula errors persist."
topics: architecture, inverse, training-recipe, dev-panels
code: src/casmi/inverse/yield_reader.py, scripts/discovery/yield_reader_fit.py
scratch: data/tmp/discovery_yield_reader_20261212/
---

## 2026-12-12 · Unknown fraction of observable ions

Search for conditional rate exposure, repeat scans, calibrated drift and fragment detectability found [K2](2026-12-12_discovery_path-reader.md) overcharges high-cut historical answers, [39167](2026-12-12_discovery_cleavage-peer-shift.md) confounding in empirical rare-ion assignment, [ion measurements](../reports/opt-ions-2026-12-12.md) and [39036](2026-12-12_discovery_context-spectra.md) on exact aliases. [39213–14](2026-12-12_discovery_observed-path.md) heavier subgroup .53955→.49735 with independent K2 despite +.02162 all-upstream RR. [Marginal yield](../ideas/marginal-ion-yield.md) asks how much of this is mistaking additional chemical possibilities for additional detectable products.

For a graph with total route rate R and event response M_i, learn the effective odds alpha times R that an observed peak is explained. Conditional evidence is the sum of reliability times log(1 + alpha M_i) minus the same weights times log(1 + alpha R). Learn alpha over a latent distribution per acquisition bundle with an explicit response to total opportunity. Integrate the complete weighted likelihood over the latent, sharing it across peaks. Add a measured-neighbor channel carrying repeated fragments, repeated losses, isotope and complementary mass consistency. Cross these two interventions from initialization on independent 39151 conditions. Erase conditional information at inference too. Same four passes, 70,902 FIT, supervised order within real reached lists, no archive labels or side-channel catalogue markers, native independent K2 as the decision comparator.

Predict supplied independent .73846 → .744 yield, .743 repeat and .750 both, joint with public offsets .785 (18,038). Historical mixed independent .26994 → .282 both, joint .555. Upstream real products .71807 → .732 and historical .48120 → .500. Primary comparison combined vs independent on all 18,038, separate simultaneous family intervals on raw policy and history. Expect greatest transfer on 79 heavy historical +.04 and weaker penalty at above-median cut counts. Concern the integrated likelihood is a discriminative objective with a learned mark response, so a shared latent could become a proxy for structural identity. Do not open private panels.

Fixtures + planning .008 CPU-h floor .002, 1 GiB anonymous vs .45 framework. Profile current real 128 x 128, then full fits. Causal performance target 3.57ms measured forward + two similar adjoints per batch (~24s per full arm), minimum 10s verified upload and 15 GiB device table and live tensors. Expect profile 34–59 GPU-s, full 140–225s depending on gather backward, 2.5 GiB anonymous vs 1.52 minimum, 9 mapped and 19 device. Issuance 19–32s, 5 GiB host/9 device vs 12s and 1.4 anonymous/5.5 device for 39183, separate actual deployments 14s. Paired inference .014 CPU-h vs .004 and .7 GiB for metric and family replicates, expect 3.3 GiB mapped. Record updates before launch.

### 2026-12-12 · Profile and opportunity attribution

39257 checked activation and numerical integrals. 39285 passed all 32 including the signed comparison interface and fitted and erased decisions. The reference is the exact 39151 independent state loaded only at issuance. 39288 real profile with the [fused adjoint](2026-12-12_discovery_path-throughput.md) used .239/.223/.239s per 48 warm batches, 19.17s verified upload and physical preparation, 21.9s worker, 15.01 GiB allocated and 17.96 reserved, 1.45 anonymous and 8.10 mapped. Full training prediction ~32.4 GPU-s plus 25s for verification, capture and issuance, 86s bound under 50% variation. The earlier unoptimized model required 176.6 GPU-s for two fits. Cross-formula pricing is a plausible alternate explanation for the heavy losses, so retain the distinction between fixed and inferred compositions.

### 2026-12-12 · Learned compensation helps the narrow question

39293 fit 6a22030c, 54.16s worker, 57.38 CPU-s, 1.91 GiB anonymous. Final epoch NLL 1.0626, 1.0441 and 1.0274 for latent, repeat and combined. 39307 sealed 9ab0dbb3 and 2ac835c8 with 5.65 GiB device reserved, 1.52 anonymous and 4.78 mapped. [39313–14](2026-12-12_discovery_yield-grade.md) supplied .740617 latent, .741944 repeat, .743288 combined vs .738461. Joint .779269 (+.003466 [.001116,.005816]). Removing learned yield after training cost .007013 and removing repeats .009621, exceeding their incremental value after refit. Historical transfer .267650 (−.002292 [−.015745,.011161]), joint .537383 (+.002243 [−.009879,.014364]). 39349–50 verified the original independent reader exactly reproduces top 25, ranks and decisions on both roles. Nondeterministic reductions move some logits by up to .00941 across identical executions, with 6 and 3 adjacent swaps after rank 25 on the receiver and 0 and 1 on history.

[39322, 39338–39](2026-12-12_discovery_observed-yield.md) confirmed raw comparator prices bitwise. Products combined .720473/.478952, repeat .719207/.487240 vs .718066/.481198. Upstream formula NLL .1437→.1186 and structure .8146→.7929 combined. Heavy historical ordering conditional on the formula .64109→.64240 and NLL 1.8209→1.6594, but formula NLL 1.6695→2.2478. All heavy RR .49735→.48091, contrary to expectation. Relative cut corrections do not solve generalization beyond the training composition. Fit on the real decision with competing formulas. Keep independent for the deployment test.

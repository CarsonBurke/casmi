---
date: 2026-11-24
line: spec2fp
arm: v2-held-gates
status: completed
topics: inverse, eval-protocol, shortcut-leakage, dev-panels
code: scripts/spec2fp/score.py
result: Promotion fails. H1 standalone .0194 and fixed fusion +.0479 [.0091, .0903]; np500 .2141 and fusion +.0016, permutation rho .471, association loss .0124, mass-scramble loss .0537; W1 union-128 −8 truths.
---

## 2026-11-24: v2-held-gates (spec2fp)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Frozen v2 gates

Follow the [v2 reader prediction](2026-11-24_spec2fp_v2-shared-reader.md) and prior [v1 held protocol](2026-11-24_spec2fp_held-ranking-gates.md). Evaluate the final fixed-budget checkpoint and its internally calibrated logits. Report weighted log-ratio and marginal prior-standardized projection separately. The latter removes the null mean and scales by its independent bit variance plus one. It preserves exact-formula order and can change cross-formula rank. Report H1 offset, negative null projection mean and their difference on one row per query and exact formula. v1 and v2 run the same physical association control. The v2 mass control holds batch identity, query formula, coarsened m/z distribution, weights and acquisition metadata and perturbs m/z before reannotation.

Keep the same H1, np500, W1 and clean-z score rosters, fusion rule, 128-key nomination and bootstrap. Use a single GPU job after the final fit, so setup and compile are amortized across panels. The gap from ~.234 np500 and ~.024 H1 in v1, continuous spectrum and association permutation checks, and the original promotion thresholds are the deciding reads. Do not choose any fusion weight from outer panels.

**Compute forecast.** There are 3,593,121 candidates across the four panels and about 71k encoder blocks including internal calibration and the np500 controls. Using v1 inner profile/prep and v2 fit scaling, the useful GPU floor is about 3 GPU-s for projection and encoding, with 5–22 GPU-s expected. Device allocation floor is 1.91 GiB candidate bank, around 0.20 GiB model and fused projection/evidence buffers, and the allocator/capture remnants measured in v1's 4.4 GiB scoring process. Forecast 4.7–5.2 GiB process peak, host 1.8–2.6 GiB anon with ~.9 GiB floor. Declare 6.6 GiB VRAM, 3.4 GiB host, three CPUs, priority 2 and 135 s lease. Read scores on four CPUs with 5 GiB cap and 100 s attempt. V1 reporting used 36 CPU-s and 1.78 GiB peak anon, so expect 35–65 CPU-s and 1.6–2.5 GiB anon for the same tables plus added diagnostics.

The CPU report will also attach the sealed v1 score files with exact matching physical candidate rows and pack receipts. Report paired v2-minus-v1 MRR intervals on the same groups. This adds only the existing score reads and grouped rank counts under the registered report budget.

## 2026-11-24 · Calibrated scoring

The 766 internal selection identities chose .70 for the prior and .20 for the spectral residual, the lower boundary of the registered spectral grid. Internal weighted bit BCE is .15187 for the calibrated prior and .14029 for the calibrated posterior, compared with .15782 and .18900 before calibration. Job 25156 scored all 3,593,121 candidates and the four np500 evidence arms in one 21 s lease. It peaked at 2.35 GiB anon and 3.7 GiB process VRAM with 13% job-attributed GPU busy. The initial memory declaration was conservative. The host trace averaged 396 W and 89.5% whole-device activity under co-tenancy.

## 2026-11-24 · Paired held-out read

CPU job 25170 verified both score generations against the same physical rows and consumed 35.52 CPU-s and 1.97 GiB peak anon.

| Panel | v1 standalone MRR@25 | v2 standalone MRR@25 | v2 fixed fusion change vs frozen incumbent, paired 95% interval |
|---|---:|---:|---:|
| H1 full (154) | .02397 | .01940 | +.04789 [.00905, .09030] |
| H1 exact formula (154) | .05357 | .04729 | +.03688 [−.00437, .08143] |
| np500 (500) | .23408 | .21406 | +.00161 [−.01185, .01557] |
| np500 nearest rival ≥.6 (247) | .20083 | .18046 | +.00556 [−.01614, .02825] |
| np500 nearest rival ≥.8 (96) | .21854 | .21890 | −.01734 [−.04895, .01302] |
| W1 all (2,750) | .07061 | .06272 | +.01026 [.00382, .01714] |
| W1 NP non-member (97) | .10485 | .12863 | +.02984 [−.00553, .06450] |
| W1 pub non-member (603) | .08317 | .07639 | +.00749 [−.00638, .02137] |

Clean-z moves from .18298 to .19710, paired +.01411 [−.01073, .03787]. z_np moves from .27275 to .26450, −.00825 [−.06374, .04325]. W1 equal-cap SetRank nomination retains 2,099 of 2,750 truths against 2,107 for the old four-reader union, with 18 gained and 26 lost.

On np500, v2 right/permuted rho is .47083, and permutation reduces MRR from .21406 to .13450 (−.07956). The association shuffle leaves rho .96418 and MRR .20163, loss .01243 [.00239, .02258], below the required .05. The distinct 25 Da mass scramble gives rho .75311 and MRR .16040, loss .05366 [.03828, .07025]. This identifies sensitivity to fine m/z placement under retained coarse mass and intensity statistics. The stronger intervention changes subformula coverage so its reduction cannot isolate m/z from reannotation.

Across the 1,769 H1 query-formula hypotheses, the calibrated signed expected score under the prior moves from median −523.56 to −226.43. The v2 exact LLR median intercept is +184.72 and the negative null projection mean +408.97. The standardized diagnostic reaches .01587 on full H1 and matches the exact LLR on H1 exact-formula slates (.04729). Lower-magnitude null scores and conditioning to the exact formula leave the main standalone deficit. Both independent held chemistry predictions and the score architecture should be read with the measured calibration, whose spectral multiplier hit the lower grid boundary.

V2 improves H1 fixed fusion and W1 overall fixed fusion, with positive point estimates in both W1 non-member cells. It misses standalone gates, both preregistered association/permutation gates, the np500 near-isomer fusion gate and equal-cap nomination. The architecture, capacity, training population and losses changed together in this arm.

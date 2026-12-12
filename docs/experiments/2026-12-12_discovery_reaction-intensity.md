---
date: 2026-12-12
line: discovery
arm: reaction-intensity
status: completed
result: "41747 B4-internal quantitative transfer on N-bearing isomers. Identical activation 4217 pairs conditional strength .7075 SE .0071, homolog-blocked .7017. Both sides active 905 pairs uncensored ratio .6851."
topics: forward-model, inverse, library-matching
code: scripts/discovery/reaction_memory_intensity.py
scratch: data/tmp/discovery_reaction_memory_20261212/
---

## 2026-12-12 · Conditional side-strength transfer

Records find reaction-breadth points to [41735](2026-12-12_discovery_reaction-breadth.md). [Idea](../ideas/reaction-memory.md). Does the reaction library recognize where charge is retained quantitatively after both sides have already been detected? Use only 41735 internal anonymous B4 production training fields. Same component folds, no external FIT counts, no model release, scoring export, inference, comparison to protected or exposed inputs, evaluation or promotion.

Within unchanged 41735 measured isomer pair address and response arrays, require ≥2-fold side-ratio separation under base-peak-normalized maximum intensity, .01 floor. Compare cases where both owners have exactly the same active side pattern, particularly both active, to pairs where the masks differ. Estimate (i) log ratio of predicted side activation probabilities, (ii) mean log ratio of measured peak strengths including censoring, (iii) the same mean conditional on the active pattern. Shrink each mean with 12 votes from the preceding level, exposure then endpoints then radius one then radius two. The conditioned estimate is only comparable for equal-activation pairs. Derive donor weights with one vote per contributing owner-context as in 41724. Repeat after blocking all B4 donors whose formula differs only by CH₂ from the receiving formula. Read sign of observed difference vs predicted, half ties, formula-clustered SE. No use of donor exposure outside the anonymous training component. Query intensities can be confounded by scan conditions and competing routes.

Expect 500+ both-active changes on N-bearing, <12 on N-free ≥4 O. Predict quantitative read .54 to .64 on both-active changes vs .53 to .60 using direction, lower for one-sided detections. 3 CPUs 6 GiB 72s, .005 CPU-h and 2.7 GiB mapped RSS/1.65 anonymous vs 41724 10.8 CPU-s, 2.65 RSS/1.53 anonymous. Early release of physical scans after intensity extraction. Unit test 1 CPU 3 GiB 35s .002 CPU-h/.7 anonymous vs 41732 7s/.64. No GPU.

### 2026-12-12 · Quantitative strength survives fixed activation

41745 passed nine fixtures including split-fold moments. [41747](../../data/tmp/discovery_reaction_memory_20261212/intensity.json) 81a84c7e, 10.50 process CPU-s, 2.67 GiB mapped RSS/1.53 anonymous after releasing scans. Zero mismatch between all 392,696 original binary and intensity-derived activation observations. N-bearing comparisons below use paired measured contexts within a formula, same acquisition bins, same two side masses within .0002 Da, same excluded quarter, different local chemical contexts. Ratio change at least twofold. All donors B4 excluding the receiving quarter. Half ties.

| Response pattern | Site pairs | Formulas | Activation ratio | Mean log intensity ratio | Conditional mean | Conditional mean after homolog exclusion |
|---|---:|---:|---:|---:|---:|---:|
| Different | 8677 | 2287 | .6965 | .7888 | — | — |
| Identical | 4217 | 1603 | .5507 | .7014 | .7075 | .7017 |
| Both activate same single side | 3312 | 1413 | .5183 | .7059 | .7198 | .7139 |
| Both sides active in both isomers | 905 | 579 | .6696 | .6851 | .6624 | .6569 |

Conditional mean for identical responses .7075 formula SE .0071. Same single side .7198 SE .0080. Both active in both .6851 SE .0154 for the unconditional strength read, .6862 after homolog exclusion. Only one N-free oxygen-rich uncensored pair and nine same-side cases. Among single-side measurements the missing side is at the floor, so the comparison concerns the intensity of the active ion alone. The activation-ratio control can depend heavily on the wrong side's probability. Compare a control looking only at activation probability of the active side and log intensity versus proper residuals. Deployment-only training summary. Filtering on differing measured intensities does not identify performance in unselected competitions.

### 2026-12-12 · Prior to active-side probability control

At fixed single-side activation, compare previous conditional mean against predicted marginal probability of seeing that side and probability of exactly that single-side pattern, reversing the sign for heavy responses because the response above is always light/heavy. Read paired formula-clustered contrast. Assume marginal probability .62–.70. Reproduce 41747 denominator and means before this comparison. B4 only, no row exports, scores, inference, promotion or evaluation. 3 CPUs 6 GiB 61s .004 CPU-h and 2.7 GiB RSS/1.55 anonymous vs measured 41747 10.5 CPU-s and 2.67 RSS/1.53 anonymous.

### 2026-12-12 · Stronger activation control narrows the difference

[41753](../../data/tmp/discovery_reaction_memory_20261212/side.json) 7cdf68e8 via scripts/discovery/reaction_memory_side.py. 10.27 process CPU-s, 2.63 GiB RSS/1.50 anonymous. Reproduced .71981 for the conditional log response on 3,312 N-bearing same-side pairs in 1,413 formula clusters. The active side's marginal probability gives .67874, total activity probability .67255, single-side pattern probability .62560. Paired differences vs conditional are .04106 SE .00840, .04725 SE .00838, .09420 SE .00969. The evidence for a strength-specific signal is narrower than suggested by activation ratios, but remains. B4 internal production training only.

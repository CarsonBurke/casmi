---
date: 2026-12-12
line: discovery
arm: catalogue-strata
status: completed
result: "39728 signed FIT, 69,112 indexed. Stratifying eight positions over 31 leaders cuts median relative mass variance .05763→.00643. On the 11,551 broad arrays .56393→.06343, improved 98.54%."
topics: inverse, training-recipe, neural-ranker
code: scripts/discovery/catalogue_strata.py, tests/test_discovery_catalogue_strata.py
---

## 2026-12-12 · Can eight positions cover the first 31 independent rivals with lower mass variance?

Search for 39580, 39682 and stratified retrieval found the [signed complete FIT tape](2026-12-12_discovery_fit-structure-issue.md), [frozen-rival variance](2026-12-12_discovery_crossfit-mass.md) and [earlier chemically selected negatives](2026-12-11_discovery_isomer-hard-grade.md). The [head proposal](../ideas/crossfit-catalogue-mass.md) needs pressure on omitted close rivals. 39682 found a median .5639 relative variance on inventories with ≥10,000 eligible rivals after including eight leaders exactly. [39691](2026-12-12_discovery_catalogue-uncertainty-audit.md) shows the limits of correcting an omitted rare tie only after inclusion.

Use the same 39580 prices, FIT-only physical slots and target witnesses as 39682. Keep the target exact, remove every FIT positive from unmeasured alternatives, and count the 1,790 inventory misses without assigning them a fictitious target price. Production retains all training queries. The diagnostic measures the known 69,112 target prices only. No development or reserve data. Use 39682's group definitions, conditional overlap law and exact denominator moment functions. This uses a fixed score distribution and cannot establish generalization.

The baseline includes eight exact leaders. The fourth arm draws one alternative in each inclusive rank range 1, 2, 3–4, 5–7, 8–11, 12–16, 17–23, 24–31 with weight equal to that range's length. Start at an independent uniform offset per range, advance one cyclic position per pass. Exclude all 31 from the shared size-32 uniform draw, multiply the residual sum by M/k where M=N−31 and k is realized residual size. For N≤32 both arms enumerate all positions, zero variance. For N>32, k≥1. Population variance exists at k=1 even though an unbiased estimate of it from the observed sample variance does not.

Compute the exact variance of each mass estimate relative to the square of the full denominator. Add the independent range variances d times the sum of squared deviations within each width d. Verify the expected unnormalized masses agree, allowing a common numerical shift. Separately average 24 cyclic positions at fixed scores over the possible offsets to quantify head variance only. No independence assumption across epochs. Test small cases by literal draw and offset enumeration. Use the second-order −variance/2 approximation only to discuss the sign of log bias where relative uncertainty is small.

Predict median stratified relative variance ≤.10 in broad arrays and ≤.015 overall, smaller than eight exact leaders on ≥85% of broad arrays. Predict regressions among small arrays with sharp gaps within the first several strata. Eight positions read either way. CPU via cpujob one thread, fixtures 3 GiB 21s, 2–4 CPU-s, .85 GiB peak RSS vs 1.4s and .4 GiB import. Sweep 4 GiB 23s, estimated 5–11 CPU-s, 2.4 GiB peak RSS and .7 GiB anonymous vs 39682's 4.27s and 2.16 GiB for authenticating and reading 1.444 GB once. Under .005 CPU-h, zero GPU-s, no artifacts.

### 2026-12-12 · 39726 literal enumeration and 39728 complete signed FIT

39726 passed 19 combined [fixtures](../../tests/test_discovery_catalogue_strata.py), including exact enumeration of the independent cyclic offsets and uniform subsets, N=33, singleton and empty inventories. Elapsed 2.14 pytest seconds, .46 GB peak sampled anonymous. 39728 [read](../../scripts/discovery/catalogue_strata.py) the existing 39580 tape in one numerical pass, 5.143 CPU-s, 2.238 GiB RSS, .457 GiB peak sampled anonymous. No persistent data and zero GPU. Reproduced 39682's exact-eight baseline. Conditional expected residual sum equals its exhaustive sum for every overlap count, since k≥1 when a positive residual exists. Recombining range means and the exact expected tail differed from the exhaustive mass by at most 3.33e−16 of the denominator.

| Fixed FIT prices | Indexed | Median variance exact 8 | Stratified | Fraction >.1 exact 8 | Stratified | Improved | Worsened |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 69,112 | .057631 | .006434 | .4253 | .1271 | 62,231 | 5,831 |
| ≥10,000 unmeasured | 11,551 | .563928 | .063429 | .7602 | .4176 | 11,382 | 169 |
| <2,048 unmeasured | 27,600 | .007225 | .001882 | .1261 | 0 | 21,958 | 4,592 |
| Wrong leader | 44,527 | .123039 | .012912 | .5352 | .1730 | 40,478 | 3,517 |
| Paid | 57,141 | .032019 | .004034 | .3517 | .0813 | 50,400 | 5,692 |
| 33–64 unmeasured | 753 | .000029 | .000719 | 0 | 0 | 79 | 674 |

Every variance is relative to the square of the full denominator. Improvement requires a change larger than 1e−14. Exactly 1,048 indexed inventories are exhaustive, including 23 empty ones. All three aggregate predictions held. Regression on small arrays is concentrated where a 32-position draw already enumerates most of the residual. For 33–64 unmeasured rivals, the stratified mean .001847 includes .001845 from the ranked strata themselves. In broad arrays the reverse holds, mean .122758 includes .121555 from the residual alone.

Across indexed inventories the mean falls .244710→.039811. Of this .001286 arises from the ranked strata and .038525 from the residual. With 24 passes and frozen logits, averaging each cyclic head's mass shrinks its own mean relative variance to 2.87e−7. This does not model changes in optimizer parameters or covariance of the residual across passes. Log concavity biases the sampled log partition downward. The first nonzero term at small relative variance is approximately minus half that variance. A large fraction of broad arrays remain too dispersed for that term to establish a quantitative bias estimate. The diagnostic supports broader coverage at equal projection count and does not establish a score gain.

### 2026-12-12 · Exact interpretation of log bias

There is a non-asymptotic envelope even for broad arrays. Let X be the positive estimated denominator divided by the exhaustive denominator, so E X=1 and Var X=v. Choose a positive lower bound a<1. Both estimators include the target and two exact leaders when a residual exists, so their combined normalized mass suffices. Additional exact positions or weighted minima of sampled strata tighten a. Put b=1+v/(1−a) and p=v/(v+(1−a)²).

0 ≤ −E log X ≤ −p log a − (1−p) log b.

Concavity gives the lower bound. The quadratic through log at a and tangent to log at b lies below log on [a,∞), since the interpolation remainder has the sign of (x−a)(x−b)² times the positive third derivative. Its expectation is fixed by the first two moments, which are matched exactly by probabilities p and 1−p at a and b. This gives the upper bound and attains it for that two-point law. At fixed a the upper bound increases with v. A variance reduction tightens this guarantee for a common lower bound. It does not determine the actual bias difference between two nonidentical sampling distributions.

### 2026-12-12 · Pre-read numerical envelope

Evaluate the upper bound above on 39580's indexed FIT prices. Uniform has a lower bound from the measured target alone. Exact-eight adds all eight leaders. Stratified adds leaders one and two plus the minimum weight in each later stratum times that stratum's width. These bounds ignore residual draws' nonnegative contribution. Set the log gap exactly zero wherever N≤32. Preserve extreme log floors for cases where adding a very small target mass to the rest rounds to the rest alone. Report means and medians in nats per query. Predict median upper bounds ordering uniform > leaders > stratified, overall stratified median <.01 nats, broad <.08, and lower stratified bounds on at least 90% of broad arrays. This concerns guarantees on frozen FIT prices.

No per-owner products persisted from 39728. Repeat the signed single numerical pass for these additional moments. CPU via cpujob, 1 thread, fixtures 3 GiB and 18s, predict 2–4 CPU-s and .9 GiB RSS vs ~1.4s and .4 GiB import. Full 4 GiB and 17s, predict 5–10 CPU-s and 2.4 GiB RSS, .65 GiB sampled anonymous vs 39728's 5.14s, 2.24 GiB RSS. Below .005 CPU-h combined, zero GPU-s.

### 2026-12-12 · Bound measured on the fixed 39580 prices

39776 passed 25 combined fixtures, including 221,760 literal offset and omission combinations for N=33, equality for two-point distributions attaining the bound, and a target log fraction of −6,000. Elapsed 2.09 pytest seconds and .47 GB peak sampled anonymous. 39779 reproduced all 39728 variances and mass parity. Cost 5.166 CPU-s, 2.242 GiB peak RSS and .460 GiB sampled anonymous. The additional read produced no persistent data.

| FIT inventory | Mean upper bound uniform | Exact 8 | Stratified | Median upper bound uniform | Exact 8 | Stratified |
|---|---:|---:|---:|---:|---:|---:|
| All 69,112 indexed | 2.126874 | .101965 | .023428 | 1.531529 | .029065 | .003540 |
| ≥10,000 rivals | 3.093497 | .243998 | .067094 | 2.580970 | .178381 | .032229 |
| <2,048 rivals | 1.349531 | .023182 | .003552 | .812162 | .003871 | .001015 |
| Wrong leader | 3.082311 | .135222 | .031366 | 2.612377 | .062818 | .007308 |
| Paid | 1.477873 | .072851 | .015435 | 1.114977 | .015571 | .002171 |
| 33–64 rivals | .157411 | .000214 | .000976 | .045381 | .000016 | .000368 |

All predictions held. The stratified floor and variance jointly tighten the exact-eight upper bound on 62,149 indexed owners and 11,368 of 11,551 broad inventories. That guarantee weakens on 664 of the 753 nearly exhaustive inventories. These entries are upper bounds on downward log bias in nats per query, computed from a fixed model scored against a supplied formula. The comparison does not measure actual log bias, parameter gradients or RR@25.

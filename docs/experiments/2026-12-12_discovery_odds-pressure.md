---
date: 2026-12-12
line: discovery
arm: odds-pressure
status: completed
result: "40694 held FIT 4,355 reached. Reversed wrong-formula physical pressure 6.96/2.18 ppm nested/broad, zero target-margin harms. Rank amplifies close rows 1.218× CE but confident wrong leaders retain .318× CE (nested)."
topics: inverse, training-recipe, dev-panels
code: scripts/discovery/odds_pressure.py
scratch: data/tmp/discovery_odds_pressure_20261212/
---

## 2026-12-12 · Do posteriors and physical log likelihoods receive the same gradients?

Searches for posterior-award, odds-allocation, 40606, prephysical, formula intercept and physical gradients found [sharp absolute-space gradients](2026-12-12_discovery_withheld-ion.md), [the log-odds replacement](2026-12-12_discovery_odds-allocation.md), [the physical method](2026-12-12_discovery_conditional-innovation.md), [the family-separated predictions](2026-12-12_discovery_prospective-calibrated.md) and [the former frozen formula mass control](2026-12-12_discovery_observed-path-mass.md). No prior record located for signed gradients through the two-scale posterior partition.

The odds score is proper and its implicit gradient has the expected signs on final logits. The physical reader emits D underneath a separate composition correction. On one formula, let U be the weighted native contribution, P the signed prior including U, W=P+D−aU, V=P+D−bU and z=W+LSE(V)−LSE(W). If g is the loss gradient on z, the gradient on D is h=g+sum(g)·[softmax(V)−softmax(W)]. In a formula without the answer every g is nonnegative. Under CE so is h. Under odds utility it can be negative. For z=[0,0,−3], target 0, formulas [A,B,B], U=[0,8,0] and 40469 scales a=.55633 b=.38754, rank's last logit receives +.01347, its physical score −.00424. Prematurely counting every tiny negative could exaggerate the size of the problem.

Use [40593](2026-12-12_discovery_prospective-calibrated.md) broad and nested physical responses for the same 4,663 held FIT owners, using the verified fold-specific coefficient and signed original 128 positions. Combine the 2,419 calibration and 2,244 verification cells only for this sensitivity audit. No fitting. Report nested as the primary mechanism check and broad as a paired robustness read. The broad reader could have indirect prior contacts. The fixed stress response a=.56 b=.39 approximates published 40469 values and confers no untouched evaluation status. No raw evaluation, new GPU jobs, control runs, protected or test roles. Condition gradient statistics on reached owners and retain the missed count with zero ranking gradient.

Compare CE, rank, sharp, winner under the actual 30% CE / 70% normalized utility at these common logits. Primary nested rank share of the physical absolute-gradient budget that pushes candidates from wrong formulas up. Also report its fraction of wrong-formula gradient, owners with any such gradient exceeding .001, true-formula rivals, damage relative to the target direction, raw and scaled utility saturation vs CE, actual weights by effective support 1/sum(p²) and confident wrong top gaps ≥5. Provide approximate pointwise 95% family-cluster intervals for aggregates using ratio influence scores. Exclude trivial CE gradients below 1e−8 from per-owner ratios. The dynamic coupling disappears exactly at common a=b=.5 and under [prior normalization before physics](../ideas/prior-then-physics.md), which retains different scales but changes formula margins. Measure the latter change in scores, firsts, formula and total NLL as a frozen diagnostic. Neither alternative is trained.

Predict <1% of reached owners have rank wrong-formula reversals above .001, <.1% of total absolute gradient, possibly >1% conditional on wrong-formula pressure. Expect >15% of sharp-only directions and <15% of rank-only directions below 1% of CE, and mixed winner/sharp spend less than .4 of CE on the confidently wrong leader. If <.1% aggregate and no material target-leader harm, prioritize high-confidence errors and retention over retraining the formula intercept. No leaderboard interpretation.

CPU fixtures via cpujob one CPU 3 GiB 32s. Predict .003 CPU-h and 1.2 GiB RSS, .7 anonymous vs .45 and 2s for imports. FIT read via cpujob two CPUs 4 GiB 47s, forecast .005 CPU-h, 1.85 GiB RSS, .95 anonymous vs 40606 at 3.65 CPU-s, 1.50 GiB RSS and .57 anonymous. Read and verify existing evidence once, reuse one sorted support per row for all 25 cutoffs. Solve only two odds temperatures per setting since the winner uses rank's first derivative. Use safeguarded Newton on log leakage, removing the common exponential of the adjacent gap. At 4,663×2×2×25×128 this is under 60M carrier entries per full pass and one import/JIT. Retain one aggregate JSON. Compare derivatives with the signed implementation on adversarial fixtures and sampled held logits.

### 2026-12-12 · Fixtures

40685 stopped at compilation of a Numba boolean-to-float conversion, before data. Replaced the cast with a numeric indicator. 40686 passed 3/3 fixtures at .58 GiB sampled anonymous and 3.35s pytest. The independent [Newton solver](../../scripts/discovery/odds_pressure.py) agrees with the signed training and physical gradients on extreme scores, singleton rows, scattered padding and ties. The audit evaluates all losses at the two-scale stress logits. Tied and prior-first corrections have exactly zero derivative coupling by construction. Compute their frozen first-place and NLL changes without recomputing a second set of utility gradients. Use signed [40593 inputs](../../scripts/discovery/odds_pressure_audit.py) as preregistered.

### 2026-12-12 · 40694 held FIT evidence

[Signed aggregate](../../data/tmp/discovery_odds_pressure_20261212/pressure.json) efa31ea137a589176d2269533315634d61b962669a6d143554b28793a5aeb52a. 4,355 reached owners from 2,531 families, 308 missed. Both readers are the original 40593 physical fits. The fixed calibration exercise does not read the new odds-trained weights. Maximum absolute error against training autograd on the evenly spaced 12 rows per reader was 3.35e−14, including all 3 losses before and after physical calibration. Total 4.89 CPU-s, 1.436 GiB RSS, .676 GiB sampled anonymous. Reported 95% intervals are descriptive pointwise family-cluster linearizations with coefficients and logits fixed. In particular approximate intervals for rare nonnegative events can extend below zero.

**Wrong-formula reversals are real and small on this axis.** Under rank, wrong-formula physical gradients pointing up consume 6.96 parts per million of total absolute physical gradient in nested (SE 3.63 ppm), 2.18 ppm broad (SE .96 ppm). Relative to the net wrong-formula gradient alone, these are .149% [.047%,.252%] and .053% [.013%,.093%], both below the 1% concern. Just 3 and 1 owners exceed the .001 absolute threshold. Largest rank reversal .00151 and .00117. None exceed .01. Under CE the wrong-formula total is exactly zero to numerical precision. Sharp reaches 8.69/2.96 ppm. Same-formula rivals pointing up under rank consume 52.8/30.8 ppm, less than CE at 141.9/93.1 ppm. Only 18 nested and 13 broad misranked firsts even cross formulas on these particular FIT menus, while 1,352 and 1,171 lose to their own formula.

No candidate gains against the answer by more than 1e−8 under a direct unit negative physical-gradient step in either reader for CE, rank, sharp or winner. This is a local check in the coordinates of physical log likelihoods. Shared parameters or optimizer preconditioning could change that behavior. [Moving the correction before D](../ideas/prior-then-physics.md) eliminates derivative coupling exactly. On these retained targets it changes one nested first, a rescue, and no broad first. Formula NLL changes +.00018 [−.00033,.00070] and +.00007 [−.00029,.00042], with identical conditional drawing odds. A shared half scale also eliminates coupling, but changes within-formula odds. It changes 100 firsts on each reader, including 35/26 nested rescues/losses and 27/36 broad. No case here for prioritizing a rewrite of the scalar intercept.

| Gradient statistic on fixed posterior | Nested rank | Nested sharp | Nested winner | Broad rank | Broad sharp | Broad winner |
|---|---:|---:|---:|---:|---:|---:|
| Utility alone below 1% of CE | 7.84% | 31.22% | 8.28% | 10.17% | 35.15% | 10.31% |
| Utility alone p99 vs CE | 1.865 | 1.293 | 1.250 | 1.873 | 1.274 | 1.246 |
| Mixed absolute gradient vs CE | 1.076 | .695 | .863 | 1.084 | .712 | .886 |
| Effective support ≤1.1 | .537 | .352 | .436 | .498 | .329 | .433 |
| Effective support (1.1,2] | .828 | .538 | .763 | .847 | .567 | .793 |
| Effective support (2,5] | 1.099 | .734 | .910 | 1.117 | .757 | .937 |
| Effective support >5 | 1.292 | .781 | .889 | 1.319 | .798 | .902 |
| Close, absolute margin ≤1 | 1.218 | .907 | 1.037 | 1.207 | .909 | 1.035 |
| Wrong by ≥5, gradient on top decoy only | .318 | .300 | .316 | .338 | .300 | .338 |

The first two rows use per-owner L1 ratios on 4,299/4,248 owners with 1−P(answer)>1e−8. Other rows are ratios of summed L1 norms on final logits, except the last row which takes just the largest incorrect score's gradient. Rank saturation below 1% never occurs on a strict first-place loss. Sharp's apparently high saturation includes only 8 of 1,352 nested same-formula first losses and 6 of 18 across formulas. The earlier sharp-utility p99 ratio 6.75 from 39425 involved a different objective, reader and population, so scale comparisons are descriptive.

The clearer mechanism is redistribution of training weight. Rank increases total magnitude by 21.8% [20.4%,23.3%] near decision boundaries on 1,402 nested rows, and 29.2% [26.1%,32.3%] on 499 diffuse rows. For 55 confident errors the strongest wrong alternative receives only .318 [.312,.324] of CE pressure. On the 27 broad confident errors it receives .338 [.324,.353]. Even if near-boundary order improves, examine the direction of hard-error recovery. Keep the CE anchor and the matched held contrast. A different effective weight per difficulty is part of the objective. Assigning a generalization gain to it requires actual refits.

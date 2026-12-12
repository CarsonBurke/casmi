---
date: 2026-12-11
line: discovery
arm: stem-scale
status: completed
result: "38161 TRAIN. Equalizing learned structure scales drops both-correct 115→106 of 441 pairs [Δ−.0481,+.0087]. Median matched failure moves one fluorine. Atom-pair features contribute −1.103 and −1.373 to A vs B."
topics: inverse, architecture, checkpoints-ema, eval-protocol
code: scripts/discovery/stem_scale.py
---

## 2026-12-11 · Do the normalizations make common features vote?

[38072](2026-12-11_discovery_isomer-mechanism.md) removed shared bits from the *explicit* branch. [38151](2026-12-11_discovery_isomer-weights.md) measured .7869 of close-pair intercept projection on the *learned* first structure map with both normalizations. Its conditioning on the final denominators leaves a choice between unequal scales on the same features and different features. The archives search for normalization bias found the latter study. Separate these mechanisms on the same 441 pairs, with the same 175 matched subset. No new weights, owner selection, policy fit, revised slate or external estimate.

For each fingerprint channel let u be its linear projection and a the product of that candidate's inverse standard deviations and the inverse terminal length. The difference a₁u₁ − a₂u₂ equals mean(a) × (u₁ − u₂) + (a₁ − a₂) × mean(u). Apply this exactly after propagating the centering operators and gains. Include every offset through the pre-residual stem, terminal bias and explicit norm separately. Keep realized nonlinear contributions fixed. Report projected shares (can be negative or above one), not independent variance fractions. The symmetric scale intervention holds the common multiplier fixed at its pair mean on each term. This is pair specific and need not admit any consistent total ordering.

**Predictions.** Learned scale plus stem offset terms project on <25% of the common preference. I expect bypassing them in a pair comparison to change both-correct by less than .03 and assignment by less than .02. Expect atom-pair and torsion channels together to account for >.2 of the total exchange projection. Use 330 connected components for uncertainty. For a worked example take the median absolute common margin among the 83 matched cases with a positive exchange and a repeated winner. Break ties by roster order. Use the two already stored TRAIN strings and signed projections only. This conditions deliberately on failure.

**Cost.** Unit tests via cpujob 1 CPU 3 GiB 26s, 2–6 CPU-s, .75 GiB process RSS vs 1.5 CPU-s/.4 GiB imports. One CPU job with 2 CPUs, 4 GiB and 36s over the authenticated receiver view. Anticipate 4–12 CPU-s (.0034 CPU-h) and 1.9 GiB peak RSS vs 3 CPU-s and 1.1 GiB for loading and authenticating. Project each of the 823 endpoints once. Reuse 38151 activations algebra, receipts and 38146 roster. Print aggregates and chosen example in the job log, write results here. Zero new data products or GPU.

## 2026-12-11 · Structure side, 38159 and 38161

Tests passed 3/3, .43 GiB sampled anonymous, including explicit evaluation of the symmetric replacement and nonzero scale offsets. The decomposition replayed all signs against the native 9,472-coordinate forward. Maximum discrepancy 3.68e−6. 4.107 process CPU-s and 1.610 GiB peak RSS. Scope sampling .860 GiB anonymous and cpujob 1.09 GiB peak anonymous. No GPU.

| Projected contribution, 441 close pairs | Shared preference | Exchange |
| --- | ---: | ---: |
| Radius 2 | .2119 | .2363 |
| Radius 3 | .4215 | .4142 |
| Atom pairs | .2348 | .1543 |
| Torsions | .0740 | .1388 |
| Learned scale and stem offsets | −.0389 | −.0079 |
| Explicit scale | −.0053 | .0001 |
| Nonlinear residual | .1020 | .0643 |
| Terminal bias | ≈0 | ≈0 |

The four channels combine the explicit and learned linear paths at their respective mean scales. Projected contributions sum to one apart from rounding. They depend on this particular decomposition, the feature counts differ, and correlated columns make causal interpretations unsafe. Atom pairs plus torsions give .2931 exchange projection, greater than predicted floor .20. Learned scale **opposes** the overall preference on average. Equalizing it increases preference mean square by 22.3%. Assignment count stayed at 319/441 [Δ−.01333,+.01447]. Both-correct lost nine pairs (15 fixed and 24 broken), Δ−.02041 [−.04812,+.00873]. Equalizing both scales pushed it further down to 101 [Δ−.05845,−.00454]. In the matched 175, both-correct went 47 → 41 → 39. Component bootstrap intervals are individual. This is evidence against a general correction by removing the normalizations, despite frequent changes to the individual decisions.

### Worked example

Index 213 among the 441 in roster order. Similarity .694915. Matched conditions. Two distinct sites on the same aromatic ring. A has fluorine meta to the attachment, `Cc1noc(CN2CCN(CCC(=O)Nc3cccc(F)c3)CC2)n1`. B has fluorine ortho, `Cc1noc(CN2CCN(CCC(=O)Nc3ccccc3F)CC2)n1`. Scores below use the same sign, A minus B.

| Component | Spectrum A | Spectrum B |
| --- | ---: | ---: |
| Radius 2 | −.61245 | −.71092 |
| Radius 3 | +.02499 | −.05246 |
| Atom pair | −1.10296 | −1.37280 |
| Torsion | +.06983 | +.17452 |
| Learned scale | +.32039 | +.30667 |
| Explicit scale | <.00001 | <.00001 |
| Nonlinear residual | −.31497 | −.34223 |
| Terminal bias | +.00004 | +.00003 |
| **Full model** | **−1.61513** | **−1.99719** |

The difference is +.38207, so the paired assignment is correct. Both margins are negative. Atom-pair features contribute +.26985 to that useful difference and simultaneously give B a large advantage on both acquisitions. Removing their entire common-scale contribution would still leave both signs negative. No particular hashed coordinate can be uniquely assigned to the fluorine position.

## 2026-12-11 · Observation side, preregistration

[Physical correction](2026-12-11_v33_physical-correction.md) identified shared intensity in a different model. [Differential autopsy](2026-11-26_codex-fwd-gap_differential-autopsy.md) measured renormalized shared peaks. No integrated gradients record surfaced. Here hold each structure contrast fixed and move between the two actual encoded observations. Project the shared support and single-observation support differences separately. Evaluate the two replacement orders and average the signed score changes to give an exact two-group decomposition of the assignment gap. Projecting the shared term onto the full gap should give >.50 among the 175 acquisition-matched pairs. I expect >.40 across 441. At the worked pair, trace the effect of each encoded token by integrating the derivative on the line from B to A. Predict the largest single absolute contribution from a fragment or loss bin shared between the two observations. Verify sum to .0001 with 16 Gauss–Legendre points. Contributions describe changes after prior filtering, pooling, channel limits, normalization and rounding. They cannot identify a causal fragmentation. No model selection.

Budget cpujob 1 CPU 3 GiB 26s synthetic tests, 2–5 CPU-s, .75 GiB peak RSS vs 1.5s/.4 GiB import floor. A single measured CPU job 2 CPUs, 4 GiB, 34s. Forecast 4–10 CPU-s, 1.8 GiB RSS vs 3 CPU-s/1.1 GiB floor using 38161. Zero GPU. No new stores.

## 2026-12-11 · Input attribution, 38162–38163

[Observation change](../../scripts/discovery/observation_change.py) passed 3/3 synthetic checks including a nonlinear product with a known analytic integral (.45 GiB sampled anonymous). Run measured 3.43 process CPU-s, 1.634 GiB process RSS, 1.058 GiB sampled anonymous. Exact two-order attribution of the difference in A-minus-B scores, averaged over which of the two groups changes first.

| Support | Shared group projection | Mean gap | Mean shared contribution | Mean one-sided contribution |
| --- | ---: | ---: | ---: | ---: |
| Close 441 | .42674 | 1.43431 | .71868 [.59288,.86217] | .71564 [.53428,.88995] |
| Matched 175 | .54128 | 1.45855 | .86990 [.64949,1.09686] | .58865 [.40615,.79798] |

Both projections exceeded forecast. These are inner products with the original assignment gap divided by its squared norm. The confidence intervals apply to signed means using connected components. Shared means present in both normalized vectors across **all** eight channels. Shared-bin changes alone favored the correct assignment in 322 and 131 pairs respectively under this contrast. These counts give neither independent prediction accuracy nor the score from removing one-sided peaks.

In the worked example the shared bins received .16378 of the .38207 score difference using the two-order calculation and .16421 with straight-line integrated gradients. Integrated sum .38206685 (absolute residual 1.66e−6). The fine fragment channel alone contributes +.45530 with offsets elsewhere, especially isotope −.11503. Largest absolute term is +.11981 on 99.08, a bin present in both (.010742 / .041016). The adjacent 99.10 bin (.064453 / .024170) adds +.07093. Together they account for .19074, half the full assignment gap. The earlier exchange convention divides that gap by two. The other two largest positive effects are 95.04 (+.09367) and 71.08 (+.08505). These are encoded bin centers. Inspect the underlying raw scans before interpreting a mass assignment.

## 2026-12-11 · Local boundary test, preregistration

The search for adjacent bins found a [legacy part-spectrum smoothing](2026-11-09_legacy_casmi-generate-partspec-the-part-spectrum-generator-and.md) example. Here the specific 99.09 boundary is chosen *after* looking at the worked example. Test whether masses close enough to the boundary to land on opposite sides occur in both owners. I expect at least one peak from each within .005 of 99.09. Use only the authenticated TRAIN physical projection at the two signed owner positions. Preserve each input's total on the two coordinates and replace its split with the combined split of the pair. Predict loss of .12–.24 of the example gap. Also put everything in the lower, then upper bin to bound sensitivity to a common assignment. Freeze the rest of the normalized observations, including nominal and loss bins. These are interventions in model coordinates, never claims of physical equivalence. Report movement on all 441 for context. CPU 2, 4 GiB, 36s, projected 4–11 CPU-s and 1.9 GiB RSS against 3.4 CPU-s/1.3 GiB floor. One algebra fixture in cpujob 1 CPU 3 GiB, 26s, 2–5 CPU-s and .75 GiB RSS vs 1.5 CPU-s/.4 GiB imports. No GPU or new stores.

## 2026-12-11 · Original measurements and local intervention, 38164–38165

38164 passed 4/4 checks, .45 GiB anonymous, including conservation of the within-spectrum sum and the totals per bin. The [boundary read](../../scripts/discovery/observation_change.py) used 3.801 process CPU-s, 1.634 GiB peak RSS and 1.058 GiB peak sampled anonymous memory. Inspect the highest-intensity local peak in the half-open interval [99.07, 99.11) in each authenticated acquisition. Each entry is its raw m/z. The fine fragment projection rounds at 99.09.

| Collision energy | A · meta | B · ortho | Same bin |
| --- | ---: | ---: | --- |
| 20 | 99.0923 | 99.0904 | yes |
| 40 | 99.0909 | 99.0906 | yes |
| 60 | 99.0904 | 99.0892 | no |
| 20/40/60 | 99.0909 | 99.0898 | no |

Both owners meet the .005 prediction. A also has weaker nearby peaks, including 99.0813 and 99.1000 at 60. The lower and upper bins mix all qualifying observations. The single strongest peak does not fully specify their totals.

| Intervention | A−B on A | A−B on B | Assignment gap | Changed assignments of 441 | Changed directions of 882 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | −1.61513 | −1.99719 | +.38207 | 0 | 0 |
| Common pooled fraction | −1.71205 | −1.90075 | +.18870 | 2 | 0 |
| All in lower | −1.99030 | −2.13582 | +.14552 | 2 | 4 |
| All in upper | −1.55480 | −1.76654 | +.21174 | 1 | 0 |

The selected example loses .19337 of its .38207 gap (50.6%) under the common fraction. Both decisions remain B. Of 441 pairs, 85 have at least one affected coordinate and only 17 actually change under the pooled split. These three treatments each leave 115 both correct. The pooled fraction diagnostic requires knowledge of both observations and does not define a scoring policy. This sensitivity cannot say whether these raw shifts represent distinct species, a measurement difference or a useful correlation. It also cannot tell us which other features compensate. The 441 cases are reused and the boundary was chosen on one. In any new test, perturb measurement alignment consistently across fragment, neutral loss and related channels before fitting, then require generalization across acquisitions.

Reproduce under CPU admission with the registered limits using `python -m scripts.discovery.stem_scale`, `python -m scripts.discovery.observation_change` and `python -m scripts.discovery.observation_change --boundary`. The second and third commands read only the previously signed stores, as does the first.

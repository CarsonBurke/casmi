---
date: 2026-12-12
line: discovery
arm: path-orbit
status: completed
result: "39564/74 resolved .741943 supplied (−.000001 [−.001328,+.001325]), raw .719085 (−.000122 [−.00406,+.00381]), historical .479962. Integrating activity cuts historical formula NLL .700→.430."
topics: architecture, inverse, training-recipe, dev-panels
code: src/casmi/inverse/observable_products.py, scripts/discovery/path_orbit_fit.py
scratch: data/tmp/discovery_path_orbit_20261212/
---

## 2026-12-12 · How much is the second path to one product worth?

Search for redundant paths, distinct inventory, path-opportunity and multiplicity found [39431](2026-12-12_discovery_path-multiplicity.md), [39347](2026-12-12_discovery_path-opportunity.md) and [39298](2026-12-12_discovery_yield-grade.md). Total exposures at equal rates shrink to .625 FIT but .419 historical under one count per elemental product. The competing-break prior moved little overall. Excess opportunities were harmful for heavy historical cases with good coverage. The main branch can over-penalize unobserved products, and the secondary branch can claim many mutually ambiguous explanations of the same measurement.

[Observable products](../ideas/observable-products.md). Use all first and second cuts sharing the same retained elemental inventory before carrier, charge or H adjustments. The physical rate is divided by the route count raised to an exponent, both at each measured product and in the complete integral. Distinguish the learned rate effect from the count information acting as a nonlinear mark. Fit square-root correction, two learned exponents initialized at zero, exponents plus separate K1/K2 count-sensitive mark embeddings, and the full version trained with catalogue offsets in place of prior-free ones. Compare at both original offsets with [39313 repeat](2026-12-12_discovery_yield-reader.md). Remove count effects from the fully fitted reader. Separately integrate over shared activation uncertainty at these very same weights via the registered [five-node perturbation](2026-12-12_discovery_path-opportunity.md). No ensemble and no changes to proposals. Keep existing 70,902 original FIT, 4 passes, supplied 18,038 and historical 845, plus observed products 1,438/845. The [38515 sampler](2026-12-12_discovery_fit-prior-exposure.md) indirectly excludes opposite positives from negative support in this training population. Keep the existing support to isolate the model treatment. This training experiment makes no claim of external or protected status.

Forecast primary full minus repeat +.006 supplied no public, .786 joint, +.018 on historical joint to .555. Learned K1 exponent .12, K2 .27. Square-root fixed alone −.002 supplied. Joint-offset refit could improve joint by .003 but hurt no-public overlap. Predicted upstream .724 vs .719, historical .499 vs .487 with +.028 heavy. Expect largest improvements among answers with higher duplication than their strongest rival. Main prior risk is that genuine multiple paths can reinforce a fragment even at high multiplicity and that the training data have too few large redundant structures. Declare primary full vs repeat before fitting, family-clustered simultaneous intervals per role.

CPU checks and plan .006 CPU-h, .9 GiB anon vs .002 and .45 for imports. Profile B128×128 before fitting. Cost before overlap 7s verified upload, ~1s count upload, .104ms observed operator at historical width plus K2 step ~3.7ms. Predict B128 K128 ~5.8ms, 18GiB reserved vs ~16GiB live. 24–38s profile, 60–85 GPU-s four fits, minimum ~45s including verified loading. 3GiB anonymous vs 1.31, 4GiB mapped RSS. Both roles issuance ~17s GPU vs 10s verification and 2.5 latent forward. 3GiB anonymous vs 1.4. Grades .015 CPU-h and 3 GiB RSS vs .004 and .7 family floor.

### 2026-12-12 · Signed workload

39553 passed all 23 tests (0.51 GiB anonymous). 39556 real B128 profile used 1.49 GiB anonymous, 2.177 RSS, 15.81 allocated, 17.21 reserved, 8.61s staging. Warm .170/.172/.195/.195 s per 48 steps, predicting 33.8s replay plus 13s staging and capture on four CPUs, 70s cap allowing contention and exit. This permits all four full arms. Primary and alternatives stay as registered.

### 2026-12-12 · Effective redundancy depends on the mark response

39564 42.54s worker, 2.05 GiB anonymous. 39574 both roles, 1.72 GiB anonymous. Learned exponents K1/K2 .15147/.13692 alone and .10721/−.01178 with a mark embedding of log multiplicity (norm .4534/.2490). Catalogue-conditioned .08240/−.00077, norms .4704/.2588. The K2 exponent depends on what information reaches the observed mark head. Its near-zero estimate in the second fit cannot establish independent physical pathways. 39589–90 [supplied order](2026-12-12_discovery_path-orbit-grade.md) .741943 vs .741944, .779467 vs .779669 joint for control offset vs catalogue training. History .269156 vs .267572 (+.001584 [−.004716,.007883]) and joint .531797 (−.00568).

[39577/98/99](2026-12-12_discovery_observed-orbit.md). Products raw .719085 and historical .479962 (−.00728 [−.01826,.00371]). Redundant truths vs best false candidate did not improve. Heavy 79 .48976 repeat, .49799 pure exponent, .48032 resolved, .45609 erased, .51904 fixed root and .53633 mixed. The last moves historical formula NLL .700→.430, prospective .145→.094, with RR .488547/.721817. This is further evidence for uncertainty over absolute activity as developed in [39551/2](2026-12-12_discovery_path-contamination.md). Pure assignment-dependent correction loses on uncovered formula rivals. The training task omits precisely this comparison. No promotion.

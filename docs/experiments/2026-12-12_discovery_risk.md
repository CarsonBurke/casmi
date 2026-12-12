---
date: 2026-12-12
line: discovery
arm: risk
status: completed
result: "38328 TRAIN supplied formula, 18,038. Risk .527478 vs .541350, Δ−.013872 simultaneous [−.018756,−.008987]. Strongest-rival gradient grew at steep variance cost on fixed 38231."
topics: inverse, neural-ranker, training-recipe, eval-protocol
code: src/casmi/inverse/risk.py, tests/test_inverse_risk.py
---

## 2026-12-12 · Can a gradient conditional on the sampled rival recover wide-catalogue rankings?

Records search found [38232](2026-12-11_discovery_rotation-grade.md) with .541350 RR@25 on 18,038 TRAIN owners with supplied formula. Paired rotation gained .01821 on inventories with at least 10,000 candidates. Almost all its net gain occurred on answers initially in the paid ranks. [38114](2026-12-11_discovery_isomer-hard-grade.md) showed that overrepresenting similar alternatives damaged the ranking against distant ones. [37994](2026-12-11_discovery_rank-objective-grade.md) contrasted reciprocal utility and likelihood on a different, historically exposed shortlist. Records search for jackknife and sampling found no matching conditional gradient test.

[Conditional rival gradient](../ideas/conditional-rival-gradient.md) keeps the frequency of every rival, the original network, paired loss, bit loss, retrieval objective and [rotating 32-way draws](2026-12-11_discovery_rotation-fit.md). Replace only the gradient estimator of the within-formula sampled cross entropy. The five forward diagnostics keep their prior definitions. Sorting by posterior probability is optimal for expected reciprocal rank when the posterior and candidate set are correct. This asks if training against a sampled denominator is preventing that ordering.

For a given spectrum let A be the exact measured mass including the target. A sample of m distinct unmeasured catalogue members represents N with w=N/m. In mass units x=exp(score), the original denominator is Z=A+w sum x. Conditional on observing candidate i, use D_i=A+x_i+(N-1)/(m-1) times the sum of all other sampled masses. This is an unbiased estimator of the exhaustive denominator under a simple random draw conditional on i. The adaptive parameter trajectory, disjoint rotations and taking a reciprocal preclude an unbiased-gradient claim. If m=1 under the actual schedule, the draw is exhaustive.

The ordinary sampled gradient is p_i=w x_i/Z. The conditional estimate is w x_i/D_i. Use their geometric mean p_i sqrt(Z/D_i), with equal log-distance to the two estimates. Each observed term grows at most by sqrt(w), and its per-draw squared contribution is bounded by w. Since inclusion is 1/w, the expected squared contribution of a fixed rare rival is bounded by one. Preserve all measured-rival gradients and balance the row with the target's gradient, ensuring exact invariance to query offsets. This is an explicit stochastic gradient prescription. The reported scalar loss remains the ordinary diagnostic and has a different derivative. No gradients pass through the estimator of omitted mass.

At N=10,000, m=32 and only one tied unmeasured rival, ordinary expected gradient is .003190 versus .5 exhaustively. Conditioning alone restores .5 at high variance. The geometric estimate gives .039936 while leaving uniform rival masses unchanged. The risk is amplifying outliers with too little context. Predict RR@25 .5460 (+.00465 over paired rotation) and +.0110 on the 2,881 owners with ≥10,000 catalogue rivals. Predict .598 nearest win for the closest ≥.80 and 50/169 strict matched pair double wins. Report family-paired uncertainty with the joint comparison on the same 18,038 repeatedly used TRAIN owners and retain all 446 misses. No protected observations, external ranking features or promotion.

CPU fixtures via cpujob one CPU 3 GiB 30s, predict 2–8 CPU-s (.0023 CPU-h) and .8 GiB RSS against 1.5s and .4 GiB imports. Include analytic gradients against explicit finite-population enumeration and synthetic BF16. Extra compute scales with the observed composition mates, ≤32 per owner, after group lookup. Expect 14–18 GPU-s per 1,680-step model at 38224 throughput excluding shared upload, ~13 GiB allocated, 2.6 GiB process RSS vs 13s / 12.9 GiB / 1.4 GiB. GPU, signed predictions and independent grading use the lead's common protocol and admission.

### 2026-12-12 · Estimator fixtures and pre-outcome diagnostic

38303 passed 10/10 [fixtures](../../tests/test_inverse_risk.py) in 1.15 pytest seconds, 2s wall and .35 GiB peak anonymous. The implementation digest is ae7d6a1425eece81e2b5d55900e0f153632e7fd765fec37d40c8ddffc9936e0b. Conditional finite-population verification uses every two-element subset of five candidates in both directions and exact derivatives when the catalogue is observed exhaustively.

A records search for gradient saturation and catalogue retrieval did not find direct bounds on gradient underrepresentation. Use only [38231](2026-12-11_discovery_rotation-issue.md), with 17,592 indexed TRAIN receivers and 446 unavailable. Consider a hypothetical draw with the target always present and every other structure sampled uniformly, up to 32. Other measured fitting identities are exact in the real training batches. This probe concerns a frozen network under receiver competition. For each owner bound the expected derivative on the highest-scoring non-target. The full gradient is x_i divided by the exhaustive mass. Conditional on i, the remaining sampled mass U is a random nonnegative variable with mean (m-1)/(N-1) times total other rival mass. Both the ordinary reciprocal and the inverse geometric mean of the two denominators are convex decreasing functions of U. Evaluate at E[U] for a lower bound and zero for an upper bound. The marginal inclusion probability cancels w in the numerator. Include the expected-squared-gradient lower bound by convexity and report how often the corrected lower bound exceeds the ordinary upper bound. No bootstrap required to make a statement about this fixed collection of gradients.

Predict for owners with ≥10,000 total candidates and a paid target that ordinary expected strongest-rival pressure totals under 10% of the exhaustive gradient, the correction upper bound is below 50%, and the correction provably increases the expected gradient in at least 70% of cases. Compute by one linear read of 88M prices without score resampling or recomputing features. CPU job 1 CPU 3 GiB 30s, 3–8 CPU-s (.0023 CPU-h), ~1.2 GiB RSS vs 2s/.6 GiB minimum to verify the release and read prices. Synthetic enumeration fixtures 1 CPU 3 GiB 26s, 2–6 CPU-s (.0017 CPU-h) and .9 GiB RSS vs 1.3s/.45 GiB. Aggregate only in this record.

### 2026-12-12 · 38317 and 38318

The [analytic probe](../../scripts/discovery/risk_bounds.py) passed both enumerative fixtures, 1.88s and .43 GiB sampled anonymous. 38318 authenticated the 38231 single rot_pair row and 38232 credit, 1.648 CPU-s, 1.127 GiB process RSS, .365 GiB sampled anonymous. Relative bounds divide the sum of strongest-rival expected gradients by their exhaustive sum.

| Indexed TRAIN receivers | n | Original | Conditional geometric | Guaranteed higher |
|---|---:|---:|---:|---:|
| All | 17,592 | 10.93–12.67% | 25.45–37.47% | 95.19% |
| Below 2,048 | 7,257 | 22.52–26.51% | 41.60–60.19% | 88.33% |
| At least 10,000 | 2,809 | 0.920–0.928% | 8.797–13.891% | 100% |
| At least 10,000 with positive credit | 2,377 | 0.906–0.913% | 8.705–12.736% | 100% |

All three diagnostic forecasts hold. On that last row, the average second moment of a sampled step with respect to the highest rival also grows from [.002225,.002257] to [.250137,.528377], at least 110-fold. A rival that receives 10% of its intended pressure through one enormous impulse may cost much more than one that receives the same pressure spread over repeated steps. The [next comparison](2026-12-12_discovery_rival-replay.md) tests repeated opportunities to compare.

### 2026-12-12 · 38328 objective comparison

[Independent grade](2026-12-12_discovery_challenge-grade.md) measured .527478 vs .541350 on all 18,038 owners, −.013872 simultaneous 95% [−.018756,−.008987]. First .401874 vs .416232, recall@25 .847766 vs .854058. Width ≥10,000 changed −.01505 [−.02726,−.00284]. The ≥.80 nearest win was .58624. Both 53 vs 49 and assignments 135 vs 132 out of 169 are descriptive. The wide-list and overall score forecasts missed in the wrong direction. Among ≥.65 queries, the extra loss to distant rivals was .01080 [.00288,.01872]. These results concern this gradient estimator only. The classroom calculation measures a frozen counterfactual and cannot identify variance as the sole cause of the loss.

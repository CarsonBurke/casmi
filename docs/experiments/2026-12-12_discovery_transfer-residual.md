---
date: 2026-12-12
line: discovery
arm: transfer-residual
status: completed
result: "38684 TRAIN 18,038, supplied formula .641480 (+.06451 [.05718,.07184] vs Structure). Transfer without public counts .591109. Exposed 845 .459319, masked C3 −.07383, prevalence risk."
topics: inverse, training-recipe, architecture, dev-panels
code: scripts/discovery/transfer_fit.py
scratch: data/tmp/discovery_transfer_residual_20261212/
---

## 2026-12-12 · Can a molecule order learn from errors on other families?

Search for empirical Bayes, gradient alignment, site shift and Fisher found no test of conditional site gradients learned on an independent family complement. The [earlier residual proposal](../ideas/judge-as-residual.md) assumes a fixed projection. [38570](2026-12-12_discovery_rel-reader-grade.md) showed a learned 2.4M-parameter correction can fit the answers while displacing 3,148 correct leaders. [38590](2026-12-12_discovery_rel-switch.md) found unresolved gain from preserving site incidence relative to the graph prior. [38579](2026-12-12_discovery_rel-collision.md) found one exact alias in all the reached answers. This leaves transfer of preferences as the main open question for that representation.

Fix the 70,902 FIT and 18,038 held-family menus from [38539 and 38495](2026-12-12_discovery_rel-issue.md). For a chosen molecule represent each distinct rooted context only once per radius. Compute its observed frequency in the answer, its expected frequency under the search distribution and under uniform choice, and its Fisher information under search. Predict conditional discrepancies on a different family fold from these counts, and the interaction with each observed nominal ion or loss after centering its contribution by the expected variability of that context. Include m/z and loss independently. The learning example is a whole search, including every originally absent or pruned answer. Only actual returned truths provide a conditional order gradient. All outcomes train the separate miss probability.

For fold 1 take error evidence only from fold 2. Reverse for 2, similarly 3 and 4. Inside each pair the retrieval projection was trained on neither fold. Never borrow corrections computed by a checkpoint that saw the target family. On held receivers all four supervised FIT folds can contribute. Transfer uncertainty and sample-size changes are measured by comparison to a prior using only molecular support. Use small shared conditional logit models to estimate reliability on the held-family residuals. Never give the model the query, candidate or graph code index. No use of the reserve.

Compare the search projection alone, chemistry, transfer with ion interactions, catalogue attributes alone, their joint fit, and diagnostics disrupting provenance and ion evidence at fixed coefficients. Prior count features are an explicit high-risk comparison. [The prior ablation](2026-11-28_ideate-prior_count-channels.md) and 5003 negative contacts limit interpretation. Forecast chemistry .599, transfer .605, provenance .768 and joint .783 vs .576972 on supplied TRAIN. On the 845 historical menus forecast .194, .201, .284, .295 vs .182112. Forecast ≤.01 extra from ion-conditioned chemistry on the supplied composition test. The numeric forecast does not estimate public gain, particularly if nearly all the increase comes from reference-set selection.

CPU verification and fit-plan forecast .003 CPU-h and 1.3 GiB, floor .0005 CPU-h and .5 GiB for imports and the receipt stream. Use cpujob 3G 2CPUs. GPU full cost profile on all owners includes one real family-pair accumulation and decision, then optimization cost on representative features. Estimate 9–25 GPU-s including 4s imports/checks, .008 CPU-h, peak 4.5 GiB RSS with 2.3 GiB mapped, 13 GiB device. Full 4-fold estimates ~24–55 GPU-s, .015 CPU-h, 5.5 GiB RSS, 19 GiB device. Minimum resident bytes from 2.33 GB distinct site codes, .436 GB ions, 1.07 GB two-statistic conditional bank plus batch processing, projections and observation counts. Dense BF16 outer products of 70,902 × 4,096 with 16,384 support codes cost 9.5 TFLOP per statistic. Compare K=128 and variable historical inference. Record real cost and evidence before any full lease.

### 2026-12-12 · Measured cost and exact service controls

38649 planned family-complement transfer. 38653 passed nine tests including independent gradients and Fisher information, exact vocabulary, and null-event separation. [38636](2026-12-12_discovery_transfer-kernel.md) measured .181 ms per 256 menus for the two incidence reductions together, 7.66× over reference. 38657 one complete excluded-family pair took 6.77s including 3.84s for setup, 1.705s first accumulation and .268s application, 4.09 GiB RSS, 1.46 GiB sampled anonymous, device reserve 8.88 GiB. All four conditional estimates converged. Forecast full fit 14–24 GPU-s, .007 CPU-h with role controller, 4.6 GiB RSS, 2.2 GiB anon, 14 GiB device, floor 7s using warm kernels. Use MLQ 4G host, 18G device, 2 CPUs, 36s. CPU plan identities 4a2024db / 22f0f77f.

Use inference with the same four standalone fits. Add two joint diagnostics moving catalogue attributes within each composition or substituting different measured ion tuples. Match acquisition where possible. All inputs, owners and exposure roles are fixed before the outcomes. All-zero provenance is unobserved on the catalogue training population. Report the effect of this extrapolation on exposed historical proposals. Score forecasts for two roles combined 7–16 GPU-s, .004 CPU-h and 2.7 GiB RSS, floor ~4s for framework and 176 MB model, signed menus, transfer and digesting both sets of physical observations. Use mlq 4G host 8G device, two CPUs 28s.

### 2026-12-12 · Independent calibration and mechanism

[38664 fit](../../data/tmp/discovery_transfer_residual_20261212/fit/fit.json) 68664e89. Four independent family complements, 1,790 nominal mass or loss coordinates, 16,384 vocabulary rows with arm-specific coefficients. Model computation 6.97s including upload, controller 10.41 CPU-s and 1.88 GiB peak sampled anonymous, worker 4.03 GiB peak RSS. Peak GPU allocation 10.03 GiB, allocator reservation **21.21 GiB**, above the predicted 14 GiB and 18 GiB reservation request. The variable-size dense logistic design fragments the caching allocator across treatments. Use stable blocks or expandable segments before rerunning. 38676 two additional seal fixtures passed. 38680 [receiver](../../data/tmp/discovery_transfer_residual_20261212/issue/receiver/scores.json) de7170ed and [history](../../data/tmp/discovery_transfer_residual_20261212/issue/historical/scores.json) be5eb03e, 1.17 and .007s device scoring plus setup and transfer, 3.55 GiB device reservation, 2.61 GiB process RSS, 1.94 GiB sampled anon.

[38684 and 38683](2026-12-12_discovery_transfer-grade.md) on held-family menus. All four models were specified before fitting. Different models answer the provenance question. One checkpoint per result, no score blending.

| Evidence in addition to native | 18,038 supplied | Prediction | Historical mixed | Prediction |
|---|---:|---:|---:|---:|
| None | .57697 | — | .18211 | — |
| Chemistry | .58180 | .599 | .18680 | .194 |
| Chemistry with ion conditioning | .59111 | .605 | .18779 | .201 |
| Catalogue annotations | .62693 | .768 | .46349 | .284 |
| Joint | .64148 | .783 | .45932 | .295 |

The supplied comparison resolves +.009310 [.006016,.012604] from the extra ion terms. Joint exceeds catalogue attributes alone by .01455 [.01088,.01822]. [38703](2026-12-12_discovery_transfer-grade.md) matched donors with no shared family across pairs and retained a +.01381 [.00724,.02037] true-ion gain on 1,348. For 449 where both keys appear, the ion change favors the actual answer over its donor in 84.86% [.815,.882]. This is a contrast in log odds at fixed search energies and public attributes, not the fraction of winners.

The actual nominal fields carry more evidence than the .005 chemistry improvement alone, but the large historical gain is entirely explained by catalogue attributes. Member .16766→.50682 and masked C3 .26400→.19016. All 221 reached masked truths have zero public evidence and no indexed TRAIN example does. Losing .13063 RR on the 252 receiver answers with no synonym is another warning. In the joint model one log unit of synonym count receives 1.678 logits, literature −.322 and patent −.192 conditional on other variables. These are dependent population associations. They cannot identify the odds of a missing or novel graph. Keep joint for catalogue-only tests and measure the ion-only branch separately. The next contrasts need unknown inventories, physically measured cut responses and calibrated competing sources. This result is a development test with supplied composition. It does not qualify a release.

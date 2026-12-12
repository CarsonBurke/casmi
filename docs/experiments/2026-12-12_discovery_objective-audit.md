---
date: 2026-12-12
line: discovery
arm: objective-audit
status: running
result: unknown
topics: training-recipe, inverse, eval-protocol, dev-panels
code: scripts/discovery/objective_audit.py, tests/test_discovery_objective_audit.py
---

## 2026-12-12 · Which competitors does the objective actually need to correct?

[38245](2026-12-11_discovery_rotation-exposure.md) measured exposure of held targets, [38122](2026-12-11_discovery_isomer-exchange.md) counted reciprocal errors and [38420](2026-12-12_discovery_join-grade.md) split losses by distance. Searches for pair gradients, measured blockers, posterior consistency and fitting identities found no current comparison of paired-loss gradients with physical training status across the entire held denominator. A small analytic example suggests that the worse-direction auxiliary can drive weak but real evidence to a tie. Check that against the actual code and quantify where gradients and achievable corrections lie in the [38364 Structure](2026-12-12_discovery_adaptive-grade.md) model. This is diagnostic, with no new training, selection, receiver query definition or reserve access.

Before reading scores by exposure, split every non-target slot into (a) a true FIT positive, (b) the answer of another receiver, (c) no labeled owner and drawn by 24-pass rotation, (d) neither labeled nor drawn. Trace ordinal identities from the authenticated FIT exclusions and rotation tape, never through a fingerprint match. On all 18,038 owner lists including 446 zero-credit misses, report exact RR@25 gain from removing individual classes of blockers, the simultaneous correction of all measured competitors, and their shares of exhaustive softmax non-target gradient mass. In the 40,395 same-formula receiver pairs simulate the paired objective on every observed peer together, computing the auxiliary score gradient and the exact supervised softmax gradient on those same receiver edges, as a frozen counterfactual. This uses receiver examples in place of FIT examples without updating weights, ignores train-time dropout, negative sampling and group chunking, and does not estimate parameter-gradient norms. Report what fraction of the paired error pressure is directed at an edge whose removal changes current RR, or at a query where fixing every other measured receiver would still leave zero credit. Also reconstruct the 24 physical training chunks to count missed measured contests and the actual loss trajectory from the sealed fit.

**Prediction.** Over 70% of full softmax non-target mass lies outside FIT and receiver positives. Fixing only measured competitors adds under .06 RR. Pair gradients summed on measured receiver edges exceed their full-softmax equivalents by over 2×. Less than half of the pair gradient mass is incident on a competitor whose removal alone would improve RR. A gradient can legitimately protect a decision that is already correct. These are measurements of local incentives, not causal effects on held performance. No generalization interval for descriptive census counts.

**Compute.** Synthetic tests via cpujob 2 CPUs, 3 GiB, 36s. Estimated 3–10 CPU-s (.0028 CPU-h), .9 GiB RSS vs 1.6s/.45 GiB imports. Physical read via cpujob 2 CPUs, 5 GiB cap, 59s. Expect 11–27 CPU-s (.0075 CPU-h), 4.4 GiB mapped process RSS, 1.4 GiB anonymous vs 8.2 CPU-s and 3.62 GiB mapped RSS by 38245 plus a minimum one sequential pass over the 352.7 MB row, signed-tape authentication, and 24 group intersections. No new persistent arrays. Witness and grade numbers remain in this record.

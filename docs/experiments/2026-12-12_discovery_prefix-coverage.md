---
date: 2026-12-12
line: discovery
arm: prefix-coverage
status: completed
result: "38465/38479 TRAIN 1,470, supplied formula. Oracle interleaving adds .004481 RR at 2.47% missing, .024594 at .15. Two monotone head contrasts cap this at .001328 and .008769. Held families Δ−.000294 and +.002183 vs DB."
topics: eval-protocol, inverse, writer, dev-panels, generation
code: scripts/discovery/prefix_coverage.py, tests/test_discovery_prefix_coverage.py
scratch: data/tmp/discovery_prefix_coverage_20261212/
---

## 2026-12-12 · Can an optimal merge close the gap to perfect choices?

Records searches for prefix coverage and prefix path found no matching study. [38337](2026-12-12_discovery_unified-conditional.md) measured a true-source bound on the earlier rot_pair model. [38378](2026-12-12_discovery_unified-opportunity.md) learned common source offsets. [38384](2026-12-12_discovery_unified-swap.md) showed the selected-menu interaction. Use only [38424](2026-12-12_discovery_join-decisions.md) live Structure, with known formula, 1,024 indexed owners and 446 absent owners, repeatedly reused TRAIN, family fold 0. Its DB value .595473 on sampled members falls to .218341 under a raw merge. Its missing RR@25 under that merge is .153335. We know this before analysis. Query labels and outcome-dependent cells stay outside policy inputs. No deployment, untouched panel, calibration to the board or reserve.

Test the [prefix objective](../ideas/prefix-coverage.md). For each DB prefix length i and fresh-only length j, compute the event that a correct answer is covered by either prefix. Remove exact DB repeats, carry multiple physical witnesses on the two sides as a union event and respect independent uniform placement within tied sets. If a list has run out, spend its remaining requests on the other. At k=i+j the reward multiplier on this event is 1/k−1/(k+1) for k<25 and 1/25 for k=25. A dynamic program over all 351 possible prefix counts recovers the optimal interleaving of the fixed sequences under any forecast of these probabilities. A per-owner oracle sees witness positions but keeps the original within-source order. Also quantify the additional perfect within-list ordering and perfect reach opportunities. Identities mean 38424's DB and exact-graph rules. Do not extrapolate to a full metric-key judge.

Compare one train-estimated path to separate paths for a 3×3 partition on the difference in leading scores (fresh minus DB), and the log ratio of the two leading within-source softmax probabilities. Use marginal tertiles estimated from nonempty fit pairs only, fallback to the one path for an empty cell and pure DB if no generated offers. Both variables are functions of unlabelled prices only. Weight each status by its target mix divided by its fit count before each path solve. Compare at the two fixed missing proportions 446/18,038 and .15 against DB and the previous corresponding fixed conditional policy. Use 38378's family and library-purged (head-only) splits. Report four methods-versus-controls per split and mixture with simultaneous max-standardized intervals from 4,096 joint family draws conditional on fitted paths. Preserve every ROC-independent choice and the two original priors. Use signed 38424 outcomes for reference and unchanged receipt and digest checks to reconstruct post-repeat rank.

Predict that the query oracle adds .0045 RR@25 at the TRAIN mixture and .027 at 15% absence. Expect a global path within ±.001 of DB at TRAIN, +.002 at .15. Forecast conditional path +.0003 and +.005 relative to DB for family holdout, −.0005 and +.001 on library holdout, and no resolved gain over the fixed prior on strict transfer. No selective replacement of an arm or choosing a prevalence by observed results.

Resource declarations. Synthetic CPU fixtures via cpujob 1 CPU 3 GiB 32s, expected 3–7 CPU-s (.002 CPU-h), .9 GiB process RSS vs 1.5s/.4 GiB import minimum. Full grade via cpujob 2 CPUs 5 GiB cap 52s, no GPU. Estimate 5–18 CPU-s (.005 CPU-h), 2.6 GiB RSS, .9 GiB anonymous vs 3s and .50 GiB anonymous for verified graph lookup, signed labels and library roles, 516k prefix events and 4,096 simultaneous draws. Retain only a compact aggregate and the 1,470 projected outcome table for audit.

### 2026-12-12 · 38463 and 38465

38463 passed 5/5 synthetic checks in 2.03s pytest with .46 GiB anonymous. 38465 issued [grade](../../data/tmp/discovery_prefix_coverage_20261212/grade.json) `8578c1c3d85356d30f7440f4409643af5b340143a1e4af58ed1e9fc4ae848013` signed over the immutable compact [data](../../data/tmp/discovery_prefix_coverage_20261212/prefix.npz), 3.45 CPU-s, 1.68 GiB process RSS and .460 GiB sampled anonymous. The oracle adds .004481 at 446/18,038 and .024594 at .15 vs DB. 30 indexed owners have an additional accepted drawing after exact repeats are removed. Two route ranks have tied negatives. The oracle adds one first on indexed, .000512 indexed RR and at most 40 firsts, 183 paid and .161062 RR on absent. Raw already captures 36 missing firsts. All cross-fitted prefix policies produce zero missing firsts.

| Mix | Head exclusion | Path policy | Δ RR vs DB | Simultaneous 95% | Δ RR vs fixed prior | Simultaneous 95% |
|---|---|---|---:|---|---:|---|
| TRAIN | Family | One | −.000114 | [−.000346,+.000117] | −.000088 | [−.000823,+.000648] |
| TRAIN | Family | Conditional | −.000294 | [−.000743,+.000155] | −.000268 | [−.001103,+.000568] |
| TRAIN | Library | One | −.000032 | [−.000146,+.000081] | −.000006 | [−.000735,+.000723] |
| TRAIN | Library | Conditional | −.000426 | [−.000911,+.000059] | −.000400 | [−.001277,+.000478] |
| .15 | Family | One | +.001450 | [+.000437,+.002463] | −.001850 | [−.004238,+.000537] |
| .15 | Family | Conditional | +.002183 | [+.000404,+.003963] | −.001117 | [−.003624,+.001390] |
| .15 | Library | One | +.000160 | [−.000488,+.000808] | −.003140 | [−.005761,−.000520] |
| .15 | Library | Conditional | +.001066 | [−.000059,+.002191] | −.002234 | [−.004798,+.000329] |

Family-conditional gains fell below point forecasts by .00059 and .00282 respectively. The strongest shift excludes Enveda from the head only and trains on 202 indexed and 73 absent to predict 1,143 queries. The comparison preserves physical acquisition selection and the known inventory envelope. None of these estimates includes uncertainty from earlier reuse of the development panel or adaptive head choices.

### 2026-12-12 · Prediction before testing a richer family of policies

A learned ternary partition can fail from sparse counts. Search for monotone upper found [the ion-margin challenge](2026-12-11_discovery_ion-residual.md). Reuse its exact monotone optimizer to bound every sequence that asks for weakly more fresh slots at each depth when both the raw gap and normalized head contrast favor them more. For each prefix depth k, let C(k,j) be coverage with j fresh requests among k. The gain over j=0 is the sum of C(k,h) − C(k,h−1) for h=1…j. For each of the 325 indicators 1[j≥h], maximize its weighted gain over all monotone upper sets, allowing the decisions even to disagree across h and k. This relaxes prefix feasibility, giving an upper bound on same-sample utility, never an assessed policy. First-place optimization is exact because it has a single indicator. Also evaluate each scalar alone. Include the forced overflow gain over strict DB at j=0. Bound the unrestricted optimal route from below by the all-DB-then-overflow path and above by the unrestricted per-owner oracle, with uniform within-list ties.

Expect the two-axis upper set to win ≤10 missing first equivalents at observed prevalence and achieve relaxed ΔRR below .0024 at TRAIN and .014 at .15. Existing inputs only. Synthetic CPU checks and readback each via cpujob 1 CPU 3 GiB 30s, expected 2–6 CPU-s (.0017 CPU-h), .8 GiB RSS and .5 GiB anonymous vs 1.5s/.4 GiB imports, no GPU or persistent additional product.

### 2026-12-12 · 38478 and 38479

38478 passed an exhaustive tied-input check of the [monotone relaxation](../../scripts/discovery/prefix_bound.py) including an inconsistent two-prefix case. Peak .46 GiB anonymous. 38479 used 1.68 CPU-s, .819 GiB process RSS and .389 GiB sampled anonymous. Reproduce via `scripts/host/cpujob --name prefix-bound --mem 3G --threads 1 --time-limit 30s -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 .venv/bin/python -m scripts.discovery.prefix_bound`. The unrestricted oracle retains identical RR gain. No policy is exported.

| Largest increase over strict catalogue RR@25 | Monotone in raw gap | Monotone in concentration ratio | Monotone in both | Unrestricted oracle |
|---|---:|---:|---:|---:|
| 446/18,038 | ≤.000852 | ≤.000464 | ≤.001328 | .004481 |
| .15 | ≤.006102 | ≤.004495 | ≤.008769 | .024594 |

The joint bound at rank one is exact. At both priors the best possible net gain in first places equals the weighted contribution of 11 additional missing firsts. I predicted at most 10. The raw comparator alone gives six at the observed prior and 6.53 at .15. The concentration comparator alone gives zero and 2.06 respectively. Unrestricted answers to the merge decision are worth 40 new missing firsts and one additional indexed. A monotone two-margin rule leaves at least 70% of the unrestricted RR gain unavailable under the observed mix, 64% at .15. This statement concerns the finite hashed sample and the class of policies whose *requested* prefix counts only depend monotonically on these two numbers. It does not restrict richer per-key evidence, arbitrary list-dependent calibration or changes of within-route order.

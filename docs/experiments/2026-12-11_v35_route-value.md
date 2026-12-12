---
date: 2026-12-11
line: v35
arm: route-value
status: completed
result: "Synthetic only. 324 action combinations at 21 budget requests matched exactly. On 2,998 invented queries and 2,828 allowed slots, RR25 .532038 vs risk-first .516125, Δ+.015914. No calibration or real search evaluated."
topics: retrieval-recall, decision-layer-2q, eval-protocol, compute-infra
code: scripts/v35/route_value.py, tests/test_v35_route_value.py
---

## 2026-12-11: route-value (v35)

### 2026-12-11 · Before the synthetic comparison

[37558](2026-12-11_v35_nested-grade.md) found +.121929 RR25 by expanding a quarter of 2,998 randomly hidden half-lists using predicted outside risk. Hard and nested tied under width matching. Every withheld answer was supplied on expansion. [V35 choices](2026-12-11_v35_choices.md) had .993218 RR on the complete measured multiway lists. The [insertion calculation](../reports/insertion-2026-12-11.md) charges positions lost on fixed key distributions. Extend it to [uncertain search outcomes](../ideas/calibrated-expansion-budget.md), where evidence can reorder all existing keys. No input data, measured outcomes, labels, held assets or claim about actual recovery.

For each question accept visible key mass, unlisted mass and one or more optional expansion actions. Each action forecasts a finite distribution over possible enlarged key lists with conditional key probabilities, scores and remaining unlisted mass. Require exact normalization and recovery of the original marginal probability for each known key. Each key occurs once per list. Ranking can be imperfect. Use the per-key repository tie rule and expected reciprocal rank with a cutoff at 25, including lost credit beyond 25 and zero credit on an unlisted answer. Multiply the event probability by the conditional answer mass and the change in credit. Select at most one expansion per question under a deterministic integer cost limit. No purchase is always available. Optimize total expected RR exactly over this menu, with no dependence on independence across questions beyond fixed costs and additive rewards.

Check independent enumeration of answer, outcome, tie placement and all affordable action combinations on small menus. Include a changed visible order, a nontransitive near-tie, a tie spanning 25, zero and large costs, empty support, invalid and label-bearing inputs. A high-risk .90 list whose new answer mass is .01 at rank two should gain .005 versus .30 on a .60-risk list recovering .50 at rank one. At unit cost and budget one, risk alone should choose the first. With an erroneous new leader the first list should lose .04.

For compute only, construct 2,998 independent synthetic questions with 1,200, 1,000, 672 and 126 hidden widths of 2, 4, 6 and 7. Total 11,314 possible additional slots, matching the aggregate scale of the earlier study. These are invented distributions. Use deterministic risk and forecast quality grids, conditional updates and an imperfect ranker. Compare the optimal action set, no expansion and highest-risk-first affordable expansion at 2,828 integer slots. Predict an advantage >.01 synthetic mean RR. No tuning. The action opportunities and the value of extra evidence in this illustration are assumptions.

One CPU fixture job, 1 CPU, 2G cap and 25s, no GPU. Floor .5 CPU-s and .1 GiB imports plus tiny enumerations, expect 1–4 CPU-s and .45 GiB. One CPU comparison, 1 CPU, 2G cap, 38s, no GPU. Floor one pass through roughly 57k simulated entries and at most 8.5M cost states, ~.6 CPU-s and .12 GiB for interpreter, arrays and input. Estimate 2–14 CPU-s and .3–.65 GiB RSS. Keep only code, tests and aggregate text here.

### 2026-12-11 · Exact conditional accounting and allocation

The [policy](../../scripts/v35/route_value.py) accepts a tuple of queries. Each has a visible slate and possible actions. An action has a fixed integer cost and forecast events, each with a probability and a conditional slate. A candidate has a unique opaque key, ranking score and probability of being the answer. Scores determine order. Probabilities price the resulting decisions. Missing mass covers the answer outside the named union. A previously visible key can be withdrawn with score None and retains an explicitly accounted conditional probability. New keys stand for hypothetical future alternatives. Repeated spellings of one metric key must be consolidated upstream.

For a key k with b better scores and t tied scores including itself, credit R(k) is the sum of 1/r over r from b+1 through min(25,b+t), divided by t. Other keys and unlisted answers get zero when outside the cutoff. Resolve the repository's score tolerance separately for each possible answer. Binary search the sorted scores by their actual difference from that answer. This handles nontransitive near ties and costs O(K log K) per list. For a forecast event z of probability p(z), q(k | z) is its conditional answer probability. Expected incremental RR is

    sum over z and k of p(z) × q(k | z) × (R_after(k,z) − R_before(k)).

The expectation of each known key's conditional probability must recover its prior. Previously missing mass must become either new answer mass or residual missing mass. These checks prevent counting an improvement merely because the proposed action assigns a different prior. The three terms reported separately are recovery credit, promotion of an old key and displacement of an old key. Gains use exact rational arithmetic. Supply probabilities as fractions or exactly normalized decimals. The policy rejects misnormalized forecasts, repeated keys, covert extra input fields and unavailable scores except explicit withdrawals.

`allocate(queries, budgets)` returns one deterministic plan per requested cap. Index 0 retains the current list. Each other index chooses one action from that question's menu. A multiple-choice knapsack keeps only spend states whose reward strictly exceeds every cheaper state's reward. Each transition uses the previous question's states, so no plan can buy multiple alternatives on one question. Equal total reward favors lower cost, then smaller choices from the last question backwards. The exact frontier is bounded by the number of attainable integer costs and may grow large for finely discretized prices. This is one simultaneous decision with no inter-question effects, equal evaluation weights and additive costs. No dynamic replanning or shared setup discounts.

37716 passed all 15 [fixtures](../../tests/test_v35_route_value.py) in .21s pytest with a .01 GB sampled anonymous peak on the brief job. Every selected menu, cost and exact rational expectation matched exhaustive enumeration of 324 feasible or infeasible action combinations across 21 budget requests. Cases included zero-cost improvement, a skip-only menu, an out-of-budget action, a near-tie chain and a tie crossing rank 25. In two forecast events, visible probabilities changed and a key could be dropped. Relative to .70 initially, new credit 1/12 plus promotion .075 minus displacement .325 gave −1/6, so the plan skipped the action.

The two-question counterexample reproduced +.005 by taking the .90-risk query versus +.30 by taking the .60-risk one. The .90-risk action left .89 probability unserved. Promoting its .01-mass offer to first place displaced .05 expected credit and lost .04 net. A second case defeated greedy gain per unit cost. A .35 improvement at price 2 left room for just one .45 improvement at price 3. At budget 6 the optimal two price-3 actions gained .90 instead of .80.

### 2026-12-11 · Synthetic scale

37717 ran `python -m scripts.v35.route_value` with one CPU and 2G under cpujob. Code digest f7af9dd9 and fixture digest 35f1a1e7. .91 process CPU-s including imports, .154 GiB RSS and .072 GiB sampled anonymous. Sparse spend states with a packed choice history kept the working set small. No data loading or persistent artifact.

Each query had two simulated search outcomes. Prior missing probability and better-outcome probability each vary from .1 to .9. One new candidate gets .8 of the missing probability in the better outcome, .1 otherwise. The two visible leaders' probabilities move in opposite directions. The expansion ranker can place a new candidate above, equal to or below the leader. The synthetic comparator sorts decreasing prior missing mass, retaining input order at ties, and buys each affordable action. Both policies have the same hard cap.

| Policy | Slots spent of 2,828 | Expected RR25 |
| --- | ---: | ---: |
| No search | 0 | .437617 |
| Highest missing risk first | 2,827 | .516125 |
| Exact allocation | 2,828 | .532038 |

The synthetic advantage was +.015914. This is an arithmetic example on invented data. Normalization does not prove calibration or stop a caller from misrepresenting observed outcomes as predictions. Real use requires independently estimated event probabilities and conditional answer distributions available before spending, including failed generation and changes in existing ranks. Calibrate and evaluate on separate acquisition and chemical groups exposed to the same proposer. Use compute units that bound the actual marginal cost. The nested study's outside probability alone cannot supply these forecasts.

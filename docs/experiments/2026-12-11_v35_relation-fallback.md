---
date: 2026-12-11
line: v35
arm: relation-fallback
status: completed
result: "845 reused owners. Fully eligible 247 contribute −.162592 (76.73%) of strict recycled−Direct −.211912. Perfect per-owner choice reaches .795847 vs Direct .787209. Partial owners explain 75.02% of the smaller recycled−local loss."
topics: eval-protocol, shortlist, neural-ranker, prior-shift
code: scripts/v35/relation_fallback.py
scratch: data/tmp/v35_relation_fallback_20261211/
---

## 2026-12-11: relation-fallback (v35)

### 2026-12-11 · Registration after the signed outcomes

The records search found [37638 relation transfer](2026-12-11_v35_relation-transfer.md), [37341 slate judge](2026-12-11_v34_slate-judge.md), [channel limit](2026-12-11_board_channel-limit.md) and [source gate](2026-12-11_v35_source-gate.md). No previous relation-fallback record. The first report shows that four of five first-place losses for recycled versus local under strict exchange occur among 132 partially eligible owners. Does that also explain most of the much larger deficit of physical-only ordering versus Direct? This is a descriptive breakdown motivated by outcomes already seen. Predict the 247 wholly eligible owners contribute over half the weighted strict deficit against Direct. Expect a larger fraction of the smaller recycled versus local deficit from partial owners.

Allow only [the signed 37638 aggregate](../../data/tmp/v35_relation_transfer_20261211/report.json) 2838b19a. No candidate scores, per-owner outcomes, unblinded roles, raw masks, new fits, search or reordering. Keep the .85/.15 mixture on all 845 reused development owners. Study recycled versus Direct, local versus Direct as a control and recycled versus local to distinguish the smaller comparison. Use the two existing all-formula placements. Technical exchanges all available slots. Strict exchanges only eligible slots, with 247 complete, 132 partial and 466 entirely ineligible. Complete owners get the identical ordering under both placements. Entirely ineligible owners retain the baseline in the strict contrast.

Compute exact complete contributions from class-specific owner counts and means. Subtract from strict to identify the remaining partial contribution. The intermediate counterfactual retains Direct only for entirely ineligible owners and allows all slots on partial owners. The report has technical partial gross gains and losses without their cross-tabulation by member status. Bound their weighted effect using the two owner weights, observed gross totals and class capacities. Report the exact effect of also falling back on partial owners. For the two fixed policies, perfect hindsight selection separately by owner has an exact upper bound equal to baseline plus the published positive part of the paired difference. It cannot change a candidate list or any within-list ordering. Report how this differs from the previously measured arbitrary-permutation limit. Do not infer new confidence intervals by subtracting marginal interval endpoints.

Synthetic checks through cpujob, one CPU, 2G, 22s. Imports and small fixtures ~.7 CPU-s/.2 GiB minimum, estimate 1–5 CPU-s (.0014 CPU-h), .5 GiB RSS. Aggregate read via cpujob, one CPU, 1G, 14s, zero GPU. One authenticated JSON pass over 2.65 MB plus fixed sums ~.08 CPU-s and .05 GiB minimum. Predict .1–1.5 CPU-s (.00042 CPU-h) and .15 GiB RSS. Preserve only the small aggregate breakdown and source flags.

### 2026-12-11 · Aggregate result

37685 passed [four synthetic checks](../../tests/test_v35_relation_fallback.py) including explicit owner-level counterfactuals, .09 test seconds. 37688 [analysis](../../scripts/v35/relation_fallback.py) and [report](../../data/tmp/v35_relation_fallback_20261211/report.json) f14bcaf62a81af14ded5802b9f7be53adf0ee923564f3a74a97b539931e3c32a, 4,232 bytes. Process .060 CPU-s, .029 GiB RSS, zero GPU. The signed aggregate was the only data input.

| Strict contrast | 247 fully eligible | 132 partially eligible | 466 entirely ineligible | All 845 |
| --- | ---: | ---: | ---: | ---: |
| Recycled minus Direct | −.162592 | −.049320 | 0 | −.211912 |
| Local minus Direct | −.161473 | −.045962 | 0 | −.207435 |
| Recycled minus local | −.001118 | −.003358 | 0 | −.004476 |

Each entry is a contribution to the original mixture. The 203 members and 44 masked fully eligible owners contribute their respective differences in means multiplied by .85 × 203 / 607 and .15 × 44 / 238. That contribution is identical under technical and strict exchange. Fully eligible lists account for 76.73% of the strict recycled deficit against Direct and 77.84% for local. Partial lists account for 75.02% of the smaller difference between the two physical models. This concentration does not identify which prior exposures or other cohort differences caused these outcomes.

| Use of Direct | Recycled | Local |
| --- | ---: | ---: |
| None, technical all slots | .406455 | .408889 |
| Entirely ineligible owners only | [.568959,.607186] | [.573990,.610033] |
| Entirely ineligible owners and fixed slots on partial owners, observed strict | .575297 | .579774 |
| Entirely ineligible and all partial owners | .624617 | .625735 |
| Entirely ineligible, best strict order or Direct on each partial owner, physical order on complete owners | [.629832,.631715] | [.631221,.632959] |
| Best strict order or Direct independently for each owner | .795847 | .795853 |
| Best all-slot order or Direct independently for each owner | .809723 | .809568 |
| All owners | .787209 | .787209 |

Ranges bound the missing class cross-tabulations and are rounded outward. For example, to bound partial technical harm, multiply its reported unweighted mean by 132. Assign that total to the two per-owner weights .85 / 607 and .15 / 238, allowing each class to absorb at most its total harm less any net harm already required on complete lists. Apply the same argument to gains. This places the partial technical contribution in [−.055658,−.017431], at most 14.62% of the all-slot recycled deficit. Restricting which slots can move on those partial lists changes the mixed score by between −.031889 and +.006338 versus allowing all their slots. Its sign is unresolved. Falling back to Direct on the 466 entirely ineligible owners accounts for at least .162504 of the .168842 rise from technical to strict.

The perfect per-owner switch keeps each gross gain and avoids every loss. For strict recycled it preserves +.008639 and avoids .220550 of harm. For all slots it preserves +.022514 and avoids .403268 of harm. This is a label-assisted ceiling for those two specific orders. The [earlier perfect permutation](2026-12-11_v34_slate-inputs.md) could place the truth in any eligible slot for +.060827 strict and +.151665 all slots. The difference measures how little of that theoretical ordering gain is accessible by switching whole lists. No estimate of a learned gate or external score follows.

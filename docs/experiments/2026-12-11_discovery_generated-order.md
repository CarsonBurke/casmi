---
date: 2026-12-11
line: discovery
arm: generated-order
status: completed
result: "37810 held libraries 839. Permuting generated keys in fixed Direct slots Δ+.001434 [−.000179,+.003128], members unchanged, masked +.00956, six new paid hits. 17/31 writer-only have a generated first slot."
topics: writer, generation, decision-layer-2q, eval-protocol
code: scripts/discovery/generated_order.py
scratch: data/tmp/discovery_generated_order_20261211
---

## 2026-12-11 · Frozen score order within generated positions

### Registration after 37803, before this order is graded

[37789 and 37803](2026-12-11_discovery_origin-density.md) held catalogue/generated probability mass fixed. Generated-only reweighting G preserved every catalogue logit, but changed 21 member ranks by moving generated rivals. Four of five rescued firsts changed the identity of a generated winner. [Earlier historical work](2026-12-11_discovery_edit-transfer.md) distinguished generated order from odds. Searching 37789 with position allocation found no preceding test of [this policy](../ideas/generated-order.md). [37804](2026-12-11_discovery_uniform-grade.md) finds substantial sensitivity to the selected spelling. This test inherits that limitation.

**One intervention.** Freeze [37789](../../data/tmp/discovery_origin_density_20261211/receipt.json) and [37803](../../data/tmp/discovery_origin_density_20261211/frozen_parts.json), authenticated through the same code and release. No new proposal, likelihood, data, fit, adaptive policy choice, promotion or protected read. Construct the complete ordered Direct list D by descending original score with ascending canonical key on ties. Keep every catalogue position with its original key. In generated positions only, install generated keys sorted by the already fitted 37789 raw N ordering, also breaking ties by ascending key. Include all candidates, including below position 25 and every generated key with unchanged logit due to unavailable spelling. Call this S. Every key inherits the Direct score at its new position. Treat the explicit assignment as the issued order, since sorting the new score-key pairs from scratch could alter catalogue positions on exact ties. Report any such discrepancy and any difference between literal reciprocal rank and expectation under the canonical relative tie rule. Validate original orders, every source position, catalogue key, mass, score multiset and canonical identity. Identity when the ordering evidence is Direct itself.

Primary S−D expected canonical RR@25 on the 839 known-contact-family exclusions under whole-library transfer weighted .85 members / .15 masked. Also grade full 845 and original five-family-fold comparisons. Secondary S−G and S−B (the generated-only and two-source frozen likelihood updates), with G−D and B−D as controls. Use 8,192 paired draws of merged families per population, pointwise intervals for cells with at least 20 families, simultaneous exact intervals over all ten contrasts across both split types per population. Grade exposures, absent answers, writer-exclusive, shared NP, all original diagnostic groups and the small subset of members with generated answers separately. Gross changes, first and paid saves and losses. Source probabilities are the original group softmax shares before truncation, conditional on a retained answer and additionally with Direct's learned outside score on nonfallback owners. They express the scorer's beliefs. Count how often the first slot is generated, how many such slots are paid, and the theoretical upper bound from placing any retained generated answer into the best available generated slot on its owner's list. This oracle uses the answer only in the external judge. Missing targets stay zero, catalogue targets keep their exact position. Compute canonical expected and literal bounds. No target in the issuer. The small member subset is the only possible source of member rank movement.

**Lead's point forecasts** on 839 held libraries, separate from interval evidence. Δ+.0019 exact, +.0127 masked, exactly zero on members with 95% confidence for absolute change below .0001. Seventeen of 31 writer-only RR gains and zero new writer-only firsts. 80% chance of at least +.005 masked. These are post-37803 forecasts. Assessment remains exploratory on reused exposed populations. No inference of leaderboard gains.

**Resources.** Reconstruct the frozen signed scores once, one-pass grouped sorting and scoring per variant, no fitting. [37803](2026-12-11_discovery_origin-density.md) required 3.64 CPU-s. Forecast 3–10 CPU-s, .9 GiB peak RSS vs ~2 CPU-s and .65 GiB for authenticated controls, sort and family statistics. CPUjob 2 CPUs 3G 31s. Separate synthetic tests under a single cpujob with 1 CPU 2G 25s, .8–4 CPU-s, .4 GiB peak against .6 CPU-s and .2 GiB import floor. Zero GPU. Persist one aggregate only.

### 2026-12-11 · 37810 frozen order

37808 passed five synthetic [tests](../../tests/test_discovery_generated_order.py), including a cross-channel tie, entrants from outside the top 25, posterior conservation, and an oracle checked by exhaustive assignment. .650 CPU-s and .266 GiB RSS. [37810](../../scripts/discovery/generated_order_grade.py) authenticated the [issuer](../../scripts/discovery/generated_order.py), previous releases, origin classifications, active ranking hashes and scores. [Aggregate](../../data/tmp/discovery_generated_order_20261211/receipt.json) SHA-256 `b3ef5cf3921d840d6a3b15e8460455349e621620afb9a56bb512c125e23120dc`, 667,548 bytes. Process 2.89 CPU-s including imports, 2.19 scoped CPU-s, .875 GiB peak RSS and .686 GiB sampled anonymous. No GPU, model fitting or deployment change.

**Primary.** After removing six owners in three known contact families, S moved Direct from .781177 to .782611 on 839 held by library. Δ+.001434 [−.000179,+.003128], simultaneous [−.000814,+.003681]. The estimate is positive and inconclusive. No member changed expected RR or paid rank. Catalogue keys are protected by construction. The two represented members whose answers were generated remained at rank one across all four views. S gained six paid masked hits and dropped zero. All gains and harms were on generated targets.

| S vs D | Exact Δ [paired 95%] | Simultaneous 95% | Masked Δ | V5-only Δ | Exact oracle |
|---|---:|---:|---:|---:|---:|
| 839 libraries | +.001434 [−.000179,+.003128] | [−.000814,+.003681] | +.009559 | +.040141 | .801196 |
| 839 family folds | +.001540 [−.000294,+.003635] | [−.001135,+.004214] | +.010266 | +.057473 | .805920 |
| 845 libraries | +.001668 [+.000296,+.003257] | [−.000336,+.003672] | +.011119 | +.036296 | .798777 |
| 845 family folds | +.002017 [+.000073,+.004298] | [−.000834,+.004868] | +.013444 | +.071899 | .805662 |

| 839 libraries | Exact Δ [paired 95%] | Simultaneous 95% | Members Δ | Masked Δ |
|---|---:|---:|---:|---:|
| S−D | +.001434 [−.000179,+.003128] | [−.000814,+.003681] | .000000 | +.009559 |
| S−G | +.000352 [−.001396,+.002403] | [−.002269,+.002973] | +.001666 | −.007096 |
| S−B | +.000325 [−.001716,+.002684] | [−.002680,+.003329] | +.001704 | −.007489 |
| G−D | +.001082 [−.001524,+.003632] | [−.002455,+.004618] | −.001666 | +.016655 |
| B−D | +.001109 [−.001703,+.003865] | [−.002712,+.004930] | −.001704 | +.017048 |

G updates only generated logits using 37789 raw N, B updates both sources, and S applies only the generated ordering. The intervals cover paired family variation conditional on the fitted coefficients. Simultaneous bands cover the ten preregistered comparisons within each roster. Older experiments and the follow-up decision on this exposed panel lie outside that correction.

**Reachable movement.** The oracle places a retained generated answer in the first available generated position. That position maximizes expected reciprocal rank because both edges of the relative tie band increase monotonically with score. A missing answer remains zero and every catalogue answer stays fixed. Results below are on 839, held libraries. Subset intervals are pointwise.

| Group | D | S | Oracle | S−D [95%] | RR wins / harms | First saved / lost | Paid saved / lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Members 604 | .81223 | .81223 | .81223 | .00000 [0,0] | 0 / 0 | 0 / 0 | 0 / 0 |
| Masked 235 | .60521 | .61477 | .73867 | +.00956 [−.00120,+.02085] | 25 / 9 | 4 / 2 | 6 / 0 |
| Masked NP 94 | .50651 | .51273 | .56695 | +.00623 [−.01118,+.02240] | 10 / 6 | 1 / 1 | 1 / 0 |
| Shared NP 69 | .57473 | .59263 | .62502 | +.01790 [+.00377,+.03505] | 9 / 2 | 1 / 0 | 1 / 0 |
| Enveda masked 141 | .67101 | .68279 | .85315 | +.01178 [−.00172,+.02762] | 15 / 3 | 3 / 1 | 5 / 0 |
| V5-only 31 | .12887 | .16901 | .66004 | +.04014 [+.01485,+.07788] | 13 / 1 | 1 / 0 | 5 / 0 |
| Historical writer-only 88 | .74663 | .76168 | .92702 | +.01506 [+.00232,+.03313] | 9 / 1 | 2 / 0 | 3 / 0 |

S gained 3.612 gross RR points and lost 1.366. On masked owners it moved firsts 114→116 out of 151 attainable and paid hits 205→211 out of 218 attainable. Of the 31 V5-only answers, 17 have a generated first position, all from the 28 Enveda answers. S changed their firsts 0→1 and paid 20→25. The three NP V5-only answers had zero generated first positions and already held the best available generated ranks. On all 32 before excluding contact families, S gave 14 wins and no harms with libraries held, firsts 0→1, paid 24→25. On ordinary folds, 14 wins and one harm, firsts 0→2, paid 28→28. The lead's forecast on member preservation held, the 17 RR wins forecast exceeded the observed 13 on 31, and one new first contradicts the zero-first prediction. The main bottleneck for V5-only Enveda is discrimination among generated candidates. Distinguishing shared NP answers also requires improving the origin ranking, given the .62502 fixed-order upper bound there.

**Slot and probability checks.** On the primary 839, S replaced 14,660 generated identities including 8,421 paid positions and changed 826 owners' complete lists. Every catalogue position was identical. Only 34 owners changed answer RR. Each view had one exact adjacent pair tied in Direct score, no cross-source ties, no discrepancy between literal and expected S RR and no paid-list difference under a fresh score-key sort. An exact tie spanning sources can break that last equivalence in general. The issuer therefore returns the explicit permutation. The largest posterior drift was 3.00e−15 in all views.

| 839 libraries | First position generated | Generated paid slots | Mean P(generated given retained) | Mean P(generated) | Mean P(outside) |
|---|---:|---:|---:|---:|---:|
| All | 181 / 839 | 11,003 | .29153 | .27116 | .07342 |
| Members | 25 / 604 | 7,652 | .14355 | .12836 | .07278 |
| Masked | 156 / 235 | 3,351 | .67186 | .63756 | .07506 |
| Masked NP | 36 / 94 | 1,108 | .42049 | .38931 | .08819 |
| Enveda masked | 120 / 141 | 2,243 | .83945 | .80306 | .06630 |
| V5-only masked | 17 / 31 | 395 | .56164 | .49754 | .15590 |

The outside-inclusive columns omit one member on which Direct used its search fallback. These are model beliefs under the given pricing and support. A generated position does not imply an available correct generated key. This intervention preserves the full source probability profiles and avoids the observed catalogue displacement. It retains the [spelling dependence](2026-12-11_discovery_uniform-grade.md) and source misallocation of its inputs. The fixed-position oracle's remaining +.01859 exact over S is a ceiling under this development support. It says nothing about achievable generalization or submission score. No promotion.

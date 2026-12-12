---
date: 2026-12-11
line: v35
arm: collision-grade
status: completed
result: "3/238 masked answers have equal-fingerprint rivals. Oracle reorder +.00280, observed Δ0. Of +.22621 historical transfer on shared NP97 formula slots, channel sequence contributes +.20412 vs −.06212 on Enveda141."
topics: eval-protocol, metric-key, shortlist, forward-model
code: scripts/v35/collision_grade.py
scratch: data/tmp/v35_collision_grade_20261211/
---

## 2026-12-11: collision-grade (v35)

### 2026-12-11 · Before reading any direction

[36962](2026-12-11_v34_slate-drawings.md) found 12,403 equal Morgan and formula pairs on 147 owners where the graph representation distinguished every pair. [37110](2026-12-11_v34_slate-model.md) found that corrected physical rankings alone scored far below Direct on the full development roster. [The historical transfer](2026-12-11_discovery_incumbent-transfer.md) recovered much of the masked shortfall on a different recipient by changing order between proposal channels. Test how much of the gap on the frozen Direct recipient can come specifically from the observed fingerprint collisions. Predict less than .01 masked RR25 recovered by importing only v13 collision order, and more from changing order on all shared slots. Predict physical conditional direction below Direct on the complete observed collisions. No fitting, issuer, proposal, protected read or model execution.

Recover connected, complete equal-mask cliques from the signed pair table before consulting the judge. Keep the original formula policy. Independently authenticate the corrected raw and conditional vectors from 37110 and the historical raw-window v13 order through the tail, checking the issued top 25. Exchange existing Direct scores within those groups only. Compare physical direction on all such slots and restrict both historical and physical exchanges to identical shared slots. Keep missing keys and unshared rivals in place. Check all endpoints and repeat using the strict ancestry masks of the original judge. Report complete ancestry separately. Count eligible and absent keys, owners, opportunity, pair direction with half ties and equal owner weighting, and best possible within-group improvement as a label-only bound. For context transfer the historical order across all shared Direct slots and within shared formulas. Different key populations preclude interpreting the full v13 gap as ordering.

Use the original 845 development owners. Compare expected RR25 on 607 members and 238 masked with .85 and .15 weights and retained misses at zero. Preserve NP and Enveda masked slices, paired intervals from 8,192 shared draws of 581 families, and gross gains and losses. Historical scores are exposed. All changes are conditional diagnostics. No promotion or primary leaderboard inference.

Synthetic tests and one archive read under cpujob 2 CPUs, zero GPU. Tests floor ~1 CPU-s and .3 GiB for imports, expect 2–7 CPU-s (.002 CPU-h) and .7 GiB RSS, 2G cap 30s. Read floor one signed projected key read, measured tape checks and family sums, ~2 CPU-s and .65 GiB. Expect 4–14 CPU-s (.004 CPU-h), 1.1 GiB RSS, 2G cap 40s. Keep only an aggregate report.

### 2026-12-11 · Collision direction

37208, [aggregate report](../../data/tmp/v35_collision_grade_20261211/report.json) 40ec8ea8, ran in 2.37 CPU-s, .702 GiB RSS and .447 GiB anonymous. 37201 passed six fixtures including missing keys, incomplete groups, rank ties at 25 and asymmetric group sizes. Reproduce with python -m scripts.v35.collision_grade. The same 12,403 edges form 501 complete groups on 147 owners. Direct and raw-window v13 have 34,615 and 421,417 owner and key pairs, sharing 16,571. In the 2,211 collision slots, 1,655 have a v13 rank, 1,614 have a shared rival and 293 groups remain comparable.

Only 31 edges on 12 masked owners are collisions. Exactly three edges involve an answer, all NP. All four orderings score 2/3 and changing their order gives no RR change. Even assigning the answer the highest occupied score of its collision group can recover just one top answer, +.00280 on 238 masked. Among 207 shared answers outside these collisions, historical v13 wins 73 and Direct wins 41 on their complete original orders. Among the three shared collision answers, v13 wins zero and Direct wins two. Additional masked answers occur on Direct alone in 11, v13 alone in nine and neither in eight.

For 607 members there are 64 collision answers in only 15 families. Two lack a v13 key and one lacks any shared rival. Across all 845, the 695 answer and rival pairs shared between issuers cover 64 owners in 17 families. Equal owner weight gives .9343 Direct, .9324 v13, .7494 raw and .7341 conditional. On 24 of those edges v13 alone beats Direct and conditional agrees with the answer on 12. On 25 Direct alone wins, and conditional agrees on nine. Across all 729 observed answer edges conditional gets .7269 against .9385 Direct, with 4 owner RR gains and 36 losses, one top rescue and 28 top losses. Strict ancestry leaves 34 answer edges on 15 owners. Among the 247 complete strict owners, just 12 supply a judged collision, with .6250 conditional and .9167 Direct. These direction counts cannot distinguish modest effects.

| Change from fixed Direct | Members | Masked | Exact | Exact paired 95% |
|---|---:|---:|---:|---:|
| Conditional on all collisions | −.03413 | 0 | −.02901 | [−.05716,−.00429] |
| Conditional on shared collisions | −.03028 | 0 | −.02573 | [−.05213,−.00317] |
| Historical on shared collisions | −.00134 | 0 | −.00114 | [−.00356,+.00162] |
| All collisions, label-only bound | +.01318 | +.00280 | +.01163 | [0,+.02782] |
| Historical on shared same-formula positions | −.00384 | +.06333 | +.00623 | [−.00860,+.02207] |
| Historical on all shared positions | −.00290 | +.06613 | +.00746 | [−.00761,+.02383] |
| Historical native slate including coverage differences | −.01947 | +.06566 | −.00670 | [−.02642,+.01544] |

All exact simultaneous intervals include zero. Historical order on the shared positions of each formula gives +.06333 [.01392,.11088] masked, +.22621 [.15218,.29646] on 97 NP and −.04872 [−.10246,+.00528] on 141 Enveda-180. The assignment never inserts a missing answer or removes unshared distractors. A specialist for exact inverse collisions alone has little opportunity on the masked development issue. This does not bound other uses of improved identity features, such as proposal recall or discrimination among similar fingerprints.

### 2026-12-11 · Separating channel sequence and identity within a formula

The [historical partition experiment](2026-12-11_discovery_leader-channel.md) used v13 channels on v32 and global recipients. [Global offsets](2026-12-11_board_channel-limit.md) failed to retain member accuracy. Identify which same-formula rearrangements account for the large historical shift on Direct. Keep the same Direct positions, only the shared canonical keys, the current Direct catalogue versus generated indicator for each and the original formula grouping. For each frozen donor, cross the sequence of proposal channels with order within each channel in a two-by-two permutation. Average contributions across the two switch orders. Verify joint output against 37208 and incumbent scores first. Include raw and conditional corrected physical directions over those identical keys and a strict ancestry sensitivity. No fitting, training examples, extracted donor grades or change in policy.

Predict that the historical channel sequence explains more of the masked NP shift than within-channel changes. This separates identity ordering from rearranging the sources of the leading answers. It cannot tell us which input would reproduce those decisions. Use the prior family bootstrap and same CPU budgets for one synthetic test and one new read. Keep an aggregate only under the same scratch directory.

### 2026-12-11 · Which component of the order moves credit

37230 [aggregate report](../../data/tmp/v35_collision_grade_20261211/channels.json) d2ab26d4, 2.26 CPU-s, .681 GiB RSS and .471 GiB anonymous. Reproduce with python -m scripts.v35.collision_grade_channels. 37227 passed nine fixtures. Incumbent and historical joint orders reproduced. Each contribution below averages the marginal RR25 change across both switch orders. The effects add to the joint change up to rounding. Within each common formula, the sequence switch assigns the Direct catalogue and generated queues to slots in the order observed under the donor. The within switch replaces the order inside each queue. Both preserve the existing Direct channel of each key and the positions of every unshared candidate.

| Same-formula historical contribution | Channel sequence, paired 95% | Order within channels, paired 95% |
|---|---:|---:|
| Masked NP, 97 | +.20412 [.13693,.26680] | +.02209 [−.01036,.05949] |
| Masked Enveda-180, 141 | −.06212 [−.09878,−.02474] | +.01341 [−.02329,.05108] |
| Masked, 238 | +.04639 [.00423,.08618] | +.01695 [−.00866,.04443] |
| Members, 607 | +.00214 [−.00483,.01085] | −.00598 [−.01893,.00861] |
| Exact mix, 845 | +.00878 [−.00052,.01936] | −.00254 [−.01464,.01123] |

On NP alone, changing only sequence gives +.18687 and changing only within order gives +.00485. Together +.22621, hence an interaction of +.03449. Under strict ancestry the corresponding average sequence contribution on the same 97 denominator is +.08975, with prohibited keys held in place. On all 247 complete strict owners, sequence contributes +.01316 [−.00108,+.02865] unweighted.

On the identical observed positions, conditional physical sequence contributes +.02057 [−.04140,+.07883] NP, +.01479 Enveda-180 and −.17293 members. Within-channel movement costs .17769 NP and .17501 members. The raw physical sequence gives −.00201 NP and −.19101 members. The mask collision count had overstated the opportunity for a specialist, and the historical sequence effect reverses across masked sources. Test context for the relative credibility of catalogue and generated leaders within an observed formula, with separate library holdouts and member checks. This retrospective partition relies on an [exposed historical issuer](2026-12-11_discovery_historical-exposure.md). It identifies where credit moves and cannot identify a deployable feature or the unseen direction of the change.

---
date: 2026-12-12
line: discovery
arm: mask-offset
status: completed
result: 41730, 41733. 4411 payable held FIT views, conditional source and H site vs constant with joint DB RR .59954→.60694, delta [.00495,.00982], NLL 1.96538→1.86343, withdrawn firsts 7→23 of 456.
topics: inverse, generation, training-recipe, eval-protocol
code: scripts/discovery/rival_offset*.py
scratch: data/tmp/discovery_rival_offset_20261212/
---

## 2026-12-12: mask-offset (discovery)

Search mask-offset empty, rival-offset found unrelated [37863](2026-12-11_discovery_rival-offset.md). Source odds and intervene found [35964](2026-12-11_v33_context-separation.md), [38331](2026-12-12_discovery_unified-conditional.md) and [41705](2026-12-12_discovery_atom-intervene.md). [41716](2026-12-12_discovery_rival-mask.md) raw H prices frequently displace valid listed winners. A fixed H penalty largely sacrifices generated winners. Estimate the [donor-mask](../ideas/donor-mask.md) source odds and conditional H placement distribution from observable competition. No graph network retraining or protected roles in this experiment.

Use exactly 41705 mixed-view selection, with repeated recipients and oversampled recovered answers by design. Require upstream owner, label, position and raw price byte parity. Hold out the same 4,411 validation examples. Fit solely within each active upstream receiving fold 1–4 to prevent teacher or calibration feedback. For training predictions exclude that entire family partition in addition to excluding every held family. Use four secondary partitions and a separate all-training estimate within each receiving fold for held rows. Do not expose role, target, physical positions, IDs, deletion indicator, intervention index, absolute support from former views or full-owner labels to the likelihood. Same model inputs on available offers in all three observation laws. No serving claim outside this sampling policy.

Constant arm leaves original DB order and unnormalized differences intact. Anchor H raw native against the visible maximum DB native and match the top DB joint score, then fit one scalar H penalty by list NLL. Conditional arm keeps the same joint DB differences, models H choice by ridge conditional logit on native scores, donor and cross-donor competition, surviving spectral agreement and local H topology, and source odds by shallow boosted trees on visible parent and sibling features. Infer probabilities in disjoint DB or H sets then multiply by their source probability. Preserve the frozen DB scores within each arm. Primary total view NLL and RR@25, report split strata, generated selections and intact losses separately plus paired conditional family intervals. Predict at least .04 held NLL reduction vs constant, ≥.007 held RR gain, ≥30 recovered firsts and under 30 lost intact firsts. Class distribution is fixed by answer-conditioned training, unrelated to leaderboard class frequency.

CPU release 4 CPUs 5 GiB 138s .04 CPU-h 2.5 GiB RSS/1.7 anonymous vs .36 GiB signed products plus .2 GiB compact geometry and .38 GiB dense features, 20 fits of ~14k examples, ≤4,000 groups of 8 choices in any H fit. Floor 72k examples × 23 slots, three selection orders, 20 disjoint training horizons, sparse 12-20 active leaf evaluations per histogram, small linear systems and SHA guards. Parallel fit worker threads share read-only features, native math single-threaded. Score audit 2 CPUs 3 GiB 48s .006 CPU-h 1.5 GiB RSS/.9 anonymous for two 72k × 23 matrices plus native, family sums, checks and 8,192 family sign multipliers. One-file fixture 2 GiB 32s .003 CPU-h with .6 imports/.9 RSS.

### 2026-12-12: Cross-fitted release

[41730 receipt](../../data/tmp/discovery_rival_offset_20261212/release.json) 4247cfd5f0a608d999c9a49ffedd1e488a6cb5494f460b315272993084838218. All four upstream hashes and all six stratum counts agree. [Coefficients and models](../../data/tmp/discovery_rival_offset_20261212/models.json), [offsets](../../data/tmp/discovery_rival_offset_20261212/offsets.npz). CPU 8.64s scope 12.79s process, 2.78 GiB main RSS/1.16 anonymous. 3.86s setup, 1.33s fits, 100 trees, ≤9 leaves, 62 active-source features, 37 candidate terms per H. Constant penalty 3.357–3.431 across the twenty estimates. Active premerge duplicates resolved via key equality, counts computed against visible DB or edit positions only. H endpoint data gathered only from the active parents. Retain all DB joint logit differences. Conditional H and source distributions normalized explicitly, no candidate class tokens given to the likelihood.

[41733 grade](../../data/tmp/discovery_rival_offset_20261212/grade.json) d166518187b03a35919ae17a0626ad04a3de1065165d600917eaebf20d9fc219. Checked every donor-set and prediction-set hash, exclusions by upstream route, validation and family, direct replay via 41700, within-DB order offsets. 7.12 scope CPU-s 1.17 GiB RSS/.69 anonymous. 41739 three fixtures passed .51 GiB anonymous. Independent review found no direct label, physical indexing or family assignment issue. Downstream atom models that pool receiving folds may consume a menu or prior produced with indirect supervision from other families held for this validation. This result measures the conditionally cross-fitted prior on these menus. No claim of independence through a subsequently pooled model.

| Held mixed views | RR@25 | NLL | First | H selected | Correct H |
|---|---:|---:|---:|---:|---:|
| Native only | .32285 | 3.10826 | 698 | 2882 | 147 |
| Constant H and joint DB | .59954 | 1.96538 | 1975 | 51 | 7 |
| Learned source | .60574 | 1.87870 | 1997 | 58 | 24 |
| Learned source and site | .60694 | 1.86343 | 1994 | 61 | 23 |

Held 4,411 payable views, paired sign multiplier 8,192 draws by family with fixed predictions, 95% pointwise intervals. Learned source and site vs constant Δ RR +.00740 [.00495,.00982], Δ NLL −.10195 [−.11923,−.08503]. Of that NLL reduction .08668 comes from source. 456 withdrawn views .19319→.27062 [.05967,.09612] for the difference, NLL 4.19405→3.34308, 7→23 firsts below the threshold forecast of 30. Intact 3,537 .64514→.64441 [−.00269,.00123], 1,750→1,754 firsts. Controls 418 .65693→.65673. Training mixed 67,741 .60136→.60897, NLL 1.94946→1.85619. Masked positives disproportionately reflect original highly ranked leaders. Treat the mixed prior as a residual learning control on exactly that sampling law. No natural discovery or leaderboard inference.

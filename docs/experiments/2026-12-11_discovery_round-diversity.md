---
date: 2026-12-11
line: discovery
arm: round-diversity
status: running
result: unknown
topics: inverse, architecture, eval-protocol, metric-key
code: scripts/discovery/round_diversity.py
scratch: data/tmp/discovery_round_diversity_20261211/
---

## 2026-12-11 · Is there complementary evidence across the inverse treatments?

The records search for ensemble RR@25 found [a five-Forward gain of .02485 on historical W1](2026-11-28_ideate-system_forward-checkpoint-ensemble.md), with different data and different models. In [38204](2026-12-11_discovery_round-grade.md), catalogue .52845, pair .53156, views .53135, smooth .52984, regular .52534, local .48794 and combined .50115 all use the same score units. Those standalone outcomes are known and motivate this exploratory test. No parameter fitting, sweeps over subsets, owner selection or label-adapted scaling. No independent, leaderboard or deployment inference.

Use all seven signed [38199](2026-12-11_discovery_round-issue.md) score rows with prespecified arithmetic means over unrounded candidate scores (sum in float64, then round the mean once to float32). Core = catalogue, pair, smooth, views. Plain = core plus regular, i.e. all ordinary architectures. Without local = plain plus combined. All = without local plus local. Treat core as informed by the initial results. Compare each mean against catalogue, pair and views. Additionally compare all against plain and without local, and plain against core. Fifteen paired contrasts, one 95% simultaneous max standardized bootstrap interval across contrasts for overall RR@25, preserving 4,096 paired family draws, 18,038 TRAIN development owners on provided formulas with 446 unavailable targets and the original target-relative tie convention. Verify each standalone count against the 38204 physical order contract. All additional cells descriptive with per-metric simultaneous intervals. Replicate near .65 and .80, 438 reciprocal pairs and 169 exact condition matches. Scope limited to existing TRAIN grade. Do not grade sealed or raw evaluation cases.

Inspect owner RR correlations, per-owner best RR across the frozen readers as an oracle of *selection*, uniqueness of strict firsts and overlap of errors. A best-reader oracle uses outcomes and tells us how much structure diversity a selector would have to exploit. An average may rank a candidate first without any member of the average ranking it first. Quantify both directions of that effect. Do not infer conditional independence from diversity.

Before opening the tapes I expect core .548, plain .549 and all .546. I expect all seven to add at least .01 against pair, though local alone should contribute under .003 when added last. I predict pair vs catalogue owner RR correlation >.8, and >100 owners on which the two interaction models supply a strict first and none of the five regular models do. Expect at least 50/169 both correct for core. Increasing first coverage with no aggregate gain would point to difficult evidence arbitration. Little complementary coverage would point upstream of the changed training policy.

**Costs.** Reuse signed raw scores, controls, nearest and acquisition ledgers only. A single aggregated output, no new dense tape. CPU fixtures, 2 CPUs, 3 GiB cap 30s, expected 2–6 CPU-s vs 1.7s/.45 GiB import floor, 1.1 GiB RSS. Full calculation via cpujob 2 CPUs, 4 GiB cap 40s with native pools at 1. Predict 5–16 CPU-s (.0045 CPU-h), 1.7 GiB peak process RSS, .8 GiB anonymous. Lower bound ~3s, .55 GiB for authenticating 2.47 GB in one physical pass and reducing 88,171,434 scores per model, based on 38204. Stream bounded groups of owner rows. No GPU.

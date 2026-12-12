---
date: 2026-12-12
line: discovery
arm: portfolio-ceiling
status: completed
result: "41855 answer-aware v13 versus six full system choices gains W1 +.10026, H1 +.09445, NP500 +.05809. Margin rule +.04786,+.01938,−.01673. Only .0061 and .0005 gross beyond paid H1 and NP500."
topics: dev-panels, eval-protocol, decision-layer-2q
code: scripts/discovery/portfolio_ceiling.py
scratch: data/tmp/discovery_portfolio_ceiling_20261212/
---

## 2026-12-12: portfolio-ceiling (discovery)

### 2026-12-12 · How much independent credit do the full earlier systems have?

Searches for portfolio ceiling, source_open, v13 v18, SU37, head oracle, equal-sawri and best of found [38018](2026-12-11_discovery_rank-interaction-oracle.md) +.04753 from oracle choice of 14 policies on a common slate of 839, [36036](2026-12-11_board_domain-replay.md) historical domain shift and [41475](2026-12-12_discovery_challenger-stress.md) conditional challenger slots. This extends the portfolio falsifier across entire issuer outputs with different proposal and scoring policies. [Five engines](2026-12-06_specworld_issuer-v23-equal-sawri.md), [late posterior](2026-12-07_specworld_v18-su36-fusion.md) and v19 already have signed or archived RR25. The question concerns complete replacement of v13 on selected owners, unmodified outputs only. It does not bound hybrids rescoring candidates or new models. Never equate a miss in the 25 with absence from search.

Freeze six complete policies SU34 v16 final, SU35.1 v17 arm4, SU36 v18 A and C, v18 D, SU37 v19 A. Add v23 G round 4 and v32 coalesced equal-SAwri on W1 only. Require legacy owner key match, qid-join archived metric-key credits for exposed W1 845 only, H1 154, NP500 500. Validate v32 versus the ledger, H1 and NP500 v18 A aggregate. Preserve each native metric and W1 85/15. Compare gross recoverable RR by answer-aware maximum to best single and to choosing one policy per quintile of v13 first–second gap with labels. Price the latter with honest transport too, choosing the best on the other two panels with equal panel weights after cross-panel shared truth exclusion. Gap ranks are within-panel quantiles, requiring no labels. Report gross gain, damage, full replacement and per-arm unique marginal, especially gains when v13 paid nothing. Include separate W1 masked NP and Enveda-180, members and controls.

Stress the v13 owner oracle under hypothetical .440 correct, .529 total, reach .70149, .78944 or .888 from the earlier [v7 probes](2026-12-11_board_target-premise.md), exponentially tilting the exposed paid-tail weights to the implied mean RR at each point. This assumes within-rank transfer and a particular distribution across tail ranks, potentially badly wrong. Separate paid-tail contribution and hypothetical miss projection. Tight bounds allowing arbitrary mixtures of the observed tail rank means stress the tilt. Report effective sample sizes. These are neither measured v13 probes nor public forecasts. Predict gross +.055 W1, +.095 H1, +.035 NP500, net transfer ≤.01 on at least two panels, <.121 transported gross at central reach on at least two. Larger gross would motivate obtaining label-free candidate disagreements before committing to a stacked issuer. All exposed and repeatedly selected with shared model ancestry, no independent significance, protected reads, new submissions or promotion.

One profile on H1 with exact synthetic checks, then full aggregation. Two threads, 1G each, predicted .001 CPU-h and .002 CPU-h, 0 GPU-s, ≤.3 GiB RSS (.21 GiB anonymous) each, 12s limit. Minimum imports plus 25 tiny projected parquet reads, ~.4 CPU-s and .11 GiB, no score regeneration or huge rank scans. Solve the two-moment LP by every possible two-rank support among 24.

### 2026-12-12 · Profile

41845 [H1 projection](../../data/tmp/discovery_portfolio_ceiling_20261212/profile.json) .554422→.648876 with privileged choice. CPU 1.16s, .755 GiB peak RSS/.393 anon. Importing a five-line archive helper transitively loaded torch. Remove that import for the full pass, leaving scoring fixed. Projected .27 GiB and .8 CPU-s including startup.

41849 failed before the W1 outcome join, the margin precondition rejected 25 empty and one singleton offer set. Use separate empty and singleton buckets and compute eligible quantiles only on the remaining 819. For held transfer with zero empty or singleton examples in training, route empty to v18 D and singletons to v13. This is a separately declared coverage rescue. No changes to the portfolio or stress. Same resources.

41852 rejected 282 differing W1 credits. Two different systems carry the v32 string. The [Dec 6 SpecWorld issuer v3.2](2026-12-06_specworld_issuer-v32-5eng-e2e.md) is the one in the named coalesced archive, recorded as v15.9 by [36036](2026-12-11_board_domain-replay.md) and using its own external pair. The ledger v32 is a [Dec 11 model](2026-12-11_v32_full-5fold-eval-and-anchor.md). Require exact match to the v15.9 archived pair hash pinned by 36036. Retain the same eight source files and no other systems or outcomes. Same resources.

### 2026-12-12 · Replacement and rank stress

[41855 report](../../data/tmp/discovery_portfolio_ceiling_20261212/report.json) d5a4b3f6, .708 CPU-s, .251 GiB RSS and .091 anon, 0 GPU. Exact old metric keys match across all 1,499 chosen qids. The SpecWorld v3.2 scores match the pinned v15.9 pair vector. Baselines replayed to 5 decimals. Peer review flagged the empty case in parallel, verified alignment and noted that the moment limits apply solely to paid tails. These are literal output policy choices. Oracle columns include a privileged decision per owner.

| panel | v13 | oracle | paid gain | unpaid gain | best fixed gain | fit quintiles on target | fit on other two |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1 845 | .78051 | .88077 | .0701 | .0301 | .0564 | .06228 | .04786 |
| H1 154 | .55442 | .64888 | .0884 | .0061 | .0364 | .04723 | .01938 |
| NP500 500 | .83485 | .89294 | .0576 | .0005 | .0000 | .00832 | −.01673 |

W1 exceeded the predicted gain. Including two more systems raises its maximum to .8888. On 349 PUB members .0601 unpaid and .1014 paid over .6844. On 99 NP members .0023 unpaid and zero paid over .9798. On masked NP .1117 paid and .0103 unpaid over .7655, on masked E180 .1413 paid and .0095 unpaid over .6242. Empty raw replays earn .4547 if optimally routed. The earlier [raw filter](2026-12-11_discovery_upstream-loss.md) retains oracle features and cannot add fresh proposals. A live rescue should not be assumed. On H1/NP500 the public-facing question is more about order than proposal access within this portfolio. Every old fixed policy loses on NP500 by .0165 to .0201. Even within H1, the entire six-model set only adds .010 beyond the strongest single challenger when an oracle arbitrates against v13.

At .78944 hypothetical reach, the tilted paid gains are .12167/.07822/.09732 and unpaid .07441/.00860/.00281 (W1/H1/NP500). Paid effective samples 138/61/73, miss counts 73/23/20. Under free tail rank mix at the same mean the paid gains range .04561–.19682/.02897–.15021/.05102–.23542. Extreme weights on tiny rank groups can dominate. No public bound follows. Two of three point transports fail +.121 even with flawless choice among these outputs.

### 2026-12-12 · Release identity caveat

[36036](2026-12-11_board_domain-replay.md) and the [transfer table](2026-12-11_board_transfer-table.md) use the v3.2 equal-evidence scores as the v15.9 arm. Here those scores beat v13 by .0537 weighted and .0857 in PUB members despite public −.034. The [local release header](../../data/tmp/v15_5_kaggle_dataset_20261208/casmi-v15-release.json) cited by that table pins C1 v6 36f590dd. Job 33648 specifies C1 v5 c16d8114. Both files have issuer metadata SHA c6eaeee7. Metadata parity cannot establish model parity. Archived session e62a1d68 reported clean completion. Commit 8067f3583 may have removed the last nine predictions for 400 rows even on success. At reported .495 the most a deleted key at rank ≥17 could have cost would be .505/17 = .02971, assuming one rewarded answer per owner. This alone cannot close .034. Neither this contrast nor any retrospective calibration establishes which differences moved the score.

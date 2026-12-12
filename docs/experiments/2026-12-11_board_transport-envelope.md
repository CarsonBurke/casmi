---
date: 2026-12-11
line: board
arm: transport-envelope
status: completed
result: "Across 22 public releases any monotone C1, C2, masked-C3 map misses at least one by ≥.056. With free family offsets 3 of 40 held-out signs are forced and one is wrong. Split C2 lowers winner regret but misses v13."
topics: board-probes, dev-panels, eval-protocol, prior-shift
code: src/casmi/eval/transport.py
scratch: data/tmp/transport_envelope_20261211/report.json
---

## 2026-12-11: transport-envelope (board)

### 2026-12-11 · Protocol before arithmetic

Test [the transport envelope](../ideas/panel-transport-envelope.md) on all 22 public releases from [the family replay](2026-12-11_board_blind-replay.md) using its pinned archive and five fixed lineages. Public scores and the published [transfer table](2026-12-11_board_transfer-table.md) have already been seen. Historical panel cells are proxies under heterogeneous conditions. Only one release chain had complete issued W1 replays in [the exact audit](2026-11-28_ideate-chem_board-panel-transfer.md). [Near-arm regret](2026-11-28_ideate-system_transfer-regret.md) shows why even good long-range correlation need not choose the best release. No data from the visible placeholder, hidden test or sealed owner cohort.

Use C1, C2 and the 238 masked C3 as the primary three coordinates, expected reciprocal rank at 25 as recorded by the archive. Also report the existing split into C1, natural-product and other C2, C3, and both one-dimensional mixtures. All modern releases must use the v13-conditioned full-prior archive row. Older rows retain their original conditions. No truth clearing controls enter fitting.

For each representation identify every pair for which a better public score coincides with no higher score on any coordinate. Half the largest such public inversion is a floor on maximum absolute error for **any** increasing calibration. Also consider all increasing mappings with slope at most one in maximum norm. This includes every mixture of the coordinates with nonnegative weights summing to at most one. Write D(i,j) for the largest positive coordinate increment of i over j, or zero. The least possible uniform residual radius is half the largest violation of public(i) − public(j) ≤ D(i,j). All fit observations and observations being predicted get this same residual budget. This assumption is directly testable.

Withhold each family as a group. Predict the midpoint and report the fraction within the attainable interval, the fraction of pairs with a forced order and the number wrong, the winner regret of minimizing worst-case regret over all compatible mappings, and a sensitivity omitting each further training family in turn. Report both the complete held-family results and a separate comparison withholding the eight writer and modern releases together. Controls use the original affine fits for both mixtures, split-strata fit and uniform selection. Ties average over the tied releases. Measure the mean regret per family and worst family. The four modern releases have a second C2 measurement after all-candidate prior removal. Test whether that extra coordinate separates the reversal witnesses within those four, comparing both one-coordinate C2 orderings and explicitly reporting undecided pairs. No imputation. No per-pair p-values or nominal confidence from these five dependent historical blocks.

Predict a worst-case floor above .01 even without the slope restriction on three cells, and unresolved ordering for most within-family decisions after allowing the required discrepancy. Expect held-family midpoint RMSE above .03 and at least one missed family. A selector useful for rapid iteration would improve winner regret over both mixture controls, including on the last eight. No submission or retrospective winner authorization.

Floor one projected read of the existing JSON and small broadcast differences on 22 releases, under .1 CPU-s and 2 MiB beyond dependencies. Predict <2 CPU-s and .15 GiB peak RSS including imports, <1 MiB output. Budget 0 GPU, cpujob 2 CPUs and 3 GiB maximum, 24s with import variance. Fixture tests with independent linear programs under 10 CPU-s, .5 GiB. No new fitted neural model.

### 2026-12-11 · Global transfer read

[Full report](../../data/tmp/transport_envelope_20261211/report.json) from CPU job 35990, .357 CPU-s, .078 GiB peak RSS including equality checks against the archived transfer v3 report. All numerical outputs of the original transfer code remain identical. Release conditions are explicit and an unregistered release fails. Job 35988 passed 28 fixture tests, including independent linear programs for the extremal pair and score bounds. In the first fixture run, a test incorrectly expected a strictly increasing curve. A flat extension can tie three low predictions.

| Coordinates | Dominance inversions | Minimum worst error from monotonicity | With unit slope limit | Held-family midpoint RMSE | Mean width | Mean / worst family winner regret |
|---|---:|---:|---:|---:|---:|---:|
| C1, C2, masked C3 | 18 | .05600 | .05600 | .05749 | .20324 | .0206 / .059 |
| C1, C2 NP, C2 other, masked C3 | 9 | .03900 | .04500 | .05223 | .17516 | .0088 / .034 |
| Legacy mixture | 28 | .04600 | .05297 | .04833 | .13524 | .0266 / .088 |
| Exact mixture | 39 | .05600 | .05600 | .05004 | .14619 | .0266 / .088 |

The v30 archive exceeds v7-fix by .046914, .008475 and .058197 in C1, C2 and masked C3 respectively, yet loses .112 publicly. Even an increasing nonlinear map through these three coordinates must miss at least one public score by .056. This is a maximum error floor on this historical comparison. Heterogeneous conditions, score noise, public sampling and model-dependent artifacts can all contribute.

All four models cover 20/22 individually and force zero strict decisions among 40 within-family pairs. Historical affine controls for both mixtures average .0266 regret and lose .088 in the modern family by choosing v30. Uniform selection averages .02312 and split-strata ridge .03760. Both multivariate minimax choices recover v31_f010 within modern, but all panel selectors choose v15.9 over v13 when withholding the last eight together. The primary model repeats that error when dropping each remaining training lineage. v15.9 leads all three offline categories but loses .034 publicly. Although all eight scores fall within their individual intervals, the primary joint bounds miss one public contrast. Full C2 agrees with the board on 3/6 modern pairs and all-candidate prior removal on 5/6. Four pairs reverse between those two conditions, including both v31 tunings. The two agreeing pairs share v28. Neither condition supports precise local predictions.

### 2026-12-11 · Family offsets before contrast arithmetic

An unseen architecture might introduce a large shared offset that cancels in ordinary matched ablations. Test that hypothesis by permitting a completely free additive offset for every family, retaining the monotone unit-slope constraint on the shared response. Only compare contenders within the same new family. Hold each family out before estimating the least required uniform error and attainable pair differences. Report sign resolution and failures, public delta midpoint MAE and maximum error, the zero-change alternative, and minimax winner regret with each extra training family omitted in turn. Use all four registered representations and every one of the 40 within-family contrasts. Predict required within-family contrast slack above .01 on all four, even with offsets. The v15.9 reversal alone guarantees .034 for three cells. No assumption that the five lineages represent random draws. Existing record search found family offsets used inside a ranker but no analogous sharp public-calibration test.

Budget one read of the same frozen table and matrix closures up to 27 nodes, <.1 CPU-s and 2 MiB beyond imports. Expect <2 CPU-s, .15 GiB RSS, 0 GPU, 2 CPUs, 3 GiB cap and 24s including imports. Keep the original report and a separate contrast report in the same scratch directory. Independent synthetic LP tests <10 CPU-s and .5 GiB.

### 2026-12-11 · Within-lineage result

[Contrast report](../../data/tmp/transport_envelope_20261211/within.json) from 36006, .327 CPU-s and .078 GiB peak RSS including the global report readback. Job 36005 passed 43 replay, screen and transport tests. Reference LPs agree with both analytic implementations on fixtures, including conflicting families and endpoints near zero and one.

For family a against family b, let B(a,b) be the largest public gain minus D(i,j) over their ordered pairs. With family intercepts, feasibility requires offset(a) − offset(b) ≥ B(a,b) − slack. Summing around any cycle cancels offsets. Its mean B lower-bounds the required slack, and the largest mean cycle is attainable by solving the difference constraints. The prediction step computes the corresponding sharp paired bounds with matrix closure, allowing a fresh common offset. Slack equals twice the per-release residual radius. This model explicitly permits level errors that a paired decision could cancel.

| Coordinates | Minimum contrast slack on 22 | Held-out paired MAE / worst | Forced signs / wrong | Range misses | Mean family winner regret |
|---|---:|---:|---:|---:|---:|
| C1, C2, masked C3 | .0555 | .04130 / .18445 | 3 / 1 | 5 | .0384 |
| Split C2 | .0340 | .03277 / .15621 | 0 / 0 | 3 | .0082 |
| Legacy mixture | .0880 | .02671 / .09322 | 0 / 0 | 2 | .0266 |
| Exact mixture | .0880 | .02645 / .09093 | 0 / 0 | 2 | .0266 |
| Zero change | — | .02750 / .08800 | — | — | .02312 under uniform selection |

Of 40 comparisons the three-cell model forced v15.9 ahead of v7-fix by at least .01751, while v7-fix led .023 publicly. One of its five range misses was only .000468, inside possible score rounding. Removing one extra training family changes its modern choice between v30 and v31_f010. The split C2 selector has the lowest observed mean regret but worse paired MAE than predicting zero and never forces an order. All methods still choose v15.9 in the writer family. Heterogeneous conditions persist within lineages. These checks cannot rule out smaller errors for a more closely matched ablation.

Reproduce with `python -m casmi.eval.transport` and `python -m casmi.eval.transport --within`. For two v33 development receipts use `python -m casmi.eval.transport --pair CONTROL TRIAL` under cpujob as for [the paired screen](2026-12-11_board_blind-replay.md). That command reruns the receipt checks and includes both sets of attainable public differences, the underlying paired development read and a flag for opposite C2 movement after removing priors. The historical discrepancy is a stress assumption at fixed measured cells, independent of the uncertainty from query resampling. The CLI has synthetic coverage only for new releases. Neither report authorizes promotion.

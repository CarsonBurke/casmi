---
date: 2026-12-12
line: discovery
arm: deployment-reach
status: completed
result: "39953. On signed 70,662 production training menu, N-free median rank 34 of median width 122 vs 2 of 2,682 with N. Confidence-weighted depth at equal total positions adds 927 retained, 240 N-free."
topics: inverse, retrieval-recall, training-recipe, data-sources, instrument-shift
code: scripts/discovery/deployment_reach.py
scratch: data/tmp/discovery_deployment_reach_20261212/
---

## 2026-12-12 · What would wider search actually recover in the supplement?

Records search for 39810, N-free, deployment inverse, adaptive-fit and deployment supplement located [the deployment menu](2026-12-12_discovery_deployment-menu.md), [the underlying targets](2026-12-12_discovery_deployment-measurements.md), [structure](2026-12-12_discovery_adaptive-fit.md), [coverage](2026-12-12_discovery_nitrogen-coverage.md) and [deployment repeat](2026-12-12_discovery_deployment-repeat.md). Only 2,040 of 3,112 N-free answers have reached a conditional reader with a rival. Of the rest 493 are unindexed, 565 indexed answers were pruned and 14 are singletons. Test where spectral information is lost before a physical likelihood can act. See [untruncated inverse training](../ideas/untruncated-structure.md).

Production-only training diagnostic on the signed 39750 raw positions, 39766 order, 39783 targets and 39810 labels. No other measurement populations. No new order published or fed to a model. No claim about validation, promotion or public score. Authenticate the native post-exclusion physical address at every indexed target, break ties by smaller physical address, reconcile all ranks at 128 with the actual answer-free order. Deeper counts describe physical positions before any further canonical deduplication. Report missing ion formulas and absent answers separately. Count complete ranks at 1, 10, 25, 128, 256, 512, 1024 and all, the mean excess over uniform log rank and indexed exposure to earlier catalogue negatives.

Quantify common support by width alone, then accounting for precursor mass, polarity mixture, scan count, peak count and oxygen. No formula can cross nitrogen status, so do not claim causal identification. Match fixed bins on indexed owners and standardize to the N-free distribution wherever supported. Report both covered fractions and distinct formula support. Predict at least 7 pp of the 17 pp pruning gap at 128 remains on common support. Expect 250–410 of 565 N-free prunings within 512, with an N-free median log rank at least one nat worse than N-bearing after width stratification. Test whether a label-free deployment policy could rescue these under equal total positions. Compare min(width,128) against square-root width, square-root inverse first probability, and quadruple priority for N-free formulas, projected to depth 32–1024. Include indexed and missing queries in budget accounting. Predict inverse confidence recovers at least 120 N-free losses with positive overall coverage. Every outcome describes conditional training supply alone.

Three CPU fixtures through cpujob with 1 CPU, 3 GiB and 33s, forecast .002 CPU-h and .75 GiB RSS/.55 anonymous against an import floor .001 CPU-h and .45 GiB. For the census 1 CPU 5 GiB cap 54s, .005–.009 CPU-h and 3.6 GiB RSS/1.9 anonymous. Floor .003 CPU-h and 3.0 GiB RSS/.98 anonymous for import plus authenticating and traversing 1.35 GB direct scores, .81 GB observation and 34M-address bank once. Read only signed measurement columns needed, using contiguous rank reductions with explicit tie correction. No GPU.

## 2026-12-12 · The small inventories often hide the hardest cases

39949 passed all three fixtures in 3.60 pytest seconds, .56 GiB sampled anonymous. [39953 census](../../data/tmp/discovery_deployment_reach_20261212/reach.json), d411245ad74cd589efa5f79e1e93392ec65e73cde51df10e118d29e648e9f6a2, took 7.94 CPU-s, 3.26 GiB peak RSS and 1.62 GiB anonymous. All physical ranks through 128 reproduced the sealed 39810 order. No new offerings or grades.

|Indexed owners|Count|Median width|Median rank|Mean log-rank gain over uniform|≤1|≤10|≤25|≤128|≤256|≤512|≤1,024|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|All|66,819|2,489|2|5.263|30,354|53,081|57,634|63,268|64,588|65,411|66,029|
|N-free|2,619|122|34|.522|205|716|1,124|2,054|2,332|2,498|2,557|
|N-free and ≥4 oxygen|2,167|108|38|.297|124|519|868|1,711|1,953|2,088|2,133|
|N-bearing|64,200|2,682|2|5.456|30,149|52,365|56,510|61,214|62,256|62,913|63,472|

94 have no inventory and 3,843 have no indexed answer, including 493 N-free. Matching width (powers of two) retains all 2,619 N-free and 61,145 donors. Pruning at 128 was 21.57% vs 1.56%, mean log rank 3.40 vs 1.20. The width-standardized *median* prediction was not computed. Only the unstandardized median and standardized mean were measured. Adding 100 Da precursor bins, polarity, scan count leaves 2,082 N-free and 40,775 donors, 17.96% vs 5.30%. Adding mean peaks per acquisition and ≥4 oxygen leaves 1,611 N-free (1,199 formulas), 13,833 donors (8,307 formulas, 1,085 equivalent owners), 18.68% vs 8.00%. Other chemistry, source and selection differences remain. Earlier 24-pass negative contact affects only 33 N-free owners vs 17,661 with N. Neither wider inventories nor frequent earlier negative exposure explains this descriptive gap.

At fixed 8,520,990 positions and depth bounds [32,1,024] clipped to availability, inverse square root of leading softmax mass recovers 998 and loses 71 (261 and 21 N-free). Giving fourfold priority to N-free recovers 435 N-free and loses 89 others. Square-root inventory width recovers 338 and loses 2,150 (net −715 N-free). Uniform 512 costs 31,069,753 positions and recovers 444 of 565 indexed N-free losses. These are training exposures. Retaining more positions does not teach the correct rank and positions do not have equal downstream costs. The chemistry with the weakest ranking signal remains weak even in its much smaller menus. Test a new [production inverse](2026-12-12_discovery_deployment-inverse.md) before gating.

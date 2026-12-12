---
date: 2026-12-12
line: discovery
arm: opponent-transfer
status: completed
result: "42000 on 763 same spectra v13 top-two bridge Dice +.0954 ±.0088 SE over 40569. Balanced FIT nomination reduces matched W1 pair source AUC .789→.599 (445 dyads)."
topics: training-recipe, neural-ranker, dev-panels
code: scripts/discovery/opponent_pairs.py
scratch: data/tmp/discovery_opponent_20261212/
---

## 2026-12-12: opponent-transfer (discovery)

### 2026-12-12 · Rival identification without answers

Search opponent and [rival inventory](../reports/rival-inventory-2026-12-12.md) found no unordered opponent-distribution assay. [41513–40](2026-12-12_discovery_head-contest.md) recorded 1,499 exposed top-15 graph/peak comparisons. [41535](2026-12-12_discovery_atom-contest.md) and [41654](2026-12-12_discovery_atom-orbit.md) found weak transfer. [41899](2026-12-12_discovery_guided-joint.md) offers a wider source mix and a future response to a measured mismatch. [39785](../../scripts/discovery/fit_routes_menu.py) is the only large, current FIT source here. No legacy training, protected roles, answer arrays, fitted production policy or GPU work.

Predict first vs second eligible, same-composition pair origin (FIT vs exposed incumbent) is identifiable at >.70 ROC AUC without scores, labels, orientation, rank, or membership fields, using structural overlap and symmetric observed fragment contrasts alone. Predict weaker identification on both-member W1 and strongest on mixed-origin. More stringently, pair the exposed W1 and [40569](../../scripts/discovery/atom_contest_data.py) database menus for the exact same owners and spectra, with grouped folds and a paired decision. Predict v13 is closer in bridge-mass overlap by >.05 but harder to identify (<.70). Repeat on first available same-formula rival anywhere through 15 and report availability. Acquisition controls include scan/peak counts, precursor, polarity, CE and strong peaks. No labels for answer presence or outcome. Test if the difference persists after matching on acquisitions. Use within-owner sampling, held owner folds and descriptive uncertainty. Distinguish discriminating acquisition style from a shift in plausible rivals. No generalization claim across distinct chemistry from this source-discrimination task.

Use existing signed K1 evidence columns only on exposed v13. For 39785 and 40569/70 compute the identical contrasts against the fixed leader over all 128 physical candidates, using cached atom codes and K1 graph sides. Deduct no weights for same mass reactions with differing endpoint chemistry. Test predeclared alternative nominations against a **frozen** FIT vs v13 discriminator and paired contrasts. Earliest same-formula rival, closest by joint atom/bridge overlap, strongest shared ion current, greatest shared current with different explanations, and low combined structural and spectral distance with a mild log-rank penalty. A candidate that fools an audit classifier has no demonstrated label benefit. Never carry any parameters fitted on v13 or diagnostic/exposed inputs into training.

Profile real 40569 history first, include older head-contest implementation equivalence on a few fixed rows. 2 CPU 3G 65s .012 CPU-h, 1.6 GiB RSS .92 anon vs .55 imports, small input maps, compiler and sparse per-owner writes. CPU fixtures 2 CPUs 3G 39s .003 CPU-h ~1 GiB RSS vs .55 imports. Then projected FIT population (one in eight rows by fixed owner hash) plus prospective, and small diagnostic comparison, ≤.05 CPU-h, 0 GPU-s. Anticipated minimum one sequential hash of signed FIT columns ~2.5 GiB, ~1.1M contests × 60 binary-search probes, resident matched features ~45 MiB plus memory maps and imports. Estimate 3.9 GiB RSS/1.25 anon. Budget after profile.

### 2026-12-12 · 41990 profile

845 history ×128 in 7.15 CPU-s including imports, 2.70 CPU-s in scope, 1.20 GiB RSS/.68 GiB anon. Four prefix witnesses matched original K1 calculations. Proceed with one-in-eight deterministic owner projection from 39785 and prospective. 2 CPUs each, 5G 63s FIT 3G 36s prospective, .009 and .003 CPU-h. Expect 3.9/1.4 GiB RSS, 1.2/.8 anon. FIT hashes and reads ~2.5 GiB and processes ~10× as many comparisons as profile. Prior proof and timing per signed 41990.

### 2026-12-12 · 41994/95 and diagnostic estimands

41994 sampled 8,735 of 70,902 FIT owners irrespective of retained answer and projected 1,118,080 physical slots. 8.85 CPU-s 3.13 GiB RSS/.72 anon. 41995 prospective 180,580 live slots across 1,438, 4.99 CPU-s 1.12 RSS/.60 anon. Both four prefix replay checks agree. Before exposed pair reads fix five owner folds, binary histogram gradient boosting with 40 stages, ≤7 leaves and balanced class contributions. Measure held discrimination on acquisitions, atom/bridge overlap, physical response, combined pair fields excluding acquisition, and all features. Pair W1 vs history on identical scans. Match other populations to FIT nearest without replacement by standardized precursor, polarity, scan and peak counts, count of strong peaks and CE coverage and energy. Log-scale counts and require distance ≤1.25, report residual imbalance and coverage. Matched dyads stay in same fold. Run frozen rival comparisons via pair-only classifier applied to alternative FIT choice on exactly the same held rows. Subgroup contrasts both members and mixed route on W1 with acquisition-matching. No classifier outputs saved, no comparison to true key and no independent training on these inputs.

2 CPUs 3G 72s, .013 CPU-h .95 GiB anon/~1.5 GiB RSS vs .55 imports plus 60 MiB compact input, subset-only models. Approx 300 small tree fits at ~.05s each, ~2s loads, ~1s reads and validation. No GPU.

### 2026-12-12 · 42000 measured menu shift

[opponent_contrast](../../scripts/discovery/opponent_contrast.py), aggregate contrast.json f2ed7d60c34bf642e629d9f09b7ef6c07d53c9b996b9c41b5cec6a339439a979. 32.80 process CPU-s 1.17 GiB RSS/.711 anon (27.45 scope CPU-s). 42005 CPU fixtures three passed .71 GiB anon. Read only 13 pregrade columns on 41513/14/17. One same-formula pair per eligible owner, 8,477 of 8,735 sampled FIT. Original pair AUC uses 11 symmetric fields. Balanced column keeps that classifier and matched owners fixed and changes only FIT's opposing nomination from rank two to the best balanced rival through rank 128.

| Target | eligible | raw pair AUC | raw acquisition | matched n | matched pair | matched acquisition | balanced |
|---|---:|---:|---:|---:|---:|---:|---:|
| 40569 | 789 | .810 | .932 | 442 | .673 | .617 | .541 |
| 40570 | 1316 | .715 | .800 | 908 | .693 | .652 | .591 |
| W1 | 802 | .860 | .934 | 445 | .789 | .605 | .599 |
| H1 | 150 | .929 | .999 | 9 | – | – | – |
| NP500 | 473 | .908 | .943 | 167 | .817 | .610 | .642 |

H1 has essentially no acquisition overlap at this caliper. Matched W1 mixed origin 303 pairs .752, both member-and-unwritten 98 pairs .684, restricting W1 alone. Against W1/NP500 the frozen classifier scores selecting by structural closeness .613/.655, strongest shared current .645/.699, largest shared current with differing endpoint explanations .861/.878. Expanding initial eligibility through 15 gives W1 475 matched .774→.571 and NP500 191 matched .819→.616.

**Same-scan contrast.** On 763 paired 40569/W1 owners with exactly the same acquisition inputs, acquisition AUC .500, pair .650 and paired identification .6835 ±.0145 owner SE. v13 versus 40569 mean atom overlap .884 vs .794 (Δ+.090±.008), bridge mass .874 vs .779 (+.095±.009), shared current +.028±.005, differing explanation current −.046±.006, exclusive current −.039±.005. At least one strong changed explanation −.148±.020. W1 mixed .646 AUC, both members .557. Selecting balanced rival from the 40569 list moves the frozen AUC .650→.524, keeping rank two 47.4% of the time, new mean rank 5.49.

This identifies a menu difference conditional on measurement. The leading formula and molecule can change across engines. Deduplication, near-equivalent drawings, matching on a truncated nearest-neighbor list and different source mixtures remain possible explanations. Floating cancellation in exclusive current can also differ between projections. SE treats owner signals as fixed after cross-fitting, ignores family and fitted-classifier uncertainty. A frozen classifier can miss other shifts. No demonstration yet that balanced rivals reproduce the errors that matter. [Opponent race](2026-12-12_discovery_opponent-race.md) tests a fixed FIT-only nomination intervention.

### 2026-12-12 · Prespecified controls for 42000

[41704](2026-12-12_discovery_reaction-shift.md) compares same retained truths conditional on labels, records find same leader gave no same-spectrum answer-free geometry comparison. Condition instead on the same leader under cached metric identity across historical and W1, regardless of correctness. Resolve only cached 40569 first two keys and top balanced challenger, leave cold certificates unknown. Exclude exact leader aliases or unknowns for named comparison, report support. Predict ≥.04 larger mean bridge Dice in W1 at fixed known lead. Quantify equal-challenger frequency. Separately, test residual source detection after the balanced intervention by cross-fitting a **fresh** pair classifier against the nominated left population, clipping currents <1e−8 in both sources to remove arithmetic artifacts. Predict matched FIT/W1 residual AUC ≥.65 and below initial .789. Control all five acquisition-matched and identical-spectrum cases where 42000 had support. No reading any outcomes or influencing training. 4G 2 CPU 57s .009 CPU-h 2.1 GiB RSS, ~.9 GiB anon vs .55 imports plus sparse key mmaps and ~100 small tree fits at .05s each, ~5 CPU-s scans, key and axis joins.

### 2026-12-12 · 42023 fix the leader and refit the classifier

[Residual controls](../../scripts/discovery/opponent_residual.py), residual.json 552a905b3102eae06e49a40a993ef950e2b304b81b76af20dd4327a041bc67a1. 10.24 process CPU-s 1.86 GiB RSS/.99 anon. All 2,105 distinct keys requested were cached. Of 763 eligible pairs 344 have the same leader metric key, all with different metric keys between leader and original or balanced opponent. On those 344 v13 minus 40569 atom Dice +.0766±.0112 owner SE, bridge Dice +.0895±.0127, shared current +.0363±.0067 and exclusive −.0522±.0083. Balanced rival shrinks gaps to −.0053±.0104, +.0040±.0115, +.0109±.0047 and −.0060±.0057. Exact runner-up matches increase from 38 to 50. Same leader source AUC .616→.572.

18/20/88 eligible or ineligible second slots in history/prospective/FIT had tiny positive fields, none in v13 W1 or NP500. Clipping at 1e−8 and **refitting** the held source probe under both interventions gives identical spectra AUC .640→.568, matched FIT vs W1 .785→.642 and NP500 .819→.672, but history .673→.699 and prospective .693→.740. Balanced nominations can overshoot structural similarity versus the listed product. This probe has less residual ability to distinguish the v13-like contests. It remains able to separate them. Key equality here resolves a specific confound, with no claim of equality of drawing or endpoint features under that key.

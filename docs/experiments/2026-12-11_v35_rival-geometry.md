---
date: 2026-12-11
line: v35
arm: rival-geometry
status: planned
result: unknown
topics: eval-protocol, prior-shift, shortlist, forward-model
code: scripts/v35/rival_geometry.py
---

## 2026-12-11 · Before measuring chemical competition

[Difficulty](2026-12-11_v35_difficulty.md) compares raw FoldA gaps on the [complete measured cells](2026-12-11_v34_nomination-grid.md) with [845 owners' retained proposal sets](2026-12-11_v35_slates.md). The lead reports median 2.35 vs .032 nat and chance of a ≤1 nat gap after retaining the leader and three uniform rivals .1081 vs .8361. Search found [12,403 same-formula pairs with identical Morgan bits](2026-12-11_v34_slate-drawings.md) on the proposal sets, and [near-pair subset bias](2026-12-11_v34_nomination-bias.md) in the measured task. Does narrower structural diversity explain most of the difference?

No grades, owner chemistry, held fold, historical truth, or 992. Use the original signed training-only 6e4de7cb competition, complete local folds 1–4 at width ≥4, and corrected 22df6343 on 7bf65f43 for the retained proposals. Repeat .001 nat rounding and average over tied leaders. Use existing Morgan caches and the bff0a7d0 slot geometry. Match exact formula peers to each leading candidate. Compare offers from the same or opposite catalogue/generated channel, catalogue-only, and candidate endpoints with no Forward skeleton exposure or strictly no Forward formula exposure. These last masks concern offered structures only. They cannot establish independence of the query. Separate the downstream choices within the already retained menu using the frozen [Direct score](2026-12-11_v34_slate-prior.md), [cached inverse score](2026-12-11_discovery_choice.md) and uniform rival selection. The experiment cannot undo initial candidate generation.

Primary comparison averages the raw leader plus three uniformly drawn rivals without replacement. Compute exactly by counting. Match the joint histogram of the three Morgan similarities to the leader with cut points .2, .35, .5, .65 and .8. For each possible histogram compute the expected sum of squared entries of the 4×4 Tanimoto matrix including the diagonal, conditioning on the histogram. Define effective size as 16 divided by this expectation, adding bins at 2, 2.5, 3, 3.5 and 3.8. This is the participation ratio at expected matrix energy, sensitive to rival–rival redundancy beyond similarity to the leader. Compare ambiguity at ≤1 nat on exact overlap weights, the smaller population proportion of each stratum. Report retained overlap mass. Also match instrument and charge and repeat in the same formula subsets. Preserve the original and top-two median gaps, the full-set participation ratio, and counts for each subset. Use descriptive fixed-roster contrasts. No hyperparameter selection or causal interpretation.

Predict geometry matching reduces ambiguity excess but leaves >.25 on shared support even within one formula. Expect a smaller difference with distant peers. Distinct chemical structures can compete closely when proposals are selected on the measured observation or when no candidate resembles the true spectrum. Neither claim of correctness nor absence can follow from unlabelled scores.

CPU-only via cpujob. Tiny exhaustive fixtures 2G/1 CPU/26s, floor .3 CPU-s/.15 GiB imports, expect 1–6 CPU-s/.6 GiB. Full run 4G/2 CPUs/63s. Minimum one signed read of both projections, one cached fingerprint per distinct training structure, direct pair counts and histogram counts, ~3 CPU-s and .7 GiB RSS. Predict 8–28 CPU-s (.003–.008 CPU-h), 1.9 GiB process RSS and .9 GiB anonymous via blocked reductions. No persisted data products or GPU work.

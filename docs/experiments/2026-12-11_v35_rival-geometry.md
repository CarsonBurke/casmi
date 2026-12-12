---
date: 2026-12-11
line: v35
arm: rival-geometry
status: completed
result: "13,730 fit vs 2,053 W1 scans. Leader + three rivals within 1 nat .22339 vs .76987 (+.54648) after matching Morgan similarities, effective width, instrument and charge on .24434 shared mass. Stricter distant, distinct-owner matches .21610 vs .88136 on 118."
topics: eval-protocol, prior-shift, shortlist, forward-model
code: scripts/v35/rival_geometry.py
---

## 2026-12-11 · Before measuring chemical competition

[Difficulty](2026-12-11_v35_difficulty.md) compares raw FoldA gaps on the [complete measured cells](2026-12-11_v34_nomination-grid.md) with [845 owners' retained proposal sets](2026-12-11_v35_slates.md). The lead reports median 2.35 vs .032 nat and chance of a ≤1 nat gap after retaining the leader and three uniform rivals .1081 vs .8361. Search found [12,403 same-formula pairs with identical Morgan bits](2026-12-11_v34_slate-drawings.md) on the proposal sets, and [near-pair subset bias](2026-12-11_v34_nomination-bias.md) in the measured task. Does narrower structural diversity explain most of the difference?

No grades, owner chemistry, held fold, historical truth, or 992. Use the original signed training-only 6e4de7cb competition, complete local folds 1–4 at width ≥4, and corrected 22df6343 on 7bf65f43 for the retained proposals. Repeat .001 nat rounding and average over tied leaders. Use existing Morgan caches and the bff0a7d0 slot geometry. Match exact formula peers to each leading candidate. Compare offers from the same or opposite catalogue/generated channel, catalogue-only, and candidate endpoints with no Forward skeleton exposure or strictly no Forward formula exposure. These last masks concern offered structures only. They cannot establish independence of the query. Separate the downstream choices within the already retained menu using the frozen [Direct score](2026-12-11_v34_slate-prior.md), [cached inverse score](2026-12-11_discovery_choice.md) and uniform rival selection. The experiment cannot undo initial candidate generation.

Primary comparison averages the raw leader plus three uniformly drawn rivals without replacement. Compute exactly by counting. Match the joint histogram of the three Morgan similarities to the leader with cut points .2, .35, .5, .65 and .8. For each possible histogram compute the expected sum of squared entries of the 4×4 Tanimoto matrix including the diagonal, conditioning on the histogram. Define effective size as 16 divided by this expectation, adding bins at 2, 2.5, 3, 3.5 and 3.8. This is the participation ratio at expected matrix energy, sensitive to rival–rival redundancy beyond similarity to the leader. Compare ambiguity at ≤1 nat on exact overlap weights, the smaller population proportion of each stratum. Report retained overlap mass. Also match instrument and charge and repeat in the same formula subsets. Preserve the original and top-two median gaps, the full-set participation ratio, and counts for each subset. Use descriptive fixed-roster contrasts. No hyperparameter selection or causal interpretation.

Predict geometry matching reduces ambiguity excess but leaves >.25 on shared support even within one formula. Expect a smaller difference with distant peers. Distinct chemical structures can compete closely when proposals are selected on the measured observation or when no candidate resembles the true spectrum. Neither claim of correctness nor absence can follow from unlabelled scores.

CPU-only via cpujob. Tiny exhaustive fixtures 2G/1 CPU/26s, floor .3 CPU-s/.15 GiB imports, expect 1–6 CPU-s/.6 GiB. Full run 4G/2 CPUs/63s. Minimum one signed read of both projections, one cached fingerprint per distinct training structure, direct pair counts and histogram counts, ~3 CPU-s and .7 GiB RSS. Predict 8–28 CPU-s (.003–.008 CPU-h), 1.9 GiB process RSS and .9 GiB anonymous via blocked reductions. No persisted data products or GPU work.

### 2026-12-11 · Width and geometry

37285 passed the three exhaustive fixtures in .63 s and .10 GiB anonymous. 37287 took 3.72 CPU-s in scope, 4.20 CPU-s process, 1.84 GiB process RSS and .613 GiB anonymous. The 13,730 fit scans at width ≥4 had median width 6, effective width 5.10, median gap 2.3735 nat and 4 ties for first after rounding. For 2,053 W1 scans these were 41, 7.60, .032 nat and 48 ties. Tied leaders split scan weight. Mean leader–runner-up Tanimoto was .2503 vs .5581 and mean highest leader-neighbour similarity .3016 vs .6879. The expected four-way effective sizes averaged 3.524 vs 2.869.

The outcome is probability of another candidate within one nat of the raw leader after retaining three rivals. The unrestricted contrast was .10805 fit vs .83614 W1. On the smaller distribution mass of each exact three-bin histogram, .41603 total, ambiguity was .18512 vs .73186. Adding expected effective size retained .39785 mass and gave .19165 vs .73267. Adding instrument and charge gave the first row below. Effective scan counts are inverse sums of squared total scan weights, accounting for each scan's contributions across strata. They are descriptive and do not treat repeated queries as independent.

| W1 restriction | Eligible scans | W1 before overlap weighting | Common mass | Fit matched | W1 matched | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 2,053 | .83614 | .24434 | .22339 | .76987 | +.54648 |
| Same formula | 1,999 | .89977 | .19483 | .24569 | .83979 | +.59410 |
| Same formula and channel | 1,953 | .89079 | .17432 | .22437 | .76283 | +.53847 |
| Same formula and opposite channel | 1,760 | .83264 | .24628 | .20077 | .71614 | +.51537 |
| Catalogue only, same formula | 747 | .81637 | .26845 | .19231 | .68825 | +.49594 |
| Generated only, same formula | 1,235 | .93555 | .10488 | .27643 | .89592 | +.61948 |
| Same formula and search/writer source | 1,686 | .91994 | .15914 | .24135 | .87543 | +.63407 |
| Same formula, Forward unseen skeletons | 1,941 | .89960 | .19652 | .24548 | .84265 | +.59718 |
| Same formula, Forward unseen formulas | 573 | .89574 | .11144 | .26812 | .81258 | +.54446 |
| Same formula and channel, Forward unseen skeletons | 1,893 | .88981 | .17644 | .22213 | .76215 | +.54002 |

For the unrestricted overlap, effective counts were 5,993 fit and 889 W1, weighted mean four-way effective sizes 3.352 and 3.311. Same-formula counts 5,145 and 681. The two unseen controls require both leader and every rival to pass the candidate-only exposure mask.

All three T <.5 occurred with mass .94664 in fit and .44482 on same-formula W1, giving ambiguity .07047 and .83136. At the opposite extreme all T ≥.5 occurred with fit mass just .00183, giving .76903. Moving from uniform rival selection on W1 to the strongest retained Direct rivals increased .83614 to .94691, inverse nomination to .91851 and nearest structures to .96652. Holding leaders and formula fixed, .89977 increased to .96541, .93768 and .97641. These comparisons show sensitivity to choosing strong competitors within an already selected support. They cannot measure the initial preselection effect or a missing answer.

### 2026-12-11 · Nearest-neighbour sensitivity before execution

Overlap is partial and histogram edges leave Tanimoto variation inside bins. Test a second estimator with no T bins. Fix the three most chemically similar same-formula alternatives. Analyze the complete choice and a distant variant restricted to similarities below .5. Average uniformly at ties for the third rival. Match each W1 scan to its nearest measured scan at identical instrument, charge and adduct. Require all three ordered leader similarities within .1, expected four-way size within .35, precursor m/z ratio ≤1.10, mean positive CE within 5, selected count within 8. Also check requiring full eligible effective size within factor 1.5. Use maximum normalized distance and report retained count, distinct references, highest reuse and effective size. Drop tied raw leaders in this sensitivity to avoid double counting nearest scans. Predict at least .25 excess on the matched distant variant. This changes the rival selection rule and targets common support, never labels.

Fixtures as before. Reuse the same CPU-only inputs in a single run with the first estimator, cap 4G / two CPUs. Minimum ~4 CPU-s, 1.84 GiB resident from 37287. Predict 5–18 CPU-s (.002–.005 CPU-h), 2 GiB process RSS and <1 GiB anonymous.

### 2026-12-11 · Acquisition matching and reference reuse

37337 passed four fixtures in .54 s. The job's .01 GiB sampled peak is unreliable for this short invocation. 37340 took 3.63 CPU-s in scope, 4.11 CPU-s process, 1.82 GiB process RSS and .594 GiB anonymous. The primary results reproduced.

| Nearest same-formula rivals | Eligible W1 | Matched W1 | Distinct fit | Max reuse | Effective fit | Fit ambiguity | W1 ambiguity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All T | 1,571 | 129 | 58 | 22 | 15.25 | .58915 | .98837 |
| Also full effective size | 1,571 | 68 | 40 | 15 | 13.06 | .47794 | .98529 |
| T <.5 | 1,534 | 485 | 113 | 126 | 10.32 | .06392 | .93196 |
| Also full effective size | 1,534 | 348 | 98 | 56 | 18.31 | .09914 | .92529 |

The matched contrasts persist but the narrow support frequently reuses individual observations. As a further sensitivity, require at most one observation per W1 owner and per training formula/skeleton component. First collapse compatible acquisition edges between each owner and each component by smallest maximum normalized distance. Find a maximum-cardinality assignment minimizing total distance among those assignments, with no use of score differences or outcomes in edge choice. Retain both scenarios and both effective-width controls. Predict at least .25 excess ambiguity for the distant case. Same fixtures and resource caps, the 37340 floor plus one sparse neighbour search. Expect 5–16 CPU-s, 1.9 GiB RSS and .8 GiB anonymous. No new data.

### 2026-12-11 · One owner and one component per match

37357 passed five fixtures in .58 s. The short-run sampled anonymous peak was .01 GiB. 37359 took 3.80 CPU-s in scope, 4.43 CPU-s process, 1.82 GiB process RSS and .596 GiB anonymous. The earlier contrasts replayed exactly.

| Nearest same-formula rivals | Unique owner–component pairs | Fit ambiguity | W1 ambiguity | Difference |
| --- | ---: | ---: | ---: | ---: |
| All T | 42 | .28571 | .97619 | +.69048 |
| Also full effective size | 29 | .36207 | .96552 | +.60345 |
| T <.5 | 152 | .18421 | .90132 | +.71711 |
| Also full effective size | 118 | .21610 | .88136 | +.66525 |

In the 118-pair comparison, the ordered three mean similarities were .286, .325, .394 in fit and .341, .368, .418 on W1. Effective four-way sizes averaged 2.969 and 2.817. Exact matching would be stricter, and very few W1 owners have all necessary covariates in support. These are fixed support comparisons with no sampling claim. They show that even among sets with similar measured structural diversity and acquisition conditions, score concentration differs substantially. Neither matching nor the upstream ranking intervention isolates why.

Next distinguish a distinguished measured answer from a preselected difficult rival set. For each fit component, build independent equal-size same-formula menus selected on the measured acquisition, then intervene on one slot to include or exclude a measured drawing. Contrast against chemically matched unselected menus. Keep the external roster and its misses intact when assessing transfer. Preserve which intervention changes the leader gap, which changes identification, and which merely changes candidate availability.

Reproduce via `scripts/host/cpujob --mem 4G --threads 2 --name v35-rival-matching --time-limit 33s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PWD/.venv/bin/python" -u -m scripts.v35.rival_geometry`. [Estimator](../../scripts/v35/rival_geometry.py), [signed inputs](../../scripts/v35/rival_geometry_inputs.py), [exhaustive fixtures](../../tests/test_v35_rival_geometry.py). No new cache or score exports.

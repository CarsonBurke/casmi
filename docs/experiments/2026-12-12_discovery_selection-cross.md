---
date: 2026-12-12
line: discovery
arm: selection-cross
status: completed
result: "39991. Fixed products cross+D .500675→.506849 historical, +.006174 simultaneous [−.000081,.012429]. Prospective .724350→.725433 +.001082 [−.001340,.003504]. Composition first 231 of 238 masked and 36 of 89 natural, including 22 of 22 natural Enveda-180."
topics: catalogue-prior, formula-adduct, generation, dev-panels
code: scripts/discovery/selection_cross.py, scripts/discovery/selection_cross_grade.py
scratch: data/tmp/discovery_selection_cross_20261212/
---

## 2026-12-12 · Does extra density still matter with actual cross-formula education?

Search for 39862 and density found the [upgrade](2026-12-12_discovery_observed-upgrade.md) deploying the physical model. [39862](2026-12-12_discovery_observed-cross.md) already changes between-composition NLL from .8281 to .2931 historical by training with actual cross-formula competition. [39854](2026-12-12_discovery_selection-admit.md) census improves independent K2 plus activity on original products by +.008875 historical and +.001071 prospective. Test whether that prior is complementary to the new physical training. Search for unindexed and conditional led to [38424](2026-12-12_discovery_join-decisions.md), and formula rank and writer to [the earlier missing-key study](2026-11-25_c3-iterate_neural-formula-writer.md). [39334](2026-12-12_discovery_rel-raw-k2.md) supplies released owner cells, family, known composition and target indices only. No new labels or catalogue comparison.

[Population selection](../ideas/source-population-selection.md). Fixed products menus 128 across 845 historical and 1,438 prospective. Use original 39695 masked occupancy table, no competition input. Apply D once in FP64 to base before each of repeat, restricted, blind, outside, cross, separated, integrated and hierarchical normalization. Independent price audit on both rosters before attaching 39334. Exact 39867/68 controls. Primary D vs no D for cross, with integrated and hierarchy as decision comparisons. Jointly test the eight differences and each of enhanced cross, integrated and hierarchy versus enhanced repeat and original repeat. Separate losses on retained structures. RR including zeros and all seven historical strata under prior definitions. Weighted history .85/.15, raw prospective. Paired family 8,192 draws simultaneous across contrasts within roster or cell. All comparisons on repeated development data.

[Formula reserve](../ideas/formula-reserve.md). Among genuine missing, masked and clear cohorts, measure admitted support of the declared composition, its posterior mass, rank and first credit after summing exp(price) per formula. A support miss receives zero. If a perfect writer captures the common fraction p of each represented composition and leaves the visible isomer proportions unchanged, its proposal under the correct composition can beat all other proposals only when that composition ranks first. To beat every visible candidate p must exceed best_public / (best_public + correct_formula_total), in probability units. Report this threshold among supported and leading formulas and separate the positions where 39334's proposal support included an answer. This is a limit of a particular decomposition. It adds no actual prediction to the catalogue-only decisions.

Forecast cross plus D .5067/.7251 vs .500675/.724350. Expect a smaller formula loss gain than 39854, .293→.260 and .070→.067. Predict integrated plus D .510/.725. Natural unindexed retain the true composition on 55–72/89, first at most 50/89. A direction learned on historical positive data may favor well-catalogued chemistry and hurt novelty. Predict D reduces natural formula RR by .005, masked by .002.

CPU fixtures 1 CPU 2 GiB 25s .002 CPU-h expected vs .0007 imports and .5 GiB anon. Issue using 2 CPUs 3 GiB 36s .004 CPU-h and 1.6 RSS/.9 anonymous vs .0015 for 39862 binding checks, same-support logits and 39695 read. Grade both on 2 CPUs 3 GiB 57s .007 CPU-h, 1.9 RSS/1.1 anonymous vs .0025 signed reissue and 8,192 cluster draws. No GPU. Use 39334 existing labels after closure only, no protected evaluation and no writer score.

### 2026-12-12 · Density after genuine competing formula training

39986 three fixtures passed on duplicate isomers, common fraction, ties, padding and FP64 normalization. [39987 issue](../../data/tmp/discovery_selection_cross_20261212/receipt.json) 28369ad4, 5.93 CPU-s, 1.25 GiB RSS and .68 anonymous. [39991 diagnosis](../../data/tmp/discovery_selection_cross_20261212/grade.json) 11763e4d, 6.98 CPU-s, 1.34 GiB RSS and .71 anonymous. Reproduced every products control in 39867 and 39868 to 1e−12. Same 128 positions per owner, no writer score, no dropped misses. Historical .85/.15, prospective empirical. Paired intervals below simultaneous 95% over all 14 contrasts separately within each population, 8,192 family draws. Each arm uses one model.

| Raw products model | Historical | +D | Δ interval | Prospective | +D | Δ interval |
|---|---:|---:|---|---:|---:|---|
| Repeat | .48724 | .49296 | [−.00180,.01324] | .71921 | .72098 | [−.00114,.00469] |
| Restricted | .47916 | .48574 | [−.00045,.01362] | .71774 | .71886 | [−.00134,.00356] |
| Blind | .50052 | .50775 | [.00016,.01431] | .72344 | .72456 | [−.00123,.00347] |
| **Cross** | **.50067** | **.50685** | **[−.00008,.01243]** | **.72435** | **.72543** | **[−.00134,.00350]** |
| Outside | .50310 | .50718 | [−.00042,.00859] | .72293 | .72327 | [−.00119,.00186] |
| Separated | .50131 | .50803 | [−.00069,.01412] | .72393 | .72548 | [−.00130,.00440] |
| Integrated | .50440 | .51137 | [.00078,.01315] | .72383 | .72390 | [−.00266,.00280] |
| Hierarchy | .50302 | .50962 | [.00044,.01276] | .72445 | .72468 | [−.00226,.00271] |

D adds +.006174 historical on cross (4 firsts gained, none lost), +.001082 prospective (2 gained, 1 lost). On the same retained 519 and 1,233, formula NLL .29306→.22128, Δ−.07178 [−.13428,−.00927] and .06983→.06414, Δ−.00568 [−.02158,.01021]. Integrated and hierarchy share formula probabilities .24856→.17582 loss and .06320→.05800. Conditional isomer NLL did not move under D. Cross+D vs repeat +.01961 [.00111,.03811] historical and +.00623 [−.00173,.01418] prospective. Integrated+D vs repeat +.02413 [.00305,.04521] historical and +.00469 [−.00372,.01310] prospective. Overlap of apparent improvements across models is expected from identical menus and priors.

| Cell | n | Cross | Cross+D | Δ simultaneous 95% within cell |
|---|---:|---:|---:|---|
| np250 | 99 | .63056 | .63315 | [−.00583,.01101] |
| np_lowlit | 79 | .41537 | .42664 | [−.00991,.03245] |
| np_highlit | 349 | .54986 | .56042 | [−.00189,.02301] |
| heavy550_notwin | 79 | .56986 | .61075 | [−.00069,.08248] |
| pub | 234 | .39305 | .40619 | [−.00197,.02825] |
| e180 | 300 | .43917 | .43862 | [−.00217,.00106] |
| c3 | 238 | 0 | 0 | [0,0] |
| NP-C2 | 381 | .50989 | .52058 | [−.00092,.02231] |
| Non-NP C2 | 178 | .74620 | .74526 | [−.00363,.00176] |
| Historical tims | 496 | .39149 | .39167 | [−.00171,.00207] |
| Other historical | 349 | .46809 | .48047 | [−.00085,.02560] |
| Prospective tims | 738 | .81052 | .81077 | [−.00039,.00088] |
| Prospective other | 700 | .63350 | .63546 | [−.00288,.00680] |
| Enveda NP | 38 | .67384 | .67866 | [−.00750,.01715] |
| Enveda-180 | 700 | .81794 | .81794 | [0,0] |
| GNPS | 400 | .65736 | .66157 | [−.00329,.01170] |
| MassBank | 300 | .60168 | .60065 | [−.00592,.00386] |

### 2026-12-12 · Opportunity on missing structures

Catalogue-only grade on these cases is always zero. The following table ranks **composition mass**, conditional on a public drawing having survived the price gate. Every unsupported owner receives zero. Threshold is median p required to outrank all visible structures on the subset with the right formula first among compositions. A hypothetical writer is credited here with a single proposal per composition, spending fraction p of each composition's mass on it. It must still produce the correct key. The threshold differs when mass splits across several proposals or the model independently updates formula odds.

| Missingness | n | Formula retained | First with D | Formula RR before | With D | Mean mass with D | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical masked | 238 | 236 | 231 | .97983 | .98109 | .96700 | .38428 |
| Masked NP | 97 | 96 | 94 | .97629 | .97938 | .96515 | .34116 |
| Masked Enveda | 141 | 140 | 137 | .98227 | .98227 | .96827 | .42538 |
| Naturally unindexed prospective | 89 | 44 | 36 | .42272 | .42917 | .39946 | .42144 |
| Same, but earlier writer reached answer | 17 | 17 | 16 | .95588 | .95588 | .94118 | .45245 |
| Earlier writer missed answer | 72 | 27 | 20 | .29684 | .30480 | .27156 | .39936 |
| Naturally unindexed Enveda-180 | 22 | 22 | 22 | 1 | 1 | .99929 | .44092 |

Masked formula RR change +.00126 [−.00241,.00493], natural +.00645 [−.00665,.01954]. On 40 of those 89 the existing declared composition has no known physical group at all. This sentinel can include unsupported chemistry. On five more it does not survive selection. The 22 natural Enveda-180 cases are very different from the remainder. Their declared composition is already dominant, but a wrong public structure can occupy much of the available mass. Missing structures need both better conditional writing and identification that a strong public explanation is misleading. The general case additionally needs a route to compositions without any public drawing. Achieved RR, transfer to production, and score on new data do not follow from these opportunity calculations.

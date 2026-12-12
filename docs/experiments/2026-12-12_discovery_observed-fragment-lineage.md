---
date: 2026-12-12
line: discovery
arm: observed-fragment-lineage
status: completed
result: "40556/57 lineage vs geometry products RR@25 prospective 1,438 −.000248 [−.005455,.004960], historical 845 +.001099 [−.006497,.008696]. No first-place switches vs geometry or erasure across 98/100 isomer pairs with equal peak sets and different ancestry."
topics: inverse, architecture, formula-adduct, dev-panels
code: scripts/discovery/observed_fragment_lineage_grade.py
scratch: data/tmp/discovery_observed_event_20261212/fragment_lineage_issue/
---

## 2026-12-12 · Can explicit parent–daughter relations distinguish matched product sets?

Searches for fragment-lineage, observed-geometry and 40205 found [ancestry projection and training](2026-12-12_discovery_fragment-lineage.md), [40250/51 geometry](2026-12-12_discovery_observed-cooperative-cleavage.md) and [40107 factor](2026-12-12_discovery_observed-conditional-cleavage.md). The ungraded FIT census found 7.44% of pairs with identical supported primary, chain and ring membership had different directed edges. A binary incidence change alone does not reveal whether a model can resolve such cases correctly.

After the model author's signed full and products raw issue, check every geometry, like and factor increment against 40226 plus factor against 40107 before loading any labels. Same exposed 1,438 prospective and 845 historical owners, including every missing answer at zero RR. No protected roles, fitting or promotion. Compare lineage vs geometry, like, factor, one_step, exchangeable and erased on both policies plus products vs full on lineage and geometry, 14 simultaneous RR@25 intervals per role. Use the historical 85/15 weighting. Separate 18 simultaneous intervals for retained unweighted total, formula and conditional structure NLL per role and policy. Products isomer preferences over physical corrections and total posteriors, each over all rivals and the strongest symmetric rival, 24 simultaneous intervals per role. Use 8,192 paired family draws. Include standard source, heavy, natural product and exposure cells. Directional ties count half at 1e−5, RR ties use the metric.

For the products support diagnostic, reproduce the 40250/51 binary primary and combined secondary membership partitions. Subdivide identical pairs by separate chain and ring support. For those with identical nonempty membership under all three, read only the corresponding candidate rows from the authenticated 40364 adjacency. Check whether the directed measured parent and daughter peaks by channel differ in binary support. Exclude multiplicity from this signature. Report per-owner preference and paired flips, and first-place changes between these pairs, separately within each cell. The model can exploit rates even when binary support is identical. These descriptive cuts can contain very few pairs.

The model author predicts +.003 / +.004 vs geometry on prospective / historical products. I predict +.001 / +.002 because the directed information is sparse on exact membership matches and large competitors are selected after an already informative physical correction. Expect 3–12% of nonempty membership ties to differ on directed endpoints, fewer than five net firsts among all such ties on either panel, and a larger erasure than exchangeable deficit. The cost of geometry support checks was modest in 40250/51. CPU-only per role, 2 CPUs 5 GiB cap 54s .007 CPU-h, RSS 3.4 GiB 1.9 anonymous over earlier 15–19 CPU-s 2.95 GiB RSS 1.4 anonymous. Expect an additional .2 GiB to authenticate 41M historical paired edges, only selected serials expanded. CPU fixtures .003 CPU-h 1 CPU 2 GiB cap 36s .65 anonymous vs imports .48 GiB.

### 2026-12-12 · Named reference repair before scores

40537 passed eight fixtures (10s, .59 GiB anonymous). The first CPU grade attempts 40540/41 matched frozen controls but stopped before any score output (19/18s, 1.31/1.25 GiB anonymous). The earlier matched grading helper always names cross in the descriptive breakdown. This issue has geometry, like and factor as matched controls. Added [named reference helper](../../scripts/discovery/observed_anchor_grade.py), using the signed primary comparator geometry for those breakdowns and requiring that it is one of the exact controls. Reuse the existing comparison, replay, score, reference and interval functions without changing any signed source. Add a fixture with no cross arm and repeat the original CPU-only budgets. No change in predictions or contrasts. Immutable 40487 fit 4c4b4c5bfc7f0955edd986012778908be9949a252795e30c3e452515f1ce62bb. [40507 release](../../data/tmp/discovery_observed_event_20261212/fragment_lineage_issue/issue/receipt.json) 74f586920b293cdab23bb9ffc38071a71880aaf8fa77a79f4a2aab202045f941.

### 2026-12-12 · No first-place changes where equal peak sets admitted different edges

40551 passed all nine [fixtures](../../tests/test_discovery_observed_fragment_lineage_grade.py), 9s .59 GiB anonymous. [40556 prospective](../../data/tmp/discovery_observed_event_20261212/fragment_lineage_issue/prospective_grade.json) e15ec1363861a8792ca6f2b577608b2493fdf8d88eb5ec2f61debb4a0af8cef3 used 18.17 CPU-s, 2.95 GiB RSS and 1.38 GiB anonymous. [40557 historical](../../data/tmp/discovery_observed_event_20261212/fragment_lineage_issue/history_grade.json) cb7448b2666c1301e2f335709492aec1b789f3bdeb6ee43d5f27be77ee672893 used 19.58 CPU-s, 3.00 GiB RSS and 1.28 GiB anonymous. Geometry, like and factor matched their 40226 increments exactly. Factor also matched 40107 exactly. Each earlier support partition and every control preference in it reproduced 40250/51.

| Arm | Prospective products | Historical products | Prospective full | Historical full |
| --- | ---: | ---: | ---: | ---: |
| Lineage | .736925 | .518024 | .732309 | .520410 |
| Geometry | .737173 | .516924 | .732864 | .518647 |
| Like | .739849 | .519614 | .735715 | .519757 |
| Factor | .730526 | .511929 | .726716 | .506408 |
| One step | .737260 | .518082 | .732644 | .520422 |
| Exchangeable assignments | .736087 | .511795 | .731717 | .514179 |
| Erased | .736309 | .514221 | .731715 | .515604 |

| Lineage minus control, RR@25 | Prospective 1,438 | Historical 845 |
| --- | ---: | ---: |
| Geometry, products | −.000248 [−.005455,.004960] | +.001099 [−.006497,.008696] |
| Geometry, full | −.000555 [−.005729,.004619] | +.001763 [−.005768,.009294] |
| Like, products | −.002924 [−.009493,.003646] | −.001591 [−.013214,.010032] |
| Factor, products | +.006399 [−.002098,.014897] | +.006095 [−.006617,.018806] |
| One step, products | −.000335 [−.001325,.000654] | −.000058 [−.000195,.000078] |
| Exchangeable, products | +.000838 [−.003108,.004784] | +.006229 [−.002430,.014888] |
| Erased, products | +.000616 [−.003825,.005057] | +.003802 [−.003033,.010638] |

Primary predictions overshot the gain. The second update moved RR slightly downward in each products panel. Erasing the entire update cost less than averaging beliefs within each measured peak. Intervals across the fourteen contrasts include zero. Prospective products firsts gained/lost against geometry were 9/13 including one rescue from an incorrect formula. Historical 7/5 included two cross-formula rescues and one loss.

| Products conditional NLL difference | Prospective 1,233 | Historical 519 |
| --- | ---: | ---: |
| Lineage − geometry, formula | −.00293 [−.00761,.00174] | +.00204 [−.01224,.01632] |
| Lineage − geometry, structure given formula | −.00689 [−.02225,.00847] | +.02293 [−.01104,.05690] |
| Lineage − geometry, total | −.00982 [−.02632,.00668] | +.02497 [−.01238,.06232] |
| Lineage − one step, total | +.00014 [−.00031,.00059] | +.00002 [−.00112,.00115] |
| Lineage − exchangeable, total | −.00662 [−.02092,.00769] | +.00171 [−.02424,.02767] |
| Lineage − erased, total | −.00443 [−.02034,.01148] | +.01800 [−.02005,.05605] |

Conditional NLL is unweighted. These 18-way simultaneous intervals also span zero. The high link count on history did not produce better calibration. The table below reports physical preference against the answer's same-formula competitors, averaged within owner first. Pair counts in subgroups add, owner counts can overlap.

| Peak support | Prospective owners / pairs | Geometry | Lineage | Erased | Historical owners / pairs | Geometry | Lineage | Erased |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Different primary | 1,220 / 121,862 | .9727 | .9744 | .9743 | 503 / 41,987 | .9302 | .9308 | .9328 |
| Equal primary, different secondary | 607 / 5,156 | .7820 | .7873 | .7936 | 286 / 2,817 | .7320 | .7271 | .7334 |
| Equal primary and combined secondary | 420 / 1,434 | .6248 | .6057 | .6022 | 226 / 1,045 | .5714 | .5876 | .5859 |
| Equal nonempty primary, chain and ring sets | 388 / 1,062 | .6040 | .5833 | .5856 | 205 / 806 | .5667 | .5792 | .5810 |
| Of these, different edges | 50 / 98 | .7150 | .6800 | .6500 | 45 / 100 | .4998 | .4976 | .4876 |
| Same nonempty edges | 314 / 712 | .6015 | .5770 | .5841 | 150 / 377 | .5815 | .5918 | .5969 |
| Neither has edges | 52 / 252 | .5901 | .5929 | .5929 | 22 / 329 | .5981 | .6388 | .6388 |

The 98 and 100 different-edge pairs comprise 9.23% and 12.41% of matched nonempty membership. Both drawings usually have some ancestry. Only 6/2 prospective and 1/1 historical pairs showed edges on the answer/rival alone. Removing ancestry or replacing the model with geometry caused zero first-place flips involving those 98 or 100 pairs. On the same supported edges, lineage vs geometry changed firsts by 0 to 3 and 2 to 0. Against all strongest symmetric isomers the physical preference shifted +.00571 [−.01581,.02722] / +.00196 [−.03581,.03972], posterior −.00489 [−.01694,.00716] / .00000 [−.01756,.01756]. All isomer physical preference moved +.00118 [−.00077,.00314] / +.00177 [−.00377,.00731].

Enveda-180 700 geometry→lineage .83654→.83392, NP examples 38 .67337→.67767. Historical NP250 subgroup 99 .64298→.63572, low literature 79 .42852→.43354 and heavy 79 .64597→.64137. These are descriptive. The signed representation permits different ancestry on a minority of exact coverage ties. Existing assignment weights and rates still differ in many others. The lack of category-specific firsts leaves little direct support for the original mechanism in this reader. A model that enforces consistency over shared parent assignments across daughters or permits additional unobserved ancestors remains an open question. No protected evaluation or promotion.

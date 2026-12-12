---
date: 2026-12-12
line: discovery
arm: observed-residual-background
status: completed
result: "40060/59. Products chemistry vs cross .72926 vs .72435 on 1,438 prospective, +.00491 simultaneous 95% [−.00181,.01163]. On 845 historical .51137 vs .50067, +.01070 [−.00156,.02296]. Erasing its fine mass ratios costs .03999/.04615. Chemistry vs fitted flat +.00222/+.00164 remains unresolved."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_residual_grade.py, scripts/discovery/observed_objective_grade.py
scratch: data/tmp/discovery_observed_event_20261212/residual_background_issue/
---

## 2026-12-12 · Does the likelihood of an accidental product match improve raw discrimination?

Searches for residual-background, 39862, 39322, charge-calibration and path-isotope found [the proposed density ratio](2026-12-12_discovery_residual-background.md), [training across formulas](2026-12-12_discovery_observed-cross.md), [the direction audit](2026-12-12_discovery_observed-cross-scale.md), [repeat](2026-12-12_discovery_observed-yield.md), [the weak drift correction](2026-12-12_discovery_charge-calibration.md), [precision signatures](2026-12-12_discovery_prospective-precision.md), [the path error bound](2026-12-12_discovery_path-isotope.md) and [the equal-coverage control](2026-12-12_discovery_observed-internal-loss.md). Cross improved historical relative formula evidence considerably over the restricted reader but same-formula physical preference barely changed. In these comparisons a useful product error model should distinguish candidates even where both explain the same set of peaks. A background built only from a candidate's own matching alternatives could also remove too much information about that candidate.

Use the issuer's shared raw full and products scoring job only. The density models use the same competition as cross. Flat normalizes fine mass against a uniform background within the accepted direct-or-loss window. Chemistry learns a background mixing this uniform term with distinct mass pairs across both cut depths. Without fixes this same fitted checkpoint's background to uniform, erased sets its fine-mass ratios to one. Before either development grade, seal the four responses per arm for the 845 historical and 1,438 prospective owners. Verify both cross and repeat corrections bitwise on all four against 39862 and repeat also against 39322. No protected role or hidden outcomes, changes to admission, priors or tuning.

Primary products chemistry − cross. Test chemistry vs flat, without, erased and repeat, flat vs cross, without vs erased and cross vs repeat, for eight contrasts. Simultaneous family 95% limits on the 16 within-policy RR@25 differences plus products minus full for chemistry and cross. Every miss counts zero. Historical RR uses .85 members and .15 masked C3. Use 8,192 family draws for all intervals. For each policy separately compare three NLL differences per contrast (formula, within-formula structure, total) simultaneously over 24, unweighted on retained answers. Report first choices, historical heavy550_notwin, np250 and C2 NP, single and multiple acquisitions, and source controls.

Use the [39976/79 comparison](2026-12-12_discovery_observed-cross-scale.md) on products to distinguish the physical score from the full posterior. For each eligible owner average over all other offered formulas or all other same-formula drawings, with half credit within 1e−5. Compare chemistry vs cross, flat, without and erased. Report simultaneous limits within level over the four contrasts × physical and posterior, along with isomer preference and formula preference assuming uniform within-formula priors as a separate sensitivity. Also examine both raw policies with exact equality of the separate 96-bit one-cut and two-cut matched peak masks. Within those same-formula pairs, test how often the broad equality breaks when both product and loss satisfy the 39925 precision criterion. Exclude clipped residuals from fine support as the fitted reader does. Count whether a matched peak has more than one distinct uncensored mass pair across both depths. Describe the effect of chemistry over without by this ambiguity on the truth. These selected subsets are explanatory, with no role in the score or arm selection.

The model author's products predictions vs cross are +.004 prospective and +.006 historical. I predict .727 and .503 vs .72435 and .50067. Chemistry minus flat +.001 and +.002, vs frozen without +.003 and +.003, vs erased +.030 and +.025. I expect prospective retained formula NLL −.005 and historical −.02, and within-formula preference changes ≤.003 overall. Predict at least 5% of equal broad-mask pairs are separable at joint 5 ppm, with an advantage for chemistry there. Severe mass redundancy may make the cases with multiple signed mass pairs unusually sensitive to the choice of denominator.

One GPU issuance by the model author, using the current signed observed_event_direct. 39862 profile 18.45 CPU-s, 16s after imports, 3.12 GiB RSS 2.16 anonymous 1.63 device reserved. Forecast 21–35 GPU-s, .008 CPU-h, 3.4 RSS 2.6 anonymous 4.5 reserved, vs one authenticated load, four physical supports and the previous seven evaluations per support. Agreed priority 2 gpuscope cap 4 GiB host / 7 device 3 CPUs 49s if required by the measured density cost. CPU fixtures 2 CPUs 3 GiB 30s, .003 CPU-h .7 anonymous vs .45 imports. Grade per role cpujob 2 CPUs 5 GiB 52s, .007 CPU-h 3.5 GiB mapped and 1.9 anonymous vs 39802/03 at 17–18 CPU-s, ≤3.14 mapped and 1.49 anonymous, adding the NLL intervals, rival attribution and signed residual mask reads. Use existing incidence projections and sparse reductions, no scoring or new chemistry on CPU.

### 2026-12-12 · Signed responses and test controls

[40008 raw tape](../../data/tmp/discovery_observed_event_20261212/residual_background_issue/issue/receipt.json) `17e0126fe8efbc14a50c5141215e9b4cec70a27eb37a2403fdd6443beca7d944` from 39996 `088cbd3f9428179545f5caf197394633fd177bc9442f981a6256ed81da0d7fe5`. One job by the model author, 2 CPUs 4 GiB host and 6 device, 35s limit. 13.93 CPU-s, 3.23 GiB RSS, 2.19 anonymous and 1.63 reserved. Cold 3.57s, warm 1.19–1.32s. Over 88,947 historical and 146,790 prospective common assignments the largest inter-policy difference across all responses was 7.63e−6. The within-policy bitwise gate against the previous fit still applies.

40033 passed five fixtures, .66 GiB anonymous. Checks cover exact arms and forbidden roles, repeated paths at both depths, both clipping endpoints, peak index 95, owner weighting, equal coverage and support distinctions, half ties and missed answers. For the explanatory ambiguity split count distinct uncensored signed mass pairs per candidate-peak. Group retained answers by no finite support, at most one distinct pair per measured peak, fewer than half the finite peaks ambiguous, and at least half ambiguous. Unweighted descriptive counts. Physical and posterior comparisons use one eight-contrast family per level, uniform sensitivity one further four-contrast family. No labels were needed to define these cells.

### 2026-12-12 · Raw panels and paired decisions

[40060 prospective](../../data/tmp/discovery_observed_event_20261212/residual_background_issue/prospective_grade.json) `4c5119639b32baebf949555953702115d7ea9f98130a0dcde9dc394627b7c5d7` and [40059 history](../../data/tmp/discovery_observed_event_20261212/residual_background_issue/history_grade.json) `50bb0a6ae5d7a276c82ed1e3882c082060d90bd4283d0c45e573a026768211ef` passed both bitwise control replays, owner, label and reference checks. All intervals below use simultaneous family 95% limits in their registered families unless specified. These are adaptive development comparisons. Historical score weights differ from the unweighted descriptive cells. All 238 historical masked C3 remain at zero.

| RR@25 | Prospective 1,438 | Historical 845 |
|---|---:|---:|
| Products chemistry vs cross | .72926 vs .72435 | .51137 vs .50067 |
| Difference | +.00491 [−.00181,.01163] | +.01070 [−.00156,.02296] |
| Full chemistry vs cross | .72524 vs .71943 | .51431 vs .50064 |
| Difference | +.00580 [−.00089,.01250] | +.01367 [−.00110,.02845] |
| Products chemistry − full chemistry | +.00402 [−.00443,.01248] | −.00294 [−.01686,.01097] |
| Products chemistry − repeat | +.01005 [.00223,.01788] | +.02413 [.00508,.04318] |
| Products chemistry − flat | +.00222 [−.00306,.00749] | +.00164 [−.00827,.01156] |
| Products chemistry − without | +.00113 [−.00331,.00556] | +.00622 [−.00057,.01300] |
| Products chemistry − erased | +.03999 [.02505,.05493] | +.04615 [.02284,.06947] |

Products chemistry − cross marginal intervals [.00037,.00953] and [.00339,.01971] exclude zero. All four simultaneous intervals for that comparison include zero. The size of the gain exceeded the forecast in history. Products chemistry recovered 21 first positions and lost 14 prospective, only 1 recovered and 4 lost across formulas. History recovered 15 and lost 7, including 4 and 0 across formulas. Full recovered and lost 22/12 prospective, 19/9 history, including 1/2 and 9/0 across formulas. A change in the first drawing's formula need not change whether the first drawing is correct.

| Retained products NLL in nats | Prospective 1,233 | Historical 519 |
|---|---:|---:|
| Formula chemistry − cross | +.01156 [−.02244,.04556] | −.01799 [−.11614,.08017] |
| Structure given formula | −.02784 [−.06549,.00982] | −.05233 [−.14191,.03726] |
| Total | −.01628 [−.05514,.02259] | −.07031 [−.19915,.05852] |
| Structure chemistry − without | −.01645 [−.03427,.00138] | −.07545 [−.12984,−.02106] |
| Total chemistry − without | −.01545 [−.03401,.00312] | −.09163 [−.15035,−.03290] |
| Total chemistry − flat | +.00267 [−.02015,.02549] | +.00663 [−.05964,.07290] |

Full retained 1,226 and 517. Formula NLL differences vs cross +.03161/−.06057, structure −.03129/−.04594, total +.00032/−.10651. The fitted density ratio matters under erasure, but an erasure also puts the fit outside its training conditions. Flat trained against uniform clutter captures much of the gain over cross. The historical structure loss change under the frozen denominator intervention is stronger evidence of dependence on that term than the ranking comparison with separately fitted flat.

| Products cell | n / retained | Cross | Chemistry | First recovered / lost |
|---|---:|---:|---:|---:|
| Prospective Enveda-180 | 700 / 651 | .81794 | .82243 | 8 / 4 |
| Enveda NP examples | 38 / 37 | .67384 | .68137 | 1 / 1 |
| GNPS | 400 / 313 | .65736 | .66673 | 10 / 5 |
| MassBank | 300 / 232 | .60168 | .60131 | 2 / 4 |
| train_and_v13_clear | 1,367 / 1,168 | .72622 | .73076 | 19 / 13 |
| Prospective single | 210 / 139 | .53208 | .53471 | 4 / 4 |
| Prospective multi | 1,228 / 1,094 | .75723 | .76253 | 17 / 10 |
| History heavy550_notwin | 79 / 70 | .56986 | .57306 | 1 / 1 |
| np250 | 99 / 93 | .63056 | .64207 | 5 / 3 |
| np_lowlit | 79 / 54 | .41537 | .43230 | 1 / 1 |
| v13_C2_np | 381 / 318 | .50989 | .52275 | 8 / 5 |
| History single | 225 / 141 | .37098 | .37557 | 3 / 3 |
| History multi | 620 / 378 | .44205 | .45270 | 12 / 4 |

### 2026-12-12 · What the physical score distinguishes

Products preference for the answer over other formulas or other structures at its formula. Physical structure comparison subtracts base log prices. Physical formula evidence subtracts base log mass from the final log mass over retained drawings. This still weights within-formula evidence by the original proportions. Uniform instead averages exponentiated evidence over those drawings.

| Preference, cross → chemistry | Prospective | Historical |
|---|---:|---:|
| Other formulas, owners / pairs | 720 / 4,943 | 362 / 5,485 |
| Physical | .98168 → .97757 | .93989 → .94981 |
| Difference | −.00411 [−.01105,.00284] | +.00992 [−.00071,.02056] |
| Uniform | .97409 → .97438 | .93488 → .93966 |
| Posterior | .99607 → .99571 | .98142 → .98347 |
| Same formula, owners / pairs | 1,227 / 128,452 | 511 / 45,849 |
| Physical | .95476 → .95692 | .90650 → .91256 |
| Difference | +.00217 [−.00070,.00504] | +.00605 [−.00276,.01487] |
| Posterior | .98391 → .98557 | .95345 → .95570 |

The opposing formula changes agree in direction with the different first-place rescues. Assuming uniform within-formula weights reduces that divergence. In the same-formula comparison, the prospective change is within the prediction and the historical one is larger. Physical preference vs erased gained .01497 [.00814,.02180] and .03907 [.02328,.05487]. Vs without it changed only +.00012 and −.00045. Relative probabilities of close contenders can matter more to log loss than the order of these many pairs.

Exactly equal broad one- and two-cut masks matched [39802/03](2026-12-12_discovery_observed-internal-loss.md) on products. Joint 5 ppm split 218/1,434 pairs (95 of 420 owners) prospective and 64/1,045 (29 of 226) historical, exceeding 5% in both. On full the counts were 198/1,365 and 58/942. The predicted physical gain in the split subgroup failed on both policies. Products physical preference there fell from .7073 to .6879 and .7502 to .7300, while posterior preference moved .9192 → .9403 and .9086 → .9086. Full physical preference fell .6911 → .6722 and .8111 → .7877. Across all products broad-equal pairs, physical preference rose .5962 → .6026 and .5617 → .5768. Among those still equal at 5 ppm it rose .5840 → .5934 and .5500 → .5660. Both precision subgroups can contain the same owner. The bulk of equal-coverage alternatives remain hard even with precision. Differences here can include changes to the learned representation and rate, since cross has a different mass readout.

| Multiply explained truth peaks on products | Prospective n, chemistry − without RR | Historical n, chemistry − without RR |
|---|---:|---:|
| No finite pair | 2, .00000 | 4, .00000 |
| Exactly one pair per explained peak | 106, +.00154 | 79, +.02281 |
| Some ambiguous, fewer than half | 1,003, +.00143 | 328, +.00513 |
| At least half ambiguous | 122, +.00015 | 108, +.00885 |

The denominator acts even with one plausible ion. There is no monotone increase in the measured effect with truth ambiguity. The categorization leaves the rivals unconstrained. Across all candidate-peak positions with finite assigned routes, 1,957,979 of 7,685,627 prospective and 1,362,844 of 4,372,188 historical had more than one distinct signed pair. A residual hit a clipping endpoint in 38,152 / 16,270,988 (0.234%) and 116,599 / 15,864,650 (0.735%) products routes, and 37,028 / 15,874,298 and 116,265 / 15,501,995 on full. Compare [39966](2026-12-12_discovery_residual-background.md) at 1,109 / 827,763,970 (0.000134%) FIT. The incidence shift warrants checking selection of alternative carrier hypotheses before assuming equivalent censoring between FIT and raw evaluation. It does not measure how often the winning structure is affected.

40060/59 took 19.94/20.69 CPU-s in process, 15.13/15.68 inside the grade scope. Peaks 2.95/2.90 GiB RSS and 1.40/1.23 GiB anonymous, 4.75/4.75 with file cache. Sealed issues and grade files together occupy 15,227,053 bytes. No further scoring or changes to the evaluated model.

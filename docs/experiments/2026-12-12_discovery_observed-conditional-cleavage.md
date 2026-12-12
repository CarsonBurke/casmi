---
date: 2026-12-12
line: discovery
arm: observed-conditional-cleavage
status: completed
result: "40137/36 products posterior vs quality on 1,438 prospective .73128 vs .72286 (+.00842 simultaneous 95% [.00036,.01648]), 845 historical .51200 vs .50624 (+.00576 [−.00813,.01964]). Reversing direction costs −.00015/+.00006. Factor .73053/.51193 and raw .73318/.50997."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_event_direct.py, scripts/discovery/observed_conditional_cleavage_grade.py
scratch: data/tmp/discovery_observed_event_20261212/conditional_cleavage_issue/
---

## 2026-12-12 · Does a directed posterior update distinguish isomers under raw competition?

Searches for conditional-cleavage, 40002, 39862 and 39322 found [the activity update](2026-12-12_discovery_conditional-cleavage.md), [40002 quality](2026-12-12_discovery_observed-scan-marks.md), [39862 cross](2026-12-12_discovery_observed-cross.md), [39322 repeat](2026-12-12_discovery_observed-yield.md) and [39802/03 transition comparison](2026-12-12_discovery_observed-internal-loss.md). The earlier transition fit gained on prospective while losing on historical. The new controlled comparison uses the quality fit, raw TRAIN FIT and complete chemistry as context.

Issue 40077 `e26ff494cc581d145b9c49cca6fcf9d608655fc7a374b18f9646a71efad4495d` via observed_event_direct, both full and products raw history 845 and prospective 1,438 before opening any outcome. Verify quality and cross physical tensors bitwise against 40002 and cross against 39862 on all four projections. No repeat in this fit. Use all answers and misses, historical .85 members and .15 masked C3, no protected roles, optimization on these labels or leaderboard inference. Follow the twelve raw comparisons from conditional_cleavage_issue plus raw vs factor and quality vs cross, both policies plus products − full for posterior and quality. Primary products posterior − quality. Use 8,192 family draws for 30 simultaneous RR@25 intervals per panel and 42 simultaneous retained conditional NLL intervals per policy and panel. Include heavy molecules, natural products, sources, single/multiple scans and multi-scan on the same carrier. Compare physical preference and posterior preference over other offered formulas and same-formula rivals at products, averaged per owner. Compare the fitted posterior model to quality and frozen reverse, static, erased. Report simultaneous limits within level over four contrasts × two preferences. Quantify strongest rival effects descriptively.

The model author predicted .735/.518 products. 40002 quality gives .72286/.50624. I predict .728/.510, posterior exceeding factor by .002/.003, raw by .001/.002, static by .002/.003 and erased by .015/.020. Expect a larger effect on multiple same-carrier scans. Reversal should cost ≥.003 there. The main risk is that most useful transition evidence is already paid at direct endpoints and the activation term perturbs calibration.

Issue priority 2 gpuscope 4 CPUs 4 GiB host 5 GiB device 40s cap. Estimate .006 CPU-h, 17–28 GPU-s, RSS 3.5 GiB 2.4 anonymous and 2.1 device reserved, against 40002's nine responses with 14.03 CPU-s 11s worker, 3.26 RSS 2.20 anonymous and 1.76 device. One extra response plus measured transition table. CPU fixtures 2 CPUs 3 GiB 33s .002 CPU-h .65 anonymous vs .48 imports. CPU grades per role 2 CPUs 5 GiB 52s .006 CPU-h, 3.2 RSS and 1.6 anonymous vs 40023–24 13.6–14.9 CPU-s, 2.93 RSS 1.37 anonymous. No new chemical matching.

### 2026-12-12 · Pre-grade response receipt

40107 [issued](../../data/tmp/discovery_observed_event_20261212/conditional_cleavage_issue/issue/receipt.json) `629e99e3fe8573e783f63f12716e9f9b6c68d0ae4c7685030ff0ea1c3f7d1ef8`. 19.30 CPU-s, 3.26 GiB RSS, 2.18 anonymous, .96 GiB device allocated and 1.69 reserved. 88,947 and 146,790 shared positions across policies differed by at most 3.82e−6. Use acquired scans before anchor selection for the same-carrier cell. Require the identical declared adduct and parent m/z within 10 ppm in two distinct admitted scans of one owner, also report the remaining multiple-scan cell. Use the larger of each rival's normalized probabilities in the two arms to select a symmetric strongest rival.

### 2026-12-12 · Raw assignment and directed controls

40133 passed six fixtures including one-bit changes to quality and cross, role and layout guards and half-credit tied preferences. [40137 prospective](../../data/tmp/discovery_observed_event_20261212/conditional_cleavage_issue/prospective_grade.json) `a4799ab516533a3663a8754c9bde527036bb6897fe3caba2281df1b5976d1cb1` and [40136 history](../../data/tmp/discovery_observed_event_20261212/conditional_cleavage_issue/history_grade.json) `f0b49c2b8a2cbd553d0e5e405b10b4f29f6133337f8dabb4ccbce733cd7604ba` passed both reference replays on every tensor, repeated credits and outcome hashes. All intervals here are simultaneous 95% bands over the registered families, specific to these adaptive panels.

| RR@25 | Quality | Factor | Raw | Internal | Posterior | Rich | Reverse | Static | Erased |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prospective 1,438 products | .72286 | .73053 | .73318 | .73164 | .73128 | .73064 | .73143 | .73039 | .72328 |
| Prospective full | .71855 | .72672 | .72915 | .72653 | .72655 | .72608 | .72707 | .72630 | .71862 |
| Historical 845 products | .50624 | .51193 | .50997 | .51180 | .51200 | .50894 | .51194 | .51004 | .49906 |
| Historical full | .50541 | .50641 | .50866 | .50882 | .50807 | .50586 | .50752 | .50612 | .49531 |

| Contrast | Prospective | Historical |
|---|---:|---:|
| Products posterior − quality | +.00842 [.00036,.01648] | +.00576 [−.00813,.01964] |
| Full posterior − quality | +.00800 [−.00019,.01619] | +.00266 [−.01044,.01576] |
| Posterior products − full | +.00473 [−.00390,.01336] | +.00393 [−.01050,.01836] |
| Products raw − quality | +.01031 [.00153,.01909] | +.00373 [−.01409,.02156] |
| Products raw − factor | +.00265 [−.00362,.00892] | −.00196 [−.01288,.00897] |
| Products posterior − factor | +.00076 [−.00449,.00600] | +.00007 [−.00817,.00831] |
| Products posterior − raw | −.00189 [−.00792,.00413] | +.00202 [−.01133,.01538] |
| Products posterior − internal | −.00036 [−.00575,.00503] | +.00020 [−.00729,.00769] |
| Products posterior − rich | +.00064 [−.00502,.00630] | +.00305 [−.00604,.01215] |
| Products posterior − reverse | −.00015 [−.00391,.00362] | +.00006 [−.00251,.00263] |
| Products posterior − static | +.00089 [−.00286,.00465] | +.00195 [−.00316,.00706] |
| Products posterior − erased | +.00800 [−.00125,.01725] | +.01294 [−.00230,.02818] |

Products posterior vs quality recovered 32 first places and lost 15 prospective, including 4 recovered and 1 lost across formulas. In history 20/13 included 3/3 across formulas. On full these counts are 33/15 including 5/1 and 15/12 including 2/2. The primary prospective result is positive under the registered family. The direction prediction fails in both panels. The simpler factor fit captures most of the effect. The model depends more on the marginal transition evidence than on which end receives the change in activity. Erasure tests dependence in a frozen model, with a possible distribution change at inference.

| Products NLL change, retained only | Prospective 1,233 | Historical 519 |
|---|---:|---:|
| Posterior − quality, formula | −.01139 [−.03544,.01267] | −.01584 [−.06014,.02846] |
| Structure conditional on formula | −.01996 [−.05422,.01431] | −.03132 [−.11608,.05343] |
| Total | −.03135 [−.07344,.01075] | −.04716 [−.14759,.05326] |
| Raw − quality, total | −.04679 [−.08850,−.00509] | −.02814 [−.11675,.06047] |
| Posterior − cross, total | −.08145 [−.15741,−.00548] | −.28870 [−.49714,−.08026] |
| Posterior − erased, total | −.03892 [−.07562,−.00222] | −.08550 [−.17865,.00764] |
| Posterior − reverse, total | +.00154 [−.00546,.00855] | +.00811 [−.00514,.02137] |

Full retained 1,226 and 517. Posterior − quality formula NLL −.01258/+.02000, structure −.01981/−.02340, total −.03239/−.00340. Compare the unchanged denominator of offered structures in every within-policy contrast. Between policies both support and scores differ.

| Products cell | n / retained | Quality | Raw | Posterior | Reverse |
|---|---:|---:|---:|---:|---:|
| Prospective same carrier | 1,147 / 1,031 | .76690 | .77889 | .77595 | .77645 |
| Other multiple | 81 / 63 | .59544 | .59904 | .60346 | .59912 |
| Single | 210 / 139 | .53147 | .53524 | .53662 | .53656 |
| Enveda-180 | 700 / 651 | .81464 | .82311 | .82149 | .82093 |
| GNPS | 400 / 313 | .65314 | .66773 | .66542 | .66491 |
| MassBank | 300 / 232 | .60958 | .61425 | .61407 | .61843 |
| train_and_v13_clear | 1,367 / 1,168 | .72514 | .73416 | .73253 | .73295 |
| History same carrier | 478 / 286 | .44035 | .44649 | .44928 | .44857 |
| Other multiple | 142 / 92 | .48118 | .47251 | .47119 | .47103 |
| Single | 225 / 141 | .36756 | .37182 | .37317 | .37459 |
| np250 | 99 / 93 | .64795 | .66149 | .64507 | .64794 |
| np_lowlit | 79 / 54 | .41138 | .39705 | .40046 | .40192 |
| heavy550_notwin | 79 / 70 | .59635 | .61401 | .60541 | .60477 |
| v13_C2_np | 381 / 318 | .51966 | .52409 | .52714 | .52820 |

These are unweighted descriptive cells including misses. Same-carrier reversal changed RR by less than .001 in each panel, well under the .003 prediction. History changed direction in other multiple scans and low-literature natural products compared to the primary panel direction. Those are small subgroups.

### 2026-12-12 · Is the answer physically preferred to the other drawings?

At products, compare all offered alternatives and separately the single symmetric strongest rival. Use equal weight per eligible owner and half credit within 1e−5 as in [39976/79](2026-12-12_discovery_observed-cross-scale.md). Physical evidence subtracts the retained base log prices at structure level and base log mass after grouping at formula level. The latter still depends on the base relative weights within the formula. Posterior preference includes the base.

| Posterior model − quality | Prospective | Historical |
|---|---:|---:|
| Formula owners / rivals | 720 / 4,943 | 362 / 5,485 |
| Physical | +.00561 [−.00327,.01449] | −.00280 [−.01469,.00909] |
| Posterior | −.00164 [−.00649,.00320] | +.00087 [−.00044,.00218] |
| Same-formula owners / rivals | 1,227 / 128,452 | 511 / 45,849 |
| Physical | +.00297 [−.00241,.00836] | −.00036 [−.01155,.01084] |
| Posterior | +.00131 [−.00025,.00287] | +.00035 [−.00380,.00450] |
| Strongest same-formula physical | −.00815 | +.02348 |
| Strongest same-formula posterior | +.01141 | +.01370 |

Against the frozen erased control, same-formula physical preference rose +.00167 [−.00231,.00564] and +.01065 [.00197,.01932]. Against reversal, it moved −.00022/−.00048. Relative to quality, posterior preference improved over the strongest same-formula rival in both populations, but physical preference fell there on prospective. A correctly ordered pair after accounting for the base can still have less physical evidence for the answer. Strongest-rival summaries are descriptive, and the identity selected can depend on both models.

40137/36 took 14.85/16.59 CPU-s per process and 10.53/12.04 in scope, RSS 2.96/2.92 GiB, 1.42/1.26 anonymous. The ten response tensors per role and policy with signed receipt and grades occupy 25,025,650 bytes. No promotion or holdout access.

---
date: 2026-12-12
line: discovery
arm: observed-physical-centers
status: completed
result: "40434/35 raw products RR physical minus width +.000455 on 1,438 prospective (simultaneous 95% [−.00368,.00459]), +.000428 on 845 historical [−.00486,.00572]. High-shift retained structure NLL rose .00992 on 496 and .00370 on 167. No clear gain from correcting centers."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_matched_grade.py, scripts/discovery/observed_physical_centers_grade.py
scratch: data/tmp/discovery_observed_event_20261212/physical_centers_issue/
---

## 2026-12-12 · Do physically supervised shifts improve raw assignment at fixed resolution?

Searches for physical-centers and 40282 found [the detached location loss](2026-12-12_discovery_physical-centers.md), [the learned shift direction](2026-12-12_discovery_precision-mechanism.md) and [the earlier exposure result](2026-12-12_discovery_observed-precision-path.md). The earlier calibrated and conditioned fits were close in RR and retained NLL. The most promising cell in the prior development read was elevated positive predicted shift, where the fitted zeroing control degraded NLL by .00578 prospective and .02385 historical. That contrast disabled both center and scale. The new trial learns location from robust residuals with no ranking-loss gradient to the prediction of location, and allows separate frozen interventions on scale and location.

Use the model author's immutable raw observed_event_direct response after both full and products releases on the 1,438 prospective and 845 historical development queries. Verify calibrated, conditioned, chemistry, cross, repeat against 40244 before any outcomes. Also verify chemistry, cross and repeat against 40008, cross and repeat against 39862 and repeat against 39322 at every position, including padding. No held, protected or test roles. Keep all misses at zero, .85 members and .15 masked historical. Primary products physical vs width. Use all ten raw contrasts from physical_centers_issue plus unit_width vs zeroed, stationary vs zeroed and stationary vs width. Also compare products vs full for physical and width. Within each role, use 8,192 family draws and simultaneous bands over 28 RR contrasts, 39 retained NLL contrasts per policy (formula, structure given formula and total), and 52 products isomer contrasts (physical evidence and posterior over all and strongest symmetric alternatives). Inspect first choices, heavy, NP, low literature, multiple and single scans and source cells.

Reproduce 40282/83 no-shift, low and high cells exactly, split at the median positive RMS predicted_shift over corrected_support > 0. This is an estimate of signed alignment informed by repeat measurements. It is distinct from the new model's predicted centers. Reuse the censoring masks from the [40153](2026-12-12_discovery_observed-residual-clips.md) census. In the high cell on products register the same 39 simultaneous NLL family and a separate diagnostic for the frozen 2 × 2 decomposition on high, low and zero. Each physical, stationary, unit_width and zeroed intervention uses the same fitted weights. Average the displacement effect at learned and unit width, and the width effect at learned and zero displacement. Their sum must be the observed both-on vs both-off improvement. Interaction is how the location effect changes when width is learned. All other subgroup summaries descriptive.

The model author expects less than .002 RR movement vs calibrated on full, and a ≥.005 reduction in structure NLL vs width on high drift. I predict products physical .731/.509 vs width .730/.508, high-shift structure NLL −.004/−.010 vs width, and larger overall dependence on width than center. Coverage agreements limit the scope for shifts to separate isomers. An inaccurate fitted correction could still help by concentrating scores around the right retained structure.

Two CPU grades via cpujob, 2 CPUs 5 GiB 52s each, forecast .006 CPU-h per role, 3.2 GiB RSS and 1.6 anonymous vs measured 40282/83 at 17.24–17.88 CPU-s 2.99 RSS 1.41 anonymous with the same inputs, fewer contrasts and one additional cell interval family here. CPU fixtures 2 CPUs 3 GiB 33s .002 CPU-h .65 anonymous vs .48 imports. No GPU here. No new molecular processing.

### 2026-12-12 · Before opening

40372 had already written the signed fit and then hit its 64s guard at shutdown. [40402](2026-12-12_discovery_physical-centers.md) independently verified fit `718a9594a618c05fa3a1760dd8712f82ce8c6507c1fec29048285209bd56a1bc`, ancestry, weight digest, strict finite parameter loading and both complete four-pass reports. 40400 passed eight CPU fixtures, .57 GiB anonymous, covering each reference response, forbidden role, family order and the two-factor decomposition with unoffered targets. For the high-drift uncertainty read only the matching role's family array from the authenticated [existing outcome archive](../../data/tmp/discovery_rel_raw_completion_20261212/k2/grade.npz) after replay. Require its digest to agree with 40282/83 and the newly authenticated family order.

### 2026-12-12 · First attempt did not release a score

40407 timed out at 37s before the products pass for prospective was complete. The partial historical file has no signed response receipt. No outcomes opened. The model author owns raw reissue. Historical products took 7.92s worker and prospective full 8.72s, slower than 40244. Host peak 2.2 GiB anonymous, 1.65 GiB device reserved.

### 2026-12-12 · 40417 release and 40434/35 paired grades

40417 sealed both roles and policies in [the response](../../data/tmp/discovery_observed_event_20261212/physical_centers_issue/issue/receipt.json) `e23d78dadd543901f5260ee67429aee9a0e1bf8302e6c60a9d7ea7ea60f3690a`. Producer confirmed the earlier partial historical file had the same digest and removed the duplicate. The replay matched all declared controls bitwise in all four placements before reading outcomes. The full and products passes batch differently. On shared physical positions the largest absolute score differences under that change were 7.63e−6 across 146,790 prospective positions and 4.77e−6 across 88,947 historical ones.

40417 used 31.40 CPU-s, 3.19 GiB RSS, 2.16 anonymous and 1.65 device reserved. The [historical grade](../../data/tmp/discovery_observed_event_20261212/physical_centers_issue/history_grade.json) `07f100d3dff82a16c7abe655dfdb9d9d411d35dd30e437d8938ce91c3014af3a` used 19.83 CPU-s and 2.93 GiB RSS, 1.24 anonymous. The [prospective grade](../../data/tmp/discovery_observed_event_20261212/physical_centers_issue/prospective_grade.json) `6be3d6928a805a0313e2569ebae6e6c7da98aab9a7bf75dd8a6f449891dab064` used 19.36 CPU-s and 2.92 GiB RSS, 1.33 anonymous. The response and both grades use 25,378,674 bytes. Both grades bind wrapper `1f06556a65e07d1bf4391499c50f67ab6bf337e02725350527d1172c722f2c75`.

All entries below use prospective then historical order. RR includes all 1,438 and 845 queries. Historical aggregate follows the registered .85/.15 attribution. The table shows raw RR@25 for the two policies.

| Reader | Products prospective | Products historical | Full prospective | Full historical |
| --- | ---: | ---: | ---: | ---: |
| Physical | .729231 | .508568 | .724920 | .509555 |
| Width | .728776 | .508140 | .724716 | .509862 |
| Calibrated | .730605 | .508607 | .726634 | .508272 |
| Conditioned | .729024 | .508556 | .724804 | .511239 |
| Chemistry | .729261 | .511372 | .725237 | .514312 |
| Cross | .724350 | .500675 | .719433 | .500637 |
| Repeat | .719207 | .487240 | .715067 | .486433 |
| Stationary | .728395 | .510275 | .724703 | .511112 |
| Unit width | .729953 | .505336 | .725606 | .505857 |
| Zeroed | .728735 | .508345 | .725368 | .509448 |

The primary products difference was +.000455 [−.00368,.00459] and +.000428 [−.00486,.00572] with the registered simultaneous 95% family bands. Physical rescued 8 first choices and lost 5, then rescued 2 and lost 3 historically. Full differences were +.000204 [−.00424,.00465] and −.000307 [−.00675,.00614]. Against Calibrated, full moved −.001714 [−.00720,.00377] and +.001284 [−.00674,.00930]. The absolute point movements were under the predicted .002. The intervals still permit larger changes.

For truth present among the products candidates (1,233 and 519), Physical minus Width changed formula NLL by +.01525 [−.03151,.06201] and +.00364 [−.01509,.02236], structure NLL given the formula by +.00336 [−.00509,.01181] and −.00985 [−.02794,.00825], total NLL by +.01861 [−.02893,.06614] and −.00621 [−.03314,.02073]. Lower is better. On full, 1,226 and 517 retained, total NLL moved +.01744 [−.03059,.06547] and −.00484 [−.03378,.02411].

### 2026-12-12 · Center and width effects

The old displacement proxy cutoffs .027491 and .026977 reproduced the earlier groups exactly. High-shift products structure NLL **increased** by .00992 [−.00524,.02509] and .00370 [−.02258,.02997] against Width, opposite the registered prediction. The respective formula contributions were +.00093 and −.00232. Absolute NLL in the two trained models can change through any of their weights. Frozen effects below separate the two interventions in Physical. Each effect averages both orders of activation and the two effects sum to the difference from Zeroed. The interaction measures how much the center effect changes at learned width.

| Products group | Owners | Retained | Structure NLL vs Width | Frozen center | Frozen width | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prospective high | 552 | 496 | +.00992 | +.00301 | +.00281 | +.00203 |
| Prospective low | 552 | 521 | −.00097 | +.00016 | +.00580 | −.00003 |
| Prospective zero | 334 | 216 | −.00129 | +.00271 | −.00038 | +.00135 |
| Historical high | 257 | 167 | +.00370 | −.00131 | +.00597 | +.00043 |
| Historical low | 257 | 148 | −.01545 | +.00774 | −.00322 | −.00070 |
| Historical zero | 331 | 204 | −.01687 | −.00915 | +.00173 | −.00529 |

At learned width the frozen high-shift center effect was +.00402 [−.00712,.01516] and −.00110 [−.02028,.01808]. At learned center the width effect was +.00382 [−.01328,.02093] and +.00618 [−.02180,.03417]. Over all retained owners the two-order center effects were +.00175 and −.00181, width effects +.00351 and +.00168. The forecast of larger width dependence only held for the prospective structure NLL. The old zero-shift group means no recurrence-derived movement. Physical can still predict displacements there. The group's 216 retained prospective owners contributed .01377 of the overall +.01861 total NLL, including the one deterioration of more than five nats in formula NLL.

The strongest products isomer test compared 1,227 and 511 owners with 128,452 and 45,849 alternatives. Physical minus Width moved the probability of beating the symmetric rival by +.00000 [−.01505,.01505] and −.00391 [−.02590,.01808] using the physical correction alone. The posterior moved +.00082 [−.00841,.01004] and −.00196 [−.01728,.01337]. Across all rivals with equal owner weight the posterior effects were −.00009 and +.00113. A better estimate of an ion's location can reward the same assignment in multiple structures. These decisions offer little evidence that correcting the centers distinguishes the right isomer.

Exploratory products RR changes vs Width were +.01198 and +.00448 among heavy precursors, +.00424 and +.00459 for single scans, −.00019 and −.00117 for multiple scans. Enveda-180 moved −.00010, GNPS +.00336 and MassBank −.00355. Historical v13 C2 NP moved −.00044, np250 +.00415 and np_lowlit +.00643. These are unweighted cell means from adaptive development. No protected evaluation or leaderboard inference follows. Keep the same raw reference for the next comparison.

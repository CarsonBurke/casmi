---
date: 2026-12-12
line: discovery
arm: observed-precision-path
status: completed
result: "40282/83 products calibrated vs chemistry .73061 vs .72926 on 1,438 prospective (+.00134 simultaneous 95% [−.00706,.00975]), .50861 vs .51137 on 845 historical (−.00276 [−.01562,.01009]). Historical retained NLL −.21517 [−.39626,−.03409] but only −.00002 vs conditioned. Restoring uncensored axis changes zero products RR."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_matched_grade.py, scripts/discovery/observed_precision_path_grade.py
scratch: data/tmp/discovery_observed_event_20261212/precision_path_issue/
---

## 2026-12-12 · Does calibrated mass discrimination transfer across acquisitions?

Searches for precision-path, 40153 and 40002 found [the proposed measurement law](2026-12-12_discovery_precision-path.md), [40153 censoring](2026-12-12_discovery_observed-residual-clips.md), [40059/60 fixed mass kernels](2026-12-12_discovery_observed-residual-background.md), [40002 scan reliability](2026-12-12_discovery_observed-scan-marks.md) and [the precision analysis](2026-12-12_discovery_precision-mechanism.md). Earlier chemistry improved over the simple cross reader, but assigned the wrong first place more often across formulas in prospective and historical behavior differed. All observed clipped events had an unresolved precursor. Separate those few owners from any evidence of a broadly better measurement model.

The fit author issued [40244](../../data/tmp/discovery_observed_event_20261212/precision_path_issue/issue/receipt.json) `93d116234bb55dae36089c25d69a58bd7ae39297afbf4faf39553dc58baedce8` on 40231 `bf04fb76261cb14033b614f9aec5d17cb5f31a7e8947d510525159f3db6334fb` via observed_event_direct. 22.22 CPU-s, 3.12 GiB RSS, 2.23 anonymous and 1.79 device reserved. Maximum difference 7.63e−6 across independently batched placements shared between policies. Before any outcomes, verify chemistry, cross and repeat against 40008, complete, quality, cross and repeat against 40002, cross and repeat against 39862, and repeat against 39322 bitwise at identical batching. No protected, held or test roles.

Use the twelve raw contrasts from precision_path_issue, add conditioned vs quality and surviving vs zeroed, both policies plus products − full on calibrated and chemistry. Primary products calibrated vs chemistry on 1,438 prospective and historical 845 (.85 members .15 masked). Include every denied answer at zero. 8,192 family draws and simultaneous 95% bands across 30 RR@25, 42 retained NLL per policy (formula, structure, total) and 56 isomer preference contrasts per role. Physical and posterior preferences over all isomers and the symmetric strongest competitor, each eligible owner weighted equally. Formula preferences descriptive. Include heavy, multi-scan, low-literature and source breakdowns. Compare calibrated vs surviving on owners and offer slots with censored events per 40153 and count changes outside. Drift proxy from the retained scan-context features before any scores. Compute RMS of predicted_shift over anchors with positive corrected_support. Separate owners with no positive RMS and split positive RMS at the panel median, higher strictly above. This proxy includes recurrence, response support and regularization. It does not measure true drift. All cells are descriptive.

Model author predicts +.002 to +.004 products RR, at least .05 nat historical retained total NLL reduction and calibrated vs conditioned within .002. My forecast .733/.515 vs .72926/.51137, .001 RR above conditioned, historical NLL −.06, <.001 RR difference from surviving in either population. Expect a larger calibration NLL reduction in high vs low estimated drift, with weaker ranking changes. Conditional NLL can improve even when exact first choices do not.

CPU fixtures 2 CPUs 3 GiB 33s .002 CPU-h .65 GiB anonymous vs .48 imports. Grades per role cpujob 2 CPUs 5 GiB 52s .007 CPU-h 3.3 GiB RSS 1.7 anonymous vs 40250/51 17.13–18.43 CPU-s 2.96 RSS and 1.37 anonymous, adding a second K1/K2 placement projection and scans to count clipping. No new training or scoring here.

### 2026-12-12 · Likelihood, decisions and displacement

40279 seven fixtures passed, including single-bit mismatches on all four releases, signed BF16, unsupported owners and off-mask score changes. [40282 prospective](../../data/tmp/discovery_observed_event_20261212/precision_path_issue/prospective_grade.json) `0b30ad8d17dad26bb383db3406bcbf16494758776b4a7b99e241a5c9038b8d22` and [40283 history](../../data/tmp/discovery_observed_event_20261212/precision_path_issue/history_grade.json) `e1418b6abe407317a5a2b6e35b65e41b73ef4cd013775cd177174b4ffc5c8202`. All physical controls, prior grades, family and answer checks passed. The intervals below are simultaneous 95% bands for the declared contrasts on repeated development panels.

| RR@25 | Chemistry | Conditioned | Calibrated | Zeroed | Erased | Surviving | Without |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prospective 1,438 products | .72926 | .72902 | .73061 | .72959 | .72071 | .73061 | .72913 |
| Prospective full | .72524 | .72480 | .72663 | .72510 | .71718 | .72663 | .72588 |
| Historical 845 products | .51137 | .50856 | .50861 | .50736 | .49574 | .50861 | .51085 |
| Historical full | .51431 | .51124 | .50827 | .50885 | .49508 | .50828 | .51064 |

| Calibrated RR relative to control | Prospective | Historical |
|---|---:|---:|
| Products chemistry | +.00134 [−.00706,.00975] | −.00276 [−.01562,.01009] |
| Full chemistry | +.00140 [−.00723,.01002] | −.00604 [−.01923,.00715] |
| Products conditioned | +.00158 [−.00296,.00612] | +.00005 [−.00753,.00764] |
| Products complete | +.00384 [−.00360,.01128] | +.00256 [−.01050,.01562] |
| Products quality | +.00774 [.00093,.01455] | +.00237 [−.00952,.01425] |
| Products zeroed | +.00102 [−.00258,.00461] | +.00125 [−.00522,.00772] |
| Products erased | +.00990 [.00016,.01963] | +.01286 [−.00374,.02947] |
| Products without | +.00148 [−.00242,.00538] | −.00224 [−.00789,.00340] |

Versus chemistry, products recovered 27 first positions and lost 26 prospective, with 3 recoveries and 1 loss across formulas. History recovered 7 and lost 12 including 1 and 1 across formulas. On full, recovered/lost 27/26 and 7/16. The forecast RR improvement did not materialize. Both comparisons with the conditioned fit are inside the predicted .002 band by point estimate only.

| Retained NLL in nats, calibrated − control | Prospective 1,233 products | Historical 519 products |
|---|---:|---:|
| Chemistry, formula | −.01616 [−.07096,.03864] | −.11046 [−.22607,.00516] |
| Chemistry, structure conditional on formula | −.04534 [−.08762,−.00307] | −.10472 [−.24458,.03514] |
| Chemistry, total | −.06150 [−.13297,.00997] | −.21517 [−.39626,−.03409] |
| Conditioned, total | −.00440 [−.02328,.01448] | −.00002 [−.02999,.02996] |
| Zeroed, total | −.00016 [−.00998,.00967] | −.00176 [−.02398,.02047] |
| Erased, total | −.13089 [−.21469,−.04709] | −.52844 [−.81073,−.24615] |
| Without, total | −.00476 [−.01448,.00496] | −.02757 [−.05725,.00211] |
| Cross, total | −.07778 [−.15366,−.00190] | −.28549 [−.47802,−.09296] |

Full retained 1,226/517. Total NLL vs chemistry −.09359 [−.18249,−.00469] and −.18351 [−.36566,−.00136]. The historical gain in products log loss exceeded both forecasts. Conditioned also had access to the scan context for reliability, mixture and nuisance terms. Its closeness to calibrated and the much larger penalty on erasing all context suggest that much of this gain was available without the free affine adjustment and width. Removing every cue together has the additional risk of driving a fitted model outside the conditions seen during training.

Products all-isomer physical preference over chemistry moved +.00006 [−.00237,.00249] prospective and +.00248 [−.00460,.00956] historical. Among the strongest symmetric rivals +.00571 [−.02016,.03157] and −.01761 [−.05782,.02259]. Posterior preference among those strongest rivals moved +.00082 [−.01869,.02032] and −.00587 [−.03551,.02376]. These paired estimates use 1,227 and 511 owners. The large historical change in log probabilities did not translate to selecting the correct drawing more frequently.

### 2026-12-12 · Calibration evidence and clipping

The median positive RMS predicted shift was .02749 prospective and .02698 historical, in the normalized context features. Differences below use unweighted owner RR including misses and mean retained NLL. High shift improved the NLL effect of calibration relative to low shift under both frozen zeroing and retraining. The largest absolute gains vs chemistry itself were instead among owners with zero shift signal.

| Products shift cell | n / retained | RR vs zeroed | NLL vs zeroed | NLL vs conditioned | NLL vs chemistry |
|---|---:|---:|---:|---:|---:|
| Prospective zero | 334 / 216 | +.00255 | +.00271 | +.00563 | −.19949 |
| Low | 552 / 521 | −.00128 | +.00401 | −.00564 | −.02934 |
| High | 552 / 496 | +.00238 | −.00578 | −.00746 | −.03519 |
| Historical zero | 331 / 204 | +.00253 | +.01676 | +.02200 | −.30616 |
| Low | 257 / 148 | +.00243 | −.00235 | −.00459 | −.18721 |
| High | 257 / 167 | −.00222 | −.02385 | −.02286 | −.12881 |

Restoring the uncensored axis changed every slot with a clipped assignment and exactly zero other slot scores. Among products, 1,265 slots across 21 owners prospective (4 retained answers affected), and 383 slots across 7 owners historical (2 answers). The largest changes were 5.79 and 9.04 score units respectively, yet RR@25 changed by exactly zero. On full, 1,218 slots across 20 owners and 378 across 5 changed. Surviving − calibrated RR was zero prospective and +.0000041 historical. Products conditional total NLL vs chemistry on entirely uncensored owners alone was −.06209 and −.20527. This rules out a substantial direct ranking benefit from the censored case in these panels.

| Products RR cell | n / retained | Chemistry | Conditioned | Calibrated |
|---|---:|---:|---:|---:|
| Prospective Enveda-180 | 700 / 651 | .82243 | .82292 | .82384 |
| GNPS | 400 / 313 | .66673 | .66302 | .66491 |
| MassBank | 300 / 232 | .60131 | .60642 | .60739 |
| train_and_v13_clear | 1,367 / 1,168 | .73076 | .73154 | .73277 |
| Prospective heavy_pmz | 87 / 69 | .63649 | .66668 | .66951 |
| Prospective multiple | 1,228 / 1,094 | .76253 | .76169 | .76256 |
| Prospective single | 210 / 139 | .53471 | .53800 | .54375 |
| History heavy550_notwin | 79 / 70 | .57306 | .57808 | .58976 |
| v13_C2_np | 381 / 318 | .52275 | .52458 | .52488 |
| np250 | 99 / 93 | .64207 | .65782 | .64465 |
| np_lowlit | 79 / 54 | .43230 | .40740 | .40686 |
| History multiple | 620 / 378 | .45270 | .45125 | .45131 |
| History single | 225 / 141 | .37557 | .37063 | .37065 |

These subsets overlap and are descriptive. 40282/83 consumed 17.24/17.88 CPU-s per process, 12.91/13.72 inside scope. RSS 2.98/2.99 GiB, anonymous 1.41/1.31. The sealed issues and grades total 27,829,100 bytes. No promotion.

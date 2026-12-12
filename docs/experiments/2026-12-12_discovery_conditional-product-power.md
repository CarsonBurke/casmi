---
date: 2026-12-12
line: discovery
arm: conditional-product-power
status: completed
topics: inverse, architecture, training-recipe, forward-model
code: src/casmi/inverse/product_power.py, scripts/discovery/product_power_fit.py
scratch: data/tmp/discovery_conditional_product_power_20261212/
result: "40422/23/24. Assisted relative power −.00012 supplied and −.00235/−.00512 raw prospective/history vs original 39845. Allocation−erased +.00194 [.00037,.00351] supplied, +.0000/−.0001 raw."
---

## 2026-12-12: conditional-product-power (discovery)

Can a proper relative product allocation recover evidence lost by additive intensity-conditioned event scores? [40288/89/95](2026-12-12_discovery_product-power-opportunity.md) found 1,105 of 1,710 wrong within-composition first choices on clean supplied have identical K1 supports with at least two products in a scan. Shared K1 plus K2 products in scans with ≥3 carry 75.3% of selected subprecursor power, vs 38.6% for K1 alone. [39833/39](2026-12-12_discovery_path-scan-context.md) measured support outside the 96-tuple selection. [39845](2026-12-12_discovery_cross-formula.md) identifies the effect of complete composition competition. [Prior work](../ideas/conditional-product-power.md) motivates predicting the relative yields of all observed products jointly rather than multiplying ion likelihoods by abundance.

Reuse the signed raw-competitor 39785 menu, 39788 targets, 39816 physical paths and four-pass B128 calibration of 39845. No supplemental or protected contacts. Explicitly zero the three power channels of primary and secondary marks, two tuple fields feeding exposure, and all three power-derived coincidence features. Existing selection, physical matching, measured cardinalities and inverse logit offsets stay frozen, so the deletion tests new uses of power conditional on the upstream system. Train complete physical cross-entropy after restoring every carrier. Three otherwise matched fresh fits.

* **Erased**. Delete explicit current power in the physical module as described. Identical geometric chemistry and exposure network.
* **Allocated**. Add one directed scalar per observed route at either boundary depth. A bounded exponential predicts relative yield from endpoint context, marks and impacts of other physical assignments. Weight competing routes by detached local foreground odds with a unit background per measured position, so weak and unassigned peaks have neutral predictions. Distinct candidate-independent measured products at loss >1 Da participate in the within-scan denominator, including those with no route. This prevents changing the definition of an observed allocation by proposing fewer routes. A single supported peak against several unmatched ones can carry evidence against that floor. An empty support or a scan with fewer than two measured products gets exactly zero.
* **Assisted**. Same forward likelihood. Add half the negative allocation score on the retained annotated competitor to the training loss, zero on misses, to reward generalizing the power prediction even on already solved identities.

For m measured products let q be normalized square-root fractions of measured power and r the predicted yields normalized over precisely those m products. Add sqrt(m) times the sum over products of q times log(m r), then temper the bundle by sqrt(number of scans), as in the unmodified physical score. Repeated compatible drawings of a single peak contribute just once. Uniform predictions are neutral. Zero-initialize both yield projections. The detached odds control route assignment, while allocation gradients still train the shared hidden chemistry. Counterfactuals on the assisted weights delete the new term, subtract its expectation under uniform observed power, or permute observed powers cyclically in sorted product mass order within each acquisition and 100-Da band, preserving exposure, carrier, energy and support. Zero, permutation and uniform centering probe different mechanisms.

Primary assisted versus erased on raw products. Compare allocated vs erased and assisted, all three vs independently frozen 39845 cross and the assisted interventions. Run signed supplied receiver control and raw history and prospective, both products and full. Keep every miss. Report paired family intervals, raw formula and within-composition NLL, and transfer limits. Predictions prospective/history products RR@25 erased .720/.494, allocated .724/.500, assisted .727/.505 vs cross .72435/.500675. Supplied joint .774/.779/.781 vs .77871. Predict assisted beats shuffled within-formula NLL by ≥.010 and within-formula assistance explains more of its benefit than absolute formula changes. This is repeated development research and never a public forecast.

Budget before running. CPU synthetic tests and plan .006 CPU-h, minimum .002 for signed imports, <1.4 GiB RSS expected vs .6 minimum, 3 GiB cap. 39840 measured warm 48 updates .228s in the original chemistry. A new profile B128×96 steps per arm forecasts 17–26 GPU-s inclusive of staging, minimum 8s for signed load plus 1.4s original physical replay plus new peak reductions. Four CPUs, 2.2 GiB anonymous expected, 3.2 declared, 3.2 mapped RSS, minimum 1.7/2.7. 19 GiB device vs 15 geometry minimum. Full projection forecast 38–64 GPU-s including validation, minimum 32s warm old reader and 8s auth, 2.5 GiB anon. Revisit after profile, no training before parent coordinates. Each issue 12–25 GPU-s vs 8s original geometry and authentication, 2 GiB anonymous and 8 GiB device vs 1.6 and 5. Grading .025 CPU-h vs .007 for authentication, 3 GiB RSS vs 1.2.

### 2026-12-12 · Exposure accounting, tests and signed cost

40361 12/12 fixtures passed, .49 GiB anon, 8s. Closed-form acquisition and gradient parity including non-contiguous scan IDs, CE-preserving in-band rotation, empty and singleton cases, route detachment, old reference parity, explicit erasure and all parameter gradients. 40377 5/5 grading fixtures, .55 GiB, 11s. Physical observations omit mark indices 10, 11 and 12 in both path branches, raw peak fields 3 and 4 in exposure, and neighbors 4, 5 and 15. Scan ID only defines equality. Scan count and tuple support remain observed. Changes to the upstream 96-peak admission, retrieval, prior, hit locations or domain are outside this comparison.

40365 plan f512343c, code 0b08a488. 40368 profile, 65,960 retained, geometry fill .99924/.99958, 9.739s staging, 12.067s total model profile, 24.15 CPU-s process, RSS 2.91 GiB, 1.80 GiB anonymous, 15.01/16.32 GiB allocated/reserved. gpulog concurrent windows mean 193/188 W, peaks 10.1/15.8 GiB at samples, no isolated power attribution. Warm 48 updates erased .1890s, allocated .2171s, assisted .2171s. The extra .58 ms per batch covers directed yield projections, route aggregation and within-acquisition normalization. Initial true allocation increment .325 and .506 at warm stage. Full replay minimum 28.8 GPU-s at these rates plus 9.7s authentication and device staging. Estimate 45–62s core plus fit ancestry and import, cap 88s under shared host. 4 CPUs, 3200 MiB cap on 2.3–2.5 GiB forecast (1.8 minimum plus fit parent), 19 GiB device. Projected supplied cap 3 GiB host, 8 GiB device, 4 CPU, 43s, raw cap 3 GiB host, 5 GiB device, 2 CPU, 40s on 39860/62 measurements. 1 CPU each grade, 4 GiB and 54s cap. Require exact cross replay on both raw supports before any grading.

### 2026-12-12 · Concurrent occupancy

40386 steady GPU saturation throughout the warm updates shared with 40384, also 40407 on two samples. At the 68s host read the process was still live, anonymous 2.2 GiB. Assuming 2–3 concurrent clients through the observed interval moves expected dispatch cost to 28.8×2.5 GPU wall seconds plus verification and staging, about 93s. Updated the shared wall bound to 112s. No exclusive claim or extra work.

### 2026-12-12 · Freeze and separating abundance fit from identity before grade

40386 frozen cdac5d2d5df905c66960d4f44f5b746020132533cf6229d3dcf3572314742490. Measured core 79.00s including upload 9.86s. Four epochs each, 6,648 updates total. Allocated and assisted warm epochs 5.2–5.3s against the shared card, consistent with about two simultaneous jobs. Worker 92.13 CPU-s, 2.68 GiB peak RSS, 2.26 GiB anonymous, device 15.01 allocated/16.32 reserved. gpulog samples at concurrent 40384 and 40407 gave 386–552 W and up to 20.4 GiB. Final in-training identity NLL erased .92594, allocated .91533, assisted .91879, 39845 cross .91506. True allocation improvement in the training stream +.494 and +1.136 in the last two fits. Assistance clearly changes the power fit even if physical identity remains uncertain.

[40099/40100](2026-12-12_discovery_conditional-cleavage-grade.md) found little movement on equal K1+K2, [40248/49](2026-12-12_discovery_cooperative-cleavage-grade.md) measured +.01006 equal-coverage pair AUC from geometry. For mechanism within this experiment, use fixed seed rivals as in 40288/89/95. Stratify offered answer and highest competing same-composition seed by identical one-cut and both typed two-cut product support at loss >1 Da, requiring at least two common products in one scan. Report the changed square-root mass under exact within-scan, within-100-Da rotation and test if the measured increment relative to rotation favors the truth. The centered treatment removes the uniform-reference confidence penalty, leaving power covariance. The final assignment coefficients are detached. Earlier message coefficients and shared hidden states still receive power gradients. Restrict to previously exposed development owners and aggregate only. Prediction on these hard equal-support seed pairs, assisted wins >.52 of pure allocation contrasts compared to .50 shuffled and .51 observed-over-permuted. A common acquisition gain paired with no systematic difference on these rivals would locate the remaining failure in how attachment choices condition the allocation.

Budget 0 GPU-s. One signed exposure and score replay each, .004–.009 CPU-h versus analytic .0025 from 40288/89/95. 1 CPU and 4 GiB cap with 55s timeout per role, 1.5–2.0 GiB anonymous expected versus 1.1 minimum, mapped RSS 2.8–3.5 GiB. Small CPU fixtures .002 CPU-h vs .001 minimum, .6 GiB anon and 1.1 GiB RSS, 3 GiB cap.

### 2026-12-12 · A measurable allocation signal, no gain over the original reader

40414 supplied 7cfd328a751774801b5132d6022d48ed98a37dc1fd0091aaac770829b4b6fbef, 40415 raw 7a19da9c3980c3b5bab815e2194d06a3a22ba05f8162d8ae59970ef509587fc6. Both raw policies and both roles exactly reproduce every FP32 39845 cross correction word under their original batching before answer access. Within a release the shared product and full positions can differ at roundoff after different batch packing. Supplied replay agrees in mean at .77870852.

| Arm | Supplied joint | Prospective products | Prospective full | History products | History full |
|---|---:|---:|---:|---:|---:|
| Original cross | .778709 | .724350 | .719433 | .500675 | .500637 |
| Erased | .777282 | .719340 | 0.715061 | .494474 | 0.492398 |
| Allocated | .779224 | .719322 | .715281 | .494354 | .492173 |
| Assisted | .778591 | .722003 | .717477 | .495559 | .495996 |
| Assisted minus term | .778085 | .719756 | .715254 | .493509 | .492836 |
| Assisted centered | .778359 | .721656 | .717160 | .497158 | .496575 |
| Assisted rotated | .777029 | .721047 | .716128 | .491962 | .491575 |

Prospective and history primary assisted−erased +.00266 [−.00122,.00670] and +.00109 [−.00525,.00870]. Assisted−original −.00235 [−.00647,.00170] and −.00512 [−.01296,.00372]. These are pointwise family 95% intervals over each development role. On supplied, joint allocated−erased +.00194 [.00037,.00351] and assisted−rotated +.00156 [.00023,.00289] exclude zero under the registered simultaneous comparisons, while assisted−original −.00012 [−.00187,.00163] does not. Different domain, exposure, selection and repeated development search limit transfer.

Among 1,233 and 519 reached raw products, assisted−rotated structure NLL −.00898 [−.01921,+.00053] and −.02370 [−.03844,−.00412], historical simultaneous interval [−.05125,+.00384]. The forecasts were optimistic for the direct identity gains. Formula NLL moved only −.00162 and −.00163 under that intervention. Original−assisted structural NLL +.00584 and −.04154, corresponding formula shifts −.00066 and −.00892. The worse full-spectrum reader on history can reflect the deliberate removal of information such as absolute power, precursor strength and relative support across acquisitions, which this allocation does not recover. Thus the normalized term contributes relative-power evidence but gives no justification for displacing the earlier chemistry.

40414/15 12.95/16.46 CPU-s, 2.54/3.13 GiB RSS, 1.8/2.2 GiB anonymous. Device reserved 5.48/1.75 GiB. gpulog concurrent samples 418 W and 477/400 W, 10.5 and 8.3/5.0 GiB. 40422/23/24 grades 15.36/16.11/14.08 CPU-s, 2.99/3.02/3.01 GiB RSS, 1.13/1.32/1.37 GiB anonymous. Artifacts data/tmp/discovery_conditional_product_power_20261212/ (133,862,252 B), data/tmp/discovery_event_grade_20261212/product_power/receiver/grade.json (718,537 B, 643438ab), data/tmp/discovery_observed_event_20261212/product_power_issue/ (17,087,277 B, grades e81445b0 and a99ba215).

### 2026-12-12 · Predicting shared power without resolving the competing assignment

40462 2/2 fixtures. 40470/71/72 [signed pair replay](../../scripts/discovery/product_power_pairs.py). Within each group below, use the same seed rival selected without the physical chemistry. Common means that starts, chain fragments and ring fragments each cover exactly the same measured product positions at loss >1 Da, with at least two in one acquisition. The truth and rival measures are the assisted log-score increment relative to deleting that term at fixed parameters. Count paired differences within 1e−4 as half ties. These conditional diagnostics are unweighted descriptive support, after selection on the seed and matched chemistry.

| Role and support | Pairs | Truth | Rival | Mean absolute difference | Win | Win after rotating | Difference vs rotation favors truth |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean supplied, all | 6,416 | 1.061 | .673 | .465 | .693 | .293 | .744 |
| Clean supplied, common | 928 | 1.077 | 1.073 | .0165 | .526 | .489 | .513 |
| Prospective, all | 1,227 | .845 | .471 | .452 | .694 | .281 | .754 |
| Prospective, common | 104 | .823 | .810 | .0371 | .500 | .476 | .534 |
| History, all | 511 | .761 | .429 | .405 | .687 | .346 | .732 |
| History, common | 39 | .872 | .869 | .0134 | .449 | .474 | .513 |

Rotation changes the power attached to 94.9%, 94.8%, 94.6% of weighted observed square-root power on these common comparisons, moving .393, .382, .373 of their normalized mass in total variation. On 1,180 clean supplied pairs where the answer has fewer products, allocation still wins .650. Hence predicting which apparent matches carry high power contributes to confidence when support differs. The model assigns essentially the same power likelihood to either chemical explanation when the supported products agree. The similar overall power accuracy in the first two rows hides a reduction from .388 to .004 in average directed separation. Reducing common measurement error alone can improve power fit while leaving the identity signal near zero. The raw matched groups are small. These observations cannot establish physical indistinguishability.

The supplied repeated cross logits differed from the earlier FP32 words by at most .000275 on the selected pairs (RMS 1.57e−6), both raw replays exactly zero. 40462 .62 GiB anonymous, 8s. 40470/71/72 measured 14.29/16.98/15.06 CPU-s and 3.01/2.97/3.00 GiB RSS, 1.33/1.31/1.40 GiB anonymous. Aggregate data/tmp/discovery_product_power_pairs_20261212/{receiver,history,prospective}.json 50,934/25,105/25,229 B. No per-owner exports.

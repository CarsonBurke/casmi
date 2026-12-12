---
date: 2026-12-11
line: v33
arm: response-confidence
status: completed
result: "9 to 1 confidence on 190 strict cross-channel duels fixed 5 of 22 and harmed 2 of 130, Δ+.00057 [−.00230,+.00318] mixed RR on 845. Within-channel Δ−.00364. Single-scan cross harm +3.70 pp and rescue −22.12 pp vs a pure prior shift."
topics: eval-protocol, forward-model, neural-ranker, training-recipe, shortcut-leakage
code: scripts/v33/response_confidence.py
scratch: data/tmp/v34_confidence_20261211/
---

## 2026-12-11 · Recalibration under shifted favorite odds

The [paired read](2026-12-11_v33_response-judge.md) found .83429 one-scan accuracy for a physical reader on near pairs. The [earlier conditional replay](2026-12-11_discovery_ion-residual.md) found almost no room to gain by combining the older path score with the Direct margin. [The transfer projection](2026-12-11_v33_response-transfer.md) selects opposing leaders after the original scorer has already used spectral evidence. It previously counted 147 correct versus 26 wrong on cross-channel pairs before the Forward exclusions and 198 versus 12 within channel. Can a physical model recognize errors strong enough to challenge this preference? The nomination process may change the conditional score distribution even after accounting for the odds.

Use only the immutable [FoldA v10 physics](2026-12-11_v33_response-physics.md) and candidate graph counts, plus measured peak context. Response projection cd481f51. No history scores, Direct logits, slot order or thresholds from finalist grades, ion labels, prior scores or alternate scans in the fit. Use original component folds 1–4 and the 27,287 nonempty individual measurements in [the local roster](2026-12-11_v33_response-inputs.md). Train a regularized logistic likelihood ratio using observed and bilateral score differences, decomposition over measured ions, evidence agreement and concentration. Symmetric reliability modifiers multiply the physical difference. Add pure differences of cached graph count features linearly to account for structure-specific biases, with no graph interactions. Candidate swap must negate logits exactly. Center symmetric controls and set contrast scales on training observations alone. Raw likelihood temperature, reliability without graph terms and equal-prior loss with the same features are fixed controls.

For signed logit m measured toward the known source, use the mean of neutral binary log loss and expected loss with prior odds 9 to 1. With z = log(9), the latter is .9 softplus(−m−z) + .1 softplus(−m+z). This exactly marginalizes a hypothetical independent favorite, correct in nine of ten cases. Both orientations are included without simulating a correlated incumbent or training on historical releases. Direct need not satisfy conditional independence. The intended effect of the shifted loss is to penalize overconfident reversals. No threshold sweeps or finalist fitting.

Freeze parameters before issuing local component zero and the 9,212 independent finalist votes. Score each input again in reversed candidate order. Freeze both signed tapes, row digests and code before this model's first read. Original s,t order, X over Y for the local 3,204 pairs including 261 near. In transfer, preserve all original columns and make empty measurements exact ties. Average measurements within each of 3,499 challenges before any policy. Apply the [Forward exclusions](2026-12-11_v33_response-transfer.md), test cross-channel leaders of one formula as primary, within-channel rivals as sensitivity. Keep all 845 RR denominators and use paired family draws. This is an adaptive development comparison. No promotion or protected evaluation.

Primary policy on strict cross-channel duels requires opposing evidence stronger than 9 to 1. Compare with Direct, the same threshold on the three controls, equal odds, 19 to 1, and adding the existing Direct logit gap. The latter may double count correlated information. Report corrections, damage, mixed RR25 and paired 95% intervals. Also check the tighter Forward unseen-formula filter. For a label-shift null take measured near margins oriented toward the answer and compute resulting correction and damage probabilities at fixed thresholds separately. Compare to actual finalist conditional rates, weighting the individual scans of each duel to sum to one for this diagnostic. Report aggregated vote rates separately. Errors and correct leaders are separate denominators so their prevalence cannot by itself explain any gap. Retain the balanced all-pair reference. Compare challenger discrimination and conditional log loss on truth-containing pairs. Predict local near single .79–.86, fewer than half as many damaged leaders under 9 to 1 as under even odds, conditional recovery substantially below a shift in prevalence alone, and no robust positive mixed gain.

Expected CPU jobs via cpujob only. Synthetic invariance and proper-loss checks 2 CPUs, 2G, 29 s, 2–8 CPU-s vs import floor .5 s / .2 GiB. Fit scans ~1.2M selected peaks once, tens of physical and count columns, fixed convex optimizations with analytical gradient, 2 CPUs 3G 62 s, estimate 6–25 CPU-s (<.007 CPU-h), .8–1.6 GiB peak RSS vs 2 CPU-s and .45 GiB minimum. Issue and reverse ~.64M peaks twice, two CPUs 3G 44 s, floor 1.3 CPU-s/.35 GiB plus maps, expect 3–12 CPU-s and 1 GiB peak. Judge local and transfer scores 2 CPUs 3G 38 s, 2–9 CPU-s with ~1.1 GiB peak RSS vs ~1.5 CPU-s/.7 GiB imports and eligibility, using 4,096 family/component draws. Zero GPU. Keep receipt-bound parameters, logits and report in data/tmp/v34_confidence_20261211/.

### 2026-12-11 · Frozen evidence before grading

36795 passed four fixtures including the analytical optimum of the shifted objective. 36797 froze [fit.json](../../data/tmp/v34_confidence_20261211/fit.json) dff411d0cafc2aa2e379b0195ce279675fbeb0faae46bad5ef1564a411ce3376 on the specified scans. The [graph projection](2026-12-11_v33_response-balance.md) uses 111 count coordinates. 36802 verified reversal before storing [held](../../data/tmp/v34_confidence_20261211/held.npz) 7defbbe1 and [transfer](../../data/tmp/v34_confidence_20261211/transfer.npz) 03cae118 under [receipt](../../data/tmp/v34_confidence_20261211/receipt.json) 7206efc5d27bac63118b9c02e09206ec5bc800a397fe526e58e0e3aca6085da1. The 99 transfer measurements with zero selected ions contribute zero, including in the temperature arm. The existing global Forward reference instead uses the complete packed spectrum for those measurements.

Alongside conditional rates account for asymmetric RR opportunity explicitly. An independent favorite imposed on measured judgments implies expected benefit p(rescue) × total opportunity minus p(harm) × exposed value. Substitute measured near probabilities, then actual single-scan rates averaged within each duel, then rates on aggregated votes, then actual weighted outcomes. The last difference measures how the size of a slot swap co-varies with a successful or failed challenge. It cannot be inferred from error prevalence. This decomposition is descriptive and uses no fitted coefficient.

### 2026-12-11 · Reader correction

36822 passed six fixtures. 36824 stopped with KeyError before publishing or printing any outcome because the shared bootstrap computes both mixtures unconditionally. Supply the masked axis under both expected names as in the external transfer reader, retain only exact .85/.15, and add the missing end-to-end family test. Predictions, analysis plan and signed inputs unchanged. Re-run the judge under the same 3G / 2 CPU / 38s allocation, revised estimate 2–5 CPU-s/.9 GiB, fixtures 2–6 CPU-s/.7 GiB.

### 2026-12-11 · Paired and transfer results

36828 passed all seven [fixtures](../../tests/test_v33_response_confidence.py). 36832 completed [the external read](../../scripts/v33/response_confidence_grade.py) of the unchanged receipt. [Report](../../data/tmp/v34_confidence_20261211/report.json) SHA-256 6ca6713b785d1deb814538e807f05c7df076772646465b0643b56f0ea4033b2e. [Calibration](../../scripts/v33/response_confidence_model.py) uses 32 signed physical coordinates compressed by asinh, the linear bilateral difference, 32 reliability interactions and 111 raw graph count differences. Ridge penalties are 4, 1, 24 and 24 respectively in training-scaled units. The temperature-only arm uses raw ll_fwd difference ×3.58101. The physical control omits graph counts, neutral uses all coordinates with ordinary binary cross entropy. No fitted intercept.

| 261 near | Single | Both | Exchange | Log loss |
|---|---:|---:|---:|---:|
| Temperature | .84004 | .69732 | .90421 | .40085 |
| Physical | .84962 | .70881 | .92337 | .32389 |
| Neutral | .84866 | .71264 | .92720 | .32239 |
| Confidence | .84674 | .70881 | .92720 | .32333 |

Confidence minus temperature on near single +.00670 [−.01204,+.02487], log loss −.07752 [−.09559,−.05874]. On all 3,204 pairs .98268 vs .98034, +.00234 [+.00016,+.00455], log loss .03876 vs .05365, −.01489 [−.01836,−.01150]. Local controls suggest little gain from the graph terms or the shifted objective. These intervals use the reused local component split.

On 190 strict cross-channel challenges, the Direct leader occupies the truth slot on 130, the alternative on 22 and neither on 38. The 845 weighted RR calculation retains all untouched owners. Risk .102631, recovery ceiling .009546. Direct gap AUC .7010, log loss .45416 on the 152 truth-containing challenges.

| Fixed policy | Correct overturned | Wrong rescued | Δ RR25 | 95% family interval | Log loss |
|---|---:|---:|---:|---:|---:|
| Temperature + log 9 | 3 | 2 | −.001610 | [−.005219,+.001109] | .40883 |
| Physical + log 9 | 2 | 5 | +.000574 | [−.002297,+.003182] | .32411 |
| Neutral + log 9 | 2 | 5 | +.000574 | [−.002297,+.003182] | .32705 |
| Confidence + log 9 | 2 | 5 | +.000574 | [−.002297,+.003182] | .32557 |
| Confidence, even | 33 | 15 | −.021402 | [−.034512,−.010185] | .47162 |
| Confidence + log 19 | 1 | 4 | +.000770 | [−.001334,+.002811] | .36847 |
| Confidence + Direct gap | 2 | 6 | +.000890 | [−.001973,+.003533] | .36220 |

At 9 to 1, confidence AUC .82552, 12 swaps, +.013165 masked and −.001647 members. The same score with this policy improved +.02198 [.01117,.03483] over even odds. Opposing odds were the consequential decision here. The graph-free and neutral controls reached the same net gain. Adding Direct may double count correlated evidence. Excluding every Forward training formula leaves 80 challenges at −.000371 [−.003070,+.001895]. Within-channel with 461 strict comparisons, confidence at 9 to 1 harmed 5 of 172 correct leaders and recovered one of ten errors, Δ−.003641 [−.008414,0], AUC .66686 vs Direct .92151, log loss .26304 vs .14791. Further excluding Forward training formulas leaves 219 comparisons, Δ−.002941 [−.007470,+.000675].

### 2026-12-11 · Conditional shift and planned uncertainty read

At 9 to 1, measured near predicts .77% harm and 46.36% rescue. Cross-channel single-measurement rates 4.47%, 24.24%. Aggregate 1.54%, 22.73%. Applying the same exposed and potential masses above gives +.003639 predicted under this prior shift, −.002272 substituting actual single-measurement rates, +.000591 substituting aggregated rates and +.000574 actual after weighting each changed decision. For strict within-channel single-measurement rates 6.01% and 6.67%, aggregate 2.91% and 10.00%. The corresponding chain is +.001537, −.007491, −.003254 and −.003641. A change in the prevalence of wrong leaders alone would leave conditional rates unchanged. Acquisition, structure, source, selection and incident empty scans differ, so deviations cannot identify a specific cause.

After the point read, attach pointwise paired uncertainty to these descriptive conditional rates. Keep the primary 9 to 1 odds and both strict scopes fixed. Independently bootstrap near components and finalist families 4,096 times. Condition on which answer slot is present, drop and count draws missing either group, weight scans within each challenge to unit sum. Also compare aggregated log loss to Direct and to assigning 9 to 1 mechanically, using the same family counts. Require exact agreement with the report above. No refit or new evaluation pool. Estimate 2–5 CPU-s and .85 GiB RSS over the reader import and hashing floor ~1.5 CPU-s/.7 GiB, 2 CPUs 2G 23s. Extra synthetic fixture in same test file, expected 2–5 CPU-s/.7 GiB, allocated 2 CPUs 2G 23s.

### 2026-12-11 · Conditional uncertainty

36854 passed all eight fixtures. 36857 [resampled](../../scripts/v33/response_confidence_shift.py) the authenticated points with component and family clusters, reproducing the earlier conditional rates and log loss differences to 1e−12. [Output](../../data/tmp/v34_confidence_20261211/shift.json) SHA-256 147fd3fe1f4909019e0fd2d23d45d33c6939dd3881c451498bb479f820845c25. Every cross-channel draw was usable and 4,095 of 4,096 within-channel draws included both leader outcomes.

| Change in single-scan rates vs near | Harm | Rescue |
|---|---:|---:|
| Strict cross | +3.70 pp [+.97,+6.94] | −22.12 pp [−38.05,−5.16] |
| Strict within | +5.24 pp [+2.37,+8.40] | −39.69 pp [−50.39,−21.95] |

Cross-channel log loss after aggregating and adding log 9 was lower than Direct by .12858 [−.26473,−.00559] and lower than fixed prior alone by .09781 [−.17837,−.02232]. Within-channel it increased .11513 [+.02780,+.22127] over Direct and .03695 [−.03219,+.11908] over fixed prior. Conditional log loss counts only truth-bearing duels. The intervals here are post-read pointwise descriptions and depend on treating the screened cohorts as independent.

The conditional changes undermine a forecast based solely on shifting the prevalence of answer positions. The interventions differ in both their statistical task and the value of a correct decision. Preserve the actual nomination step, source relation, exposure controls, repeated scan pooling and untouched owners in evaluation. Failure locus is the transfer of one independent-source odds model to already-selected alternatives. No evidence of reliable mixed RR improvement over Direct. The conditional cross signal remains worth testing with finalists generated by an independent training-only search.

Fit 1.53 process CPU-s, .55 GiB peak RSS. Publication .59 CPU-s, .45 GiB. The initial time floor was too high given only 176 coordinates, exact gradients and no graph reconstruction. Successful grade 1.77 CPU-s, .82 GiB RSS, .39 GB anonymous. Shift read 1.58 CPU-s, .72 GiB RSS, .36 GB anonymous. Zero GPU. The six retained files total 331,063 bytes.

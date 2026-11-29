---
date: 2026-11-29
line: ideate-system
arm: forward-value-of-information
status: completed
result: 'No allocation meets the joint target. W1 best native retains 9.5%, archival stock 58.2%. NP500 native 15.8%, archival stock 400×16 retains 99.0% at 640–957 projected T4 seconds. Scalar margin student retains 5.3% W1 and 7.9% NP500.'
topics: forward-model, kaggle-serving, speed, eval-protocol
---

## 2026-11-29 · Prediction before the allocation replay

The [half-work stock margin policy](2026-11-29_ideate-system_forward-margin-serve.md) retains .8715 of the locked W1 and .7375 of the whole NP500 K128 uplift. The [official guard](2026-11-29_ideate-system_forward-margin-swapguard.md) passes at .09741 and .22141. This test uses parent signals available before new Forward work, across whole native shelves, with full archive panels as denominators. On W1 take the family-held control from each signed v2 Stage-2 lane. On NP500 take the archived v7-fix native Stage-2 score and shortlist mask. Rank query uncertainty by small top-two score gap, normalized Shannon entropy of the parent softmax (T=1), or entropy of the archived family-held C1/C2/C3 probabilities. Evaluate the class proxy wherever its tape or exact frozen inputs exist. Use no owner truth, class labels or teacher values to choose queries or native candidate positions. Break ties by qid for owners and ik14 for native candidate rows.

Sweep 50,100,200,400 owners and 16,32,64 native parent rows. Apply the mean LL only when the exact drawing, formula and ordered acquisition match the signed archive, leaving stock-v4 LL elsewhere. Charge all selected native rows, including those without archive overlap. Estimate T4 seconds from archived heavy-fixture physical term counts and measured inference wall, with the fast 16-query per-row rate as a separate optimistic sensitivity. Price four additional model passes relative to paid stock and five passes if all selected Forward-v4 work is incremental. Report retained ensemble gain, signed cost difference and marginal score-only RR per T4 second against the half-work baseline. Preserve the archived W1 truth-formula constraint and report actual row overlap. Any gain is a frozen Forward-order diagnostic. A policy-specific v7-fix issued result requires a downstream replay because its writer and slot-fill can change answers. No wide-C2 sweep, H2, GPU or new production fit.

Predict no native grid cell retains 80% of the locked W1 gain at or below 1,500 T4 seconds on the heavier fixture (P=.85), and no native cell reaches 60% of all-five NP500 uplift (P=.85). Rank outcomes could lose because the top-K boundary partly rescales a shortlist, queried owners differ from those selected by stock uncertainty, or the archived score support omits selected rows. Include a stock-margin/top-stock-K grid on complete archived scores to see how much opportunity survives without that last support gap. Predict no complete-tape stock grid cell clears both 80% W1 and 60% NP500 in the stated W1 budget (P=.65).

Pair-margin distillation alternative: use a small CPU least-squares surrogate anchored to stock. Regress five-member minus stock margin on differences of native stock LL, explained intensity and their interactions with log scan count, between the first and next seven stock candidates. Include every admitted W1 family with equal total weight, freeze a relative .01 ridge penalty, train on four W1 family folds, and predict the fifth. Average the W1 fold student outputs on NP500. The teacher target contains no truth labels and never uses held family scores for a fit. Predict less than 30% of full W1 uplift retained on both panels by this stock-only student (P=.80). A poor student only tests whether the archived stock statistics can compress the teacher. CPU floor is narrow signed projections, one native sort per panel and already-scored group rank reductions. Expect 10–45 CPU-s and .9–1.7 GiB anon with two CPUs and 2.5 GiB cap.

## 2026-11-29 · Allocation results

| Panel and allocation | N×K | Δ Forward MRR@25 vs stock | Retained | Δ versus half-work | T4 seconds, four extra / five total on selected rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 best native, class entropy | 200×64 | +.00235 | 9.5% | −.01930 | 300–455 / 427–617 |
| W1 best complete-archive stock gap | 400×64 | +.01446 | 58.2% | −.00720 | 689–1,047 / 966–1,403 |
| NP500 best native, parent gap | 200×64 | +.00429 | 15.8% | −.01571 | 1,064–1,615 / 1,383–2,067 |
| NP500 best native under both five-pass T4 rates, parent gap | 100×64 | +.00256 | 9.4% | −.01744 | 556–843 / 721–1,079 |
| NP500 complete-archive stock gap | 400×16 | +.02685 | 99.0% | +.00686 | 492–747 / 640–957 |
| NP500 complete-archive stock gap | 400×32 | +.02691 | 99.3% | +.00692 | 913–1,385 / 1,187–1,775 |

The fixed half-work baseline reproduces +.02166 W1 and +.02000 NP500. With stock-v4 already paid, the best W1 stock cell gives up .00720 MRR and saves 1,062–1,612 seconds, about .0045–.0068 MRR lost per 1,000 seconds saved. NP500 stock 400×16 gives +.00686 while saving 1,047–1,589 seconds, about .0043–.0066 MRR gained per 1,000 seconds saved. The latter is a result on the complete NP500 archive using stock-defined selection and candidate positions. Its native top-64 issued effect remains unmeasured.

Descriptive family-bootstrap intervals for the selected contrasts versus half-work are [−.03047,−.00850] for W1 native, [−.01281,−.00191] for W1 stock 400×64, [−.02703,−.00472] for NP500 native 200×64 and [−.00152,+.01517] for NP500 stock 400×16. They are unadjusted for selecting grid cells. Job 30409 reproduced the point estimates and added these intervals in 4.88 scoped CPU-s at 1.494 GiB peak anon.

Signed W1 held-parent slates match 123,182/132,312 archived rows with the same drawing and ordered acquisitions. NP500 has 8,498/43,359 matches. The native masks charge every selected row and use ensemble scores only on certified overlaps. This limits inference about a fully scored native policy, especially NP500. W1 uses the locked, truth-formula-conditioned Forward archive and its reported gain has that denominator. The NP500 native archive lacks exact inputs for the held class gate, so class entropy is measured on W1 alone. All reported reciprocal ranks come from Forward ordering of the frozen archive. An issued v7-fix delta per T4 second requires per-policy issuer replay. [Complete 84-cell sweep](../../data/tmp/ideate_system_20261128/forward-value-of-information.tsv)

### One-pass student

The 8,249 W1 teacher contrasts yield **+.00132** [−.00130,+.00403] W1 held-family MRR and **+.00213** [−.00206,+.00674] NP500 MRR versus stock. These retain **5.3%** and **7.9%** of the full teacher gain. This student is an inexpensive scalar correction to available stock-v4 output. A student that learns from fragment or per-peak evidence needs a separate test.

### Cost and decision

The two heavy fixtures each contain 39,808 candidate-acquisition terms and give 2.68–4.07 ms per term per model. The all-new estimate adds one projected candidate setup pass. The fast fixture is included separately as a per-row sensitivity because its physical term denominator is unavailable. Four-pass comparisons price the extra work over already-paid stock-v4. A v7-fix deployment that first needs stock-v4 across the entire shelf would also pay for those off-mask stock scores.

**No tested allocation meets the joint target.** W1 remains below 80% of the teacher gain even under the complete-archive stock normalization. The larger NP500-only gain and cost savings merit no issued or board claim. The stock-scalar student misses its retention gate. All four preregistered forecasts held. Jobs 30404 and 30406 stopped on receipt-shape and path errors before W1 rank reduction. The corrected 30407 used 4.15 scoped CPU-s and 1.425 GiB anon. [Digest-bound result](../../data/tmp/ideate_system_20261128/forward-value-of-information.json) · [Replay and student](../../data/tmp/ideate_system_20261128/forward_value_of_information.py)

Failure locus: comparison. Native cache coverage and the score-only comparator limit the release inference. The complete archive controls still fail the W1 retention target.

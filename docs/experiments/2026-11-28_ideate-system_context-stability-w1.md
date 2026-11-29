---
date: 2026-11-28
line: ideate-system
arm: context-stability-w1
status: completed
result: 'W1 weighted exact prewriter replay: context average +.00514 [−.00022,.01039], C3 absence sensitivity +.00345–.00388; 62 first-key switches; context oracle +.02404 [.01755,.03162], absence sensitivity +.01759–.01926.'
topics: ranker-gbdt, dev-panels, eval-protocol
---

## 2026-11-28 · Prediction before W1 score replay

The [exact H1 diagnostic](2026-11-28_ideate-system_shortlist-context-invariance.md) changed 18 native winners by reducing the relative-feature reference while keeping their observed evidence fixed. Its best single policy gives +.00474 with an interval crossing zero; picking contexts with labels gives +.02752. Test whether the *same* source of nuisance variance consumes material W1 weighted RR and whether a predetermined averaging rule can remove it. This uses the known archived v7-fix stage before later C2 and C3 issuance.

Bind all 1,713 W1 donor-disjoint owners to literal rows, exact keys, original held fold scores and the release feature matrix. For the baseline top 25 distinct keys, keep their original best literal drawings. Use the exact full shelf for the reference, two complementary deterministic tail halves keeping all finalists' aliases, and the top 128 by raw archived inverse maximum plus every finalist and its aliases. The inverse maximum is a fixed physical reference, since this tape does not carry the H1 native Stage-1 order. Recompute the relative spectral features against the alternate rows. Use the differences between reconstructed native and alternate values on the archived matrix to hold everything else fixed. Report reconstruction error on the unperturbed geometry and demand frozen baseline predictions within 2e-6. Include an ancestry-matched projected provenance block only if raw log-count reconstruction matches archived statistic values at 1e-5; otherwise leave provenance untouched. Do not choose feature groups from truth. The primary label-blind arm uses native score weight .50 plus each half-context score .25. Test the two halves separately and read hindsight only as instability capacity. Score the same 25 keys, with zero credit for outside truths. Report class-weighted family intervals and the .20–.27 absolute C3 zero-transfer sensitivity.

Predict the best per-query context among the closed interventions gives weighted +.015 or more (P=.55), both fixed half rules individually have less than +.010 point gain (P=.80), and the native-anchored three-context average is within ±.005 (P=.70). Kill all fixed context variants if every lower endpoint is ≤0 and no gain survives absence sensitivity. For the concrete adaptive switching family, a hindsight upper endpoint below +.02 also kills a +.02 role before generalisation. Negative controls share the same deliberate nuisance perturbation, and the oracle is labelled.

Analytic minimum is one bound mmap scan through the relevant features and frozen calibration rows, three sets of small grouped reductions and 1,713 × 25 × 4 frozen fold scores. Forecast 20–90 CPU-s, .8–1.7 GiB peak anon, two CPUs and 2.5 GiB priority-2 cap. No new fits, chemistry key calculation, GPU or H2.

### Before the reference-parity correction

The first implementation recovered the native frozen predictions exactly but recomputed some percentiles from rounded stored raw scores, collapsing distinct raw values into false ties. Recompute within-query order using the archived native percentile as the ordinal for each feature, which preserves native ties, ordering and nulls before subsetting. Keep the originally frozen masks, mixture and result thresholds. Report observed per-feature native disagreement; provenance stays unchanged for comparability. Use the same CPU cap.

### Measured W1 result

The frozen W1 booster scores are bit-exact on the finalist drawings. Native spectral reconstruction max error is 3.82e-6 after preserving archived ordinals. This scoped read changes the 115 spectral-relative features only. Relative provenance inputs stay untouched. All 1,713 owners enter the family read, including one with no scored slate.

| Frozen context | Weighted Δ [95% family interval] | First keys changed | RR gains / harms |
| --- | ---: | ---: | ---: |
| Tail half A | +.00056 [−.00478,+.00537] | 120 | 76 / 67 |
| Tail half B | +.00480 [−.00248,+.01229] | 117 | 86 / 62 |
| Inverse top-128 context | +.00063 [−.00675,+.00884] | 221 | 101 / 112 |
| Native plus complementary halves | +.00514 [−.00022,+.01039] | 62 | 64 / 33 |
| Truth-aware best context | +.02404 [+.01755,+.03162] | — | 146 / 0 |

The average is helpful in point estimate in each W1 class, C1 +.01033, C2 +.00231 and C3 +.00627. It drops to +.00345–.00388 if C3 contributes nothing on the board's .20–.27 genuinely absent share. The chooser falls to +.01759–.01926 on the same sensitivity. Two hits and one near miss on the ±.005 average. No fixed arm clears the release gate. The label-aware chooser justifies retaining the architectural question but does not identify which apparent gain is spurious. Accepted job 29973 used 11.47 scoped CPU-s and 1.183 GiB peak anon. [Code](../../data/tmp/ideate_system_20261128/context_w1.py) · [Bound effects](../../data/tmp/ideate_system_20261128/context_w1.json)

Failure locus: objective. Symmetric weighting reduces sensitivity and gives a sub-gate observed improvement, but does not identify a better conditioning distribution. Changing scores that coincide only in hindsight is not a likelihood correction.

---
date: 2026-11-28
line: ideate-system
arm: residual-switch
status: completed
result: 'Same-adduct >.20/≤.05 TIC residual contrast occurs in 2.22% W1 and 37.66% H1. Perfect top-five action on those queries gives +.00798 [.00239,.01472] W1 class-weighted C1/C2 and +.04253 [.01854,.06987] H1 issued. All three predictions hold; W1 +.01 upper-bound kill does not fire.'
topics: forward-model, spectrum-density, eval-protocol, decision-layer-2q
---

## 2026-11-28 · Prediction before reading

Use the signed ceiling-audit W1, H1, NP500 and z_np physical per-scan tape. Treat >20% native TIC outside the truth-formula isotope lattice as high residual and ≤5% as low. Use the exact qid/metric-key pair, status supported by the original physics record, and select owners with both a high and a low scan in one adduct. Keep the any-adduct union and high-only cases as mechanism checks. Bootstrap coverage by query family. Join only W1 C1/C2 and H1 to the equivalent frozen loss rosters. Restrict to truths at ranks 2–5 and give every eligible owner rank one with zero harm. For H1 use the complete frozen v7-fix issued ranks and exact roster join. Accounting for missing cases in the denominator is mandatory.

Predict the W1 C1/C2 same-adduct oracle is under +.01 at board class weights (P=.65). Predict H1 same-adduct eligibility exceeds W1 (P=.75), and that fewer than 25% W1 bags have any high residual scan (P=.70). These are distinct calibration outcomes even if correlated. The test will kill this isolated scan-switch recipe for +.01 if the W1 upper confidence endpoint is below .01. Excess eligibility and loss association would justify a later blinded formula-marginal read at the same current key support. High residual can arise from the physical hypotheses in the original audit or true-spectrum nuisance. A truth-formula oracle cannot establish transfer, contamination prevalence, or a deployable switch. The chemistry conjecture is that selective co-fragmentation causes a sparse extreme rather than a uniformly bad bag. Its temporal signature is unavailable in these aggregate receipts.

Analytic floor ~.15 CPU-s for six-column scan grouping, projected joins and family bootstrap. Forecast under 5 CPU-s and .4 GiB. Zero fits/GPU, H2 sealed.

## 2026-11-28 · Matched physical coverage

| Panel | All owners | Any high scan | Contrasting scans, same adduct | Contrasting scans, any adduct |
| --- | ---: | ---: | ---: | ---: |
| W1 disjoint | 1,713 | 12.84% [11.16,14.57] | 2.22% [1.52,2.94] | 5.37% [4.29,6.49] |
| H1 | 154 | 48.70% [40.26,57.34] | 37.66% [29.73,45.75] | 37.66% [29.73,45.75] |
| NP500 | 500 | 32.00% [27.72,36.26] | 14.40% [11.31,17.69] | 20.40% [16.73,24.10] |
| z_np | 204 | 9.31% [5.39,13.73] | 0.98% [0.00,2.45] | 2.94% [0.98,5.39] |

The top-five recall-side oracle for same-adduct contrast gives +.00798 [.00239,.01472] W1 raw C1/C2 board contribution and +.04253 [.01854,.06987] v7-fix H1 issued MRR. At any adduct the W1 bound is +.01015 [.00400,.01726]. Even conditioning on any high scan and magically promoting every top-five truth gives W1 +.01965 [.01142,.02884]. These are rank-action eligibility ceilings with zero damage. They do not bound retrieval or writing effects. H1 has many more scans in its acquisition bags, so the H1 advantage mixes observation count and chemistry. H1 cannot price W1 or the undisclosed competition acquisitions.

All three preregistered indicators were correct. The W1 confining interval still includes +.01, so the formal upper-endpoint kill did not trigger. The point headroom would require over 100% conversion at zero damage to get +.01, so reduce the probability for a W1-sized gain from a same-adduct switch to .08 and leave H1 as a measurement target. This keeps the neighboring any-adduct and persistent-background hypotheses separate. The first read caught a missing z_np owner at the roster check. The corrected projection includes its digest-bound key as unmeasurable, retaining all 204 in the denominator. All results are 5,000 family resamples. Measured .27 CPU-s and .178 GiB RSS. [Code](../../data/tmp/ideate_system_20261128/residual.py) · [Receipt](../../data/tmp/ideate_system_20261128/residual.json)

Failure locus: data. The W1 archive supplies few sharply opposing scans under the same adduct, and the upper interval leaves some uncertainty. Another instrument or more independent scans could change incidence. The data do not distinguish co-isolates, missed ion states and measured artifacts.

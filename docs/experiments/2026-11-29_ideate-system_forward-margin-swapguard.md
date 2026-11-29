---
date: 2026-11-29
line: ideate-system
arm: forward-margin-swapguard
status: completed
result: 'Selective Forward passes official K64 SwapGuard at .09741 wrong MRR and .22141 rho, with +.02002 [.00633,.03391] paired right-view MRR over stock. Right/foreign use 49.79%/49.31% of added work. All three forecasts hold.'
topics: forward-model, eval-protocol, shortcut-leakage, speed
---

## 2026-11-29 · Predictions before reading the selective guard

The [lower stock margin selector](2026-11-29_ideate-system_forward-margin-serve.md) retained 74% of NP500 whole K128 gain at about half the added model work. Conditioning on the stock gap could preferentially ensemble false observations or preserve empirical structure priors that the full ensemble attenuated. The [fixed five K64 baseline](2026-11-28_ideate-system_forward-ensemble-transfer.md) passed with .09736 permuted MRR and .18945 median rank rho. That does not qualify selective scoring.

Use the official sealed K64 right and wrong shelves. Recompute the fixed per-acquisition top-two stock metric-key gap separately for each view, rank ascending with stable bag-ID ties and spend at most half the candidate-acquisition terms in each. Score the other owners with stock. Test the official wrong-MRR maximum with frozen tails and the common-key median Spearman limit. Leave the right masks sealed from the wrong view. Read right lift versus exact stock at the same signed denominator. Report right/foreign selection agreement as a diagnostic only. No GPU, fits or H2.

Predict max wrong MRR at most .100 (P=.75), median rho at most .25 (P=.85), and right MRR gain above +.01 (P=.70). Park the current selector if any gate fails. A +.01–.02 right change on .39 C3 weight is a gross +.004–.008 scenario before composition and transfer. The test judges whether the cheaper shelf scorer passes the same diagnostic, with the full-slate held v8 result still required. Compute floor is binding two existing score panels and two group-wise sorting/rank reductions. Expect 2–15 CPU-s and .3–1 GiB anon on one CPU. Use a 1.5 GiB cap.

## 2026-11-29 · Official 500-owner result

| Treatment | Right MRR@25 | Wrong MRR@25 with tails | Common-key median rho |
| --- | ---: | ---: | ---: |
| Stock | .59727 | .09589 | .20140 |
| Fixed five | .62430 | .09736 | .18945 |
| Low stock gap, half the extra work | .61729 | .09741 | .22141 |

Selective right MRR gains +.02002 [.00633,.03391] over stock by 485 molecular-family blocks, retaining 74.1% of the full gain. Wrong-view candidate-only and frozen-tail scores are both .09741. Both official requirements pass, including the .100 maximum wrong MRR and .25 median rho over 416 usable owners and 9,629 common scores. Right and wrong select 201 and 210 owners with 49.79% and 49.31% of their added work, respectively. Only 99 owners are selected in both views. The selector therefore materially depends on the observation. It also raises right–wrong rank agreement versus each single-policy comparator and sits within .00259 of the wrong-view limit. This is one guard, without estimated leakage prevalence or a release score.

All three forecasts pass. CPU job 30280 uses 2.14 scoped CPU-s and .881 GiB anon. Keep the signed half-work selector as a cost comparator for held v8 composition. Its own right gains do not answer whether its selected owners overlap those where the ensemble improves v7-fix. [Guard implementation](../../data/tmp/ideate_system_20261128/forward_margin_swapguard.py) · [Signed result](../../data/tmp/ideate_system_20261128/forward-margin-swapguard.json)

Failure locus: none. Official standalone SwapGuard passes. Full-shelf composition is still pending.

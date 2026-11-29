---
date: 2026-11-29
line: ideate-system
arm: forward-margin-swapguard
status: running
result: unknown
topics: forward-model, eval-protocol, shortcut-leakage, speed
---

## 2026-11-29 · Predictions before reading the selective guard

The [lower stock margin selector](2026-11-29_ideate-system_forward-margin-serve.md) retained 74% of NP500 whole K128 gain at about half the added model work. Conditioning on the stock gap could preferentially ensemble false observations or preserve empirical structure priors that the full ensemble attenuated. The [fixed five K64 baseline](2026-11-28_ideate-system_forward-ensemble-transfer.md) passed with .09736 permuted MRR and .18945 median rank rho. That does not qualify selective scoring.

Use the official sealed K64 right and wrong shelves. Recompute the fixed per-acquisition top-two stock metric-key gap separately for each view, rank ascending with stable bag-ID ties and spend at most half the candidate-acquisition terms in each. Score the other owners with stock. Test the official wrong-MRR maximum with frozen tails and the common-key median Spearman limit. Leave the right masks sealed from the wrong view. Read right lift versus exact stock at the same signed denominator. Report right/foreign selection agreement as a diagnostic only. No GPU, fits or H2.

Predict max wrong MRR at most .100 (P=.75), median rho at most .25 (P=.85), and right MRR gain above +.01 (P=.70). Park the current selector if any gate fails. A +.01–.02 right change on .39 C3 weight is a gross +.004–.008 scenario before composition and transfer. The test judges whether the cheaper shelf scorer passes the same diagnostic, with the full-slate held v8 result still required. Compute floor is binding two existing score panels and two group-wise sorting/rank reductions. Expect 2–15 CPU-s and .3–1 GiB anon on one CPU. Use a 1.5 GiB cap.

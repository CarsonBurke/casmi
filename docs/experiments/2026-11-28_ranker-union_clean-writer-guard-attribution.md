---
date: 2026-11-28
line: ranker-union
arm: clean-writer-guard-attribution
status: completed
result: "On the exact 123-feature guard, masking clean Writer gives perm .324/rho .840 vs .322/.842. Masking capped popularity gives .207/.573; provenance plus all Writer gives .101/.086."
topics: writer, neural-ranker, shortcut-leakage, eval-protocol
parent: 2026-11-28_ranker-union_clean-writer-formula-center.md
scratch: data/tmp/ranker_union_20261128/clean-writer-guard-attribution/
---

## 2026-11-28: clean-writer-guard-attribution (ranker-union)

Score the archived 123-feature booster on the exact signed
NP500 right and permuted slates. Measure the sensitivity to
missing clean Writer scores, all Writer scores, capped popularity,
and broader catalogue provenance. The feature masks perturb
a frozen booster. They do not simulate a score-free refit.
Predict the clean Writer mask moves permuted MRR by less
than .02 and that removing capped popularity lowers it by
at least .07. Report right MRR, permuted MRR and common-key
Spearman for every intervention and preserve the base tape
bit for bit.

Read the fixed historical NP500 views, catalogue side metadata
and the already signed 500-query K16 tapes, with 65,045 total
drawings across views. Build one 123-column float32 matrix
per view and reuse it for the frozen predictions. The floor
includes the projected original structured metadata read;
the prior guard used 7.95 CPU-s for both lanes. Predict
10–40 CPU-s and 2.3–3.2 GiB anon for the masked predictions
and paired metrics. Admit four CPUs, 4 GiB cap and 100 s
through cpujob. No new training or GPU benchmark on this path.

[Exact matched guard](2026-11-28_kaggle_active-v8-clean-writer.md).

### 2026-11-28 · Frozen feature-block read

CPU 29175 reproduced both signed base score tapes bit for bit.
Finite values of the selected columns are replaced by missing.
The existing Writer-dropout law also sets its two coverage flags
to zero when masking all Writer fields.

| Intervention | Right MRR@25 | Permuted MRR@25 | Median common-key rho |
| --- | ---: | ---: | ---: |
| Full frozen booster | .76033 | .32178 | .84242 |
| Clean Writer fields masked | .76753 | .32419 | .84034 |
| All Writer fields masked | .78226 | .32740 | .81822 |
| Capped popularity masked | .63476 | .20669 | .57298 |
| Catalogue provenance and capped popularity masked | .59628 | .11123 | .41900 |
| Catalogue provenance, capped popularity and all Writer masked | .64602 | .10143 | .08571 |

The clean Writer hypothesis does not explain the large failure
by itself. The popularity block accounts for the largest
individual raw permuted-MRR reduction among these interventions,
and the all-Writer mask changes rho much more once the catalogue
blocks are absent. None of these interventions meets both the
.100 and .25 release limits. Missing values move the fitted trees
to specific default branches, so these results identify
sensitivity of the frozen model and do not predict a refit.

The exact paired job used 10 scoped wall seconds and 2.43 GiB
anon. The four CPU grant covered catalogue metadata and feature
prediction. No new acquisition or generation was required.
H2 stayed sealed.

[Signed paired output](../../data/tmp/ranker_union_20261128/clean-writer-guard-attribution/guard/report.json).

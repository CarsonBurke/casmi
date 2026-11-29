---
date: 2026-11-28
line: ideate-system
arm: local-null-challenge
status: completed
result: 'NP500 top-two-only null subtraction loses −.0180 [−.0322,−.0040]; fixed-drawing wrong +.0010 and median rho .13843→.13754. Same-formula-supported contrast covers 49/500 and moves 15, right −.0010 [−.0060,+.0040]. Kill this local subtraction for +.02 conditional.'
topics: forward-model, shortcut-leakage, eval-protocol, decision-layer-2q
---

## 2026-11-28 · Prediction before reading

Reproduce .45889 expected-ties raw MRR on the same 500 NP500 owners and native three-formula drawings used by the published candidate-null audit. From the raw Forward/Physics fixed blend take its unique first and second metric keys. Freeze all lower keys. Exchange just that pair if the null-adjusted blend prefers the second. Score right and fixed-drawing wrong spectra separately, holding all candidate keys and donor offsets fixed. Use only covered candidates. Take the best-scored drawing for each raw key and price the comparison on those same physical drawings. Report gross/harm and support. As a coverage sensitivity require the two raw finalists each to have at least four same-formula negative controls, counted from the signed donor bank. Do not choose the restriction by its result.

Predict that the unrestricted local-null arm moves fewer than 30% of right queries (P=.55), adds less than .02 right MRR (P=.80) and raises the fixed-drawing wrong-view Spearman above .14 (P=.60). The strict exact-formula arm should qualify fewer than half of all owners (P=.90). Kill the additive local correction for the +.01 mechanism if even the unrestricted right upper interval falls below +.02 or if main effects are mirrored in the wrong view. NP500 gains, if any, need a separate incumbent-relative H1 or W1 test before transport.

Analytic minimum two exact 49,763-row read joins, local decisions on 500 top pairs per view and family reductions. Forecast 2–15 CPU-s and <.75 GiB peak RSS. No fits, GPU, third-party weights or H2 reads.

## 2026-11-28 · Local contrast read

The raw blend reproduces .45889 MRR@25 and .13843 fixed-drawing median rho (497 usable owners). Both exact-key score vectors cover all 500 owners and 49,763 candidate drawings with one per metric key. Restrict the tested exchange to two score levels above the rest. No candidates enter or leave.

| Null requirement | Right eligible / moved | Right delta [95% family interval] | Gross / harm | Fixed-drawing wrong delta | Median right–wrong rho |
| --- | ---: | ---: | ---: | ---: | ---: |
| Any covered finalists | 492 / 150 | −.0180 [−.0322,−.0040] | .019 / .037 | +.0010 | .13754 |
| ≥4 same-formula reference scans per finalist | 49 / 15 | −.0010 [−.0060,+.0040] | .003 / .004 | .0000 | .13843 |

The restricted bank counts exact-formula references for both candidates. The adjusted vectors still use the full precomputed bank, so this measures high-support eligibility for the old likelihood subtraction. It does not estimate a new exact-formula-only offset. The right MRR upper bound is below +.02 in both variants. The global correlation problem largely disappears when only two keys can exchange, while the right-rank damage remains. Fixed-drawing wrong scores can move even where truth is absent, so wrong MRR remains a secondary diagnostic.

The strict movement forecast missed at exactly 30%. The rho-increase forecast also missed. Below +.02 right and less than half exact-formula coverage both held. Brier .178 on four correlated events. The replay initially imported the SpecWorld model package through its scoring helpers and used 1.071 GiB RSS and 4.55 CPU-s. Loading the same pure evaluation functions without model initialization cut that to .305 GiB and .51 CPU-s and reproduced the outputs. [Code](../../data/tmp/ideate_system_20261128/local_null.py) · [Checked source digests and bootstrap receipt](../../data/tmp/ideate_system_20261128/local_null.json)

Failure locus: inputs. The cached null model gives nuisance differences that break too many correct first-place decisions, even before changing any lower ranks. A stricter donor geometry or an abstention-only use would answer a different question.

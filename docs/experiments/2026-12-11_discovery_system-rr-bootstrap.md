---
date: 2026-12-11
line: discovery
arm: system-rr-bootstrap
status: completed
result: "Both judges match hand calculations within 1e-12 on 42 synthetic owners, 20 families spanning two strata, three prescribed draws and three simultaneous contrasts."
topics: eval-protocol, metric-key
code: tests/test_discovery_system_rr.py
---

## 2026-12-11: system-rr-bootstrap (discovery)

### Prediction before measurement

[System grade](2026-12-11_discovery_system-grade.md) and [slate judge](2026-12-11_v34_slate-judge.md) use the 85/15 development mixture. The existing literal resampling test in tests/test_discovery_system_intervals.py checks the system implementation against random family copies. Test both judges against the same three prescribed count vectors, independent of that random sequence. No data or fitted models. Historical V34 scores are descriptive only.

Use the minimum 20 families per class. A has two member wins for X and one masked miss. B has one member miss and two masked wins for Y. Eighteen families have one miss per class. Control always misses. Predict 21 owners per class, X and Y exact means 17/210 and 3/210. Draw 20 A, 20 B, then 10 each. X draws are .85, 0, 17/30 and Y draws are 0, .15, .10. X minus Y must use paired draws. Predict both implementations agree to 1e-12 on points, percentile limits, sample errors and centered simultaneous intervals across the three exact contrasts. The maximum standardized absolute errors should be (19/21, 19/21, 4/7) divided by sqrt(7/27). These three draws test arithmetic only.

One priority 2 cpujob, one thread, 2 GiB cap, 19 s limit allowing cold imports. Predicted 1–5 CPU-s (≤.0014 CPU-h), .4–.9 GiB peak RSS, GPU 0 s. Estimated floor .6 CPU-s and .2 GiB for pytest and imports, with only two tiny reductions over 42 rows × three draws. Run only the new test. No retained data.

### 2026-12-11 observation

Job 37418 passed tests/test_discovery_system_rr.py::test_two_stratum_bootstrap_with_prescribed_family_copies in .42 s. Both judges matched the predicted exact points, standard errors, percentile limits, joint critical value and simultaneous limits within 1e-12. The X minus Y point was 1/15 with draws .85, −.15, 7/15. One process used .536 CPU-s and .246 GiB peak RSS via casmi.usage.process(), GPU 0 s. Imports were cheaper than budgeted, slightly under the estimated CPU floor. The short job's sampled .01 GB resident reading missed the process peak. No retained data.

Source inspection found no weight mismatch. scripts/discovery/choice_inputs.py inputs() keeps one representative per (uid, mk) and validates one-to-one joins. scripts/discovery/system_grade.py analyze() checks unique truths and the class census. scripts/v34/slate_judge_reference.py uses the same .85/607 and .15/238 owner weights. Family copies multiply owner contributions in both strata before each denominator is recomputed. The joint correction covers each judge's listed exact contrasts only. Menus differ and these intervals do not cover selection across runs. This controlled arithmetic check neither reads signed artifacts nor tests empirical coverage, transfer or model quality.

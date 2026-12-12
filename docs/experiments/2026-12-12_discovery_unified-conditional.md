---
date: 2026-12-12
line: discovery
arm: unified-conditional
status: running
result: unknown
topics: generation, writer, inverse, eval-protocol, dev-panels
code: scripts/discovery/unified_conditional.py, tests/test_discovery_unified_conditional.py
scratch: data/tmp/discovery_unified_writer_20261212/
---

## 2026-12-12 · Can one conditional distribution retain the benefit of writing?

[38298](2026-12-12_discovery_unified-grade.md) reports a −.381426 loss on 1,024 hashed TRAIN catalogue members when using 38224 rot_pair for both proposing and grading, versus .13047 on 446 absent owners, supplied formula. [Earlier context evidence](2026-12-11_v33_context-evidence.md) found normalized source scores helpful on another roster using multiple predictors. Here use one posterior from **only** the existing 38295 single checkpoint offers and the same network's 38231 catalogue. No fits. No mixture of predictors.

[Conditional search mass](../ideas/conditional-search-mass.md) tests whether search changes source odds spuriously. Merge exact drawing repeats into catalogue first. Under the fixed miss frequency p, minimize KL(q || softmax(s)) subject to q summing to p over novel drawings and 1−p over catalogue. Hence log q = s − logsumexp(s within source) + log source mass. One fixed transformation cancels independent source-specific offsets exactly. No temperatures, thresholds or learned calibration. Empty novel sets retain the catalogue order. Only conditional identification within each source can be read from an energy invariant to search shifts. A calibrated query-specific source posterior is not identifiable without more assumptions. Here each p uses the known mix only. For nonempty novel sets allocating the entire missing probability assumes no search miss, an intentionally optimistic exposure bound. Report the resulting calibration gap against offered coverage. No true status in the transformation.

Use p = 446/18,038 as the TRAIN scenario and p = .15 as an illustrative exposure, no claim of competition prevalence. For each, compare to the frozen catalogue alone and the neutral raw union. Measure net RR@25, first and top-25 changes, and break-even missing frequency holding that decision policy fixed. Pair jointly across the same 4,096 family bootstrap draws. Use simultaneous 95% intervals over the two primary RR improvements against catalogue. Include every failed recovery and every lost catalogue answer. The signed DB-only and raw-union per-query counts must reproduce exactly. No new chemistry, protected data, public or submission inference. This study adapts to observed harms on the same repeated panel.

**Prediction.** At population p, −.0008 on members and .009 on missing, overall −.00056. At .15, −.005 on members and .045 on missing, overall +.0025. I expect both simultaneous intervals to include zero. The expected changes condition on a non-random generator and offer list, so extrapolation beyond this measurement is unsafe.

**Resources.** CPU fixtures via cpujob 1 CPU 3 GiB 30s, forecast 2–7 CPU-s ≤.002 CPU-h, 1.1 GiB RSS vs 1.5s/.4 GiB imports. Grade 2 CPUs 5 GiB 52s, 6–18 CPU-s ≤.005 CPU-h, 2.6 GiB RSS, 1.3 GiB anonymous vs 3s/.8 GiB authenticated receipts and compressed credits based on 38298. Recover the exact repeat mask through the verified 38307 digest correspondence. Load existing physical addresses read-only, retain compact aggregates only.

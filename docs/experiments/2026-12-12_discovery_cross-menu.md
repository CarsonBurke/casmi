---
date: 2026-12-12
line: discovery
arm: cross-menu
status: planned
result: unknown
---

## 2026-12-12: cross-menu (discovery)

Search 41400 found [grounded](2026-12-12_discovery_atom-grounded.md), opponent transfer 42023 and [scalar audit](2026-12-12_discovery_v13-scalar-audit.md). The discovery and W1 numbers differ in query mixture, candidate coverage, menu size and rival identities. Expect rival menu to explain more of the conditional loss than query mixture, with a substantial extra loss of coverage on all queries. Prediction for 41400 on joint reachable answers is a .10 menu penalty vs .05 E180 to W1 query penalty. For scalar 40469 predict .13 vs .07. This is a diagnosis only. No LB extrapolation from E180. Same spectrum donor access in E180 may interact with first-stage selection.

Cross E180 and exposed historical C1/C2 with discovery catalogue and v13 non-written members, exact scoring support only. Each reader gets an all-query denominator with misses zero, reachable-only and paired reachable denominators, raw and within-formula RR@25. Use family resampling for the average menu and query penalties and interaction. Measure candidate count effect by marginalizing a uniform subsample of rivals on each paired query down to the smaller list. Compare to v13 on identical W1 support. Do not interpret the historical and E180 rows as random assignment. Frozen 41400 and 40469, grounded release fa6aef1f and scalar replay 42132. CPU estimate .025 CPU-h including prior label checks plus 5 GiB peak vs minimum one projected score array and key tie matrices, ~200 MiB plus imports and verification of signed catalogue. No GPU for aggregation. Replay costs separate.

### 2026-12-12 · 42172 three cells

Signed 41408 plus 42132, scripts/discovery/cross_menu.py. CPUjob 23s, anon .94 GiB, resident .92 reported at exit, cache-inclusive 5.70 GiB. First three cells with missed answers zero / conditioned on reachable / conditioned same formula, exact supports by reader.

|Panel and rivals|41400|40469|
|---|---|---|
|E180 discovery 700|.801597 / .864589 / .866772 (649)|.844136 / .910470 / .910474 (649)|
|W1 discovery 607|.457489 / .521984 / .550828 (532)|.675099 / .770272 / .776421 (532)|
|W1 served 607|.469056 / .498628 / .522140 (571)|.681194 / .760083 / .767675 (544)|

Paired W1 truth on both menus 41400 n526 .525884 → .518588, same formula .552824 → .539534, count matched .590532 → .564752. For scalar n508 .791808 → .797382, .797545 → .801491, .825427 → .821156. Incumbent on same 526 .888890, on full 571 .868554. Prediction already in trouble. 42168 found every supported prospective owner has a direct library copy. Fourth cell and removal sensitivity pending. The .143507 number grades mixed members and nonmembers under different coverage. It cannot be compared directly with .71114 from another checkpoint.

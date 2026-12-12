---
date: 2026-12-12
line: discovery
arm: cross-menu
status: running
result: "42308–09 paired member RR@25 E180 minus W1 .34281 atom and .11655 scalar. Discovery minus v13 menus .00319 [−.00456,.01116] and −.00346 [−.00711,.00093]."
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

### 2026-12-12 · Paired control correction

Review found the exploratory print for 508 paired scalar owners used incumbent on all members. The paired control on the same eligible offers is .889805 (.892078 within). Reader results unaffected. 526 atom paired incumbent within-formula .890884. The raw .370302 absolute atom shortfall falls to .351350 when both rank only the correct formula. Verify exact same-slot support before attributing this to chemistry. [41125](2026-12-12_discovery_v13-scalar-audit.md) reports interactions between public evidence and physics. Decompose raw, public + raw, physical alone, contextual scalar and 41400 count/joint on same eligible supports. Predict public + raw recovers ≥.10 conditional vs atom on W1. Check C1 and C2 by query source, and 42239 exact key alternate drawing sensitivity. Same cost bound as 42172.

### 2026-12-12 · 42308 and 42309 crossed results

[Paired report](../../data/tmp/discovery_cross_menu_20261212/prospective_read.json) from [cross_read](../../scripts/discovery/cross_read.py). Same questions per row with both lists reaching the truth. Each cell is conditional member vs member RR@25 / conditional within formula. Original lexical tie rule on W1, metric tolerance on discovery and prospective. Served E180 means reconstructed S1g, without downstream session reranking.

|Reader, questions|Discovery|Served|
|---|---|---|
|41400 E180 649|.86459 / .86677|.86550 / .86937|
|41400 W1 526|.52588 / .55282|.51859 / .53953|
|40469 E180 649|.91047 / .91047|.91182 / .91183|
|40469 W1 508|.79181 / .79754|.79738 / .80149|

Equal weight marginals with pointwise 95% percentile intervals, 4096 family resamples within each population. E180 minus historical +.34281 [.28493,.39561] for atom and +.11655 [.06346,.16768] for scalar. Discovery minus served +.00319 [−.00456,.01116] and −.00346 [−.00711,.00093]. Interactions +.00821 [−.00730,.02464] and −.00423 [−.01142,.00473]. Prediction rejected. Selection on the joint truth changes the population. Independent thinning to match total count on E180 yields .86507 vs .91708 and .91064 vs .94602, since the served pool is much larger. This does not make the rivals equally hard.

E180 served 670/700 reachable, .80999 and .85007 overall, .84626 and .88814 conditional. S1g conditional .99304 heavily exposed to exact donors. [W1 components](../../data/tmp/discovery_cross_menu_20261212/w1_read.json) on identical 544 eligible truths native .38502, full first-stage .62299, absolute physical .51235, scalar .76008, 41400 .50655 and v13 .86921. 61 C2 NP .22083/.71156/.29106/.84718/.29464/.96721. 157 C2 E180 .72054/.75877/.79339/.88528/.81190/.95608. The first-stage score includes graph, public and route effects as well as native. Compatible with very different prior requirements across sources. With 42239's 1590 additional witnessed slots, 569 truths reachable, canonical vs literal .73672 vs .75717, v13 .86812. Exact same-molecule representation matters. No claim on a trained replacement.

42308 10s .89 GiB anonymous. 42309 12s 8.82 process CPU-s 1.50 RSS .70 anon. Direct donor removal per [cross-v13-exclusion](2026-12-12_discovery_cross-v13-exclusion.md) will repeat identical code and costs, predict lower S1g conditional and <.02 shift in paired raw menu effect for either reader.

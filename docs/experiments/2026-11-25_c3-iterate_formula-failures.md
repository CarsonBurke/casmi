---
date: 2026-11-25
line: c3-iterate
arm: formula-failures
status: completed
result: "Guarded formula absence explains 58/99 z_np and 251/300 z_other misses. The 20 ppm recorded-adduct window covers all 737 usable bags. Alternative adducts rescue zero."
topics: formula-adduct, c3-absent-truth, retrieval-recall
code: scripts/editsearch/c3_formula_diagnose.py
scratch: data/tmp/c3_formula_20261125/diagnosis
---

## 2026-11-25 · Trace the single issued formula

The [rooted exchange read](2026-11-25_c3-iterate_macro-rooted-swap.md) found the correct issued formula on 105/204 z_np and 234/534 z_other. The archived selector takes the median of neutral masses from the recorded adducts and selects one guarded COCONUT/LOTUS formula by distance at 10 ppm. The [MassSpecGym audit](2026-11-25_foundations_msg-structure-audit.md) recovered 20 additional z_np structures at this tolerance. Predict that wrong recorded adduct or large precursor error explains fewer than one third of the 399 total formula misses, with competition among in-window formulas and membership loss in the guarded formula index accounting for most misses.

Reissue the existing selector on exactly the sealed 738 clean-z queries and reproduce every incumbent formula and denominator. Seal per-scan precursor conversions and distinct catalogue formula ranks before the late truth join. Partition misses into unavailable neutral mass, outside the median 10 ppm window, truth formula absent in the guarded index, indexed formula outside the physical window, and in-window formula outranked. Report threshold and formula-cap curves. Compare the recorded median with individual recorded acquisitions and same-polarity challenge adduct compatibility. An alternate mass match establishes compatibility and can occur by chance. No assignments or scores are fitted from this cohort.

One compressed metadata projection and roughly 391,000 guarded index rows are the irreducible input. Estimate a 4 CPU-s floor and .20 GiB resident floor. Budget 10–30 CPU-s for issuance and late join, .55 GiB peak anonymous memory, one CPU and 2 GiB through cpujob. GPU busy and VRAM are zero.

### 2026-11-25 · As-drawn charge convention

CPU 26116 reproduced every issued formula. Before the final late join, apply the corpus exact-mass convention for any permanently charged truth drawings, including the electron mass. Keep the sealed issuance unchanged. Expect the guarded membership counts and ranking to be identical, with at most a few boundary shifts in the physical diagnostics. A label join on the existing receipt is the minimum work. Forecast under 3 CPU-s and .55 GiB anonymous peak in a one-CPU, 1 GiB cpujob. GPU busy and VRAM are zero.

### 2026-11-25 · Results

Jobs 26116 and 26121 reproduce all 738 sealed blind issuance rows. The 10 ppm incumbent issues the correct formula for 105/204 z_np and 234/534 z_other. Of the 399 misses, 309 have no true formula in the guarded NP index, 75 have a closer competing formula and 14 have an indexed true formula outside the mass window. One bag has no usable neutral mass. There are no mass-distance ties among the observed misses.

| First outcome | z_np (204) | z_other (534) |
| --- | ---: | ---: |
| Correct issued formula | 105 | 234 |
| Formula absent from guarded index | 58 | 251 |
| Closer in-window competitor | 31 | 44 |
| Formula indexed but outside 10 ppm | 9 | 5 |
| No usable neutral mass | 1 | 0 |

Among the absent formulas, 56/58 z_np and 228/251 z_other match an annotated acquisition within 10 ppm. The physical median window covers 192/204 and 506/534 at 10 ppm, and 203/204 and 534/534 at 20 ppm. Per-acquisition recorded mass provides the same recall as the median at 10 and 20 ppm. The tested same-polarity alternate adducts add zero compatible truths at 10, 20 or 30 ppm. This tests the declared alternatives on these physical acquisitions. It leaves other datasets and ion hypotheses unresolved.

| Guarded selector | z_np | z_other |
| --- | ---: | ---: |
| 10 ppm, nearest | 105 | 234 |
| 10 ppm, top 3 | 133 | 273 |
| 10 ppm, top 5 | 135 | 278 |
| 10 ppm, full window | 136 | 278 |
| 20 ppm, full window | 145 | 283 |
| Formula anywhere in guarded index | 146 | 283 |

The 10 ppm menus average 2.81 and 3.09 formulas. They grow to 5.29 and 5.80 at 20 ppm. The catalogue ceiling therefore remains 71.6% z_np and 53.0% z_other even with perfect mass handling and formula ranking. Prefer a broader formula proposal source and rank diverse hypotheses before expanding structures. The final label-only replay leaves all first-reason and rank counts unchanged.

The original stage and label read used 5.92 CPU-s and 6.05 wall s including library startup. The charge-corrected label read used 3.01 CPU-s and 3.03 wall s. The highest stage sample was .66 GiB anonymous. Both used one CPU and zero GPU. [Bound issuance](../../data/tmp/c3_formula_20261125/diagnosis/stage/stage.json) · [Original read](../../data/tmp/c3_formula_20261125/diagnosis/read/read.json) · [Charge-corrected read](../../data/tmp/c3_formula_20261125/diagnosis/charge-read/read.json)

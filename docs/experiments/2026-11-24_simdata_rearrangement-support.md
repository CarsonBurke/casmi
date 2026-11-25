---
date: 2026-11-24
line: simdata
arm: rearrangement-support
status: completed
result: "Disjoint residual support holds 12.34M ions across 42,172 compact structure/adduct views, median 274, max 1,008, 11 empty; cached in 142 MiB."
topics: forward-model, np-chemistry, likelihood-q, architecture, speed
---

## 2026-11-24: rearrangement-support (simdata)

The fit-only palette has limited measured coverage. The next test builds its exact structure/acquisition-dependent support once for the entire compact fit. This sizes a graph-conditioned residual emission head before GPU admission. Use the theoretical precursor ion for neutral-loss m/z, exact element counts to collapse duplicate charged compositions, and assign any charged composition reached by the present cut/H-shift/water-loss basis to that basis. The learned distribution will share one unit of total mass across the cut and residual components, with a separate learned mixture share and zero residual share where the palette is empty. This keeps raw palette size and the cut-logit normalizer from creating a ranking prior. [Residual coverage](2026-11-24_simdata_residual-formula-palette.md)

**Prediction before the support build.** At least 90% of compact structure/adduct pairs will have nonempty residual support. Expect 90–230 distinct ions at the median and fewer than 600 in the widest view. The palette should be more compact than the existing K3 emission rows, and its candidates are independent of observed peaks and CE.

**Compute.** Estimate 0.16 CPU-h, zero GPU-s, with minimum about 0.08 CPU-h for one pass over distinct structure/adduct pairs and exact reach comparisons against their registered cut records. Forecast peak 1.1 GiB anon and about 0.35 GiB minimum for measured metadata, compact offsets and charged ion arrays. Cap 3 GiB and two CPU threads. This stage reuses existing molecule records and derives no raw graphs.

### 2026-11-24 · geometry result

`24810` packed 12.34M ions in 42,172 physical structure/adduct views bound to 105,668 compact acquisitions. Eleven views have empty support. The median 274, 99th percentile 745 and maximum 1,008 exceed the prediction for width, so the device replay uses the measured maximum with masked entries and reports overflow rather than dropping edges. The 142 MiB pack was built in 32.27 CPU-s with 0.65 GiB sampled peak anon and 1.54 GiB inclusive peak. The formation support uses no observed m/z except the physical precursor cap applied at scoring. [Geometry receipt](../../data/tmp/simdata_20261124/residual-geometry-v1/manifest.json)

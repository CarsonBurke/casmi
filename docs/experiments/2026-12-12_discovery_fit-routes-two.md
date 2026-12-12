---
date: 2026-12-12
line: discovery
arm: fit-routes-two
status: planned
result: unknown
topics: inverse, architecture, speed, formula-adduct
code: scripts/discovery/fit_routes_two*.py, scripts/discovery/fit_routes_table.py
scratch: data/tmp/discovery_fit_routes_two_20261212/
---

## 2026-12-12 · Signed two-boundary observations across candidate formulas on FIT

Search for observed-path-mass, 39283, 39338 and 19548573 found [39283/84](2026-12-12_discovery_observed-path-mass.md), [39338/39](2026-12-12_discovery_observed-yield.md), [39383](2026-12-12_discovery_fit-routes.md), [39395](2026-12-12_discovery_trajectory-ladder-raw.md). Preserving the initial formula mass reduces two-boundary reciprocal rank by .01835 on the 1,438, yet the model makes worse cross-formula errors on heavy historical queries. Train with the same cross-formula competition and carrier selection used at prediction. Here measure the incidence, parity, memory and throughput only. No protected rows, labels, grades, board, training or model selection.

Build on [39027](2026-12-12_discovery_ion-two-cut.md), [39125/36](2026-12-12_discovery_observed-two-channel.md) and the [authenticated staged loader](2026-12-12_discovery_path-load.md). Reuse FIT geometry for exact shared drawings. Read K1 and K2 together on unmatched native graphs, including MolStore suffixes when available and valid. A topology correction disables cached masks on the affected row. Cache event reuse requires the same FIT owner, physical drawing and observation tuples and zero heavy isotope count. Preserve the virtual order under the signed K1 channel, then sum capacities by owner and restore logits to the real menu before the loss. Bind the source and all external digests.

Predict 30–60% reassignments on 70,902×128 real offers and ≥90% nonempty witnesses. Forecast .50–.95 billion events including isotope splits, ≤12 GB persistent projection. Require exact native-vs-cached parity and carrier replay. Predict ≤25 GiB resident on GPU once duplicate coordinates are removed. Treat excess memory, reordering or conditional failures as implementation issues.

CPU-only fixtures before first profile. Two CPUs, 3 GiB cap and 43 s per fixture group (.004 CPU-h and .95 GiB RSS, .5 GiB anonymous vs .001 CPU-h and .4 GiB import and Numba minimum). Representative FIT-only signed profile via cpujob, 4 CPUs, 6 GiB cap, 67 s. Estimate .012 CPU-h, 3.5 GiB mapped RSS and 1.5 GiB anonymous vs .006 CPU-h and .8 GiB anonymous for authenticated sources, traversal and comparison. Forecast .07 CPU-h for physical reorder plus reassignment, 6 GiB host, vs .025 CPU-h mandatory upstream hashing, cross-structure matching and output per 39027 and 39125. Profile and update before major jobs.

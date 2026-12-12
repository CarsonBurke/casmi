---
date: 2026-12-12
line: discovery
arm: observed-physical
status: running
result: unknown
topics: inverse, architecture, kaggle-serving
code: scripts/discovery/observed_physical_{stage,runtime,check,gpu}.py
scratch: data/tmp/discovery_observed_physical_20261212/
---

## 2026-12-12 · Raw deployment without baked candidate lists

Search for observed-physical, observed-bundle, composition-evidence and 38957 found [38813](2026-12-12_discovery_observed-bundle.md), [38957](2026-12-12_discovery_observed-fast.md) and [39054](2026-12-12_discovery_observed-cleavage-products.md). Goal self-contained raw projection of the entire products gate and physically informed order. No shipped query-specific inputs or historical metadata. One fitted paired readout, no mixtures. Exact native sweep as 38813, all 189,301 physical branches, full pre-pruning joint public and graph plus product evidence before K=128. The faster approximate prefix of 38957 rescued an earlier score function. That bound has no coverage for arbitrary additional adjustments. Add a portable reader interface and use a deterministic GPU path. On older architectures use the equivalent torch reference feature constructors and FP32 readout. No external transfer.

Before fresh scoring, independently bind the competition-side verification reference to the signed 38971 products order and 38826 paired model. Reuse all available native graphs from 39026 by physical key and project only newly requested rows. Verification data stays outside the bundle. Predict zero support changes on 51,200 slots, max absolute energy error below 3e−5 and 10,000/10,000 identical top-25 placements. Verify actual strings, ordering and schema, fallback credit always zero on any unsupported input. No outcome data or leaderboard estimate.

CPU profile and closure forecast. File-only staging with reflinks using casmi.disk, authenticated modules, compact lexical closure and selected model state 1 CPU 3G 26s. Expect 3–8 CPU-s .0022 CPU-h, 1.2 GiB RSS .65 anonymous vs 2s .45 imports. Independent signed geometry from 39026 and 38971 via cpujob 2 CPUs 5 GiB 47s, 10–22 CPU-s .0061 CPU-h, 2.1 GiB RSS .95 anonymous vs 38997 graph minimum 6s .7 GiB. Physical reference prices 1 CPU, 3G host 2 GiB VRAM 23s mlq priority 2, expect 5–10 GPU-s / 6–9 CPU-s .0025 CPU-h, 2 GiB RSS / 1.25 anonymous / .25 VRAM, near measured 39054 minimum. CPU physical fixtures 1 CPU 2G 25s, 3–7 CPU-s .002 CPU-h .8 GiB RSS vs import floor 2s .45. Isolated cold Python 3.12 CPU adapter profile on measured spectra and a distributed tile subset, all production imports and physical feature preparation, product likelihood, signed addresses and parity. CPUjob 3 CPUs 5 GiB 106s. Forecast 28–68 CPU-s .0189 CPU-h, RSS 2.8 GiB and 1.7 anonymous vs 11.77s products + graph reads and projected JIT floor 20s / .95 GiB. Size GPU admission from that measurement before fresh competition inference.

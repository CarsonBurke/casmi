---
date: 2026-11-19
line: legacy
arm: d3-same-writer-under-series-retention-and-series-exclusion
status: completed
result: series exclusion costs writer reach: standardized write@512 .099 clean z vs .428 clean z_mate (gap .329, forecast >= .35 missed; raw .495)
topics: generation, dev-panels
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12660 at b2b89c7b
---
### D3 · Same writer under series retention and series exclusion (2026-11-19, completed, CPU)

A step 15000, v3 archived clean split, 512 draws and supplied formula. The shared-cell
comparison weights each cell by the smaller count, with at least five molecules on both
sides. Cells match archived source library, NP-like flag, bag size bin (1, 2–3, 4+) and
heavy atom count bin (<20, 20–34, 35+). This describes selected populations, and source
library remains a proxy for acquisition compatibility.

| Population | Overall n | Supported n (effective n) | Raw write@512 / hit@25 | Standardized write@512 / hit@25 |
|---|---:|---:|---:|---:|
| Clean z | 688 | 548 (280) | .180 / .112 | .099 / .076 |
| Clean z_mate | 625 | 493 (352) | .675 / .635 | .428 / .394 |

Ten cells had common support. The .329 standardized reach gap missed the forecast of
at least .35. It is smaller than the raw .495 gap. Series availability and additional
population differences are both compatible with the result. It supplies no estimate
of the hidden mixture. [Predictions](data/tmp/denovo_20261119/PREDICTIONS.md) ·
[Cells, weights and resources](data/tmp/denovo_20261119/series_reach.json) ·
[Builder](scripts/denovo/series_reach.py). .727 scoped CPU-s, .166 GiB process peak,
.055 GiB anonymous peak, zero GPU.


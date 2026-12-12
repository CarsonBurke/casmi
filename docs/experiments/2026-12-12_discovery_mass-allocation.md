---
date: 2026-12-12
line: discovery
arm: mass-allocation
status: completed
result: "38472. On 18,038 TRAIN owners, adapting the m/z grid reduced cross-role collision probability .001877 to .000825 and increased fine power supported by ≤16 effective FIT owners from 3.24% to 12.50%."
topics: inverse, architecture, training-recipe
code: scripts/discovery/mass_allocation.py, tests/test_discovery_mass_allocation.py
---

## 2026-12-12 · Are the coordinates with receiver power trainable?

Records searches for unseen and rare m/z coordinate effects found no matching measurement of FIT exposure. [38428](2026-12-12_discovery_challenge-live.md) found frozen-model sensitivity to fine mass rounding. The [new grid](2026-12-12_discovery_mass-grid.md) spends its 32,768 bins differently, increasing occupancy and cap pressure [38438](2026-12-12_discovery_mass-spectra.md). A coordinate with no retained FIT owner gets no input-dependent training update in a lookup. Repeated update opportunities from a single owner may favor memorization.

Measure how much of each owner's normalized fine m/z power is on coordinates exposed to zero, one through four, or five through sixteen FIT owners. For each occupied coordinate also report effective support using squared sum of physical input powers across FIT owners divided by sum of squared powers. Compute the chance that an independently chosen FIT owner and receiver owner yield the same lookup index when each draws one entry proportional to its fine channel power. This is one exact dot product of two histograms per grid. It is a measure of repeated coordinate use. Unrelated ions may collide in one bin, and corresponding ions with opposite measurement errors may land on adjacent sides of a grid boundary. No target labels, model outputs or grades are used. Keep only aggregate counts.

Predict <1% of query power on zero-visit entries with either grid, at least 2× lower under FIT-adapted placement. Predict ≥20% decrease in cross-role collision probability and lower power on entries supported by ≤4 fitting owners. Expect raw exposure to overstate effective coverage. Costs for fixture and read via cpujob 1 CPU, 3 GiB cap, 32s each. Estimate fixtures 2–6 CPU-s and .8 GiB RSS vs imports 1.5 CPU-s and .43 GiB. Actual read 4–10 CPU-s (.0028 CPU-h) and 1.7 GiB peak RSS vs .9 GiB and 2.5s for authentication of both projection sets and histogram updates. Aggregate one 4096-owner slice at a time. No GPU.

## 2026-12-12 · 38439 histogram check and shared read

Both fixtures passed in 1.67s with .45 GiB sampled anonymous. To avoid a second read of the full projection arrays, the [paired diagnostic](2026-12-12_discovery_mass-allocation-grade.md) will retain two summary shares per owner in process memory while the histograms are accumulated. It prints this label-free result before opening the grade. Use the combined projection and paired budget documented in that study. No individual summaries retained on disk.

## 2026-12-12 · 38472 allocation

The [histogram](../../scripts/discovery/mass_allocation.py) used the 70,902 FIT owners and 18,038 TRAIN development owners with physical IDs, scan boundaries and scan IDs identical across the two grids. Every owner contributes one unit of fine m/z power after normalization. Effective owner counts use actual unnormalized channel power per coordinate. The ≤4 and ≤16 effective-support rows include unvisited coordinates.

| Quantity | Original | Adaptive |
|---|---:|---:|
| Occupied FIT indices | 23,496 | 32,581 |
| Occupied receiver indices | 20,961 | 31,572 |
| Receiver indices absent from FIT | 416 | 27 |
| Power on absent indices | 0.01042% | 0.00249% |
| Power with 1–4 FIT owners | 0.05470% | 0.03735% |
| Power with 5–16 FIT owners | 0.17982% | 0.22731% |
| Power with ≤4 effective FIT owners | 0.65178% | 1.19442% |
| Power with ≤16 effective FIT owners | 3.23515% | 12.50292% |
| Cross-role collision probability | 0.00187661 | 0.00082546 |

The power on entirely unvisited entries is tiny on both grids. The adaptive grid uses many more entries, with 56.0% lower cross-role collision probability. The expected problem of wholly untrained lookup rows is therefore small on this population. A larger fraction of input power does land on coordinates dominated by a few high-power examples. This is one reason to examine sharing statistical strength between nearby measurements. Owner support does not estimate gradient strength or establish a cause of lost accuracy. The [paired study](2026-12-12_discovery_mass-allocation-grade.md) measures the association with RR@25.

The complete aggregate and paired analysis consumed 4.018 CPU-s, 1.607 GiB peak RSS and 1.012 GiB sampled anonymous. No persistent arrays or additional scores.

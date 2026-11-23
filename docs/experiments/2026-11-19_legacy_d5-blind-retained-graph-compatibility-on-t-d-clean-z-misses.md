---
date: 2026-11-19
line: legacy
arm: d5-blind-retained-graph-compatibility-on-t-d-clean-z-misses
status: legacy
result: hard-mask completion stops: strict support at 40% removal F .195, A .115 vs gate .38 overall/.30 NP; relaxed F .395; implies only +.0035 to +.0142 gross MRR at rank five
topics: generation, editsearch-guided
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16631 at b2b89c7b
---
### D5 · Blind retained-graph compatibility on T-D clean-z misses (2026-11-19)

The same 200 archive misses supplied two blind menus of four parents, selected by
A order or F score. For each parent, remove a connected breadth-first region at
20% or 40% of heavy atoms from either of two deterministic roots. Freeze masks before
examining target graphs. Strict matching requires the retained induced graph to
preserve typed bonds, elements, charges, and the hydrogen count and degree at
non-ports. An atom on the removed region's boundary can change its hydrogen count
and attach to a new piece. Relaxed matching retains elements and induced connectivity
and frees the other constraints. Both labels use a single archived target drawing per
competition key. They measure compatibility with the menu, with no completion model.

| Removed | Parent selector | Strict NP / other | Relaxed NP / other | Strict / relaxed unresolved |
|---:|:---|---:|---:|---:|
| 20% | A | 5 / 3 | 17 / 7 | 0 / 0 |
| 20% | F | 7 / 13 | 15 / 18 | 0 / 1 |
| 40% | A | 12 / 11 | 40 / 27 | 1 / 3 |
| 40% | F | 14 / 25 | 46 / 33 | 0 / 8 |

Each stratum contains 100 queries. Both menus cover 796/796 planned parents per
selector, and one non-NP query has no parent in either. All 6,368 emitted masks
had a usable truth drawing and matched heavy atom count. Unresolved counts exclude
queries with a confirmed hit. Strict support at 40% is .195 for F and .115 for A,
below the forecast and the .38 overall/.30 NP advancement gate. Relaxed F support
is .395 (at most .435 if all unresolved searches succeed). The large relaxation gain
shows retained topological overlap under jointly relaxed constraints. D5 is closed
and hard-mask completion stops. The continuation-value read and fit remain on
hold. The F-selected parent menus preserve more strict support than the A menus
on this panel, mostly on other chemistry.

Reweighting F's strict 40% support by the 157/564 NP-like share among all archive
misses gives .219. At 564/688 old misses and mix24's fourfold-leverage .097–.395
full-pool absence, that implies +.0035 to +.0142 gross MRR at rank five under the
pure clean-z-like response and perfect conversion of compatible misses. Astra
admission and zero displacement are assumptions in this calculation. The earlier
fixed-formula Enveda-180 C3 headroom yields +.0016 to +.0065 over the same absence
range at rank five, before selection. The D5 mask assay covers clean z. Private
population weights remain unidentified.

The scoped run read 1,771 distinct cached graphs and did 129,057 strict and 1,105,759
relaxed candidate trials. It used 5.914 CPU-s with the unit-test-warmed matcher, .407
GiB peak process RSS, .170 GiB peak anonymous scope memory and zero GPU. The strict
embedding, ports, explicit hydrogen and mask tests passed.
[Predictions](data/tmp/partial_graph_20261119/PREDICTIONS.md) ·
[Frozen masks](data/tmp/partial_graph_20261119/masks.parquet) ·
[Mask labels](data/tmp/partial_graph_20261119/compatibility.parquet) ·
[Query rows](data/tmp/partial_graph_20261119/queries.parquet) ·
[Counts and costs](data/tmp/partial_graph_20261119/result.json) ·
[Builder](scripts/denovo/partial_graph.py).


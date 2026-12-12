---
date: 2026-12-12
line: discovery
arm: endpoint-residual
status: planned
result: unknown
topics: inverse, neural-ranker, architecture
code: scripts/discovery/endpoint_residual.py
scratch: data/tmp/discovery_atom_menu_20261212/{endpoint,grounded}_controls/
---

## 2026-12-12: endpoint-residual (discovery)

Search localization residual found no direct earlier test. [41401](2026-12-12_discovery_atom-endpoint.md) showed that aligning molecular sites with matching ions improves raw ranking. Compare application of the difference of logits to two separately normalized updates, whose contrast was already measured in 41401. This time perturb established scores by the new difference alone. The physical terms share information with v13. Removing even accurate global or atom-independent components might reduce duplicate contributions.

Primary .25 × (joint − count) within formula and source at preserved mass. Support, names and ties as in [41285](2026-12-12_discovery_atom-menu.md). Also .25 × (joint − swapped) and (joint − erased) and .25 × (joint − global) as descriptive controls. Separate signed 41394 and 41400 releases, no selection. Expect ~+.001 W1, +.002 historical and +.003 prospective. Report simultaneous family bands over all four contrasts per panel. Diagnostic only. Require positive W1 and confirmation on matched H1/NP500 before considering a sibling launch.

4G host 2 CPUs 39s per pair of tapes, .006 CPU-h 2.5 GiB mapped RSS and 1 GiB anon vs 41401 18s and .97 anon. No GPU work. Reuse sealed tapes and aggregate only.

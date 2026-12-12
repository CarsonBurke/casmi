---
date: 2026-12-12
line: discovery
arm: endpoint-residual
status: completed
result: "Difference alone W1 RR@25 +.00071 [−.00051,.00194] FIT and +.00007 [−.00073,.00088] supplemented. Both raw panels unresolved."
topics: inverse, neural-ranker, architecture
code: scripts/discovery/endpoint_residual.py
scratch: data/tmp/discovery_atom_menu_20261212/{endpoint,grounded}_controls/
---

## 2026-12-12: endpoint-residual (discovery)

Search localization residual found no direct earlier test. [41401](2026-12-12_discovery_atom-endpoint.md) showed that aligning molecular sites with matching ions improves raw ranking. Compare application of the difference of logits to two separately normalized updates, whose contrast was already measured in 41401. This time perturb established scores by the new difference alone. The physical terms share information with v13. Removing even accurate global or atom-independent components might reduce duplicate contributions.

Primary .25 × (joint − count) within formula and source at preserved mass. Support, names and ties as in [41285](2026-12-12_discovery_atom-menu.md). Also .25 × (joint − swapped) and (joint − erased) and .25 × (joint − global) as descriptive controls. Separate signed 41394 and 41400 releases, no selection. Expect ~+.001 W1, +.002 historical and +.003 prospective. Report simultaneous family bands over all four contrasts per panel. Diagnostic only. Require positive W1 and confirmation on matched H1/NP500 before considering a sibling launch.

4G host 2 CPUs 39s per pair of tapes, .006 CPU-h 2.5 GiB mapped RSS and 1 GiB anon vs 41401 18s and .97 anon. No GPU work. Reuse sealed tapes and aggregate only.

### 2026-12-12 · 41402 and 41414

Primary historical/prospective/W1 RR@25 changes at .25 with 41394 +.00068 [−.00500,.00637], −.00066 [−.00463,.00331], +.00071 [−.00051,.00194]. With 41400 +.00129 [−.00408,.00667], +.00055 [−.00389,.00499], +.00007 [−.00073,.00088]. Among secondary comparisons only 41400 joint less global on prospective +.00589 [.00086,.01093] excludes zero within the panel. Neither primary W1 result supports deployment. [41415/16](2026-12-12_discovery_atom-literal-endpoint.md) also unresolved on H1 and NP500. Around 19s, .95 GiB anon, 2.5 GiB RSS per grade, residual.json alongside each set of controls.

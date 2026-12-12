---
date: 2026-12-11
line: discovery
arm: system-shift
status: planned
result: unknown
topics: eval-protocol, prior-shift, generation, instrument-shift
code: scripts/discovery/system_shift.py
---

## 2026-12-11 · Before aggregate comparison

Records search found [37485](2026-12-11_discovery_system-grade.md) with 27 assembly hits on 845 historical decisions, all covered by Direct, and [37178](2026-12-11_discovery_assembly-rank.md) with 84 joint hits on 739 source-excluded decisions. Both are already exposed. The latter reported 24/159 natural, 38/324 deleted and 22/256 controls. What source and acquisition marginals are actually shared, and is the gap confined to a single reported stratum?

Read only the two published aggregate JSON snapshots a735770f and e424b96e. Bind hashes to bytes before parsing. Compare unweighted hit rate and mean reciprocal rank at 25 where supplied. Preserve the separate historical .85/.15 weighted RR and distinguish compact from charged positions. Count source, library and instrument marginals using only reported cell sizes, rank means and explicit hit fields. If hits are withheld use feasible bounds implied by the displayed means and population totals, never individual labels. Check overlap with the published Direct coverage and report only common stratifications that are actually defined identically. No new keys, raw model predictions, individual assignments, policies or data products.

Predict historical owner-average assembly RR remains at least .015 below source-excluded mean RR. Expect little directly comparable source or instrument stratification in the two reports. This can constrain explanations and cannot identify a mechanism from population differences.

CPU only. Tests and aggregate analysis via cpujob 2G, 2 CPUs, no GPU and together below .01 CPU-h. Minimum two short JSON digests and one marginal pass, ~.05 CPU-s and .02 GiB process RSS plus test runner. Predict 1–6 CPU-s combined, <.6 GiB process RSS. No persistent data products.

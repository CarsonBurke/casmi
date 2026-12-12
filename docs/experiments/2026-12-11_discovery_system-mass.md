---
date: 2026-12-11
line: discovery
arm: system-mass
status: running
result: unknown
topics: formula-adduct, prior-shift, dev-panels, retrieval-recall
code: scripts/discovery/system_mass.py
---

## 2026-12-11 · Can a missing precursor window explain the four-ballot transfer?

[Assembly ranking 37178](2026-12-11_discovery_assembly-rank.md) reached 84 of 739 owners. [The locked replay 37485](2026-12-11_discovery_system-grade.md) reached 27 of 845 on a different population. [The far-panel receipt](2026-12-11_discovery_far-panel.md) reports 733 of 739 with an exact neutral mass inside at least one precursor window. [Precursor rescue](2026-12-11_discovery_precursor-rescue.md) found 33 high-error historical controls. [Owner losses](2026-12-11_discovery_upstream-loss.md) measures a different mass window, with a 20 ppm / 4 mDa rule and alternative-ion routes. Keep all these definitions distinct.

Before reading the sealed aggregate tables, predict that errors above 10 ppm on the historical proxy can explain fewer than half the net missing hits even under perfect recovery, and predict most reach within that proxy. Compare mass and polarity groups descriptively. Separate the maximum effect of correcting every possible high-error case from the arithmetic if rankings among genuinely covered cases have equal hit rates in both panels. Check both reported sources and producer code for direct evidence about formula coverage, adduct failures, fragment treatment and polarity. Grades provide only marginal means for many 845 cells. Bound possible hits using each cell's total RR, each hit worth 1/25 to 1, exact overall hits and heads and known member/withheld subtotals where present. Report intervals as deterministic feasible bounds, not confidence intervals. Reproduce only from the two authenticated aggregate dictionaries supplied by scripts.discovery.system_shift. No individual records, raw files, candidate scores, fitting, policy changes or protected panels.

CPU only. One fixture file via cpujob 2G, one CPU, 19s bound. Minimum ~.35 CPU-s / .08 GiB for imports, predict .7–3 CPU-s and .2–.5 GiB RSS. One aggregate read via cpujob 2G, two CPUs, 16s bound. Minimum one hash and JSON pass plus several bounded integer loops (~.04 CPU-s / .03 GiB). Estimate .15–2 CPU-s, .15 GiB RSS. Total below .01 CPU-h. Zero GPU. Retain results only here.

---
date: 2026-12-12
line: discovery
arm: reader-fit-gap
status: running
result: unknown
topics: inverse, neural-ranker, eval-protocol, e180
code: scripts/discovery/reader_fit_gap.py
scratch: data/tmp/discovery_reader_fit_gap_20261212/
---

## 2026-12-12 · How much can the small physical scorer already separate?

Records searches for 40469, FIT menus, underfit, in-sample and 40194 located [four-epoch calibration](2026-12-12_discovery_conditional-innovation.md), [FIT](2026-12-12_discovery_fit-routes.md) and [an earlier E180 model](2026-12-12_discovery_enveda-anchor.md). I found no frozen scalar in-sample replay. Follow the [validation contract](../validation.md). Reissue frozen 40469 scalar in training mode's BF16 arithmetic on all 70,902 real FIT menus. The physical scorer was trained on these labels, the prior uses out-of-fold scores. Seal the 128-slot scores before attaching FIT labels. Contrast retained conditional within-formula tie-aware RR@25, log-loss, and top-one, both pooled and by same-formula multiplicity, with [40515/16](2026-12-12_discovery_observed-conditional-innovation.md) scalar on raw products, especially its 700 exposed Enveda-180. Include zero for missing answers in separate unconditional results. No supplement, reserve, reselection or production regate. Chemistry, sensors, acquisition counts, preselection, prior and hard negatives can differ. A score gap cannot diagnose underfitting alone. Predict FIT .865 conditional within, E180 .90. FIT below .94 and residual ambiguity on both would motivate a capacity test on actual menu competition.

GPU inference one 554-step graph pass, projected 18–27 GPU-s (.009 CPU-h), floor 12s shared verification/upload + 2.1s replay extrapolated from 39826 and 40455. Estimated 22 GiB device vs 20 GiB store and 3.2 GiB RSS vs 1.95 GiB import and staging, 4 GiB host 25 GiB device, 45s guard. Signed CPU read .005 CPU-h vs .0017 for upstream hash checks, 2.5 vs 1.3 GiB RSS, zero GPU. One-file fixtures .0009 CPU-h vs .0005, .6 vs .4 GiB RSS.

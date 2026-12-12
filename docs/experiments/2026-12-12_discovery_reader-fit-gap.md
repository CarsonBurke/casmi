---
date: 2026-12-12
line: discovery
arm: reader-fit-gap
status: completed
result: "40783 and 40784. Frozen scalar 40469 retained within-formula RR@25 .862991 on 65,960 FIT and .907889 on 651 exposed Enveda-180. Top-one .77527 and .84946, NLL .61839 and .45681."
topics: inverse, neural-ranker, eval-protocol, e180
code: scripts/discovery/reader_fit_gap.py
scratch: data/tmp/discovery_reader_fit_gap_20261212/
---

## 2026-12-12 · How much can the small physical scorer already separate?

Records searches for 40469, FIT menus, underfit, in-sample and 40194 located [four-epoch calibration](2026-12-12_discovery_conditional-innovation.md), [FIT](2026-12-12_discovery_fit-routes.md) and [an earlier E180 model](2026-12-12_discovery_enveda-anchor.md). I found no frozen scalar in-sample replay. Follow the [validation contract](../validation.md). Reissue frozen 40469 scalar in training mode's BF16 arithmetic on all 70,902 real FIT menus. The physical scorer was trained on these labels, the prior uses out-of-fold scores. Seal the 128-slot scores before attaching FIT labels. Contrast retained conditional within-formula tie-aware RR@25, log-loss, and top-one, both pooled and by same-formula multiplicity, with [40515/16](2026-12-12_discovery_observed-conditional-innovation.md) scalar on raw products, especially its 700 exposed Enveda-180. Include zero for missing answers in separate unconditional results. No supplement, reserve, reselection or production regate. Chemistry, sensors, acquisition counts, preselection, prior and hard negatives can differ. A score gap cannot diagnose underfitting alone. Predict FIT .865 conditional within, E180 .90. FIT below .94 and residual ambiguity on both would motivate a capacity test on actual menu competition.

GPU inference one 554-step graph pass, projected 18–27 GPU-s (.009 CPU-h), floor 12s shared verification/upload + 2.1s replay extrapolated from 39826 and 40455. Estimated 22 GiB device vs 20 GiB store and 3.2 GiB RSS vs 1.95 GiB import and staging, 4 GiB host 25 GiB device, 45s guard. Signed CPU read .005 CPU-h vs .0017 for upstream hash checks, 2.5 vs 1.3 GiB RSS, zero GPU. One-file fixtures .0009 CPU-h vs .0005, .6 vs .4 GiB RSS.

### 2026-12-12 · Replay and exposure

[40783 score receipt](../../data/tmp/discovery_reader_fit_gap_20261212/receipt.json), [40784 aggregate](../../data/tmp/discovery_reader_fit_gap_20261212/grade.json). 2.52s graph replay plus staging, 20.81 GiB reserved, 31.77 CPU-s and 2.99 GiB RSS. Grading used 20.47 CPU-s and 3.03 GiB RSS including signed upstream reconstructions. [Grader](../../scripts/discovery/reader_fit_gap_grade.py).

| Role | Reached | Within RR, misses zero | Within RR given retained | First | NLL | Conditional RR with >64 same formula |
|---|---:|---:|---:|---:|---:|---:|
| FIT | 65,960/70,902 | .80284 | .86299 | .77527 | .61839 | .85922 |
| Enveda-180 | 651/700 | .84434 | .90789 | .84946 | .45681 | .90596 |
| Prospective including Enveda | 1,233/1,438 | .76228 | .88902 | .82644 | .59943 | .88472 |
| Historical | 519/845 | .46981 | .76491 | .66859 | 1.29508 | .75157 |

Historical here is a raw owner mean, distinct from weighted board scenarios. Large in-sample error after four passes and no obvious pooled FIT advantage support testing capacity. They cannot separate input insufficiency, optimization, prior cross-fitting, collisions or acquisition effects. [Next](2026-12-12_discovery_peak-graph-competition.md).

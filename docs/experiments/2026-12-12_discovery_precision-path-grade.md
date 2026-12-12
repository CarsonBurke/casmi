---
date: 2026-12-12
line: discovery
arm: precision-path-grade
status: running
result: unknown
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/precision_path_grade.py
scratch: data/tmp/discovery_event_grade_20261212/precision_path/
---

## 2026-12-12 · Does adaptive mass calibration help at high observed drift?

Records search precision-path found [40231](2026-12-12_discovery_precision-path.md), [39998/99](2026-12-12_discovery_scan-marks-grade.md), [40007 controls](2026-12-12_discovery_residual-background-grade.md) and the [40153 clipping audit](2026-12-12_discovery_observed-residual-clips.md). Before labels, verify 39996 chemistry and 39963 complete and quality values on both supplied roles against 40007 and 39983 including both offsets. Require identical geometry and first choices. Report numerical shifts and changed top-25 sets.

Grade both panels via [event grade](../../scripts/discovery/event_grade.py), 18,038 supplied and 845 historical at .85 members and .15 masked C3. Primary calibrated−chemistry +.002 supplied and ≥.05 nat historical improvement, [all comparisons](../../scripts/discovery/precision_path_issue.py). Expect larger reduction in NLL vs zeroed above median positive RMS of omitted-anchor predicted displacement among anchors with direct support. Measure same split vs conditioned, chemistry and complete. Report surviving-axis restoration on clipped and intact channels separately. No raw or protected labels.

Control check 2 CPUs 3 GiB 35s, 8–14 CPU-s 1.5 GiB RSS .95 anonymous vs ~11–12s 40148/49. Primary per role 2 CPUs 4 GiB 56s expect 15–24 CPU-s 3.3 GiB RSS 1.4 anonymous vs 40099/40100 ~15 CPU-s 3.14/2.45 RSS 1.31/1.05 anonymous on same family, score and physical reads. Supplement 2 CPUs 5 GiB 58s expect 15–24 CPU-s 3.2 GiB RSS 1.4 anonymous vs 40131/32 ~16/13s, 3.17/2.41 RSS and 1.01/.99 anonymous. Fixtures 2 CPUs 3 GiB 25s ~5–7s .6 anonymous vs 40123. No GPU.

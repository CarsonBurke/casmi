---
date: 2026-11-08
line: legacy
arm: a3-lightgbm-release-run-and-submission
status: legacy
result: A3 LightGBM release scored LB .455 (visible MRR .9777), below forecast ~.49, below W1 .484, above P6 .408; offline judges ranked A3 over W1 (+.0134) but LB order is W1 > A3 > P6, third consecutive overprediction
topics: release, kaggle-serving, eval-protocol
moved_from: ABLATIONS.md line 9014 at b2b89c7b
---
## 2026-11-08: A3 LightGBM release run and submission

Kernel `marvintmb/casmi-a3-lgbm-run-20261108` v1 (overlay `casmi-a3-lgbm-20261108` on `casmi-poe-assets-20261107`,
CASMI_FULL=1) completed in ~3.9 h. Visible-test MRR .9777 / top-1 .960 (n 400), matching the served-row panel's
.9802 (n 399). Submitted as 58151191: **LB .455**, below the forecast (~.49, .46-.52), below W1 (.484) and above
P6 (.408). A separate, undescribed submission 58154022 (not from this workstream) also scored .455. The offline
judges ranked A3 above W1 (+.0134) and P6 above A3; the LB orders W1 > A3 > P6. Third consecutive overprediction:
no offline or visible-test judge is trusted for promotion until the held-out served judge reproduces this order.

Route-free PoE run `marvintmb/casmi-rf-poe-run-20261108` v1: visible MRR .8393 / top-1 .7275 (panel .8390);
submitted 2026-11-09 (LB pending).


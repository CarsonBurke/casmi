---
date: 2026-11-21
line: ranker
arm: the-set-ranker-s-first-read-read
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30958 at b2b89c7b
---
### 2026-11-21 · ranker: the set ranker's first read (n-m1@40 against e-m1@800) · read

The registered read (epoch 40, +2q best-of) is in `read_nm1_vs_em1.json`. n-m1 minus e-m1:

| | Δ | 95% CI |
|---|---|---|
| np·member | −.032 | [−.047, −.017] |
| pub·non | −.013 | [−.033, +.006] |
| e180·non | −.008 | [−.015, +.000] |
| np/C1 (n=40) | −.088 | |
| np/C3 | −.055 | [−.106, −.004] |
| pub/C1 | −.091 | [−.137, −.045] |
| pub/C2 | −.022 | [−.037, −.007] |
| pub/C3 | −.013 | |
| e180/C2 | −.009 | [−.020, +.002] (the guard holds) |
| boardw | −.048 | [−.072, −.028] |

Prediction 1 (members within ±.02, non within ±.04) fails on members and on pub/C1. Prediction 4 (e180·non within ±.01) holds.

**Diagnosis: overfitting, at different speeds per class.**
- Every fold fits its training lists: train RR .94 at epoch 5, 1.000 at epoch 40, loss .006. That is 0.65M parameters on about 2,230 lists, Kish ESS 352.
- The OOF curve (`lab.py curve n-m1`, a diagnostic, not a read) peaks early on the minority classes and late on the bulk:

| epoch | 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| np·non (C3) | .777 | .742 | .691 | .707 |
| pub/C1 | .743 | .715 | .718 | .662 |
| np·member | .876 | .875 | .911 | .915 |
| boardw | .736 | .709 | .727 | .712 |

- At epoch 5, np/C3 (.777) is above e-m1 (.762). So the list learner reads C3 at least as well as the GBDT before it memorises.
- Even the best rung is −.025 on boardw, and choosing it would be selection on dev.
- The fix is capacity and regularisation matched to about 350 effective lists, not a stopping rule. n-row (no attention) and n-m1-noguide come next and separate attention from the learner.

**Cost:** 419 s wall against 620 s predicted. Training runs at about .5 s per epoch per fold (analytic minimum about .2 s). The rest is one ~85 s compile and the host-side encoding, which the host's IO pressure slowed.


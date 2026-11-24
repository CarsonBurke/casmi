---
date: 2026-11-21
line: crosshead
arm: a-peak-x-atom-cross-readout-over-omni-s
status: legacy
result: pre-registration only: peak x atom cross readout X on frozen omni-kin2 core; predicts ranker +x_total np C2 +.008 [-.010,+.030], board mix +.005; context: omni-kin2 intensities carry no np ordering (AUC .511); P(kill) ~.5
topics: omni, neural-ranker, np-chemistry
moved_from: ABLATIONS.md line 30543 at b2b89c7b
---
## 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)

Status: **proposed. Designed, red-teamed (passes with three blocking fixes, all taken), implemented and CPU-tested;
no GPU spent.** Predictions registered here before any GPU.

Arm: X replaces omni-kin2's R. The core is frozen (`--init-omni` ema_2822, `--freeze-core`, `--no-likelihood`).
X is one cross block (width 128, 4 heads) recycled 3 times, in which:
- peak tokens attend within their cell, with mass rotary, cross-CE;
- peak and atom tokens attend each other only through the explanations' attribution.

Training is on kmine lists_r0 with donor-centred matching and the gauge pin, 3 unit epochs, exclude
series-guard-v2 and wfsr-tuebingen-v2. Control C is the same run with a fresh R at width 128.

Context, measured (npchem mlq 22597, bench v3 dev C2): on 113 np queries, omni-kin2's predicted intensities carry no
truth-against-rival ordering (M2 AUC .511 [.46, .56], M1 .502). Re-weighting omni's evidence alone has nothing to
work with on NP.

Registered predictions. Ranker gains are for +x_total against S2o-nbL in omni-full's integration fit (raw,
best-of-spellings, all rows), as means with 80% ranges:

| read | prediction |
|---|---|
| np C2 | +.008 [−.010, +.030] |
| pub C2 | +.006 [−.003, +.015]; >25 count falls by 2 [0, 6] of 30 |
| e180 C2 | +.003 [−.005, +.010] |
| np C3 / pub C3 | +.010 [−.010, +.030] / +.005 [−.005, +.015] |
| board mix | +.005 [−.003, +.013] |
| +x_total − +c_total | +.003 [−.003, +.010] (board mix) |
| +f_hat (donor-bank, query-independent part) | within ±.003 of base (board mix, pooled np+pub C2) |
| +x_minus_f | keeps ≥ 2/3 of +x_total's gain |
| +x_perm | within ±.002 of base on every cell |
| standalone W1 same-formula RR | X − omni-kin2 +.03 [−.01, +.07]; X − C +.015 [−.01, +.04] |
| memo/S1 ratio of X's gain over kin2 | 2 [1, 4] |

The scout's prediction, for the record: np C2 +.02 [0, +.04], e180 unchanged. P(kill) ≈ .5.

Kill (family-bootstrap 90% intervals, not per-cell points). Any one of these ends the arm:
- **No gain.** +x_total's upper ends on the board mix and on pooled np+pub C2 are both under +.005, or neither
  interval excludes 0 while both points are under +.005.
- **Spectrum-free gain.** +f_hat's lower end is above 0, or +x_minus_f keeps under half of the gain.
- **Noise.** +x_perm's interval excludes 0.

Price: about 80 GPU-min (X about 16, C about 10, edge count 3, reads about 30, compiles and final reads), under the
2 GPU-h pre-approval. A 3-epoch step pack costs about 110 GB of disk (deleted after) and about 35 CPU-min.


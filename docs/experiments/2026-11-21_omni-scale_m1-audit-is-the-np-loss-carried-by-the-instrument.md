---
date: 2026-11-21
line: omni-scale
arm: m1-audit-is-the-np-loss-carried-by-the-instrument
status: legacy
result: domain-swap on m1: np C2+C3 top1 diff-in-diff +.039 [-.005,+.087] (bar +.03), pub qtof -.029 [-.059,+.002]; m1 learned a timsTOF label reading kin2 lacks; H at point-estimate strength
topics: omni, domain-token, instrument-shift
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 23203 at b2b89c7b
---
### 2026-11-21 · omni-scale m1 audit: is the np loss carried by the instrument label? · domain-swap read, registered

**Why.** In m1's training spectra, timsTOF is 98.7% Enveda-180 and only 1.2% NP-like. The
NP-like spectra are 58% orbitrap, 35% qtof and 4% timsTOF (`data/tmp/omniscale_20261121/audit/domain.json`).
So for omni "timstof" means e180 chemistry, which is the shortcut inverse2 found in its token
(lead notes, 7050ba2c). omni reads the domain only on candidate-free calibration paths:
- the acquisition's r(x) embedding and per-domain tau, floor and transmission;
- the (domain, mode) mass offsets;
- Q's per-domain offsets;
- the emission gate's ConditionEncoder.

r(x) still shapes per-fragment logits through the kinetics, so a domain can favour some fragmentation
chemistry. On W1, m1 − omni-kin2 top1 follows the domain:
- np timsTOF: np/C2 −.027, np/C3 −.063;
- pub qtof: C2 +.042, C3 +.011;
- pub orbitrap: C2 +.025, C3 −.009.

**Read.** `data/e2s/omni/w1-domswap` is W1 with only `domain_id` changed (`audit/domswap_build.py`):
np-pool timsTOF → qtof (619 spectra) and pub qtof → timsTOF (1,047). Rows, peaks and edges are W1's.
Both networks read it at fp16 in one job:
- omni-m1, ema_2832;
- omni-kin2, ema_2822.

The statistic is a difference in differences: (m1 − base) on the swapped table minus (m1 − base) on
W1. W1's side is the fp16 pair omni-m1-fp16 (job 22706) against omni-kin2-fp16. It is read by
stratum, top1 and RR@25, with a paired query bootstrap.

**Prediction** (P(H) about .25):
- H, the token carries the loss. np/C2+C3 top1 diff-in-diff is at least +.03, and pub/qtof's
  m1 gain shrinks by at least .02 under the timsTOF label.
- not H. Both are within ±.02.

Either way, each model's own swap effect (swapped minus W1, per model) is reported too. It says how much
omni's np reading depends on the label at all.

**Result** (job 22853; `audit/domswap_read.py`, output `domswap.json`; 90% paired query bootstrap). Job: 268 s wall,
host anon peak 3.20 GB (memory.peak 4.80 GB), sharing the card with two or three other jobs: 313-383 W mean over its
window by `gpulog` and 13.2-29.8 GiB card total, so neither power nor VRAM is this job's alone.

| cell | n | metric | m1 − base, W1 | m1 − base, swapped | diff-in-diff | swap effect m1 / base |
|---|---|---|---|---|---|---|
| np/C2+C3 | 208 | top1 | −.058 [−.106, −.014] | −.019 | **+.039 [−.005, +.087]** | +.048 / +.010 |
| | | RR@25 | −.045 [−.079, −.012] | −.028 | +.018 [−.011, +.044] | +.031 / +.014 |
| pub/C2+C3/qtof | 526 | top1 | +.029 [+.002, +.055] | .000 | **−.029 [−.059, +.002]** | −.025 / +.004 |
| | | RR@25 | +.012 [−.007, +.031] | −.004 | −.016 [−.034, +.002] | −.021 / −.005 |
| np/C2 | 113 | top1 | −.027 | −.009 | +.018 [−.044, +.080] | +.035 / +.018 |
| np/C3 | 95 | top1 | −.095 [−.158, −.032] | −.032 | +.063 [.000, +.126] | +.063 / .000 |
| pub/C2/qtof | 334 | top1 | +.036 [+.003, +.066] | +.003 | −.033 [−.072, +.003] | −.024 / +.009 |
| pub/C3/qtof | 188 | top1 | +.011 | −.005 | −.016 [−.064, +.032] | −.027 / −.011 |
| pub/C2/orbitrap (label unchanged) | 401 | top1 | +.025 | +.032 | +.008 [.000, +.018] | +.008 / .000 |
| pub/C3/orbitrap (label unchanged) | 221 | top1 | −.009 | .000 | +.009 [−.005, +.023] | +.005 / −.005 |
| e180/C3 (label unchanged) | 111 | top1 | −.018 | −.018 | .000 | .000 / .000 |

**Reading.**
- Both registered H thresholds are met on the point estimates: np/C2+C3 top1 DiD +.039 (bar +.03), and pub qtof's
  m1 gain shrinks by .029 (bar .02). Neither 90% interval excludes zero on its own, and both upper or lower ends sit
  at about zero.
- The sign is the same in all four swapped cells (np C2, np C3, qtof C2, qtof C3) and on both metrics. The cells whose
  label did not change (orbitrap, e180) move by .009 or less.
- The effect is m1's: m1's own swap effect is +.048 on np and −.025 on qtof, the base's +.010 and +.004. So m1
  learned a reading of the timsTOF label that kin2 does not have. Reading np spectra as qtof recovers two thirds of
  m1's np/C2+C3 top1 loss (−.058 to −.019), and reading pub qtof as timsTOF removes all of its qtof gain.
- Verdict: H, at the strength the registration allowed (point thresholds, joint sign, model-specific). It is not a
  clean bootstrap exclusion. One swap realisation, one checkpoint each.
- Decision, as registered: m2 gets a domain arm (acquisition-matching augmentation or a domain-decorrelated
  calibration path), not only new negatives. The np/C3 loss is mostly, not wholly, the label: −.032 remains under the
  swap.


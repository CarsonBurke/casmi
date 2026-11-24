---
date: 2026-11-20
line: omni-s
arm: build-3-kinetics-per-peak-gate
status: legacy
result: omni-s build 3 (kinetics per-peak gate, job 20810): sel .637 at 6000, -.0211 +-.0078 vs build 2, -.0606 +-.0094 vs kinetics; NLL fell to .62/peak while ranking worsened; reverted
topics: omni, forward-model
parent: 2026-11-15: omni emission as a marked Poisson process, build 1 (agent omni-s; jobs 20789, 20791, 20792; `runs/omni/ladder/emission-{poisson,kinetics}-9k/`; predictions `runs/omni/ladder/emission-poisson.bench.predictions.json`, `emission-9k.predictions.json`; scratch `data/tmp/poisson_20261115/`)
moved_from: ABLATIONS.md line 13322 at b2b89c7b
---
### Build 3: kinetics' per-peak gate (job 20810; `runs/omni/ladder/emission-poisson-gate-9k/`, predictions beside it; reverted)

Build 2 plus kinetics' own candidate-free gate (ConditionEncoder and PeakNoise at noise_dim 64, ffn 2):
log(g lambda_noise + (1 - g) sum ion) per peak.
- **Predicted:** sel .685-.71; the truth's explained share up and the window's down.
- **Measured:**
  - The run stopped at step 7100 on the trainer's GPU-idle watchdog; its last read is at 6000. Total 580 s; median
    step 40.3 ms.
  - sel at 3000 / 6000 was .605 / .637.
  - Paired against build 2 at 6000: -.0211 +- .0078, with e180 -.0426 +- .0115 and other +.0004 +- .0106.
  - Paired against kinetics at 6000: -.0606 +- .0094.
  - The NLL fell to .62 per peak (reference .99).
  - The explained share rose for every row kind, the window's most (.39 to .52).
- **Reading:** the NLL trains g to call fragment-like peaks ions, whatever the candidate. That raises every
  candidate's explained share and narrows their differences, so the likelihood improves while the ranking worsens.
  Inside the Poisson model the gate's odds multiply the model's own noise-against-ion odds, so this weighting has
  nothing to anchor it. The prediction failed in direction, not just in size, and the gate was removed.


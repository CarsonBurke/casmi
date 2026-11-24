---
date: 2026-11-20
line: omni-s
arm: poisson-emission-where-it-stands
status: completed
result: Poisson emission after three builds ranks .036 below kinetics at equal steps and wall; step 1.27x slower (38.8 vs 30.6 ms); not default, code kept at build 2
topics: omni, forward-model
parent: 2026-11-15: omni emission as a marked Poisson process, build 1 (agent omni-s; jobs 20789, 20791, 20792; `runs/omni/ladder/emission-{poisson,kinetics}-9k/`; predictions `runs/omni/ladder/emission-poisson.bench.predictions.json`, `emission-9k.predictions.json`; scratch `data/tmp/poisson_20261115/`)
moved_from: ABLATIONS.md line 13340 at b2b89c7b
---
### Poisson emission: where it stands

- After three builds it ranks .036 below kinetics at equal steps and equal wall time.
- Its step is 1.27x slower (38.8 against 30.6 ms).
- Neither the count calibration nor the gate explains the gap, and the per-query loss has no locus. What remains
  different from kinetics is the intensity model: kinetics renormalises the detected shares against the peaks'
  intensity shares, while Poisson uses logistic marks around 0.5 log p + beta.
- The code stays at build 2 (`--emission poisson`); it is not the default.


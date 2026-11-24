---
date: 2026-11-20
line: omni-s
arm: build-2-a-formation-probability
status: legacy
result: omni-s build 2 (Poisson formation probability, job 20795): sel 3000/6000/9000 .632/.658/.667; vs build 1 +.0073 +-.0076 (unresolved), vs kinetics -.0362 +-.0090; pi fit .63-.89, count was never miscalibrated
topics: omni, forward-model
parent: 2026-11-15: omni emission as a marked Poisson process, build 1 (agent omni-s; jobs 20789, 20791, 20792; `runs/omni/ladder/emission-{poisson,kinetics}-9k/`; predictions `runs/omni/ladder/emission-poisson.bench.predictions.json`, `emission-9k.predictions.json`; scratch `data/tmp/poisson_20261115/`)
moved_from: ABLATIONS.md line 13301 at b2b89c7b
---
### Build 2: a formation probability (job 20795; `runs/omni/ladder/emission-poisson-form-9k/`, predictions beside it)

Each sub-item forms with probability pi per (domain, cut), so P = pi sigmoid(...). Predicted: pi fits to .15-.35,
comp falls below 1 and sel rises by .01-.03.
- **Measured:**
  - pi fit .63-.89, and comp barely moved (2.69 at 9000).
  - sel at 3000 / 6000 / 9000 was .632 / .658 / .667.
  - Paired against build 1 at 9000: +.0073 +- .0076, not resolved.
  - Paired against kinetics at 9000: -.0362 +- .0090 (e180 -.0326, other -.0399).
  - Equal wall time, Poisson at 9000 (417 s of steps) against kinetics at 9000 (317 s): the same -.036.
  - The median step was 38.8 ms. The total was 720 s against build 1's 561 s, while another casmi job held the GPU.
- **Reading:** pi near .8 and comp unchanged mean the count was never miscalibrated. Per spectrum, comp is about .8
  per observed peak, consistent with the explained shares. The build 1 reading came from treating a per-query sum as
  a per-spectrum quantity.
- **Where the loss is:** per query (`data/tmp/poisson_20261115/where.py`), the loss is spread over every quartile of
  window size, the truth's explained share and the truth's comp. 27 % of queries rank worse and 19 % better; no slice
  carries it.
- **Next:** the one input kinetics has and Poisson lacks is the candidate-free per-peak gate (ConditionEncoder and
  PeakNoise). It sees each peak's context, which neither the peak's m/z nor its mark carries. Build 3 weighs each
  peak's noise and ions by it: log(g lambda_noise + (1 - g) sum ion).


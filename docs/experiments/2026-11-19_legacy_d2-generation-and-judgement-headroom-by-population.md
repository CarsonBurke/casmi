---
date: 2026-11-19
line: legacy
arm: d2-generation-and-judgement-headroom-by-population
status: completed
result: headroom bounds: new keys possible at fixed formula clean z 564/688, e180 C3 absent 29/353; perfect fixed-formula generation at rank five +.0525 headline clean-z-like, +.00526 e180-like
topics: generation, c3-absent-truth
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12633 at b2b89c7b
---
### D2 · Generation and judgement headroom by population (2026-11-19, completed, CPU)

D0 availability labels, retained writer keys and issued metric-key RR@25, with no new scoring.
No baseline loss is charged in these upper bounds. Generation credit uses only previously
un-emitted keys. The fixed-formula bound applies to the observed archive formula convention.

| Population | New keys possible at fixed formula | With formula search | Reached keys below 25 | Judgement RR headroom on reached keys |
|---|---:|---:|---:|---:|
| Clean z, known formula | 564/688 (.820) | .820 | 10/688 (.015) | .095 |
| Clean z NP-like, known formula | 157/171 (.918) | .918 | 0/171 | .039 |
| Public C3, W1-pool absent | 56/136 (.412) | .515 | 14/136 (.103) | .326 |
| Enveda-180 C3, W1-pool absent | 29/353 (.082) | .122 | 42/353 (.119) | .489 |
| NP-ex C3, W1-pool absent | 0/1 | .000 | 0/1 | .500 |

Public mismatched-formula misses were 14, one fewer than predicted. At assumed absent
share .32, perfect fixed-formula generation and rank-five credit would yield at most
+.0525 headline on clean-z-like or +.00526 on Enveda-180-like opportunities. The equivalent
rank-one bounds are +.2623 and +.0263. If a generator and judge capture equal fractions of
their respective headroom, compare both at rank one and the two-cell crossover is .360
clean-z-like among absent queries. It is .873 if the generator reaches rank five and the
judge is still compared to its rank-one ceiling. Both are sensitivity calculations.

[Predictions and costs](data/tmp/denovo_20261119/PREDICTIONS.md) ·
[Scenario grid and resource receipt](data/tmp/denovo_20261119/headroom.json) ·
[Builder](scripts/denovo/headroom.py). .148 scoped CPU-s, .064 GiB process peak, .025 GiB
anonymous peak, zero GPU.


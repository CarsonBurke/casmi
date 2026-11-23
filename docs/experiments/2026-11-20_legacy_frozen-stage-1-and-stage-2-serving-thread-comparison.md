---
date: 2026-11-20
line: legacy
arm: frozen-stage-1-and-stage-2-serving-thread-comparison
status: legacy
result: three frozen LightGBM passes on 40 queries, bit-identical at 1/6/8 threads: total prediction wall 71.98 s -> 14.54 s at 6 threads (13.22 at 8); six threads beat the warm writer launcher
topics: speed, kaggle-serving, ranker-gbdt
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18786 at b2b89c7b
---
### Frozen stage-1 and stage-2 serving thread comparison

Extend the one-versus-six base measurement to all three frozen LightGBM
passes on the same 40 queries. Use archived inverse scores, analog hits,
guided seeds, forward scores and peak dumps from the completed catalogue
control. Reconstruct the two full-pool ranker inputs using the frozen
feature/merge path and run the tiny readout on CPU for the stage-2 input.
Require exact input rosters and bit-identical fold means for 1, 6 and 8
native booster threads on each pinned matrix. Keep matrix preparation
and model loading in separate wall/CPU totals. CPU readout rounding may
differ from the former GPU readout. It is shared by all Stage-2 thread
arms and is outside the booster timer. This profiles serving thread counts
on the local CPU.

The work floor is 1.81B, 1.92B and .06B tree evaluations per thread
setting, with the original tree paths and feature reductions. The
matrix floor is the frozen model's dense feature matrix at each stage,
plus five fold score vectors. Predict 265–390 CPU-s, 115–220 wall-s,
2.5–6 GiB sampled anon and zero GPU under the eight-core scope. Run
the arms one at a time, cap at 245 s and reuse the archived evidence.

22102 halted before either booster ran on the base-roster identity gate.
Reuse the prior exact-drawing key reconciliation for the released library
alias, and keep the original cost cap. The repair only admits a one-to-one
match on query, SMILES and formula, then requires the archived key order.

Job 22104 passed on the frozen 40-query control. The base and guided
candidate rosters, original guided reference drawings, 20,000
forward shortlist keys and final ranking keys all matched the archive.
Every fold-mean bit matched at 1, 6 and 8 native prediction threads.

| LightGBM pass | Rows | 1 thread wall-s | 6 threads wall-s | 8 threads wall-s | Booster load and matrix wall-s |
|---|---:|---:|---:|---:|---:|
| Stage 1 | 604,024 | 31.81 | 6.64 | 5.24 | .46 |
| Guided stage 1 | 640,566 | 38.54 | 7.48 | 7.66 | .43 |
| Stage 2 | 20,000 | 1.63 | .42 | .32 | .05 |
| Total | | 71.98 | 14.54 | 13.22 | .95 |

Prediction charged 71.88, 74.18 and 86.07 CPU-s in those three
thread arms. Going from six to eight threads saved 1.32 s of prediction
wall across the three passes, while guided prediction alone used
12.03 more CPU-s and took .18 s longer in that arm. The whole job
took 141.82 wall-s and 312.12 scoped CPU-s with 5.82 GiB peak sampled
anon and 4.23 GiB main process peak RSS. The other workload was
catalogue staging on separate affinity cores. The stage-2 readout used
the shared archived peak layout on CPU. No GPU was leased and no run
modified the frozen scorer. At six threads the three boosters together
use less wall time than the qualified warm writer launcher on this host.
[Ranker timing receipt](data/tmp/pipefast_20261120/serving-rankers.json) · [Driver](data/tmp/pipefast_20261120/profile_serving_rankers.py)


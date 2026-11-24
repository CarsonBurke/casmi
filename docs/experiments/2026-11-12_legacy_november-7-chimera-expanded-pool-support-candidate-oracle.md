---
date: 2026-11-12
line: legacy
arm: november-7-chimera-expanded-pool-support-candidate-oracle
status: legacy
result: chimera expanded pool raises all-C3 metric-key recall .554 -> .784 (e180/C3 111 -> 311 of 464, pub/C3 429 -> 491); candidate-oracle ceiling +.0391 headline [.0288,.0505], +.0190 LB; support ceiling, not achieved MRR
topics: generation, c3-absent-truth
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7660 at b2b89c7b
---
### November 7: chimera expanded-pool support — candidate oracle only

Default evaluator preparation completed in 23.801112 s: the original 1,371,319-row prefix is
unchanged and the expanded table has 1,514,713 rows. This prepares the earlier no-readout
capability; its four fits remain unrun. Its support geometry also applies before readout
rebuilding, which changes features rather than candidate identities.

| scope | queries | old metric-key reach | expanded reach | newly reached | new rows | mean / median new rows |
|---|---:|---:|---:|---:|---:|---:|
| pub/C3 | 585 | 429 | 491 | 62 | 68,887 | 117.755556 / 95 |
| np/C3 | 97 | 95 | 96 | 1 | 9,062 | 93.422680 / 70 |
| e180/C3 | 464 | 111 | 311 | 200 | 65,445 | 141.045259 / 123 |
| all C3 | 1146 | 635 | 898 | 263 | 143,394 | 125.125654 / 105 |

All-C3 metric-key recall rises .554101→.783595. The weighted candidate-oracle ceiling rises
headline .876684→.915734, delta +.039050 [.028811, .050470]; LB .937784→.956803,
delta +.019019 [.014032, .024581], paired 2,000-draw 90% intervals. This oracle puts any
present truth first; these are available-support ceilings, not achieved MRR increments.
The generation policy is conditional on the declared C3 class and cannot establish deployment
performance or a useful ranker after adding rivals. Source: `data/tmp/refactor_20261106/chimera_stage2/preparation.json`
and its support table/bindings. Exact default preparation command is recorded in
`bundles/chimera_merge_prepare/` under the run directory.

Calibration preparation also completed in 1.033035 s: 96 hash-selected rows across 24 queries,
143,394 new rows, zero excluded zero-SD queries; normalization and prospective thresholds match
the declared envelope. Source: `data/tmp/refactor_20261106/chimera_readout/calibration/prepare.json`.
This is selection/preparation evidence; GPU LL/density compatibility remains unmeasured.


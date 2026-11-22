---
date: 2026-11-19
line: legacy
arm: line-2c-t1-does-exact-fragment-evidence-decide-the-series
status: legacy
result: killed: exact fragment evidence decides only .041 of single-site alternatives (tied .32, misled .61); median recoverable 0 nats vs kill line 2.5; constraint-guided completion closed
topics: generation, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11158 at b2b89c7b
---
### Line 2c T1: does exact fragment evidence decide the series-absent writer's worst atom positions? (2026-11-19, agent basin, CPU; `data/tmp/aligned_20261116/predictions.md`, "Line 2c T1" and its outcome; `data/tmp/basin_20261119/t1/`)
- Setup:
  - Clean z (688): A's 3 worst teacher-forced tokens per truth; 1,284 atom positions hold .585 of those nats.
  - Each position gets every formula-preserving single-site alternative: element transposition with H repair, or relocation of a non-ring branch. That gives 39,255 distinct structures, and the rest of the molecule stays as the truth.
  - E = the share of F-packed peak weight explained by the structure's own fdata items within 10 ppm. No model is read.
  - Tautomers of the truth are excluded by metric key.
- Result:
  - decided .041, tied .32, misled (an alternative explains more) .61, no alternative .03. At 5 ppm, decided is .036.
  - Median recoverable R = 0 nats (mean .23), against the kill line of 2.5 and a prediction of 1 [0, 3]: so KILL.
  - Picking by E finds the truth .108 of the time, against chance .045.
- Reading:
  - With the rest of the molecule correct, fragment formulas almost never single out one local atom choice.
  - Constraint-guided completion is closed, and with it Line 2's mechanisms on the series-free population.
  - Holder-anchored generation is not covered (macro audit F4). That fragment evidence alone cannot choose among holder edits there either is an inference.
- Same day, CPU:
  - Prior-floored decoding (truth side, T = 1, on A's rows): median log q(truth) gains at most +2.0 nats (a = .15), against a predicted +6-8. The formula-only prior is itself poor at those tokens.
  - c2's np-ex gain does not rise with the truth's nearest c2-training neighbour (+.063 / +.080 / +.071 / +.028 by band). The nearest-neighbour cause of the low LB transfer is refuted (cf. macro audit F1).


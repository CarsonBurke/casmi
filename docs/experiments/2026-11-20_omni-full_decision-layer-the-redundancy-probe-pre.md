---
date: 2026-11-20
line: omni-full
arm: decision-layer-the-redundancy-probe-pre
status: legacy
result: pre-registration only: redundancy probe (nz gate, w failure-weighted) predicting Ge -.002 to +.005 on S2o-lm; records shuffle control +.029 vs real gate +.001 at C3 .198; closure in omni-full_regime-aware-decision-layer-closed
topics: decision-layer-2q, omni
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25470 at b2b89c7b
---
### 2026-11-20 · omni-full: decision layer · the redundancy probe · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, folds and rows as above. Registered after reading S2o-lm's Ge, class and shuffle arms; stage2_q's not yet read.

**Why.**
- "Gn" was mis-specified. Smoothing the true kind toward uniform never leans a query the wrong way, so it is a class oracle at the gate's confidence, not a noise-matched gate. It is renamed `class` and reads +.059 on S2o-lm at .198.
- The noise-matched control is `shuffle`: Gv2's posteriors permuted among queries of the same true kind and fold. It keeps the gate's confusion and drops its per-query information.
- On S2o-lm at .198, shuffle reads +.029 against Ge's +.001. With the same confusion, the real gate is worth .028 less: its errors fall on the queries where the readout is already wrong.
- That shuffle permuted within kind and fold across pools, and gate quality differs by pool (log loss e180 .16, pub .67). So the probe uses the tighter shuffle, within kind, bench cell and fold, and its v2-shuffle supersedes the +.029.
- Reading: the gate re-reads the readout's own summaries (z gaps, kind masses, margins, top kind; the channels the readout already prices). The limit is that gate error and readout error are correlated, not the gate's accuracy.

**Arms** (on S2o-lm and stage2_q; same rows, folds, g cross-fitting and stand-in population):
- nz: Gv2's summaries with every feature derived from the readout's scores removed (z gaps, kind masses, margins, top kind). It keeps channel maxima and gaps, kind counts and query shape.
- w: Gv2's summaries, with the gate trained weighting each query by (1 - base RR), so its accuracy is spent where the base fails. Base RR is out of fold.

**Predictions** (mix delta at .198, paired 95% interval):
- nz: gate log loss .53-.58. Ge on S2o-lm -.002 to +.005. The channels determine z, so most of the correlation survives.
- w: gate log loss worse than Gv2's by .01-.05. Ge on S2o-lm +.000 to +.008; C1 still negative.
- Neither reaches half of shuffle (+.015).

**Decision rule.**
- If either arm's interval on S2o-lm excludes 0, it replaces Gv2 in the layer.
- If neither moves Ge by more than .003, the dev evidence carries no query-level regime information the readout has not used. The regime line then needs new evidence, not a new gate.


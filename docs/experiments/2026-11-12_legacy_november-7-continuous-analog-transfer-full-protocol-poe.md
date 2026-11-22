---
date: 2026-11-12
line: legacy
arm: november-7-continuous-analog-transfer-full-protocol-poe
status: legacy
result: analog_add full protocol: headline +.0004 [-.0043,+.0049], LB -.00001 [-.0059,+.0056]; no resolved fused gain from continuous analog transfer
topics: analogs, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7309 at b2b89c7b
---
### November 7: continuous analog transfer — full-protocol PoE

`analog_add_full` completed all five folds: headline .595020 versus .594619; LB mix .668725
versus .668738. Same frozen-list, expected-tie RR@25 and paired bootstrap contract as the gate
comparisons; the extra contains ana_fwd_ll, ana_fwd_shift_diff and ana_frag_cov on every row.

| readout | analog add/full delta [90% CI] |
|---|---:|
| headline | +0.000401 [-0.004270, +0.004855] |
| LB mix | -0.000013 [-0.005911, +0.005570] |
| np/C1 | +0.022250 [+0.000000, +0.050000] |
| np/C2 | +0.000287 [-0.002100, +0.002963] |
| np/C3 | -0.004013 [-0.012874, +0.003565] |
| pub/C1 | -0.002590 [-0.012024, +0.005896] |
| pub/C2 | -0.003783 [-0.012813, +0.004051] |
| pub/C3 | +0.004200 [-0.000195, +0.008964] |

Exact command:

```bash
uv run python -m casmi.studies.poe --resume --smooth 0.03 \
  --out data/tmp/refactor_20261106 --tag analog_add_full \
  --extra data/tmp/refactor_20261106/analog_forward_extra.parquet
```

Elapsed fit/readout 490.455524 s, excluding extra validation, upstream feature generation and
queue waiting. Artifacts: `data/tmp/refactor_20261106/analog_add_full_paired.json` and its
OOF array/log, with exact source/input/reference bindings. The lower pair tie rate did not
produce a resolved fused gain in this full-protocol contrast: the LB point is effectively flat,
and both mixture intervals span zero. The route-free arm is pending; no promotion decision
is made from one protocol. This constrains the implemented continuous-transfer recipe on the
fixed shortlist, including its one-cut candidate verification and redundant LL/shift-difference
relative readouts. It does not test richer fragment alignment or a learned analog-conditioned
forward model. Intervals remain conditional and unadjusted for program-level selection.


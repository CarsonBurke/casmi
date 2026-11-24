---
date: 2026-11-12
line: legacy
arm: november-7-gate-profile-poe-results-completed-contrasts
status: legacy
result: gate_add: route-free +.0048 [+.0006,+.0090] headline, LB +.0060 [+.0012,+.0112]; full +.0026 [-.0014,+.0067]; gate-free replacement negative in both protocols (full -.0041, route-free -.0040); add family advances
topics: decision-layer-2q, forward-model
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7225 at b2b89c7b
---
### November 7: gate-profile PoE results — completed contrasts

Status: partial program results. Four complete five-fold OOF arms are available; no partial-fit
scores enter this table. These use the centered/neutral-imputed, complete-key gate exports,
the frozen A3 shortlist and the two original references. Values are arm-minus-matched-reference
expected-tie RR@25, with paired 2,000-draw, cell-stratified 90% intervals. Headline and LB mixture
retain the original 78/22 annotation-clearing mixture. Cell counts, including absent truths, are
np/C1 40, np/C2 113, np/C3 97, pub/C1 136, pub/C2 778 and pub/C3 585. These differ from the
truth-present standalone counts above; e180 has zero headline weight.

| readout | add/full | add/route-free | swap/route-free | gate-free/full |
|---|---:|---:|---:|---:|
| headline | +0.002638 [-0.001372, +0.006716] | +0.004761 [+0.000599, +0.009045] | +0.002437 [-0.002483, +0.007294] | -0.004139 [-0.009792, +0.001366] |
| LB mix | +0.002373 [-0.002586, +0.007287] | +0.006026 [+0.001223, +0.011240] | +0.002949 [-0.002990, +0.008892] | -0.002581 [-0.008826, +0.003334] |
| np/C1 | +0.027757 [+0.004396, +0.056313] | +0.006321 [+0.000131, +0.014624] | +0.001729 [+0.000131, +0.003903] | +0.009704 [-0.025542, +0.044955] |
| np/C2 | +0.000327 [-0.015149, +0.015955] | +0.007323 [-0.022322, +0.043729] | +0.005361 [-0.024243, +0.041868] | +0.002145 [-0.017742, +0.021387] |
| np/C3 | -0.005001 [-0.012204, +0.001144] | -0.007921 [-0.019097, +0.000872] | -0.007278 [-0.017221, +0.000741] | -0.018190 [-0.038878, +0.001586] |
| pub/C1 | -0.016830 [-0.034024, -0.001026] | -0.004180 [-0.017699, +0.007834] | -0.003300 [-0.017675, +0.009566] | -0.017293 [-0.038376, +0.002608] |
| pub/C2 | +0.001113 [-0.005201, +0.007344] | +0.009238 [+0.001702, +0.017933] | +0.004727 [-0.005068, +0.014878] | -0.000372 [-0.007753, +0.007063] |
| pub/C3 | +0.008171 [+0.002919, +0.013596] | +0.006609 [+0.001369, +0.012425] | +0.006030 [+0.000960, +0.012114] | -0.003184 [-0.010326, +0.003566] |

Full-reference headline/LB values are .594619/.668738; route-free reference values are
.553608/.647796. Complete measurements and exact input/source/reference hashes are
`data/tmp/refactor_20261106/{gate_add_full,gate_add_route_free,gate_swap_route_free,gate_free_full}_paired.json`.
The wrapper saves actual child commands there. Reproduction uses the common command below,
substituting the table's tag, extra and drop arguments; all runs go through mlq with at most
two memory-heavy jobs and a 15-minute per-attempt limit.

```bash
uv run python -m casmi.studies.poe --resume --smooth 0.03 \
  --out data/tmp/refactor_20261106 --tag TAG --extra EXTRA [--drop PREFIX ...]
```

| tag | extra basename | drop prefixes | elapsed seconds |
|---|---|---|---:|
| gate_add_full | fwd_gate_profile.parquet | none | 668.678331 |
| gate_add_route_free | fwd_gate_profile.parquet | generated guided edit_kind guided_kind seed_ n_routes | 782.518007 |
| gate_swap_route_free | fwd_gate_profile.parquet | fwd_ll fwd_explained generated guided edit_kind guided_kind seed_ n_routes | 507.563821 |
| gate_free_full | fwd_gate_free.parquet | fwd_ll fwd_explained fwd_readout | 567.592919 |

Extras are under the same output directory. Elapsed time is the `refactor_program` fit/readout
timer, which starts after extra-table validation; it excludes feature generation, queue waiting,
and earlier canceled/failed attempts. This clarifies the earlier shorthand “including validation.”
The replacement runs use the cached-HVP implementation; its source hashes differ from the add
runs and remain recorded in each paired JSON. The cache changes reuse within an optimizer
iteration, with unchanged score/gradient/HVP arithmetic; the recorded parity checks constrain
that implementation change rather than supplying new performance evidence.

Observed versus predicted: the profile adds a small increment under the route-free protocol,
so complete redundancy with the existing readout is not supported by this contrast. The full
protocol still includes zero in both mixture intervals; gains are uneven across cells and np/C3
point estimates decrease. The add family meets the frozen exploratory synthesis gate (positive
headline and LB points in both protocols, positive route-free LB lower bound). It advances to
the combined test, with no full-chain adoption. `swap` retains the residual and fwd_readout;
it cannot establish removal of learned gate information. The actual gate-free full arm has
negative mixture points with intervals spanning zero; its route-free companion and the full
swap remain pending, so neither replacement is promoted. Intervals condition on the frozen
models/pools/folds and do not correct for repeated arm selection or the historical guided-pool
dependency. A final all-family synthesis waits for the remaining complete arms.

The gate-free route-free companion then completed: headline .549571 versus .553608 and
LB mix .644293 versus .647796. Paired deltas, using the same protocol and populations:

| readout | gate-free/route-free delta [90% CI] |
|---|---:|
| headline | -0.004037 [-0.014014, +0.004473] |
| LB mix | -0.003504 [-0.015960, +0.007198] |
| np/C1 | +0.007073 [-0.020652, +0.035480] |
| np/C2 | +0.017518 [-0.009335, +0.053385] |
| np/C3 | -0.015352 [-0.031395, -0.002462] |
| pub/C1 | -0.009043 [-0.027441, +0.007485] |
| pub/C2 | -0.004605 [-0.023666, +0.012580] |
| pub/C3 | -0.000104 [-0.009734, +0.010388] |

Command: the shared PoE command above with `--tag gate_free_route_free`, extra
`data/tmp/refactor_20261106/fwd_gate_free.parquet`, and
`--drop fwd_ll fwd_explained fwd_readout generated guided edit_kind guided_kind seed_ n_routes`.
Elapsed fit/readout 448.425772 s; exact bindings and unrounded results:
`data/tmp/refactor_20261106/gate_free_route_free_paired.json`. Both gate-free protocols now have
negative headline/LB point estimates, and this recipe fails the promotion gate. The intervals
leave small average gains unresolved, but supply no basis to replace the learned forward scores.
The route-free np/C3 loss is an additional cell-level observation, without multiplicity correction.
This revises the preceding pending status; the residual-bearing full swap remains pending.


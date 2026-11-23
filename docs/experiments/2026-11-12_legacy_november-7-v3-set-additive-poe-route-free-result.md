---
date: 2026-11-12
line: legacy
arm: november-7-v3-set-additive-poe-route-free-result
status: legacy
result: v3_add: route-free +.0111 [+.0032,+.0188] headline, LB +.0110 [+.0016,+.0200]; full +.0018 [-.0060,+.0091]; qualifies the family under the frozen rule but no resolved full-protocol gain
topics: forward-model, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7688 at b2b89c7b
---
### November 7: v3_set additive PoE — route-free result

`v3_add_route_free` completed five converged folds: headline .564717 versus .553608 and
LB mix .658776 versus .647796. The full-protocol companion is still running. Same frozen-list,
expected-tie and paired 2,000-draw 90% interval contract:

| readout | v3 ensemble/route-free delta [90% CI] |
|---|---:|
| headline | +0.011109 [+0.003160, +0.018796] |
| LB mix | +0.010980 [+0.001564, +0.019962] |
| np/C1 | +0.003323 [-0.001980, +0.012073] |
| np/C2 | +0.009854 [-0.001503, +0.025543] |
| np/C3 | +0.001298 [-0.012251, +0.013493] |
| pub/C1 | +0.012803 [+0.002660, +0.022968] |
| pub/C2 | +0.011821 [-0.003555, +0.026238] |
| pub/C3 | +0.017755 [+0.004672, +0.032563] |

Command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
with `--tag v3_add_route_free --extra data/tmp/refactor_20261106/v3_set_extra.parquet
--drop generated guided edit_kind guided_kind seed_ n_routes`. Fit/readout elapsed 402.475567 s;
queue-attempt wall 404.565 s, under mixed host load. This is not a performance-speedup contrast.
All five fits converged, maximum reported gradient 9.965e-9. Source:
`data/tmp/refactor_20261106/v3_add_route_free_paired.json`, its OOF/log and resume receipts.

The ensemble adds route-free evidence despite the v3 likelihood's worse standalone RR. That
supports complementary ordering for this checkpoint/scorer recipe on the fixed lists, not a
claim that v3 alone improves ranking or that attention is the isolated cause. Both mixture
intervals are positive before program-level selection adjustment. Family qualification and
the ordered synthesis decision await the complete full-protocol companion; producer-calibration
and historical pool-dependency limitations remain separate.

The full-protocol v3 ensemble companion then completed five converged folds: headline .596435
versus .594619, LB mix .669628 versus .668738.

| readout | v3 ensemble/full delta [90% CI] |
|---|---:|
| headline | +0.001816 [-0.005954, +0.009122] |
| LB mix | +0.000890 [-0.009174, +0.010562] |
| np/C1 | +0.002725 [-0.026000, +0.028908] |
| np/C2 | +0.007301 [-0.008804, +0.026126] |
| np/C3 | +0.003920 [-0.003767, +0.013919] |
| pub/C1 | +0.003452 [-0.013904, +0.020075] |
| pub/C2 | -0.001333 [-0.017747, +0.013258] |
| pub/C3 | +0.004820 [-0.001401, +0.011014] |

Command: the same shared `.03 --resume` PoE command and output directory, with
`--tag v3_add_full --extra data/tmp/refactor_20261106/v3_set_extra.parquet` and no drops.
Fit/readout timer 510.461837 s, queue-attempt wall 512.115 s; maximum fold gradient 1.48346e-8.
All cells and exact bindings: `data/tmp/refactor_20261106/v3_add_full_paired.json`.
Mixed-load wall times do not establish a speedup.

Both protocols are now complete. V3_add meets the frozen numerical synthesis criterion:
positive headline/LB points in both and a positive route-free LB lower bound. Under the ordered
variant rule, it is the preferred v3 family arm; later swap contrasts do not replace it merely
by obtaining a larger point estimate. The full-protocol intervals remain wide and include zero,
so qualification for the exploratory combination is not a resolved full-protocol improvement
or a deployment adoption. Gate_add and v3_add are the currently qualifying families; the
selected combination and independently declared all-feature interaction still need their own
complete paired evaluations. All selected-result uncertainty remains conditional/unadjusted.

For the currently qualified families, the selected synthesis is the already queued `v3_gate`
pair, adding v3_set_extra plus the gate profile while retaining the original forward scores.
Scaled CSLS is still pending and would enter the final set if it qualifies under the fixed
literal→scaled order. `all_features` remains the separate
exploratory interaction, not the selected evidence set; literal CSLS and analog did not qualify.
At the user's subsequent request to protect the meta workloads, no further queue-priority
promotions are permitted. Pending CASMI jobs were audited/restored to priority 0, with standalone
heavy CPU max-parallel-runs=2 and exclusive GPU bundles=1; none was active at that audit.
Earlier priority/backfill episodes above are historical operations, not the current policy.


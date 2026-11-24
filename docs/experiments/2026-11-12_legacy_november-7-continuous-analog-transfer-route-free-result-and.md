---
date: 2026-11-12
line: legacy
arm: november-7-continuous-analog-transfer-route-free-result-and
status: legacy
result: analog_add route-free: headline -.0034 [-.0117,+.0030], LB -.0057 [-.0165,+.0024]; analog recipe unpromoted under both protocols; chimera inverse producer ran 139,089 rows in 62 s
topics: analogs, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7522 at b2b89c7b
---
### November 7: continuous analog transfer — route-free result and decision

`analog_add_route_free` completed all five folds: headline .550161 versus .553608, LB mix
.642135 versus .647796. Same frozen-list, expected-tie RR@25 and paired 2,000-draw contract:

| readout | analog add/route-free delta [90% CI] |
|---|---:|
| headline | -0.003447 [-0.011713, +0.002966] |
| LB mix | -0.005662 [-0.016476, +0.002417] |
| np/C1 | -0.006946 [-0.026736, +0.005790] |
| np/C2 | -0.000421 [-0.001432, +0.000412] |
| np/C3 | -0.005210 [-0.012326, -0.000029] |
| pub/C1 | -0.000564 [-0.001956, +0.000811] |
| pub/C2 | -0.009418 [-0.028257, +0.003840] |
| pub/C3 | +0.008012 [+0.000035, +0.017309] |

Command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
with `--tag analog_add_route_free --extra data/tmp/refactor_20261106/analog_forward_extra.parquet
--drop generated guided edit_kind guided_kind seed_ n_routes`. Fit/readout elapsed 346.997513 s;
full precision and bindings: `data/tmp/refactor_20261106/analog_add_route_free_paired.json`.
The timer excludes validation/generation/waiting, as for earlier arms.

Decision: this analog recipe is unpromoted. Full-protocol LB was effectively flat; route-free
headline/LB points are negative, with wide intervals spanning zero. Reduced ties on identical
pairs did not establish improved fused ranking under either protocol. Pub/C3 and np/C3 move
in opposite directions in the route-free point estimates; their near-zero interval endpoints
are unadjusted cell observations. LL-minus-query-constant shift_diff remains redundant on valid
rows; no extra LL-only arm is scheduled because the requested family fails the synthesis gate.
That control remains unmeasured, and richer transfer/alignment models remain outside this contrast.

Chimera inverse producer completed: `uv run python -m casmi.studies.chimera_scores inverse
--workers 8`, compiled torch.bfloat16, 139,089 rows / 1,135 queries in 61.814089 module seconds.
Producer receipt: `data/tmp/refactor_20261106/chimera_stage2/inverse_00of01.json`; actual command:
`bundles/v3_5_6_7_analog/gpu_003_chimera_inverse.command.json` under the run directory.
The six inverse score columns passed the finite/non-null consumer check. Forward scoring and
the separate historical/current calibration remain pending; this producer completion is no
generator-ranking result.


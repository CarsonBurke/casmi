---
date: 2026-11-12
line: legacy
arm: november-7-literal-csls-offsets-both-poe-protocols-complete
status: legacy
result: literal CSLS offsets add nothing: full headline -.00005 [-.0029,+.0040], route-free +.0025 [-.0018,+.0074]; unpromoted
topics: decision-layer-2q, neural-ranker
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7344 at b2b89c7b
---
### November 7: literal CSLS offsets — both PoE protocols complete

The prescribed cosine-offset extra (inv_csls_all, inv_csls_top32, neg_hub_top32) completed both
five-fold contrasts. Full headline/LB: .594574/.669972 against .594619/.668738; route-free:
.556098/.650444 against .553608/.647796. Same frozen-list metric and paired bootstrap contract:

| readout | literal CSLS/full delta [90% CI] | literal CSLS/route-free delta [90% CI] |
|---|---:|---:|
| headline | -0.000045 [-0.002865, +0.004027] | +0.002490 [-0.001757, +0.007356] |
| LB mix | +0.001234 [-0.002244, +0.006582] | +0.002648 [-0.002943, +0.008964] |
| np/C1 | -0.001494 [-0.005006, +0.000524] | +0.004679 [-0.000393, +0.011252] |
| np/C2 | -0.003998 [-0.011764, +0.000513] | +0.000976 [-0.000099, +0.002804] |
| np/C3 | -0.001034 [-0.003349, +0.001570] | +0.002029 [-0.001394, +0.006509] |
| pub/C1 | -0.003754 [-0.011654, +0.002700] | -0.003596 [-0.013016, +0.003495] |
| pub/C2 | +0.004405 [-0.001786, +0.012485] | +0.003620 [-0.005983, +0.013709] |
| pub/C3 | -0.005260 [-0.009557, -0.001713] | +0.002179 [-0.001888, +0.007161] |

Shared command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
with `--extra data/tmp/refactor_20261106/csls_extra.parquet`; full uses `--tag csls_add_full`
and no drops, route-free uses `--tag csls_add_route_free` and
`--drop generated guided edit_kind guided_kind seed_ n_routes`. Actual fit/readout elapsed:
445.026310 s full, 343.227490 s route-free. Extras, source/reference hashes, commands and complete
precision: `data/tmp/refactor_20261106/csls_add_{full,route_free}_paired.json`. Timers exclude
extra validation, feature generation and queue waiting.

Decision: literal CSLS is unpromoted under the frozen rule. Full headline is effectively flat
(slightly negative point), and the route-free LB lower bound is below zero. The data do not
resolve an average incremental effect of this recipe; the full pub/C3 loss is a cell-level
observation before multiplicity correction. The literal correction barely changed the measured
training-proximity tilt in the standalone assay above, while the scale-consistent diagnostic
changed it more. Those scaled fusion controls remain pending, so these results do not settle
the hubness hypothesis or justify retiring that separate contrast. All intervals retain the
fixed-pool and repeated-selection limitations of the program.


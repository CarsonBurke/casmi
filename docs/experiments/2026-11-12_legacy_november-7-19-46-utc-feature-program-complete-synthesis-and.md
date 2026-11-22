---
date: 2026-11-12
line: legacy
arm: november-7-19-46-utc-feature-program-complete-synthesis-and
status: legacy
result: 22-arm feature program complete: v3_gate full -.0007 [-.0080,+.0062] headline (route-free +.0123 [+.0041,+.0202]) fails full-protocol rule; scaled CSLS +.0010, all_features -.0022; chimera LL compatibility failed; keep original PoE baseline
topics: decision-layer-2q, forward-model
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7854 at b2b89c7b
---
### November 7, 19:46 UTC: feature program complete; synthesis and calibration decision

All 22 prescribed feature arms have complete five-fold OOF outputs. The seven final comparisons
use the same frozen A3 rows/folds, expected-tie RR@25, 78/22 annotation clearing and original
matched references. The durable [results JSON](docs/history/refactor-poe-results-2026-11-06.json)
contains all 22 absolute readouts, headline/LB and all six cell deltas/CIs, exact child commands,
feature/source/reference bindings and scope. Values below are paired 2,000-draw 90% intervals;
they remain conditional and unadjusted for program-level selection.


**Scaled CSLS.**

| readout | csls_scaled_full | csls_scaled_route_free |
|---|---:|---:|
| headline | +0.001003 [-0.002257, +0.005157] | +0.003200 [-0.001816, +0.008498] |
| LB mix | +0.002597 [-0.001321, +0.007819] | +0.004357 [-0.002009, +0.011419] |
| np/C1 | -0.000676 [-0.004384, +0.002095] | +0.005563 [+0.000000, +0.012410] |
| np/C2 | +0.002425 [-0.001670, +0.008023] | +0.019192 [+0.000389, +0.053443] |
| np/C3 | +0.001420 [-0.002571, +0.006685] | +0.001260 [-0.005162, +0.007317] |
| pub/C1 | +0.000154 [-0.007451, +0.006489] | -0.004519 [-0.013774, +0.002398] |
| pub/C2 | +0.005618 [-0.001095, +0.013922] | +0.006432 [-0.004374, +0.018268] |
| pub/C3 | -0.006622 [-0.012984, -0.001205] | -0.000864 [-0.005041, +0.003671] |


**V3 swap without any original forward score.**

| readout | v3_swap_all_route_free |
|---|---:|
| headline | -0.020460 [-0.037029, -0.003656] |
| LB mix | -0.017434 [-0.038111, +0.004791] |
| np/C1 | -0.025776 [-0.059428, +0.004333] |
| np/C2 | -0.017211 [-0.040005, +0.003562] |
| np/C3 | -0.064436 [-0.096904, -0.033295] |
| pub/C1 | +0.011273 [-0.010870, +0.034320] |
| pub/C2 | -0.016833 [-0.050943, +0.018923] |
| pub/C3 | -0.009755 [-0.023713, +0.005804] |


**Selected gate + v3 synthesis.**

| readout | v3_gate_full | v3_gate_route_free |
|---|---:|---:|
| headline | -0.000660 [-0.008025, +0.006238] | +0.012275 [+0.004110, +0.020153] |
| LB mix | -0.001833 [-0.011245, +0.007048] | +0.011402 [+0.001911, +0.020516] |
| np/C1 | +0.015308 [-0.000070, +0.035315] | +0.013138 [+0.003201, +0.024549] |
| np/C2 | -0.002163 [-0.024758, +0.019829] | +0.026387 [+0.001171, +0.064015] |
| np/C3 | -0.006125 [-0.018947, +0.005013] | -0.000305 [-0.014818, +0.012753] |
| pub/C1 | -0.012860 [-0.031721, +0.005597] | +0.013803 [-0.000476, +0.028165] |
| pub/C2 | -0.004348 [-0.019857, +0.009326] | +0.008900 [-0.006323, +0.023533] |
| pub/C3 | +0.007925 [+0.001719, +0.014229] | +0.023711 [+0.010470, +0.038324] |


**All-feature interaction.**

| readout | all_features_full | all_features_route_free |
|---|---:|---:|
| headline | -0.002241 [-0.010576, +0.005968] | +0.007673 [-0.001651, +0.016812] |
| LB mix | -0.003722 [-0.014229, +0.006611] | +0.007017 [-0.004079, +0.017930] |
| np/C1 | +0.017125 [-0.017125, +0.054125] | -0.006684 [-0.041625, +0.024716] |
| np/C2 | +0.002713 [-0.016830, +0.022949] | +0.025081 [-0.000560, +0.062668] |
| np/C3 | -0.008723 [-0.023468, +0.004483] | -0.011558 [-0.030013, +0.003311] |
| pub/C1 | -0.006784 [-0.023963, +0.010684] | +0.007984 [-0.009564, +0.023816] |
| pub/C2 | -0.008858 [-0.026500, +0.006041] | +0.007408 [-0.010261, +0.024061] |
| pub/C3 | +0.007946 [-0.000186, +0.016254] | +0.022672 [+0.009721, +0.037300] |


**Commands and completed-invocation runtime.** Each uses
`uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
plus `--tag` equal to the table name, the listed extras under that directory, and the listed
`--drop` prefixes (none when blank). Actual absolute argv and hashes remain in each paired JSON.

| tag | extra basenames | drop prefixes | elapsed seconds |
|---|---|---|---:|
| csls_scaled_full | csls_scaled_extra.parquet | none | 306.587351 |
| csls_scaled_route_free | csls_scaled_extra.parquet | generated guided edit_kind guided_kind seed_ n_routes | 148.205827 |
| v3_swap_all_route_free | v3_set_only.parquet | fwd_ll fwd_explained fwd_readout generated guided edit_kind guided_kind seed_ n_routes | 331.214328 |
| v3_gate_full | v3_set_extra.parquet, fwd_gate_profile.parquet | none | 648.434545 |
| v3_gate_route_free | v3_set_extra.parquet, fwd_gate_profile.parquet | generated guided edit_kind guided_kind seed_ n_routes | 323.077092 |
| all_features_full | fwd_gate_profile.parquet, csls_extra.parquet, v3_set_extra.parquet, analog_forward_extra.parquet | none | 481.349003 |
| all_features_route_free | fwd_gate_profile.parquet, csls_extra.parquet, v3_set_extra.parquet, analog_forward_extra.parquet | generated guided edit_kind guided_kind seed_ n_routes | 413.019372 |

All seven bind the post-Polars-guard PoE source 1431b199. Across all 22 arms, completed-wrapper
timers sum to 9230.287799 s, largest 782.518007 s. This sum is neither total
program compute nor end-to-end wall time. Extra validation, imports/startup, upstream generation,
waiting and other attempts are excluded. In particular, CSLS scaled route-free stopped after
two converged folds: job 18155 consumed 112.043 s (exit 143), resumed 18298 consumed 151.195 s,
263.238 s across attempts; final wrapper 148.205827 s restored folds 0/1 rather than fitting five
new folds. Nested bundle/module/child timers overlap and must not be summed indiscriminately.
The earlier failed 900 s monolithic v3 attempt and 986.738249 s successful shard wrappers remain
separate costs. No measured Polars/model speedup, full-program compute total, peak-RSS saving or
exact T4 counterfactual time is inferred from these measurements.


**Selection and decision.** Gate_add and v3_add separately met the frozen local qualification
rule. Their selected combination was the already declared v3_gate pair, not a search over
combinations. The combination scores full headline .593959 / LB .666905 versus .594619 /
.668738: both full-protocol point deltas are negative, with wide intervals. Route-free scores
.565884 / .659199 versus .553608 / .647796, with positive headline and LB intervals. The joint
fusion therefore fails the full-protocol promotion rule: keep the original full PoE baseline
unchanged. Individual qualification did not imply a qualifying combination or deployment gain.
Scaled CSLS also fails the route-free LB lower-bound gate, so it adds no family to synthesis.
All_features is negative in full points and uncertain route-free; retire that recipe as tested.
V3_swap_all now has negative points in both protocols; it is not a replacement. These decisions
concern the tested recipes, not broad rejection of hubness correction, measured analogs, or
fragment-set modeling. No post-hoc largest-delta variant replaces the ordered selection.


**Chimera compatibility failed; ranking remains unmeasured.** The current compiled-BF16 dump
was valid: 143,490 supported rows, 28,056,968 peak pairs, 73.584721 module seconds (82.953930 child
wall). The comparison took 7.272038 child-wall seconds and failed the unchanged f9 LL envelope
on 96 old rows /24 queries. Pearson .999997051 passed .99999, but normalized raw-LL median
.001996614 exceeded .001 and p95 .015294120 exceeded .01; maximum .026746100 passed .05.
Absolute LL median/max were .003923535/.070157960. Physical support matched exactly, but density
bit agreement was .410782993, 10,440/20,792 values exceeded the declared density warning, and
one of 144 candidate pair orders strictly reversed. High correlation did not constitute a pass;
heads were correctly skipped and no generated-candidate ranking MRR is available.


The subsequently measured archived-W1 reference-only probe 18322 also failed, rather than
validating recovery: 96 supported rows, 34.441769 module seconds /41.242 job-wall seconds.
Pearson .999971333 missed .99999; normalized median/p95/max .007819751/.054608679/.070196745
all exceeded .001/.01/.05. Support still matched; density bit agreement .378991920 with 12,309
warning values and one strict reversal in 144 pairs. Both failure artifacts are immutable and
thresholds are not relaxed. The cause remains unidentified; this is not an established model-
semantics explanation or a generator-quality verdict. A matched current-producer ALL-C3
evidence/readout control+treatment is under assessment, not performed here.


Primary evidence: `data/tmp/refactor_20261106/chimera_readout/{dump.json,calibration/comparison.json}`
and `chimera_readout_legacy_probe/{dump.json,calibration/comparison.json}` under the same run
directory; the durable results JSON preserves both pooled/tail/support/order summaries and
artifact hashes. Full legacy expansion and heads did not run after the failed reference probe.
The mixed-current/archived boundary also limits pure architectural attribution of v3 comparisons;
their fixed-list OOF recipe effects remain measurements, not isolated attention effects.


At the 19:46 UTC status snapshot, queue was unpaused and empty, with zero active jobs. That is
a dated observation; the later recovery probe is recorded above. All further work stays default
priority/exclusive leases/<=15 min, with no overlap into other workloads. Only the feature branch
and its synthesis are complete: Phase 1 C3 compatibility/ranking remains open. Phase 2/3 has not
started and stays gated on C3 completion plus final Phase 1 synthesis. No model/source/queue
changes were made by this documentation update.


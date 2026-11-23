---
date: 2026-11-12
line: legacy
arm: november-7-iteration-2-completed-matched-c3-compact-matrix
status: legacy
result: matched C3 restored-readout vs control: headline +.0154 [+.0081,+.0239] full, pub/C3 +.0718 [+.0465,+.0987], LB +.0061; equal-score ensemble +.0059 full / +.0100 route-free headline; compact recipe no gain over same-ridge control
topics: generation, decision-layer-2q, c3-absent-truth
parent: Weight-first checkpoint reading, 2026-11-07
moved_from: ABLATIONS.md line 8510 at b2b89c7b
---
### November 7, Iteration 2: completed matched C3, compact matrix and score ensembles

**Restored-readout matched bootstrap is complete.** The final `stage2_readout_report.json`
and `iteration2_conditional_report.json` under `data/tmp/refactor_20261106/chimera_stage2/`
bind all eight MAIN fits, both original references and both failed calibration reports.
The following is restored treatment minus restored control, with paired 2,000-draw 90% CIs,
original five folds/weights, expected-tie RR@25 and 78/22 NP clearing across all 2,749 queries.

| readout | restored/full, matched | restored/route-free, matched |
|---|---:|---:|
| headline | +0.015408 [+0.008081, +0.023865] | +0.012996 [+0.004087, +0.022753] |
| LB mix | +0.006109 [+0.000649, +0.011965] | +0.005255 [-0.001042, +0.011645] |
| np/C1 | -0.007625 [-0.033552, +0.017167] | -0.022167 [-0.048477, -0.002440] |
| np/C2 | -0.001210 [-0.007214, +0.006256] | -0.007687 [-0.016872, -0.001668] |
| np/C3 | -0.003322 [-0.023422, +0.017387] | -0.018104 [-0.043280, +0.005048] |
| pub/C1 | -0.004240 [-0.009867, -0.000415] | -0.002066 [-0.014401, +0.009963] |
| pub/C2 | -0.001741 [-0.007545, +0.003946] | +0.001437 [-0.004912, +0.008325] |
| pub/C3 | +0.071819 [+0.046514, +0.098679] | +0.069700 [+0.038051, +0.103363] |

The restored full interval is positive for headline and LB; the route-free headline interval is
positive while LB spans zero. The final report confirms the earlier original-reference tables
and no-readout result; it does not turn this into a pure generator effect. Generation targets
known C3 queries, the policy was chosen on an overlapping reach screen, seed/pool/ranker
construction is not fully nested, and matched readout controls do not remove new-only neural-
producer drift. Both f9 failures remain failures under the explicit continuation waiver.
All intervals condition on selected fitted arms; no deployable class router/all-query policy
or fresh independent outer holdout is tested.

Restored weighted headline contributions separate recovered support from other changes:

| cohort | n | full contribution | route-free contribution |
|---|---:|---:|---:|
| C3_newly_reached | 263 | +0.017853131 | +0.020209549 |
| C3_old_truth_present | 635 | -0.000723614 | -0.005739936 |
| C3_still_absent | 248 | +0.000000000 | +0.000000000 |

The new-support cohort includes 200 zero-headline-weight e180 queries and only 63 positive-
weight np/pub queries; its raw unweighted MRR/rescue count is not a leaderboard readout. Old-
truth-present C3 contributes negative headline points in both protocols. Changes outside C3
also occur through refitting. Saved per-query/cohort accounting is descriptive, not a causal
partition of chemistry versus scorer/refit effects. Heads/preparation/eight fit timers above
remain charged; this final bootstrap report does not introduce another model fit.

**All ten compact/ridge fits are complete.** The remaining four arms are below versus the
mandatory frozen reference at default ridge. The second table compares each to its same-ridge
no-extra control, isolating the fitted feature-recipe contrast within that ridge.

| readout | compact/full/.001 | compact/route-free/.001 | compact/full/.003 | compact/route-free/.003 |
|---|---:|---:|---:|---:|
| headline | +0.002010 [-0.004952, +0.008564] | +0.006470 [-0.001702, +0.014168] | -0.001517 [-0.012318, +0.009298] | +0.004934 [-0.002905, +0.012283] |
| LB mix | +0.003481 [-0.005487, +0.011957] | +0.008804 [-0.000213, +0.016933] | +0.003245 [-0.008862, +0.016799] | +0.008445 [-0.000394, +0.016691] |
| np/C1 | +0.020349 [+0.003327, +0.044184] | +0.011467 [+0.002744, +0.021429] | +0.023692 [+0.004636, +0.048190] | +0.011583 [+0.002750, +0.021505] |
| np/C2 | +0.019207 [+0.006123, +0.037590] | +0.029802 [+0.004401, +0.067355] | +0.019066 [+0.001993, +0.041456] | +0.032470 [+0.007219, +0.070001] |
| np/C3 | -0.011166 [-0.023129, +0.000819] | -0.017121 [-0.043038, +0.005336] | -0.036923 [-0.075893, -0.005174] | -0.017246 [-0.043185, +0.005237] |
| pub/C1 | -0.006500 [-0.025663, +0.011413] | +0.020873 [+0.010711, +0.032121] | -0.010610 [-0.031745, +0.008939] | +0.014223 [+0.002008, +0.027454] |
| pub/C2 | +0.003549 [-0.011218, +0.016518] | +0.008473 [-0.005858, +0.021971] | +0.007647 [-0.011683, +0.028958] | +0.010459 [-0.003970, +0.024258] |
| pub/C3 | +0.002493 [-0.002550, +0.008028] | +0.008673 [-0.005359, +0.024414] | -0.003604 [-0.009850, +0.002549] | +0.000921 [-0.010909, +0.012816] |

Same-ridge compact minus no-extra control:

| readout | compact/full/.001 | compact/route-free/.001 | compact/full/.003 | compact/route-free/.003 |
|---|---:|---:|---:|---:|
| headline | +0.002414 [-0.005359, +0.009753] | +0.001358 [-0.006862, +0.009175] | +0.002094 [-0.007567, +0.012810] | +0.003740 [-0.003590, +0.010564] |
| LB mix | +0.001189 [-0.008214, +0.009815] | +0.000962 [-0.007748, +0.009381] | +0.000237 [-0.012192, +0.014094] | +0.002669 [-0.006178, +0.010747] |
| np/C1 | +0.016224 [+0.002700, +0.036247] | +0.002706 [+0.000000, +0.006494] | +0.017233 [+0.001127, +0.037987] | +0.002058 [+0.000116, +0.005275] |
| np/C2 | +0.006239 [-0.002548, +0.018830] | +0.007829 [-0.003816, +0.023086] | +0.004679 [-0.007303, +0.018610] | +0.004127 [-0.009014, +0.020434] |
| np/C3 | -0.000746 [-0.019802, +0.018969] | -0.016427 [-0.041372, +0.004414] | -0.003548 [-0.016886, +0.008580] | +0.003524 [-0.008326, +0.014790] |
| pub/C1 | +0.000342 [-0.011063, +0.010955] | +0.012027 [+0.004087, +0.021085] | +0.006628 [-0.003461, +0.016093] | +0.004138 [-0.000771, +0.009801] |
| pub/C2 | -0.002958 [-0.018160, +0.010792] | -0.001964 [-0.016807, +0.011756] | -0.006210 [-0.025877, +0.015709] | +0.001064 [-0.013618, +0.014409] |
| pub/C3 | +0.009558 [+0.002008, +0.018321] | +0.013238 [-0.000966, +0.029272] | +0.013358 [+0.002658, +0.025968] | +0.008952 [-0.003348, +0.021255] |

Every same-ridge headline/LB interval spans zero. The compact recipe therefore has no resolved
increment over these stronger-ridge controls; the route-free .001 baseline gain cannot be
credited to compact features. Positive or negative cell contrasts do not establish a global
collinearity cause. The measured geometry and old-coordinate attribution above limit that
hypothesis; numerical convergence is not evidence of generalization.

Commands remain `casmi.studies.compact_poe fit --out data/tmp/refactor_20261106 --arm compact`
with protocol/ridge per tag; actual child argv in each `_attempts.jsonl` uses `poe --resume
--smooth .03 --ridge ... --extra compact_ortho_extra.parquet` and six route-prefix drops for
route-free. Added completed PoE-subprocess timers, excluding paired readout/binding/queue cost:

| tag | PoE subprocess s |
|---|---:|
| compact_full_r0.001 | 165.356795 |
| compact_route_free_r0.001 | 127.269363 |
| compact_full_r0.003 | 133.957441 |
| compact_route_free_r0.003 | 99.677007 |

All 50 folds converged, max reported gradient 1.61e-08.
The ten recorded PoE-subprocess portions sum 1628.264748 s; this is neither end-to-end wall
nor total experiment cost. No compact recipe is promoted from this controlled matrix.

**The equal candidate-score ensembles are measured.** Actual directory is
`data/tmp/refactor_iter2_20261107/score_replay/`, not the earlier planned MAIN path. All ten
individual replays pass exact saved-OOF RR equality before publication. Each protocol blends
base/gate_add/v3_add/v3_swap/csls_scaled candidate as-is and cleared scores at .2 each, then
reranks and applies clearing; it never averages reciprocal ranks. Original fold bindings and
all 1,371,319 rows are retained. `ensemble_{full,route_free}.json` reports:

| readout | equal-score/full | equal-score/route-free |
|---|---:|---:|
| headline | +0.005928 [+0.001377, +0.010757] | +0.010027 [+0.004924, +0.015332] |
| LB mix | +0.006713 [+0.000771, +0.012981] | +0.010084 [+0.003917, +0.016479] |
| np/C1 | +0.016183 [+0.002750, +0.035433] | +0.005538 [+0.000931, +0.011969] |
| np/C2 | +0.009727 [-0.002073, +0.024869] | +0.010638 [-0.001646, +0.026984] |
| np/C3 | +0.003141 [-0.001790, +0.009737] | +0.004353 [-0.002756, +0.011146] |
| pub/C1 | +0.000640 [-0.008431, +0.009230] | +0.007328 [+0.002482, +0.013275] |
| pub/C2 | +0.007043 [-0.003121, +0.016649] | +0.011329 [+0.000743, +0.021825] |
| pub/C3 | +0.003699 [+0.000242, +0.007619] | +0.013402 [+0.004927, +0.023163] |

The full headline/LB points are .600547474/.675450806 and route-free .563635241/.657880310.
Both paired headline/LB intervals are positive. This supports retaining the specified equal-
score ensemble as a research candidate, with selection-conditional intervals and inherited
pool/provenance limits; it does not establish a deployed pipeline or validate reusing a
full-protocol recipe as route-free. No weight search or post-hoc component pruning is implied.
Replay/ensemble JSONs have no complete fresh-fit or total end-to-end runtime field, so no such
cost or speedup is asserted; the original component fit costs remain separately recorded.

**Cohort admission and implementation scope.** Corrected probe admission 18383 is complete:
`data/tmp/refactor_20261106/sigreg_probe_v2/{plan,cohort_admission}.json` binds the original
isomer-evaluation spectrum IDs exactly (SHA256
5c5a4ed695fcd586f7beb7ba6fbf3182bfeed9f12c4570e27f1a2490bf96e640), with 263,236 training
owners/509,527 selected examples and 1,914,339 eligible spectra. Identity-equivalent decoy
removal excludes 882 rows; resulting usable validation is 880 owners/2,981 spectra, 86,776
candidate pairs, six queries without decoys and 2,691 mismatch pairs. The admission asserts
all validation/mismatch molecules usable. These are checked eligibility changes, not evidence
of improved ranking or an unchanged final evaluation population.

The v4 A–D owner cohort differs: complete positive-plus-three usable identity-safe hard groups
retain 260,552 of 263,236 eligible owners, excluding 2,684 without three rivals. All A–D share
that restricted NLL cohort; restriction is not unique to D or a budget-induced owner drop.
The proposed two owner-passes use this 260,552-owner population and remain unfrozen until packing/
cost qualification. Current roster/exclusions still do not establish legacy parent blindness.
Five trainer compile calls now explicitly request fullgraph=True; eight trainer CPU tests
passed, while actual v4 GPU training qualification remains pending at this entry.

The gate diagnostic's measured within-formula correlation near .75 is not a 25% causal variance
attribution. If Pearson, squared correlation .5625 describes a linear projection; rank
correlation does not supply a variance decomposition. Candidate-dependent gate distortion
remains a hypothesis distinguished by the measured recipe contrasts, not that arithmetic.


**Completed CUDA and spectrum-cache prerequisites; effectiveness still pending.** Read-only
queue receipts show 18383, 18401 and 18403 succeeded. Job 18401 ran
`uv run pytest -q tests/test_inverse_fp_regularization.py tests/test_sigreg_infonce.py -m gpu`
inside the declared 28G/no-swap scope: four GPU tests passed, 36 deselected, in 62.06 s
(attempt 14695). The two test families each cover FP and GraphTower paths: compiled BF16,
captured sparse-dropout/FP-AdamW behavior and actual raw-API/SIGReg CUDA-graph RNG replay.
This qualifies the tested execution/default-off contracts, not four trained models or ranking
effectiveness. Job 18403 ran `casmi.studies.sigreg_infonce_probe extract-spec --workers 4 --out
data/tmp/refactor_20261106/sigreg_probe_v2 --session-minutes 11`, 501 batches. Receipt
`sigreg_probe_v2/spec_features.json` is complete: 512,508 rows by 384 raw projection-input
features, native BF16 encoder values exactly stored as float32, extraction timer 33.888278 s,
SHA256 1ee70c7c69bc2223546b0c80d6db8f0ab02ceb018649cf77345002190bf56640. This clock is cache
extraction, not a complete four-condition training/evaluation budget. Molecule raw-feature
extraction, head adaptation and val/held-hard/mismatch effectiveness are not completed by these
receipts. No capacity-recovery or regularization-efficacy claim follows.

**Serving integration is separate from scientific selection.**
`data/tmp/poe_release_20261107/integration_status.json` binds the new Stage-2 runtime/exporter
`casmi.poe`, gate-free density cache in forward prediction, streamed five-head forward readout,
optional guided/PoE versus LightGBM submit backend and explicit builder/kernel assets.
Pure integration checks passed 177 tests/three GPU tests deselected in 4.78 s; Ruff/diffcheck
and independent review passed after concrete API/asset/preflight/producer-registry repairs.
CUDA readout/peak qualifications 18458/18459 and replay-gated full/route-free baseline exports
18460/18461 are queued at default priority, <=15 min. No completed export, label-free end-to-end
candidate-admission check, serving-ensemble/full-chain validation, Kaggle upload or submission
is claimed. This engineering implementation does not automatically promote any research recipe.

**V4 static capacity certificate improved; packing/GPU cost remains pending.**
`data/tmp/forward_v4_20261107/atomic_budget_inventory_v2.json` binds Gaussian-observed recipe v2
and all eligible acquisitions, not just epoch0. It certifies conservative upper bounds of
7,113,120 edges and 646,340 bins beneath the declared 16M-edge capacity (2.223900 s, no neural
execution/Gaussian probability buffers). This supersedes the earlier failed 2M-cap resource
assumption without dropping owners; it does not prove GPU memory or end-to-end step cost.
Full roster packing job 18463 is queued. Native compiled training/evaluation/resume qualification
and an actual exposure/cost conversion must still precede frozen A–D effectiveness runs.

Remaining measured-versus-pending boundary: the fresh one-site source still has reach M0
62/156 versus M0+M1 66/156, but no completed fresh-policy MRR; exact-core/source-aware reuse
and novel-candidate scoring precede that comparison. The frozen-control-theta/stats diagnostic
is implemented separately, with no completed result consumed here; until then pooled-refit
and fixed-ranker pool/context increments are not empirically separated. Current known-C3
routing, scorer parity failures and historical selection dependencies remain even afterward.



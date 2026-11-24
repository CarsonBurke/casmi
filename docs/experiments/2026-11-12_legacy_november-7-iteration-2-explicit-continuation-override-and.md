---
date: 2026-11-12
line: legacy
arm: november-7-iteration-2-explicit-continuation-override-and
status: legacy
result: no-readout C3 expansion vs matched control +.0122 [+.0063,+.0184] full, -.0007 route-free headline, pub/C3 +.0546; restored-readout treatment +.0159 [+.0085,+.0244] vs frozen; fresh one-site reach A3 pub K20 62 -> 66/156; compact/ridge arms unadopted
topics: generation, decision-layer-2q, c3-absent-truth
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7997 at b2b89c7b
---
### November 7, Iteration 2: explicit continuation override and first outcomes

User directive `cagents10891558` explicitly opened the previous Phase 1 completion gate. It
authorizes current mixed-producer conditional readout heads and all eight C3 control/treatment
fits (restored readout and no-readout modes), despite the failed f9 calibration. This is a
user-authorized change in continuation policy, **not** a passed parity test, a relaxed numerical
threshold, or proof that BF16 caused the disagreement. The two immutable failed calibrations
and the frozen 22-arm feature record above remain unchanged. Code execution/implementation
has begun; statements that Phase 2/3 was unstarted were true at their earlier snapshots and are
superseded by this dated authorization. No new system is adopted from authorization alone.

Latest authorized resources: all jobs default priority (no boosts), <=15 minutes per run,
GPU jobs declare max-parallel-runs=1 and heavy CPU concurrency is at most two; use the declared 28G
scopes/thread bounds and respect other workloads. This supersedes earlier temporary resource
settings, not external ownership. This documentation update submits/cancels no jobs and edits
no model, shared source or measured input.

**Completed no-readout C3 comparison.** Source:
`data/tmp/refactor_20261106/chimera_stage2/stage2_report.json`
(SHA256 `b25f40ad2783909979959233935544c1a29b4688d68e33e28be0ade6212bc509`).
Both arms omit fwd_readout; the original 2,749 queries/folds, 78/22 annotation clearing,
expected-tie RR@25 and paired 2,000-draw 90% intervals remain. Treatment has 1,514,713 rows
versus 1,371,319 original rows, with generation only on the declared 1,146 C3 queries. The
report field `generator_increment` is interpreted here as **conditional mixed-producer
treatment-minus-control plus pool/refit effects**, not pure generator causality: only new rows
carry current-scorer evidence against cached old rows, and the failed calibration still matters.

| readout | treatment minus matched control/full | treatment minus matched control/route-free |
|---|---:|---:|
| headline | +0.012212 [+0.006302, +0.018387] | -0.000716 [-0.010866, +0.009290] |
| LB mix | +0.004343 [+0.000525, +0.008084] | -0.006844 [-0.017979, +0.002516] |
| np/C1 | -0.005875 [-0.013000, +0.000000] | -0.009785 [-0.019952, -0.001987] |
| np/C2 | -0.003819 [-0.010591, +0.002837] | -0.003620 [-0.007226, -0.000905] |
| np/C3 | +0.004774 [-0.007388, +0.019946] | -0.020090 [-0.044252, +0.002298] |
| pub/C1 | +0.003562 [-0.003354, +0.011866] | -0.012919 [-0.023369, -0.002930] |
| pub/C2 | -0.003743 [-0.007939, +0.000056] | -0.013513 [-0.031525, +0.001143] |
| pub/C3 | +0.054610 [+0.032702, +0.077218] | +0.040334 [+0.013590, +0.066396] |

Mandatory original-reference comparisons keep the omitted-readout/control shift visible:

| comparison | headline delta [90% CI] | LB delta [90% CI] |
|---|---:|---:|
| full/control_vs_frozen | -0.013573 [-0.023844, -0.004522] | -0.010946 [-0.023303, -0.000883] |
| full/treatment_vs_frozen | -0.001361 [-0.013247, +0.009517] | -0.006603 [-0.019952, +0.004191] |
| route_free/control_vs_frozen | -0.008432 [-0.018640, +0.000536] | -0.006683 [-0.019680, +0.005016] |
| route_free/treatment_vs_frozen | -0.009148 [-0.024149, +0.005200] | -0.013527 [-0.031366, +0.003223] |

Full matched headline/LB improve, but the route-free matched points do not. Treatment versus
the original mandatory references is not a resolved gain under either protocol. C1/C2 changes
can arise from ranker refitting even though generation is C3-only. Known-C3 application remains
a conditional simulation policy, and all intervals condition on fitted dependencies and repeated
inspection. No deployment or pure chemical-mechanism claim follows.

**New-support cohort must retain its weights.** The 263 newly reached truths contain only
63 positive-headline-weight np/pub queries (62 pub, 1 np); 200 are zero-headline-weight e180.
Saved support/OOF arrays give the descriptive points below; rescue means positive saved mixed
OOF RR@25 from an old zero RR. No new model or fit was run for this small aggregation.

| new-support cohort | n | rescued/full | rescued/route-free | headline contribution/full | headline contribution/route-free | LB contribution/full | LB contribution/route-free |
|---|---:|---:|---:|---:|---:|---:|---:|
| pub | 62 | 59 | 54 | +.012976926 | +.014435254 | +.006320266 | +.007030528 |
| np | 1 | 1 | 1 | +.000746780 | +.000746780 | +.000363711 | +.000363711 |
| np+pub | 63 | 60 | 55 | +.013723706 | +.015182034 | +.006683977 | +.007394239 |
| e180 | 200 | 199 | 193 | 0 | 0 | 0 | 0 |

The np/pub cohort has headline mass .039050065 and LB mass .019018896. Its within-cohort
headline-weighted RR is .351438758 full / .388783828 route-free. The 259/263 and 248/263
all-new rescue counts must not substitute for the weighted 60/63 and 55/63 readouts. Positive
new-support contribution coexists with costs elsewhere, especially route-free; the net matched
LB remains -.006844 there. Source arrays: `query_support.parquet` and
`chimera_{control,treatment}_{full,route_free}_oof_0.03.npy` under the same MAIN directory.

**Fit/runtime and restored-readout status.** The completed no-readout commands are
`casmi.studies.poe --shortlist <control or expanded_short> --resume --smooth .03`, tags below,
with `--drop fwd_readout` and additionally the six original route prefixes for route-free.
Actual child argv, bound inputs and original-reference paired readouts remain in each tag
`_paired.json` in MAIN. Timers are completed wrapper fit/readout, not aggregate queue/producer cost.

| tag | seconds |
|---|---:|
| chimera_control_full | 378.302309 |
| chimera_control_route_free | 323.798623 |
| chimera_treatment_full | 444.500544 |
| chimera_treatment_route_free | 383.106692 |

Current heads job 18335 completed in 26.275332 module seconds (compiled BF16 MLP/FP32
reductions, original fold heads, zero fold mismatches). Restored preparation 18336 completed
in 29.992266 s: all 143,394 new readouts are finite/non-null; old non-readout columns, old-null
masks and non-C3 values are preserved. Mean absolute old-C3 treatment-versus-control readout
shift is .841847457 raw score units, versus .017418094 rebuilt-control-versus-stored shift.
These are raw readout/context differences, not MRR or evidence that all drift disappeared.
Matched readout controls address shared rebuilding changes but cannot remove new-row-only
scorer drift. Restored fits 18337–18340 remain pending at this entry. Evidence:
`chimera_readout/heads.json` and MAIN `preparation_readout.json`.

**Fresh one-site reach is now measured.** Source:
`data/tmp/refactor_20261107/chimera_one_site/reach/report.json`, complete source SHA256
`4130b40398ef484beccffa639e4e1bc7daeff5aec8f60ffd0ca624f60aeb4dff`. New uniform raw-SMILES metric keys and old IK/metric overlap removal
precede budget 299; all one-site route provenance is retained, M1 is only an adjacent aromatic
bond walk. K5/10 use frozen top20 generation prefixes. This resolves the earlier collapsed-
artifact caveat for this new producer, not retroactively for the old table.

| cohort | K | fresh M0 metric hits | fresh M0+M1 hits | new / lost |
|---|---:|---:|---:|---:|
| v12_absent_pub_C3/pub | 5 | 52/137 | 55/137 | 3 / 0 |
| v12_absent_pub_C3/pub | 10 | 54/137 | 57/137 | 3 / 0 |
| v12_absent_pub_C3/pub | 20 | 55/137 | 58/137 | 3 / 0 |
| a3_absent_C3/pub | 5 | 54/156 | 58/156 | 4 / 0 |
| a3_absent_C3/pub | 10 | 58/156 | 62/156 | 4 / 0 |
| a3_absent_C3/pub | 20 | 62/156 | 66/156 | 4 / 0 |
| a3_absent_C3/np | 5 | 1/2 | 1/2 | 0 / 0 |
| a3_absent_C3/np | 10 | 1/2 | 1/2 | 0 / 0 |
| a3_absent_C3/np | 20 | 1/2 | 1/2 | 0 / 0 |

M0 recovered query IDs exactly match frozen M0 at every K/cohort. The claim 65/156 remains
unreproduced; the new union is 66/156, not a correction of M0 to 65. At K20, mean/median/max
candidates are v12 M0 65.788/54/299 → union 88.088/72/299; A3 pub 109.660/89/299 →
133.987/115/299; np 171.5/171.5/299 →202/202/299. There are 295 query tasks, 48,666 raw
products and 403,550 actual routes; 10,708 old-IK and 332 old-metric overlaps removed, zero
IK-distinct metric collisions. Four job walls 65.650/76.761/72.957/51.139 s sum 266.507 s; this
is not end-to-end wall. Total per-task worker elapsed is 1287.761286 s, not CPU-clock time.
Shared-cgroup peaks were 6.5/5.6/5.6/6.1 GiB. Source/input/output hashes, five tests/Ruff and
independent review passed. This is reach evidence; all-C3 generated-candidate model impact is
not measured for this new union yet.

**Implementation state, not efficacy.** WS9 core has 22 passing CPU tests and two actual
compiled-BF16 FP/GraphTower/CUDA-capture tests (18360, 53.69 s). Default-off compatibility,
differentiable mean/top-K correction of both CEs, static masked three-term SIGReg and the
unchanged unweighted pretraining path are qualified in those tests. The corrected cohort
prepare/admission 18382/18383 and four-condition effectiveness probe remain pending. No
val_mrr, val_hard_mrr or mismatch-bias improvement is claimed.

Compact Part 1 uses four **extra columns**: gf_ll_80, v3_ll, inv_csls_top32_scaled and
fwd_v3_gf80_blend=.6*z_q(gf_ll_80)+.4*z_q(v3_ll). The blend is dependent, not orthogonal;
its historical filename is not evidence otherwise. Existing PoE base features stay. Global
ridge 1e-5/.001/.003 comparisons require same-ridge no-extra controls; frozen default-ridge
controls are reused (six compact fits plus four stronger-ridge controls). OOF ensembles must
combine candidate scores before reranking, never average reciprocal ranks. Jobs 18349–18359
are pending at this entry; no ridge/ensemble adoption is claimed.

Forward implementation is additive in `forward/v4*`, leaving shared Phase 1 forward/Poe
sources untouched. Active A–D knobs and the still-unfrozen exposure proposal are in the
[updated canonical program](docs/history/codex_phase2_global_optimum.md#iteration-2-authorization-active-controls-and-measured-status).
Roster/data and CUDA training qualification remain pending; source execution is authorized
and underway, not a completed four-arm training result.

**Subsequent completed compact/ridge cases (still no adoption).** All values are versus the
mandatory original reference of the same protocol, not an unmatched stronger-ridge control.

| readout | compact/full/ridge 1e-5 | compact/route-free/ridge 1e-5 | baseline/full/ridge .001 |
|---|---:|---:|---:|
| headline | -0.001164 [-0.007631, +0.004532] | +0.008772 [+0.001424, +0.015671] | -0.000404 [-0.004739, +0.004601] |
| LB mix | -0.001645 [-0.009762, +0.005321] | +0.007666 [-0.001376, +0.016004] | +0.002292 [-0.002287, +0.007651] |
| np/C1 | +0.017214 [+0.002989, +0.036475] | +0.004672 [+0.000000, +0.010445] | +0.004125 [-0.022792, +0.032375] |
| np/C2 | -0.001851 [-0.023379, +0.019746] | +0.011537 [-0.000238, +0.027306] | +0.012969 [+0.004137, +0.025229] |
| np/C3 | -0.011890 [-0.024587, -0.000775] | +0.004172 [-0.007195, +0.014989] | -0.010420 [-0.026921, +0.004575] |
| pub/C1 | -0.005228 [-0.019962, +0.007634] | +0.007109 [-0.003614, +0.016958] | -0.006841 [-0.023048, +0.008054] |
| pub/C2 | -0.004759 [-0.018902, +0.006278] | +0.006629 [-0.008296, +0.020325] | +0.006507 [+0.001425, +0.013230] |
| pub/C3 | +0.006854 [+0.001706, +0.012366] | +0.016911 [+0.005186, +0.030759] | -0.007065 [-0.013766, -0.001190] |

Exact wrapper command is `uv run python -m casmi.studies.compact_poe fit --out data/tmp/refactor_20261106`
plus the listed arm/protocol/ridge. Reports are the three tag `_paired.json` files in that
directory; all contain fold diagnostics and mandatory/same-ridge comparisons.

| tag | job | arm / protocol / ridge | job-attempt wall s | fold 0 linear-coordinate L2 |
|---|---:|---|---:|---:|
| compact_full_r1e-05 | 18350 | compact / full / 1e-05 | 310.649 | 31.406317 |
| compact_route_free_r1e-05 | 18351 | compact / route_free / 1e-05 | 313.103 | 31.230963 |
| baseline_full_r0.001 | 18352 | baseline / full / 0.001 | 163.938 | 1.489672 |

Job wall is queue-attempt created-to-finished time, including wrapper overhead, not a fit-only
GPU/kernel timer. The stronger baseline ridge shrinks the reported coordinate norm; that is
not proof of better ranking, less leakage or a repaired Hessian. Default-ridge compact does
not qualify: full points are negative and route-free LB uncertainty spans zero. The remaining
matched-ridge matrix and score-level ensemble must complete before any new selection claim.


Forward resource pilot 18366 also failed before training effectiveness could be assessed:
a full atomic batch required about 2.172M edges beyond the 2M capacity, after 311 s. No owner
was removed. The observed 260,552-owner/3,438-logical-batch roster is not a completed training
run; capacity/cost audit must be corrected before the proposed common two-pass exposure can
be frozen. No inference about the bidirectional/ranking objective follows from this allocation
failure. This is a charged implementation/resource failure, not an undertrained negative result.

Pre-production v4 mathematical hold: inventory 18391 was held before any attempt after a
red-team example showed integrated Gaussian P versus delta/floor-bin Q on the .01 Da grid
can favor a wrong nearby item at a grid boundary (100.0 versus 100.002, query 100+/-1e-6).
The subsequent completed math audit and physical recipe v2 authorization are recorded below.
No v4 GPU feature or quality output was produced. Physical freeze1 is preserved; a correction
requires a new recipe/namespace before production, not post-quality tuning or a retroactive
explanation of f9 numerical disagreement.

**Five of ten compact/ridge fits complete.** Two further no-extra ridge controls now have
complete paired results; remaining compact/matched controls and score replays are pending.

| readout | baseline/route-free/ridge .001 | baseline/full/ridge .003 |
|---|---:|---:|
| headline | +0.005112 [+0.001373, +0.009039] | -0.003612 [-0.012118, +0.004498] |
| LB mix | +0.007842 [+0.003175, +0.012859] | +0.003008 [-0.003614, +0.010060] |
| np/C1 | +0.008760 [+0.000893, +0.018100] | +0.006458 [-0.022500, +0.035687] |
| np/C2 | +0.021973 [+0.002593, +0.056471] | +0.014387 [+0.004499, +0.028122] |
| np/C3 | -0.000694 [-0.009109, +0.007086] | -0.033375 [-0.080304, +0.001614] |
| pub/C1 | +0.008846 [-0.001345, +0.019959] | -0.017237 [-0.037765, +0.001514] |
| pub/C2 | +0.010438 [+0.002823, +0.019207] | +0.013857 [+0.006909, +0.022602] |
| pub/C3 | -0.004565 [-0.007638, -0.001728] | -0.016962 [-0.028193, -0.007062] |
Commands use the same compact_poe fit wrapper, arm=baseline: route_free/ridge .001 is job 18354
(107.393 s attempt wall), full/ridge .003 is job 18356 (114.443 s). Files are
baseline_route_free_r0.001_paired.json and baseline_full_r0.003_paired.json under
`data/tmp/refactor_20261106/`; each contains fold/metric/matched-reference diagnostics.
The route-free baseline ridge .001 already improves both paired mixture intervals, so any claim
that compact features caused the gain needs the corresponding same-ridge compact comparison.
Do not compare different-ridge coordinate norms as though only feature content changed.

Recovered frozen-default linear norms were full [28.909,26.335,29.071,24.935,26.177] and
route-free [29.019,26.672,28.368,25.241,24.977]. Default compact norms are full
[31.406,27.533,31.010,26.269,27.964] and route-free [31.231,27.710,30.395,26.561,26.971].
Large weak-ridge slopes therefore predate compact; the increase is not a uniquely new norm
explosion. Compact training NLL is lower in all five matched folds (full baseline 1.296–1.342
versus compact 1.215–1.279; route-free 1.527–1.601 versus 1.468–1.535), while stronger ridge
shrinks linear coordinates and redistributes curvature. These are descriptive fit diagnostics,
not proof that collinearity caused OOF regression or that lower NLL/norm improves ranking.
The user's diagnosis remains a hypothesis; geometry and the full controlled matrix await
completion. All 25 completed folds converged, max reported gradient <=1.611e-8.

Existing *_attempts.jsonl records give PoE-subprocess times (excluding validation/paired
readout, different from queue-attempt wall): default compact full 309.122046 s, route-free
310.605336 s; baseline full .001: 160.434098 s, route-free .001: 105.158686 s, full .003: 112.681421 s.
No mixed-load speedup is inferred.

Planned score ensemble members are base,gate_add,v3_add,v3_swap,csls_scaled, .2 each, applied
to candidate as-is/cleared scores before reranking. Each replay must first reproduce its
original OOF RR exactly. Planned artifacts are MAIN
score_replay/{base,gate_add,v3_add,v3_swap,csls_scaled}_{P}.{npz,json} and
ensemble_{P}{.json,_oof.npy,_scores.npz}; no replay/ensemble result exists at this entry.


**Six of ten compact/ridge fits complete.** Baseline route-free ridge .003 is now complete;
four strong-ridge compact fits and score replays remain pending. All intervals below are
2,000-draw paired 90% CIs against the frozen route-free reference, not same-ridge feature effects.

| readout | baseline/route-free/ridge .003 |
|---|---:|
| headline | +0.001194 [-0.003751, +0.005989] |
| LB mix | +0.005777 [+0.001075, +0.010893] |
| np/C1 | +0.009525 [+0.002634, +0.018589] |
| np/C2 | +0.028344 [+0.005428, +0.065022] |
| np/C3 | -0.020770 [-0.044859, -0.001145] |
| pub/C1 | +0.010085 [-0.003363, +0.024132] |
| pub/C2 | +0.009395 [+0.002180, +0.017428] |
| pub/C3 | -0.008031 [-0.012026, -0.004433] |

Evidence: `data/tmp/refactor_20261106/baseline_route_free_r0.003_paired.json`; same wrapper
`uv run python -m casmi.studies.compact_poe fit --out data/tmp/refactor_20261106 --arm baseline --protocol route_free --ridge .003`.
The completed PoE-subprocess portion took 104.002553 s, excluding validation/paired readout.
Five folds converged, max gradient 7.469e-9; linear norms .480–.537, curvature norms
1.554–1.702, training NLL 1.567–1.637. Positive LB mix coexists with negative pub/C3 and
np/C3 cell intervals; it is not a uniform C3 improvement. No compact or ridge recipe is adopted.

Tiny saved-theta attribution also limits the norm story: the largest linear coordinate is the
old joint_max.z in all four default recipes (frozen full 8.66–11.10 versus compact 7.49–10.24;
frozen route-free 7.94–9.93 versus compact 6.79–8.99). The new CSLS-scaled fgap is eighth by
mean squared linear coefficient, about 2.9%/3.2% of full/route-free linear norm squared.
These are descriptive coordinates; aggregate norms do not identify a dependent-blend cause.

**V4 physical audit measured; version 2 authorized before quality runs.**
`data/tmp/forward_v4_20261107/bin_phase_audit.json`, reproduced by
`casmi.studies.v4_bin_phase_audit --manifest <measurement manifest> --out <audit.json>`, fixes
true/rival ions at 100.0/100.002 Da and checkpoint-native sigma at 100 Da of .000992539 Da.
On a .01 Da grid with origin zero, changing measured m/z from 100-1e-6 to 100+1e-6 leaves
continuous true-ion log-density advantage positive (+2.032211/+2.028150 nats), but the centroid-
delta target reverses the binned preferences:

| target and true-minus-rival score | q=100-1e-6 | q=100+1e-6 |
|---|---:|---:|
| centroid delta, negative JS | +.420507 | -.205309 |
| centroid delta, negative reverse KL | +7.182451 | -6.007229 |
| same-width Gaussian Q, negative JS | +.173628 | +.173213 |
| same-width Gaussian Q, negative reverse KL | +.588380 | +.586842 |

The user-authorized correction is a new physical recipe v2 with candidate-independent
Gaussian observed targets at the same frozen measurement width. Grid width .01 Da, eta .02,
loss weights, native parent widths and finite +/-8-sigma accounting stay unchanged; Q-tail
cells must enter the corrected capacity certificate. Inventory 18391 and atomic certificate
18393 were held before attempts. Version 1 and its counterexample remain archived. This
removes the demonstrated toy flip; it proves neither full grid-origin invariance nor a proper
censored-spectrum likelihood, and says nothing about the separate f9 disagreement. No v4
production GPU feature or training-efficacy output exists at this entry.


**Common legacy-parent provenance limit for A–D.** The actual v4 pilot warns that parent
`runs/forward/v3_set/best.pt` (EMA 5772) predates split-content bindings: its split path was
checked, but historical contents and held-out identity are unverified. The corrected current
training roster/exclusions do not establish parent blindness retroactively. All four controls
share this parent, so the authorized experiment remains a matched continuation assay with a
common provenance limit, not fresh independent held-out evidence or a newly imposed block.
GPU jobs declare max-parallel-runs=1; heavy CPU concurrency remains <=2 at default priority.
External exclusive jobs retain their ownership/priorities; absence of all meta workloads is
not a separate admission requirement.


**Restored-readout controls complete; treatments still running.** Rebuilding C3 readout on
only original candidates gives headline .595136239 full / .553969686 route-free. The table
shows control-minus-original-reference deltas with 2,000-draw paired 90% CIs across all 2,749
queries, original five folds/weights, expected-tie RR@25 and 78/22 NP clearing. E180 stays in
arrays with zero headline weight. These are reproduction/readout/refit shifts, not generator
evidence or an isolated precision effect; all other old evidence is unchanged.

| readout | restored control/full | restored control/route-free |
|---|---:|---:|
| headline | +0.000517 [-0.000086, +0.001297] | +0.000361 [-0.000063, +0.000969] |
| LB mix | +0.000328 [-0.000150, +0.000938] | +0.000493 [-0.000004, +0.001279] |
| np/C1 | +0.002750 [+0.000000, +0.008250] | +0.000000 [+0.000000, +0.000000] |
| np/C2 | -0.000528 [-0.001591, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| np/C3 | +0.000463 [+0.000018, +0.001289] | +0.000612 [-0.000018, +0.001761] |
| pub/C1 | -0.000707 [-0.001663, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| pub/C2 | -0.000105 [-0.000347, +0.000018] | +0.000848 [-0.000005, +0.002260] |
| pub/C3 | +0.001396 [-0.000321, +0.004326] | -0.000375 [-0.000954, +0.000093] |

Receipts: MAIN `chimera_readout_control_{full,route_free}_paired.json`; references are original
`poe_v2_oof_0.03.npy` / `abl_gen_oof_0.03.npy`. Fit/readout wrapper timers are 398.778072 /
309.444764 s, excluding initial binding hashes and queue-attempt overhead. Each receipt retains
actual command, input/source hashes and outputs. Treatment fits 18339/18340 are still running
at this entry; no restored treatment-minus-control result or adoption is claimed.


**All eight MAIN fits complete; restored matched bootstrap still queued.** Restored treatment
headline/LB points are .610544078/.675175577 full and .566965331/.653544008 route-free.
Below are treatment-minus-original-reference paired 90% CIs, not the pending matched intervals.

| readout | restored treatment/full | restored treatment/route-free |
|---|---:|---:|
| headline | +0.015925 [+0.008538, +0.024405] | +0.013357 [+0.004411, +0.023185] |
| LB mix | +0.006437 [+0.001088, +0.012097] | +0.005748 [-0.000408, +0.012270] |
| np/C1 | -0.004875 [-0.029958, +0.018792] | -0.022167 [-0.048477, -0.002440] |
| np/C2 | -0.001738 [-0.007934, +0.005785] | -0.007687 [-0.016872, -0.001668] |
| np/C3 | -0.002859 [-0.023026, +0.017974] | -0.017492 [-0.042404, +0.005615] |
| pub/C1 | -0.004947 [-0.010600, -0.000854] | -0.002066 [-0.014401, +0.009963] |
| pub/C2 | -0.001846 [-0.007647, +0.003809] | +0.002285 [-0.003943, +0.009045] |
| pub/C3 | +0.073215 [+0.047529, +0.100186] | +0.069325 [+0.037604, +0.103146] |

Treatment-minus-restored-control **points only** are headline +0.01540784,
LB +0.00610907 full; headline
+0.01299565, LB +0.00525477 route-free.
Matched bootstrap/cell/cohort report job 18341 is queued at default priority; do not substitute
original-reference CIs for it. Actual receipts are MAIN
`chimera_readout_treatment_{full,route_free}_paired.json`, with fit/readout wrapper timers
440.201013/368.226239 s (initial bindings and queue overhead excluded). Actual commands, hashes,
original references and all output identities remain in the receipts.

This assay expands only queries with a **known C3 bucket**. Neither all-query expansion nor a
deployable router was tested. The explicit mixed-producer waiver, failed f9 envelope, new-only
scorer drift and pool/refit/readout-context effects remain; positive restored points do not
isolate generator causality or resolve numerical parity. Route-free original-reference LB's
interval still spans zero, and matched intervals are not yet available. No deployment or final
promotion decision follows from this partial reporting state.

**Fresh all-C3 one-site production is complete, scoring pending.** Frozen source 4130 produced
all 1,146 C3 tasks including present-truth queries. Artifact:
`data/tmp/refactor_20261107/chimera_one_site/c3/{manifest,report}.json` and each policy's
`new_rows.parquet`/`provenance.parquet`. M0 has 144,021 new rows across 1,136 queries; M0+M1 has
183,697 across 1,142. The 10/4 zero-output queries are retained, expected outcomes. There are
269,441 raw products/2,442,466 routes; 55,830 old-IK and 1,594 old-metric overlaps were removed
before budget. Exported CORE keys are non-null/unique with no metric duplicates, maximum 299
candidates/query and zero IK-distinct metric collisions. Distinct physical union is 191,059;
shared exact CORE is 136,659, while 149 shared (qid,IK) entries have different SMILES. Under
budget/representative competition M0+M1 displaces 7,188 M0 metric candidates despite losing no
recovered absent-pub truth. It is a fresh comparison, not a guaranteed candidate superset.

Exact reuse from the previous 143,394-row cache covers 142,252 CORE identities, leaving 48,807
novel NN rows for both policies. Helper job 18395 was held because inverse model source changed;
source-family-aware cache validation/cold recomputation in union_v2 is under review. Old helper
receipts are preserved. No fresh-policy Stage-2 ranking result exists yet.

Commands were `uv run python -m casmi.studies.chimera_one_site c3 --workers 8 --shards 4 --shard i`
for i=0..3, jobs 18384–18387. Leader walls 254.612/240.260/162.715/182.723 s sum 840.310 s,
not end-to-end wall; shared-cgroup peaks 4.8/4.7/5.0/4.8 GiB. All source/input/output hashes
were verified. Conditional known-C3 generation policy and model-transfer limits still apply.

**Isotope exposure audit, not a silent source repair.**
`data/tmp/refactor_20261107/chimera_one_site/isotope_inventory.json` found zero isotope atoms
in retained seed/local/analog/v12/vocabulary inputs and zero in 48,666 existing reach raw
products; lexical checks cover already-unparseable skipped strings and the wider source tables.
Nine isotopic corpus structures are outside the selected analog pool. Thus zero current routes/
products are exposed to isotope suppression. Project mass write/read agrees exactly; maximum
RDKit-exact versus recorded-mono difference is 2.194e-6 Da with cause unestablished. The generic
future-input hazard of isomericSmiles=False remains and needs a separately versioned fix before
broader inputs, without editing source 4130 or its current receipts. The audit took 8.55 s plus
.34 s lexical validation, one CPU core, no neural model/truth-graph use; it is not a full resource
or chemistry validation certificate.

**Compact geometry and score replay coverage.** `data/tmp/refactor_20261106/compact_geometry.json`
contains five training-fold diagnostics (692,974–700,462 unweighted candidate rows/fold).
Raw gf80/v3 correlation is .9650–.9681; four-column correlation rank is 4, smallest eigenvalue
.03187–.03492. The twelve imputed/standardized/clipped continuous inputs have rank 12 at tolerance
1e-10, smallest eigenvalue .001655–.001884, largest 7.2246–7.2404, condition number 3,836–4,375.
Blend.z correlation is .97852–.98054 with gf80.z and .96031–.96418 with v3.z; the measured
CSLS.z versus gf80.z/v3.z correlations are .580–.602. Redundancy is clear; these features are
not orthogonal. Full rank does not negate the deterministic within-query blend because query
SDs differ and subsequent transforms/clipping are nonlinear. This is pre-spline row geometry,
not a query-weighted model Hessian or causal explanation of OOF generalization.

Actual replay output is `data/tmp/refactor_iter2_20261107/score_replay/`, superseding the earlier
planned MAIN path. Eight receipts have rr_exact=true: all five full components and route-free
base/gate_add/v3_add. Each binds 1,371,319 rows, five theta files, identical shortlist/query/fold
hashes and exact original individual OOF RR before publishing candidate s/sc arrays. Route-free
v3_swap/CSLS and the actual equal-score ensembles remain pending at this entry.

WS8 fingerprint decay/dropout default-off core passed implementation review and 36 CPU tests;
actual four-variant GPU qualification 18401 is queued. These are compatibility/implementation
checks, not ranking efficacy. Parent and cache provenance limits are unchanged.



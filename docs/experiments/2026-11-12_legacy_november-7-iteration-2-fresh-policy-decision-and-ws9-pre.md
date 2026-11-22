---
date: 2026-11-12
line: legacy
arm: november-7-iteration-2-fresh-policy-decision-and-ws9-pre
status: legacy
result: fresh M0+M1 minus M0 at budget 299: restored full -.0028 [-.0063,+.0007], route-free headline -.0060 [-.0107,-.0017]; M0+M1 not promoted though pub reach 62 -> 66; loss audit: owned slots take 90% of negative softmax mass
topics: generation, decision-layer-2q
parent: Weight-first checkpoint reading, 2026-11-07
moved_from: ABLATIONS.md line 8802 at b2b89c7b
---
### November 7, Iteration 2: fresh-policy decision and WS9 pre-update correction

Direct policy comparisons 18480/18481 are complete. These are actual M0+M1 minus fresh M0
endpoints at the same 299 budget, with original folds/weights and 2,000-draw paired 90% CIs:

| readout policy | protocol | M0+M1-minus-M0 headline | M0+M1-minus-M0 LB |
|---|---|---:|---:|
| no_readout | full | +0.000326 [-0.001971, +0.002823] | +0.000156 [-0.001681, +0.002383] |
| no_readout | route_free | -0.001752 [-0.003785, +0.000129] | -0.000748 [-0.002536, +0.001016] |
| restored | full | -0.002766 [-0.006296, +0.000658] | -0.000103 [-0.002413, +0.002379] |
| restored | route_free | -0.006018 [-0.010663, -0.001708] | -0.003204 [-0.007098, +0.000374] |

Artifacts: `data/tmp/refactor_20261107/chimera_one_site/evaluation/comparison_{no_readout,
restored}.json`, including all six cell intervals, whole-C3/weighted-cohort and endpoint bindings.
The tested M0+M1 policy is not promoted: it adds absent-pub reach 62→66 but does not resolve a
positive ranking increment; restored route-free headline declines. This is not evidence that
ring-walk chemistry is universally harmful. Admission budget/representative changes, new-only
producer drift, selected known-C3 scope and historical pool/refit dependencies remain part of
the contrast. M0+M1 is not a strict candidate superset.

**Loss audit revises the negative-count story.** Bound report
`data/tmp/refactor_20261106/sigreg_probe_loss_audit.json` and its separate exact-logit payload
use the first four complete 256-row batches from the fixed epoch0 probe stream with original
checkpoint heads; no optimizer/update, with actual CUDA-graph capture. Means are:

| logit-probability statistic | raw | alpha1/top32 corrected |
|---|---:|---:|
| positive, total mass | 0.745868 | 0.713415 |
| owned same-formula, total mass | 0.228795 | 0.257945 |
| other-owner same-formula, total mass | 0.003488 | 0.003198 |
| different-formula, total mass | 0.021850 | 0.025442 |
| owned fraction of negative mass | 0.901143 | 0.900482 |
| same-formula fraction of negative mass | 0.914610 | 0.911449 |
| global CE | 0.446862 | 0.525567 |
| owned-formula CE | 0.401536 | 0.471485 |

Fraction rows are averages of per-row fractions, not ratios of the displayed mean masses.
Mean negative counts are 14.863 owned, .929 other-owner/same-formula and 4,044.199 different-
formula. Despite that count imbalance, owned slots receive 90.11% of raw negative probability
mass and same-formula slots 91.46%; different formulas receive only 2.18% of total softmax mass.
Thus the earlier 99.6%-negative-count argument does not establish coarse-formula domination,
absence of isomer training or allocated semantic capacity. Global CE already contains owned
rivals. These logit-gradient probability diagnostics are not parameter-gradient attribution,
all-training-history averages or evidence that the proposed objectives improve quality.
Global/owned audit CEs use identical all-counted-row weights; actual iso training averages
only owned-discriminative rows, so their reduction conventions must not be conflated.
The audit took 10.340815 s internally.

**A matched head-probe budget was frozen, then its pre-update diagnostic failed.** Functional/
timing admission 18482 passed: 35.088139 s internal/39.893 s lease, four finite captured arms,
with fresh SIGReg replay RNG. Quality exposure is two complete epochs, 3,984 updates/arm,
15,936 total, batch 256/lr1e-4, four prescribed cumulative arms and 11-minute sessions; no
validation-based arm/checkpoint selection. This is head adaptation on fixed 384/256 inputs,
not graph-encoder retraining or demonstrated entropy recovery. Timing estimates are not
completed quality-run costs.

Quality 18486 failed before optimizer updates/retained weights after 21.592 s: the diagnostic
called retain_graph=True on a compiled graph with donated buffers. The reviewed correction
uses fresh compiled forwards per component with identical restored RNG, retain_graph=False
and outer RNG restoration, preserving objective/order/extractor/exposure. Seven CPU tests
passed; source a244 replaces the archived 4c71 diagnostic source. Original freeze is preserved;
`sigreg_probe_v2/quality_exposure_freeze_v2.json` records this pre-update amendment. GPU fix
qualification 18495 and dependent quality 18496 are queued; no objective-effectiveness result
exists. Failure is charged as implementation work, not a negative learning result.

V4 endpoint-index geometry repair (shared v4_data 13220c76/packing b268e223) passed 19 reviewed
pure-math tests without changing the physical Gaussian P/Q law. New clean-prefix packing
18487 is running in gaussian_v3_parallel at 8M-edge/1M-bin caps, four workers/12-minute sessions;
the dated snapshot is 725/3,438 batches at 335 s, not completion or GPU-quality evidence.
A new versioned 6A protocol archives the old study: old 18475 was cancelled before any attempt;
18488 protocol freeze and18489 first 64-way shard are queued. Packing/cost/exposure and model
quality remain distinct obligations.

Release rehearsal helper `casmi/rehearsal.py` (6007) passed independent review/192 pure tests.
Pristine-base 18491, clone 18492 and first all 400-query preparation 18494 are queued under the
bound candidate recipe; actual CSV/upload/submission is not complete. Production recipe and
integration status remain in `data/tmp/poe_release_20261107/`. The requested joint weight-
reading follow-up remains sequenced after confirmed Kaggle submission; this is an ordering
record only, not a new analysis or execution of that follow-up.


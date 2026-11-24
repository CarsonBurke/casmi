---
date: 2026-11-08
line: legacy
arm: mrr-respecting-poe-objectives
status: completed
result: smooth-rank PoE objectives lose to softmax: LB mix vs A3 log r +.0071 [-.019,+.035], 1-1/r +.0088 [-.020,+.037] vs softmax abs +.0178; C3 -.115/-.135 (bounded surrogate gives up on hard queries); softmax kept
topics: neural-ranker, decision-layer-2q
moved_from: ABLATIONS.md line 8949 at b2b89c7b
---
## 2026-11-08: MRR-respecting PoE objectives (completed, negative vs softmax)

Smooth-rank objectives replace the listwise softmax in `casmi.studies.poe` (`--rank-loss`; r = 1 + sum
sigmoid((s_j - s_t)/tau), tau 1, L-BFGS warm-started from the softmax optimum), on the `abs` recipe (repaired
full recipe + `--absolute`). LB mix vs A3: softmax `abs` +.0178; log r +.0071 [-.019, +.035]; 1 - 1/r +.0088
[-.020, +.037]. Both gain on C1/C2 (1 - 1/r: pub/C2 +.049) and lose heavily on C3 (1 - 1/r pub/C3 -.115,
np/C3 -.135 vs A3; softmax loses less): the expected behaviour of a bounded-rank surrogate, whose gradient vanishes
for truths ranked far down, i.e. it gives up on hard queries. Not pursued; softmax remains the PoE objective.

**Follow-up release.** `rf_lme_dppm_ext2` (LB-mix + e180 weights, clipped dppm, members NP clearing, no
route/provenance features, curated flags) re-exported under the current runtime (`artifacts_current/`, scores
identical to the bound original on both panels) and released as overlay `casmi-rf-poe-20261108`, kernel
`marvintmb/casmi-rf-poe-run-20261108`, alongside the A3 LightGBM run.


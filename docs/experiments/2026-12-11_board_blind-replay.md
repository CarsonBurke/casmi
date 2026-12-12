---
date: 2026-12-11
line: board
arm: blind-replay
status: completed
topics: board-probes, eval-protocol, shortcut-leakage, dev-panels
result: "Public held-family RMSE .05286 across all 22 releases. Cleared-C2 stress RMSE .01837 on four modern releases, 5/6 pairs. No prospective precision claim."
---

## 2026-12-11: blind-replay (board)

Can we predict a new pipeline rather than recognize a close relative? The [transfer table](2026-12-11_board_transfer-table.md) omitted v30 and v15.9 from its strongest claim. The [mask probe](2026-11-29_board-anatomy_channel-split.md) measures credit, not population mass. The [near-family test](2026-11-28_ideate-system_transfer-regret.md) found poor local decisions despite wide-range correlations.

Use all 22 non-probe systems from the table, one row per submission. Freeze five broad families by lineage (early inverse through joint_x2_hn, P6 and forward rerankers through v3_frag_s2, W1/c2/rel510, v7-fix through v15.9, and v28/30/31). Hold each out together. Also train on the first 18 and predict all four v28+ releases. Report public RMSE/MAE/worst error, near-frontier ordering and regret with both endpoints held out together, including ties and reversals. No point selected by residual. This is retrospective, with previously known outcomes.

Compare affine calibration of historical BCM_v13cond, BCM_exact, C2 and a family-balanced nonnegative ridge fit on exact C1, C2 natural product, C2 other and masked C3 means. Weak slope prior [.10,.17,.25,.14] summing to .66 (public/offline scale), one .05 score unit of regularization per unit coefficient, free intercept. Weight families equally for the latter. The exact population has 845 unique keys, against 954 keys on 1,012 uids used in BCM_v13cond. No post-score truth deletion for new systems. Expect held-family RMSE >.025 for the legacy gate and >.02 for the new one, v30 error >.04, little resolution for .01 gains. Score always-predict-training-mean and no-change decisions as controls. No use of sealed panels or hidden test outcomes. Bootstraps of prospective comparisons are by family, paired across all proposed arms.

Data are the archived table, panel metadata, W1 query and v13 maps, modern OOF score tapes. CPU floor one read of projected columns and grouped RR per score, plus small linear solves and family sums (<0.001 CPU-h, arrays ~40 MB). Predict <0.01 CPU-h, <0.8 GiB RSS including Polars, 0 GPU-s.

### 2026-12-11 · Whole-family calibration

All 22 public-score RMSE / MAE / worst absolute error, holding out whole families. Legacy .05286/.04466/.11207, exact .05496/.04508/.10930, C2 .04907/.03816/.11319, strata .05652/.04447/.12454, mean .07876/.06445/.15471. First 18 → 4 modern RMSE .04325/.05024/.05753/.04811/.03908 respectively. The strata fit predicts .583 for v15.9 and .501 for v30. No improvement. On 23 pairs among the latest eight with observed separation ≥.010, excluding both families together, legacy got 17 right and strata 14. Release pairs share observations. CPU .187s, RSS .081 GiB. Evidence [full predictions](../../data/tmp/blind_replay_20261211/transfer.json), python -m casmi.eval.transfer.

### 2026-12-11 · Probe-anchored forecast before arithmetic

The public v7-fix mask assigned .444 member and .074 generated credit. Scale each component by its *relative* change on common support across complete queries (including misses), using C1+C2 and the 238 masked C3, versus v7-fix. This assumes credit grows proportionally within a channel. It is not an estimate of class proportions. Compare with predicting .518 unchanged, .25 times the exact offline delta and extrapolating from the newest prior release with no change. Fixed future cohort v8/v13/v15.9/v28/v30/v31 both tunings, report all seven without removing any shortcut, and all 21 decisions. Predict <.04 RMSE but failure on v30 or v15.9 by >.04. No prospective claim. Same table, negligible added compute.

### 2026-12-11 · Fixed anchor failure

[Seven-release backtest](../../data/tmp/blind_replay_20261211/transfer_v2.json) in the listed order. Probe scaling RMSE .07224, MAE .06238, worst .12901 (v30), 17/21 pairs, mean regret .00819. Quarter-delta .05609 RMSE, constant .05645, previous .04429 (v31 tunings are related). Reject the proportional-credit assumption as a public forecasting rule. The same issued mask is still informative about the composition of one release's score.

### 2026-12-11 · Prior intervention control

[Transfer table §4](2026-12-11_board_transfer-table.md) found cleared C2 useful on five systems. Test the actual scale supported by this argument. Four v28+ submissions have an all-candidates-zeroed control. Fix the reference to v13 (.529), its pure Physics DB C2 and its full C1/C2/C3 cells. Estimate the change in prior-free C2 valued at the reference member channel's average credit per *full* offline RR. Use .529 × (.444/.518) × (559/607) / v13_full_C1C2. This assumes the transferable part of a gain is present even without the prior, and that the query composition among members matches the development roster. Separately add C1 and masked C3 movement with the historical .25 paired slope on their shares of exact mix. Report both and full-C2 substitution under the same scale. No selection on residuals. Compare the previously registered four modern systems including both v31 variants. Show all 18 unsupported releases, with no imputation. Uncertainty includes non-comparability of v13's DB-only control and oracle masses, the difference of C1 matchers and shared lineage. Existing scores were visible before this specification. Expected .015–.030 RMSE and a reversed close v31 pair. Insufficient for a deployment decision. One table scan, <1 CPU-s / .1 GiB, 0 GPU.

Claude's initial suggestion to fit f by matching copy similarity confuses two different interventions. f22 clears truth DB features on 22% of queries in expectation. It does not remove acquisition copies. Also [the target support audit](2026-11-29_board-anatomy_covariate-support.md) identified 400/400 visible questions as training copies. Do not learn hidden target weights from those spectra or from the model's predictions on them.

### 2026-12-11 · Intervention backtest and external readout

[Transfer v3](../../data/tmp/blind_replay_20261211/transfer_v3.json) all-candidate cleared C2 estimate .42909/.40411/.50920/.52134 for v28/v30/v31_f010/v31_f035 (observed .431/.406/.494/.488). RMSE .01837, MAE .01309, worst .03334, 5/6 pairs. Including the two other channels gives RMSE .01919. Substituting full C2 yields RMSE .07341 alone or .06424 with other channels, 3/6. The reversal between the v31 tunings is exactly where prior response really matters. Four known releases, three lineages by version and a DB-only reference are insufficient to validate generalization. The estimate is a stress test only. No extrapolation precision claim below .01.

For new full v33 tapes require strict bound receipts with all gates, canonical census, same physics under cleared-prior interventions and trained EMA. Always report both v13 references (oracle archive and raw-window emulation from v13_stages.py) plus archived v32, irrespective of which helps. Raw-window emulation changes membership but reuses original features and cannot add proposals outside original windows. Authority limited to development. Predict ~5 CPU-s (floor two file hash passes and one projected join, ~1 CPU-s), <2 GiB peak RSS, ~300 MiB minimum working set, 0 GPU-s for grading. Unit controls use tiny synthetic receipts. No confirmation or holdout labels.

### 2026-12-11 · Archived development exposure before auditing

After integrating the v33 runtime, verify the actual frozen Arm A cohort against the separate 1,012-question archive. Reconstruct both positive training populations, audit canonical and raw IDs in train rivals and look up nonzero skeletons for positives. Predict 0 direct positive hits, >0 negative hits and some unresolved keys. No panel filtering, training changes or read of confirmation scores. No claim for retrieval, acquisitions or previous tuning. Use the original split generator's verified membership/audit checks and already registered skeleton index. Floor one projected pass over ~2 GiB mmap plus shards, ~8 CPU-s and one training shard. Expected 20–45 CPU-s / ~3 GiB RSS vs 6G cap / 2 CPUs, 0 GPU.

### 2026-12-11 · Overlap read and attribution

35974 [exposure](../../data/tmp/blind_replay_20261211/exposure.json) used 8.30 CPU-s, 2.75 GiB RSS. Of 954 historical keys none matched a declared training positive in Forward or the joint fit. 39 appeared as rivals, 57 shared a resolved skeleton with a training positive, 49 had no resolved skeleton. Next separate the two positive populations and freeze this metadata independently of outcomes. Give the external grader a secondary view without these risks while retaining every question in the primary score. Repeat the skeleton check on the reserved owner's declared aliases as a pure identity check, without reading any scoring outputs. Predict most matches in the larger Forward population, few additional matches through secondary aliases in the confirmation cohort. Same CPU and memory forecast, no GPU.

### 2026-12-11 · Frozen exposure strata and anchor prediction

35976 [attribution](../../data/tmp/blind_replay_20261211/exposure_by_stage.json) ~8.32 CPU-s and 2.71 GiB RSS. All 57 shared skeletons trace to an alias of a Forward positive, zero to ranker positives. The earlier exclusion claim does not extend to all alias skeletons. Among 992 reserved confirmation owners the corresponding key, alias-skeleton and unresolved checks are zero. Fixed historical sensitivity view retains 812 of 954 keys without the union of these risk flags. The exact mix there includes 521 member and 206 masked queries. Keep the entire 845-key mix as primary. Recheck historical v32 versus both v13 tapes across both views (direction uncertain near zero for raw-window emulation, expect loss ≥.02 against original oracle). Reuse the full locked v32 census, CPU <5s and <1 GiB vs projected 120 MiB, 0 GPU.

### 2026-12-11 · Independent anchor read

[Anchor scores and intervals](../../data/tmp/blind_replay_20261211/anchor_replay.json), .81 CPU-s and .54 GiB RSS. External scoring of v32 agrees on all 1,012 per-question values. Exact mix .77032 against oracle v13 .80481, Δ −.03449 simultaneous 95% [−.05749,−.01030], or against the v13 raw-window emulation .78051, Δ −.01019 [−.03355,+.01445]. With the fixed Arm A sensitivity masks applied to both tapes these differences are −.02675 and −.00822. C3 alone −.13343 [−.19589,−.07104]. What counts as a comparable precursor can change the conclusion much more than a typical architecture gain.

Reproduce with `python -m casmi.eval.transfer` and `python -m casmi.eval.screen --anchors-only`. Supply two separately published v33 `oof_scores.receipt.json` files in control, trial order to `python -m casmi.eval.screen` via cpujob. The split sensitivity reports the fixed Arm A roster for any scored pair. It cannot certify different training cohorts. A changed policy or hard gate failure needs its own protocol. Historic systems are unconditioned archive rows, modern systems use f00 except where named. No decision authority for this archive.

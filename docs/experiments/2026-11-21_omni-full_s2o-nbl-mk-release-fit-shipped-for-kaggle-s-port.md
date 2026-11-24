---
date: 2026-11-21
line: omni-full
arm: s2o-nbl-mk-release-fit-shipped-for-kaggle-s-port
status: completed
result: S2o-nbL-mk release fit shipped for kaggle's port (all 2,750 dev queries, 600 rounds, five folds); dev estimate neutral vs S2o-nbL on every stratum; rank.predict reproduces stored scores exactly (0.0); fit 1,326 CPU-s
topics: release, kaggle-serving, ranker-gbdt
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27511 at b2b89c7b
---
### 2026-11-21 · omni-full: S2o-nbL-mk release fit, shipped for kaggle's port · release

Lead 80b7508d, kaggle 00ac566f.
- **Bundle.** `data/models/ranker_s2o_nbl_mk_omnikin2`: the same shape as ranker_s2o_nbl_omnikin2, five fold boosters plus serve.json, manifest and contract.
  - Made by `readout.py fit --release` and `ship --release` (this commit's release path).
- **Recipe.** S2o-nbL-mk's own: the same folds and 600 rounds. ANB is read from `anb_mk.parquet`.
- **Data** (common.md 6c77cb7): all allowed data, meaning every bench v3 dev query of the np and pub pools (2,750) and every shortlist row.
  - The held panels' and the Enveda confirmation panel's queries and keys are included. No held rows are dropped.
  - serve.json states this under `training_data`.
- **Dev estimate.** The guarded S2o-nbL-mk read (f0da2a7, provisional): neutral against S2o-nbL on every stratum.
- **Parity.**
  - `rank.predict` with held folds reproduces the release fit's stored scores exactly (0.0).
  - `data/tmp/omnifull_20261120/ship/parity_nbl_mk_dev.parquet` holds, per dev shortlist row (1,371,319; filter by qid): the omni channels, anb_* (asserted equal to anb_mk.parquet), held_fold, score_served (mean of the five boosters), score_oof (fold-held, no dev read for a release fit), c2_q and score_oof_2q.
- **Host.** Fit 1,326 CPU-s; fit, ship and parity together 1,690 CPU-s, 4.5 GiB peak. No GPU.
- **Kaggle's port.** 17e8d11 + d1242f5 + d343f66.
  - The frozen tree's metric_key keeps stereo, so kaggle's overlay keys rows with the e6b7bea definition (`own_key`).
  - The library's stored keys equal today's stereo-free metric_key on every sampled structure, stereo-bearing ones included (only 86 of 274,340 carry stereo).

**Integration preps for ranker's harness** (lead 194b4676; fits held for ranker's speed pass or its winner):
- `lab.py variant` at ranker 99cc925 produced `mk` (`--neighbour anb_mk.parquet`), `lrraw` (`components/ref_lr/raw_{score,fit}.parquet`) and `lrnm` (`nm_{score,fit}.parquet`), under `data/tmp/ranker_20261121/variants/`.
- Host: 127 CPU-s, 2.7 GiB, 7.1 GB disk.
- LR coverage of truths: np .129 / pub .075 / e180 0 raw; .072 / .022 / 0 gated.


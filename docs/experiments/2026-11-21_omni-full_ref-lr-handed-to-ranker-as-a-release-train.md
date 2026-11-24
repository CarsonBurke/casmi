---
date: 2026-11-21
line: omni-full
arm: ref-lr-handed-to-ranker-as-a-release-train
status: completed
result: hand-off: ref_lr and ref_lr_nm (membership-gated) component tables row-aligned to 1,371,319 rows (ref_lr on 10,596 rows, 203 truths) given to ranker for re-read under the winning recipe; no result in this record
topics: neural-ranker, library-matching
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27471 at b2b89c7b
---
### 2026-11-21 · omni-full: ref_lr handed to ranker as a release-train component · hand-off

Lead 80b7508d: hold LR, don't drop it.
- **Why.** Its value turns on NP-database membership: a gain for non-members, NP rivals pushed up for members. At an effective L2 of about 1,500 the incumbent recipe's trees can barely learn that interaction.
- **Plan.** ranker re-reads it under the winning recipe, beside the membership-gated analog arm.
- **Tables** (`lr_component.py`), each row-aligned with `readout/cands_omni-kin2.parquet` (qid, ik14, in its order, 1,371,319 rows):
  - `data/tmp/omnifull_20261120/components/ref_lr/score.parquet` scores every row.
  - `fit.parquet` is the guarded copy, for training rows only: every LR read through a held-panel reference removed.
- **Columns.** Both names are in `casmi.rank.SCORES` and readout family LR.
  - `ref_lr`: the row's metric-key LR. 10,596 rows, 203 of them truths; fit copy 9,105 / 149.
  - `ref_lr_nm`: `ref_lr` on rows in neither COCONUT nor LOTUS, null on members, the membership-gated variant. 5,122 rows, 79 truths; fit copy 4,708 / 56.
- The provisional incumbent-recipe read of `ref_lr` is in "S2o-nbL refit, the metric-key self-match fix and the LR feature · results".


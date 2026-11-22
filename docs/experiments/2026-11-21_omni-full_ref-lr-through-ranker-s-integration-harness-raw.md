---
date: 2026-11-21
line: omni-full
arm: ref-lr-through-ranker-s-integration-harness-raw
status: legacy
result: pre-registration only: ref_lr and ref_lr_nm through ranker's integration harness (e-m1 recipe, bench v3 dev); predicts pub C3 and pub non-member +.004 to +.012, np C2 loss -.005 to -.020 for ref_lr
topics: library-matching, neural-ranker, ranker-gbdt
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27484 at b2b89c7b
---
### 2026-11-21 · omni-full: ref_lr through ranker's integration harness, raw and membership-gated · pre-registration

The release train's first customer (lead b557ebb6; contract in new-lines.md 7326486).
- **Arms.** Ranker's `lab.py` at the incumbent recipe, both against `inc@600`:
  - `inc:ref_lr` adds the six context features of `ref_lr`.
  - `inc:ref_lr_nm` adds those of `ref_lr_nm`, LR on COCONUT/LOTUS non-member rows only.
  - Both columns come from `components/ref_lr/{score,fit}.parquet` (542ba9f). The guarded fit copy goes on training rows, through ranker's training-copy slot.
  - The base keeps ik14-withheld anb, as `inc` does. So this is a different contrast from f0da2a7's mk-lr − mk, which sat on the mk table.
- **Regime.** Bench v3 dev, OOF formula folds, +2q. Ranker's read: per population, best-of and one-representative.
  - Provisional: at an effective L2 of about 1,500 the recipe understates new columns. The arms are re-read under ranker's winner before anything ships.
- **Predictions.**
  - `ref_lr` reproduces f0da2a7's pattern:
    - pub C3 and pub truth non-member gain +.004 to +.012;
    - np C2 and np truth member lose (point −.005 to −.020) on best-of;
    - |Δ| ≤ .005 on e180 and pub C2.
  - `ref_lr_nm` keeps the pub non-member gain (+.004 to +.012) and loses the np losses: np C2 and np truth member within ±.005. Member rows carry no LR there, and those were where NP rivals rose.
  - Diagnosis if `ref_lr_nm` loses the pub gain: the gain came through member rivals' negative LRs, not non-member ones. A sign-gated column, demotion only, is the next variant.
- **Noise.** Single-arm deltas are read against ranker's fit-to-fit seed arms where they exist, and against my ±.01 per 100-query stratum otherwise.
- **Cost.** About 7-10k CPU-s per fit at 5 threads, two fits sequential in agents.slice. No GPU.

- **Arms re-pointed** (before any fit). Following the lead's ruling to read under the winning recipe and skip the incumbent-recipe fallback (86591a22), these arms are replaced by ranker's (04af004f). All are under candidate recipe e-m1 (mean-1 weights, family folds, 1,500 rounds, e180 in training), on the mk table, against `e-m1:mk` at the rung ranker's guard picks:
  - `e-m1:mk-lr` adds `ref_lr`.
  - `e-m1:mk-lrnm` adds `ref_lr_nm`.
  - `e-m1-anagate:mk` sits beside them.
  - The contrast is now f0da2a7's (LR on mk), so the predictions above carry over unchanged. Each delta is read against ranker's per-population delta SD (common.md 88dd281): np/C2 about .012, pub about .0025.
  - The inc+LR preps (`variants/lrraw`, `variants/lrnm`) will not be fit.


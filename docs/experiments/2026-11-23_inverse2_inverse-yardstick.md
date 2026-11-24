---
date: 2026-11-23
line: inverse2
arm: inverse-yardstick
status: planned
result: unknown
topics: inverse, generation, eval-protocol, speed, shortcut-leakage
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (code `scripts/inverse2/`)
---

## 2026-11-23: the inverse encoder yardstick (inverse2, agent yardstick3), registered before any run

### Why
genrank's stage 0 (`data/tmp/gen_20261122/far/adraw/stage0/`: PREDICTION.md has the protocol and the read) moved
the generation bottleneck to the inverse encoder. On the 274 inner rounds at depth >= 2 (the on-path child is an
intermediate node), S1-P's whole-structure scores reach recall@1% .109 (inv) / .135 (joint). The probe on its frozen
spectrum embedding reads per-bit AUC .82 in distribution and .72 on the z truths. Its spectral part alone
(b_edit_pmi) gets .058, the bit-frequency prior with no spectrum (b_edit_prior) gets .255, and the bar (noisy-.3) is
.883. The lead's rule: every inverse encoder candidate reports recall@1% on inner rounds on this yardstick next to
its usual metrics. Stage 0 is a one-off chain hardwired to S1-P and the inv-score-9cf996e3 tree, and score.py
recomputes switch fingerprints with RDKit per row.

Searched first: `records find yardstick`, `b_edit_pmi`, `far-frontier`, `f844f216`. They found the writer yardstick
(D19, another object), the S1 records (S1-P, S1-A and f844f216's levels below) and omnirow's note that f844f216
trained np500 answers as decoys. Nothing else measures an encoder on the stage-0 rounds.

### Design (`scripts/inverse2/yardstick/`)
- `build.py`, once (CPU): every encoder-free part of stage 0 goes into `data/tmp/inverse_yardstick_20261123/cache/`.
  That covers the round rows, each row's child bits and signed edit bits as CSR (RDKit and the switch fingerprint
  once per distinct structure), the bit flip rates, and the noisy rungs (beam.corrupt, seed qid per rung, as
  score.py). It also holds probe.py's training structures with their bits and bit frequencies, its S1-P-never-trained
  set, the 344 eval queries' spectra with their truths' bits, the inverse's candidate table over the round rows
  (inv_rounds/cands.parquet), and the 688 z truths. Featurisation is a reflink clone of gen's beam cache (`featcache/`).
- `yardstick.py trainset` (CPU, about 15 s): the encoder's training structures by the trainer's own population
  (train_structures.py's rule). Config keys today's trainer lacks are dropped and listed. f844f216's are the staged
  loader's (`staged_batches`, `staged_selection_sha256`, `staged_ema_epochs`, `shape`), which set no population.
- `yardstick.py run` (GPU, one job per encoder): torch seeded first, then the encoder loads, as probe.py. Then come
  probe.py's fit and its three AUC reads, `score_joint` over the 684,681 round candidates (score_inverse.py's call),
  and score.py's table from sparse gathers (stats.py). It writes table.json in stage0.json's layout, plus the
  encoder, leakage, probe and cost.
- Statistics: score.py's. Rounds are sorted by (qid, depth). score.py iterated polars' unordered group_by, so its
  bootstrap intervals depend on a group order that wasn't recorded. Fed stage0_rounds.parquet in its stored order,
  stats.aggregate must reproduce stage0.json exactly, intervals included.
- Never-trained set: probe.py's s1p_val_only (S1-P's selection structures outside its training) minus the
  encoder's own training structures. For S1-P and S1-A this is probe.py's set.
- Unit tests: `tests/test_inverse_yardstick.py` checks the sparse edit scores, the noisy Tanimoto, the round table
  and the aggregation against score.py's dense code restated.

### Leakage, checked before the runs
- S1-P and S1-A share `refit/s1-novel-z` (244,726 training structures): 0 of the 688 z truths by ik14 and 0 by
  mol_id. All 688 are in its train_excluded_mols.
- f844f216 (`runs/inverse/guarded-w1-whole-source-v2/best.pt`, EMA 4,805; `docs/data.md`, the inverse2 line
  overview): its whole-source-v2 split trains on 640 of the 688 z truths by ik14 and 676 by mol_id. That is 321
  of the 344 paired-half truths, and only 12 of the 688 are in its train_excluded_mols. **f844f216 is in-sample on
  this yardstick.** It is run and reported flagged, as what an encoder that trained on these truths' spectra reads.
  It is not compared with the clean encoders.
- Other runs in runs/inverse/ aren't candidates. The PF b0/b1 cross-fit folds are closed at their gate, and the
  S2-ft arms stopped with no fold read.

### Runs
1. Parity: S1-P under the inv-score-9cf996e3 tree (stage 0's code, `CASMI_SRC`), then S1-P under this branch
   (main afc28572).
2. S1-P with probe seed 1, the probe-fit noise floor.
3. S1-A best (EMA 4,775), own domain.
4. f844f216 best (EMA 4,805), own domain, flagged in-sample.

### Predictions
Parity:
- S1-P under 9cf996e3 reproduces stage0.json to the rounding. The probe's AUCs, every guide's percentile and recall,
  and the intervals of the guides whose per-round values are equal all match. P = .7. The likely miss is the probe
  fit's GPU nondeterminism (atomics in backward): a few ±.001 differences in AUC and b_* values, with recall@1% moving
  by at most 1/274.
- Under main, inv_mean_own and joint_mean_own match stage 0's per row to within bf16 noise (|d| < 1e-2). The
  inv/joint recall@1% on inner_depth>=2 is within ±.01. P = .8. The probe matches as under 9cf996e3 only if main's
  InverseModel draws the same number of random values when it's constructed. Otherwise the probe's init differs and
  its AUCs move by about ±.003.

Inner rounds at depth >= 2 (274), recall@1% / percentile:

| encoder | inv_mean_own | joint_mean_own | b_edit | b_edit_pmi | AUC holdout / never-trained / z |
|---|---|---|---|---|---|
| S1-P (reference) | .109 / .778 | .135 / .798 | .230 / .872 | .058 / .649 | .822 / .820 / .720 |
| S1-P probe seed 1 | same | same | ±.02 | ±.02 / ±.01 | ±.003 |
| S1-A | .09 [.05, .14] / .76 | .11 [.07, .16] / .78 | .22 / .87 | .05 [.02, .09] / .64 [.60, .68] | .82 / .81 / .71 |
| f844f216 (in-sample) | .25 [.15, .40] / .88 | .30 / .90 | .30 / .89 | .15 [.08, .25] / .75 | .82 / .82 / .80 |

- S1-A sits a little below S1-P on inv and joint, as on np113 (.274 against .392 own). S1-A's z queries are z_np
  and z_other, under their own domain token, and the token's population prior is what S1-P removed.
- b_edit_pmi stays at or below .09 recall@1% for both clean encoders, well under the prior's .255. P = .85. That would
  make the stage-0 null a property of this encoder family's objective, not of S1-P's checkpoint.
- f844f216 in-sample: the z-truth AUC rises toward its in-distribution level, and b_edit_pmi rises (P = .7), because
  the encoder has seen these truths' spectra paired with these structures. If it doesn't rise, even in-sample
  embeddings don't carry edit-level bit evidence. That would point at the embedding (a contrastive objective that
  only separates whole structures), not at novelty.

Prior-only and noisy rungs are encoder-free: b_edit_prior .255 / .860, noisy-.1 .234, noisy-.3 .883 on every
encoder's table, identical by construction.

### Cost, predicted
Before (stage 0's chain, per encoder): the probe job takes 64 s wall on GPU, 57 s in-process (it recomputes 120k
switch fingerprints). score_inverse score takes 64 s on GPU (46.5 s scoring, 7.72 GiB reserved, anon 3.6 GiB).
score.py takes 274 s on 1 CPU (2.25 GB), recomputing 767k switch fingerprints per row set. That's three jobs, and each
script has to be edited to name the checkpoint and tree. Total: about 128 GPU-job-s plus 274 CPU-s.

After, per encoder:
- `trainset`: about 15 s on 1 CPU, 1.3 GB.
- `run`, one GPU job: load 5 s, embed 120k + 1.8k spectra 10 s, probe fit 15 s, AUC reads 3 s, score_joint 55 s,
  table 5 s. That's about 95 s wall (90-150). Peak anon 4.5 GiB (declared 6 GiB host), VRAM 7.7 GiB reserved
  (declared 9 GiB).
- Analytic minimum: the GPU work is the encoder on 122k spectra, the probe's 3,300 small steps (about 2-3 s), and
  the inverse on 684,681 molecules and 1.77M pairs. score_joint's 38k pairs/s is the inverse scorer's own rate, which
  inverse-score-fast owns. The yardstick's own overhead past score_joint and the embeddings should be under 15 s:
  the probe fit is launch-bound, and the CSR gathers cover about 50M entries per guide.
- The build, once: about 900k distinct structures, switch fingerprints on 4 workers in about 90 s. The CSR pass
  takes about 20 s and probe-set selection plus query spectra about 15 s, so about 2.5 min wall and 6 CPU-min, peak
  RSS about 1.5 GB (declared 4 GB).

---
date: 2026-11-23
line: inverse2
arm: inverse-yardstick
status: completed
result: yardstick reproduces stage0.json (probe logits bitwise, every mean/recall equal; CIs equal on score.py's round order); inner_depth>=2 recall@1% inv/joint/b_edit_pmi: S1-P .109/.135/.058, S1-A .120/.150/.047, f844f216 in-sample (676/688 z truths trained) .394/.376/.051; probe-seed noise on b_edit_pmi +-.02; per encoder one 53 s GPU lease vs ~128 GPU-s + 274 CPU-s before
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

## 2026-11-23: results (jobs: build 24245, then 24319 after the red-team's fixes; trainset 24328-24330; GPU runs 24332 s1p, 24333 s1p under 9cf996e3, 24335 s1a, 24336 f844f216, 24337 s1p probe seed 1; snapshot bcb83ad2f0b9)

Outputs: `data/tmp/inverse_yardstick_20261123/runs/<name>/table.json` (stage0.json layout plus encoder, leakage,
probe, cost); parity scripts in `data/tmp/inverse_yardstick_20261123/parity/`.

### Parity with stage0.json
- CPU (`parity/cpu_parity.py`, job 24249). This takes stage 0's own probe logits and S1-P columns, runs them through
  the cache and stats.py, and compares:
  - every per-round value of all 14 guides and their r1/r64 flags is equal to stage0_rounds.parquet (max abs
    difference 0);
  - bit_freq and the AUC report are equal;
  - stats.aggregate on stage0_rounds.parquet's stored order reproduces stage0.json exactly, intervals included.
  - On the harness's own (qid, depth) round order, 56 interval bounds differ by at most .003. Everything else is
    equal. score.py's order came from polars' unordered group_by.
- GPU, S1-P under this branch (main afc28572 code, 24332):
  - probe logits are bitwise equal to stage 0's, and so are the 30 epochs, best BCE .06088 and AUCs .822 / .820 / .720;
  - inv_mean_own is within 7.6e-6 of stage 0's on every row;
  - joint_mean_own is within .026 (main's cross head runs its last block for the condition token alone, 972a9107);
  - every percentile, recall@1% and recall@64 in every split equals stage0.json.
- GPU, S1-P under the inv-score-9cf996e3 tree (24333): the same, with joint within 7.6e-6 (99.5% of rows bitwise
  equal, the rest GPU nondeterminism at the ulp).
- The parity prediction (P .7, misses expected in the probe fit) was too cautious: the probe fit is deterministic.

### Leakage (`table.json` `leakage`; by mol_id or ik14)
- S1-P and S1-A: of the 688 z truths, 0 are in training, 0 in validation and 0 decoy-eligible (all held out).
  The probe's 118,396 training structures are all S1 training structures.
- f844f216: 676 of the 688 z truths are training positives (336 of the 344 in the paired half), 1 is in validation,
  and 213 round candidates are training structures. **In-sample: reported flagged, not compared.**

### Table: inner rounds at depth >= 2 (274), recall@1% / percentile [95% CI]
| encoder | inv_mean_own | joint_mean_own | b_edit | b_edit_pmi (spectral) | AUC holdout / never-trained (n 738) / z |
|---|---|---|---|---|---|
| S1-P | .109 / .778 [.752, .803] | .135 / .798 [.772, .823] | .230 / .872 | .058 / .649 [.613, .685] | .822 / .820 / .720 |
| S1-P, probe seed 1 | .109 / .778 | .135 / .798 | .230 / .873 | .080 / .644 [.609, .680] | .822 / .820 / .721 |
| S1-A | .120 / .779 [.751, .806] | .150 / .794 [.767, .821] | .219 / .878 | .047 / .669 [.635, .703] | .820 / .817 / .727 |
| f844f216 (in-sample) | .394 / .892 [.870, .913] | .376 / .901 [.880, .920] | .223 / .878 | .051 / .686 [.655, .719] | .820 / .818 / .732 |

The references are the same for every encoder: prior-only b_edit_prior .255 / .860, noisy-.1 .234 / .904,
noisy-.3 .883 / .995.

Inner rounds, all depths (431), recall@1% / percentile:

| encoder | inv | joint | b_edit_pmi |
|---|---|---|---|
| S1-P | .142 / .789 | .188 / .809 | .063 / .632 |
| S1-A | .148 / .794 | .204 / .810 | .046 / .647 |
| f844f216 (in-sample) | .406 / .893 | .413 / .901 | .051 / .655 |

The references at all depths: prior .218 / .836, noisy-.1 .332, noisy-.3 .912.

The encoders' usual metrics (2026-11-22_inverse2_s1-domain-decoupling, joint_mean, catalogue keys):

| encoder | np113 own | np113 qtof | e517 own |
|---|---|---|---|
| S1-P | .392 | - | .794 |
| S1-A | .274 | .426 | .796 |
| f844f216 | .258 | .419 | .794 |

### Read
- **The probe-fit noise floor** is wider than predicted on recall. Seed 1 moves S1-P's b_edit_pmi recall@1% from .058
  to .080 (6 of 274 rounds) and its percentile by .005. The AUCs move by at most .001. Between encoders, a
  b_edit_pmi difference under about .03 recall, or .02 percentile, isn't resolved.
- **S1-A against S1-P** is within noise on every guide. inv is .120 against .109 and joint .150 against .135, with
  overlapping intervals. b_edit_pmi is .047 / .669 against .058 / .649, and the z-truth AUC is .727 against .720.
  The domain token, which separates them by +.118 on np113, doesn't separate them here. The prediction (S1-A a little
  below S1-P on inv/joint) missed in sign, but by less than the noise.
- **f844f216, in-sample.** Training on 676 of these truths lifts the whole-structure scores to .39 / .38 recall@1% (from
  .11-.15). Yet the probe's z-truth AUC rises only to .732, and b_edit_pmi stays at .051 / .686. Even an encoder
  trained on these truths' own spectra carries no per-bit evidence, readable from the pooled embedding, that orders
  close edits. Its in-sample gain comes through the joint spectrum-molecule match, not through bit-level content of
  the spectrum embedding. The prediction (b_edit_pmi rises, P .7) missed. That points at the objective: a contrastive
  loss over whole structures with formula-matched decoys has no term that rewards an embedding resolving the bits one
  edit changes.
- The registered b_edit_pmi <= .09 for both clean encoders holds (.058, .047).

### Cost
Before, per encoder (stage 0's chain), with the checkpoint and tree edited into three scripts:
- probe 64 s GPU lease (57 s in-process, including RDKit on 120k structures);
- score_inverse score 64 s GPU lease;
- score.py 274 s on 1 CPU (RDKit on 767k structures);
- total about 128 GPU-lease-s plus 274 CPU-s.

After, per encoder:
- `trainset`: 13-23 s on 1 CPU, 1.2 GB.
- `run`: one lease of 52-59 s wall, 48-54 s in-process, CPU 84-120 s, anon peak 3.3-3.4 GiB (4.4 under 9cf996e3),
  6.57 GiB VRAM reserved. In-process that is load 0.8 s, embed 13 s, probe fit 3-6 s, AUC reads 1.4 s,
  score_joint 29-32 s, table 3.4 s.
- The build is once: 90 s, 0.99 GB, 4 workers.

Against the analytic minimum: 45 of 53 s is GPU work (embedding, fit, scoring), and the harness's own overhead is
about 6 s (load, AUC reads, table). Embedding 122k spectra in 13 s is the next target. That's 9k spectra/s, CPU
collation-bound in `embed_spectra`, so a per-encoder-free packed spectra cache would cut it.

GPU busy: the snapshot's rss.py predates the busy print. gpulog's co-running sets that contain these leases read
48-62% busy (18-84% across sets; the card was shared). rss.py didn't sample VRAM for these scopes ("peak 0%"), so
torch's 6.57 GiB reserved is the measured peak. Declare 8.2 GiB (x1.25) and 4.5 GiB host from now on. Several
encoders can share one lease, as the 20:00 rule asks; `run` is about 50 s each.

### Red-team (sub-agent, given the code; findings fixed in 4415d9f3)
- The statistics were confirmed exact.
- Fixed: leakage now covers validation structures and decoy eligibility (z truths not held out), and matches by
  mol_id or ik14, as does the never-trained filter.
- Fixed: `trainset` records the checkpoint's sha256 and `run` asserts it. Config keys that were dropped or defaulted
  are listed, and so are the initialisers.
- Fixed: unfeaturised candidates are nulled, as score_inverse.py does, and encoders without a cross head run with
  inv only. The probe join keeps its order explicitly.
- Open:
  - the probe always trains on S1-P's split (an encoder of another split reads a partly out-of-sample holdout;
    `probe_train_structures_trained` reports the share);
  - domain-conditioned encoders are conditioned as unseen library at serve_domain (`--domain` overrides; columns keep
    the `_own` suffix);
  - an old checkpoint's population is re-derived by today's trainer (f844f216's matched its saved split).

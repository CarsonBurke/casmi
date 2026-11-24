---
date: 2026-10-06
line: legacy
arm: one-model-and-the-np-release-through-stage-2
status: completed
result: np release through stage 2 +0.017 offline (CI +.004..+.032) but LB .454 vs .465 after Kaggle's rescore (.442 vs .466 as read on 10-07); omni/edge scorers and v6 critic tie the readout chain (v6 dev502 .5878 vs base .5885)
topics: omni, np-chemistry, shortcut-leakage
moved_from: ABLATIONS.md line 1640 at b2b89c7b
---
### One model (critic v5, v6) and the np release, through stage 2 (2026-10-06)

Code in the `omni` worktree (`casmi.critic`, `casmi.omni`), uncommitted. Stage-2 numbers are single fits unless
said, same ranker code, so differences under about 0.01 are ties.

**Scorers beside the likelihood, production queries** (stage 1 `ranked_v3_frag_hn_nosid`):

| stage-2 input | headline | against the readout chain (0.5205) |
|---|---|---|
| `fwd_ll` only | 0.5089 | −0.012 |
| + edge scorer v1 (`runs/omni/a2`) | 0.5246 | +0.004 (90 % −0.013..+0.021) |
| + edge scorer v2 (`runs/omni/v2`) | 0.5250 | +0.005 (−0.010..+0.019) |
| + edge scorer v3 (`runs/omni/v3`) | 0.5250 | tie |
| `joint-rank-mined` forward head in place of fwd-v2 | – | +0.001 against fwd-v2: tie |
| `v3_mined8` inverse (mined decoys) | stage 1 +0.011, stage 2 −0.001 | not adopted |

Three architectures of per-candidate scorer over the forward model's states land on the readout's level: what the
readout added (+0.012 to +0.016 over the likelihood) is what there is to take from this evidence on these lists.

**The np release through the pipeline** (`v3_frag_npv`: folds 2-4 of the np pool released and boosted, folds 0-1
held out; rankers refitted on `data/tmp/npfold/queries_npv.parquet`, which drops the released np queries):

| | `v3_frag` chain | `v3_frag_npv` chain |
|---|---|---|
| stage 1 | about 0.474 | 0.4656 (−0.008) |
| stage 2 (fwd-v2 likelihood + readout) | – | 0.5234, paired **+0.017** (90 % +0.004..+0.032, p 0.987) |

- The inverse score alone moved held-out np ranking 0.09 -> 0.36; about a twentieth of that survives the priors,
  analogs and forward evidence of the rankers, on 102 np queries. Submitted as `v3frag_npv_s2` (56897735; kernel
  `marvintmb/casmi-submit-npv-s2`, overlay `casmi-overlay-npv-s2`, test spectra conditioned as
  `enveda-np-examples` through `data/models/unseen_lib`).
- A joint fold model (`joint-npf0`) scored its fold 0.446 against the inverse-only fold model's 0.385.
- **Leaderboard: 0.442** (2026-10-07), against 0.466 for `v3frag_s2` and 0.458 for the readout chain. Three chains in
  a row gained offline (+0.011, +0.017 paired) and scored lower in public. At an sd of about 0.04 a submission that
  does not separate them from noise, but the offline headline has now not predicted the sign three times: treat
  the np release as unconfirmed on the hidden test, not as adopted.

**Critic v5 (`runs/critic/one_f0`) and v6 (`runs/critic/v6_f01`)**: one network, nothing frozen, list-wise ranking
over real shortlists beside the fragment likelihood and a retrieval view; v6 splits the ion heads by objective.

| score alone, MRR@25 on real shortlists | np held-out | pub400 |
|---|---|---|
| inverse `v3_frag` | 0.132 | 0.271 |
| inverse `v3_frag_npv` | 0.378 | 0.296 |
| fwd-v2 likelihood | 0.358 | 0.378 |
| readout2 | 0.391 | 0.406 |
| critic v5 (fold 0) | 0.398 | 0.407 |

v6 on folds 0-1, strict (missing truths count zero), common candidates: 0.347 against readout2 0.269 (+0.079,
90 % +0.020..+0.138); selected on those same queries.

v6 at stage 2, 502 dev queries (`data/tmp/v4/queries_dev502.parquet`, `data/tmp/v4/s2_v6.sh`):

| | base | + readout | + v6 critic |
|---|---|---|---|
| headline | 0.5885 | 0.5859 | 0.5878 (against base −0.001, 90 % −0.019..+0.018; against readout +0.002) |
| np C3 MRR (40 q) | 0.44 | | 0.51 (top 1 30 % -> 42.5 %) |
| np C2 MRR (46 q) | 0.79 | | 0.76 |
| pub C1 MRR | 0.77 | | 0.75 |

- Net tie, with the score moved from known structures to novel natural products. On 40 and 46 queries neither
  cell is established; the direction matches the standalone reading.
- Gradient opposition between likelihood and ranking: cosine −0.95..−0.995 on a shared forward head (old joint),
  −0.6..−0.8 in v5, off the heads in v6 but still about −0.24 in fragment states and −0.11 in the encoder.
- Both critics memorise the 199 boosted np structures (955 spectra) long before the lists are fitted: the number
  of natural products on the timsTOF binds, not the architecture.
- Not established: whether any of this beats the readout chain on the hidden test. Three scorer designs and two
  one-model designs tie it offline; the gain measured this week came from training data, not from architecture.

**Kaggle turnaround**: the kernel takes 116 min on the placeholder test (inverse 71.5, analogs 15, ranking 12,
pool 7, forward 6) and Kaggle then reruns it on the hidden test. The kernel now recognises the placeholder by a
hash of its rows and copies the sample submission (`CASMI_FULL=1` forces the full run), halving a submission.


### 2026-11-22 · correction: v3frag_npv_s2's public score is now .454; Kaggle rescored it after 10-07

- On 10-07, Kaggle's own listing gave 56897735 a public score of 0.442 (`data/tmp/v6n/submissions_latest.json`,
  written 10-07 16:41), and this record took its number from there.
- By 11-09, Kaggle's listing (`data/tmp/lb_history_20261109.csv`) showed **0.454** for it, and still does
  (`kaggle competitions submissions`, 2026-11-22). In the same window v3frag_s2 (56816780) moved from 0.466 to 0.465.
- So the board was rescored between 10-07 and 11-09. Both numbers are genuine Kaggle readings, from before and
  after the rescore. **Use .454.**
- The rescore moved npv_s2 by +.012 and v3frag_s2 by −.001, so it was not uniform across submissions. The cause is
  not recorded here.
- Corrected against the current board: npv_s2 .454 against v3frag_s2 .465, so the np release still lost on the
  board, by .011 rather than .024.

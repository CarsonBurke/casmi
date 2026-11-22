---
date: 2026-10-05
line: legacy
arm: mined-decoys-in-the-inverse-model
status: completed
result: mined decoys (12.76M rows) raise stage 1 +0.011 (.4702 -> .4813, p .82) but not stage 2 (-0.001, CI -.008..+.006); not adopted, miner and table kept
topics: inverse, retrieval-recall
moved_from: ABLATIONS.md line 1806 at b2b89c7b
---
### Mined decoys in the inverse model (2026-10-05)

`casmi.data.mined`: the 75.9M database structures inside any corpus structure's 10 ppm window embedded by
`v3_frag`; each structure's 48 best window structures by its mean spectrum embedding (`data/decoys/mined.parquet`,
12.76M rows, 7.73M structures; median Tanimoto to the owner 0.21, 76–90 % same formula, same profile for trained
and held-out owners). Trainer source `MINED`, `mined=N` decoy slots, `mined_retrieval=false` keeps them out of
the retrieval loss; validation set `val_mined` (biased against the mining checkpoint: trend only).

| run (best EMA by `val_hard_mrr`) | val | val_hard | val isomer | val_hard cross |
|---|---|---|---|---|
| `v3_frag` | 0.7605 | 0.6718 | 0.6960 | 0.6754 |
| `v3_hard8` | 0.7452 | 0.6772 | 0.6841 | 0.6856 |
| `v3_mined8` (8 of 15 slots mined) | 0.7512 | 0.6857 | 0.6832 | 0.6938 |
| `v3_mined8x` (mined in the cross loss only) | 0.7557 | 0.6919 | 0.6775 | 0.6999 |

Stage 1 on the eval (`ranked_v3_mined8_hn` against `ranked_v3_frag_hn_cur`, both on the current ranker code):
0.4813 against 0.4702, paired +0.011 (90 % −0.010..+0.030, p_better 0.82). Stage 2 (fwd-v2 per-peak dump and
readout on its own shortlist, 8 jittered fits, `ranked_v3_mined8_s2_readout_bag8` against
`ranked_v3_frag_s2_readout2_bag8`): single fits mean 0.5218 (sd 0.0012), mean score 0.5215 against 0.5225, paired
−0.001 (−0.008..+0.006, p_better 0.40). The stage-1 gain does not survive the forward rerank, as for LeJEPA and
the hard decoys: not adopted. `v3_mined8x` was not taken through the chain (validation differs by 0.006).
Kept: the miner, the table and the trainer options, for the generated-isomer groups and the unified score.


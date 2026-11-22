---
date: 2026-10-05
line: legacy
arm: forward-per-peak-readout-trained-out-of-fold-on-the-stage-2
status: completed
result: fwd-v2 per-peak readout adopted in stage 2: headline 0.5205 (+0.0115, CI +.0029..+.0207; 8-fit mean +0.011); np within-shortlist MRR +0.067; LB 0.458 vs v3frag_s2 0.466 (tie)
topics: ranker-gbdt, forward-model, neural-ranker
moved_from: ABLATIONS.md line 2022 at b2b89c7b
---
### Forward per-peak readout, trained out of fold on the stage-2 shortlists (2026-10-05, Path B)

`docs/combined_scorer.md`, Path B (worktree `rankfold`). Score = a * `fwd_ll` + sum over the query's peaks
of w_p h(x_cp), h an MLP of each (candidate, peak)'s item density, its contrast to the query's best
candidate at that peak, the share of candidates reaching the peak, and the peak's descriptors. Trained
listwise on the v3_frag stage-2 shortlists (top 500, multi-formula) with the stage-2 query weights, out
of fold on stage 2's folds; the output `fwd_readout` (against the query's best) is a stage-2 score. The
densities come from one dump of fwd-v2 over the shortlist (255M, `casmi.forward.score --peaks`).
Every arm uses the same re-scored forward table (`fwd_v2_pk`), so the comparison is free of the
scoring jitter in "Stage-2 sensitivity to its inputs".

Within the scored shortlist (out of fold, weighted MRR of the score alone):

| queries | `fwd_ll` | readout |
|---|---|---|
| trained (1,495) | 0.305 | 0.343 |
| np (236) | 0.230 | 0.296 |
| pub (1,259) | 0.331 | 0.359 |

Stage 2 (headline; paired against stage 2 without `fwd_readout`, 0.5089):

| readout | headline | paired diff | p_better |
|---|---|---|---|
| v1 (epoch chosen per fold on a hold-out) | 0.5143 | +0.0054 (−0.0066 to +0.0170) | 0.78 |
| v2 (fixed 20 epochs, cosine; red-team fixes) | **0.5205** | +0.0115 (+0.0029 to +0.0207) | 0.99 |

Weighted MRR by cell (base / v1 / v2): np C1 0.908 / 0.932 / 0.937, np C2 0.855 / 0.852 / 0.865,
np C3 0.177 / 0.190 / 0.190; pub C1 0.776 / 0.779 / 0.782, pub C2 0.686 / 0.690 / 0.696, pub C3
0.116 / 0.116 / 0.121.

- The score itself is clearly better than `fwd_ll` at ordering the shortlist, most on `np` (the test
  instrument): +0.067. That is the one measurement here without stage 2's amplification.
- Stage 2 takes it as its top features (v2: `fwd_readout` 0.27, `_pct` 0.26, `_gap` 0.06 of the gain),
  in place of `fwd_ll`'s.
- v1 and v2 have the same within-shortlist MRR but differ by 0.006 at stage 2: the sensitivity band
  again. Over 8 jittered fits each (see "Stage-2 sensitivity to its inputs"), the readout's stage 2
  averages 0.5217 against 0.5109 without it: **+0.011**, about 4 single-fit sds. Against this noise
  source the gain is solid; the query-sampling interval still applies on top. Unlike the scoring jitter, which moved the `pub` cells, the readout's gain is
  concentrated in the `np` cells, where the score itself gained most (np C1 +0.03, np C3 +0.013 in
  both versions). That consistency is the main reason to believe it; the `np` cells are small.
- On `rank_comb`'s forward head (the joint model trained with the in-model combined scorer, Path A),
  same shortlist (11611-11612): within-shortlist OOF MRR `fwd_ll` 0.305 -> readout 0.338 (np 0.179 ->
  0.271, pub 0.347 -> 0.360), against fwd-v2's readout 0.343. Stage 2 with its `fwd_ll`, `fwd_score`
  and readout: 0.5152, a single fit against fwd-v2's readout chain 0.5205 (−0.005, CI −0.023..+0.012),
  within one fit's noise. The joint head's isomer gains add nothing a readout over fwd-v2 lacks.
- Decision: adopt into stage 2 (`fwd_readout`, model `data/models/readout2_fwd_v2.pt`, boosters
  `ranker_v3_frag_s2_readout2`), pending an LB check.
- **LB 0.458 (2026-10-05)**, below v3frag_s2's 0.466. Kernel `casmi-submit-s2-readout`, overlay
  `casmi-overlay-s2-readout` (rehearsed 11610: 27.9 min, 14 GiB RSS, 400/400 answered). Refit of the LB
  calibration with all eleven scores (`casmi.studies.lb_calibration`): s2_readout is predicted 0.457
  (0.394–0.521) and lands on it; v3frag_s2 is predicted 0.451 and drew 0.466 (+0.015). Paired to e7 on
  the posterior composition: s2_readout +0.086, v3frag_s2 +0.080, so the calibrated eval still puts the
  readout about 0.006 ahead; one LB draw (about 130 molecules) cannot separate them. Within the shortlist
  the readout also beats `fwd_ll` on e180 C2 (0.878 -> 0.904), the pool whose dense spectra are most
  like the test's and which it never trained on, so the test's density shift does not visibly break it.
  For the final selection the readout chain is the better expected choice; the LB alone says tie. `casmi.submit --readout` wires it (test queries
  get the same dump; their score is the mean of the 5 fold readouts').


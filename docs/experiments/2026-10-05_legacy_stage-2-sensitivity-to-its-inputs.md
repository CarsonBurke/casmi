---
date: 2026-10-05
line: legacy
arm: stage-2-sensitivity-to-its-inputs
status: completed
result: stage-2 is deterministic but bf16 re-scoring of the same fwd-v2 moved headline 0.5164 -> 0.5089 (+0.0075 CI excludes 0); single-fit sd ~0.003, so single-fit diffs of 0.005-0.007 are within noise; bagging 8 fits adds <=0.001
topics: eval-protocol, ranker-gbdt
moved_from: ABLATIONS.md line 2080 at b2b89c7b
---
### Stage-2 sensitivity to its inputs (2026-10-05, analysis)

The rankfold code (`casmi.rank` with `query_folds` and `stage2_shortlist` factored out) was run with the
same inputs as `ranked_v3_frag_s2`, then with only the forward table replaced by a re-scoring of the
same fwd-v2 checkpoint (`fwd_v2_pk`, written by the per-peak dump run).

| forward table | headline | paired vs the re-scored table | p_better |
|---|---|---|---|
| re-scored `fwd_v2_pk` (`ranked_v3_frag_s2_rf`) | 0.5089 | – | – |
| original `fwd_v2` | 0.5164 | +0.0075 (+0.0004 to +0.0178) | 0.97 |

- Stage 2 is deterministic: rerun on the original table, it reproduces `ranked_v3_frag_s2` (0.516444)
  to the last digit.
- The two forward tables differ only by bf16 rounding in scoring (median |Δ`fwd_ll`| 0.001, correlation
  0.9999993; the code changes alter no score). That moved the headline by 0.0075, an "effect" whose
  paired interval excludes 0. LightGBM's splits and near-ties at the top of a query turn tiny input
  changes into different orderings, and the bootstrap, which resamples queries only, cannot see it.
- The spread, measured (`casmi.studies.s2_sensitivity`): stage 2 refitted 8 times, fit 0 on the
  inputs as they are and fits 1-7 with every forward column plus jitter drawn from the observed
  re-scoring differences (median |Δ| 0.001, sd 0.009: heavy-tailed).

  | stage 2 | fit 0 | single fits: mean, sd, range | mean score of 8 fits |
  |---|---|---|---|
  | without readout (`fwd_v2_pk`) | 0.5089 | 0.5109, 0.0029, 0.5076–0.5158 | 0.5106 |
  | with `fwd_readout` (readout v2) | 0.5205 | 0.5217, 0.0023, 0.5193–0.5262 | 0.5225 |

  The original table's 0.5164 lies at the top of the baseline's range: an unlucky re-scoring and a
  lucky original, about 0.0075 apart, from a sd of about 0.003.
- So single stage-2 differences of 0.005 to 0.007 are within the band: `joint-rank-comb` +0.007, its
  decoupled arm +0.005, libfix ±0.005. None is evidence either way on its own. That does not make those
  changes worthless; one fit cannot resolve them. Compare means over jittered fits instead.
- Averaging the 8 fits' scores (a bagged stage 2) adds about 0.000–0.001 over a single fit's mean:
  not worth 8x the boosters.


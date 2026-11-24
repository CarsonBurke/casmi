---
date: 2026-10-05
line: legacy
arm: known-or-novel-the-c3-truths-lose-to-database-candidates-not
status: completed
result: found C3 truths lose to known (database) candidates: np C3 MRR .405 overall vs .719 within source; oracle known-or-novel decision worth +0.071 (0.5205 -> 0.5916); no feature or classifier captures it (OOF AUC .78, bonus +0.003)
topics: c3-absent-truth, decision-layer-2q, catalogue-prior
moved_from: ABLATIONS.md line 1829 at b2b89c7b
---
### Known or novel: the C3 truths lose to database candidates, not to other generated ones (2026-10-05, analysis)

Scratch study `data/tmp/novelty/source_features.py` (CPU; stage 2 as `ranked_v3_frag_s2_readout2`, same folds,
weights and shortlist; its `base` arm reproduces 0.5205). "Known" = in PubChem, COCONUT, LOTUS or the library;
"novel" = generated only.

- Found truths, unweighted, rank overall against rank among the candidates of the truth's own source:

  | cell | found | MRR overall | MRR within source | top 1 overall | top 1 within source |
  |---|---|---|---|---|---|
  | np C3 | 84 | 0.405 | 0.719 | 0.20 | 0.63 |
  | pub C3 | 365 | 0.373 | 0.658 | 0.21 | 0.58 |
  | np / pub C2 | 113 / 770 | 0.862 / 0.755 | 0.862 / 0.768 | 0.78 / 0.65 | 0.78 / 0.66 |

  A found C3 truth is the best generated candidate about 60 % of the time; on average 21 (np) and 39 (pub)
  known candidates sit above it.
- Ceilings on the same scores (the stage-2 shortlist reordered by source, headline):

  | order | headline | np C3 (w) | pub C3 (w) |
  |---|---|---|---|
  | as ranked | 0.5205 | 0.190 | 0.121 |
  | the truth's source first (oracle) | **0.5916** | 0.427 | 0.216 |
  | known first, always | 0.4707 | 0 | 0.001 |
  | novel first, always | 0.1301 | 0.427 | 0.216 |

  A perfect per-query known-or-novel decision is worth +0.071 with today's models and pool, more than every
  ordering change tried so far together. All of C3 contributes 0.050 today.
- Not reached by features: stage 2 with each score read against the query's best known and best novel
  candidate (gaps, within-source percentiles, the best known candidate's levels) scores 0.5143 (−0.006, inside
  the single-fit band), though the trees use them heavily (`fwd_readout_spct`, `_kgap` top the gains). An
  oracle flag as a LightGBM feature gives only 0.5268: lambdarank barely uses a query-constant column, so that
  arm is not the ceiling; the reordering above is.
- Reading (tentative): the scores order candidates within a source well and carry little absolute evidence of
  whether any known candidate is right. The decision needs evidence that is comparable across queries
  (calibrated likelihood levels, what the best known candidate leaves unexplained), which the current
  relative scores and the lambdarank objective do not supply.
- The present evidence barely knows which queries are novel (`data/tmp/novelty/detect.py`: a query-level
  LightGBM classifier, out of fold, on the 1,495 found np/pub queries, 495 novel; per source the best, top-5
  mean, mean and spread of every score, and the novel-minus-known gaps):

  | features | OOF AUC | np | pub |
  |---|---|---|---|
  | all | 0.782 | 0.737 | 0.789 |
  | without the stage-2 score's | 0.690 | 0.662 | 0.693 |
  | forward scores only | 0.641 | 0.527 | 0.659 |
  | stage-2 score, best novel minus best known, alone | 0.786 | | |
  | `fwd_readout` gap alone / `fwd_ll` gap / `joint_mean` gap | 0.648 / 0.626 / 0.623 | | |
  | level of the best known candidate: `fwd_explained` / `ana_max` / `lib_sim_max` | 0.508 / 0.510 / 0.514 | | |

  Nearly all of the 0.78 is the stage-2 score's own gap, i.e. the decision stage 2 already makes. The
  classifier's log-odds added to the novel candidates' scores moves the headline by at most +0.003 over a
  grid (0.5233 against 0.5205), inside the single-fit band. The level at which the best known candidate
  explains the spectrum is the same whether the truth is known or novel (AUC 0.51): the best wrong known
  structure explains a spectrum as well as a right one does. So the +0.071 is not a combiner's to take; it
  needs base evidence that separates a right structure from its best wrong relative in absolute terms.
  Caveats: the classifier's features come from stage-2 scores that are out of fold only at the first
  level (an outer-training query's score was fitted on boosters that saw outer-test labels), so the AUC
  and the bonus are optimistic, which strengthens the negative reading and rules the classifier out as a
  component without nested cross-fitting; and it is trained on found truths only.
- "Novel first, always" is also an LB probe: its score is the hidden test's found-novel share times the RR
  among generated candidates, the quantity the calibration cannot separate from Z.


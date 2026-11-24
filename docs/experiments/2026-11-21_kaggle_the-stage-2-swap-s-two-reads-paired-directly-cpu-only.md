---
date: 2026-11-21
line: kaggle
arm: the-stage-2-swap-s-two-reads-paired-directly-cpu-only
status: completed
result: stage-2 swap reads paired: omni-full model read +.0080 (class mix) vs kaggle release harness +.0239 (posterior mix) differ by population mix (+.0099) and OOF fit noise (+.0055, np); registered .516 [.49,.55] stands
topics: kaggle-serving, eval-protocol, neural-ranker
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24810 at b2b89c7b
---
### 2026-11-21 · kaggle: the stage-2 swap's two reads paired directly (lead's request) · CPU only

The question: why kaggle's release-harness read (S2o-nbL − W1 stage 2, posterior mix +.024) is larger than
omni-full's model-level read (about +.010).
- Method: `scripts/kaggle/swap_split.py`, run from the omni-full worktree against its `readout`/`regime` and `casmi.bench
  query_rr`. Same 2,749 bench v3 dev queries; qid 910 is dropped because Astra's matrix lacks its issued weight-2 list.
  Outputs: `data/tmp/kaggle_20261121/swap_split/` (`split.csv`, `cells.csv`, `per_query.parquet`, `checks.json`).
- Factors, one at a time:

| factor | omni-full class mix (C1 .22 / C2 .55 / C3 .19) | eval-uniform | posterior pool mix | pub / np / e180 |
|---|---|---|---|---|
| omni-full's read: shortlist, readout OOF | +.0080 | +.0149 | +.0179 | +.011 / +.025 / +.018 |
| 1. model: W1's boosters against stage2_q | 0 by identity | | | |
| 2. mix: class mix to posterior | | | +.0099 | |
| 3. fit: shipped-recipe OOF against readout OOF | +.0014 | +.0014 | +.0055 | .000 / +.013 / +.001 |
| 4. measure: shortlist against released top 25 (no inserts) | .0000 | .0000 | .0000 | exactly 0 on every query |
| 5. inserts: interaction with the swap | +.0011 | +.0004 | +.0005 | |
| kaggle's read: released with inserts, shipped OOF | +.0105 | +.0167 | +.0239 | +.012 / +.038 / +.019 |

- Model factor: bench's `stage2_q` is `weight2_score` from the same eval lists that .510 issues from, and bench's
  `release` RR equals the .510 replay on every query. omni-full's stage2_q is W1's stage 2 + 2q, not a refit.
- Measure factor: on the same score, writer's released list without inserts gives exactly the shortlist RR, for W1
  and for S2o-nbL alike.
- Fit factor: two OOF fits of the same S2o-nbL recipe. omni-full's readout arm (`readout.oof_scores`) and the shipped
  recipe's (`ship/parity_nbl_dev.parquet`, which writer reads) correlate .996 per row, max |Δ| 1.13. They rank the
  truth differently in 211 queries. The net is almost all np (26 queries, np C2/C3) and is fit noise: column order
  and bagging fractions of .8, omni-full's red-team caveat.
- Chain against direct: S2o-lm − stage2_q (+.0065) plus S2o-nbL − S2o-lm (+.0015) equals the direct +.0080 at class
  mix (additive per query). omni-full's quoted +.007 and +.003 were reads at the stand-in mix.

**Which base is right.** Neither has a measurement bias. Both are the same quantity under different population
weights and different fits.
- The mix difference is a population assumption: the posterior's pub/np split is its prior. On pub alone the swap is
  +.011 under both fits; on np it is +.025 to +.037.
- The fit difference is noise between two OOF fits. Their average at the posterior mix is +.021 (+.0005 for inserts),
  and about +.009 at class mix.
- For the registration: with the guard (−.005) the posterior offline is about +.016, and through k = .23–.49 that is
  +.004 to +.008, public .514–.518. The registered .516 [.49, .55] stands. The release-harness base (+.023 after the
  guard) carries about +.0025 of np fit noise on top of that.


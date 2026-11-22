---
date: 2026-11-08
line: legacy
arm: same-formula-list-objective-for-the-inverse-model
status: legacy
result: pre-registration only: same-formula list objective fine-tune of v3_mined8x (~75 GPU-min est); read in 2026-11-10_legacy_result-sf-lists-a-inverse-through-w1-s-chain.md (np Stage 2 +.0351)
topics: inverse, domain-token, training-recipe
moved_from: ABLATIONS.md line 8963 at b2b89c7b
---
## 2026-11-08: same-formula list objective for the inverse model (planned; GPU estimate before training)

The A3 inverse (`v3_mined8x`) is trained on in-batch retrieval plus a 16-slot cross softmax. Serving instead ranks
about 450 same-formula candidates per query, 71–72 % of them generated near-isomers, with every spectrum
conditioned as library "unknown". The timsTOF domain token is an enveda-180 identity: every timsTOF training
spectrum is enveda-180, and library dropout never drops the domain. On npx, a frozen qtof swap gains +.069.

The new `objective="lists"` (`casmi.inverse.lists`) fine-tunes from `v3_mined8x` (EMA, step 6156).
- **Groups.** Each group is an anchor plus up to 3 training structures of its formula, up to 4 spectra between them.
- **Shared list.** Each group shares one 24-molecule list: its own structures, then rivals.
  - ANCE: 50 % of the rival slots, re-mined at steps 0 and 1500 by the current retrieval score.
  - Generated same-formula near-isomers: 60 % of the rest.
  - Database: the remainder (hard, mined same-formula, formula decoys and training classmates).
- **Loss.** List CE of retrieval + cross, plus 0.5 CE of each part alone, plus 0.25 in-batch retrieval CE.
- **Sampling.** Anchors are novelty-balanced (b = .5 over leave-one-out training-proximity bins).
- **Domain dropout.** New `domain_dropout` = .1 drops library and domain jointly to "unknown". `serve_domain` is
  set to "unknown" a priori, not selected on npx.
- **Validation.** Selection is on `val_sf_mrr` (same-formula decoys of every kind) under serving conditioning.
  The npx slice is logged as native / qtof / unknown domain, and the step-0 evaluation of `v3_mined8x` is the
  paired baseline.
- **Exclusions.** The negative-exclusion manifest is extended to the mined and generated tables:
  `data/tmp/inv_sameformula_20261108/exclusions`.

Estimated GPU-minutes:

| Item | Estimate |
|---|---|
| Training, 3,000 steps in 3 chained ≤15-min jobs (about 13 train, 6 mining, 5 eval, 12 startup/compile) | ≤ 45 |
| Scoring the full 41.5M-row guided pool for the readout and the Stage-1 check | ~20 |
| Optional: `v3_mined8x` qtof-swap on the 23.3M same-formula rows | ~10 |
| **Total** | **~75** |


---
date: 2026-11-22
line: inverse2
arm: item-2-pre-registration
status: planned
result: pre-registration only: lists-objective fine-tune of f844f216 (24-molecule ANCE-mined, generated and database rival lists, guarded splits); predicts np113 C2 +.06 [+.01,+.11], pub NP-member C2 +.04, e180 C2 -.01 [-.03,+.01], stage 2 np C2 +.01 [-.01,+.03]; no read in this record
topics: inverse, training-recipe
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Item 2, pre-registration (design and predictions; held until invfast's trainer path lands)

Treatment: fine-tune f844f216 (EMA 4,805) with `objective="lists"` (`casmi.inverse.lists`: groups of same-formula
training structures sharing a 24-molecule list of ANCE-mined, generated and database rivals; joint-score list CE),
guarded splits (bench's whole-source v2) and strict negatives extended to the mined and generated tables (masks
rebuilt against bench's protected keys and red-teamed by an independent subagent before queueing). Domain settings
unchanged from f844f216 (domain_dropout 0, serve_domain "") so the read isolates the objective; selection on
`val_sf_mrr`. Control: f844f216 on identical rows. Reason for the priority (omni-full, common.md 7833c44): NP truths
lose to ordinary database rivals of their formula, which the list objective puts in every list, while the contrastive
recipe trains against 15 random same-formula isomers (median Tanimoto .16).
Predictions, joint_mean, catalogued keys, as issued (best of spellings), paired vs f844f216:
- bench v3 np C2 (113, all NP-database members): +.06 [+.01, +.11]; all keys +.05 [.00, +.10].
- pub C2 truths that are NP-database members: +.04 [.00, +.08]; non-members +.02 [-.01, +.05].
- e180 C2: -.01 [-.03, +.01].
- Canonical-drawing read: same signs, magnitudes within .01 of the issued read.
- Through stage 2 (S2o-nbL refit with the f844f216 columns replaced, against the same refit with f844f216's):
  np C2 +.01 [-.01, +.03], pub C2 +.005, e180 0 +- .01. History: the 11-08 list objective's raw +.249 reached +.035
  at stage 2, so I expect most of the standalone gain to wash out unless it changes which rows survive.


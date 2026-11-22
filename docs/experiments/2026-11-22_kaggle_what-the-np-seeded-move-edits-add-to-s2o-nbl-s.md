---
date: 2026-11-22
line: kaggle
arm: what-the-np-seeded-move-edits-add-to-s2o-nbl-s
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30641 at b2b89c7b
---
### 2026-11-22 · kaggle: what the NP-seeded (unguided) move edits add to S2o-nbL's answers (lead's low-priority audit, d619e16c) · CPU only

`scripts/kaggle/move_edit_audit.py` → `data/tmp/kaggle_20261122/move_edit/report.json`. Bench v3 dev, the lab incumbent
`inc`@600 out of fold, scores held fixed. Each query's answers are its distinct metric keys ordered by their best
remaining drawing, RR@25 best of spellings, paired, by pool × truth NP-database membership.
- **Which rows are the edits' own.** All 36,155 database-member unguided move products in the shortlist were also
  returned by retrieval (`data/eval_v2/candidates.parquet`), so dropping the edits doesn't remove them. A first pass that
  dropped every unguided move row read −.024 [−.034, −.016] on pub/member. It was removing retrieved candidates, which is
  not what dropping the edits does, so that read is void. The edits' own rows are the move products retrieval didn't
  return: 6,986,107 of the pool's 41,518,496 (16.8%), and 28,566 of the shortlist's 1,370,803 (2.1%), carrying 14 truths.
- **Dropping them** (Δ RR, 90% bootstrap, queries worse/better):

  | stratum | n | Δ | worse/better |
  |---|---|---|---|
  | e180 / non-member | 1000 | .0000 | 0/0 |
  | np / member | 153 | +.0001 [.0000, +.0002] | 0/1 |
  | np / non-member | 97 | .0000 | 0/0 |
  | pub / member | 897 | +.0009 [.0000, +.0026] | 0/3 |
  | pub / non-member | 603 | +.0008 [−.0008, +.0026] | 1/12 |
- **Reading.** At stage 2 the edits' own products are rivals, not answers: none of their 14 truths reaches a top-25 that
  dropping them would cost. The serving cost is 16.8% of the pool's rows through stage 1 (inverse, library, analogs,
  ranker: on Kaggle about 6,800 s for 5.6M rows, so roughly 10–19 min of T4 if the share holds there).
- **Not read.** Stage 1's top-500 refill when the rows leave, and the context features' shift. Both are second order at
  2.1% of the shortlist, and both are paid for only by a stage-1 refit. Absent truths: these rows are the only
  database-free supply from unguided moves, and they place no truth.
- **Proposal to the lead:** drop the unguided move edits from the served pool at the next release that refits stage 1
  (keep guided moves). Not as a standalone kernel change: stage 1 was fit with them in its pool.



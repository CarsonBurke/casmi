---
date: 2026-11-21
line: ranker
arm: keeping-e180-held-out-amendment
status: legacy
result: amendment: e180 blind by default (looks logged to e180_looks.jsonl), at most 3 shortlisted candidates read on e180, winner's np/pub deltas quoted from a fresh refit with re-drawn family folds
topics: ranker-gbdt, eval-protocol, dev-panels
moved_from: ABLATIONS.md line 28908 at b2b89c7b
---
### 2026-11-21 · ranker: keeping e180 held out · amendment (lead's e180 budget and winner's curse)

Selection follows the per-population rule above (d119b47). The lead's later reply named boardw, a mixed number; the
per-population rule stands unless the lead overrides d119b47. The lead's two additions apply as follows.
- **e180 is blind by default.** `lab.py read` and `curve` show e180, and so the guard, only with `--e180 WHY`. Every
  such read is appended to `data/tmp/ranker_20261121/e180_looks.jsonl`, which holds the record of looks.
  - Earlier looks, backfilled: phase A and the λ curves (5 arms, every rung); the diagnosis fork's attribution; the
    per-population re-read (fam-m1@200/1000, m1-l2_100@600, fam@2000); the m1-e180 curve; and the lead's
    inc-noguide diagnostic.
  - `fam`@2000 is therefore not a fresh e180 read. It passed the guard on a look that was diagnostic, not part of a
    pre-declared shortlist.
- **The shortlist.** After tier 2 and the seed reads, I declare, committed, an ordered shortlist of at most 3
  candidates from the np/pub selection reads: the winner plus up to 2 structurally different runners-up. e180 is read
  for those only, and the first that passes the guard ships. If none passes, that is the finding; there is no fourth.
  m1-e180, which trains on e180, is a separate question with the lead (is e180 release training data?).
- **The winner's curse.** The shortlisted winner's np/pub deltas are quoted from a fresh refit with re-drawn family
  folds (`Arm.fold_seed`; seed 7 moves 59% of queries at equal balance), not from the selection-time OOF. The
  selection-time and fresh values are reported side by side; their gap measures selection bias plus fold noise. Seed
  noise (`*-s1`, `*-s2`) is read separately, so the two can be told apart.


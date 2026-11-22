---
date: 2026-11-21
line: ranker
arm: red-team-of-the-e180-in-training-harness-findings-and
status: legacy
result: unknown
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 29190 at b2b89c7b
---
### 2026-11-21 · ranker: red-team of the e180-in-training harness · findings and fixes

An independent review of 7211ae66/03a2b3f1 found no fold leak.
- Training rows and cleared copies are filtered by the query's fold before the copy qid offset. e180 has no member
  queries, so it has no copies.
- Scored-but-untrained queries share their family's fold, and no family is split.
- The stratified `family_folds` equals the plain one for one stratum (seeds 0, 7, 11) and handles empty strata.

Fixed:
- The guard labelled a read by its reference alone. `e-m1` read against `inc` printed a TRANSFER pass. The gate now
  covers only e180-trained arms against `e-inc`, and the transfer read only held-out arms against `inc`. A bag
  mixing the two setups is refused (`trains_e180`).
- `fit.json` now records the fold assignment's sha256 and trained queries per pool and fold. `m1-e180` predates
  that; it ran on the stored folds, with trained e180 per fold [3, 293, 5, 310, 3].

For the lead, not changed:
- The incumbent's class weights drop the mass of trainable queries with no truth in the shortlist.
  `query_weights` normalises classes over trainable queries, and `has_pos` filters afterwards.
- C3 trains at .278 of the mass against class_mix .39 in `inc`, and at .216 in `e-inc`.
  - Only 109 of e180's 459 trainable C3 queries have a positive.
  - e180 also takes a third of the C2 and C3 base mass: pub C2 goes from .421 to .224 and np C3 from .148 to .110.
- So adding e180 at pool weight 1 halves pub C2's share. That is a recipe choice in the e-setup, kept as is so
  `e-inc` stays the incumbent's rule.
- An arm that renormalises class totals after the `has_pos` filter would test it.

Open, can't be verified from the lab:
- Some upstream models feeding stage 2 may have trained on e180: stage 1 (query folds), the guided seeding, and
  the measured-alignment adapter, whose identities are 68.6% Enveda-180 (ABLATIONS:4621).
- Stage 2 training on e180 can learn such a leak on e180. The e-setup's e180 OOF read assumes it doesn't.


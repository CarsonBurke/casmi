---
date: 2026-11-21
line: ranker
arm: stage-1-s-score-as-a-stage-2-feature-audit-ess-pre
status: legacy
result: audit: stage 1's sibling credit not detectable (stage1-minus-served gap more negative with siblings); obscurity-weight ESS np/C2 21 of 113, pub/C2 99 of 779; stacking s1 pre-registered (pub/C1 +.000 to +.015)
topics: ranker-gbdt, eval-protocol, dev-panels
moved_from: ABLATIONS.md line 31366 at b2b89c7b
---
### 2026-11-21 · ranker: stage 1's score as a stage-2 feature (lead's lost-25, 872e457a) · audit, ESS, pre-registration

**(a) Audit: bench's stage 1 is not out of fold on the lab's family folds.**
- STAGE_ONE is `eval_v2g/ranked_v3_frag_hn_nosid.parquet`, W1's guided stage 1 (`data/tmp/guided/chain.sh`). It is
  `casmi.rank` over the same 2,749 dev queries, trained on np and pub, scored out of fold on random query folds
  (`rank.query_folds(2749, 5, 0)`: the table carries no fold column).
- So a query's formula and Tanimoto siblings in other stage-1 folds trained the model that scored it.
- **The sibling credit is not detectable** (`diag/stage1_audit.py`).
  - Stage 1 minus served (e-m1@800, +2q both) is split by whether the query's family has a trained member in another
    stage-1 fold.
  - Served is family-fold OOF, so its own sibling effect is family ease. The difference of differences is stage 1's
    sibling credit.

| cell | sibling n, stage 1 − served | none n, stage 1 − served | sibling credit |
|---|---|---|---|
| pub/C1 | 35, −.008 [−.080, +.069] | 101, +.035 [−.017, +.089] | −.043 |
| pub/C2 | 212, −.081 [−.127, −.048] | 567, −.072 [−.094, −.051] | −.009 |
| np/C2 | 36, −.124 | 77, −.069 | −.055 |
| pub/C3 | 155, −.237 | 430, −.155 | −.082 |

- Every point is negative: stage 1 gains less from siblings than served does, not more.
  - Served's own sibling gain on C3 is the guided-route mechanism, already diagnosed: routes are seeded by this same
    stage 1.
  - So the .763 on pub/C1 is not visibly inflated. Stage 1's edge there sits in queries without siblings.
- The precondition still fails as stated, and a fix is cheap. **Stage 1 is refit on e-m1's own folds** (`arm_folds`,
  family folds stratified by pool): `s1fam/`, the W1 recipe and inputs, current `casmi.rank` with `--fold-map`, CPU,
  8 threads.
  - The refit's per-cell MRR against the stored stage 1 is a second audit read. Code drift since October confounds it,
    so it is read alongside the sibling split above, not alone.

**(c) Effective sample size of the obscurity weights** (`w_obs`, mean 1 per cell; training weights share them up to
scale):

| cell | n | ESS | max weight | top-3 share |
|---|---|---|---|---|
| np/C2 | 113 | 21.1 | 14.2 | .315 |
| np/C3 | 97 | 26.3 | 7.7 | .238 |
| pub/C2 | 779 | 99.1 | 18.6 | .072 |
| pub/C3 | 585 | 201.8 | 4.6 | .023 |
| np/C1, pub/C1, e180 | | = n (unweighted) | | |

- Weighted pub/C2, served minus stage 1 (raw stage 1, as the lead read it):
  - e-m1@800+2q: +.001 [−.066, +.061]. e-m1@300+2q: +.010 [−.058, +.066].
  - Unweighted: +.085 [+.063, +.106].
- So the weighted tie is a tie inside an interval about ±.06 wide: pub/C2's weighted read has the precision of about
  100 queries.
- np/C2's weighted read has the precision of about 21 queries. Three queries carry a third of its weight.
- Against stage 1 fused with 2q, as served is: weighted pub/C2 +.064 [+.003, +.128].
- pub/C1 against stage 1: e-m1@300+2q is +.010 [−.045, +.060], so the release rung already sits above stage 1 (.772
  against .763). The @800 read was −.010.

**(b) Stacking, pre-registration.**
- **Feature.** Variant `s1` holds the refit's rank_score on the shortlist rows, with its six contexts (raw; gap to
  the query's best; within-query percentile, i.e. the within-query rank; formula gap; formula-best gap; formula mean).
  - The cleared member copies read rank_score_non_np, the refit's score with the truths' NP annotations cleared, in
    its place. Without that, stage 1's in_coconut and np_likeness inputs would hand the copies their membership back.
  - New in `lab.with_extra`/`prep`: a component column `<c>@non_np`.
- **Arm.** `e-m1:s1` (CPU, the release learner), read against e-m1 at the release rung @300 and over the ladder, with
  e-m1-noguide beside it.
- **Lead's predictions** (registered in the report): pub/C1 +.01 to +.03, ending above .753 and .763. Weighted pub/C2
  +.01 to +.03. np and e180 unchanged within noise.
- **Mine:**
  - pub/C1 +.000 to +.015.
  - Weighted pub/C2 −.005 to +.010 (its interval is ±.06, so either way it is unreadable alone). Unweighted pub/C2
    +.000 to +.008.
  - np within ±.01. e180 within ±.005.
  - Reason: stage 1's inputs are a subset of stage 2's, and its only extra content is having been fit on the whole
    pool's hard negatives. The per-query oracle (.851 on pub/C1) bounds what disagreement exists, and stacking
    usually recovers a minority of it.
  - P(pub/C1 ≥ +.01) ≈ .35.
- **Cost:** the refit at about 15 CPU-min and about 19 GB, one variant prep, and one CPU arm.


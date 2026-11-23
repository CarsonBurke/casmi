---
date: 2026-11-22
line: kaggle
arm: which-domain-token-the-served-inverse-should-read
status: completed
result: 22716 inv-alone shortlist RR@25 (family-bootstrap ci90): np qtof-own +.138 [+.107,+.169] (.065->.203), e180 qtof-own -.115 [-.129,-.100], pub timstof-own -.082; unknown recovers ~55% of qtof's np gain at half its e180 cost; parity max-abs .05-.08 (float noise, Spearman >= .9997)
topics: domain-token, inverse, instrument-shift
moved_from: ABLATIONS.md line 30588 at b2b89c7b
---
### 2026-11-22 · kaggle: which domain token the served inverse should read hidden spectra under · registered before the read

**Question** (the lead's inverse/kaggle item, after inverse2 7050ba2c): the kernel conditions every test spectrum as its
own `instrument_type`'s domain (`casmi.data.test_set` → `instrument_domain`), so Enveda's timsTOF spectra get the
timstof token. Every timsTOF training spectrum is Enveda-180's. The served inverse is W1's `runs/inverse/v3_frag`
(sha 844936b4; `domain_dropout` none, `serve_domain` own); forward v2 and omni-kin2's trunk read the same token, and the
library token is "unknown". inverse2's reads were on bench's guarded model, which is not served. Dev pub queries are
read under their own qtof/orbitrap tokens, so no dev panel reads pub chemistry the way the board serves it (Enveda
timsTOF spectra under timstof). Only np (250 queries) reads non-e180 chemistry under timstof.

**Run** (`scripts/kaggle/token_rescore.py`): v3_frag over S2o-nbL's 1,371,319 shortlist rows (inverse2's roster),
under own, qtof, orbitrap, timstof and unknown in one pass. The new `score_joint(domains=...)` shares collation and the
molecule tower across domains (CUDA parity test in the same job). The lead added "unknown" (497c29d6): an untrained row
(inverse2 22270), so it reads what "not timstof" alone is worth. The first submission (mlq 22709, snapshot 4a22f4ae,
four domains) was cancelled before it started and resubmitted with five.
- Cost: 3.37M (spectrum, candidate) pairs per domain, 16.9M in all. Scaled from the 41.5M-row pool's ~1,300 s, the
  estimate is 5–7 GPU-min. The minimum is one molecule-tower pass over the shortlist's structures plus 13.5M cross-head
  pairs.
- Peak RSS predicted at 6–10 GB (the roster, the blocks and four domains' reductions); cap 16 GB.

**Predictions**:
- Parity: "own" reproduces the stored stage-2 `inv_mean`/`inv_max` (from `data/eval_v2g/scores/inv_v3_frag.parquet`)
  to ≤ .02 absolute in every pool. A larger gap means the stored scores came from another conditioning, and nothing
  below gets read until that is explained.
- Standalone: `inv_mean` alone ranking each query's shortlist, best-of-spellings RR@25, paired by pool:

  | arm | prediction |
  |---|---|
  | np, qtof − own | +.06 [+.02, +.12] |
  | np, orbitrap − own | +.05 [+.01, +.10] |
  | e180, qtof − own | −.08 [−.14, −.03] |
  | pub, timstof − own (the board's condition for pub-like chemistry) | −.04 [−.09, .00] |
  | np, unknown − own | +.04 [.00, +.10] (v3_mined8x on npx: .253 → .364, ABLATIONS ~9718; part of qtof's gain is qtof-specific) |
  | e180, unknown − own | −.06 [−.12, −.02] |
- Integration (lab.py, only if the lead approves the fits): "replace" (timsTOF queries read under qtof) gives np +.015
  [−.01, +.04] and e180 −.010 [−.025, +.003]. "both" (own and qtof columns) gives np +.015 with e180 ≥ −.005. pub ±.005
  in each.
- Decision arithmetic: on the board's mix (e180-like .14 [.08, .23]) and k ≈ .23, a probe is worth spending only if
  the predicted board delta is ≥ .025.

**Results** (mlq 22716, snapshot d1c229d2, 215 s wall, anon peak 6.2 GB; `data/tmp/kaggle_20261122/token/`):
- **Parity misses its registered bound.** "own" against the stored inv_mean/inv_max: max abs .050-.078 by pool,
  over the ≤ .02 registered. The gap is float noise, not another conditioning, so I read on. The case
  (`parity_detail.py`, `parity_cause.py`):
  - The median gap is .001 and p99 .025; 42% of rows are bit-equal. A domain swap moves the median row by 1-4 (pub's
    own → orbitrap by .08).
  - Exact rows are mixed within 92-98% of queries, not clustered by query, so the gap is per-row arithmetic.
  - It barely reorders: per-query Spearman is ≥ .9997, and inv-alone top-1 agrees on 99.1% of queries.
  - The likely source is the shared multi-domain pass batching differently from the stored run. That is not
    demonstrated, and the bound should have been on rank agreement, not on the max.
- **Standalone** (`token_read.py`: inv_mean alone, the ranker lab's best-of-spellings grouped RR, which already reads
  the 25-answer list; family-cluster bootstrap 90%):

  | arm | registered | read |
  |---|---|---|
  | np, qtof − own | +.06 [+.02, +.12] | **+.138 [+.107, +.169]**, above the range (own .065 → .203) |
  | np, orbitrap − own | +.05 [+.01, +.10] | +.099 [+.072, +.126] |
  | e180, qtof − own | −.08 [−.14, −.03] | −.115 [−.129, −.100] (own .249 → .134) |
  | pub, timstof − own | −.04 [−.09, .00] | −.082 [−.093, −.072] (.171 → .089) |
  | np, unknown − own | +.04 [.00, +.10] | +.078 [+.056, +.099] |
  | e180, unknown − own | −.06 [−.12, −.02] | −.053 [−.064, −.042] |

  By NP membership of the truth: np·member qtof +.173 [+.131, +.219], np·non +.082 [+.042, +.122]; pub·member
  timstof −.096, pub·non −.061.
- Reading: the timstof token is worth about .11 to Enveda-180's own chemistry and costs non-e180 chemistry about as
  much, or more, when its spectra are timsTOF.
  - Unknown recovers about 55% of qtof's np gain at half qtof's e180 cost. qtof gains on np reach twice what I
    registered.
  - Which side the board sits on is the open question. The floor probe (.003) says its spectra look like e180's.
    That is instrument and processing, not chemistry: np's dev spectra are timsTOF too.
- **Component for the integration harness** (`token_component.py`;
  `data/tmp/kaggle_20261122/components/token/score.parquet`, 1,371,319 rows in S2o-nbL's order):
  - Columns: the six stage-2 inverse scores ({inv,xe,joint}_{mean,max}, all from the one v3_frag pass) under qtof, under
    unknown, as "rep" (qtof where the query's spectra are timsTOF, own elsewhere: what the kernel would serve if it
    conditioned timsTOF as qtof) and as "pubts" (timstof for the 1,499 pub queries, own elsewhere: pub chemistry as
    the board serves timsTOF spectra). First delivered with inv_* only; xe_*/joint_* and pubts added at omni-full's
    request (a3a9453b).
  - rep's and pubts' own rows are the stored stage-2 columns, so unswapped queries are bit-identical to stage 2's fit
    (checked: rep equals stored on all pub rows, 54.4%; pubts on all others, 45.6%). The rescore's own differs from
    the stored by float noise: median |diff| .001-.003, max .07-.10, against sds of 7-17 (ed2d57fd).
  - 1,250 queries are timsTOF: all of e180 and np. 174 pub queries mix orbitrap, qtof and itft spectra and stay own.
    No query mixes timsTOF with another domain.
  - Strict as the stored inv_* are: v3_frag is trained on the training split and reads no reference, so the score
    copy is also the fit copy.
  - The registered integration predictions stand until fits are approved.


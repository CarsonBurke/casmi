---
date: 2026-11-21
line: ranker
arm: make-fast-under-the-host-hold-measured
status: legacy
result: additive variant prep 2.9-4.6 GB/~40 s/2.2 GB disk -> 1.31 GB/0.9 s/73 MB; variants disk 28 -> 9.9 GB; per-fold GPU fits cut anon peak; stage-1 stacking reduced to one g-m1:stage1 read; np weighted fit ESS 21 of 113
topics: speed, compute-infra, ranker-gbdt
moved_from: ABLATIONS.md line 31438 at b2b89c7b
---
### 2026-11-21 · ranker: make-fast under the host HOLD (lead, HOLD-2026-11-21) · measured

Peaks are cpujob's line (the scope's memory.peak, which counts page cache) and casmi.usage's anon peak (fit.json).

| job | before | after | analytic minimum |
|---|---|---|---|
| additive variant prep (stage1) | 2.9–4.6 GB, ~40 s, 2.2 GB of disk per variant (a full copy of the 184 base columns) | 1.31 GB, 0.9 s, 73 MB | ~.1 GB: six f32 contexts per score column over 1.37M rows (+ imports) |
| existing additive variants (8) | 28 GB of disk in variants/ | 9.9 GB (`lab.py restack`, 27 s, each checked bit for bit against its parent) | the own columns |
| stage-1 component table (`stage1_extra.py`) | (planned: a 15–19 GB family-fold refit) | 3.24 GB peak incl. page cache, 4 s | ~.1 GB |
| GPU fit g-* | 2.7–3.0 GB anon, 4.8–5.2 GB with cache | predicted ~1.2 GB anon: `_g-m1-perfold` measures it | ~.8 GB: one fold's binned set .17, labels .1, OOF ladder .07, a predict chunk .19, CUDA context |

- **Variants.** An additive variant now stores only its context columns, read stacked on the base (or on a neighbour
  variant such as mk) through `lab.matrix`. The column path reproduces qlib's, covnull's and lrnm's own columns bit for
  bit (tests/test_ranker_variant.py). restack confirmed mk-lr, mk-lrnm, mk-m1 and mk-tq-both carry mk's columns
  exactly, so the neighbour prep is deterministic. prep.json is unchanged, so every binned set stays valid.
- **GPU fits.** All five folds' sets and boosters were resident at once, though CUDA trains folds in turn. Each fold
  is now built, trained, saved and dropped; OOF comes from the saved models. CUDA is not deterministic run to run, so
  parity is `_g-m1-perfold` (300 rounds) against g-m1's ladder to 300 within that noise, not bit for bit.
- **cpujob's peak counts page cache.** A job that mmaps a 2 GB matrix shows its declared cap as its peak (the restack
  and the column-path tests both did, at 2.00 and 4.00 GB) while its anon peak is far lower. That is reclaimable
  cache, not a kill, but it makes the peak line a poor guide for declarations.
- **Stage-1 stacking, amended plan (against the pre-registration above).** No refit. The stored stage 1 is admissible
  as it is: its query-fold OOF shows no family-sibling inflation in any cell (the audit). Variant `stage1` (s1 =
  rank_score, s1@non_np = rank_score_non_np on the cleared copies), arms g-m1:stage1 and g-m1-noguide:stage1 on the
  CUDA learner, read against g-m1 and g-m1-noguide at @300 and over the ladder. Predictions unchanged.
- **Queue.** The seed arms (g-inc-s1..s7, g-m1-s1..s3, e-*-s2/s3) are dropped (one seed per arm). The CPU arms with a
  GPU twin are dropped. e-m1-addroutes stays on the CPU: its monotone constraints exist only in the CPU learner.
- **Lead's decision (a986edc1).** The stacking case is weak now. Its premise was pub/C1, and served @300 already beats
  stage 1 there (.772 against .763). The weighted reads are uninformative at about ±.06.
  - One GPU fit, g-m1:stage1, as a read only; no noguide control. Random query folds are acceptable for a read.
  - The family-fold refit runs only if that read gains on unweighted pub/C1+C2 by more than its interval.
- **The weighted np fit is in effect a fit to about 21 queries.** ESS np/C2 is 21 of 113 (np/C3 26 of 97; pub/C2 99
  of 779). The obscurity weights concentrate the fit as much as the read.
- **Why the family refit took 19 GB** (`casmi.rank.fit_boosters`, read from the code, not profiled):
  - The whole stage-1 pool (41.5M rows) is materialised as one polars frame, its inputs cast to Float64: about 20 GB.
  - Each per-row array beside it (qids, labels, random ranks, hard ranks) is 41.5M rows at 4–8 B.
  - What has to be resident is the sampled training matrix. At most 2000 random plus 500 hard negatives per query
    is ≤ 6.9M rows × 123 f32 ≈ 3.4 GB, or ~.85 GB once binned (uint8). Scoring can stream.
  - Fix, if the refit is ever run: read the pool in qid blocks (a streamed scan), keep only the sampled rows, bin
    them, and score held-out blocks as they stream. Predicted peak 2–4 GB.


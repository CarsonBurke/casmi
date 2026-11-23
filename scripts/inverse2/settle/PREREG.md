# Settling experiment: f844's score centred on 8 reference bags (pre-registration, 2026-11-22)

Registered before any score of this experiment exists. The source is the onepager draft,
`data/tmp/inverse2_20261121/onepager/draft.md`, section "Cheapest settling experiment". The code is in
`scripts/inverse2/settle/` in the inverse2 worktree:
- `bags.py` selects the bags and packs omni's tables;
- `score_inverse.py` runs the f844 pass;
- `read.py` runs the read.

The read code is committed with this file. Any change to it after scores exist is reported as a deviation.

## The draft's predictions (verbatim)

**Setup:**
- Draw 8 reference bags from a serving-like library bank, mass- and stratum-matched and of different formula.
- Score np500's db rows with f844 (xe and joint) and with kin2 under each bag.
- Centre every model's score per candidate on its mean over the bags. This estimates f(c) with about 8 times less
  partner noise.
- Add one rescore of f844 with its domain set to "unknown".

**Predictions:**
1. Centred xe:
   - softmax right read within 0.15 of omni's;
   - rank 1 at least .40 (raw .40, omni .49);
   - its permuted read near omni's (≈ 0.5-0.7 nats);
   - spectrum information (the registered metric) 2.6-3.0 against 2.92.
2. Centred joint: 0.3-0.5 below centred xe on every read. That would be the retrieval head's cost.
3. kin2 + centred xe: +0.3 to +0.5 softmax nats and +3 to +5 pts rank 1 over kin2.
4. The domain-unknown rescore: no change in the permuted read (within ±0.1), since S1-P shows f(c) without the token.

**Falsifiers:**
- If the centred xe's softmax right read falls more than 0.3 below omni's, the cross head's parity was f(c) all
  along. Then (a) and (c) carry the spectral gap, and the inverse's spectral role shrinks to the fusion increment.
- If prediction 3 fails (below +0.15), the complementarity was partner noise.

## Reference-bag selection rule (fixed, seeded; `bags.py select`)

**Bank.** The np-series-v1 panel (`data/bench/np-series/input-v1`): 2,000 queries of Enveda's NP examples, the
served distribution. np500's queries are 500 of them. Each member is read through its readable spectra
(`casmi.omni.evaluate.readable_spectra`, high-res only, as `pack_panel` reads them). This is the only bank in the
store np500 is read from, and it is serving-like by construction: at serving time, reference bags would be the
challenge's other queries.

**Eligible bags for query q.** A member b is eligible when all of these hold:
- b ≠ q;
- b's truth formula ≠ q's;
- b's truth key ≠ q's;
- b has at least one readable spectrum;
- b's truth heavy-atom stratum equals q's (np500's edges 23/29/36/49 on the formula's non-H atom count).

Because b's formula differs from q's, b's truth is never in q's db pool, which holds only q's formula.

**Tiers.**
- Tier 1: b's majority acquisition domain and majority polarity, over its readable spectra, equal q's.
- Tier 2: every other eligible member.

**Choice.** Take the first 8 members of tier 1, then fill from tier 2.
- Each tier is ordered by |monoisotopic mass of b's truth formula − q's|.
- Ties are broken by a uniform key per member from `numpy.random.default_rng(20261122)`.
- Bag k = 0..7 in that order.
- A member may serve several queries.

**Selection, as run (no scores read; `settle/bags.json`).**
- Tier 1 filled all 4,000 bags.
- Mass gap: median 1.80 Da, p90 10.2 Da, max 284.6 Da.
- 1,767 distinct members are used, at most 7 times each.
- 24% of the bags are np500 queries.
- A bag holds 7.6 spectra on average, against 7.1 for the right spectra.
- The derivation reproduces np500's heavy counts, strata, truths and readable right spectra exactly (asserted).

**Rows.** np500's db pool and the truth (`pool == "db" | is_true`): 303,162 db rows. These are the same rows as the
onepager's reads.

## Scoring

- f844 = `runs/inverse/guarded-w1-whole-source-v2/best.pt` (f844f216), with `casmi.inverse.score.load_inverse`
  defaults.
  - Read through the right spectra and through each bag.
  - Every pair is scored in one pass under two conditions (`score_joint(domains=("", "unknown"))`):
    - f844's serve domain "", each spectrum's own (the served read);
    - "unknown", the domain-unknown rescore.
  - The rescore therefore covers the right spectra and all 8 bags.
- omni kin2 = `runs/omni/ladder/omni-kin2/ema_2822.pt@fp16`, run with `casmi.omni.evaluate score` from omnirow's
  worktree. It reads 9 packed tables (right and bag0-7) of the same rows in one job.
- Both models' right reads are re-scored here on the db rows. Parity against the onepager's files is reported, and
  this experiment's own right reads are the ones used.

## Read definitions (`read.py`)

**Scores.** Per verifier score and candidate:
- R is the score under the right spectra;
- B_k is the score under bag k;
- fbar = mean_k B_k, the f(c) estimate;
- the centred score is C = R − fbar;
- the permuted score for bag k is P_k = B_k − mean_{j≠k} B_j. It is centred leave-one-out, so a bag is never
  centred on itself.

**Reads.** All reads use `casmi.eval.spectrum_info` with the onepager's conventions.
- rank nats are `truth_ranks().info`;
- softmax nats are `soft_information` with `stratified_folds(query_list, seed 0)`;
- rank 1 is r == 1.

**Spectrum information**, per query, is info(C) − mean_k info(P_k).

**omni.** "omni's" read is kin2's raw right read (R), the serving read the draft's numbers quote (soft right mean
2.88, rank 1 .486, spectrum 2.92 median). kin2's centred and raw-bag reads are reported beside it.

**Decisions.** Each decision is on the point estimate. The interval is reported beside it: mean ± se and
mean ± 1.96 se for paired differences, a bootstrap 95% interval for medians, and a binomial se for shares.

| # | read | hit when |
|---|---|---|
| 1a | soft right, centred xe − kin2 raw, paired mean | \|d\| ≤ 0.15 |
| 1b | rank 1 share, centred xe | ≥ .40 |
| 1c | permuted read of centred xe: median of info(P_k) pooled over 500 × 8 (query, bag) pairs, the single-partner analogue of omni's 0.53 | 0.5 ≤ median ≤ 0.7 (omni's same-definition value reported) |
| 1d | spectrum information of centred xe, median over queries | 2.6 ≤ median ≤ 3.0 |
| 1 | prediction 1 | all of 1a-1d |
| 2 | centred joint − centred xe, paired means of right rank nats, right soft nats and spectrum information | each in [−0.5, −0.3]. The permuted read is excluded: centred, both are random by construction. It is reported, with rank 1. |
| 3 | z(kin2 R) + z(xe C) − z(kin2 R), fixed z-sum as fuse.py | soft mean in [+0.3, +0.5] and rank-1 difference in [+.03, +.05] |
| 4 | f844 joint_mean raw permuted read, per-query mean over bags of info(B_k): unknown − own, paired mean | \|d\| ≤ 0.1 (xe and inv reported) |
| F1 | 1a's d | falsified when d < −0.3 |
| F2 | 3's soft gain | falsified when gain < +0.15 |

**Budget.** About 0.5 GPU-hours is forecast:
- f844, 9 reads × 2 domains over 303k rows: about 15 min;
- kin2, 9 tables over 2.7M cells: about 15 min.

There are no smoke runs. If the GPU cost would much exceed 1.5 h, bags are cut, not queries.

## Amendment (2026-11-22, before any score of this experiment existed; f844 job 23429 still queued)

A review of `read.py` against a synthetic null found:

- **1c is re-registered.** Leave-one-out centring makes P_k's rank near uniform for any score whose spectral part is
  noise against the wrong bag, so its pooled median sits near ln 2 ≈ 0.69 by construction. The synthetic null gave
  0.654 [0.56, 0.77]. Against the draft's 0.5-0.7 band, the decision would fall on noise. The 0.53 the draft quotes
  is also kin2's raw permuted read, prior included, not a centred one.
  - New hit rule: |median pooled info(P_k), centred xe − the same for kin2| ≤ 0.1, omni's same definition.
  - The draft's band result is reported beside it.
  - 1c stays weakly informative either way.
- **1d's baseline differs from the onepager's.** The baseline subtracted is the mean info of LOO-centred P_k, about
  1 nat of chance. The onepager subtracted the raw permuted read, which includes the prior. The 2.92 comparison is
  therefore across definitions, and kin2's same-definition value is reported beside it. The rule is unchanged.
- **Bug fixes, with no definitions changed:**
  - `spectrum_raw_bag0` was assigned by position into a frame that was not qid-ordered. It is now joined on qid.
  - NaN scores now count as unscored in the completeness check.
  - Score columns are cast to Float64.
  - The console summary prints the nested hit flags.

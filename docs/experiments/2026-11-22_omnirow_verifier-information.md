---
date: 2026-11-22
line: omnirow
arm: verifier-information
status: completed
result: "on 500 novel np-series NPs, omni kin2 ranks the truth first among same-formula catalogue isomers in 49% (median 3.80 nats of a 5.17 cap; softmax 2.66 with deterministic folds); right minus permuted spectra is 2.92 nats median in db (1.71 at nearest rival >= .8) and 4.96 in random enumerated isomers; m1 within .1; the inverse f844f216 draws 1.30 nats of spectrum (paired -1.1 against omni), and the fixed omni+inverse z-sum adds no spectrum information (-0.33) and +0.29 softmax nats; at nearest rival >= .8, 70% of truths are first for neither"
topics: omni, inverse, generation, np-chemistry, eval-protocol
---

## 2026-11-22: verifier information on novel NPs (omnirow)

**Question (lead).** How much information does our verifier extract about novel NP structures? Gen's writers extract
2–3 nats from the spectrum on series-absent NPs, but a writer and the verifier are different things. Per query:
take N valid same-formula isomers (database rows plus formula-exact enumerated ones, deduplicated by ik14), add the
truth, score them all, and read the truth's rank r. Information is ln(N/r) nats. Read by heavy-atom count and by the
nearest rival's Tanimoto. This decides whether verifier-guided generation can work.

**Panel: np-series, not z_np.** Both verifiers trained on gen's z_np truths, so a z_np read would be in-sample:
- omni kin2: all 171 z_np & clean truths are kgroups training members (series-guard-v2 holds only the bench panels).
- f844f216: 140 of the 171 have trained high-res spectra of the same ik14; 7 are excluded molecules.

The np-series dev panel (`data/bench/np-series/input-v1`, 2,000 queries) is clean for all three verifiers, checked
against their splits:
- All 2,000 truths are in f844f216's `train_excluded_mols`.
- omni kin2, m1 and their init (kin2 ema_16400) train under series-guard-v2: the truths, their corpus neighbours at
  Tanimoto ≥ .70 and their scaffolds are held out.
- Caveat for the inverse: 1,001 of the 2,000 answers were trained as decoy negatives in f844f216 (514 hard, 107
  foreign; inverse5's check). The inverse read is split by that flag. (Withdrawn 2026-11-22: these rows are not trained;
  see the correction at the end.)

So gen's 2–3 nats (z_np) and these numbers are on different panels. A like-for-like comparison needs a writer read
on np-series.

**Pools** (`scripts/omnirow/verifier_pools.py build`; `data/tmp/verifier_20261122/np500/`):
- 500 queries, 100 per heavy-atom quintile (edges 23/29/36/49), seed 0.
- **db:** the served roster's same-formula catalogue (identity representatives), uniform, at most 2,048. The median
  is 176 rivals per query.
- **enum:** 1,024 random formula-exact isomers per query (`random_isomer`: a random connected multigraph on the
  formula's heavy atoms at usual valences, hydrogens spread uniformly, kept when RDKit sanitises it).
- 815,084 rows in total: 303k db, 512k enum.
- The two pools differ in what they test:

| pool | median nearest rival to the truth | queries with a rival ≥ .70 |
|---|---|---|
| db | .60 | 37% |
| enum | .16 | 0% |

  enum measures how well a verifier rejects implausible chemistry; db is the analogue-resolution read.

**Reads** (`scripts/omnirow/verifier_info.py read`):
- r is the mid-rank of the truth among the pool's rows. ln(N/r) is censored at ln N where r = 1, so the rank-1 share
  is reported beside it.
- Uncensored reads:
  - the margin over the best decoy, also as z over the query's decoys;
  - "softmax nats": ln N + ln p_truth under softmax(score / T), with T fitted by maximum likelihood on the other
    half of the queries (two folds, stratified by heavy atoms). That is information relative to these pools, not
    absolute.
- **Controls:**
  - NP_Score (RDKit Contrib, Ertl 2008), a spectrum-free chemistry prior (`verifier_prior.py`);
  - the permuted-spectrum control: the same rows, each query read through another query's spectra (same stratum,
    same formula where one exists, else the nearest truth mass; `verifier_perm.py`).
  - Right minus permuted, paired per query, is the spectrum's information beyond the verifier's own chemistry prior.

**Prediction (sent before any scoring):**
- Pooled median 4.5 nats [3, 6.5].
- db 2.5 [1.5, 3.5].
- enum 6 [4.5, 8].
- 15–25% of queries at ≤ 1 nat.
- Information falls with heavy atoms and with the nearest rival's Tanimoto.
- The fused stack adds +0.5 nat in db and ≈ 0 in enum. The inverse sits about 1 nat below omni.

### Pass 1 and 2: omni (mlq 23038, 23089; fp16, from a clean-main snapshot)

| pool / verifier | N cap (median) | median nats [IQR] | rank 1 | softmax nats | margin z (median) | ≤ 1 nat |
|---|---|---|---|---|---|---|
| db / kin2 | 5.17 | 3.80 [2.07, 5.81] | 49% (243) | 2.65 | −0.03 | 12% |
| db / m1 | 5.17 | 3.73 [1.91, 5.81] | 48% | 2.45 | −0.05 | 15% |
| db / NP_Score | 5.17 | 1.99 [1.05, 3.14] | 11% | 0.67 | −1.32 | 24% |
| db / kin2, permuted spectra | 5.17 | 0.53 [0.19, 1.09] | 4% | 0.00 | −3.18 | 71% |
| enum / kin2 | 6.93 | 6.93 (censored) [4.82, 6.93] | 66% (331) | 6.73 | +2.86 | 11% |
| enum / m1 | 6.93 | 6.93 [5.10, 6.93] | 68% | 6.60 | +2.23 | 9% |
| enum / NP_Score | 6.93 | 0.01 | 9% | 0.00 | −5.71 | 75% |
| enum / kin2, permuted | 6.93 | 0.72 | 4% | −0.01 | −4.31 | 55% |
| all / kin2 | 7.09 | 6.25 [4.04, 7.06] | 40% | 4.66 | −0.26 | 10% |

**Spectrum information: right minus permuted, paired per query** (kin2; m1 within .1):

| pool | median | mean ± se | share positive | by heavy-atom quintile (small → large), median |
|---|---|---|---|---|
| db | 2.92 | 3.10 ± .11 | .87 | 5.26 / 4.35 / 3.77 / 2.18 / 1.08 |
| enum | 4.96 | 3.91 ± .14 | .85 | 5.61 / 4.92 / 5.18 / 3.91 / 5.21 |
| all | 4.99 | 4.19 ± .13 | .89 | 6.13 / 5.11 / 5.13 / 4.20 / 4.14 |

**By the truth's nearest db rival** (db / kin2):

| nearest rival | n | median nats | rank 1 | softmax nats | right − permuted (median) | NP_Score median |
|---|---|---|---|---|---|---|
| < .4 | 153 | 3.91 | .69 | 3.13 | 3.04 | 1.86 |
| .4–.6 | 95 | 4.46 | .49 | 2.87 | 3.45 | 2.17 |
| .6–.8 | 151 | 4.25 | .42 | 3.09 | 3.65 | 2.22 |
| ≥ .8 | 96 | 2.55 | .23 | 1.35 | 1.71 | 1.36 |

**Reading.**
- **db, the analogue read.** omni beats every catalogue isomer in half the novel NPs. Its median margin over the
  best one is about zero, so those wins are narrow.
  - The permuted control falls to 0.53 nats and a 4% rank-1 share. So nearly all of db's information is the
    spectrum's, not omni's chemistry prior: 2.92 nats median, positive in 87% of queries.
  - The rank-based median falls with size (5.3 to 1.1 nats over the quintiles) mostly because large formulas have
    fewer catalogue isomers (the cap shrinks). The rank-1 share is flat across quintiles (.45–.54).
  - Against close analogues (nearest rival ≥ .8) it drops to 1.7 nats of spectrum information and a 23% rank-1
    share. That is the intensity-ceiling and isomer-discriminator wall.
- **enum, the plausibility read.** It is censored at 6.93 in two thirds of queries, with a softmax read of 6.7. NP_Score
  rates random isomers at least as NP-like as the truths (0.01 nats), so plausibility here is omni's, not the
  generic NP prior's.
- **For verifier-guided generation:** the verifier resolves about 3 nats among catalogue-like same-formula isomers and
  about 5 against random ones, all of it from the spectrum. Against close analogues it is about 1.7. A generator has
  to propose the truth's neighbourhood. Beyond that, the verifier picks within it at the analogue rate.
- **Against the prediction:**
  - pooled 6.25, above 4.5 [3, 6.5];
  - db 3.80 by rank, above [1.5, 3.5]; by softmax 2.65, inside;
  - enum censored and softmax 6.7, inside;
  - ≤ 1 nat 10–15%, below 15–25%;
  - the size fall held, but as a cap effect;
  - the nearest-rival fall held only at ≥ .8.
- **The fused stack:** not run. Ranker has no arbitrary-table scorer for e-m1 (184 features with their own audits).
  The writer + omni fusion was parked by the lead for the isomer discriminator.

**Pending:** the inverse on the same pools, right and permuted spectra (mlq 23158, queued; it
replaces the earlier inverse runs). When it reads, the inverse's row, its split by f844f216's decoy-negative flag, the fixed z-sum
with omni and the omni–inverse agreement at nearest rival ≥ .8 are appended here.

### The writer w0 on the same db pool (2026-11-22)

gen scored every db row of the 500 queries with w0 (`np500/writer_db.parquet`, mlq 23197; no nulls).
- **The scores:**
  - graph = log q(G | S, f);
  - prior = log q(G | f), spectrum-free;
  - pmi = graph − prior.
  - All three are a 4-draw any-order ELBO. The S and null passes share draws, so the mask noise cancels in pmi.
- **The read here:** the truth's rank among the db rows under each score, with the same mid-rank ln(N/r). It
  reproduces gen's `db_summary.json`.
- **Not a fusion:** the writer + omni fusion stays parked.

| db pool | median nats [IQR] | rank 1 | ≤ 1 nat |
|---|---|---|---|
| w0 graph | 1.39 [0.58, 2.37] | .084 | .37 |
| w0 prior (spectrum-free) | 0.84 [0.35, 1.53] | .064 | .56 |
| w0 pmi (spectrum information) | 2.17 [1.10, 3.43] | .098 | .23 |
| omni kin2 | 3.80 [2.07, 5.81] | .486 | .12 |
| omni kin2, permuted spectra (its spectrum-free read) | 0.53 [0.19, 1.09] | .036 | .71 |

Paired per query (median difference, bootstrap 95%, share positive, Spearman):
- omni kin2 − w0 graph: +2.00 [+1.77, +2.20], .81 positive, ρ .32.
- **Spectrum information, omni (right − permuted) − w0 pmi: +0.50 [+0.30, +0.69]**, .60 positive, ρ .55.

By the truth's nearest db rival:

| nearest rival | n | w0 pmi | w0 rank 1 | omni right − permuted | omni − w0 |
|---|---|---|---|---|---|
| < .4 | 153 | 2.36 | .14 | 3.04 | +0.65 |
| .4–.6 | 95 | 2.84 | .08 | 3.45 | +0.28 |
| .6–.8 | 151 | 2.25 | .04 | 3.65 | +0.88 |
| ≥ .8 | 96 | 1.48 | .08 | 1.71 | −0.10 |

(5 queries have no db rival.)

- **Spectrum information.** By pmi, w0 draws 2.2 nats from the spectrum on these novel NPs, in gen's 2–3 range,
  now on the same panel and pool as omni. omni's is 2.9, a paired +0.5 nat more. The two are correlated
  (ρ .55): the same queries are hard for both.
- **Close analogues.** At nearest rival ≥ .8 the two are equal (1.5 against 1.7; −0.1). Neither model resolves close
  analogues better than the other.
- **Ranking.** As rankers, omni's truth is first in 49% against w0's 8–10%, and omni's rank read leads w0 graph
  by +2.0 nats. That gap is four times the spectrum-information gap (+0.5).
  - Rank nats are not additive, so the gap can't be split into a chemistry part and a spectrum part.
  - What can be read: w0 ranks the truth better by pmi than by its own full score (2.17 against 1.39). Its formula
    prior q(G | f) favours catalogue rivals over these novel truths (0.84 nats, rank 1 .06), and subtracting it
    helps.
  - omni's score carries no comparable penalty that the right spectrum doesn't overcome.
  - Gen's caveat (ELBO slack, ties within about 1 nat are noise) blunts w0's rank further.
  - So for verifier-guided generation, the writer's own score is the weaker verifier mainly through its prior,
    not through what it reads from the spectrum.

### Pass 1 and 2: the inverse f844f216 (mlq 23158; 306 s, anon peak 5.4 GiB)

`verifier_info.py read --dir np500 --train-nn data/tmp/inverse2_20261121/npseries_nn/nearest_trained.parquet --writer
data/tmp/gen_20261122/npinfo/w0/truths.parquet`. The read before the inverse is kept as `np500/info_pre_inverse.json`;
the omni rows are unchanged. "kin2+inv" is the fixed sum of per-query z-scores, fitted on nothing.

| pool / verifier | median nats [IQR] | rank 1 | softmax nats | margin z | ≤ 1 nat |
|---|---|---|---|---|---|
| db / kin2 | 3.80 [2.07, 5.81] | .49 | 2.62 | −0.03 | .12 |
| db / inv | 3.48 [1.81, 5.53] | .39 | 2.39 | −0.13 | .13 |
| db / kin2+inv | 4.00 [2.27, 5.98] | .49 | 3.03 | −0.02 | .09 |
| db / inv, permuted | 1.45 [0.75, 2.43] | .08 | 0.30 | −1.71 | .33 |
| db / kin2+inv, permuted | 1.12 [0.53, 1.87] | .05 | 0.11 | −2.40 | .47 |
| enum / inv | 6.93 (censored) | .83 | 6.93 | +2.07 | .01 |
| enum / kin2+inv | 6.93 (censored) | .83 | 6.93 | +5.01 | .03 |
| enum / inv, permuted | 4.73 [1.65, 6.93] | .34 | 2.47 | −0.87 | .18 |
| all / inv | 6.26 [4.73, 7.03] | .37 | 4.92 | −0.17 | .01 |
| all / kin2+inv | 6.93 [5.45, 7.12] | .48 | 5.59 | −0.05 | .02 |

**Spectrum information (right − permuted, paired per query):**
- **db:**
  - inv 1.30 median (1.97 ± .09 mean, .80 positive).
  - kin2+inv 2.56 (2.75 ± .10).
  - kin2 2.92.
- **enum:** inv 1.52, kin2+inv 3.06, kin2 4.96.
- **db by nearest rival, inv:** 1.57 / 1.63 / 1.39 / 0.60 (< .4, .4–.6, .6–.8, ≥ .8).

**Paired against omni kin2, db pool.** Means, because ties at rank 1 make most per-query differences 0:

| read | inv − kin2 | kin2+inv − kin2 |
|---|---|---|
| rank nats | −0.19 ± .06 | +0.18 ± .03 |
| softmax nats | −0.27 ± .09 (median −0.22 [−0.37, −0.13]) | +0.29 ± .05 (median +0.04 [+0.01, +0.09]) |
| spectrum information | −1.13 ± .07 (median −1.09 [−1.21, −0.83]) | −0.38 ± .04 (median −0.33 [−0.41, −0.24]) |

m1+inv against m1 is the same within .02.

**Agreement on rank 1, db, at nearest rival ≥ .8 (96 queries):** both .10, kin2 only .125, inv only .07, neither .70.
At < .4, both reach .56 and neither .23.

**f844f216's trained negatives** (withdrawn 2026-11-22: the flag doesn't mark trained negatives; see the correction at the
end). 349 of the 500 truths were trained as one of its decoy, hard or foreign negatives.
On them, db / inv reads 2.66 nats against 5.75 on the other 151. That split is formula size, not the inverse:
- the flagged truths sit in larger formulas (mean stratum 2.5 against 0.9), with far smaller catalogues (median 61
  rivals against 1,482);
- omni, which never saw these negatives, splits the same way (3.04 against 6.24);
- inv − kin2 is 0 at the median in both groups, and the rank-1 shares are .38 against .42.
- So being trained as a negative did not measurably hurt the inverse on these truths.

**Reading.**
- **The inverse is the weaker verifier of the spectrum.** It ranks almost as well as omni in db (3.48 against 3.80
  nats, rank 1 .39 against .49). But much of that is its own chemistry prior: read through the wrong spectra it
  still gets 1.45 nats (omni 0.53) and, in enum, 4.73 (omni 0.72). Its spectrum information is 1.3 nats in db,
  1.1 below omni's.
- **The fixed fusion adds ranking, not spectrum.**
  - kin2+inv: +0.29 softmax nats (mean) and +0.18 rank nats over kin2 in db, with the rank-1 share unchanged at
    .49.
  - Its spectrum information is 0.33 nat below kin2's.
  - The inverse adds a chemistry prior that helps rank catalogue rivals, and it dilutes omni's spectrum read.
- **Close analogues.** At nearest rival ≥ .8 the two verifiers mostly fail together (70% neither). Each rescues about
  a tenth of the queries the other misses. That is a small complementarity, and it is where the isomer
  discriminator says reference-free reads stall.
- **Against the prediction:**
  - "inverse about 1 nat below omni": by rank nats it is −0.19 (smaller); by spectrum information −1.1 (as
    predicted).
  - "fused +0.5 nat in db": +0.18 rank, +0.29 softmax (smaller).
  - "≈ 0 in enum": held; both are censored.
- **For verifier-guided generation:**
  - omni is the verifier to guide with. About 3 nats of the spectrum among catalogue-like isomers, 1.7 against
    close analogues, about 5 against random structures.
  - The inverse's extra value is a chemistry prior, which a generator already has (w0's prior: 0.84 nats in db).

## 2026-11-22: softmax nats with deterministic folds (omnirow)

The metric is now `casmi.eval.spectrum_info` (main 4af7f0b8), so arms can be gated on it. Through that module the
kin2 db read reproduces this record exactly:
- the permutation partners;
- every query's r, info and margin_z;
- spectrum information, median 2.92 [2.59, 3.29];
- the inverse's 1.30 [1.10, 1.59].

The softmax nats don't reproduce exactly. `verifier_info.py` drew its two folds in polars' hash order of the strata,
so every read split differently: pass 1 gave 2.65 and pass 2 gave 2.62 on the same scores. `stratified_folds` (seed
0, strata and qids sorted) gives **2.66** for db / kin2 (T = 0.92 and 1.00 on the two folds). Quote 2.66, not 2.62
or 2.65. The spread between draws, about 0.04 nat, is the fold noise on this figure. Other softmax figures in this
record carry the same noise, so read paired differences below about 0.05 nat as unresolved.

## 2026-11-22: correction, the inverse's "trained negatives" were never trained (omnirow)

gen-65 found this, and I checked it before writing it here. The caveat "1,001 of the 2,000 answers were trained as
decoy negatives in f844f216" counted rows not set in f844's negative-mask files
(`data/tmp/inverse2_20261121/npseries_nn/nearest_trained.json`). The training sampler applies a second filter
before those masks.
- `casmi.inverse.train`: `self.ok[source] = usable & ~np.isin(hashes[source], hashes[OWNER][held_out])` for the
  decoy, hard and foreign tables (main `src/casmi/inverse/train.py:368`; the bench runtime snapshot
  `data/tmp/bench_20261120/refit/inverse-prepared/runtime/src/casmi/inverse/train.py:352`).
- `held_out` is `train_excluded_mols` (line 1005 there), and all 2,000 np-series truths are in it (this record,
  above). So every decoy row carrying a panel truth's key is excluded from sampling.
- f844's `config.json` has hard = 0 and foreign = 0, so those tables aren't sampled as pairwise negatives at all
  (the same hash filter covers them anyway).
- gen's recount with the filter (`data/tmp/gen_20261122/npclean/`) gives 0 trainable rows for decoys, hard and
  foreign. That f844 ran this sampler is inferred: its config binds the negative-exclusion manifest that this code
  path reads. I didn't rerun its training.

**What changes.**
- The "trained negatives" flag marks truths that have a row in a decoy table, not truths that were trained as
  negatives. The 349/151 split read above (2.66 against 5.75 nats) is formula size, as that paragraph already found.
- The conclusion "being trained as a negative did not measurably hurt the inverse" is withdrawn as moot: no truth was
  so trained. With this, np-series is clean for f844 on both counts: no truth is a trained positive or a trained
  negative.
- No other number in this record changes.

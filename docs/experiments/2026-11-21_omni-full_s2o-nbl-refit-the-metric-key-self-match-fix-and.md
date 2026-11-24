---
date: 2026-11-21
line: omni-full
arm: s2o-nbl-refit-the-metric-key-self-match-fix-and
status: legacy
result: pre-registration only: S2o-nbL vs metric-key self-match fix (-mk) vs -mk plus ref_lr feature, predicting all strata within +-.01; read in 2026-11-21_omni-full_s2o-nbl-refit-the-metric-key-self-match-fix-and-2.md
topics: metric-key, ranker-gbdt, library-matching
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27369 at b2b89c7b
---
### 2026-11-21 · omni-full: S2o-nbL refit, the metric-key self-match fix and the LR feature · pre-registration

Lead a55506db / 50230f04.
- **Arms**, each refit by `readout.py fit`: the same five formula folds, recipe, held-row guard and training queries as strict S2o-nbL (95d7a99).
  - **S2o-nbL**, the reference, unchanged.
  - **S2o-nbL-mk.** ANB read from `anb_mk.parquet`, which withholds the row's own structure by its metric key (17e8d11), not its standard ik14.
    - This changes 402 shortlist rows in 142 queries. Their anb_max falls by .09 to .20.
    - 61 of the rows are truths, all C1 (18 np queries, 14 pub): their own library reference, spelt as another tautomer, was being read as an analogue. The other 341 are rivals.
  - **S2o-nbL-mk-lr.** S2o-nbL-mk plus librival's continuous library likelihood ratio, `ref_lr`, beside LIB rather than replacing it, relativised as every score is (6 features, 190 in all).
    - Scoring uses `bench_lr.parquet`. Training rows use `bench_lr_fit.parquet`, which leaves out every LR read through a held-panel reference.
    - Coverage: 10,596 rows, 6.9% of truth rows and .76% of rival rows.
  - The fix's effect is mk − reference. The LR gain is mk-lr − mk.
- **Parameters.** Current, without ranker's weight-scale change: its tier-2 arms land in about 3 h, and the lead allowed this fallback.
- **Regime.** Bench v3 dev, every query scored out of fold, +2q.
  - Strata: np / e180 / pub × class, and × truth NP-database membership (COCONUT or LOTUS). No mixed number.
  - Primary: best-of-spellings RR (R0). Bound: one random drawing per (query, key), seed 0, masked without rescoring (R1, dleak2's canonical set).
  - Paired, query-cluster bootstrap within bench strata, 2,000 draws. Also read on the 142 changed queries and the 32 with a changed truth.
- **Predictions.**
  - Fix (mk − reference): every stratum within ±.01, every interval spanning 0, the C1 strata included.
    - On the 32 queries whose truth lost its self-match, RR falls (point < 0), because the inflated truth anb that scored them is gone.
    - Diagnosis if a stratum moves beyond .01: the reference ranker learned a self-match-inflated weight on anb, and the fix moved how every C2/C3 row reads anb.
  - LR (mk-lr − mk): every stratum within ±.01 and every interval spanning 0, because LIB already carries the same references.
    - pub C2 point ≤ 0, after librival's −.02 on pub C2 queries with a library top rival, where LR's Bayes factors favour NP rivals as often as truths.
    - C1 points ≥ −.003.
- **Cost.** About 2 × 1,100 CPU-s and about 4.2 GiB each, sequential, 6 threads in agents.slice, nice 4. The read is about 60 CPU-s. No GPU.


---
date: 2026-11-23
line: gen
arm: zero-stratum-b-c-d
status: completed
result: "(b) scorer-key mismatch closed, 3 of 2,142 issued hits lost (RR -.0006, np 0); (c) the board's tail and P-B excess fits part of z as catalogued truths demoted past rank 25 (s > 0 at about p .05, magnitude weakly identified); (d) closed on npex-510-h1 (n=116/234; 24639 timed out at 1803 s during writer inserts after completing ranked.parquet and writer rows.parquet): 0/116 e2e_zero_dev_hit on both W1 plain (.9145) and W1+2q top-500 (.9345, vs dev .7394), 0 cco_top1, 0 f1_wrong, 0 unknown_adduct_stamp, 0 short_lists (95% upper bound on per-query failure rate 2.6%)"
topics: board-probes, metric-key, kaggle-serving, c3-absent-truth
parent: 2026-11-23 zero-stratum split; farrival owns (a), formula and adduct mis-assignment
---
### 2026-11-23 · Zero stratum (z about .3 of the board): hypotheses (b), (c) and (d) on CPU evidence

The question is which mechanisms put about .3 of the public board's queries at reciprocal rank 0 when dev puts them
higher, read as board ≈ (1 − z) × dev. Farrival owns (a), formula or adduct mis-assignment. This record covers:

- (b) the scorer's key differs from ours;
- (c) the truth is absent from every database, or catalogued but ranked past the list;
- (d) the kernel fails or falls back on hidden-format inputs.

The predictions were registered before any read in `data/tmp/zero_20261123/PREDICTION.md`; the outcomes are
appended there. All covariates below are descriptive. No weighting was tuned to H1's .370, and H1 is reported beside
dev, not as the hidden set.

#### (b) Scorer key against `casmi.chem.metric_key`: closed

- The Kaggle notebook keys a SMILES by InChIKey14 of `TautomerEnumerator().Canonicalize(mol)` with stereo left in.
  Ours strips stereo first, so in principle a hit for dev could be a miss for the scorer.
- `data/tmp/zero_20261123/scorer_key.py` runs the notebook's logic (RDKit 2026.03.3). It keys the truth through
  train `normalized_smiles` restricted to the panel truth keys. It wrote `scorer_key.json` and
  `scorer_key_rows.parquet` in 59 s at 0.79 GB, through cpujob.
- **Prediction:** a mismatch share among hit rows of .01 on np, with P(> .05) .15. A share of .2 would have made
  (b) a lead.
- **Outcome:**
  - Truth side: the scorer key equals the metric key for all 2,750 truths.
  - Best-hit rows: 3 of 2,218 queries fail the scorer key (all pub C2), and np 0 of 248.
  - The red-team re-read the issued25 lists: 3 of 2,142 hits lost (qids 767, 1711, 2295), RR −.0006, and 0 gained.
- Inside the prediction. This replicates the 2026-11-22 kaggle audit (0 of 1,929). (b) is not a material part of z.

#### (c) Absent or deeply demoted truths: part of z, magnitude weakly identified

- **H1 (CASMI 2022) as a descriptive contrast only** (`data/tmp/never_20261123/h1/h1.py`, `h1.json`):
  - RR .370 [.305, .432]. Share of RR loss: ranks 2–25 .547, ranks 26–500 .361, stage-1 cut .093.
  - H1's truths are COCONUT or LOTUS members at .12 (dev .995). Their median log literature is 0 (dev 3.9) and
    their median CID count is 1. None is in the library (dev .29). They are Orbitrap spectra, 13 per molecule (dev
    2.2).
  - Catalogue reweighting of dev toward H1's profile gives RR510 .52 [.39, .67] at ESS 38. That is too wide to
    use, and descriptive only.
- **Board fit** (`data/tmp/never_20261123/board/deep_fit.py`, `deep_fit.json`, `deep.json`):
  - The model is pred = (1 − z) × dev + s × yield, on the tail (.018) and P-B (.012) probes, at z = .27.
  - s measures how much the board earns from truths that dev ranks deep.

  | weighting | s | 95% profile | chi2 at s = 0 |
  |---|---|---|---|
  | board14w | .114 | [.039, .189] | 8.77 |
  | pool_posterior | .044 | [0, .101] | 3.14 |
  | uniform | .068 | [.014, .122] | 6.40 |

- **Red-team corrections:**
  - Exact Monte Carlo on board14w gives 2ΔlnL 5.1 to 6.2, so claim only that s > 0 (p about .05). The interval is
    about [.01, ≥ .27], and the upper end is not excluded.
  - The yield's effective n is about 20.
  - The dev bootstrap is not a CI and is not reported as one.
  - An H1-like mix gives s .22 [.07, .36].
  - boardw is rejected; board14w is the only weighting that fits (Z chi2 14.5).
- **Reading:** the board is consistent with part of z being catalogued but obscure truths that the ranker puts at
  26–500, which is H1's pattern, rather than truths absent from every database. The data cannot set the size of
  that part, and the whole of z is not excluded.

#### (d) Pipeline failures or fallbacks: no fallback in .510; the labelled end-to-end run is pending

- The .510 board score matches its offline level, so the kernel did not drop to a stage fallback. That rules out a
  global failure, not a per-query loss on hidden-format inputs.
- `big150-writer` scored with the scorer key (`e2e_score.py`, `e2e_why.py`) gives RR .212 with 73% zeros, and the
  formula is wrong in the zeros. That run is prior mode, popularity only: `plain.csv` scores 0 and the writer path
  lifts it to .21. It says nothing about ranker-mode accuracy.
- **Built:** `data/tmp/zero_20261123/npex_set.py` writes `npex_e2e/`, the run's inputs:
  - test.parquet in the hidden schema: 234 np-ex dev-panel molecules, 1,097 spectra of the ten adducts;
  - sample_submission.csv;
  - labels.parquet;
  - pairing.parquet. Its rr510 is .751: C1 .928 (36), C2 .882 (103), C3 .543 (95).
- **Registered prediction:** e2e zero where rr510 > 0 on at most 4 of 234 (P .8). A count of 15 or more would put a
  per-query pipeline loss into z; 40 or more would make (d) a leading cause.
- Because .510 excludes no library copies of test scans, e2e RR itself is inflated. Only that one-sided count is
  read.
- **Pending:** kaggle runs .510 in ranker mode through `scripts/kaggle/local_e2e.sh` to
  `data/tmp/kaggle_stress/npex-510`, if the lead approves. `e2e_score.py npex-510` then scores it.

#### Probes

- For (a), `queries_protonated` in `scripts/kaggle/population_probes.py` is ready. It splits z by adduct class,
  where np-ex shows no class penalty.
- `queries_formula_confident` is an optional second probe. Both are query masks, queued behind D1
  (`rows_lowlit_np`, which tests (c)'s obscure-truth reading directly) and fsi-fix. They are cleared with the lead,
  not submitted.

#### State at the 2026-11-24 suspend: (d) not yet read

- **First run failed.** npex-510's first run exited in 0 s, before any compute: the writer-release verify found
  stale `__pycache__` and numba caches in the local `casmi-writer-c2-insert` copy. Kaggle cleaned the copy, which
  now matches its manifest exactly, and requeued it as mlq 24614, waiting for GPU memory.
- **When `data/tmp/kaggle_stress/npex-510/work/submission.csv` lands:**
  - Run `scripts/host/cpujob --mem 3G --threads 1 --name e2e-npex --time-limit 10m -- .venv/bin/python
    data/tmp/zero_20261123/e2e_score.py npex-510`.
  - Read the one-sided count `e2e_zero_dev_hit` against the registered prediction: at most 4 of 234 (P .8); 15
    or more is a real loss; 40 or more makes (d) a leading cause.
  - Read farrival's (a) checks alongside: `cco_top1` (predicted 0), `unknown_adduct_stamp` (predicted 0), and
    `f1_wrong` (predicted .01–.02 of 234, all non-protonated).
  - Then set this record's status and result.
- **If it hits 30 min:** kaggle runs the halves `npex_e2e_h0` and `npex_e2e_h1` into `npex-510-h0` and `-h1`, and
  the two submissions are concatenated before scoring.
- The panel rescore is cancelled. farrival found its lowlit-NP panel invalid (farrival 3f9d8762):
  - 100 of its 107 truths are corpus structures by metric_key;
  - 322 of its 357 spectra are re-deposits of corpus spectra at cosine above .95;
  - no leak-free local panel exists, so new data is the user's call.
  - The stage-2 rescore plan (anatomy `arm_full` and `arm_noPRIOR` fold boosters on a DUMP=1 frame) stands for any
    future held-out panel.

#### 2026-11-24 update (lead): (d) closed on `npex-510-h1` (`n = 116`)

- Both halves hit the 30-minute wall limit (`24638` h0 timed out at `[1751s] analog features` before stage 2; `24639` h1
  timed out at 1803 s in the writer's final insert-scoring step, after completing both W1 stage-2 `ranked.parquet`
  (1,731,237 rows) and writer top-500 `rows.parquet` (57,447 scored candidates)).
- Scored `npex-510-h1` (`n = 116`) directly from its completed `ranked.parquet` and `rows.parquet` using exact top-500
  within-formula `+2q` fusion and the Kaggle scorer key (`data/tmp/lead/score_npex_h1.py`, mlq `24734`, 11 s, 0.73 GB
  anon; output `data/tmp/lead/npex_h1_score.json`):
  - **W1 plain:** `paired_rr_e2e = 0.9145` (vs `paired_rr510 = 0.7394`), `e2e_zero_dev_hit = 0 / 116`, `cco_top1 = 0`,
    `f1_wrong = 0`, `short_lists = 0`, `unknown_adduct_stamp = []`.
  - **W1 + 2q (top-500, no inserts):** `paired_rr_e2e = 0.9345`, `e2e_zero_dev_hit = 0 / 116`, `cco_top1 = 0`,
    `f1_wrong = 0`, `short_lists = 0`.
- **Verdict:** 0/116 per-query losses gives a 95% one-sided upper bound of 2.6% (well below the registered `>= 15/234`
  real-loss bar and `>= 40/234` leading-cause bar). Hypothesis `(d)` is closed without re-spending GPU leases on `h0`.
  (Caveat: final writer-insert interleaving was not reached in `24639`, and `e2e` RR itself is inflated because `.510`
  retains training/library copies; only the one-sided zero-hit and format/formula checks are read, as registered.)

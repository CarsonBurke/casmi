---
date: 2026-10-08
line: legacy
arm: v10-plan-red-team-and-the-first-two-submissions-pre
status: completed
result: W1 guided generation LB 0.484 (pre-registered 0.467, 5-95% .401-.529); series prior +.0021 tie; env prior +.0065 not adopted; C3 loss is ranking not reach (1-2 edit best case +.012); W0 novel-first pre-registered 0.135
topics: generation, editsearch-guided, c3-absent-truth, kaggle-serving
moved_from: ABLATIONS.md line 838 at b2b89c7b
---
### v10: plan, red team, and the first two submissions pre-registered (2026-10-08)

Four analyses (`data/tmp/v10_{loss,arch,eval}/`, `data/tmp/v10_diag/`) and a red team of the plan built on
them (`data/tmp/v10_redteam/`) give [v10 plan](docs/history/v10-plan.md). Findings that change direction:

- **The current ranker's list-scaling forecast is modest.** The stage-2 reduced-data curve
  (`v10_arch/curve.log`: -0.020 at half the lists, -0.063/-0.082 at a quarter) shrinks by about 0.38x per
  doubling. Extrapolating that pattern suggests about +0.012 from unlimited similar lists, conditional on
  this model, its features and the extrapolation. Fixed rounds and unrenormalised weights confound the
  small-data fits; this is not a universal upper bound. The in-pool loss (0.15 of hidden MRR at ranks 2-25,
  mostly same-formula isomers) motivates testing new evidence.
- **The C3/Z split of the loss budget is not identified.** Posterior corr(C3, Z) = -0.91. Only C3 + Z = 0.47 of
  the hidden test (5-95 %: 0.35-0.60) is identified.
- **"Generated first" is not a composition probe.** 91-99 % of eval C1/C2 truths are themselves guided or
  generated products, so that order predicts 0.379 on the LB. The probe has to put products in no database
  first (`casmi.submit --mode novel-first`, `casmi.rank.KNOWN`).
- **A list factory from corpus structures with spectra rebuilds library-coverage bias #1** unless folds are
  cluster-split, relatives above 0.7 Tanimoto are masked, and C3 relative similarity is matched to the
  reference. It is demoted to a pilot under those rules.
- **A transductive series prior is missing.** np truths are each other's best analogs for 21-23 % of np C2/C3
  queries. It is being tested offline on np (W2).

**W1: guided generation, production boosters.** `data/models/ranker_v3frag_g_s2`: one stage-2 fit on the guided
pool (`data/tmp/v10_g/fit.sh`, omni code; headline 0.5415, identical to the bag's fit 0 in the rankfold chain).
Overlay `casmi-overlay-v10-guided`: inverse v3_frag, stage 1 `ranker_v3_frag_hn_nosid`, guided stage 1
`ranker_v3_frag_hn_nosid_g`, forward v2, readout `readout_fwd_v2_g.pt`. Guided rows carry no library features
in the eval chain but get them in the kernel. That is not a mismatch: 223 of 3.77M new rows have library
spectra.

- **Pre-registered LB prediction:** 0.467 (5-95 % 0.401-0.529), against 0.458 for the unguided bag (g_bag8 in
  `v10_redteam/cal_probe.log`).
- Kernel time about 175 min.
- Hidden-like rehearsal (mlq 12124): 58.2 min locally (43.2 for v6n), 15.9 GiB peak, 398 rows, the same 3
  unreadable queries with only the fallback. The metric's `score()` accepts the file.
- Submitted as kernel `casmi-submit-v10-guided` (`data/tmp/v10_submit/submit.sh`).
- **Observed LB: 0.484**, submission `56972319`, recorded by the existing watcher at 2026-10-09
  01:23:43 UTC. Residual to the preregistered prediction is +0.017, inside its interval.
  A read-only Kaggle API check at 01:34 UTC listed this score first, ahead of 0.481; this is a
  timestamped public-board observation, not hidden-score evidence. The candidate-prior comparison
  retains its pre-result frozen calibration and does not condition on this new score.

**W0: novel-first probe.** Overlay `casmi-overlay-v10-novel-first`: the same models, with products in no
database or library above the rest, each group in stage-2 order.

- **Pre-registered LB prediction:** 0.135 (5-95 % 0.03-0.26). Offline: np C3 0.72, pub C3 0.51, np C1 0.19,
  np C2 0.13, pub C2 0.02, e180 0.004.
- **Decision, fixed beforehand:**
  - Below about 0.07: the novel slice is mostly not reachable by one-edit generation (or the pipeline fails on
    it). Ordering and evidence (W2, W3) come first, and generation beyond one edit is deferred.
  - Above about 0.2: generation (more guided seeds, a learned generator) comes first.
  - It does not separate an unreachable Z from a pipeline failure.

**W2: transductive series prior, not adopted** (`data/tmp/v10_series/`). For each candidate, its similarity to the
other queries' stage-1 top-20 in the same batch (np one batch of 250, pub 4 of 375; Morgan r2, softmax posteriors
of the out-of-fold stage-1 score). Five features: max to top 1, max to top 5, best posterior-weighted mean,
summed excess similarity, and the summed posterior of the same structure. No labels are read. C3 truths kept in
other queries' lists are dropped, since at test they are in no database.

- Paired against `ranked_v3frag_g_s2`, 4 jittered fits each: +0.0021 (90 % -0.0023..+0.0062, p 0.79).
  Calibrated: +0.002 (5-95 % -0.001..+0.004). A tie.
- **The np gain is not series evidence.** The same fold boosters score np at 0.7047 with series features
  computed against a pub batch, 0.7054 with them zeroed, and 0.7038 with the real ones. Batch size from 50 to
  250 changes nothing.
- The decisive-pair signal is slightly positive on np and negative on pub C1/C2. The within-query AUC (0.65-0.75)
  is mostly natural-product likeness, which stage 2 already reads. A post-hoc rank_score + lambda * series_emax
  helps unweighted np by about 0.01, but importance-weighted only +0.0005. The signal sits in popular,
  well-covered queries.
- Series-seeded guided generation (on paper): no np C3 truth and about 0.3 % of pub C3 truths are one edit from
  another query's top 10 and missing from the guided pool. Not built.

Decision: no adoption and no submission. The module (`casmi.series`) was removed.

<a id="record-w3-diagnostics"></a>

**W3: tested same-formula feature diagnostics** (`data/tmp/v10_iso/`). The lost
queries are those with the truth in the stage-2 shortlist but not at rank 1. There are 737 of them on np and
pub, carrying 0.243 of the calibrated loss (0.172 at ranks 2-25). The truth's median rank is 4, so beating only
stage 2's top-1 rival recovers at most 0.050.

- **By relation to the rival:**
  - 97 % share the truth's formula.
  - Same Murcko scaffold with a substituent moved: loss 0.070.
  - Near-isomer on another scaffold: 0.054.
  - Related skeleton: 0.065.
  - Different skeleton: 0.036.
  - Sugar or acyl position: 0.009.
- **Fragmentation evidence has no signal.**
  - Bond-cut fragments (up to 2-3 cuts) of truth and rival reach the same peaks: their fragment masses overlap
    with Jaccard 0.8-0.9.
  - A MAGMa-style cut penalty prefers the truth in 46 % of won and 46 % of lost pairs.
- **Library spectra separate them only weakly.** Library spectra of the wrong isomer match the query at a
  median of 0.75, against 0.85 for true references (AUC 0.62, or 0.61-0.70 for the same adduct and energy).
- **Combining spectra differently does not help.** Only 8 % of lost pairs have any single spectrum that
  favours the truth. Re-aggregating fwd-v2 across spectra (per-spectrum z-scores, rank votes, per polarity)
  does not beat `fwd_ll`.
- Fragmentation-tree consistency and a joint multi-spectrum likelihood were therefore not built.
- **What stage 2 follows:** the rival leads on `fwd_readout` (0.73 of the loss-weighted pairs), `fwd_ll` 0.70,
  `ana_max` 0.65 and the prior 0.60. It is more often in PubChem (88 % against the truth's 45 %) and in the
  library (32 % against 6 %).

**Environment prior** (`casmi.envprior`, omni worktree). It scores how typical a candidate's unhashed Morgan
radius-2 environments are in 466k COCONUT/LOTUS structures against 575k PubChem-only ones, with each structure
left out of its own counts. Columns: `env_ratio`, `env_np`, `env_np_min` and `env_seen`.

| arm, 8 paired jittered fits | headline mean | calibrated diff (SE) | at C3 share 0.1 / 0.55 |
|---|---|---|---|
| baseline bag | 0.5404 | - | - |
| + env prior | 0.5463, all 8 paired diffs positive | +0.0065 (0.0030) | +0.0003 / +0.0147 |
| + env prior, novel candidates only | 0.5440 | +0.0025 (0.0031) | +0.0007 / +0.0049 |

- Per cell: np C3 +0.043 (SE 0.017), pub C3 +0.019 (0.005), pub C1/C2 -0.007/-0.005, e180 C2 -0.014 (0.007).
- Cost: a 25 MB asset, about 30 s at test.

Decision: not adopted. The gain is half the bar, it exists only if C3 is large, and it costs about 2 SE on e180
C2. It stays as an input for W5 or a C3-gated arm, depending on W0.

**Scope correction at continuation (2026-10-08).** These diagnostics show weak discrimination by the tested
bond-cut mass sets, cut penalties, reference similarities and forward-score aggregations. They do not prove
that the raw spectra lack useful intensity, rearrangement or joint-spectrum information, or that every
fragmentation-tree model would fail. The prior is unadopted on its measured gain and stress-cell cost;
new spectral evidence remains an open hypothesis. The reduced-data curve's +0.012 extrapolation similarly
models the present ranker/features, rather than bounding every possible list factory or learned ranker.

<a id="record-w8-reachability"></a>

**W8: generation beyond one edit, not built** (`data/tmp/v10_gen/`, `RESULTS.txt`). Covers all 682 np and pub
C3 queries on the guided pool, with calibrated C3 weights (obscurity 0.75); a calibrated gain is
0.293 x C3 weight x reciprocal rank.

- **Present: 0.770 of the C3 weight.** In-pool RR 0.367 (weighted MRR 0.283). Truths produced only by guided
  generation have RR 0.44; those whose guided seed similarity is 0.5 or less, about 0.31.
  **The C3 loss is mostly ranking, not reach.**
- **Missed: 0.230.**
  - 1 edit from a database seed that was not selected: 0.071, all pub. That seed's rank in its window under
    the current references: 20 or better 0.001, 50 or better 0.011, 200 or better 0.034.
  - Reachable 1-2 edits from the stage-2 top 100 or the selected seeds: 0.052. Only 0.015 of that is not also 1
    edit from a database seed.
  - 2 edits from any database structure: 0.107, but its seed is in the window's top 20 for only 0.032.
  - Beyond all of these: 0.119. Their median Tanimoto to the best top-100 candidate is 0.63.
- **Best case, perfect selection and no rivals:**
  - (a) more or better 1-edit seeds: +0.008 (realistically +0.003-0.004);
  - (b) a 2-step edit search: +0.006 (+0.004 for roots in the top 20);
  - everything within two edits: +0.012.
- **Cost of the extra candidates.** Guided generation cost -0.008 calibrated on C2 for its 3.77M rows. (b) adds
  about 10k products per query from 5 roots, about 7x guided generation, and +2-3 h of T4 inverse scoring.
  Intermediates sit at the wrong mass, so the spectrum cannot steer a beam.
- **A learned generator.** It is the only route to the 0.119 beyond two edits. If it found every missed truth
  it would be worth about +0.025 (0.293 x 0.23 x RR, with RR about 0.31 there). It waits for W0.

Decision: no further generation work on the eval's C3. The lever is ranking the 77 % of C3 truths that are
already in the pool (RR 0.37): the novel/known decision (W6) and novel-candidate evidence.


# Ablations

What was tried, what it was measured against, and what was decided. Numbers are the offline headline
(`casmi.eval.report`) unless marked LB. Read the validation protocol first: it says which
differences mean anything.

## Validation protocol

### The headline

Class-mix-weighted MRR@25 (C1 / C2 / C3 = 0.16 / 0.45 / 0.39) over two pools at equal weight:

* `np`: the test instrument, 250 structures.
* `pub`: natural products on other instruments, 1,500 structures.

Queries are pool-balanced within each class. Unseen queries are importance-weighted toward the
structures a test query can have (`OBSCURITY = 1`, `casmi.eval.report`): C2 by the joint (library
coverage, popularity) cell, C3 by coverage, of COCONUT/LOTUS structures without public spectra. Query
spectra are subsampled to the test's spectra-per-molecule distribution. Both changes followed the
first pipeline LB score (see "LB gap diagnosis"). The ranker is scored
out-of-fold (5 query folds; one query per molecule).

There are two eval versions:

* **v1** (`data/eval`): the eval all results so far were measured on.
* **v2** (`data/eval_v2`, being built): it fixes the audit's leaks and optimistic simulations (below).
  Numbers from v1 and v2 are not comparable. Every ablation compares systems on the same version.

Kaggle discussion 743974 splits validation the same way: its regime A (structure with public spectra
elsewhere) is our C1, regime B (structure known, spectra hidden) our C2, and regime C (novel) our C3.
Its CV (A 0.846, B 0.584) uses a different pool and candidate set, so it is not comparable to ours.

### Noise: what difference is real

`casmi.studies.validation` resamples queries within each (pool, class) cell, the same resample for
every system, so differences between systems are paired.

* Stage-1 ranker (v1): 0.506, 90 % interval 0.484–0.529 (±0.022).
* Adopt a change when the paired 90 % interval of its difference excludes 0 (`p_better` ≥ 0.95), or
  when the gain is large, mechanistically expected, and no class gets worse.
* The `np` cells are small (C1 40, C2 113, C3 97), so per-cell `np` numbers are directional only.
  The `pub` cells (136 / 779 / 585) carry most of the power.

### C2 reweighting: fixed twice

A test C2 structure has no public spectra, so it is far less known than an eval C2 truth (a structure
whose spectra were withheld). The eval reweights C2 queries toward the popularity profile of the
440,744 COCONUT/LOTUS structures without spectra (`casmi.studies.c2_reference`).

1. **The obscure mass rested on 4 queries.**
   * The `np` pool has almost no obscure C2 truths.
   * Per-pool importance weights gave most of the target mass to the `np` cell's 2 least-known
     queries: effective sample size 3.9 of 113.
   * The bootstrap interval was lopsided: 0.458–0.576 around 0.491.
   * Fix: the bin shares are now pooled across pools, so `pub` (and `e180` in ranker training)
     represent the obscure bins. This assumes performance on an obscure structure does not depend on
     the pool. Where both pools have data, `np` beats `pub` (C2 MRR 0.86 vs 0.68 at 10–99 papers,
     0.90 vs 0.84 at 100+), so borrowing from `pub` is, if anything, conservative.
2. **Literature alone understated the gap (audit).**
   * At equal literature count, eval truths have several times the synonyms and twice the patents
     of the reference.
   * The bins are now on the combined popularity score (`prior_score`: literature, patents,
     synonyms).
   * The reference puts 59 % of structures in the lowest bin; `pub` C2 has 17 % there and `np` 0 %.
   * Popularity exactly 0 (24 % of the reference) is pooled with the next bin, because only 3 eval
     C2 truths have it. That residual gap is still optimistic.

| stage-1 ranker (v1) | original | pooled literature bins | pooled popularity bins |
|---|---|---|---|
| headline | 0.491 | 0.509 | 0.506 |
| interval | 0.458–0.576 | 0.487–0.531 | 0.484–0.529 |
| `np` C2 n_eff | 3.9 | 12.9 | 16.4 |
| prior-only prediction | 0.148 | 0.131 | **0.1195** |

The ranker barely depends on C2 popularity (0.588 / 0.547 / 0.506 at obscurity 0 / 0.5 / 1). The
prior alone collapses (0.337 / 0.228 / 0.119).

### Calibration against the leaderboard

LB sd is about 0.04 per submission (about 130 public molecules), so one LB point is a coarse check.

| submission | offline prediction | LB |
|---|---|---|
| PubChem popularity prior only | 0.1195 (obscurity 1); 0.228 at 0.5; 0.337 at 0 | 0.119 |
| v2 pipeline, inverse 7 epochs + ranker (kernel v2) | 0.545 [0.524, 0.567]; 0.449 under coverage weighting | **0.325** |
| v2 baseline pipeline (kernel v3, `casmi-models-v2base`) | 0.518 [0.496, 0.540]; 0.396 under coverage weighting | **0.318** |
| NP-database members first, then the prior (`--mode np-prior`, probe kernel v3) | 0.213 | **0.169** |
| k_np22: ranker trained on a 22% non-NP mixture | 0.422 (headline); calibrated 0.345 | **0.346** |
| NP-database members last (probe) | calibrated 0.016 | **0.010** |
| e7fix_k: inverse `v2_e7fix` + k scores, ranker as is | 0.392 (headline); calibrated 0.321 | **0.351** |
| joint_x2_hn: graph tower + cross head inverse `v2_joint_x2`, ranker with 500 hard negatives | 0.449 (headline); calibrated 0.368 | **0.380** |
| v3frag_s2: inverse `v3_frag`, `nosid` stage-1 ranker, stage-2 rerank of the top 500 with fwd-v2 | 0.5164 (headline); calibrated 0.420 (0.350–0.491) | **0.466** |
| v3_frag_jepa (LeJEPA v1 init), same two stages | 0.5041 (headline, −0.012 against v3frag_s2, p_better 0.04) | pending |

**v3frag_s2 on the LB: 0.466 (2026-10-04)**, +0.086 over joint_x2_hn and 0.046 above its calibrated
prediction (inside the 5–95 % band, near its top). The #1 public score is 0.471. The forward rerank's
gain is larger on the LB than offline (+0.045 headline); the calibration should be refit with it (C3 and
Z shares are the likely misfit, as the forward model's gain is concentrated on novel structures).

Refit with nine scores, v3frag_s2's included (11418, 2026-10-04): v3frag_s2's posterior prediction is
0.448 (0.382–0.514) against 0.466 observed, so the refit absorbs it without strain. v3_jepa_s2 is predicted
0.441 (0.376–0.505), 0.007 below v3frag_s2, consistent with its −0.012 headline: as LB evidence the
LeJEPA-init submission is a tie at best. The composition's posterior: C1 0.12, C2 0.27, C2n 0.08, U 0.05,
C3 0.25, Z 0.22, obscurity 0.84. Z (truths no system finds) still takes about a fifth, so candidate recall
remains a lever separate from ranking.

Refit with all eight scores (2026-10-03; tables rebuilt in `data/eval_v2/studies/`): every system lies
within 0.033 of its posterior prediction, and joint_x2_hn within 0.002 (0.378 predicted). Paired to e7:
joint_x2_hn +0.020 (5–95 % +0.001 to +0.042), the first difference whose interval excludes 0; joint_x2
without hard negatives +0.016. The best-fitting compositions still give 0.35–0.5 to Z (truths no system
finds), so recall of the hidden truths, not ranking among found ones, bounds the score. The public LB
top was 0.471 that day, with a cluster at 0.42–0.44.

e7fix_k is the calibration's largest miss so far: −0.024 against e7 predicted, +0.026 on the LB. Refit
with it, the calibrated eval still ranks it 0.014 below e7 while the LB has it 0.026 above, a 0.04 gap
in a paired difference. Either one LB draw is about 1 sd high (LB sd is about 0.04, but paired
differences between similar pipelines should vary less), or the eval underrates the
truths-as-negatives fix. That fix mainly changes how C2/C3 truths score, and the eval's C2/C3 truths
are the very structures the fix stopped penalising, so its eval effect should be positive, not
negative. Unresolved; treat calibrated differences under 0.03 as ties.

A second public anchor: a library-only submission scored 0.151 on the LB. Our library similarity
alone (`lib_sim_max`, unmatched candidates last) scores 0.123 offline: C1 0.92 `np`, 0.60 `pub`, and
C2/C3 0. That gap is within one LB sd, and on the high side, so it gives no sign that the eval
overstates library matching. The public method and ours differ, so this checks only C1's share and
difficulty, not the inverse model or the ranker.

The probe rules out the eval as sampled: obscurity 0 predicts 0.34. Every pipeline submission adds a
row here. A gap beyond about 2 sd (0.08) means an unmodelled shift.

### LB gap diagnosis (2026-10-02)

The first pipeline submission scored 0.325 against 0.545 offline, about 5 LB sd. The prior-only probe
(0.119 vs 0.1195) and the library-only anchor had matched, so retrieval, popularity and C1 transfer; the
loss is in C2/C3 ranking (hidden non-C1 MRR about 0.21 against about 0.5 offline).

**Not a test-time bug.**
* Inverse inputs: the 1,184 `enveda-np-examples` rows of the competition train file, put through the
  test conversion (`casmi.data.test_set`), give bit-identical peaks, precursor, adduct, domain, library
  and collision-energy inputs to their corpus rows.
* A read-only audit of the test path (featurisation, query masses, generation, ranker feature order and
  fold averaging, metric key, kernel) found no divergence that changes test semantics. The placeholder
  scored 0.9256 on Kaggle and locally.

**Eval biases found (each makes the eval easier than the test):**

| # | bias | evidence | fix |
|---|---|---|---|
| 1 | **Library coverage of unseen truths.** Eval C2/C3 truths are structures with public spectra, which come in deposited series; leave-one-out keeps the series in the library and analog index. | Tanimoto to the nearest other library structure (`casmi.eval.coverage`): median 0.80 `np`, 0.74 `pub` C2/C3 truths, against 0.52 for COCONUT/LOTUS structures without spectra (22 % above 0.7, against 60–79 %). C3 MRR falls from 0.37 to 0.16 (`np`) and 0.18 to 0.09 (`pub`) reweighted to the reference coverage. `ana_max_pct` is the top ranker feature. | joint (coverage, popularity) importance weights for C2, coverage for C3; also the ranker's training weights. e7: 0.545 → 0.449; baseline 0.518 → 0.396 |
| 2 | **Spectra per query.** `pub` 10.7 (p90 24), `np` 4.7, test 3.0. | placeholder test: 55 / 97 / 99 / 106 / 24 / 14 / 5 molecules with 1 / … / 7+ spectra | `casmi.data.splits.subsample_spectra` (exclusions still from the full lists); the pool (query masses) is kept |
| 3 | **Inverse conditioning.** At test every spectrum is from an unseen library; in the eval only `np` was, `pub` and `e180` used their trained library rows (90 % of ranker training queries). | audit; `inv_*` features carry 47 % of the ranker's gain | `casmi.inverse.score` conditions every spectrum as unseen by default (`--own-library` for the old behaviour) |
| 4 | **NP-database membership.** `pub` truths are drawn from COCONUT/LOTUS; 61 % (`np`) and 84 % (`pub`) of C2 truth rows are members, against 0.4 % of candidates; after reweighting, 99 % of C1/C2 weight. The ranker uses it (`np_likeness`, which only COCONUT members have, 0.06 gain; `in_coconut`). | an NP-first prior scores 0.213 offline against 0.119 for the prior alone, but **0.169 on the LB**: about 22 % of hidden C1/C2 truths are popular PubChem compounds outside both databases (below) | `NON_NP_SHARE` in the headline; ranker trained on the mixture (below) |
| 6 | **The ranker under-trusts library matches on `np` C1 (not a defect).** | `np` C1: library similarity alone (`lib_sim_mean`) 0.94 MRR against the ranker's 0.84 (7 queries lost, 2 won). Contributions in the lost queries: inverse percentiles +0.9 and `ana_max_pct` +0.3 for the winner against about 0.27 for the truth's 0.6–0.9 library match. In C2/C3 (84 % of the mix) every library-matched candidate is wrong, so a moderate match is ambiguous across classes; library-only wins on `np` C1 only because the class is known. | none: putting the best library match first when `lib_sim_mean` ≥ 0.6 / 0.7 / 0.8 / 0.9 moves the headline +0.001 / −0.001 / +0.001 / −0.001 (`np` C1 +0.04–0.06, `pub` C2 −0.01–0.015; 11247, 11248). Same-domain features `lib_dom_sim_*` gave +0.003, all `pub` C2 (11234–11240): rejected |
| 5 | `np` analogs include other `np` eval structures (21–23 % of `np` C2/C3 queries' best analog) | audit: truth `ana_max` 0.547 → 0.518 without them | covered in part by #1 |

Measured under the coverage weighting (headline = obscurity 1; inverse `v2_e7` unless noted):

| change | headline | paired difference | job |
|---|---|---|---|
| ranker trained with coverage weights (e180 in training) | 0.456 | +0.007 vs trained on popularity weights | 11221 |
| ranker without `e180` | **0.480** | +0.024 [0.009, 0.042], p 0.998: adopted (`TRAIN_POOLS`) | 11222, 11224 |
| inverse `v2_e7fix` (no held-out decoys, unknown slot), without `e180` | 0.468 | −0.012 vs `v2_e7`; vs the line above n.s. | 11223, 11225 |
| + test-like spectra counts (#2) and conditioning (#3) | 0.461 | −0.007 [−0.021, 0.007] vs `v2_e7fix` | 11227–11231 |

#2 and #3 are real but small. Coverage closes about half the gap (offline about 0.46 against LB 0.325);
the rest is within reach of the unconfirmed class mix (C3 at 0.55 costs about 0.07), #4 and LB noise
(sd 0.04).

**#4: hidden truths outside the NP databases.** Both probes rank deterministically on the same hidden
queries, so their difference is far less noisy than either score.
* Offline, every C1/C2 truth is effectively a COCONUT/LOTUS member: the prior's 0.119 comes from members
  only, and the e180 pool (synthetic, non-member truths) scores 0.001 under the prior. Unpopular
  non-members cannot be what the test has, since the prior already matches the LB exactly.
* Popular non-members fit both probes. With every eval truth's NP annotations cleared (popularity
  unchanged), the NP-first prior scores 0.012; 0.169 = (1 − f) 0.213 + f 0.012 gives **f = 0.22**.
* f is weakly identified (red-team review): the paired probe difference has SE about 0.019 on about
  130 public molecules, so f is about 0.22 ± 0.12, a 90 % range of roughly [0, 0.43]. The probes cannot
  place the non-members in C1 or C2 (all-C1 and all-C2 fits change the ranker's correction from 0.011
  to 0.056), nor rule out a share of unpopular non-members (up to about 0.3 within the prior probe's
  noise). A third probe (members last) would separate these.
* Dropping every NP feature from the ranker is not the answer: 0.385 against 0.461 (−0.076
  [−0.100, −0.054], 11232/11233), and a ranker that ignores membership also ignores it where it holds.
* The current ranker on cleared truths (out of fold, scratch study 11238, `np_likeness` not yet
  cleared, so optimistic): C1 0.80 → 0.65, C2 0.66 → 0.37; at f = 0.22 the headline is 0.427 instead of
  0.461.
* Fix (`casmi.rank`, `casmi.eval.report`): the ranker's table carries `rank_score_non_np`, every query
  scored out of fold with its truths' NP annotations cleared (`as_non_np`, all of `NP_DB`), and the
  headline mixes C1/C2 reciprocal ranks at `NON_NP_SHARE`. `--non-np-share` trains on the same mixture
  with cleared copies of the member-truth queries in their own folds. Paired comparisons refuse
  tables where only some scores carry cleared scores.
* Membership also shows through generation: seeds are members only, so 76 % of member truths are
  also generated (4.5 % of non-member truths) with many routes. A first clearing that left `generated`,
  `n_routes`, `edit_*` and `seed_*` set (11241–11243: 0.397 → 0.418, +0.021 [0.007, 0.033]) let the
  augmented ranker recover membership; `NP_DB` now clears them too (11244–11246).

| ranker (inverse `v2_e7fix`, `k` scores, np+pub) | as is (f = 0) | headline (f = 0.22) | job |
|---|---|---|---|
| trained as is | 0.461 | 0.392 | 11244 |
| trained on the mixture, `--non-np-share 0.22` | 0.449 | **0.422**: +0.030 [0.015, 0.044], p 0.999: adopted (default) | 11245, 11246 |

The gain against f (paired): −0.013 [−0.030, 0.002] at 0, +0.009 at 0.11, +0.030 at 0.22, +0.051 at
0.33, +0.070 at 0.43, breaking even at about 0.07. The as-is ranker projects 0.326 at f = 0.43, the
pipeline's LB score, so f near the top of its range would close the whole gap; the e7fix-k and k-np22
submissions test this.

### Submission rehearsal (11193)

The Kaggle kernel's pipeline, rehearsed locally from a fresh tree: no warm caches, 4 cores, a 29 GB
memory cap, and fp16 autocast as on a T4. It runs on the placeholder test (400 molecules) in 14.2 min,
with a peak of 11.7 GiB. Stages: pool with generation 105 s, inverse 5 min (mostly fingerprints),
analog index and features 5 min, ranking 2 min. The placeholder spectra are verbatim training spectra,
so this checks correctness, not quality: MRR@25 0.926, top-1 0.865.

Kaggle runs the kernel (T4, fp16) on the placeholder test in 56 min: pool 7 min, inverse 21 min,
analogs 15 min, ranking 11 min. Its MRR@25 on the placeholder is 0.9256, identical to the local
rehearsal.

New kernels get Kaggle's current image, which moved to Python 3.13 on 2026-10-02, and the asset wheels
are cp312 (the probe kernel failed on them twice). `kaggle/kernel/kernel-metadata.json` pins
`docker_image` to the image `casmi-submit` was created on; every kernel copies it.

**Stage-2 rehearsal (11379, overlay `casmi-overlay-v3frag-s2`).** The overlay carries `v3_frag`, the
`nosid` stage-1 ranker, `fwd-v2` and the fixed stage-2 boosters. It runs on the uploaded assets, with
the same caps as above plus a 15 GiB GPU limit, and the allocator configured first. 25.4 min on the
placeholder test:
* pool with generation: 2 min;
* inverse (graph tower with fragments, fp16): 15.5 min;
* library and analog features: 4 min;
* ranking: 1.5 min;
* forward scores for the 200k shortlisted candidates: 86 s;
* rerank: 4 s.

Peak RSS is 18.7 GiB in the main process and 12.6 GiB in the largest child. All 400 queries are
answered. Scored against the placeholder's truths (its spectra match training spectra exactly), MRR@25
is 0.966 and top-1 0.935, up from 0.926 for kernel v2. That checks correctness only. At the earlier 4x
Kaggle/local ratio, expect about 100 min on Kaggle.

The first rehearsal failed at once. The source expected a `pc_sids` column, and the assets' database
predates it. Removing `pc_sids` fixed it.

### Learning-loop review (2026-10-02)

Three independent read-only reviews covered the inverse training loop, the ranker and eval, and
test-time parity. Each claim below was verified before acting on it.

| # | finding | status |
|---|---|---|
| 1 | **Validation and eval truths were trained as negatives.** The decoy pool holds every corpus structure, and 3,459 of the 3,474 held-out structures (validation plus C2/C3 query truths) were sampled as negatives, so training taught the model that exactly those structures are wrong. This likely drove part of the post-epoch-7 validation decline. It also biased eval inverse scores against C2/C3 truths, which hidden-test truths share only by chance. | fixed: `MoleculeData(held_out)` drops them from the decoys; retrain `v2_e7fix` (11198) |
| 2 | **The test library embedding was never trained.** Test spectra are labelled `enveda-np-examples`, whose 1,184 spectra are all `np` eval queries, so its embedding row stayed at its random init and every test and `np` query was conditioned on noise. | fixed: an `unknown` library slot, trained by `lib_dropout` 0.1; untrained libraries map to it, or to a proxy via `--unseen-lib` (`enveda-180`, same pipeline). Scored both ways (11199, 11200) |
| 3 | fp16 on the T4 vs bf16 in training | ruled out (11196): over 3.5M `np` scores, none non-finite; fp16 is closer to fp32 than bf16 is (mean abs. difference 0.002 vs 0.018); inverse-only MRR identical to fp32 |
| 4 | The ranker docstring claimed training weights match the headline; training adds `e180` (synthetic chemistry, 0.23 of the C2 weight) and pools its C2 popularity shares | docstring corrected; `--train-pools` ablation without `e180` and at 0.5 (11201–11204) |
| 5 | `eval_masses` drew ppm errors by position after an unordered `group_by` and join | fixed: sorted by qid. Reproduces every existing eval mass exactly, so no rebuild is needed |
| 6 | Residual C3 route/seed signal (route features alone give C3 MRR 0.11 `np`, 0.06 `pub`; 0.44 in v1) | ablation `--drop` route and seed features (11205) |
| 7 | Headline is out-of-fold (random query folds; one row per metric key), with no feature encoding truth, pool or class; tautomer labels and ties are handled | checked, fine |

The remaining LB gap risk is distributional, not a bug: C3 novelty (headline 0.479 / 0.450 with C3
truths capped at nearest-relative Tanimoto 0.7 / 0.6), the unconfirmed class mix (C3 at 0.55 costs
about 0.07), and analog coverage of eval C2/C3 truths (series with deposited relatives).

### Leakage audit and fixes

A subagent audited the eval for leaks and for simulations that make the eval easier than the test.

| # | finding | direction, size | status |
|---|---|---|---|
| 1 | **C3 route features.** An eval C3 truth is a known compound, and its derivatives (glycosides, esters, ethers) and other records stay in COCONUT/LOTUS. So the truth is regenerated by detach edits from many well-studied seeds. Truth vs generated decoys: n_routes median 3 vs 1, seed literature 14 vs 2; first route detach 24 % vs 2.4 %. **n_routes alone gives C3 MRR 0.44.** A novel test compound rarely has known derivatives. | optimistic, about 0.03–0.08 of the headline; the ranker also learns to trust route features | ablation queued (`--drop` route and seed features, job 10958). v2 drops every seed that contains the truth (detach edits) or shares its metric key (`c3_seed_exclusions`) |
| 2 | **C2 popularity** beyond literature (synonyms, patents, PubChem presence) | optimistic | fixed: popularity bins (above) |
| 3 | **pub precursor masses are theoretical.** 49 % of `pub` queries have the truth within 0.5 ppm, vs 13 % `np` and 7 % `e180`; the truth's formula is the closest mass in 56 % vs 28 %. The ranker, trained mostly on `pub`, over-trusts ppm. | optimistic, and a train/test mismatch | v2: `pub` query masses get the truth's mass plus an error drawn from `np`/`e180` (`eval_masses`) |
| 4 | **C1 mirror spectra in model training.** 82 of 128 `pub` C1 queries have a ≥ 0.95 mirror in inverse/forward training (inverse MRR 0.32 with, 0.22 without) | optimistic, about +0.005–0.02 | v2 splits withhold mirrors (`c1_mirrors`); the inverse model is retrained on them. The running forward model still has them. |
| 5 | **Model selection on eval queries.** `val_spectra` were the C2/C3 query spectra. | optimistic, < 0.005 per run, growing with sweeps | v2: 600 `pub`-like and 300 `e180` validation structures, disjoint from the queries and held out of training |
| 6 | C3 seed exclusion by standard InChIKey, not the metric key: 14 of 1,146 truths regenerated from their own tautomer records | optimistic, negligible | v2: metric-key exclusion |
| 7 | `pub` C1 library state: 34 % have no same-mode spectrum left (pessimistic); 41 % of the rest keep a ≥ 0.9 match (optimistic; `np` 22 %) | unclear | open |
| 8 | `pub` queries have 10–11 spectra vs about 4.7 for `np` (test about 3); class mix unconfirmed (C3 at 55 % would cost about 0.05) | optimistic / unknown | open: subsample `pub` spectra to the `np` count in a later version |

Clean, as checked by the audit:

* Molecule identity is one-to-one with the metric key, and C2/C3 are excluded everywhere: training,
  library, library features, analogs (leave-one-out), and retrieval by metric key.
* Folds are by query, and no pool, class or truth-derived column is a feature.
* Generated-row features are built identically at eval and test, except the route features in #1.

### Shifts the eval cannot measure, and their sensitivity

1. **C3 novelty.** Eval C3 truths keep close relatives in the databases: the nearest COCONUT/LOTUS
   relative has median Tanimoto 0.81 on `np`. Hidden-test C3 molecules may be more novel. Here is
   the v1 headline if every C3 truth were below a similarity ceiling:

   | C3 nearest relative below | (all) | 0.9 | 0.8 | 0.7 | 0.6 |
   |---|---|---|---|---|---|
   | headline | 0.506 | 0.490 | 0.475 | 0.433 | 0.394 |

   * On `pub`, C3 recall falls from 0.86 (≥ 0.9) to 0.31 (0.5–0.6), and MRR from 0.38 to 0.07.
   * Generation from distant seeds is the largest lever on robustness, and the most likely source of
     an LB shortfall.
   * v2's derivative-seed exclusion removes the most unrealistic part of the closeness. The ceiling
     table remains the stress test.
2. **Instrument.** Only `np` (and `e180`) are timsTOF. `pub` results transfer to the test instrument
   only as far as `np` agrees.

## Completed ablations

### Eval audit against the LB (2026-10-02)

An independent audit (CPU only, new scripts under `src/casmi/studies/`) found the metric correct and
no material leakage:
- The metric key matches the official function.
- Tie handling is negligible (0.1194 vs 0.1195).
- Ranker folds are grouped by query (= molecule), and saved boosters reproduce the OOF tables exactly.

**The headline composition was the problem.** Its two knobs were each fitted to one probe
(obscurity = 1 to the prior probe, f = 0.22 to the NP-first probe), so neither probe match was
validation. The composition fitted to all five LB scores together (`casmi.studies.lb_calibration`,
chi2 1.8 vs 11 for the headline) is roughly:
- C1 0.2
- popular COCONUT-member C2 0.13–0.15
- unpopular C2 0.1
- the rest (about 0.5) C3 or unreachable truths that score about 0

The non-NP share alone cannot close the gap.

**Held-out confirmation.** Both submissions were predicted before scoring:

| submission | headline predicts | audit predicts | LB |
|---|---|---|---|
| k_np22 | 0.42 offline | 0.343 [0.27, 0.42] | **0.346** |
| NP-last probe | 0.038–0.069 | 0.006 (best fit), 0.032 [0.005, 0.083] posterior | **0.010** |

The k-series ranker's offline gain was mostly a C2-for-C3 trade (np C3 −0.14 ± 0.03), and the test
holds little C2. e7fix_k is pending (predicted 0.313).

**Consequences for how we decide:**
- Score every system against the LB-calibrated composition. Re-run
  `python -m casmi.studies.lb_calibration --rr … --lb …` with each new LB score, and report the
  posterior-averaged paired difference to e7 with composition uncertainty, not only the query bootstrap.
- Weight the np (timsTOF) cells far more. The headline was 96% pub in C2.
- Set `TEST_SPECTRA_COUNTS` to the official distribution (1–16 per molecule, median 3), not the
  placeholder's.
- Build the missing hard cells (C3 with nearest-relative Tanimoto < 0.6, non-member out-of-database
  truths): about half the test, currently invisible offline.
- Don't adopt changes that trade C3 for C2 unless the LB shows a large C2 share.
- Biggest lever: reaching novel structures (generation recall) and ranking them. Inverse-model gains
  (isomer and cross-formula ranking) help both C2 and C3 when the truth is a candidate.
- Data-rule gray area: COCONUT aggregates NPASS, NPAtlas and HMDB collections, so the
  `coconut_collections` count feature and the membership flag encode those sources. Check with the
  host or drop those collections.

### Joint inverse model: graph tower + cross head (2026-10-02)

One learned model replaces the coded fingerprint-only scorer: the spectrum encoder, a graph tower
(forward-model graph transformer seeded by the fingerprint MLP), and a cross head whose queries (the
condition token and the 64 strongest peaks, each annotated against the candidate's formula) attend
to the candidate's atom states and give one logit per pair. Losses: retrieval CE over all slots plus
the cross CE over the spectrum's own slots (weight 1).

Same protocol (validation spectra ≤ 4 per structure, held-out isomers included as decoys, molecules
without decoys skipped; `evaluate=` re-scores old checkpoints):

| model | val_isomer_mrr | val_cross_mrr | val_sum_mrr |
|---|---|---|---|
| `v2_e7fix` (fingerprint tower) | 0.7029 | n/a | n/a |
| `v2_joint_x2` (graph tower, 2 cross layers) | 0.7132 | 0.7393 | 0.7365 |

The real gain is about +0.035 isomer MRR. The earlier 0.6053 figure used another protocol and isn't
comparable. Bench (RTX 5090): 37.8M params, 6.3 steps/s, 22 GB peak.

**Bottlenecks** (ranked), and what this round does about them:
1. No per-isomer chemistry: formula annotations are identical for isomers. Fix: fragment evidence (below).
2. Same-formula negatives only, so cross-formula scores are uncalibrated. Fix: near-mass "foreign"
   decoys of other formulas (`casmi.data.foreign`: 16 per structure, uniform over the 10 ppm window,
   4.3M rows), validated by `val_mixed_*` (ranking among isomers and foreign decoys).
3. Precursor annotation was a constant. It's now a real annotation (mass error, kind) per slot formula.
4. Ranker negatives were random. Added `--hard-neg K --hard-by <score>` (top-K by a model score, plus random).

**Fragment evidence** (`casmi.inverse.fragments`, `model.fragment_cuts`). Each candidate's bond-cut
fragments (≤ 2 cuts, from the graph records via `casmi.fragments.enumerate_fragments`) are matched to
each query m/z within the annotation tolerance with ±2 H shifts, best by cuts + |shift| then by error.
The query embeds:
- the match code (cuts × shift × ion delta);
- log1p(matches), the matched atoms' share of the molecule, and error/tolerance;
- mean tower states of the matched fragment's atoms (the union over tied best matches) and of the rest
  (the neutral loss).

Measured before training (review subagent, real corpus spectra):
- Owners explain 37.6% of their top-64 peaks, same-formula decoys 19.6%, random m/z 1.2%.
- Count-only MRR among the owner and about 10 decoys is 0.70 at 2 cuts (0.76 if weighted by
  1/(1+cuts)), so the signal is strong.
- No source shortcut: corpus decoys explain 0.189 and db decoys 0.199.
- 3 cuts is mostly noise (decoys get more matches than owners) and 10× the CPU, hence 2.

Cost:
- Collation: 912 ms/batch/worker (12 workers, about 13 batches/s).
- Step: 5.8 steps/s vs 6.3 without (−8%), 22.7 GiB peak.
- Tests: graph-record fragments equal the RDKit enumeration; matcher equals brute force; the captured
  step is bitwise equal to eager; scoring equals the training forward with evidence on.

Ablations (2×2, 7 epochs, x2 recipe): `v3_base` (foreign 0, new precursor annotation), `v3_frag`
(+fragments), `v3_f4` (foreign 4, decoys 11, same C = 16), `v3_frag_f4`. Best EMA validation
(isomer / cross / sum / mixed sum MRR):

| run | isomer | cross | sum | mixed sum |
|---|---|---|---|---|
| `v2_joint_x2` (old precursor annotation) | 0.7132 | 0.7393 | 0.7365 | n/a |
| `v3_base` | 0.7259 | 0.7460 | 0.7428 | 0.7406 |
| `v3_f4` (4 foreign + 11 same-formula decoys) | 0.7066 | 0.7382 | 0.7309 | 0.7305 |
| `v3_frag` (fragment evidence, 2 cuts), best (step 5130) | 0.6960 | 0.7676 | **0.7605** | **0.7597** |
| `v3_frag`, final (step 7182) | 0.7132 | 0.7656 | 0.7582 | 0.7573 |

**Fragment evidence: adopted.** Fragments add +0.018 sum MRR and +0.019 mixed over `v3_base`, through
the cross head (+0.022 cross MRR). The lead is largest early, at step 1026: sum 0.689 vs 0.510. The
cross head now overfits late. Train cross accuracy reaches 0.95, validation cross MRR peaks at step 6156,
and sum MRR peaks at 5130. Retrieval (isomer MRR) is 0.013 lower at the end: the shared tower serves the
cross head first. Next levers: regularise the cross head (dropout, fewer epochs) and weight the sum.
Training ran at 3.9 steps/s against 5.7 for `v3_base`, which the 5.3 steps/s GPU-only bench doesn't
explain; the loader is to be measured. Eval-pool scoring and the ranker (11312–11314, against
`ranked_joint_x2_hn`) are queued after `v3_base`'s (11308–11310).

**Foreign decoys: rejected.** They cost 0.012 sum MRR and don't even help the mixed-formula metric.
`v3_base` already ranks nearly as well among isomers plus 16 near-mass decoys of other formulas
(0.7406) as among isomers alone (0.7428): other formulas are easy, and cross-formula calibration was
not a bottleneck. Trading same-formula decoys for them weakens the isomer signal. `v3_frag_f4` was
cancelled.

Caveat, found in the pretraining review: near-mass decoys were never kept from the held-out structures.
`foreign.parquet` had no metric key and the database writes SMILES differently from the corpus, so 221
rows (180 held-out structures, ~5% of them) were trained as wrong answers in `v3_f4`, depressing its
validation. The effect is too small to reverse a 0.012 loss that the mixed metric agrees with, so the
verdict stands. Fixed: `casmi.data.foreign` now stores metric keys (rows without one are dropped) and
`MoleculeData.foreign_ok` excludes held-out keys, like `decoy_ok`.

`v3_frag`'s first attempt hit a CUDA OOM at its first validation: unpacking atom masks on the GPU
held about 0.8 GB of int64 intermediates in both captured graphs. Masks are now unpacked to bools in
collation (`x_fatoms`), and the run was re-queued. Early training signal before the crash, at
step 1000: cross loss 0.43 vs 1.05 for `v3_base`, cross accuracy 0.85 vs 0.63.

The retry OOM-ed in the train step itself, and so did `v3_base`'s configuration: the desktop browser's
GPU process grew from 2.5 to 7–8 GB, which left about 23 GB for a step reserving 23.9 GB. Fixed
without changing the maths (bench `memory`/`step` modes, half batch, fragments on):
- Eager saved-for-backward breakdown: the cross head is about 6.5 GB of 16. Attention is about 0.9 GB
  per layer, from fp32 rms_norm and cast copies over 129 padded tower tokens. The FFN is about 0.8 GB
  per layer. The graph tower is about 4 GB. Parameters plus optimiser state are 0.35 GB.
- `activation_memory_budget` 0.9 (new config key, now the default) has the partitioner recompute the
  cheapest activations. Peak: 11.90 → 6.93 GiB. Step time is unchanged in two interleaved A/B pairs:
  159 vs 160 ms and 150 vs 140 ms. Run-to-run drift is larger, 96–159 ms at the same setting. 0.8 and
  0.7 produce the same plan. 0.5 reaches 7.09 GiB at +43% time. 0.3 fails to compile: it recomputes
  the attention bias non-contiguously.
- The evaluation forward's eager warm-up added a transient 1.35 GiB, in the regular pool next to the
  step's graph pool. That was the original crash. It now runs before the train step's warm-up,
  followed by `empty_cache`, so its blocks are gone before the step's pool exists. Its capture already
  fit inside the shared pool. Peak reserved: 13.74 → 7.83 GiB.

The ranker OOM-ed at 37.7M candidates × ~100 features. `fit_oof` now builds features in blocks of
queries (training rows kept, all rows scored block by block); the OOF scores are bitwise equal to
before on a 9.6M-row subset.

**Ranker on `v2_joint_x2` scores** (with library and analogs, `np=1 pub=1`, non-NP share 0.22), paired
against `ranked_k_np22` (LB 0.346). Internal headline, and the public LB predicted under the
LB-calibrated composition (`casmi.studies.lb_calibration` with all seven LB scores):

| ranker | headline (diff, 90% CI) | predicted LB (5–95%) | diff to e7 (5–95%) |
|---|---|---|---|
| `ranked_joint_x2` | 0.445 (+0.023, 0.002–0.044) | 0.361 (0.298–0.427) | +0.016 (−0.008–+0.040) |
| `ranked_joint_x2_hn` (+500 hard negatives by `joint_mean`) | 0.449 (+0.027, 0.008–0.048) | 0.368 (0.304–0.435) | +0.022 (−0.002–+0.053) |

`k_np22` itself is predicted at +0.000 against e7. The joint ranker is the first predicted
improvement over the best LB score, and hard negatives add a little. Submission: overlay
`casmi-overlay-joint-x2-hn`, rehearsed (T4 settings) as 11307. **LB 0.380**, the best so far (predicted 0.368).

### Forward model: noise gate as a proper mixture (a fix, not a choice)

The first forward run (job 10911) collapsed:

* During warm-up the gradient norm grew from about 2 to 55, then spiked to 506 at step 1.2k.
* From step 1.3k the noise component explained every peak. Item log-probabilities went to −inf, so
  every gradient through the log-sum-exp was exactly 0.
* val_ll was stuck at −5.98, with explained 0.00.

The fix (807113c) made the collapse structurally impossible:

* The noise weight is a bounded mixture weight (about 0.25 % to 99.75 %).
* LayerNorm at the end of the condition encoder and inside the item head.
* Bounded, zero-init FiLM.

The rerun (job 10925) trained smoothly: val_ll −2.57 / −2.32 / −2.18 at 1k / 2k / 3k. It later died
at step ~11k on an unrelated Inductor bug, fixed by compiling with specialised floats.

### Forward model: modded-nanogpt recipe (adopted)

Muon (lr 0.02, momentum 0.95, Nesterov) on hidden matrices, AdamW elsewhere; EMA 0.999 evaluated
next to the raw weights; QK RMS-norm; zero-init output projections; ReLU². All four changes are
bundled.

Held-out spectrum log-likelihood per peak (higher is better), at matched steps of the same 57.6k-step
schedule:

| step | base | base EMA | recipe | recipe EMA |
|---|---|---|---|---|
| 1k | −2.60 | −2.61 | −2.28 | −2.25 |
| 3k | −2.19 | −2.18 | −2.07 | −2.10 |
| 5k | −2.06 | −2.09 | −1.96 | −1.93 |

The gap (about 0.1 nats at 5k) was stable and far beyond eval noise. The base run was stopped and
the recipe became the default. The recipe run continues: −1.80 / −1.78 (EMA) at 18k.

### Forward model: raw logit magnitude investigation (2026-10-01)

Read-only analysis of the original dynamic-batch recipe run, `runs/forward/mn/tb`, through
step 41,400, and its saved weights; no new training or model replay. This is a diagnostic,
not an ablation or evidence for leaderboard quality.

* `diag/logit_absmax` first exceeded 30 at step 23,700 (30.59), peaked at step 36,600 (36.81),
  and ended at 33.49. It measures raw pair/item logits before the validity mask and spectrum
  normalization, including chemically invalid channels; it records neither sign nor valid-item spread.
* At the maximum, the gradient norm was 0.615 and the noise-gate mean/min/max were
  −1.06 / −3.27 / 3.46. Validation did not collapse: raw val_ll improved from −1.7800 at
  23k to its best −1.7587 at 32k; EMA reached −1.7439 at 40k. At 41k raw/EMA were
  −1.7620 / −1.7468, with explained intensity about 0.628.
* The 41k checkpoint had finite parameters. The item-head LayerNorm scale RMS was 1.73
  (initialized to 1), and output-weight RMS was 0.251 (expected initial RMS about 0.051).
  Learned affine normalization and the unbounded output projection permit scores above 30.
  Hidden Muon matrices had no weight decay; `frag_proj.weight` RMS was 3.30. These are endpoint
  measurements, not proof of which parameter changes caused the crossing.
* Float32 max-subtracted log-sum-exp has no special numerical boundary at a raw magnitude of 30.
  Only a shared shift over all pairs/items of a spectrum cancels; shifts varying by fragment can
  affect probabilities. Large relative gaps can still suppress item gradients.

Decision: no clamp or training change justified by this scalar. There is no observed recurrence of
the earlier all-noise collapse. To distinguish valid-distribution sharpening, baseline movement,
and invalid-channel extremes, a future replay/run should measure signed valid extrema, per-spectrum
valid-item spread/entropy, and gradient contribution from matched items. Existing logs cannot
establish which explanation dominates.

Update: a soft cap was adopted anyway as a recipe default (30 tanh(z/30), modded-nanogpt's form;
`diag/logit_absmax` still reports raw logits). It first ships in the v2 forward retrain together
with the static-batch changes below, so its effect is not isolated.

### Forward model: static batches, one CUDA graph per step (engineering, changes training dynamics)

Every batch is padded to one `BatchShape` and the whole train step is a single captured CUDA graph
(`casmi.forward.graph`). Equivalence to the old layout on real corpus batches (CPU float32, same
weights): spectrum log-likelihood to 1e-6, gradients to 2e-5 relative. Captured and eager steps agree
bitwise under deterministic kernels (test).

| | old (dynamic batches) | 400k pairs/step | 1.9M pairs/step (default) |
|---|---|---|---|
| pairs/s | 10.7M | 18.6M | 22.2M |
| spectra/s | 17k | 32k | 36k |
| peak reserved | 11.7 GiB | 3.4 GiB | 14.0 GiB |

Profiling drove the throughput: one-hot GEMMs replace atomics-bound embedding and chunk gathers;
cut_mlp's first layer runs per token and its second after the sum over cut bonds; the batch copy
overlaps the previous step. The loader manages 24 batches/s at 1.9M, about twice what the step needs.

Not yet measured for quality, so the recipe run above is not comparable:

* Batches carry about 5x the pairs, so an epoch is 303 steps (old: about 1.9k). Warmup, eval cadence and
  the EMA horizon are now in epochs, which keeps their old values. The learning rates are unchanged;
  a larger-batch lr (for example sqrt scaling) is an open ablation.
* The Muon/NorMuon step scale is now sqrt(max(1, out/in)), matching torch.optim.Muon and
  modded-nanogpt. NorMuon used in/out, which changes its per-layer step sizes (plain Muon is
  unaffected).

The v2 forward retrain (planned item 5) is the first run on this path. Judge it against the recipe
run's curve per epoch, not per step.

### Joint inverse scoring throughput (engineering, 2026-10-03)

Scoring the eval pool (37.7M rows, 28.4M distinct SMILES, 2749 queries) with a `v3_frag`-class model
took 55–75 min with sparse GPU use. Each 16384-candidate block spent 6–15 s on CPU against under 1 s
of GPU work. There were three causes:

* **Molecule packing paged through a 38 GB memmap cache.** Blocks were in pool order, so one block's
  molecules were spread over the whole 30M-row graph cache, which does not fit in RAM. `JointBlocks`
  now visits candidates in cache order (`argsort(graph_row)`) and scatters scores back through
  `item["cand"]`. Packing went from seconds to 0.16–0.4 s per block.
* **Peak annotation ran per block.** Annotations depend only on (spectrum, formula), and the pool has
  312,265 distinct keys. `annotate_keys` (numba, parallel) fills them all once in 5.5 s as a 1.46 GB
  int16 table. Blocks look keys up with `searchsorted`, and the table moves to the GPU once.
* **Fragment enumeration ran a union-find per bond subset**, which is O(m^k) union-finds per
  molecule. `casmi.fragments.enumerate_fragments` now skips non-cuts with cut-space labels: random
  64-bit labels on non-tree bonds, each tree bond labelled with the XOR over its subtree. A bond set
  is an edge cut iff its labels XOR to 0 (with high probability), so only zero-XOR sets get a flood
  fill. Bridge-only sets use a closed form, and a first pass sizes the output exactly. The output
  sets are identical to the old enumerator (brute-force tests against the definition, and 6000 pool
  molecules), but the order is now by cut size. On those molecules, k=2 takes 1.62 s -> 0.11 s and
  k=3 takes 22.9 s -> 1.0 s. Per block, enumeration is now 0.36–0.5 s, down from 3.5–4.5 s.

Verified on 120 queries (1.52M rows) against the old `inv_v3_frag` scores:
* MRR@25 is 0.3568 (old) vs 0.3579 (new), and top-25 sets are identical for 96.7 % of queries.
* Max score differences are 0.07 on `inv` (scale 9.3), 0.06–0.07 on `xe` and 0.10 on `joint`.
* `inv` uses no fragment or annotation code and moves as much as `xe`, so the differences are bf16
  numerics from a different packing.

Throughput is 1.43 blocks/s, so the full pool takes an estimated 27 min. Training did not speed up.
`v3_e180w03` (11348) ran entirely on the new enumerator at 3.1–5.2 steps/s, about the same as
`v3_frag`'s 3.9. During it the machine carried a load average of 60–78 on 24 cores from unrelated
processes, and GPU use was around 11 %. The 12 loader workers are CPU-starved, so the
fragment-free/fragment gap cannot be attributed until the loader is profiled on an idle machine.

Lesson: numba `cache=True` does not invalidate a caller's cache when a callee in another module
changes. `casmi.inverse.fragments` kept the old enumerator compiled in until its cache files were
deleted. After editing `casmi.fragments`, delete those caches (noted in its docstring).

### Inverse model: static batches, packed spectra, Muon (engineering + recipe)

The inverse trainer moved to the forward model's machinery (`casmi.cuda_graph`, `casmi.training`):
static `InverseShape` batches in one flat buffer, the whole step (forward, loss, backward, clipping,
optimisers, EMA) as one CUDA graph, the evaluation forward graphed in the same pool. Captured and eager
steps agree bitwise for Muon and NorMuon (test). Changes that are not pure engineering:

* **Dense first layer.** The fingerprint EmbeddingBag became a dense GEMM over densified log1p counts
  (identical in float64, test). The bag gathered about 8 GB per batch and its backward was
  atomics-bound; the GEMM is deterministic.
* **float32 contrastive logits.** bf16 quantised scale * cosine in steps of up to 0.4 at scale 100.
* **Packed spectra.** Spectra are packed first-fit-decreasing into 136-token rows (one capped
  spectrum, or several small ones) with attention restricted to each spectrum. Training spectra average
  88 of 129 tokens (half are capped at 128 peaks), so a third of the padded layout was padding; packed
  rows are 90 % full. Longer rows pack no better and cost more attention: at 264 tokens, linear work is
  0.72x the padded layout but attention is 1.4x. At 136 both are 0.74x. Embeddings match the old padded encoder
  to 1.5e-7 on real spectra with the v1 weights. A spectrum that fits no row of a training batch leaves
  the loss; the row budget is the most any of 256 sampled batches needs, 189 rows.
* **Muon on hidden matrices, AdamW on the rest, EMA.** AdamW-only is gone; the optimizer is `muon`
  (default) or `normuon`.

* **The forward model's transformer recipe.** Both models now share one block
  (`casmi.transformer.TransformerBlock`): QK RMS-norm, zero-initialised residual output projections
  and ReLU² MLPs, all on by default. The inverse block applies dropout to the attention weights and to
  both residual branches. The old torch layer also applied it inside the MLP, which this drops. Older
  inverse checkpoints were migrated to the block's parameter names with the recipe flags off. That
  reproduces the old layer exactly (test), and their embeddings match the old code to 1.5e-7. Job
  11101 (`runs/inverse/v2`) is the v2 baseline without the recipe. `runs/inverse/v2_recipe` is the
  same run with it, so the pair isolates the bundled recipe. The logit soft cap does not carry over:
  inverse logits are scale * cosine, already bounded by scale <= 100. The recipe costs 6 % in step
  time (29.7 ms, against 28.0 ms without it).
* **Per-module gradient norms** (`grad/spec`, `grad/mol`, `grad/log_scale`) are logged as in the
  forward model.

**Muon needs weight decay.** The first v2 inverse run (job 11083, plain Muon, no decay) diverged
after about 7 epochs: gradient norm 2.4 to 75, loss rising, isomer MRR falling. Every hidden matrix had
grown about 10x in RMS. An orthogonalised update has a fixed size whatever the weight's norm, so without
decay the norms drift up without bound. Decoupled decay (`muon_wd` 0.05, lr-scaled) now applies to
plain Muon as well as NorMuon (cautious there), for the forward model too.

Throughput (256 spectra, 15 decoys each, compute-bound): 35 ms/step padded, 28.0 ms packed (1.25x),
3.3 GiB reserved. The loader manages 222 batches/s. Masked attention backward is the largest kernel
(17 %): the memory-efficient kernel, because attention dropout rules out flash. Flash varlen attention
over a flat token stream would remove the mask and the row slack, but only without attention dropout,
which is a recipe change to ablate first.

### Inverse optimiser and schedule (v2, 2026-10-02)

Best EMA isomer MRR by epoch (v2 validation, 900 molecules):

| epoch | v2 (Muon) | + recipe | + recipe + NorMuon |
|---|---|---|---|
| 4 | 0.480 | 0.515 | 0.537 |
| 9 | 0.505 | 0.546 | **0.562** |
| 13 | 0.508 | 0.544 | 0.556 |

* **NorMuon** (Polar Express, neuron-wise normalisation, cautious decay) leads at every epoch from
  the second on, by about 0.016 at the peak. It is now the inverse default; plain Muon was dropped from
  the comparisons. Its 40-epoch run was stopped after epoch 13.
* **Every run plateaus by epoch 8–9.** After that, validation MRR stays flat while training loss falls
  another 5–10x and validation CE rises by about 0.9. The model memorises: each training molecule has
  only a few spectra and returns every epoch. Training was set to 12 epochs, then 7 (below).
* **The Muon learning rate was too high.** Plain Muon at `muon_lr` 0.005 (run stopped at epoch 8)
  beat 0.02 at every epoch it reached: EMA 0.561 against 0.531 at epoch 7, and raw 0.519 against 0.471
  at epoch 8. The gap between raw and EMA weights shrank. That puts it level with NorMuon at 0.02, so
  NorMuon at 0.005 is now the default for both the inverse and the forward model. The forward model
  has not been tested at that setting yet. Decoupled decay is lr-scaled, so it is 4x weaker per step
  at 0.005.
* Peak dropout (drop each of the top-128 peaks with probability p, keeping the base peak) is the
  first augmentation against the memorisation. It also shortens spectra, so batches need fewer rows:
  at p = 0.2 the static budget falls from 189 to 175 rows (−7 %). The bench (11141) measured 30.2 ms
  per step. That is not comparable with the 28.0 ms above, which predates the transformer recipe
  (QK norm, ReLU²), so the speed gain is only the row count's.

* **12 epochs, NorMuon at 0.005** (`v2_e12_mlr005`, 11145): best EMA isomer MRR **0.567** at epoch 7,
  against 0.562 for NorMuon at 0.02. It then falls to 0.549 at epoch 12 while CE rises from 1.97 to 2.25,
  even as the cosine schedule brings the lr down. The memorisation sets the peak, not the schedule.

* **Peak dropout 0.2** (`v2_e12_pd02`, 11148): best EMA MRR 0.566 at epoch 5, a tie with no dropout
  (0.567). It removes most of the late decline (0.564 against 0.549 at epoch 12) but does not raise
  the peak, which is what ships. The 0.4 run was cancelled. Next, a 7-epoch run: at epoch 7 the 12-epoch
  schedule's lr is still high, so its peak understates a schedule that anneals by then.
* **7 epochs** (`v2_e7`, 11179): best isomer MRR **0.568** at the last epoch, with raw and EMA weights
  equal. That matches the 12-epoch peak (0.567) at 58 % of the compute, and validation CE stays near its
  minimum (1.95–1.99). Training is now 7 epochs.
* **Headline with the 7-epoch model** (11180–11181; ranker retrained on its scores): **0.545**
  (90 % interval 0.524–0.567), against 0.518 for the v2 baseline. The gain is in `pub` C2 (0.600 → 0.655),
  the isomer discrimination the inverse model drives. `np` C2 dips (0.812 → 0.767), but on 17 effective
  queries. C1 and C3 are unchanged. Paired difference +0.027 (90 % interval 0.015–0.039; 11182). This
  is the first pipeline submission.

### Inverse checkpoints on both validation sets (11154, 2026-10-02)

The v1 and v2 validation molecules are disjoint. v1-val molecules are absent from v2 train, so v1 val
is held out for every model. v2-val molecules are all in v1 train, so `base` (the v1 model) has seen
them. CE is reported at the learned logit scale and at the scale that minimises it on that set.

| checkpoint (best) | learned scale | v1 val MRR | v1 val CE (refit) | v2 val MRR | v2 val CE (refit) |
|---|---|---|---|---|---|
| base (v1 train) | 99.5 | 0.594 | 2.62 (1.88 at 40) | 0.850 (seen) | 0.69 |
| v2 (Muon 0.02) | 83.3 | 0.582 | 2.29 (1.90 at 40) | 0.521 | 2.70 (2.17) |
| v2_recipe | 76.6 | 0.609 | 1.95 (1.79 at 50) | 0.547 | 2.26 (2.04) |
| v2_normuon (0.02) | 70.5 | 0.625 | 1.72 (1.69 at 60) | 0.562 | 1.99 (1.95) |
| v2_mlr005 (Muon 0.005, epoch 8) | 71.4 | 0.641 | 1.66 (1.64 at 60) | 0.561 | 1.98 (1.94) |

* **The v2 models are not worse than v1; v2 val is harder.** On the common held-out set (v1 val) the
  plain v2 model trails `base` by 0.012, which matches its smaller, mirror-free training set. The
  recipe and the optimiser changes then put it 0.03–0.05 ahead. Every v2 model scores 0.04–0.08 lower
  on v2 val than on v1 val.
* **Rising validation CE is mostly overconfidence.** `base` sits at its scale cap of 100 and refitting
  the scale cuts its CE by 0.7. The recipe and NorMuon learn lower scales (70–77), where refitting
  gains only 0.02–0.2. Ranking ignores the scale, so MRR is unaffected.
* Last checkpoints are 0.02–0.06 below best on both sets. That confirms the overfitting holds out of
  distribution too, not just on v2 val.

### v2 baseline (2026-10-01)

The first full v2 ranker uses the inverse model `runs/inverse/v2` (packed, Muon, no transformer recipe;
best isomer MRR 0.521) plus library and analog scores. Headline **0.518** (90 % interval 0.496–0.540).

| pool | C1 | C2 (weighted) | C3 |
|---|---|---|---|
| np | 0.848 | 0.812 | 0.366 |
| pub | 0.709 | 0.600 | 0.182 |

LB estimate (11163). The prior-only score is 0.124 offline on v2 against 0.119 on the LB, so the
offset is within noise. C3 shift: the headline is 0.509 / 0.500 / 0.446 / 0.423 when the C3 truths
are capped at a nearest-relative Tanimoto of 0.9 / 0.8 / 0.7 / 0.6. Expected LB **≈ 0.49** (0.42–0.52
depending on how novel the hidden C3 molecules are), ± 0.04 per submission. The `e180` pool (464 C3
queries, zero generation recall) is outside the headline cells.

Top gains: `ana_max_pct` 0.42, `inv_mean_gap` 0.18, `inv_mean_pct` 0.10. Every v2 ablation compares to
this.

### C2 obscurity calibration

The prior-only probe (LB 0.119) set `C2_OBSCURITY = 1`. Under the final popularity weighting it
predicts 0.1195.

## Queued

| ablation | eval | comparison | jobs |
|---|---|---|---|
| spectral analogs in the stage-1 ranker | v1 | `ranked_stage1` vs `ranked_stage1_noana`, paired | 10946, 10957 |
| route and seed features (audit #1) | v1 | `ranked_stage1` vs `ranked_stage1_noroute` | 10958 |
| v2 rebuild: splits, candidates, generation, pool, inverse retrain, library, analogs, ranker | v2 | new baseline | 10959–10967 |
| inverse transformer recipe (QK norm, zero init, ReLU²) | v2 | `runs/inverse/v2_recipe` vs `runs/inverse/v2` (isomer MRR, then headline) | 11127 |
| inverse 7 epochs (full anneal by the 12-epoch peak), then headline and LB estimate | v2 | `v2_e7` vs `v2_e12_mlr005` (0.567); `ranked_e7` vs `ranked`, paired | 11179–11182 |
| LeJEPA masked-atom pretraining of the graph tower (`casmi.inverse.pretrain`), then the `v3_frag` recipe from it | v3 | `v3_frag_jepa` vs `v3_frag` (best EMA sum 0.7605, mixed 0.7597), equal fine-tuning steps; then eval stage 1 and stage 2 | 11321 (foreign keys), 11322, 11323; eval 11380–11386; with hard decoys 11387 |
| v3 inverse checkpoints in the ranker (`v3_base`, `v3_frag`, hard negatives by joint_mean) | v2 | `ranked_v3_*_hn` vs `ranked_joint_x2_hn` (LB 0.380), paired | 11308–11314 |
| PubChem deposited-substance count (`pc_sids`, CID-SID) as a prior feature | v2 | `ranked_v3_frag_hn` vs `ranked_v3_frag_hn_nosid`, paired | 11338–11340 |
| inverse-checkpoint ensemble in the ranker (named score sets + mean-percentile features) | v2 | `ranked_ens2` (v3_frag + joint_x2), `ranked_ens3` (+ e7fix) vs `ranked_v3_frag_hn` | 11341–11343 |
| SID leak audit (`casmi.studies.sid_sources`): each PubChem depositor's share of eval truths vs their stage-1 top-25 competitors. `log_pc_sids` is the v3_frag ranker's top feature (gain 0.33; headline 0.617 vs 0.449 for `joint_x2_hn`), and spectral libraries (MoNA, MassBank) deposit exactly the eval's truths; HMDB, NPAtlas and NIST deposits are disallowed inputs anyway. Then `pc_sids` recounted from SID-Map without those sources (`casmi.data.sids`, `structure_db.EXCLUDED_SOURCES`) and the SID rankers rerun | v2 | ranker with clean `pc_sids` vs `nosid` vs leaky; the LB decides | 11352 (study), 11353 (recount + patch: 91.0M ik14s, median 2, p99 26), 11354–11355 (ranker, vs nosid 11359; invalid, C3 leak), 11362–11364 (fixed); ensembles 11341–11342 then 11360–11361 (vs clean-SID ranker) |
| forward model retrained on the v2 splits (static-batch path, soft cap; first run of either), then stage 2 (`casmi.rank --rerank`, top 500 by the stage-1 score as at test time, `casmi.eval.shortlist`) with `fwd_ll`/`fwd_explained` | v2 | `ranked_v3_frag_s2` vs `ranked_v3_frag_hn_nosid` (0.4705), paired | 11350 (train), 11366 (shortlist), 11367 (score), 11368 (rerank), 11369 (val) |
| hard same-formula decoys (`casmi.data.hard`: 32 most Morgan-similar database isomers per structure); `v3_frag` re-validated with them (`val_hard_*`) | v3 | `v3_hard8` (8 of 15 decoy slots hard) vs `eval_v3_frag`, on `val_hard_mrr` then the headline. Built (11345): 8.55M rows, 4.41M structures, for 272,529 of 273,640 structures; median Tanimoto 0.288, only moderately above random isomers (0.23–0.26) and below the eval confusers (0.39 np / 0.49 pub): `--scan 1024` limits it. If hard negatives help, a full scan (all 49.4M isomers) is next | 11345, 11346, 11347 |
| e180-only structures (65 % of the corpus) sampled at 0.3 the rate, same steps | v3 | `v3_e180w03`, `v3_hard8_e180w03` vs `eval_v3_frag` | 11348, 11349 |
| shared-model stage 1: `GraphTower.graph` initialised from fwd-v2's molecule encoder (EMA), `v3_frag` recipe | v3 | `v3_frag_fwdinit` vs `v3_frag` and `v3_frag_jepa`, equal steps | 11388 |
| LeJEPA v2 pretraining (see the diagnosis below): bond types and the edge atoms' bond-revealing features hidden around the masked region, 40 % masked, molecule-level prediction from the context's global token, no dropout; then the `v3_frag` recipe from it | v3 | `v3_frag_jepa2` vs `v3_frag_jepa` and `v3_frag`, equal fine-tuning steps; the eval chain only if it leads. `v3_hard8_jepa` (11387) held until then, to start from the better pretraining | 11389 (profile), 11390, 11391 |


**SID source audit (11352, 2026-10-03).** Over 670 sources, eval truths are deposited 2.8× (median
source) to 10× (90th percentile) more often than their stage-1 top-25 competitors. The enrichment is broad
(vendors, screening collections, DrugCentral): library compounds are well-known, purchasable molecules, so
`pc_sids` is mostly a popularity prior like `pc_literature`, and the eval-vs-test popularity gap is the
calibration's job (obscurity, cleared-NP and U components), not a per-source fix. e180 truths (synthetic,
test-instrument) get nearly nothing from non-catalog sources (ZINC 56 %, AKos 72 %, almost all others
~0). Two groups are excluded from the count (`EXCLUDED_SOURCES`):
- spectral libraries, a direct leak: MoNA deposited 50 % of truths (np C3 75 %, pub C2/C3 58 %) against
  7.6 % of competitors, and MassBank Europe has a ratio of 9.8. Having a public spectrum is what makes a
  structure an eval query;
- disallowed sources, which were counted until now: HMDB 37 % of truths, NIST MS Data Center 29 %,
  ChEBI 46 %, LIPID MAPS 15 %, NPAtlas 6 %, Metabolomics Workbench 36 %.

**Hard decoys, validation (11346–11347).** `v3_frag` re-validated with each held-out structure's hard
decoys (24.3 per spectrum on top of 74.8 same-formula decoys): sum MRR 0.7598 -> `val_hard_mrr` 0.6718
(isomer 0.5924, cross 0.6754). `v3_hard8` (8 of the 15 decoy slots hard, same recipe and steps), best
EMA by `val_hard_mrr`:

| run | val sum | val_hard sum | val_hard isomer | val_hard cross |
|---|---|---|---|---|
| `v3_frag` (best by val sum, step 5130) | **0.7598** | 0.6718 | 0.5924 | 0.6754 |
| `v3_hard8` (best by val_hard, step 5130) | 0.7452 | **0.6772** | **0.6064** | **0.6856** |

A small trade: +0.005 on the test-like hard metric (+0.014 retrieval) for −0.015 on random isomers, and
the hard metric is in-distribution for this run's training negatives, so it flatters it. Not adopted on
validation alone; the eval-pool ranker decides (11356–11358, against the clean-SID `v3_frag` ranker).

**`pc_sids` leaked eval C3 truths (found 2026-10-03; fixed).** The patch that added `pc_sids` to the
pool joined counts by ik14 onto every row. Eval C3 truths are PubChem compounds removed from the
candidates and re-entering only as generated rows (`in_pubchem` false, no literature, patents or
synonyms), and 81 % (np) / 87 % (pub) of them got their real deposit counts: median 238 / 33, while
every other generated row has 0. The ranker learned "generated with deposits = truth": C3 MRR 0.296 ->
0.806 (np) and 0.180 -> 0.549 (pub) with SIDs, the bulk of the headline jump to 0.617 (11313, the first
patch) and 0.612 (11354, clean sources, same bug). Both are invalid. At test time a generated
structure outside the database has no PubChem record, so the pattern never fires. `casmi.data.sids` now
counts only `in_pubchem` rows (11362 re-patches the pool); the clean-SID ranker is rerun (11363) against
`nosid` (11359: headline 0.4705, np C2 0.812, pub C2 0.699, np C3 0.296, pub C3 0.180) in 11364. Lesson:
a feature patched into the pool after the fact must follow the pool's construction (C3 truths and
generated rows), not just the database.

**Clean `pc_sids`, eval (11363–11364): no gain, not adopted.** With the leak fixed, the clean-SID
`v3_frag` ranker scores 0.4707 against `nosid` 0.4705 (paired +0.0003, 90 % interval −0.013 to +0.011,
p_better 0.57). np C2 rises (0.812 -> 0.854) and np C3 falls (0.296 -> 0.274), both inside np noise; pub
is flat (C2 0.699 -> 0.705, C3 0.180 -> 0.181). C3 back at the `nosid` level confirms the fix. Without
the library and disallowed depositors, the count is a popularity prior that `pc_literature` and
`pc_patents` already carry. Removed (2026-10-03, after the ensembles 11341–11342 finished): from the
database build (`deposited_substances`, `EXCLUDED_SOURCES`), from the pool and candidate fills, and from
the ranker (`PRIOR_COUNTS`, `prior_sid`). The recount module `casmi.data.sids` is deleted. The audit study
`casmi.studies.sid_sources` stays as the record. The existing database and pool keep a `pc_sids` column,
which nothing reads. The Kaggle assets' database predates the column, which is how the first stage-2
rehearsal found the dependency. The ensembles' comparison against the clean-SID ranker (11360–11361)
equals one against `nosid` within noise.

**Hard decoys, eval (11357–11358): suggestive, not adopted alone.** `v3_hard8` in the clean-SID ranker
against the clean-SID `v3_frag` ranker: headline 0.4827 vs 0.4707, paired +0.0119 (90 % interval
−0.005 to +0.029, p_better 0.87). The gain is where hard negatives should act: C3 (np 0.274 -> 0.301,
pub 0.181 -> 0.194) and pub C2 (0.705 -> 0.708). C1 is lower in both pools (np 0.898 -> 0.886, pub
0.783 -> 0.772), which matches the −0.015 on random-isomer validation. The C3-shift curve keeps the gain
at every nearest-relative cap (+0.010 to +0.017). It misses both adoption rules: p_better is under 0.95
and one class gets worse. Two things decide it. `v3_hard8_e180w03` (11349) stacks it with the e180
reweighting. A full-scan decoy table (all 49.4M isomers instead of `--scan 1024`, median Tanimoto 0.288
now against 0.39–0.49 for eval confusers) tests the mechanism at full strength. If the gain is real,
harder decoys should widen it.

**e180 down-weighting, validation (11348): no effect, not adopted.** `v3_e180w03` samples e180-only
structures (65 % of the corpus) at 0.3 the rate, with the `v3_frag` recipe and steps. Best EMA by
`val_hard_mrr` is at step 5130, the same step as `v3_frag`:

| run | val sum | val_hard sum | val_hard isomer | val_hard cross | val_mixed sum |
|---|---|---|---|---|---|
| `v3_frag` | 0.7598 | **0.6718** | 0.5924 | 0.6754 | **0.7597** |
| `v3_e180w03` | **0.7607** | 0.6693 | 0.5911 | **0.6774** | 0.7581 |

Every column is within ±0.003. Seeing the synthetic structures less often neither frees capacity for
the library ones nor costs anything. Not scored on the pool, since there is no validation signal to
test.

**Hard decoys with e180 down-weighting (11349): worse, not adopted.** `v3_hard8_e180w03`, best EMA by
`val_hard_mrr` (step 6156), against `v3_hard8`:

| run | val sum | val_hard sum | val_hard isomer | val_hard cross | val_mixed sum |
|---|---|---|---|---|---|
| `v3_hard8` | **0.7452** | **0.6772** | **0.6064** | **0.6856** | – |
| `v3_hard8_e180w03` | 0.7280 | 0.6671 | 0.6017 | 0.6806 | 0.7261 |

On its own, down-weighting e180 was neutral. Combined with hard decoys it costs 0.010 on `val_hard` and
0.017 on val sum. Val sum peaks at step 3078 (0.7426) and then falls, while the hard metrics keep rising
until late. That pattern is overfitting: the library structures are revisited about 2× as often, now
against fixed hard decoys. Not scored. Hard decoys stay judged on `v3_hard8` alone, and the full-scan
decoy table is the next test.

**Forward model on v2 splits (11350).** This is the first run on the static-batch path (1.9M pairs/step,
303 steps/epoch). The plateau autocull stopped it at step 6364 (21 epochs), after 8 evaluations without
improvement. Held-out log-likelihood per peak, EMA:

| step | 888 | 1628 | 2368 | 3108 | 3848 | 5328 (best) | 6364 |
|---|---|---|---|---|---|---|---|
| ema_val_ll | −1.634 | −1.521 | −1.452 | −1.404 | −1.396 | **−1.374** | −1.389 |
| ema_val_explained | 0.634 | 0.638 | 0.640 | 0.642 | 0.640 | 0.641 | 0.640 |

Explained intensity reaches 0.64 by about 5 epochs and stays flat. The log-likelihood gains after that
are calibration, not new peaks. The v1 recipe run (−1.78 at 18k steps) used another validation split,
so the two are not comparable. The stage-2 ranker decides (11366–11369). The shortlist is the top 500 of
`ranked_v3_frag_hn_nosid`, since `pc_sids` is being dropped.

**Stage-2 forward rerank, eval (11366–11369): +0.045, the largest single gain so far.**
`ranked_v3_frag_s2` reranks the stage-1 top 500 with `fwd_ll`/`fwd_explained` from `fwd-v2`
(1.37M pairs; 603 NaN where a molecule cannot be featurised). Against its stage 1,
`ranked_v3_frag_hn_nosid`:

| | headline | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 |
|---|---|---|---|---|---|---|---|
| stage 1 (`nosid`) | 0.4705 | – | 0.812 | 0.296 | – | 0.699 | 0.180 |
| stage 2 + forward | **0.5153** | 0.908 | 0.828 | **0.334** | 0.779 | 0.717 | **0.224** |

The paired difference is +0.0448 (90 % interval +0.025 to +0.065, p_better 1.00), and every reported
class improves. The largest gains are on C3 (+0.04 in both pools), the novel structures that the
retrieval embedding ranks worst. The stage-2 ranker's top two features by gain are `fwd_ll_pct`
(0.26) and `fwd_ll_gap` (0.24); the next is `np_likeness` (0.06).

Leak check: the forward model's training molecules overlap eval truths only in C1 (np 40/40, pub
120/136), by construction: C1 truths are library structures, and their query spectra are held out
(0 query spectra in training). C2 and C3 truths have zero overlap, and they carry the gain. Attribution
control: the same stage 2 without forward scores (11370–11371), to separate the forward model from
the second ranker pass. LB prediction: calibration refit with all eight LB scores (11372).

Attribution (11370–11371): the same stage 2 without forward scores scores 0.4623, below its own stage 1
(0.4705). Against it, stage 2 with forward scores gains +0.053 (90 % interval +0.028 to +0.081). So the
whole gain is the forward model's, not a second ranker pass's. Calibrated LB prediction (11372, refit on
all eight LB scores): 0.420 (5–95 % 0.350–0.491), against 0.392 for its stage 1 and 0.378 for
`joint_x2_hn` (LB 0.380). Paired to e7 that is +0.061 (+0.033 to +0.097).

Fix (review, 2026-10-03): unscored candidates (NaN `fwd_ll`; 603 of 1.37M) ranked above every number
under polars' `rank`, so they got the query's best `fwd_ll_pct`. 383 of them reached a top 25, none of
them a truth. `forward_scores` now writes null, and `casmi.rank.features` treats NaN as missing. Retrained
(11375–11376): **0.5164**, +0.0460 (90 % interval +0.026 to +0.067), with the same feature gains. Only
a few hundred rows were affected, so the headline barely moves, but those rows would also have
occupied answer slots at test time.

fp16 (Kaggle T4) against bf16 forward scores, on the shortlists of 300 eval queries (11373): correlation
0.99999, p99 |diff| 0.10 nats on `fwd_ll`, no new NaN or inf. `fwd_ll` alone gives MRR@25 0.385 in bf16
and 0.382 in fp16.

**Inverse-checkpoint ensembles in the ranker (11341–11342, 11360–11361): no gain, not adopted.** Against
the clean-SID `v3_frag` ranker (0.4707): `ens2` (`v3_frag` + `joint_x2`) 0.4623 (−0.008, p_better 0.10);
`ens3` (+ `e7fix`) 0.4697 (−0.001, p_better 0.42). The older checkpoints add nothing the best one lacks.
Model diversity has to come from another signal, as the forward model's does.

**LeJEPA pretraining, validation (11322–11323): better at equal steps.** The pretraining ran 4 epochs over
9.1M database structures. Validation effective rank was 63.6 of 64 for both atom and molecule
projections (no collapse). The prediction loss fell to 0.002 against projections near unit variance, so
the masked-subgraph task is easy, but fine-tuning still gains:

| run | val sum (best) | val_hard sum | hard isomer | hard cross | mixed sum |
|---|---|---|---|---|---|
| `v3_frag` | 0.7605 | 0.6718 | 0.5924 | 0.6754 | 0.7597 |
| `v3_hard8` | 0.7452 | 0.6772 | 0.6064 | 0.6856 | 0.7439 |
| `v3_frag_jepa` | **0.7661** | **0.6778** | **0.6199** | **0.6895** | **0.7638** |

It starts slower (step 1026: 0.677 against 0.689), leads from step 3078, and keeps improving on the hard
metrics to the last step. Without training on hard decoys, it beats `v3_hard8` on hard isomers (+0.014).
The eval chain (stage 1, then stage 2 with forward) decides: 11380–11386. Also queued: hard decoys on top
(`v3_hard8_jepa`, 11387).

**Forward-trained encoder as the inverse tower's start (11388): the best inverse model so far.**
`v3_frag_fwdinit` is the `v3_frag` recipe with `GraphTower.graph` initialised from fwd-v2's molecule
encoder (EMA). Best EMA at equal steps:

| run | val sum (best) | val_hard sum | hard isomer | hard cross | mixed sum |
|---|---|---|---|---|---|
| `v3_frag` | 0.7605 | 0.6718 | 0.5924 | 0.6754 | 0.7597 |
| `v3_frag_jepa` | 0.7661 | 0.6778 | 0.6199 | 0.6895 | 0.7638 |
| `v3_frag_fwdinit` | **0.7733** | **0.6899** | – | – | **0.7716** |

It leads from the first evaluation (0.7073 against 0.6887 random and 0.6766 LeJEPA) to its peak at step
6156, then drops at the last (0.7650), so the best checkpoint is the one scored. No sign of the
forgetting the plan feared, so no 0.3× tower learning-rate variant. Eval chain 11393–11399; hard decoys on
this init `v3_hard8_fwdinit` (11400, replacing `v3_hard8_jepa`).

**LeJEPA, stage 2 (11383–11386):** `ranked_v3_frag_jepa_s2` 0.5041 against `ranked_v3_frag_s2` 0.5164:
−0.012 (90 % interval −0.025 to −0.000, p_better 0.04). Its stage-1 edge does not survive the forward
rerank. Submitted anyway on request (2026-10-04) as a second LB point.

**Hard decoys from the forward init (11400, `v3_hard8_fwdinit`, selected on `val_hard_mrr`):** best EMA
hard sum 0.6990 (step 5130; `fwdinit` 0.6899), val sum 0.7596 at that step (`fwdinit` 0.7733), falling
to 0.7478 by the end. The same trade as `v3_hard8` against `v3_frag`, whose stage-1 headline was
nevertheless the better (0.4827 against 0.4705). Eval chain 11411–11417.

**LeJEPA, stage 1 on the eval (11380–11382):** `ranked_v3_frag_jepa` 0.4756 against 0.4705, +0.005 (90 %
interval −0.006 to +0.017, p_better 0.76). Not significant.

**LeJEPA v2 pretraining (11390), and the profile (11389).**
- The harder pretext did not make the prediction loss harder: validation `pred_atoms` ended at 0.0007
  (v1: 0.00065), `pred_mols` at 0.0006. With 40 % masked, the bonds and the edge atoms' bond-revealing
  features hidden, that cannot be prediction of the hidden content. It means the shared, unstopped
  target encoder shapes its projections to what the context can predict (topology, position), and
  SIGReg's isotropy is satisfied by that alone. The loss level therefore does not measure task
  difficulty here, and the objective lacks a fixed anchor. Next fix, if JEPA stays on the plan: a
  fixed target alongside it (predict the masked atoms' features and bond types from the context, a
  masked-token loss that cannot be shaped), or an EMA/stop-gradient target. The fine-tune (11391)
  decides whether v2 helps at all.
- Fine-tune (11391, `v3_frag_jepa2`): best EMA val sum 0.7659, hard 0.6790, mixed 0.7650 (step 6156),
  against v1's 0.7661 / 0.6778 / 0.7638 and `fwdinit`'s 0.7733 / 0.6899 / 0.7716. The harder pretext
  changed nothing, as the unchanged prediction loss predicted. LeJEPA is parked: the forward-trained
  encoder is better by a wide margin, and a JEPA variant would have to add on top of it (plan item 2's
  stacking) with a fixed target first.
- Throughput: collation costs 34 ms a batch in one process, so 12 workers could supply 356 batches/s;
  a captured step takes 135 ms (7.4 steps/s). The run is GPU-bound (6–7.4 steps/s, against v1's 5).

**LeJEPA diagnosis (2026-10-03): the pretext task was nearly solved, so the run mostly trained on noise.**
- Masked atoms hid only their own features; every bond type and distance stayed visible, so the masked
  region's topology was given. Hidden were element, hydrogens and charge. From its own bond pattern
  alone an atom's element is right 82 % of the time (carbon everywhere: 77 %; 572k atoms of the eval
  pool). Yet the projections were predicted to 0.0006 per dimension (validation, unit variance): with the
  target not stopped, the encoder can also leave out of its projections what the context cannot predict,
  and SIGReg's isotropy is satisfied by topology alone, so rank 64 of 64 proves little.
- Dropout 0.1 ran on the target view too: noise in the regression target. Training prediction loss was
  5.5× validation (0.0036 against 0.00065).
- SIGReg on true Gaussian samples measures about 1.03 at these sample sizes (its noise floor). The final
  molecule term was 1.65 and the atom term 2.98 (atoms of one molecule are correlated, so their floor is
  higher). About 0.010 of the final loss of 0.0267 is that floor, against 0.0035 of prediction. The
  gradient norm was above the clip (1.0) on every logged step.
- The molecules' global tokens, which fine-tuning reads, had no predictive target, only SIGReg.
- Bookkeeping: `perf/steps_per_s` read 68, 34 and 27 just after each validation (the timer reset, the
  step count did not); the true rate was 4.6–5.3 steps/s (about 20k molecules/s). Loader workers were
  re-created each epoch. Checkpoints held the tower only, so the pretext could not be audited.
- v2 (`runs/pretrain/jepa2`) changes all of these: bonds touching a masked atom read as bonded with the
  type hidden (distance 1 with bond code 0, a code no real pair has, so no new parameters), and their
  unmasked ends hide hydrogens, charge, aromaticity, hybridisation and valence. A review found that
  without this the edge bonds were not hidden at all: in 70 % of edge atoms with one masked bond (5
  molecules, 200 random 40 % masks each) the hidden order is valence minus hydrogens minus visible
  bond orders, and aromatic edge atoms show their aromaticity directly. Each hidden feature takes a
  learned "unknown" vector (`embed_sum`), which also replaces the single mask vector. 40 % masked,
  a second predictor from the context's global token to the target's projection (half the prediction
  loss), no dropout, one loader for the run, the throughput fix, and the whole model saved.
## Planned, in order

Each item reports the paired headline difference, the per-class change, and the C3-novelty curve.

1. **C3 generation from analogs, with positional-isomer and 2-step edits.** This targets the C3
   novelty curve. Decide on `pub` C3 recall and MRR in the 0.5–0.8 bands, not only the headline.
2. **Stage-2 forward rerank** of the stage-1 top K with the recipe forward model.
3. **Inverse improvements** against the v2 inverse baseline: NP-weighted sampling, augmentation, and
   Muon vs NorMuon (the baseline already uses the Muon/EMA recipe).
4. **Ranker matched to the test:** class-aware features and the test-time evidence distribution.
5. **Forward model retrained on v2 splits** (mirror-free, separate validation) before it feeds stage 2.
6. **Architecture round: LeJEPA backbones (`../lejepa`, SIGReg + JEPA prediction, no teacher).**
   Run after the v3 2×2. Ordered by expected leverage per GPU-hour:
   - **Molecule tower pretrained on the 91M-structure database.** This is the largest unlabelled set,
     and it is exactly the candidates' distribution, including C3 structures absent from every
     spectral library. Views: masked atoms/subgraphs (corruption) and bond-cut fragments. Targets:
     predict the masked part's embedding (I-JEPA style) and the fragments' embeddings from the whole
     molecule (the "future": what the molecule breaks into). SIGReg keeps the embeddings isotropic.
     Fine-tune in the joint model and compare isomer and mixed MRR at equal fine-tuning steps.
   - **Spectrum encoder with natural views.** A structure's spectra at different collision energies,
     adducts and instruments are views of one latent. Add peak dropout, intensity jitter and m/z noise
     as corruption. "Future" variant: predict the higher-energy spectrum's embedding from the lower
     one. Unlabelled spectra could add data, but check the competition rules for test-time
     (transductive) use first.
   - **SIGReg on the shared retrieval embedding** as a drop-in regularizer next to the contrastive
     loss. It is the cheapest test, and it may help cross-query calibration, which the ranker consumes.
   - Decide each by `val_mixed_sum_mrr` and then the paired headline, as with every inverse change.
7. **Shared inverse–forward model.** Detailed plan below; stage 0 starts when fwd-v2 (11350) and its
   stage-2 ranker land.

### Plan: one shared inverse–forward model (2026-10-03)

**Why.** The inverse model has already grown into the forward model's territory. Its cross head reads
the candidate's atom graph and explains peaks with bond-cut fragments (`casmi.inverse.fragments`: a
learned MetFrag). Meanwhile two molecule encoders are trained apart:
- `GraphTower.graph` is the forward model's `MoleculeEncoder` class with identical shape (d 256,
  6 layers, 8 heads, same atom vocabulary and pair codes). The only difference is the global token: the
  fingerprint MLP's output in the inverse model, a learned vector in the forward model.
- The forward model's objective is dense: log-likelihood of every peak of every training spectrum.
  The inverse objective picks one structure out of ~16 slots. The dense signal should teach the
  encoder the bond and fragment chemistry the cross head needs, and it is the forward model's route to
  generalising to unseen (C3) structures.
- Both read `data/splits` (`train_excluded_mols.npy`), so a forward-trained encoder has never seen
  the inverse validation or eval-query structures. Transfer is leak-free; assert key disjointness at
  load anyway.
- For context: no public notebook trained its own forward model. Their forward gains (ICEBERG/GLACIER,
  about +0.006 to +0.013 LB) come from MassSpecGym checkpoints we cannot use. Their biggest gain is
  fusing two independent engines (+0.015 to +0.023). That is the bar a merged model has to clear: it
  must beat the ensemble of the separate models, not just each one alone.

**What stays outside the network.** A thin LightGBM layer keeps the priors (PubChem/COCONUT/LOTUS
counts, NP membership, generated flags), library and analog features, and query-relative features. It
is fitted OOF on the eval pool and weighted by the LB calibration. Reasons:
- every leak so far was a prior or source feature (the `pc_sids` C3 patch, spectral-library
  depositors); in the GBM they are visible and auditable, inside a network a leak looks like skill;
- the right prior weight depends on the test's class mix, which only the calibration sets.

The test-time cascade also stays: cheap retrieval over every isomer (median ~5,000), then the
expensive joint score on the top 500 (`casmi.rank.shortlist`).

**Stage 0: is the forward signal worth sharing?** No new training.
- 0a. Stage-2 ranker (`ranked_v3_frag_*_s2`) against its stage 1, paired headline and per-class
  change, C3 in particular.
- 0b. Forward model alone on the inverse validation protocol: each held-out spectrum's owner against
  its same-formula and hard decoys, ranked by `spec_ll`. Reports `fwd_isomer_mrr` and `fwd_hard_mrr`,
  directly comparable to `val_isomer_mrr` 0.70 and `val_hard` 0.67. Needs a small scorer over
  `IsomerEval`'s pairs with the forward collator.
- 0c. Complementarity on the same pairs, against `v3_frag`'s cross score: Spearman correlation of
  per-spectrum reciprocal ranks, MRR of each alone, MRR of a rank average, and the oracle max.
- Gate: if forward adds under +0.005 headline in 0a and 0c's rank average is no better than the
  inverse model alone, stages 2–3 are deprioritised. Stage 1 still runs, because a better encoder can
  help even when the forward score adds nothing as a feature.

**Stage 1: forward-trained encoder as the inverse tower's start.** The cheapest test of a shared
representation.
- `v3_frag_fwdinit`: the `v3_frag` recipe and steps, with `GraphTower.graph` initialised from fwd-v2's
  `mol` (EMA weights). The fingerprint MLP, `out` and the heads start fresh, and the learned global
  token is dropped.
- Compared three ways at equal steps: random init (`v3_frag`), LeJEPA masked-atom init (`v3_frag_jepa`,
  11323), forward init. Metric: val sum and `val_hard` at their best EMA, then the eval headline.
- If it leads early and fades (forgetting), one variant at 0.3× tower learning rate. No other sweep.

**Stage 2: multitask training on the shared trunk.** The main experiment.
- Model: one spectrum encoder, one `GraphTower`, three heads:
  - retrieval (contrastive embeddings), as now;
  - cross head, as now;
  - forward head, which is `ForwardModel` without its encoder: fragment pooling, cut and formula
    features, condition encoder, FiLM item head, noise mixture, measurement model.
- Loss: `L_retrieval + L_cross + λ·L_fwd`, where `L_fwd` is the negative per-peak `spec_ll` over owner
  spectra (decoys have none). Set λ once, so the two objectives' gradient norms at the tower match at
  step 1k (measured, logged); a second value at 0.3λ only if the first hurts the inverse metrics.
- Steps: one inverse batch and one forward batch per optimiser step. Two captured graphs share the
  parameters and accumulate gradients, then one Muon/AdamW step.
  - Memory: the inverse step reserves ~7.8 GiB, and a forward batch 3.4 GiB at 400k pairs or 14 GiB at
    1.9M. The browser takes 7–8 GB of the 32, so start at 400k pairs; bench before queuing.
  - The batch ratio is the second knob after λ.
- Starting point: the whole of fwd-v2 (encoder and forward head). The forward model wants ~30 epochs,
  the inverse heads 7, so training the generative head from scratch inside a 7-epoch run would starve it.
- Runs:
  - `joint_mt`: init from fwd-v2 plus `L_fwd` kept on;
  - against `v3_frag_fwdinit`, the same init without `L_fwd`. This isolates whether keeping the
    generative objective matters beyond the initialisation.
- Metrics:
  - inverse validation (val sum, `val_hard`);
  - forward `val_ll` (the head must not degrade below fwd-v2's best);
  - headline, with the forward head's `spec_ll` used as the stage-2 feature in place of fwd-v2's.

**Stage 3: one score inside the model.** Only if stage 2 wins.
- The cross head reads the forward head's per-peak explanation: for each query peak, log P(peak |
  candidate) and the state of its best-explaining fragment. This replaces or augments the hand
  fragment matcher, making the learned MetFrag generative and condition-aware.
- Output: the cross logit plus a learned weight times the length-normalised `spec_ll`, trained
  listwise over the slots with hard decoys. Keep `L_fwd` as an anchor, so discriminative gradients
  cannot destroy the head's calibration.
- Cost risk: the forward head then runs on every (spectrum, slot) pair, 16× the forward work of
  stage 2. Bench first. If it is too slow, run it on the K hardest slots by retrieval score.
- Test time: retrieval over every isomer, then the joint score on the top 500.

**Stage 4 (later, optional): candidate-set head.** A small transformer over a query's top ~50
candidates (joint states and spectral scores, no priors), so it can contrast near-identical isomers
directly. Trained on training spectra with their hard-decoy sets, never on eval-pool queries, which
are the GBM's OOF data. Compared against the GBM's query-relative features.

**Revision (2026-10-03, late): what the first results change.**

What we now know:
- **The forward signal is worth the most of anything tried.** Stage 0a passed far beyond its gate: stage 2
  gains +0.045 headline (90 % interval +0.025 to +0.065), all of it the forward model's (the same stage 2
  without it loses 0.008), and it gains most on C3 (+0.04 in both pools), where retrieval is weakest.
  The ranker uses it query-relatively (`fwd_ll_pct`, `fwd_ll_gap`): what matters is how well the forward
  likelihood orders a query's own isomers.
- **The forward-trained encoder is the best start seen so far.** `v3_frag_fwdinit` at its first
  evaluation (step 1026, EMA): val sum 0.7073 against 0.6887 random and 0.6766 LeJEPA; hard sum 0.6082
  against 0.5639 LeJEPA. Its final value is pending (11388); if the lead fades, the 0.3× tower learning
  rate variant applies, as planned.
- **LeJEPA v1 helped late and a little** (+0.0056 val sum, +0.028 hard isomer) from a pretext that was
  nearly solved (see the diagnosis). v2 (11390–11391) tests the fixed pretext. It is the only signal the
  encoder gets from the 9.1M structures that have no spectra: decoys, near-mass and hard isomers, the
  test candidates' distribution.
- **Forward training is cheap.** fwd-v2 ran 21 epochs (1.9M pairs a step) in 23 minutes, and explained
  intensity plateaus by about epoch 5. A forward retrain from a new encoder init costs under half an hour.
- **Inverse-checkpoint ensembles add nothing in the ranker** (ens2 0.4623, ens3 0.4697 against 0.4705).
  The "beat the ensemble" bar therefore applies to separate forward plus inverse scores, not to inverse
  ensembles.
- **Missing scores must be null**, never NaN (the stage-2 NaN bug cost 0.0011 and could have cost more).
  Any new score, the forward head's included, follows `forward_scores`.

Revised order:
1. **Stage 1 finishes and picks an init** (no new code). Candidates: `v3_frag_fwdinit` (11388) and
   `v3_frag_jepa2` (11391), against `v3_frag` and `v3_frag_jepa`, at equal steps, on val sum and val
   hard at the best EMA. The winner goes through the eval chain (stage 1 and stage 2, paired against
   `ranked_v3_frag_s2`, 0.5164). `v3_hard8_jepa` (11387, held) is pointed at the winner.
2. **Stack the pretraining** (about 1 h of GPU), if `jepa2` beats `jepa` at fine-tuning:
   - `fwd-v3`: fwd-v2's recipe with its encoder initialised from `jepa2`. Gate: `ema_val_ll` better than
     −1.374, or equal sooner;
   - `v3_frag_fwd3init`: the inverse model from fwd-v3's encoder, against `v3_frag_fwdinit`.
   So the encoder learns structure from the unlabelled database, then fragmentation from spectra, then
   discrimination: each stage covers data the next lacks.
3. **Stage 0b, built as a validation metric** (small code; it is needed to monitor stage 2's forward head):
   the forward model scores `IsomerEval`'s pairs (each held-out spectrum against its owner, same-formula
   and hard decoys) by `spec_ll`, reported as `fwd_isomer_mrr` / `fwd_hard_mrr` next to the inverse
   model's. Stage 0c (complementarity) falls out of the same pass: Spearman of per-spectrum reciprocal
   ranks, and the MRR of a rank average.
4. **Stage 2, multitask `joint_mt`** (the main experiment), with these changes to the plan above:
   - Init: the stage-1 winner's forward model whole (encoder and head), inverse heads fresh.
   - One encoder input: forward batches also start the global token from the fingerprint MLP, so the
     shared encoder sees one input distribution (fwd-v2 used a learned vector; fwdinit shows the encoder
     adapts to the change within one epoch).
   - Batches: one inverse batch (256 spectra) and one forward batch of 400k pairs per step, two captured
     graphs accumulating into one optimiser step. Bench step time and memory first: the inverse run
     alone already uses about 16 GB of the 32 (24 GB with the browser).
   - λ: matched gradient norms at the encoder after 1k steps, logged; one second value only if the
     inverse metrics suffer.
   - Runs: `joint_mt` against the same init without `L_fwd` (stage 1's winner).
   - Metrics: inverse val sum and hard; forward `ema_val_ll` (not below its init's); `fwd_hard_mrr`
     (from item 3); then the headline with the joint head's `fwd_ll` as the stage-2 feature, alone and
     next to fwd-v2's.
   - An optional third arm adds μ·L_jepa (v2 pretext) on the structures without spectra, only if
     item 2 shows that JEPA adds on top of forward training.
5. **Stage 3 becomes discriminative forward training** (the step with the most expected leverage,
   since stage 2's gain is the forward score ordering a query's isomers). Besides the per-peak
   likelihood, a listwise loss over `spec_ll` of the owner against its same-formula and hard decoys,
   length-normalised, with `L_fwd` kept as the anchor so the likelihood stays calibrated. It trains
   exactly the quantity the ranker reads (`fwd_ll_pct`, `fwd_ll_gap`). Cost: the forward head on 16
   slots per spectrum, about 16× a forward batch; bench, and if needed train on the K hardest slots
   by retrieval score. Measured by `fwd_hard_mrr`, then the stage-2 headline. The in-model fused score
   (cross logit plus weighted `spec_ll`) follows only if this wins.
6. **Test-time budget.** One shared checkpoint replaces two. Stage 2 already runs the forward head on
   500 candidates per query (86 s on the T4 in rehearsal, 25 min end to end). A discriminatively
   trained head costs the same at test time; the fused score of stage 3 would too, as it runs on the
   same shortlist.

Kill rules: a stage-2 or stage-3 run stops at the first evaluation where both inverse val sum and
`fwd_hard_mrr` are below its no-`L_fwd` control by more than 0.01 (an autocull hook on the EMA metrics).

**Adoption rule for every stage.**
- Paired eval headline with a 90 % CI excluding 0, and no class losing more than its noise band.
- Then the LB calibration's predicted difference.
- A merged model replaces separate ones only if it beats their ensemble in the ranker
  (`ranked_*_s2` with both score sets). If the ensemble of merged and separate models is better still,
  keep both, as the public lineage's engine fusion suggests.

**Stage 2 build (2026-10-04): `joint_mt`, code in `.worktrees/combined`** (`casmi.joint`; design note
`docs/joint_mt_design.md`).
- Model: `JointModel` = the inverse model (`control_inverse()`: graph tower, cross head with fragment
  evidence, as `v3_frag_fwdinit`) plus a `ForwardModel` whose `mol` *is* the inverse `GraphTower` (one
  module). Forward batches carry dense uint8 fingerprints (`BatchShape.fp_dim`), so the forward head's
  global tokens start from the same fingerprint MLP as the inverse task's.
- Init (exact): tower graph and forward head from fwd-v2 (EMA, same splits, architecture asserted); the
  fingerprint MLP's output layer is zeroed with its bias set to fwd-v2's learned global token, so at step 0
  the forward head computes exactly fwd-v2 and the fingerprint's contribution grows from zero.
- Step: one CUDA graph over a composite static buffer (`JointShape`): inverse forward/backward, then
  forward head (`fwd_weight` × summed NLL / mean spectra per batch), then optionally JEPA, then clip,
  NorMuon + AdamW, EMA, teacher update. Between the backward passes the tower gradient is snapshotted,
  so each task's contribution (norm) and the cosines between tasks are logged (`grad/tower_*`,
  `grad/cos_*`). Forward head learning rate × 0.3 (it starts converged). Forward batches 400k pairs.
- JEPA arm (`model.jepa=true`), redesigned after a red team of the first draft: a fixed target (EMA
  teacher of the tower, momentum horizon 0.25 epoch, eval mode, sees the fingerprint), student on the v2
  context view with a learned global input `no_fp` (the fingerprint would reveal hidden atoms, and the
  fingerprint MLP then gets no gradient from the view), targets the teacher's last 3 residual streams
  standardised per dimension and averaged (data2vec 2), on 1024 structures per step from the pretraining
  pool minus every decoy owned by a held-out structure (`jepa_pool`). This replaces LeJEPA's trained,
  shared target, whose diagnosis was that the encoder makes the prediction trivial.
- Evaluation every epoch (raw and EMA): inverse `IsomerEval`; forward `val_ll`; the forward head on
  IsomerEval's own candidates (`fwd_<set>_mrr`) and the rank average of the two scores (`rankavg_<set>_mrr`,
  as stage 2 reads them). Per-spectrum reciprocal ranks of every score are saved per evaluation
  (`val_rr/`) for paired comparisons. `best.pt` by `val_mrr` (the control's selection), `best_joint.pt` by
  `rankavg_val_hard_mrr`. Joint checkpoints load in `casmi.forward.score` and `casmi.inverse.score`.
- Runs (planned): the matched control `fwd_weight=0` (forward head frozen, same init, same code path:
  isolates the forward objective from the initialisation; its forward metrics show how far the inverse
  task alone drags the shared encoder from fwd-v2), `joint_mt`, and `joint_mt_jepa`. λ from the bench's
  tower-gradient norms. Each then through the eval chain (stage 1 and stage 2 with the joint model's own
  `fwd_ll`) against `ranked_v3_frag_s2` (0.5164) and against stage 2 on fwdinit + fwd-v2.
- Review fixes before any run: the teacher had been deep-copied in training mode (dropout 0.1 in every
  target); the JEPA pool now drops held-out-owned decoys by key (44,922 had survived under another
  table's row); host-built index tensors in `context_view`/`embed_sum` broke capture; inductor laid the
  teacher's no-grad attention bias out heads-last, which SDPA rejects (the bias is now a heads-first
  batched matmul, same values, shared with the forward and inverse models).
- Tests: 74/74 GPU tests (11431) including the captured joint step equal to eager, bitwise, with and
  without JEPA.
- Bench (11429, 11432; JEPA on):
  - init: forward `val_ll` −1.37274 against fwd-v2's −1.37259 on the same batches (bf16), so the head
    starts as fwd-v2; `fwd_val_mrr` 0.735, `fwd_val_hard_mrr` 0.652. One full evaluation: 59 s.
  - training: 4.02 steps/s (the inverse step alone: 5.3), loader wait 0 %, peak
    13.5 GiB. 7 epochs ≈ 30 min plus 16 evaluations ≈ 16 min.
  - tower gradient per task at step 1k (fwd_weight 1): inverse 4.47, forward 0.395, JEPA 1.72 (1.94 at
    1.5k); cosines −0.1 to 0.03 throughout (nearly orthogonal: little conflict). The global norm (7–27)
    is always above the clip of 1.0; NorMuon/AdamW are nearly invariant to that uniform rescale.
  - forward training NLL drifts up at fwd_weight 1 (0.804 at step 100, 0.849 at 1.5k): the inverse
    task pulls the shared tower from the forward head's optimum. Hence the plan's matched norms:
    λ = 4.47 / 0.395 ≈ 11, run at **fwd_weight 10**; JEPA kept at μ = 1 (about half the inverse norm).
- Runs queued: 11433 control (`fwd_weight=0`, no JEPA), 11434 `joint_mt` (λ 10), 11435 `joint_mt_jepa`
  (λ 10, μ 1), `runs/joint/{control,mt,mt_jepa}`. Second λ (3) only if `joint_mt`'s inverse metrics
  fall below the control's.


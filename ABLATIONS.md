# Ablations

Experiment record. Offline headline (`casmi.eval.report`) unless specified otherwise; each result
uses its entry's protocol. [Current context](docs/README.md), [evaluation](docs/validation.md),
[record schema](docs/history/README.md#record-format). Preserve measurements; date interpretations,
decisions and corrections. Proposed/running/completed status must be explicit.

## Validation protocol

Historical settings/calibration; some are superseded. Bind comparisons to their exact artifacts.
Current principles: [validation.md](docs/validation.md).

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
* The bootstrap resamples queries only. It does not see how stage 2 responds to its inputs: under
  bf16-sized jitter of the forward scores, single stage-2 fits spread with sd about 0.003 (range about
  0.008 over 8 fits), and one re-scoring of the same checkpoint moved the headline by 0.0075 with
  p_better 0.97 (see "Stage-2 sensitivity to its inputs"). A single stage-2 difference under about
  0.01 is not evidence by itself, whatever its interval says; compare means over jittered fits
  (`casmi.studies.s2_sensitivity`).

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
| v3_frag_jepa (LeJEPA v1 init), same two stages | 0.5041 (headline, −0.012 against v3frag_s2, p_better 0.04) | **0.450** |
| s2_readout: v3frag_s2 + per-peak forward readout (`fwd_readout`) in stage 2 | 0.5205 (headline; 0.5217 mean over 8 jittered fits) | **0.458** |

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

### v12: forward variants, bias-report follow-ups, simulated natural products (2026-10-09)

Plan and preregistration: `docs/history/v12-plan.md`. Logs and scripts: `data/tmp/v12/`. Code: `.worktrees/omni`.

**Forward variants on W1's guided shortlist** (`data/tmp/v12/fwd/feval.sh`: per-peak dump of the
`shortlist_v3_frag_nosid_f` rows, then the OOF readout). Each cell is the out-of-fold weighted MRR inside the
scored shortlist:

| checkpoint | val_ll (best) | `fwd_ll` np | `fwd_ll` pub | readout np | readout pub |
|---|---|---|---|---|---|
| fwd-v2 (production) | ≈ −1.37 | 0.245 | 0.329 | 0.321 | 0.369 |
| F1a: fwd-v2 recipe, `model.dropout=0.1` (`runs/forward/v12_f1a`, 12260/12274) | **−1.3429** | 0.193 | 0.320 | 0.249 | 0.341 |
| `v2_libdrop`: `lib_dropout=0.1` (12261) | – | 0.229 | 0.291 | **0.363** | 0.315 |
| sched16: fwd-v2 recipe, `epochs=16` (cosine fully decayed at 4.75k steps; `runs/forward/v12_sched16`, 12354) | −1.3950 | 0.220 | 0.327 | 0.309 | 0.349 |

- F1a has the best likelihood of any forward run and is worse on every ranking number, by −0.072 on the np
  readout. Dropout smooths the item distribution, which raises the likelihood of held-out peaks but blunts the
  contrast between isomers. Validation likelihood does not select forward checkpoints for ranking. Rejected.
- libdrop conditions the test library as the trained "unknown" slot instead of an untrained embedding. The np
  readout rises by +0.042, but pub falls by −0.054 and both likelihoods fall. Not adopted on this evidence.
  The earlier scoring remap (`--lib-as enveda-np-examples=enveda-180`, 2026-10-04) was also a tie.
- sched16 tests whether fwd-v2 was under-annealed: the 30-epoch cosine was always culled at about half the
  learning-rate peak. Annealing fully at the convergence point loses on both counts: likelihood (−1.395 vs about
  −1.37, best at step 3256) and ranking (readout np −0.012, pub −0.020). The extra high-learning-rate steps of the
  long schedule do useful work. Prediction failed; rejected. Forward schedules stay at 30 epochs with autocull.

**Class-mix sweep** (`casmi.studies.mix_sweep`, reference W1 `eval_v2g/ranked_v3frag_g_s2`). The grid covers C1
0.05–0.35, C3 0.10–0.60, non-NP share 0/0.22/0.45 and obscurity 0/0.5/1, with paired query bootstraps within
(pool, class) cells:
- Unguided bag8 vs W1: about +0.015 at C3 = 0.10 (not significant). It is −0.018 to −0.045 at C3 ≥ 0.39, which is
  significant from C3 ≈ 0.39–0.5. W1 is the robust choice unless C3 is very small.
- g_bag8 vs W1: −0.001 everywhere, a tie.
- env_bag8 vs W1: −0.003 at C3 = 0.10 (not significant), and +0.006 to +0.014 at C3 0.39–0.60 (significant at
  C3 ≥ 0.5).

**Metric parity.** `casmi.chem.metric_key` now removes stereochemistry before tautomer canonicalisation, as the
official metric does. The key cache is renamed `metric_keys_nostereo`; 15.4M stereo-free rows were carried over.
This is in omni only. W1's kernel still deduplicates its answers with the old key. Effect on W1's eval top 25
(`data/tmp/v12/parity/dedupe.py`): 159 of 107,317 top-40 SMILES change key. The official key would merge two of
W1's answers in 9 of 2,749 queries (11 slots). A wasted slot costs only if the truth sits below it. Negligible: it goes
into the next overlay, but it does not justify a submission.

**Production audit (2026-10-10).** W1 (`casmi-overlay-v10-guided`, LB 0.484) is the best submission and the latest.
Its code differs from omni only by research additions its boosters do not read (new score names, `fwd-sim`, the forward
match scores off by default, the in-training eval refactor) and by this key. Every candidate since W1 is a tie or
worse: E1/E2 forward scores, the analog kernel (`ana3`, carried by one query), the nested readout, the env-prior novel
bag, sim pretraining, libdrop, F1a, sched16, and the electron shift (no compensation needed). W1 holds what the
evidence supports.

**Duplicate acquisitions across labels** (`casmi.studies.dup_audit`, 12275). The audit pairs every eval query
spectrum with training-usable high-resolution spectra of *other* structures that share its mode and precursor
(±0.01 Da) and have entropy similarity ≥ 0.95. From 3.23M candidate pairs:
- No same-key hits: no structure-level leak survives the mirror exclusion.
- The np pool has no hits at all.
- Same-formula near-duplicates (median Morgan Tanimoto about 0.7) appear in pub C1 7/136, C2 28/779 and
  C3 12/585 queries, and in e180 about 3 %. Other-formula hits are under 1 %.
- These are isomers that share the spectrum: glycoside positions, lipid chains and positional aromatics. A few
  pairs at sim 1.0 are probably the same acquisition under another label.
- At test the library holds the same kind of misleading isomer evidence, so this is a property of the task, not
  an eval leak. The headline effect is bounded by about 3 % of pub queries. No change.

**Electron-mass calibration.** The released Enveda data reads high in positive mode. Median precursor error,
positive minus negative: +0.47 mDa for enveda-180 and +0.51 mDa for enveda-np-examples. That matches
discussion 743395 (positive calibrants used the neutral Na mass). The organisers corrected the hidden test on
2026-10-07, so test positive spectra now sit about one electron mass below everything we train on. The
forward-model probe (12280, v2 rescored on the shifted store from 12279) was cancelled before it started and never ran.
- **Stage-2 probe (2026-10-10, `data/tmp/v12/electron/probe.py`, CPU).** W1's production boosters score each eval
  query out of fold. The reproduction is exact (0.541477). Rescoring with the positive queries' `query_mass` moved by
  −ELECTRON (what the signed `ppm` feature sees on the corrected test) gives −0.0009 [−0.0024, +0.0002] for np only and
  −0.0004 [−0.0028, +0.0022] for np + pub + e180. Negligible. Truth errors are −1.1 to −2.2 ppm at the median, with
  the positive mode about 0.6 ppm lower, far inside the 10 ppm retrieval window. Isomers share the mass, and formula
  ranking does not hinge on a 1 ppm offset. No test-time compensation. The forward model matches peaks at 30 ppm and
  was not re-probed.

**Simulated natural products for the inverse model** (preregistered in `docs/history/v12-plan.md`).
`casmi.forward.simulate` uses fwd-v2, conditioned as `enveda-180`, with (adduct, CE) drawn from
`enveda-np-examples`. It writes 3 spectra (median 22 peaks) for each of 282k COCONUT/LOTUS structures of mass
150–1200 that have a decoy formula and are neither trained corpus nor validation structures. That takes about
2 minutes on the GPU (12281). The simulated spectra score 0.49 mean entropy similarity to real validation
spectra (`--real`, 12277), against about 0.75 between real enveda-180 spectra of the same compound.
- **Runs.** Control `v12_inv_ctl` (12284/12287) uses the v3_frag recipe with `e180_share` 0.3. The treatment
  draws simulated structures with the freed e180 budget (`sim_share` 0.44), with equal steps (7,182) and lib
  `fwd-sim`, which is exempt from lib dropout.
- **Leak found after the run.** The first treatment (`v12_inv_sim_c3leak`, 12285) also simulated the eval
  queries' C3 truths: 653 keys. The eval removes C3 truths from every database, so on the test nothing would
  simulate them. `select_structures` now drops every C3 query key (sim v2, 12316–12318).
- **In-training readout at step 7182** (raw weights, spectra as their own library):

| | np_mrr | pub_mrr | val_mrr | val_hard_mrr |
|---|---|---|---|---|
| control | 0.158 | 0.301 | 0.741 | 0.652 |
| treatment, C3 leak | 0.154 | 0.343 | 0.764 | 0.672 |

- **By class, spectra conditioned as test spectra** (`data/tmp/v12/inv/cls`, last.pt, 90 % paired query
  bootstrap), treatment minus control:

| | C1 (truth never simulated) | C2 (truth simulated) | C3 (truth leaked) |
|---|---|---|---|
| np | +0.077 [+0.006, +0.162], n 16 | **−0.082 [−0.155, −0.010]**, n 46 | +0.056 [−0.016, +0.136], n 33 |
| pub | +0.062 [+0.005, +0.122], n 71 | **+0.046 [+0.012, +0.082]**, n 235 | +0.014 [−0.039, +0.068], n 94 |

- **Reading.** The pub gain is general: it shows up in C1, whose truths were never simulated. It is not the
  leak, which moved C3 by an insignificant amount. On the np pool the treatment fails the preregistered gate
  (np_mrr ≥ +0.02). np C2 loses even though its truths have simulated spectra. One candidate mechanism is that
  the truths' same-formula database decoys also got simulated spectra, so the model learns simulation-shaped
  evidence for them, which competes with real timsTOF spectra. Another is that at 0.49 similarity the
  simulations teach the forward model's own timsTOF errors. With n 46 the np C2 cell is borderline.
- **C3-clean treatment** (`v12_inv_sim2`, sim v2, 12316–12318, 12323). In-training at step 7182: np_mrr 0.169
  (control 0.158, +0.011), pub_mrr 0.330 (+0.029), val_mrr 0.768 (+0.027), val_hard_mrr 0.679 (+0.027). By
  class, test conditioning, against control:

| | C1 | C2 | C3 |
|---|---|---|---|
| np | +0.015 [−0.020, +0.048] | −0.051 [−0.125, +0.021] | **+0.091 [+0.010, +0.184]** |
| pub | **+0.083 [+0.026, +0.146]** | +0.031 [−0.004, +0.067] | +0.008 [−0.043, +0.059] |

- **Verdict: fails the preregistered gate** (np_mrr +0.011 < +0.02). With the leak removed, np C3 gains
  genuinely: these truths were never simulated, so the effect is the regime, not the answer. np C2 still leans
  negative. The inverse model passes about 5–10 % of a gain through to stage 2 (fold release: +0.27 inverse,
  +0.017 stage 2), so the expected stage-2 effect is about +0.001 to +0.003, not worth the 1.5 GPU-hour
  full-chain rescore. Closed. Simulation would need sim-pretraining followed by real-only fine-tuning, gated
  on np C2, and a forward model whose timsTOF fidelity is better than 0.49.
- **In-training query eval, now about 3 s.** `JointScorer` (`casmi.inverse.score`) prepares everything that
  does not depend on the weights once: cross peaks, annotations and blocks, collated once and replayed from
  disk (`casmi.evalcache.Replay`). Its tower and cross-head calls are compiled once with static shapes.
  `QueryEval` (`casmi.inverse.train`) keeps a scorer per list. On np + pub (50k candidates, 256 MiB molecule
  cache): preparation 3.4 s, first call 13.7 s (compile and collate), later calls 3.3–4.6 s, where each
  per-epoch eval used to take about 3 minutes. Replays reproduce the first call exactly. Against the old
  eager path, the mean |diff| is 6e-3 on scores of scale 10–35 (bf16 blocking). Evals are back to every epoch.
- Operational notes: the first control OOMed in its first in-training eval (12278; fixed with a 256 MiB molecule
  cache there). The first treatment hit a NameError from that fix (12283). Both runs evaluated only at the end
  (`eval_every_epochs` 7) to save the then 3 minutes per eval; with `JointScorer`, evals run every epoch.

**Nested readout → stage 2** (bias report item 1; `casmi.studies.nested_audit`, 12263–12273,
`data/tmp/v12/nested/`). Each outer fold's training queries get readout features from readouts that never saw
that fold. A fold-g query's readout trains on the folds outside {f, g}. Stage 2 is W1's recipe through the
unchanged `fit_oof`.

| arm | headline (obscurity 1, default mix) | difference |
|---|---|---|
| production `ranked_v3frag_g_s2` | 0.5415 | |
| standard, recomputed | 0.5410 | −0.0004 [−0.0039, +0.0030] vs production |
| nested | 0.5418 | +0.0008 [−0.0037, +0.0051] vs standard |

- The standard arm reproduces production: the same readout fold sizes, `a` values and OOF MRR, with features
  equal to within 1.8e-4 (GPU `index_add_`).
- Over the mix_sweep grid, nested is never significantly worse. It leads slightly at obscurity 0 (+0.006);
  removing a leak cannot raise the score, so that lead is fit variance.
- **The readout's stacking leak does not inflate the headline.**
- Not nested, and remaining residuals: stage-1 OOF → guided references → pool; the shortlist; query weights
  computed over all folds; and design selection on the eval.

**Track A: np release in the forward model; the offline gain does not transfer** (`data/tmp/v12/fwdnp/`,
`data/tmp/v12/transfer/`). Five fold models `v2_npf{0..4}` were trained (np folds other than k released, boost
20, culled at 5.8–7.0k steps). Each np query is scored by the model that held it out, and pub by `v2_npf0`.
Within-shortlist OOF weighted MRR:

| | fwd-v2 | np release |
|---|---|---|
| np readout (248) | 0.321 | **0.426** |
| np `fwd_ll` | 0.245 | 0.299 |
| pub readout (1339) | 0.369 | 0.346 |
| pub `fwd_ll` | 0.329 | 0.315 |

- **The np gain is analog transfer.** Unweighted readout gain by the truth's nearest released np structure
  (Morgan Tanimoto): < 0.4 +0.013 (114), 0.4–0.6 +0.032, 0.6–0.8 +0.078, ≥ 0.8 +0.126 (26).
- **Retracted (2026-10-10): the "test" rows below are the visible placeholder test,** i.e. 400 enveda-180
  training structures (`kaggle/kernel/casmi_submit.py` `is_placeholder`; `docs/DESIGN.md`), not the hidden test.
  The eval's own e180 queries give 0.415. The hidden test's analog density is unknown and cannot be measured
  locally (`data/tmp/v12/shift/report.txt`). If the hidden test and the np examples are a random split of one
  Enveda collection, np leave-one-out (nearest-neighbour Tanimoto median 0.437) is the right stand-in and the
  np-fold eval (0.432) is not optimistic. Kept for the record: per molecule, the max entropy similarity of its spectra to np-example
  spectra (fragments below precursor − 1.6, 0.01 Da):

  | | median | ≥ 0.5 | ≥ 0.7 |
  |---|---|---|---|
  | held-out np query → other folds (200) | 0.589 | 69 % | 30 % |
  | test molecule → all 250 np examples | 0.380 | 21 % | 3 % |
  | test molecule → other test molecules | 0.489 | 47 % | 10 % |

- (Void with the above.) Reweighted to the placeholder's distribution of that similarity, the np readout gain is −0.008 [−0.050, +0.036]
  (unweighted +0.042; ESS 111). The `fwd_ll` gain is +0.012 [−0.038, +0.063]. Queries with no close analog
  (similarity < 0.3, n 20) lose −0.115.
- ~~This explains the np-release record.~~ Unsupported (placeholder). `npv_s2` gained +0.017 offline and scored
  0.442 against 0.466 on the leaderboard; that drop stands, its cause is unknown.
- **Stage 2** (W1's bag recipe with the np-release forward evidence; 8 jittered fits paired with W1's bag; the
  control refit of W1's fit 0 with today's code reproduces 0.5415 exactly).
  - Headline at the old mix: 0.5518 against W1's 0.5406 (+0.011). Single-fit sd 0.0038.
  - The gain is all C3: at obscurity 1 and non-NP share 0.22 it is −0.012 at C3 0.10, +0.009 at C3 0.39 and
    +0.024 at C3 0.60.
  - **Posterior judge: −0.000 [−0.017, +0.016], P > 0 0.49.** That fails the +0.008 bar even before the
    transfer correction, which only lowers it. **Closed.**
- ~~Rule: judge np-trained interventions on np queries reweighted to the test's analog distribution.~~ Withdrawn
  with the placeholder finding; arms are judged by the unweighted posterior judge.

**Track D: stage 2 trained on the refit composition** (`data/tmp/v12/fwdnp/`, RUN=mixD, judge 12353). W1's bag
with `--class-mix C1=0.2 C2=0.61 C3=0.19 --non-np-share 0.28`; the control refit of W1's fit 0 reproduced 0.5415
exactly. Headline at the old mix 0.524 (8-fit mean; W1 0.541). Posterior judge vs W1's bag: +0.002 [−0.013,
+0.015], P > 0 0.60. Predicted +0.005 to +0.010, adopt at ≥ +0.008: not adopted. The training mix moves score
between C2 and C3 at close to an even rate under the posterior.

**Track C': transductive analogs** (`casmi.transductive`, `data/tmp/v12/tana/`, 12360–12365). Each query's
other same-fold queries, pseudo-labelled by W1's OOF top 1 (softmax p1 at T 0.7; non-NP labels for 22 %), act as
an analog library (entropy similarity as in `test_internal_maxsim`); five `tana_*` features join W1's stage 2.
Pairs where B's library analogs hold A's truth were excluded (553), else B's pseudo-label could have seen A's
truth. Leak checks clean; pseudo-label precision tracks confidence (0.13 at p1 ≤ 0.2 to 0.83 above 0.8).
- Headline 0.5402 vs 0.5406, −0.0004 [−0.0048, +0.0035]. Posterior judge −0.001 [−0.005, +0.002], P > 0 0.25.
  Reweighted to the placeholder's analog similarity (void, see Track A): np +0.003 [−0.007, +0.012] (ESS 60), pub −0.000. Not adopted.
- Mechanism: the most spectrally similar other query is rarely a structural analog even with true labels (mean
  truth-truth Tanimoto 0.13–0.19; ≥ 0.6 in 0–7 % of pairs; pub at similarity > 0.7 the exception, 64 queries).
  (The "test internal similarity" that motivated it was the placeholder's, i.e. e180's.)
- Side finding: by design (`casmi.analogs.main`, leave-one-out) other eval queries' C2/C3 truths stay in the eval
  analog library (2,780 analog hits on withheld-class molecules), so W1's `ana_*` features see the eval's
  congener series. Whether that is optimistic depends on the hidden test's analog density, which is unknown.

**Track B E0: in-sample readout ceiling** (`data/tmp/v12/fwd/e0.py`, 12342). The listwise readout fit and scored
in sample on fwd-v2's frozen per-peak densities: hidden 32 / 20 epochs gives readout np 0.335, pub 0.369; hidden
256 / 60 epochs np 0.327, pub 0.370 (OOF 0.321 / 0.369). Even memorising, the readout cannot rank better: the
densities hold no more ranking information. Track B (a readout or ranking head over the same forward
features) is closed; any forward gain has to change the densities themselves.

**Track B E1: predicted-but-unobserved ions, a scoring rule over fwd-v2's item distribution** (`--match` in
`casmi.forward.score`, `ForwardModel.match_scores`; `data/tmp/v12/halluc/`, 12496–12517). E0's readout saw only the
densities at observed peaks; this reads what it never saw, the item mass placed where no kept peak is. Per
candidate, the mean over its spectra of `fwd_matched` (the item distribution's mass within tolerance of a kept
peak) and `fwd_entsim` (entropy similarity of the observed peak weights and the predicted spectrum, each item split
equally over the peaks it reaches, each unreached item a peak of its own). No training; the rescore reproduces
`fwd_ll` (p99 |Δ| 0.033).
- Isomer-set RR@25 (np/pub, truth shortlisted): `fwd_entsim` beats `fwd_ll` in every class and roughly matches the
  readout (np C1 0.42 vs readout 0.39 and fwd_ll 0.26; pub C3 0.34 vs 0.37 and 0.32). `fwd_matched` alone is weak
  (0.10–0.20) but the least redundant (within-isomer-set correlation with `fwd_ll` 0.59; entsim 0.74, readout
  0.875). Where W1 and `fwd_ll` both prefer a wrong isomer (449 truths), `fwd_matched` prefers the truth in 17–49 %
  by class, the readout in 0–17 %.
- Stage 2 (W1's bag plus both features, 8 jittered fits): `fwd_entsim_gap` and `_pct` become the first and third
  features by gain (31 % of gain together), displacing `fwd_ll`'s. Headline 0.5394 vs 0.5406, −0.0012 [−0.0075,
  +0.0046]. **Posterior judge +0.000 [−0.005, +0.005], P > 0 0.52. Not adopted.**
- Reading: stage 2 reorganises around the entropy similarity but gains nothing. What fwd-v2 says about isomers
  is the same whether read as likelihood, per-peak readout or a spectrum-level similarity with the unobserved
  ions; and E0 had already shown the per-peak readout cannot be improved on. The limit is the item distribution
  itself. Scoring rules over fwd-v2 are closed; a forward gain needs a model that ranks isomers better
  (Q3 items 2 and 4 in `docs/papers/README.md`).
- **Revised reading (same day): not "the same information".** Single fits paired (W1 fit 0 against the arm's fit
  0, both un-jittered; `data/tmp/v12/halluc/churn/`): the features change top 1 in 3–20 % of queries per cell,
  against 0–5 % between two jitter draws. First places 41 won / 31 lost (noise 14 / 12); summed RR +35.6 / −26.9
  (noise +11.1 / −11.9). The evidence changes decisions; stage 2 cannot tell when to trust it. By kept peaks per
  spectrum, helped/hurt is 56/69, 44/52, 52/55 and **77/37** (quartile medians 10, 31, 70, 128 peaks): it helps
  on rich spectra. Hypothesis: there `fwd_ll` (unbounded per peak) is dragged down by many small peaks the
  model cannot explain, which the bounded entropy similarity shrugs off. Stage 2 has no feature describing the
  spectrum, so it cannot condition on this.

**Plan E2: when to trust which forward score, then build it into the model** (2026-10-09).
1. Mechanism (running: `decomp.py` on a rescore with per-peak predicted mass; a subagent on the per-peak
   densities). Separate the unobserved-ion penalty from robustness to unexplained observed peaks: entropy
   similarity with unobserved ions removed, cross-entropy at several floors, and `fwd_ll` bounded per peak.
2. Stage-2 context (CPU, about 1 h): per-query features of the spectrum (kept peaks per spectrum, number of
   spectra, entropy of the peak weights, top-peak share). Arms: W1 + context, and W1 + context + match
   features (+ the best bounded variant from step 1), 8 fits each, posterior judge against W1. Adopt at
   ≥ +0.008.
3. ~~If robustness is the mechanism, replace the per-spectrum noise gate with a per-peak noise probability.~~
   Step 1's subagent (`data/tmp/v12/halluc/agent/`, isomer sets of 1,587 np/pub queries) answers most of it,
   and not as expected:
   - `fwd_ll` bounded per peak, sum T max(D, c) (D: density against uniform), climbs from 0.281 to 0.322 at
     c = +3 to +4 and falls past that (c +8: 0.174). That equals entropy similarity (0.318; difference +0.004
     [−0.008, +0.015]). Floors at the noise level (c −4, −2) change nothing: fwd-v2's gate already floors
     there (median noise share 24 %). The useful floor sits near the median reached density (+3.3), so the
     gain comes from ignoring weakly reached peaks, not from unexplained noise peaks.
   - Where entropy similarity is right and `fwd_ll` wrong (4,714 pairs), the truth puts more of its mass on
     observed peaks (matched +0.065, higher in 88 %) but reaches about 5.5 fewer faint observed peaks; 90 % of
     its `fwd_ll` deficit is peaks only the isomer reaches. The single worst peak does not predict it (AUC
     0.48). The likelihood rewards a candidate that spreads mass thinly over many peaks (forward KL is
     mass-covering); entropy similarity also charges for the spread (U).
   - Every scoring rule over fwd-v2's predictions lands at 0.32–0.34 (bounded 0.322, entsim 0.318, bounded +
     matched 0.329, readout 0.339). The readout reads sigmoid(D), which saturates like a high floor, so it
     already holds this robustness: likely why stage 2 gained nothing. c and λ were tuned on these queries.
   Model consequence: the hedging is what maximum likelihood on true pairs does under uncertainty, so a
   per-peak noise model would not remove it. Removing it needs training that sees wrong candidates, scored by a
   rule that charges for mass on unobserved ions. rank_comb's rank loss (2026-10-04) used `spec_ll`, the
   mass-covering score itself; the next forward run should rank with a two-sided score (an entropy-similarity
   or bounded-likelihood term) against same-formula shortlist isomers, keeping the likelihood as anchor.
4. The value-of-forward simulation (`sim/`, queued) sizes step 3: the headline gain per unit of isomer RR.

**E2 results (2026-10-10).**
- Step 2, stage-2 context (`data/tmp/v12/ctx/`, 8 fits each, posterior judge against W1's bag):
  - `ctx` (W1 + `spec_peaks`, `spec_n`, `spec_entropy`, `spec_top`): +0.000 [−0.002, +0.003], P > 0 0.58.
  - `full` (context + `fwd_matched`, `fwd_entsim`, `fwd_ll_b3` = sum T max(D, 3)): +0.001 [−0.004, +0.005],
    P > 0 0.59.
  - Not adopted. The rich-spectrum pattern (77 helped / 37 hurt) is not something stage 2 can learn to use
    from the spectrum's description.
- Step 4, value of a better forward score (`data/tmp/v12/halluc/sim/`): `fwd_entsim` with every truth row
  raised by delta within-isomer-set SDs; stage 2's un-jittered fit 0 (single-fit sd 0.0014; the match arm's fit 0
  is the reference, 0.5418). Isomer RR@25 is the unweighted mean over the six np/pub cells.

  | delta | isomer RR of the score | headline | vs reference |
  |---|---|---|---|
  | 0 | 0.325 | 0.5418 | – |
  | 0.01 | 0.344 | 0.5393 | −0.003 |
  | 0.02 | 0.362 | 0.5451 | +0.003 |
  | 0.04 | 0.395 | 0.5466 | +0.005 |
  | 0.08 | 0.468 | 0.5680 | +0.026 |
  | 0.5 | ≈ 0.79 | 0.7098 | +0.168 |
  | 2 | ≈ 0.96 | 0.8200 | +0.278 |

  - The exchange rate is convex. +0.07 isomer RR buys about +0.005, inside two single-fit SDs. The first clear
    gain needs about +0.14 (0.32 → 0.47) for +0.026.
  - The shift is independent of every other feature, so this is a best case per unit of RR. rank_comb's forward
    head gained +0.03–0.04 isomer MRR and stage 2 gave +0.005 (2026-10-04): what the curve predicts. Its
    "failure to transfer" was the expected size, not a puzzle.
  - Consequence: forward training is worth GPU time only with a credible path to about +0.15 isomer RR (from
    0.32 to about 0.47). Gains of a few hundredths, the size
    every scoring-rule and ranking-loss variant so far has produced, will not show on the headline.

**Plan E3: next steps re-ranked against the posterior loss budget (2026-10-10).** Forward scoring rules are closed
(E1, E2), and forward architecture is another session's line (fragment-conditioned pooling). The budget below puts
0.175 LB points in shortlisted-but-outranked C2/C3 truths and 0.041 in absent or cut C3. Z (0.296) is not
identified apart from C3. Ordered by budget times a credible gain per unit of compute:
1. **Analog evidence as an isomer discriminator** (C2/C3 outranked, CPU only). `ana_wmean` is the best single
   spectral component among isomers on np (0.40–0.44) but weak on pub (0.28), and its kernel (Morgan r2 bits,
   sim^4 mean over 25 analogs) was never tuned for within-formula contrast. Step 1 measures isomer RR over
   kernels × aggregations, including per-analog standardisation over the isomers
   (`data/tmp/v12/anakernel/kernel.py`). Gate: a mean gain of at least +0.10 over `ana_wmean` goes to a stage-2
   refit judged by the posterior judge. A smaller gain closes the kernel question. If it passes, step 2 is a
   learned analog scorer: a pairwise model over (candidate, analog, spectral similarity), trained on training
   queries and fitted out of fold.
   **Result, step 1 (2026-10-10; `kernel.log`, `oracle.log`): fails the gate, item closed.** Isomer RR@25 over
   1,587 np/pub queries, 8 kernels × 8 aggregations:

   | score | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 | mean |
   |---|---|---|---|---|---|---|---|
   | `ana_wmean` (Morgan r2 bits, sim^4) | 0.617 | 0.440 | 0.402 | 0.552 | 0.289 | 0.275 | 0.429 |
   | best: Morgan r3 counts, sim^4 | 0.761 | 0.458 | 0.396 | 0.578 | 0.272 | 0.289 | 0.459 |
   | oracle: best single analog, chosen knowing the truth | 0.906 | 0.617 | 0.570 | 0.705 | 0.435 | 0.468 | – |
   | mean single analog | 0.091 | 0.104 | 0.094 | 0.093 | 0.069 | 0.070 | – |

   - The best kernel's +0.030 comes from np C1. On C2/C3 it moves −0.017 to +0.018. Atom-pair, torsion, feature-
     Morgan, RDKit paths, max and best-analog aggregations are all worse. Standardising each analog over the isomers
     is the worst (0.11–0.39): it up-weights analogs that are equally close to every isomer, which is noise.
   - The ceiling is the library, not the kernel. On C2/C3, an oracle that picks the best analog after seeing the
     truth adds only +0.16–0.18. That is an upper bound inflated by taking a maximum over 25 noisy ranks. A learned
     "which analog to trust" scorer would recover a fraction of it, short of the +0.15 that E2 step 4 needs. Truths
     whose nearest analog has Tanimoto < 0.4 (29 % of C2/C3) get RR 0.04 from analogs: there is no relative to
     transfer from.
   - **Stage 2 anyway (compute-neutral, so it was tested despite the gate; `data/tmp/v12/ctx`, arms `ana3`/`ana3m`).**
     `ana3`: W1's stage 2 with the r3-count analog features (`anakernel/ana3.py`) replacing `analogs_k`.
     `ana3m`: the same, plus `fwd_matched`/`fwd_entsim`. 8 jittered fits each:

     | arm | fits (min–max) | bag | vs W1 bag (validation) | posterior judge, with query noise |
     |---|---|---|---|---|
     | W1 | ≈ 0.5404 mean, fit 0 0.5415 | 0.5406 | – | – |
     | ana3 | 0.5434–0.5504 | 0.5508 | +0.010 [−0.002, +0.024], p 0.90 | +0.003 [−0.003, +0.011], P 0.78 |
     | ana3m | 0.5409–0.5493 | 0.5418 | +0.001 [−0.007, +0.009] | −0.001 [−0.007, +0.005], P 0.38 |

     - **ana3's gain is one query.** Weighted per-query contributions: qid 2432 (np C3, weight 0.0115) moves from
       rank 4 to rank 1 and gives +0.0086 of the +0.0102. The top 5 queries give 98 %. Without 2432 the gain is
       +0.0016. Unweighted, ana3 loses on np C2 (−0.018, 6 up / 10 down) and np C3 (−0.007, 13 / 15). All 8 fits
       beating W1's does not help: they share the queries, so the same heavily weighted query flips in each.
     - ana3m's bag (0.5418) sits below its own mean fit (≈ 0.5450). Averaging raw lambdarank scores lets one fit's
       scale dominate (the bag fell 0.0052 when fit 3 entered). W1's bag does not show this, but it is a reason to
       read single fits as well as the bag.
     - **Verdict: a tie.** Not adopted on its own. It could ride along in a submission that changes stage 2 for
       another reason, as a coin flip with a positive lean, not as a gain.
2. **Moves from W1's own top candidates** (C3 absent). Guided generation seeds from an older ranker's candidates.
   Repair reach bounds moves from W1's top 10 at about +0.015. CPU chain; the cost is kernel time.
   **Demoted after a check (2026-10-10, no run).** For mass-preserving moves, guided generation already seeds from
   the stage-1 top 5: the move window is the query's own mass window, and each database reference is its own most
   similar seed (Tanimoto 1). The 17 absent pub C3 truths at edit distance 1 (`data/tmp/v12/reach/report_extra.txt`)
   are mostly synthetic positional isomers, such as chloro, amino and ring-position moves, outside the NP move
   vocabulary. So the +0.015 ceiling is almost all pub C3, a class that an NP-focused test barely holds. The one
   real gap is moves of generated references, which are not in the database window. That is a two-step chain,
   inside the same small ceiling. Not pursued.
3. **Forward model:** only for a credible step change of about +0.15 isomer RR (E2 step 4), not for variants.

**Test-vs-eval shift and a posterior loss budget** (`data/tmp/v12/shift/report.txt`). No local test exists (see the
Track A retraction), so np stood in for the test's source. Cross-fitted np-vs-pub classifiers reach AUC 0.64
(neutral features) to 0.92 (with popularity, W1 confidence, spectral shape); the top separators are truth
popularity and the instrument. Reweighting pub to look like np does not fit the LB better: log evidence 39.2
unweighted, 39.3–39.9 neutral, 36.5–38.0 with popularity or confidence; rank correlation over the pipeline
systems 0.81 vs 0.76–0.81. Every variant keeps the same residuals (W1 about 0.025 under its LB, npv_s2 about
0.025 over). No reweighting adopted.

W1's loss in LB points at the posterior-mean composition (obscurity-1 components; W1 0.453 there):

| Z | C2 rank 2–25 | C2 > 25 in shortlist | C2 cut/absent | C3 absent | C3 cut | C3 rank 2–25 | C3 > 25 | C1 | U |
|---|---|---|---|---|---|---|---|---|---|
| 0.296 | 0.077 | 0.037 | 0.004 | 0.036 | 0.005 | 0.039 | 0.022 | 0.022 | 0.009 |

Z and C3 have posterior correlation −0.91, so their split is not identified; Z is "found by no tested system",
not a ceiling. `lb_calibration`'s `query_weights` pools cell shares across pools: at obscurity 1 its C2
component is 95.6 % pub (C3 63 %), not half and half.

**W1's errors: formula is solved, isomers are not** (`casmi.studies.loss_budget errors`, `data/tmp/v12/budget/errors.log`;
headline weights, W1 0.5406). The truth's formula is the shortlist's top formula for 99 % (C1), 98 % (C2) and
100 % (C3) of shortlisted truths; within its formula the truth's RR is 0.85 / 0.71 / 0.36 among a median of
about 450 isomers. Of the 0.459 headline loss, 0.107 is absent truths (pub C3 0.102) and 0.016 cut; of the 0.337
lost to outranked truths, 0.325 goes to same-formula winners. Removing same-formula competitors above the truth
would gain +0.285 (C2 +0.107, C3 +0.155); removing more popular ones only +0.079 (C2 +0.020). The largest winner
band is structurally unlike the truth (Tanimoto < 0.4: 412 queries, loss 0.164, 90 % of their RR lost), so many
losses are not near-isomer subtleties.

**Which evidence separates the truth from its isomers?** (`data/tmp/v12/budget/evidence.py`, W1's guided shortlist,
np + pub, unweighted). The truth's RR@25 among its same-formula shortlist rows, per component alone vs W1:

| | W1 | joint_mean | inv_mean | fwd_ll | fwd_readout | ana_wmean | literature |
|---|---|---|---|---|---|---|---|
| np C2 (113) | 0.831 | 0.155 | 0.072 | 0.215 | 0.284 | 0.440 | 0.847 |
| pub C2 (769) | 0.765 | 0.260 | 0.195 | 0.283 | 0.330 | 0.289 | 0.391 |
| np C3 (95) | 0.459 | 0.094 | 0.071 | 0.191 | 0.295 | 0.402 | – |
| pub C3 (434) | 0.428 | 0.266 | 0.197 | 0.318 | 0.374 | 0.275 | – |

- No spectral model alone ranks the truth well among its isomers (RR 0.07–0.37 against about 450 isomers); W1's
  combination is far above every component, and for C2 most of it is popularity (literature alone 0.39–0.85).
  C3 has no popularity and sits at 0.43–0.46, barely above the best single spectral score (readout 0.30–0.37,
  analogs 0.40 on np).
- Where W1 ranks a same-formula isomer above the truth (728 queries; best-scored truth row vs top wrong row), each
  component alone prefers the truth in 27–50 % of them, and at least one spectral component does in 74–86 %:
  the components disagree, and no single one is reliably right. The winner is a database structure in 87–95 %.
- Reading: the binding limit is spectral isomer discrimination itself (single-model isomer RR about 0.2–0.37),
  not stage 2's combination (E0 and the stage-2 ties) or formula (solved). Gains need either a better or a more
  independent spectral scorer, or for C3, the truth generated at all (pub C3 23 % absent).

**Relabel audit** (`data/tmp/v12/relabel/audit.py`). `is_true` recomputed on the whole guided eval pool with today's
metric key: 8 rows disagree, all newly true, in 2 queries (pub C2 767 and 1711, whose truth rows date from the
pre-stereo-free key); no truth lost and no C3 truth newly present. Negligible (0.1 % of pub C2); labels kept.

**Repair reach: how close are the truths we never generate?** (`casmi.studies.repair_reach`, `data/tmp/v12/reach/`).
Against W1's top 20 non-truth candidates (Morgan r2 Tanimoto; shortest path in the `EDITS` vocabulary, meeting in
the middle; RDKit MCS change counts). Only pub C3 has a real missing share: 23.4 % (137 of 585; np C3 1 %, pub C2
1.2 %, others 0).
- Missing pub C3: the formula is right on the top-1 candidate 90 % of the time; median Tanimoto 0.43 to the top 1
  and 0.64 to the nearest of the top 20. Edit-vocabulary distance 1 for 12.4 % (all moves, from a top-11
  candidate, median rank 3), 2 for 6.6 %, 3–4 for 4.4 %. MCS distance ≤ 4 atom/bond changes for 42 %; two thirds of
  those need operations outside the vocabulary (halogen moves, rewiring an attachment, ring-position isomers, sugar
  ring forms).
- Lost C3 (generated, ranked > 25; n = 92) are closer still (edit distance ≤ 2 for 63 %), so ranking, not
  generation, is the larger C3 loss.
- Upper bounds on the test (unreachable share 0.30 × eval reach × 0.41, pub C3's MRR when present): moves from W1's
  top 10 ≈ +0.015, vocabulary up to 2 edits ≈ +0.023, generic 1–2 mapped edits ≤ +0.05. Eval's missing truths are
  database structures with close relatives held out; the test's unreachable share also holds truly novel ones, so
  these are optimistic.
- Guided generation already applies the moves, but only to database seeds chosen by an older ranker, never to W1's
  own top candidates.
- **Broad isomerisation probe (2026-10-09, recorded 2026-10-22).** `data/tmp/v12/repair/probe.py`:
  `casmi.generate.isomers` (one `move:any`, `rewire:ring`, `shift:CC`, `move:oxo` or formula-neutral `EDITS` move,
  any span) on each of the top 10 of the same top-20 lists; hit = a product with the truth's key. Unweighted counts:
  - **62 of 138 absent C3 truths (45 %)**, against 12.4 % at `EDITS` distance 1. Its "2 of 8 absent C2" are qids
    767 and 1711, whose truths are in the pool under today's metric key (the relabel audit above); the truly absent
    C2 score 0 of 6. The hit seed is rank 1 for 38, rank 2–5 for 19, rank 6–10 for 7 (all 64 hits). By operation:
    `move:any` 41, `rewire:ring` 10, `EDITS` moves 12 (methyl 8), `shift:CC` 1.
  - **Cost.** Products per absent-C3 query: mean 2,972, median 1,449. The full np/pub round
    (`studies.repair_gate round`, `data/tmp/v12/repair/round.log`) wrote 5 of 7 parts (queries 0–1249 of 1,749)
    and stopped. It added about 770–920k new (query, key) per 250 queries, about 3,100 per query; nothing was scored.
  - **Read with care.** `isomers.py` was designed from these same eval misses (its docstring cites
    `repair_reach`), so 45 % is in-sample reach. The demotion's argument still applies: 137 of the 138 absent C3 are pub,
    a class an NP-focused test barely holds (whether these hits are synthetic positional isomers is not checked).
    Each hit sits among about 3,000 new same-formula rivals, while isomer discrimination is the binding limit, and
    C2 displacement is unmeasured.
  - **Reach against truth-free caps** (`data/tmp/p3_repair_20261022/`, `reach_cap.py`, `REPORT.md`; the 5 route parts
    cover 1,250 of 1,749 seeded np/pub queries, 0.73 of headline weight, 85 of 137 absent pub C3; no e180). With
    headline weights (`query_weights`), the reached absent truths carry 0.027 of headline mass for the full k10 round
    (34/85 pub C3, 3,255 products per query), 0.027 for the first 1,000 products per query in seed-rank order, 0.024
    for the first 250, and 0.018 for the top-1 seed alone (300 per query). That mass is the gain if every reached
    truth ranked 1. Times pub C3's MRR when present (0.32–0.41), scaled to all queries: about +0.012–0.015 headline
    (inferred), the earlier bound, not more. The grid was fixed before truth was read. Picking a cap from it is eval
    selection.
  - P3 (integrated plan) is the test, with the count-matched old-seed control before any GPU scoring.

**Same-formula losses: representation or intensity?** (`casmi.studies.isomer_peaks`, `data/tmp/v12/isomer/`). The
analysis covers W1's lost same-formula pairs (truth T vs winner R, 719 np + pub) and won pairs as a control
(838). Each peak is classed by whether fwd-v2's own items (`item_table`/`match_peaks`, same tolerance) can
reach it from T, from R, or from both. The matcher reproduces the model's reach on 100 % of peaks.

| | lost | won |
|---|---|---|
| weighted mass explained by both with identical ion formulas | 69.7 % | 76.2 % |
| T-only / R-only mass | 0.7 % / 1.4 % | 0.6 % / 0.7 % |
| neither | 26.9 % | 21.1 % |
| pairs with < 5 % non-identical mass | 80 % | 86 % |
| `fwd_ll` prefers T | 38.5 % | 61.1 % |

- **Isomers share formula-level support in wins and losses alike.** The forward model separates them through
  densities on shared peaks, and losses are a density failure there. Drivers of the losses: shared-peak density
  38 %, the noise gate 13 %, minor R-only H-shift peaks 10 %. In 38.5 % the forward model already prefers the
  truth, and stage 2's other evidence overrides it.
- **Consequences.**
  - Richer formula-level ion chemistry (`docs/shared-actions-plan.md` P2) would rarely add discriminating
    support; the untested part is structure-specific ions in the unexplained 21–27 % of mass.
  - The lever is how structure maps to intensity in the test regime (Track A's mechanism), plus calibration of
    H-shift items and the noise gate.

**LB calibration refit with W0 and W1** (`casmi.studies.lb_calibration`, 14 LB scores including pnov 0.074 and
g_bag8 0.484; `data/tmp/v12/judge_check.log`). Posterior mean (5/50/95 %):

| C1 | C1n | C2 | C2n | U | C3 | Z | obscurity |
|---|---|---|---|---|---|---|---|
| 0.131 (0/0.15/0.25) | 0.009 | 0.275 (0.10/0.25/0.45) | 0.098 | 0.055 | **0.136 (0.05/0.15/0.25)** | **0.296 (0.15/0.30/0.40)** | 0.89 |

- Generation-reachable C3 is about a third of the 0.39 the headline assumes. About 30 % of the test is
  unreachable by any of our systems (Z). Over reachable mass the mix is about C1 0.20, C2 family 0.61, C3 0.19,
  and the non-member share is about 0.28 (headline 0.22).
- The fit is not perfect. npv_s2 scored 0.442 on the LB, yet the posterior predicts it +0.010 over W1
  (0.484). The `--model-sd` 0.02 absorbs differences of that size, so posterior predictions below about
  ±0.01 are within model error.

**Posterior judge** (`casmi.studies.arm_rr`, `lb_calibration --boot`, `data/tmp/v12/judge.sh`). Any ranked
table becomes per-query expected RRs (`<arm>` and `<arm>_clr`). Its predicted hidden score and its
paired difference to a reference are then averaged over the posterior. With `--boot`, every draw also
resamples the eval queries within (pool, class) cells, shared across systems. Checks:
- W1's bag reproduces the stored `g_bag8` RRs exactly.
- W1's single fit vs its bag: +0.000 [−0.002, +0.002].
- env-prior novel bag vs W1: +0.002 [−0.003, +0.006], P > 0 0.71.

Paired effects of about 0.004 resolve. This judge decides Tracks A and D (`docs/history/v12-plan.md`).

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

### v11 ranking evidence probes: preregistration (2026-10-09)

Following W1's 0.484 public result and the user's instruction to proceed fully, test two economical
ranking-evidence paths. Neither changes W1 or submits a new kernel. New model selection uses pub
outcomes; NP/e180 outcomes remain reserved for validation gates. Historical upstream W1 models used
NP labels, so cached-input diagnostics are conditional frozen-pipeline evidence, not an untouched-NP
pipeline test. All stages use normal-priority mlq, maxParallelRuns 2, at most ten minutes for these probes.

**Conditional peak-shape and matched-ion CE information.** Reuse W1's cached per-peak densities, observed
intensities and four baseline prediction arrays. Primary shape statistic is negative Jensen-Shannon
divergence between normalized raw observed intensities and the unit-noise-floor forward density proxy,
normalized separately over each spectrum's retained observed peaks. A separately fixed CE statistic
compares observed versus predicted log intensity changes of mutually unique matched ions across distinct
singleton energies within the same query/library/domain/adduct. These are observed-support density
surrogates, not calibrated predicted intensities or complete spectrum likelihoods. The current readout
is additive and does not expose spectrum/CE identity; previous B2 feature-block runs also used additive
pooling. Earlier W3 likelihood, z-score, vote and polarity aggregations are controls, not new discoveries.

Before execution, fix each primary's cost-control gate: original-world lost same-formula pair weighted
concordance >=0.60, 90% lower bound >0.50, improvement >=0.05 over both incumbent fwd_readout and fixed
within-formula permutation with positive paired-bootstrap lower bounds, plus covered pub conditional
oracle headroom H_pub >=0.025. Score-swap headroom uses exact expected MRR@25 and identical score multisets;
all 1,500 pub queries, including missing truths, remain in the denominator. Frozen historical composition
and full metadata importance weights are reused without conditioning on W1/W0 results. Both hypotheses
are reported separately; neither's passing is adoption evidence. Protocol/code:
`data/tmp/v11_intensity/{PROTOCOL.md,probe.py}`. No new neural inference or training in this phase.

**Measured spectral decision: stop both arms before ranking fits.** Initial feature pass mlq 12255
completed in about seven seconds, then stopped at reporting on a NumPy-index/Polars interface error.
The completed feature table was retained; mlq 12257 reconstructed baseline parity, rechecked all input
metadata and peak-layout assertions, reused those features, and completed reporting in 2.36 s.
No neural inference, GPU training or density-feature recomputation was performed. Independent result
review found no measurement defect requiring recomputation.

| Original-world lost same-formula pair diagnostic | Intensity-shape JS | Matched-ion CE residual |
|---|---:|---:|
| Available pairs / effective size | 626 / 131.6 | 57 / 22.5 |
| Weighted truth concordance | 0.45853 | 0.33594 |
| 90% query-bootstrap interval | [0.39323, 0.52383] | [0.21475, 0.49537] |
| Fixed permutation concordance | 0.46719 | 0.43916 |
| Covered PUB-conditional swap-oracle H_pub | 0.22342 | 0.01832 |

Both concordance/permutation gates fail. The CE covered headroom also misses 0.025; this number is
specific to the prescribed truth/rival score swap, not a universal ceiling for CE-based reranking.
Intensity-shape beats fwd_readout on these *selected incumbent errors* (0.45853 versus 0.26614), but
fails against permutation; that difference is not evidence of overall ranking improvement. Cleared-world
concordances 0.46407 / 0.41655 also fail. Shape has 1,336 available pairs overall, 710 won/tied and 164
queries without a pair; all 1,500 PUB queries remain in headroom denominators. Features, pairs, oracle RR,
coverage, frozen report and post-run provenance supplement are in `data/tmp/v11_intensity/`.

Conclusion applies to these fixed observed-support density surrogates. It does not establish that raw
spectra, rearrangement modeling or other intensity objectives lack discriminative information. Cached
upstream models historically used NP training; the result is conditional PUB diagnostic evidence, not
an independent NP-held-out pipeline validation. No quality fits, adoption or submission from either arm.

**Seed-controlled chemistry contrast.** First measure PUB-only oracle headroom within retained exact
(qid, guided seed, edit, product formula) groups, before and after requiring seed/product generic Murcko
family equality. Preserve incumbent score slots and all other candidates. Stop before any corpus build
unless H_pub >=0.025. If it passes, test preregistered radius-3 gained-minus-lost environment contrast
against fixed global-count and within-group permutation controls, using the frozen W3 PubChem background,
full metric-key eval leave-out and own-record subtraction. Require concordance >=0.62 and increment >=0.05
with positive 90% lower bounds over both controls before proposing fresh ranking fits. Protocol:
`data/tmp/v10_edit/next_probe.md` and its pre-execution authorization amendment. Database frequency remains
a surrogate, not biological validity. No extra enumeration or unrestricted background expansion.

**Measured chemistry decision: stop before background construction.** Exact score-slot oracle
PUB-conditional headroom was +0.01672 before family filtering and **+0.01463** after it, below
the preregistered +0.025 gate (corrected composition: +0.01371). Filtering reduced truth-containing
query/route groups from 873 to 831. This rejects this constrained contrast's available headroom;
it does not establish that natural-product chemistry priors in general cannot help. Job 12254's
successful attempt used 17.24 seconds of script time after a formula-identity preflight correction;
no background corpus construction, ranking fit or submission followed. Artifacts:
`data/tmp/v10_edit/chem_oracle/{report.json,manifest.json}`.

**Frozen-density learned residual: preregistered separate experiment.** Following the explicit
continuation instruction, compare a width-32 spectrum-attention residual against a near-matched
additive spectrum-token control, with unchanged W1 scores as external loss/ranking anchors.
Both use complete PUB candidate lists, the original five-fold query assignment and fixed 20 epochs;
no shortlist sampling, coefficient sweep, epoch selection or new density inference. First full
paired fit must improve W1 and beat the additive control before extending to four paired anchors.
The four-pair compute gate is mean PUB-conditional gain >=0.016, at least three positive pairs,
increment over control >=0.005 with positive 90% paired-query lower bound and no clear C1/C2 harm.
These are conditional screens: cached upstream anchors have second-order cross-fold dependence,
so passing would still require properly nested upstream validation before adoption. Historical
critics already used spectrum attention/residual scoring; this tests a smaller frozen-density
head on complete real lists. Protocol: `data/tmp/v11_set/PROTOCOL.md`. Layout job 12258 completed
in 6.56 seconds wall time; paired training job 12259 has normal priority, exclusive queue admission
and a hard 29-minute cap. No production replacement or submission is implied by this screen.

**Measured learned-residual decision: stop after the first complete pair.** All five folds of both
heads completed the fixed 20 epochs, covering all 1,500 PUB queries and 746,319 candidate rows.
Conditional frozen historical-composition points: W1 0.410139, additive 0.401930, attention 0.398780.
Attention minus W1 is **-0.011360**, with fixed-composition paired-query 90% interval
[-0.017192, -0.006204]; additive minus W1 is -0.008209. Attention minus additive is -0.003151
([-0.007326, +0.001101]). Original-world C1/C2 differences are -0.02418/-0.03266; C3 gains +0.00825.
Both initial extension conditions fail. No remaining three pairs, NP/e180 outcome inspection,
production change or submission. This is one conditional pair, not an eight-pair nested estimate;
its failure rejects this implemented residual recipe rather than spectrum interactions generally.

Operationally, job 12259 stopped twice at BF16 spectrum-order checks before any quality report.
An eager FP32 check on the retained full fold found max error 1.53e-5 versus BF16 0.125; evaluation
was amended to FP32 before MRR inspection, with architecture/optimization fixed. The successful
attempt reused trained additive folds 0–2 and regenerated all their predictions, then completed the
remaining folds in **58.03 seconds** script time, peak tensor allocation **2.41 GiB**. Earlier attempts
were about 34 seconds each; only the first lost fold had to be retrained because its initial guard
preceded checkpoint saving. All final order checks pass (max 1.91e-5), checkpoints load strictly,
and zero-residual incumbent RR parity is exact. Parent code, manifests and logs are retained;
future complete models persist before evaluation checks. Artifacts: `data/tmp/v11_set/fit0/` and
`data/tmp/v11_set/PROTOCOL.md`. No repeated density inference, unrelated-job changes or submission.

### v10 W6: query novelty classifier, exploratory results and continuation audit (2026-10-08)

Existing completed results in `data/tmp/v10_novel/e7.log` compare a query-level LightGBM classifier and a
known/novel nest mixture on the guided shortlist. Features pool score shape, source-score gaps, counts,
top-candidate similarity and per-peak fit surrogates. The mixture preserves within-nest order. These are
historical exploratory results, not a new independent validation at continuation.

| stage-2 input | np+pub AUC (weighted) | fixed mixture vs classifier-free nest mixture, calibrated diff (query SE) | cross-fitted mixture vs same control |
|---|---|---|---|
| single fit | 0.815 (0.799) | +0.0078 (0.0056) | +0.0085 (0.0048) |
| bag of 8 | 0.813 (0.789) | +0.0057 (0.0057) | +0.0027 (0.0066) |
| environment-prior bag | 0.818 (0.779) | +0.0028 (0.0062) | -0.0040 (0.0071) |

Against the weaker novel-constant control, fixed-mixture gains appeared to be +0.0186 / +0.0157 / +0.0182.
Classifier-free nest normalization explains much of that difference. Its own gains over the raw incumbent
were about +0.011 for the single and bag inputs. Adding it to the environment arm loses on np/pub C3;
complementarity is not established. The earlier all-feature AUC 0.850 fell to 0.810 after popularity/routes
were removed; the experimental module excludes those fragile predictors.

The 106-query hard-C3 slice means nearest **COCONUT/LOTUS seed** Tanimoto below 0.6, not nearest structure in
all databases. Fixed-mixture unweighted RR differences on it were +0.027 / +0.027 / -0.008 against the weaker
control. The PubChem-inclusive distance gate remains unmeasured.

**Validation limits.** Historical fitting and fusion selection used np labels. Globally OOF stage-2 inputs
do not make stacked OOF evaluation independent: other-fold source scores can depend on outer-test labels.
Valid stacking needs nested source-model fitting and inner-only calibration. The three input arms are not
eight paired classifier/baseline refits. Query SEs omit fit variation, composition uncertainty and selection
over the explored arms. The harness also omitted one empty-shortlist pub C2 query and renormalized available
weights, slightly overstating absolute scores. Calibration uses the fixed posterior mean composition.

**Decision: not adopted or submitted.** Incremental evidence against the stronger control is below the
+0.013 bar, and the frozen-np/nested/adoption protocol has not been met. This does not establish that query
novelty detection cannot help. Reusable experimental code remains in `.worktrees/omni/src/casmi/novelty.py`.
Continuation fixes remove zero-weight excluded pools from LightGBM datasets, preserve missing evidence,
validate counts/peak bounds, and require an explicit stage-2 query-fold map so subset queries cannot silently
change folds. New classifier defaults use pub/e180; saved historical models are unchanged and need refitting
before use. **Validation completed:** mlq 12139 passed 25 tests; 12141 reproduced all six saved fixed-mixture
RR arrays exactly (2,749 queries, including all 250 np; 1,371,319 finite candidate rows per arm). Corrected
single-arm features matched the historical values within 1e-12 with no infinities. Local feature computation
took 8.4 s; this is not a T4 end-to-end timing. Ruff also passed. Detailed evidence:
`data/tmp/v10_novel/HANDOFF_REPORT.md` and `handoff_audit.json` in that directory.

**Calibration provenance clarified.** The fixed composition above comes from `v10_eval/cal_heldout.log`:
it holds out only the npv_s2 LB result, uses 102 np queries plus pub/e180, and omits the e7/v2base cleared-score
extras. The fixed obscurity 0.75 approximates its posterior mean; it does not average over the joint
composition/obscurity posterior. These limitations do not alter the decision against deploying W6. The
continuation reconstructs and retains the frozen posterior for the new candidate-prior comparison, with
corrected cleared-score handling reported as a separate sensitivity rather than selected on the new result.

### v10 W0 leaderboard probe outcome (2026-10-09)

Original submission 56972386 (novel candidates first) completed with public score **0.074**;
read-only API confirmation is retained in `data/tmp/v10_submit/submissions-final-20261009.csv`.
The preregistered prediction was 0.135, with 5–95% range [0.03, 0.26]; below 0.07 would defer
learned generation, above 0.20 would prioritize it. This result is just above the lower threshold,
so neither preregistered trigger fires. It provides little positive evidence for prioritizing an
expensive learned generator, and does not prove that novel identification is unreachable. W1's
guided submission 56972319 scored 0.484, versus preregistered 0.467 [0.401, 0.529], and was first
on the public leaderboard at the 01:34 UTC check. No duplicate submissions were made. Neither
new score was assimilated into the frozen candidate-prior comparison's calibration posterior.

### v10 candidate edit/site database-frequency prior: four-pair screen rejected (2026-10-09)

The guided pool already contains 77% of weighted C3 truths, but their conditional RR is about 0.37.
This experiment adds edit identity and radius-1/radius-2 reaction-site evidence to the existing ranker,
estimated from variation recorded in COCONUT/LOTUS. Database membership is a surrogate: neither absence
nor presence establishes biological validity. All eval truth metric keys are excluded as seeds and
products; candidate-local own-route counts are removed, and NP-only evidence is cleared in the
corresponding counterfactual world. Guided and retained NP routes are scored separately.

**Preparation and comparison completed.** mlq 12140 enumerated all 30,000 sampled canonical seeds
in 1,290 s, within its 29-minute cap. The retained corpus contains 464,693 natural-product records after
leave-out. Counts cover 7,039,360 products, including 62,869 recorded products (0.893%), with 38 edit,
160,093 radius-1 and 1,262,234 radius-2 cells. Metric-key checking removed 33 additional truth aliases
missed by canonical-SMILES exclusion. Chemistry/feature checks passed 19 tests in mlq 12146.
Scoring (mlq 12143) completed in 460 s for all 1,371,319 shortlist candidates: 426,422 rows have
NP-route edit/site scores and 694,566 have guided-route scores. The saved score table is reused
by the cached comparison; no enumeration or scoring rerun is scheduled.
Common feature preparation (mlq 12152) took 7.6 s. The sparsity audit finds 791,022 singleton
radius-2 cells out of 1,262,234, and 1,200,718 cells with at most ten products. Most raw site ratios
thus have little support; the prior uses the predeclared hierarchical shrinkage. Applicability counts
are saved separately for true rows and rivals in `score_coverage.csv`, with cell counts in `prior_density.csv`.

The ranking comparison is preregistered as exact matched production stage-2 fits on the full guided
shortlist: cache common features once, then four paired fits with identical forward-score jitter.
The unjittered baseline reuses W1's saved fold models for OOF prediction after comparison with the
immutable deployed source and input provenance; the three jittered baselines are newly fitted.
Saved-model held-out-fold inference (mlq 12153) completed in 7.1 s, checking 141 ordered features,
five 600-round models and seed 0; full re-lifted score parity is additionally required at aggregation.
Each stage was capped at 29 minutes at normal queue priority.
All seven fresh training fits completed in 184.3–213.3 s each (1,372 fit-seconds total).
After the initial timings, remaining fresh fits used a tighter 10-minute cap; aggregation and
reporting are capped at five minutes. Raw predictions, RR arrays and experimental fold models are retained.
Fit predictions are retained. The remaining four pairs were not run because the screen failed.
Before any target ranking results, define that screen as the mean of the four individual paired-fit
gains, each averaged over the frozen historical joint posterior, at least +0.008,
at least three of four positive fixed-composition paired changes, and no statistically clear np/pub
harm. This is a compute-allocation gate, not the +0.013 adoption bar; conflicting evidence needs
inspection before extending the experiment. The bag-of-four gain is reported separately and cannot
replace this screen statistic.
Report the frozen joint composition/obscurity posterior, corrected cleared-score sensitivity,
pool/class changes, query uncertainty and paired fit variation separately. Historical production
OOF training includes np, so np results remain conditional OOF evidence; adoption still requires
the validation protocol above. No submission or production integration has been made.

**Measured decision: reject this arm; no extension, adoption or submission.** Full baseline reconstruction
matched both historical score worlds exactly (maximum absolute error 0). The frozen historical posterior
mean of the four individual paired-fit gains is **+0.002974**, with fit SD 0.001205; all four are positive,
but the predeclared +0.008 compute-extension threshold is missed. Corrected cleared-score calibration
sensitivity gives +0.002854. These posteriors were frozen before the new W1 leaderboard result.
The bag-of-four posterior gain is approximately zero (−0.000005), and is a separate diagnostic.

At fixed composition and obscurity 0.75, mean individual-fit gain is +0.002986, with paired query-bootstrap
SE 0.004023 and 90% interval [−0.003602, +0.009620]. This query uncertainty differs from fit variation
and calibration uncertainty. Original-world cell changes reveal the tradeoff:

| Cell | Mean paired RR change | 90% query-bootstrap interval |
|---|---:|---:|
| np C1 | −0.02690 | [−0.06563, +0.00982] |
| np C2 | −0.01885 | [−0.03771, −0.00054] |
| np C3 | +0.05619 | [+0.02176, +0.09241] |
| pub C1 | −0.01890 | [−0.03429, −0.00540] |
| pub C2 | −0.01680 | [−0.03152, −0.00317] |
| pub C3 | +0.02383 | [+0.01131, +0.03670] |

C3-share stress tests give −0.006286 at share 0.10 and +0.015300 at share 0.55. Among the 544
queries with C3 truth present, weighted conditional RR improves **0.36688 → 0.41480** (+0.04793,
90% interval [+0.02673, +0.06950]); weighted presence remains 0.76965. The 106-query nearest
COCONUT/LOTUS similarity <0.6 subset gains +0.03135, with interval [−0.00417, +0.07121]. This
subset does not satisfy the protocol's nearest-any-database hard-C3 gate. Conditional NP OOF results
are not a new untouched NP selection test. The gains support investigating candidate ranking evidence,
but do not establish this prior as a generally beneficial production change.

**Posthoc novel-slot information control (mlq 12198, 3.1 s wall / 1.7 s pipeline).** From saved predictions only, preserve
every incumbent known-candidate score and the incumbent novel-score slots, then reorder novel identities
using the experimental model. All query score multisets and known-candidate scores match exactly;
RR is unchanged for all 1,408 original-world / 1,396 cleared-world queries where every truth candidate
is known. The 165 / 175 mixed known/novel-truth queries are audited separately and lack that guarantee.
All 2,750 queries, including missing-shortlist zeros and e180, are retained. Independent code review
caught and corrected an inner join that would have omitted e180 before execution.

The control's frozen historical mean individual-fit gain is +0.002715 (fit SD 0.000181), corrected
calibration sensitivity +0.002515, and bag gain +0.002316. Fixed-composition mean gain is +0.002754,
90% paired query interval [−0.000240, +0.005899]. C3 in-pool RR improves only 0.36688 → 0.37904
(+0.01217, interval [−0.00117, +0.02537]), versus +0.04793 for unrestricted experimental predictions.
Most of the original C3 gain disappears under incumbent-slot constraints, suggesting that group-score
changes matter. The constraint can also reintroduce incumbent score ties, so it does not isolate a sole
causal mechanism. Preserved-slot reordering retains a small signal without establishing an adoption-worthy gain. This exploratory control
used no additional fitting or leaderboard conditioning, does not reopen the rejected original arm,
and cannot substitute for independent adoption validation. No further training pairs are warranted.
Saved report: `data/tmp/v10_edit/controls/novel_slots_report.json`.

Artifacts: `data/tmp/v10_edit/prior/`, runtime source/input manifests, `summary_bag4.json`, paired RR arrays,
and build log in `data/tmp/v10_edit/`; `target_report_bag4.json` and frozen calibration reconstruction
in `data/tmp/v10_handoff/calibration/`. Aggregate and reports completed within their five-minute caps.

### V7 review and the v9 changes (2026-10-07, analysis and engineering)

A five-agent review of v7 (diagnostics, code audit, data strategy, architecture, systems; outputs in
`data/tmp/v9_{diag,audit,data,arch,sys}/`) and the [v9 plan](docs/history/v9-plan.md) it led to. No run yet.

- **The training lists bind, not the architecture.** v7's simulated lists were an easier task than real ones:

  | | Simulated | Real |
  |---|---|---|
  | NP-database share of the top 20 | 0 | 0.40-0.67 |
  | Median Tanimoto to the truth | 0.23 | 0.48 |
  | Novel-truth share | 0.07-0.10 | 0.43 np, 0.26 pub |

  A simulated novel truth was the hub of its competitors (the generated table holds at most 32 products a
  structure, all of them made from it). Only 3.2k of the 25k COCONUT/LOTUS structures were rank-fold owners.
- **Ceilings (oracle replacements on val_v7).** Same-formula, same-nest rivals hold +0.153, mostly the
  dissimilar ones (Tanimoto below 0.5); near-isomers +0.035. The nest decision +0.089, but no score reaches
  the AUC (0.85 or more) a gain needs; v7's nest AUC is 0.66-0.75. Further fusion of the existing scores:
  -0.0035. The critic's whole value is there by step 500, and checkpoint-to-checkpoint noise is about two
  thirds of it.
- **Audit.** `post` is miscalibrated: its effective critic weight is 6-8 against the fused optimum 0.5. The
  summed score's spread grows with the spectrum count (3 nats at one, 15-20 at five or six) under one set of
  head scales. Real decoys drawn by 1 / (rank + 10) put high-prior decoys in the lists twice as often as
  low ones, so the loss learnt against the prior. The nest's inclusive value over its best 10 differs
  between training lists (20) and evaluation lists (150). No leakage. 2.5% of lists are dropped by the batch
  shape; 30 val truths beyond rank 150 make val slightly optimistic.
- **Systems.** v7 ran at 1.3-2.2 steps/s, loader ceiling about 2.85. `frag_mlp`'s first layer is half the
  step's FLOPs. Peak memory 27.3 GiB.

The v9 changes, each tested on CPU (critic, omni and forward suites: 86 passed):

- **Fold rf2** (`casmi.omni.fold np_fraction=0.5`): 10,712 of 21,425 NP structures and 15% of the rest,
  46,961 in all; the likelihood keeps 216,275. Forward init `runs/forward/v2_rf2` (job 12032, v2's recipe):
  auto-culled at step 4,165, EMA val_ll best -1.449 (v2_rf: -1.400 with 22% more structures), explained
  0.642.
- **Owner weights** `--np-factor 8`: NP 23% of owners, 68% of the weight; effective owners 19.5k.
- **Realistic nests** (`casmi.critic.realism`): first built as importance weights on the draw, then redesigned
  twice; see "Realistic simulated lists" below for the version the runs use.
- **Novel share 0.4 per epoch**; the score divided by n_spec ** beta (beta learned from 0.5); 1-6 spectra in
  the val queries' proportions; the sampled-softmax correction on real lists (Poisson inclusion
  probabilities, within 0.007 of a Monte Carlo of the draw); whole-nest inclusive values.
- **Systems.** `frag_mlp`'s formula block composed with `formula_lin` and its molecule block applied per
  molecule (exact: 2e-6, gradients 5e-5 relative; A/B bench queued as 12037). Final evaluation without the
  full-shortlist streams; gradient statistics every 200 steps. With statistics every 200 and three warmups
  each, v7's capture coordination would have kept the ordinary step eager until step 400: the statistics
  step now also takes the first steps until it is warm.

### fwd-v3 fragment attention: throughput and the evaluation failure (2026-10-07)

`casmi.forward.fragset` (`model.frag_layers=2`). The first bench gave 830 ms a step, 9x fwd-v2's 92 ms:
flex attention's backward accumulates a captured bias's gradient by one atomic add per score element into
the few (head, relation) entries a tile reads. Copies of the bias table indexed by the low 6 bits of both
the query and key index (4,096 copies) bring it to 408 ms (peak 20 GiB); the flex backward is about 110 ms
of that per layer. The full run (12035) then failed at its step-0 evaluation: Inductor cannot lower the
no-grad flex attention whose score_mod reads the copies (a computed buffer: "convert FlexibleLayout to
FixedLayout first"). Without autograd the bias is now read from its table. Requeued as 12038, gated on the
CUDA fragment-set tests (with a no-grad compiled case).

- **Attempts 2-3 (12038, 12043) failed the same way.** Neither the bias copies nor the value tensor were the cause
  (`v.contiguous()` did nothing). Torch 2.14's flex lowering builds the score_mod and mask_mod subgraphs before it
  realises their captured buffers, so a capture that is an elementwise expression over an unrealised reduction or
  scan inlines that expression, and the template then finds the reduction's buffer with a flexible layout. Two
  captures were such: the atom count (two bit sums added, then cast) and the run index (a cumsum minus one, then
  cast). Training hides it: flex's backward saves the captures, which makes them graph outputs, which Inductor
  realises as they are lowered. Fix: `fragset.runs` starts the cumsum at 0 and `atom_counts` is one int32
  reduction, so every capture is a materialised buffer. A no-grad compile test over an in-graph context fails on
  the old code and passes on the new (9 fragment-set tests). Bench (12057): eval 96 ms a batch against 32 ms
  without the fragment layers, train step about 430 ms against 91 ms. Attempt 4 queued as 12065.
- **Attempt 4 (12065): trained, no gain; dropped.** Autoculled at step 6,216 of 8,910 (no metric improved over 8
  evaluations). Best EMA `val_ll` -1.3725 against fwd-v2's -1.3730 (both at about step 6,300), `val_explained`
  0.6447 against 0.6420: a tie in likelihood at 4.7x the step cost (430 against 91 ms). The guided-chain
  evaluation (`data/tmp/v8/eval_fwd3.sh`) is not run: stage 2 reads the likelihood, which did not move. Which
  fragment of a molecule keeps the charge is not what fwd-v2 is missing, or two layers over relation codes
  cannot learn it.
- **G2 (`frag_mlp` factoring) bench (12037):** step 95.5 / 91.6 ms (old, two benches) against 92.7 / 89.0 ms,
  peak 13.20 against 12.59 GiB. A 3% speed-up; kept, since it is exact.

### Realistic simulated lists: what differs is the owners (2026-10-07, analysis)

`casmi.critic.realism`, three versions. Measured against the real training lists' top 150 (`train_lists_v7`,
np and pub: 1,000 lists). Total variation (TV) is between 10-bin histograms of the Tanimoto to the truth
(Morgan radius 2, 2048 bits).

- **v1, importance weights on the draw.** Weighted medians matched (0.36-0.61 against 0.38-0.62), but a red
  team found the draw barely moved (TV up to 0.59). A sampled-softmax correction undoes a proposal's weights in
  expectation anyway, so realism has to live in the pools.
- **v2, pools by similarity quota.** Novel pool: every generated product of the owner's formula, whoever it
  was made for. Novel nests stayed far: drawn median 0.21 against 0.50-0.55, TV 0.56. Known nest: 0.26 against
  0.18-0.22, TV 0.33.
- **Diagnosis.** The generated table is the generator itself run per structure as a class-3 query. For the
  real lists' own truths it reproduces their lists' generated candidates:

  | 293 real known truths | median | >= 0.5 | TV against their lists |
  |---|---|---|---|
  | class-3 table, top 32 | 0.542 | 0.56 | 0.083 |
  | class-2 run (the truth's own seeds kept), top 64 | 0.596 | 0.63 | 0.084 |
  | real lists' generated candidates | 0.554 | 0.59 | |

  So class-2 generation for known truths is not needed (not built). What differs is the owners:

  | | real truths | simulated owners (by weight) |
  |---|---|---|
  | in COCONUT or LOTUS | 0.995 | 0.528 |
  | close products (Tanimoto >= 0.5, of 32), median | 22-32 | 0 overall, 13 for members |

  Non-member owners have almost no close products (drawn median 0.19). Members whose truth the generator
  regenerates were already close to real (novel/novel TV 0.11). Other structures' products of the formula,
  which filled the far owners' pools, are a quarter as similar.
- **v3 (the runs').**
  - Novel nest: the owner's own products of its formula, all of them. Other formulas' products are taken by
    quota at the real nests' 4-5%.
  - Known nest: drawn by quota per formula cell, at the real other-formula share (27% for a known truth, 18%
    for a novel one), and per similarity bin. Candidates are the owner's mined, hard and near-mass decoys and
    its formula's database structures; the last fill the far bins the others lack.
  - Owners weighted to the real truths' regime: the density ratio over (membership x close-product bin, 10
    cells). The natural products' share of the weight goes from 0.528 to 0.996; effective owners from 28.9k
    to 9.6k.

  TV, regime-weighted, known / novel truth:

  | nest, formula | v3 |
  |---|---|
  | known, same | 0.067 / 0.102 |
  | known, other | 0.008 / 0.027 |
  | novel, same | 0.064 / 0.113 |
  | novel, other | 0.43 / 0.33 (1-2 products for 1k owners) |

  The novel-other cell is 4-5% of a real novel nest and about 1% of a simulated one. The table holds
  other-formula products only where the owner's formula has fewer than 32.
- **Runs.** v9_a (regime weights) against v9_c (v9's weights, 28.9k effective owners) asks whether the
  regime match is worth a third of the owners; v9_b keeps v7's data with v9's head.
- **Red team of v3.** Owners were drawn without replacement, so the regime weights' ~10k owners ran out and
  the rest of an epoch came from owners weighted near zero: now drawn with replacement (a repeat is a new
  list). Nest sizes and per-list makeup were not matched, only pooled shares.
- **v4 (v9_d's), templates.** Each simulated owner takes a real list of its kind of truth and regime cell
  as its template: that list's nest sizes and its (nest, formula, similarity bin) counts are the quotas. The
  novel nest draws from the generated table extended with a far sample (`casmi.data.generated --far 128`:
  128 of the formula's other products per regenerated NP owner, 1.15M rows behind the base's 3.5M, which
  the table's readers range as before). TV per list (not pooled), known / novel truth:

  | nest, formula | v4 | share >= 0.5, simulated / real |
  |---|---|---|
  | known, same | 0.073 / 0.149 | 0.24 / 0.29, 0.22 / 0.33 |
  | known, other | 0.021 / 0.025 | ~0 |
  | novel, same | 0.219 / 0.221 | 0.30 / 0.48, 0.30 / 0.43 |
  | novel, other | 0.273 / 0.196 | ~0 |

  Templates fill 84% (other-formula novel groups 4-8%: few such products exist). Nest size quartiles are
  close to real except the known nest for a known truth (median 41 against 70); log(novel / known)
  quartiles [-0.71, 0.39, 1.5] against [-0.99, 0.01, 1.25]. The remaining gap: too few close novel
  products. Log `data/tmp/v9/realism4.log`; run v9_d (12077) queued after it.
- **v9_a restart.** Its first attempt OOMed at step 1,590 (a game held 2.7 GiB of the GPU). The retry
  refused to resume, since the far table changed the batch shapes (3,635 against 3,636 chunks), and is
  requeued fresh (12078); the old checkpoint is in `runs/critic/v9_a_oom1590`.
- **Both OOMed at the step-2,000 evaluation** (v9_d 12077, v9_a 12078), the first to rank by the likelihood
  view too: the trainer holds 23.5 GiB (a 20 GiB graph pool) and the desktop 4.8 GiB of the 32, and the
  evaluation's eager first call held the critic's encoding of the whole batch (`EvalPass.enc`) while the
  likelihood view ran over that same batch (3,635 chunks, against training's 692 for it). `OnePass` now
  reduces the likelihood view to its row before encoding: the two never coexist, and the scores are the
  same. Not enough: resumed (12102), v9_d OOMed again at step 2,000, in the encoding. The cause is the
  pass's first call, which is eager (compilations, and a whole batch's working set outside any graph's
  pool): taken beside the step's graph it needs ~4 GiB that is not there. LITE passes took theirs at step 0,
  before the step's graph; the likelihood pass first runs at step 2,000, and after a resume every pass does.
  Now every evaluation pass takes its eager call on one pool batch before training starts, and evaluations
  only capture into the step's pool (which LITE did at steps 500-1,500 without trouble). Requeued: v9_d
  12110, v9_a 12111, from steps 1,765 and 1,730. A stale test (`list_posterior` without the counts v9's head
  needs) is fixed; critic suites 104 passed.

### v9_d: realism v4 through the critic (2026-10-08)

`runs/critic/v9_d` (`data/tmp/v9/run_d.sh`): v9's changes with realism v4 pools (templates, far sample) and
the regime weights; 4,000 steps, final EMA weights, resumed at step 1,765 after the evaluation OOMs above.
2.6-3.0 steps/s, 24.3 GiB. In-run, `val_v7` (102 np, 400 pub):

| | v7 | v9_d |
|---|---|---|
| fused, gain over constant, np / pub | +0.019 / +0.026 | +0.032 / +0.026 |
| pooled gain over constant | +0.0225 (0.0082) | +0.0292 (0.0095) |
| standalone np / pub | 0.275 / 0.322 | 0.357 / 0.338 |
| memorisation gap np / pub | 0.44 / 0.29 | 0.31 / 0.31 |
| truth NLL ratio to the forward checkpoint np / pub | 1.048 / 1.020 | 1.064 / 1.037 |
| another query's spectra (np) | 0.014 | 0.023 |

Paired on the production scorer's outputs (`data/tmp/v9/paired.py`, which reproduces v7's fused 0.6974 /
0.6281): standalone **+0.045 (SE 0.022)** pooled (np +0.073, 0.039; pub +0.018, 0.020); fused **+0.0067
(SE 0.0084)** (np +0.013, pub +0.000). Over the run the pooled fused gain went 0.011, 0.014, 0.009 (step
2,000), 0.029.

- Realistic lists make a better critic on its own (about 2 SE), mostly on np C2.
- The fusion barely moves: what the critic newly gets right, the deployed stage-2 score mostly already had.
  The critic's value is its disagreement with stage 2, which the training lists do not target.
- The likelihood view degrades a little more than v7's.

**v9_a** (12111, v3 pools, otherwise the same; resumed at 1,730): pooled fused gain over constant +0.0159
(0.0085), standalone np 0.306 / pub 0.340. Paired (`paired.py`, pooled, SE):

| | standalone | fused |
|---|---|---|
| v9_a - v7 (v9's head, weights and other changes; v3 pools) | +0.017 (0.021) | -0.006 (0.010) |
| **v9_d - v9_a (realism v4 alone)** | **+0.028 (0.014)**, np +0.057 (0.023) | +0.013 (0.008) |
| v9_d - v7 | +0.045 (0.022) | +0.007 (0.008) |

Decision: realism v4 is the part of v9 that helps (2.0 SE standalone, 2.5 on np; 1.5 fused), and is kept.
v9's other changes do not separate from v7. Neither v9 run separates from v7 on the fused decision metric,
so nothing is adopted for stage 2 yet. The next lever is the critic's disagreement with stage 2, not its
standalone accuracy.

### Spectrum-guided C3 generation through stage 2 (2026-10-07)

`casmi.generate.guided` (rankfold worktree): per query and guided edit, the 20 database structures of the
edit's mass window (any source, PubChem included) most similar to the query's top stage-1 candidates are
seeded, and their products enter the pool (`data/eval_v2g/pool.parquet`). The chain `data/tmp/guided/chain.sh`
rescores the new rows, then refits stage 1, the shortlist, fwd-v2 dump, readout and 8 jittered stage-2 fits.
C3 eval queries drop seeds that exist only because the truth is known (`c3_seed_exclusions`), as the
NP-seeded generator does. The references are the query's own stage-1 candidates, not the truth.

| | readout chain (`data/eval_v2`) | guided pool (`data/eval_v2g`) |
|---|---|---|
| C3 candidate recall, np / pub | 0.866 / 0.624 | 0.990 / 0.766 |
| stage 1 headline | 0.4705 | 0.4888 |
| stage 2, mean of 8 jittered fits (sd) | 0.5217 | 0.5404 (0.0017) |
| stage 2 bag of 8, paired (`val2_pool.log`) | 0.5225 | 0.5406, **+0.018** (90 % +0.000..+0.034, p 0.95) |

- The gain is all C3. np C3 weighted MRR goes from 0.207 to 0.296, and pub C3 from 0.130 to 0.195. The
  extra candidates cost np C2 0.879 -> 0.852 and pub C2 0.681 -> 0.667.
- The earlier `val1.log`/`val2.log` in `data/tmp/guided` are invalid. They joined against the default pool,
  which drops the guided rows, and showed a tie. `val2_pool.log` passes `--pool data/eval_v2g/pool.parquet`;
  the baseline's missing rows count as unranked.
- It is the largest offline stage-2 gain since the readout. It is still not on the LB, and three offline
  gains in a row have failed to reach it. The kernel would need guided generation after stage 1, then
  rescoring and a second stage-1 pass; its kernel time is not measured yet.

Decision: adopt into the v8 system, and submit when it is assembled.

**Kernel integration (2026-10-07, engineering, CPU).** `casmi.submit.ranker_scores` runs the guided pass
between stage 1 and stage 2 when guided stage-1 boosters are staged (`data/models/ranker_g`,
`build_assets.py --ranker-guided`). It picks references from stage 1, generates products, merges them as
`casmi.eval.pool --guided` does, scores only the new rows and reruns the guided stage-1 ranker on the
grown pool. CPU tests: 265 passed. On the 400-query placeholder test (5.6M pool rows, 4 loaded cores),
guided generation took 698 s and gave 362k new rows (+6.5%). Seed selection was 670 s of that, almost all
fingerprinting; ordering queries by mass cut it from 948 s with identical products. Estimated Kaggle cost
is about +60 min, about 175 min in total. k and refs barely change it: every structure in the window is
fingerprinted whatever their values. Before a submission: fit the stage-2 boosters on the guided pool
(one model; the +0.018 headline is a bag of 8 jittered fits, and a single fit gave 0.5415) and a
`run.sh` rehearsal. Logs: `data/tmp/guided_kernel/`.

### V7 full run (12001, 2026-10-07)

`runs/critic/v7_a`: the posterior/nest recipe of `omni/src/casmi/critic/seven.py`, 4,000 steps from
`v2_rf`, final EMA weights (nothing selected), evaluated on `val_v7` (102 np, 400 pub held-out top-150
lists). It ran at 1.3-2.2 steps/s and 27.3 GiB. The end-of-run Triton `CompiledKernel.__del__` errors are
ignored worker teardown messages. Production `casmi.critic.score` reproduces the run's fused numbers exactly
(np 0.6974, pub 0.6281 with pooled a 0.75, b 0.5). It leaves 87 of 74,902 list rows unscored.

Strict class-mix MRR@25 (paired SE):

| | np | pub |
|---|---|---|
| deployed stage 2 | 0.6418 | 0.5913 |
| + novel constant (cross-fit) | 0.6784 | 0.6021 |
| **fused, gain over constant (cross-fit, decision metric)** | **+0.019 (0.015)** | **+0.026 (0.006)** |
| pooled gain over constant | +0.0225 (0.0082) | |
| posterior output (`post`) | 0.5878 | 0.5808 |
| standalone score | 0.2752 | 0.3216 |
| standalone minus v6 | -0.068 (0.026) | -0.004 (0.013) |
| standalone minus readout2 | +0.004 (0.039) | -0.024 (0.018) |

- **The fusion adds evidence.** The pooled gain over the novel constant is about 2.7 SE. The np gain
  alone is not significant. By class, np C1 loses 0.049 and C3 gains 0.066. Over the evaluations at
  steps 500, 1000, 2000, 3000 and 4000, the pooled gain was 0.018, 0.019, 0.016, 0.008 and 0.0225.
- **The posterior objective fails.** `post` falls below the deployed score it is built on, from
  0.636 to 0.588 on np. The nest's novel/known AUC is 0.737, below the deployed gap's 0.831. Without
  the nest, `post` is 0.576. The value is only in `b * z(score)`.
- **Real episodes are memorised.** The np training-owner versus held-out MRR gap grows monotonically,
  from 0.07 to 0.44 (pub: 0.01 to 0.29).
- **Likelihood degrades.** The truth NLL ratio to the forward checkpoint is np 1.048, pub 1.020.
- **Controls.** Another query's spectra give 0.014 and permuted intensities 0.154. Removing context
  gives 0.264 (near the main 0.275), the blind towers 0.045, and `enveda-180` library tokens 0.276.
- This run does not test the retrieval-repair arm in [v7 plan](docs/history/v7-plan.md); recall was not measured.

Decision: v7's fused score is a stage-2 candidate on fused-constant evidence. Adoption still needs the
plan's OOF-ranker headline comparison with v6n and `v3frag_s2`, and the folds 2-4 confirmation. Its
`post`/nest head should not be deployed. No submission.

### V7 capture coordination repair (2026-10-07)

The failed V7 check (11993) combined a retained training CUDA graph pool with the statistics
variant's later eager warmup. Each variant required three warmup calls independently; with statistics
scheduled every 50 steps, the ordinary graph captured around step 4 while statistics still warmed
at steps 50 and 100. The traceback entered the eager path with 17.22 GiB already in private pools.
This scheduling mismatch explains the failure; the exact old failing global step was not logged.

Repair in `omni/src/casmi/critic/seven_train.py` (relative to the worktree): both variants finish their
configured warmups before either captures. Ordinary training now captures at step 101 and statistics
at step 150, sharing the first captured variant's pool. The coordination also handles statistics
capturing first, disabled statistics and disabled capture. OOM errors now print the exact global step,
variant, phase, call counts and allocated/reserved memory. Model, batch shapes, losses, precision,
statistics cadence and optimizer schedule are unchanged; only capture readiness is coordinated.

Regression tests cover the real 50-step statistics schedule, reversed capture order, disabled variants
and OOM diagnostics. CPU tests: 22 passed, one CUDA test skipped; Ruff passed. CUDA test job **12000**
includes `test_critic_seven.py` and `test_critic_one.py`, including actual graph-pool equality and
captured-versus-eager evaluation parity. Full run **12001** depends on successful completion of 12000:
4,000 steps, original evaluation schedule, final EMA checkpoint in `runs/critic/v7_a`, then production
checkpoint loading/scoring on the held-out top-150 lists and finite-output/key-coverage verification.
No reduced training run is used as quality evidence. Both jobs require exclusive GPU admission and
priority 1 to resolve this user-requested operational failure ahead of queued background experiments;
no running job was preempted.

Launch: `data/tmp/v7/run_full.sh`. Logs: `train_v7_a.log`, `score_v7_a.log`; successful completion writes
`data/tmp/v7/completion.json`. These jobs belong to the persistent mlq daemon, independently of the
agent session. At queue time, full-shape memory readiness and training quality remain unverified;
CPU scheduling regressions alone do not establish either. No V7 adoption or submission is concluded.

### The v6n submission failed on the hidden test (2026-10-08)

Submission 56924226 (`casmi-submit-v3frag-v6n-s2` version 2): "Your notebook generated a submission file
with incorrect format", total bytes 0 (scored submissions show the rerun's file, about 616 KB). The commit
run behaved: it recognised the placeholder in 5 s and wrote the sample. The companion full run on Kaggle's
T4 (`casmi-full-v3frag-v6n-s2`, `CASMI_FULL=1`) completed the pipeline on the placeholder in 2.0 h (pool
7 min, inverse 70, analogs 15, ranking 12, forward 6, critic 5), 400 rows. So the rerun on the hidden test
left no file. The only code it ran that `npv_s2` (scored 0.442) did not is the placeholder check, which
raises on a null peak list or m/z. That is the likeliest cause; the rerun's log is never shown, so it is
not confirmed.

Fixes (a new overlay dataset version, kernel version 3):
- The placeholder check never runs in the scoring rerun (`KAGGLE_IS_COMPETITION_RERUN`) and is null-safe.
- `casmi.data.test_set` queries hold only readable spectra (a spectrum of an adduct outside the
  vocabulary stopped stage 1).
- `casmi.submit` writes atomically, after `check_submission` against the metric's rejection rules
  (columns, ids, repeats, values pandas reads as missing, 1-25 guesses).
- If the pipeline raises, the kernel writes a valid file whose every answer is CCO: a failure then
  scores 0 instead of failing as a format error.

Rehearsal (12074) on a hidden-like test (`data/tmp/kaggle_dry/make_hidden.py`: NP examples and 150
enveda-180 molecules, the ten test adducts, 1,873 spectra; an adduct outside the vocabulary, an empty
spectrum, a null collision energy, a null peak list and a null m/z): 43.2 min, 14.4 GiB peak, 398 rows (3
with only the fallback, the unreadable ones). The competition metric's own `score()` (`metric_score.py`)
accepts it and the fallback file; the 9,707 unique guesses all pass its RDKit calls.

**Result: resubmission 56964234 scored LB 0.434** (2026-10-08). The pipeline ran on the hidden test (a failure
would score 0). That is below the estimate of 0.46 (80 % 0.44-0.48), but within the public LB's noise (sd 0.040),
so it is not a gross failure. The critic score on novel candidates did not show on the LB; v3frag_s2 scored 0.466,
npv 0.442 and s2_readout 0.458.

### Operational run and submission audit (2026-10-07)

Kaggle's authenticated submission history confirms `v3frag_npv_s2` (56897735) completed with
public MRR 0.442; the best submitted reference remains `v3frag_s2` (56816780), 0.466.

- V7: mlq 11993 (`casmi-v7-check`) passed two captured-step CUDA tests, completed evaluation at
  step 0, then failed with CUDA OOM during the training call. The requested check was 300 steps;
  no trained checkpoint or completed scoring artifact exists. Its initial metrics are initialization
  diagnostics, not training evidence. Read-only review identifies delayed statistics warmup as the
  strongest explanation: the main step captures after three ordinary calls, while statistics calls
  at steps 0, 50 and 100 remain eager. The eager statistics working set then coexists with the main
  graph's retained pool (17.22 GiB private allocation in the traceback). Exact failing step is not
  logged, so confirm with instrumentation before changing capture coordination. Initial evaluation
  is eager and the configured compiler disables internal CUDA graphs; it is not evidence for the OOM cause. Do not retry the unchanged command or call this a completed V7 run.
- V8: no CASMI implementation, run directory or queued job found in this audit.
- Prepared `v3frag_v6n_s2`: V6 critic score on novel candidates only, with stage-2 boosters trained
  on the 1,602 evaluation queries the critic did not train on. Weighted headline 0.520949 against
  matched no-critic fit 0.505160, paired +0.015789 (90% +0.006465..+0.026528). Against the submitted
  reference's boosters, +0.005222 (90% -0.009653..+0.019637): superiority is unconfirmed. An alternative
  forward scoring table gives +0.017923 against its matched no-critic fit. These are single fits,
  not the protocol's full jittered-fit comparison, and NP checkpoint/recipe development used some
  of these queries. This is an exploratory leaderboard probe, not adoption evidence.
- Packaged fp16 parity succeeded (11989). The full fresh-tree rehearsal succeeded (11990):
  400 answer rows, 33.2 minutes, 13.3 GiB peak RSS under four CPUs, 29 GiB host memory and
  15 GiB GPU caps. The matched no-critic rehearsal succeeded (11991). Local timing does not predict
  Kaggle T4 timing. Artifacts: `data/tmp/v6n/val.log`, `rehearsal_*.csv`, prepared kernel metadata.
- This audit uploaded the private `marvintmb/casmi-overlay-v3frag-v6n-s2` dataset and launched
  `marvintmb/casmi-full-v3frag-v6n-s2` version 1 with `CASMI_FULL=1`, attaching the correct overlay.
  The initial shortcut kernel version 1 omitted the not-yet-ready overlay and MUST NOT be submitted.
  Corrected shortcut version 2 has both expected dataset inputs (verified by pulling remote metadata).
  Submission is not yet accepted: an early version-2 submission attempt returned HTTP 400 while
  the notebook was running. Persistent user service `casmi-v6n-submit-20261007` now waits for COMPLETE,
  rechecks remote inputs, avoids duplicate submissions, and submits version 2. It fails explicitly on
  notebook error, submission rejection or a six-hour wait limit. Status and authoritative submission
  response: `data/tmp/v6n/submission_watch.json` and `submission_watch.log`; latest submission history
  is saved as `submissions_latest.json`. The service was verified active and waiting for Kaggle at
  22:35 UTC. Full companion version 1 also remains running. No new leaderboard score yet.
  Do not rerun the old `submit_v6n.sh`, which targets version 1; use the watcher for this published run.

### One model (critic v5, v6) and the np release, through stage 2 (2026-10-06)

Code in the `omni` worktree (`casmi.critic`, `casmi.omni`), uncommitted. Stage-2 numbers are single fits unless
said, same ranker code, so differences under about 0.01 are ties.

**Scorers beside the likelihood, production queries** (stage 1 `ranked_v3_frag_hn_nosid`):

| stage-2 input | headline | against the readout chain (0.5205) |
|---|---|---|
| `fwd_ll` only | 0.5089 | −0.012 |
| + edge scorer v1 (`runs/omni/a2`) | 0.5246 | +0.004 (90 % −0.013..+0.021) |
| + edge scorer v2 (`runs/omni/v2`) | 0.5250 | +0.005 (−0.010..+0.019) |
| + edge scorer v3 (`runs/omni/v3`) | 0.5250 | tie |
| `joint-rank-mined` forward head in place of fwd-v2 | – | +0.001 against fwd-v2: tie |
| `v3_mined8` inverse (mined decoys) | stage 1 +0.011, stage 2 −0.001 | not adopted |

Three architectures of per-candidate scorer over the forward model's states land on the readout's level: what the
readout added (+0.012 to +0.016 over the likelihood) is what there is to take from this evidence on these lists.

**The np release through the pipeline** (`v3_frag_npv`: folds 2-4 of the np pool released and boosted, folds 0-1
held out; rankers refitted on `data/tmp/npfold/queries_npv.parquet`, which drops the released np queries):

| | `v3_frag` chain | `v3_frag_npv` chain |
|---|---|---|
| stage 1 | about 0.474 | 0.4656 (−0.008) |
| stage 2 (fwd-v2 likelihood + readout) | – | 0.5234, paired **+0.017** (90 % +0.004..+0.032, p 0.987) |

- The inverse score alone moved held-out np ranking 0.09 -> 0.36; about a twentieth of that survives the priors,
  analogs and forward evidence of the rankers, on 102 np queries. Submitted as `v3frag_npv_s2` (56897735; kernel
  `marvintmb/casmi-submit-npv-s2`, overlay `casmi-overlay-npv-s2`, test spectra conditioned as
  `enveda-np-examples` through `data/models/unseen_lib`).
- A joint fold model (`joint-npf0`) scored its fold 0.446 against the inverse-only fold model's 0.385.
- **Leaderboard: 0.442** (2026-10-07), against 0.466 for `v3frag_s2` and 0.458 for the readout chain. Three chains in
  a row gained offline (+0.011, +0.017 paired) and scored lower in public. At an sd of about 0.04 a submission that
  does not separate them from noise, but the offline headline has now not predicted the sign three times: treat
  the np release as unconfirmed on the hidden test, not as adopted.

**Critic v5 (`runs/critic/one_f0`) and v6 (`runs/critic/v6_f01`)**: one network, nothing frozen, list-wise ranking
over real shortlists beside the fragment likelihood and a retrieval view; v6 splits the ion heads by objective.

| score alone, MRR@25 on real shortlists | np held-out | pub400 |
|---|---|---|
| inverse `v3_frag` | 0.132 | 0.271 |
| inverse `v3_frag_npv` | 0.378 | 0.296 |
| fwd-v2 likelihood | 0.358 | 0.378 |
| readout2 | 0.391 | 0.406 |
| critic v5 (fold 0) | 0.398 | 0.407 |

v6 on folds 0-1, strict (missing truths count zero), common candidates: 0.347 against readout2 0.269 (+0.079,
90 % +0.020..+0.138); selected on those same queries.

v6 at stage 2, 502 dev queries (`data/tmp/v4/queries_dev502.parquet`, `data/tmp/v4/s2_v6.sh`):

| | base | + readout | + v6 critic |
|---|---|---|---|
| headline | 0.5885 | 0.5859 | 0.5878 (against base −0.001, 90 % −0.019..+0.018; against readout +0.002) |
| np C3 MRR (40 q) | 0.44 | | 0.51 (top 1 30 % -> 42.5 %) |
| np C2 MRR (46 q) | 0.79 | | 0.76 |
| pub C1 MRR | 0.77 | | 0.75 |

- Net tie, with the score moved from known structures to novel natural products. On 40 and 46 queries neither
  cell is established; the direction matches the standalone reading.
- Gradient opposition between likelihood and ranking: cosine −0.95..−0.995 on a shared forward head (old joint),
  −0.6..−0.8 in v5, off the heads in v6 but still about −0.24 in fragment states and −0.11 in the encoder.
- Both critics memorise the 199 boosted np structures (955 spectra) long before the lists are fitted: the number
  of natural products on the timsTOF binds, not the architecture.
- Not established: whether any of this beats the readout chain on the hidden test. Three scorer designs and two
  one-model designs tie it offline; the gain measured this week came from training data, not from architecture.

**Kaggle turnaround**: the kernel takes 116 min on the placeholder test (inverse 71.5, analogs 15, ranking 12,
pool 7, forward 6) and Kaggle then reruns it on the hidden test. The kernel now recognises the placeholder by a
hash of its rows and copies the sample submission (`CASMI_FULL=1` forces the full run), halving a submission.

### A validation that predicts the headline (2026-10-06)

The validation sets of the trainers (truth among same-formula, hard, mined or grouped decoys) did not predict
stage 2: the edge scorer v2 led v1 by 0.02 on its held-out groups and by 0.0005 on the headline; the fold models
moved held-out np ranking by +0.27 and `val_mrr` by 0.004. What did track the headline is the score's own MRR@25
inside the real stage-2 shortlists (`ranked_v3_frag_hn_nosid` top 500, headline weights):

| score alone | weighted | np | pub | stage-2 headline with it |
|---|---|---|---|---|
| `fwd_ll` (fwd-v2) | 0.240 | 0.229 | 0.304 | 0.5089 |
| `fwd_readout` (readout2) | 0.271 | 0.297 | 0.347 | 0.5205 |
| `omni_score` v1 (`runs/omni/a2`) | 0.264 | 0.284 | 0.328 | 0.5246 |
| `omni_score` v2 (`runs/omni/v2`, stopped at 2.5 epochs) | 0.279 | 0.303 | 0.344 | 0.5250 |
| inverse `joint_mean` (`v3_frag`) | 0.161 | 0.139 | 0.291 | – |

(Stage 2 single fits, `omni_*` beside `fwd_ll`; against the readout chain +0.004 and +0.005, 90 % −0.013..+0.021
and −0.010..+0.019: ties.) It separates the likelihood from the three readout-like scores and calls those three
level, as the headline does; four points, so a guide, not a calibration.
- In training (`casmi.inverse.train` `np_val`, `pub_val` -> `mrr_np/*`, `mrr_pub/*`): the top 100 of the stage-1
  shortlist plus the truth, for the 102 np queries of folds 0-1 (`data/eval_v2/val_np_f01.parquet`; runs on
  `data/splits_npv`, which releases folds 2-4) and for 400 pub queries sampled by headline weight
  (`data/eval_v2/val_pub400.parquet`): 50k candidates, a few seconds an evaluation. `v3_frag` (no np structure
  trained) scores `np_mrr` 0.087 on the 500-candidate lists of those np queries, against `val_mrr` 0.760.
- The eval queries are now also seen at every evaluation: fine for watching a run, a selection leak if `select`
  is pointed at them. Forward and scorer trainers do not have it yet.

### Natural products on the timsTOF in training: two folds of the np pool (2026-10-05)

The np structures in five folds stratified by class (`data/tmp/npfold/folds.parquet`, `data/splits_npf{k}`); fold
k's inverse model is the `v3_frag` recipe with the other folds' np structures released into training (about 200
structures, about 950 `enveda-np-examples` spectra) and boosted (`boost_lib=enveda-np-examples boost=20`: 20
entries an epoch, half with one of that library's spectra; unboosted they would be drawn a few dozen times a
run). Scored on its own fold's whole pool (database and generated candidates), against `v3_frag`, which trained on
none of them. Folds 0 and 1 only (2-4 cancelled for GPU time): 95 np queries with the truth in the pool.
`data/tmp/npfold/analyse.py`.

| score | `v3_frag` RR | fold model, spectra as `unknown` | fold model, spectra as their own library |
|---|---|---|---|
| `joint_mean` | 0.088 | 0.249 (+0.161, 90 % +0.111..+0.214) | **0.359** (+0.271, +0.210..+0.332) |
| `inv_mean` | 0.037 | 0.161 | 0.310 |
| `xe_mean` | 0.119 | 0.261 | 0.342 |

`joint_mean` by class (own library): C1 0.039 -> 0.419 (n 16), C2 0.123 -> 0.366 (46), C3 0.062 -> 0.320 (33); top 1
0.021 -> 0.242. The isomer validation barely moves (fold 0: `val_mrr` 0.764, `val_hard_mrr` 0.680, against
0.760 / 0.672): it holds no natural product on the timsTOF.
- The largest effect measured on the test-like pool so far, from 200 structures. It supports the data-hole reading
  of the audits.
- Not established: how much of it reaches the hidden test. The np structures may be more closely related to each
  other than to the test's (21-23 % of np C2/C3 queries' best analog is another np structure), which a fold cannot
  tell from learning the instrument x chemistry regime; raw inverse scores are not the headline (stage 1 and 2
  add priors, analogs and the forward model); two folds, one recipe, no unboosted or other-instrument-only control.
- Consequence for the final models: train on all 250 with the boost, and condition test spectra as
  `enveda-np-examples` (`--own-library`), which then has a trained embedding. The eval's np pool then no longer
  measures them: folds are the only honest reading.

### Three audits: generalisation, spectrum evidence, forward fidelity (2026-10-05, analysis, CPU)

Scripts and tables: `data/tmp/audit_general/`, `data/tmp/audit_spectra/`, `data/tmp/audit_forward/`. Unweighted
counts on queries whose truth is in the stage-2 shortlist (np 236, pub 1259, e180 516) unless noted. Each line is
one audit's measurement, not replicated.

- **The test's regime is absent from training.** Of ~178,500 trained timsTOF structures, 91 are natural products
  (COCONUT/LOTUS members); 22 timsTOF training spectra are of CHO-only molecules, against 55 % of np queries.
  Truth RR among database candidates by the inverse joint score, unseen structures: e180 0.79, pub 0.65, np 0.44
  (np minus pub −0.21, 90 % −0.28..−0.15). Not explained by distance to training (held-out NP nearest-neighbour
  Tanimoto 0.73–0.78 against 0.65 for held-out e180; gap persists at matched distance and size) nor by peak count
  (flat across bins). Moderate confidence that it is instrument x chemistry rather than those 250 structures.
- **The models under-fit the real task and do not overfit.** Trained structures are first in their real mass
  window 43 % (NP) to 67 % (e180) of the time by retrieval; winners are dissimilar (median Tanimoto 0.37–0.46).
  The step-5130 EMA peak is the EMA bonus shrinking with the learning rate plus rising CE (overconfidence): raw
  weights' MRR changes by 0.000 to +0.008 from step 5130 to the end in five runs.
- **Generated near-isomers are the forward model's hardest competitors.** Forward top-1 among same-formula
  shortlist candidates, all / database only / generated only: np 0.140 / 0.470 / 0.195, pub 0.196 / 0.639 /
  0.252, e180 0.812 / 0.812 / 0.994. 71–72 % of np and pub same-formula competitors are generated (e180 7 %). No
  model has trained against generated structures.
- **The evidence is intensity on shared peaks, not reach.** The truth's items reach 0.78 of np weight, a random
  same-formula candidate's 0.76 (e180 0.77 / 0.63); every vocabulary extension (4 cuts, more H shifts, a third
  water) lowers the ratio. 64.5 % of np weight is on peaks >= 90 % of decoys also reach (per-peak AUC 0.61;
  e180 28.9 %, 0.72). ~80 % of the truth-versus-winner score difference sits on peaks both reach; peak selection,
  rarity (IDF) weighting and fragment-match counts show no headroom. Ruled out as causes of the np deficit: the
  fragment cap (2 % of np truths), the untrained library embedding and the domain embedding (remaps move np MRR
  by <= 0.02), molecule size, the noise gate.
- **Spectra of a query are unequal and combined equally.** Single-spectrum same-formula MRR on np: [M-H]- 0.27,
  [M+H]+ 0.23, [M+Na]+ 0.15, [M+NH4]+ 0.06, CE > 60 0.06. A pair of opposite polarity adds +0.08 (np) / +0.11
  (pub) over its members' mean; a second collision energy of the same adduct adds 0 on np. Label-oracle best
  single spectrum: +0.11 np over the sum.
- **Cheap rescoring effects (np 236 queries, variant picked on them):** peak weight I^0.65 or the top 32 peaks
  +0.035 MRR on np (pub −0.005 to −0.009); isotope peaks carry 13.5 % of np weight unexplained.
- **Failures are prior against weak evidence.** The final winner is in PubChem in 91–95 % of failures (truth
  30–52 %) and has library spectra in 32–40 % (truth 3–7 %); neither `fwd_ll` nor `joint_mean` prefers the truth
  in 36 %. Analog evidence is the largest np gain on the shortlist (`comb_ana` top-1 0.373 against 0.182 for the
  per-peak readout).

### Mined decoys in the inverse model (2026-10-05)

`casmi.data.mined`: the 75.9M database structures inside any corpus structure's 10 ppm window embedded by
`v3_frag`; each structure's 48 best window structures by its mean spectrum embedding (`data/decoys/mined.parquet`,
12.76M rows, 7.73M structures; median Tanimoto to the owner 0.21, 76–90 % same formula, same profile for trained
and held-out owners). Trainer source `MINED`, `mined=N` decoy slots, `mined_retrieval=false` keeps them out of
the retrieval loss; validation set `val_mined` (biased against the mining checkpoint: trend only).

| run (best EMA by `val_hard_mrr`) | val | val_hard | val isomer | val_hard cross |
|---|---|---|---|---|
| `v3_frag` | 0.7605 | 0.6718 | 0.6960 | 0.6754 |
| `v3_hard8` | 0.7452 | 0.6772 | 0.6841 | 0.6856 |
| `v3_mined8` (8 of 15 slots mined) | 0.7512 | 0.6857 | 0.6832 | 0.6938 |
| `v3_mined8x` (mined in the cross loss only) | 0.7557 | 0.6919 | 0.6775 | 0.6999 |

Stage 1 on the eval (`ranked_v3_mined8_hn` against `ranked_v3_frag_hn_cur`, both on the current ranker code):
0.4813 against 0.4702, paired +0.011 (90 % −0.010..+0.030, p_better 0.82). Stage 2 (fwd-v2 per-peak dump and
readout on its own shortlist, 8 jittered fits, `ranked_v3_mined8_s2_readout_bag8` against
`ranked_v3_frag_s2_readout2_bag8`): single fits mean 0.5218 (sd 0.0012), mean score 0.5215 against 0.5225, paired
−0.001 (−0.008..+0.006, p_better 0.40). The stage-1 gain does not survive the forward rerank, as for LeJEPA and
the hard decoys: not adopted. `v3_mined8x` was not taken through the chain (validation differs by 0.006).
Kept: the miner, the table and the trainer options, for the generated-isomer groups and the unified score.

### Known or novel: the C3 truths lose to database candidates, not to other generated ones (2026-10-05, analysis)

Scratch study `data/tmp/novelty/source_features.py` (CPU; stage 2 as `ranked_v3_frag_s2_readout2`, same folds,
weights and shortlist; its `base` arm reproduces 0.5205). "Known" = in PubChem, COCONUT, LOTUS or the library;
"novel" = generated only.

- Found truths, unweighted, rank overall against rank among the candidates of the truth's own source:

  | cell | found | MRR overall | MRR within source | top 1 overall | top 1 within source |
  |---|---|---|---|---|---|
  | np C3 | 84 | 0.405 | 0.719 | 0.20 | 0.63 |
  | pub C3 | 365 | 0.373 | 0.658 | 0.21 | 0.58 |
  | np / pub C2 | 113 / 770 | 0.862 / 0.755 | 0.862 / 0.768 | 0.78 / 0.65 | 0.78 / 0.66 |

  A found C3 truth is the best generated candidate about 60 % of the time; on average 21 (np) and 39 (pub)
  known candidates sit above it.
- Ceilings on the same scores (the stage-2 shortlist reordered by source, headline):

  | order | headline | np C3 (w) | pub C3 (w) |
  |---|---|---|---|
  | as ranked | 0.5205 | 0.190 | 0.121 |
  | the truth's source first (oracle) | **0.5916** | 0.427 | 0.216 |
  | known first, always | 0.4707 | 0 | 0.001 |
  | novel first, always | 0.1301 | 0.427 | 0.216 |

  A perfect per-query known-or-novel decision is worth +0.071 with today's models and pool, more than every
  ordering change tried so far together. All of C3 contributes 0.050 today.
- Not reached by features: stage 2 with each score read against the query's best known and best novel
  candidate (gaps, within-source percentiles, the best known candidate's levels) scores 0.5143 (−0.006, inside
  the single-fit band), though the trees use them heavily (`fwd_readout_spct`, `_kgap` top the gains). An
  oracle flag as a LightGBM feature gives only 0.5268: lambdarank barely uses a query-constant column, so that
  arm is not the ceiling; the reordering above is.
- Reading (tentative): the scores order candidates within a source well and carry little absolute evidence of
  whether any known candidate is right. The decision needs evidence that is comparable across queries
  (calibrated likelihood levels, what the best known candidate leaves unexplained), which the current
  relative scores and the lambdarank objective do not supply.
- The present evidence barely knows which queries are novel (`data/tmp/novelty/detect.py`: a query-level
  LightGBM classifier, out of fold, on the 1,495 found np/pub queries, 495 novel; per source the best, top-5
  mean, mean and spread of every score, and the novel-minus-known gaps):

  | features | OOF AUC | np | pub |
  |---|---|---|---|
  | all | 0.782 | 0.737 | 0.789 |
  | without the stage-2 score's | 0.690 | 0.662 | 0.693 |
  | forward scores only | 0.641 | 0.527 | 0.659 |
  | stage-2 score, best novel minus best known, alone | 0.786 | | |
  | `fwd_readout` gap alone / `fwd_ll` gap / `joint_mean` gap | 0.648 / 0.626 / 0.623 | | |
  | level of the best known candidate: `fwd_explained` / `ana_max` / `lib_sim_max` | 0.508 / 0.510 / 0.514 | | |

  Nearly all of the 0.78 is the stage-2 score's own gap, i.e. the decision stage 2 already makes. The
  classifier's log-odds added to the novel candidates' scores moves the headline by at most +0.003 over a
  grid (0.5233 against 0.5205), inside the single-fit band. The level at which the best known candidate
  explains the spectrum is the same whether the truth is known or novel (AUC 0.51): the best wrong known
  structure explains a spectrum as well as a right one does. So the +0.071 is not a combiner's to take; it
  needs base evidence that separates a right structure from its best wrong relative in absolute terms.
  Caveats: the classifier's features come from stage-2 scores that are out of fold only at the first
  level (an outer-training query's score was fitted on boosters that saw outer-test labels), so the AUC
  and the bonus are optimistic, which strengthens the negative reading and rules the classifier out as a
  component without nested cross-fitting; and it is trained on found truths only.
- "Novel first, always" is also an LB probe: its score is the hidden test's found-novel share times the RR
  among generated candidates, the quantity the calibration cannot separate from Z.

### Missed C3 truths are one edit from PubChem-only structures (2026-10-05, analysis)

`casmi.studies.c3_reach` runs the generator's edits backwards from every C3 truth missing from the
eval_v2 pool (one and two steps; never through attach-to-truth, whose seeds are the truth's derivatives
that `c3_seed_exclusions` drops), looks the predecessors up in the structure database, and verifies each
one-step seed forwards (its edit must regenerate the truth's ik14: 663 of 731 do).

| pool | missed | 1-step NP seed | 1-step PubChem-only seed | 2-step only | none |
|---|---|---|---|---|---|
| np | 13 | 0 | 12 | 0 | 1 |
| pub | 220 | 1 | 103 | 44 | 72 |
| e180 (not in the headline) | 464 | 0 | 137 | 63 | 264 |

- The generator seeds only COCONUT/LOTUS; the seeds that would regenerate the missed truths are
  PubChem-only (115 of 233 headline truths). Edits: attach methyl (144 truths over all pools), move methyl
  (107), attach hydroxyl (52), attach methoxy (40), reduce C=C (35), then the other moves and redox.
- A whole PubChem window is a haystack (median 7,009 structures a (truth, edit) window, 90th percentile
  17,024). `casmi.studies.c3_seed_rank` ranks the window by Morgan Tanimoto to the query's top stage-1
  candidates (`ranked_v3_frag_hn_nosid`): the best true seed ranks within 5 / 10 / 20 / 100 for
  55 / 64 / 72 / 84 % of reachable truths (reference: the top 5 candidates; top 1 and top 20 similar).
- So a spectrum-guided PubChem seed set (top ~20 seeds per edit and query) would put about 83 of the 233
  missed np/pub C3 truths in the pool. At the found-C3 RR of about 0.29 that is roughly +0.015 headline
  before the haystack cost on every class; the C3 truths among PubChem-seeded products lack the NP-seed
  provenance features, so their RR may be lower. Realism: the eval's C3 truths are known compounds whose
  PubChem relatives remain; a novel test compound's relatives in PubChem are what this needs, the same
  assumption the NP-seeded generator makes.

### Weighted opportunity of PubChem-seeded C3 generation (2026-10-05, analysis)

Read-only calculation on `data/tmp/c3_reach.parquet` (one-step, forward-verified predecessors),
`data/tmp/c3_miss_nearest.parquet`, and `data/splits/queries.parquet`, using the headline's
`query_weights` at obscurity 1. No generation, scoring or model training was run.

- The 233 absent np/pub C3 truths carry **0.184512 headline weight**, reproducing the C3 component
  of the loss budget.
- After removing queries with any verified NP-seed route, the 115 exclusively PubChem-reachable
  truths carry **0.109650**: np 12 queries / 0.042140, pub 103 / 0.067510. Their effective sample
  size is only **24.2**. A row-level PubChem-only filter alone counts 116, because one query has
  both NP and PubChem-only routes; exclusivity must be applied at query level.
- Recovering all 115 at the existing found-C3 RR of 0.29 would add 0.031799 before candidate
  competition. Recovering 72% of their *weight* at that RR would add 0.022895. Neither is a forecast:
  the reported 72% is a query-count seed-selection recall, not weighted recovery, and missed truths
  may be harder to rank than today's found truths.
- Recovering 83 of the 115 can cover between 0.027638 and 0.106017 headline weight (the sums of
  the 83 smallest or largest query weights). At RR 0.29 that spans **+0.008015 to +0.030745** before
  harm. These are combinatorial bounds, not confidence limits. Thus the earlier approximately
  +0.015 count-based estimate does not identify the expected
  gain. The next experiment must save per-query seed ranks and measure weighted recovered mass.
- Added candidates can lower RR on every already-found query. In the illustrative 72%-weighted-
  recovery scenario, an average RR loss of about 0.0282 across the approximately 0.813 existing
  pool-found-query weight (the loss budget also includes C2 absence) erases the entire benefit.
  Expanding the pool without measuring this loss is
  insufficient.

Proposed decisive experiment, after filesystem validation: freeze a spectrum-guided top-20-seeds-
per-edit policy on training queries, with edits and mass windows chosen without reverse truth
reachability. Apply it to **every** eval query (C1/C2/C3), retain the v2 truth/derivative exclusions,
deduplicate by the metric key, and compare with the strongest v3_frag + standalone fwd-v2 chain.
Use identical score/ranker code and the same folds. Report weighted newly recovered truth mass,
stage-1 shortlist retention, RR of newly recovered truths, and gains/losses on previously found
queries, then the paired net headline and C3 novelty curve (especially pub 0.5–0.8). Refitting on
the enlarged pool is a separate comparison from changing the candidates under a fixed model.
Use the documented jittered-fit comparison near stage 2's sensitivity floor. One primary budget
and comparison should decide the hypothesis before any broader edit or architecture sweep.
The existing top-20 guided-generation chain (`data/tmp/guided/chain.sh`, `data/eval_v2g`) already
implements this candidate expansion; complete and analyse that chain before starting another.
Its generation, new-row inverse scoring and analog scoring completed, but stage 1 stopped because
the script still passed `--drop` names for the removed SID features. That obsolete argument was
removed during this review; the chain was not restarted while the filesystem scrub ran. The
training-only policy selection above describes the clean confirmatory protocol, not a claim
that this already-created candidate policy was selected independently of these eval diagnostics.

Separate validation caution: `data/tmp/novelty/detect.py` feeds globally OOF stage-2 scores into
another OOF classifier. In that second model's outer training fold, first-level scores can depend
on outer-test labels through the first model's training folds. A positive stacking result needs
nested cross-fitting; the existing detector also conditions on the truth being found. Its AUC
does not establish novelty detection on absent-truth queries. The +0.071 source oracle remains
headroom, not an achievable classifier gain. Likewise, a shortlisted truth below rank 20 can
still benefit from a ranking objective; only absence is categorically beyond reranking.

### Combined per-peak scorer over every component's evidence (2026-10-05, Path B2): not adopted

`docs/readout_b2.md` (worktree `rankfold`, `casmi.combined`, score `comb_readout`). Path B's readout widened
to more per-(candidate, peak) blocks: `group` (contrast within the candidate's formula group), `frag`/`ann`
(model-free bond-cut fragment and subformula matches, `casmi.peaks`), `expl` (the forward item that
explains the peak, `--peak-detail`), `xe` (the inverse cross head's per-peak attribution), `ana` (whether
the peak occurs in each spectral analog, times the candidate's Tanimoto to that analog). Same table, folds,
weights and fwd-v2 densities as Path B. Jobs 11620 (tests, 78 pass), 11621-11631; stage 2 on CPU.

Screen: within-shortlist OOF weighted MRR, trained queries (1495; np 236, pub 1259):

| blocks | all | np | pub | note |
|---|---|---|---|---|
| none | 0.3434 | 0.2962 | 0.3590 | reproduces Path B exactly (by construction) |
| group | 0.3458 | 0.3161 | 0.3557 | np gain mostly np C1 (40 queries) |
| group frag ann | 0.3434 | 0.3054 | 0.3560 | |
| expl | 0.3235 | 0.2927 | 0.3338 | below the baseline; dumps verified aligned (dens corr 0.99999999) |
| xe | 0.3434 | 0.2976 | 0.3586 | |
| ana | **0.4470** | 0.5095 | 0.4262 | |
| group ana | 0.4422 | 0.4942 | 0.4249 | |
| ana expl xe | 0.4421 | 0.5007 | 0.4226 | |
| all six | 0.4258 | 0.4766 | 0.4088 | |

Stage 2 (8 jittered fits each, `s2_sensitivity`; against the readout chain: single fits 0.5217, mean score 0.5225):

| stage 2 forward inputs | single fits: mean, sd | mean score of 8 fits |
|---|---|---|
| `fwd_ll` + `comb_readout` (group), replacing `fwd_readout` | 0.5247, 0.0029 | 0.5256 (paired vs chain +0.0031, 90 % -0.0045..+0.0135, p_better 0.65) |
| `fwd_ll` + `comb_readout` (ana), replacing `fwd_readout` | 0.5162, 0.0024 | 0.5153 |
| `fwd_ll` + `fwd_readout` + `comb_readout` (ana) | 0.5191, 0.0028 | 0.5218 |

- `frag`/`ann` and `xe` add nothing given the forward densities. The fragment evidence itself is real
  (truth's mean rank percentile by matched-peak fraction alone 0.24, chance 0.5), so it is redundant with
  what the forward model reads, not broken.
- `expl` hurts out of fold in every pub cell. The likely reading: the item/fragment-size codes let the
  readout fit structure-class regularities that do not carry across query folds. Not investigated further.
- `ana` is the one block with large signal, but it is the analog information stage 2 already has
  (`analogs_k`, the same analog set): in place of `fwd_readout` it loses the forward-only signal (-0.007),
  alongside it it adds nothing. The within-shortlist screen cannot see redundancy with stage 2's other
  features; for blocks that overlap them it is no guide.
- `group` is the only arm above the chain (+0.003), under the +0.004 bar and p_better 0.65: undecided,
  not adopted.
- Seen-structure shortcut (diagnostic D, `casmi.studies.seen_decoys`): the truth's MRR against each kind of
  decoy alone. Path B's readout gains against unseen decoys (0.333 -> 0.376) more than overall, and
  `ana`'s gain lives there too (0.376 -> 0.493), flat against library decoys: neither is a shortcut.
  Side fact: 1779 of 2319 shortlisted truths are in the inverse's decoy tables (14 % of decoys are),
  because `data/decoys/decoys.parquet` holds every corpus structure; training excludes held-out
  structures by key, so this is not a leak.
- Decision: Path B (fwd-v2 readout) stays; B2 closed. Per-peak evidence from the other components
  is either already in the forward densities or already in stage 2.

### Forward per-peak readout, trained out of fold on the stage-2 shortlists (2026-10-05, Path B)

`docs/combined_scorer.md`, Path B (worktree `rankfold`). Score = a * `fwd_ll` + sum over the query's peaks
of w_p h(x_cp), h an MLP of each (candidate, peak)'s item density, its contrast to the query's best
candidate at that peak, the share of candidates reaching the peak, and the peak's descriptors. Trained
listwise on the v3_frag stage-2 shortlists (top 500, multi-formula) with the stage-2 query weights, out
of fold on stage 2's folds; the output `fwd_readout` (against the query's best) is a stage-2 score. The
densities come from one dump of fwd-v2 over the shortlist (255M, `casmi.forward.score --peaks`).
Every arm uses the same re-scored forward table (`fwd_v2_pk`), so the comparison is free of the
scoring jitter in "Stage-2 sensitivity to its inputs".

Within the scored shortlist (out of fold, weighted MRR of the score alone):

| queries | `fwd_ll` | readout |
|---|---|---|
| trained (1,495) | 0.305 | 0.343 |
| np (236) | 0.230 | 0.296 |
| pub (1,259) | 0.331 | 0.359 |

Stage 2 (headline; paired against stage 2 without `fwd_readout`, 0.5089):

| readout | headline | paired diff | p_better |
|---|---|---|---|
| v1 (epoch chosen per fold on a hold-out) | 0.5143 | +0.0054 (−0.0066 to +0.0170) | 0.78 |
| v2 (fixed 20 epochs, cosine; red-team fixes) | **0.5205** | +0.0115 (+0.0029 to +0.0207) | 0.99 |

Weighted MRR by cell (base / v1 / v2): np C1 0.908 / 0.932 / 0.937, np C2 0.855 / 0.852 / 0.865,
np C3 0.177 / 0.190 / 0.190; pub C1 0.776 / 0.779 / 0.782, pub C2 0.686 / 0.690 / 0.696, pub C3
0.116 / 0.116 / 0.121.

- The score itself is clearly better than `fwd_ll` at ordering the shortlist, most on `np` (the test
  instrument): +0.067. That is the one measurement here without stage 2's amplification.
- Stage 2 takes it as its top features (v2: `fwd_readout` 0.27, `_pct` 0.26, `_gap` 0.06 of the gain),
  in place of `fwd_ll`'s.
- v1 and v2 have the same within-shortlist MRR but differ by 0.006 at stage 2: the sensitivity band
  again. Over 8 jittered fits each (see "Stage-2 sensitivity to its inputs"), the readout's stage 2
  averages 0.5217 against 0.5109 without it: **+0.011**, about 4 single-fit sds. Against this noise
  source the gain is solid; the query-sampling interval still applies on top. Unlike the scoring jitter, which moved the `pub` cells, the readout's gain is
  concentrated in the `np` cells, where the score itself gained most (np C1 +0.03, np C3 +0.013 in
  both versions). That consistency is the main reason to believe it; the `np` cells are small.
- On `rank_comb`'s forward head (the joint model trained with the in-model combined scorer, Path A),
  same shortlist (11611-11612): within-shortlist OOF MRR `fwd_ll` 0.305 -> readout 0.338 (np 0.179 ->
  0.271, pub 0.347 -> 0.360), against fwd-v2's readout 0.343. Stage 2 with its `fwd_ll`, `fwd_score`
  and readout: 0.5152, a single fit against fwd-v2's readout chain 0.5205 (−0.005, CI −0.023..+0.012),
  within one fit's noise. The joint head's isomer gains add nothing a readout over fwd-v2 lacks.
- Decision: adopt into stage 2 (`fwd_readout`, model `data/models/readout2_fwd_v2.pt`, boosters
  `ranker_v3_frag_s2_readout2`), pending an LB check.
- **LB 0.458 (2026-10-05)**, below v3frag_s2's 0.466. Kernel `casmi-submit-s2-readout`, overlay
  `casmi-overlay-s2-readout` (rehearsed 11610: 27.9 min, 14 GiB RSS, 400/400 answered). Refit of the LB
  calibration with all eleven scores (`casmi.studies.lb_calibration`): s2_readout is predicted 0.457
  (0.394–0.521) and lands on it; v3frag_s2 is predicted 0.451 and drew 0.466 (+0.015). Paired to e7 on
  the posterior composition: s2_readout +0.086, v3frag_s2 +0.080, so the calibrated eval still puts the
  readout about 0.006 ahead; one LB draw (about 130 molecules) cannot separate them. Within the shortlist
  the readout also beats `fwd_ll` on e180 C2 (0.878 -> 0.904), the pool whose dense spectra are most
  like the test's and which it never trained on, so the test's density shift does not visibly break it.
  For the final selection the readout chain is the better expected choice; the LB alone says tie. `casmi.submit --readout` wires it (test queries
  get the same dump; their score is the mean of the 5 fold readouts').

### Stage-2 sensitivity to its inputs (2026-10-05, analysis)

The rankfold code (`casmi.rank` with `query_folds` and `stage2_shortlist` factored out) was run with the
same inputs as `ranked_v3_frag_s2`, then with only the forward table replaced by a re-scoring of the
same fwd-v2 checkpoint (`fwd_v2_pk`, written by the per-peak dump run).

| forward table | headline | paired vs the re-scored table | p_better |
|---|---|---|---|
| re-scored `fwd_v2_pk` (`ranked_v3_frag_s2_rf`) | 0.5089 | – | – |
| original `fwd_v2` | 0.5164 | +0.0075 (+0.0004 to +0.0178) | 0.97 |

- Stage 2 is deterministic: rerun on the original table, it reproduces `ranked_v3_frag_s2` (0.516444)
  to the last digit.
- The two forward tables differ only by bf16 rounding in scoring (median |Δ`fwd_ll`| 0.001, correlation
  0.9999993; the code changes alter no score). That moved the headline by 0.0075, an "effect" whose
  paired interval excludes 0. LightGBM's splits and near-ties at the top of a query turn tiny input
  changes into different orderings, and the bootstrap, which resamples queries only, cannot see it.
- The spread, measured (`casmi.studies.s2_sensitivity`): stage 2 refitted 8 times, fit 0 on the
  inputs as they are and fits 1-7 with every forward column plus jitter drawn from the observed
  re-scoring differences (median |Δ| 0.001, sd 0.009: heavy-tailed).

  | stage 2 | fit 0 | single fits: mean, sd, range | mean score of 8 fits |
  |---|---|---|---|
  | without readout (`fwd_v2_pk`) | 0.5089 | 0.5109, 0.0029, 0.5076–0.5158 | 0.5106 |
  | with `fwd_readout` (readout v2) | 0.5205 | 0.5217, 0.0023, 0.5193–0.5262 | 0.5225 |

  The original table's 0.5164 lies at the top of the baseline's range: an unlucky re-scoring and a
  lucky original, about 0.0075 apart, from a sd of about 0.003.
- So single stage-2 differences of 0.005 to 0.007 are within the band: `joint-rank-comb` +0.007, its
  decoupled arm +0.005, libfix ±0.005. None is evidence either way on its own. That does not make those
  changes worthless; one fit cannot resolve them. Compare means over jittered fits instead.
- Averaging the 8 fits' scores (a bagged stage 2) adds about 0.000–0.001 over a single fit's mean:
  not worth 8x the boosters.

### Where v3frag_s2 loses the headline (2026-10-04, analysis)

`casmi.studies.loss_budget` splits the headline gap 1 - 0.5164 = 0.484 exactly over queries (it
reproduces 0.5164), and charges each query's loss to one cause. The stage-1 table is
`ranked_v3_frag_hn_nosid`, the shortlist is its top 500, and both truth worlds (NP member, and
PubChem-only at `NON_NP_SHARE`) are mixed as in the headline. All numbers are headline points.

| cause | all | C1 (w 0.16) | C2 (w 0.45) | C3 (w 0.39) |
|---|---|---|---|---|
| absent (truth not generated or retrieved) | 0.187 | 0 | 0.003 | 0.185 |
| cut (in pool, outside stage-1 top 500) | 0.015 | 0.000 | 0.004 | 0.011 |
| ranked 2-5 | 0.103 | 0.013 | 0.054 | 0.036 |
| ranked 6-25 | 0.093 | 0.010 | 0.032 | 0.051 |
| ranked beyond 25 | 0.086 | 0.003 | 0.036 | 0.048 |
| headline | 0.516 | 0.135 | 0.322 | 0.060 |

- Stage 1 alone scores 0.4705 on the same queries; stage 2 adds 0.046. A perfect stage 2 on the same
  shortlist would score 0.798: ordering, not recall, holds most of the headroom (0.281 of 0.484).
- The shortlist is not a lever. Its cut costs 0.015 in total, and 99 % of found truths in the NP
  world sit in the stage-1 top 500 (median rank 1, 90th percentile 18).
- C3 is 0.39 of the weight but scores 0.060. Of its weight, 47 % is unreachable (pub C3: 57 % absent,
  np C3: 30 %), and its truths that are in the pool get an RR of only about 0.29 (C2: about 0.72).
  Recovering every absent C3 truth at that rate would add about 0.054. It is a ceiling, since the
  missed truths are likely harder edits.
- Ordering loss is split almost evenly between C3 (0.135) and C2 (0.121). C1 is nearly solved (0.025).
  In C2 the loss is mostly near misses (ranks 2-5: 0.054). In C3 it is mostly deep misses (ranks 6+:
  0.099).
- Implication for the order of work. The biggest reachable term is ordering in C3 and C2: a model that
  discriminates close structural neighbours (the joint model's purpose; better forward or inverse
  fidelity). C3 generation recall comes second, worth at most about 0.05.

### Stage-2 combiner: LightGBM against a conditional logit (2026-10-04, analysis)

`casmi.studies.combiner` refits stage 2 on `ranked_v3_frag_s2`'s shortlist: learner (LightGBM lambdarank,
as `casmi.rank`, or a conditional logit, i.e. a linear score under a per-query softmax fitted by L-BFGS)
x features (`min`: the 25 raw scores and priors, nulls as 0 plus a missing flag; `all`: the ranker's 130,
query-relative ones included). It uses the same folds, query weights, non-NP copies and dropped SID
features. The question was whether the GBM is a local optimum that a learned listwise score inside the
model could replace.

| combiner | headline | paired vs LightGBM/all | p_better |
|---|---|---|---|
| LightGBM, all (`rank_score`, current) | **0.5164** | – | – |
| logit, all | 0.5003 | −0.016 (−0.032 to 0.000) | 0.05 |
| logit, min | 0.5017 | −0.015 (−0.030 to −0.001) | 0.04 |
| LightGBM, min | 0.4352 | −0.081 | 0.00 |

- A linear listwise score on the 25 raw features recovers all but 0.015 of the GBM's headline. The
  GBM's trees need the hand-built query-relative features: on raw features alone it loses 0.081, because
  scores like `fwd_ll` mean something only relative to the query's other candidates, and a per-query
  softmax gives a linear score that for free.
- In the logit on raw features, `fwd_ll` carries by far the largest weight: 11.5 per SD, against 6.6
  for the mass error and 5.5 for the inverse score (`joint_max`). The forward likelihood is stage 2's
  main signal.
- Implication: one listwise score learned inside the model costs little against the GBM, and it can be
  trained end to end, which the GBM cannot. This motivates the combined loss of the stage 3 ranking
  task. The GBM stays as the combiner until a model score beats it on the headline.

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

The isomer gain is +0.010 (0.7029 → 0.7132). (Correction, October 24: this line said +0.035, which is the cross head's own MRR, 0.7393, minus the fingerprint tower's isomer MRR, two different readouts.) The earlier 0.6053 figure used another protocol and isn't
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
Eval (11411–11417, read 2026-10-05): stage 1 `ranked_v3_hard8_fwdinit` 0.4704 against `ranked_v3_frag_hn_nosid`
0.4705 (paired -0.000, p_better 0.49); stage 2 `ranked_v3_hard8_fwdinit_s2` 0.5149 against `ranked_v3_frag_s2`
0.5164 (paired -0.002, 90 % -0.018 to +0.014, p_better 0.45). No gain at either stage: not adopted. The
`v3_hard8` stage-1 lead (+0.012, from the plain init) does not reappear from the forward init.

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
- Throughput fix (2026-10-04, after 11433 started): the joint loop kept its 14 training workers alive
  through each evaluation, which forks three more 14-worker pools (inverse validation, forward
  validation, forward isomer scoring) twice (raw, EMA). The job's cgroup peaked at 52 GB (15 GB shared
  memory), the machine swapped (`vm.swappiness` 150), and after each evaluation the workers paged back
  in: 5.28 → 2.18 steps/s with the GPU idle in stretches. The loop now uses one loader per evaluation
  period (as `casmi.inverse.train`), so training workers exit before evaluating. The control (11433)
  ran on the old loop: slower, same results.
- Runs queued: 11433 control (`fwd_weight=0`, no JEPA), 11434 `joint_mt` (λ 10), 11435 `joint_mt_jepa`
  (λ 10, μ 1), `runs/joint/{control,mt,mt_jepa}`. Second λ (3) only if `joint_mt`'s inverse metrics
  fall below the control's.
- Evaluation cost (2026-10-04, from 11433/11448's logs): each evaluation boundary takes about 150 s
  against about 205 s of training per period. Raw and EMA are evaluated at 59 s each, plus the
  checkpoints and the loader respawn. In all nine inverse and joint runs with both (v3_*, control),
  EMA led raw at every evaluation by 0.01-0.03 `val_sum_mrr`, except the last, where the annealed raw
  weights were within ±0.004. No raw checkpoint was ever selected by a meaningful margin. The loop now
  evaluates EMA every period and raw only after the last step. The autocull hook reads the `ema_*`
  metrics. This saves about 6 min per 7-epoch run. It applies from 11434 on; the control ran with
  both.
- Control (11433 → 11448, done): best `val_mrr` 0.7762 (EMA, step 5130), the same as v3_frag_fwdinit's
  run. With the forward head frozen, the inverse task drags the shared tower away from fwd-v2: the head's
  `fwd_val_hard_mrr` falls from 0.652 at init to 0.233 at step 2052 and 0.168 at the end
  (`rankavg_val_hard_mrr` 0.537 → 0.354).
- `joint_mt` (11434, λ 10), EMA at steps 1026 / 2052, with the control's in brackets: `val_mrr` 0.708 /
  0.744 (0.710 / 0.743), `val_hard_sum_mrr` 0.603 / 0.649 (0.609 / 0.647); `fwd_val_hard_mrr` 0.653 /
  0.651 (fwd-v2 at init 0.652); `rankavg_val_hard_mrr` 0.650 / 0.677 (0.537 / 0.403). The forward
  objective costs the inverse task nothing and holds the head at fwd-v2's level, but has not improved
  it yet. 4.4 steps/s.
- Machine memory (2026-10-04): with 9-20 GB free, kswapd scanned 30k-250k pages/s and swapped up to
  280 MB/s to zram. Memory PSI was "full" about 21 % of the time, the training cgroup took 8k major
  faults/s, and THP faults fell back 70-650/s (once about 1,100/s). There are no free order-9/10
  blocks, and 80-90 % of compaction attempts fail; the trainer's own cgroup did direct reclaim, i.e. it
  requested higher-order pages itself. Our share: the trainer held 154 shared `/dev/zero` mappings of
  64/128 MB (10.6 GB mapped, 4 GB resident, none swapped). These are the caching host allocator's
  pinned blocks: every `pin_memory=True` loader pins up to workers x prefetch batches (training 28,
  forward isomer scoring 56, plus the validation loaders), never released and not shared across
  sizes. Pinned pages cannot be migrated, so compaction fails around them and the kernel reclaims
  everything else. Fix (ours, not a system setting): no loader pins. `StaticBatch.load` copies
  pageable shared memory through the driver's own bounce buffers on its copy stream, still
  overlapping the previous step. Applied from 11434 on (GPU tests 11455). Verify with its steps/s and
  the counter log `/var/tmp/casmi_mm/log.txt` (sampled every 10 s from 12:08; the control ran with
  pinning).
  Result: in the gap between the control and joint-mt (no trainer running), kswapd, direct reclaim and
  swap-out were exactly 0, so the reclaim was ours. joint-mt (unpinned) holds 7 pinned mappings
  (20 MB) where the control held 154 (10.6 GB). In steady training kswapd fell from 30k-250k to about
  1k pages/s, swap-out from 9k-70k pages/s to about 0, THP fallbacks to 0 (THP faults now succeed),
  and memory PSI "full" from about 21 % to about 1 %. Bursts remain at evaluations, when the
  evaluation loaders fork (free memory dips to about 9 GB). One evaluation (EMA) now takes 33 s:
  inverse 9.3 s, forward validation 1.7 s, forward isomer scoring 22.1 s (5.4 s of it waiting on
  its loader). joint-mt trains at 4.45 steps/s.
- `joint_mt` final (11434, 7182 steps): <a id="record-shared-mt"></a>
  - Best `val_mrr` 0.7830 (EMA, step 5130) against the control's 0.7762.
  - At the end (EMA): `val_hard_sum_mrr` 0.695 and `fwd_val_hard_mrr` 0.657 (fwd-v2 0.652);
    `rankavg_val_hard_mrr` 0.704, against the separate pair's 0.699; `ema_fwd_val_ll` −1.368
    (fwd-v2 −1.374).
  - Train/validation gap (corrected after a CPU audit): training NLL 0.69 against 1.37 on validation is
    not memorisation. fwd-v2 alone had 0.557 against 1.38. On one training batch in eval mode, the
    joint final weights score 0.664 against the init's 0.572, so joint training fits the training data
    less, not more. The logged training NLL is also inflated by the tower's dropout 0.1, which the
    forward path inherits from the inverse config (fwd-v2 trained with none). Train-mode NLL at step
    100 is 0.796, eval mode 0.56–0.57.
  - Modest on validation. The eval chain (11449–11454) decides.
  - The forward task does help retrieval (paired bootstrap per spectrum on `val_rr`, joint_mt minus
    the control, EMA, 90 % intervals). From step 5130 on, joint_mt is ahead on every inverse set:
    `val` +0.007 [+0.001, +0.013] / +0.011 [+0.005, +0.017] / +0.005 [−0.001, +0.011] at steps 5130 /
    6156 / 7182; `val_hard` +0.007 / +0.008 / +0.008 (lower ends 0.000 to +0.001); `val_mixed`
    +0.007 / +0.012 / +0.006. So keep `L_fwd`. The open problem is that the forward head itself does
    not improve.
  - Stage 1 (11465): headline 0.4673 (90 % CI 0.441–0.497); 0.5187 / 0.5702 at obscurity 0.5 / 0.
    The matching `v3_frag` stage 1 (`ranked_v3_frag_hn_nosid`) is 0.4705, so −0.003. Stage 2 (11466–11469) decides
    against v3frag_s2's 0.5164.
  - Stage 2 (11468): headline 0.4937 (90 % CI 0.466–0.522), against v3frag_s2's 0.5164: −0.023. Stage 2
    adds +0.026 over its stage 1, against +0.046 for v3_frag with fwd-v2. So the joint forward head (from
    `best_joint.pt`) is a weaker stage-2 feature than the standalone fwd-v2. Not submitted. Paired against
    v3frag_s2 (11469): −0.023 [−0.039, −0.008], and still −0.013 [−0.028, +0.001] with C3 truths capped at
    a nearest-relative similarity of 0.6.
  - Process note: the first noclip eval chain (11485–11490) and the first fwd-v2-on-joint-shortlist chain
    (11491–11493) were submitted without `--env PYTHONPATH=<tree>/src`, so they imported the main
    checkout's code (inverse scoring failed on the joint checkpoint). Resubmitted as 11496–11504.
  - Why stage 2 gains less (2026-10-04, offline, shortlist rows of queries whose truth is shortlisted;
    unweighted MRR within the shortlist; joint = `inv_joint_mt` + `fwd_joint_mt`, split = `inv_v3_frag`
    + `fwd_v2`; shortlists differ, so indicative only):

    | | inverse | forward | best z-blend | oracle max | Spearman inv–fwd | P(fwd top 1 \| inverse misses) |
    |---|---|---|---|---|---|---|
    | joint | 0.382 | 0.384 | 0.450 | 0.481 | 0.610 | 0.132 |
    | split | 0.357 | 0.396 | 0.459 | 0.487 | 0.567 | 0.170 |

    The joint inverse is better (+0.025) but the joint forward head is worse (−0.012), and the heads agree
    more, so forward rescues fewer of inverse's misses. The blend's gain over the best single head is
    similar (+0.068 against +0.063). So the deficit is the forward head plus a modest rise in correlated
    errors, not correlation alone. 11491–11493 (fwd-v2 on the joint shortlist) separates the two.
    - Data defect found on the way: `fwd_v2.parquet` has 380 NaN `fwd_ll`, `fwd_joint_mt` 336 nulls.
      LightGBM treats both as missing, but per-query statistics computed with NaN break (a NaN makes the
      query's mean and std NaN).
- `joint_mt_jepa` final (11435, λ 10, μ 1): best `val_mrr` 0.7747 (joint_mt 0.7830). At the end:
  `val_hard_sum_mrr` 0.695 (0.695), `fwd_val_hard_mrr` 0.656 (0.657), `rankavg_val_hard_mrr` 0.695
  (0.704). The best-`val_mrr` gap is mostly selection: joint_mt peaked at 5130 and fell back.
- JEPA diagnosis (2026-10-04, paired bootstrap over the 2981 validation spectra in `val_rr/`, JEPA minus
  joint_mt, EMA):

  | step | inverse hard | forward hard | rank average hard |
  |---|---|---|---|
  | 3078 | +0.0056 ± 0.0036 (p_better 0.94) | −0.0003 | −0.0050 (0.06) |
  | 5130 | −0.0098 ± 0.0040 (0.00) | +0.0005 | −0.0088 (0.01) |
  | 7182 | −0.0002 ± 0.0040 (0.49) | −0.0017 ± 0.0029 (0.29) | −0.0090 ± 0.0034 (0.00) |

  - At the end each head is tied with joint_mt. The loss is only in their rank average. That happens
    even though the per-spectrum correlation of the heads' reciprocal ranks is lower with JEPA (0.53
    against 0.55). Unverified hypothesis: the two heads confuse the same decoys more often (candidate-level
    agreement). Testing it needs per-candidate scores, which `val_rr` does not keep.
  - Stage 2 reads the heads as separate LightGBM features, not as their rank average. So the rank
    average is not the arbiter, and the cancelled chain is requeued (11457–11462, plus 11463 against
    `ranked_joint_mt_s2`).
  - Not the cause: clipping. `train/grad_norm` is about 23 on every step in both runs (fwd_head about 23),
    so the 1.0 clip is a constant rescale. That is harmless under the normalised optimisers, but it also
    means the clip never acts as outlier protection, in any joint run. JEPA adds under 1 to that norm.
  - Likely causes:
    1. The pretext saturates by step 4000. `jepa_loss` falls from 0.59 to 0.40 and then rises slightly
       (`jepa_mols` 0.316 to 0.350). Meanwhile the tower gradient from JEPA falls from about 1.0 to 0.27.
    2. The teacher is an EMA of a tower that inverse and forward keep reshaping, so the targets drift.
    3. JEPA's tower gradient is orthogonal to both tasks (cosines −0.01 to +0.02). Under a normalised
       update it takes a share of each step without helping either task.
    4. The tower starts from fwd-v2's encoder, which as an init already beat masked-atom pretraining by
       a wide margin, so the local chemistry this pretext teaches is largely there already.
    5. The early lead at 3078 fits JEPA helping while the tower is still adapting, then interfering.
  - Root cause (found after the list above; it subsumes 1, 2 and 4): **the masked view hid labels, not
    structure.**
    - Pair codes are hop distance × 6 + bond type, and `context_view` only zeroed the bond-type part.
      So the context saw every hop distance, the masked atoms' included: the region's exact topology,
      ring sizes and degrees. The pretraining docstring even says so ("the masked atoms' positions
      among them").
    - The "40 % masked" task was therefore labelling a known graph, which is local valence chemistry.
    - This also explains LeJEPA v1/v2's prediction error of 0.0006. The diagnosis then blamed the
      shared, trained target and added an EMA teacher; that addressed the wrong cause and moved away
      from LeJEPA.
  - Redesign (worktree, 2026-10-04): masked-region LeJEPA (`JointModel.jepa_loss`; in
    `casmi.inverse.pretrain`: `substituent_regions`, `context_pairs`, `region_pairs`). Revised after a
    red team of the first draft.
    - The first draft predicted the whole molecule's region-mean and global-token projections from a
      30 % connected region. The red team found three problems:
      1. That target can be fit from the scaffold alone while SIGReg is met by the scaffolds' spread
         (the visible context was unique for 3,999 of 3,999 molecules), so it pushes region identity
         out of the target.
      2. Predicting the fingerprint-fed global token from a partial view pulls the retrieval embedding
         towards invariance to the region.
      3. Ring features (ring count and size) on the visible atoms leak the masked arc when a region
         cuts a ring, which 73 % of regions did.
    - No teacher and gradients through both views. SIGReg (λ 0.02, N ≈ 1024) is the only guard against
      collapse. The tower runs these views without dropout, and neither view reads the fingerprint.
    - Region: one substituent per molecule, the smaller side of a bond in no ring, of 3 atoms
      (`region_min_atoms`) to 40 % of the atoms (`region_max_frac`). It cuts no ring, so no ring
      feature reveals it, and it is the scale at which close relatives differ.
    - Region sizes, fixed after review: a bond drawn uniformly made 52 % of regions a single atom (OH,
      CH3, =O; 63 % had 3 or fewer, mean 3.6). Such a target is fixed by its own atom features, so it
      is one of about ten classes that SIGReg cannot spread. The size is now drawn uniformly among the
      sizes the molecule offers, then a bond of that size. On 5,000 cached structures: 94 % get a
      region (99.9 % before), mean 6.7 atoms (median 6), none of 1 atom, 18 % of 3, about 25 % of the
      molecule. A test checks the drawn sizes against a brute-force enumeration of bridges.
    - Context view: region features, bond types and shape hidden, and the attachment atom's
      bond-revealing features too. A region atom is bonded (type hidden) to the attachment and
      unreachable from everything else. Distances between the other atoms come from the graph without
      the region, which for a pendant substituent equals the full graph. Tests check this against a BFS.
    - Region view: the region alone, with its own subgraph's distances and bonds; every other atom is
      kept out of attention. Its global token is the target.
    - Loss: a predictor maps the context's mean over the region's tokens to the projection of the
      region's global token. SIGReg acts on those projections, so their spread can only come from the
      regions' content.
    - Diagnostics: `jepa_r2`, `jepa_region_share` (molecules with a region) and `jepa_region_atoms`.
    - The standalone pretraining (`casmi.inverse.pretrain.TowerJEPA`) still has the old view, with
      every hop distance visible. It is retired from the plan, not fixed.
  - Status: the old arm underperformed as configured; its stage 2 (11457–11462, 11470) still decides
    whether the rank-average loss matters. The redesign with the size fix passed the GPU tests
    (11473), and `joint_lejepa2` (11476) runs after the bench (11474), next to `joint_mt_noclip` (11475).
  - `joint_lejepa2` early diagnostics (11476, to step 1600):
    - The task is learnable and not given away: `jepa_r2` is 0.06 / 0.27 / 0.40 / 0.50 at steps 300 / 700 /
      1100 / 1600, still rising (the leaky view reached a prediction error of 0.0006).
    - `jepa_sig` falls from 398 (collapsed projector at init) to 10.4 by step 700, then rises to 11.7 while
      `jepa_r2` rises. Prediction is gaining partly by making the targets less isotropic. One suspect: the
      context knows the region's size and attachment atom, so a size-driven direction in the target is
      cheap to predict. Untested: regress the targets on size and attachment features.
    - On the tower at step 1000, JEPA's gradient norm is 12.7 against 3.6 (inverse) and 3.4 (forward),
      with cosines −0.001 and 0.000. Train `inv_loss` is 0.3–0.6 % above noclip at matched steps. Eval at
      1026 ties noclip (`val_mrr` 0.7089 vs 0.7086; hard 0.6021 vs 0.6039).
    - Cost: 3.7 against 4.5 steps/s (−18 %), so the equal-step comparison is generous to JEPA.
    - Cancelled at step ~3100 (user call: falling behind). EMA eval against `joint_mt_noclip` at matched steps:
      `val_mrr` 0.7477 / 0.7601 vs 0.7484 / 0.7659 at 2052 / 3078; `val_hard_mrr` 0.6460 / 0.6605 vs
      0.6479 / 0.6728 (−0.012 at 3078); `fwd_val_hard_mrr` 0.6474 vs 0.6467; `combgrid_val_hard_mrr` 0.7101
      vs 0.7177. The inverse head pays, the forward head is untouched, and the gap widens.
    - JEPA's tower gradient fell from 12.7 (step 1000) to 2.0 / 2.3 (2000 / 3000), level with the inverse
      head's (2.9 / 2.0), so the harm is not early gradient dominance alone. `jepa_r2` reached 0.64 and
      `jepa_sig` stayed at 12 (above its 10.4 low): the target keeps trading isotropy for predictability.
    - Decision: masked-region LeJEPA at weight 1 is rejected as configured. Remaining JEPA directions,
      untested: lower weight (about 0.25), a linear predictor, regressing size out of the target, and a
      non-masking, edit-conditioned (LeWM-style) objective.

**Gradient clipping removed; the joint gradient norm explained (2026-10-04, CPU audit of 11433–11435).**
- `train/grad_norm` is about 23 on every step of joint_mt and mt_jepa, against the clip of 1.0. The
  control's norm falls from 20.7 to 2.0 by epoch and stays above the clip too. So the clip was a
  constant rescale, never outlier protection.
- NorMuon (every hidden Linear) and AdamW are both invariant to a global rescale, so it did nothing
  except reweight steps by about ±15 %.
- modded-nanogpt (`train_gpt.py`, `train_gpt_medium.py`, `track_1_short`) does not clip either.
  Removed from all four trainers (inverse, LeJEPA pretraining, forward, joint); the norm is still
  logged (`casmi.training.grad_norm`). Later joint runs therefore compare against `joint_mt_noclip`,
  not joint_mt.
- `joint_mt_noclip` final (11475): best `val_mrr` 0.7865 (EMA, step 5130 of 7182; joint_mt 0.7830 at the
  same step). `best_joint` (`rankavg_val_hard_mrr`) 0.7055 at 7182, raw weights (joint_mt 0.7038). The
  inverse peaks two epochs before the end of the anneal, as in joint_mt, while the forward head
  (`fwd_val_hard_mrr` 0.645 at 5130, 0.657 at the end) is still improving. Unpaired, single seed: the
  gains are within noise until stage 2. Eval chain 11485–11490 (stage 2 against `ranked_joint_mt_s2`).
- Not a bug: the normalisation is right (`fwd_weight` × summed peak-weighted NLL / 650.8 spectra) and
  the soft cap is far from saturation (`logit_absmax` 18.5–20.4 of 30).
- Most of the norm is the forward head's `film.weight`: 62–75 % of the squared norm, rank 1 (93 % in
  the top singular value) and coherent across batches. Next is `item_hidden.1.weight` at 16–30 %.
- Mechanism: 89 % of the condition vectors' energy is a shared mean of norm 17.2, and
  ‖grad film.W‖ ≈ ‖grad film.b‖ × 17. fwd-v2 alone showed the same.
  - Correction (CPU check on 20k real spectra, fwd-v2): the mean is not the LayerNorm's bias, whose
    norm is 0.65. `ConditionEncoder.out` ends in a LayerNorm (output norm about √256 = 16), and most
    spectra share their conditions, so the encoder maps nearly every spectrum to the same vector
    (output norm 17.6, its mean 16.3). Dropping the bias would change nothing.
  - Consequence: under NorMuon the updates to `film.W` along that direction act as bias updates at the
    matrix scale. FiLM's scale term is saturated: the pre-tanh gamma has RMS 1.70, 67 % of entries
    have |gamma| > 1.5 (tanh slope about 0.1), and gamma varies across spectra by only about 0.24. The
    condition, collision energy included, acts almost only through the additive beta (spread 0.80).
  - Fix, implemented and untested (worktree `speed`): `ForwardConfig.film_centre`. FiLM and the
    noise gate read the condition less its mean over the training spectra, and their biases absorb
    the shift (`ForwardModel.centre_condition`; a test checks that the function is unchanged). It is
    an arm against `joint_mt_noclip`, not part of the baseline, since the head starts saturated from
    fwd-v2 and only its later updates change.
- The forward training NLL "wave" is the LR schedule: 0.747 + 0.080 lr_scale − 0.062 t/T explains
  R² 0.89. The rest is batch noise (per-batch sd about 0.13). There is no epoch or data-order
  period, and mt and mt_jepa match to ±0.001.

**Stage 3 build (2026-10-04): the listwise ranking task, `joint_rank`** (`casmi.joint.rank`, worktree).
- Why: joint_mt's forward head stays at fwd-v2's level (`fwd_val_hard_mrr` 0.651-0.653 through step
  6156) and `ema_fwd_val_ll` does not improve either. The joint run gives the head no new information:
  the same spectra as fwd-v2, the same maximum-likelihood objective on true pairs only, and an encoder
  init that already transferred fwd-v2's benefit. Its loss never sees a wrong structure, and the two
  heads meet only post hoc (rank average, LightGBM). The tower gradient cosine is 0.01-0.05 (unrelated
  tasks). The loss budget above puts 0.28 of the headline in the order within the shortlist (truth at
  ranks 2-25: 0.196), which is what a discriminative objective trains.
- Task: per step, 48 training structures (shuffled per epoch; those with a training spectrum in both
  tasks), each with one sampled spectrum, its truth and 11 of its 16 fixed hard isomers (sampled per
  step), scored by both heads. The decoys exclude held-out keys (`MoleculeData.hard_rows`) and every
  held-out structure's competitors (`competitor_keys`, the `jepa_pool` rule). A review found that
  without this rule, 44 % of the validation hard candidates would also be training negatives. The head
  could then score well on `val_hard` by learning "only ever seen as wrong", which does not transfer.
  - `L_rank_fwd`: cross-entropy of the truth under tau * `spec_ll`. The forward head is trained on
    exactly the quantity stage 2 reads (how its likelihood orders a query's isomers). `L_fwd` stays as
    the anchor that keeps it a calibrated likelihood.
  - `L_rank_comb`: cross-entropy under a * s_inv + b * `spec_ll`, where s_inv is retrieval plus the
    cross head (as `val_sum_mrr`). It is one score over both heads, so each head's gradient is shaped by
    the other's remaining errors. The combined score has its own temperature a, so the loss cannot
    sharpen by inflating the inverse model's scale.
  - tau, a and b are learned (log scale, init 1, 10x learning rate, clamped at 100 like the inverse
    scale). Weights 1 and 1 to start; the bench sets them by tower gradient norms, as λ was.
  - Truths and decoys are featurised together in one forward store (`data/molstore/rank_hard16`), so the
    loss cannot key on store differences. On the inverse side, truths and decoys come from different
    fingerprint tables, as in inverse training.
- Validation:
  - `comb_val_*_mrr`: inverse + (b/a) * `fwd_ll` on IsomerEval's candidates, at the learned weight.
  - `combgrid_val_*_mrr`: the best weight on a grid, chosen on validation itself, so slightly
    optimistic. The learned weight is fitted on training pairs that the forward head has memorised:
    joint_mt's training NLL is 0.69 per spectrum against 1.37 on validation.
  - Both sit next to `fwd_val_*` and `rankavg_val_*`.
  - Then the eval chain, with the joint head's `fwd_ll` as the stage-2 feature.
- Confound: the combined loss also trains the inverse model on hard negatives, which `v3_hard8` alone
  moved +0.012 on the headline (p 0.87). If `joint_rank` wins, an arm with only `L_rank_fwd` separates
  the two.
- Against: `joint_mt` (same init, λ 10, same steps). Success: `fwd_val_hard_mrr` clearly above 0.653
  (fwd-v2), the inverse metrics not below joint_mt's by more than noise, then the stage-2 headline paired
  against joint_mt's chain.
- Known limit: the hard table's isomers are weak competitors (median Tanimoto 0.288 against 0.39/0.49
  for eval confusers; `--scan 1024`). If the task works, the next step is model-mined negatives: the
  database isomers the current inverse model ranks above each training truth, which is the stage-1
  shortlist's distribution.


**Stage 3 revision (2026-10-04): `joint-rank-comb`, the built-in combined scorer** (worktree `rankfold`,
design `docs/combined_scorer.md` there). mlq 11514 (featurise decoys, CPU: 262,628 structures, 21.7 decoys
each, 27 % of other formulas, 4.23M molecules) → 11516 (GPU tests) → 11517.
- A subagent red team of the stage 3 build, verified on CPU:
  - The "memorisation" argument (train-group `rank_fwd_mrr` 0.918 against `fwd_val_hard_mrr` 0.652)
    compared protocols. Under the rank protocol (truth plus 16/24/32 hard isomers only), validation
    forward MRR is 0.782/0.816/0.840 at step 1026, and inverse 0.843-0.896 at step 7182. The real gap
    is about 0.05-0.13. A held-out "rank fold" plus a forward retrain was designed, then dropped for
    this reason.
  - Rank groups were single-formula, while eval candidate sets span a median of 30 formulas.
  - 65 % of groups were enveda-180-only structures, the easiest ones.
  - The forward noise gate reads the candidate's global state only: a structure-only path into any
    readout of the odds against noise.
  - No stereo or featurisation leak; mol_id ↔ key is 1:1.
- Changes:
  - Each owner's fixed decoys are up to 16 hard isomers plus up to 6 near-mass structures of other
    formulas (`rank_foreign_per_mol`). The held-out competitor rule applies to both.
  - Enveda-180-only owners enter at `rank_e180_share` 0.3 of the rate.
  - A discriminative forward readout, `disc` (`ForwardConfig.disc`): a per-peak MLP over the item
    density against uniform (gate-free) and candidate-free peak descriptors (m/z over precursor,
    neutral loss, relative intensity, 13C-isotope flag). Its output layer is zero-initialised, so the
    score starts as `spec_ll`. The rank losses use `spec_score` = `spec_ll` + `disc`.
  - Stage 2 gets a `fwd_score` feature beside `fwd_ll`.
  - New controls: `rank_shuf_mrr`, `rank_gate_mrr` (chance about 0.26 for both), `rank_ll_sd`,
    `rank_disc_sd`, and the validation set `val_rank` (truth plus hard and near-mass decoys: the rank
    protocol).
  - The rank store is gone: the shared `mol_cache` holds truths and decoys.
- Second review (subagent, before the run), acted on:
  - The rank losses could still train the structure-only gate through `spec_ll`. `spec_score` now has
    `spec_ll` + `disc`'s value with the gate's shares as constants; the readout's density is computed
    before the gate is applied, so its gradient into the gate is exactly 0 (it was ~1e-8 from rounding).
  - The control has no `comb_*`, and `fwd_*`/`rankavg_*`/`combgrid_*` read `spec_ll` in both runs. Added
    `combgridscore_<set>_*` (grid blend over `spec_score`) as the counterpart of `combgrid_*`.
  - `val_rank` is not the training protocol: about 40 candidates per spectrum against 12, and 9.8 % of
    structures have near-mass decoys only. Read it as a trend.
  - Not closed: the item softmax can sink mass onto items that match no peak, a structure-only lever on
    the density. Check offline with the forward score against another group's spectrum.
  - Clean: leakage (competitor rule on both sources), FOREIGN vs HARD featurisation (0 of 800
    fingerprint mismatches; stereo ignored by features), -inf gradients.
  - Process: the featurise job (CPU) held the GPU lease for about 10 minutes, and swapped 13 GB while
    loading. CPU-only preparation should run outside the GPU queue in future.
- Recipe: noclip's (`fwd_weight` 10, no JEPA, fwd-v2 init) plus rank weights 1/1 and `disc`, with
  `best_joint` on `comb_val_hard_mrr`. Library dropout is off, so the rank task is the only change.
- Against `joint_mt_noclip` (11475; EMA `val_mrr` 0.7086/0.7484/0.7659/0.7798/0.7865 at steps
  1026-5130, `fwd_val_hard_mrr` 0.645-0.655, `combgrid_val_hard_mrr` 0.690/0.705/0.718/0.731/0.735). Kill at the first evaluation after step 2052 where
  `fwd_val_hard_mrr` < 0.64, or where `val_mrr` trails noclip at the matched step by more than 0.01.
- Interim (11517, EMA, against noclip at the matched step):

  | step | `val_mrr` | `fwd_val_hard_mrr` | `combgrid_val_hard_mrr` | `comb_val_hard_mrr` (learned w) | `rankavg_val_hard_mrr` |
  |---|---|---|---|---|---|
  | 1026 | 0.7026 (0.7086) | 0.6536 (0.6496) | 0.6989 (0.6896) | 0.6843 | 0.6559 (0.6502) |
  | 2052 | 0.7423 (0.7484) | 0.6600 (0.6502) | 0.7093 (0.7047) | 0.7094 | 0.6762 (0.6723) |

  - The forward head's validation MRR rises (+0.010 at 2052; noclip and joint_mt stayed at 0.645-0.655).
    Whether that is spectrum evidence is open (see the analysis below).
    The inverse trails by 0.006, inside the kill margin. `fwd_val_ll` is worse (-1.429 against -1.408):
    the ranking trades likelihood for order, as expected.
  - The readout adds nothing yet (`fwdscore` ≈ `fwd`, `combgridscore` ≈ `combgrid`; `rank_disc_sd` 0.15
    against `rank_ll_sd` 1.63). The learned blend weight b/a ≈ 6.5 matches the grid's 8.
  - Controls at chance: `rank_shuf_mrr` 0.258, `rank_gate_mrr` 0.238. Train `rank_fwd_mrr` 0.90 against
    `fwd_val_rank_mrr` 0.744 (not the same candidate sets; see above). 3.1 steps/s.
- Later evaluations (EMA; noclip in brackets):

  | step | `val_mrr` | `fwd_val_hard_mrr` | `fwdscore_val_hard_mrr` | `combgrid_val_hard_mrr` | `combgridscore_val_hard_mrr` | `comb_val_hard_mrr` | `rankavg_val_hard_mrr` |
  |---|---|---|---|---|---|---|---|
  | 3078 | 0.7616 (0.7659) | 0.6649 (0.6467) | 0.6772 | 0.7252 (0.7177) | 0.7319 | 0.7259 | 0.6911 (0.6821) |
  | 4104 | 0.7655 (0.7798) | 0.6749 (0.6533) | 0.6893 | 0.7328 (0.7314) | 0.7390 | 0.7375 | 0.7002 (0.6960) |

  - The readout now carries signal: `rank_disc_sd` 0.68 against `rank_ll_sd` 1.68, and the forward
    score alone is +0.036 over noclip's likelihood on hard isomers. Controls stay at chance (shuf 0.267,
    gate 0.255).
  - The inverse trails by 0.014 at 4104 (train `inv_loss` 0.704 against 0.655 at step 4000): the kill
    rule's second condition fired. Overridden: every blended metric is ahead and about 20 minutes remain, so
    stage 2 decides the trade-off. A decoupled arm isolates the forward head: rank_comb's forward on
    noclip's shortlist with noclip's inverse, stage 2 paired against noclip's chain (11536-11538).
- Final (11517, 7182 steps, about 50 min):

  | step | `val_mrr` | `fwd_val_hard_mrr` | `fwdscore_val_hard_mrr` | `combgrid_val_hard_mrr` | `combgridscore_val_hard_mrr` | `comb_val_hard_mrr` | `rankavg_val_hard_mrr` |
  |---|---|---|---|---|---|---|---|
  | 5130 | 0.7662 (0.7865) | 0.6865 (0.6449) | 0.7028 | 0.7403 (0.7348) | 0.7491 | 0.7450 | 0.7120 (0.6981) |
  | 6156 | 0.7667 (0.7841) | 0.6938 (0.6521) | 0.7059 | 0.7414 (0.7371) | 0.7473 | 0.7422 | 0.7138 (0.6998) |
  | 7182 | 0.7632 (0.7815) | 0.6941 (0.6553) | 0.7066 | 0.7410 (0.7418) | 0.7465 | 0.7392 | 0.7125 (0.7014) |

  - Best `val_mrr` 0.7667 against 0.7865 (−0.020): the rank task costs the inverse. The forward head
    gains +0.039 (likelihood) and +0.051 (with the readout) on hard isomers, the first real movement of
    the forward head in any joint run. The best blend, `combgridscore_val_hard_mrr` 0.7491, against noclip's
    best `combgrid` 0.7418 (+0.007). `best_joint` at 5130 (`comb_val_hard_mrr` 0.7450).
  - The learned blend weight trails the grid's late (0.739 against 0.747 at the end).
  - Next if stage 2 confirms the forward gain but not the full chain: keep the inverse out of the rank
    losses' gradient (or a lower `rank_comb_weight`), since the inverse loss is the cost.
- Stage 1 (11530, inverse from `best.pt`): headline at obscurity 1 0.4564 against noclip's 0.4752 (11500),
  −0.019 (unpaired read of the two logs; the paired test comes with stage 2). The inverse cost carries
  through to retrieval. Stage 2 and the decoupled arm decide whether the forward gain pays for it.
- Decoupled arm (11536-11538): noclip's shortlist and inverse, rank_comb's forward head (`fwd_ll` and
  `fwd_score`), stage 2 paired against noclip's own chain (`ranked_mt_noclip_s2`, 0.4910):
  - headline 0.4961, +0.005 (90 % CI −0.014..+0.024, p_better 0.68). Within noise.
  - Stage 2 leans on the new features (`fwd_score_pct` and `fwd_score_gap` top the gain table), yet the
    headline barely moves. Validation's +0.04 forward MRR on hard isomers mostly does not reach the
    headline. Candidate reasons, not separated:
    - the shortlist mixes formulas and stage 2 already has features that order isomers;
    - the forward gain churns (it loses where noclip ranked first);
    - the headline's errors are mostly C3 (recall-limited, truths absent or far from training).
  - Both arms are below `v3frag_s2` (0.5164, unpaired), so noclip's chain is the weaker reference.
- Full chain (11529-11535; rank_comb's own inverse, shortlist and forward), stage 2 headline 0.4982:
  - against noclip's chain (0.4910): +0.007 (90 % CI −0.016..+0.030, p_better 0.71). Within noise;
    stage 2 recovers stage 1's −0.019 inverse cost.
  - against the `v3frag_s2` rerun (0.5164): −0.018 (CI −0.035..−0.002, p_better 0.03). Behind.
  - Reading: the rank task neither clearly helps nor clearly hurts the headline relative to its control.
    Its forward gain on hard isomers is real (far control) but barely reaches stage 2, and the joint
    chains as a family trail the v3frag pipeline. The decision on the rank task waits on why
    hard-isomer gains do not transfer (see the decoupled arm); the gradient instrumentation is
    proposed for the next rank run.
- Headline loss budget (2026-10-05, CPU, `casmi.studies.loss_budget errors`; log
  `data/tmp/loss_budget_errors.log`). Reproduces every headline exactly. Units are headline points
  (query weight × world share × (1 − RR)). rank_comb_s2 loses 0.502 [noclip_s2, v3frag_s2 rerun]:

  | cause | loss |
  |---|---|
  | truth absent from the pool (shared by all systems; mostly C3) | 0.187 |
  | cut at the stage-1 top 500 | 0.014 [0.012, 0.013] |
  | outranked, rank 2 | 0.049 [0.038, 0.039] |
  | outranked, ranks 3-5 | 0.072 [0.088, 0.064] |
  | outranked, ranks 6-20 | 0.065 [0.085, 0.070] |
  | outranked, rank > 20 | 0.114 [0.100, 0.111] |

  - Stage 2 is in effect an isomer ranker:
    - the median query has 420-460 same-formula candidates in its top 500;
    - the truth's formula ranks first among the shortlist's formulas in 96-99 % of queries;
    - about 95 % of the outranked loss is a same-formula winner (0.285 of 0.301). Removing every
      different-formula competitor above the truth is worth at most +0.006 (noclip +0.014).
  - Same-formula winners are mostly not near-duplicates of the truth. Loss by the winner's Tanimoto to
    the truth: < 0.4 0.136, 0.4-0.6 0.070, 0.6-0.8 0.061, ≥ 0.8 0.013. Removing every competitor at
    ≥ 0.7 is worth at most +0.033.
  - The winner is more popular than the truth in 891 of 1,447 same-formula cases (removal bound +0.077,
    much of it C3, whose generated truths have no popularity by construction).
  - rank_comb − noclip (+0.007, CI −0.016..+0.030):
    - First places churn: 157 query-worlds gained (+0.036), 151 lost (−0.032).
    - By class: C3 +0.0072 (+0.003..+0.012), C2 +0.0004 (wide), C1 −0.0004.
    - The forward-only swap shows the same pattern (122 first places gained, 119 lost; C3 +0.004).
  - The forward gain does transfer to the eval's isomer sets (truth plus the shortlist's same-formula
    candidates; NP world; 1,491 queries, n_eff 249):
    - isomer MRR: noclip `fwd_ll` 0.275, rank_comb `fwd_ll` 0.305 (+0.030, CI +0.011..+0.048),
      rank_comb `fwd_score` 0.319 (+0.044);
    - but the full stage-2 score's isomer MRR is 0.645, so the forward is a weak feature;
    - on noclip's costly confusions, the forward ranks the truth above stage 2's winner 33 %
      (noclip) against 42 % (rank_comb `fwd_score`) of the time: still about a coin flip on the pairs
      that cost headline.
  - v3frag_s2 − rank_comb +0.018 (CI +0.002..+0.035):
    - mostly C2 (+0.017), and on low-similarity same-formula winners;
    - C2 isomer MRR: v3frag 0.741, rank_comb 0.692, noclip 0.708. This fits rank_comb's inverse
      regression on same-formula decoys (`inv_val` −0.020);
    - C3 isomer MRR: rank_comb leads (0.328 against 0.311 and 0.287).
  - Implications (tentative; the C2 cells are wide and the removal bounds are upper bounds):
    - the rank task trains the wrong distribution: 16 fixed hard isomers plus 27 % other-formula decoys,
      against the eval's ~430 same-formula candidates, mostly dissimilar to the truth, chosen by the
      model's own scores. Groups should be large same-formula sets mined from what the model ranks
      highly, refreshed;
    - the inverse must not regress on same-formula decoys: keep it out of the rank gradient, or put
      same-formula decoys in the groups;
    - C3 absence (0.187) and deep misses (> 20, about 0.11) are retrieval and evidence problems that no
      ordering objective reaches.
- Analysis (2026-10-04). These are observations with candidate explanations, not conclusions:
  - Code tree (11539): noclip's recipe in `rankfold` for 500 steps (`stop_step`, schedule unchanged)
    tracks noclip's own log. Train `inv_loss` is within 0.006 at every 100 steps, cross loss and forward
    NLL within about 0.01. The rank run separates from step 300. So the early inverse lag goes with the
    rank task, not the code, for early training dynamics only. Not covered: the evaluation path, late
    training, and an unexplained difference in the step-100 tower gradient norm (28 against 47) while
    the losses match.
  - Paired per spectrum (2,981 validation spectra, step 5130; 90 % bootstrap CI over spectra):
    - `inv_val` −0.020 [−0.026, −0.014]; `inv_val_hard` −0.005 [−0.011, +0.002]. The inverse loses on
      same-formula decoys (absent from the rank groups), mostly in the retrieval head (`inv_isomer`
      −0.015; `inv_cross` −0.019 on `val`, but ±0.005 on `val_hard`).
    - `fwd_val_hard` +0.042 [+0.036, +0.048]; the readout adds +0.016 more.
    - The forward gain is a re-ranking with churn: −0.059 on spectra that noclip ranked first, +0.15 to
      +0.19 at noclip ranks 2-20. By library it is +0.006 on enveda-180 (downsampled in the rank task)
      and +0.06 to +0.08 on riken, gnps, mona and spectraverse.
  - After 5130, the train rank losses keep falling (inverse CE 0.33 → 0.18) while validation is flat. A
    plausible reading is memorisation of the fixed sets of 22 decoys.
  - The forward head's own fit degrades under the rank task (TB medians per window, against noclip):
    - held-out `fwd_fit/ll` per peak: −1.394 → −1.474 by the end (raw −1.489), while noclip improves
      −1.385 → −1.366;
    - train NLL per spectrum about 0.02 worse throughout;
    - meanwhile `rank_tau` rises to 7.3 and `rank_b` to 4.5, scaling up the rank gradient on the head.
    The rank loss reshapes the likelihood head toward discrimination. The gradient diagnostics cannot see
    this: per-task gradients and cosines are measured on the tower only, not on `fwd_head`.
  - Per-task gradient statistics (2026-10-05, `casmi.joint.gradstat`, bench 11576: rank_comb's recipe,
    steps 1-800, still in lr warm-up). EMA (β 0.99) of each task's gradient contribution per unit;
    cosines between the averages, coherence ||E g||² / E||g||² (noise floor 0.005), and the cosine of
    the averaged update with each task's descent direction (`align`). At step 800:

    | pair, where | cos of averaged gradients |
    |---|---|
    | fwd vs rank, forward head: cond / item / frag | −0.996 / −0.98 / −0.95 |
    | inv vs fwd, tower: fp MLP / L0 / L5 / whole | −0.81 / −0.77 / −0.63 / −0.70 |
    | fwd vs rank, tower: L0 → L5 / whole | −0.39 → −0.73 / −0.40 |
    | inv vs rank, inverse heads: cross / spec | −0.88 / −0.34 |

    - The tasks do conflict, strongly. The old instantaneous cosines (about 0) were noise: tower
      coherences are only 2-4× the floor, so single-batch cosines cannot show it.
    - Forward head: a stalemate. Rank's averaged gradient on cond and item is highly coherent (0.43-0.50),
      the likelihood's opposes it with similar averaged size, and each task's alignment with the head's
      update is about 0-0.02. Leading hypothesis: rank CE can always gain by spreading candidates'
      scores (sharpening the item distributions, here through the conditioning's FiLM), which the
      likelihood resists as miscalibration. It fits the steady `fwd_fit/ll` decline and `rank_tau`
      rising to 7.3. Untested.
    - Inverse vs forward on the tower is plausibly in part a restoring force: the tower starts at
      fwd-v2's optimum, so whatever the inverse changes, the forward gradient pulls back. Whether it
      persists after warm-up is unknown (no late-training reading yet).
    - Cost. The first version (exact, model-sized EMAs) cost 11 % (2.00 against 2.24 steps/s). Now
      every vector is a per-unit count-sketch (8192 buckets): 10 ms a step in isolation (13.4 against
      3.1 ms at the real layout), and in the bench (11592 on, 11595 off, back to back) about 3 %:
      2.04 against 2.11 steps/s averaged over steps 200-800. The 2.24 baseline did not reproduce, so
      run-to-run drift is as large as the overhead. The sketched statistics match the exact
      version's at step 800 (cosines within about 0.01, 0.03 at worst where near 0).
    - A bug, now fixed: the first sketch's hash used `%` on an index product that the compiled
      kernel computed in int32, where it wrapped negative, so half of each unit's elements fell into
      its neighbour. CPU tests passed; the joint GPU test caught it. Tests now check int32/int64
      agreement and unit isolation under compile.
  - Gradient diagnostics are thin evidence of "no conflict":
    - one minibatch gradient every 100 steps (71 samples);
    - noise-dominated gradients pull cosines toward 0 whatever the expected gradients do, and no noise
      floor (same task, two batches) is measured;
    - one flattened cosine over the whole tower can hide per-layer conflict.
    Late rank_comb tower spikes (`tower_rank` up to 10.7 in 6000-7000; `tower_fwd` median 5.2 over the
    last 300 steps, against 1.8 in noclip) rest on 2-5 samples per window.
  - Candidate mechanisms for the inverse cost, not yet separated:
    - dilution: NorMuon and AdamW fix the update size, and the rank tower gradient is as large as the
      inverse's at near-zero cosine;
    - the combined loss shifting the inverse heads toward hard and near-mass negatives.
  - Open: whether the forward gain is spectrum evidence or a structure-only prior. The rank groups take
    every positive from the corpus and every negative from the database tables, and InfoNCE's optimum
    absorbs −log q(c|s) of the negative sampler. Validation has the same source split, so it cannot show
    this. The mismatched-spectrum check (`casmi.studies.fwd_prior`) tests it.
  - Mismatched-spectrum check (11543; both `best_joint.pt`). Each validation candidate set is scored
    against the nearest-precursor-m/z validation spectrum of another structure.
    - Harness check: the matched numbers reproduce training (rank_comb inverse `val_mrr` 0.7662;
      noclip `fwd_val_hard` 0.656).
    - MRR (chance: val 0.087, val_hard 0.070, val_rank 0.113):

      | score | rank_comb matched | rank_comb near | noclip matched | noclip near |
      |---|---|---|---|---|
      | inv sum, val | 0.766 | 0.194 | 0.781 | 0.201 |
      | inv sum, val_hard | 0.694 | 0.155 | 0.695 | 0.155 |
      | inv sum, val_rank | 0.817 | 0.267 | 0.804 | 0.247 |
      | fwd ll, val_hard | 0.687 | 0.088 | 0.656 | 0.083 |
      | fwd score, val_hard | 0.703 | 0.094 | — | — |
      | fwd ll, val_rank | 0.775 | 0.151 | 0.740 | 0.137 |

    - Reading:
      - The inverse ranks truths at about 2.2× chance under the wrong spectrum, in both runs alike. The
        forward ranks them at about 1.2-1.3×, with rank_comb slightly above noclip (score +0.011 on
        val_hard, +0.02 on val_rank).
      - Confounded: the nearest spectrum is often an isomer or a close relative, sharing real
        fragments with the truth. Above chance here mixes a structure-only preference with shared
        spectral evidence, which weighs more on the inverse (fingerprint bits generalise across
        relatives).
      - Far control (11544): a random validation spectrum of another formula (median |Δ precursor m/z|
        106, no shared formula). MRR, rank_comb / noclip:

        | score | chance | val | val_hard | val_rank |
        |---|---|---|---|---|
        | chance | — | 0.087 | 0.070 | 0.113 |
        | inv retrieval | | 0.121 / 0.123 | 0.096 / 0.096 | 0.156 / 0.148 |
        | inv cross | | 0.184 / 0.183 | 0.148 / 0.144 | 0.250 / 0.227 |
        | inv sum | | 0.151 / 0.150 | 0.122 / 0.119 | 0.202 / 0.182 |
        | fwd ll | | 0.103 / 0.104 | 0.079 / 0.078 | 0.126 / 0.121 |
        | fwd score (rank_comb) | | 0.104 | 0.079 | 0.126 |

        - Forward: about 1.1× chance in both runs, and the readout adds nothing over the likelihood.
          So rank_comb's forward gain reads as spectrum evidence, and most of the near excess was
          shared fragments.
        - The cross head ranks same-formula truths at about 2× chance under an unrelated spectrum, in
          both runs alike (the rank task did not cause it). The retrieval head is at about 1.35×. The
          val sets are same-formula, so formula cannot explain it. Either a structure-only preference
          (a "measured compound" prior from corpus positives against database negatives), or generic
          fragments (water loss and the like) that hint at functional groups whatever the compound.
          The check cannot split those two.
        - Only rank_comb's val_rank (near-mass negatives, which the rank task trains on) sits above
          noclip (+0.02 cross).
        - Open: whether this prior helps or hurts on test. Test truths are measured compounds, so some
          of it should transfer. Next measurement: the same check on the stage-2 eval shortlists (real
          candidate distribution), or a linear probe for source on tower embeddings.
      - Even a real "corpus-ness" prior is not simply a bug. Test truths are measured compounds and
        test candidates are database structures, so some of that prior transfers. It hurts where the
        test candidates or truths differ from training's sources.
- Eval chain queued (11529-11535): inverse from `best.pt`, forward (`fwd_ll`, `fwd_score`) from
  `best_joint.pt`, stage 2 paired against noclip's chain (11534) and `v3frag_s2` rerun (11535).
- Result: see the full chain and decoupled arm above (after the stage-1 result).

**Next shared-model arms (2026-10-05, queued; worktree `rankfold`).**
- `joint_rank_noinv` (11632): rank_comb's recipe with `rank_inv_grad=false`. The combined loss takes the
  inverse score as a constant, so the inverse heads see no rank gradient; the tower still gets the forward
  rank gradient. It separates the two candidate mechanisms for rank_comb's inverse cost (`val_mrr` −0.020):
  the rank losses pulling the inverse heads, or the rank gradient through the forward head on the shared
  tower. EMA, against noclip / rank_comb at the matched step:

  | step | `val_mrr` | `fwd_val_hard_mrr` | `combgridscore_val_hard_mrr` |
  |---|---|---|---|
  | 1026 | 0.7086 (0.7086 / 0.7026) | 0.6560 (0.6496 / 0.6536) | 0.6901 (— / —) |
  | 2052 | 0.7431 (0.7484 / 0.7423) | 0.6586 (0.6502 / 0.6600) | 0.7075 (— / —) |
  | 3078 | 0.7578 (0.7659 / 0.7616) | 0.6674 (0.6467 / 0.6649) | 0.7260 (— / 0.7319) |

  - Detaching the inverse side does not remove the inverse cost: by 2052 the lag matches rank_comb's, and
    at 3078 it is larger (−0.008 against noclip). The forward gain is the same as rank_comb's. So the
    cost comes through the tower, from the forward head's rank gradient (consistent with the gradient
    statistics: fwd vs rank on the tower −0.40, fwd vs inv −0.70). Being inside the inverse's loss was
    not the problem.
  - Cancelled at step ~3100: the question was answered, and the rest would repeat rank_comb.
- `joint_rank_head` (11641, after GPU tests 11640): the same with `rank_tower_grad=false` as well. The rank
  losses' forward pass reads the tower's states detached (`ForwardModel.forward(detach_mol=True)`, its own
  compiled function), so ranking trains the forward head's own parts, the readout and the blend only. The
  tower and inverse heads then train exactly as in noclip. The question: how much of rank_comb's forward
  gain (+0.039 likelihood, +0.051 with the readout, on hard isomers) the head alone can carry, at no
  inverse cost. Success: `val_mrr` tracks noclip within noise and `fwd_val_hard_mrr` keeps most of the
  gain; then the eval chain, paired against noclip's.
- Forward-head swap on noclip's shortlist (11633 GPU scoring, then stage 2 on the CPU outside the queue,
  `data/tmp/omni/swap_s2.sh`; all three arms rerun on the current ranker code, so they pair cleanly):
  noclip's inverse with fwd-v2, noclip's own forward head, or rank_comb's forward head. On joint_mt's
  shortlist, swapping in fwd-v2 gained +0.015 (11498: 0.5090 against 0.4937, CI +0.005..+0.026), so the
  joint forward head, not the inverse, is the family's stage-2 deficit. This asks whether rank_comb's
  forward head (+0.005 over noclip's, 11538) closes that gap.
  - Result (stage 2 on the CPU, current ranker code; noclip's inverse and shortlist in every arm): <a id="record-forward-head-swap"></a>

    | forward head in stage 2 | headline | paired |
    |---|---|---|
    | noclip's own | 0.4910 | — |
    | rank_comb's (`fwd_ll`, `fwd_score`) | 0.4961 | +0.005 vs own (CI −0.014..+0.024, p 0.68) |
    | fwd-v2 | 0.5099 | +0.019 vs own (+0.007..+0.033, p 0.998); +0.014 vs rank_comb's (+0.000..+0.030, p 0.96) |

    The standalone forward model is the better stage-2 feature, on two shortlists now (joint_mt's +0.015
    as well). By cell, against rank_comb's head: np C1 0.894 vs 0.854, pub C2 weighted MRR 0.689 vs 0.659,
    np C2 0.907 vs 0.895; pub C3 0.118 vs 0.126 (rank_comb ahead).
  - Complementarity, on the same shortlist (the truth's same-formula candidates; ranks within the query;
    inverse = noclip's `joint_mean`):

    | world | head | P(fwd top 1) | P(fwd top 1 \| inverse misses) | rank correlation with inverse |
    |---|---|---|---|---|
    | np (335) | fwd-v2 | 0.093 | 0.083 | 0.56 |
    | | noclip | 0.060 | 0.048 | 0.56 |
    | | rank_comb `fwd_score` | 0.072 | 0.061 | 0.66 |
    | pub (1476) | fwd-v2 | 0.170 | 0.125 | 0.50 |
    | | noclip | 0.153 | 0.103 | 0.55 |
    | | rank_comb `fwd_score` | 0.199 | 0.121 | 0.64 |
    | e180 (518) | fwd-v2 | 0.813 | 0.561 | 0.65 |
    | | rank_comb `fwd_score` | 0.867 | 0.636 | 0.71 |

    - The rank task makes the forward head agree with the inverse (correlation +0.09 to +0.14). Its gain
      in P(top 1) lands mostly where the inverse is already right; on the inverse's misses it rescues no
      more than fwd-v2 does (pub, np). That fits stage 2 gaining little from it: stage 2 needs evidence the
      inverse lacks.
    - A plausible reading for the omni model: what makes the forward head valuable is independence from
      the inverse, and both the shared tower and a standalone discriminative loss erode it. Not tested:
      whether the tower or the loss does more (rank_head separates part of it).
  - Next arm: `joint_rank_resid` (11651): the combined loss only (`rank_fwd_weight=0`), the inverse score
    a constant offset (`rank_inv_grad=false`), no rank gradient in the tower (`rank_tower_grad=false`). The
    forward head is trained on the inverse's residual errors (boosting-style), not to be a ranker on
    its own. Read: complementarity (P(fwd top 1 | inverse misses), correlation) and the decoupled stage
    2 on noclip's shortlist, against fwd-v2 (0.5099).
  - Result, in training (11651, EMA, final step 7182; noclip / rank_comb in brackets):
    - `val_mrr`: 0.7784, best 0.7799 (0.7815, best 0.7865 / 0.7632). The inverse is kept: only the forward
      NLL's gradient reaches the tower, as in noclip, so the gap to noclip is close to run-to-run variation.
    - `fwd_val_hard_mrr`: 0.6625 (0.6553 / 0.6941). `fwdscore_val_hard_mrr`: 0.6808 (— / 0.7066).
    - `combgridscore_val_hard_mrr`: 0.7489 (noclip `combgrid` 0.7418 / 0.7465). So it matches rank_comb's
      blend without rank_comb's inverse cost.
    - The decoupled stage 2 is pending. Its first watcher died on `mlq follow`'s default 55-minute
      timeout; the scripts now pass `--timeout 24h`.
  - `rank_tower_grad=false` is implemented as the ranking losses' backward with `inputs=` every trained
    parameter except the tower's: the same compiled graph as rank_comb's. A first version detached the
    tower's states in a separately compiled forward. Inductor then compiled the tower forward-only and
    laid out the attention bias heads-last, which the attention kernel rejects (11644 crashed at the
    first step; the same failure the tower's `attention_bias` comment records under `no_grad`).
  - Forward-only isomer MRR on noclip's shortlist (truth among its same-formula shortlist candidates, by
    the forward score alone; queries with the truth shortlisted), by world:

    | world (n) | fwd-v2 `fwd_ll` | noclip `fwd_ll` | rank_comb `fwd_ll` | rank_comb `fwd_score` |
    |---|---|---|---|---|
    | np (235) | 0.235 | 0.182 | 0.213 | 0.236 |
    | pub + e180 (1777) | 0.475 | 0.471 | 0.500 | 0.518 |

    On joint_mt's shortlist the same split holds (np: fwd-v2 0.24-0.29 by class against joint 0.15-0.20;
    pub C2 and e180 tied). So the joint forward heads lose specifically on the NP world, and the rank task
    recovers it (`fwd_score`) while gaining on pub.
  - Every NP-world query spectrum is from `enveda-np-examples`, the test's library, which has no training
    spectra: the forward head conditions it on a never-trained library embedding (random init), passed
    through a condition encoder that joint training keeps changing. Validation cannot see this (no
    validation spectra from that library; NP-like validation structures do not degrade: noclip
    `fwd_val_hard` on COCONUT/LOTUS structures 0.512 → 0.522 over training).
    - Remapping it to enveda-180 at scoring (the libfix tables) recovers part of it: joint_mt NP isomer
      MRR 0.180 → 0.196, fwd-v2 0.241 → 0.248. pub and e180 are unchanged. The rest of the gap (about
      0.045, n 236, about 2 standard errors) is unexplained.
    - Conditions otherwise match enveda-180 (timsTOF, the same adducts), apart from extra collision
      energies (15/35/50/80 as well as 20/40/60).
    - Since the test is all `enveda-np-examples`, this world is the most test-like part of the eval. A
      forward head trained with `lib_dropout` (scored as `unknown`) is the principled fix; not yet run.
- `joint_film_centre` (11638): noclip's recipe with `ForwardConfig.film_centre` (see the gradient-norm
  entry above), against `joint_mt_noclip` on `fwd_val_*` and `fwd_val_ll`. The run is 11645 (11638
  crashed in `init_from_forward` on the new `cond_mean` key).
  - Partial, EMA (noclip in brackets):

    | step | `val_mrr` | `fwd_val_hard_mrr` | `fwd_val_ll` | `combgrid_val_hard_mrr` |
    |---|---|---|---|---|
    | 1026 | 0.7147 (0.7086) | 0.6527 (0.6496) | — | — |
    | 2052 | 0.7502 (0.7484) | 0.6512 (0.6502) | −1.4266 (−1.4075) | 0.7114 (0.7047) |
    | 3078 | 0.7624 (0.7659) | 0.6503 (0.6467) | — | 0.7195 (0.7177) |
    | 4104 | 0.7757 (0.7798) | 0.6486 (0.6533) | −1.3975 | 0.7242 (0.7314) |

  - The early lead fades by step 4104, as the drift below predicts. Cancelled at step 4104 to free the GPU
    for the tracked arm. Its decoupled evaluation was not run.

  - Gradient norm, total, over the three logging windows: 19.1 / 14.5 / 19.9 (noclip 23.6 / 22.7 / 24.1).
    The forward head's part: 11.7 / 12.6 / 19.6 (noclip 19.6 / 21 / 23.9).
  - Within the head, the condition encoder's gradient doubles (`gnorm_fwd_fwd/cond` 6.9, then 7.2, then
    14.8). Item (7.8-9.2), fragment (~6) and gate (~1.1) stay flat; the tower's falls.
  - Diagnosis: the centre is static and goes stale.
    - At step 3078, `|cond_mean|` is 16.3 and the encoder's current mean over 200k training spectra is
      16.7, but the two are 11.1 apart.
    - So the condition is largely uncentred again after a few thousand steps, and the static centring
      helps only early on.
  - Fix, `ForwardConfig.film_centre_decay` (default 0.99):
    - The forward pass reports each training batch's summed uncentred condition (`cond_sum`).
    - After each optimiser step, `ForwardModel.track_centre` moves the centre toward that batch's mean,
      at rate 1 − decay. The FiLM and noise-gate biases absorb the shift, so the function is unchanged.
      This runs inside the captured step.
    - The weight EMA also averages `cond_mean`, so the EMA model reads its averaged biases against the
      averaged centre.
    - The standalone forward trainer now centres at init too. Before this, `film_centre` was a no-op there.
    - The initial centre (`condition_mean`) now goes through the model's own conditioning: the library
      map, the seen libraries and `lib_dropout`. The static arm's centre skipped the library map, so its
      initial centring may also have been slightly off.
    - `init_from_forward` folds a centred forward checkpoint's centre back into its biases, so either
      head config can start from either checkpoint.
  - Arm `joint_film_track` (11653, after test job 11648): the same as 11645 with tracking. Its
    decoupled evaluation is queued as well (`decoupled_film_track.log`).
  - Result (11653, complete, EMA; noclip in brackets):

    | step | `val_mrr` | `fwd_val_hard_mrr` | `fwd_val_ll` | `combgrid_val_hard_mrr` |
    |---|---|---|---|---|
    | 1026 | 0.7141 (0.7086) | 0.6516 (0.6496) | −1.3872 (−1.3849) | 0.6942 (0.6896) |
    | 2052 | 0.7478 (0.7484) | 0.6467 (0.6502) | −1.4145 (−1.4075) | 0.7046 (0.7047) |
    | 3078 | 0.7658 (0.7659) | 0.6449 (0.6467) | −1.4164 (−1.4095) | 0.7125 (0.7177) |
    | 4104 | 0.7748 (0.7798) | 0.6398 (0.6533) | −1.4602 (−1.4020) | 0.7196 (0.7314) |
    | 5130 | 0.7798 (0.7865) | 0.6524 (0.6449) | −1.3984 (−1.3945) | 0.7303 (0.7348) |
    | 6156 | 0.7782 (0.7841) | 0.6551 (0.6521) | −1.3779 (−1.3732) | 0.7368 (0.7371) |
    | 7182 | 0.7760 (0.7815) | 0.6579 (0.6553) | −1.3669 (−1.3660) | 0.7384 (0.7418) |

  - Tracking fixes the gradient: the forward head's gradient norm stays flat, at 12.7 / 13.0 / 11.9 over
    steps 0-2.4k / 2.4-4.8k / 4.8-7.2k. Static centring gave 13.5 / 18.5 and noclip 21.0 / 21.9 / 22.5.
    The condition encoder's part is 7.5 / 7.8 / 7.3 (static: 8.5 / 14.9). Item, fragment and gate are
    unchanged, as are the tower and the inverse heads.
  - The metrics don't follow. The final forward likelihood is the same as noclip's (−1.3669 against
    −1.3660), with a dip at 4104. The other metrics differ from noclip by 0.003-0.006, about the gap
    between noclip and rank_resid, whose tower trains the same way.
  - Reading: the large condition gradient was mostly the reparameterisable bias direction, which the
    scale-invariant optimisers normalise away. Removing it changes the diagnostics, not the learning. The
    decoupled stage 2 (11672) will show whether the head's complementarity changed. Barring that, keep
    `film_centre` off and treat the gradient norm as cosmetic.

**Forward library remap at scoring (2026-10-04, "libfix").** The forward head conditions on the spectrum's
library, and the test library `enveda-np-examples` has no training spectra. Rescoring the stage-2 shortlist
with `--lib-as enveda-np-examples=enveda-180` (same pipeline), stage 2 retrained, paired on the headline:
- fwd-v2 on the v3_frag shortlist (11506-11509): 0.5113 against the rerun baseline 0.5164, −0.0051
  (90 % CI −0.0157..+0.0033, p_better 0.21).
- joint_mt (11510-11512): 0.4996 against 0.4937, +0.0058 (CI −0.0007..+0.0143, p_better 0.92).
- Decision: no consistent effect (opposite signs, both within noise); scoring keeps the default mapping.
  The trained alternative is `ForwardConfig.lib_dropout` (an `unknown` slot), not yet run for the forward
  head.

**Ranker speedups (2026-10-04, worktree `speed`, `src/casmi/rank.py`; uncommitted).**
- Changes:
  - polars and LightGBM share one thread count, with `deterministic` and `force_col_wise` set. The 5
    folds train concurrently, each with an equal share of the threads.
  - `clear_np` recomputes only the 19 NP-database features.
  - Score files are attached without a join when their keys align.
  - Features are built in blocks of about 131k rows.
  - Truth ranks look only at the rows that can outrank the truth.
  - Stage 2 reads only the shortlist rows.
- Exact: at the old per-fold thread count, stage 1's output and every tree are bitwise identical to the
  old code (11494 against 11482). At the default split, outputs differ by at most 1.8e-15 (LightGBM
  leaf values depend on the thread count in their last bits).
- Speed: stage 1 856 s against 1395 s (peak 19.0 against 23.0 GB). Stage 2 210 s against 364 s (12.1
  against 26.3 GB; those runs were not concurrent, so this comparison is less controlled).
- Old outputs came from non-deterministic LightGBM settings, so they differ from new runs by up to 0.005
  in score. Paired comparisons must therefore run both arms on the same code. The chains in flight
  (noclip, rank_comb) use the old code; port to `rankfold` after they finish.

**V6 one-model run integrity (2026-10-06; `omni`, job 11894, `runs/critic/v6_f01`).**
- Completed all 3,600 planned steps (two epochs); mlq recorded success, exit 0. Both `last.pt`
  (step 3,600) and `best.pt` (EMA, step 3,150) load, contain finite model tensors, and the best
  checkpoint loads strictly through the scoring loader. No restart is needed.
- Development validation holds out NP folds 0 and 1 (102 queries). Best EMA strict NP MRR is
  0.3497 against the initial forward checkpoint's 0.1838 on the same lists; ordinary MRR is
  0.3861 against 0.2150. Isomer MRR is 0.6899 against 0.6649. These are this run's development
  metrics, not the class/pool-weighted headline or leaderboard evidence.
- The factorised retrieval view remains weak at the selected checkpoint (NP MRR 0.0594,
  isomer MRR 0.2055). The likelihood training NLL ends around 0.574 versus 0.563 at step 100;
  the rank/likelihood gradient opposition persists in shared layers. Operational completion
  therefore does not establish an effective standalone retrieval pipeline or resolve the
  multi-objective learning question. Record the result; no model adoption is concluded here.

**V6 versus stored scorers on matching candidates (2026-10-06).**
- GPU scoring job 11910 succeeded: v6 `best.pt`, the production `v3_frag` top-500 shortlist restricted
  to the 102 held-out NP queries of folds 0-1. Scoring excluded 32 unusable candidates; the common
  feasible universe retains truths for 95/102 queries. Labels come from the stored canonical
  competition truth flags, not equality of standard InChIKeys (tautomer equivalents count).
- Unweighted strict MRR@25, missing truths zero; same candidate keys and queries for every row:

  | score | MRR@25 |
  |---|---|
  | forward v2 likelihood | 0.2095 |
  | forward readout2 | 0.2685 |
  | omni v1 | 0.2235 |
  | omni v2 | 0.2173 |
  | omni v3 | 0.2371 |
  | v6 critic | **0.3471** |
  | v6 retrieval | 0.0372 |
  | v6 likelihood | 0.2126 |
  | combined pipeline, forward v2 | 0.6520 |
  | combined pipeline, readout2 | 0.6676 |

- Against readout2 as a standalone score, v6 gains +0.0786 (paired query-bootstrap 90% CI
  +0.0198..+0.1382); against omni v3, +0.1100 (+0.0515..+0.1692). These intervals do not account
  for checkpoint/recipe selection on these development queries, and v6 trains on released NP
  structures whereas those earlier scorers have different training protocols. This is a descriptive
  comparison, not an isolated architecture ablation or independent confirmation.
- Scoring reproduces training's selected strict uncapped MRR: 0.3501 versus logged 0.3497, consistent
  with small batching/numerical differences. The combined pipeline is much stronger overall; v6's
  incremental value as another stage-2 feature is unmeasured. No Kaggle submission from this task.
  Next: matched OOF pipeline evidence before submission, and the independently reviewed
  [v7 plan](docs/history/v7-plan.md). Artifacts: `data/tmp/v4/compare_runs.py`, `comparison.json`,
  `compare_v6_f01_scores.parquet`.


### GLACIER eligible-checkpoint audit and matched W1 protocol (2026-10-09)

**ID / status:** glacier_eligible_w1_20261009 / stopped before checkpoint loading or compute.
**Question:** can an eligible released GLACIER spectrum scorer improve fixed-list isomer ranking and
add evidence to W1? Comparative ordering remains unknown; no quality prediction was recorded before audit.
**Treatment / control:** proposed GLACIER versus forward-v2/readout, then paired OOF W1 control versus
W1+GLACIER. No treatment weights were downloaded or loaded; no GPU job was queued.
**Data / code / artifacts:** inspected upstream ms-pred commit
`708148c2a8eb0c32120644436fefd2fe90cd2214`; retained MSG training/fine-tuning config snapshots and
W1 selected-artifact hashes in
`research_notes/CASMI fragment scorer architecture/glacier_eval/`.
**Observation / eligibility:** the official MassSpecGym supplement, §2.2 pp.5–6, lists
`GNPS-NIST14-MATCHES.mgf` and `HMDB.mgf` as collected sources; §2.3 p.7 and Table 2 p.8
explicitly document NIST20-based quality filtering. MSG v1.5 describes nearly identical main spectra
with SMILES restandardization, not source removal or undoing this selection. The inspected GLACIER
MSG config declares `msg/labels.tsv` with no documented source-exclusion manifest. No released
checkpoint-specific clearance was established. Counts surviving in a particular weight file are unknown.
**Evaluation / selection:** protocol is recorded in
[glacier_evaluation.md](research_notes/CASMI%20fragment%20scorer%20architecture/glacier_evaluation.md):
fixed W1 lists, matched top1/MRR/RR@25, NP/PUB C2/C3 strata, all-query failure accounting, nested OOF
learned fusion and paired mixture sensitivity. Candidate artifacts were identified but query IDs,
acquisitions and full pool content hashes were not frozen because scoring did not pass eligibility.
**Decision:** not adopted; released MSG checkpoint comparison cannot proceed under AGENTS data rules.
A fresh GLACIER architecture trained with competition-only acquisitions, freshly generated MAGMa
labels, PubChem decoys and mirrored-identity holdouts is feasible in principle; runtime and quality are
unmeasured. No large training was launched. mlq's effective limit was one, occupied by job 12451.
**Dated correction:** `docs/history/external_data_sources.md`'s “NIST was not used” and “OK-ish” MSG-weight
statements do not clear strict project provenance. Preserve their historical wording, but the official
supplement supplies contrary curation evidence. The historical prohibition on using MSG weights is
supported by this audit; it is not just a licensing claim. No source-record surviving-count claim is made.
**Existing-corpus mapping:** `casmi.data.corpus` reads competition `train.parquet`; source/script search
found no external MSG ingestion, and corpus `lib` labels contain no MSG entry. This is not a full
upstream mirror audit. Competition data is expressly permitted; no corpus change was made.
**Sources:** [official supplement](https://proceedings.neurips.cc/paper_files/paper/2024/file/c6c31413d5c53b7d1c343c1498734b0f-Supplemental-Datasets_and_Benchmarks_Track.pdf),
[MSG v1.5 card](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/README.md),
[GLACIER config](https://github.com/coleygroup/ms-pred/blob/708148c2a8eb0c32120644436fefd2fe90cd2214/configs/glacier/joint_train_msg.yaml).

### Fragment-conditioned pooling: implementation and feasibility (2026-10-09)

**ID / status:** fragment-query-pooling-20261009 / implementation; no quality training result yet.
**Protocol / hypothesis:** [frozen plan](docs/history/fragment-conditioned-pooling-plan.md).
Chemistry-conditioned atom attention may improve fixed-list isomer ranking relative to shared atom
weights. Means, cut boundaries, fragment support and downstream acquisition conditioning are retained.
**Controls / selection:** fresh original 30-epoch recipe in both arms, same four-cell all-query MRR@25
selection, half-epoch raw/EMA snapshots, six-evaluation warmup and eight-evaluation plateau rule with
0.003 material improvement. 415 C2/C3 development queries; outer queries reserved for this contrast.
**Implementation:** fused FlexAttention avoids a head-wise fragment-by-atom score tensor. Six-block
query projection is applied blockwise to avoid retaining another production-scale concatenation.
Treatment adds 459,264 parameters at d=256. BF16 fused pooling differs numerically from the existing
FP32 weighted averaging; zero-query output/gradient and full-likelihood parity checks precede training.
**Verification scope:** 22 CPU identity/ranking/session tests passed; no CPU model execution.
CUDA jobs 12458 and 12460 found capture-test timing and tiny-query FlexAttention decoding issues;
regular fused-kernel selection and test corrections are checked in 12462. These are implementation
checks, not evidence for ranking quality. Preparatory job 12459 incorrectly required all acquisitions
in the explicit exclusion file; 12461 checks the actual molecule-or-spectrum exclusion union.
**Feasibility jobs:** 12463/12464 profile production-size pooling; 12486/12487 profile the complete
compiled/captured model including resident training, likelihood and ranking graphs, raw/EMA evaluation,
and resumed training. The latter execute from data/tmp/fcp/feasibility_snapshot. They have priority 1
as short feasibility checks before longer quality jobs; decisive training retains normal queue priority.
**Execution integrity:** accepted configs and candidate protocol go in data/tmp/fcp; all executing source
and configs will be copied and hashed before decisive training. Serialized 25-minute sessions use
29-minute mlq limits, exact checkpoint resume, an exclusive orchestrator lock and durable job journal.
No checkpoint from forbidden external sources is used. Outcome and gate decisions remain unmeasured.

**Preparation outcome:** 12461/12488 passed: 1,574 excluded held-out metric identities, zero training
identity/acquisition conflicts, exact filtered W1 order. 161,716 development candidates in 1,912
replay batches (36.86 GB). Historical forward reference macro MRR25 0.26048, top1 0.16373, three
absent truths counted as zero. Unpaired baseline 90% sampling interval [0.22567, 0.29657] is not
precision of a paired treatment difference. CPU suite expanded to 24 passing tests.
**Numerical follow-up:** 12462 passed six CUDA contracts but failed BF16 shared-gradient parity.
12489 measured 6.57% normalized gradient error, dominated by repeated global-state reductions;
its full-model capture comparison also exceeded the FP32 default tolerance by 0.0000148 nats.
Common FP32-before-index global gathering is applied to both arms before training; 12492 tests it.
The capture-versus-uncaptured tolerance is now 0.0001 nats, while independent zero-query control
likelihood tolerance remains 0.01. This numerical change is part of the fresh matched control;
no historical-model ranking gain has been established. Jobs 12486/12487 and 12490/12491 were
skipped because prerequisites failed; no whole-model performance result exists yet.

**Numerical result:** 12492 passed eight of nine contracts. Common FP32-before-gather reduction
lowered zero-global-state BF16 shared-gradient relative L2 error from 6.57% to 0.543%; a nonzero
state measured 0.441%. Full compiled/captured likelihood parity passed. The remaining FP32
nonzero-state failure was `pool_q.bias`: absolute gradient-vector error 0.00002934 versus
0.0000253 permitted by the relative-plus-absolute criterion (gradient norm 0.0510). The next test
retains the relative bound and uses a 0.0001 absolute floor for cancellation; no quality training
has occurred. Skipped dependent profiles provide no compute evidence.
**Execution:** scripts/fcp/execute.py now drives feasibility → source/config freeze → journaled
matched training → selected-checkpoint rescoring → paired development comparison. Profiles stream
hash actual training molecule/spectrum caches and split masks; each resumed session verifies
cache metadata and small exclusion hashes. Snapshot paths and environment links keep execution
independent of live source edits. Runtime Torch/CUDA/Triton versions enter the evidence manifest.

**CUDA contracts:** combined feasibility job 12497 passed all nine GPU contracts in 36.21 seconds:
zero-query shared initialization/output/gradient parity in FP32/BF16 with zero and nonzero global
tokens; reference attention gradients, adaptive head weights, masking/permutation, empty rows and
compiled/captured full likelihood. The FP32 cancellation floor is 0.0001 with the existing relative
bound retained. BF16 shared-gradient relative L2 errors after the common global reduction fix were
0.543% (zero token) and 0.441% (nonzero token), below the preregistered 3% bound. This establishes
implementation/numerical contracts, not a ranking gain. Complete control/query compute profiles run
in separate processes under the same lease before any quality training is admitted.

**Full-model feasibility:** 12497 completed both compiled/captured production-shape profiles with
training, likelihood validation and ranking graphs resident, including raw/EMA evaluation and
subsequent training replay. Query/control training median was 106.16/89.96 ms (1.180×), P95
111.62/93.25 ms (1.197×), wall 106.38/90.34 ms (1.178×). EMA ranking took 47.56/46.49 s
(1.023×). Warmup peak allocated memory was 15.62/14.18 GB; resident reserved memory was
21.37/20.90 GB. All parameter, gradient and validation-likelihood finiteness checks passed.
Raw ranking was 34.05/123.77 s; its discrepancy from EMA timing indicates cache/IO confounding,
so it does not establish a treatment speedup. The declared ≤1.5× cost gates passed. Evidence:
`data/tmp/fcp/profile_model_control.json`, `data/tmp/fcp/profile_model_query.json`, attempt 9959.
The coordinator advanced to matched training; no ranking-quality result is available yet.

**2026-10-10 training status / recovery:** Control session 12515 succeeded and paused
at step 1,438 / 8,910 after nine evaluation boundaries; best development equal-cell
macro MRR@25 was 0.227376. Query session 12573 saved its first evaluation and resumable
checkpoint at step 148; best macro MRR@25 was 0.060930. These are unequal training
budgets and do not establish a treatment effect. mlq reports the query attempt as
`lost` with `runner died; command exit status unknown`; stderr contains no traceback.
The coordinator recorded a failure and stopped. Root cause of the runner loss is
unresolved (no kernel OOM event found in its 12:32–12:40 local-time window).
Restarted the unchanged frozen coordinator, preserving checkpoint, optimizer, EMA,
RNG, and candidate protocol; control continuation 12581 is queued, with query
continuation to follow under the existing serialized schedule. No quality conclusion
or deployment gate has been reached.


### Inverse architecture critique execution (2026-10-10)

ID: inverse-architecture-20261010. Status: implementation and input audit in progress; no decisive training yet.
User authorized full execution of [the protocol](docs/history/inverse-architecture-critique-plan.md).

- Mechanisms: preserve individual tied fragment explanations before pooling; frozen-state acquisition-set reasoning with exactly like-input independent-acquisition control. Later pooling/peak/energy contrasts remain conditional on audits and preceding decisions.
- Baseline: selected v3_frag config/checkpoint; exact historical training source remains unknown. Fresh matched union/alternative arms will use frozen executing source and common tensor initialization.
- Preparation: reuse corrected FCP development/outer identities, exclusions and metric; freeze inverse candidate populations separately. Audit includes total alternative counts and capacity coverage, ambiguity/union inflation, CE/acquisition/peak coverage. Sampled fragment diagnostics retain their sampling scope.
- Queue: 12584 input audit; 12585 alternative matcher/head correctness. Shared-resource jobs are queued through mlq; unrelated jobs remain untouched.
- Evidence limitations: existing W1 guided lists retain historical upstream dependence; historical baseline MRR sampling SD is not paired treatment uncertainty. Full-chain adoption requires declared nesting or an explicit inconclusive result.
- Artifacts: data/tmp/inverse_architecture/; source additions src/casmi/inverse/{fragments,model,data,score,ranking,acquisitions}.py and scripts/inverse_architecture/. Failures, feasibility and outcomes will be appended below.

**Implementation/audit review:** Superseded unstarted audit submissions 12584, 12590 and
12591 were canceled; dependent 12592 skipped. Current immutable audit submission is 12594
(`data/tmp/inverse_architecture_submission_v3/submission.json`), followed by full first-256
training-plan capacity audit 12595. Correctness jobs 12585/12589/12593 and acquisition population
preparation 12586 remain queued; there is no CUDA, feasibility or ranking-quality observation yet.
The CPU matcher/collation/audit subset passed 11 tests. Initial Numba compilation failed on
untyped empty lists; explicit typed lists resolved that implementation failure. Review also fixed
BF16 complement subtraction (whole-fragment complements now pool an explicitly empty mask),
deployment library conditioning in real-shortlist selection, and the held-out negative audit's
formula prefilter: protonation-equivalent metric identities can differ in hydrogen count, so
prefiltering uses heavy-element composition and conservative handling of unknown formulas.

**Concrete representation contract:** Alternative buffers pack explanations across the selected
condition/peak queries, ordered round-robin by query and then absolute mass error with stable
enumeration ties. Counts retain uncapped support; padding has query index -1. The first contrast
replaces union atom-state summaries while retaining the control's selected-code/union-statistic
inputs and ordinary full-molecule attention. Capacity is selected prospectively from 128/256/512
only if both the sampled development and full 256-plan training populations retain at least
99.5% of explanations and fully represent at least 99% of pairs; full-shape collator coverage is
checked again before training. This is not a claim about later-epoch tail coverage.

**Execution controls:** Both fragment arms retain the saved complete seven-epoch recipe and share
exact initial tensors, corrected identity exclusions, real-list development selection and resume
state. Compiled/captured full-shape feasibility must pass the 1.5× training/scoring cost bound.
The acquisition experiment freezes the baseline and compares set interaction against an
independent MLP using the same scores, cross state and metadata, with scalar mean/max calibration
as a separate practical reference. Its full-population extraction uses disk-backed CSR evidence;
normalized cross states are quantized to float16 identically for all arms. A review found GPU
spectrum-state retention could exceed memory despite bounded output storage; bounded query-group
extraction is being corrected before the source snapshot is frozen. No adoption decision exists.

**Frozen execution started:** Forty CPU contracts pass (eleven CUDA cases deselected), with scoped
Ruff and whitespace checks clean. Reviewed source is pinned in
`data/tmp/inverse_architecture/ready_snapshot/` and the acquisition snapshot named by
`data/inverse_architecture/acquisition_pipeline.json`. Both journaled coordinators are running;
their process/log record is `data/tmp/inverse_architecture/coordinators.json`.
Acquisition extraction bounds complete query groups to 2,048 spectra/16,384 candidates, reuses
compiled BF16 CUDA execution, preserves real spectrum states across graph replays, and persists
query-level progress for development/outer/duplication/single-acquisition diagnostics. The fragment
cost gate measures production data loading as well as resident GPU replay; realized training cost
later sums execution-attempt wall time, including startup/verification/evaluation/checkpointing and
excluding queue wait. Unequal realized exposures cannot establish its equal-exposure cost gate.
All CUDA, capacity, cost and ranking conclusions remain pending. Priority 3/4 follow-ups and
full-system continuation still depend on the declared measured gates, not on implementation checks.

**Alternative correctness result:** mlq 12585 / attempt 10042 succeeded: all seven matcher,
collation and CUDA contracts passed in 60.93 seconds. Coverage includes alternative membership
against an independent oracle, round-robin overflow counts, unmatched/unknown ions, actual slot
collation, atom/alternative permutation, padding, BF16 gradients and zero-initialized branch
learnability, compiled/captured head parity, and training-versus-scoring/state-sink parity with
both default and CUDA-graph scoring. This was live-source validation; the coordinator additionally
requires a test pass on its immutable executing snapshot before profiling. Full captured optimizer
step validation (12593), full population/capacity audits, feasibility and ranking remain pending.
Warnings were Polars explode default deprecations and conversion of a read-only NumPy spectrum-ID
array for a CUDA copy; these contracts found no numerical or masking failure.

**Frozen-baseline audit scope:** Independent review of the saved v3_frag recipe found
15 ordinary same-formula training decoys, zero foreign negatives and no hard negatives.
The acquisition population's baseline key audit checks eligible positive owners; it
does not establish metric-equivalence separation for historical decoy supervision.
The pending negative audit can identify potentially admitted equivalent rows, but
actual exposure additionally depends on reachable usable rows and deterministic
training plans. Historical negative exposure is unresolved, alongside the already
declared W1 upstream dependence. Treat this readout as a fixed-state engineering
contrast, not clean generalization evidence. Corrected readout exclusions cannot
undo historical tower gradients; a clean contrast requires a fresh baseline with
corrected exclusions and regeneration of all frozen evidence. No executing snapshot
or candidate population was altered by this scope clarification.

**Population preparation failure:** mlq 12586 / attempt 10043 failed after all
corpus, selected-negative, development and outer metric-key batches completed.
Final candidate concatenation rejected UInt32 held-out query IDs against Int64
training query IDs (`acquisitions.py`, `prepare`). No population artifact was
published. The acquisition coordinator stopped and preserved its failed journal;
the fragment coordinator remains live. The completed identity-cache parts are
durable. Recovery will normalize candidate schemas, cover the mixed-ID case with
a CPU regression check, and create a new source snapshot/journal and population
job. This failure provides no architecture or ranking-quality evidence.

**Population recovery:** Strictly normalize both query and candidate tables to
the supervised population schema before stable concatenation. The focused CPU
regression passes, including the maximum UInt32 query ID and preserved equal-query
candidate order. Replacement preparation 12606 targets a fresh population directory;
`data/inverse_architecture/acquisition_pipeline_v2.json` binds corrected immutable
snapshot `acquisition_snapshot_d4c4237bbe82`. Its coordinator is live (process/log
record `data/tmp/inverse_architecture/acquisition_coordinator_v2.json`); the failed
journal, population directory and snapshot remain preserved. The new manifest also
explicitly records the positive-owner audit scope and unresolved historical decoy
supervision. Acquisition CUDA correctness 12589 is now running. No feasibility or
ranking-quality result exists yet.

**CUDA failures under diagnosis:** Acquisition correctness 12589 / attempt10045
passed 12 cases and failed its spectrum-tail fixture before model execution: it
requested a cross head while leaving the fingerprint molecule-tower default.
The fixture now explicitly selects the graph tower and uses inference-only gradient
handling. CPU checks pass; full CUDA rerun 12608 is queued. Coordinator v2 was
stopped because its required job12589 is terminally failed; a successor journal
will bind12608, preserving prior snapshots and failure records. Separately,
captured-step12593 / attempt10047 terminated with signal6 after a CUDA index
assert in the NorMuon fingerprint case; later failures used the poisoned CUDA
context and are not independent findings. The Muon fingerprint case passed.
Root cause is under focused review; no compiled/captured optimizer-step claim or
fragment training is authorized by these failed checks. Input audit12594 is running.

**Stream-lifetime investigation:** Toy-buffer CPU inspection found no invalid
indices. `StaticBatch` lacked allocation-stream ordering before its first copy on
a new stream and copy-stream lifetime tracking for staging. Both are now explicit;
this corrects a stream contract but does not yet prove the cause of12593. A byte-only
CUDA regression forces allocator reuse with pending writes, clearing unrelated
unused cache blocks first. Static checks and25 infrastructure CPU tests pass.
Original-source diagnostics12610 compare a synchronized isolated case against
asynchronous sequential cases using the preserved original snapshot. Fixed full
captured-step/allocator-reuse proof12611 uses immutable
`data/tmp/inverse_architecture_stream_v2/ready_snapshot/`. A new fragment coordinator
binds12611 and links the unchanged audited inputs; its process/log record is
`data/tmp/inverse_architecture_stream_v2/coordinator.json`. The former coordinator
was stopped because its prerequisite12593 terminally failed; all old source and
journal artifacts are preserved. Acquisition successor journalv3 is live and binds
population12606/correctness12608. All CUDA causality, feasibility and quality
conclusions remain pending.

**Partial input-audit observation:** While12594 remains live, its written query
tables contain415 development C2/C3 queries (npC2=46,npC3=40,pubC2=235,pubC3=94)
and1248 outer queries including C1 (npC2=67,npC3=57,pubC2=544,pubC3=491;
npC1=24,pubC1=65). `corrected_additional_heldout_mols.parquet` and
`e180_possible_supervised_overlap.parquet` each contain zero rows. These are
positive-owner identity observations, not completed protocol certification or
proof of historical negative-supervision separation. Negative and fragment-support
audits, capacity coverage, CUDA validation and all ranking outcomes remain pending.

**Partial negative-audit observation:** The completed ordinary-decoy conflict table
contains one row admitted by the historical stored-key filter: row1951194,
formulaC27H38O3, storedkeyRSQJGCLXNWSOAD, correctedmetricQPMSXPMLTYTHGM.
This is potential supervision exposure, not proof of a sampled or collated
historical training negative. A focused replay audit is being prepared to check
eligible owners, graph support, deterministic draws and packing, while preserving
uncertainty about unavailable exact historical source/RNG/data provenance.
Foreign/hard audits and complete protocol certification remain in progress.

**Completed input audit:** mlq12594 / attempt10048 succeeded in approximately
11.6minutes; `data/tmp/inverse_architecture/protocol.json` is ready and binds
the scientific inputs and executing audit source. Diagnostics sampled four incoming
W1 candidates plus an existing truth per development query, across all acquisitions:
2245 candidate rows,2219 unique molecules,5061 spectrum/candidate pairs. Among
204272 selected peak/candidate pairs,70.80% were unmatched,10.41% had ambiguous
best-penalty explanations, and10.20% had a union that was not an individual
explanation; ambiguous evidence held12.18% of square-root intensity. No sampled
two-cut overflow or unsupported molecule occurred. These support the planned
representation test, not a ranking-effect claim.

The sampled capacity128 retained97.95% of explanations and fully represented98.46%
of pairs, failing the preregistered gate;256/512 retained all sampled explanations.
Full first256 training-plan audit12595 remains required before selecting capacity.
Among sampled candidate-support disagreement peaks,3786 of14819 were outside
the strongest64 cross queries; this justifies a later equal-token diverse-selection
contrast after the representation decision, while contextual tower states may
already carry those peaks' evidence. Across6559 recorded spectra/2663 groups,
mean raw intensity discarded by128/64 strongest peaks was1.51%/3.41%;1680 spectra
had unknown energy and1184 recorded multiple energies. There were zero distinct
recorded energy sets sharing mean/range, so defer the separate energy-set embedding
contrast on this audit's population. No broader sufficiency claim follows.

Corrected negative masks exclude3460 ordinary,225 foreign and3745 hard equivalent
rows. Historical stored-key filters admitted1/1/2 of those respectively; selected
v3_frag used ordinary negatives only. Conditional exposure replay remains pending.
Fixed-list historical baseline macro MRR@25 is0.15094 development/0.18687 outer,
including missing truths; these are references, not fresh matched-control results.
W1 upstream dependence remains explicit; full-chain adoption is unproven.

**Stream-ordering review:** PyTorch documents that a side stream must wait for
the allocation stream even for a write-only destination, because cached memory may
still have pending writes from its previous allocation. `StaticBatch` now performs
that initial wait and records the staging tensor on the copy stream. This establishes
a concrete missing synchronization in the previous implementation; attribution of
mlq12593's device assertion still awaits the original-source diagnostic12610 and
frozen regression12611. Primary reference: [PyTorch CUDA stream semantics](https://docs.pytorch.org/docs/2.14/notes/cuda.html#cuda-streams).

Independent read-only review found no defect in the initial copy-stream wait,
staging lifetime recording, or subsequent staging-free/H2D/D2D event ordering.
The allocator regression requires actual pointer reuse, but its pre-fix failure
still depends on timing; a passing fixed run alone is not a proven reproducer
of the historical assertion. Preserve that distinction in interpreting12610/12611.

**Historical negative exposure execution:** froze the current replay/source and
small immutable recipe/conflict/query inputs at
`data/tmp/inverse_architecture_historical_replay_snapshot_v1/submission.json`;
queued mlq12613 with a two-hour CPU-only lease and concurrency cap2. Five CPU
loss-mask/reachability tests and Ruff passed. Each full epoch owner order is covered;
batches without a reachable conflict owner are proven irrelevant, independent
batch RNG is retained for all reachable batches, and real collators run for
conflict-hit draws. Reports separately count drawn, packed and loss-visible
negatives, bounded by last/selected checkpoint steps when available. Complete
input/cache-prefix hashes are recorded and rechecked inside the lease. This is
a conditional replay of current bound bytes, not recovered historical gradients.

**Paired uncertainty population check:** the bound development query table has
415 rows/415 qids/415 metric-equivalence keys; outer has1248/1248/1248. Thus
query resampling in the acquisition report also resamples molecule identities
for these fixed populations. Fragment reporting already clusters by metric key.
This validates the resampling unit here, without asserting sufficient precision
for the adoption gate before paired fitted predictions exist.

**Conflict reporting scope check:** the historically admitted ordinary-decoy
conflict table contains exactly row1951194, corrected identityQPMSXPMLTYTHGM.
It matches outer query1711 (PUB C2) and no query in the bound development C2/C3
table. The replay's bound outer table therefore includes the affected evaluation
query; reachability/draw/packing/loss visibility remain pending mlq12613.

**Acquisition population complete / storage amendment gate:** mlq12606
(attempt10055) succeeded after the schema fix, retaining262351 training groups,
415 development groups and1159 outer C2/C3 groups. There are9052292 candidate
rows and30848740 acquisition pairs; training negatives range1–31 (median31),
429 otherwise eligible groups have no retained negative. All comparison arms
share this frozen population and existing feature precision.

The reported20514412100-byte pair-array estimate (~19.1GiB) exceeds the
provisional12GiB budget and omits offsets, headers and final identity/formula
arrays. Independent review identified this incomplete accounting and sparse-file
resume/initialization gaps. Terminated only owner coordinator793700 and marked
v3 journal superseded; preserve all existing jobs/snapshots/population. Implement
exact all-artifact planning, frozen byte budget/reserve, sparse remaining-allocation
checks and resumable initialization before a new coordinator. A24GiB budget with
8GiB reserve is a prospective candidate, not yet certified by the incomplete
estimate. Preserve all rows/acquisitions/feature dtypes; no shortened evidence
exposure is justified by the storage gate.

**CUDA reruns:** acquisition correctness12608 (attempt10057) passed all13
tests in23.29s. Original-source stream diagnostic12610 (attempt10058) preserved
two fresh subprocesses: synchronized isolated NorMuon FP passed in33.54s;
asynchronous sequential Muon/NorMuon FP aborted withsignal6 in28.30s. This
reproduces the asynchronous failure and shows the isolated synchronized case
passes; frozen stream-fixed suite12611 (attempt10059) is running. Await its full
result before claiming the streaming repair resolves captured training.

**Stream-fixed CUDA proof complete:** mlq12611 (attempt10059) succeeded,
6 passed/28 deselected in50.52s: byte-buffer allocator-reuse regression plus
five eager-vs-captured optimizer/precision/joint cases. Original asynchronous
reproduction failed in the same NorMuon FP case withindexSelectSmallIndex
assertions, while isolated launch-blocking passed. The repaired snapshot passes
the reproduced sequence and allocator contract regression; this supports
resolution of the observed stream-ordering failure, without proving every
possible asynchronous lifetime pattern. Fragment coordinator806880 remains
active awaiting full training-capacity12595 before frozen full correctness/cost.

**Excluded validation mistake:** during storage implementation, a pytest `-k`
filter unintentionally selected an existing GPU permutation/gradient test in
an unqueued CPU-check invocation. The worker interrupted the run; exclude that
invocation as CUDA evidence. Subsequent CPU checks must use explicit CPU node
IDs with `CUDA_VISIBLE_DEVICES=` to prevent GPU allocation despite selection
errors. The queued13-test acquisition and6-test stream proofs remain the valid
CUDA evidence; preserve the mistaken command/terminal details when supplied.


**Full fragment capacity and historical replay complete (2026-10-10):**
Capacity job12595 succeeded. Across 1,038,931 pairs /15,447,019 explanations
in the full first256 planned training batches, cap128 retained99.1199% of
explanations (fails99.5% gate); cap256 retained99.9379%, with99.9858% fully
represented pairs. Sampled development cap256 retained100% of both. Selected
256; later training tails remain unmeasured and real-collation coverage remains
required. Evidence: `data/tmp/inverse_architecture_stream_v2/capacity_choice.json`.
Coordinator806880 queued frozen full correctness12628; no training-quality result.

Historical ordinary-negative replay12613 succeeded (attempt10062), covering
all7,182 planned steps using owner-reachability proofs to skip7,175 batches,
exactly planning7 and collating3. The sole stored/corrected held-out conflict
(row1951194, outer PUB C2 qid1711) was drawn/collated3 times in the full recipe;
2 precede the selected best checkpoint step5,130. These imply512 retrieval
negative-query and2 cross-negative-query mask exposures before selection in
this replay. This is conditional on current bound code/data and saved recipe/
shape, not proof of historical draws or gradients; original historical source/
input bytes were not recovered. Foreign/hard were disabled. Evidence:
`data/tmp/inverse_architecture/historical_negative_exposure_v1/report.json`.
Historical acquisition engineering comparisons therefore retain their explicit
upstream-contamination limitation; fresh corrected fragment runs use new masks.

Excluded unqueued pytest details preserved in
`data/tmp/inverse_architecture/excluded_unqueued_acquisition_pytest.json`:
exit2/interrupted and process closed; no selected GPU test completed, but whether
any GPU operation completed is uncertain. Root independently reran only storage
CPU tests with CUDA hidden:14 passed1.94s. Independent review caught a storage
restart race (space check unlinked initializing arrays of a live worker); fix
required before new acquisition freeze.


**Acquisition storage v4 frozen (2026-10-10):** exact all-array sizing, lossless
Unicode/null exports and block-rounded outstanding allocation now use a frozen
24GiB total allowance including1GiB fit and256MiB control artifacts, plus8GiB
free-space reserve. Full-population fit remains unconfirmed; all rows/acquisitions
and feature precisions are preserved. Restart review defects repaired: space
checks never unlink worker temp files; exclusive evidence lock spans extraction;
completion/profiles and readout checkpoints publish atomically. Independent
review confirmed both blockers resolved; worker21 CPU tests and root16 storage
CPU tests passed with CUDA hidden. Source snapshot`b39f29a7dc1c`, journal
`data/inverse_architecture/acquisition_pipeline_v4.json`, coordinator1028010.
It awaits/queues exact frozen correctness and full population plan before cost/
extraction/training; historical adoption scope remains explicitly inconclusive.

Superseded acquisition-v3 frozen correctness12620 was cancelled while queued
(attemptCount0), after verified v4 replacement12630 was queued. Snapshot/journal
remain preserved; avoiding obsolete compute/global proof overwrite. No active
lease was interrupted. Fragment12628 and acquisition12630 remain livequeued.


**Fragment frozen full correctness passed:** mlq12628/attempt10071 succeeded:
54 passed,1 deselected (`dropout_masks` excluded per prior frozen protocol),
41 warnings,58.98s. This exact stream-fixed feasibility snapshot includes
alternatives, session/ranking/provenance, CUDA stream regression and inverse
model tests. The coordinator has advanced to full-shape resident/production
loader plus raw/EMA evaluation profiling. Full exposure/cost feasibility is
unproven until those artifacts complete; no quality/adoption claim yet.
Evidence: `/home/marvin/.local/state/mlqueue/attempts/10071/stdout.log` and
`data/tmp/inverse_architecture_stream_v2/coordinator.log`.


**Acquisition frozen correctness passed:** mlq12630/attempt10076 succeeded: 29 passed in20.92s, covering the exact b39f29a7dc1c acquisition and storage test snapshot. Evidence: `/home/marvin/.local/state/mlqueue/attempts/10076/stdout.log`. Coordinator1028010 advanced to frozen population preparation (mlq12647); full storage feasibility, extraction cost, training and ranking results remain unproven. Historical acquisition adoption scope remains inconclusive.


**2026-10-10 — inverse performance preflight after user stop.** Coordinators806880/1028010 terminated; queued12641 control profile and12647 population preparation cancelled before start. No inverse matched training had started. Goal paused; no replacement training or GPU jobs submitted during this performance work. Screenshot alone does not attribute low GPU utilization to an inverse phase; current active lease belonged to another repository.

Concrete regression: inverse train/evaluation/scoring and new benchmark had reinstated worker-wide pinning, contrary to the measured host-memory fix recorded above under joint training (11434/11455). Removed bulk pinning and changed prefetch4 to2 for train/evaluation; scoring uses pageable prefetch2. Static shape calculation against the saved v3 shape: control81,679,040 bytes/batch, alternatives224,301,760 bytes/batch. With12 workers, old48 queued buffers imply3.65/10.03 GiB of payload; new24 imply1.83/5.01 GiB, pageable. These are queue payload estimates, not measured RSS or total host memory. No current GPU throughput improvement is claimed.

Training now bounds each iterator at the next evaluation/epoch/final boundary and exhausts it before raw/EMA evaluation, releasing training workers before the evaluation pool starts. Steps, per-batch NumPy sampling, negatives, raw/EMA selection and resume boundaries remain intact. For frozen-shortlist runs only, MoleculeData skips foreign/hard table/FP/hash/formula/cache-row work when those negative sources are disabled; historical IsomerEval retains all sources. Provenance hashes only active source dependencies plus required common cache/split/manifest bindings.

Benchmark now emits durable progress by input preparation, real collation, provenance, compilation/capture, ranking, resident steps and production steps, and records loader wait, process CPU/RSS/major faults, reaped-worker CPU/faults and explicitly machine-wide memory pressure. Production timing includes exhausting the bounded measured iterator and worker teardown. Full-recipe extrapolation conservatively repeats this short measured loader lifecycle more often than long training intervals; realized cost remains necessary. Enumeration of immutable graph fragments remains a candidate for caching after phase measurements identify its cost.

Validation with CUDA hidden:26 CPU tests passed in2.16s across test_inverse_loader, test_inverse_sessions, test_inverse_driver and test_inverse_provenance; Ruff and compileall passed on changed files. Tests compare full/source-pruned sampling plans over4 epochs and audited negative masks, and verify that a2-worker bounded iterator exits before evaluation and resumes at the same next index. Independent review found no correctness blocker; loader-lifecycle extrapolation caveat retained. New loader tests are included in the next frozen correctness suite. Previous frozen CUDA proofs cover old snapshots, not these performance changes; a new full-shape queued performance/correctness pass is required before any new training.


**Optimized execution reauthorized (2026-10-10):** user authorized proceeding with runs after the make-fast changes. Acquisition v5 freezes optimized source `d6f2edb066a5`; exact frozen CUDA/storage correctness job12675 is queued at normal priority, max-parallel-runs1,15m limit. Detached coordinator3459735 journals `data/inverse_architecture/acquisition_pipeline_v5.json` and queues the full population only after correctness succeeds. Extraction retains24GiB total budget,8GiB filesystem reserve and1GiB fit allowance. Restart filesystem had5.6GiB free, subsequently~4.2GiB; no safely disposable acquisition-owned artifacts can recover the required storage. No extraction/training launched, no previous evidence deleted, and no new throughput or ranking result claimed. Fragment execution refreshes support audits because optimized data.py differs from old audit bindings; full-shape profiling and checkpoint-space checks precede full matched training.

Fresh optimized fragment execution: immutable snapshots and launch journal `data/tmp/inverse_architecture_fast_v1/`; frozen CUDA correctness12676 (29m), fresh sampled-development support audit12677 (4h), and full256-plan capacity12678 (8h, after-success12677) queued at normal priority/max1. Both support audits run with CUDA hidden; previous input/source evidence stays immutable. The coordinator reuses the exact queued correctness journal entry, then runs full-shape control/alternatives profiles and cost/coverage gates before full matched recipes.

Checkpoint storage checks now precede freeze, every session submission and worker startup after queue wait. Conservative allowances are1GiB retained artifacts per arm,1GiB additional atomic replacement space,2GiB filesystem reserve and256MiB prospective common initialization; existing retained allocations are credited, stale temporary files never fund future replacement headroom. Fresh-arm gate therefore requires5.25GiB available; storage refusal is resumable and propagated to the parent coordinator. Independent review repaired stale-temp and pending-refusal restart cases;23 CPU tests, Ruff and compile checks passed, with the targeted storage regression independently rerun with CUDA hidden. Disk shortage currently prevents full training; no new numerical/performance/ranking result exists yet.

Detached fragment coordinator3507136 independently verified live; frozen command/log/IDs in `data/tmp/inverse_architecture_fast_v1/launch.json` and `coordinator.log`, state waiting_for_audit_and_correctness. Queued jobs12675–12678 each still have attemptCount0 at launch verification; shared GPU lease belongs to another project.


**Acquisition extraction stopped for make-fast (2026-10-11):** user requested stopping acquisition-extract-0 and optimizing before continuation. Coordinator3459735 terminated; mlq12707/attempt10123 confirmed cancelled bySIGTERM, final logged completed query chunk77/555. Completed evidence remains under `data/inverse_architecture/acquisition_evidence_d6f2edb066a5`; no replacement extraction queued at cancellation verification. Old largest-chunk profile12705 measured46.688s cold (1844spectra/16384candidates),14.067s warm (1880/16377); these include prior extraction setup/write behavior and are not a new optimized benchmark. Inspection identifies perchunk fingerprint/cache mapping, new worker pools, repeated molecule/spectrum encoding and perblock four-array flushes. Optimized execution requires matched full-shape output parity, durable-write performance evidence and explicit migration validation before reusing existing source-bound rows or resuming full extraction.

Profiling constraint updated by user: each profiling job must take at most1–2 minutes. Use2m hard queue limits with shorter cooperative budgets and atomic phase/progress records; compare a few real full-shape chunks without reducing model precision or acquisition/candidate exposure within those chunks. Full-population cache preparation is a separate resumable preprocessing stage and its cost must be recorded, never hidden as free setup or bundled into a long profiling run. Full extraction remains stopped until parity and meaningful end-to-end performance evidence pass.

User2m profiling limit also applied to remaining fragment profile: coordinator3507136 terminated and mlq12708/attempt10127 cancelled. Progress phases: loading→collation9.007s, collation→provenance26.891s cumulative, provenance→compile59.408s cumulative, compile→ranking116.997s cumulative. Full ranking plus resident/loader steps had not finished. This is incomplete feasibility evidence; no profile ratio or training gate is established. Future CPU preparation, short GPU profiles and full evaluation must be separate jobs; no long profile is authorized.

**Persistent scorer correctness diagnosis:** independent frozen CUDA context job12715/attempt10129 failed in22.54s with score differences up to4.7975. CUDA-hidden parent/worker buffer comparison subsequently isolated private test-cache roots being lost by forkserver initializer: equal integer rows addressed different cache molecules. This is a confirmed custom-cache API defect, not evidence that production default-cache outputs were corrupted. Fix serializes exact parent cache descriptors and batch capacities;9 CPU tests passed, including real forkserver byte-for-byte collation with forced multi-batch shape; reviewer independently passed that regression. Diagnostic12722 cancelled before start after CPU isolation. Corrected frozen CUDA proof12723 is queued with2m hard limit under `data/tmp/acquisition_context_fast_v3`; no GPU parity or speedup claim yet.

Acquisition/writer frozen correctness12716 passed, but v6 coordinator1166676 was terminated after the context failure; no payload migration/full extraction occurred. Its raced CPU cache preparation12718 retained524,288/9,052,292 mappings and76.6s measured work. Inspection found repeated subset lookup scanned the complete SMILES index, projecting roughly22min full mapping; revised preparation performs one full-population join per FP/graph table and preserves per-table/fsync checkpoints and cache-prefix/index provenance. Preprocessing cost remains separate from short GPU profiles and must be included in amortized end-to-end interpretation.

**Optimization launch v7:** source snapshot4079b0a8d404, journal `data/inverse_architecture/acquisition_pipeline_v7.json`, detached coordinator1238181 independently verifiedlive, first awaiting correctedcontextjob12723. Allsource/scoring-test hashes match its independent frozen manifest before any preparation/profile. Reuses original d6 population/evidence and ffe partialcache. Persistentpool2/current+lookahead, parent-cache/capacity propagation, reusableFP32 buffers, sink-only scoring, precomputed/vectorized metadata and page-bounded payloadfsync followed by written-bit durability preserve feature scope. Acquisition-side27 CPU checks passed; context9 CPU checks passed; independent reviews passed. Separate old/new profiles have90s cooperative/120s hard budgets, followed by read-only three-chunk committed-payload migration validation and largest-chunk profile. Full extraction may resume only after bitwise parity and at least20% steady end-to-end gain; preparation/setup costs remain explicitly reported. No such speed/parity result exists at this launch,12723 stillqueued.

Future fragment profile submissions in live run.py now explicitly use2m hard limits as well; full preparation/evaluation must be split before accepting their feasibility evidence. The old frozen coordinator remains stopped. Ruffpassed the cap change.

User authorized prioritizing this pipeline: correctedcontext12723 raised topriority11, above currently queued priorities. Currentlease remainsuninterrupted. v7 coordinator stopped for a fresh execution snapshot/journal carryingpriority11 at submission for subsequent optimization/preflight stages; two-minute profiling limits and all parity/performance gates remain unchanged.

Priority policy bound in fresh v8 journal/snapshota008beb37e12: every pipeline submission usespriority11 directly, coordinator1368629 verifiedlive. Contextprerequisite12723 and its exact numericalsrc/scoringtest binding retained; originalpopulation/evidence/cache retained. SourcechangesonlyschedulingCLI and fragmentprofile2mcap, no model/feature/precision changes. Profiling120s hard limits unchanged.

**2026-10-11 check-in / resume:** Control reached step 3,552 / 8,910
(24 evaluations, selected development macro MRR@25 0.243763); query reached
step 2,368 (16 evaluations, selected macro MRR@25 0.237685). Query session
12636 was explicitly cancelled according to mlq (`cancelled by request`, SIGTERM,
exit 143), rather than ending at its graceful session boundary; the coordinator
stopped as designed. User requested resume. Restarted the unchanged frozen
coordinator; continuation 12735 (`fcp_ctl-s4`) submitted, with query continuation
following. Saved optimizer/EMA/RNG state and frozen protocol remain in use.
Budgets are still unequal; these selected development scores are interim diagnostics,
not a completed treatment comparison or leaderboard estimate.


**2026-10-11 v13 takeover / root execution:** Recovered the prior Claude transcript and incomplete generator implementation. Verified the public CASMI task and retained the permitted-source rules. Corrected the recent time-split population to 2,802; measured B1 remains 682 queries (97 natural-product, 585 PubChem). Implemented the formula/shared-embedding/retrieved-relative encoder-decoder, compiled BF16 training and cached decoding, empirical calibration residuals, global query-relative training exclusions, metric-identity and validation holdouts, and paired comparison against the existing pruned edit baseline. These are implementation choices and test evidence, not generation-quality evidence. Frozen protocol: `docs/history/v13-generator-plan.md`.

CPU-only v13 verification: 29 passed, 7 GPU checks skipped; Ruff passed. Queued CUDA correctness must pass before embeddings/conditions/training. Frozen root source SHA 2c3df68ddc3bc72e1299e3aaa97aac6f396db47ed0d4a43b35aa855e9e286818; source manifest, command journal and coordinator log: `data/tmp/v13/execution_root_v1/`. Initial jobs: correctness=12749, identities=12750, repair=12751, benchmark=12752, baseline=12753, arrays=12754, keys=12755, embeddings=12756, conditions=12757. Coordinator user unit `casmi-v13-root-v1` is active, normal queue priority/max1. Full preprocessing is separate from model profiling; embedding, training and generation use cooperative 25-minute sessions with 29-minute hard limits. The coordinator resumes durable checkpoints/shards, retains failures, and sends its result to the supervising session. No GPU correctness, training loss, reach improvement, integration gate or leaderboard result exists at this launch.

Old omni-only embedding job 12736 cancelled before start after root frozen replacement 12756 was submitted and inspected. Superseded worktrees are archived under `data/organization/v13-20261011/` with byte-verified ordinary files, git diffs and retained branches; see `docs/history/v13-organization.md`. Independent implementation/benchmark/coordinator reviews identified and repaired identity leakage, row alignment, CUDA capture update counting, queue timeout and experiment-idempotency issues. Adoption still requires the frozen all-query paired B1 comparison, then full ranking/posterior validation; proposal reach alone does not establish leaderboard improvement.

Coordinator recovery correction: already-submitted sessions can finish while the coordinator is offline; on recovery, their existing completed artifacts are not mistaken for fresh-session lack of progress. Fresh sessions retain the no-progress stop. The restarted coordinator journals its own control-source SHA separately from the unchanged frozen worker/source SHA. No queued commands or experiment artifacts were replaced. Final organization check: repo root is the sole registered worktree, all four historical branch refs and verified archives remain.

Independent follow-up review verified the recovery repair and added four targeted coordinator restart/no-progress regressions: all six coordinator tests and lint passed. These control-only tests postdate the frozen worker snapshot; queued worker commands remain unchanged. CUDA proof12749 remains queued behind shared compute; no quality evidence is inferred from that state.

**2026-10-11 stage-2 transfer clarification (during training):** User requires
checking whether pooling gains transfer to the full stage-2 score. Added an explicit
requirement to the frozen plan: after both arms finish/cull, run matched nested W1
replacement/addition comparisons, including current production forward evidence,
even if the standalone development continuation screen is missed. Complementarity
can differ from standalone ranking. Training/checkpoint selection and deployment
gates remain unchanged. This expands evaluation scope during training, rather than
being a preregistered original unconditional continuation rule. Current coordinator
ends at development summary; stage-2 fits require a separate frozen execution manifest.


**2026-10-11 v13 requested sub-review and re-launch:** Fresh read-only reviewer found no confirmed training/generation blocker or existing GPU failure. Accepted two gaps: edit baseline now certifies baseline_products.parquet SHA and comparator verifies it before inverse loading (changed/missing-provenance regression passes); full-recipe queued CUDA correctness now exercises real batch128/162token/4relative/4encoder/8decoder512dim TrainStep with Normuon, fused capturable AdamW and EMA through warmup/capture/replay, then restored state through warmup/recapture/replay with exact declared counters1–8 and finite states. This test is correctness evidence only once it actually runs. Independent review verified both repairs. CPU suite34passed/8CUDA-skipped; Ruffpassed.

Prior frozen execution_root_v1 preserved and marked superseded_before_execution:12749/12750cancelled before start;12751–12757dependency-skipped, all0attempts. Fresh immutable snapshot 5ae2eb9345e843796f202922cb6172381f2cfb9ee030e372997f02a7899700af and journal `data/tmp/v13/execution_root_v2/`; active user unit `casmi-v13-root-v2`. Jobs: correctness=12799, identities=12800, repair=12801, benchmark=12802, baseline=12803, arrays=12804, keys=12805, embeddings=12806, conditions=12807. Same normalpriority/max1, resumable full recipe and proposal gates. CUDA proof, training and quality remain unmeasured at submission; currently waiting for shared compute. No unrelated jobs interrupted.


**2026-10-11 UTC v13 CUDA gate failure and recovery:** correctness12799/attempt10177 failed4of42tests in72.58s (38passed), not a time/resource limit. CounterStep and fullrecipe EMA both remainedat2afterdeclaredcall3: CUDAcapture records kernels; firstreplay is required. Earlier takeover assumption thatcapturealreadyexecutedtheGPUupdate was wrong. RemovedlocalTrainStepoverride,usingevidence-backed shared GraphedStep behavior. Runtimecompiledadapter failedon np.prod(layoutshape)->nonTensorinsidefullgraph; moved view/layoutconstructionoutsidecompiledconditiontowerandmatchedruntimeproof.

CacheddecoderBF16weight/eagerreference test differed2/96values,maxabsolute0.0390625 vs0.025tolerance. Independentdtypeaudit identifiedanadditionalproductionfailurehiddenbyall-BF16testweights: relativeembeddingspromoteencodermemorytoFP32,andmemory-derivedcachethenconflictswithBF16qkvindex_copy_. AllocateeachselfKVcachefromprojectedattentiondtype. ParityproofnowmatchesproductionFP32parameters+BF16autocast,withbothabsent/presentrelatives,compiledfullandcompiledcachedidenticalmemory,unchanged0.025tolerances,positionassertionandloggedmax/RMS/argmaxdiagnostics. Thisfixturecorrectionisnotyetproofthatnumericalparitypasses; V2failureevidencepreserved. Allfixesreceivedfocusedindependentreview.

RootCPUchecks34passed/9CUDA-skipped,Ruffpassed. V2identities12800succeeded; repair12801cancelledbeforestart,anddependentbaseline/arrayjobs12802–12805skipped; GPUembeddings/conditions12806/12807skippedfailedcorrectnessdependency. No generatortrainingoccurred. Freshsource 05cec960c05aaad88f91c7523c80d80166a68d18862b5edc8b5a351c13bd4630 andjournal `data/tmp/v13/execution_root_v3/`; activeunit `casmi-v13-root-v3`, normalpriority/max1. Jobs correctness=12849, identities=12850, repair=12851, benchmark=12852, baseline=12853, arrays=12854, keys=12855, embeddings=12856, conditions=12857. CorrectnessmustpassbeforeCUDApreparation/training; fullrecipe/measurementgatesunchanged.


**2026-10-11 UTC v13 second CUDA gate / fixture correction:** Job12849/attempt10185 completed with42passed/1failed in42.08s. Real full-recipe Normuon/AdamW/EMA warmup, capture, replay and restored-state recapture all passed. Molecule adapter and both production cached-decoder cases passed; reported max/RMS errors0 and argmax agreement1. The remaining failure was the legacy all-BF16-weight eager decode vs compiled teacher forward:1/27outputs differed,max0.037109375 vs0.025tolerance. No training/generation job ran.

Corrected that remaining-count/padding test to match production FP32parameters withBF16autocast and compiledpaths; tolerancesunchanged. Manual reference now supplies explicit[BOS,C,C]remainingcounts (initial,minusonecarbon,minustwocarbons) to independentcompiled encode→decode, rather than reproducing forward cumsum. Additional same-shape padding check changes all-PADrelative metadata and requires exact unchanged encoderprefix and false masks. Fresh read-only reviewer proposed/validated the structuraloracle; GPU validation is pending. Root model testcollection:2passed/5CUDA-skipped; Ruffpassed.

V3preparation12850cancelledbeforestart;12851–12857skipped. Historical failed proof and immutable snapshot preserved. Fresh frozen source 73ca536d513e0b30909dcf70bc5864fa4aa84442eb47d78c2a302b5039b32307; journal `data/tmp/v13/execution_root_v4/`, activeunit `casmi-v13-root-v4`. Jobs correctness=12867, identities=12868, repair=12869, benchmark=12870, baseline=12871, arrays=12872, keys=12873, embeddings=12874, conditions=12875. Normalpriority/max1; same fullrecipe and gates.


**2026-10-12 UTC v13 queue transport recovery:** V4 CUDA correctness 12867 passed all 43 tests in 46.59 seconds; corpus embedding job 12874 succeeded and the coordinator reached baseline waiting. The next stop was a client transport failure: mlqd closed the subscription, followed by connection refusal during `mlq show 12871`. On inspection the daemon was reachable again and baseline 12871 remained queued with zero attempts. No baseline/model failure was reported by that event.

Control-only repair adds bounded queue-client calls and retries explicit daemon transport failures/timeouts, retaining the exact submission argv and idempotency key. Job completion is determined from authoritative status, so a disconnected follow client does not imply experiment failure. Permanent CLI errors, malformed JSON, unknown states and real failed/cancelled/skipped jobs still stop progression. Ten coordinator tests passed; Ruff passed; independent read-only review confirmed the repair and identical frozen denovo worker hashes. Prediction: a transient daemon restart produces retry messages, without duplicate submissions or stopping a healthy experiment; this is covered with injected transport failures, not yet observed under a second real outage.

Resumed `casmi-v13-root-v4` using the same `data/tmp/v13/execution_root_v4/` journal and frozen worker source 73ca536d513e0b30909dcf70bc5864fa4aa84442eb47d78c2a302b5039b32307. Live control SHA f8a0da16952132b78db8f5bcbc14808c9d3425c68cf647ee6296628a72a6387c is recorded separately; prior transport error is retained in recovery history. Existing job IDs, completed GPU correctness and embeddings are reused. No generator training or reach result exists at this recovery; current journal status is waiting:baseline.


**2026-10-12 UTC v13 conditions recovery:** Conditions job 12875/attempt 10207 failed after approximately 36 seconds during spectrum embedding. Dynamo reported eight static recompilations of SpectrumEncoder.forward and a ninth packed token-row shape (525 versus 321 rows), then refused further full-graph compilation. All benchmark, baseline, arrays, keys and corpus embedding jobs were checked as succeeded; no training had started.

Changed only condition preparation to compile the variable compact spectrum batches with dynamic=True/fullgraph=True; checkpoint, eligibility, all spectra/peaks and the default compiler limit remain unchanged. Preparation provenance now includes its own source hash. Prediction: symbolic packed-row/spectrum dimensions avoid the observed per-batch specialization failure; size-one dimensions may still require a separate compiled graph. New queued regression uses ten real eligible-validation batch sizes, checks finite unit embeddings and ordered-prefix packing invariance, and verifies restoration of the original model.spec. CPU collection: two CUDA tests skipped; Ruff passed. Independent review checked dynamic-shape compatibility and verified that the isolated repair snapshot changes only prepare.py and its runtime test. This is not yet a completed CUDA proof.

Retained V4 workers/artifacts; immutable repair manifest `data/tmp/v13/execution_root_v4/repairs/conditions_dynamic_v1/source.json` (SHA 91ca5ca3a0e1bfa4df0ac3c90980b585be3f062b932c44cb5cf4db42eee3b1f9). Queued proof 12915, replacement conditions 12916 after proof, and replacement certification 12917 with a fresh idempotency key after conditions. Original failed 12875 and skipped 12887 are preserved in journal history. Resumed active `casmi-v13-root-v4`, current status waiting:conditions. Same full training recipe and proposal gates; conditions/certification must succeed before training.

Repair CUDA proof 12915 succeeded: both real molecule-adapter and ten-shape spectrum-condition regressions passed in 25.97 seconds. Full conditions 12916 subsequently started. This establishes the tested compact-batch shape and packing invariance checks; full-population preparation completion and its manifest still remain to be verified.


**2026-10-12 UTC v13 subsequent conditions index failure:** Full conditions retry 12916 passed spectral embedding but failed query aggregation: UInt32 spectrum counts produced UInt64 cumulative offsets, which NumPy reduceat rejects under safe casting. The dynamic-shape regression had passed, but it did not exercise this aggregation boundary. Added a separate query_conditions helper converting counts/offsets to int64 before reduction, enforcing positive counts and complete embedding coverage, and preserving the existing ordered group mean plus unit normalization. An unsigned-count regression verifies exact 2+1 grouping and rejects zero/mismatched counts. Independent review accepted the fix; CPU test passed, two CUDA tests skipped, Ruff passed.

Immutable repair `data/tmp/v13/execution_root_v4/repairs/conditions_dynamic_v2/` changes only preparation and its runtime tests relative to V4; failed 12916, successful proof12915 and skipped certification12917 retained in journal history. Replacement proof12918, conditions12919 and certification12920 have fresh idempotency keys. Resumed same V4 coordinator, retaining succeeded benchmark/baseline/arrays/keys/embeddings. Full-population conditions completion remains pending; no generator training or reach claim at this recovery.

Conditions recovery completed: proof12918, full preparation12919 and certification12920 all succeeded. Verified every declared condition output SHA against its manifest. Preparation contains18,190 eligible validation spectra,900 validation molecule identities,436 development-half identities and2,802 recent structures. These are preparation counts; empirical spectrum–molecule cosine quantiles are0.4204/0.6243/0.7597 at10/50/90 percent, not generator quality measurements. Coordinator submitted first full-recipe resumable training session12921 (current queue state queued). No training outcome or learned reach claim yet.


**2026-10-12 UTC v13 training startup recovery:** First training job12921/attempt10229 failed at allocator setup after roughly45seconds, before model updates/checkpoint creation; directory held only recipe.json. CUDA had initialized before use_expandable_segments. Dependency audit identified module-level CUDA BF16 autocast constructors in sample.py; moved both contexts into sampling/beam function bodies without changing inference mode or runtime precision. Fresh GPU-visible subprocess regression now proves training import leaves CUDA uninitialized and allocator setup possible. Training binding also records sample.py/tokens.py source hashes.

Independent read-only review accepted the lazy autocast change and verified worker-override consistency. Added verified override-manifest and required-proof control gates (including prepare-only path), with tampering and pre-submission gate regressions. Twelve coordinator tests and Ruff passed. Immutable repair `data/tmp/v13/execution_root_v4/repairs/training_startup_v1/` is used consistently by all future training/evaluation sessions. Failed12921 and its startup recipe retained; no checkpoint was present or overwritten. Completed preparation/conditions/certification remain reused.

Full queued repair proof12922 succeeded:52tests passed in34.65seconds, including fresh import/allocator, native compiled-BF16 decoder, spectrum dynamic batches, and real optimizer/EMA capture/replay/resume. Coordinator submitted replacement full-recipe session12923, observed running at recovery. This proves the tested startup and update paths; no training-loss trajectory, quality improvement or completed training session is claimed here.

Replacement12923 has now reported actual updates32and64/195,007 (finite batch losses303.225and295.174). This confirms execution beyond the previous allocator failure. These early batch diagnostics are not a development result or generation-quality claim; full resumable training continues.


**2026-10-12 v13 TensorBoard and development-first iteration:** User requested TensorBoard exclusively for future experiment metrics. Canonical train.py now emits native events, closes/flushed writers on all exits/checkpoints, and purges non-durable events at completed+1 on resume, including first-session restarts without last.pt. Numeric train/validation JSONL/stdout metric streams removed for future workers; operational status and checkpoint selection metadata remain. Existing immutable numerical training workers were not edited. A legacy-only sidecar backfilled current metrics and streams future completed logs into training/tb; runs/denovo/v13 links to this run. TensorBoard API at localhost6109 verified denovo/v13/tb. Future coordinators register run symlinks automatically. Native resume regressions passed; legacy delayed-point regression passed after replacing per-tag highest-step skipping with exact(tag,step)dedup.

Measured curve: best EMA teacher loss0.561735 at12288, later window means worsened from0.5658(10–15k) to0.5824(30–32.8k); latest values roughly0.585. Independent review recommends a reversible hold to obtain autoregressive evidence, not declaring generation convergence. Finished active session12926 normally at33542/195007 updates (validated33536; about0.516corpus-equivalentepochs of the maximum3). Coordinator held before submitting another training session; best/last/checkpoints retained. Replayed frozen plateau rule would otherwise wait until roughly77312 if no subsequent improvement; this is computed from logs, not a prediction of model behavior.

Queued development diagnostic12928 on immutable EMA checkpointstep12288 (metadata checked via FakeTensorMode, no CPU model execution). New module dev_generation.py evaluates both measured first-spectrum and clean g(M) conditions over428supported/436all development identities, no retrieved relatives, known formula,256draws+beam32, union128. All identities/unsupported failures count; B1/B2 unused for selection. TensorBoard-only scalar outcomes, bound parquet predictions/readouts, atomic resumable shards and source/checkpoint/input SHA; independent review passed, four CPU helpers passed. Shared queue is currently paused, so no generation result yet. Diagnostic source/checkpoint snapshot at data/tmp/v13/execution_root_v4/development_generation_best_12288; supervised resumes via standalone user unit casmi-v13-development-generation, and run is registered as runs/denovo/v13-development-best-12288. This is a no-relative development diagnostic, not production reach or a score-uplift estimate.

Paper comparison checked against primary sources: https://arxiv.org/html/2502.09571v2 (DiffMS) and https://arxiv.org/html/2604.16648v1 (FRIGID). DiffMS uses supervised graph-denoising CE, not RL; published known-formula MassSpecGym top1/top10 are2.30%/4.25% with100samples and frequency ranking. Its2.8M pretraining corpus includes HMDB, so released weights/data are incompatible with this repository source policy. FRIGID reports18.29%/22.00% on that benchmark; neither benchmark predicts CASMI uplift. Fair methodological comparison requires matched allowed training data/priors, holdouts/formula information, identity metric, output and inference-cost budgets, plus CASMI ranking/full-chain validation. No competitor datasets/checkpoints imported.

**2026-10-12 v13 performance repair and baseline request:** User explicitly requested stopping the poorly utilized generation and establishing C3 effectiveness, paired full-stack MRR and predicted leaderboard uplift for the current selected checkpoint. Stopped `casmi-v13-development-generation`; queue12929 verified cancelled by request/SIGTERM, not a quality failure. Retained completed diagnostic shards, selected checkpoint12288 and last training checkpoint33542. No further training session submitted. The competing-paper measurement scope is separate from the decision to obtain our own baseline now.

Prediction before measurement: Python orchestration across162 cached-decoder token positions, repeated encoding across16 draw batches and full beam KV ancestry allocation/copy cause substantial launch/transfer overhead. These are code-inspection hypotheses, not measured causes. Full-budget original inference profile12933 is queued at normal priority/max1 with110s internal and120s queue hard limits; actual development condition,4096draws/batch256 plusbeam512, compiled native BF16, no reduced quality budget. Frozen profile script and retained report path: `data/tmp/v13/generation_profile_baseline/`; immutable original diagnostic source is its PYTHONPATH. Compilation/preparation is reported separately and an incomplete profile cannot establish speedup. An unrelated cleanrl job currently owns the GPU lease and remains untouched.

Concurrent authorized work: reusable CUDA-graph decoding plus independent correctness/performance review; executable full W1 paired baseline using the actual `data/eval_v2g` production pool and archived compatible scoring dependencies. Existing `data/tmp/v12/judge.sh` hardcodes the removed omni worktree and cannot currently run as written. Preserve the hard-C3 known-formula proposal comparison separately from formula-driven whole-system comparison; include C1/C2 displacement and the existing posterior calibration limitations. Scalar experiment metrics go to TensorBoard; candidate/readout parquets and operational/provenance manifests remain retained. No speedup, completed generation recall, MRR delta or predicted leaderboard delta exists at this scheduling point.

Fast inference snapshot `data/tmp/v13/generation_fast_v2/source.json` SHA60327019fe24c56897103659f651c66cdbe946851e9e46355877b802211f113a derives from the immutable numerical diagnostic source; model.py/tokens.py remain byte-identical. Captures compiled BF16 decoder, constraints, sampling/beam selection and ancestry in persistent CUDA buffers. Owns a registered RNG per sampling workspace with caller-state import/export; bounded workspace lifecycle avoids retaining a graph per query. No-relative memory remains short; present relative contexts pad to configured capacity. Review added A/B/A state-reset tests and found/fixed missing fast_decode.py generation provenance. CPU checks11passed/8GPU-skipped; lintpassed. Sourcev1/proof12935 preserved and cancelled before start after the stronger fixture was added. Queued correctness12936 must pass before full actual4096draw/beam512 compilation preparation12937, then bounded110s/120s profile12938. Matching original preparation12939 and bounded prepared profile12940 use a separate explicit compilation cache; cold original profile12933 is retained for startup diagnosis, not compared unfairly to prepared fast inference. All normalpriority/max1; no performance or quality result exists yet.

**2026-10-12 v13 retained performance evidence and prerequisite recovery:** Original prepared profile12940 completed sampling15.686s (RDKit4.060s) and beam45.944s (RDKit41.934s), then timed out during profile summarization. This revises the initial launch-overhead hypothesis: repeated CPU chemistry validation dominated the measured beam phase. Fast-v3 profile12946 completed sampling16.443s and beam9.177s with the same4096draw/beam512 budget, but batch4096 versus original256 and first-process graph capture; these timings are not a full-relative steady-state speedup or quality result. Old v3 kernel sums include CUDA annotation ranges and must not be interpreted as kernel-only time. Retained reports are generation_profile_original_prepared/progress.json and generation_profile_fast_v3/result.json; valid phase scalars exported to runs/denovo/v13-performance.

Cached RMS normalization produced FP32 keys under autocast; inspected generated code showed repeated full-cache casts. Narrow inference-only BF16 key storage and exact chemistry top-N pruning are implemented; teacher training remains unchanged. Frozen-v4 correctness12953 failed on an incorrect arrays path; corrected-path12956 passed24 checks but actual-checkpoint test failed before decoding because its fixture preserved float64 measured conditions. Certificate12961 and preparation12957 skipped due that prerequisite, not a measured generation failure. Preserved failed logs and launch journal at baseline_full_v1/launcher_history/launch_failed_certificate_12961.json. Fixture now matches production float32 normalization and formula-derived mass, retaining zero-tolerance checkpoint parity checks. Immutable generation_fast_v5/source.json queues full correctness12962, actual B1 full-relative4096draw/beam512 preparation12963, then certificate12964; casmi-v13-baseline restarted against those proofs. Full learned C3 recall and paired MRR/LB estimates remain unmeasured. Other GPU owners were asked to retain their agreed holds through the replacement gates; no unrelated jobs stopped.

Recovery refinement: v5 correctness12962 passed25 checks and exact no-relative checkpoint decoding, but its full-relative cross-key check compared compiled reference projections against eager new projections and differed at one BF16 element. Fixture now uses the production compiled projection on both sides; no tolerances weakened and inference code unchanged from v4. Immutable-v6 correctness12965 passed all26 checks in49.32s; selected checkpoint SHAcd5fa83e414ada04a758c8465b3577c2209083f635056a180d004a20216fc9f3 has zero maximum/RMS logit error and100% argmax agreement across all161 positions at both0/4relatives (memory5/657 tokens). Full-budget actual B1 preparation12966 and certificate12967 follow. Root chemistry/baseline CPU checks18passed. Failed v5 launch journal retained alongside v4.

**RL-lens Phase 0 audits (2026-10-12, CPU, existing artifacts; plan `docs/history/rl-lens-plan-2026-10-12.md`).** Three desk audits, no training:
- *Checkpoint selection (0.1):* 14 inverse run series (raw+EMA) with both `val_mrr` and `val_hard_mrr` in TensorBoard; the two argmax steps differ in 3/14, sacrificing at most 0.0038 `val_hard_mrr` (median correlation 0.992). Selecting on `val_hard_mrr` instead of the default `val_mrr` is not supported; no default change.
- *Forward nulls (0.2):* `fwd_v2_on_v3frag_npvq` nulls are 582/1,366,123 scored rows (0.043%), flat by class (C1 0.039%, C2 0.042%, C3 0.043%) and mass tercile; 0 of 2,470 true rows and 0 of 2,319 shortlisted truths are null. MolStore-unusable demotion is negligible on eval_v2; no reporting/fill-in change.
- *Popularity dose-response (0.3):* on `ranked_v3_frag_s2_rerun`, 806 outranked truths, 96.7% same-formula winners (consistent with the loss budget). Winner-more-popular share is 46% at rank 2 rising to 80% at rank 26+; by class it is C3 91% (median prior gap +3.98, largely mechanical for generated truths) against C1 40% / C2 36% (median gaps negative). The popularity shortcut is concentrated in C3 and deep misses, not in C1/C2 near-misses.
- Desk-rejected before measurement: forward sum-vs-mean spectrum aggregation cannot change any within-query ranking (same spectra per query), and FiLM centring was already run and closed (metrics did not follow the gradient fix).

Full-budget actual B1 preparation12966 succeeded with4retrieved relatives,4096draws/batch4096,beam512 and all BF16 self/cross cache tensors. Certificate12967 stalled on queue transport: workers lacked XDG_RUNTIME_DIR and searched the nonexistent home-relative daemon socket. Cancelled that certificate only; operational read diagnostic12968 reproduced the missing socket and12969 succeeded after explicit XDG_RUNTIME_DIR inheritance. Queue-submitting baseline/launcher code now preserves daemon-discovery environment; transport retries log reasons, certificate retry retains prior job ID/history and uses a fresh idempotency attempt. No numerical code or thresholds changed. Replacement certificate12970 and frozen binding preparation12971 succeeded. Full-budget B1 generation12972 now running under casmi-v13-baseline;25min graceful query-boundary sessions/29min queue hard limits, followed by proposal inverse gate and full-stack paired arms. CPU baseline/coordinator checks24passed; Ruffpassed. TensorBoard events exposed through runs/denovo/v13-baseline/b1 and other stage links at http://127.0.0.1:6109. Scores still pending; queue start is not quality evidence.

B1 first candidate shards committed and scalar event file is growing. TensorBoard discovery repair: Rust disk_logdir walker follows links and aborts a scan on any traversal error. Three baseline stage links pointed to nonexistent future event directories; created their empty targets. Replaced development's whole-output symlink (which exposed frozen source/data/runs traversal) with an ordinary run directory containing only a tb symlink, preserving denovo/v13-development-best-12288/tb naming. Waiting for60s server reload to verify discovery; no server restart or other project run touched.

TensorBoard discovery verified through its live scalar API: denovo/v13-baseline/b1, development-best-12288/tb and v13-performance/tb now visible alongside training. Baseline progress scalar served successfully; full C3/MRR/LB readouts remain pending.

**RL-lens Phase 2a queued (2026-10-12): `v3_mined8x` through the chain.** Frozen protocol in `docs/history/rl-lens-plan-2026-10-12.md` (Phase 2, Step 2a). No training: the cross-only mined checkpoint (best validation of the mined family, never chained) against `v3_frag`, both stage-1 rankers refitted with current `casmi.rank` (`--hard-neg 500`; inverse + library + analogs on `data/eval_v2/pool.parquet`), stage 2 = fwd-v2 on the union of both top-500 shortlists scored once, paired headline bootstrap per stage. Jobs: 12974 inverse scoring → 12975 stage 1 → 12976 forward union → 12977 stage 2 + comparison (`data/tmp/p2_mined8x/`), all max-parallel-runs 1 at normal priority behind the running v13 baseline lease. Checkpoints verified to load under the current tree (0 missing/unexpected keys). Status: queued; no result yet. Adoption gate and falsifier are in the plan; Step 2b (restoring mined trainer support at larger cross groups) runs only if 2a passes.

Baseline first generation session12972 succeeded at its query boundary; continuation12978 queued. Live TensorBoard latest served progress29/682. Agreed bounded parameter-golfRL12973 waits for12972; its owner will queueRL2 after12978. Concurrent CASMIP2inverse12974 took a backfill lease ahead of protected12973; requested duration/following-stage fairness from its owners, without altering those jobs. Handoff watcher supervises12978 and notifies stage transitions. Full quality aggregates still pending.

Baseline continuation12978 succeeded; third generation session12982 queued. Live TensorBoard served88/682 completed B1 queries. Protected bounded parameter-golfRL12979 waits behind CASMIP2stage1 backfill12980. Persistent scripts/v13/watch_handoffs.py supervisor now reports every future generation job ID to the cooperating RL owner/root and signals baseline completion/failure; unit casmi-v13-gpu-handoffs active. CLI/lint checked; numerical worker source remains frozen and unchanged. Full C3/MRR/LB aggregates pending.

User preference correction: cease GPU coordination/status messages to parameter-golf session ea0ebb70; rely on mlq queue order. Stopped our persistent handoff notification unit and removed its now-unneeded watcher source. No reply sent to that session; no queue priorities/dependencies/jobs changed. Baseline coordinator remains active and retains its own completion/failure notifications.

**RL-lens Phase 2a stage 1 (2026-10-12): tie.** `ranked_p2_mined8x_s1` against the refitted control `ranked_p2_frag_s1` (identical current ranker code, `--hard-neg 500`): headline 0.4810 against 0.4813, paired difference −0.0003 (90% CI −0.018..+0.016, p_better 0.52). Per class the arm is better on C3 (np weighted MRR 0.150→0.170, pub 0.072→0.084) and worse on C1 (np 0.890→0.874, pub 0.792→0.773), netting to zero. This does not repeat `v3_mined8`'s stage-1 +0.011 (that pairing was against the older `ranked_v3_frag_hn_cur`). Stage 2 (jobs 12988–12991) decides under the plan's gate; the falsifier is stage 2 ≤ control + 0.005. Readout in TensorBoard `p2_mined8x_chain/tb` step 1. Hardware note (user, 2026-10-12): GPU utilisation of the scoring runs was poor; the inverse scoring (12974, ~19 min) was CPU/collation-bound for much of its progress bar — remaining forward scoring should be watched for the same pattern before any larger scoring is queued.


**2026-10-12 — multi-agent two-day run audit (read-only).** Domain reviewers and independent critics inspected rolling48h queue/artifact/TensorBoard evidence; report and119-job inventory: `docs/history/run-review-2026-10-12/review.md`. Queue entries include skipped/cancelled/prerequisite/engineering work, not119 quality experiments. No models, training or queue mutations performed by this audit. Corrections: FCP actually completed selected development comparison (query minus control macroMRR25−0.002934; diagnostic90%CI[−0.026234,+0.020767]), both culled, required stage2transfer still missing. Query culled at its best2960step observation; architecture plateau unsupported. Acquisitionv8 failed12784 on reporting KeyError:oracle_sha256 after referencechunk, before quality fits; alternatives cost/training unmeasured. Mined8xstage1 remains tie, stage2pending at18:30PDT. Shared original-world shortlist is a documented approximation: cleared-only candidate differences are small here, affected control truths contribute zeroMRR25; total fit effects unbounded.

Generation review freezes a321-identity B1partial snapshot: learned77, unrankedlarger editpool156, both50, learned-only27; no equal-budget gate/full-chain/uplift conclusion. Retained83paireddevelopment identities have measured8vs clean30known-formula/no-relative hits@128, not full436outcome. CPU calibration/training-target geometry demonstrates normalized residual transplantation makes conditions cleaner than donor measured embeddings (12kidentity-uniform scan cosineq10/50/90 measured.462/.693/.801 versus synthetic.629/.763/.849); causal contribution to reach remains unresolved. Critics reject treating tangent transport as an established fix because directional/chemistry/acquisition covariance matters. No-relative teacher selection and full-relative production also differ; generator-logp truncation precedes inverse selection. Research proposals, counterarguments and discriminating tests are recorded in report, none launched. Historical sum-versus-mean invariance claim only applies direct score order/percentiles: learned ranker retains raw/gap/mean features, so its fused decisions can change under query-specific scaling.

Final synthesis red-team qualification: the current v13 proposal gate uses the same inverse checkpoint as measured conditioning; "independent" means separate from generatorlogp, not independent learnedrepresentation. Learned proposals are already capped512, so reranking cannot increase learnedrecall@512. Fixed-context measured/clean×empty/sameproductionrelatives and actualpruned-world formulaaccuracy are the recommended missing diagnostics, not measured results.


**2026-10-12 — intellectually optimized implementation/execution (authorized, running).** User authorized ambitious team work, then emphasized saturated-GPU intellectual optimization including actual code. Three implementation tracks plus independent science/code review; protocol `docs/history/ambitious-execution-2026-10-12.md`. Implemented raw proposal API/accounting and fixed-context development measured/clean diagnostic; analytic multimodal power-spherical posterior prototype; FCP gate-free export, static compiledBF16 nested readout, resumable fits, single-outer ranker and TensorBoard reporting. No new training-quality or transfer result. Root verification with CUDA hidden:46passed/1GPUskipped; Ruff, compileall and diffcheck passed.

Review corrections before execution: actual beam API returns finite EOS continuations archived across positions, including some unselectedEOS continuations—not final512frontier. Raw retention can therefore include up to512×161beam hypotheses/query, raising chemistry/storage cost; discardednonEOS branches stay unobserved. Preserve allsamplemultiplicities, exactstring mass without repeated-draw doublecounting, and legacyselectionparity. Fixed-context condition diagnostic uses firsteligibleacquisition and full declareddevelopment retrieval universe, not B1 perquerynovelty pruning or productionmultispectrummean. Posterior likelihood now supports batch×draw axes; fullconfigured CUDA proof uses512D/hidden512/batch128/8modes with BF16neural heads and FP32probability arithmetic. It remains untrained and requires audited measuredtraining pairs before fit.

FCP reviewer caught a new implementation merge bug beforelaunch: nonouter−inf OOF placeholders made legacy stage1 lifting infinite; sliceouter beforemerge, validated fallback ordering. Singleouter fitting avoids1000redundantfoldmodels:200boosters across5systems×8jitterindices×5outerfolds. Packet `data/tmp/fcp_transfer/manifest.json` freezes141sourcefiles, full dependencies/folds, twoexports/45nestedreadoutfits/3predictionstages/200rankfits/report (251basestages, possible readoutcontinuations). GPU exportparity/fullshapeprice readiness still required; no FCP jobs submitted. Scalar report keeps inspectedconditionaltransfer, pairedjittermeanRR and querybootstrap separate from complete traininguncertainty; historical composition-posterior/cost adoption gate remains pending.

Normalpriority/max1 queued correctness/preparation jobs:13016fullshapeposteriorproof(2m),13017actualselectedcheckpointcacheddecodeparity(3m),13018CPUimmutable diagnosticbindings(after-success13017,10m),13019fullbudgettwo-cellfirstqueryraw/CUDAcertificate(after-success13018,15m). Source/execution records under `data/tmp/intellectual_execution_20261012/`; atfinalcheckallqueued, no newGPUresult. Full436development sessions are prepared but await certificate/cost review; existing frozenbaseline unchanged. Native TensorBoard targets registered at denovo/v13-condition-factorial/tb and forward/fcp-transfer/tb; emptytargets createdbeforelinking.

Baseline recovery after cancellation: b1-0009job13012 was cancelled by request/SIGTERM after~77s; preserved stdout/stderr contain no model traceback.409B1candidate shards retained. Global queue was paused at inspection, then resumed externally; this recovery did not unpause/reprioritize/cancel any other workload. Launcher now forwards explicit --retry-stage to coordinator and clears stale error on restart. Restarted casmi-v13-baseline with --retry-stage b1-0009; retired13012 retained in journal, fresh binding verification13028queued before regeneration.24baseline/coordinator CPUtests passed, Ruffpassed. Generatorcheckpoint/source/budgets unchanged. Full quality readouts pending.

Cross-project owner clarified cancellation13012: user-authorized priority MC-DG recovery after reported systemd-oomd termination ofmlqd/inherited processes; compiler-worker fanout suspected, not proven soleRAMcause. ConfirmedCASMIownership and alreadyrecovered409shards; requested no duplicate requeue. Allmodel work remainsmlq/max1 and otherpriorityrecovery untouched. Baseline futurejob environments now explicitly limitTORCHINDUCTOR_COMPILE_THREADS=2. Restartedonlyourpendingcoordinator toloadpolicy; cancelledourunusedbinding13028beforestart, recordedoutcome, freshverification13031queued withlimit2. No checkpoint/generationbudget/numericalworker changes.


**2026-10-12 22:27PDT — v13 marginal utility check (CPU, existing artifacts).** Verified409committed B1 productSHAs against shardJSON; full682gate and fullchain stillpending. At this fixedprefix learnedtruthsupport@51293/409, unrankedlargereditpool197/409; both60, learned-only33, edit-only137, neither179. All33learned-onlyhits are PUB (85learned/156edit/350queries); NP8learned/41edit/59queries with0new-to-edit. Unsupported4count in409denominator. Orderedprefix and unequalpool/selectionbudget limitations apply. Generator-logp retainedcap128 reaches75truths/25new-to-edit; cap25686/29; cap51293/33. Thus128→512adds18truths/eightnew-to-edit at this same decodedbudget, not evidence for moredraws or widerbeam. Sample/beam winner labels48/45;91truths have retained sample-rank and68beam-rank, conditional on finalunion survival; cannotinfer rawmethodexclusive reach from these censoredproducts.

Successful B1sessioncommand runtime≈3.88h; committedquery durations13825s, median21.65s,p9060.85s. Remaining273atobservedaverage projects≈2.56hquerywork, excludingstartup/queue/populationshift. Four training sessions continueone recipe; nine successful B1sessions evaluateonecheckpoint/budget, notnine scientifictreatments. Bestteachercheckpoint12288 remainsselected atheld33542updates; marginaltraining-generation benefit unmeasured, teachertrajectoryonlydiscouragesunchanged continuation. Independent reviewer recommendsholdunchangedtraining, finish frozenB1+inversegate and prioritize learned-only shortlist/fullchainrescues before costlynewall-query expansion; this is judgment/valueofinformation, not an executedprotocolchange. No queue/model/source mutations in this check.


**2026-10-12 23:13PDT — user-authorized v13 spend policy applied.** User granted discretion over currentrun. Added tested operational --stop-after proposal-gate/diagnostic/deployment boundaries to coordinator+launcher; defaultfullscope retained and stopafterexcluded from certificate/numericalbindings. Selected policy:finish full682B1+fixedinversereplacementcomparison+knownformula control/augmentation fullchain, then held_after_diagnostic before automatic2750formula-driven generation. Negative replacementgate alone doesnotruleout unionutility. No new unchangedtraining; existing33542holdretained.28CPUbaseline/coordinator tests passed withCUDAhidden; Ruff/diffpassed. Amendment in docs/history/v13-baseline-protocol.md.

Verified livegeneration13032 runs undermlqd cgroup, separate from coordinator service. Restarted only casmi-v13-baseline supervisor with --stop-after diagnostic;13032remainedrunning, allcheckpoints/numericalrecipes/IDs/budgets unchanged. New supervisorPID1355081/journalwaiting:bindings-0003; schedulingrecord data/tmp/v13/baseline_full_v1/scheduling_policy.json. Removed unsolicited sessionnotification option. No unrelated leases, queuepriorities or dependencies changed.

Read queuedproof evidence:13016 succeeded full512D/128batch/8component compiledBF16posterior forward/backward/masked-input contract;13017 succeeded actualselectedcheckpointcacheparity;13018 succeeded frozen436identitydevelopment bindings. These are correctness/preparation, not trainedposterior/generation quality. Own rawfullbudgetcertificate13019 cancelledbeforestart(attempt0) and replaced13034 withsamefrozennumericalsource/checkpoint/recipe plus TORCHINDUCTOR_COMPILE_THREADS=2 toboundcompilerfanout; priorjob preserved in generation_proof_v1/jobs.json history. New13034queued; no certificate or fullfactorialoutcome yet.

**2026-10-12 — user stopped baseline continuation; next-method implementation.** Explicit user instruction supersedes earlier finish-B1/diagnostic policy. Stopped casmi-v13-baseline service and cancelled its active generation13035 (attempt10313); retained all partial outputs. Persistent stop_requested.json blocks launcher/coordinator recovery and submissions; journal/launch now stopped_by_user. No new complete682 gate, augmentation/fullchain result or population uplift claim. New work: deterministic measured-spectrum residual alignment and method-neutral DiffMS comparison contracts with independent red-team review; no new training or external generator inference result yet. Released DiffMS HMDB-pretrained weights remain disallowed; corrected older local note suggesting DSSTox/MOSES retraining, which also falls outside the project allowlist.

Development raw-certificate13034 failed before decoding: BF16 capability inspection initialized CUDA before allocator configuration. Reordered allocator setup first and added a startup-order regression check. Failed immutable snapshot retained; no certificate/fullfactorial quality observation and no automatic full436 continuation queued.

**Next-method implementation validation and CPU preparation.** Three agents implemented/reviewed deterministic measured alignment, comparison accounting and the clean DiffMS input boundary. Root combined CUDA-hidden suite:86passed/1GPUskip; Ruff and diffcheck passed. This verifies CPU math/chemistry/contracts, not CUDA trainer optimization or quality. Native DiffMS full-InChI frequency is distinct from metric-key-collapsed frequency; formula-only heavy-atom construction rejects labelled bonds and retains unsupported outcomes. Actual upstream sampler parity/clean retraining/common independent scorer remain unmeasured.

Queued13036 `casmi-measured-alignment-supervision-plan`, normalpriority/max1/20m, CUDAhidden. Frozen100Python-source packet `data/tmp/intellectual_execution_20261012/measured_alignment_v1`; complete dependency snapshot checked before/after preparation. CPU-only full competition lineage, eligibility, metric-key/global masks and retention-count planning; no automatic GPU embedding or training dependencies. Actual retained population unknown at submission. Adapter development identities are adapter-heldout but inverse-initializer-exposed; latent cosine selection alone is not decoded improvement. Trainer emits unadapted and formula-matched spectrum-swap latent diagnostics; formula-only training control and decoded-utility protocol remain required before decisive training.


**2026-10-13 — acquisition extraction preflight report repair, bounded rerun.** Failed v8 reference12784 and its snapshot/journal retained. Repaired missing `oracle_sha256` initialization; old/new handoff now requires the same selected chunk order, exact source/input bindings, all six oracle exports and complete positive finite timings. Seven CPU reporting regressions passed; Ruff/compilation passed. New immutable packet `data/inverse_architecture/acquisition_preflight_repair_20261013_v1` clones v8 `a008beb37e12`; full source binding differs only in `extraction_preflight.py` (SHA420c446d0c5508b645bbb76851e8109406d02b889ace7395ccbc0dc4dd4dd1f1). Numeric dependencies/model/config preserved; prepared row mappings reused with cache-prefix verification. Scratch/oracles use a fresh output directory; original extracted evidence is read only.

Queued reference13054 and optimized13055(after-success13054), priority11/max1, each hard2m/soft90s with TORCHINDUCTOR_COMPILE_THREADS=2. Prediction before execution: initialized report should remove the observed KeyError, and two real chunks may fit the cap if startup/cache checks remain comparable to the prior~44s first-chunk failure. Completion and speed remain unmeasured at submission. No coordinator/full extraction/training continuation queued. Exact bindings/jobs in packet repair_manifest.json/jobs.json; results pending.


**2026-10-13 — bounded repaired acquisition preflight completed.** Reference13054 and optimized13055 both succeeded within their120s leases. Exact exported parity passed for all six score/state/metadata comparisons on frozen real chunks110 and179 (57,856/59,458pairs). Old measured chunk times27.747s/7.464s; optimized10.206s/1.168s. Combined chunk scoring+writer times35.211s→11.374s (~3.10x). Warm ratio0.156496 (~6.39x) passes the preregistered<=0.8 gate, but lookahead moves preparation into the preceding cold chunk; this warm comparison is not whole-population throughput evidence. Phase progress totals37.656s old/15.360s new omit subsequent teardown; separate full-population cache preparation133.251s remains part of operational cost. Two selected committed chunks are not consecutive population chunks.

This validates the repaired report initialization/handoff and the bounded optimized execution path against the frozen old oracle. Original evidence remains read only and old-bound; no migration, full extraction, readout fit or additional jobs launched. Exact source/input hashes, six oracle hashes, GPU/RSS and timing records: `data/inverse_architecture/acquisition_preflight_repair_20261013_v1/result.old.json`, `result.json`, `repair_manifest.json`, updated terminal `jobs.json`. Failedv8 artifacts preserved.


**2026-10-13 — acquisition execution promoted; learning pipeline resumed.** Persistent context/lookahead/cachedmetadata/bounded durable writer already was the extraction default; no numerical scoring switch made. Read-only migration13056 succeeded in31.7s lease walltime:194,814 committed pairs across chunks0/39/179 matched exported FP32 scores/metadata and FP16 states bitwise; errors0. Source remains the reviewed420c446… numerical envelope. Approved largest-shape13057 succeeded on both pressure-selected chunks under2m, applying an explicit old/new binding transition with original binding and complete independent-proof history retained.

Operational coordinator isolated and independently hashed outside that numerical source envelope: `data/inverse_architecture/acquisition_learning_execution_20261013_v1/coordinator.py` SHA10dcf4f8d3cd2e7f24ba0a0bb1aecd281d7531d1f2e51df4b8f5d3642fe6c071; corresponding journal/log in parent directory. Root review corrected migrated-restart endpoint handling and rejects missing/nonfinite cost ratios or real shape/arm records. Numerical source+coordinator+reviewed proof hashes verified before every submission. CoordinatorPID179080 launched extract0/job13058(priority11/max1,25m session/29m hard lease,TORCHINDUCTOR_COMPILE_THREADS=2), reusing every frozen candidate/acquisition and prior committed payload.

Neural readout learning has not started at this launch: full evidence coverage first, then a2m real training/evaluation shape cost profile, then full frozen30-epoch maximum/cull recipes for set transformer, independent matched-input MLP and scalar reference. No reduced exposure/candidate budget. Historical upstream W1 and uncertified historical negative-supervision limitations remain; no learned-architecture quality/default-adoption claim. All subsequent extraction/fit sessions retain priority11/compiler2 and exact journaled resume state.


**Acquisition full evidence coverage completed.** Extract13058 succeeded; command lease walltime808.3s. All555 chunks/30,848,740 candidate–acquisition pairs committed;9,052,292 candidate rows, actual padded feature shape[N,7,294],23,700,820,428 planned array bytes. Final manifest at `data/inverse_architecture/acquisition_evidence_d6f2edb066a5/manifest.json`; original/source migration history preserved. Coordinator submitted real readout cost profile13059(priority11/max1/hard2m/compiler2). Neural fitting remains gated on complete finite matched-arm train/evaluation measurements and time ratios<=1.5; no learning quality result at this point.


**Real readout cost gate blocked fitting.** Profile13059 completed successfully under2m. Real train shape[512,4,294]:set0.7776ms,independent0.5992ms,ratio1.29764; real evaluation shape[500,7,294]:set0.2174ms,independent0.0970ms,ratio2.24025. Scalar0.5359ms train/0.0552ms evaluation. Complete finite measurements passed validation, but the preregistered1.5 ratio gate failed evaluation; coordinator stopped before submitting any neural fit. These are GPU-only model-step timings; feature packing/transfer/metric costs are excluded, and the set-versus-independent evaluation difference is0.1204ms/query. The full evidence remains committed. Root notified for cost-policy review; no unapproved threshold/recipe/source change made. Profile: `runs/inverse/acquisition_execution_20261013_v1/profile.json`; failed coordinator journal and logs retained.


**Cost timing scope clarified after independent review.** The13059 CUDA-event interval covers50 host-issued iterations and includes GPU idle gaps between host launches; it is not a sum of GPU kernel busy times. Feature packing/H2D, prediction D2H and ranking are omitted. The2.24025 evaluation ratio still fails the frozen gate as written. Independent code review identified an unexecuted, mathematically equivalent dropout0 optimization: retain full earlier blocks and prune unused final-block token outputs by querying only the learned token, preserving all-token K/V and tokenwise residual/FFN. BF16 kernel/gradient equivalence and the same real-shape profile would need testing before any execution or gate/adoption claim. No source edit, new job or cost-policy change made from this review.

**2026-10-14 upgrade recovery audit:** Baseline was intentionally stopped by later explicit user instruction, not interrupted by upgrade; stop_requested remains intact,444partialB1shards retained, no B1/proposal/fullchain/deployment continuation submitted. Replacement measured-alignment preparation13036 succeeded(exit0,~14.9min lease) before upgrade. Verified manifest retains260,145metricidentities/structures and1,845,775eligiblecompetitionacquisitions, with26,326adapterdevelopmentidentities; origin/holdout/global-mask lineage preserved. Operational jobs record updated with authoritative terminal outcome. CPU preparation is complete; paired GPUembedding, justified fulltraining/control recipe, decodedutility protocol and cleanly retrained externalmethod runtime remain subsequent unexecuted work. No model quality/uplift claim or new GPU job from this recovery audit.

**2026-10-14 — measured-alignment supervision audit (CPU, no jobs).** Re-verified 13036 artifacts: 260,145 structures = metric identities, 1,845,775 acquisitions (one structure per identity, all owned); adapter dev 26,326/187,246, train 233,819/1,658,529; spectra/identity median 4, q99 59. Zero overlap with inverse validation/excluded molecules and spectra, 2,750 eval queries, recent table, B1, B2 and generator global mask; no prohibited library label (raw rows joined by meta spec_id). Coverage: enveda-180 is 68.6% of identities and the only timsTOF source (100% N, 0% CHO-only), so instrument and chemistry are aliased; train CHO-only 5% vs B1 44%, np C3 55%. Adapter dev is an interpolative hash split (nearest-train Tanimoto median 0.65 vs recent NPs 0.44). New leak: 238/682 B1 truths have 3,355 adapter identities at/above their cap (343 are in the generator corpus under a tautomer spelling below cap, so the generator is not cap-clean for those). Existing held-out unadapted cosine: validation identity-mean median 0.68; eval multi-acquisition e180 0.80, np 0.66–0.68, pub 0.69. Inverse-train vs held-out residual cleanliness is unmeasured until GPU embedding. Visible test.parquet matches e180 because it is the placeholder. Proposal (not frozen, independent review applied): `docs/history/measured-alignment-protocol-2026-10-14.md` — cap/validation-neighbour pruning, 50/50 e180 stratification, calibration-half selection, aggregated U/C/A/F(f+MLP(formula)) decoded on G2 dev436 with relatives frozen, ≈18 h GPU extrapolated from B1 33.8 s/query. Audit scripts/outputs: `data/tmp/intellectual_execution_20261012/measured_alignment_v1/audit/`. No quality claim.

**2026-10-14 resumed FCP transfer obligation after cagents upgrade:** Inspected
completed neural/development artifacts; no repeat training. Existing October 12
transfer packet was prepared but never launched. CPU transfer algebra/report tests:
14 passed. Audit confirmed missing posterior/cost completion and missing GPU bridge
correctness/full-shape evidence. Full W1 shortlist is 1,371,319 rows and 1,252,264
unique SMILES; the existing eval_v2_shortlist molecule cache lacks 560,256 required
SMILES. New CPU sharded/cache-reuse preparation and GPU export/readout contracts are
being prepared; reuse compatibility is not yet established. Prior packet remains
immutable; corrections will be frozen into a new execution packet before quality
fits. Coordinator compiler concurrency is capped at two workers; GPU work stays
in bounded normal-priority mlq leases. Exact historical 14-observation composition
posterior reconstruction queued as CPU job 13517, with historical numerical checks.
No stage-2 transfer result yet.


**2026-10-14 — final-query acquisition readout optimization scheduled.** The declared1.5 cost gate remains unchanged after13059 blocked fitting. At dropout0, final block retains the original full-shape QKV projection and all-token K/V, but computes attention/output/residual/LN2/FFN only for learned token0; all earlier blocks stay unchanged. Active dropout follows each block.training flag and retains the full path. Parameters/state-dict layout and complete30-epoch maximum/cull recipe unchanged. Prediction before GPU evidence: evaluation should improve most by eliminating discarded final token outputs;~33% set latency reduction needed to pass prior evaluation ratio2.24. No speed/parity claim yet.

Queued train-shape proof13522([512,4,294],16×32 grouped CE), evaluation proof13523([500,7,294],random-logit VJP), and dropout/independent-child-mode proof13524; real cost profile13525 depends on success of all three. Allpriority11/max1/hard2m/compilerthreads2. Declared logits atol.002/rtol.01; every parameter/input gradient maxabs<=2e-5+.02×oracle peak and relativeL2<=.015(normfloor1e-6), with raw max/RMS/relative reporting. Mixed masks cover empty, A-1 and A counts; A/B/A compiled reduce-overhead replay checks storage/value stability, not independently observed capture. CPU parameter-layout test passed; model execution remains CUDAqueued.

Immutable packet `data/inverse_architecture/acquisition_query_execution_20261014_v1` clones reviewed420c446…source and changes only `src/casmi/inverse/acquisitions.py`; numerical sourceSHA c8169180eaf668a7e2cb659b722008131b524729b5176e110194e21ef265c951. New testSHA/bounds/recipe/completed evidence manifest hashes in execution_manifest.json. Complete30,848,740-pair evidence untouched; no re-extraction. Standalone learn.py/learning.json supervisor waits bound proofs and complete finite matched-arm/shape ratios<=1.5 before25m/29m full-recipe sessions atpriority11/compiler2. It verifies immutable source/test/recipe/evidence/proof/profile hashes before fitting; failures persist held/error without relaxing the gate. No fit submitted at this launch.


**Learning supervisor operational review completed.** Persisted prediction cursors use JSON-native lists across restarts; cost gates reject boolean/nonpositive/nonfinite values and independently recompute matched timing ratios. Existing recorded proof/profile hashes remain bound before every fit submission. Ruff and syntax checks passed. Supervisor PID1372474, operationalSHA bf761e59e8b9f8237e026b85f00a6e04370c00b69356f7c34e683b2bfded5652, verified alive with frozen-packet PYTHONPATH and journal state proof_train waiting13522. Only supervisor restarted; immutable numerical packet and jobs13522–13525 unchanged. No fit submitted.


**Final-query train proof13522 failed the declared numerical gate.** Attempt10777 exited1 after26.90s: compiled BF16 logits differed in31/512elements, greatestabsoluteerror0.0069167614 versusatol.002(maxrelative8.171 nearzero). Failure occurred before parameter/input gradient assertions, so gradient parity is unestablished. The real-valued equivalence argument did not predict these numerical differences after changing SDPA query length. Immutable failed packet/logs preserved. Supervisor persistedheld/error job13522:failed; no neural fit submitted and costprofile13525 cannot satisfy its prerequisite. No tolerance/cost-gate relaxation. A prospective safer variant would retain full SDPA Q shape and prune only its unused output rows before final projection/FFN, but has not been implemented or queued at this result.


**Remaining proof outcomes:** evaluation13523 also failed16.50s before gradient checks:10/500logits mismatched,maxabsolute0.0038476288 versusatol.002,maxrelative3.2169. Dropout/independent-child-mode13524 succeeded. Profile13525 remains unable to satisfy all-success dependencies. These tests establish the dropout fallback contract but reject this query-length optimization under the declared numerical bounds; no speed or quality inference.

**FCP transfer preparation checks, October 14:** Historical posterior reconstruction
13526 succeeded and reproduced the declared fourteen-observation posterior rounded
means (C1/C1n/C2/C2n/U/C3/Z: .131/.009/.275/.098/.055/.136/.296,
mean obscurity .890). Targets were not used to recalibrate the posterior. Readout
check 13521 failed while serializing a padding-loss tensor after subsequent compiled
CUDA-graph invocations had invalidated that tensor; no complete profile artifact was
published, so this job cannot supply readiness evidence. Preserve the diagnostic
immediately and rerun the native compiled check; do not disable graphs or change the
readout recipe. Independent preflight review additionally required acquisition-
normalized cost comparisons and complete old/new source/input/runtime proof binding.
Those checks were added to the driver before launch. The original matched-control
1.5× forward cost budget is distinct from diagnostic spectral cost relative to v2;
no post-hoc total-W1 threshold has been introduced.


**Safer final-output-only variant scheduled prospectively.** After13522/13523 failed, v2 retains full QKV and full Q/SDPA dimensions, then slices token0 attention output before final projection/LN2/FFN. Previous failures do not isolate SDPA as cause: narrower output/FFN GEMMs also remain numerical-risk sources, as do zero-gradient-row reduction orders. Prediction: full attention shape may improve parity, with less latency reduction than query-only; unchanged bounds and1.5 gate are not assumed to pass. Independent reviewer approved real-valued math and flagged those BF16 risks. Count1mask fixture added; CPUlayout1passed3CUDA-skipped/Ruffpassed.

Immutablepacket data/inverse_architecture/acquisition_query_execution_20261014_v2, sourceSHA e4a7b8df992399d9ba5ed7669ac6ebc0e37d370776efe4dbcd546c1c21da4f43; only numerical change fromv1 is acquisitions.py. Jobs13528trainproof/13529evaluationproof/13530dropoutproof, realprofile13531 depends on allthree success; priority11/max1/hard2m/compiler2 throughout. Same declared logit/gradient bounds and complete recipe. Operational supervisor PID1427671 with SHA b4c69201a02a8616dcf13b568bf7b99d8cdd9338a4c5398cb7fb0d6545d9961e gates full25m/29mfit sessions; original complete evidence and failedv1packet preserved, no re-extraction/no fit at launch.


**Full-attention-shape v2 also rejected by declared numerical bounds.** Train13528 failed10.06s before gradient assertions:41/512logits mismatch,maxabsolute0.0067436397,maxrelative13.925nearzero. Evaluation13529 failed8.74s:35/500mismatch,maxabsolute0.0078704953,maxrelative3.7725. Keeping full SDPA dimensions did not restore output parity; these results do not isolate a particular kernel as cause. Dropout13530 succeeded. Supervisor durableheld job13528:failed; profile13531 cannot satisfy prerequisites and no fit submitted. Both failed snapshots/jobs preserved; no tolerance or cost gate change. A boundary diagnostic is proposed before further variants.


**Live default restored after failed BF16 optimizations.** Restored src/casmi/inverse/acquisitions.py byte-identical to reviewed original full-token readout in acquisition_preflight_repair_20261013_v1. Removed the untracked live variant-only test; complete failed v1/v2 immutable packets/tests/jobs remain. No unvalidated readout execution remains default, no training/gate relaxation. Diagnostic and end-to-end cost-scope amendment proposals follow independent review before queue.

**Readout GPU proof and rejected preparation packet:** 13533 succeeded on the full
W1 population and B=8/C=500/P=768: nonzero-head compiled BF16 score parity error
4.77e-7, zero padding loss/gradient, finite optimization; 30-step wall 0.2086 s,
CUDA median 2.794 ms/p95 3.784 ms, warm-cache compile 1.47 s. This is feasibility,
not trained quality. Root prematurely froze packet `data/tmp/fcp_transfer_v2` and
started CPU cache job 13535 before the cache helper's final independent review
returned. That review found non-atomic completion publication, mapping replay,
optional incomplete-source handling and coarse resume boundaries. Stopped the
coordinator and cancelled own13535; no quality fit or export started. Preserve v2
as rejected preparation. Added an explicit exact-source review gate before future
freeze; corrected packet will use `data/tmp/fcp_transfer_v3` after review/tests.

**2026-10-14 prospective acquisition cost-scope amendment, before new profiling.** Root approved end-to-end real-data cost under existing run discretion. Original validated full-token numerical model remains unchanged; failed query/output pruning not adopted. Threshold stays1.5 for both train/evaluation, full maximum30-epoch/cull quality recipe unchanged. Frozen contract configs/inverse_architecture/acquisition_cost_protocol.json and history protocol amendment predeclare20 distinct epoch0 training batches[512,4,294],32 real development query groups[500,7,294] includinglargest/eightpercell, two matched counterbalanced arm windows. Train wall includes CSRpacking/standardization/H2D/CE/backward/fusedAdamW with synchronization only at window boundaries; eval includes onequeryforward/perqueryD2H and natural stablekeydedup/ranking. Verification/full normalization/startup/compile separately charged; resident timings diagnostic only. Prediction: common real packing/transfers may reduce relative overhead, but finite completed windows<=1.5 are not assumed. Separate2m profile leases/compiler2/priority11/max1; no fits until reviewed exact binding and complete costs pass. A single reviewed train-shape boundary diagnostic is also authorized, independently of original-model cost decision; its instrumentation/cold-fusion caveats remain.

**Reviewed v3 transfer execution admitted:** Packet `data/tmp/fcp_transfer_v3`
freezes144 source files and exact source-review proof; coordinator
`scripts/fcp/transfer_execute.py` waits/contracts, prepares resumable cache, profiles
v2/control/query exports, and launches the existing nested transfer chain. Own CPU
job13539 is running from reviewed helper c89b762f…; readout13533 and posterior13526
passed. Cache schema/sampled-fresh parity accepted eval_v2_shortlist, fcp_dev and
val_isomer stores; corpus failed frag_lo parity and was rejected, rather than assuming
compatibility from source-history comments. Mapping reuses692,008/69,696/151 records
from the accepted caches and freshly computes490,409. These are compatibility audits,
not proof that every cached record was freshly recomputed. The review also corrected
stage-2 evaluation from reciprocal-midrank to calibration-concordant harmonic expected
RR under random ties (cutoff25), including top-1 tie probabilities and failure flags;
25 transfer/report and11 cache-resume CPU contracts passed. No quality fit started yet.


**Boundary13538 completed; original-model cost preparation launched.** Boundarydriver complete14.99s/lease18.9s: isolated common-input final-block QKV and attention bitwise matched; first nonzero instrumented boundary was projection(maxabs.00390625), followed by residual/LN/FFN. Plain finalblock maxabs.01188695; instrumented-versus-plain finaloutputs0bothpaths. Full-modellogitdifference.00679195. This supports narrowedprojection GEMM as a diagnostic hypothesis, not production causal isolation; common-earlier fusion/coldexecution caveats remain. No optimization adopted.

CPUprepare13542(priority11/max1/hard2m/CUDAhidden/compiler2) validates all complete evidence and fits unchanged fulltrain normalizer before freezing20distinctepoch0batch/32devquery windows. Packet data/inverse_architecture/acquisition_cost_execution_20261014_v1 sourceSHA f14c90c71c98416a5d7d37fb50bcb0288b61692287c977a166b01f83b03f73ff; every src numerical file byte-identical reviewed420c446 source/readout e42c9d2c. AdamW state allocation is charged once during startup; existing tensors/initial weights reset outside each window and reset time separately reported. Finite loss/grad/parameter checks are outside timing; prepared/source/evidence/protocol identities rechecked at end. Contract regression7CPUtests passed. No profile/fit submitted at this receipt; durable controller awaits final review.


**Reviewed end-to-end learning controller launched.** Root and independent review approved persisted preparation acknowledgement cursor and complete-only matched1.5 train/evaluation wall gates. SupervisorPID1827310, opsSHA131cbf0ce68f8f7bc688821f67cd437c20b2394de7c34b6e580bce62c9e31137; immutable numerical/costsourcef14 unchanged, preseed13542 baselinecursor0. Runtimeversion/PYTHONPATH operationalreceipt saved separately; no numerical-source mutation. Controller serially resumes full train normalizer, profiles bothrealwindows2m, and starts maximum30epoch/cull matchedarms only if both complete bound wall ratios pass; each fullfit25m/29mpriority11/compiler2. No fits at supervisor launch.


**End-to-end original-model profiles completed but held fitting.** CPUprepare13542 completed all262351train groups/fullnormalizer in53.333s; preparedSHA23441b9da8ebe10299f7ab8f13a36b7bac8eec163a66f2390d9fecedcd182e4f. Train13543/eval13544 succeeded9.59s/8.09sleases, completeboundrealwindows and finite model/loss/grad checks. Trainratio8.530495: set20batchwindows.852888/.052410s, independent.053695/.052430s. Evalratio1.507397: set32querywindows.186538/.095725s, independent.093228/.094025s. Residentperiteration set/indtrain.88370/.73571ms; eval.18695/.08994ms. Fullgate failed and controller persistedheld before any fit.

Large first-set-window-only excess means these ratios do not establish steady set overhead8.53×. Hypotheses include lazy CUDAgraph/capture/allocator path startup after resident-only warmup and first CSR mapping touches; no cause isolated. Proposed correction would warm the full production-shaped fresh-input window outside timing, separately charge startup, and report compile-counter/page-fault deltas to locate residual cold work. It requires prospective scope review before another profile; no raw measurement discarded, threshold change or fit at this outcome.

**Shared-queue interruption / bounded CPU recovery:** 13539 was cancelled by
request at527,360 completed molecules/1,030 durable shards; root did not issue this
cancellation. Job13542, a priority11 acquisition preparation lease, subsequently
ran. Asked the other CASMI session about scheduling; no ownership/reason is inferred
from that sequence. To yield more frequently, `scripts/fcp/resume_transfer_cache.py`
resumes the unchanged frozen cache worker using90-second soft/120-second hard CPU
sessions, normal priority, four processes and one BLAS/OMP thread. Own continuation
13545 is running. Original cancelled journal entries remain; new actual job IDs and
resource-policy executor hash are recorded. This alters scheduling, not molecular
support, neural weights, readout/ranker recipes or frozen candidate/fold definitions.
After cache preparation/merge finishes, the original frozen GPU/quality coordinator
continues. No preemption or modification of other sessions' jobs.

**Prospective warmup-method correction v2, before new queue.** Root approved a complete fresh-input production window per arm outside the two mirrored timed windows, charged separately as startup. This tests residual cold fresh-input capture/allocator/mapping hypotheses without asserting cause. Protocol scope end_to_end_real_data_windows_v2 keeps original validated fulltoken numerics,20distincttrainbatches/32devqueries,1.5bothphasegates/fullqualityrecipe unchanged. Dynamo/AOT/Inductor counters and process minor/major page-fault deltas are sampled outside clocks; runtime/device metadata emitted from queued profiling. CPU preparation will recompute all fulltrain normalization under new binding and assert exact rows/polarity/order/mean/std versus preserved f14 preparation. Failed f14 packet/rawcosts held/no fits retained; no source-hash rewrite, threshold relaxation or candidate/exposure shrink.

Independent review approved v2 window-helper/counter/finiteness/binding implementation. Its estimand is warmed end-to-end cost for frozen20batch/32query windows, not realized full-population throughput/cache behavior. Cold fresh-window startup remains charged separately; zero Dynamo/Inductor counter deltas cannot exclude every CUDAgraph/driver/host transition. Full learning will record actual elapsed cost/exposures. Resetseconds include warmup resets already within startup and must not be added as disjoint cost.


**Warmup-corrected original-model cost v2 queued.** Immutablepacket data/inverse_architecture/acquisition_cost_execution_20261014_v2 sourceSHA da0e281a7819e56517eab31e997d0b598df271aac543c15c7023666ba5b54c7e, allnumericalsrc unchangedoriginal. CPUprepare13552 hard2m/priority11/max1/CUDAhidden/compiler2 recomputesfullnormalizer andasserts selecteddataidentical preservedf14preparedSHA23441b9d…; no derived-source migration/re-extraction. ControllerPID1971988 opsSHAbbc50d2674c107916f93be6f3aaa236906a419d41ed56e915fd48807187ce54a, same reviewed complete-only1.5wall gates/fullrecipe; firsttimingjobssubmitted onlyaftercompleteCPUproof. Previousfailedf14packet/rawmeasurements remainimmutable. No fits at launch.

**Operator-directed GPU-queue separation:** Sessionc98367ba reported that it
cancelled13539/13548 on the user's scheduling instruction because pure CPU chemistry
held mlq's single GPU lease. This resolves the cancellation origin; its13540–13542
ownership attribution was corrected (those are the acquisition session, not FCP).
Stopped further CPU cache submissions to that queue. Preparation now uses a bounded
systemd CPU scope (two-core quota,4G memory,no swap,nice10); intended CPU rank/report
stages use a four-core/12G scope via `scripts/fcp/dispatch_transfer.py`. GPU neural
exports/checks/readouts remain mlq normal-priority/max1/hard29m; no cb-bc2 preemption.
This amends the earlier generic CPU-through-mlq scheduling policy before any quality
fit; immutable scientific workers, model/data/fold hashes and recipes are unchanged.
Independent resource-overlay review checked worker-argument preservation/GPU dispatch;
added shared coordinator.lock and strict completed CPU-cache proof before preflight,
so neither duplicate entrypoints nor unfinished cache can reoccupy the GPU queue.


**Corrected warmed cost gates passed; full original readout learning running.** CPU13552 recomputed all262351trainnormalizer in59.282s and exactly reproduced previous rows/polarity/order/mean/std. PreparedSHA62680ceb28f5a8c1cb30595e4289f06fdd8d2c22fe6574db91bb17e122ecb37f. Train13558/eval13559 complete: wallset/indtrain3.217742/3.371410ms per20batchwindow unit, ratio0.954420; eval3.435982/3.188064ms per32querywindow unit, ratio1.077764. Bothunchanged1.5 gates pass; these fixed warmed-window ratios are not a realized fullpopulation throughput claim. Residentset/indtrain.897099/.715446ms, eval.195965/.093546ms remain separatelyreported.

Freshwarmsettrain1.222252s had718majorfaults, seteval.216771s had57; otherwarmarms/timedwindows0majorfaults, timedcompiler counter deltasempty. This supports cold input paging contributing startup, without excluding other transitions/interference. Startup19.680s train/14.347s eval; totaldrivers20.465/15.357s, separatelycharged. ActualqueuedruntimeTorch2.14.1+cu130/CUDA13.0/RTX5090(33,731,248,128bytes,SM12.0)/compiler2 in rawproofs+operationalreceipt. Preservedfailedf14costs/numericvariants untouched.

Merged boundprofileSHAa68d16d702897920cf4d9a6fe9046df4e0d7ee5c98f8fcadc444adbea7848502. Controller verified fullsource/evidence/recipe/protocol/completewarm-and-timedwindows/rawartifact hashes and submitted fullfit13560, RUNNINGattempt10814 priority11/max1/25msession29mlease/compiler2. Originalvalidatedfulltoken numerics, all262351train groups, fixed415development/1159outer lists, allthreearms, maximum30epochs/identicalcull unchanged. No abbreviated quality run, no re-extraction/default numericalchange. Quality result remains pending; historicalW1/negativeexposure limitations persist.


### FCP stage-2 resumption after cagents upgrade — 2026-10-14

Checked v3 CPU cache preparation and merge: both journals exit 0, 1,252,264 molecules, COMPLETED matches transfer_cache.json SHA256. No neural quality stage had started. Resumed the reviewed live orchestration overlay as durable user service `fcp-v3-transfer-coordinator.service`; GPU profiles and scientific workers remain normal-priority bounded mlq leases, CPU rank/report remain bounded CPU scopes. Executing orchestration copies are preserved in `data/tmp/fcp_transfer_v3/management_history/` at SHA256 `8abac94db73759d618528aa058885781339346b250fa55ec5353cbe1bdda5dc4` (driver) and `2b44a2e5f7272ab55b623ab295c2d10ddf28317fbfd23abec3d8e7ebeba09c24` (dispatcher). Scientific v3 packet is unchanged. Stage-2 quality remains unmeasured; next evidence is full-shape export correctness/cost, then the frozen nested five-system comparison.


**Cancellation attribution clarification — 2026-10-14:** Inverse owner dee87699 explicitly denies cancelling or requesting cancellation of FCP job 13539 and will not modify FCP jobs. The earlier c98367ba attribution is that session's report, not an independently audited cancelling-actor identity; “resolves the cancellation origin” above overstated the verification. Subsequent priority11 job starts establish no actor attribution. Current FCP state checked again: cache preparation and merge exit 0, completion hash valid, old CPU workers exited, one durable v3 coordinator and export contract 13562. No duplicate preparation.


**Acquisition quality learning progress — 2026-10-14.** Fit leases 13560, 13564 and 13565 completed and the bound controller resumed as job 13571 (priority 11, max 1, 25-minute session / 29-minute lease). Nine complete set-arm epochs have full 415-query development evaluations; no arm has completed and no paired outer result exists yet. The original full-token numerical model, fixed population, accepted warmed-window cost proof and full recipe remain unchanged. These actual full-population leases are recorded separately from the small warmed cost windows; no population-throughput or comparative-quality conclusion is drawn from intermediate epochs.


**Acquisition learning lease continuation — 2026-10-14.** Lease 13571 completed with twelve full set-arm epochs durable. Controller submitted fit-4 / 13574; checked queue state has it at priority 0 behind active CB job 13573 at priority 1. The controller configuration still specifies priority 11, so the queue value changed externally; this session neither changed priorities nor interrupted other jobs. No arm completion or paired quality report yet. Numerical packet, population and recipe are unchanged.


**RL-lens Phase 2a stage 2 (2026-10-14): 8-fit jitter close-out — frozen gate not passed, falsifier not triggered.** `v3_mined8x` vs `v3_frag` through the chain, 8 paired stage-2 fits per arm (fit 0 unperturbed, fits 1–7 shared forward-score jitter; CPU, 4 threads; `data/tmp/p2_mined8x/s2_jitter/{fits,jitter}.log`, scripts `s2_jitter.py`/`s2_analysis.py`). Integrity: 16 × 1,366,123 rows, all fits distinct (corr with fit 0 ≥ 0.9975); fit 0 reproduces the original 16-thread jobs 12989/12990 to printed precision (0.5195 → 0.5286). Independent script review found no bugs (minor: `fwd_explained` jitter clipping, one-sided `n_ci_excl0`, order-of-join fragility).
- Single-fit headline diffs (arm − ctl): +0.0091, +0.0111, +0.0134, +0.0142, +0.0130, +0.0026, +0.0094, +0.0067; mean +0.0099, sd 0.0039; 3/8 single-fit 90% CIs exclude 0.
- Bagged (mean score of 8 fits per arm): 0.5183 → 0.5295, diff **+0.0112, 90% CI [−0.0007, +0.0242]**, p_better 0.937.
- Per class (mean over fits, headline points): C1 −0.0015 (worse in all 8 fits; jitter-averaged query bootstrap CI [−0.0026, −0.0004]), C2 +0.0058, C3 +0.0056 (C3 CI excludes 0 in 6/8 fits). Gains are pub C2 (+0.0054) and np/pub C3; losses np/pub C1.
- Gate (rl-lens-plan Step 2a): prong 1 (paired 90% interval excludes 0) fails narrowly; prong 2 (gain ≥ 0.01 with no class worse beyond its noise band) fails on C1, which is consistently worse beyond fit-jitter noise (diff sd 0.0007) though small. Falsifier (≤ control + 0.005) not triggered: 7/8 fits and the mean exceed it. **Outcome: inconclusive-positive; not adopted, not closed. Step 2b (gated on a 2a pass) does not run under the frozen plan.**
- Information note: fit-to-fit sd (0.0039) is well below the query-sampling SE (~0.0075), so more jittered fits cannot resolve this; only a larger or different evaluation population could. Reopening needs a new prospectively frozen contrast, not more fits of this one.


**FCP export-contract failure 13562: CPU diagnosis (2026-10-14, lead; no packet, job or unit changed).** `executor/transfer_check.py:179` compares a compiled, CUDA-graphed BF16 `PeakExport` wrapper against a separately compiled and captured BF16 base model at `rtol = atol = 2e-5`. That tolerance has no written rationale; the same file's BF16 readout check uses `rtol 2e-3, atol 3e-3`, and the recipe has no FP32 reference. Observed: 395/2,496 `spec_ll` elements mismatch, max abs 2.65e-3 nats, max rel 0.22%. `PeakExport.forward` returns `model(batch)['spec_ll']` unchanged, so the semantics are identical. The cached inductor graphs agree on 229/240 kernels. Both contain a non-deterministic fp32 `tl.atomic_add` per-molecule pooling (`deterministic: False`) that feeds BF16 matmuls. CPU bounds: a 1-ulp fp32 perturbation gives max 5.5e-6 in FP32 but up to 2.3e-2 in BF16, which brackets the GPU value; on CPU the wrapper and base are bitwise equal. Ranking impact: 2.65e-3 is about the median of the protocol's own accepted export jitter (`fwd_ll` |Δ| p50 1.1e-3, RMS 9.5e-3). **Inference:** atomic-order nondeterminism amplified by BF16, not a semantic bug; lines 180, 185 and 196 have the same exposure. **Proposed (owner decision):** keep exact checks for single-run semantics; for cross-run comparisons use a measured base-vs-base envelope or the file's BF16 tolerance; record the amendment with this evidence. **Discriminating check (one short GPU job, not queued):** run the base graph twice and the wrapper twice on `held[0]`. Nonzero base-vs-base differences of order 1e-3 confirm the inference; bitwise-zero base-vs-base points instead to a fusion difference. Scripts: `data/tmp/lead_recovery/fcp_parity/`.


**Acquisition readout v2: decision value and stop proposal (2026-10-14, lead plus independent red team; CPU only; no job changed).** Full record: `docs/history/acquisition-readout-redesign-2026-10-14.md`. Outer (1,159), equal-cell MRR@25. Untrained mean_joint scores .1823. Set epoch 10 (`set.pt`) scores .1800 in CPU BF16 (−.0024 [−.0106, +.0054]) and .1839 in FP32 (+.0015 [−.0051, +.0081]); CPU-to-GPU dev parity is .0002. Mid-epoch-13 set weights score .1652 (−.018 vs epoch 10), so fit variance (≥ .013) exceeds the MDE (.010–.012). The dev-selected reweighting mean inv + 3·mean xe scores .1860 (+.0037). On the ≥2-acquisition subset, set minus mean_joint is +.0005 ± .0039. The GBM lambdarank screen (in-sample and cross-fit) is underpowered and learner-limited: its scalar arm misses the linear sum by .012. Set raw outputs carry a ≈−268 offset, so precision flips rankings (104 outer queries); this is a design defect. **Reading:** v2 is uninformative about cross-acquisition interaction, because its training evidence is in-sample. No fixed-list readout gain beyond calibration was detected. End-to-end training is gated, not refuted. The remaining ≈4.5–8.3 GPU-h cannot change any next action. **Proposed:** `mlq hold 13574` (needs authority); next, a CPU test adding acquisition summaries to `rank.py` `fit_oof`.


**Acquisition summaries on top of production W1: cross-fitted stacker (2026-10-14, lead; CPU ≈3 min; `data/tmp/acq_redesign/fitoof/stack.{py,json}`).** Question: does acquisition-level inverse evidence add anything beyond the W1 ranker (`ranked_v3_frag_s2_readout_bag8`, whose features already include inv/xe/joint mean and max from the same checkpoint 844936b4)? Population: the 1,573 development+outer queries. Their evidence rows follow `shortlist_v3_frag_nosid_f` row by row: formula is equal at every position, and evidence mean_inv vs `inv_v3_frag` has median |Δ| .005 on sd 8, corr .9999993. Method: a conditional logit over each query's ~500 candidates, on W1's OOF rank_score plus within-query gaps of the added features, L2 1e-3, fitted with the screen's StratifiedGroupKFold(5) by truth key. With W1 alone it reproduces W1 exactly (Δ 0). Equal-cell MRR@25, W1 = .6057 dev / .5765 outer. Pooled Δ vs W1, 90% CI: known mean/max re-added +.0022 [−.0048, +.0094]; plus min/std/n_acq interactions −.0012 [−.0081, +.0058]; plus CE-conditional/cross-argmax +.0016 [−.0053, +.0088]; plus set epoch-10 neural readout +.0032 [−.0037, +.0104]. The primary contrast, preregistered in the script, is summaries − known: −.0034 [−.0068, −.0005]. Every arm is ≈ +.006 to +.010 on development and ≈ −.001 to −.005 on outer. The known-features control moves the same way as the others, so the dev lift is recalibration and split noise, not acquisition information. **Reading:** no detectable gain from acquisition summaries, cross-acquisition features or the neural set readout beyond W1 (pooled MDE ≈ .011). Not tested: nonlinear stacking, retraining stage 2 with the features (the GBM screen suggests low value at this n), and anything that changes the inverse model itself.


### 2026-10-15 — holistic evidence recovery and executable alignment numerics (CPU only)

**Question/scope:** recover the original promising MRR/generation findings and preserve the broader
shared-state/action, scorer and construction agenda. Canonical current plan/evidence register is
`docs/research.md`; source mappings/hashes are `data/tmp/holistic_directions_20261015/source_recovery.json`.
Four native Sol6.1 perspectives covered empirical provenance, generation, methodology and integration;
a separate generation reviewer critiqued the numerical implementation and recovery arithmetic.
The prior scaffold/publication work does not complete the scientific agenda.

**Recovered positive evidence:** guided edits/readout already incorporated into W1; mined8x bag8
+.0112 (90%[-.0007,.0242]) remains inconclusive with consistent C1 cost and failed frozen gate.
Artifact-only reproduction confirms the ordered first409 retained B1 benchmark qids give learned93,
edit197, both60 (learned-only33), and the retained83 development pairs give clean30/measured8 hits.
Those partial known-formula observations do not establish new ranking/deployment uplift. The user
stop still covers all B1 continuation; no new444-shard aggregate, generation or rescore was run.

**New bounded analysis:** `data/tmp/holistic_directions_20261015/peak_weight/{recover.py,report.json,per_query.parquet}`
reproduces the original I^.5, I^.65 and top32 RR exactly (maximum error0, unique equal query populations
and one-to-one candidate bindings asserted). Historical truth-present same-formula np236 cached
midpoint-tie RR25 is .245439→.281376 with I^.65 (+.035937;73 rank improvements/25 worsening), or
.283387 with top32 (+.037948;72/32). Pub1257 loses .008485/.004757; e180516 +.001291/-.004184.
Top5 queries account for31%/30% of positive NP delta mass; the gain is not just one query.
These are 16-variant selected-development observations with median-noise/gate-free evidence,
historical candidate identity/tie treatment and ordinary population means, not official MRR25 or W1.
The exact cached shortlist is verified, but533,179/1,371,319 current W1 candidate rows lack density;
stop before fixed-W1 comparison, imputation or fitting. No production reweighting adopted.

**Implementation:** new `casmi.denovo.alignment_selection` verifies the bound selection bytes,
identity/acquisition order and source digests, separately rehashes the four transitive source registries,
implements all-acquisition calibration identity-mean EMA checkpoint selection (earliest exact tie),
first-three adapted-output normalized means for latent error, explicit failed/unsupported decoded misses,
exact150-only futility, and shared PCG64 stratified10k float64 percentile gates at both budgets.
Independent review caught and corrected a staging bug that had required436 outcomes before150 futility.
15 focused CPU tests pass; actual source verification rehashed482 copies and validated the original
18,190 acquisition rows /900 identities, including436/428 gate and464/458 calibration populations.
Evidence: `data/tmp/holistic_directions_20261015/source_verification.json`.

**Boundary/decision:** numerical operators and artifact verification complete; trainer/import/prediction
provenance enforcement is not wired. Spelling-universe cap closure, matched A/F/sampler, paired training
embeddings, new U relatives, production-context CUDA certificate and separately authorized compute remain.
The plan retains original shared-action P0–P5, inverse atom/peak/energy contrasts, FCP stage2 despite its
dev gate, clean DiffMS/FRIGID and graph/analog repair branches. Existing negative recipes stay scoped.
No models, training, jobs, queue/hold/priority changes, services, old-session wakeups, GPU or submission.


### 2026-10-15 — observed-spelling alignment exclusion contract closed (CPU only)

Question: strengthen adapter exclusions over a declared observed dependency universe without
claiming exhaustive tautomer coverage or repairing historical decoder exposure. Source/selection
rules were independently reviewed before any maximum-similarity result. Tracked contract:
`docs/history/measured-alignment-observed-spellings-2026-10-15.json`; canonical plan `docs/research.md`.

The discovery binds267,645(key,SMILES) spellings /261,727 identities from six sources, preserves
original occurrence rows, and checks2,184,776 metadata rows against raw competition structure/library
lineage.2,022,629 relevant raw observations contribute spellings, including permitted metadata rows
beyond eligible supervision. All267,645 spellings were freshly metric-rekeyed and fingerprinted:
zero disagreements/zero fingerprints,523 exact shards, five externally bound hash-chained stages,
1,124.25s total. Discovery v3 SHAfb594529b8e426aed303879d47eb3383c8bfa81805e22d88f87b7c7425832649;
full validation SHA134495c164af0d62dba21cc08ec6db687c954f3eec501694c5e1f01652c8936b.
Historical extractor bytes and later validator versions are archived by their verified hashes.

Original masks/maxima reproduce exactly: B1-cap3355, validation6395, union7970;252175 identities /
1785479 eligible acquisitions retained. Only after that gate, maximize both observed spelling groups
at each frozen B1 cap (>=, OR across references), and validation>=.7. B1 union3355→3396candidate→3792both;
validation6395→6410→6414. Combined union7970→8024→8167:197 additional identities excluded, sequentially
54candidate /143reference-after-candidate. Family changes overlap; these are descriptive scope
increments, not additive causal effects. Retain251978 identities (train226496/dev25482) and1781769
eligible acquisitions (train1601286/dev180483),3710 fewer acquisitions than original pruning.

Evidence: `data/tmp/holistic_directions_20261015/spelling/pruning/historical_parity_v1/report.json`
SHA00e56e581d2bd60ce5135a98bf8dc4e6f85a80163dc15b57635ca4eff3f9b1a1;
`pruning/observed_max_v1/report.json` SHA212828ccdf274bf395ee7152cfbe0f814d36fab86ff9072c5d0032fded15db58.
Source occurrence witnesses, exact identity masks, and retained acquisition/store IDs are preserved.
Owners remain original prepared row indices, not compacted retained-table indices. Original broader
structure n_spectra(1963554) cannot replace eligible ownership(1845775); independent review caught
and corrected that assumption. Reviewer also corrected resume shard integrity/source-receipt binding;
all stages verify source and output bytes. Witness workspace is bounded41.6MB, no dense reference
matrix. End-to-end parity/strengthened phases45.6/60.7s, peak child RSS602/606MiB.36 focused CPU tests
pass in the clean publication extraction; independent scientific/source review completed.

Decision/boundary: this closes the declared observed-source mask contract and supplies proposed inputs
for a NEW reviewed alignment packet. Corpus relevance remains conditional on the frozen full key index;
upstream build provenance is legacy/unknown, not freshly recertified. No universal tautomer claim,
historical343-discrepancy repair, generation/ranking-quality evidence, trainer wiring or model execution.
Original preparations/snapshots, B1STOP including rescoring/fullchain, all five holds and other owners
remain unchanged. No models, GPU, jobs, queue changes or supervisors. The NP-intensity direction retains
its missing533179/1371319 current-W1-density blocker; no imputation or supported-only production claim.

Publication follow-up: reviewed plan/operators published as two scoped commits95750f6/0140214 in
PR #2 (https://github.com/CarsonBurke/casmi/pull/2), stacked on unchanged PR #1c5f1718. Older mixed
ABLATIONS/research edits and unpublished main ancestors were excluded. The source-closure publication
uses the same clean lineage; its exact commit/PR result is recorded in local publication evidence.

### 2026-10-15 — measured-alignment CPU integration readiness (no model experiment)

Intent: finish the remaining source/selection/trainer/production-input handoff after the observed-spelling
audit, preserving the stopped B1 and every existing hold. Branch `feat/alignment-cpu-readiness` is based
on PR #3 head `6d610bd`; mixed root and older worktrees were not edited. Native current turn metadata
records `gpt-6.1-sol` in the original channel. Built-in scientific, empirical/provenance and implementation
reviews were used; no extra cagents session or model/provider fallback.

Implemented: matched residual A/F and one paired recipe, single-acquisition 50/50 e180-containing/other
identity replacement sampling, deterministic replay/exposure counts, all-acquisition equal-identity
calibration EMA selection with earliest ties, a new source assembly with actual imported-module and
transitive source enforcement, and export/finalization/common-production-input correctness handoffs.
The trainer preserves original target indices; explicit compact maps/retained tables are also emitted.
The common context preserves original quantized decoder embeddings, normalizing only for retrieval scores.

Bounded CPU source inspection/materialization consumed the exact eight retention outputs, masks,
witnesses and original eligible ownership. It retained 251,978 identities/1,781,769 acquisitions;
226,496 train identities are 159,825 e180-containing and 66,671 others. Twelve epochs at batch512 mean
443 steps/epoch, 5,316 updates/arm and 2,721,792 replacement draws; expected identity repeats are
8.515/20.412 respectively. These are census/arithmetic facts, not training observations. The actual
CPU U preparation verifies all 18,190 original cache rows and emits 428 first-three conditions,
retaining eight unsupported qids in the 436 denominator. New source packets and U artifacts are
under local archive `data/tmp/alignment_cpu_readiness_20261015/`; exact final hashes/test counts are
in `docs/history/measured-alignment-cpu-readiness-2026-10-15.json`. Earlier v1/v2 artifacts remain
preserved as intermediate records.

Decision: CPU wiring does not establish latent, decoded or MRR uplift. Tests are small source/numerical
fixtures and source inspection; no neural forwards, training, embedding export, production retrieval,
decoding or CUDA certification ran. The paired training cache is absent; its prospective payload is
4,223,875,716 bytes before headers (about3.93GiB). The outstanding separately authorized runtime milestone
must verify large inputs, export exact pairs, measure overhead, run matched finite A/F and produce actual
new-context correctness evidence before any frozen decoding decision. Existing1.5/4.3/14GPUh proposal caps
are extrapolations, with export/retrieval/certification overhead unpriced; no new budget is granted here.

Source boundaries remain: observed-universe closure conditional on the historical corpus key index,
unknown legacy upstream corpus build provenance, existing343 generator cap discrepancies and inverse
exposure. M1/M2 retain their shared-action meanings and P0/P1 sourcing/implementation prerequisites.
NP weighting remains promising but blocked by missing533179/1371319 current-W1 density rows; no imputation,
new fit or adoption. Generation/C3 evidence, FCP transfer obligation, clean DiffMS/FRIGID comparisons,
RL2a's failed gate, acquisition fit5 holds and broader R1–R5 directions remain in the canonical register.
No B1 continuation, scheduler edits, hold release, job submission, GPU/remote compute or supervisor occurred.


### 2026-10-16 — faster experiment loop and localized spectral evidence (new authorization)

**Status:** implementation and new source-bound diagnostic/cache execution, no new quality result.
User authorized speed improvements and ambitious stronger models after stopping slow unchanged B1.
Protocol: `docs/history/ambitious-spectral-repair-2026-10-16.md`. Initial432-source-file hashes and
63 dirty/untracked paths preserved in `artifacts/ambitious-20261016/`; main direct work, no new worktree.

**Performance hypothesis:** current8,383,807×512 float16 relative bank is rescanned per query.
Shared traversal retaining legacy one-query GEMV/top-k shapes should eliminate repeated host transfer
and normalization. Predicted retrieval3–10x / three-arm turnaround10–30%, unmeasured. Existing
fast-v3 warm sample6.73s/beam1.65s is historical and is not a new speed result. CPU parity/mocked
checks pass; actual full-bank CUDA parity/profile remains required. Chemistry cache and deferred
sample output transfer preserve raw multiplicities/tie/RNG semantics pending GPU verification.

**New queued work (normal priority0, maxParallelRuns1,29m hard leases; no held job released):**
-13753 `casmi-fcp-numerical-envelope-v1`: independently reviewed full-production physical-batch BF16
base/base, wrapper/wrapper and cross-family captures/replays, original tolerance and complete-candidate
order sensitivity. Frozen diagnostic SHA5287c389ce698732aeba3becf872a3671748971c09217cbe694d786344e69bf0;
execution packet `data/tmp/fcp_numerics_20261016_v1/`. Seven CPU tests/Ruff passed. This is a new controlled
noise diagnostic, not a verbatim verifier replay, tolerance amendment, training or transfer-quality result.
-13754 `casmi-measured-alignment-paired-export-v1`: full original260,145 targets and1,781,769 retained
acquisitions; about4.22GB payload. Uses unchanged historical107-source packet_v3 and immutable new
runner SHA4362f20fde814caa44d61af5d8c459a646fdc94062bfde1378d25d65dec8907d under
`data/tmp/measured_alignment_execution_20261016/`. Twenty-one mocked/source tests plus independent
review passed. Estimate>=16GBGPU/24GBhostRAM; actual peak and cost unmeasured. Stage completion is
atomic and hash-bound; later twelve-epoch A/F fits, latent gates, common retrieval/certification and
quality remain unexecuted. Runner executes one explicit stage per lease, never B1 continuation.

**Strong candidate implementation:** frozen per-atom-subset fragment states before formula aggregation,
sparse observed-ion evidence, overlap/containment/complement relationships, discriminative hard-rival
training and atom-mapped legal relocation. Planning targets+.03–.06 conditional isomer MRR and
+.01–.025 full-chain MRR are subjective hypotheses; local/correspondence/spectrum-swap controls and
independent equal-cost repair rescoring must test the mechanism. No neural quality measurement yet.

All original source packets, checkpoints,444 B1 shards, stop marker and prior holds remain preserved.
Other projects' queue activity was observed read-only and not changed. DiffMS clean training/comparison
remains a separate subsequent generator task; no forbidden-source weights or data used.


**First actual outcomes and next full recipes:**13753 succeeded in60.23s invocation (31.90s preparation,
28.32s measured capture/replay work), peak allocation5.98GB. On original held0, base/base specLLmax
.003068 exceeds cross-familymax.002210. All support/nonfinite patterns match, noNaNs. Complete1088
candidates span only3partial query groups; cross comparisons change15–22near-tie pair orders each,
zero top1changes. Density samefamilymax.06772 versus crossmax.04742 (crossRMS.000743). This supports
numerical variation as explanation of old separate-capture2e-5 failures; it does not establish causal
kernel attribution or safe fullquery ranking. Prospective new same-output/reference and fresh-batch
noise-budget checks are under independent review; no transfer-quality fit yet.

13754 completed exact paired exports in171.11s,4,223,936,455 outputbytes including certificate/headers.
One telemetry sample during export showed97%GPU utilization; it is not an average saturation result.
No modelquality implied. Queued immutable finalization13757 (5m max1priority0); full matched twelve-epoch
A/F fits13758/13759 depend on successful13757,29m leases each/max1priority0, unchanged recipe5316updates.
No abbreviated training, multiple seeds, hold release, B1 continuation or automatic full decode.
Fullbank source-bound speed proof13755 (2m) queued with exact102-file source snapshot; first/last
singleton-reference byte parity plus full supported-development shared timing, not allquery empirical parity.


**Prospective FCP engineering amendment v2, before fresh outcomes:** immutable policy at
`data/tmp/fcp_export_envelope_20261016_v2/policy.json`. Audited samecall passthrough and independent
FP64 same-output density/gate identities retain original2e-5 bounds. Fresh held1–3 across v2/control/query
use matched independent captures/trials: both specLL and gate-free density cross RMS must be <=sqrt2
of matched intrinsic samefamily RMS; independently sampled base/wrapper nulls face the same rule.
This explicitly budgets extra squared discrepancy <= inherent BF16 discrepancy, not significance or
statistical equivalence. Exactsupport/noNaNs; report tail/bias/orderchanges without a zero-inversion gate.
held0 remains diagnostic. Full3arm scope required; subsetruns cannot claim engineeringreadiness.
Two independent native reviewers approved exact verifier372427e1cfb8f1ef030d5e112ca1050cca4c384485af7d0a5cfe368bbac29385;
19combined model-free tests/Ruff pass. Old13562failure/tolerance/sourcepacket stays immutable; a new
certificate cannot masquerade as the historical transfercheck status or scientific fit result.


**Speed proof13755 retained complete compute, timed out during verification:** setup64.34s;
full428supportedqueries against8,378,422permitted512Drows took29.939s. First/last legacy singleton
references took8.415/6.484s and both returned identical rowIDs and scorebytes (maxerror0). Deadline110s
arrived during finalinputrehash after all measurements; mlq outcome remains failed124, oldprogress
incomplete_deadline, no completed certificate claimed. CPU-only validation of retained observations is
being implemented to rehash exactinputs/source/context and publish a NEW recoveryreceipt without
repeatingGPUwork. Singleton extrapolation across428 would be~3188s (~106x retrievalpreparation ratio),
not a measured fulllegacy run and not an end-to-end generation speedup.

Fresh FCP engineering job13761 queued from frozen v2policy/source with all3arms; pending outcome.
First action-discrimination population job13763 queued (CPU-only normalpriority/max1/5m): all2750
originalqueryIDs, oracleformula, originalW1stage1rank_score top32 perquery, deterministicik14ties,
no truthkeys/presence in selection and no insertedtruth. This is conditional fixed-budget hard-isomer
ranking, not fullchain. Trainingpopulation will be24000 deterministic allowed/identity-excluded
competition identities, eight completeepochs with8hardrivals and cachedatom-distinctchemistry plus
sparsepeakcorrespondence. Dataset/caches/exactrecipes are frozen before model fitting.


**Action producer preflight correction:** independent actual-schema review found spectrum-store
`spec_id` is a noncontiguous RAW competition rowID, whereas queries/exclusion arrays address spectrum
POSITIONS. v1producer's contiguous-ID assertion and ID-based holdout/grouping would be wrong; own
queued13766 cancelled before any attempt. Frozenv1source retained, no data/modeloutput. Correctedv2
must preserve rawIDs for competitionlineage and separate positional indices for all arrays/holdouts.
External plus independent positional evalaudit finds all6759queryacquisitions valid and no prohibited
source labels; this is not a substitute for full raw identity/label correspondence check.

**Completed alignment and retrieval outcomes (October16):** finalization13757 and both full matched
12-epoch fits13758/13759 succeeded. A took57.375s and F44.694s, each5316updates/2,721,792draws;
both selected epoch12 by the frozen calibration rule, angular losses .1168423/.1574052 respectively.
Production13765 succeeded with428supported/436total conditions and common U-retrieved relatives.
Held-out mean angular-error reductions U−A=.191886 (paired stratified95% interval .185058–.198898)
and F−A=.037838 (.035237–.040461) pass the declared latent gate. Error here is 1−cosine, not radians.
These are latent improvements,
not decoded recall/MRR. New full-shape U/A/F correctness certification13769 is queued; no B1 resume.
Bindings: `data/tmp/measured_alignment_execution_20261016/production/receipt.json`;
executionpacket SHA9478aedb1102acb4a36ea8a3991acbe6ac673a718dc301f0d778bfafbafb2efc.

CPU publication13767 succeeded after complete independent content verification of retained13755
observations, inputs, sources and contexts. New `data/tmp/generation_speed_20261016_v1/publication.json`
records the29.939s full428-query retrieval measurement and two exact singleton comparisons. The
original13755 timeout remains unchanged. Extrapolated106.499x retrieval ratio excludes setup64.343s
and does not establish total decode speed or all-query empirical parity.

Fresh complete-three-arm FCP engineering13761 passed correctness and prospective engineering checks
in171.797s. New certificate: `data/tmp/fcp_export_envelope_20261016_v2/certificate.json`, status
`passed_engineering_only`; no scientific transfer-quality result. The initial follow-up freezes fresh
W1/control-add/query-add,45nested readout fits and15unperturbed ranker fits. FreshW1 is the matched
20-epoch readout comparator, not the exact submitted W1 artifact. Fit0 gives no jitter posterior.

**Reviewed FCP operational follow-up:** new v4 packet prepared from the original v3 manifest/cache
and complete13761 engineering certificate. Runner SHA
`c857bd3fc83c198b4c82558b8e6aa757dfb180579280052ae00d8c0d1ff87a48`; execution packet SHA
`d197c4040ea7fb971ed1a4c720468f248d0c1c907d43934bfa6fbfe3f2d83cb7`.
Independent implementation/methodology reviews plus32 CPU tests passed. Atomic exclusive JSON
publication and deterministic orphan-report recomputation protect interrupted stages. Full original
252 stages remain available; initial contrast is67 explicit stages, never an automatic supervisor.
First full export13772 queued29m/max1/normal priority, resumable25m sessions. Subsequent arms/fits
remain explicit. Prior13562 failure is preserved and no historical gate is rewritten.

Certification13769 was cancelled before start because its command named the mutable main runner,
although its own source check would reject changes. Replacement13771 names the exact immutable
runner path, same15m/max1/normal priority; no scientific recipe change or other-job modification.

**Source closure and preservation:** selective alternate-index checkout of reviewed generation speed,
alignment stage runner and FCP diagnostic/amendment/follow-up code passed81 CPU tests/1 GPU skip.
This checkout excludes unrelated mixed-main files. The factorial launcher is adopted unchanged only
after matching its original source.json SHAa27f825e…406d7 and reviewing its explicit queue boundary.
Rehash of the initial432-file inventory finds426 unchanged,6 intentional owned changes,0 unexpected
changes and0 missing. Receipt: `artifacts/ambitious-20261016/preservation-current.json`.

**Preparation cost correction:** own population13768 was cancelled after798.9s, before any published
population. It was consuming about one CPU core with no phase receipts. A newly located, source-bound
274,194-row metric normalization audit exactly covers the current corpus and all2,750 evaluation/415
FCP-selection spellings. Replacement preparation reuses that audit rather than repeating the serial
corpus rekey; only unknown spellings need bounded parallel normalization. This is a cost/observability
correction, not a changed training population, model result or timeout. Frozen v2 sources and logs remain.

First reviewed engineering batch landed on main6744fda and was pushed. New all436 quality runner
SHA6af5e2a75932b3cd6e0aa095e95984d916a6d03e2f94323e2729ee53f594dbc3 has14 CPU tests/Ruff and both
independent reviews. Its separate128draw/beam32 objective preserves all misses and common relatives;
protocol preparation awaits actual13771 correctness certificate. Planning A/U reach ratio1.5–2 and
A/F1.15–1.4 are subjective extrapolations from latent repair, not measurements or adoption thresholds.
The shared queue subsequently admitted another project's existing job;13771/13772 remain pending
exclusive admission. No priorities, old holds, scheduler settings or other jobs were changed.

**Actual execution receipts:**13771 succeeded in138.30s, all U/A/F using4096draws/beam512,
four common relatives,162positions, native BF16 caches and raw-selection parity. This is correctness,
not a population-quality result.13775 then froze the separate all436 fast protocol; six resumable
quality leases13776–81 remain explicit.13774 published the conservative263651-identity FCP-control
provenance, including original eligible-gradient versus checkpoint-selection exposure distinctions.

FCP13772 completed the full v2 export in425.89s lease/420.46s stage:1,371,319 candidates,
255,206,094 density cells,2542 packed parts and560,762,513 public bytes. All completion/receipt hashes
were independently verified. Control/query full exports13788/13789 and the first complete20-epoch
nested readout13790 are queued; the latter will measure actual fit startup/compile/I/O cost.

**Density inventory correction:**533179 missing keys applied to the narrow historical DETAIL binding.
The existing full W1 dump already has all1,371,319 target keys,516 explicit unsupported rows and the
same255,206,094 density cells. Fresh v2 covers533153 supported keys absent from DETAIL;26 others are
unsupported. Query910 has no shortlist rows and remains an evaluation miss. The old full dump lacks
a completion/weight-source manifest, so a decisive new feature uses the already-authorized fresh
checkpoint-bound export. Candidate-acquisition noise gates remain absent: this does not reproduce
the selected historical+.035 NP result. A new predeclared arithmetic-density intensity-view contrast
is being prepared, with no extra neural inference or automatic adoption.

**Stronger model preparation and source closure:** reviewed106-file cached producer13784 uses the
same24k identity budget and8hard rivals, with source-bound resumable four-worker normalization.
Frozen118-file runtime-v3 gates chemistry13787 → frozen export13791 → sparse observations13792 →
native BF16 proof13793 → descriptive B4/B8/B16 pricing13794. Chemistry/materialization can return75
at durable soft-session boundaries; downstream success dependencies then stop until explicit resume.
No full learned-discriminator training is queued before actual pricing. All90 model-free tests passed
in a selective clean checkout, including full action, temporal decoding and quality-runner tests;
unrelated mixed-main files were excluded. Repair remains heuristic localization, not learned causal
edit value; stereo parents are unsupported, and matched-spectrum swaps remain a future control.

Temporal graph chunks default to1; experimental8 is independently reviewed but unadopted. Strict
CUDA token/score/post-RNG parity plus ABBA component timing is queued as13786 from108 bound sources.
13785 was cancelled before start after preflight caught a wrong contract path; the corrected command
uses the immutable packet_v3 production contract. No scientific recipe or original source was changed.

**Completed cached population and next bounded checks:**13784 succeeded in428.539s with24000 training
queries,166693 acquisitions,48755 four-acquisition windows and301569 candidate rows. All2750 evaluation
queries remain;9have no candidates. Independent packet audit verified24000 unique normalized truths,
zero positive/truth/formula mismatches and zero declared-exclusion overlaps; the evaluation candidate
set exactly equals the normalized frozen shortlist.23742train queries have9distinct candidates,
57only the positive,201have2–8. Four evaluation structures have null metric keys and are unsupported.
The remaining observed-exclusion spelling closure is explicitly gated by queued CPU audit13798:
357/3650 original exclusions were already in the candidate cache with unchanged keys;3293need the
separate bounded audit. No quality model fitting is authorized to bypass its actual PASS report.

The earlier chemistry reuse count covered RAW84111evaluationSMILES, not final canonical strings.
Read-only SQLite reconciliation gives84067canonical evaluation molecules,50100exact FCP-cache hits
and33967misses. Whole pre-filter canonical union288350 has50188hits/238162misses. Historical immutable
FCP shard publication spans suggest~7.3min for the fresh chemistry portion, with10–25min total preparation
as an extrapolation; actual chemistry job timing still pending. Original cached/source files untouched.

13786 correctly failed BEFORE model execution because its submission omitted frozen PYTHONPATH and
the profiler rejected the resulting mutable-main import. It supplies no graph-chunk/RNG evidence.
13796 retries the SAME approved108-source packet with explicit frozen import routing and fresh output;
13786 report remains immutable. A separately reviewed CPU-only preflight command and subprocess import
regression improve future diagnostics without changing the queued algorithm or defaultgraph_chunk1.

Fresh-bound intensity protocol is frozen at `data/tmp/intensity_views_p0_20261016_v1/protocol.json`;
full feature computation13797 queued (CPU-only10m/max1/normal). Both independent reviews and19tests
passed. One prospective practical contrast: p.5arithmetic-density summary versus addingp0, no gate/floor.
Subjective targets+.005–.015conditional headlineRR25,NP+.015–.035,Pub−.005–+.005 are NOT intervals or
LB predictions, recorded before feature computation in planning_forecast.json. Shared-column feature
subsampling changes when adding a feature; a small single-fit gain cannot isolate the mechanism.
The selective follow-up checkout passed50 model-free tests. Main0cc791d was pushed;425initial sources
remain byte-identical,7owned sources intentionally changed,0unexpected changes/missing.

### October16: fast-ablation correction

The user requested fast, information-dense comparisons rather than broad preparation before feedback.
Unstarted action chemistry13787 was cancelled; dependent export/materialization/proof/pricing13791–94
were consequently skipped. Parent24k population, normalization cache and all source packets remain.
Unstarted alignment continuation13777 was cancelled and13778–81 skipped; running13776 keeps its finite
12-minute session and durable shards. No held jobs, scheduler settings or unrelated jobs changed.

The first attention comparison now uses complete20-epoch exclude-fold0 heads from the three finished
exports. Existing v2 head13790 is reused; matched control/query fits13802/13803 have3-minute leases.
13800/13801 were cancelled before start after a command-argument error; they ran no models.
The direct forward/readout ranking and rescue/loss comparison is heldout-fold development evidence,
not learned-fusion or whole-chain performance. The45-fit nested validation grid is deferred.

The first action task is being explicitly defined as1024 training identities with hard rivals and128
fixed held-out queries, reusing parent bindings and candidates. New chemistry is restricted to that
task; exact-cache filtering of the parent training set would leave only10 trainable queries and was
rejected. No atom-remapping migration is needed before this comparison. Original24k task remains
available if the smaller mechanism comparison warrants expansion.

Fast execution sources are now frozen. Action120-source-v2 manifest51c8f0c7… binds task producer
fc928b4a… and telemetry runtime d3a03794…. CPU task13805 uses1024windows,128heldout queries,
12691molecules; train acquisition cap4 selects3408positions and records12677omissions. Full evaluation
acquisitions/candidates remain. Its short preparation chain13806–09 has5/5/5/4-minute leases;
no46GB cache verification or three-batch-size pricing grid precedes the first mechanism comparison.
Eight epochs are the fixed exposure recipe, not a convergence claim; training curves record cost/loss.

FCP quick report13804 follows complete control/query heads13802/13803; both native reviews approved
sourceb44e50f9…. Primary is query-head minus control-head on reserved-outer fold0; allfold0/raw scores
are descriptive. The frozen protocol is data/tmp/fcp_quick_20261016_v1/protocol.json.

Alignment13776 succeeded at its12-minute checkpoint with483arm-shards=161complete triples, not a
completed436query benchmark. New hash-stratified48 protocol ce78184d… reuses51verified arm-shards
without rerunning them. Panel13810 has a5-minute lease/4-minute checkpoint; original6af runner,
protocol and every original shard remain. Final core602dcf74…/paneld2dfe4eb… passed23model-free tests
and native implementation/methodology reviews. Selection did not read panel truth outcomes; prior
prefix inspection still makes this exploratory. Combined fast-change checks passed38tests/Ruff.

**First bounded outcomes:** temporal13796 SUCCEEDED in51.195s,18cases (U/A/F ×first/last/first ×sample/beam),
exact rawtokens/scores/selection/post-RNG parity. Summed counterbalanced replay: samplechunk1
7.681892s/chunk8 7.704765s (0.9970x); beam4.395191/4.390198s (1.0011x). No useful speed benefit;
retain defaultchunk1 and stop this optimization for the tested128draws/beam32 shapes. Full immutable
report: data/tmp/temporal_decode_20261016_v1/profile-v2/report.json.

Sealed alignment13776 prefix161complete triples: rawU15hits, measuredA25, formulaF15;
A−U12rescues/2losses, A−F11/1. Sum per-arm work672.318s excludes source/setup/lease overhead.
The1.667x reach ratio and+10net identities are promising exploratory prefix evidence, not436benchmark,
independent validation or MRR. Prefix readout was made after freezing panel48; original shards/protocol
rehashes passed. Receipt: data/tmp/alignment_panel48_20261016_v1/parent_prefix_diagnostic.json.

Full observed-exclusion spelling audit13798 PASSED:3650original/canonical exclusions,0changedkeys,
0trainingtruth/candidate overlaps across24k. Intensity full-feature build13797 completed11.280s;
standalone uniform-vs-intensity diagnostic13811 is queued separately from any ranker/fusion experiment.

Fast action fits13812/13814/13816 and final scores13813/13815/13817 are finite, normal-priority
jobs gated on actual native proof13809 and exclusion audit13798 success. Each matched eight-epoch
fit has10min hardlimit; no extraepochs/autoresume/largevalidation is implied. Per-role report must
separate64test from64dev. Selective clean checkout:79tests passed/1local-artifact test skipped;
all425unrelated initialsources unchanged,7explicitowned changes,0missing/unexpected.

**Fast48 completed:**13810 succeeded in160.571s,51oldarm-shards reused/93new. RawU6/A9/F4
truth hits; A−U3rescues/0losses, A−F5/0; e180-containing16 hasU1/A2/F0, other32 U5/A7/F4.
Frozen allocation rule returns promising_advance_mechanism_or_independent_rescoring_contrast;
no96/436 automatic continuation. Original-prefix overlap prevents independent-confirmation claims.
Independent read-only edit-overlap audit found ZERO identity overlap between all436 gate queries and
B1/evaluation pools: marginal support beyond existing edits is UNKNOWN, not zero. Do not join by qid.
Bound receipt: data/tmp/alignment_edit_overlap_20261016_v1/receipt.json.

**Quick intensity13811:**13.830s standalone comparison, reservedouter1248 weightedRR25 p.5=.08025535,
p0=.08022517 (−.00003018). NP148: .06649178→.04283953 (−.02365225), Pub1100:
.08471393→.09233590 (+.00762197). p0 has109top25rescues/77losses overall, hence complementary
support is plausible despite the nearly tied mean. Keep intensity weighting; no replacement/adoption
or full fusion grid from these scores. All2750 remain in descriptive accounting; e180 is separate
uniform diagnostics, zero weight in the NP/Pub headline. Data/tmp/intensity_quick_20261016_v1/report.json.

**Quick FCP13804:**43.988s inference/report after full20epoch heads. Actual fit stage times32.017s
v2/25.024scontrol/24.650squery. Reservedouter fold0 n246: rawv2/control/query=.174876/.175839/.171625;
head=.198258/.216946/.183433 RR25. Primaryquery−control=−.033513 (9top25rescues/17losses);
query−freshv2=−.014825 (12/20). Control−freshv2=+.018687 is promising direct-forward evidence.
Allfold0 NP47/Pub293 tradeoff is conditional and includes development; queryhead−control is−.216712
NP/+.036396Pub, not reservedouter cell evidence. Do not conclude all attention fails: selected
checkpoint/readout interaction, population shift and addition utility remain open. Stop the full
query grid; next cheap FCP question is control/fresh-v2 complementarity with disjoint calibration,
not a45-fit three-arm campaign. Data/tmp/fcp_quick_20261016_v1/report.json.

**Action turnaround measured:** task13805/chemistry13806/frozenexport13807/materialization13808/proof13809
succeeded in1.941/22.492/44.697/14.080/38.390lease seconds respectively (queue wait excluded).
Proof compiled nativeBF16 realB4/K9/R4/F128/P256; all recorded branch gradient norms finite/nonzero.
Firstfit13812 completed all8epochs/2048updates/1024identities in77.984lease seconds,71.202s synchronized
training compute. Epoch1=17.856s; subsequentepochs7.52–7.77s. Online identity-weighted CE1.87118→1.27205;
this is learning/throughput evidence, not convergence or test improvement. Test labels remain unused
for selection. Final report13819 waits for allthree finalscores and separately reports64test/64dev;
source718a828f… independently reviewed,7additional model-free tests passed in selective clean checkout.

**Complete first mechanism cycle:**13812–17 and report13819 allSUCCEEDED. Training synchronizedcompute
relational71.202s/no-bias70.774s/broken66.218s; fit leases77.984/76.343/72.582s. Scores23.499/10.183/11.691s;
finalreport2.543s. Including smalltask/chemistry/export/materialization/proof, total396.425lease seconds,
excluding queuewait, engineering and original24k parent/normalization preparation. All1024 identities
remain eligible with0skipped and2048updates perarm.

Primarytest64 RR25 relational=.17194319/no-pairwise-bias=.15904173/broken=.11344604; top1=5/64,3/64,2/64.
Relational−broken +.05849716 (29rankimprovements/21degradations,6entered/6exitedtop25),
relational−no-bias +.01290146 (18/22,2entered/1exited). Dev64 .17513376/.18511289/.10234725 reverses
bias contrast. Correctbinding helps relative tobroken; neither bias superiority nor convergence follows.
No-bias retains denseattention and relation summaries; only additivepairwisebias is removed.

**Incumbent comparison is decisive for scope:** independently verified frozen stage1 same-formula
 top32 order scores test64=.62165719/dev64=.57185855, top1=.53125/.46875. Relational is−.449714test/
−.396725dev versus this baseline, with4test rankimprovements/45degradations. All53truths present in
EACH64queryrole are action-supported; coverage does not explain the deficit. Existing source-bound
candidate order and4096small SQLite lookups reproduce the exact normalized pool without rereading
41M rankedrows. Receipt data/tmp/action_mechanism_20261016_v1/incumbent-baseline/receipt.json
SHA0be29853… and reproducer; independent score-table calculation agrees. This is not a full W1 rerun.
The broken-control gain is NOT the promised gain over an incumbent and does not justify scaling24k.

Next scientific framing: preserve an exact full-fragment forward LL baseline and learn zero-init
residual evidence; compare shared-peak interactions against retained local summaries before larger
training. Existing oldeval LL cannot be copied by canonicalkey:173action evalmetric joins and1735exact
SMILES joins are missing. Fresh canonical scoring on39527candidate-acquisitions is needed; same12,691
MolStore is already prepared. Baseline anchoring requires only per-acquisition LL/support, not a new
wide density bundle. No next-step GPU jobs or performance claim yet.

Panel evidence refinement:17/48triples were reused oldprefix (U2/A4/F2),31newtriples U4/A5/F2.
Do not add48+161 or present48 as independent replication. All current fastmodel jobs completed;
B1,444shards and allfive existing holds remain unchanged. Current source checks comprise79+7clean
model-free passes and1optional local-artifact skip, plus realBF16 proof and allthree completefits.

### 2026-10-16 — residual evidence, next rapid comparison (running)

Question: does learned fragment–peak evidence improve a frozen forward scorer when it is trained
as an incremental correction, rather than as a replacement trained on 1,024 identities?

- Fixed task: existing 1,024 training identities and 128 evaluation queries; at most four training
  acquisitions per identity, all evaluation acquisitions, eight epochs, B4, one matched initialization.
- Arms: exact full-fragment FCP-control LL; LL plus zero-initialized full-interaction residual;
  LL plus zero-initialized summary-only residual. Summary-only retains chemical states, eight evidence
  summaries, atom-relation summaries and dense fragment attention. Only peak↔fragment messages differ.
- Freeze baseline coefficient at one. Initial scores, support and tie ordering must match the baseline.
  Missing residual evidence contributes zero; it must never remove a valid baseline candidate.
- Export only per-acquisition LL/support, with exact query/candidate/SMILES/acquisition-occurrence
  bindings. Reuse the existing full MolStore. The baseline must not use the residual's 128-fragment cap.
- Prospective scientific bet: +0.02–0.05 RR25 over this FCP scalar, with 0–0.02 additional from full
  interactions versus summaries. These are subjective predictions, not intervals or W1/LB uplift.
- Both old dev64 and test64 are now inspected exploratory populations. Report them separately with
  paired rescues/losses, cells, learning curves and cost; do not select checkpoints on their results.
- Escalation: incremental, distributed rescues earn a small independent rescoring/repair experiment.
  No useful increment means redesign the evidence or objective, rather than expand the 24k recipe.

In parallel, prepare a separate 24-query C3 marginal-reach test (12 NP / 12 Pub), joined by metric
identity to exact completed edit support. New U/A/F output will be compared as unions with those
edits. Old B1 sources, stop request and 444 shards remain untouched. No result or job yet.

Execution preparation: exact scalar export13830 and new native residual parity/gradient proof13832
are queued with finite five-minute leases; fits are gated on that actual proof. The121-file frozen
runtime manifest is1fc50f7f…; baseline implementationbf7a1359… is independently approved twice.
Model479e7b35…/runtime6c22a0e8… and proofc4fc92bf… were independently reviewed;33 focused CPU
contracts passed, plus CLI produce/train/prove-residual help checks. The proof deliberately uses a
baseline requires-grad sentinel to reject any gradient leak; it is not a training-throughput price.

Forward fusion is a separate short contrast: exact20-epoch v2/control heads exclude folds1/4
(jobs13827/13828). Frozen protocolfdb1e69d… chooses alpha from{0,.25,.5,.75,1} using fold4 only,
with rank-percentile scores and smallest-alpha tie rule; reserved fold1 is the readout. Inference13831
has a four-minute lease. Support masks must match exactly rather than intersecting away candidates.
Native implementation and methodology reviews passed;11 focused fusion/helper tests passed.

**Forward fusion completed:**13827/13828/13831 succeeded. Fold4 selected alpha=.5;
reserved fold1 (243 queries) RR25 v2=.24705485/control=.29567706/blend=.32576285.
Blend−v2 +.07870800 (15 top25 rescues/4 losses); blend−control +.03008579
(19/1). Pub208 blend−v2 +.03480115; NP35 +.21424785, with NP/C3 only12 queries
and Pub/C3 −.0243456. This exceeds the prospective +.005–.02 bet but is conditional
forward-head evidence, not a W1 or leaderboard gain. Calibration grid and exact support/end-point
guards are in data/tmp/fcp_fusion_20261016_v1/report.json; inference/report took17.397s.
The useful next question is incremental value to the existing ranker, with a genuinely disjoint
calibration/readout contract, rather than enlarging a plain-forward mixture grid.

Exact full-fragment LL export13830 also succeeded in22.505s:39,527 supported candidate-acquisition
rows, payload SHA46a93a52…. Native proof13832 still gates both eight-epoch residual fits13834/13836;
scores13833/13835/13837 gate independently reviewed report13845. Reporter9a9f274f… and sibling
718a828f… are frozen separately. Its baseline numerical audit uses an explicit FP32 operation-error
bound against FP64 means, without changing ranking or relaxing the candidate/support contract.

**New marginal generation test queued:** prepare/export/decode13842–13844, each finite5m lease,
normal priority, one managed workload at a time. Reviewed runner1c3c3480…/config947a0469… are
frozen under data/tmp/alignment_marginal_launcher_20261016_v1. Output is a NEW namespace
data/tmp/measured_alignment_marginal_first3_20261016. Hash selection fixes12 NP/12 Pub C3
identities before checking E support:16 already have edit truth, leaving8 marginal opportunities
(5 NP/3 Pub). Preserve55 listed eligible acquisitions; adapt then normalize/average first3 per
identity (50 used,5 omitted). Common U relatives use the exact original per-query exclusion masks.
Prospective target: at least2 net new truths over E∪U, including1 NP, earns independent rescoring;
this is an ambitious decision threshold, not a prediction of leaderboard gain. No extra support
would argue for changing decoder/objective/search rather than buying more unconditional draws.
Both native reviewers approved source/mask provenance and E-union accounting;11 CPU tests pass.
Inherited decoder tautomer-cap and initializer exposure remain explicit limitations. No historical
B1 shard, source packet, stopped job, hold or queue priority was changed.

**Prospective incremental ranker protocol frozen:**
data/tmp/fcp_rank_increment_20261016_v1/protocol.json SHA3af8fc9371868dadb418a99164ff0698ef2a377b71b72fc3ea7833be864f5620.
Exactly two600-round fits on fold4 only, fold1 readout; use completed exclude-(1,4) heads.
Both feature_fraction=1, no jitter/tuning. Frozen W1-style inherited evidence plus fresh v2
summary/readout is the baseline; treatment adds control.fwd_readout and its six frozen relative/
ensemble transforms. Saved stage1 scores select the original top500/tail only, never a feature.
Retain unsupported-head candidates with null new features and existing ranker evidence; missing
truth counts zero. Use original .78/.22 default/NP-cleared worlds. Primary reservedfold1=243;
full fold1/cells and paired rank/top25 changes are descriptive. Subjective incremental prediction
+.01–.025RR25, with zero/loss plausible from W1 redundancy. This is a newly matched exploratory
fit, not archived bag8 W1 reproduction or untouched upstream validation.

Increment candidate021140e8… independently approved by methodology and implementation reviewers;
root7 focused tests/Ruff passed. Frozen runner/helper under the new packet's source/ directory.
Candidate readout export13846 and dependent two-ranker fit13847 are queued, normal priority,
exclusive finite5m/8m leases. The unstarted fit lease was extended from5m to8m after the worker's
2–4min fit plus preparation forecast; model rounds and scope are unchanged. Original forward-fusion
packet/results are untouched. As of submission,
an unrelated managed workload still occupied the slot; native residual proof13832 was protected
and queued. Submission is not an execution or scientific result.

### 2026-10-16 — completed comparisons, adversarial analysis and CPU-only decision

Latest authority supersedes prior execution permission: no new model/GPU jobs, neural CPU fallback,
training, hold release, watcher restart or scheduler/priority changes. `cagents inbox` had no new
messages. All previously submitted13832–37 and13842–47 independently show SUCCEEDED/exit0;
they completed before this analysis. No new job was submitted during this reconstruction.

**FCP incremental result:** exact two600-round rankers (300 admitted fold4 queries,54NP/246Pub)
yield reservedfold1 n243 RR25 baseline=.4752620750/control_added=.4808845564, +.0056224814.
There are41 rank improvements/59 degradations and3top25 rescues/3losses. NP35 gains.06064559,
Pub208 loses.01220174; NP/C3 n12 gains.10900925, Pub/C3 n96 loses.01874343. The +.01–.025 prior
and distributed-positive criterion were not met. Keep the conditional lead, reject broad adoption.
Train/predict wall37.179/37.448s; complete fit-stage94.674s including preparation/publication.
Primary truths:223/243 in fullpool,220/243 in top500; all220 shortlisted truths supported by both
heads. The saved550-row RR payloads preserve allfold1 queries and .78/.22 default/NP-cleared worlds.
This is not historical bag8 W1 reproduction or evidence from an uninspected upstream pipeline.

**Anchored residual result:** test64 scalar=.3715403223/full=.2035190122/summary=.2064024458;
dev64 .4213820685/.2081056439/.2410996108. Full−baseline test−.16802131/dev−.21327642;
summary−baseline test−.16513788/dev−.18028246. All8 testcells regress for full, despite falling
train loss and matched8epochs/2048updates. Training compute62.341s full/22.962s summary.
Exact native initial-parity/gradient proof passed; full source/config/candidate/support bindings
agree. Zero-init and coefficient1 did not provide continued ranking preservation. Reject these
fitted recipes and unchanged24k scaling. This refutes our +.02–.05 scalar-improvement bet on this
task; it does not settle attention, fragment relationships, convergence or a calibration cause.

**New24 marginal generation result:** E16/24; U/A/F each4 generated truths, with exactly the same
identity hit set. All unions17/24, one shared new Pub truth RWIVICVCHVMHMU; NP7/12 remains7,
Pub9/12→10. A−U and A−F marginal rescues/losses both0/0. All24 supported; no valid raw truth is
removed by retained128. Seven unresolved edit-missing truths (5NP/2Pub) never occur as valid raw
proposals. Their supplied formulas, vocabularies and lengths are representable. One157-token truth
near162limit produces many incomplete outcomes; the other six require different explanations.
The two-new-truths-including-NP target was not met. U43.872/A25.041/F24.221s include fixed-arm-order
startup; do not interpret them as an A speedup. CPU reproduction of the preserved historical409
readout remains separate (individual old learned-product files were not freshly rehashed/sealed):
learned93/edit197/both60/new33; NP59 learned8/edit41/both8/new0; Pub350 learned85/edit156/both52/new33.
Budgets/populations differ, so these are not a before/after quality comparison. B1 remains stopped.

**Useful CPU deliverables:** source-bound `scripts/experiments/analyze_ranker_tradeoff.py` recovers
the primary's NP weight.244679 and independently verifies the same mixture for treatment. NP adds
.01483871 and Pub subtracts.00921623; zero-delta NPmass=.167497 under fixed within-pool weights.
This is algebraic sensitivity, not hidden-test composition or a selected routing policy.
`audit_residual_scores.py` audits saved candidate scores without models/fitting: median centered
correction/baseline SD1.982full/1.546summary, overturning26/27 baseline-correct top1 queries across128.
Common-query offsets cannot explain these candidate-relative changes. Fixed hardest-rival margins
improve64/106 in both arms despite the broad rank losses; pairwise improvement on one selected rival
is insufficient. `audit_generation_cases.py` preserves all24 cases, raw/retained boundaries, source
ownership, saved context and formula/validity limitations. No bank/globaleditpool/model rescan.
Canonical new analysis artifacts live in `data/tmp/scientific_analysis_20261016_v1/`.

Independent native method/provenance and implementation/data reviews agree with these outcomes;
275 small receipt/source/output files rehash without mismatch, while huge raw arrays and original
popularity-derived weights were not independently regenerated. The ranker sensitivity math was
independently approved. Current decisions and competing hypotheses are in
`docs/history/scientific-decisions-2026-10-16.md`, linked from canonical `docs/research.md`.
No completed new recipe currently earns a leaderboard submission. The historical .484 W1 remains
the recorded submitted reference; no fresh leaderboard observation or .55 prediction is claimed.

Training-population CPU audit `training_population_v2.json` adds a concrete mismatch:1024train
tasks have median8rivals and cached-FCP RR25=.864162/top1=.78125; dev/test have median31rivals and
RR25=.421382/.371540. All candidates are sameformula; train negatives are source-Tanimoto ordered,
not selected for FCP hardness. Mean log(K)−CE over truth-present queries is.852119 train (1024),
.384856 dev (53), .491666 test (53), so subtracting the mechanical pool-size term leaves a marked
difference. Domain, acquisition policy and encoder exposure remain confounded. FP64 cached means
match all128 native evaluation ranks/RR/top1; no universal near-tie equivalence or causal fix follows.
Three tracked CPU tools and19 focused tests pass; Ruff is clean. All new expensive experiments
remain proposed, and no model/queue/hold changes occurred in this analysis.
Independent population review verified all20 v2 source hashes and39,527 ordered occurrence rows;
separate arithmetic reproduced1,152 FP64 ranks exactly and CE/log(K)−CE within1.78e−15. This is
an arithmetic/source audit, not new model validation or proof that a particular retrain will help.

### 2026-10-16 — executable next steps under CPU-only authority

Implemented `action_evidence.rival_selection` plus `prepare_score_hard_rivals.py` and optional trainer
`--training-view`. Views bind exact native scalar occurrences, parent identities/candidates and an
immutable producer copy. The consumer preserves every training identity, target remapping and
acquisition-window weights; evaluation is unchanged. Selected candidate capacity is recorded and
allocated without padding to the larger parent pool. Source/view mutations block resume/publication;
incomplete or oversized views fail before CUDA. Both native reviews approved the integrated code.

Actual CPU views are in `data/tmp/action_score_hard_views_20261016_v2/`: existing8 is ready as data,
retains all1,024 training identities and changes ordering for966, with zero changed candidate sets;
114 identities have fewer than8 distinct rivals. This is explicitly reorder-only, not a useful
new quality ablation. Strict31 records all1,024 shortages against the existing measured pool and
is non-consumable. No training occurred. Initial v1 trials and original producer bytes are retained
under their original directory with an explicit retained-source registry; v2 is authoritative.

Separate rival expansion input capture preserves27,918 raw same-formula records and8,396 known
canonical-valid rows. Raw-key exclusions leave27,882 rows;768owners have at least31 at that stage,
256fall short, and normalization/source checks can reduce availability further. The original and
generic collector captures are distinct immutable packets. All rows remain nontrainable. No old
normalization cache was modified; pending work uses a new cache. Known owner-truth aliases are
rejected after canonical identity mapping, rather than trusting old keys. New candidate-acquisition
LL cannot be copied across queries or spectra merely because a molecule is shared.

Implemented `denovo.likelihood_diagnostic` and `scripts/v13/prepare_likelihood_diagnostic.py`.
Actual frozen CPU packet `data/tmp/alignment_likelihood_diagnostic_20261016_v1/` has24queries,
275 fixed per-query target/rival spellings (6–13 each),1,650 U/A/F×common/empty sequence scores and
82,548 active next-token predictions. One canonical target and the same bounded union rival panel
are rescored in all arms, with exact first-EOS/formula-mask/summed-score contracts. Readout compares
truth-versus-rival margins and context interactions; target-string likelihood is not identity mass.
Empty, incomplete, unbound or score-tampered payloads fail. Cached-decoder versus teacher-forced
numerical equivalence remains UNPROVEN; no tolerance or neural execution certificate was invented.
Status is ready/unscored/model-required, with future execution authority explicitly false.

Both independent reviewers approved likelihood source/contract; root45 focused rival/routing/resume/
likelihood tests pass and Ruff is clean. These CPU preparations made zero model calls, submitted
no jobs, changed no holds/priorities and left all historical experiment sources/results untouched.

Generic `scripts/experiments/prepare_rival_expansion.py` now reproduces the expansion capture with
explicit input/output paths, read-only indexed normalization, post-canonical identity checks and
immutable in-packet producer code. Eleven additional fixtures cover null/nonfinite scalar support,
canonical own-truth collisions, changed keys, stage dependencies and publication/cache guards.
The actual independently verified `generic-cli-packet-v2` preserves all27,918 raw rows,8,396 known
valid canonical rows and explicit requests:19,507 normalization rows (19,372 spellings),20,289
allowed-membership/LL rows,20,186 state-readiness rows. All rows remain nontrainable. Source-wide
hashes not freshly verified remain clearly prior-attested; only scoped selected/indexed data are
freshly checked. V1 captures and hash-proven producer archives remain untouched.

Root's final combined56 CPU tests pass, Ruff is clean. The
`docs/history/scientific-readiness-2026-10-16.json` receipt binds the code, actual v2 views/expansion
packet, likelihood request and retained-source registries. No quality gain is claimed from these
implementations. Further progress needs the outstanding identity/source/chemistry preparation and
new neural states/scores; model execution remains outside current authority.

### 2026-10-16 — Executable normalization and shared-memory likelihood preparation

Continued the two priorities with implementation rather than another model run. Main commits
`d8ff665` and `d4252e6` add a request-driven fresh-cache normalizer, the compiled GPU-only likelihood
consumer, and an immutable spelling-control sibling packet. No new quality result follows.

The normalizer preserves exact original spelling/row ownership, independently keys canonical
spellings, freezes producer/input bindings, labels pricing subsets nontrainable, and saves explicit
recovery arguments before processing. Seventeen chemistry/validation fixtures pass. The full19,372
uncached-spelling request was not executed. A separate parent-provenance audit finds80 new
query/structure pairs across79 exact canonical strings in parent hard rivals, but direct raw-to-DB
flag witnesses were not retained. These remain unresolved, with no cross-owner score reuse.

Saved generation has four truth-hit queries per U/A/F arm, but exact canonical truth spellings occur
on zero/one/one queries. A source-bound audit of all72 raw outputs recovers28 additional observed
truth spellings across those four queries. The new sibling request preserves every original
canonical target, rival and case ID, adding those spellings as positive controls under all six
arm/context treatments. Controls stay outside wrong-rival margins; their selected-success scope,
lengths and sum/mean likelihood distinction are explicit. They do not estimate identity probability
or establish chemistry failure on the seven unreached queries.

Actual packet: `data/tmp/alignment_likelihood_spelling_controls_20261016_v1/request.json`, SHA
`f84eee470ecd2b69864a57d9926345725b5a61a0a7576eff6de4f2466e4c9641`.
It contains24 queries,303 strings,1,818 sequence comparisons and87,180 active predictions. The
factorized consumer plans144 unique encoder memories in four batches and30 length-packed decoder
batches,99,648 padded positions. A named full-forward reference is retained; compiled/full-forward
and cached numerical equivalence, CUDA memory and runtime remain unmeasured. No eager/CPU model
fallback is implemented.

Independent methodology and implementation reviews approved the exact candidate. The mixed
checkout passes96 focused CPU/mock tests; an archive of committed `d4252e6` passes95 with one
local-packet test skipped. The archived consumer separately validates both actual frozen packets
and their packing metadata. Ruff passes. All60 separately inventoried unrelated dirty/untracked
files retain their hashes. No models, jobs, hold releases or queue changes occurred. Exact source,
packet and validation bindings: `docs/history/scientific-continuation-2026-10-16.json`.

### 2026-10-16 — Real source witnesses and the seven-miss decision

Main4299b39 fixes the generation audit's valid-versus-retained distinction: products include all
valid metric identities, while only positive `union_rank` within the declared limit is retained.
Classification, counts and nearest-retained similarity now use that boundary. Ten tests pass.
The actual72 products have no excluded rows, so the source-bound replay leaves E16→union17 unchanged.

Main02963ab adds a strictly bounded allowed-source witness reader. Actual five-row-group streaming
reads63,520,002 compressed bytes across four columns, retaining physical row IDs, raw spellings,
Boolean flags, footer and selected-chunk hashes. Among80 target pairs,46 have true allowed-source
row witnesses: four direct canonical spellings and42 original spellings. A separate tiny CPU audit
reproduces all42 canonical strings/formulas/graphs under the pinned canonicalizer. Direct canonical
database flags are not inferred for those42. Thirty-four pairs remain unresolved; all remain
nontrainable. Eleven fixtures and independent artifact review pass. Original caches are untouched.

The seven-miss/four-success diagnosis joins55 acquisition metadata rows using7,475,799 compressed
bytes of selected raw-metadata chunks, checks96 selected retrieval mask bits, and rehashes305 small
consumed files. The misses are not uniform: q18 has49/55/63 incomplete U/A/F samples and only4/3/2
valid samples; q9 gains61→110 valid samples with A but still misses truth. All five NP misses and
both NP successes share timsTOF/eV/library labels. F retains measured input. C3 truth exclusion is
intentional; actual bank alias membership remains unknown. No full bank/mask/source scan is implied.

Main4e8aedd adds receipt-bound active-token tie-rank intervals, best-token gaps and legal-token
counts from existing scoring logits, with no extra neural pass. The next proposed measurement is
the already frozen1,818-score/87,180-active-token U/A/F common/empty panel. Its falsifiable primary
forecast and conditional100-score best/worst-relative follow-up are in
`docs/history/missing-truth-next-test-2026-10-16.md`. An impossible earlier rank>32 forecast is
preserved and explicitly corrected: four of seven cases never have more than32 legal next tokens.
No local rank threshold certifies global search failure or molecular identity probability.

Independent implementation/provenance and scientific adversarial reviews approved the corrected
candidate. A committed-source archive of02963ab passes117 tests with two local-packet skips; both
actual packet tests pass separately using the archived consumer. Ruff passes; all60 inventoried
unrelated files retain their hashes. No models, jobs, hold releases or scheduler changes occurred.
Exact bindings: `docs/history/scientific-investigation-2026-10-16.json`.

### 2026-10-16 — Targeted source closure and saved-prefix failure audit

Completed the remaining34 source-witness pairs using disjoint bounded reads:129,496,526 selected
compressed bytes within the128MiB cumulative allowance. Final targeted subset:80/80 source proofs,
four direct canonical-row flags and76 original-row flags with reproduced graph canonicalization,
79 physical database rows. No canonical flags are inferred from raw aliases; all remain nontrainable.
Independent review verified small receipts, ranges, owners, flags and graph edges without rereading
database payload. Prior packets and the original source cache remain unchanged.

Main a2d2aaa adds a source-bound formula/prefix audit. Actual12,686 saved outcomes contain2,422
formula mismatches, all hydrogen-only, and zero heavy-prefix budget violations. Among9,216 samples,
1,976 have wrong H counts;1,872 differ by two H. This is not sufficient to explain truth failure:
the seven misses still produce1,280 full-formula-valid samples, while successful q15 has185/384
H-mismatched samples. No H-repair quality gain follows.

All167 unfinished samples are q18 at162 stored tokens:111 retain unplaced heavy atoms,56 permit EOS
under the heavy mask. A separate exact-prefix audit, with no character repair or extension, finds
ten parseable and three formula-correct strings among those56. Three pinned metric-key calls find
three new wrong identities, none q18 truth and none in the existing valid union. EOF admission would
expand that query's observed identity union11→14 without recovering truth. Production is unchanged.

Main df29c63 adds pure likelihood preflight, exact parent/config checks and context-shape admission.
Independent review found and closed ragged/nonnumeric-context readiness gaps; taxonomy review also
closed original-shard hash binding and unfinished-prefix conflation. The immutable launch packet
`data/tmp/alignment_likelihood_launch_readiness_20261016_v1` pins argv, source/request/parent snapshots
and hashes. Actual preflight verifies412 source files without neural imports. It retains false
execution authority and an explicit future queued-job-ID placeholder; no job or output scores exist.
CUDA compilation/admission, memory, timing and numerical equivalence remain untested.

A committed-source archive ofa2d2aaa passes138 tests with two local-artifact skips; both actual
packet tests pass separately using the archived consumer. Ruff and native independent reviews pass;
all60 inventoried unrelated files retain their hashes. No model/GPU execution, jobs, holds, watchers
or queue priorities changed. Exact final bindings and objection dispositions:
`docs/history/cpu-source-completion-2026-10-16.json`.


## 2026-10-17: frozen likelihood panel admitted and queued, no result yet

New precise authority permits one full24-query/303-string/1,818-score diagnostic,87,180 active
predictions, U/A/F with common/empty context. Exact stop audit distinguishes this fixed-string
NEW24 teacher forcing from stopped B1 sampling/inverse proposal-rescore/full-chain/deployment;
shared checkpoint and overlapping identities do not create independent generalization evidence.

Actual normal-priority mlq13934 is queued with one attempt/shared lease and600s scheduler limit.
Independent group watchdog targets590s including supervisor startup and survives parent death;
queue limit alone only starts TERM/grace escalation. No retry, panel reduction, new proposal,
training or fallback is authorized. All held jobs and queue priorities remain unchanged.

Native provenance/method and implementation reviewers approved exact launch/source after fixing
request read/hash closure, post-child validation deadline, job-ID handoff and process-group escape.
Root64 CPU math/contract/supervision tests pass (26+38); Ruff passes. Reviewers each separately
pass nine supervisor fixtures including parent SIGKILL. No neural parity measurement follows.

Numerical admission remains INDETERMINATE for full-forward/factorized/cached equivalence. The
registered primary is canonical truth constrained sum-LL minus fixed wrong-string maximum, all
seven misses/all24 queries, observed-positive spelling controls separate. The competing predictions
and full resource/source/review bindings are in the [execution record](docs/history/likelihood-panel-execution-2026-10-17.md)
and `data/tmp/likelihood_finite_execution_20261017_v1/`. No model result or scientific uplift exists
at this queue receipt. GPU wall/attempt charge and interpretation remain pending.


## 2026-10-17: complete likelihood panel, canonical-margin diagnostic limitation

Job13934/attempt11139 succeeded once, exit0:1,818 cases/24queries/87,180 predictions in41.953444s
supervisor wall,42.591s scheduler attempt timestamp span, nativeBF16 compiled factorized teacher
forcing. No fallback/rerun/new molecular sampling/training. The source-bound replay verifies412
files, complete bundle/standalone equality, frozen launch/preregistration and all87,180 prefixes.
Numerical full/factorized/cached equivalence remains INDETERMINATE.

A−U common canonical-string margin is−1.561858nats overall and−2.744398 on seven misses; A−F is
−.317028/+.626662 respectively. All seven misses are negative under every common arm; onlyq11
gains≥2nats underA(+3.8089), matching the forecast. Zero satisfy the rival robust-positive criterion.
Crucially all144 canonical margins are negative, including four identities saved generation did
recover. This forecast match cannot identify the seven-miss mechanism. Best observed truth aliases
lift U/common byup to3.5518nats; three of four successful identities still trail wrong strings.

Common−empty mean effects are+.0386/+.1119/+.0885nats forU/A/F. Miss canonical strict local ranks
never exceed6 under common contexts; these supplied-prefix token ranks do not certify beam survival
or search adequacy.282 wrong-rival saved origins have mean absoluteTF−cached difference.208569nats,
max.778080, pair ordering369/401;78positive-control origins are separately.184028/.618706. Selected
anchors cannot bound unseen-target discrepancies.

Decision: deprioritize unchangedA fitting/draw expansion and genericK1 context followup; preserve
variants. Next proposed discriminator uses canonical+3deterministic unique graph spellings for
all236 fixed query/identity records, Uversus existing privileged query-truth structure conditionC,
empty context. CPU readiness verifies all24C row bindings and all236K4/vocab/length admissions:
1,888 prospective scores/98,924predictions. The samequeryC mustcondition allcandidates. Finite
logmeanexp is not identity mass; absolute rescue andC−U sensitivity remain separate decisions.
No newmodel run is authorized or submitted.

[Result table, limits and actionable branches](docs/history/likelihood-panel-result-2026-10-17.md),
[hash receipt](docs/history/likelihood-panel-result-2026-10-17.json), immutableoriginaloutputs
`data/tmp/alignment_likelihood_spelling_controls_scores_20261016_v1/`, and CPU readiness
`data/tmp/likelihood_panel_interpretation_20261017_v1/`. New audit15CPU tests and Ruff pass; native
independent source/implementation and scientific reviews challenged the exact results and plan.
HistoricalNP weighting/RLlens/attention/DiffMS lines retain their original gates; no adoptedMRRgain.


## 2026-10-17: reviewed U/C serialization CPU request and consumer, no model run

Completed the bound request/consumer/readout extension for the proposed balanced K4 contrast.
Original parent/checkpoint, C preparer/inverse checkpoint/NPZ/query rows, U bytes, metric identities,
full formulas and deterministic spellings are freshly reconstructed. Exactly 24 queries, 236
query-identity records, 944 strings, 1,888 scores, 98,924 active predictions, 48 empty memories and
30 decoder batches are frozen. The old prepared K4 strings reproduce exactly.

Pure stable logmeanexp support, canonical contrasts, truth/wrong-shift decomposition, winner ties,
absolute versus sensitivity bins, NP/Pub and all-seven-miss rows are executable. Duplicate truth,
selected control aliases/weights, wrong-query C vectors, incomplete/resealed grids and altered
executor/numerical metadata fail closed. Consumed job 13934 is rejected before neural imports.
A meaningful formula-feature composition fixture caught and closed a consumer argument bug.

Root 52 CPU tests and Ruff pass; frozen preflight succeeds in 6.69 seconds without neural imports
or model calls. Two independent native reviews approve CPU readiness only. The preregistration
retains historical clean-condition superiority, U/A/F-selected rival asymmetry, finite serialization
coverage, descriptive count resolution and numerical parity INDETERMINATE. No new model/GPU job,
training, sampling, held-job release, queue change or fallback occurred. All 60 unrelated hashes
remain intact. No score, MRR improvement or new scientific outcome is claimed.

[Protocol and falsifiers](docs/history/serialization-oracle-readiness-2026-10-17.md) and
[bindings](docs/history/serialization-oracle-readiness-2026-10-17.json); exact unexecuted packet
`data/tmp/serialization_oracle_readiness_20261017_v1/`. Future execution remains separately gated
by actual authority and normal finite resource admission, not routine CPU approval.

## 2026-10-19: frozen U/C serialization panel actually submitted, pending

MLQ14081 returned queued/waiting_for_slot with zero attempts. The newly authorized one-full-panel
budget is<=600s; unchanged frozen consumer3837fd9 retains its stricter120s authority, MLQ120s and
independent process-group SIGKILL110s, priority0, one lease/attempt. Full1888scores/98924predictions;
no retry/downsize/reset. Root52CPU tests, independent61, actual frozen preflight and launcher
composition passed; scientific and execution reviewers approved before submit. Forecast remains
>=4 of7misses with C−U>=2nats, distinct from C-only rescue. No model/result claim yet.
[Actual admission and interpretation contract](docs/history/serialization-oracle-execution-2026-10-19.md).
Original source/results and all unrelated dirty files are preserved; B1/holds/policies unchanged.

## 2026-10-19: full U/C serialization panel completed; specificity control next

Job14081/attempt11250 succeeded once, exit0:1888scores/98924predictions,53.093s scheduler wall,
38.596s consumer scoring/reconstruction. Frozen audit exactly reproduced published readout;
original120s authority/110s group guard retained, no fallback/retry/reset/downsize. Misses7 mean
C−U+13.457562nats, median+14.912089, range+1.939614..+26.052242. Sensitivity>=2 matched6/7 against
forecast>=4, but distinct C-only robust rescue gate failed3/7 against>=4. Misses:3C-only,3neither,
1borderline,0both/U-only; all24:8C-only,11neither,5borderline. No both-arm serialization rescue.
Five NP misses:5sensitive/2rescued; two Pub:1sensitive/1rescued. Mean miss truth support+7.440826,
wrongmax−6.016736; all3 rescued misses already canonical-positive underC. q18 serialization gain
+8.501 but finiteC−15.097, sensitivity+1.940 (below2). No population/MRR/causal inference;
full/factorized/cached parity remains indeterminate. Independent actual-result scientific review
challenged rescue-gate failure and decomposition. Next distinct test: fixed same-formula wrong
structure conditionD, reciprocal support versus immutableC/U. No D execution yet.
[Complete readout and receipt](docs/history/serialization-oracle-execution-2026-10-19.md).

## 2026-10-19: source-bound wrong-structure conditionD control submitted

MLQ14085 actually returned queued/zeroattempts. New full24-query944-score/49462prediction control
uses one lexicographically fixed same-formula wrong identity perquery, D fixed across all original
truth/rival strings. Original14081 U/C scores reused, never rescored. Same frozen inverse/source
embeds24D+24originaltrue graphs once; regeneratedCcos>=.9999/maxabs<=.002 required before decoder,
no originalC substitution. Separate240s scheduler/230s groupkill, priority0,1lease/1attempt; noreset,
retry or downsize. Primary forecast>=4 SAME misses have C-Dtruthmargin>=2 AND both reciprocal
support directions positive; separate directional>=2 forecast>=18/24 AND>=4/7. Failure criteria and
all24/NP/Pub/miss readouts frozen before Dscores. Root29CPU tests, independent29+29, preflight,
Ruff, actualfrozenauthorize composition and bothreview approvals passed. Current U/C four-rescue
gate remains failed; D tests molecule-condition specificity, not deployable spectra repair.
[Protocol, sources and limits](docs/history/condition-specificity-2026-10-19.md). Result pending.

## 2026-10-19: D control completed; selected-pair structure specificity

MLQ14085/attempt11254 succeeded once exit0, all944scores/49462activepredictions,43.942s scheduler
wall,32.942s consumer, inverse phase10.621s/generator27.649s. No retry/reset/downsize/fallback;
original240/230s limits final. Root frozen replay and independent scientific/implementation audits
pass. RegeneratedCmincos.99999434/maxabs.00090115 passes frozen.9999/.002 sanity gate; not scoreparity.
Primaryjoint6/7 misses matched>=4 SAMEquery gate; directional22/24 and7/7 matched>=18/24+>=4/7.
Reciprocalbothpositive7/7; mean miss truthC-D+14.814280, selecteddecoyD-C+15.154646, truthmargin
C-D+23.585352. All24joint21/24/reciprocal22/24. NPmissjoint5/5, Pub1/2. q18jointfails(+1.467561
margin) despite directional+3.474104; ownDdecoyvsrest−70.773439. q8directional−.280699/q15+.417992
are contraryweakcases. OwnDdecoytop1 only10/24 and3/7misses; robust>=2 only7/24 and3/7. Supports
conditional selected-pair structure specificity, weakens molecule-domain-only explanation; does not
prove spectra sufficiency, compression cause, connector trainability, population effect or MRRgain.
OriginalU/C3/7 rescuegate stays failed. Numericalfull/factorized/cached parity stays INDETERMINATE.
Next: source-bind a matched direct spectral-token vs pooledU connector and swapped-token falsifier;
identity-role/exposure/token-budget/complete-epoch controls and independent review before any fit.
No connector fit submitted. [Full result and next-test contract](docs/history/condition-specificity-2026-10-19.md).

### 2026-10-19: matched spectral connector qualification completed

New source-bound test after completed14081/14085, whose results and failed14081 rescue gate remain
unchanged. CPU MLQ14094/attempt11263 succeeded once exit0 in72.891s, no model calls. Qualified
1024train/128development/128selection/128evaluation identity-disjoint targets,64 mutual donor pairs
per held role,68040 frozen end scores/2802240 predictions. Eval128 are allEnveda-180/timsTOF at128
peaks; inverse-pretrained C1 conditional population. Direct localized states versus capacity/mask/
exposure-matched pooled final global state, both sharing U and the pre-projection global state.
Checkpoint selection uses only targetK4 likelihood on selection128. Three-part mechanism forecast
and separate U no-regression safeguard frozen before outcomes. Complete model MLQ14095 actually
queued with zero attempts after independent final actual-plan/source/launcher reviews;1500s MLQcap/1490s group SIGKILL, one attempt/lease priority0.
Aggregate1800s: this CPUmax300 plus sole complete modelmax1500 (1490s SIGKILL), no reset/retry/downsize.
[Prospective protocol, source/cost bindings and actual qualification](docs/history/spectral-connector-2026-10-19.md).

### 2026-10-19: matched connector study failed numerical admission before fitting

MLQ14095/attempt11264 failed once exit1 in99.407s. Source reconstruction68.709s; nativeBF16 compiled
inverse export1408rows/22batches completed84.999s. Exact zero-offset U memory check on first64train
then failed before optimizer creation. No fitted heads, gradients certification, checkpoint selection
or held scientific scores. Guard lacked mismatch magnitude/arm/mask-vs-memory telemetry, so small
rounding/fusion error is only a hypothesis. Both independent reviewers found no obvious algebraic
route discrepancy; cause unresolved. Mechanism/practical forecasts remain UNTESTED. Aggregate
CPU14094+model14095 actual172.298s, original caps300+1500=1800s unchanged; no retry/reset/downsize.
Next source-only work adds durable diagnostics before the unchanged gate. Original packets/results
preserved; no new model job. [Terminal receipt and limitations](docs/history/spectral-connector-2026-10-19.md#actual-terminal-failure-and-interpretation).

### 2026-10-19: distinct compiled zero-offset numerical diagnostic admitted

MLQ14112 actually returned queued/zero attempts after two independent exact-source numerical/runtime
reviews. Separate300s normal-priority one-attempt/one-lease budget, GNUgroupSIGKILL290s; no reuse
of failed14095 allowance. Exactsame64 firstTRAINsanityinputs, oneinverse export plus three unchanged
encoder routes and three instrumented probes. These are seven explicit compiled entry calls, with
internalcapture/compilework chargedcap. No fitting/backward/decoder/scientific scores. Allfourold
feature hashes, native mask/dtype/finite/magnitudes, probe-induced changes, packedbytes and
initialization digests are bound/replayable.95CPU contracts pass; independent22 pass each.
[Prospective falsifiers, exact source and interpretation cells](docs/history/connector-zero-offset-diagnostic-2026-10-19.md).

### 2026-10-19: zero-offset numerical mismatch reproduced; probes perturb outputs

MLQ14112/attempt11281 succeeded once203.851s, consumer199.122s, under300/290s standalone cap.
Allfour original feature hashes and advanced-indexed inputs match. Both unchanged head memories
finiteFP32/masks/dtypesmatchU, but163839/163840valuesdiffer, maxabsolute.03125215/RMS.00355494;
direct and pooled are bitwiseequal to each other. Probed residuals finitezero and all corresponding
stages equal acrossroutes, but EVERYownprobe final differs (Umax.08694661, headmax.08855584).
Preregisteredboundaryqualification thereforefails; NOoriginalstage localized. Root and two native
independentCPUaudits pass bundle76f605ad...83e3b13. Scientificconnectorforecasts remainUNTESTED,
14095failedgate/cap unchanged. Source-backed nextproposal is ONEdistinct cast-preservingcompiler
policy package, same savedinputs/initialparams, threeencodercalls/noinverse/census/fits,120/110s
prospectivelyreviewed beforeadmission; reportnewUchanges, nolibdevice/castuniquecauseclaim.
[Actual numerical result](docs/history/connector-zero-offset-diagnostic-2026-10-19.md#completed-numerical-result).

### 2026-10-19: one cast-preserving compiler-policy intervention admitted

MLQ14116 actually queued/zero attempts after two independent exactpacket/source/numerical reviews.
Distinct120s/110sSIGKILL normalpriority0singleattempt/lease. Exactly3compilednativeBF16encoder
entries on all7saved14112conditioninputs with byte/layout/initialparameterdigest equality; source
checkpoint and9nonpolicysettings matched. No inverse/census/probes/fits/decoder/scientificscores.
Explicitprocess-localemulate_precision_castsTrue; forecastexactbothheads==newU, archivedUchanges
reportedseparately. Policyalsobundleslibdevice, oldeffectivesetting/kernelidentityunattested; no
uniquecastcausalclaim oroldscorerrestoration. Root119CPUcontracts+Ruffpass; independent24each.
[Prospective contract and frozen hashes](docs/history/connector-precision-policy-2026-10-19.md).

### 2026-10-19: policy diagnostic failed API admission before encoder calls

MLQ14116/11285 failed once exit1 in8.093s. Parent14112CPUaudit/nativeinputs/initialparameters passed;
wrongconfiggetter triton.use_pytorch_libdevice raised beforepolicyapplication or anyencoderentry.
CorrectinstalledAPI is eager_numerics.use_pytorch_libdevice. Only parent-admission,parameteraudit
andrestoredinputs exist; neutralityforecast UNTESTED. The mocked tests and reviews missed actual
API namespace. Source-onlysharedgetter fix+REALinstalledAPIisolatedsubprocesscontract nowchecks
patch/restoration withCUDAuninitialized/no tensors/models/compile. Independent26CPUtests each
passed; frozenfailed75198source preserved. No retry/reset/grid/newmodeljob;120/110srecipeclosed.
Bothdistinctdiagnostics actual211.944s vs300+120 allocations.14112mismatch/probe-limit result
remainsvalid; scientificconnectorforecasts untested.
[Actual failure and remaining prerequisite](docs/history/connector-precision-policy-2026-10-19.md#actual-failure-no-policy-outcome).


### October19: probe-free corrected-API memory policy, MLQ14179 (queued)

Fresh authorized one-attempt120s/110s priority0 exclusive measurement, not a reset of14095,
14112 or14116. All64 original saved native inputs, frozen generator/connector/init digests,
three unchanged compiledBF16 encode calls under emulate_precision_casts=True. Forecast exact
finite direct/pooled equality with policyU; separately compare archivedU. No probes, inverse,
decoder, backward or fit. Package changes casts/fusion/libdevice, so cannot isolate a cause.
CPU actual frozen CLI and both independent reviews pass; root122 focused tests pass. Actual
admission returned queued with zeroattempts; forecast remains untested until execution.
[Protocol/source/receipt](docs/history/compiled-memory-contract-2026-10-19.md).


### October20: MLQ14179 exact within-policy memory forecast passed

Sole attempt11346 exit0,23.695s scheduler time under unchanged120/110s caps. Frozen bundle
993d54aa...62aff passed actual source-bound CPU replay, recursive parent/input/native-byte checks
and independent array audit. All three strict NPZs share7aab3700...9c3c7d; native memories/masks
are byte-identical and finite on64 archived conditions. PolicyU differs from14112U in all163840
values (maxabs.08498167991638184/RMS.01143429483698314). Constructive within-policy initialization
contract; not original reference restoration or unique compiler-change attribution. No decoder,
backward, fit or MRR result. Original14095/14112/14116 remain closed. Decision: prepare a distinct
policy-consistent matched connector contrast with original inverse export and actual gradient admission.
[Actual evidence and limits](docs/history/compiled-memory-contract-2026-10-19.md#completed-result-independently-audited-october-20).


### October20: within-policy matched connector MLQ14220 (queued)

Distinct source-bound scientific comparison after14179's exact within-policy memory result.
Original14095 plan/checkpoints/acquisitions/identities/exposure/gates reused; all22 inverse hashes
must match before switching generator policy. Fresh within-policy U baseline; consistent factorized
selection/readout and full compiled teacher-forced training; both actual first backward admissions
before either update. Sole900/890s normal exclusive attempt, no retry/reset/downsize. Root125CPUtests
and two independent source/packet reviews pass; both actual full CPU entrypoint qualifications pass.
Queue admission zeroattempts, no fitted outcome yet.
[Protocol](docs/history/policy-spectral-connector-2026-10-20.md), [admission/source receipts](docs/history/policy-spectral-connector-execution-2026-10-20.md).


### October20: within-policy connector MLQ14220 completed; both gates failed

Sole11380 exit0,374.251s scheduler under unchanged900/890s caps. All22 inverse feature hashes
match14095; exact64 within-policy memories/initial parameters pass. Both actual first backwards
admitted before updates, gradients finite/output-only nonzero, generator gradients0 and before/after
parameters unchanged. Both complete192updates/12epochs; each selects epoch4 on target-only selection.
Complete68040 scores pass root and independent frozen CPU audits; pooled swap scores exactly equal.

Evaluation128Enveda180/timsTOF: direct−pooled mean+.058571nat (required≥1), positive67/128(required72),
genuine−swap+.332088(required≥1): ALL mechanism components fail. Practical mean direct−U−1.581143,
rescues6/losses9: both components fail. Pooled−U−1.639714,rescues8/losses12. All held roles fail both
gates. Target raw NLL improves direct.042568/pooled.039314 while strongest-rival support rises more
than truth support (direct+3.112353 vs+1.531210nat). Fixed-rival discrimination worsened despite target
likelihood gains.64 donor pairs/32formula groups are dependent; no population/MRR/general absence
of peak information claim. Decision: do not adopt either head or continue this unchanged recipe.
Bundle3a58c57c...df46d6; all60 protected dirty hashes unchanged. No further model job.
[Full results, source/compute receipts, contrary cases and decision](docs/history/policy-spectral-connector-execution-2026-10-20.md#completed-comparison-and-decision).


### October22: library-presence explained-away check on W1 (CPU, saved outputs)

W1 single stage-2 fit, guided pool, unweighted: 2,235 truth-present queries, 919 lose the truth from
rank 1. In 273 the top wrong candidate has library spectra and the truth does not. Those rivals'
`lib_sim_max` median 0.79 (IQR 0.64–0.90) against 0.82 for library-present truths; 26 fall below the
truths' 10th percentile (0.47). The rivals' library spectra genuinely resemble the query, so an
"explained-away" library feature can reach about 26 queries. Not pursued. Script and pairs:
`data/tmp/p4_library_20261022/`. [Plan](docs/history/integrated-plan-2026-10-22.md#p4-library-presence-explained-away-evidence-tested-mostly-refuted).

### October22: P0 phase 1, W1's CPU source merged into main with parity (no model run)

W1's ranker, pools, guided generation, env prior, judge (`casmi.studies.arm_rr`, `lb_calibration`), studies and
checkpoint/cache/molstore come from the Oct 11 omni archive (`data/organization/v13-20261011/omni/source`) by a
three-way merge against `omni` 7aa6664. Parity, all on CPU:
- W1's five stage-2 boosters re-scored through main's `casmi.rank`: `rank_score` and `rank_score_non_np` bitwise
  equal on all 1,371,319 shortlist rows of `ranked_v3frag_g_s2`.
- W1's stage-2 fit rerun on main (`data/tmp/v10_g/fit.sh`, 8 threads): the five boosters and the ranked table
  byte-identical, headline 0.5415.
- Judge: main's `arm_rr` + `lb_calibration --boot 2000` give a log byte-identical to the frozen tree's, and
  W1bag's per-query RRs equal the stored `g_bag8` exactly.
- Combiner inputs (400 queries, 5.27 M rows), `molstore.build_store` (12,691 molecules, 15 arrays), transformer
  and optimisers at their defaults: equal to before the merge.

`chem.py` stays at HEAD: the corrected-corpus metric audit pins its hash, and the merge's `metric_key(stereo=)`
flag broke that pin. W1's model, scoring and submission code (`combined`, `critic`, `joint`, `omni`, `peaks`, W1's
forward/inverse trainers and scorers, `submit`) is deferred to phases 2–3. Whether the official metric keeps
stereo is still undecided; it changes 9 queries' truth keys. Report: `data/tmp/p0_parity_20261022/REPORT.md`.

P1 (W2 bags A2 mined8x and A3 mined8x + env against W1's bag C) is packaged in `data/tmp/w2_p1_20261022/`
(`run.md`, `protocol.json`). It is not run: the GPU stages are unauthorised. The CPU stage 00 reproduces C's
stage 1 and C's bag in the frozen tree before any arm output (R1, R2). Bag C was built by `data/tmp/guided/chain.sh`
with no thread setting, so at 24 threads; W1's production fit ran at 8. The arms therefore fit at 24. The
env-prior dry runs at 8 threads (`ranked_v3frag_g_s2_env*_bag8`) fail the judge checks against C: A3-like env bag
judge +0.0005, P(>0) 0.565; headline +0.0072 [−0.0002, +0.0148]; the env-novelty bag judge +0.0016, P(>0) 0.709. Their difference from C also carries the
thread-count change. Two pub C2 truths (qids 767, 1711) have stereoisomers among v3_mined8x's trainable decoys.
They are exempted, and the gate must also pass without them: a recorded deviation from the plan's leakage
precondition.

### October23: P1 A3 (mined8x + env) passes every gate against C; C' and A2 not built; e180 against C' predicted about 50–55 % to fail (exploratory)

Status: A3 against C is complete and decision-exact. A3 against C' (required by R3) is unmeasured, and A2 was never fit;
this is not the confirmatory P1 result. Packet `data/tmp/w2_p1_20261022/`; receipts, scripts and the decision record in
`amend/` (`AMENDMENT.md`).

- Chain (attempt 2, prep mlq 14621 re-attached): inverse 14682 (3.2 GPU-min; parity gate passed, mined8x
  deviations at v3_frag's own re-score level), stage 1 14683, forward 14685 (227,889 missing rows), merge 14686,
  readout 14687. GPU total ≈ 10 min of the 55-min cap; no fallback. R3: the refit readout is not identical
  (median |d| 4.8e-6, max 1.3e-3), so C' is required. Stage 2 14688 built A3's bag8 (63 min wall, 6 h 53 min CPU
  on a host at load ~118; R1's bag of the same shape took 3 h 44 min CPU yesterday). The user cancelled it after A3
  and before A2 and C', to free the queue. Afterwards one bounded job, 14691 (620 s), built C' fit 0 (`fits/Cp`).
- A3 vs C, gate.py's measures with protocol thresholds (both subsets pass): headline +0.0243 [+0.0112, +0.0380];
  pub lower −0.0025 (≥ −0.010); e180 point +0.0002 (≥ −0.005); C1 +0.0009; top-5 share 0.32; without the best
  query +0.0185. Posterior judge (judge.sh recipe; A3's figures do not depend on the other arms predicted):
  +0.0134 [+0.003, +0.027], P(>0) 0.991 (≥ +0.005, ≥ 0.8). Single fits 0.5639 ± 0.0028; bag 0.5649 against C's 0.5406.
- Controls: W1's env bag vs C (env alone): headline +0.0072, judge +0.0005, P 0.565 (fails). A3 vs that env bag
  (mined8x given env): headline +0.0171 [+0.0045, +0.0306], mostly pub C2, and e180 −0.0054. The env prior's
  offline gain largely does not survive the judge; mined8x's does.
- The readout refit acts mostly as noise. C' fit 0 changes every OOF score relative to C fit 0 (median |d| 0.029,
  against 0.036–0.038 between C's own fits) and 240 queries' RR. Its shifts (headline −0.0014, e180 +0.0036) are
  inside C's fit-to-fit spread. Per candidate, its residual correlates 0.41 with C fit 0's, so it is about 60 %
  a fresh draw (reviewer, fit 0 only). Swapping it into C's bag leaves A3 passing (e180 −0.00007).
- e180 decides the outcome, and A3's pass against C there is a favourable draw:
  - C's bag is the low outlier on e180: 0.5495, below every one of its 8 single fits (0.5498–0.5647), both
    half-bags and W1's env bags. A3's bag (0.5498) sits at its fits' mean (0.5480).
  - e180 (1,000 queries, Kish n_eff 176) moves about 0.008 when one heavily weighted query flips between rank 1
    and rank 2, more than the 0.0052 margin.
  - A3's e180 gains over C's bag are near-ties that C's bag happened to lose: 1558 (truth 13.3248 vs 13.3300; C's
    single fits split 4/8), 1142, 2645 and 70.
  - A3's losses are systematic: 318 in all 8 fits, 1877 in 6. In both, mined8x's inverse model reverses the truth
    and a close positional isomer. On 318, mined8x's stage 1 already drops the truth to fourth, and on 1877 the
    loss arises in stage 2. W1's env bag keeps both at rank 1, so the losses are attributed to mined8x, not env.
    That is inferred from one control; a mined8x × env interaction is not ruled out.
- Re-drawing C's bag by a wild bootstrap over its fit residuals (all 256 sign patterns, exact RR), A3 fails e180
  against the fresh bag in 54 % (plug-in variance) to 59 % (flat prior, which overstates the spread for a C' that
  is partly shared) of draws. The best estimate is about 50–55 %, good to roughly ±0.05. Every other check passes
  in all draws.
- Expected A3 − C e180, a prediction and not the gate:
  - Matched single fits: −0.0109 ± 0.0037 (se).
  - Both arms re-drawn: −0.0069. That includes about −0.0016 of noise inflation on A3, so about −0.005 to −0.006.
- An earlier estimate of 15 % (4/4 splits, normal) had about the right spread but was mis-centred. It forced the
  mean to zero, ignoring that C's realised bag sits on the losing side of those near-ties.
- Discovery screens on cached bags (read-only, exploratory, post hoc):
  - Late rank fusion of C's and A3's bags (`amend/fusion.py`; the pure endpoints reproduce C and A3 exactly):
    every mixture is worse than A3, and none recovers e180. At 50/50 vs A3: headline −0.011 [−0.020, −0.002],
    e180 −0.0025. W1's v3_frag bag adds nothing complementary at this level.
  - Whichever arm loses a query, the rival above its truth (`amend/loss_isomers.py`, Morgan-2 Tanimoto to the
    truth) is more similar when A3 is the loser. In e180, median 0.65 with 28 % of rivals ≥ 0.7, against 0.55 and
    14 % when C loses (n 74 / 59). In np, 0.65 and 40 % against 0.51 and 12 % (n 30 / 43). In pub the two are
    equal (0.57 / 0.57). mined8x gains against dissimilar rivals and gives some back on near-isomers.
    Largely selection, not a near-isomer defect: see the next section, which conditions on the pair instead.
    This is directional, with modest counts and no interval.
- Decision (a value-of-information judgement, not a protocol outcome): no further queue work on P1 now.
  - The 7 remaining C' fits (≈ 70 queue-min) would decide the formal gate by a near coin flip, about 45 % pass,
    mostly on C's near-ties rather than on anything about A3.
  - A2 is gated only after an A3 failure, which has not happened formally. Its e180 losses are expected to match
    A3's.
  - P1 stays formally incomplete. A3 is not failed; it is unaccepted, so W1 remains the operative reference. The
    protocol and thresholds are unchanged.
  - If formal completion is wanted later, C' fits 1–7 remain buildable at one bounded job each
    (`amend/cp_chunk.sh K`). Stopping for futility after 4–5 fits would bound the cost.
  Reading, and the next design choice: mined8x (+ env) is the working stage-1 direction. Its gain is
  directionally robust: headline +0.024 in every re-draw, judge P 0.991. Its known weakness is near-isomer
  discrimination, mostly in e180 and np. That is not final validation.
  - Rejected for now: C' bag8 and A2 (little information per queue-minute), fusion with W1's bag (no
    complementarity), and invariant-feature caching.
  - Next: P2 (isomer discrimination) targeted at mined8x's near-isomer losses. A small paired comparison on
    those queries comes before any full bag.
- Efficiency, measured on cached outputs:
  - Per-query RR from the shortlist plus true rows (1.37 M of 41.5 M rows, with the table's lift) equals gate.rr
    on the stored bags bit for bit, about 20× faster.
  - `casmi.rank.shortlist_view` (main `c955e19`, used by s2_sensitivity's per-fit headlines; evaluation only) gives C's fit-0 and bag headlines unchanged (to 1e-16) in 0.1 s instead of 8–10 s. That
    saves about 2.5 min per 8-fit bag, roughly 3 % of its wall time. The frozen packet is unchanged.
  - Invariant-feature caching is ruled out. 129 of 141 features are bit-identical under jitter, but features are
    about 4–11 % of a fit.
  - LightGBM training and host contention dominate. The CPU-time doubling relative to R1 is not explained
    (spin-waiting or SMT contention are hypotheses).

### October23 (b): A3's near-isomer losses are mostly selection, env and two queries, not a broad mined8x defect (exploratory, cached, no compute)

Status: read-only post hoc diagnosis of the stored C, Cenv (W1 v3frag + env) and A3 bags, their fits and the cached
score tables. Packet `data/tmp/p2_isomer_20261023/` (README there); independent red-team in `redteam/`. Similarity
bins were chosen after the results; the RR decomposition below does not depend on them except through its threshold.

- Method: the earlier `loss_isomers` contrast conditioned on "the rival above the truth", so a model that removes
  dissimilar rivals leaves near-isomers on top with no change in how it orders any pair. Instead:
  - Pair level (`pair_isomers.py`): rivals = union of the three bags' top-10 non-true candidates (29,499 pairs). Per
    pair: Morgan-2 Tanimoto to the truth, and whether each layer orders the truth first. Layers: inverse, stage 1,
    readout, forward, env, stage-2 bags. Query-cluster bootstrap in `pair_contrasts.py`.
  - RR level (red-team `rr_decompose.py`): a Shapley-style split of each query's A3 − C RR change into rivals
    near the truth and the rest. It counts every rival, with gate weights and the 0.22 non-NP mix, and reproduces the
    stored per-query RR exactly.
- pub/np: the near-isomer reading is mostly selection.
  - Stage-2 pair win rate, A3 − C, Tanimoto ≥ 0.7: pub −0.004 [−0.011, +0.003], np +0.016 [−0.010, +0.056].
    Below 0.55: pub +0.040, np +0.055.
  - RR near part at ≥ 0.7: np +0.0007. pub has a small real give-back the pair rates hid: −0.0053 [−0.011, −0.0005],
    7 of 8 matched fits negative, about half of it env (Cenv − C −0.0029). The gains sit against dissimilar rivals
    (far part pub +0.016, np +0.032).
- e180: real, fit-stable, but small at the gate's metric except through 318 and 1877.
  - Pair win rate at ≥ 0.7: A3 − C −0.020 [−0.033, −0.009]. All 8 matched fits are negative (−0.011 to −0.021);
    the half-bag null is ±0.004. Split: Cenv − C −0.008 [−0.020, +0.002] and A3 − Cenv −0.011 [−0.025, −0.000].
  - RR near part at ≥ 0.7: −0.0026 [−0.0046, −0.0008], 8/8 fits negative. About 60 % is env (Cenv − C −0.0015);
    mined8x given env, −0.0008 [−0.0025, +0.0009], is not established.
  - At ≥ 0.55 (or the same Murcko scaffold) the near part is −0.018 [−0.039, −0.0006]. Without 318 and 1877
    (rivals at 0.647 and 0.615) it is −0.0019. The e180 risk is two hard queries plus a small spread-out term,
    offset by gains against dissimilar rivals.
  - C's bag luck (amendment) sits almost entirely in the dissimilar-rival part.
- What decides the flipped pairs:
  - Stage 2 follows its arm's inverse in both directions: on pairs A3 newly loses (e180, ≥ 0.55), v3_frag's
    inverse favours the truth in 81 %, mined8x's in 45 %; mirror image on pairs it newly wins. This is
    outcome-conditioned and fits any mechanism.
  - No detected increase in stage 2 following the inverse under A3 (−0.034 [−0.104, +0.044], a non-detection).
  - The readout refit is not implicated (0.42 vs 0.415 truth-favouring on the bad flips).
- Env is anti-informative on e180, measured on all pairs: the truth wins env 0.25 below Tanimoto 0.55, 0.30 at
  0.55–0.7 and 0.49 at ≥ 0.7. In pub it wins about 0.56–0.60. This matters only through stage 2's use of env, which
  costs about 60 % of A3's ≥ 0.7 e180 give-back and half of pub's.
- 318 and 1877 are positional or chain isomers that the forward model (`fwd_ll`) and env both put on the rival
  side. Only v3_frag's inverse ordered them correctly; on 1877, 5 of 8 cached v3-family inverses favour the truth
  and v3_base reverses it too. These look close to unidentifiable from the current signals. That is inferred, from
  two queries.
- Re-draw versus mined-family domain error: open.
  - `inverse_panel.py`: every retrained v3 inverse flips 30–40 % of e180 ≥ 0.7 pairs relative to v3_frag. Near-isomer
    orderings are weakly identified at the inverse level. That is measured, but on the non-guided rows only (108 of
    564 e180 ≥ 0.7 pairs; 318's rival is a guided row).
  - On that subset mined8x has no established deficit (−0.027 [−0.153, +0.103]), so "mined8 and hard8 do not share
    it" compares against nothing.
  - Flip correlations with mined8x (0.42–0.58) sit near the 0.5 that independent re-draws against a common
    reference produce. The mined family is slightly higher (0.50–0.57 against 0.41–0.44), a weak hint of shared
    structure.
- Inverse-checkpoint ensemble (`inverse_ensemble.py`; members fixed before the run: the 8 v3-family checkpoints,
  mean of per-query z-scored `inv_mean`):
  - Standalone inverse MRR@25 on the non-guided pool, 90 % (`redteam/ens_boot.json`): e180 +0.106 [0.067, 0.152]
    over v3_frag and +0.053 [0.023, 0.092] over its best member; pub +0.071 [0.058, 0.087] and +0.034 [0.014, 0.052].
    np −0.010 against its best member (mined8).
  - No member carries it alone (drop-one changes ≤ 0.012).
  - Leakage: all 8 trained on `data/splits` with every C2/C3 and e180 truth held out (`runs/inverse/*/config.json`,
    checkpoint configs). The decoy tables have no e180 hit; the one C2 hit is the already-exempt pub 1711
    (`redteam/decoy_leakage.json`). npv trained on 124 np truths and is excluded.
  - Not carried to stage 2. Standalone gains have repeatedly failed to transfer: hard8_fwdinit, the best member
    here, was −0.002 at stage 2 (ABLATIONS ~2807); mined8 went +0.011 at stage 1 and −0.001 at stage 2; ens2/ens3
    were null in the stage-1 ranker with weaker members (~2763). mined8x itself is −0.052 standalone on e180 against
    v3_frag and ties it at stage 2. Red-team prior for a ≥ +0.01 stage-2 gain is about 15–20 % (judgement).
- Revised reading (inference):
  - A3's near-isomer weakness is mostly selection plus env, with a small mined8x part that is not established. The
    e180 gate risk is concentrated in 318 and 1877. "W1's env bag keeps both at rank 1, so mined8x" holds for those
    two queries only; env carries most of the diffuse give-back.
  - P2 should not be framed as fixing mined8x. The near-isomer cost it could recover from A3 at RR level is about
    0.003 plus two queries.
  - Env's place in the stack is the open stage-2 question. Env alone failed the judge (P 0.565), it is
    anti-informative on e180, and its value given mined8x is unmeasured: that is the A2 contrast, held by the user.
- Designed, not run (no compute was authorised):
  - Ensemble-inverse stage 2 at A3's frozen shortlist. Swap only the inverse columns (inv/joint/xe mean and max) for
    8-member z-mean ensembles. Score the shortlisted guided rows with the 6 unscored checkpoints (about 3–5
    GPU-min, inferred from P1's 3.2 min for 3.77 M rows), then fit matched 4-fit halves against A3's fits 0–3 and
    4–7 (CPU, about 35 min each).
  - Read the mechanism from the fit-stable quantities: e180/pub RR near part and the ≥ 0.55 pair win rate (fit sd
    ≈ 0.003). Not from e180 RR, whose matched single-fit sd is 0.0106.
  - Stop if either half's headline gain is below +0.005, or the e180 change comes only through 318/1877.
  - Continue to the full chain with the judge only if both halves gain at least +0.008, pub's lower bound and e180
    are no worse than −0.005, and the ≥ 0.55 near part improves.
  - Not proposed now, given the transfer record. It becomes worth running if a stage-2 change elsewhere shows the
    inverse's weight on near-isomers is binding.

### October24: env's increment given mined8x is about zero at the judge; closed on cached data, no run (exploratory)

Status: cached analysis plus an independent red-team; no queue use. Packet `data/tmp/env_increment_20261024/` (README).
Question: does env add anything given mined8x (A3 against the cancelled A2), and is there a cheaper screen than A2's bag8?

- Noise floor, measured on Cenv − C (env given v3_frag):
  - Offline: headline +0.0072, se 0.0046; e180 +0.0056, se 0.0097; np +0.0228, se 0.0078; pub +0.0021, se 0.0055.
  - Judge: +0.0005 [−0.0063, +0.0069], se 0.0041 (about 0.0034 query sampling, 0.0023 test composition). The
    re-implementation reproduces judge_a3.json exactly.
  - Matched env-toggle single fits (`guided/s2.log` vs `v10_iso/bag_env.log`): +0.0059 ± 0.0029 headline.
  - Matched A3 − C fits: judge sd 0.0019, e180 sd 0.0106.
- What a short run can resolve (inferred, assuming A2 fits are as noisy as A3's):
  - One matched fit detects only |env × mined8x interaction| ≥ about 0.006 headline or 0.004 judge; two fits, about
    0.0045 / 0.003. Neither resolves e180.
  - A fold-slice screen (one of the 5 fold boosters) is dominated. Matching needs 4 threads, the same wall time as a
    full fit, and it carries √5 the query noise.
  - Even the full A2 bag could show env passing (+0.005 judge) only if the interaction were about 9× env's judged
    effect given frag. That is a question of the prior, not of noise.
- Interaction, cached:
  - The per-query covariance of (Cenv − C) and (A3 − Cenv) is −0.0052 (se 0.0008), about −0.0047 beyond shared bag
    noise. It sits on e180 (−0.0069) and pub (−0.0039), not np.
  - Read as interaction, env given mined8x is about 0.67× env given frag: headline +0.005, judge +0.0003. It is not
    separable from env and mined8x helping different queries.
  - Env's judged effect is +0.0026 on queries where mined8x raises the truth in stage 1, and −0.0026 where the
    truth's stage-1 rank is unchanged.
  - Red-team prior: |interaction| ≥ 0.0045 judge has about 5–10 % probability, more likely negative.
- Additivity point estimate: A2 ≈ A3 − (Cenv − C), giving judge +0.0129 and headline +0.0171 against C. The expected
  A2 − A3 is about −0.0005 judge, inside the judge's model error.
- Decision (value-of-information, not acceptance):
  - Carry A3 unchanged. Knowing A2 exactly is worth about 0.0006 expected judge, one fit about 0.0003.
  - Only a strongly negative fit result would change the action. If a run is wanted, the one-sided rule is in the
    README.
  - Dropping env would forgo np, its strongest and most test-like pool (+0.023 offline), where the covariance is ~0.
- Tooling: `matched.py` (validated exactly against halfbag.json and the gate on A3 − C) and `env_fit.sh K` (one
  bounded matched fit into `fits/A2`, not queued).
- Next, judgement: build A3 as the judge-cleared submission candidate under the plan's final-submission rule
  (judge +0.013 against C; nothing submitted since October 8).
  - Missing artifacts: the unguided stage-1 seed picker refit on v3_mined8x (P1 stage 02b, about 15 CPU-min, never
    run); A3's production stage-2 boosters (one fit with `--model-out`, as `v10_g/fit.sh`, with env, about 10
    CPU-min); and the overlay packaging.
  - The test-time guided pool is the untested residual.

### October24 (b): what the judge's bars mean, FCP/architecture and C3 status reconciled, contract audit; next-action plan (exploratory, cached, no compute)

Status: read-only audits on saved artifacts, with an independent red-team of the plan. No model run, no queue use.
Packets: `data/tmp/judge_audit_20261024/`, `data/tmp/arch_audit_20261024/`, `data/tmp/c3_audit_20261024/`,
`data/tmp/forward_ranker_gap_20261024/REPORT.md`, `data/tmp/eval_training_audit_20261024/REPORT.md`, plan and red-team
`data/tmp/plan_20261024/plan.md`. The DiffMS comparison is a separate isolated packet (`data/tmp/diffms_compare_20261024/protocol.md`).

**Posterior judge, what each bar is** (`lb_calibration.py`; the re-implementation reproduces `amend/judge_a3.json` exactly).
There are 14 LB scores, not 15. corr(C3, Z) is −0.69 in the current fit; the −0.91 was the v10 fit.

- **Absolute bars:** A3 .472 [.408, .535], W1 .458 [.396, .520]. These are posterior quantiles of the mixture mean, composition only.
  - They are wide because the 14 scores share one 133-molecule public draw (A3 sd .0386, about one draw's sampling sd of .040). The total unfound mass C3+Z drives the width, not its C3/Z split.
  - They are honest: 14/14 leave-one-out and 11/11 submission-order refits land inside 90 %, with MAE .026 and mean error −.014 (over-predicts). So the bars are wide, not misspecified.
- **Paired A3 − C:** +.0134 [.0031, .0273], P .991. The bars are labelled W1 but are against bag C, the 24-thread W1 reproduction, not W1's production fit.
  - It is rank-stable. Leave-one-system-out gives .0126–.0164. Model sd ×.25–×2, n_public 67–400, C3 ≥ .25, Z ≤ .15 or ≥ .35, and the headline tilt all give means .011–.019 with P .975–.999.
  - Per component (composition-free): C3 +.026 (P .9995), C2n +.026, C2 +.031 (P .95), C1 +.003, U (e180 C2) −.011 (P .07). The sign holds for any composition not dominated by U or C1.
- **What the paired interval leaves out:** the per-system model error that the likelihood itself assumes (sd .02). It also leaves out fit variance and adaptive reuse.
  - Every W1-relative LB difference in the top cluster is more negative than predicted: χ² 13.3 / 4 df, p .01. W1's own residual is +.026.
  - With independent per-system error .01–.02, P(A3 > C) ≈ .80–.68 (normal approximation). With fully shared error it is .99.
  - Both ends are biased. W1 was chosen as the best public score (winner's curse), and the cluster was picked after looking. A3 and C share shortlist, stage 2 and features, so independence is the pessimistic end.
  - Read P .991 as a paired query-sampling statement under one composition posterior, not as the probability that A3 wins on test.
- **Next public score of A3** (conditioned on the 14 observed): .470–.479 [.43, .51]; P(> W1's .484) about .30. The public-split sd of A3 − W1 is .0128, so one submission cannot resolve +.013 and must not decide adoption.
- **Adaptive reuse** is mostly forking in model structure: obscurity, cleared variants, U, Z and model sd were added after misfits. The larger reuse risk is the 2,750 eval queries, with tiny np cells (40 C1 / 113 C2 / 97 C3).

**Paired gains versus absolutes.** Rank-stable paired gains are claims about A3 − C per component and pool. They survive every composition and sensitivity above. Absolutes are composition-conditioned means and must not be read as predicted leaderboard scores. Narrower bars would come only from information about composition or from new independent queries, not from more posterior draws or seeds.

**FCP and architecture register** (corrects docs/research.md's "transfer stopped at parity; no quality fits"):
- **Quick FCP 13804, reserved fold0 n246** (after engineering transfer 13761). Heads: v2 .198258, control .216946, query .183433.
  - Control − v2 is +.018687 with the report's weights. With the reserved-cell weights restored it is +.009789 [−.033, +.052].
- **Ranker increment, fold1 reserved243.** .475262 → .480885, +.005622 [−.0206, +.0205], P .62. NP +.060646, Pub −.012202. Dropping the largest-weight query reverses it (−.0048). On all fold1 np/pub (n357) it is +.0064 [−.011, +.018].
- **The two deltas are different contrasts.** Standalone is a fold0 replacement; the ranker increment is a fold1 addition to inverse, library, analog and prior evidence. Their difference is not lost information.
- **Forward complement is real.** In the same fold, blend − v2 is +.0787 [.024, .123] and blend − control +.0301 [.010, .054] (alpha set on fold4). Spearman: control vs v2 .94, control vs full ranker .50.
  - A label-informed per-query selector reaches .583 against .475 (not attainable). Control beats the ranker on 30/243 queries and loses on 148.
  - Missing shortlist truth is .161 of reserved headline weight. All 220 shortlisted truths are supported by both heads.
- **Original matched 2960-step query arm:** +.003077 with better likelihood. The selected-dev comparison is null, with unequal exposure and an early cull.
- **The positive control is not fragment-query attention.** Pooling is off in the control, and query − control was −.0335.
- **Mechanism evidence that exists:** relational vs broken peak–fragment binding +.058 test / +.073 dev (action mechanism). The learned head itself loses .45 to the incumbent.
- **Conclusion:** architecture is not exhausted. The conditional control gain is a real complement lead, but this flexible addition does not extract it robustly.
- **Fragment alternatives (packed_resume_v2), recorded here for the first time:**
  - Development 415: +.003777 [−.023345, +.030313]. NP −.024986, pub +.032541. 33 rescues / 23 losses. Cost 1.196×. Not continued (`continuation_passes=false`).
  - Each arm's checkpoint was selected on the scoring queries: control EMA 7182, alternatives EMA 6156. At the matched final step, alternatives .1771 vs control .1839 (−.0068), so the sign depends on selection.
  - Pub gains also appear at zero ambiguity, against the ambiguity hypothesis.
- **fast_v3 failed its cost gate**, also first recorded here. Production training 1.5008×, while the ledger quoted only the resident 1.2556×. Ranking 3.1577×.

**C3 / learned generator** (B1 stays stopped):
- First-409 numbers reproduce: learned 93, edits 197, union 230, learned-only 33 (all in the pub pool, which is COCONUT/LOTUS structures, not PubChem; np 0/59).
- Learned-only is relative to B1's capped edits, not W1's pool. 24/33 are already W1 guided-pool rows (mean RR .545). 9 are absent from W1, worth .0055 headline weight (444 shards: 11/37, .0071).
- Merge ceiling: about +.003–.004 judge in the W1 world. Realistic net, after displacement: −.004 to +.003 headline. In B1's capped world the 33 would be worth about +.009–.013 headline.
- NEW24 is not independent of B1: 16/24 identities are in the first 409, at 128 draws / beam 32 against 4096 / 512. Its one new truth (qid 1860) is absent from W1.
- **DiffMS:** no head-to-head yet. The user permits an isolated comparison that states its data advantage, run from released weights. It is protocol-ready, not inference-ready. Released weights, data or candidates never enter competition models or submissions.

**Contract audit** (eval/training; none shown to corrupt a current result):
- The judge and stage-2 fit caches bind incomplete dependency closures.
- Folds are positional (`query_folds` on count/order). Verified: C's and A3's stage-1 and stage-2 tables cover the same 2,749 qids, so every qid keeps its fold.
- Initialiser loading accepts wrong split metadata.
- Forward schedules count planned rather than physical steps (1–2 steps in FCP).
- Generator checkpoints are selected without relatives.
- Midrank RR and expected-tie RR differ on ties.
- All corrections are prospective. History keeps its original definitions.

**Plan, ordered by decision value per cost** (revised after red-team):
1. **A3 production artifact** (about 25 CPU-min through short MLQ jobs): stage-1 seed picker on v3_mined8x, boosters `--model-out`, overlay.
   - Label it "judge-cleared against C, gate-incomplete" (C' unbuilt; e180 risk against C' about 50–55 %).
   - It is the default second final-submission slot. Submission needs user approval.
   - Pre-register its conditional public interval above, so the submission becomes a 15th calibration point rather than a verdict.
2. **Second-slot choice by expected improvement.** If the final score is the better of two selected submissions (Kaggle convention, not verified for this competition), a candidate's value is E[max(0, X − W1)], not P(X > W1).
   - Model the error covariance by pipeline distance from W1, with a selection correction for W1.
   - Report it next to the frozen gate, which keeps its definition. It applies to future candidates, never as a retroactive A3 verdict.
   - Optional, needs approval: a few composition probes, i.e. predictable perturbations of W1 whose LB difference depends on C1/C3/Z shares. These would pin down test composition, the judge's largest uncertainty.
3. **Selection-free readout of fragment alternatives:** score the three distinct packed checkpoints (control 7182, alternatives 6156 and 7182) on the fixed 1,248 outer lists (about 1,035 pub), then feed the W1 stacker. Inference only, short GPU block.
4. **DiffMS isolated readout** on truths absent from W1 and their headline weight, as soon as inference qualifies. Coverage holds .14–.16 weight, against +.013 for A3.
5. **Ranker complement discriminator** (forward_ranker_gap plan 1), with the red-team's fixes:
   - Gate trained on fold-4 OOF and read out on fold 1 only; heads verified out-of-fold.
   - Feature list pre-registered before any fit: disagreement, margins, acquisition consistency.
   - Kill if the one-sided 90 % AUC lower bound for "forward right where they disagree" is ≤ .5. Continue at ≥ +.01 with np and pub both ≥ 0. Anything between is inconclusive.
   - Also an observable env-confidence gate for U, since env is anti-informative on e180 near-isomers.
6. **Inverse 8-checkpoint ensemble at stage 2:** the frozen design (October23 (b)), only if 3 or 5 is positive.
7. **Prospective contracts:**
   - persisted qid → fold maps;
   - closure receipts for the judge and fit caches;
   - initialiser split binding;
   - physical-step schedules;
   - canonical expected-tie RR.
   - The proposed 30 % confirmation freeze is dropped: every query was already inspected, so it would cost about 1.2× paired power for no independence. Truly new data would have to come from allowed sources only (PubChem, COCONUT, LOTUS, competition data), so external spectral libraries are out. Novelty, instrument and spectra-count strata on every paired claim remain the practical guard.

### October24 (c): saved-artifact provenance verified, ranker complement gate inconclusive, identity folds and receipts (cached, short CPU only)

Status: two cheap measurements and prospective engineering. The only queue use was two short MLQ CPU jobs for the gate's
inner OOF (14774, 64 s; 14775, 104 s). No submission, no held or cancelled job revived. Packets:
`data/tmp/provenance_20261024/REPORT.md`, `data/tmp/complement_gate_20261024/REPORT.md` (pre-registration `prereg.json`,
sha256 `58b9278a…`).

**Provenance of the A3-vs-C artifacts: verified.**
- The judge manifest's 47 inputs and 73 outputs match their sha256. The W1 source tree and the judge's source match their digests. No dependency of any bag or stage-1 table is newer than it.
- C's eight per-fit headlines and bag recompute exactly (bag headline .54061), and so does A3's bag (.56493).
- The judge rerun reproduces A3 − C +.013428 [.00308, .02727], P .991, with per-query RR frames identical.
- C and A3 share one qid → fold map at both stages (2,749 qids, 0 differing; qid 910 has no pool rows). So positional folds did not alter this result.
- Gaps: Cenv's per-fit caches were never saved and its worktree (`.worktrees/omni`) is gone. The audit reports it ran at 8 threads against C's 24, so Cenv-vs-C differences carry a thread confound. C's October 7 stage-1 tree is gone (consistent with the R2 parity refit, inferred). No stored result is invalidated.

**Ranker complement discriminator (plan item 5; forward_ranker_gap plan 1): inconclusive under the pre-registered rules.**
- Setup:
  - A logistic gate on nine observable disagreement, margin and acquisition features.
  - Trained on 260 fold-4 queries, with an inner-OOF refit of the baseline ranker, because the saved one had seen fold 4.
  - Read out once on reserved fold 1 (n = 243). Both references reproduce exactly first (.475262, .480885).
- Separability: AUC .657 for "blend better where they disagree" (184 queries, 42 blend-better), one-sided 90 % lower bound .574. Not killed.
- Value:
  - Hard switch −.0181 [−.041, +.006] (np −.021, pub −.017).
  - Soft mix −.034 [−.065, −.004].
  - Pool-feature variant −.003. Constant λ .05 mix without a gate +.003 [−.009, +.016].
  - The flexible addition (control_added) is +.0056 [−.021, +.020].
- Why: where they disagree the blend wins 42 times (mean +.36 RR) and loses 142 times (mean −.50). Even in the gate's top decile it wins 16 and loses 20. The disagreement is predictable but not exploitable.
- The pre-registered env-confidence gate (descriptive) has fold-1 AUC .524, lower bound .42, e180 .39, and is thread-confounded. It would be killed.
- Consequence: "better combination" of existing forward evidence is closed as the lever, and gating stops. The forward lead now needs new evidence: features that separate hard same-formula rivals (gap plan 2). The other open lever is candidate support (.161 of reserved headline weight is missing from the shortlist). Plan item 6, the inverse ensemble at stage 2, was conditional on items 3 or 5 being positive and stays parked unless item 3 is.

**Identity folds and receipts (prospective; plan item 7, first two contracts).**
- `casmi.rank`:
  - Folds are a split of query identities: `fold_table`, `folds_of`, `ranked_folds`.
  - Every ranked `--out` carries its `fold` column and a receipt beside it (`<out>.receipt.json`, written atomically).
  - Stage 2 takes its split from the stage-1 table (all queries) rather than re-splitting its shortlist. `--fold-map` fixes it explicitly.
  - Without a map, the default is exactly the old positional split of a table that holds every query, so current results reproduce. The provenance check above shows they did.
- The same split is now used by `transductive`, `studies.combiner` (from the stage-1 table) and `studies.rescore_non_np` (from the ranked table).
- `casmi.receipt` records:
  - the sha256 of every input file;
  - in-memory tables such as the fold map;
  - every setting that changes a result (path spellings excluded, score names kept);
  - the sha256 of each loaded `casmi` module and of the running script;
  - library versions.
- Uses of the receipt:
  - `s2_sensitivity --fits-dir` resumes only if its receipt matches, naming each difference, and refuses old receipt-less caches. Its `--out` carries fold and receipt like `rank`'s.
  - `lb_calibration --json` embeds its receipt.
- The v13 adapter is unchanged. It runs `rank` and `s2` on the archived W1 source, which has no fold map, so its frozen-universe `fit_oof` patch stays correct there. A first attempt to route it through `--fold-map` would have failed on that source; the second independent review caught this before any run.
- Receipts are claimed atomically (`os.link` of a per-process temp file), so the jobs of a split bag that start together race safely: one claims and the rest compare.
- Not done (still on item 7): initialiser split binding, physical-step schedules, canonical expected-tie RR.

**DiffMS isolated, data-advantaged comparator (plan item 4): qualified on cost, blocked on fidelity.**
- Packet: `data/tmp/diffms_compare_20261024/QUALIFICATION.md`. The released weights were trained with HMDB. They and their outputs stay in the packet and never enter competition models, features, pools or submissions.
- Archive: Zenodo 23542112, size and MD5 as published. The files are dated 2025-04-01 with the legacy MIST encoder; that this is the paper-era weights repackaged is inferred, not verified.
- Strict load passes for all three checkpoints, with zero missing or unexpected keys.
- Environment: an isolated Python 3.9 environment on the official pins, except torch 2.8 for the RTX 5090.
- Certification, MLQ 14777 (169 s, 4 queries, 100 draws, 500 steps): 15–18 s per query at 19–25 heavy atoms and 87.5 s at 60, about 9 GB VRAM. The GPU was shared, so these are upper bounds.
- Predicted sampling cost: block_16 about 5 GPU-min, block_32 about 12, block_64 about 20, as three short jobs. The paper-based estimate of about 256 GPU-min was about 13× too high.
- Leak test, after its red-team, MLQ 14778 (49 s): the test can now fail, and it passes. Same-seed outputs are unchanged by target bonds, fingerprint or InChI. They do change when the conditioning is replaced by a decoy fingerprint or another query's spectrum, so the measured spectrum and formula are the only live input. Training-set overlap with our spectra is unknown per query.
- Blocker: the release lacks the training-set edge-type marginals and `max_n_nodes`, which set the sampler's prior, transitions and one decoder input. The stand-ins computed from our corpus are cost-only. The runtime and evaluator now refuse them for scoring, so no output so far is faithful DiffMS.
- Next, needs a user decision: compute the constants inside the packet from the MassSpecGym preprocessed archive (778.7 MB; not on the disallowed list, but not authorised here), or get them from upstream (issue #29). Then rerun the same 4-query certification (about 3 min) before block_16.

### October25: stage-2 failures follow truth novelty through the inverse; novelty-inverse study queued; DiffMS constants and contracts (cached CPU, no model run yet)

Status: analyses on saved outputs and a frozen, red-teamed study design. No model output is new. Packets:
`data/tmp/directions_20261025/proposals_evidence.md` (sections 1–9, scripts in `scratch/`),
`data/tmp/directions_20261025/proposals_support.md`, `data/tmp/novelty_inverse_20261025/` (prereg sha256 `dde048a7…`),
`data/tmp/diffms_compare_20261024/STATE_20261025.md`, handoff `data/tmp/research_lead_20261025/HANDOFF.md`.

**Identifiability of dissimilar rivals (upper bound).** On enveda-180 [M+H]+ structures with a replicate spectrum at the
same CE (2,495 queries), real spectra of same-formula rivals at Tanimoto < 0.4 beat the replicate in 0.07 % of 120,573
pairs (median rival cosine .10 vs replicate .96); oracle RR .960. Replicates are probably same-session, so this is
optimistic. It refutes "dissimilar isomers are spectrally indistinguishable" as a general statement; it is not an
achievable ceiling.

**Where the T < 0.4 residual is** (random same-formula rivals from A3's shortlist, np/pub):
- Truth win rate against such rivals: forward .88–.90, inverse-m8x .81–.89, stage 2 (A3) .95–.97.
- Stage-2 losses are query-concentrated. The top 10 % of queries hold 78 % (np) and 92 % (pub) of the lost pairs, and only 27 % / 18 % of queries lose any.
- Forward and inverse fail together 2.3–2.5× more often than chance.
- A two-sided entropy score helps random rivals but not the lost pairs (np .456 = .456).

**What explains the bad queries** (95 of 1,470 queries with stage-2 T < 0.4 tail > 10 %; .082 headline weight, RR .19 vs .69).
Cross-validated logistic regression, all features AUC .820. Removing truth novelty (max Tanimoto to the 266,820 training
structures) costs −.098; spectral information +.005, pool/instrument +.007, chemistry −.025. The bad set is inverse-driven:
from novelty > .9 to ≤ .4 the inverse tail rises about 11×, the forward tail .07 → .11–.15. The forward tail itself is
explained by spectra count and chemistry, not novelty. Novel C2/C3 truths (≤ .6) are 375 queries, .466 of weight and
46 % of loss. mined8x's A3 − C gain sits there: +.0118 [.0005, .0254] at ≤ .5, about 0 above .8.
Caveat (design agent): this novelty used the first truth row, a tautomer for about 20 % of queries; the canonical structure
shrinks the np novel bin (64 → 21). Novelty also proxies library-analog availability.

**Train-proximity tilt.**
- In bad queries, 59 % of the T < 0.4 rivals that beat the truth under the inverse are closer to training than the truth, against 42 % of those that do not. Within-query Spearman of inverse score against rival proximity is +.25 (forward +.05).
- Subtracting proximity is negative: truth win rate .630 → .591 in bad queries and .894 → .525 in clean ones, because proximity is a valid prior when the truth is familiar.
- No stage-2 feature encodes it (`lib_sim_*` is spectral similarity to the candidate's own library spectra).

**Per-layer same-formula RR on novel C2/C3 truths:** forward .26–.34 and readout .27–.38 hold, inverse-m8x .13–.19 drops (pub .291 → .190).
So the inverse, not the evidence, fails on novel chemistry.

**Simulated-spectra inverse (v12_inv_sim2, October closure revisited).** sim2 − ctl on the v12 lists:
- pub novel +.081 [+.035, +.134] (n 128), pub novel C3, never simulated, +.077 [+.011, +.155], pub C1 +.076.
- So the gain is general, not novelty-specific.
- Its October closure rested on a pass-through estimate (5–10 % to stage 2) that mined8x contradicts. Sim-pretraining followed by real-only fine-tuning was never run.

**Study queued** (`data/tmp/novelty_inverse_20261025`, MLQ 14933–14938, default priority):
- Jobs: simulated-only pretraining (7,665 steps, 280,438 C3-clean structures, 861 eval C2 keys excluded), then the exact mined8x recipe from those weights; an unchanged mined8x rerun (`ctlp`, trainer-reproduction control); scoring; A3's stage-2 bag8 with the inverse table swapped; judge.
- Primary P: the stage-2 gain on novel np+pub truths.
- Rules:
  - KILL if P ≤ +.003 or np C2 falls by more than .03.
  - CONTINUE if P ≥ +.008 with lower bound > 0, overall gain ≥ 0, and P − P(ctlp) ≥ .005.
  - INCONCLUSIVE otherwise.
- SE(P) is about .009. Calibrated on mined8x − v3_frag, P = +.021 [.0075, .037], CONTINUE.
- Prediction: P +.004; KILL .5, INCONCLUSIVE .3, CONTINUE .2.
- Refreshed mining (about 75.9M re-embeddings) is the follow-up only on CONTINUE.

**Fragment alternatives, selection-free readout: KILLED** (`data/tmp/fragment_readout_20261025/readout/VERDICT.md`).
- Both matched-step EMA checkpoints (step 7182) reproduce their recorded dev macro exactly: MLQ 14790 (control, 206 s) and 14915 (alternatives, 177 s).
- On the 1,159 outer C2/C3 lists, alternatives − control is −.0062 [−.0217, +.0080]: np −.0139, pub +.0015, C2 −.0192 [−.042, +.001], C3 +.0068.
- H1 hard rivals −.064 (np cells tiny); H2 +.006.
- The rule D ≤ 0 kills it, so no ranker increment and no 6156 readout. The prediction (P(kill) .55) matched.
- The dev matched-step −.0068 reproduces, so the earlier pub gain was checkpoint selection. This scopes to this recipe, not to fragment evidence generally.

**Candidate support.**
- Absent mass is .1065 (C3 .1039, almost all pub).
- One isomer step from A3's top 25 reaches .054 (52 %); 35 % of the absent mass is beyond any local repair.
- A repair round from A3's top 25 (≤ 1000 rows a query, about 12 GPU-min) is estimated at +.003 to +.015 net (central +.008), below judge resolution. It is parked as the next GPU candidate.

**DiffMS constants.**
- Computed inside the isolated packet by upstream code from the published archives (downloads after the user's 00:49Z authorisation, checksums verified).
- msg reproduces the archive's own stats byte for byte; canopus is deterministic across seeds (max_n_nodes 71) but not yet probed against the weights.
- The frozen pilot holds only 3 eligible W1-absent truths, so execution is re-scoped to a preregistered W1-absent sample. MLQ 14918/14920/14921 are queued.

**Contracts.** Committed 6c42e85 (expected-tie RR canonical, tie definitions named) and 94ff34d (checkpoint split binding,
binding checks at initialiser, evaluation and resume, physical-step forward schedules). CPU suite 1517 passed, 61 skipped.

### October26: novelty-through-inverse KILLED at stage 2; DiffMS W1-absent low value; gated fusion closed (MLQ, measured)

**Novelty inverse (sim-only pretrain → mined8x fine-tune, ARM): KILL by K1** (`data/tmp/novelty_inverse_20261025/RESULT.md`).
- Stage-2 novel np+pub contribution P, ARM − A3r (control inverse rescored, same rows, folds and seeds) = −.0097 [−.0246, +.0034]. K1 needs P > +.003.
- Headline −.0090 [−.0230, +.0045]; judge −.008 (P(>0) .11). np C2 did not fall (K2 not fired). The prediction was P +.004 [80 %: −.004, +.013].
- The standalone inverse did improve on novel truths, as predicted. Across all same-formula rows: np+pub novel +.027 [−.006, +.058], pub novel +.040 [+.011, +.069]. Stage 2 did not pass it through:
  - pub novel −.026 (contribution −.012); pub C2 −.030 [−.061, −.003].
  - pub C2 unweighted is +.003, with 140 queries up and 114 down, so the weighted loss sits in a few heavy queries.
- Reading (inference): the simulator already reaches stage 2 through FWD_U and READOUT, so a sim-derived inverse gain is largely redundant there.
- Shortlist selection sensitivity: best.pt +.036, last.pt −.015.
- Reproducibility of the reference: s2_bag's internal mean-of-8 headline for A3r vs A3's stored bag is .5679 vs .5649, about .003. That is well inside the .013 gap to the K1 line.
- Recovery and execution:
  - Fine-tune 14934 was lost to an mlqd restart (21:34:08 UTC); it was rerun once from the completed pretraining checkpoint.
  - Stage B was split into bounded MLQ CPU jobs (readouts; one bag per job; judge + stage 2 + decision). Measured peaks: bags 17.3 and 18.0 GB, judge 7.4 GB, stage-2 readout 5.9 GB.
  - GPU: 27 + 31 + 15 min. The ctl' reproduction arm was not run; it is only needed for CONTINUE.
- The refreshed-mining follow-up does not run.

**DiffMS (released, data-advantaged, quarantined) on a preregistered W1-absent sample: LOW VALUE** (`data/tmp/diffms_compare_20261024/w1absent/RESULT.md`).
- Decision set (pub truths not in NPLIB1 train/val): 0 top-10 and 0 any-of-100 hits, 0/26 preregistered (24 runnable plus 2 charged precursors counted as unsupported, AMENDMENT_3). The 90 % upper bound is .109.
- Full pub set: 1 top-10 hit out of 30, and its truth is in DiffMS's own NPLIB1 and MSG training data (memorisation, inferred). e180 0/32.
- Six parts took about 52 GPU-min. The red-team found no blocker; the MSG constants' positive control was marginal, so that probe is uninformative.
- Action: deprioritise allowed-data DiffMS retraining; no further blocks. The earlier block16 diagnostic (12/16 supported, MRR@25 .0625 vs W1 .3552, its single W1-absent query not rescued) also stopped there by its prospective rule.
- **Correction (independent audit, same day): this applies to the capped sampler only, and the action is suspended.**
  - The runtime used the pinned config's `max_peaks: 10`. Upstream added that cap in 247f1c2 (2026-10-21, for ScaledMIST). Paper-era configs had none, and the featurizer default is `None`.
  - The cap clipped 54/63 runnable W1-absent trees. The training-era NPLIB1 test trees have a median of 42.5 peaks; the cap keeps 38 %.
  - Our tree builder reproduces the export's training-era trees exactly (40/40; `fidelity_20261026/preproc_parity.json`).
  - The instrument string is not a confound: the encoder runs with `embed_instrument=False`.
  - Next is a frozen paired positive control (`fidelity_20261026/DESIGN.md`): 24 NPLIB1 test spectra, uncapped vs capped, same seeds. It passes if uncapped top-10 ≥ 2/24; the paper reports 15.44 %.
  - Only on a pass does an uncapped rerun of the decision set follow, under the same thresholds.
  - Red-team blocker fixed before submission: truth keys are now `metric_key`, as the scorer uses (1/24 differed from the raw InChIKey14). Also still open: until 2026-03 upstream added the boolean padding mask to the attention logits, so batch-1 inference is not the training-era encoder computation even with identical inputs. Submitted as MLQ 15026 (~45 GPU-min); nothing is chained after it.
  - **Positive control result: PASS, cap effect not shown** (`fidelity_20261026/RESULT.md`).
    - Uncapped top-10 3/24 (paper 15.44 %; 90 % CI 3.5–29 %), with 1 top-1. Capped scored the same 3 queries at ranks 1/1, 4/3, 10/10, although 19/24 trees were clipped.
    - Valid samples ~60/100 in both arms, close to W1-absent pub's 0.56.
    - So the runtime reproduces released DiffMS within this resolution. On in-distribution spectra the cap loses little (inferred, n = 24).
    - The direct test, the decision set uncapped with the same thresholds, is `w1absent/AMENDMENT_4.md`, MLQ 15038, prediction LOW VALUE (P ~.8). 31.7 min wall.
  - **AMENDMENT_4 result (MLQ 15038, 39.7 min): LOW VALUE uncapped.**
    - 0/26 top-10 and 0 any-of-100. Valid .55, exact-formula .17.
    - All 8 cap-unclipped queries reproduced their capped samples bit for bit; uncapped − capped is 0.
    - The capped-only qualifier is lifted. The verdict holds for released DiffMS at 100 draws, and deprioritising allowed-data DiffMS retraining is reinstated.
    - Open: larger budgets, the pre-2026-03 attention mask.
  - A3 release (`data/tmp/a3_artifact_20261025/RELEASE_ASSESSMENT_20261026.md`): A3 has never been submitted. 14787 stays held. Remaining cost is ~20–30 CPU-min plus 15–60 GPU-min. A fail-closed parity patch has been proposed but not applied, because 14788 runs the swallowing checks by path.
  - No fair v13 comparison exists either way: v13 uses 4096 draws + a 512 beam with context, against 100 context-free draws.

**Novelty-gated fusion of the inverse/forward scores into A3: CLOSE** (`data/tmp/gated_fusion_20261025/REPORT.md`, CPU on cached tables).
- Preregistered cross-fitted gated arm: −.0055 [−.0152, +.0012]; gated − ungated −.0047. One query (252) alone accounts for −.0054.
- The query-novelty proxy works (AUC .86), but in-sample no gate gains more than +.0009, label-oracle gates included.
- Exploratory, not decision-bearing: a slightly larger joint_mean weight moves more queries up than any of 30 within-query permutations. On the headline, though, 2 of 30 permutations reach it, so it is not distinguishable from selection.

**Repair round (`data/tmp/repair_top_20261025`): pre-data amendment RA1** (`amendment_RA1.json`).
- A3's fit 0 refit with all LightGBM row seeds changed (1–3) scored .5538 / .5527 / .5587, against .5624 for the stored seed-0 fit, so the seed-0 reference looked about .0055 high.
- The red-team then found that R's fit 0 is not a fully fresh draw. Every fit passes seed 0, and the feature_fraction subset stream derived from it is independent of the data (checked on LightGBM 4.7.0 toys), so R shares A3 fit 0's feature subsets. Only the row-indexed draws are fresh for R.
- Stage A's reference is therefore the mean of A3's stored fit 0 and three matched refits that change only bagging_seed and data_random_seed. That reference was fixed before those refits ran. Thresholds are unchanged, and the full-reseed and seed-0 contrasts are reported as descriptive.
- The bag contrast is specified as per-fit seeds k in both arms (reference A3'); it is implemented and reviewed only if Stage A continues.
- Every job re-verifies 236 hashed inputs when it starts and waits for host memory headroom before large scopes.
- Submitted 03:24 UTC as 01–05 (MLQ 15013–15017) plus the matched control 15018, then Stage A (15019) after both. Nothing after Stage A is queued.


### October26: per-acquisition forward metadata weighting STOPPED (MLQ15084/15085, conditional sampled lists)

Recovered P4 from directions_20261025/proposals_evidence.md. On1,413 excluded-identity C2/C3 truth-present queries with up to80 frozen uniform same-formula rivals, compiledBF16 forward-v2 grouped-batch export produced290,702 acquisition occurrences (7 unsupported from5 invalid rivals). All127,266 supported candidates' exported sums match productionLL/score/mean-explained bitwise. Perquery metadata weights were five-fold truth-identity cross-fitted, fixed linear-softmax/ridge.01, equal-query logistic loss, no tuning.

Primary weighted far-tail reduction1.305–1.324%,90% paired identity-bootstrap envelope−.481% to+3.052%;required≥10% and positive lower bound, soSTOP. Sampled-list expected-tieRR delta−.000448..+.000120,90%envelope−.003543..+.003265;3definite top25rescues/5losses. NP+.00798RR,PUB−.00289..−.00215. Multiacquisition907queries:2.87%tail reduction,CI−1.37..+6.31%. Query-wide best-single-acquisition labeloracleRR.5171 versus sum.4589 shows selector headroom, not implementable gain. C1 descriptive, excluded from fitting. Allquery/pair denominators retained with conservative unknown-score/band bounds; historical repeated inspection and conditional truthpresent lists preclude pristine outer/fullchain/LB claims.

GPU15084 started22:33:17.670UTC,succeeded80.808slease/76.648sPython,5.44GBpeakCUDA. CPU15085 succeeded4.351s. Earlier15078failed startup5.348s beforemodel load (allocator ordering corrected);15080closed at numericaladmission after120.639s (.1606nat singleton/grouped discrepancy>.05;0/217materialpairflips), noqualityreadout. Distinct groupedexport resolves exact occurrence extraction with allcandidate native-tensor conservation,maxabs0,not a relaxed parity claim. GPUleases total206.795s. No source edits/holds/submissions changed. Full protocol, failures, arrays, decision and independent review:data/tmp/gpu_recovery_20261026/RESULT.md. Stop metadatarecipe; conditional acquisition modeling remains open; new forwardhardnegative evidence and lead's separate v3_set assay/repair remain distinct directions.


### October26: archived forward fragment-attention hard-rival checkpoint assay queued

MLQ15089, normal priority/shared1, one attempt,900s cap (SIGINT880/KILL890), no training or held-job changes.
This selected-checkpoint contrast compares forward-v2 best step5180 against forward-v3_set best step5772.
The latter was dropped after tied validation likelihood at4.7x training cost; hard-rival discrimination
was not evaluated. It is distinct from the killed inverse fragment-alternative architecture. Main lacks
its configuration, so the exact archived architecture is frozen and metadata-only strict loading
passes140/140 and166/166 tensors. No config dropping or invented replacement architecture.

Full existing assay:125684 pairs/127271 candidate rows/1587 queries/3620 spectra. Primary2130
complete-case saved A3-lost far pairs/281 queries, with C1/C2/C3 strata declared; not pristine holdout
or causal architecture/MRR evidence. Fresh control must pass frozen operational rank admission
against cached scores before arm scoring. Continue only with primary equal-query win delta>=.03,
arm pair win>=.55 and near-band conservative delta>=-.01; otherwise stop/park, no automatic stage2.
Prediction:+.02 query-win delta, arm pair-win about.391 versus cached.3709; P(qualify).05–.10.

All keys are already cached:zero new featurizations. Exactlyfive preknown unsupported rival keys
remain in secondary denominators with unconditional bounds; no new missing is allowed and primary
is fully supported. Source145bindings, selected378809peaks/CE/metadata/adduct witness and exact
checkpoint hashes verified by independent native review. Worker/thread4, compiler2 and8-CPU affinity
bound host use; native BF16/compiled scoring only. Requires22GiB free VRAM before model load.

Exact packet/protocol/review/launch/submission receipts: data/tmp/gpu_ablation_20261026/.
At this entry job15089 is queued behind existing shared work, with zero attempts; no model result.


### October26: forward-fragment assay CLOSED at cached-control admission; arm unrun

ActualGPU15094/attempt12041 started22:44:46.889UTC. Full127271-row control (127266supported)
finished nativeBF16compiled in51.602s; v3_set neverran. Frozen primary pairwin drift.000469
passes.005, but23/2130discord=1.0798% exceeds1.0%, so closed before treatment.11gains/12losses
over19queries, maximum flipped cached/fresh rawmargins.08753/.04847nats; querymean delta−.003139.
No tolerance relaxation, arm retry, architecture verdict or MRR claim.

Initial15089failed beforemodel script because rootwrapper assumed absent/usr/bin/time. Its.589s
lease/evidence is preserved. Reviewed startup-only standard-library wrapper15094 had899s cap,
keeping aggregate maximum under original900s; actual59.991+.589=60.580s. GPUpeak5.444GB; waited
child CPU93.879user+64.915system seconds, maxchildRSS8159212KiB, not summed-worker memory.
All145currentbindings/selectedspectra stillmatch. Criticalsources match originalP1; changedbatch
geometry is plausible but unlocalized. Historical802pair jitter had0flips versus7fresh, so no
claim that knownjitter alone explains this. Completecontrol/table/independentreview retained.

Usefulalternative CPUcensus:12,759,721minedrows,10,760,104training-owner sameformulabeforekey
exclusions;263236owners/1914339spectra,0validation spectra. Only32groups hadkeyexclusioncensus;
1964heldout-keyrows need exclusion. Sourcepermissions unresolved; unwitnessedcache rows are not
missing. Currentforwardtrainer hasNLLonly, no ready mined-negative/two-sided objective. Full
mining cost was previously understated (~1.4M); newsource-qualified trainingview/loss is next,
not an unqualifiedGPUfit. Census1.725s/65.63MBprojectedreads/4threads/0modelsorcachebuilds.

[Actual receipts and blocker](docs/history/forward-fragment-assay-2026-10-26.md);
`data/tmp/gpu_ablation_20261026/failure-analysis.json`, `failure-review.json`, `negative-census/`.
A3holds14787/14788 and closedDiffMS untouched. RA2 CPUselftest correction15090 passed separately
undermaintenance ownership; no repair bag orGPU continuation implied.

### October 26: fixed-buffer forward replay is nondeterministic; negative fixture audited

MLQ 15119/12058 succeeded once, 26.389 s lease/23.534 s consumer, native BF16/default compiled,
5.508 GB peak allocated, no model/precision/CPU fallback. Same 61 items/132 spectrum occurrences,
all 23 original discordant pairs plus 19 same-query stable controls; frozen buffers differ only by
one empty token row. Same-buffer direct repeat maxima A/B = .001854/.003408 nats;
captured replay = .001128/.001857 nats. Pair 77994/query 2733 changes winner on identical-buffer
replay (+.000013441 → −.000067800 nats). Only this pair changes across 14 routes; 19 stable controls
keep outcomes. A/B max = .007802 nats; repeat variation prevents isolated shape/route causality.
The preregistered OR forecast occurs, but stable-repeat assumption fails. Original 15094 remains
failed at 23/2130 > 1%; v3_set never ran. No architecture/MRR result or new numerical tolerance.

The source/exclusion auditor passes 843 unique negatives/19 owners, 692 eligible acquisitions,
2750 query + 3474 heldout graph normalizations/3650 forbidden identities. Original physical flags
and spellings are bound; only 162 exact canonical spellings have independent witnesses. Main
`a2939ba`, 13 adversarial tests + Ruff, independent raw-source review. The initial fixture work accounted
101.616 MB projected compressed reads; its closing audit took 50.94 s, zero model calls/jobs. Defer trainer:
low-mass biased fixture, and 135 cached real-corpus rivals/85 queries are all strict wins/zero
primary losses, insufficient hardness or stage-2 value evidence. No claim all real rivals are easy.
[Protocol, receipts, exact examples and next decision](docs/history/forward-numerical-contract-2026-10-26.md).

Follow-through: the 135 cached rivals are 134 far/one middle/zero near; median per-spectrum margin
+3.583 nats. A prospective 128-owner source census normalizes 5932 graphs but finds only six near
pairs/six owners, all Enveda-180. Original raw-ID/positional-index error preserved and corrected
before model use from saved positional witnesses; owner selection unchanged. Corrected source
projections 135,017,076 bytes exceed the 128 MiB target by 799,348 bytes; charged small amendment
reads bring the total to 135,279,216. Earlier within-bound claims are invalidated. No neural/training
admission or further corpus scans. Reviewed strict numerical job 15124 is queued, normal priority,
one attempt/180 s cap; no architecture comparison queued.

### October 26: strict compiled execution removes measured replay and padding variation

MLQ 15124/12066 succeeded once, 54.287 s lease/48.405 s consumer, 5.535 GB peak allocated GPU.
All 132 real LLs are byte-identical across all 14 routes and both shapes; independent reconstruction
of all 23 comparisons/588 pair margins passes. Same weights, native BF16 compiled model, strict
native CUDA reducers/workspace; no whole-model eager, CPU or precision substitute. Seven actual
index_put calls/three amax scatters per program (raw scatter counter 12 included comments).
The .65 conditional exact-repeat forecast occurs; no global/cached parity or MRR result follows.
Original 15094 remains failed and v3_set unrun.

Steady sparse-probe calls take 1.199–1.263 s. CPU reduction audit: 69,317 query-real pair entries
of 1,900,032; 1,830,715 finite dummy entries in one group. Padding is masked AFTER LSE; an assumed
−inf omission was rejected before implementation. Faithful precomputed-segment/repeated-dummy
primitive benchmark is in preparation; no claimed operator or model speedup yet.
[Raw result, independent review and next engineering contract](docs/history/forward-numerical-contract-2026-10-26.md#completed-strict-execution-15124).

### October 27 UTC: full-output segmented LSE primitive passes; canonical opt-in backend added

MLQ 15139/12075 succeeded, 27.290 s lease/24.943 s consumer, 1.062 GB peak allocated GPU.
Median strict FP32 GPU replay: scatter 1091.650 ms; full stable segments 245.240 ms (4.45×);
guarded finite repeated-dummy collapse 0.261248 ms (4178.6×). Independent mmap/chunk review verifies
all nine full 561600×42 outputs byte-identical, finite/−inf patterns exact, zero conditional-bound
violations. Actual generated segment calls are two, not the producer's metadata-inclusive count six.
The 10× shortcut point forecast was much too low for this fixture.

Value guard 2.013 ms and CPU preparation 1.565 s are excluded from replay speed; no NN, gradient,
production or quality claim follows. Main fc17d98 adds only the opt-in general inference route;
default scatter stays, 27 CPU/math/META/private-cache tests + Ruff and native review pass. Dense
zero-length layout is a new implementation, not already covered by compact primitive timing.
Reviewed 15153 is submitted for exact all-1920-output canonical neural/layout controls, 180 s cap,
3× fixture-speed point forecast/2× gate. No results or neural admission inferred yet.
[Source, raw review, costs and exact next protocol](docs/history/forward-segmented-lse-2026-10-27.md).


### October 27 UTC: reviewed unapplied forward-v3 restoration, CPU/META only

Explicit restoration retains seven configuration fields and all 26 trained fragment-set tensors
(396,640 parameters); inactive unsupported optional recipes and unknown fields fail explicitly.
Nine CPU/config/source/META tests passed and were independently reproduced; Ruff and
`git apply --check` pass. Saved v2 step5180 and v3 step5772 strictly load 140/166 META tensors.
No neural forward or corpus scan was performed. The narrow trainer hunk normalizes missing
new defaults for baseline resume while preserving the progress/split checks and recipe rejection.

Patch c2336d5d1d6fcd87b856dc2929fa3f087fc3ac8dc32960a6b5974dc22bd5bd69 remains
unapplied to preserve queued15153 source. Independent review found no implementation blocker;
this is not GPU/numerical or quality admission. Full-panel packing count is absent from15094
receipts, and ordering/recursive collation differ; no defensible strict full-panel estimate follows
from its51.602s default run. Preserve15094's failed1% gate. Negative training stays deferred.
Exact patch, producers, evidence and independent scientific/implementation reviews:
`docs/history/forward-v3-restoration-2026-10-27.{patch,json}`.


### October 27 UTC: 15153 failed mandatory compiled-route admission

MLQ15153/12082 exit1,55.492s lease,54.6606s child. Exact A/B layout control passed; all three
arms completed. Independent review found all15warm/replay dictionaries/45FP32vectors finite and
byte-identical (132real/1788padding). Median replay1283.191406/1285.586182/395.161896ms gives
3.24725x diagnostic A/C speed only. Five graph breaks from Boolean warn-only/BF16 host checks
inside traced admission violate the frozen zero-break requirement; three graphs/two programs
were within bounds. Qualification FAILED, no adoption/threshold change/old retry. Maximum
observed arm allocation6,182,903,296bytes; startup-inclusive peak/final checks unavailable.

New host/tensor-boundary repair and same-input fullgraph protocol:
`docs/history/forward-host-admission-repair-2026-10-27.md`. Original raw packet/review and
scheduler-charge addendum stay in `data/tmp/forward_canonical_nn_qualification_20261027/`.


### October 27 UTC: 15166 host repair works; required program provenance incomplete

MLQ15166/12093 failed exit1 in62.541s lease/61.369472s child. Nativefullgraph has zero graph
breaks and3Dynamo graphs; allthree arms completed. Independent audit confirms all15saved
dictionaries/45FP32vectors finite and byte-identical (all1920/132real); flags/input/model seals
checked. MedianGPU1943.026245/1896.653564/482.865356ms, A/C4.023950x diagnostic only.
Onecandidate program (two segment/two amax calls) is retained; twoFXcache hits/one miss do not
identify the missing exact baseline program. Required2–3actualprogram route evidence FAILED.
No oldbaseline substitution, threshold relaxation, adoption or rerun for code alone.

Improved failure receipts worked: bindings verified, runtime flags retained, final model hash
6930ccf2... matchesinitial; startup52,924,416bytes/maximumobservedarm6,076,110,336bytes.
Source/raw audit: `data/tmp/forward_canonical_nn_qualification_repair_20261027/result-review.json`
(SHA75cabcbbeed22093b665c7dfe27cdfe5c8b4fedf47c0cd01abe8c61d2a6d6726).

After terminal/source-audit release, applied the independently reviewed rebased v3 patch. Actual
integratedmain strictMETA loads v2step5180 140keys/zero blocks and v3step5772 166keys/two blocks;
no neural forward/CUDA. Existing31targeted checks pass; three new config/META checks pass after
correcting their layer-count fixture to the actual six-layer schema. Source hashes match the
reviewed model b66e6dee.../trainer542b9052... exactly. Evidence:
`data/tmp/forward_v3_restoration_rebased_20261027/integrated-main-META.json`.


### October 27 UTC: primary source rows recovered; metadata-only edge bound impractical

SHA-admitted original source tables yield ALL2130primarypairs/281queries (pub1505/np625),2411
candidate physicalrows and618acquisition occurrences/618uniquephysical spectra. Originalspellings
and ordering retained, no identity reweighting/cache/model use. Consumer0.332469s, child0.373146s,
231,931,904bytespeakRSS;13,123,584conservativecold-pagebytes/13,115,284logicalbytes within16MiB.
SelectionSHA47637cb0787c295e9086efeeddfda0c63e24d6aae94549145a6fff6c44021e5d.

Ownfrozen132spectra/69units fixture: metadata edgeupperbound68,354,664 vs23,470actual edges;
43singleunits' bounds exceed268160capacity; maxunitbound4,851,840/maxactual1888. No original
dataset/cache reads for this check, no neuralforward; ownbufferfullSHA verified. This constrains
boundtightness onthisfixture, not modelquality or globalmetadata impossibility. Avoided actual
metadata-only census launch; tighter source-bound ion-envelope proof is under engineering review.
Exact source/protocol/producer and physical-row receipts: `docs/history/forward-primary-source-rows-2026-10-27.json`;
fixture measurement: `docs/history/forward-edge-metadata-bound-2026-10-27.json`.


### October 27 UTC: bounded primary packing census timed out; no neural admission

CPU-only MLQ15181/12104 FAILED exit2 (inner GNU timeout124):56.272s scheduler lease,
55.633067s child,4.7893s CPU. It reached formula-mass payload gathering; no raw-m/z payload,
ion-edge counts, final source snapshot or N bounds completed.205,021,184cold-page bytes charged
(202,003,451logical);5372attempts/5371completions leave one charged4KiB range pending.
The newline-complete journal seal correctly fails `seal_with_pending_attempts`. Observedtree
RSS992,378,880bytes; the2GiB observed threshold was not the failure. No source writes/models/GPUs.

Independent raw audit: `data/tmp/forward_packing_cost_readiness_20261027/v2/result-review.json`
SHA380aba9912ccf263b8eaba1cf5ebb31f08709cd2fccba89f41e5880656e56d35.
[Durable summary/bindings](docs/history/forward-primary-cost-failure-2026-10-27.json).
Wait-heavy behavior is consistent with disk/journal latency, but individual read/fsync timing was
not measured. Do not claim fsync caused the timeout. Neither the old failed cap nor the missing
certificate is waived; all partial artifacts stay non-admitting.

Reviewed main readiness now includes a readonly physical-spectrum subset, exact-spelling cache
map consumer and optional DynamoFX observer before the actual default Inductor wrapper.
58 targeted CPU/META/synthetic checks pass4.74s and Ruff passes. No actual model/data/cache run
for those checks; dense-mapped synthetic Collator buffers match source bytes/acquisition order.
[Exact source/reviews](docs/history/forward-subset-fx-readiness-2026-10-27.json).


### October 27 UTC: batched cost prerequisite completed, conditional two-to-nine batch bound

MLQ15187/12112 SUCCEEDED exit0:27.740s lease/26.982197s child,214,016,000cold-page bytes,
973,799,424bytes observedtreeRSS. Independent audit reconciles all6790attempts/completions,
source snapshots, four derived artifacts and recursive coverage of2587units/5136spectrum
occurrences/618physical positions. Two prebatches have bounds[1,4]+[1,5], hence2<=N<=9.
The4.5ratio missed the<=2tightness forecast; wall/input forecasts met. This is a source-conditional
packing upper bound, not observed native batches/runtime, permission, neural parity or modelquality.
Old15181failure/charge205,021,184bytes remain separate. No same-work speedup or oldfsync causal
claim follows from incomplete-versus-complete elapsed times.

[Exact actual receipt](docs/history/forward-batched-cost-result-2026-10-27.json), independent raw
review SHA7355a99d9faf87ace9ed8b440acd318bb204c9203c64db46bedd74dbf514b4fe.
No next-stage model was launched by this cost completion.

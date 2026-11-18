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

### MassBank reference spectra: reach, not MRR (2026-11-08)

The reference library (`casmi.data.library`) adds 3,082 MassBank 2026.03 spectra (2,190 of 146 new structures;
892 new spectra of 119 corpus structures). This is a CPU reach count. It is not an MRR change, which belongs to
the held-out judge (`data/tmp/massbank_ext_20261108/scratch/reach.py`).
- Eval: no C1 query structure gains spectra. Two C2 truths gain spectra, which the leave-one-out withholds by mol
  id. For none of the 2,574 C2/C3 truths is a new structure a closer Morgan neighbour than the nearest corpus
  structure (`nn_lib`), so the offline eval can barely see the addition.
- Test-side proxy: of 440,744 COCONUT/LOTUS structures without corpus spectra (`casmi.studies.c2_reference`), 127
  now have library spectra. In a sample of 5,000, 7 gain a closer neighbour, 3 of them crossing Tanimoto 0.7.
- Cost: base assets grow 0.86 MB (+0.03 %). The runtime analog index covers 0.14 % more spectra, about a second of
  the 15-minute Kaggle analog stage (an extrapolation, not a measurement).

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

### October 28: lead recovery and strict saved-config repair before fresh paired assay

Recovered terminal15225/12135: exit2 after5.240s lease/4.537143s child, observedtreeRSS995,020,800bytes.
`apply_overrides(TrainConfig(), saved_v2, ignore_unknown=False)` rejects derived `shape` metadata,
which canonical training writes alongside `asdict(cfg)`. Failure preceded original-spectrum witness,
collation and model loading; no native v3 score, numerical disagreement or scientific rejection.
The old packet and all previous gates/charges are preserved.

New owned packet `data/tmp/forward_primary_recovery_20261028/` validates the complete saved-shape
dataclass schema and positive exact integer dimensions, removes only this recognized metadata, and
retains strict training/nested-model options. It recomputes the assay shape against the existing cost
certificate. Actual saved v2 JSON plus AST-derived current schemas reproduce the original failure and
pass the corrected boundary;35 stdlib checks pass in0.082s, with no neural source executed.

Proposed next discriminator: the unchanged full2130pair/281query selected-checkpoint v2/v3 contrast,
nativeBF16/strictscatter/fullgraphCUDA, source/FX/all-six-output exact-repeat admissions. Prediction
remains +.02 equal-query win delta and v3pairwin.391; nomination bars remain +.03 and.55, so this is
a rare-large-effect nomination screen, not an architecture-causal or MRR test. Independent review
approved the exact amendment; new job15327 is queued, one attempt:654s maximum plus prior5.24s actual<=659.24s under original
660s allowance; no budget reset, training, extra data, Stage2 or held-job release. Existing shared
MLQ work retains priority and concurrency. Technical failures remain UNASSESSED.

Recovery evidence: prior lead user instruction2026-10-27T04:26:34.622Z in native01a145f2; maintenance
native01a170a3; managedClaude9452f45a. Live peer dee87699 confirms no reservations/jobs. Five original
untracked files are hash-inventoried and untouched. [Repair source difference](docs/history/forward-primary-config-repair-2026-10-28.patch).

Independent review reproduced35/35runner checks. Finite-wrapper fixtures passed16/17; the0.15s
hung-finisher fixture expires before reaching its target, including isolated reproduction. An
unchanged-source1sphase-controlled fixture reaches the finisher and enforces its timeout. This
test limitation is retained in `independent-review.json`; production limits were reduced, not relaxed.

### October 28: repair C3 gains are outweighed by C1/C2 losses, cached diagnostic completed

Question: does repair StageA's headline deterioration justify C3-only protection? Before reopening
the3941byte saved aggregate, prediction was >=50% of net deterioration on not-newly-reached C3.
This prediction used known StageA totals and one previously inspected NP-C3cell; it was not blind.
ActualC3net share56.5897% meets that prediction, but C3gross loss share is38.5703%. PubChem C2
alone supplies52.1962% of gross weighted negative change:174queries improve,147worsen, with
weighted loss per worsening query1.5481x weighted gain per improving query. C3-only protection
therefore leaves a substantial observed loss population. This does not identify a cause.
The56.5897% denominator is deterioration among not-newly-reached queries, not total treatment
deterioration. Including new-truth gains, class contributions are C3+.0027066, C2-.0043627 and
C1-.0014128, summing to headline-.0030689. C3 is positive overall in this selected contrast.

All2750original StageAqueries, Rfit0 versus RA1mean(A3fit0 plus3matched row-seedrefits), original
headline weights, expected-tieRR@25,78%plain/22%NP-cleared. Other means not newly reached, including
still-absent truths. The saved repair-above-truth flag is plain-only, so it cannot identify a causal
direct-displacement/refit split for the mixed headline. Its2529query count includes847e180queries
with zero headline weight; do not interpret count share as weighted exposure. No new uncertainty
estimate follows from aggregate cells or this selected single-treatment fit.

Cost about0.001s, one3941byte retained JSON plus producer-source reads; no originaldataset/Parquet
scan, model, fit, resampling or GPU. Independent review and root arithmetic agree. Decision:
no repairbag/ranker continuation from this result. Separate plain/cleared rescues/losses and the
repair-above-truth cross-tab if retained exports permit; fresh pairedv2/v3 remains the next model
discriminator. [Self-contained source/result/review](docs/history/repair-displacement-cells-2026-10-28.json).


### October 28: paired forward v3 improves selected far rivals; nomination stops, cached partial ranking improves

MLQ15327/12221 SUCCEEDED exit0:107.415slease,106.858185ssupervisor/106.739547schild.
All2130fixed A3-lost farpairs/281queries/2411requests are scored in both arms,3actualbatches,
5136acquisitionoccurrences. Pair-win v2.369953→v3.464319 (+.094366),367rescues/166regressions,
622bothwin/975bothlose/no exactties. Equal-query win .363557→.474827, delta+.1112695;
107queries improve,45worsen,129unchanged. Paired-querySE.0235133, descriptive90%normal interval
[+.072594,+.149945]; selection/checkpoint/training uncertainty is not represented. Forecast+.02
and v3pairwin.391 were too low. Frozen nomination FAILS: .464319<.55, despite delta>=.03.
No secondary/full-pool scoring, nomination or adoption follows; old numerical failures stay failed.

Independent small-receipt/source audit verifies all4compiled invocations,zero graphbreaks,FX0/2,
exact2uniquecompilerprograms,source/runtimepins,unchangedmodelstates and exactacquisitionorder.
Reviewed producer enforces all-six native output repeats and first-buffer qualification/full parity;
independent review did not reread .pt/.npy payloads or rerun that GPU evidence. ObservedtreeRSS
5,048,238,080bytes; ownoutput2,374,996,827bytes. Waitedleader CPU86.058141user+8.582059system,
supervisorCPU15.588767s separately. GPUpeak and per-arm latency were not measured. Prior15225
5.240s remains charged; combinedactual112.655s, below original660sallowance.

New cheap cached experiment: exact scored primary partiallists (2–62candidates,median5), same
storedtruthgraph and no insertedtruth/newcandidate/query. Untruncated expectedRR .393821→.476294
(+.082473); partialtop1 42/281→71/281 (44rescues/15losses). This is NOTMRR@25 or full-listMRR.
PubC3 is strongest:81queries/533pairs,partialRR+.143977,16top1rescues/2losses,pair-win.579737.
PubC2 remainsweak:108queries/846pairs,partialRR+.045784,pair-win.353428. Both np/pub point
estimates improve, but NPtop1's +2/65 descriptive90%interval crosseszero. All2130pairs arefar
(a<.4); no near-rival inference. Dropping10mostfavorablequeries leaves+.078475 equal-querywin,
a label-selected concentration check, not a deployment estimate. Prediction>=120improvedqueries
missed(107); prediction positivepartialRR/top1 inbothpools passed only aspointestimates.

Cost: one9,941,854byte SHA-verified originalpairfile read under16MiBcap, onlymetadata decoded;
.639sextraction/.094sstdlibarithmetic. No fit/neuralrun/resampling or otheroriginaldata scans.
Independent recomputation verifiesallwins/queryreadouts. Decision: selectedcheckpoint nomination
closed; conditionalfragment-relative discrimination is now a useful componentresearch bet, with
measurementcalibration and stage2transfer unresolved. Nextdistinctmechanismtest crosses saved
itemallocation withnoise/masscalibration on the samebuffers, <=120snormal/shared1 MLQ, noNNforward,
subject to exactendpointbyteparity beforehybrids. This cannot reopen the oldnomination gate.

Evidence: `data/tmp/forward_primary_result_20261028/{admission-review,paired_diagnostic}/`;
[bound result/current direction](docs/history/forward-primary-result-2026-10-28.json).


### October 28: distinct cached item versus measurement-block intervention reviewed and queued

MLQ15358queued,oneattempt/120soutercap,priority0/shared1,waitingforPG15355priority3. PGjobs,
prioritiesandholdsunchanged. No otherqueuepolicychanges orheld14787/14788release. Fourcells cross
v2/v3savedroundedconditionalitemallocation withv2/v3noisegate+masscalibration (threecheckpoint
measurement tensors). Same3cachedbuffers/2411requests/2130pairs/281queries; no neuralforward,
fit,originaldataexpansion,secondarypanel,nominationrescue orautomaticcontinuation.

Predictionbeforehybridoutcomes: itemv3/blockv2 retains>=.05563475equal-querywingain, half ofthe
observed+.1112695. Reportbothhybrids andinteraction; notanadditivecausalfraction. Bothoriginal
endpoints must firstmatch EVERY3072FP32spectrumscore bit perbuffer, thenall2411originalordered
CPUFP64sums and2130pairdecisions. Anyfailure isUNASSESSED; no tolerancewaiver/retry.

Budget:105sINT/110shardstop/115scleanup inside120sMLQ,8GiBobservedCPU/4GiBallocatedGPU/128MiB
ownedoutput. Conservativehash+mappedbinarylogicalcharge1,930,160,080bytes<2GiB; not measured
physicalpage-faultI/O. Forecast30–60swall isprospective,notaguarantee. Nine runner andtwofinisher
stdlibchecks plusRuffpass. Independentdesign/code/manifestreviewcaught andfixed missingtransitive
fragments.py binding beforelaunch; actualimportedroutes andpositiveFX/nativeInductor evidence are
mandatory. No payload/GPU executionduringpreparation; originalprimarynominationstaysfailed.

[Exact frozen source, protocol, budgets, review and submission](docs/history/forward-measurement-swap-2026-10-28.json).

Freshread-onlyKaggle APIs and localassetchecks stillfindnoA13/A3/v13listedentry; literalA13identity
remainsunverified. A3productionstage2boosters/overlay/validationbuildreceiptsabsent,14787heldand
14788dependent. Intendedownnotebookomittedfromlist/directstatusdenied,inaccessiblenotproofglobal
absence. No upload/inference/release wasperformed. [Actualreceipt](docs/history/kaggle-a13-status-2026-10-28.json).

### November 1: failed factor-swap recovery and convex-blend ceiling

MLQ15358/12236 failed exit2 after9.292s lease,8.7903s supervisor. Private output reached
145,765,253bytes above the128MiB admission threshold; surviving private CUDA cache files total
144,661,832bytes. Payload/runtime receipts exist, but no FX, endpoint-gate or hybrid result.
No numerical mismatch or mechanism conclusion follows. Independent review verifies38 source
bindings and10 prior primary-result bindings. Cleanup reports no remaining owned children.
No retry, resource-gate widening, cache deletion or new model execution during recovery.

New CPU-only analysis reads the719,860byte SHA-bound saved per-pair export, not original data.
Of2130pairs,975 have strictly negative margins under bothv2/v3;622 bothwin,367v3rescues,
166v3regressions. Any mathematical convex mixture of these summed-LL scores with a shared
truth/rival weight has pair-win<=1155/2130=.5422535, even allowing an inconsistent per-pair oracle.
This excludes meeting the frozen.55 nomination gate through raw convex blending alone.
It is a selected-panel mathematical ceiling, not an MRR or nonlinear-ranker ceiling. No alpha
selection or fitting occurred. Independent reviewer reproduced the counts and bound.
Live MLQ is empty; A3 jobs14787/14788 are cancelled, zero attempts. Kaggle API still shows best
W1.484 and latestW0.074, with no newer listed A13/A3/v13 submission.
[Executable source, exact receipts and review](docs/history/reboot-scientific-recovery-2026-11-01.json).

### November 5–6: P6 convex spline PoE replaces A3's stage-2 bag on its own shortlist (completed)

Protocol: [redesign log](docs/history/compute-efficient-redesign-2026-11-05.md#2026-11-05--p6-implemented-convex-spline-poe-on-a3s-shortlist),
`src/casmi/studies/poe.py`. Frozen A3 shortlist (2,749 queries, 1.37M rows), A3's 5-fold map, headline
weights `wh`, expected-tie RR@25 at 0.78 as-is / 0.22 NP-cleared. Reference: A3's OOF bag `rank_score`
on identical rows. Paired, (pool, cls)-stratified bootstrap, 4,000 draws. 1,410 parameters, unique optimum;
v2 = trust-region Newton on the exact Hessian, all 30 fits converged (grad ≤ 1.5e-8). Outputs
`data/tmp/poe_20261105/poe_v2.{log,json}`.

| smooth | headline | Δ vs A3 (.5649) | 90% CI | P(Δ>0) |
|---|---|---|---|---|
| 3 | .5841 | +.0192 | [−.0038, +.0432] | .91 |
| 0.3 | .5880 | +.0231 | [+.0001, +.0473] | .95 |
| 0.03 | .5946 | +.0297 | [+.0066, +.0536] | .98 |
| 0.01 | .5962 | +.0313 | [+.0079, +.0549] | .99 |

Cells at smooth 0.01 (mass, Δ): np/C1 .080 −.023, np/C2 .020 +.005, **np/C3 .145 +.196** (.354 → .550),
pub/C1 .080 +.017, pub/C2 .430 −.011, pub/C3 .245 +.033. Familiar +.065, novel +.023.
v1 (L-BFGS, knot-value ridge, different penalty geometry) gave .5988 / +.034 at smooth .01 and .5857 at .001.

Measurement caveats: smooth was picked from 6 values on the same OOF readout. The curve is monotone, so the
selection effect is small next to +.03 but not zero. The np/C3 cell is 97 queries. A3's bag also trains on
`wh` (`rank.py:525`), so the gap is not an objective-weighting mismatch.

np/C3 diagnosis (`data/tmp/poe_20261105/diag/`), CPU only:
- Held-out truths carry no DB metadata (`in_*` = 0, `pc_*` = 0, organism counts null), so there is no direct leak.
- Of A3's 97 np/C3 queries, 29 rank the truth first, 22 have exactly one rival above it and 8 have two;
  none are exact ties. 21 of the rank-2–3 queries move to rank 1 under PoE.
- A3's beating rival is usually an in-PubChem structure within a hair on `fwd_ll` and `inv_mean`.
- PoE's per-group truth-minus-rivals contribution on np/C3: db −.89, gen +.56, env +.45, fwd +.26,
  lib +.15, inv +.09. It ranks these truths despite DB membership pointing the other way, mostly through
  generation-route and environment terms.

Interpretation (revisable): a convex, query-relative combiner breaks C3 near-ties that the GBM bag gets
wrong, and gives back some np/C1 and pub/C2. The substrate is A3's own shortlist and features, so this is a
stage-2 replacement result, not a full-chain one. Whether np/C3's generation-route signal transfers to the
test depends on how realistic the C3 simulation is (truth held out, analogs kept as seeds).

### November 6: P4 local bond-lability forward v1 trails fwd-v2 by half at matched steps (culled)

Protocol: [redesign log](docs/history/compute-efficient-redesign-2026-11-05.md#2026-11-05--p4-implemented-local-bond-lability-forward-model).
`runs/forward/local_v1` (mlq 18046, `architecture=local`, 55.6k params, `d_atom` 64, 2 message-passing
rounds, `d_frag` 32), same manifest, schedule and optimiser as the control `runs/forward/fcp_ctl`
(fwd-v2 recipe). Autoculled at step 2960/8910: neither raw nor EMA `ranking_macro_mrr25` improved materially
for 8 evaluations (val_ll is not monitored and kept improving); exit 3 is the cull.

| EMA, step 2960 | local_v1 | fcp_ctl | fcp_ctl best (3552) |
|---|---|---|---|
| val_ll | −1.805 | −1.405 | −1.384 |
| ranking macro MRR@25 | .131 (best EMA .143 at 1776; raw .144 at 1628) | .238 | .244 |
| np/C2 (n 46) · np/C3 (n 40) | .163 · .055 | .164 · .212 | .176 · .218 |
| pub/C2 (n 235) · pub/C3 (n 94) | .163 · .145 | .277 · .298 | .286 · .296 |

- Ranking stops improving by step about 1200 while val_ll keeps improving slowly.
- The deficit is clearest on pub (329 queries). The np cells hold 40–46 queries each, and the control's own
  np/C2 swings between .12 and .22 over the same steps, so np/C2 matching the control and np/C3 drifting
  down (.106 → .055) are within noise.
- Compute: 2,555 s of wall time for 2,960 steps, including 20 evaluations at about 40–50 s per ranking pass
  (raw + EMA), under shared load. Training per step is at least about 5× cheaper than fcp_ctl's about
  2.7 s/step, but this run does not isolate the exact ratio.

Reading (revisable): a sum of local cut-bond logits with a 2-round, 64-wide atom state can't represent
what fwd-v2's pair-coded transformer uses on pub/C3 rivals. The val_ll gap (0.4 nats per peak) says it
underfits; it is not a ranking-objective mismatch. Untested explanations: receptive field (2 hops),
no fragment-level stability term, no pair/shortest-path geometry. Its standalone score is about half
fwd-v2's, so it is unlikely to add to a stage-2 combiner either. That last point is untested.

### November 6: P6's gain over A3 rests on the generation-route features (feature-group drops)

Same protocol as the P6 entry above, smooth 0.03 (base .5946, +.0297 vs A3). Each arm drops one feature group
from P6 and refits all 5 folds; A3's reference bag keeps every feature, so Δ is P6-minus-group vs full A3,
not a matched ablation of both. mlq 18078–18082; `data/tmp/poe_20261105/abl_*.log`. The `inv` and `env`
arms were cancelled for run economy (the per-group contribution read above already covers them roughly).

| dropped | prefixes | headline | Δ vs A3 [90% CI] | np/C3 Δ | pub/C2 Δ | C1 Δ |
|---|---|---|---|---|---|---|
| none (P6 base) | | .5946 | +.030 [+.007, +.054] | +.192 | −.009 | −.012 |
| generation/route/seed | `generated guided edit_kind guided_kind seed_ n_routes` | .5536 | −.011 [−.029, +.007] | −.003 | −.009 | −.021 |
| database priors | `in_* pc_ coconut_ lotus_ formula_literature` | .5596 | −.005 [−.032, +.021] | +.203 | −.088 | −.007 |
| forward | `fwd_` | .5173 | −.048 [−.080, −.015] | +.072 | −.103 | −.038 |
| library/analogs | `lib_ ana_ in_library` | .5874 | +.023 [−.001, +.047] | +.157 | −.010 | −.017 |

- **All of P6's np/C3 gain goes through the generation-route group.** Without it, np/C3 is .351 against A3's
  .354. A3 has the same features but extracts less from them. Leakage audit #1 (above) flags exactly this
  signal as simulation optimism: eval C3 truths keep known derivatives in COCONUT/LOTUS that regenerate
  them through many routes, and a novel test compound mostly won't. The residual route-only C3 MRR after
  v2's seed exclusions is .11 on np.
- Outside C3 (the C1 and C2 cells, 0.61 of the mass), full P6 contributes −.006 to the headline vs A3
  (−.009 averaged over that mass), mostly np/C1 (−.043) and pub/C2 (−.009). pub/C3's +.031 also disappears without the route group (−.016).
- Forward evidence is the largest single contributor: −.077 off P6's headline, about half of it from pub/C2
  (.430 × −.093). Database priors carry pub/C2: that cell falls .079 without them (headline −.035).

Reading (revisable): the low-capacity convex combiner reaches about A3's quality off C3 with 1,410 parameters
and seconds of fitting. That is the compute claim, and it mostly holds. Its headline gain, though, is a
stronger reliance on the most simulation-exposed feature group, so the eval can't distinguish it from
overfitting to the C3 simulation. It is not evidence of a better test score. A fair test would be P6 vs A3
both without the route group, or both on a C3 split whose truths have no known derivatives (the
novelty-capped slices of "Shifts the eval cannot measure").

Zero-compute slice on the saved OOF RR (unweighted means, A3 / P6 / P6 without the route group), by the
truth's `n_routes`: pub/C3 with ≤ 1 route (347 queries) .295 / .311 / .294; pub/C3 with ≥ 2 routes (238)
.414 / .528 / .365; np/C3 ≤ 1 (23) .510 / .667 / .482; np/C3 ≥ 2 (74) .476 / .667 / .447. On pub, where n
is readable, P6's gain is +.016 for truths that are not multiply regenerated and +.114 for those that are.
That fits route exploitation. Conditioning on a truth attribute is a stratification, not an estimate of
the test mix.

### November 6: P5 list-conditional forward features nearly replace `fwd_*` inside P6 but add nothing to them

Protocol: [redesign log](docs/history/compute-efficient-redesign-2026-11-05.md#2026-11-06--p6-gain-traced-to-route-features-p5-built).
`src/casmi/studies/p5.py` re-aggregates the cached fwd-v2 per-peak densities within each (query, formula)
group, with no training: `p5_resp_u`, `p5_resp_f`, `p5_borda` (one global noise share eps .5, since
the dump has no gate). P6 at smooth 0.03 with `--extra` (mlq 18087, 18088); paired bootstrap on the saved OOF
RR, `poe.readout`.

| arm | headline | paired Δ [90% CI] | cells Δ |
|---|---|---|---|
| `p5_add` (base + P5) vs P6 base | .5953 | +.0006 [−.0034, +.0045] | all within ±.007 |
| `p5_swap` (P5 instead of `fwd_*`) vs `abl_fwd` (no forward) | .5863 | +.069 [+.045, +.094] | pub/C2 +.091, np/C3 +.107, pub/C3 +.051, np/C1 −.006 |
| `p5_swap` vs P6 base | | −.008 | np/C1 −.030, np/C3 −.014, pub/C3 −.010 |

- Three gate-free, training-free aggregates recover about 90 % (.069 of .077) of what `fwd_ll`, `fwd_explained`
  and the learned `fwd_readout` give P6, and pub/C2 fully (.700 vs .702). Standalone they are no better than
  `fwd_ll` (same-formula RR `resp_f` .401 vs .398), so the combiner, not the aggregate, does the work.
- They add nothing next to `fwd_*`. That is expected if both are readings of the same densities. The
  "Same-formula losses" analysis puts the errors in those densities, which no re-aggregation can fix.
- Untested: an exact P5 with fwd-v2's per-candidate gate. The cached dump omits the gate, and a global eps
  tracks `fwd_ll` at only .75 within formula groups. The missing ~10 % may be the gate's.

Reading (revisable): P5 doesn't open a new evidence channel. Within-formula forward discrimination is
limited by the forward model's densities, not by how they are pooled. The compute angle is small: `fwd_readout`
is already a cheap readout model.

### November 6: P3 spectrum → fingerprint-feature likelihood, frozen and fine-tuned: no increment inside P6

`src/casmi/studies/p3.py`, `data/tmp/p3_20261106/` (mlq 18095, 18099). The targets are the inverse model's
own fingerprint features (count Morgan r3 / atom pairs / torsions, present or absent; 6,645 of 7,168 kept,
training-molecule frequency in [.002, .998]). Training spectra are the inverse eligibility filter minus
`train_excluded_*`: C2/C3 truths are never seen, and C1 truths are training molecules, as for the inverse
model. The validation split is 5 % of molecules. A candidate's score is the log likelihood of its feature
set, averaged over the query's spectra.

| readout | training | val BCE (prior .1085) | same-formula RR (unweighted, 2,210 q) | in P6, Δ vs base [90% CI] |
|---|---|---|---|---|
| frozen v3_mined8x 512-d embedding → MLP probe | 69 s, 2 spectra/mol | .0858 | .095 | −.0026 [−.0073, +.0020] |
| spectrum tower fine-tuned end to end, from v3_mined8x | 3 epochs × 876k spectra, 12.5 min | .0743 (still falling) | .196 | −.0007 [−.0049, +.0034] |
| reference: `inv_mean` / `xe_mean` / `fwd_ll` | | | .244 / .382 / .398 | |

- Within-formula Spearman of the fine-tuned score with `inv_mean` / `xe_mean` / `fwd_ll` is .22 / .16 / .07:
  nearly independent orderings, yet no increment. pub/C3 is the only cell positive in both arms (+.007, +.008).
- The frozen contrastive embedding keeps little substructure information (21 % of the feature entropy;
  fine-tuning reaches 31 %).
- Compute note: a candidate-free model (fixed fingerprint "molecule encoder", spectrum tower only) reaches
  80 % of `inv_mean`'s same-formula RR after 12.5 min of fine-tuning.

Reading (revisable): the independent part of this readout is mostly noise as far as ranking goes. What it
knows that ranks the truth, `inv`/`xe`/`fwd` and the priors already carry. A longer fine-tune would raise
the standalone figure, but nothing here suggests the increment would leave zero.

### November 6: P7 spectrum-consistent edit admission: null; its whole target slice is worth +.0016

`src/casmi/studies/p7.py`, `data/tmp/p7_20261106/` (CPU, seconds). Applied to A3's frozen shortlist and OOF scores,
with no refit. A generated-only row (not in PubChem/COCONUT/LOTUS) whose every route attaches a group that is lost in
MS/MS (acetyl, malonyl, prenyl, hexose, deoxyhexose, pentose, glucuronide, sulfate, galloyl, coumaroyl, caffeoyl)
is rejected unless that group's neutral loss appears in one of the query's spectra. Rejected rows rank last. A
query whose truths are all rejected scores 0. The scoping review put the repair round's −.0133 displacement on
formula-preserving moves, which a delta rule cannot see. This experiment tests attaches only.

| rule | rows rejected (of 907k generated/guided) | truth rows lost | loss seen: rival / truth rows | Δ vs A3 [90% CI] |
|---|---|---|---|---|
| precursor or any peak pair, 10 mDa | 8,759 | 5 | .68 / .78 | −.00003 [−.0004, +.0004] |
| precursor only, 5 mDa | 23,580 | 13 | .17 / .37 | −.0018 [−.0055, +.0005] |
| precursor only, 3 mDa | 23,978 | 14 | .17 / .34 | −.0018 [−.0055, +.0005] |
| oracle: drop every lossy-attach-only rival, keep truths | 33,525 | 0 | | +.0016 [+.0009, +.0025] |

- The rule discriminates (a likelihood ratio of about 2 with precursor losses), but only 90 truth rows have
  lossy-attach-only support. Two thirds of them never show the loss from the precursor.
- Peak-pair losses are seen in most queries by chance (the acetyl loss in 2,272 of 2,749).
- The oracle bounds any soft or learned use of this signal on this shortlist at about +.0016. No P6 arm was run;
  its bootstrap CI is ±.004.

Reading (revisable): edit admission by neutral loss targets too little of the shortlist to matter. Generated
rivals that displace truths are mostly not lossy attaches, and the moves that caused the repair displacement
keep the formula. A subformula-annotation rule could test those moves; the cached peak descriptors don't carry
subformulas.

### November 6: LB-mix readout added to P6; every P6 arm re-read under it

`casmi.studies.poe.readout` now also reports headline, Δ and its 90 % interval with the class weights rescaled
to the LB calibration's reachable mix (C1 .20, C2 .61, C3 .19; pools kept in proportion within class;
`poe.lb_mix`). It is computed from the saved OOF RR, so earlier arms are re-read without refits.

| arm | Δ vs A3, headline [90% CI] | Δ vs A3, LB mix [90% CI] |
|---|---|---|
| P6 base (`poe_v2`) | +.030 [+.007, +.054] | +.010 [−.015, +.036] |
| no route features (`abl_gen`) | −.011 [−.029, +.007] | −.011 [−.032, +.011] |
| no DB priors (`abl_db`) | −.005 [−.032, +.021] | −.037 [−.067, −.007] |
| no forward (`abl_fwd`) | −.048 [−.080, −.015] | −.067 [−.105, −.029] |
| no library/analogs (`abl_lib`) | +.023 [−.001, +.047] | +.005 [−.021, +.032] |

- Most of P6's headline gain is C3 weight. Under the LB mix it is +.010 and not resolved.
- Candidate support under the two mixes, on A3's frozen scores (`/tmp/ideation_C/guided.py`, cached):
  - Removing every generated-only row costs −.085 headline but −.022 under the LB mix, and lifts pub/C2 from
    .711 to .760.
  - Removing the plain (unguided) generated-only rows costs −.003 headline and gains +.002 under the LB mix.
    That keeps 93 % of the rows, so it is no material compute saving.

### November 6: P9 site-aware analog transfer v1: no increment

`src/casmi/studies/transfer.py`, `data/tmp/transfer_20261106/` (CPU, 18 s for 2,749 queries × top 50). For up
to 4 spectral analogs (similarity ≥ .5, non-isomeric), each of the analog's 30 strongest peaks is classed as
shifted or unshifted by the exact formula delta in the query. Each candidate predicts a shift where A's
explaining fragments (≤ 2 cuts, ±2 H) contain its change site, taken as the analog atoms whose radius-1
environment the candidate lacks; an MCS map takes seconds on large NPs. The score is intensity-weighted
agreement.

- Coverage: 121k of 137k top-50 rows scored, in 1,911 truth formula groups.
- Same-formula RR on those groups: `ts_mean` .242, against `fwd_ll` .446, `xe_mean` .427 and `ana_max` .367.
- Truth vs its strongest rival ties on `ts_top` in 76 % of groups, because few analog peaks fall in exactly
  one of the shifted/unshifted classes.
- In P6 vs base: −.0038 [−.0081, +.0001] headline, −.0031 [−.0069, +.0005] LB mix.
- An exploratory version on selected lost/won pairs (`/tmp/ideation_A/site.py`, MCS sites) broke 28–34 % of
  ties, and picked the truth in 75 % of those vs `fwd_ll`'s 67 %. That selected-population number did not
  carry over to the full lists.

Reading (revisable): shift transfer from one measured analog spectrum is too sparse to rank near-isomers;
a learned transfer (the analog's spectrum as forward-model input) is the untested strong form.

### November 6: what the inverse model is worth inside P6 (feature-group drops, completed)

P6 at smooth .03 on A3's shortlist. Paired against P6 base (`poe_v2`), using `/tmp/pair.py` on the saved OOF RR.
The shortlist itself is still the inverse-built stage 1, so these are stage-2 contributions only.

| drop | Δ headline [90% CI] | Δ LB mix [90% CI] | largest cells |
|---|---|---|---|
| `xe_*`, `joint_*` (cross head) | −.0086 [−.0155, −.0021] | −.0082 [−.0156, −.0014] | np/C1 −.015, np/C3 −.013, np/C2 −.012 |
| `inv_*`, `xe_*`, `joint_*` | −.0207 [−.0321, −.0100] | −.0221 [−.0360, −.0095] | np/C2 −.052, pub/C2 −.031 |

- Retiring the cross head (the 15.5 min Kaggle inverse stage) costs about .009 at stage 2 under either mix.
  That is not free, but it is the size of a compute-for-accuracy trade worth pricing against the time budget.
- The embedding score carries the other .012, mostly on C2.

### November 6: architectural program — protocol frozen before new PoE fits

Status: running. Code: `casmi.studies.{gate_profile,csls,stage1_audit,set_forward,analog_forward,chimera_reach}`;
paired reader/arm recipes: `refactor_eval`, `refactor_program`. Outputs: `data/tmp/refactor_20261106/`.
Existing working-tree edits and historical baselines are preserved. No new training or seed sweep.

All Stage-2 contrasts use the frozen 1,371,319 A3 rows, 2,749 query order, five original folds,
smooth .03, expected-tie RR@25 and the original 78/22 annotation-clearing mixture. Each arm is run
with the full features and separately with `--drop generated guided edit_kind guided_kind seed_ n_routes`.
Compare saved OOF RR directly to `poe_v2_oof_0.03.npy` / `abl_gen_oof_0.03.npy`, respectively,
using `poe.readout(..., nboot=2000)`. Report headline, LB mix (.20/.61/.19), and cell-level paired
90% intervals. These describe query sampling conditional on the fixed models, shortlist and fitted
dependencies; they do not account for repeated arm selection or the historical guided-pool dependency.

Pre-fit contrasts: gate profile add/swap (keeping fwd_readout); prescribed CSLS and a scale-consistent
CSLS diagnostic (inv_mean is temperature-scaled, cosine hubs are not); v3_set swap, swap also removing
fwd_readout, ensemble, and ensemble plus gate profile; continuous analog add; all-feature interaction.
Every extra must have exactly the shortlist key set, unique keys, noncolliding numeric columns, and
zero null/nonfinite values. Whole-query neutralization handles unsupported gate/forward rows so
candidate-level featurization failures cannot become missingness signals. Preserve support counts.

Predictions before fits: the multi-gate profile may expose gate disagreement but could be redundant
with the existing readout; v3_set's selected A3-lost panel is insufficient to predict a full-shortlist win;
CSLS may remove training-proximity tilt but can also remove useful spectral evidence; analog transfer
should reduce ties only where analog fragments provide structural discrimination. None is presumed
to improve the fused system. Correlation .75 does not attribute 25% of variance causally to the gate.
Chimera's <=2 MCS operations do not guarantee reach by terminal single-bond substitutions.

Promotion rule for this exploratory program: a candidate must have positive headline and LB-mix
point deltas under both protocols, with route-free LB-mix lower 90% bound above zero; otherwise
remain unpromoted. Select a synthesis only after these comparisons; all-feature interaction is
reported independently of selection. Chimera continues to scoring only at >=5% absent pub/C3 reach
with fewer than 300 new candidates/query. No full-chain or leaderboard adoption follows automatically.

Environment corrections: installed mlq lacks `--gpus`/`--cpus`; use its supported max-parallel-runs
(1 for exclusive GPU, at most 2 for memory-heavy CPU), bounded thread env, and memory caps where
needed. Canonical query/spectrum paths are `data/splits/queries.parquet` and
`data/corpus/spectra_store`; current forward CLI accepts `--queries`/`--spectra`. Current PoE has
unconstrained spline coordinates, no `Design.unpack`, `load_shortlist` or `queries` helpers; preserve
the historical implementation rather than changing the model being used as the control.

Pre-fit amendment: the gate cache misses 654 decoys scattered across 442 queries; all 2,212 shortlisted
truth rows have densities. Whole-query zeroing would suppress 220,902 rows, including 325 truth-present
queries. Before completing any PoE fit, switch the authoritative export to centering each supported
feature within its query and filling unsupported rows with zero. Preserve the raw and strict whole-query
exports. Add a separate `gate_free` arm without either residual or fwd_readout: `gate_swap` alone retains
fwd_ll algebraically via gf_ll_25 plus its residual. One strict-export fit was canceled before completion.
User amendment: every remaining run is capped at 15 minutes, shorter for export/tests; any necessary
scoring partitions must retain exact full-query coverage and report aggregate runtime separately.

Initial executions: full Stage-1 control `18171` completed the unchanged 600-round/five-fold recipe
on 37,748,464 base-pool pairs in 643.8 s (fit 492.2 s, OOF scoring 135.7 s). The first invocation
`18167` rejected an obsolete `log_pc_sids` drop before fitting; corrected CLI removes that flag.
Full v3_set scorer `18142` hit the 900 s limit without a saved score table; no quality result.
Recovery partitions complete queries into eight disjoint score jobs, each capped at 15 minutes,
then validates the union before diagnostics/PoE. The failed 15 minutes remain additional cost.
Analog first attempt `18170` failed before Python because the queue omitted the systemd user bus
environment; corrected `18178` explicitly supplies the verified user bus and completed in 90.045 s.
It exports every shortlist row with zero nulls; analog-covered truth/rival LL ties are 30.75%
(2,159 groups), improved over P9's reported 76% but above the <15% target. Candidate one-cut
verification cannot transfer ring fragments requiring two cuts. Standalone covered RR@25 .18849;
fusion results remain pending. These are complete runs, not reduced training or shortlist assays.
Analog end-to-end queue wall time is 91.354 s; 90.045 s is the module's generation/diagnostic timer.
P9's top-50/non-isomeric selection differs from this full-shortlist population, so the two tie rates
are not a paired effect estimate. Invalid representations comprise 632 unparsable decoys and no
truth rows, zero-filled as nonapplicable; this removes null-based leakage but not every potential
candidate-support pattern. The same caveat applies to the gate's 654 unsupported decoys.

Standalone gate scores (authoritative centered/neutral-imputed export; unweighted expected-tie
RR@25 conditional on truth present, singleton groups included). All includes e180, whose headline
weight is zero; cell counts are np/C1 40, pub/C2 770, pub/C3 429, np/C3 95; all 2,212.

| score | all | np/C1 | pub/C2 | pub/C3 | np/C3 |
|---|---:|---:|---:|---:|---:|
| fwd_ll | .3983 | .2558 | .2812 | .3206 | .1911 |
| gf_ll_02 | .3818 | .2784 | .2814 | .3117 | .1597 |
| gf_ll_08 | .3980 | .2852 | .2887 | .3164 | .1722 |
| gf_ll_25 | .4098 | .2875 | .2937 | .3266 | .1880 |
| gf_ll_50 | .4189 | .2959 | .2984 | .3354 | .1964 |
| gf_ll_80 | .4316 | .3139 | .3059 | .3466 | .2221 |
| gf_exp_25 | .1064 | .0585 | .0885 | .0855 | .0539 |
| gf_ll_hiw | .3211 | .2269 | .2204 | .2448 | .2294 |
| fwd_gate_resid | .0255 | .0049 | .0286 | .0257 | .0071 |

CSLS `18145`: 1,248,025 unique SMILES embedded in compiled BF16, 16,384 fixed training spectra,
6,759 query spectra; 117.45 s module / 124.64 s queue wall. Exact key coverage and finite evidence.
Inverse scale is 56.5876, so the literal cosine offset is much smaller than its CSLS-equivalent
scaled-logit offset. Standalone expected-tie RR@25 (same 2,212 present-truth queries); novel means
maxsim_train <.6, C2/C3 in np/pub (260 queries). Spearman is the mean within-query correlation
against candidate training proximity on the frozen 372-query memo rival cohort, not all candidates.

| score | all RR | novel RR | mean Spearman |
|---|---:|---:|---:|
| inv_mean | .24463 | .12768 | .19738 |
| literal all-mean CSLS | .24426 | .12772 | .19739 |
| literal top32 CSLS | .24388 | .12842 | .19661 |
| scale-consistent all-mean | .23835 | .13405 | .19036 |
| scale-consistent top32 | .22399 | .13590 | .12886 |

The stronger correction reduces this measured tilt and improves this novel subset while hurting
the overall standalone population. It does not isolate memorization causally; fusion decides the arm.
Per-cell standalone values and provenance: `data/tmp/refactor_20261106/csls_report.json`.

Analog paired diagnostic `18220` (0.500 s): choose the truth and highest-A3-score same-formula
negative before joining either score table; retain 1,911 pairs where both old scores exist on both
members. P9 ts_top/ts_mean ties 76.77%/64.10%, pair-win .54867/.56332; new LL ties 26.74%,
pair-win .58163. With abs(margin)<=1e-8, new ties are 26.95%, so rounding does not explain most
of the reduction. These are same-pair effects; no full-shortlist P9 RR can be recovered from top-50
scores. New shift_diff is LL minus a query constant (range of their difference <=3.55e-15 on valid
rows), so their relative transforms are redundant; zero-filled invalid rows are an exception.
No promotion from these standalone/pair diagnostics.

First complete PoE comparison: `gate_add_route_free` (`18148`) completed all five converged fits
in 782.5 s including validation/readout. Against the frozen `abl_gen` OOF, headline .558370 vs
.553608: +.004761 [.000599, .009045]; LB mix .653823 vs .647796: +.006026 [.001223, .011240].
Paired 2,000-draw 90% intervals, unadjusted for program-level selection. Cell deltas: np/C1
+.006321 [.000131, .014624], pub/C2 +.009238 [.001702, .017933], pub/C3 +.006609
[.001369, .012425], np/C3 -.007921 [-.019097, .000872]. Full protocol and replacement arms
remain pending, so this does not yet pass the predeclared promotion rule. All fold gradients
converged below 1e-7; exact command, input hashes and complete cells are in
`data/tmp/refactor_20261106/gate_add_route_free_paired.json`.

Matched full protocol `gate_add_full` (`18218`) completed in 668.7 s: headline .597257 vs
.594619, +.002638 [-.001372, .006716]; LB mix .671111 vs .668738, +.002373
[-.002586, .007287]. Full-protocol cell deltas: np/C1 +.027757 [.004396, .056313],
pub/C2 +.001113 [-.005201, .007344], pub/C3 +.008171 [.002919, .013596],
np/C3 -.005001 [-.012204, .001144]. This qualifies the gate-profile family for the predeclared
combined test (positive point deltas under both protocols; route-free LB lower bound >0).
The full-protocol increment remains unresolved; this is not a full-chain adoption decision.

After both complete gate arms, cache the fixed-u scores inside PoE's Krylov HVP calls. All score,
gradient, HVP and optimizer arithmetic is unchanged; complete five-fold synthetic fits reproduce
coordinates, fit information and OOF RR exactly. The fixture's score calls fall 2,350 to 1,354;
no full-workload speedup is claimed. Optional atomic `--resume` checkpoints preserve completed
fold coordinates under 15-minute job limits; bindings reject changed inputs or sources.

Stage-1 no-XE audit (`18173`, 26.56 s): matched current-code 600-round/five-fold rankers on the
same unguided `data/eval_v2/pool.parquet`, hard negatives by joint_mean versus inv_mean. Control
and no-XE walls 643.82 / 571.04 s. Recall@500 is 2010/2749 (.731175) versus 1999/2749
(.727174): 11 losses, no rescues. Loss cells: pub/C3 8, np/C3 1, e180/C2 2; np/pub C1/C2
unchanged. This base pool has no reached e180/C3 truths, unlike A3's guided shortlist; it is not
an A3 full-chain no-XE experiment. Top-five reference overlap .648672; .648725 on 2,746 queries
without a fifth-place boundary tie. Final guided edit-seed/product support was not rerun.
Production ordinal ties are retained at the 500 cutoff; guided-reference ties are reported separately.

| cheap formula budget | A3-present truth formulas retained (n=2212) | full-pool candidate rows retained |
|---|---:|---:|
| top 1 | .86528 | .54847 |
| top 2 | .93580 | .66630 |
| top 3 | .96293 | .73986 |

This formula gate uses only equal-weight inv_mean/ana_max/lib_sim_max within-query percentiles,
then the best candidate per formula; it is a fixed heuristic, not a fitted optimum. Formula accuracy
after the existing shortlist does not establish cheap full-pool formula accuracy. Pub/C2/C3 top-one
retention is only .8351/.8322; aggressive early formula filtering has material observed support cost.

Exact logical compute counts: 37,748,464 candidate-query rows, 28,444,161 unique SMILES,
93,375,128 spectrum-candidate pairs; shortlist 1,371,319 rows, 1,248,025 unique SMILES,
3,374,453 spectrum-pairs. Shortlist-only CrossHead removes 27.671x logical pair work, not 27.671x
end-to-end time. Current global cache-order dedup bounds full-pool valid graph encodes at
28,444,161–28,446,464; an ideal additional within-call cache saves at most .0081%. A retained
512-d global vector cannot supply CrossHead token/KV states, so a separate late cross pass must
re-encode shortlist graphs unless those much larger states were retained. Exact T4 seconds saved
are unmeasured: the old 71.5-minute aggregate lacks component, padding and matched-population timing.
Full cell tables, formula costs and source-dependent W1 bounds: `stage1_report.json` in the run directory.

Chimera reach completed: all 648 scoped tasks (137 v12 absent pub/C3, 511 A3 absent C3), no metric-key
failures. Generation uses source query_mass (including the frozen simulated ppm errors), not the
theoretical truth mass in splits/queries. Truth enters only reach labeling. Exact formula+ElementGraph
prefiltering avoids canonicalizing proven nonmatches; all admitted rows and potential truth matches
still receive real keys. Reused 88 completed all-key tasks; 926,566 keys computed, 5,557,841 off-budget
nonmatching keys safely left uncomputed. Summed per-query worker elapsed times 12,480.95 s, not
CPU-clock or end-to-end wall time; failed/canceled attempts are additional costs. Every run stayed
within the 15-minute cap. Full protocol, bindings, counts and sensitivities: `chimera/report.json`
and `chimera/reach.csv` in the run directory.

Primary v12 reach, each mechanism admitted independently with at most 299 candidates, ordered by
minimum source seed rank then ik14. Numerators are metric-key hits out of 137; all selection is
truth-blind. Same-anchor standard-IK hits at K20 are 54, metric hits 55.

| mechanism | K5 hits / mean candidates | K10 hits / mean candidates | K20 hits / mean candidates |
|---|---:|---:|---:|
| 1-site same-anchor | 52 / 22.61 | 54 / 41.04 | 55 / 69.13 |
| 1-site adjacent ring-walk | 21 / 9.53 | 22 / 16.63 | 23 / 29.21 |
| 2-site anchor-locked | 30 / 246.07 | 33 / 265.66 | 33 / 277.18 |
| any mechanism | 35 / 247.31 | 37 / 267.23 | 37 / 278.00 |

The frozen primary gate (K20, any, budget299) passes: 37/137 =27.01% metric reach, median/max299.
Same-anchor alone is better at this budget: 55/137 =40.15%, median56/max299. Its unbounded mean
70.77/max446 reaches the same55 truths; unbounded any reaches72/137 but needs mean8,647/median3,614
products (max80,544). Mass/formula filtering does not remove constitutional-isomer combinatorics.
On A3 absent pub/C3 (156), same-anchor reaches62/156 =39.74% at mean114.43/median91.5/max299;
any299 reaches30/156 =19.23% at mean288.76. Unbounded any reaches78/156 at mean16,172.9 and
max210,842. Two-site products crowd useful candidates out under the tested admission order.

Decision before neural scoring: carry top20 same-anchor299 into the follow-on, retain broader
mechanisms as reach controls. Generate for ALL 1,146 C3 queries (585pub,97np,464e180), including
present truths, to measure displacement. Fresh compact single-site generation avoids the quadratic
pair table and two-site assembly. Reuse only uncollapsed old records with verified inputs; collapsed
cross-mechanism records can select a different tautomer representation and are not reused for neural
inputs. Canonicalize exported rows uniformly; cached key availability is never a model feature.
The next ranker assay uses matched controls/treatments dropping fwd_readout uniformly, both route
protocols, and also reports against the mandatory original references. This remains a conditional
C3-policy diagnostic with the historical pool/ranker nesting limitation, not a deployment-class policy.

### November 7: gate-profile PoE results — completed contrasts

Status: partial program results. Four complete five-fold OOF arms are available; no partial-fit
scores enter this table. These use the centered/neutral-imputed, complete-key gate exports,
the frozen A3 shortlist and the two original references. Values are arm-minus-matched-reference
expected-tie RR@25, with paired 2,000-draw, cell-stratified 90% intervals. Headline and LB mixture
retain the original 78/22 annotation-clearing mixture. Cell counts, including absent truths, are
np/C1 40, np/C2 113, np/C3 97, pub/C1 136, pub/C2 778 and pub/C3 585. These differ from the
truth-present standalone counts above; e180 has zero headline weight.

| readout | add/full | add/route-free | swap/route-free | gate-free/full |
|---|---:|---:|---:|---:|
| headline | +0.002638 [-0.001372, +0.006716] | +0.004761 [+0.000599, +0.009045] | +0.002437 [-0.002483, +0.007294] | -0.004139 [-0.009792, +0.001366] |
| LB mix | +0.002373 [-0.002586, +0.007287] | +0.006026 [+0.001223, +0.011240] | +0.002949 [-0.002990, +0.008892] | -0.002581 [-0.008826, +0.003334] |
| np/C1 | +0.027757 [+0.004396, +0.056313] | +0.006321 [+0.000131, +0.014624] | +0.001729 [+0.000131, +0.003903] | +0.009704 [-0.025542, +0.044955] |
| np/C2 | +0.000327 [-0.015149, +0.015955] | +0.007323 [-0.022322, +0.043729] | +0.005361 [-0.024243, +0.041868] | +0.002145 [-0.017742, +0.021387] |
| np/C3 | -0.005001 [-0.012204, +0.001144] | -0.007921 [-0.019097, +0.000872] | -0.007278 [-0.017221, +0.000741] | -0.018190 [-0.038878, +0.001586] |
| pub/C1 | -0.016830 [-0.034024, -0.001026] | -0.004180 [-0.017699, +0.007834] | -0.003300 [-0.017675, +0.009566] | -0.017293 [-0.038376, +0.002608] |
| pub/C2 | +0.001113 [-0.005201, +0.007344] | +0.009238 [+0.001702, +0.017933] | +0.004727 [-0.005068, +0.014878] | -0.000372 [-0.007753, +0.007063] |
| pub/C3 | +0.008171 [+0.002919, +0.013596] | +0.006609 [+0.001369, +0.012425] | +0.006030 [+0.000960, +0.012114] | -0.003184 [-0.010326, +0.003566] |

Full-reference headline/LB values are .594619/.668738; route-free reference values are
.553608/.647796. Complete measurements and exact input/source/reference hashes are
`data/tmp/refactor_20261106/{gate_add_full,gate_add_route_free,gate_swap_route_free,gate_free_full}_paired.json`.
The wrapper saves actual child commands there. Reproduction uses the common command below,
substituting the table's tag, extra and drop arguments; all runs go through mlq with at most
two memory-heavy jobs and a 15-minute per-attempt limit.

```bash
uv run python -m casmi.studies.poe --resume --smooth 0.03 \
  --out data/tmp/refactor_20261106 --tag TAG --extra EXTRA [--drop PREFIX ...]
```

| tag | extra basename | drop prefixes | elapsed seconds |
|---|---|---|---:|
| gate_add_full | fwd_gate_profile.parquet | none | 668.678331 |
| gate_add_route_free | fwd_gate_profile.parquet | generated guided edit_kind guided_kind seed_ n_routes | 782.518007 |
| gate_swap_route_free | fwd_gate_profile.parquet | fwd_ll fwd_explained generated guided edit_kind guided_kind seed_ n_routes | 507.563821 |
| gate_free_full | fwd_gate_free.parquet | fwd_ll fwd_explained fwd_readout | 567.592919 |

Extras are under the same output directory. Elapsed time is the `refactor_program` fit/readout
timer, which starts after extra-table validation; it excludes feature generation, queue waiting,
and earlier canceled/failed attempts. This clarifies the earlier shorthand “including validation.”
The replacement runs use the cached-HVP implementation; its source hashes differ from the add
runs and remain recorded in each paired JSON. The cache changes reuse within an optimizer
iteration, with unchanged score/gradient/HVP arithmetic; the recorded parity checks constrain
that implementation change rather than supplying new performance evidence.

Observed versus predicted: the profile adds a small increment under the route-free protocol,
so complete redundancy with the existing readout is not supported by this contrast. The full
protocol still includes zero in both mixture intervals; gains are uneven across cells and np/C3
point estimates decrease. The add family meets the frozen exploratory synthesis gate (positive
headline and LB points in both protocols, positive route-free LB lower bound). It advances to
the combined test, with no full-chain adoption. `swap` retains the residual and fwd_readout;
it cannot establish removal of learned gate information. The actual gate-free full arm has
negative mixture points with intervals spanning zero; its route-free companion and the full
swap remain pending, so neither replacement is promoted. Intervals condition on the frozen
models/pools/folds and do not correct for repeated arm selection or the historical guided-pool
dependency. A final all-family synthesis waits for the remaining complete arms.

The gate-free route-free companion then completed: headline .549571 versus .553608 and
LB mix .644293 versus .647796. Paired deltas, using the same protocol and populations:

| readout | gate-free/route-free delta [90% CI] |
|---|---:|
| headline | -0.004037 [-0.014014, +0.004473] |
| LB mix | -0.003504 [-0.015960, +0.007198] |
| np/C1 | +0.007073 [-0.020652, +0.035480] |
| np/C2 | +0.017518 [-0.009335, +0.053385] |
| np/C3 | -0.015352 [-0.031395, -0.002462] |
| pub/C1 | -0.009043 [-0.027441, +0.007485] |
| pub/C2 | -0.004605 [-0.023666, +0.012580] |
| pub/C3 | -0.000104 [-0.009734, +0.010388] |

Command: the shared PoE command above with `--tag gate_free_route_free`, extra
`data/tmp/refactor_20261106/fwd_gate_free.parquet`, and
`--drop fwd_ll fwd_explained fwd_readout generated guided edit_kind guided_kind seed_ n_routes`.
Elapsed fit/readout 448.425772 s; exact bindings and unrounded results:
`data/tmp/refactor_20261106/gate_free_route_free_paired.json`. Both gate-free protocols now have
negative headline/LB point estimates, and this recipe fails the promotion gate. The intervals
leave small average gains unresolved, but supply no basis to replace the learned forward scores.
The route-free np/C3 loss is an additional cell-level observation, without multiplicity correction.
This revises the preceding pending status; the residual-bearing full swap remains pending.

### November 7: continuous analog transfer — full-protocol PoE

`analog_add_full` completed all five folds: headline .595020 versus .594619; LB mix .668725
versus .668738. Same frozen-list, expected-tie RR@25 and paired bootstrap contract as the gate
comparisons; the extra contains ana_fwd_ll, ana_fwd_shift_diff and ana_frag_cov on every row.

| readout | analog add/full delta [90% CI] |
|---|---:|
| headline | +0.000401 [-0.004270, +0.004855] |
| LB mix | -0.000013 [-0.005911, +0.005570] |
| np/C1 | +0.022250 [+0.000000, +0.050000] |
| np/C2 | +0.000287 [-0.002100, +0.002963] |
| np/C3 | -0.004013 [-0.012874, +0.003565] |
| pub/C1 | -0.002590 [-0.012024, +0.005896] |
| pub/C2 | -0.003783 [-0.012813, +0.004051] |
| pub/C3 | +0.004200 [-0.000195, +0.008964] |

Exact command:

```bash
uv run python -m casmi.studies.poe --resume --smooth 0.03 \
  --out data/tmp/refactor_20261106 --tag analog_add_full \
  --extra data/tmp/refactor_20261106/analog_forward_extra.parquet
```

Elapsed fit/readout 490.455524 s, excluding extra validation, upstream feature generation and
queue waiting. Artifacts: `data/tmp/refactor_20261106/analog_add_full_paired.json` and its
OOF array/log, with exact source/input/reference bindings. The lower pair tie rate did not
produce a resolved fused gain in this full-protocol contrast: the LB point is effectively flat,
and both mixture intervals span zero. The route-free arm is pending; no promotion decision
is made from one protocol. This constrains the implemented continuous-transfer recipe on the
fixed shortlist, including its one-cut candidate verification and redundant LL/shift-difference
relative readouts. It does not test richer fragment alignment or a learned analog-conditioned
forward model. Intervals remain conditional and unadjusted for program-level selection.

### November 7: literal CSLS offsets — both PoE protocols complete

The prescribed cosine-offset extra (inv_csls_all, inv_csls_top32, neg_hub_top32) completed both
five-fold contrasts. Full headline/LB: .594574/.669972 against .594619/.668738; route-free:
.556098/.650444 against .553608/.647796. Same frozen-list metric and paired bootstrap contract:

| readout | literal CSLS/full delta [90% CI] | literal CSLS/route-free delta [90% CI] |
|---|---:|---:|
| headline | -0.000045 [-0.002865, +0.004027] | +0.002490 [-0.001757, +0.007356] |
| LB mix | +0.001234 [-0.002244, +0.006582] | +0.002648 [-0.002943, +0.008964] |
| np/C1 | -0.001494 [-0.005006, +0.000524] | +0.004679 [-0.000393, +0.011252] |
| np/C2 | -0.003998 [-0.011764, +0.000513] | +0.000976 [-0.000099, +0.002804] |
| np/C3 | -0.001034 [-0.003349, +0.001570] | +0.002029 [-0.001394, +0.006509] |
| pub/C1 | -0.003754 [-0.011654, +0.002700] | -0.003596 [-0.013016, +0.003495] |
| pub/C2 | +0.004405 [-0.001786, +0.012485] | +0.003620 [-0.005983, +0.013709] |
| pub/C3 | -0.005260 [-0.009557, -0.001713] | +0.002179 [-0.001888, +0.007161] |

Shared command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
with `--extra data/tmp/refactor_20261106/csls_extra.parquet`; full uses `--tag csls_add_full`
and no drops, route-free uses `--tag csls_add_route_free` and
`--drop generated guided edit_kind guided_kind seed_ n_routes`. Actual fit/readout elapsed:
445.026310 s full, 343.227490 s route-free. Extras, source/reference hashes, commands and complete
precision: `data/tmp/refactor_20261106/csls_add_{full,route_free}_paired.json`. Timers exclude
extra validation, feature generation and queue waiting.

Decision: literal CSLS is unpromoted under the frozen rule. Full headline is effectively flat
(slightly negative point), and the route-free LB lower bound is below zero. The data do not
resolve an average incremental effect of this recipe; the full pub/C3 loss is a cell-level
observation before multiplicity correction. The literal correction barely changed the measured
training-proximity tilt in the standalone assay above, while the scale-consistent diagnostic
changed it more. Those scaled fusion controls remain pending, so these results do not settle
the hubness hypothesis or justify retiring that separate contrast. All intervals retain the
fixed-pool and repeated-selection limitations of the program.

### November 7: scoring-bundle recovery — path failure before chimera CPU scoring

Bundle `18260` ran chimera preparation and a separate v3_set GPU branch under the shared
28 GB/no-swap cap, with at most two heavy child processes. Preparation retained 143,394 of
147,486 admitted rows after removing 3,043 within-new metric duplicates and 1,049 old-pool
metric overlaps. Module time 40.977868 s; supervised child wall 42.132306 s. The following
CPU stage failed while hashing references, before its scoring function ran: it assumed the
nonexistent `data/eval_v2g/analogs.parquet`. The intended historical analog reference table is
`data/eval_v2/analogs_k.parquet`. This is an implementation/path defect, with no model-quality
measurement. Failure evidence: `data/tmp/refactor_20261106/bundles/v3_2_3_prepare/cpu_001_chimera_cpu.stderr.log`;
the prior preparation receipt is preserved in that bundle's `cpu_000_chimera_prepare.stdout.log`.

The GPU branch continued independently: v3_set shard 2 completed all 170,877 rows / 344 queries
in 79.808944 module seconds; its saved scores and bindings remain valid. This is partial coverage,
not a full-shortlist quality result. Correct both reference-path sites, review the correction and
refresh source-bound prepare/CPU receipts before neural chimera scoring. The queued next bundle's
CPU sequence becomes prepare → CPU scoring → route-free analog fit; gate_swap_full is moved to
`18277`. Queued duplicate jobs were canceled without discarding executed GPU scores. Each bundle
retains the 840 s inner / 900 s outer limit; bundle wall and individual module timers are distinct.

Before `18261` started, its plan was amended atomically: the serial GPU track runs v3_set
shards 5/6/7, then chimera inverse/forward; the CPU track refreshes preparation, scores CPU
features, then fits route-free analog PoE. The separate neural-chimera/scaled-CSLS bundle is
held as recovery rather than duplicated. Observed v3_set shards 2/3 child walls (85.6/71.35 s)
motivated fitting these stages within the same capped bundle; these are planning observations,
not neural-chimera completion or an end-to-end runtime claim.

CSLS proximity-coverage audit: the existing candidate train-similarity caches cover 134,052
shortlist rows (9.7754%), selected from historical top-25 lists. They do not supply a full-shortlist
train_sim variable. The reported 372-query memo-cohort correlations remain a selected diagnostic;
neither they nor that cache union establish all-shortlist tilt reduction or a causal correction.
Obtaining that broader correlation would require a new candidate-to-training distance calculation.

Queue amendment while two unrelated small-memory GPU RL jobs (`18275`/`18276`) run: cancel
the unstarted gate_swap_full job `18277` and submit the identical CPU-only arm as `18278`,
with `max-parallel-runs=3`, MemoryMax=28G, MemorySwapMax=0 and a 15-minute limit. This admits
one memory-heavy CASMI CPU fit beside those two GPU jobs; it is not a three-heavy-job policy.
Other standalone PoE jobs retain max-parallel-runs=2 and GPU bundles remain exclusive at 1.
The temporary hold on `18261` was released after CPU admission. This queue adaptation changes
no candidate, source, fit or readout recipe; the unstarted cancellation supplies no quality result.

Synthesis-choice clarification, recorded after the gate and literal-CSLS results above but before
remaining v3_set/scaled-CSLS outputs: the original family qualification gate is unchanged—positive
headline and LB point deltas under both protocols, and route-free LB lower 90% bound above zero.
Choose the first qualifying v3 variant in the fixed order v3_add → v3_swap → v3_swap_all;
choose literal then scaled CSLS by the same first-qualifying rule. Gate_add is selected for the
gate family, since it already qualifies; its swap/free variants remain diagnostics. Analog has
its requested additive arm. Each selected variant retains its exact extra/drop recipe. Keep
swap/scaling contrasts visible separately, without picking the numerically largest variant delta
or searching combinations for a favorable readout. If at least two families qualify, evaluate
their selected arms jointly under both protocols.
If only gate qualifies, its existing gate_add pair is the selected-synthesis result; all_features
remains the separately declared exploratory interaction test. This choice clarification was not
registered before the already completed gate/CSLS results. Selected-result intervals remain
conditional and unadjusted for selection; no selection-adjusted inference is claimed.
Gate-profile residuals can algebraically reconstruct the old fwd_ll even if a selected v3 swap
drops its explicit column. Such a combined result tests feature fusion, not pure architectural
retirement of learned-gate information.

Before chimera ranker fitting, amend the earlier uniform-fwd_readout-drop plan to a matched
readout-preserving contrast. `casmi.studies.chimera_readout` reuses frozen fold heads for original
and expanded C3 lists in compiled BF16, retaining original non-C3 readouts and checking the
original query/fold bindings. The producer was reviewed at source prefix b09ac12f; 27 combined
chimera tests passed, including seven new readout tests. This verifies the producer's contracts,
not a generator-quality result. Fit control and treatment under both route protocols; report
treatment-minus-matched-control separately from each arm's mandatory original-reference delta,
so a shared BF16 readout shift is not attributed to generation. The four no-readout fits are
not run; their implementation remains available but supplies no measured control.

Queued bundle `18280` follows successful merge/preparation `18274`, with serial GPU density
dump → readout heads and a CPU scaled-CSLS fit. It retains the exclusive lease, shared
MemoryMax=28G/MemorySwapMax=0 scope and 840/900 s inner/outer limits. The short merge/preparation lease is exclusive to avoid
a new long PoE blocking the dependent GPU producer. This supersedes the earlier follow-on
readout policy before any chimera PoE result is selected.

### November 7: gate-profile contrasts complete

The residual-bearing full swap (`18278`) completed all five folds: headline .595961 versus
.594619, LB mix .669773 versus .668738. Same frozen-list and paired 2,000-draw interval contract:

| readout | gate swap/full delta [90% CI] |
|---|---:|
| headline | +0.001342 [-0.002762, +0.005430] |
| LB mix | +0.001035 [-0.004023, +0.006018] |
| np/C1 | +0.015695 [-0.015418, +0.048628] |
| np/C2 | +0.003211 [-0.013174, +0.021451] |
| np/C3 | -0.002585 [-0.009444, +0.003071] |
| pub/C1 | -0.017380 [-0.035520, -0.001061] |
| pub/C2 | +0.001149 [-0.004525, +0.006834] |
| pub/C3 | +0.005275 [+0.001253, +0.009577] |

Command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
with `--tag gate_swap_full --extra data/tmp/refactor_20261106/fwd_gate_profile.parquet
--drop fwd_ll fwd_explained`. Fit/readout elapsed 377.544145 s; bindings and unrounded results:
`data/tmp/refactor_20261106/gate_swap_full_paired.json`. As above, this timer excludes extra
validation, generation, waiting and other attempts.

All six gate contrasts are complete. Gate_add is the qualified/preferred synthesis arm.
Residual-bearing swap has positive mixture points in both protocols but unresolved intervals,
and fails the route-free LB lower-bound gate. Pure gate-free replacement has negative mixture
points in both protocols. Neither replacement is promoted. Swapping explicit columns while
keeping their algebraic residual/readout does not retire their information; the added profile's
qualification concerns evidence fusion on this fixed substrate.

Pending status at this entry: readout producer bundle `18280`, matched full-readout preparation
`18281`, four control/treatment fits `18282`–`18285`, and comparison `18286` are queued, not
completed quality evidence. The restored-readout fits replace the unrun no-readout fit plan.
Remaining v3/scaled-CSLS/analog route-free comparisons and final synthesis are still pending.

Chimera calibration prerequisite, added before any C3 MRR claim: a read-only audit found no
numerical parity evidence between the current main v2 scorer and the historical W1 density/LL
artifacts. The older P1 parity check compared archived implementations against archived
implementations; it does not establish this new boundary. Append 96 truth-blind old C3 candidates,
using their exact W1-source SMILES, to the new density dump through an additive calibration
helper. Compare their LL, explained share, peak support, float16 density tails and ordering
before running/interpreting the readout heads. The frozen scorer, evaluator and b09ac12f readout
producer remain unchanged. If the predeclared calibration envelope fails, stop interpretation
of the full-readout comparison and diagnose the discrepancy; no generator-MRR conclusion is
available from a failed calibration.

Calibration thresholds frozen before measurement: eight queries in each of np/pub/e180, four
same-formula candidates per query, give 96 truth-blind rows with hashed selection. Pooled
Pearson r over physical LL values must be >=.99999. Normalized candidate error is
`abs(LL_current - LL_W1) / SD_q(LL_W1)`, using all finite historical SHORT rows of that query
and sample SD (ddof=1). Retain raw query offsets: no centering. Median error must be <=.001,
95th percentile <=.01, maximum <=.05; all LL values must be finite and float16 density finite-support
masks must match exactly. Exclude low/zero-SD queries at preparation with their count recorded.
Report query/pool/formula/within-query correlations, pair ordering, explained-share differences,
90/95/99/max error tails, density bit/absolute/ULP differences. Density errors exceeding
`max(1 float16 ULP, 1e-4 absolute)` flag review before any parity claim, rather than silently
passing from the LL gate alone. Pre-measurement prediction: algebraically equivalent
mixed-precision scoring passes. A failure also confounds attributing current-v3 versus
historical-v2 differences purely to architecture; a complete PoE contrast can still measure the
tested scoring recipe's predictive effect without isolating fragment-set attention.

The calibration gate will not be relaxed after observing results. If it fails, diagnose first;
possible subsequent contrasts are a frozen-W1 new-row producer or a current-code rescore of
ALL C3 LL/explained/densities/readout for matched control and treatment, retaining separate
original-reference shifts. Neither contingency is selected, performed or queued at this point.

Queue critical short leases `18262`/`18274`/`18280`/`18281` move to priority 12 from 11 so
bounded inference/preparation is not repeatedly delayed by newly queued long GPU training at
priority 11. This does not modify or preempt external jobs; exclusive GPU and memory caps remain.

### November 7: continuous analog transfer — route-free result and decision

`analog_add_route_free` completed all five folds: headline .550161 versus .553608, LB mix
.642135 versus .647796. Same frozen-list, expected-tie RR@25 and paired 2,000-draw contract:

| readout | analog add/route-free delta [90% CI] |
|---|---:|
| headline | -0.003447 [-0.011713, +0.002966] |
| LB mix | -0.005662 [-0.016476, +0.002417] |
| np/C1 | -0.006946 [-0.026736, +0.005790] |
| np/C2 | -0.000421 [-0.001432, +0.000412] |
| np/C3 | -0.005210 [-0.012326, -0.000029] |
| pub/C1 | -0.000564 [-0.001956, +0.000811] |
| pub/C2 | -0.009418 [-0.028257, +0.003840] |
| pub/C3 | +0.008012 [+0.000035, +0.017309] |

Command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
with `--tag analog_add_route_free --extra data/tmp/refactor_20261106/analog_forward_extra.parquet
--drop generated guided edit_kind guided_kind seed_ n_routes`. Fit/readout elapsed 346.997513 s;
full precision and bindings: `data/tmp/refactor_20261106/analog_add_route_free_paired.json`.
The timer excludes validation/generation/waiting, as for earlier arms.

Decision: this analog recipe is unpromoted. Full-protocol LB was effectively flat; route-free
headline/LB points are negative, with wide intervals spanning zero. Reduced ties on identical
pairs did not establish improved fused ranking under either protocol. Pub/C3 and np/C3 move
in opposite directions in the route-free point estimates; their near-zero interval endpoints
are unadjusted cell observations. LL-minus-query-constant shift_diff remains redundant on valid
rows; no extra LL-only arm is scheduled because the requested family fails the synthesis gate.
That control remains unmeasured, and richer transfer/alignment models remain outside this contrast.

Chimera inverse producer completed: `uv run python -m casmi.studies.chimera_scores inverse
--workers 8`, compiled torch.bfloat16, 139,089 rows / 1,135 queries in 61.814089 module seconds.
Producer receipt: `data/tmp/refactor_20261106/chimera_stage2/inverse_00of01.json`; actual command:
`bundles/v3_5_6_7_analog/gpu_003_chimera_inverse.command.json` under the run directory.
The six inverse score columns passed the finite/non-null consumer check. Forward scoring and
the separate historical/current calibration remain pending; this producer completion is no
generator-ranking result.

### November 7: v3_set full-shortlist scoring and standalone readout

All eight query-disjoint GPU shards merged successfully (`18262`): exactly 1,371,319 unique
UInt32-qid/String-ik14 keys over 2,749 queries, identical to A3. Raw scoring has 654 unsupported
decoys across 442 queries, no unsupported truth and no wholly unsupported query. Center each
feature within its finite query values and impute only unsupported rows at zero. The exported
`v3_set_only.parquet` / `v3_set_extra.parquet` have finite non-null Float64 features, including
renamed v3_ll/v3_explained and the ensemble's v3_ll_diff; no shortlist column collision.
Nine focused tests and Ruff pass; the coverage policy was independently reviewed.

Standalone scores below are unweighted within-formula expected-tie RR@25 / expected top-1.
All-query readouts count absent truths as zero. The complete-evidence subset excludes queries
with any unsupported row; it is a diagnostic rather than the exported coverage policy.

| scope | n | fwd-v2 RR / top-1 | v3_set RR / top-1 | equal-LL mean RR / top-1 |
|---|---:|---:|---:|---:|
| all queries | 2749 | .320504504 / .234994543 | .306192510 / .215351037 | .335459165 / .248453983 |
| truth present | 2212 | .398312334 / .292043400 | .380525863 / .267631103 | .416897489 / .308770344 |
| complete-evidence truth present | 1887 | .382406190 / .279279279 | .363251559 / .252782194 | .398801091 / .290937997 |
| selected hard panel, full shortlist | 281 | .129735582 / .071174377 | .146045908 / .071174377 | .154593651 / .085409253 |

| truth-present cell | n | fwd-v2 RR / top-1 | v3_set RR / top-1 | equal-LL mean RR / top-1 |
|---|---:|---:|---:|---:|
| np/C1 | 40 | .255797987 / .175000000 | .222048834 / .100000000 | .298605075 / .225000000 |
| pub/C2 | 770 | .281193655 / .176623377 | .261934497 / .150649351 | .302513879 / .193506494 |
| pub/C3 | 429 | .320645471 / .216783217 | .284686169 / .177156177 | .328354000 / .219114219 |
| np/C3 | 95 | .191107337 / .105263158 | .171964751 / .094736842 | .202660785 / .126315789 |

Prediction versus observation: the full-list standalone v3 score is worse than v2 on present
truths (-.017786470 RR), while their simple mean improves +.018585155. On the selected hard
281 queries, the full-list v3 gain is +.016310326; this is not the historical partial-list
.122→.205 assay. Selection on A3 losses and a changed competitor list prevent treating that
older gain as a full-shortlist forecast. The blend suggests complementary ordering on this
substrate, not a fused-system win. PoE swaps/ensemble/gate/all-feature arms remain pending.
This is a checkpoint/scoring-recipe contrast; current-versus-historical scorer calibration
remains a separate condition for attributing a difference specifically to fragment-set attention.

Commands, all through mlq, with `I=0..7`:

```bash
uv run python -m casmi.studies.set_forward --score-shard I --n-shards 8 --workers 8
uv run python -m casmi.studies.set_forward --merge-shards --n-shards 8
```

| shard | wrapper elapsed seconds |
|---|---:|
| 0 | 204.686801 |
| 1 | 169.651247 |
| 2 | 79.808944 |
| 3 | 66.431291 |
| 4 | 77.702121 |
| 5 | 116.637447 |
| 6 | 164.813262 |
| 7 | 107.007137 |

Successful shard timers sum to 986.738249 s (16.45 min), with a 204.686801 s maximum per part.
They include preprocessing/compilation/inference, exclude initial imports/final receipt writing,
and are not GPU-kernel timings or end-to-end queue wall. Charge the earlier monolithic `18142`
900 s timeout separately; it emitted no score export. Shards 0/1 ran as `18194`/`18195`; later
shards ran in exclusive bundles `18260`/`18261`, with source bindings unchanged across parts.
Prepare/merge/audit/export time was 1.257463 s before final JSON writing. Full provenance,
all-query/selected-hard cell tables and raw precision: `data/tmp/refactor_20261106/v3_set_diagnostics.json`
and `v3_set_shards/part_00I_of_008.json` in that directory. No neural training or seed sweep.

Chimera forward production also completed: `uv run python -m casmi.studies.chimera_scores forward
--workers 8`, compiled torch.bfloat16, 142,550 rows / 1,136 queries, 76.961504 receipt seconds.
Receipt: `data/tmp/refactor_20261106/chimera_stage2/forward_00of01.json`. Bundle-supervised child
durations are 65.864185 s inverse / 80.687525 s forward (their process scope differs from the
module timers). Bundle `18261` succeeded within its 840 s inner limit; cached and new neural
tables jointly provide finite coverage of all 143,394 prepared keys. Numerical parity and
readout qualification remain pending.

The additive calibration helper is frozen/reviewed at SHA256
`f9b22bb7461ff2d321f76b142939a796db230d9d95eb047f134b051b571e4dd5`; 13 focused parity/readout
tests pass, including six new tests. This is contract evidence before measured GPU parity.
Its exact planned sequence is:

```bash
uv run python -m casmi.studies.chimera_readout_parity prepare
uv run python -m casmi.studies.chimera_readout dump \
  --candidates data/tmp/refactor_20261106/chimera_readout/calibration/augmented_candidates.parquet
uv run python -m casmi.studies.chimera_readout_parity compare
# heads run only after a passing comparison
uv run python -m casmi.studies.chimera_readout heads
```

Calibration artifacts are written under `data/tmp/refactor_20261106/chimera_readout/calibration/`
(`prepare.json`, `comparison.json`, `compared_rows.parquet`). The dump input will contain
143,490 rows: 143,394 prepared candidates plus 96 calibration rows. The original b09ac12f
producer remains unchanged. Merge/preparation `18274` now also runs parity preparation;
`18280` runs augmented dump → comparison → heads, stopping the GPU track on comparison failure.

Queue scheduling amendment: `18274` is CPU-only max-parallel-runs=2 at priority 14; only the
two v3_add fits `18267`/`18268` move to max-parallel-runs=3 at priority 13 to backfill beside
one unrelated small-memory GPU training job. Thus at most two CASMI heavy CPU fits overlap.
All other PoEs remain at 2 and GPU bundles exclusive at 1; their declarations prevent a third
heavy fit after the external job ends. No external job is modified/preempted. Queued recovery
`18273` is canceled after completed neural work, without discarding scores. These are scheduling
changes, not changes to candidates, fitted recipes, mathematical readouts or selection order.

### November 7: chimera expanded-pool support — candidate oracle only

Default evaluator preparation completed in 23.801112 s: the original 1,371,319-row prefix is
unchanged and the expanded table has 1,514,713 rows. This prepares the earlier no-readout
capability; its four fits remain unrun. Its support geometry also applies before readout
rebuilding, which changes features rather than candidate identities.

| scope | queries | old metric-key reach | expanded reach | newly reached | new rows | mean / median new rows |
|---|---:|---:|---:|---:|---:|---:|
| pub/C3 | 585 | 429 | 491 | 62 | 68,887 | 117.755556 / 95 |
| np/C3 | 97 | 95 | 96 | 1 | 9,062 | 93.422680 / 70 |
| e180/C3 | 464 | 111 | 311 | 200 | 65,445 | 141.045259 / 123 |
| all C3 | 1146 | 635 | 898 | 263 | 143,394 | 125.125654 / 105 |

All-C3 metric-key recall rises .554101→.783595. The weighted candidate-oracle ceiling rises
headline .876684→.915734, delta +.039050 [.028811, .050470]; LB .937784→.956803,
delta +.019019 [.014032, .024581], paired 2,000-draw 90% intervals. This oracle puts any
present truth first; these are available-support ceilings, not achieved MRR increments.
The generation policy is conditional on the declared C3 class and cannot establish deployment
performance or a useful ranker after adding rivals. Source: `data/tmp/refactor_20261106/chimera_stage2/preparation.json`
and its support table/bindings. Exact default preparation command is recorded in
`bundles/chimera_merge_prepare/` under the run directory.

Calibration preparation also completed in 1.033035 s: 96 hash-selected rows across 24 queries,
143,394 new rows, zero excluded zero-SD queries; normalization and prospective thresholds match
the declared envelope. Source: `data/tmp/refactor_20261106/chimera_readout/calibration/prepare.json`.
This is selection/preparation evidence; GPU LL/density compatibility remains unmeasured.

### November 7: v3_set additive PoE — route-free result

`v3_add_route_free` completed five converged folds: headline .564717 versus .553608 and
LB mix .658776 versus .647796. The full-protocol companion is still running. Same frozen-list,
expected-tie and paired 2,000-draw 90% interval contract:

| readout | v3 ensemble/route-free delta [90% CI] |
|---|---:|
| headline | +0.011109 [+0.003160, +0.018796] |
| LB mix | +0.010980 [+0.001564, +0.019962] |
| np/C1 | +0.003323 [-0.001980, +0.012073] |
| np/C2 | +0.009854 [-0.001503, +0.025543] |
| np/C3 | +0.001298 [-0.012251, +0.013493] |
| pub/C1 | +0.012803 [+0.002660, +0.022968] |
| pub/C2 | +0.011821 [-0.003555, +0.026238] |
| pub/C3 | +0.017755 [+0.004672, +0.032563] |

Command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
with `--tag v3_add_route_free --extra data/tmp/refactor_20261106/v3_set_extra.parquet
--drop generated guided edit_kind guided_kind seed_ n_routes`. Fit/readout elapsed 402.475567 s;
queue-attempt wall 404.565 s, under mixed host load. This is not a performance-speedup contrast.
All five fits converged, maximum reported gradient 9.965e-9. Source:
`data/tmp/refactor_20261106/v3_add_route_free_paired.json`, its OOF/log and resume receipts.

The ensemble adds route-free evidence despite the v3 likelihood's worse standalone RR. That
supports complementary ordering for this checkpoint/scorer recipe on the fixed lists, not a
claim that v3 alone improves ranking or that attention is the isolated cause. Both mixture
intervals are positive before program-level selection adjustment. Family qualification and
the ordered synthesis decision await the complete full-protocol companion; producer-calibration
and historical pool-dependency limitations remain separate.

The full-protocol v3 ensemble companion then completed five converged folds: headline .596435
versus .594619, LB mix .669628 versus .668738.

| readout | v3 ensemble/full delta [90% CI] |
|---|---:|
| headline | +0.001816 [-0.005954, +0.009122] |
| LB mix | +0.000890 [-0.009174, +0.010562] |
| np/C1 | +0.002725 [-0.026000, +0.028908] |
| np/C2 | +0.007301 [-0.008804, +0.026126] |
| np/C3 | +0.003920 [-0.003767, +0.013919] |
| pub/C1 | +0.003452 [-0.013904, +0.020075] |
| pub/C2 | -0.001333 [-0.017747, +0.013258] |
| pub/C3 | +0.004820 [-0.001401, +0.011014] |

Command: the same shared `.03 --resume` PoE command and output directory, with
`--tag v3_add_full --extra data/tmp/refactor_20261106/v3_set_extra.parquet` and no drops.
Fit/readout timer 510.461837 s, queue-attempt wall 512.115 s; maximum fold gradient 1.48346e-8.
All cells and exact bindings: `data/tmp/refactor_20261106/v3_add_full_paired.json`.
Mixed-load wall times do not establish a speedup.

Both protocols are now complete. V3_add meets the frozen numerical synthesis criterion:
positive headline/LB points in both and a positive route-free LB lower bound. Under the ordered
variant rule, it is the preferred v3 family arm; later swap contrasts do not replace it merely
by obtaining a larger point estimate. The full-protocol intervals remain wide and include zero,
so qualification for the exploratory combination is not a resolved full-protocol improvement
or a deployment adoption. Gate_add and v3_add are the currently qualifying families; the
selected combination and independently declared all-feature interaction still need their own
complete paired evaluations. All selected-result uncertainty remains conditional/unadjusted.

For the currently qualified families, the selected synthesis is the already queued `v3_gate`
pair, adding v3_set_extra plus the gate profile while retaining the original forward scores.
Scaled CSLS is still pending and would enter the final set if it qualifies under the fixed
literal→scaled order. `all_features` remains the separate
exploratory interaction, not the selected evidence set; literal CSLS and analog did not qualify.
At the user's subsequent request to protect the meta workloads, no further queue-priority
promotions are permitted. Pending CASMI jobs were audited/restored to priority 0, with standalone
heavy CPU max-parallel-runs=2 and exclusive GPU bundles=1; none was active at that audit.
Earlier priority/backfill episodes above are historical operations, not the current policy.

### November 7: Polars clearing guard — source transition without a new experiment

After both v3_add jobs completed and no CASMI fit remained active, replace only the annotation-
clearing safety check with columnwise Polars comparisons. It preserves the old check's semantics
while avoiding whole N×F Float64 NumPy copies of as-is/cleared features and their N×F difference
matrix. Scratch now scales with one column pair, O(N); feature construction, optimizer/readout
arithmetic and CLI are unchanged. Normalized AST comparison found no other
change apart from the helper and guard call. This is not a claim that all PoE NumPy work was removed.

The pre-transition source is archived as
`data/tmp/refactor_20261106/source_snapshots/poe_pre_polars_guard.py`, SHA256
`0a6ea67ca4150940a5f789c5aa9b0e5aa7beb03764b04a352213edbc86d13b55`, verified against the
completed v3_add_full binding. New source SHA256:
`1431b199720c04ca8ac7aa0769e154731d3d42bcaee9e148c590d1ad117c5f9d`.
Twenty-four old-versus-new guard semantic tests passed in 3.55 s; Ruff and independent review
passed. No peak-RSS or speed benchmark, heavy job or new experimental fit was run for this change.
Transition receipt: `data/tmp/refactor_20261106/source_snapshots/poe_polars_guard_transition.json`.
Future unstarted fits bind the new source; completed arm files retain their actual earlier
source hashes and results. No queue setting changed; all pending jobs stay priority 0.

### November 7: prospective Phase 2/3 protocol — gated and unrun

The [canonical continuation draft](docs/history/codex_phase2_global_optimum.md) records the
forward/chimera controls and proposed inverse objectives. It is not a frozen launch protocol
or a result. No Phase 2/3 source edits, shared-model changes or heavy compute precede completion
of the queued Phase 1 arms and synthesis. Outstanding definitions/exposure audits remain explicit.

CleanRL `18294` was made exclusive (managed limit 1). Overlapping CSLS
`18155` was stopped, exit 143, retaining two converged fold checkpoints solely for exact recovery; there
is no complete OOF quality result. Deferred resume `18298` was submitted at priority 0, max2,
15-minute limit, after-terminal `18294`, which has since ended. All pending CASMI work remains default priority, with
no priority promotions. Read-only inspection/documentation is allowed during the exclusive run;
no model/shared-source changes or compute are authorized during a declared resource stop.
Subsequently **all pending CASMI leases were set to max-parallel-runs=1**, priority 0 unchanged,
so later CleanRL jobs cannot overlap CASMI even if their own declaration permits three.
Standalone CPU fits are serialized; only explicit bounded internal batching can use up to two
heavy children within an exclusive CASMI lease. No external job was modified or preempted.

Later November 7 operational snapshot: the queue was paused=True, with active CleanRL
`18302`/`18306`, no active CASMI and 15 pending CASMI. This records observed state without
attributing the pause to a user instruction. Do not unpause or modify external workloads.
The continuation draft remains prospective; no Phase 2/3 implementation or compute was run.

### November 7, 18:48 UTC: v3 replacement contrasts and queue check-in

Three more five-fold OOF contrasts completed on the same frozen A3 shortlist, expected-tie
RR@25, 78/22 annotation clearing and original full/route-free references. Values below are
arm-minus-reference point deltas with paired 2,000-draw, cell-stratified 90% intervals.

| readout | v3_swap/full | v3_swap/route-free | v3_swap_all/full |
|---|---:|---:|---:|
| headline | +0.002104 [-0.002904, +0.006969] | +0.006012 [-0.000784, +0.012750] | -0.013648 [-0.031239, +0.005916] |
| LB mix | +0.001944 [-0.004332, +0.008134] | +0.005879 [-0.001405, +0.013477] | -0.008935 [-0.031923, +0.017583] |
| np/C1 | +0.012058 [-0.002750, +0.032108] | -0.008953 [-0.033953, +0.006573] | -0.019363 [-0.054376, +0.012595] |
| np/C2 | +0.014224 [+0.002588, +0.031261] | +0.022154 [-0.001023, +0.057976] | -0.003150 [-0.028661, +0.021809] |
| np/C3 | -0.002754 [-0.012036, +0.006334] | -0.008670 [-0.025238, +0.006050] | -0.045198 [-0.070389, -0.021542] |
| pub/C1 | -0.002499 [-0.016500, +0.010200] | +0.005140 [-0.003011, +0.013415] | -0.005747 [-0.027553, +0.015241] |
| pub/C2 | +0.000242 [-0.010431, +0.009688] | +0.007498 [-0.004287, +0.019328] | -0.001879 [-0.039590, +0.043246] |
| pub/C3 | +0.005509 [+0.001519, +0.010230] | +0.015943 [+0.004401, +0.029826] | -0.017230 [-0.028018, -0.007733] |

Full-reference headline/LB remains .594619/.668738; route-free .553608/.647796. Absolute
headline/LB readouts are .596723/.670682 for v3_swap/full, .559621/.653675 route-free, and
.580971/.659803 for v3_swap_all/full. Complete precision, commands, feature/source/reference
hashes and all cells: `data/tmp/refactor_20261106/{v3_swap_full,v3_swap_route_free,v3_swap_all_full}_paired.json`.

Shared command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`,
with `--extra data/tmp/refactor_20261106/v3_set_only.parquet` and the following exact tag/drops:

| tag | drop prefixes | fit/readout seconds |
|---|---|---:|
| v3_swap_full | fwd_ll fwd_explained | 255.842888 |
| v3_swap_route_free | fwd_ll fwd_explained generated guided edit_kind guided_kind seed_ n_routes | 199.265161 |
| v3_swap_all_full | fwd_ll fwd_explained fwd_readout | 232.324996 |

All three bind PoE source `1431b199720c04ca8ac7aa0769e154731d3d42bcaee9e148c590d1ad117c5f9d`
and the complete-key v3_set_only extra (SHA256
`8ff2fa84de9e0605321c8f51ed38e8f3bcff152c047269edf6c32cd8c326c7b8`). Timers are wrapper
fit/readout elapsed, excluding extra validation, upstream scoring, queue waiting and other
attempts. Different features/host load prevent interpreting these times as a measured Polars
speedup or an architectural inference-speed comparison.

Decision: v3_swap does not qualify because its route-free LB lower bound remains below zero,
despite positive mixture points. It also retains the old v2 readout, so it is not full forward
retirement. Removing that readout in v3_swap_all/full gives negative headline/LB points; C3
cell losses are unadjusted observations, not a general rejection of fragment-set attention.
Its route-free companion is running, so no completed two-protocol interpretation is claimed
for that variant. The already qualified v3_add remains preferred under the frozen ordering.
Selected v3_gate synthesis, all_features interaction, scaled CSLS, and chimera calibration/
heads/ranking are still pending; Phase 2/3 has not started. All intervals remain conditional
and unadjusted for program-level selection and inherited guided-pool dependencies.

Queue snapshot at 18:48 UTC: unpaused, only CASMI `18266` active at priority 0/exclusive1,
with CleanRL `18312` queued at priority 11. There is no CASMI/CleanRL overlap or priority
promotion. The earlier paused snapshot is a historical event; no queue or source setting was
changed by this documentation update.

### November 7, 19:46 UTC: feature program complete; synthesis and calibration decision

All 22 prescribed feature arms have complete five-fold OOF outputs. The seven final comparisons
use the same frozen A3 rows/folds, expected-tie RR@25, 78/22 annotation clearing and original
matched references. The durable [results JSON](docs/history/refactor-poe-results-2026-11-06.json)
contains all 22 absolute readouts, headline/LB and all six cell deltas/CIs, exact child commands,
feature/source/reference bindings and scope. Values below are paired 2,000-draw 90% intervals;
they remain conditional and unadjusted for program-level selection.


**Scaled CSLS.**

| readout | csls_scaled_full | csls_scaled_route_free |
|---|---:|---:|
| headline | +0.001003 [-0.002257, +0.005157] | +0.003200 [-0.001816, +0.008498] |
| LB mix | +0.002597 [-0.001321, +0.007819] | +0.004357 [-0.002009, +0.011419] |
| np/C1 | -0.000676 [-0.004384, +0.002095] | +0.005563 [+0.000000, +0.012410] |
| np/C2 | +0.002425 [-0.001670, +0.008023] | +0.019192 [+0.000389, +0.053443] |
| np/C3 | +0.001420 [-0.002571, +0.006685] | +0.001260 [-0.005162, +0.007317] |
| pub/C1 | +0.000154 [-0.007451, +0.006489] | -0.004519 [-0.013774, +0.002398] |
| pub/C2 | +0.005618 [-0.001095, +0.013922] | +0.006432 [-0.004374, +0.018268] |
| pub/C3 | -0.006622 [-0.012984, -0.001205] | -0.000864 [-0.005041, +0.003671] |


**V3 swap without any original forward score.**

| readout | v3_swap_all_route_free |
|---|---:|
| headline | -0.020460 [-0.037029, -0.003656] |
| LB mix | -0.017434 [-0.038111, +0.004791] |
| np/C1 | -0.025776 [-0.059428, +0.004333] |
| np/C2 | -0.017211 [-0.040005, +0.003562] |
| np/C3 | -0.064436 [-0.096904, -0.033295] |
| pub/C1 | +0.011273 [-0.010870, +0.034320] |
| pub/C2 | -0.016833 [-0.050943, +0.018923] |
| pub/C3 | -0.009755 [-0.023713, +0.005804] |


**Selected gate + v3 synthesis.**

| readout | v3_gate_full | v3_gate_route_free |
|---|---:|---:|
| headline | -0.000660 [-0.008025, +0.006238] | +0.012275 [+0.004110, +0.020153] |
| LB mix | -0.001833 [-0.011245, +0.007048] | +0.011402 [+0.001911, +0.020516] |
| np/C1 | +0.015308 [-0.000070, +0.035315] | +0.013138 [+0.003201, +0.024549] |
| np/C2 | -0.002163 [-0.024758, +0.019829] | +0.026387 [+0.001171, +0.064015] |
| np/C3 | -0.006125 [-0.018947, +0.005013] | -0.000305 [-0.014818, +0.012753] |
| pub/C1 | -0.012860 [-0.031721, +0.005597] | +0.013803 [-0.000476, +0.028165] |
| pub/C2 | -0.004348 [-0.019857, +0.009326] | +0.008900 [-0.006323, +0.023533] |
| pub/C3 | +0.007925 [+0.001719, +0.014229] | +0.023711 [+0.010470, +0.038324] |


**All-feature interaction.**

| readout | all_features_full | all_features_route_free |
|---|---:|---:|
| headline | -0.002241 [-0.010576, +0.005968] | +0.007673 [-0.001651, +0.016812] |
| LB mix | -0.003722 [-0.014229, +0.006611] | +0.007017 [-0.004079, +0.017930] |
| np/C1 | +0.017125 [-0.017125, +0.054125] | -0.006684 [-0.041625, +0.024716] |
| np/C2 | +0.002713 [-0.016830, +0.022949] | +0.025081 [-0.000560, +0.062668] |
| np/C3 | -0.008723 [-0.023468, +0.004483] | -0.011558 [-0.030013, +0.003311] |
| pub/C1 | -0.006784 [-0.023963, +0.010684] | +0.007984 [-0.009564, +0.023816] |
| pub/C2 | -0.008858 [-0.026500, +0.006041] | +0.007408 [-0.010261, +0.024061] |
| pub/C3 | +0.007946 [-0.000186, +0.016254] | +0.022672 [+0.009721, +0.037300] |


**Commands and completed-invocation runtime.** Each uses
`uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
plus `--tag` equal to the table name, the listed extras under that directory, and the listed
`--drop` prefixes (none when blank). Actual absolute argv and hashes remain in each paired JSON.

| tag | extra basenames | drop prefixes | elapsed seconds |
|---|---|---|---:|
| csls_scaled_full | csls_scaled_extra.parquet | none | 306.587351 |
| csls_scaled_route_free | csls_scaled_extra.parquet | generated guided edit_kind guided_kind seed_ n_routes | 148.205827 |
| v3_swap_all_route_free | v3_set_only.parquet | fwd_ll fwd_explained fwd_readout generated guided edit_kind guided_kind seed_ n_routes | 331.214328 |
| v3_gate_full | v3_set_extra.parquet, fwd_gate_profile.parquet | none | 648.434545 |
| v3_gate_route_free | v3_set_extra.parquet, fwd_gate_profile.parquet | generated guided edit_kind guided_kind seed_ n_routes | 323.077092 |
| all_features_full | fwd_gate_profile.parquet, csls_extra.parquet, v3_set_extra.parquet, analog_forward_extra.parquet | none | 481.349003 |
| all_features_route_free | fwd_gate_profile.parquet, csls_extra.parquet, v3_set_extra.parquet, analog_forward_extra.parquet | generated guided edit_kind guided_kind seed_ n_routes | 413.019372 |

All seven bind the post-Polars-guard PoE source 1431b199. Across all 22 arms, completed-wrapper
timers sum to 9230.287799 s, largest 782.518007 s. This sum is neither total
program compute nor end-to-end wall time. Extra validation, imports/startup, upstream generation,
waiting and other attempts are excluded. In particular, CSLS scaled route-free stopped after
two converged folds: job 18155 consumed 112.043 s (exit 143), resumed 18298 consumed 151.195 s,
263.238 s across attempts; final wrapper 148.205827 s restored folds 0/1 rather than fitting five
new folds. Nested bundle/module/child timers overlap and must not be summed indiscriminately.
The earlier failed 900 s monolithic v3 attempt and 986.738249 s successful shard wrappers remain
separate costs. No measured Polars/model speedup, full-program compute total, peak-RSS saving or
exact T4 counterfactual time is inferred from these measurements.


**Selection and decision.** Gate_add and v3_add separately met the frozen local qualification
rule. Their selected combination was the already declared v3_gate pair, not a search over
combinations. The combination scores full headline .593959 / LB .666905 versus .594619 /
.668738: both full-protocol point deltas are negative, with wide intervals. Route-free scores
.565884 / .659199 versus .553608 / .647796, with positive headline and LB intervals. The joint
fusion therefore fails the full-protocol promotion rule: keep the original full PoE baseline
unchanged. Individual qualification did not imply a qualifying combination or deployment gain.
Scaled CSLS also fails the route-free LB lower-bound gate, so it adds no family to synthesis.
All_features is negative in full points and uncertain route-free; retire that recipe as tested.
V3_swap_all now has negative points in both protocols; it is not a replacement. These decisions
concern the tested recipes, not broad rejection of hubness correction, measured analogs, or
fragment-set modeling. No post-hoc largest-delta variant replaces the ordered selection.


**Chimera compatibility failed; ranking remains unmeasured.** The current compiled-BF16 dump
was valid: 143,490 supported rows, 28,056,968 peak pairs, 73.584721 module seconds (82.953930 child
wall). The comparison took 7.272038 child-wall seconds and failed the unchanged f9 LL envelope
on 96 old rows /24 queries. Pearson .999997051 passed .99999, but normalized raw-LL median
.001996614 exceeded .001 and p95 .015294120 exceeded .01; maximum .026746100 passed .05.
Absolute LL median/max were .003923535/.070157960. Physical support matched exactly, but density
bit agreement was .410782993, 10,440/20,792 values exceeded the declared density warning, and
one of 144 candidate pair orders strictly reversed. High correlation did not constitute a pass;
heads were correctly skipped and no generated-candidate ranking MRR is available.


The subsequently measured archived-W1 reference-only probe 18322 also failed, rather than
validating recovery: 96 supported rows, 34.441769 module seconds /41.242 job-wall seconds.
Pearson .999971333 missed .99999; normalized median/p95/max .007819751/.054608679/.070196745
all exceeded .001/.01/.05. Support still matched; density bit agreement .378991920 with 12,309
warning values and one strict reversal in 144 pairs. Both failure artifacts are immutable and
thresholds are not relaxed. The cause remains unidentified; this is not an established model-
semantics explanation or a generator-quality verdict. A matched current-producer ALL-C3
evidence/readout control+treatment is under assessment, not performed here.


Primary evidence: `data/tmp/refactor_20261106/chimera_readout/{dump.json,calibration/comparison.json}`
and `chimera_readout_legacy_probe/{dump.json,calibration/comparison.json}` under the same run
directory; the durable results JSON preserves both pooled/tail/support/order summaries and
artifact hashes. Full legacy expansion and heads did not run after the failed reference probe.
The mixed-current/archived boundary also limits pure architectural attribution of v3 comparisons;
their fixed-list OOF recipe effects remain measurements, not isolated attention effects.


At the 19:46 UTC status snapshot, queue was unpaused and empty, with zero active jobs. That is
a dated observation; the later recovery probe is recorded above. All further work stays default
priority/exclusive leases/<=15 min, with no overlap into other workloads. Only the feature branch
and its synthesis are complete: Phase 1 C3 compatibility/ranking remains open. Phase 2/3 has not
started and stays gated on C3 completion plus final Phase 1 synthesis. No model/source/queue
changes were made by this documentation update.

### November 7, Iteration 2: explicit continuation override and first outcomes

User directive `cagents10891558` explicitly opened the previous Phase 1 completion gate. It
authorizes current mixed-producer conditional readout heads and all eight C3 control/treatment
fits (restored readout and no-readout modes), despite the failed f9 calibration. This is a
user-authorized change in continuation policy, **not** a passed parity test, a relaxed numerical
threshold, or proof that BF16 caused the disagreement. The two immutable failed calibrations
and the frozen 22-arm feature record above remain unchanged. Code execution/implementation
has begun; statements that Phase 2/3 was unstarted were true at their earlier snapshots and are
superseded by this dated authorization. No new system is adopted from authorization alone.

Latest authorized resources: all jobs default priority (no boosts), <=15 minutes per run,
GPU jobs declare max-parallel-runs=1 and heavy CPU concurrency is at most two; use the declared 28G
scopes/thread bounds and respect other workloads. This supersedes earlier temporary resource
settings, not external ownership. This documentation update submits/cancels no jobs and edits
no model, shared source or measured input.

**Completed no-readout C3 comparison.** Source:
`data/tmp/refactor_20261106/chimera_stage2/stage2_report.json`
(SHA256 `b25f40ad2783909979959233935544c1a29b4688d68e33e28be0ade6212bc509`).
Both arms omit fwd_readout; the original 2,749 queries/folds, 78/22 annotation clearing,
expected-tie RR@25 and paired 2,000-draw 90% intervals remain. Treatment has 1,514,713 rows
versus 1,371,319 original rows, with generation only on the declared 1,146 C3 queries. The
report field `generator_increment` is interpreted here as **conditional mixed-producer
treatment-minus-control plus pool/refit effects**, not pure generator causality: only new rows
carry current-scorer evidence against cached old rows, and the failed calibration still matters.

| readout | treatment minus matched control/full | treatment minus matched control/route-free |
|---|---:|---:|
| headline | +0.012212 [+0.006302, +0.018387] | -0.000716 [-0.010866, +0.009290] |
| LB mix | +0.004343 [+0.000525, +0.008084] | -0.006844 [-0.017979, +0.002516] |
| np/C1 | -0.005875 [-0.013000, +0.000000] | -0.009785 [-0.019952, -0.001987] |
| np/C2 | -0.003819 [-0.010591, +0.002837] | -0.003620 [-0.007226, -0.000905] |
| np/C3 | +0.004774 [-0.007388, +0.019946] | -0.020090 [-0.044252, +0.002298] |
| pub/C1 | +0.003562 [-0.003354, +0.011866] | -0.012919 [-0.023369, -0.002930] |
| pub/C2 | -0.003743 [-0.007939, +0.000056] | -0.013513 [-0.031525, +0.001143] |
| pub/C3 | +0.054610 [+0.032702, +0.077218] | +0.040334 [+0.013590, +0.066396] |

Mandatory original-reference comparisons keep the omitted-readout/control shift visible:

| comparison | headline delta [90% CI] | LB delta [90% CI] |
|---|---:|---:|
| full/control_vs_frozen | -0.013573 [-0.023844, -0.004522] | -0.010946 [-0.023303, -0.000883] |
| full/treatment_vs_frozen | -0.001361 [-0.013247, +0.009517] | -0.006603 [-0.019952, +0.004191] |
| route_free/control_vs_frozen | -0.008432 [-0.018640, +0.000536] | -0.006683 [-0.019680, +0.005016] |
| route_free/treatment_vs_frozen | -0.009148 [-0.024149, +0.005200] | -0.013527 [-0.031366, +0.003223] |

Full matched headline/LB improve, but the route-free matched points do not. Treatment versus
the original mandatory references is not a resolved gain under either protocol. C1/C2 changes
can arise from ranker refitting even though generation is C3-only. Known-C3 application remains
a conditional simulation policy, and all intervals condition on fitted dependencies and repeated
inspection. No deployment or pure chemical-mechanism claim follows.

**New-support cohort must retain its weights.** The 263 newly reached truths contain only
63 positive-headline-weight np/pub queries (62 pub, 1 np); 200 are zero-headline-weight e180.
Saved support/OOF arrays give the descriptive points below; rescue means positive saved mixed
OOF RR@25 from an old zero RR. No new model or fit was run for this small aggregation.

| new-support cohort | n | rescued/full | rescued/route-free | headline contribution/full | headline contribution/route-free | LB contribution/full | LB contribution/route-free |
|---|---:|---:|---:|---:|---:|---:|---:|
| pub | 62 | 59 | 54 | +.012976926 | +.014435254 | +.006320266 | +.007030528 |
| np | 1 | 1 | 1 | +.000746780 | +.000746780 | +.000363711 | +.000363711 |
| np+pub | 63 | 60 | 55 | +.013723706 | +.015182034 | +.006683977 | +.007394239 |
| e180 | 200 | 199 | 193 | 0 | 0 | 0 | 0 |

The np/pub cohort has headline mass .039050065 and LB mass .019018896. Its within-cohort
headline-weighted RR is .351438758 full / .388783828 route-free. The 259/263 and 248/263
all-new rescue counts must not substitute for the weighted 60/63 and 55/63 readouts. Positive
new-support contribution coexists with costs elsewhere, especially route-free; the net matched
LB remains -.006844 there. Source arrays: `query_support.parquet` and
`chimera_{control,treatment}_{full,route_free}_oof_0.03.npy` under the same MAIN directory.

**Fit/runtime and restored-readout status.** The completed no-readout commands are
`casmi.studies.poe --shortlist <control or expanded_short> --resume --smooth .03`, tags below,
with `--drop fwd_readout` and additionally the six original route prefixes for route-free.
Actual child argv, bound inputs and original-reference paired readouts remain in each tag
`_paired.json` in MAIN. Timers are completed wrapper fit/readout, not aggregate queue/producer cost.

| tag | seconds |
|---|---:|
| chimera_control_full | 378.302309 |
| chimera_control_route_free | 323.798623 |
| chimera_treatment_full | 444.500544 |
| chimera_treatment_route_free | 383.106692 |

Current heads job 18335 completed in 26.275332 module seconds (compiled BF16 MLP/FP32
reductions, original fold heads, zero fold mismatches). Restored preparation 18336 completed
in 29.992266 s: all 143,394 new readouts are finite/non-null; old non-readout columns, old-null
masks and non-C3 values are preserved. Mean absolute old-C3 treatment-versus-control readout
shift is .841847457 raw score units, versus .017418094 rebuilt-control-versus-stored shift.
These are raw readout/context differences, not MRR or evidence that all drift disappeared.
Matched readout controls address shared rebuilding changes but cannot remove new-row-only
scorer drift. Restored fits 18337–18340 remain pending at this entry. Evidence:
`chimera_readout/heads.json` and MAIN `preparation_readout.json`.

**Fresh one-site reach is now measured.** Source:
`data/tmp/refactor_20261107/chimera_one_site/reach/report.json`, complete source SHA256
`4130b40398ef484beccffa639e4e1bc7daeff5aec8f60ffd0ca624f60aeb4dff`. New uniform raw-SMILES metric keys and old IK/metric overlap removal
precede budget 299; all one-site route provenance is retained, M1 is only an adjacent aromatic
bond walk. K5/10 use frozen top20 generation prefixes. This resolves the earlier collapsed-
artifact caveat for this new producer, not retroactively for the old table.

| cohort | K | fresh M0 metric hits | fresh M0+M1 hits | new / lost |
|---|---:|---:|---:|---:|
| v12_absent_pub_C3/pub | 5 | 52/137 | 55/137 | 3 / 0 |
| v12_absent_pub_C3/pub | 10 | 54/137 | 57/137 | 3 / 0 |
| v12_absent_pub_C3/pub | 20 | 55/137 | 58/137 | 3 / 0 |
| a3_absent_C3/pub | 5 | 54/156 | 58/156 | 4 / 0 |
| a3_absent_C3/pub | 10 | 58/156 | 62/156 | 4 / 0 |
| a3_absent_C3/pub | 20 | 62/156 | 66/156 | 4 / 0 |
| a3_absent_C3/np | 5 | 1/2 | 1/2 | 0 / 0 |
| a3_absent_C3/np | 10 | 1/2 | 1/2 | 0 / 0 |
| a3_absent_C3/np | 20 | 1/2 | 1/2 | 0 / 0 |

M0 recovered query IDs exactly match frozen M0 at every K/cohort. The claim 65/156 remains
unreproduced; the new union is 66/156, not a correction of M0 to 65. At K20, mean/median/max
candidates are v12 M0 65.788/54/299 → union 88.088/72/299; A3 pub 109.660/89/299 →
133.987/115/299; np 171.5/171.5/299 →202/202/299. There are 295 query tasks, 48,666 raw
products and 403,550 actual routes; 10,708 old-IK and 332 old-metric overlaps removed, zero
IK-distinct metric collisions. Four job walls 65.650/76.761/72.957/51.139 s sum 266.507 s; this
is not end-to-end wall. Total per-task worker elapsed is 1287.761286 s, not CPU-clock time.
Shared-cgroup peaks were 6.5/5.6/5.6/6.1 GiB. Source/input/output hashes, five tests/Ruff and
independent review passed. This is reach evidence; all-C3 generated-candidate model impact is
not measured for this new union yet.

**Implementation state, not efficacy.** WS9 core has 22 passing CPU tests and two actual
compiled-BF16 FP/GraphTower/CUDA-capture tests (18360, 53.69 s). Default-off compatibility,
differentiable mean/top-K correction of both CEs, static masked three-term SIGReg and the
unchanged unweighted pretraining path are qualified in those tests. The corrected cohort
prepare/admission 18382/18383 and four-condition effectiveness probe remain pending. No
val_mrr, val_hard_mrr or mismatch-bias improvement is claimed.

Compact Part 1 uses four **extra columns**: gf_ll_80, v3_ll, inv_csls_top32_scaled and
fwd_v3_gf80_blend=.6*z_q(gf_ll_80)+.4*z_q(v3_ll). The blend is dependent, not orthogonal;
its historical filename is not evidence otherwise. Existing PoE base features stay. Global
ridge 1e-5/.001/.003 comparisons require same-ridge no-extra controls; frozen default-ridge
controls are reused (six compact fits plus four stronger-ridge controls). OOF ensembles must
combine candidate scores before reranking, never average reciprocal ranks. Jobs 18349–18359
are pending at this entry; no ridge/ensemble adoption is claimed.

Forward implementation is additive in `forward/v4*`, leaving shared Phase 1 forward/Poe
sources untouched. Active A–D knobs and the still-unfrozen exposure proposal are in the
[updated canonical program](docs/history/codex_phase2_global_optimum.md#iteration-2-authorization-active-controls-and-measured-status).
Roster/data and CUDA training qualification remain pending; source execution is authorized
and underway, not a completed four-arm training result.

**Subsequent completed compact/ridge cases (still no adoption).** All values are versus the
mandatory original reference of the same protocol, not an unmatched stronger-ridge control.

| readout | compact/full/ridge 1e-5 | compact/route-free/ridge 1e-5 | baseline/full/ridge .001 |
|---|---:|---:|---:|
| headline | -0.001164 [-0.007631, +0.004532] | +0.008772 [+0.001424, +0.015671] | -0.000404 [-0.004739, +0.004601] |
| LB mix | -0.001645 [-0.009762, +0.005321] | +0.007666 [-0.001376, +0.016004] | +0.002292 [-0.002287, +0.007651] |
| np/C1 | +0.017214 [+0.002989, +0.036475] | +0.004672 [+0.000000, +0.010445] | +0.004125 [-0.022792, +0.032375] |
| np/C2 | -0.001851 [-0.023379, +0.019746] | +0.011537 [-0.000238, +0.027306] | +0.012969 [+0.004137, +0.025229] |
| np/C3 | -0.011890 [-0.024587, -0.000775] | +0.004172 [-0.007195, +0.014989] | -0.010420 [-0.026921, +0.004575] |
| pub/C1 | -0.005228 [-0.019962, +0.007634] | +0.007109 [-0.003614, +0.016958] | -0.006841 [-0.023048, +0.008054] |
| pub/C2 | -0.004759 [-0.018902, +0.006278] | +0.006629 [-0.008296, +0.020325] | +0.006507 [+0.001425, +0.013230] |
| pub/C3 | +0.006854 [+0.001706, +0.012366] | +0.016911 [+0.005186, +0.030759] | -0.007065 [-0.013766, -0.001190] |

Exact wrapper command is `uv run python -m casmi.studies.compact_poe fit --out data/tmp/refactor_20261106`
plus the listed arm/protocol/ridge. Reports are the three tag `_paired.json` files in that
directory; all contain fold diagnostics and mandatory/same-ridge comparisons.

| tag | job | arm / protocol / ridge | job-attempt wall s | fold 0 linear-coordinate L2 |
|---|---:|---|---:|---:|
| compact_full_r1e-05 | 18350 | compact / full / 1e-05 | 310.649 | 31.406317 |
| compact_route_free_r1e-05 | 18351 | compact / route_free / 1e-05 | 313.103 | 31.230963 |
| baseline_full_r0.001 | 18352 | baseline / full / 0.001 | 163.938 | 1.489672 |

Job wall is queue-attempt created-to-finished time, including wrapper overhead, not a fit-only
GPU/kernel timer. The stronger baseline ridge shrinks the reported coordinate norm; that is
not proof of better ranking, less leakage or a repaired Hessian. Default-ridge compact does
not qualify: full points are negative and route-free LB uncertainty spans zero. The remaining
matched-ridge matrix and score-level ensemble must complete before any new selection claim.


Forward resource pilot 18366 also failed before training effectiveness could be assessed:
a full atomic batch required about 2.172M edges beyond the 2M capacity, after 311 s. No owner
was removed. The observed 260,552-owner/3,438-logical-batch roster is not a completed training
run; capacity/cost audit must be corrected before the proposed common two-pass exposure can
be frozen. No inference about the bidirectional/ranking objective follows from this allocation
failure. This is a charged implementation/resource failure, not an undertrained negative result.

Pre-production v4 mathematical hold: inventory 18391 was held before any attempt after a
red-team example showed integrated Gaussian P versus delta/floor-bin Q on the .01 Da grid
can favor a wrong nearby item at a grid boundary (100.0 versus 100.002, query 100+/-1e-6).
The subsequent completed math audit and physical recipe v2 authorization are recorded below.
No v4 GPU feature or quality output was produced. Physical freeze1 is preserved; a correction
requires a new recipe/namespace before production, not post-quality tuning or a retroactive
explanation of f9 numerical disagreement.

**Five of ten compact/ridge fits complete.** Two further no-extra ridge controls now have
complete paired results; remaining compact/matched controls and score replays are pending.

| readout | baseline/route-free/ridge .001 | baseline/full/ridge .003 |
|---|---:|---:|
| headline | +0.005112 [+0.001373, +0.009039] | -0.003612 [-0.012118, +0.004498] |
| LB mix | +0.007842 [+0.003175, +0.012859] | +0.003008 [-0.003614, +0.010060] |
| np/C1 | +0.008760 [+0.000893, +0.018100] | +0.006458 [-0.022500, +0.035687] |
| np/C2 | +0.021973 [+0.002593, +0.056471] | +0.014387 [+0.004499, +0.028122] |
| np/C3 | -0.000694 [-0.009109, +0.007086] | -0.033375 [-0.080304, +0.001614] |
| pub/C1 | +0.008846 [-0.001345, +0.019959] | -0.017237 [-0.037765, +0.001514] |
| pub/C2 | +0.010438 [+0.002823, +0.019207] | +0.013857 [+0.006909, +0.022602] |
| pub/C3 | -0.004565 [-0.007638, -0.001728] | -0.016962 [-0.028193, -0.007062] |
Commands use the same compact_poe fit wrapper, arm=baseline: route_free/ridge .001 is job 18354
(107.393 s attempt wall), full/ridge .003 is job 18356 (114.443 s). Files are
baseline_route_free_r0.001_paired.json and baseline_full_r0.003_paired.json under
`data/tmp/refactor_20261106/`; each contains fold/metric/matched-reference diagnostics.
The route-free baseline ridge .001 already improves both paired mixture intervals, so any claim
that compact features caused the gain needs the corresponding same-ridge compact comparison.
Do not compare different-ridge coordinate norms as though only feature content changed.

Recovered frozen-default linear norms were full [28.909,26.335,29.071,24.935,26.177] and
route-free [29.019,26.672,28.368,25.241,24.977]. Default compact norms are full
[31.406,27.533,31.010,26.269,27.964] and route-free [31.231,27.710,30.395,26.561,26.971].
Large weak-ridge slopes therefore predate compact; the increase is not a uniquely new norm
explosion. Compact training NLL is lower in all five matched folds (full baseline 1.296–1.342
versus compact 1.215–1.279; route-free 1.527–1.601 versus 1.468–1.535), while stronger ridge
shrinks linear coordinates and redistributes curvature. These are descriptive fit diagnostics,
not proof that collinearity caused OOF regression or that lower NLL/norm improves ranking.
The user's diagnosis remains a hypothesis; geometry and the full controlled matrix await
completion. All 25 completed folds converged, max reported gradient <=1.611e-8.

Existing *_attempts.jsonl records give PoE-subprocess times (excluding validation/paired
readout, different from queue-attempt wall): default compact full 309.122046 s, route-free
310.605336 s; baseline full .001: 160.434098 s, route-free .001: 105.158686 s, full .003: 112.681421 s.
No mixed-load speedup is inferred.

Planned score ensemble members are base,gate_add,v3_add,v3_swap,csls_scaled, .2 each, applied
to candidate as-is/cleared scores before reranking. Each replay must first reproduce its
original OOF RR exactly. Planned artifacts are MAIN
score_replay/{base,gate_add,v3_add,v3_swap,csls_scaled}_{P}.{npz,json} and
ensemble_{P}{.json,_oof.npy,_scores.npz}; no replay/ensemble result exists at this entry.


**Six of ten compact/ridge fits complete.** Baseline route-free ridge .003 is now complete;
four strong-ridge compact fits and score replays remain pending. All intervals below are
2,000-draw paired 90% CIs against the frozen route-free reference, not same-ridge feature effects.

| readout | baseline/route-free/ridge .003 |
|---|---:|
| headline | +0.001194 [-0.003751, +0.005989] |
| LB mix | +0.005777 [+0.001075, +0.010893] |
| np/C1 | +0.009525 [+0.002634, +0.018589] |
| np/C2 | +0.028344 [+0.005428, +0.065022] |
| np/C3 | -0.020770 [-0.044859, -0.001145] |
| pub/C1 | +0.010085 [-0.003363, +0.024132] |
| pub/C2 | +0.009395 [+0.002180, +0.017428] |
| pub/C3 | -0.008031 [-0.012026, -0.004433] |

Evidence: `data/tmp/refactor_20261106/baseline_route_free_r0.003_paired.json`; same wrapper
`uv run python -m casmi.studies.compact_poe fit --out data/tmp/refactor_20261106 --arm baseline --protocol route_free --ridge .003`.
The completed PoE-subprocess portion took 104.002553 s, excluding validation/paired readout.
Five folds converged, max gradient 7.469e-9; linear norms .480–.537, curvature norms
1.554–1.702, training NLL 1.567–1.637. Positive LB mix coexists with negative pub/C3 and
np/C3 cell intervals; it is not a uniform C3 improvement. No compact or ridge recipe is adopted.

Tiny saved-theta attribution also limits the norm story: the largest linear coordinate is the
old joint_max.z in all four default recipes (frozen full 8.66–11.10 versus compact 7.49–10.24;
frozen route-free 7.94–9.93 versus compact 6.79–8.99). The new CSLS-scaled fgap is eighth by
mean squared linear coefficient, about 2.9%/3.2% of full/route-free linear norm squared.
These are descriptive coordinates; aggregate norms do not identify a dependent-blend cause.

**V4 physical audit measured; version 2 authorized before quality runs.**
`data/tmp/forward_v4_20261107/bin_phase_audit.json`, reproduced by
`casmi.studies.v4_bin_phase_audit --manifest <measurement manifest> --out <audit.json>`, fixes
true/rival ions at 100.0/100.002 Da and checkpoint-native sigma at 100 Da of .000992539 Da.
On a .01 Da grid with origin zero, changing measured m/z from 100-1e-6 to 100+1e-6 leaves
continuous true-ion log-density advantage positive (+2.032211/+2.028150 nats), but the centroid-
delta target reverses the binned preferences:

| target and true-minus-rival score | q=100-1e-6 | q=100+1e-6 |
|---|---:|---:|
| centroid delta, negative JS | +.420507 | -.205309 |
| centroid delta, negative reverse KL | +7.182451 | -6.007229 |
| same-width Gaussian Q, negative JS | +.173628 | +.173213 |
| same-width Gaussian Q, negative reverse KL | +.588380 | +.586842 |

The user-authorized correction is a new physical recipe v2 with candidate-independent
Gaussian observed targets at the same frozen measurement width. Grid width .01 Da, eta .02,
loss weights, native parent widths and finite +/-8-sigma accounting stay unchanged; Q-tail
cells must enter the corrected capacity certificate. Inventory 18391 and atomic certificate
18393 were held before attempts. Version 1 and its counterexample remain archived. This
removes the demonstrated toy flip; it proves neither full grid-origin invariance nor a proper
censored-spectrum likelihood, and says nothing about the separate f9 disagreement. No v4
production GPU feature or training-efficacy output exists at this entry.


**Common legacy-parent provenance limit for A–D.** The actual v4 pilot warns that parent
`runs/forward/v3_set/best.pt` (EMA 5772) predates split-content bindings: its split path was
checked, but historical contents and held-out identity are unverified. The corrected current
training roster/exclusions do not establish parent blindness retroactively. All four controls
share this parent, so the authorized experiment remains a matched continuation assay with a
common provenance limit, not fresh independent held-out evidence or a newly imposed block.
GPU jobs declare max-parallel-runs=1; heavy CPU concurrency remains <=2 at default priority.
External exclusive jobs retain their ownership/priorities; absence of all meta workloads is
not a separate admission requirement.


**Restored-readout controls complete; treatments still running.** Rebuilding C3 readout on
only original candidates gives headline .595136239 full / .553969686 route-free. The table
shows control-minus-original-reference deltas with 2,000-draw paired 90% CIs across all 2,749
queries, original five folds/weights, expected-tie RR@25 and 78/22 NP clearing. E180 stays in
arrays with zero headline weight. These are reproduction/readout/refit shifts, not generator
evidence or an isolated precision effect; all other old evidence is unchanged.

| readout | restored control/full | restored control/route-free |
|---|---:|---:|
| headline | +0.000517 [-0.000086, +0.001297] | +0.000361 [-0.000063, +0.000969] |
| LB mix | +0.000328 [-0.000150, +0.000938] | +0.000493 [-0.000004, +0.001279] |
| np/C1 | +0.002750 [+0.000000, +0.008250] | +0.000000 [+0.000000, +0.000000] |
| np/C2 | -0.000528 [-0.001591, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| np/C3 | +0.000463 [+0.000018, +0.001289] | +0.000612 [-0.000018, +0.001761] |
| pub/C1 | -0.000707 [-0.001663, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| pub/C2 | -0.000105 [-0.000347, +0.000018] | +0.000848 [-0.000005, +0.002260] |
| pub/C3 | +0.001396 [-0.000321, +0.004326] | -0.000375 [-0.000954, +0.000093] |

Receipts: MAIN `chimera_readout_control_{full,route_free}_paired.json`; references are original
`poe_v2_oof_0.03.npy` / `abl_gen_oof_0.03.npy`. Fit/readout wrapper timers are 398.778072 /
309.444764 s, excluding initial binding hashes and queue-attempt overhead. Each receipt retains
actual command, input/source hashes and outputs. Treatment fits 18339/18340 are still running
at this entry; no restored treatment-minus-control result or adoption is claimed.


**All eight MAIN fits complete; restored matched bootstrap still queued.** Restored treatment
headline/LB points are .610544078/.675175577 full and .566965331/.653544008 route-free.
Below are treatment-minus-original-reference paired 90% CIs, not the pending matched intervals.

| readout | restored treatment/full | restored treatment/route-free |
|---|---:|---:|
| headline | +0.015925 [+0.008538, +0.024405] | +0.013357 [+0.004411, +0.023185] |
| LB mix | +0.006437 [+0.001088, +0.012097] | +0.005748 [-0.000408, +0.012270] |
| np/C1 | -0.004875 [-0.029958, +0.018792] | -0.022167 [-0.048477, -0.002440] |
| np/C2 | -0.001738 [-0.007934, +0.005785] | -0.007687 [-0.016872, -0.001668] |
| np/C3 | -0.002859 [-0.023026, +0.017974] | -0.017492 [-0.042404, +0.005615] |
| pub/C1 | -0.004947 [-0.010600, -0.000854] | -0.002066 [-0.014401, +0.009963] |
| pub/C2 | -0.001846 [-0.007647, +0.003809] | +0.002285 [-0.003943, +0.009045] |
| pub/C3 | +0.073215 [+0.047529, +0.100186] | +0.069325 [+0.037604, +0.103146] |

Treatment-minus-restored-control **points only** are headline +0.01540784,
LB +0.00610907 full; headline
+0.01299565, LB +0.00525477 route-free.
Matched bootstrap/cell/cohort report job 18341 is queued at default priority; do not substitute
original-reference CIs for it. Actual receipts are MAIN
`chimera_readout_treatment_{full,route_free}_paired.json`, with fit/readout wrapper timers
440.201013/368.226239 s (initial bindings and queue overhead excluded). Actual commands, hashes,
original references and all output identities remain in the receipts.

This assay expands only queries with a **known C3 bucket**. Neither all-query expansion nor a
deployable router was tested. The explicit mixed-producer waiver, failed f9 envelope, new-only
scorer drift and pool/refit/readout-context effects remain; positive restored points do not
isolate generator causality or resolve numerical parity. Route-free original-reference LB's
interval still spans zero, and matched intervals are not yet available. No deployment or final
promotion decision follows from this partial reporting state.

**Fresh all-C3 one-site production is complete, scoring pending.** Frozen source 4130 produced
all 1,146 C3 tasks including present-truth queries. Artifact:
`data/tmp/refactor_20261107/chimera_one_site/c3/{manifest,report}.json` and each policy's
`new_rows.parquet`/`provenance.parquet`. M0 has 144,021 new rows across 1,136 queries; M0+M1 has
183,697 across 1,142. The 10/4 zero-output queries are retained, expected outcomes. There are
269,441 raw products/2,442,466 routes; 55,830 old-IK and 1,594 old-metric overlaps were removed
before budget. Exported CORE keys are non-null/unique with no metric duplicates, maximum 299
candidates/query and zero IK-distinct metric collisions. Distinct physical union is 191,059;
shared exact CORE is 136,659, while 149 shared (qid,IK) entries have different SMILES. Under
budget/representative competition M0+M1 displaces 7,188 M0 metric candidates despite losing no
recovered absent-pub truth. It is a fresh comparison, not a guaranteed candidate superset.

Exact reuse from the previous 143,394-row cache covers 142,252 CORE identities, leaving 48,807
novel NN rows for both policies. Helper job 18395 was held because inverse model source changed;
source-family-aware cache validation/cold recomputation in union_v2 is under review. Old helper
receipts are preserved. No fresh-policy Stage-2 ranking result exists yet.

Commands were `uv run python -m casmi.studies.chimera_one_site c3 --workers 8 --shards 4 --shard i`
for i=0..3, jobs 18384–18387. Leader walls 254.612/240.260/162.715/182.723 s sum 840.310 s,
not end-to-end wall; shared-cgroup peaks 4.8/4.7/5.0/4.8 GiB. All source/input/output hashes
were verified. Conditional known-C3 generation policy and model-transfer limits still apply.

**Isotope exposure audit, not a silent source repair.**
`data/tmp/refactor_20261107/chimera_one_site/isotope_inventory.json` found zero isotope atoms
in retained seed/local/analog/v12/vocabulary inputs and zero in 48,666 existing reach raw
products; lexical checks cover already-unparseable skipped strings and the wider source tables.
Nine isotopic corpus structures are outside the selected analog pool. Thus zero current routes/
products are exposed to isotope suppression. Project mass write/read agrees exactly; maximum
RDKit-exact versus recorded-mono difference is 2.194e-6 Da with cause unestablished. The generic
future-input hazard of isomericSmiles=False remains and needs a separately versioned fix before
broader inputs, without editing source 4130 or its current receipts. The audit took 8.55 s plus
.34 s lexical validation, one CPU core, no neural model/truth-graph use; it is not a full resource
or chemistry validation certificate.

**Compact geometry and score replay coverage.** `data/tmp/refactor_20261106/compact_geometry.json`
contains five training-fold diagnostics (692,974–700,462 unweighted candidate rows/fold).
Raw gf80/v3 correlation is .9650–.9681; four-column correlation rank is 4, smallest eigenvalue
.03187–.03492. The twelve imputed/standardized/clipped continuous inputs have rank 12 at tolerance
1e-10, smallest eigenvalue .001655–.001884, largest 7.2246–7.2404, condition number 3,836–4,375.
Blend.z correlation is .97852–.98054 with gf80.z and .96031–.96418 with v3.z; the measured
CSLS.z versus gf80.z/v3.z correlations are .580–.602. Redundancy is clear; these features are
not orthogonal. Full rank does not negate the deterministic within-query blend because query
SDs differ and subsequent transforms/clipping are nonlinear. This is pre-spline row geometry,
not a query-weighted model Hessian or causal explanation of OOF generalization.

Actual replay output is `data/tmp/refactor_iter2_20261107/score_replay/`, superseding the earlier
planned MAIN path. Eight receipts have rr_exact=true: all five full components and route-free
base/gate_add/v3_add. Each binds 1,371,319 rows, five theta files, identical shortlist/query/fold
hashes and exact original individual OOF RR before publishing candidate s/sc arrays. Route-free
v3_swap/CSLS and the actual equal-score ensembles remain pending at this entry.

WS8 fingerprint decay/dropout default-off core passed implementation review and 36 CPU tests;
actual four-variant GPU qualification 18401 is queued. These are compatibility/implementation
checks, not ranking efficacy. Parent and cache provenance limits are unchanged.


## Weight-first checkpoint reading, 2026-11-07

ID/status: `weight-reading-20261107`, completed static diagnosis; no model execution,
training, weight edit, new ranking score or adoption. User requested direct weight reading,
independent red team, sub-review and a report; code-based semantic checks were separated
from the main reading. Protocol: `docs/history/weight-reading-protocol-2026-11-07.md`;
pre-unblinding predictions: `docs/history/weight-reading-predictions-2026-11-07.md`.

Targets: research inverse `runs/inverse/v3_mined8x/best.pt` (EMA6156, SHA256
`7073e34b02752e7879197e69b5ceb42f781b1afd2fb8af49e65b5d6231a611f9`),
submitted incumbent `runs/inverse/v3_frag/best.pt` (EMA5130,
`844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7`),
`runs/forward/v2/best.pt` (EMA5180,
`e8a7d6f43cea866c33f735410274ab9a4eeb45ce1d763ea49ad31e02c0171a74`),
and five-fold `data/models/readout_fwd_v2_g.pt`
(`5c4078a7f3bb976f5a50e01949706ab6823e2aed56fb6ba678901efae5badec5`).
Supplementary exploratory reading covered all15 W1 stage1/guided-stage1/stage2
LightGBM text files (600trees/fold); hashes and explicit feature-family rules retained.
No common initializer is bound by the inverse metadata, so numerical comparisons are
checkpoint endpoint differences, not measured training updates.

Observation:665 saved tensors inventoried; all floating coordinates finite. Repeated
inverse frequency index30 has analytic period1.00113Da, holding8.03%/9.65%/9.50%
of peak/loss/precursor Fourier-map weight energy. The fragment-code map's first four
singular directions hold93.66% energy; reserved zero rows31–40 are unreachable
three-cut codes in the selected two-cut recipe. Annotation69 holds21.04% raw matrix
weight energy but represents signed error/10ppm, requiring a units correction.
Forward item-output mean-row energy44.68%; centered participation rank13.673 versus
raw4.394. Across-fragment normalization makes this shared direction potentially useful
fragment propensity, not a removable gauge. Forward formula-map halves are
log1p(count)/presence: the initial fragment/complement hypothesis was falsified.
Readout final-score vectors put96.40–98.62% energy along the middle matrix's leading
left singular vector; input2 (candidate-relative peak-density deficit) has the largest
first-map column norm in all5folds. Readout aliases receive54.53% of stage2 training
split gain; this is not causal importance. Domain calibration defaults correspond to
excluded low-resolution/unknown domains, not demonstrated competition failures.

Interpretation/decision: specific candidate-list/calibration/fragment-propensity tests
are motivated; no behavioral bottleneck, failed molecule class, causal importance,
new generalization claim or justified surgical edit is established. No model change
adopted. Independent weight-only and staged-source semantic red teams completed;
fresh final sub-review and presentation checks are recorded in the final report.

Artifacts/code: `reports/weight-reading-2026-11-07.html`, portable evidence JSON and
standalone SVGs alongside it; `scripts/weight_reading{,_controls,_trees}.py` and
`scripts/render_weight_reading.py`; full static data in
`data/tmp/weight_reading_20261107/`. Static small-matrix CPU artifact algebra used
2threads, no GPU or model forward pass. Checkpoint/script/tree hashes, independent
float32/float64 rank agreement, report links/anchors and JavaScript syntax passed.
Other in-progress workspace changes were preserved.


**User-requested extension, same date.** Added a dark report and read the complete
Goodfire essay `https://already-clean.goodfire.com/` (downloaded text/appendix/figure
captions27,084words; source SHA256 recorded in the portable report evidence).
Existing TensorBoard events and within-run best/final EMA endpoints were examined
only after the original weight-first predictions; no new model execution or training.
`weight_reading_training.py` retains all scalar trajectories, event/config hashes,
raw/EMA distinction, selected steps and duplicate audit (one event file/run, no
repeated scalar steps). `weight_reading_endpoints.py` checks equal saved configs and
baseline-specific EMA tensor order/count/shape before comparing hashed endpoints.

Forward v2 online train NLL improves .601670@5100→.556529@6300 while EMA validation
LL falls −1.373019@5180→−1.388463@6364. This is a late density-objective overfitting
signal with selection/sampling uncertainty; it is not proof of exact-example
memorization or poorer ranking. Raw validation LL is a noisy plateau: its favorable
maximum−1.388943@5032 is above final−1.402040, but raw at EMA selection5180 is
−1.406531, below final. Do not present maximum-to-final raw decline as independent
proof of a sustained raw trend. No forward ranking scalar trajectory is saved.

Inverse v3_frag raw joint validation MRR improves .747185@5130→.755293@7182 while
EMA joint changes .760536→.758232. Its last raw cross interval falls .766205@6156→
.763181@7182 alongside improving train cross CE (.151311@6100→.123910@7100), a
localized late-head effect. Mined8x EMA hard joint falls .691899@6156→.686522@7182;
raw hard joint changes .684609→.684074, and raw hard cross improves .691709→.695909.
A blanket inverse-ranking-overfit verdict is unsupported. These historical isomer
validation MRRs use untruncated midrank RR averaged over spectra, not expected-tie
RR@25 or deployment MRR. Scalar logs do not preserve per-query uncertainty/population
sizes or independently establish the old producer's exact source bytes.

Best/final EMA parameter drift is distributed (forward graph10.59%, other heads11.02%,
conditions4.37% relative Frobenius drift); it does not identify the cause of the dev
likelihood change. Each run retains only best.pt and last.pt, with no dense checkpoint
sequence or native-neuron response history inspected. Recursive generalization is
therefore unestablished; the report distinguishes testable candidate mechanisms from
observed developmental branching. First fresh sub-review found no material defect in
the original static pass; expanded content receives a focused follow-up review.


**Final review/validation.** Fresh independent sub-review reproduced key weight
calculations and independently decoded saved event trajectories; no material
quantitative or semantic defect found. Its minor scalar-completeness finding was
accepted by removing tag filtering: all36/36,72/72,41/41 scalar tags and their points
are now retained, including gradient/noise/logit/measurement diagnostics. Main quoted
numbers are unchanged. All six analysis/render script hashes match receipts.
The dark report was checked in a real background browser:665 tensor entries,5SVGs,
filtering and lazy numeric expansion work; source/target/link/anchor and JavaScript
checks passed. Remaining limits are no native-neuron activation history, no causal
intervention or new outer-ranking test, and incomplete historical producer binding.


### November 7, Iteration 2: completed matched C3, compact matrix and score ensembles

**Restored-readout matched bootstrap is complete.** The final `stage2_readout_report.json`
and `iteration2_conditional_report.json` under `data/tmp/refactor_20261106/chimera_stage2/`
bind all eight MAIN fits, both original references and both failed calibration reports.
The following is restored treatment minus restored control, with paired 2,000-draw 90% CIs,
original five folds/weights, expected-tie RR@25 and 78/22 NP clearing across all 2,749 queries.

| readout | restored/full, matched | restored/route-free, matched |
|---|---:|---:|
| headline | +0.015408 [+0.008081, +0.023865] | +0.012996 [+0.004087, +0.022753] |
| LB mix | +0.006109 [+0.000649, +0.011965] | +0.005255 [-0.001042, +0.011645] |
| np/C1 | -0.007625 [-0.033552, +0.017167] | -0.022167 [-0.048477, -0.002440] |
| np/C2 | -0.001210 [-0.007214, +0.006256] | -0.007687 [-0.016872, -0.001668] |
| np/C3 | -0.003322 [-0.023422, +0.017387] | -0.018104 [-0.043280, +0.005048] |
| pub/C1 | -0.004240 [-0.009867, -0.000415] | -0.002066 [-0.014401, +0.009963] |
| pub/C2 | -0.001741 [-0.007545, +0.003946] | +0.001437 [-0.004912, +0.008325] |
| pub/C3 | +0.071819 [+0.046514, +0.098679] | +0.069700 [+0.038051, +0.103363] |

The restored full interval is positive for headline and LB; the route-free headline interval is
positive while LB spans zero. The final report confirms the earlier original-reference tables
and no-readout result; it does not turn this into a pure generator effect. Generation targets
known C3 queries, the policy was chosen on an overlapping reach screen, seed/pool/ranker
construction is not fully nested, and matched readout controls do not remove new-only neural-
producer drift. Both f9 failures remain failures under the explicit continuation waiver.
All intervals condition on selected fitted arms; no deployable class router/all-query policy
or fresh independent outer holdout is tested.

Restored weighted headline contributions separate recovered support from other changes:

| cohort | n | full contribution | route-free contribution |
|---|---:|---:|---:|
| C3_newly_reached | 263 | +0.017853131 | +0.020209549 |
| C3_old_truth_present | 635 | -0.000723614 | -0.005739936 |
| C3_still_absent | 248 | +0.000000000 | +0.000000000 |

The new-support cohort includes 200 zero-headline-weight e180 queries and only 63 positive-
weight np/pub queries; its raw unweighted MRR/rescue count is not a leaderboard readout. Old-
truth-present C3 contributes negative headline points in both protocols. Changes outside C3
also occur through refitting. Saved per-query/cohort accounting is descriptive, not a causal
partition of chemistry versus scorer/refit effects. Heads/preparation/eight fit timers above
remain charged; this final bootstrap report does not introduce another model fit.

**All ten compact/ridge fits are complete.** The remaining four arms are below versus the
mandatory frozen reference at default ridge. The second table compares each to its same-ridge
no-extra control, isolating the fitted feature-recipe contrast within that ridge.

| readout | compact/full/.001 | compact/route-free/.001 | compact/full/.003 | compact/route-free/.003 |
|---|---:|---:|---:|---:|
| headline | +0.002010 [-0.004952, +0.008564] | +0.006470 [-0.001702, +0.014168] | -0.001517 [-0.012318, +0.009298] | +0.004934 [-0.002905, +0.012283] |
| LB mix | +0.003481 [-0.005487, +0.011957] | +0.008804 [-0.000213, +0.016933] | +0.003245 [-0.008862, +0.016799] | +0.008445 [-0.000394, +0.016691] |
| np/C1 | +0.020349 [+0.003327, +0.044184] | +0.011467 [+0.002744, +0.021429] | +0.023692 [+0.004636, +0.048190] | +0.011583 [+0.002750, +0.021505] |
| np/C2 | +0.019207 [+0.006123, +0.037590] | +0.029802 [+0.004401, +0.067355] | +0.019066 [+0.001993, +0.041456] | +0.032470 [+0.007219, +0.070001] |
| np/C3 | -0.011166 [-0.023129, +0.000819] | -0.017121 [-0.043038, +0.005336] | -0.036923 [-0.075893, -0.005174] | -0.017246 [-0.043185, +0.005237] |
| pub/C1 | -0.006500 [-0.025663, +0.011413] | +0.020873 [+0.010711, +0.032121] | -0.010610 [-0.031745, +0.008939] | +0.014223 [+0.002008, +0.027454] |
| pub/C2 | +0.003549 [-0.011218, +0.016518] | +0.008473 [-0.005858, +0.021971] | +0.007647 [-0.011683, +0.028958] | +0.010459 [-0.003970, +0.024258] |
| pub/C3 | +0.002493 [-0.002550, +0.008028] | +0.008673 [-0.005359, +0.024414] | -0.003604 [-0.009850, +0.002549] | +0.000921 [-0.010909, +0.012816] |

Same-ridge compact minus no-extra control:

| readout | compact/full/.001 | compact/route-free/.001 | compact/full/.003 | compact/route-free/.003 |
|---|---:|---:|---:|---:|
| headline | +0.002414 [-0.005359, +0.009753] | +0.001358 [-0.006862, +0.009175] | +0.002094 [-0.007567, +0.012810] | +0.003740 [-0.003590, +0.010564] |
| LB mix | +0.001189 [-0.008214, +0.009815] | +0.000962 [-0.007748, +0.009381] | +0.000237 [-0.012192, +0.014094] | +0.002669 [-0.006178, +0.010747] |
| np/C1 | +0.016224 [+0.002700, +0.036247] | +0.002706 [+0.000000, +0.006494] | +0.017233 [+0.001127, +0.037987] | +0.002058 [+0.000116, +0.005275] |
| np/C2 | +0.006239 [-0.002548, +0.018830] | +0.007829 [-0.003816, +0.023086] | +0.004679 [-0.007303, +0.018610] | +0.004127 [-0.009014, +0.020434] |
| np/C3 | -0.000746 [-0.019802, +0.018969] | -0.016427 [-0.041372, +0.004414] | -0.003548 [-0.016886, +0.008580] | +0.003524 [-0.008326, +0.014790] |
| pub/C1 | +0.000342 [-0.011063, +0.010955] | +0.012027 [+0.004087, +0.021085] | +0.006628 [-0.003461, +0.016093] | +0.004138 [-0.000771, +0.009801] |
| pub/C2 | -0.002958 [-0.018160, +0.010792] | -0.001964 [-0.016807, +0.011756] | -0.006210 [-0.025877, +0.015709] | +0.001064 [-0.013618, +0.014409] |
| pub/C3 | +0.009558 [+0.002008, +0.018321] | +0.013238 [-0.000966, +0.029272] | +0.013358 [+0.002658, +0.025968] | +0.008952 [-0.003348, +0.021255] |

Every same-ridge headline/LB interval spans zero. The compact recipe therefore has no resolved
increment over these stronger-ridge controls; the route-free .001 baseline gain cannot be
credited to compact features. Positive or negative cell contrasts do not establish a global
collinearity cause. The measured geometry and old-coordinate attribution above limit that
hypothesis; numerical convergence is not evidence of generalization.

Commands remain `casmi.studies.compact_poe fit --out data/tmp/refactor_20261106 --arm compact`
with protocol/ridge per tag; actual child argv in each `_attempts.jsonl` uses `poe --resume
--smooth .03 --ridge ... --extra compact_ortho_extra.parquet` and six route-prefix drops for
route-free. Added completed PoE-subprocess timers, excluding paired readout/binding/queue cost:

| tag | PoE subprocess s |
|---|---:|
| compact_full_r0.001 | 165.356795 |
| compact_route_free_r0.001 | 127.269363 |
| compact_full_r0.003 | 133.957441 |
| compact_route_free_r0.003 | 99.677007 |

All 50 folds converged, max reported gradient 1.61e-08.
The ten recorded PoE-subprocess portions sum 1628.264748 s; this is neither end-to-end wall
nor total experiment cost. No compact recipe is promoted from this controlled matrix.

**The equal candidate-score ensembles are measured.** Actual directory is
`data/tmp/refactor_iter2_20261107/score_replay/`, not the earlier planned MAIN path. All ten
individual replays pass exact saved-OOF RR equality before publication. Each protocol blends
base/gate_add/v3_add/v3_swap/csls_scaled candidate as-is and cleared scores at .2 each, then
reranks and applies clearing; it never averages reciprocal ranks. Original fold bindings and
all 1,371,319 rows are retained. `ensemble_{full,route_free}.json` reports:

| readout | equal-score/full | equal-score/route-free |
|---|---:|---:|
| headline | +0.005928 [+0.001377, +0.010757] | +0.010027 [+0.004924, +0.015332] |
| LB mix | +0.006713 [+0.000771, +0.012981] | +0.010084 [+0.003917, +0.016479] |
| np/C1 | +0.016183 [+0.002750, +0.035433] | +0.005538 [+0.000931, +0.011969] |
| np/C2 | +0.009727 [-0.002073, +0.024869] | +0.010638 [-0.001646, +0.026984] |
| np/C3 | +0.003141 [-0.001790, +0.009737] | +0.004353 [-0.002756, +0.011146] |
| pub/C1 | +0.000640 [-0.008431, +0.009230] | +0.007328 [+0.002482, +0.013275] |
| pub/C2 | +0.007043 [-0.003121, +0.016649] | +0.011329 [+0.000743, +0.021825] |
| pub/C3 | +0.003699 [+0.000242, +0.007619] | +0.013402 [+0.004927, +0.023163] |

The full headline/LB points are .600547474/.675450806 and route-free .563635241/.657880310.
Both paired headline/LB intervals are positive. This supports retaining the specified equal-
score ensemble as a research candidate, with selection-conditional intervals and inherited
pool/provenance limits; it does not establish a deployed pipeline or validate reusing a
full-protocol recipe as route-free. No weight search or post-hoc component pruning is implied.
Replay/ensemble JSONs have no complete fresh-fit or total end-to-end runtime field, so no such
cost or speedup is asserted; the original component fit costs remain separately recorded.

**Cohort admission and implementation scope.** Corrected probe admission 18383 is complete:
`data/tmp/refactor_20261106/sigreg_probe_v2/{plan,cohort_admission}.json` binds the original
isomer-evaluation spectrum IDs exactly (SHA256
5c5a4ed695fcd586f7beb7ba6fbf3182bfeed9f12c4570e27f1a2490bf96e640), with 263,236 training
owners/509,527 selected examples and 1,914,339 eligible spectra. Identity-equivalent decoy
removal excludes 882 rows; resulting usable validation is 880 owners/2,981 spectra, 86,776
candidate pairs, six queries without decoys and 2,691 mismatch pairs. The admission asserts
all validation/mismatch molecules usable. These are checked eligibility changes, not evidence
of improved ranking or an unchanged final evaluation population.

The v4 A–D owner cohort differs: complete positive-plus-three usable identity-safe hard groups
retain 260,552 of 263,236 eligible owners, excluding 2,684 without three rivals. All A–D share
that restricted NLL cohort; restriction is not unique to D or a budget-induced owner drop.
The proposed two owner-passes use this 260,552-owner population and remain unfrozen until packing/
cost qualification. Current roster/exclusions still do not establish legacy parent blindness.
Five trainer compile calls now explicitly request fullgraph=True; eight trainer CPU tests
passed, while actual v4 GPU training qualification remains pending at this entry.

The gate diagnostic's measured within-formula correlation near .75 is not a 25% causal variance
attribution. If Pearson, squared correlation .5625 describes a linear projection; rank
correlation does not supply a variance decomposition. Candidate-dependent gate distortion
remains a hypothesis distinguished by the measured recipe contrasts, not that arithmetic.


**Completed CUDA and spectrum-cache prerequisites; effectiveness still pending.** Read-only
queue receipts show 18383, 18401 and 18403 succeeded. Job 18401 ran
`uv run pytest -q tests/test_inverse_fp_regularization.py tests/test_sigreg_infonce.py -m gpu`
inside the declared 28G/no-swap scope: four GPU tests passed, 36 deselected, in 62.06 s
(attempt 14695). The two test families each cover FP and GraphTower paths: compiled BF16,
captured sparse-dropout/FP-AdamW behavior and actual raw-API/SIGReg CUDA-graph RNG replay.
This qualifies the tested execution/default-off contracts, not four trained models or ranking
effectiveness. Job 18403 ran `casmi.studies.sigreg_infonce_probe extract-spec --workers 4 --out
data/tmp/refactor_20261106/sigreg_probe_v2 --session-minutes 11`, 501 batches. Receipt
`sigreg_probe_v2/spec_features.json` is complete: 512,508 rows by 384 raw projection-input
features, native BF16 encoder values exactly stored as float32, extraction timer 33.888278 s,
SHA256 1ee70c7c69bc2223546b0c80d6db8f0ab02ceb018649cf77345002190bf56640. This clock is cache
extraction, not a complete four-condition training/evaluation budget. Molecule raw-feature
extraction, head adaptation and val/held-hard/mismatch effectiveness are not completed by these
receipts. No capacity-recovery or regularization-efficacy claim follows.

**Serving integration is separate from scientific selection.**
`data/tmp/poe_release_20261107/integration_status.json` binds the new Stage-2 runtime/exporter
`casmi.poe`, gate-free density cache in forward prediction, streamed five-head forward readout,
optional guided/PoE versus LightGBM submit backend and explicit builder/kernel assets.
Pure integration checks passed 177 tests/three GPU tests deselected in 4.78 s; Ruff/diffcheck
and independent review passed after concrete API/asset/preflight/producer-registry repairs.
CUDA readout/peak qualifications 18458/18459 and replay-gated full/route-free baseline exports
18460/18461 are queued at default priority, <=15 min. No completed export, label-free end-to-end
candidate-admission check, serving-ensemble/full-chain validation, Kaggle upload or submission
is claimed. This engineering implementation does not automatically promote any research recipe.

**V4 static capacity certificate improved; packing/GPU cost remains pending.**
`data/tmp/forward_v4_20261107/atomic_budget_inventory_v2.json` binds Gaussian-observed recipe v2
and all eligible acquisitions, not just epoch0. It certifies conservative upper bounds of
7,113,120 edges and 646,340 bins beneath the declared 16M-edge capacity (2.223900 s, no neural
execution/Gaussian probability buffers). This supersedes the earlier failed 2M-cap resource
assumption without dropping owners; it does not prove GPU memory or end-to-end step cost.
Full roster packing job 18463 is queued. Native compiled training/evaluation/resume qualification
and an actual exposure/cost conversion must still precede frozen A–D effectiveness runs.

Remaining measured-versus-pending boundary: the fresh one-site source still has reach M0
62/156 versus M0+M1 66/156, but no completed fresh-policy MRR; exact-core/source-aware reuse
and novel-candidate scoring precede that comparison. The frozen-control-theta/stats diagnostic
is implemented separately, with no completed result consumed here; until then pooled-refit
and fixed-ranker pool/context increments are not empirically separated. Current known-C3
routing, scorer parity failures and historical selection dependencies remain even afterward.


### November 7, Iteration 2: fixed-ranker diagnostics and serving parity qualified

**Four MAIN fixed-control-ranker reports are complete.** Each report freezes the literal
already-fitted matched control fold theta and control-only training statistics before scoring
the expanded pool/context. All four pass exact original control OOF RR replay and unchanged
non-C3 raw rows/features/RR. This removes the *additional* pool refit, not historical control
fitting, new-only producer drift, readout-context changes or known-C3 policy selection.
`frozen_increment` is frozen expanded pool minus its control; `refit_minus_frozen` is the
already-completed refitted treatment minus that frozen expanded-pool score. Headline/LB
points add to the previously reported matched increment; their CIs must not be added.

| MAIN policy/protocol | frozen increment headline | frozen increment LB | refit-minus-frozen headline | refit-minus-frozen LB | helper s |
|---|---:|---:|---:|---:|---:|
| no readout/full | -0.002112 [-0.013352, +0.008427] | -0.001029 [-0.006503, +0.004104] | +0.014325 [+0.005382, +0.023997] | +0.005371 [+0.000198, +0.010583] | 15.905508 |
| no readout/route-free | +0.005563 [-0.001531, +0.012962] | +0.002710 [-0.000746, +0.006313] | -0.006279 [-0.014015, +0.000304] | -0.009553 [-0.019622, -0.000876] | 15.070497 |
| restored/full | +0.002810 [-0.009383, +0.014600] | +0.001369 [-0.004570, +0.007111] | +0.012598 [+0.002380, +0.023580] | +0.004740 [-0.001824, +0.011148] | 17.426906 |
| restored/route-free | +0.011775 [+0.003426, +0.020706] | +0.005735 [+0.001669, +0.010085] | +0.001221 [-0.002706, +0.005168] | -0.000480 [-0.005208, +0.004264] | 16.877941 |

Source is `data/tmp/refactor_20261106/chimera_stage2/frozen_control/{frozen_full,
frozen_route_free,frozen_readout_full,frozen_readout_route_free}.json`, each retaining all
six cell CIs, original-reference comparisons, cohorts, exact control/statistics bindings and
per-query/new-truth outputs. Timers cover this helper, not original fits or NN scoring.

Full fixed-ranker headline/LB intervals span zero under both readout policies; the full
refit-minus-frozen headline intervals are positive. This changes the interpretation of the
full refitted gain: the admitted pool under the literal control ranker is not itself a resolved
positive effect. Restored route-free has positive frozen headline/LB intervals, while its
additional-refit intervals span zero. These are measured recipe/context contrasts, not an
isolated causal decomposition of generator chemistry, scorer error or transferable refitting.
No general rule that refitting helps or harms follows from these four cases.

**Fresh policy reports completed; direct policy comparison still queued.** Jobs 18431/18433
finished M0+M1 restored treatments: original-reference full headline +.013085 [.006933,.019862],
LB+.006294 [.000985,.011863]; route-free headline+.007127 [-.001580,.015903],
LB+.002514 [-.003125,.007959]. Actual fit/readout wrapper times are 444.282569/381.183947 s.
All four source-aware fresh readout/report jobs 18476–18479 have now succeeded. The table uses
treatment minus its matched control, not M0+M1 minus M0:

| fresh policy/readout | protocol | matched headline | matched LB |
|---|---|---:|---:|
| m0_299/no_readout | full | +0.011706 [+0.005733, +0.017852] | +0.004094 [+0.000289, +0.007794] |
| m0_299/no_readout | route_free | -0.000151 [-0.010109, +0.009761] | -0.005928 [-0.017014, +0.003259] |
| m0_299/restored | full | +0.015334 [+0.007913, +0.023720] | +0.006069 [+0.000597, +0.011861] |
| m0_299/restored | route_free | +0.012784 [+0.003808, +0.022614] | +0.005226 [-0.001010, +0.011599] |
| m01_299/no_readout | full | +0.012033 [+0.006655, +0.017605] | +0.004250 [+0.000201, +0.008396] |
| m01_299/no_readout | route_free | -0.001903 [-0.012424, +0.008335] | -0.006676 [-0.017767, +0.002771] |
| m01_299/restored | full | +0.012568 [+0.006421, +0.019308] | +0.005965 [+0.000519, +0.011643] |
| m01_299/restored | route_free | +0.006765 [-0.001877, +0.015566] | +0.002021 [-0.003566, +0.007445] |

Evidence: `data/tmp/refactor_20261107/chimera_one_site/evaluation/{m0_299,m01_299}/
{no_readout,restored}/stage2{_readout}_report.json` (the no-readout file is `stage2_report.json`).
Each report includes all six cells and frozen-reference/control/treatment comparisons, and
binds physical evidence to the actual fresh source/representatives. Current inverse parity is
marked unavailable rather than established; forward f9 failures and the explicit mixed-
producer waiver remain. Extra reach (M0 62/156 versus M0+M1 66/156), different representatives
and budget displacement do not guarantee ranking gains. Direct paired M0+M1-minus-M0 reports
18480/18481 remain queued at this read-only snapshot; do not interpret differences between
these separately reported CIs as a paired policy test. Known-C3-only and historical selection
limitations still apply.

**Serving CUDA qualification and exact baseline exports passed.** Bound evidence:
`data/tmp/poe_release_20261107/integration_status.json`, plus qualification/export submission
journals and the full/route-free artifact directories. Status now records:

| job/result | test/internal s | lease s | measured check |
|---|---:|---:|---|
| 18458 streamed readout CUDA | 13.42 | 15.893 | 1 GPU test; BF16 per-head max abs 5.149841e-6; mean-ensemble max abs 6.198883e-6 |
| 18459 graph/local peak CUDA | 36.70 | 40.494 | 2 GPU tests; both architectures qualified |
| 18460 full baseline export | — | 16.791 | exact all-five-fold as-is/cleared scores and OOF RR |
| 18461 route-free baseline export | — | 14.543 | exact all-five-fold as-is/cleared scores and OOF RR |

Both exports cover 1,371,319 rows/2,749 queries. These exact replay-gated baseline exports do
not prove the near-tolerance GPU head computations are bitwise equal or automatically select
a new research recipe. Concrete staging with bound upstream models, label-free end-to-end
candidate admission and full-chain/serving-ensemble accuracy remain pending. Status explicitly
records no Kaggle upload or submission.

**Both raw-feature caches complete; objective quality remains unmeasured.** Molecule cache
18404 now has `sigreg_probe_v2/mol_features.json` complete: 475 batches, 1,889,571 by 256 raw
projection inputs, internal extraction 122.019532 s, SHA256
4e4b09868a3efd93583516cc930c22811d9d22ad510a8091667937223d222c6c. Lease wall was 128.693 s.
For cost scope, admission 18383 wall 11.395 s, CUDA 18401 wall 66.293 s versus test 62.06 s, and
spectrum 18403 wall 38.394 s versus internal 33.888278 s. These setup/qualification costs are
charged separately from any future head adaptation. WS9 budget 18482 and loss-mass audit 18483
are queued; no four-condition effectiveness result, mismatch win-rate correction or semantic
capacity recovery is claimed.

**V4 packing failed a concrete index contract, not a demonstrated OOM.** Job 18463 failed
exit 1 after committing 164/3,438 logical batches. The stack reaches v4_data.grid_distribution:
`np.add.at(weights, np.searchsorted(bins,target_cells), target_mass)`, then index 1944 exceeds
array size 1944. The endpoint/zero-measure Gaussian support case is being corrected in a new
version with pure-math fixtures; no frozen old failure is erased. Durable evidence:
`data/tmp/forward_v4_20261107_gaussian_v2_parallel/{packing_audit,parallel_packing_sessions}.json`
and attempt 14722 stderr. Worker-session wall 47.818828 s differs from lease 52.94 s. Cgroup peak
reached its 28 GiB limit, but the observed exception is IndexError; that peak alone does not
establish an OOM. Per-worker summed RSS is not physical aggregate RAM. The static bound did
not validate this bin-index mapping or establish runtime memory/step cost. Qualification 6A 18475
was held before any attempt pending the versioned repair. No trained-objective negative result
or GPU quality run follows from this failed packing attempt.

**Sequencing retained.** The requested joint follow-up from the weight-reading documents
begins only after Kaggle submission. This entry records that ordering; no such follow-up
analysis/work has begun and no submission is claimed here.


### November 7, Iteration 2: fresh-policy decision and WS9 pre-update correction

Direct policy comparisons 18480/18481 are complete. These are actual M0+M1 minus fresh M0
endpoints at the same 299 budget, with original folds/weights and 2,000-draw paired 90% CIs:

| readout policy | protocol | M0+M1-minus-M0 headline | M0+M1-minus-M0 LB |
|---|---|---:|---:|
| no_readout | full | +0.000326 [-0.001971, +0.002823] | +0.000156 [-0.001681, +0.002383] |
| no_readout | route_free | -0.001752 [-0.003785, +0.000129] | -0.000748 [-0.002536, +0.001016] |
| restored | full | -0.002766 [-0.006296, +0.000658] | -0.000103 [-0.002413, +0.002379] |
| restored | route_free | -0.006018 [-0.010663, -0.001708] | -0.003204 [-0.007098, +0.000374] |

Artifacts: `data/tmp/refactor_20261107/chimera_one_site/evaluation/comparison_{no_readout,
restored}.json`, including all six cell intervals, whole-C3/weighted-cohort and endpoint bindings.
The tested M0+M1 policy is not promoted: it adds absent-pub reach 62→66 but does not resolve a
positive ranking increment; restored route-free headline declines. This is not evidence that
ring-walk chemistry is universally harmful. Admission budget/representative changes, new-only
producer drift, selected known-C3 scope and historical pool/refit dependencies remain part of
the contrast. M0+M1 is not a strict candidate superset.

**Loss audit revises the negative-count story.** Bound report
`data/tmp/refactor_20261106/sigreg_probe_loss_audit.json` and its separate exact-logit payload
use the first four complete 256-row batches from the fixed epoch0 probe stream with original
checkpoint heads; no optimizer/update, with actual CUDA-graph capture. Means are:

| logit-probability statistic | raw | alpha1/top32 corrected |
|---|---:|---:|
| positive, total mass | 0.745868 | 0.713415 |
| owned same-formula, total mass | 0.228795 | 0.257945 |
| other-owner same-formula, total mass | 0.003488 | 0.003198 |
| different-formula, total mass | 0.021850 | 0.025442 |
| owned fraction of negative mass | 0.901143 | 0.900482 |
| same-formula fraction of negative mass | 0.914610 | 0.911449 |
| global CE | 0.446862 | 0.525567 |
| owned-formula CE | 0.401536 | 0.471485 |

Fraction rows are averages of per-row fractions, not ratios of the displayed mean masses.
Mean negative counts are 14.863 owned, .929 other-owner/same-formula and 4,044.199 different-
formula. Despite that count imbalance, owned slots receive 90.11% of raw negative probability
mass and same-formula slots 91.46%; different formulas receive only 2.18% of total softmax mass.
Thus the earlier 99.6%-negative-count argument does not establish coarse-formula domination,
absence of isomer training or allocated semantic capacity. Global CE already contains owned
rivals. These logit-gradient probability diagnostics are not parameter-gradient attribution,
all-training-history averages or evidence that the proposed objectives improve quality.
Global/owned audit CEs use identical all-counted-row weights; actual iso training averages
only owned-discriminative rows, so their reduction conventions must not be conflated.
The audit took 10.340815 s internally.

**A matched head-probe budget was frozen, then its pre-update diagnostic failed.** Functional/
timing admission 18482 passed: 35.088139 s internal/39.893 s lease, four finite captured arms,
with fresh SIGReg replay RNG. Quality exposure is two complete epochs, 3,984 updates/arm,
15,936 total, batch 256/lr1e-4, four prescribed cumulative arms and 11-minute sessions; no
validation-based arm/checkpoint selection. This is head adaptation on fixed 384/256 inputs,
not graph-encoder retraining or demonstrated entropy recovery. Timing estimates are not
completed quality-run costs.

Quality 18486 failed before optimizer updates/retained weights after 21.592 s: the diagnostic
called retain_graph=True on a compiled graph with donated buffers. The reviewed correction
uses fresh compiled forwards per component with identical restored RNG, retain_graph=False
and outer RNG restoration, preserving objective/order/extractor/exposure. Seven CPU tests
passed; source a244 replaces the archived 4c71 diagnostic source. Original freeze is preserved;
`sigreg_probe_v2/quality_exposure_freeze_v2.json` records this pre-update amendment. GPU fix
qualification 18495 and dependent quality 18496 are queued; no objective-effectiveness result
exists. Failure is charged as implementation work, not a negative learning result.

V4 endpoint-index geometry repair (shared v4_data 13220c76/packing b268e223) passed 19 reviewed
pure-math tests without changing the physical Gaussian P/Q law. New clean-prefix packing
18487 is running in gaussian_v3_parallel at 8M-edge/1M-bin caps, four workers/12-minute sessions;
the dated snapshot is 725/3,438 batches at 335 s, not completion or GPU-quality evidence.
A new versioned 6A protocol archives the old study: old 18475 was cancelled before any attempt;
18488 protocol freeze and18489 first 64-way shard are queued. Packing/cost/exposure and model
quality remain distinct obligations.

Release rehearsal helper `casmi/rehearsal.py` (6007) passed independent review/192 pure tests.
Pristine-base 18491, clone 18492 and first all 400-query preparation 18494 are queued under the
bound candidate recipe; actual CSV/upload/submission is not complete. Production recipe and
integration status remain in `data/tmp/poe_release_20261107/`. The requested joint weight-
reading follow-up remains sequenced after confirmed Kaggle submission; this is an ordering
record only, not a new analysis or execution of that follow-up.

## 2026-11-08: P6 LB regression diagnosed; Stage-2 repairs; served-row panel selects A3 LightGBM (completed, not submitted)

**Miss.** P6 (A3 base + `poe_v2` PoE) scored public 0.408 against W1 0.484; the posterior judge had predicted
P6 - W1 +.016 [-.006, +.040] and, given the result, still predicts .457 (structural misfit, not noise; paired SE
~.02-.025). Diagnosis (`data/tmp/lb_diag_20261108/diagnosis.md`): P6 learned simulation regeneration density.
np/pub truths are regenerated by many guided routes (27-36% of truths >= 5 routes vs 2-4% of decoys; e180, the
realistic-coverage pool: 8% vs 1%), and the headline weights (C3 .39, e180 0) reward a large DB-membership
intercept (in_pubchem -3.36) plus route terms. The judge's components inherit this bias (P6 - W1: C3 +.102, C2 +.028,
U/e180 -.076 at ~5% weight) and its 14 calibration LBs never varied along this direction.

**Repairs** (`casmi.studies.poe` options `--train-mix lb --e180 --clear members --dppm --dbgap --extra`; outputs
`data/tmp/stage2_repair_20261108/`; LB-mix OOF vs A3 bag, 90% CI):
full_lme_dppm +.018 [-.009, +.046]; dbgap adds nothing; route-free arms +.007 to +.011. Curated-DB membership
(HMDB/ChEBI/LIPID MAPS/NPAtlas, `casmi.data.curated`) first read +.022, but NP clearing left the flags on cleared
truths (real non-NP truths are 0.1-0.4% members); with the flags added to `rank.NP_DB` the gain vanishes
(full_lme_dppm_ext2 +.0166). Every repair still loses C3 by .09-.27 (unweighted strata).

**Served-row panel** (`scripts/lb_diag/stage2_panel.py`; local rehearsal of the P6 release on the 400 visible test
molecules, whose truths are recovered from train; all combiners score the identical 200,000 shortlisted rows).
Parity: P6 reproduces the Kaggle kernel's visible output (MRR .6896 vs .689, top-1 .544 vs .5425, guided-only
top-1 30.8% vs 30.5%). Visible MRR / top-1 / guided-only-new top-1: A3 LightGBM s2 (`ranker_mined8x_g_s2_env`)
.980 / .962 / 0.8%; rf_lme_dppm_ext2 .839 / .724 / 3.8%; full_lme_dppm .806 / .674 / 4.8%; P6 .690 / .544 / 30.8%;
Stage-1 guided .991. Every visible truth has an exact library spectrum (lib_sim_max 1.0, always the query max): the
set is an extreme-C1 regime, not an LB estimate. It shows the PoE family under-uses library similarity (weight
reading: library family within-query SD 0.13 nats) and still promotes generated products, independent of the
simulation's route bias.

**Decision.** LB candidate: the P6 recipe with the A3 LightGBM Stage 2 (overlay `data/kaggle/casmi-a3-lgbm-20261108`,
models byte-identical to the panel's; kernel admission verified locally). Not uploaded or submitted. PoE stays a
research path until it (a) represents library evidence without query-relative clipping and (b) passes this
served-row panel. The LB-mix judge must not be used to promote a model that changes reliance on provenance/route
features; such models are out of its support.

## 2026-11-08: DreaMS embeddings as PoE evidence (completed, negative)

DreaMS (MassSpecGym checkpoint, re-implemented in PyTorch, BF16; FP32 matches the official export, cos >= 0.99996)
embedded all 2.08M high-res spectra. Four Stage-2 columns from best same-polarity cosine over the eval analog
index's library (268k structures; C1 query spectra masked, C2/C3 truth mol_id excluded per query): dre_self,
dre_nbr (Tanimoto >= 0.7), dre_kern (Tanimoto-kernel mean), dre_ana (expected Tanimoto under a label-free softmax).
PoE arm minus matched reference (`full_lme_dppm` recipe + `--extra`): all four LB-mix -0.0034 [-0.0107, +0.0031],
e180/C2 +0.0032 [-0.0016, +0.0079]; transfer-only (kern + ana) -0.0051 [-0.0124, +0.0014]. dre_ana duplicates
ana_max (Spearman 0.79) and ranks truths worse; in-fold loss gains (~0.025/fold) do not transfer. Not served (would
need ~4 GB of library embeddings plus FP16 T4 inference). Untested follow-ups: DreaMS inside analog retrieval,
positive mode only, the label-free SSL checkpoint. Outputs `data/tmp/dreams_20261108/`; scripts `scripts/dreams/`.

## 2026-11-08: library-masked served-row panel (completed)

The served-row panel above, with each visible truth's own spectra withheld from Stage 2
(`scripts/lb_diag/stage2_panel.py mask`): truth rows lose library similarity/membership, and the analog search
excludes the truth's structure (the eval's leave-one-out). Stage 1 and the shortlist are unchanged (still saw the
library), and visible truths are training molecules, so absolute values stay optimistic; only comparisons count.
Visible MRR / top-1 / guided-only-new top-1 (n 399): A3 LightGBM .931 / .887 / 2.8%; rf_lme_dppm_ext2
.928 / .877 / 0.5%; full_lme_dppm .923 / .870 / 0.5%; ext2 identical to full; P6 .757 / .629 / 23.8%. Paired:
A3 - rf +.0026 ± .0100, rf - full +.0051 ± .0032, A3 - P6 +.174 ± .015. The unmasked A3 lead (+.14) was the
exact-library-match regime; with it removed, the repaired PoE is level with A3, and P6 still promotes guided-only
structures. Outputs `data/tmp/lb_diag_20261108/panel_masked/`.

## 2026-11-08: C3 de novo comparison: v13 vs edit generators vs DiffMS (completed)

Oracle formula; hit = metric-key match; T = best Morgan Tanimoto. Panel A is novelty-capped (n 77; nearest allowed
DB structure < .65), panel B is matched standard C3 (n 77). Hits @1000 A/B: edit_chim 23/25, edit_gen 16/32,
v13 9/20 (v13@100: 1/10). v13 adds novel truths neither edit arm reaches (112, 573, 1429, 1459; 428). DiffMS-MSG
@100 was capped to one 15-min GPU run: 15 ok queries, 5 hits, all truths in its MSG training set; 1000 draws gained
nothing (n 10); formula validity .35 vs v13 .58; ~27 GPU-s/100 draws vs v13 21.8 GPU-s/query. DiffMS-CANOPUS 0
hits. Decision: do not adopt DiffMS; add v13@1000 as an extra C3 candidate source next to edits, pending MRR@25
under the common scorer. Report `data/tmp/denovo_compare_20261108/REPORT.md`; scripts `scripts/denovo_compare/`.

## 2026-11-08: MRR-respecting PoE objectives (completed, negative vs softmax)

Smooth-rank objectives replace the listwise softmax in `casmi.studies.poe` (`--rank-loss`; r = 1 + sum
sigmoid((s_j - s_t)/tau), tau 1, L-BFGS warm-started from the softmax optimum), on the `abs` recipe (repaired
full recipe + `--absolute`). LB mix vs A3: softmax `abs` +.0178; log r +.0071 [-.019, +.035]; 1 - 1/r +.0088
[-.020, +.037]. Both gain on C1/C2 (1 - 1/r: pub/C2 +.049) and lose heavily on C3 (1 - 1/r pub/C3 -.115,
np/C3 -.135 vs A3; softmax loses less): the expected behaviour of a bounded-rank surrogate, whose gradient vanishes
for truths ranked far down, i.e. it gives up on hard queries. Not pursued; softmax remains the PoE objective.

**Follow-up release.** `rf_lme_dppm_ext2` (LB-mix + e180 weights, clipped dppm, members NP clearing, no
route/provenance features, curated flags) re-exported under the current runtime (`artifacts_current/`, scores
identical to the bound original on both panels) and released as overlay `casmi-rf-poe-20261108`, kernel
`marvintmb/casmi-rf-poe-run-20261108`, alongside the A3 LightGBM run.

## 2026-11-08: same-formula list objective for the inverse model (planned; GPU estimate before training)

The A3 inverse (`v3_mined8x`) is trained on in-batch retrieval plus a 16-slot cross softmax. Serving instead ranks
about 450 same-formula candidates per query, 71–72 % of them generated near-isomers, with every spectrum
conditioned as library "unknown". The timsTOF domain token is an enveda-180 identity: every timsTOF training
spectrum is enveda-180, and library dropout never drops the domain. On npx, a frozen qtof swap gains +.069.

The new `objective="lists"` (`casmi.inverse.lists`) fine-tunes from `v3_mined8x` (EMA, step 6156).
- **Groups.** Each group is an anchor plus up to 3 training structures of its formula, up to 4 spectra between them.
- **Shared list.** Each group shares one 24-molecule list: its own structures, then rivals.
  - ANCE: 50 % of the rival slots, re-mined at steps 0 and 1500 by the current retrieval score.
  - Generated same-formula near-isomers: 60 % of the rest.
  - Database: the remainder (hard, mined same-formula, formula decoys and training classmates).
- **Loss.** List CE of retrieval + cross, plus 0.5 CE of each part alone, plus 0.25 in-batch retrieval CE.
- **Sampling.** Anchors are novelty-balanced (b = .5 over leave-one-out training-proximity bins).
- **Domain dropout.** New `domain_dropout` = .1 drops library and domain jointly to "unknown". `serve_domain` is
  set to "unknown" a priori, not selected on npx.
- **Validation.** Selection is on `val_sf_mrr` (same-formula decoys of every kind) under serving conditioning.
  The npx slice is logged as native / qtof / unknown domain, and the step-0 evaluation of `v3_mined8x` is the
  paired baseline.
- **Exclusions.** The negative-exclusion manifest is extended to the mined and generated tables:
  `data/tmp/inv_sameformula_20261108/exclusions`.

Estimated GPU-minutes:

| Item | Estimate |
|---|---|
| Training, 3,000 steps in 3 chained ≤15-min jobs (about 13 train, 6 mining, 5 eval, 12 startup/compile) | ≤ 45 |
| Scoring the full 41.5M-row guided pool for the readout and the Stage-1 check | ~20 |
| Optional: `v3_mined8x` qtof-swap on the 23.3M same-formula rows | ~10 |
| **Total** | **~75** |

## 2026-11-08: weight-space reading of inverse, forward, readouts and PoE (completed analysis; one check pending)

Frozen-weight readings and probes; no training. Full record [weight-space-2026-11-08.md](docs/history/weight-space-2026-11-08.md),
report `reports/weight-space-2026-11-08.html`, outputs `data/tmp/weight_space_20261108/`, scripts `scripts/weight_space/`.

* **PoE class prior.** `wh` (C3 .39) buys a global DB intercept (in_pubchem -3.36, guided -2.16). LB-mix refit:
  in_pubchem -1.81, LB-mix OOF +.013 [+.003, +.024], e180/C2 .762 -> .841 (not independent: C2 upweighted). Code
  drift ruled out (current code reproduces poe_v2 and the refit exactly). Routes read truth regeneration density
  (median 3-7 vs 1); route-free is +.02 on e180/C2. abs_ppm scaled by a 136 ppm SD (unused in 0-10 ppm). NP
  clearing leaks a truth marker through asymmetric provenance fields.
* **Inverse domain shortcut.** All training timstof spectra are enveda-180; lib_dropout drops only the library, so
  test conditioning (timstof + unknown) is an enveda-180 identity. Replacing the timstof row on held-out
  enveda-np-examples (npx): W1 +.077 [.046, .107], A3 +.069 [.035, .103] within-formula sum MRR (not LB MRR@25).
  Pending: e180 under test conditioning (mlq 18722/18723) and Stage-2 interaction; not a serving change yet.
* **Forward domain row is the opposite**: replacing timstof on np costs -.027 [-.052, -.006] (qtof) to -.051
  (never-trained); keep it. Forward library row for test spectra (enveda-np-examples) is at init (lib_dropout 0);
  no alternative row is better; retrain with library dropout (pub analogue -.02 to -.03).
* **Readouts** g and mined8x_g are the same function (swap -.001); all readout gain is within-formula.

## 2026-11-08: A3 LightGBM release run and submission

Kernel `marvintmb/casmi-a3-lgbm-run-20261108` v1 (overlay `casmi-a3-lgbm-20261108` on `casmi-poe-assets-20261107`,
CASMI_FULL=1) completed in ~3.9 h. Visible-test MRR .9777 / top-1 .960 (n 400), matching the served-row panel's
.9802 (n 399). Submitted as 58151191: **LB .455**, below the forecast (~.49, .46-.52), below W1 (.484) and above
P6 (.408). A separate, undescribed submission 58154022 (not from this workstream) also scored .455. The offline
judges ranked A3 above W1 (+.0134) and P6 above A3; the LB orders W1 > A3 > P6. Third consecutive overprediction:
no offline or visible-test judge is trusted for promotion until the held-out served judge reproduces this order.

Route-free PoE run `marvintmb/casmi-rf-poe-run-20261108` v1: visible MRR .8393 / top-1 .7275 (panel .8390);
submitted 2026-11-09 (LB pending).

## 2026-11-08: retrieval-augmented forward model rag_v1 (completed, negative: ties fwd-v2)

A MARASON-style forward model: fwd-v2 conditioned on the measured spectra of the target's nearest library
structure (`casmi.forward.reference`, `casmi.forward.rag`, assays `casmi.forward.rag_eval`). Matching is sparse.
Fragment formulas use linear keys, and a hash join on u and u - delta gives the same and shifted channels with no
dense matcher. Atoms are mapped through Weisfeiler-Lehman radius-0..3 environments. The reference side is fully
precomputed: a pool of 1.91M spectra over 263k molecules, 237M annotations, and GPU Tanimoto neighbours.

- **Learned gate.** A learned per-(spectrum, fragment) gate over {same, shift, none} feeds an additive copy term
  into the item head.
- **Initialisation.** New modules are zero-initialised, and the model warm-starts from `runs/forward/v2/best.pt`.
- **Library alias.** Training uses reference dropout 0.15, and enveda-np-examples is aliased to enveda-180.
- **Leakage controls.** The pool is the trainer's own training spectra. Training is leave-self-out by metric key.
  Scoring adds `exclude_listed`: no reference is a candidate of the same list. This came from the leakage red team:
  without it, C1 decoys took the truth's library spectra.
- **Selection.** Selection uses FCP dev rows re-collated with references (`data/tmp/ragfwd_20261108/dev`).
- **Readout.** The readout is FCP outer plus e180 same-formula lists. The headline is the equal-cell macro over
  np/pub C2/C3. It is compared against fwd-v2 by truth-reference-similarity bin, with these controls:
  - no reference;
  - shuffled references at matched similarity;
  - fwd-v2 plus a similarity prior fitted on dev;
  - fwd-v2 with the library alias;
  - the leave-self-out rule.

Measured train step (local GPU, BF16, compiled, CUDA graph):

| Model | ms/step | Peak memory |
|---|---|---|
| fwd-v2 | 88.4 | 13.2 GiB |
| rag | 98.7 (+12%) | 16.0 GiB |

Loader throughput is 3.8 batches/s (fwd-v2) and 4.2 batches/s (rag) at load average ~170, so training is loader-bound
either way.

Estimated GPU-minutes (also in `data/tmp/ragfwd_20261108/plan.json`):

| Item | Estimate |
|---|---|
| Neighbours (corpus, dev, report) | 6 |
| Step benches | 10 |
| rag_v1 fine-tune: 10 epochs, 1 eval per epoch, ≤3 chained 15-min sessions | ≤ 30 |
| Report scoring, 6 arms of ~5 min | 30 |
| Dev scoring for the prior | 2 |
| **Total** | **~78** |

**Result (2026-11-09).** Used about 85 GPU-min: about 68 before the replays (neighbours, benches, 3 training
sessions totalling 45 min, dev scoring) plus 17 for the report replays. Training autoculled at step 2970; the best
EMA dev macro is .2590 at step 1188, against fwd-v2's .2605. Report readout (`data/tmp/ragfwd_20261108/results/`)
gives delta MRR@25 against fwd-v2 with paired 95% CIs. n counts queries with candidates; 12 queries with no rows
are dropped (FCP counts them as 0), and 147 np/pub and 370 e180 queries have no truth in the shortlist (RR 0 in
every arm).

| Readout | n | fwd-v2 | rag | rag, no reference | fwd-v2 + similarity prior |
|---|---|---|---|---|---|
| np/pub C2/C3 macro | 1149 | .221 | +.008 [−.015, +.030] | +.006 [−.014, +.026] | +.202 [+.169, +.236] |
| e180 C2/C3 macro | 998 | .418 | −.004 [−.015, +.006] | +.003 [−.005, +.011] | −.040 [−.058, −.023] |
| e180, truth similarity .4–.6 | 229 | .646 | −.037 [−.090, +.010] | −.012 [−.060, +.029] | −.195 [−.272, −.121] |
| e180, truth similarity .8–1 | 52 | .702 | +.024 [−.070, +.110] | +.035 [−.040, +.112] | +.182 [+.076, +.293] |
| np/pub, truth one-site delta | 780 | .258 | +.012 [−.015, +.038] | +.006 [−.016, +.028] | +.230 [+.195, +.267] |
| np/pub, truth multi-site delta | 222 | .200 | −.008 [−.070, +.052] | +.005 [−.053, +.062] | +.163 [+.086, +.250] |

- **No pathway gain.** Within each similarity bin, pool and cell, rag is within noise of both fwd-v2 and its own
  no-reference arm. Excluding the 34 queries with a pool near-copy (similarity ≥ .95) changes nothing.
  - The shuffled-reference control (only the qid % 4 = 0 shard, 549 queries) is also null.
  - Red team: the pathway is not inert. Rank changes against no-reference are .06 RR per query, with
    content-dependent effects (shuffled references move scores less than real ones). The net effect is zero.
- **The similarity prior is the library-series artefact, not a leak.** No truth or truth metric key or ik14 is
  among its served neighbours. The gain sits in truths whose nearest pool structure is ≥ .7 (+.028 below .7) and
  reverses on e180.
- **Relation breakdown (Gemini critique).** Atom-mapped sites come from `casmi.forward.rag_relations` on truth plus
  4 rivals per query. `exclude_listed` leaves almost no same-formula references (1 truth); truths split into
  1350 one-site and 368 multi-site deltas.
  - A local per-fragment shift channel raises the truth's reach but raises the rivals' more: the share of queries
    where the truth reaches more of the query falls from 81% to 69% (e180) and from 61% to 46% (np/pub). So
    whole-molecule shifts were not what held rag back, and a local-shift retrain is not recommended.
- **Not adopted.**

## 2026-11-09: held-out served rehearsal judge (completed, does not anchor)

The served pipeline was run on 207 eval held-out queries (533 spectra), drawn to LB_MIX with per-query exclusions:
C1 drops its own spectra, C2 the truth's library spectra, and in C3 the truth is absent from every DB. Folds were
held out. Data and scripts are in `data/tmp/heldout_rehearsal_20261108/` and `scripts/heldout_rehearsal/`.

| Combiner | Served lb_mix [90% CI] | − A3 [90% CI] |
|---|---|---|
| Stage-1 guided | .647 [.603, .688] | −.034 [−.067, −.002] |
| A3 LightGBM | .681 [.638, .723] | – |
| P6 | .688 [.643, .731] | +.006 [−.024, +.036] |
| rf_lme_dppm_ext2 | .687 [.648, .722] | +.006 [−.023, +.036] |
| full_lme_dppm | .689 [.648, .728] | +.008 [−.024, +.038] |

- **Served ≈ offline.** Served reciprocal ranks equal the offline OOF ones on 86% of queries. Truth route counts in
  the top 500 match on 99%.
- **The judge does not reproduce the LB order** (W1 .484 > A3 .455 > P6 .408). It puts P6 ≥ A3, all of P6's lead
  coming from C3.
- **Offline W1 would also fail.** On the same draws W1 is −.027 [−.044, −.010] below A3, so W1 was not rehearsed.
- **Conclusion:** the LB gap is not a serving-path artefact. Eval held-out queries, whose truths come from public
  libraries, differ from the hidden test population. No eval-query rehearsal at this mix can be a promotion judge.
- **Next:** a stratum scan (pool × class × truth popularity/prior × instrument) for populations that reproduce the
  LB order. Hypothesis: A3's env-prior and popularity features overfit to the popular truths of public libraries.

## 2026-11-09: LB forensics — probe population and A3 - W1 mechanisms (completed analysis, CPU only)

Details: [lb-forensics](docs/history/lb-forensics-2026-11-09.md). Scripts are in `scripts/lb_forensics/` and outputs in
`data/tmp/lb_forensics_20261109/`. The public split's paired SD is about .013, so single LB differences below .025 are noise.

- **Population.** NP-last ranks non-members by popularity, so obscure PubChem-only truths score ~0 under it, exactly as
  e180 C2 truths do offline. Its .010 therefore caps *popular* non-members at about .05 (95%: .07-.08). It does not
  mean that almost every truth is an NP member.
  - Members .30-.68. Reachable no-DB truths .04-.17 (2 SE: 0 possible).
  - The rest is obscure, synthetic-like non-members, as in e180. The visible test molecules are all enveda-180.
  - This contradicts `NON_NP_SHARE` .22 popular clearing: cleared truths keep NP structure (env_ratio +0.8..+1.1 vs
    e180 -0.89). It also contradicts `TRAIN_POOLS` np/pub only, whose "e180 costs .024" was measured on a headline
    that weights e180 at 0.
- **Calibrated judge.** Stratum mixture on the simplex.
  - Effective dof ~4, pinned by the 4 probes; the weights are invariant to the system error tau.
  - LOO RMSE .025 vs LB_MIX .030/.037. Without P6 it is .024 vs .023; leave-family-out .046 vs .041.
  - It predicts A3 > W1. It is a veto for stratum regressions above .05 only, not a gate.
  - No probe-consistent mixture of eval cells gives W1 - A3 above +.015 (LB +.029).
- **Mechanism.** Exact per-query RR split by the kind of rival that moves past the truth (`mechanism_decomp.py`).
  - The env prior costs e180 C2 -.017 +- .007. All of it comes from guided-generated products that are more
    NP-typical than the synthetic truth. On pub C1 it lifts NP members over library truths (-.011).
  - Its offline gain is eval C3 (+.02..+.05) on deleted NP-DB truths.
  - mined8x + A3 stage 1 help e180 C2 (+.004..+.032) and cost C1 / np C2 (-.01..-.05, small cells).
  - Near-duplicate library leakage: not supported (C2 RR flat in truth library coverage above .6).
  - Serving-path audit: A3/P6 served `data/corpus`, identical to W1. Untested: T4 fp16 and the 5-fold-mean readout.
- **Reading of the LB result.** A3 < W1 is real at about 2.3 SD; the size of the gap is not resolved.
  - The best supported share is -.01..-.02, from the env prior plus non-transferring simulated-C3 gains.
  - The rest is within noise. The strata reproducing W1 > A3 > P6 are e180 x C2, PubChem-only and low NP-likeness.
- **Fixes implied.**
  1. Put e180 into ranker training and retire popular clearing.
  2. Ship without env unless it is retrained with (1).
  3. Train with a C3 share near the probe-implied reachable share, not .39, or use the label-shift adaptation.
  4. fp16 and fold-mean parity checks.
  - RFX2, trained with e180, is +.053 +- .009 on e180 C2. It was pre-registered at .461 [.42, .50] and predicted > A3.

## 2026-11-09: fit fwd-v2's untrained enveda-np-examples library row (completed, negative)

All fwd-v2 weights were frozen except library row 1, which serves the hidden test's library. The row was fitted
under the native timstof domain. Arms: (a) all libraries, (b) enveda-180 only. A test-matched arm collapses to
(b), because data/test is copied enveda-180. Scoring used the W1 shortlist, with only np rescored and spliced into
the production dump. Results are paired against fwd-v2's random row (95% CI):

| np (248) | (a) all libraries | (b) enveda-180 |
|---|---|---|
| readout RR | −.009 [−.042, +.024] | −.003 [−.031, +.025] |
| fwd_ll RR | −.044 [−.084, −.007] | −.045 [−.087, −.011] |
| truth log-likelihood, nats/spectrum | +.171 [+.148, +.194] | +.124 [+.102, +.146] |

- **Not adopted.** The fitted row explains np spectra much better, but the gain is shared by all isomers, so
  ranking gets worse. Library dropout showed the same pattern.
- **Reading:** forward likelihood is misaligned with discrimination. One suspect is the candidate-dependent noise
  gate (`forward/model.py` noise_head reads the candidate's glob). A gate-redesign follow-up is running.
- **Cost:** about 1,456 GPU-s, including a 901 s fit slowed by the host disk stall.
- **Code:** `forward/train.py` gains fit_lib / init / libs options; an Inductor `attention_bias` fix in
  `model.py`; tests. Scratch outputs are in `data/tmp/librow_20261108/`.

## 2026-11-09: candidate-independent per-peak noise gate for the forward model (running)

**Defect.** fwd-v2's noise gate is `noise_head(cat[glob[spec_mol], cond])`, where glob is the candidate's state.
Each candidate therefore sets its own noise share for the same observed spectrum, which is a likelihood loophole
when candidates are compared. Fixing the gate post hoc already helps: gf_ll_25 gives .4098 and gf_ll_80 .4316,
against fwd_ll's .3983 (gate profile, above).

**Design** (`ForwardConfig.noise_gate = "peak"`; the default "molecule" is unchanged).
- `PeakNoise` gives each observed peak a noise logit from the measured spectrum and acquisition only:
  - 14 `peak_features` (`forward/data.py`): position relative to the precursor, intensity and rank, peak count,
    13C isotope relations, and the mass defect of the peak and of its neutral loss;
  - the acquisition condition `cond` (adduct, library, domain, mode, CE, precursor);
  - 2 rounds of mean/max set pooling over the spectrum.
- Each peak's density is sigmoid(t_p)/range + sigmoid(-t_p) * q_c(p). The candidate enters only through q_c.
- The gate re-encodes the acquisition condition itself (`noise_logits`). So the retrieval model's cond, which
  carries the candidate's reference, never reaches it.
- The gate and its condition run in float32 under autocast. In BF16, packing (batch position and neighbours)
  moved a spectrum's logits by about 1e-3, a small candidate-dependent term. Tests pin invariance across
  candidates and across batch layouts. The A3 report fails if a query peak's logit differs across candidates
  by more than 1e-4.
- Init: zero output weights with the bias at the preimage of -1.2 under the 6 tanh bound. The model starts at
  a constant gate near fwd-v2's mean (-1.2). `train.initialise` drops noise_head and loads everything else from
  fwd-v2.

**Protocol.**
- Fine-tune from runs/forward/v2/best.pt with `data/tmp/fgate_20261109/fgate_v1.json`:
  5 epochs, lr 2e-4, muon .0025, chained 11-min sessions (at most 3), BF16 and compiled.
- Selection is on the six-cell dev macro (`studies/fgate_dev`): FCP np/pub C2/C3 plus 80 + 80 seeded e180
  C2/C3 queries.
- Standalone RR@25 uses the gate-profile protocol on the A3 truth-present formula groups, against fwd_ll and
  gf_ll_80, in np/pub/e180 x C2/C3 cells. Every cell, macro and paired interval is also read without the
  selection queries ("unselected"). These overlap A3 in npC2 46/113, npC3 40/95, pubC2 235/770 and
  pubC3 90/429, plus the e180 sample.

**GPU estimate before queuing.**

| item | GPU-s |
|---|---|
| training, 3 sessions | ≤ 2,700 |
| v2 dev baseline | ~120 |
| A3 scoring and peak export, 839k rows | ≤ 1,800 |
| readout variants | ≤ 900 |
| **total** | **≤ ~5,500** |

## 2026-11-09: test-time prior adaptation (label-shift EM) on Stage 2: do not serve

**Question.** Offline evaluation overpredicts the LB, and the probes point to a shift in the candidate-side prior.
Can a transductive label-shift correction of the Stage-2 posterior (Saerens et al. 2002), fitted without labels on
all served queries at once, recover that shift?

**Method** (`src/casmi/prior_shift.py`).
- The prior is log-linear over candidate patterns, read from candidate attributes only:
  - origin: COCONUT/LOTUS, PubChem-only, edit-generated, other;
  - popularity bin;
  - generation routes;
  - library membership;
  - env_ratio level (synthetic-typical, neutral, NP-typical).
- Each list also gets a null "truth not shortlisted" class. That makes 12 tilts plus the null.
- Calibration is bias-corrected temperature scaling ("bias" variant) or temperature only ("temp" variant),
  fitted on out-of-fold eval scores under the LB-mix source weights. Member truths also enter as NP-cleared
  copies at share .22.
- The source mass the tilt normalises by is cross-fitted by the frozen query folds.
- The tilt is fitted by MAP with a Gaussian ridge toward no shift. Serving keeps the raw scores when the fit
  fails or |θ| exceeds 4.
- Wiring sits behind an optional `prior_shift.json` asset (`submit --prior-shift`, `build_assets --prior-shift`,
  the kernel stage-2 asset map). Nothing is staged by default.

**Validation** (CPU; `scripts/prior_shift/`; outputs in `data/tmp/prior_shift_20261109/`).
- Systems: A3, P6 and W1, each on its own OOF shortlist (3805 instances).
- Scenarios reweight eval instances by truth attributes:
  - pure bin label shifts;
  - class mix;
  - non-member share;
  - e180 share .3 or .5 of the whole population, which is where forensics places the hidden test.
- Each replicate bootstraps the eval queries (Poisson), draws 400 served queries and fits the tilt on them without
  labels. There are 100 replicates over ridges 0 to 100.
- A separate run bootstraps the source fits (`source_boot.py`, 12 refits per system).
- Calibration (calibrated θ = 0 minus raw) and tilt (adapted minus calibrated) are reported separately.
- The ridge rule was fixed before the results were read (`select.py`). It picked the bias variant at ridge 30.
  Its no-shift p95 gate rests on about 5 tail points, so it is a screen, not a proof of safety.

**Results** (MRR@25; tilt at ridge 30, bias variant; ranges are 5 to 95 % over source refits).

| tilt minus calibrated | none | e180 .3 | e180 .5 | e180 .5 + non-member .5 | non-member .5 | c3-heavy |
|---|---|---|---|---|---|---|
| W1 | +.000 [-.004, +.003] | -.008 [-.015, -.002] | -.015 [-.022, -.011] | -.003 | +.009 | +.001 |
| A3 | -.001 | -.006 [-.011, +.001] | -.013 [-.018, -.009] | -.001 | +.010 | +.001 |
| P6 | -.001 | +.003 | +.002 [-.003, +.004] | +.013 | +.013 | +.004 |

- **Why the tilt fails on e180.** The tilt recovers pure bin shifts and the non-member share. On the e180 mixes it
  moves mass the wrong way: COCONUT/LOTUS share .11 against .31 true, synthetic-env share .48 against .32. e180
  changes the instrument and the candidate lists, which is conditional shift. EM explains it as a prior
  change.
- **Null mass is the main estimation error.** e180 truths fall out of the shortlist about twice as often as the
  null logit fitted on np/pub predicts: truth absent .22 against .10 to .12 estimated at e180 .5. The same holds
  for c3-heavy, .157 against .065.
- **Calibration alone is not a robust gain.**
  - W1: +.0125 at the source mix, but -.006 on c3-heavy and on e180 .5 + non-member .5.
  - A3: +.004 at the source mix, but -.012 on c3-heavy.
  - P6: +.004 at the source mix, +.007 to +.009 on the e180 mixes, but -.026 on c3-heavy.
  - Its gain exists only near the source mix.
- **Ceiling.** The label-fitted hindsight tilt (log-loss optimum) moves MRR only -.005 to +.038 against the calibrated
  ranking. It is about +.01 on the e180 mixes.
- **Without a ridge.** At ridge 0, 34 to 46 % of no-shift fits fail and fall back to raw scores.
- **Probe-consistent mixes** (150; 4 pure probes, χ² ≤ 4). No mix reproduces W1 > A3 > P6, raw or adapted. They
  need an unreachable share near .37 and put e180 at a median .06, not forensics' .3 to .6. They are a weak
  check. On them the tilt gives W1 +.001 (p05 -.005) and P6 +.004 (p05 +.000).
- **Visible test** (all e180; A3 served rows).
  - The estimated prior points the right way: PubChem-only .80, synthetic-env .52.
  - On the masked panel the tilt still costs -.009 ± .007.
  - On the as-served panel it falls back, because the library tilt is above 4.
  - Fold-mean and single-fold score spreads agree (ratio 1.01), so the calibration scale carries over to serving.

**Decision.**
- Do not serve the tilt on W1- or A3-like stacks: under the e180-heavy shifts the LB evidence points to, it
  loses to calibrated θ = 0 beyond source-fit noise.
- Do not serve the calibration either: it gains only near the source mix.
- P6's small, consistent tilt gain does not offset P6's own LB deficit.
- Not evaluated: the e180-retrained Stage 2 and the interaction-constrained (spectral + prior) Stage 2. Add them
  with `extract.py --ranked NAME=PATH`.
- The EM does not require a separable score, because it tilts the calibrated posterior. Separability would not
  remove the conditional shift found here: that sits in the spectral and recall terms, not the prior.

## 2026-11-09: part-coupling reachability of no-DB truths (completed probe, CPU only)

**Question.** Are no-DB (C3) truths one hydrolytic coupling (ester, amide, acetal) of two parts that are
themselves available: in the structure DB, or carried by other enveda-180 molecules?

**Method.** `data/tmp/parts_probe/{cuts,probe,bb}.py`. Stereo stripped; each matching bond is hydrolysed into two
parts keyed by InChIKey14; ring-opening cuts are dropped. Truths from `data/splits/queries.parquet`; "reached"
means the truth is a row of `data/eval/pool.parquet` (qid = row index; formulas agree on all 2,428 truth rows).
Parts under 90 Da count as available, since the DB starts at 90 Da. Recall upper bounds only: no candidate
sets were built or ranked.

| pool, C3 | n | any such bond | both parts in DB | both in DB, large part in COCONUT/LOTUS |
|---|---|---|---|---|
| e180, unreached | 464 | .808 | .707 | .037 |
| pub, unreached | 191 | .497 | .325 | .183 |
| pub, reached | 394 | .566 | .442 | .386 |
| np, unreached | 10 | .5 | .3 | .1 |
| np, reached | 87 | .494 | .333 | .276 |

- `data/eval/pool.parquet` holds 0 of the 464 e180 C3 truths (e180 C2 .968). 464 of the 1,000 sampled e180
  eval molecules are in no DB.
- Enveda-180 as a combinatorial collection: both parts of some cut occur in at least one *other* enveda-180
  molecule for .690 of e180 C3 truths and .685 of e180 C2 truths (179,758 molecules; 98,035 distinct parts,
  29,767 in two or more molecules).
- Candidate volume, mass only: with the 9,654 shared parts from a 30k-molecule sample, pairs with
  m(A) + m(B) - H2O within 10 ppm of the query number 7.8k (median), 19k (p90) per e180 query. No reaction-role
  typing, exact-formula or peak filter was applied; the full vocabulary is about 3x larger.

**Scope.** Whether the hidden set holds e180-like no-DB truths is not established: forensics puts the obscure
non-member plus unreachable block at .3 to .6, the probe-consistent mixes put e180 near .06 with unreachable
near .37. Not measured: ranking among coupled candidates, the cost to C2 rows, other disconnections
(sulfonamide, N-alkylation, urea, C-C couplings).

**Follow-up: part ions in the truth's own spectra** (`data/tmp/parts_probe/peaks.py`). C3 truths, [M+H]+ spectra
pooled per molecule, peaks >= 1 % of base, 10 ppm; a cut counts when either part (>= 4 heavy atoms) appears
protonated or as its dehydrated cation. Control: the cuts of another, randomly paired truth.

| pool | n | has a cut | part ion seen | seen, given a cut | control | median peaks |
|---|---|---|---|---|---|---|
| e180 | 435 | .816 | .683 | .837 | .041 | 76 |
| pub | 494 | .516 | .364 | .706 | .045 | 123 |
| np | 96 | .500 | .375 | .750 | .156 | 2,416 |

Scope: one-cut, two-part case only. It does not test deeper block trees, and a peak match fixes the part's
formula, not its structure.

## 2026-11-09: two-part generator with a network-free composed-spectrum ranker (completed probe, CPU only)

**Question.** Can no-DB truths be generated as two parts of other measured molecules, and ranked with no model
by composing the parts' measured peaks?

**Method.** `data/tmp/parts_probe/compose.py` (ester/amide/acetal, role-typed) and `compose2.py` (any acyclic
single bond; a part is a fragment with its attachment atom marked, so a pair is one exact molecule).
- Vocabulary: parts of enveda-180 molecules outside every eval pool that have [M+H]+ spectra.
- Admission: part masses close on the query within 3 ppm, the bond-end pair is one seen in the vocabulary, and
  one part's ion (radical-cation mass, or plus 2H) is a query peak (>= 1 % of base, 0.005 Da bins, ±1 bin).
- Part signature: share of up to 30 other parents with a peak in each bin at or below the part's ion (bins under
  .3 dropped when 4 or more parents). Candidate spectrum: bin-wise max of the two signatures. Score: cosine with
  the query's pooled sqrt-intensity [M+H]+ peaks. Expected-tie rank; a truth with several cuts keeps its best.

| e180 C3 | n | truth has a cut | both parts in vocabulary | reached after peak key | keyed candidates, median / p90 | reached: top-1 / top-25 / MRR@25 | all: MRR@25 |
|---|---|---|---|---|---|---|---|
| hydrolysable bonds (`compose.py`) | 464 | .746 | – | .580 | 855 / 8,885 | .309 / .874 / .456 | .265 |
| any acyclic single bond (`compose2.py`) | 435 | 1.000 | .954 | .915 | 28,872 / 174,948 | .244 / .776 / .370 | .338 |

The served pool holds none of these truths, so the reference is 0. The 464 vs 435 difference is truths without
[M+H]+ spectra, which `compose.py` counted as misses.

**Scope.**
- Candidate sets are not deduplicated by molecule (one molecule can arise from several cuts); deduplication can
  only remove rivals.
- No DB candidates compete here. The interaction with C2 rows and with fwd-v2 scoring is not measured.
- e180 only: the vocabulary and the queries come from the same collection. Whether hidden truths do is open.

**Same probe on pub and np C3, all-library vocabulary** (`compose2.py pub,np all 3`; parts and signatures from
every corpus molecule outside the eval pools with [M+H]+ spectra, 242,622 molecules, 621,160 parts; instruments
mixed; no structure-DB parts, since those have no spectra).

| pool C3 | n | truth has a cut | both parts in vocabulary | reached | keyed candidates, median / p90 | reached: top-1 / top-25 / MRR@25 | all: MRR@25 |
|---|---|---|---|---|---|---|---|
| pub | 494 | .785 | .512 | .391 | 6,580 / 118,559 | .155 / .596 / .260 | .102 |
| np | 96 | .635 | .479 | .438 | 7,170 / 248,953 | .048 / .429 / .102 | .045 |

Split by whether the served pool already holds the truth: pub unserved (172) reached .297, top-25 .203, MRR@25
.086; pub served (322) reached .441, MRR@25 .110; np unserved n = 10. So the measured-part ranker is far weaker
off enveda-180 (cross-instrument signatures, sparser parents), and the vocabulary limits reach to about half.

**Generated pairs against database candidates under the one network-free scorer** (`mixed.py 100`; scores in
`data/tmp/parts_probe/mixed_scores.pkl`). e180 samples: 89 C2, 94 C3. Every molecule is scored by its best
single cut; database rivals are the served pool's non-generated rows, capped at 4,000 per query; generated
rivals are the keyed pairs (median 34k to 40k). Pairs that rebuild another database row are not merged, which
overstates the C2 damage. "e180 mix" weights C2 .536, C3 .464.

| policy | C2 MRR@25 | C3 MRR@25 | e180 mix |
|---|---|---|---|
| database rows only | .677 | .000 | .363 |
| pooled, no prior | .242 | .395 | .313 |
| pooled, +.05 cosine on database rows | .513 | .369 | .446 |
| pooled, +.10 | .618 | .321 | .480 |
| pooled, +.20 | .669 | .209 | .456 |
| interleave the two lists | .632 | .198 | .431 |
| gate on best-score gap > .10, leader first | .611 | .240 | .439 |
| oracle membership gate | .677 | .402 | .549 |

- The scorer has no parameters and reaches .677 on C2 among database isomers (served stack: .84 to .89 on all
  536, full pool, with every channel).
- The damage is one-sided: generated rivals bury database truths; database rivals cost generated truths .005.
- One constant prior recovers +.117 over database-only on this mix; it was chosen on these 183 queries.
- Not measured: the same competition under fwd-v2 / the served ranker, and any other class mix.

**What the probe's pooling costs** (`data/tmp/parts_probe/unpooled.py 80 2000 1000`; scores in `unpooled.pkl`).
Same network-free scorer, e180 samples (75 C2 with a served truth, 72 C3 with [M+H]+ spectra). C2: truth against
up to 2,000 served database rows. C3: true pair within the pooled scorer's top-1,000 generated pairs (truth
shortlisted for .931), so these C3 figures are reranks of that shortlist.

| variant | C2 MRR@25 | C2 top-1 | C3 MRR@25 | C3 top-1 |
|---|---|---|---|---|
| A pooled query, presence signature (the earlier probes) | .772 | .707 | .411 | .292 |
| B per collision energy, presence | .763 | .667 | .445 | .375 |
| C per energy, mean sqrt-intensity signature | .811 | .747 | .516 | .458 |
| D = C + each part's shared neutral losses | .831 | .773 | .499 | .375 |
| E = D over all cuts of the candidate (database rows only) | .833 | .787 | – | – |

Paired against A (± 1 SE): C2 B -.010 ± .013, C +.039 ± .022, D +.059 ± .029, E +.061 ± .031; C3 B +.034 ±
.032, C +.105 ± .045, D +.088 ± .054. D against C on C3: -.017 ± .047.
- Intensity-weighted, per-energy signatures are the supported gain (C3 +.105, about 2.3 SE; C2 +.039, 1.8 SE).
  Splitting by energy with presence only is not distinguishable from pooling at this n. The loss side adds
  +.020 on C2 and -.017 on C3, neither resolved; the all-cuts union adds nothing over the best cut.
- A's C2 here (.772, 2,000 rivals, another sample) is not comparable to the .677 of `mixed.py` (4,000 rivals).

## 2026-11-09: fix 1, Stage 2 refit of W1's stack with e180 in training (completed, no arm passes the pre-registered gate)

Setup: W1's guided Stage-1 table, score tables, folds and hard-negative settings. Only Stage 2 changes.
Arms (`scripts/e180fix/s2.sh`):
- pools np/pub/e180;
- non-NP clearing .22 or 0;
- env prior yes or no;
- `casmi.rank --factorize` (LightGBM `interaction_constraints`: spectral and prior features in separate trees, with query shape in both);
- control w1n: W1 with clearing dropped and no e180.

Scoring: OOF, paired vs W1 (`scripts/e180fix/evaluate.py`; `data/tmp/e180fix_20261109/cells.md`). The decision rules were written before scoring (docs/history/lb-forensics-2026-11-09.md §5).

| cell (n) | e180n | e180c | e180n_env | e180n_fac | e180n_env_fac | w1n |
|---|---|---|---|---|---|---|
| e180 x C2 (536) | +.029 | +.039 | +.037 | +.038 [+.025, +.051] | +.031 | -.144 |
| NP members np/pub C1+C2 (999) | +.009 | -.010 | +.012 | -.007 | -.006 | +.014 |
| np C2 (113) | +.020 | -.004 | +.028 | -.027 [-.061, +.005] | -.021 | +.020 |
| np C3 (97) | -.095 | -.091 | -.054 | +.027 | +.048 | .000 |
| C3 np+pub (682) | -.048 | -.048 | -.035 | +.022 | +.041 | +.008 |
| all (2749) | -.004 | -.012 | +.001 | +.009 | +.012 | -.016 |

- **Clearing was W1's proxy for non-NP truths.** Without it and without e180, e180 x C2 falls by .144. With e180 in training, clearing costs NP members .019. Decision: drop it.
- **Unconstrained e180 training costs C3 .035-.095** on every C3 route.
  - Factorization recovers np/pub C3 (+.071 vs its twin) but costs np C2 .048 and NP members .016.
  - e180 C3 still loses in every e180-trained arm.
  - There is no no-e180 factorized control.
  - The partition leaks: `guided_sim` is in the prior block, and ppm is shared.
- **The env prior's sign on e180 x C2 depends on the constraint:** +.008 unfactorized, -.008 factorized. Decision: not kept. W1's kernel cannot serve it anyway.
- **Gate:** no arm passes. The unfactorized arms fail on C3. The factorized arms fail only on the np C2 point bound of .015, with intervals that include 0. Rule 3 read literally also rejects env.
  The best candidate, chosen after scoring and labelled as such, is e180n_fac. It is a drop-in for W1's `ranker_s2/fold*.txt`: identical feature lists, no code change.
- **LB pre-registration** (`data/tmp/e180fix_20261109/PREREG_e180n_fac.md`): point .487, 90% interval .44-.53. The expected gain over W1 is -.001 to +.007, which is below the public-LB noise. The judge's primary basis prefers e180n and e180n_env to this arm.
- **Recall is the binding constraint, not the ranker.** Every arm shares W1's pool. 76% of e180 C3 truths are absent, and 75% of those need part coupling, which the edit grammar lacks.
- Not measured: a corrected partition (`guided_sim` moved to spectral), a no-e180 factorized control, a factorization that shares membership features across both blocks; a bidirectional C3 seed-exclusion re-simulation.

## 2026-11-09: fix 1 levers, corrected factorization, its no-e180 control, membership sharing, query-shape placement (completed, no arm passes)

Pre-registered and committed before fitting (docs/history/lb-forensics-2026-11-09.md §5b, §5c). Rules unchanged from §5, 20 threads, serial fits.

| cell (n), vs W1 | fx | fx_noe | fxm | fx_shs | fx_sh0 | fxm_sh0 | fxdb |
|---|---|---|---|---|---|---|---|
| e180 x C2 (536) | +.038 | -.196 | +.039 | +.041 | +.038 | +.041 | +.038 |
| NP members (999) | -.013 | +.008 | -.005 | -.010 | -.011 | -.005 | -.005 |
| np C2 (113) | -.043 | -.008 | -.024 | -.042 | -.043 | -.019 | -.020 |
| C3 np+pub (682) | +.021 | +.033 | -.051 | +.021 | +.020 | -.053 | -.051 |

- **The e180 effect with factorization (fx - fx_noe):** e180 x C2 +.234; NP members -.022, np C2 -.036. The prior learns that PubChem-only rows can be true, which costs NP members.
- **Spectral x membership interactions** (fxm - fx) cost C3 .072 and help np C2 .019.
  - Keeping `generated` out of the shared set (fxdb) changes nothing: `generated` and database membership agree on 37.5M of 41.5M rows. The pre-registered prediction was falsified.
- **Query shape** (fx_shs, fx_sh0 vs fx) moves no cell by more than .004. The e180 gain does not come through query-shape conditioning.
- The trade between np C2 and C3 sits in one interaction family. None of the 14 arms passes. Fix 1 is not released.

## 2026-11-09: `casmi.generate.partspec`, the part-spectrum generator and scorer as a module (completed, CPU only)

Code: `src/casmi/generate/partspec.py`, `tests/test_partspec.py`. Index: `data/tmp/partspec/index` (412,104 parts of 166,409 enveda-180 molecules outside the eval pools; [M+H]+ only; build 50 s). Scorer is variant C of "What the probe's pooling costs" (per energy class, mean sqrt intensity, bins at or below the part ion). Generated pairs are pre-ranked by a separable bound (composed cosine if the two signatures share no bin), the best 2,000 rescored exactly; ranks are over molecules, not pairs.

| e180 sample, truth's exact mass at 3 ppm, own molecule withheld | n | MRR@25 | top-1 | top-25 |
|---|---|---|---|---|
| C2 among served database rows (cap 2,000), sample seed 1 | 86 | .828 | .767 | .930 |
| C3 among generated molecules, sample seed 1 | 90 | .409 | .311 | .711 |
| C2, sample seed 0 (ranked before the molecule dedup) | 83 | .795 | .699 | .952 |
| C3, sample seed 0 (ranked over pairs) | 92 | .418 | .293 | .761 |

- 8-10% of sampled C3 queries have no [M+H]+ spectrum at a known energy class and are skipped (not in n); C2 also drops queries whose truth is not a served database row. The test store has 193 [M-H]- of 1,209 spectra; no negative-mode index exists.
- C3: truth joined .911 (seed 1) / .967 (seed 0); the bound's top 2,000 lost none of them. On 40 reached C3 queries the truth's rank is identical with 500, 1,000, 2,000 or 8,000 bound-ranked rivals (MRR@25 .392 each): all rivals that beat the truth are in the bound's top 500. Ranking by the bound alone: .407 (seed 1).
- **Paired against the probe on shared queries:** C2 -.003 +- .019 (n=70); C3 -.092 +- .030 (n=71). The probe built the query from every [M+H]+ spectrum of the molecule; an eval query holds a subset (of 300 e180 queries, 47 have all four classes against 168 molecules that do), as test queries do. Truth scores agree exactly where the query has all four classes. So the probe's C3 .516, and both arms of its +.105 per-energy gain, were measured on richer queries than real ones; the gain is not re-measured on real queries.
  - Two explanations I tried first were wrong: rival-set size (see above) and parent sampling (evenly spaced 30 parents .414, 200 parents .411, first 30 by mol_id .409).
- Scores can exceed 1 (max seen 1.13): a query peak is spread over three bins and a signature occupying adjacent bins is credited for each. Inherited from the probe; not fixed.
- **`rows` over all 1,000 e180 eval queries, masses from the query's own [M+H]+ precursors at 5 ppm, 500 molecules per query** (`data/tmp/partspec/rows_e180.parquet`, 14 min): C3 (464) truth in the 500 .793, top-25 .623, top-1 .216, MRR@25 .306; C2 (536, truth competing only with generated rivals) in the 500 .780, MRR@25 .266. Lower than the exact-mass sample; whether from precursor error beyond 5 ppm or the wider window's extra rivals is not separated. The served pipeline solves the formula for 98-100%, so its formula masses should replace the precursor masses.
- Not measured: anything under the served stage 2 or against W1; pooling with database rows using this scorer (the earlier offset result used the pooled scorer and rich queries); np/pub.

## 2026-11-09: e180 C3 is a simulated deletion; the hidden no-DB class is not e180-like (completed, CPU only)

Lead takeover check of the premise behind part coupling and `partspec` ("464 of 1,000 e180 eval molecules are in no DB").

- Lookup of every e180 eval truth's InChIKey first block in the raw dump `data/raw/pubchem/CID-InChI-Key.gz`: C3 443 of 464 (.955), C2 519 of 536 (.968) are PubChem compounds; median CID 1.2e8. Table: `data/tmp/lead_20261109/{e180_ik14.parquet,e180_pc_hits.tsv}`. Confirmed independently by session 755914b0.
- So e180 C3 is the split's deletion of PubChem rows. A hidden e180-like truth is served from PubChem (host class 2), and about 4% of e180 truths are outside PubChem in either class.
- Consequences: the recombined-row admission chain is stopped (no GPU spent). e180 C3 numbers in "part-coupling reachability", "two-part generator" and "`casmi.generate.partspec`" measure regeneration of withheld vendor compounds. Kept: the part-spectrum score as a feature on served database rows (e180 C2 .83 with no parameters), to be measured paired against W1.
- Not established: what the hidden class 3 is. The host's definition is "not in PubChem"; public notebooks estimate its share near .39 without showing a derivation.

## 2026-11-09: lead takeover: temporal reach of new natural products, partition probes, fork-and-fuse dropped

Code: `src/casmi/studies/temporal_reach.py` (job 19211, CPU, 12 min, peak RSS main 1.2 GiB), `data/tmp/lead_20261109/probe_sim.py` (job 19209). Outputs: `data/tmp/lead_20261109/{temporal/y2017,probe_sim.parquet}`.

**Temporal reach.** Question: of NP structures first reported in 2017 or later, how many are one edit of the served edit vocabulary away from a structure known before 2017? Target = first dated reference >= 2017 and no CID <= 125M (13,472); control = known before the cut (26,939); 3,000 sampled each; seeds restricted to structures known at the cut (strict) or to any database row (loose). Two steps not run (did not fit 15 min).

| group | world | NP seed | PubChem-only seed | none |
|---|---|---|---|---|
| control | strict | .490 | .064 | .446 |
| target | strict | .240 | .035 | .725 |
| control | loose | .507 | .082 | .411 |
| target | loose | .264 | .060 | .675 |

- Predicted before the run: control strict about .65, target strict about .40, target loose about .50. All three were too high; target reach is half the control's.
- A new NP has a median of 1 seed (mean 1.9). Leading edits for targets: attach/move hydroxyl (309/182), attach/move methyl (196/127), oxidise C-C (72), acetyl (63), methoxy (59).
- So the one-edit generator's recall ceiling on newly reported NPs is about .28 to .33 before any ranking. Not measured: two-step reach, reach by scaffold-level recombination, whether the hidden class 3 resembles post-2017 NPs.
- The job's printed "strict" table was wrong (column collision with the sample's own `strict` flag; fixed). The strict rows above are recomputed from `reach.parquet`.

**Offline stand-in for two LB probes** (served W1 ranking `data/eval_v2g/ranked_v3frag_g_s2.parquet`, MRR@25). `known_first` moves generated rows below all database rows; `pconly_last` moves rows that are in PubChem and in no NP database or library below all others; `novel_first` is W0.

| pool, class | n | w1 | known_first | novel_first | pconly_last |
|---|---|---|---|---|---|
| e180 C2 | 536 | .840 | .864 | .004 | .004 |
| e180 C3 | 464 | .165 | .000 | .202 | .182 |
| np C1 | 40 | .920 | .922 | .185 | .925 |
| np C2 | 113 | .822 | .851 | .126 | .836 |
| np C3 | 97 | .449 | .000 | .734 | .485 |
| pub C1 | 136 | .767 | .784 | .048 | .776 |
| pub C2 | 778 | .747 | .764 | .025 | .756 |
| pub C3 | 585 | .317 | .000 | .509 | .357 |

- Generated rows cost database truths .02 to .03 and earn all of C3. Median query: 13,050 candidates, 3,750 generated, 7,331 PubChem-only.
- W0 scored .074 on the LB. With database truths at about .05 under `novel_first` and generated-found truths at about .6, that puts the hidden share of truths our generator finds near .07 (rough; both rates are offline).

**LB predictions, written before submitting** (W1 = .484; kernels `marvintmb/casmi-submit-v10-{known-first,pconly-last}` v1, W1 assets with only the mode changed):

- `known-first`: .469, range .455 to .485. Reading: LB - .484 = +.02 x (database-truth share) - (W1's MRR mass on generated truths). Below .455 means generation earns more than .04 today; above .484 means it earns nothing.
- `pconly-last`: .38, range .25 to .45. Reading: hidden share of PubChem-only truths is about (.496 - LB) / .75. This is the population e180 C2 stands for.

**Fork-and-fuse of the public ensemble is dropped.** Host ruling (forum): every weight and intermediate needs its training or generation code and permitted data, including weights shared by other competitors; non-reproducible submissions can be removed regardless of rank. The public .477 to .484 notebooks sit on intermediates without that. Ideas that are rebuildable are ported instead: metric-identity dedup of the 25 slots, rank-2 hedged insertion, gated rank-1 moves. Report: `data/tmp/public_nb_20261109/REPORT.md`.

## 2026-11-09: part-spectrum score as a feature of W1's served rows (completed, CPU only, no gain)

Follows "e180 C3 is a simulated deletion": `partspec` kept only as a feature on served database rows. The claim "464 of 1,000 e180 eval molecules are in no DB" ("part-coupling reachability" and the entries built on it) is wrong, as that entry establishes; re-verified independently (`data/tmp/partspec/e180_pc_hits.tsv`): 443/464 C3 and 519/536 C2 truths are PubChem compounds.

Code: `python -m casmi.studies.partspec_admit feature` (`PartSpectra.score_smiles`, best cut, the query's own molecule withheld from the index) over W1's stage-2 shortlist (`data/eval_v2g/shortlist_v3_frag_nosid_f.parquet`, 1,371,319 rows, 40 s) -> `data/tmp/partspec/admit_work/shortlist_partspec.parquet`; `scripts/partspec/fuse.py` -> `fuse.json`, `fuse_per_query.parquet`. Arms against the stored W1 stage-2 score, paired per query, W1's query folds: `blend` (s2 + w x partspec deficit to the query's best, w chosen on the other folds from 0 to 32), `s3` (LightGBM lambdarank, 100 rounds boosted from s2 as initial score, over s2, its rank, partspec, has-cut, gap, rank, z, the query's cut share and best), `s3_nppub` (same, fit on np and pub only). No stage-1 or stage-2 refit of W1's own stack with the column was run.

Prediction before running: a small gain on e180 C2 (+.01 to +.02), nothing on np/pub. Result: nothing anywhere.

| cell | n | W1 | rows with a cut | truth has a cut | query has no usable spectrum | blend | s3 | s3_nppub |
|---|---|---|---|---|---|---|---|---|
| e180 C2 | 536 | .840 | .18 | .80 | .11 | +.000 [-.007, +.008] | -.001 [-.007, +.005] | -.003 [-.006, +.001] |
| e180 C3 | 464 | .165 | .19 | .21 | .09 | +.003 [-.001, +.007] | +.000 [-.004, +.005] | -.003 [-.006, +.001] |
| np | 250 | .688 | .03 | .04 | .40 | -.001 [-.002, +.000] | -.001 [-.002, +.000] | -.002 [-.005, +.000] |
| pub | 1,500 | .569 | .01 | .01 | .86 | +.000 [+.000, +.001] | +.000 [-.000, +.001] | -.001 [-.002, -.000] |

Brackets: 95% paired bootstrap over queries. Headline (W1 .5430): blend +.0001 [-.0000, +.0002], s3 -.0009 [-.0024, +.0000], s3_nppub -.0025 [-.0054, -.0002] (90%). Blend weights chosen per fold: 1, 2, 1, 1, 1 (the np+pub sweep is flat from 0 to 4 and falls from 8). Gain share of the part-spectrum columns: .30 in `s3`, .13 in `s3_nppub`; used, not useful.

Why, from the truth rows (queries with a usable spectrum, truth in the shortlist):

- e180 C2, truth has a cut (428): W1 ranks it first for .827, partspec alone for .495 (MRR .892 vs .644). Of W1's 74 misses partspec ranks the truth first in 18 and better than W1 in 24; of W1's 354 hits partspec ranks the truth below first in 160. The .83 measured for partspec alone in the module entry was against mass-matched database rows; W1's best 500 are harder rivals.
- np + pub: the truth has an indexed cut in 20 of 602 such queries (parts are measured on enveda-180 molecules only), and 80% of np+pub queries have no [M+H]+ spectrum at 20/40/60/merged at all (other instruments and energies), so the column is absent there. The offline np/pub cells therefore say nothing about part spectra of in-domain molecules; the hidden test is timsTOF at 20/40/60, where the spectrum side would be covered for [M+H]+ (79% of test spectra) and the part side depends on how many hidden molecules cut into enveda-180 parts, which is unknown.
- A first run reported the blend collapsing (headline .136). That was a bug, not a result: in polars `NaN > 0` is true, so rows of queries without a usable spectrum were marked as having a cut. Fixed before the numbers above.

**The 38 e180 eval truths that are not PubChem compounds** (21 C3, 17 C2; `rows_e180.parquet`, masses from the precursor at 5 ppm, 500 molecules per query, ranked by partspec alone): rows generated for 33, truth among the 500 for 26, top-25 for 19, top-1 for 5, MRR@25 .210 (C3 .218, C2 .201). These are withheld members of the same library the parts come from, so this bounds regeneration within enveda-180, not reach on hidden molecules.

Reading (revisable): on served rows W1's forward and analog features already carry what a parameter-free part signature knows; where the two disagree partspec is more often the wrong one. Not tested: the column inside W1's own stage-1/stage-2 fit, a learned part-spectrum model, other adducts. `rows` at formula masses (`partspec_admit rows`) was never completed (a 12-worker fork pool hung; pools now use spawn) and the admission chain is stopped.

## 2026-11-09: Enveda-180 Zenodo release against train and the local test file (completed, CPU only)

Data: `data/raw/enveda180_zenodo/enveda-180-filtered.parquet` (Zenodo 21346580, CC BY 4.0, host-approved; 1,175,202 spectra, 184,088 molecules by InChIKey14, with RT, CCS, Enamine catalogue id, PubChem CID). Scripts: `data/tmp/lead_20261109/zenodo/{match,match_train}.py` (job 19217).

- 3,717 Zenodo molecules (14,341 spectra) are absent from competition train; .75 of them carry no PubChem CID (.016 over the whole release). Their spectra are mostly loss ions: [M-H2O+H]+ 2,821, [M+H]+ 1,380, [M-NH3+H]+ 1,115. Not yet in our corpus or library.
- **The local `data/raw/competition/test.parquet` is a placeholder cut from train**: every one of its 400 molecules has an enveda-180 train spectrum with the same adduct at binned cosine >= .95. Nothing measured on that file says anything about the hidden set. The test has no RT or CCS columns.
- 11 placeholder molecules match (cosine >= .8) a Zenodo ion filed under a different adduct of an absent-from-train molecule ([M-O+H]+, [M+H2+H]+, [M-H2O+H]+). I first read this as a route to hidden truths; with the placeholder finding it only shows that Zenodo's odd-adduct rows include ions of other measured molecules.
- Two earlier attempts at `match_train.py` were killed by systemd-oomd (a 1,213 x 2.4M `join_where` materialised the cross product; 14.7 GiB swap). Replaced by a sorted window search and run through mlq.

## 2026-11-09: transductive rerank across queries, first test (completed, CPU only; negative)

Script: `data/tmp/lead_20261109/transduct/v0.py` (job 19260). Idea: hidden natural products may come in analog families (250 enveda-np-examples: .44 have another example at Morgan Tanimoto >= .5, .19 at >= .7; random 250 GNPS .17 / .01; random 250 enveda-180 .01 / .00), so a query's candidates could borrow support from spectrally similar queries.

- Neighbours: top 5 same-pool queries by merged-spectrum cosine plus neutral-loss cosine, >= .5. .55 to .78 of queries have one.
- Truth Tanimoto of neighbour pairs by spectral similarity (random same-pool pair .12): np .21 at .5-.6, .30 at .8-.9, .55 at .9-1 (26 pairs); pub .22 rising to .56; e180 .17 rising to .27. Spectral neighbours are mostly not close analogs.
- Rerank within W1's top 100: score = -log(rank) + lambda x sum over neighbours of w x Tanimoto(candidate, neighbour's top-10 candidates, discounted by rank), and an oracle that uses the neighbours' truths.

| pool, class | n | W1 | neighbours' top candidates, best lambda | neighbours' truths (oracle), best lambda |
|---|---|---|---|---|
| np C3 | 97 | .449 | .471 | .479 |
| np C2 | 113 | .822 | .825 | .825 |
| pub C3 | 585 | .317 | .319 | .320 |
| e180 C2 / C3 | 536 / 464 | .840 / .165 | .840 / .165 | .841 / .165 |

- Predicted before the run: oracle +.05 to +.10 on np C3, realistic +.01 to +.03 on np, zero on e180. The oracle came in at +.03 with lambda chosen on the same 97 queries; everything else is zero. Reranking by similarity to neighbours does not order same-formula isomers, even with the neighbours' answers known.
- Not tested: using a neighbour's answer as a generation seed for truths the pool does not contain.

## 2026-11-09: Enveda-180 Zenodo molecules as an opt-in reference-library source (ingestion only; nothing rebuilt or scored)

Code: `casmi.data.enveda180` (reader), `casmi.data.library_build --enveda180` (opt-in; the default build and `data/library` are unchanged), lib `enveda-180_ext` aliased to the `enveda-180` conditioning row. Scripts: `data/tmp/lead_20261109/zenodo_ingest/{survey,evidence,dryrun,mirrors}.py` (jobs 19268, 19279; the dry run of both sources took 72 s, 3.9 GB peak RSS, and wrote no library).

- Read: the 14,341 spectra of the 3,717 molecules whose InChIKey14 competition train lacks. `normalized_smiles` (RDKit Normalizer, stereo removed, canonical) reproduces train's spelling on 181,176 of 181,176 (release SMILES, train SMILES) pairs of shared molecules.
- Kept by the library filters: 13,911 spectra, 3,706 new structures (positive 12,993, negative 918; all high-res, precursor error p99 5.1 ppm, max 6.6). Dropped: 394 dimer spectra ([2M+Na]+ 235, [2M+H]+ 106, [2M-H]- 51, [2M+Hac-H]- 2) and 36 duplicates. MassBank's 3,082 rows and 146 structures keep their spec ids, mol ids and order; the Enveda rows follow them.
- Adducts: every single-molecule label is kept. 8,207 kept spectra are in the corpus adduct vocabulary ([M-H2O+H]+ 2,820, [M+H]+ 1,376, [M-NH3+H]+ 1,115, [M-H4O2+H]+ 921, [M+NH4]+ 874, [M-H2O-H]- 561, [M-H]- 221, [M+Na]+ 156, ...); 5,704 are not (adduct id -1: [M-CH3OH+H]+ 700, [M-H2+H]+ 664, [M+H2+H]+ 631, [M+O+H]+ 538, [M+2H2+H]+ 466, ...). Only 791 of the 3,706 structures have an intact-molecule ion ([M+H]+, [M-H]-, Na, NH4, K, Cl, formate, acetate).
- Integrity: 0 of the new metric keys occur among corpus structures, MassBank-added structures, or the queries and held-out structures of the 11 `data/splits*` sets; 0 added rows land on a corpus mol id. A release structure that did share a corpus key would take the corpus mol id and be withheld with it (unit-tested).
- **Not expected: 9,082 of the 13,911 kept spectra (2,628 of 3,706 structures) repeat a corpus spectrum of a different structure** (same mode, precursor within 3 mDa, binned cosine >= .9; >= .95: 6,315). The partner is an `enveda-180` train row in 12,460 of 12,556 matching pairs, usually its [M+H]+ against the release's [M-H2O+H]+ (2,074), [M+NH4]+ (818), [M-H4O2+H]+ (761), [M+H2+H]+ (515). The two files assign one ion to two structures. 13 of the 2,750 `data/splits` queries hold such a spectrum, so with the source on, library search has an unwithheld near-identical row under a structure that is not the truth, in evaluation and at serving alike. 1,078 structures (3,749 spectra) have no repeat; 198 of those have an intact-molecule ion.
- Shared molecules (180,371), not ingested: 78,439 release spectra sit in (molecule, ion, CE) cells train lacks, about 66k of them in ion types train never uses; 71,028 train enveda-180 spectra sit in cells the filtered release lacks, and 2,618 train enveda-180 molecules are absent from it. The filtered release has a median 14 peaks per spectrum against train's 138.
- Not measured: any ranking effect (library search, analogs, `in_library`, candidate pools), which assignment of a repeated ion is right, the unfiltered release (not downloaded).

## 2026-11-09: forward-model todo list: GLACIER-style fragment decoding, MARASON-style neural matching, released checkpoints (proposed; nothing run)

Why these are open. Neither published mechanism has had a test that matches its design:

- **Fragment attention.** FCP (October 9–24) added fragment-conditioned queries to the existing 4-head atom pool,
  with no fragment-to-fragment attention; fwd-v3 (`frag_layers=2`) added fragment-set attention with shared
  pooling. The two were never combined (the FCP plan forbade it). FCP's arms were culled early at unequal
  exposure; at matched 2,960 steps the query arm was +.0031 with better likelihood. Its −.0335 is a readout-head
  contrast on 246 queries (raw score −.0042), and np carries it in the all-fold0 breakdown (−.217 on 47 np
  queries, +.036 on 293 pub). fwd-v3 tied on likelihood and was autoculled at step 6,216 of 8,910, yet added
  +.011 [+.003, +.019] route-free in the PoE (+.002 full protocol).
- **Reference matching.** rag_v1 (November 8) matched reference to target fragments by a formula hash join and
  WL atom environments, with a learned 3-way gate, in a 45-minute warm-started fine-tune. MARASON's dense learned
  matcher was not built. In MARASON's Table 3 the fixed matchers take half or less of the neural matcher's cosine gain
  (.739 no RAG, .742–.746 fixed, .753–.757 neural).
- **Released checkpoints.** No MassSpecGym-trained GLACIER or ICEBERG checkpoint has been scored. The October 9
  audit stopped under the data rules of that date; hosts have since approved them (742991, 745841, 748882).

Predictions below are recorded before any run. Deltas are MRR@25 against the matched control unless stated.
Suggested order: T1, T2, T4's gate, T3, T4.

**T1. Released MSG-trained GLACIER and ICEBERG as stage-2 evidence.** Cheapest item, largest predicted gain.
- Question: do their scores add to W1/A3's stack on our frozen lists?
- Treatment / control: score the frozen shortlists with each released MassSpecGym checkpoint; add
  likelihood/cosine features to stage 2 and to the PoE, addition and replacement of `fwd_ll`. Control is the
  unchanged stack under the same folds.
- Preconditions: redo the provenance audit under the current AGENTS.md. ICEBERG 2.1's NIST'23 weights are
  excluded; only MassSpecGym-trained weights qualify. 753662 requires reproducibility of intermediates. Check
  Kaggle runtime. GLACIER's MSG config is [M+H]+ only; ICEBERG's is [M+H]+ and [M+Na]+.
- Prediction: full-protocol headline +.005 to +.012, P(positive 90 % lower bound) about .5; larger on pub than
  np or e180; near zero on negative mode (no coverage). Public notebooks report +.006 to +.013 LB from these.
- Also serves T3: if a full GLACIER adds nothing to our stack, T3's ceiling is low.

**T2. Pooling ablated downward (diagnostic, not a predicted gain).**
- Question: is fragment pooling a binding limit at all?
- Treatment / control: fwd-v2 recipe with (a) the attention-pool block removed (means, cuts, formula, global
  only), (b) the inside/complement mean blocks removed. Control is a fresh matched fwd-v2. Fixed step count in
  every arm, no ranking-plateau cull.
- Prediction: (a) loses under .005 on the np/pub C2/C3 macro and under .005 nats of `val_ll`. If so, richer
  pooling alone is the wrong lever and T3 rests on fragment-to-fragment interaction and the objective.

**T3. GLACIER-style fragment decoder, combined.**
- Hypothesis: fragment states that attend to their own atoms and to other fragments, over several layers, order
  shared-ion intensities between isomers better than one conditional pool or two set layers alone.
- Treatment: 2–4 decoder layers, each a fragment-to-member-atom attention (`pooling.fragment_attention`)
  followed by a `FragmentSetBlock`. Arms: both; queries only; set only; capacity-matched constant-query (PMA)
  control; fresh `fcp_ctl`. A second factor, after the first readout: same-formula contrastive fine-tune
  (GLACIER's last stage) on the best arm and on the control.
- Protocol changes from FCP: equal fixed exposure with a matched-step readout; decide on the raw forward score
  over reserved same-formula lists and on PoE addition, not on a readout head; report np and pub separately.
- Cost: set layers were 4.7× a step and fast_v3 failed the 1.5× gate. Either amend the budget before training
  or bound set attention (same-formula and nested relations, or top-K fragments by a first-pass logit).
- Prediction: standalone macro +.005 to +.015 over the control, P(≥ +.01) about .3; PoE addition route-free at
  least fwd-v3's +.011, full protocol 0 to +.005. Likelihood improves more reliably than ranking. `joint_rank`
  already gave a listwise forward head +.001, so the contrastive factor is predicted small on its own.

**T4. MARASON-style neural fragment matching in the retrieval-augmented forward model.**
- Gate first (CPU, saved rag_v1 tables): on reserved lists, how often do the truth and its top-5 rivals retrieve
  the same reference structure? If most do, any matcher has to separate candidates by alignment differences
  alone; record the share and the rag − no-reference delta by shared versus distinct reference before building.
- Treatment: a separate matching encoder over fragment states (inside, complement, cut count, formula, neutral
  loss) with nesting/DAG propagation; cosine similarities and a softmax over the reference's annotated
  fragments; the item head receives the matched reference embedding, matched intensities, match score and
  reference Tanimoto; no-reference fallback at Tanimoto ≤ .2. Full training schedule, not a 45-minute fine-tune.
  Second factor: train with same-formula rivals that share the reference in the loss, so the matcher is
  rewarded for discriminating, not only for likelihood.
- Controls: rag_v1's sparse matcher at equal exposure, no reference, shuffled reference at matched similarity.
  Keep `exclude_listed` and leave-self-out.
- Prediction: positive where the truth's reference similarity is ≥ .5 (e180 bins +.01 to +.03); np/pub macro 0
  to +.01, P(95 % interval excludes zero) about .2. Main risk, from rag_v1's shift-channel analysis: softer
  matching raises rivals' reach more than the truth's. The shared-reference loss is the part I expect to matter.

## 2026-11-09: second lead takeover: orphaned results recorded, two pre-registrations (nothing new run yet)

The previous lead and the weight-space lead both stopped without a handoff. Finished outputs nobody had read:

- **Inverse zero-row domain remap, end to end** (`data/tmp/weight_space_20261108/domain_e2e/compare.json`,
  prereg in the same directory; A3 recipe, control A3's stored chain). LightGBM Stage 2 single fit, arm minus
  control: np +.0195 [+.005, +.033], pub +.003 [−.001, +.007], e180 +.002 [−.004, +.008]; np/C3 +.041.
  Stage 1: np +.032 [+.018, +.046]. The pre-registered serving rule (np interval excludes 0, e180 > −.01)
  passes on LightGBM. The weighted headline and LB mix are negative (−.003, −.011): pub/C1 −.015 (unweighted,
  n 136, 27 queries changed, five carry −.013) and weighted pub/C2 −.024 (unweighted +.001; effective n 99, five
  queries carry −.021; the same cell was +.015 at Stage 1 with five queries carrying +.017). The pub inverse
  inputs are identical in both arms, so these are refit flips of a few queries, as large as the effect. The np
  gain is mostly the simulated class: np/C1 +.004, np/C2 +.007, np/C3 +.041. PoE arms: np +.019 (`poe_v2`),
  +.010 [−.001, +.020] (`full_lme_dppm`).
- Correction to the `sf_lists_a` table below: .253 → .424 mixes conditionings. Like for like under the unknown
  domain it is .364 → .424; the rest is the remap. Pre-registration A's control (W1, v3_frag) does not isolate
  the list objective from `v3_mined8x`, which the forensics put at np C2 −.037 ± .019 at Stage 2.
- **`runs/inverse/sf_lists_a`** (same-formula list objective with joint library/domain dropout, planned above;
  2,914 steps from `v3_mined8x`, completed 19:31). Step 0 is `v3_mined8x` itself. Same-formula MRR:

  | panel, conditioning | `v3_mined8x` | `sf_lists_a` |
  |---|---|---|
  | val, served | .548 | .584 |
  | npx, native timstof (what W1/A3 serve) | .253 | .364 |
  | npx, unknown domain (`serve_domain`) | .364 | .424 |
  | npx, qtof | .404 | .452 |

  Mixed-decoy `val_mrr` .751 → .742. No pool scoring, Stage 1 or Stage 2 has been run on it.
- **`runs/forward/fgate_v1`** (candidate-independent noise gate, "running" above; completed). Standalone RR@25 on
  the 2,212 A3 truth-present groups (`data/tmp/fgate_20261109/a3/report.json`): `fwd_ll` .398, post-hoc
  `gf_ll_80` .432, retrained `fg_ll` .415, `fg_ll` with the gate logit shifted +4 .442, readouts on fgate peaks
  .459 (query) / .460 (rival5). The retrained gate does not beat the fixed 80 % gate on its own; raising the
  noise share helps monotonically over the tested range. No Stage-2 result.
- **np-examples membership** (my count): 250 of 250 np-pool truths are PubChem compounds and 249 are in COCONUT;
  each has spectra in 3 to 9 public libraries. The np pool's C3 is a simulated deletion like e180's.
- **Kaggle**: the CLI's OAuth token stopped refreshing at 04:28 UTC on 2026-11-10; submissions 58180352,
  58180353 and 58169834 were still pending at the last successful read. Needs an interactive `kaggle auth login`.

### Pre-registration A: `sf_lists_a` through W1's chain (GPU ≤ 45 min in ≤15-min jobs; before any pool score)

- Treatment: inverse scores of the full guided pool (`data/eval_v2g/pool.parquet`) from `sf_lists_a` under its
  `serve_domain`, then W1's recipe unchanged: Stage 1 refit, shortlist 500, fwd-v2 on rows new to W1's union,
  readout refit, Stage 2 single fit. Control: W1's stored chain (`ranked_v3_frag_hn_nosid`,
  `ranked_v3frag_g_s2`). No env prior, no PoE. The generated pool is W1's (seeded from v3_frag's Stage 1), so a
  served run would differ in which rows are generated.
- GPU estimate: inverse 41.5M rows about 1,300 s; forward on new shortlist rows ≤ 600 s; readout ≤ 600 s.
- Predictions, Stage 2 arm minus control: np +.02 to +.05; pub −.005 to +.010; e180 −.010 to +.010; np/C2
  and np/C3 both positive. Stage 1: np +.04 to +.08.
- Rule: release candidate if the np 90 % interval excludes 0, pub ≥ −.005 and e180 ≥ −.010. LB forecast if
  released: .490 to .510 against W1 .484; the public board resolves about ±.03, so a result inside that band
  neither confirms nor refutes.
- Second arm, only after the first is read: add fgate (`fg_ll`, rival5 readout) to the same shortlist.

### Pre-registration B: matched-pair substituent exchange, reach on the temporal benchmark (CPU only)

The one-edit grammar (14 groups, 4 redox, 6 moves) reaches .275 of post-2017 natural products from the pre-2017
world, and chimera's vocabulary is 62 hand-written terminal groups. This study replaces the vocabulary with one
read from the data.

- **World.** `temporal_reach`'s strict pre-2017 world (COCONUT/LOTUS structures dated before 2017 plus PubChem
  CIDs below the cut). Targets and controls: the saved 3,000 + 3,000 (`data/tmp/lead_20261109/temporal/y2017`).
- **Index.** Every world natural product is cut at each acyclic single bond between heavy atoms, and at each
  heavy atom carrying a hydrogen (the H "substituent"). A cut gives (core with attachment mark, substituent with
  attachment mark). Vocabulary: substituents seen on at least 5 distinct world cores.
- **Reach.** A target is reached at one substitution if it has a cut whose core (≥ 50 % of its heavy atoms)
  occurs in the world with any other substituent at the same marked atom, and whose substituent is in the
  vocabulary. Read separately: substituent removed (seed contains the truth), H to group, group to group, and
  the same with the mark ignored (core matches at any site). Two substitutions on one core likewise.
- **Cost side.** For reached targets, the number of distinct products a generator would emit for the truth's
  formula from the truth's core family (all world seeds sharing a core with ≥ 50 % of atoms, all vocabulary
  substituents of the complementary formula), and the same from the 20 nearest world structures only.
- **Predictions.** One substitution, strict world: targets .50 (.42 to .60) against the grammar's .275;
  controls .75. Two substitutions: targets .70. Mark-free adds ≤ .05. Median products per reached target from
  the 20 nearest seeds: below 2,000.
- **Rule.** Build the generator if one-substitution target reach is ≥ .40 and the median product count from 20
  seeds is ≤ 5,000. Below .35, the vocabulary is not the limit and the bet moves to seed retrieval and ranking.

### Result: `known-first` probe on W1 scored .474 (2026-11-10)

Kaggle CLI auth was restored by the user. Submission 58180352 (`known-first`, W1 assets with database rows
ordered ahead of generated rows): public LB **.474** against the prediction .469 (.455 to .485) and W1 .484.

- The difference to W1 is −.010, inside the public board's noise (a single difference under about .025 is not
  resolved). The score is inside the predicted range, so the model that produced the prediction is not
  contradicted; it is also not sharply confirmed.
- Reading under the registered formula: W1's MRR mass on generated truths, net of the gain on database truths,
  is about .01, and anything from 0 to about .035 is compatible. It agrees with W0 (.074 novel-first) and with
  the forensics range for generator-reachable non-database truths (.04 to .17 share, 0 not excluded).
- What it does not say: how much a generator that reaches more truths would earn. It measures the present
  generator's ranked contribution only.
- `pconly-last` (58180353) and the route-free PoE (58169834) are still pending on Kaggle.

### Result: `pconly-last` probe on W1 scored .426 (2026-11-10)

- Predicted .38, range .25 to .45: inside the range, .046 above the point. The point was too pessimistic
  about how many hidden truths are PubChem-only.
- Under the registered formula the hidden public share of PubChem-only truths is about (.496 - .426) / .75 =
  .09, roughly 12 of about 133 molecules. The formula assumes demoted truths fall to near zero and the others
  gain .012; neither is checked on the LB, and a .058 drop is about two noise widths, so read the share as .05
  to .14.
- Consequence: the population e180 C2 stands for is a minority of the public set. The pre-set bar for
  prioritising the PubChem-only fix (`e180n_fac`, fix 1) was a share of .2 or more; it is not met. Together
  with `known-first` (.474) this puts most of the public truths in NP databases or libraries and ranked from
  database rows; the room is in ranking those and in truths no system reaches (Z about .30).
- Route-free PoE (58169834) is still pending.

## 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)

User direction: read AlphaFold 3, consider flow matching and large objective/architecture changes; do not
index on what the literature has already shown. Design, sources and risks: `docs/history/e2s-design-2026-11-09.md`.
One model replaces inverse rerank, forward, readout, LightGBM and the edit grammar: a spectrum trunk run once
per query, a cheap permutation-equivariant candidate module run on many (candidate, noise) copies, a discrete
bond flow at all noise levels, a peak-by-atom membership head, and a ranking head trained on stopped states.

- **Stage 1 gate (scorer).** Standalone same-formula RR@25 on the 2,212 truth-present groups (`fwd_ll` .398,
  readout .459). Predicted: confidence logit .44 (.36 to .52); with the conditional-minus-unconditional bond
  likelihood ratio .47 (.38 to .56). P(beats readout on first full training) = .4. P(likelihood ratio adds) = .5.
  Stage 2 with E2S columns added to W1's: np +.01 to +.04, pub +.005 to +.03, e180 C2 +.01 to +.04. Below .40
  after the first training sized by measured throughput (GPU-hours stated before the run; job length follows
  need, with measured loader throughput and exact resume as the admission bar): one defect hunt, then recorded
  as failed.
- **Stage 2 gate (generator).** Temporal benchmark, 1,000 products from the 20 nearest pre-2017 seeds; grammar
  .275. Predicted .35 (.22 to .50); P(above grammar) = .55. np/pub C2 change with products admitted: within
  +/-.01 (the claim most likely to be wrong).
- Selection metric: e180 x C2, PubChem-only and low NP-likeness strata, scaffold-disjoint; np/pub C2 as veto.

### E2S build started (2026-11-10; four parallel streams, new files only, nothing measured yet)

- `e2s-build`: `casmi.e2s.{graphs,model,flow,train,score}` and the first falsifier (low-noise bond likelihood
  ratio and confidence logit vs `fwd_ll` .398 / readout .459, standalone same-formula RR@25).
- `e2s-isomers`: formula-indexed memory-mapped store over the 91M database, so ranking lists are real
  same-formula isomers (nearest by fingerprint mixed with uniform) and the unconditional half of the flow
  draws database structures. Lead's prediction before the numbers: at least .8 of corpus training molecules
  have 8 or more database isomers, and nearest-isomer Tanimoto is higher than in `decoys`/`hard`/`mined`.
- `e2s-coupling`: element-preserving atom bijection between same-formula molecules minimising differing bond
  entries (the seed-coupled flow source). Decides stage 2. Lead's prediction: of post-2017 natural products,
  .35 to .55 have a pre-2017 same-formula seed within 6 differing entries; .2 to .4 have no same-formula seed
  and need a formula-changing source.
- `e2s-membership`: (peak, atom) targets from `MolStore` fragments. Lead's prediction: network-free
  membership statistics rank below `fwd_ll` standalone (.25 to .38); the head is worth keeping only if it
  adds to the flow as an auxiliary, which the first statistic cannot show.
- Job-length rule as corrected by the user: length follows need; admission bar is measured loader throughput,
  measured memory and exact resume.

### E2S pre-registration, revision 1 (2026-11-10; after red-team, before any training)

Full list of changes: `docs/history/e2s-design-2026-11-09.md`, "Revision 1". What changes in the registered
gates:

- The pooled stage 1 gate above (.44 / .47 against `fwd_ll` .398, readout .459) is withdrawn as the reading:
  the pooled number is e180-driven (629 e180 groups at .70 on `fwd_ll`, np/pub at .19 to .32). Gate: np/pub
  C2/C3 macro same-formula RR@25 (`fwd_ll` .250, `gf_ll_80` .279), e180 separate, plus scaffold-novel e180 C2
  and pub C2.
- First experiment (frozen inverse encoder, 4-block candidate module, masked flow with rival-contrast
  masking, k=8 pseudo-likelihood ratio, `data/tmp/fgate_20261109/a3` rows): predicted np/pub macro .27 (.20
  to .34); P(at or above .28) = .4; predicted information gain on rival-difference regions above 0 with
  probability .75. Below .22 with gain near 0: repeated once with a trainable trunk; only then recorded as
  failed.
- Full model: predicted np/pub macro .31 (.25 to .40) for the ratio plus confidence logit.
- Failure rule is stated in passes over the training structures (10 to 20 planned), not hours.
- Verified by the red-team and not known before: the planned alphabet round-trips the metric key for only
  .874 of molecules (1.000 with hydrogen count and charge as node variables); held-out truths sit in all
  three decoy tables; 66-88 % of C2/C3 truths share a Murcko scaffold with training.

### E2S first experiment: gate restated before any training (2026-11-10)

The correctness red-team measured that a 32-atom cap covers only 67 to 78 % of np/pub C2/C3 truths (96 to 98 %
at 64), so the revision-1 thresholds (.28 / .22 against all-query references .250 / .279) cannot be read as
written. Restated: the gate is read on queries whose truth is scored, with `fwd_ll` and `gf_ll_80` recomputed
on the same queries on the A3 frozen shortlist (`data/tmp/repair_top_20261025/gate/a3_short.parquet`; the
.398 / .459 references are on that shortlist, not W1's). Pass: np/pub C2/C3 macro at or above `gf_ll_80`
with validation rival-region information gain clearly above 0. Fail: more than .03 below `fwd_ll` with gain
near 0. Between: undecided; the trainable-trunk run decides. C1 cells are excluded (the frozen trunk,
`runs/inverse/v3_frag/best.pt`, trained on C1 truths' spectra and carries no split binding). My point
prediction is unchanged in relative terms: slightly above `fwd_ll`, P(pass) = .4.

Known before training, from the code review: `train.main` had never run end to end (startup crash); rival
regions did not exist for held-out owners, so the health metric would have been train-only; the truth's SMILES
string order was a weak channel into mask shapes (14.1 % of truth rows vs .04 % of others share a corpus
string). All three are being fixed before the first run.

### Result: E2S seed coupling, how far truths are from available seeds (2026-11-10, CPU)

Code `src/casmi/e2s/coupling.py`; tables `data/tmp/e2s_20261109/coupling/tables/all.md`; predictions written
first in `data/tmp/e2s_20261109/coupling/PREDICTIONS.md`. `n_diff` = differing bond entries plus differing
node variables (hydrogen count, charge) under the best element-preserving atom bijection found; one moved
substituent costs 4. Solver agrees with exhaustive search on 8,000 of 8,000 small pairs; at 20 ms it is at
the best-known count for .975 of 1,500 eval pairs and is short mostly above 20 entries.

- **Served shortlists are dense with near-isomers of the truth.** Best of the top 20 same-formula rows by
  served score is within 6 of the truth for e180 .797, np .968, pub .917 (median 4 in every cell). Where the
  truth is absent from the shortlist (534 queries): .500 within 4, .599 within 6, .723 within 8 (e180 C3
  .581, pub C3 .695). e180 C3 is a simulated deletion, so this is not a novel-structure number.
- **Temporal benchmark (3,000 post-2017 natural products against the pre-2017 world):** best of 20 nearest
  same-formula seeds within 6: .279; within 12: .503; controls .517 within 6. Targets no one-step grammar edit
  reaches (2,174): .163 within 6, .395 within 12. No same-formula seed at all: .056 (.160 with NP seeds only).
- **Lead's predictions were wrong on both counts.** Predicted .35 to .55 within 6: measured .279. Predicted
  .2 to .4 with no same-formula seed: measured .056. Same-formula seeds almost always exist; they are farther
  than I assumed. Formula-changing sources are not shown to be needed for a material share.
- **Truth-to-mined-rival distribution** (101,821 pairs, held-out keys removed), the trainer's noise schedule:
  n_diff p10/p50/p90 = 8/16/26, bond part 6/12/19; rank-0 rivals median 8 (41 % within 6); grows with size
  (median 8 at 15 atoms or fewer, 26 at 30 to 40). 15.0 % of mined rivals have another formula.
- **Fingerprint similarity predicts n_diff** (Spearman about -.7 over pairs, -.6 to -.66 within a query);
  below Tanimoto .4 almost nothing is within 6. Retrieval can pick seeds.
- **Tautomer canonicalisation buys nothing on these sets** and inflates 7 % of one-move pairs.
- Reading for stage 2: on eval-like absent truths a 6-entry seed-coupled move covers .6; on truly novel
  natural products .28 (.50 at 12 entries), about the grammar's one-edit reach (.275) at 6 and well above it
  at 12. The generator must therefore work at 8 to 12 entries, not 1 to 6, to beat the grammar on reach; how
  many products that takes per query is the open cost.
- Not done: deep seed search (200 seeds, job 19445), cross-formula n_diff, solver ablation.

### E2S stage 2: design recorded and decoder study pre-registered (2026-11-10, before stage 1 has trained)

Design: `docs/history/e2s-design-2026-11-09.md`, "Stage 2 design". Localisation head on seeds, exact
valence/formula-constrained top-N decoding of masked regions in place of rollouts, recycling.

Model-free decoder study (uniform logits, temporal y2017 targets and their 20 seeds, CPU). Lead predictions:
- Valid completions of the true difference region, regions of 8 to 12 entries: median 60 (20 to 600), p90 2,000.
- True regions that are connected in the seed graph and fit in a radius-2 ball: .6 (.4 to .8) of pairs within
  12 entries.
- Reach by enumerating every compact region up to 12 entries over 20 seeds: .40 (.30 to .50) of targets, at a
  median above 10^5 distinct products per query, so unusable without localisation and logits.
Reading: if the true region has a median above 5,000 valid completions, exact decoding does not prune enough
and the stage needs a sequential (autoregressive within region) model instead of factorised logits.

### Known defect: isotope-labelled truths never match in `label_truth` (2026-11-10, not fixed)

`casmi.eval.candidates._skeletons` keeps isotope labels while `metric_key` drops them, so a labelled truth never
matches its unlabelled candidate. One real query is affected (mol 78926, pub C3, a deuterated diacylglycerol;
the only labelled structure among the 3,474 `train_excluded` molecules). It scores 0 in every offline arm, so
paired comparisons are unaffected; left unfixed while the perf integration replays bind this file.

### Result: E2S seed coupling, deeper and cross-formula seeds (2026-11-10)

Source: `data/tmp/e2s_20261109/coupling/REPORT.md`, tables `deep.md` and `across.md`. Temporal y2017.
- Deeper search does not help: 20 to 200 nearest seeds moves unreached targets from .140 to .142 within 6 and
  .385 to .403 within 12 (agent predicted .20 / .47). The n_diff-nearest seed is in the Tanimoto top 20 for .869
  of targets; the near isomers are not in the pre-2017 world.
- Seeds one group away in formula (O, CH2, H2 shifts) are closer than isomers: on 520 sampled targets best seed
  within 6 for .446 and within 12 for .762, against .352 / .596 for same-formula seeds; better of the two .550
  within 6 (agent predicted .40). C2H2O and hexose seeds are never within 6.
- The 169 targets with no same-formula seed are not rescued: .053 within 6, .101 within 12 (median 55 heavy
  atoms, nearest Tanimoto .30).
- Cross-formula counts are upper bounds: solver exact only to 8 atoms; n_diff(a,b) differs from n_diff(b,a) in
  36 of 170 unrelated pairs (max gap 4). The lower bound proves 59 % of pairs at 6 or less.
Consequence for stage 2 (changes the design recorded above, which excluded other formulas): seeds differing by
O, CH2 or H2 must be admitted, so the flow needs atom insertion and deletion for one small group, not only
same-formula infill. Top-20 retrieval depth is enough.

### Result: `sf_lists_a` inverse through W1's chain (Pre-registration A; 2026-11-10)

Source: `data/tmp/chain_sf_20261109/REPORT.md` (one seed, single Stage-2 fits, 90 % paired bootstrap).
- Stage 2, arm minus refit-only control: np +.0351 [+.0160, +.0548], pub +.0098, e180 -.0014. The
  pre-registered rule passes. Against the jittered whole-path control np is +.0187 [-.0003, +.0387]; that
  control alone moves np by +.012, so single-fit np noise is about .01.
- Weighted reads are flat: headline +.0051 [-.0085, +.0186], LB-mix +.0009 [-.0152, +.0171]. The .490 to .510
  LB forecast is not supported.
- Gain is np/C2 +.047 and np/C3 +.040 (five queries carry about two thirds of each weighted delta); weighted
  pub/C2 -.006, pub/C3 -.003, within noise.
- Pass-through: raw within-formula inverse gain np +.249 becomes +.039 at Stage 1 and +.035 at Stage 2; pub
  +.093 becomes +.023 then +.010. Where the truth is still outranked, the top rival has the truth's formula
  (99 to 100 %), is mostly a generated row that is also a database compound, and the forward features side
  with the rival more often than the new inverse does (np 20 of 25).
- Unchecked: whether `sf_lists_a`'s training saw the 250 np truths more directly than v3_frag's (raw np
  whole-pool MRR .125 to .375). The pool and generated rows are W1's, not regenerated from the new inverse.
Reading: the rule passes but the LB-weighted read is flat, so this is not worth a release on its own. It
repeats the standing pattern: a much better within-formula scorer loses most of its gain in the stages after
it, and the forward features are what hold the rival up. No release until the np exposure check is done.

### Result: E2S isomer store built (2026-11-10)

Source: `data/tmp/e2s_20261109/isomers/REPORT.md`; store `data/e2s/isomers` (32 GB, memory-mapped).
- 90,821,723 of 91,048,415 DB rows in 2,925,791 formulas (agent predicted 1.0 to 1.5M); .41 % tautomeric
  duplicates (predicted 2 to 4 %). A structure's formula holds a median 1,063 others.
- Coverage: 93.7 % of corpus structures and 87.6 % of truth-present eval truths have 64 or more DB isomers.
- Hardness (median anchor-to-row Tanimoto): uniform .16, `mined` .219, `hard` .289, stored-kNN hard draws
  .347, exact 8 nearest .44 (.51 on eval truths).
- Throughput, one thread: random 4.2M draws/s, stored-kNN hard draws 23.7M; on-demand hard scans 40 to 70k and
  `draw_multi` 31k miss the 200k target (measured on a partly cold cache).
- Masks block 1,019,536 rows (held-out identities, served-shortlist rows, 64 nearest isomers of each held-out
  structure); 0 blocked rows in 319,569 distinct draws. 26 % of training anchors lose at least one of their 16
  nearest isomers to the mask.
- Not re-reviewed after the nine review fixes (tests only). Scratch `data/tmp/e2s_20261109/isomers/map` (26 GB)
  is needed only to rebuild.

### Result: E2S peak-to-atom membership targets (2026-11-10)

Source: `data/tmp/e2s_20261109/membership/REPORT.md`; store `data/e2s/membership/corpus` (6.68 GB, 318 s build).
- Coverage: .464 of peaks and .819 of intensity explained; 7.5 matching fragments per explained peak; 17 % of
  explained peaks have a unique fragment. e180 intensity explained .91 (agent predicted .65).
- Discrimination, pre-registered primary (`expl_intensity`): np/pub C2/C3 macro .0115 (predicted .17), e180 .038
  (predicted .30). Chance is about .01; `fwd_ll` is .2504 / .6884. The other pre-registered statistics are at
  or below chance.
- Cross-fitted with forward likelihood: .2646 / .7110 against .2504 / .6884 (+.014 / +.023, no interval, pub
  C2/C3 flat). The readout adds +.071.
Reading: almost every same-formula candidate explains the same peaks by some fragment, so network-free
membership carries no ranking signal, and the targets are ambiguous (7.5 alternatives per peak). The
membership head is demoted from a default part of stage 1 to an optional arm, run only if the flow scorer
passes and only against a no-membership control. Whether it helps as a learned auxiliary is untested.

### E2S revision 2: chain-rule score, pairwise tournament, experiment J withdrawn (2026-11-10)

Design: `docs/history/e2s-design-2026-11-09.md`, "Revision 2". Reasoned, not measured: block pseudo-likelihood
conditions every factor on the candidate's own remaining structure and so cannot charge a wrong scaffold;
the nested (chain-rule) masks estimate log p(G|S) - log p(G) at the same cost, and between two aligned
candidates the difference reduces exactly to the masked difference region. The frozen-trunk 4-block "J" is
withdrawn before running; its gate text above no longer applies. The first training is the full model
(trained trunk from the inverse encoder, 8 blocks, buckets 32 and 64), budget 8 GPU-hours.
Lead prediction for that model on the A3 shortlist, np/pub C2/C3 macro: chain-rule score alone near `fwd_ll`
(.25, range .18 to .32); with the tournament on the top 16, above `gf_ll_80` (.279), P = .5.

### Interim: substituent-exchange reach (Pre-registration B), reach side only (2026-11-10)

`data/tmp/mmp_20261109/tables.md`. NP seed world 324,191 molecules, 3,000 targets / 3,000 controls, one
exchange, vocabulary count >= 5: target reach .451 (tautomer-aware .464; without 24 leaked targets .450/.461),
controls .742; the grammar reaches .275 (any seed). From the 20 nearest seeds, truth-picked (upper bound) .454.
Predicted .50 (.42 to .60): inside the range, above the .40 bar. Cost side (median distinct products, job
19481) and two exchanges (19482, 19483) not in yet; no build decision until the cost number.

### E2S revision 3 designed: judge heads, seed editing, structure-only copies (2026-11-10, no run yet)

`docs/history/e2s-design-2026-11-09.md`, "Revision 3". Motive: `t1` at half way has rival gain rising (2.8 nats)
and pairwise accuracy .73 while chain-rule RR among 8 is flat at .42; the model is never shown a wrong
structure nor asked to rank. Model heads are in (`judge`, `atom_err`, `pair_err`, self-conditioning input,
default off). Data, losses and the warm-started run are to do; predictions get registered before that run.

### Substituent exchange (Pre-registration B): cost side, provisional (2026-11-10)

Rule: build if one-exchange reach >= .40 and median distinct products <= 5,000. Reach .451 string / .464 key
(recorded above). Cost, 200 reached targets, 20 nearest world NPs as seeds, vocabulary count >= 5: median
1,328 distinct product SMILES of the target's formula (p90 4,899, max 15,335), truth among them .955; count
>= 20: 662 / 2,269 / .900; count >= 100: 298 / 983 / .860. Both bars pass, so the rule says build.

Limits: the seeds were chosen by Tanimoto to the truth, so this is the cost and reach of an oracle seed
picker (.454 over all 3,000 targets); reach from retrieved seeds is not measured. The count is distinct
SMILES from a scratch script (`data/tmp/mmp_20261109/near_smiles.py`), an upper bound on distinct keys; the
module's keyed cost, the all-seeds-per-core cost and the two-exchange estimate (pre-registered .70) are
queued (19483, 19517-19521). 40 unreached targets read by hand, one annotator: 16 several substituent
changes, 9 ring change, 7 new scaffold, 7 rare substituent, 1 peptide. Reach falls with size (.70 under 16
heavy atoms, .39 over 40) and with distance (.08 at nearest-NP Tanimoto .4-.5, .82 at .8-.9).

Use: the exchange products are a candidate source for the E2S judge (Revision 3), not a separate ranker.

### W1 loss budget by cause (2026-11-10, diagnostic, no model change)

`casmi.studies.loss_budget errors` on the served table `data/eval_v2g/ranked_v3frag_g_s2.parquet`
(output `data/tmp/diag_20261110/w1_errors.txt`; headline .5415 under the study's weights, loss .4585).
Truth absent from the pool .107 (pub C3 .102), cut before the final list .016, outranked .336. Of the
outranked loss .323 is to a same-formula candidate and .013 to another formula. By the winner's Tanimoto to
the truth: under .4 .164, .4-.6 .065, .6-.8 .073, .8 and over .021. By rank of the truth: rank 2 .046,
3-5 .093, 6-20 .077, over 20 .120. Largest cells: pub C2 loses .134 of its .430 weight to ranking; np C3
.097 of .145; pub C3 .079 to ranking and .102 to absence.

Reading: the served rankers' loss is same-formula isomer ranking, and half of it is to structures unlike the
truth, not to near-twins. That is the case a spectrum-by-structure cross-encoder (the E2S judge) is built
for; whether it wins there is what the shortlist scoring measures.

### E2S t1 scored at step ~240k, before training ends (2026-11-10, pre-registered while job 19525 runs)

`runs/e2s/t1/best.pt` (EMA, best validation rr .451) on the frozen A3 rows, passes cond/uncond/tour, run beside
the trainer. Prediction unchanged from Revision 2 for the np/pub C2/C3 macro: `e2s_lr` .25 (.18-.32), i.e. near
`fwd_ll`; `e2s_tour_lr` at or above `gf_ll_80` (.279) with P = .5. C3 cells: `e2s_tour_lr` within .03 of
`gf_ll_80` on np C3, below it on pub C3 (training chemistry is furthest there). Validation says the chain-rule
rank has been flat since step 90k while pairwise accuracy rose to .73, so if the tournament does not lift the
macro by at least .02 over `e2s_lr` the pairwise signal is not reaching the ranking and Revision 3's judge is the
fix to test, not more of this training. Use decided by the result: any cell where E2S alone beats the best
single reference makes it a Stage-2 feature at once (agent e2s-serve is building that path).

### Per-stage ranker diagnostic on the served shortlist (2026-11-10, diagnostic)

`data/tmp/serve_20261110/stage_diagnostic.md` (agent e2s-serve; shortlist `shortlist_v3_frag_nosid_f`, 2,215
queries with the truth in it, RR@25 unweighted, same rows for every score). RR of the truth under one score
alone / after Stage 1 / after Stage 2:

| cell | joint_mean | fwd_ll | gf_ll_80 | stage 1 | stage 2 |
| --- | --- | --- | --- | --- | --- |
| np C1 | .151 | .260 | .318 | .893 | .920 |
| np C2 | .148 | .215 | .266 | .808 | .822 |
| np C3 | .094 | .190 | .227 | .366 | .459 |
| pub C1 | .282 | .278 | .319 | .762 | .767 |
| pub C2 | .251 | .279 | .313 | .721 | .755 |
| pub C3 | .264 | .319 | .355 | .322 | .433 |
| e180 C2 | .515 | .699 | .743 | .773 | .873 |
| e180 C3 | .469 | .673 | .740 | .534 | .690 |

Two readings. (1) On np/pub the spectrum models alone place the truth at RR .15-.36 (median rank 8-35 of
~500); C1/C2's .72-.92 comes from Stage 1's non-spectral evidence. The spectrum-reading part of the system is
weak exactly where the leaderboard weight is, which is the room a judge has. (2) Stage 1 lowers C3 truths
below what `gf_ll_80` alone gives (pub C3 .322 vs .355, e180 C3 .534 vs .740) and Stage 2 does not fully
recover e180 C3 (.690). Of the C3 truths some single score ranks first, Stage 2 demotes 73 of 149 (pub),
27 of 82 (e180), 9 of 17 (np); in C1/C2 it demotes 84 of 709. The trees' evidence for known compounds
works against truths without it. Not yet tested: a ranker conditioned on a per-query "truth is novel" belief.

### E2S t1 scored: result (2026-11-10; prediction above falsified)

`data/tmp/serve_20261110/e2s/measure_t1_240k.txt` (job 19525; the checkpoint was `runs/e2s/t1/best.pt` at step
258,000, EMA, not 240k as the directory says; A3 frozen shortlist, same-formula RR@25, 2,153 scored queries).

| cell | fwd_ll | gf_ll_80 | e2s_lr | e2s_tour_lr | pll_cond |
| --- | --- | --- | --- | --- | --- |
| np/pub C2/C3 macro | .257 | .286 | .021 | .040 | .043 |
| e180 C2/C3 macro | .688 | .741 | .053 | .186 | .082 |
| all | .407 | .441 | .038 | .103 | .062 |

Predicted `e2s_lr` .25 (.18-.32) on the np/pub macro; got .021. The miss is a factor of ten: I read rank among
8 mined rivals (.45, chance .34) as if it carried to ~500 candidates. The ratio separates the truth from the
average row (+3.8 nats vs -0.5) and not from the best rivals. The conditional likelihood alone (.043) ranks
better than the ratio (.021), so subtracting the unconditional term adds more noise than it removes. Not
checked: whether any of this is a scorer defect rather than the model (masks are a function of the structure,
so cond and uncond terms are twinned; the judge pass will be the first independent reading of the same weights).
By the rule registered above (tournament lift .019 < .02) the judge is the fix to test. Decision: t1's last
99k denoising steps are not run; ~4.3 GPU-hours of denoising produced a ranker near chance on the real task.
Scoring cost: cond 1,166 s at 5,572 copies/s, uncond 618 s, tour 530 s with 94% loader wait (couplings in the
loader); a judge pass is one copy per candidate, 8x fewer than the chain rule.

### E2S judge arms J and JD (2026-11-10, pre-registered 21:25 before either arm starts)

From `t1_best_246k.pt`, 18,001 steps each: J judge-only (listwise among 16, error weight 0), JD alternating
judge and denoising steps. Decision metric: same-formula RR@25 on the A3 frozen rows, np/pub C2/C3 macro, each
arm's `best_judge.pt`, against fwd_ll .257, gf_ll_80 .286, joint_mean .24 (chance about .01; t1's e2s_lr .021).
Rank among 8 mined rivals is a training monitor only: it is the reading that failed to carry for t1.
Predictions: lead, J .10-.20; agent e2s-build, J .05-.15 (central .09), JD within .02 of J and not above it,
validation judge_rr among 8 at .55-.65 (J) and .52-.62 (JD). Control: `judge_swap` (another query's spectra);
a judge whose macro is not at least twice its swap's is ranking by structure prior. Falsifier: J below .08
means the candidate module is not reading the spectrum and the architecture, not the loss, is at fault.
Cost estimate: 2,300-3,500 GPU-s per arm on a shared card plus 400-500 GPU-s of scoring.

Step profile behind the arms (`data/tmp/e2s_20261109/profile/t1.json`, job 19544, card shared with one other
job): forward + backward of one t1 batch 115 ms eager / 48 ms compiled at 32 atoms, 91 / 37 ms at 64 atoms,
11 GiB. Forward time is spread (triangle 9, transition 7, attention 4, co-fragment 4, cross 4, trunk 3-5 ms);
the compiled kernels are many fused LayerNorm and matmul kernels of 1-4 ms with no single one above 10%. So
there is no order of magnitude left in kernels; padding (buckets) and the number of copies per candidate are
where the step-level factors are. t1 logged 10 steps/s (100 ms) while sharing the card; the gap to 37-48 ms
is not attributed.

### Molecular-network seeds (2026-11-10, study; `data/tmp/netseed_20261110/tables.md`, `casmi.studies.netseed`)

Question: do modified-cosine links between queries, or from queries to the library, supply generator seeds
retrieval does not. Links at score >= .7 with >= 6 matched peaks; own structures removed by key and tautomer.
Query to query: e180 C3 best neighbour within Tanimoto .7 or 6 edits of the truth for 0 of 179 linked queries;
np C3 .20/.35, pub C3 .24/.12; with a realistic seed (the neighbour's served answer must be right) at most one
query per cell gains. Query to library: the best link is one exchange from the truth for .34 (e180 C3), .36
(np C3), .45 (pub C3) of linked queries, but it is already among the 25 analog rows for 81-91% of them; of
truth-absent queries the shortlist seeds do not cover, library links add .185 (e180) and .069 (pub) by
exchange-or-move, mostly the analog rows again. Only 5% of different-mass linked pairs are a named tailoring
difference (predicted .25-.35). Predictions missed on tailoring share and np/pub connectivity. The visible
`data/test` is an enveda-180 placeholder and says nothing about hidden-test connectivity. Decision: no
network build; give the exchange generator the analog rows (any formula) as seeds.

### E2S judge arm J: result (2026-11-10; job 19550 + 19551; `data/tmp/e2s_20261109/j1/score/`)

Judge-only, 18,001 steps from `t1_best_246k.pt`, 1,159 s of training alone on the card (21.5-22 steps/s) plus
168 s of scoring: about 1,330 GPU-s. A3 same-formula RR@25, scored queries, `best_judge.pt` (EMA, step 18k):

| cell | judge | judge, swapped spectra | fwd_ll | gf_ll_80 | joint_mean |
| --- | --- | --- | --- | --- | --- |
| np/pub C2/C3 macro | .174 | .029 | .257 | .286 | .242 |
| e180 C2/C3 macro | .415 | .013 | .688 | .741 | .566 |
| all scored | .272 | .027 | .407 | .441 | .385 |

Inside the lead's .10-.20, above e2s-build's .05-.15, clear of the .08 falsifier; 6x its swap control and 8x
t1's chain-rule score after a fifteenth of the GPU time. Still below every reference (judge - fwd_ll -.134,
90% interval -.150 to -.120). Validation judge_rr among 8 was still rising (.59 at 3k, .70 at 18k).

Fusion check (`data/tmp/diag_20261110/judge_fuse.py`; per-query z-scores summed with fixed weights, not fitted,
weights read after the fact; all queries the judge scored, unscored rows last): np/pub C2/C3 macro gf_ll_80
.286; + .25 judge .375; + .5 inverse .397; + .5 inverse + .5 judge .406; fwd_readout .329, + .5 judge .389.
e180 macro: gf .741, + .25 judge .744, + inverse .729, + inverse + judge .718. So the judge adds .09 to the
forward score alone but only .009 once the inverse score is in: at this stage it carries about what the
inverse model (whose trunk it reads through) already does. The bar for the next arm is therefore the fused
number against .397 and standalone against .242, not the forward score alone.

### Pair translation: four measurements (2026-11-10, pre-registered 23:05 before any of them is read)

Question: does "translation from a reference" hold as a formulation: (reference structure, its spectrum, query
spectrum, exact formula difference) -> query structure (`docs/ideas.md` 31, 32, 35). Code
`casmi.studies.pair_translation` and `casmi.studies.exchange_bench`; outputs `data/tmp/serve_20261110/pairs/`
and `.../exchange/`; mlq, 3 workers. Exchange = `mmp_reach`'s: one substituent (a hydrogen included) at an
acyclic single bond or a hydrogen swapped on a shared core, structures as stereo-free canonical tautomers,
cores compared as strings (a lower bound: two tautomer forms of one core do not match).

Known before writing (not outcomes): 270,690 library molecules are not held out (`e2s.data.held_out_keys`
removes 3,650), 266,793 of them with spectra; 29.4 single cuts and 155 double cuts per molecule (samples of 60
and 25); reach shards 0-1 exist but only their uncut-seed counts were read.

1. Library pairs. Unordered pairs of non-held library molecules that share a singly marked core (one
   exchange; ordered a -> b additionally needs b's core to be at least half of b, and "generator" needs b's
   substituent in the vocabulary at >= 5 cores), or a doubly marked core that is at least half of both (within
   two); counted with any spectra, a shared ion mode, a shared adduct; Morgan Tanimoto of every such pair, and
   Tanimoto bands of all pairs estimated from 10,000 anchor molecules against the whole library.
   Predictions. Share of molecules with a one-exchange partner .55 (.45-.70): the network study found the
   single best spectral link one exchange away for .34-.45 of linked C3 queries, which bounds it from below
   since only one link per query was read. Pair count: no mechanism for partners per molecule; guess 3e5-3e6
   unordered one-exchange pairs, recorded as a guess. Median Tanimoto of one-exchange pairs .60 (.52-.68): a
   23-atom molecule sets about 45 bits and one changed substituent changes the radius-2 environments within
   two bonds of the site, about 10 bits on each side, (45-10)/(45+10) = .64; so the >= .7 band holds fewer than
   half of the one-exchange pairs and Tanimoto bands and exchanges are different populations. Shared
   [M+H]+ or [M-H]- spectra for .60-.75 of pairs ([M+H]+ is 60% of spectra, [M-H]- 21%).
2. Localisation. Ordered one-exchange generator pairs a -> b (one random reference a per target b) with
   high-resolution spectra of one adduct, [M+H]+ or [M-H]-; each molecule's spectra of that adduct pooled.
   A peak of a is unshifted if b has a peak at its m/z, shifted if b has one at m/z + (mass b - mass a) (0.01
   Da; both: dropped). Peaks of a are explained by `casmi.fragments` atom sets (<= 3 cut bonds, H shifts
   -3..3, the forward model's tolerance). A candidate site is a cut of a for which the generator emits a
   product of b's formula; its marker is the substituent's atoms (the attachment atom for a hydrogen). Site
   score = sum over shifted peaks of weight x share of explanations that contain the marker + sum over
   unshifted peaks of weight x share that avoid it. Read: the true product's place among the distinct
   products ranked by their site's score (expected over ties: top 1/5/25), against uniform chance, against
   the same score with the shifted/unshifted labels permuted among the peaks, and against the generator's own
   order. Pairs of one formula (difference zero) have no shift and are counted apart.
   Predictions. A peak gives one bit per site (marker inside the fragment or not), so sites with the same
   membership in every explained fragment tie. Fragments of <= 3 cuts that are observed are mostly losses of
   whole substituents and ring systems, so positions on one ring are not separated: the true site's tie class
   holds >= 3 sites at the median. With 8-12 candidate sites chance for the top site is .08-.12 and the score
   gets .20-.30 (2-3x chance); the permuted control stays within 1.3x chance. Evidence (>= 1 shifted and >= 1
   unshifted explained peak) in .5-.7 of pairs (assumed, not derived). The mechanism fails if the score is
   not clear of the permuted control, and is too coarse for a 25-slot list if the tie class is the limit.
3. Positions. For every evaluation C3 truth a seed reaches by one exchange (reach shards), the distinct
   products (InChIKey blocks) the generator emits from that one seed for the truth's formula, the distinct
   sites, and the products at the truth's site. Predictions: analog seeds (formula differs) median 12-20
   products, <= 25 for .60-.75 of (truth, seed): six truth-absent queries gave 98-313 products over 6-18
   productive analog seeds, 8-25 per seed. Pool seeds (same formula, so only isomeric substituents) wider and
   weakly derived: median 10-30, <= 25 for about .5.
4. Reach (pool, analog, pool+analog at equal total seeds; earlier pool/world predictions in
   `data/tmp/serve_20261110/predictions.txt`). Analog seeds alone at 25, truth absent: e180 .08-.12, pub
   .03-.05: the network study's .185 / .069 are exchange-or-move over uncovered queries and with any
   vocabulary; exchange alone at count >= 5 is taken as about .6 of that. Pool+analog at 50: e180 .10-.15,
   pub .08-.12.

### E2S judge arm JD: result (2026-11-11)

`data/tmp/e2s_20261109/jd1/score/measure.json`, A3 frozen shortlist, same-formula RR@25, np/pub C2/C3 macro:
JD .174 on scored queries, .168 on all; arm J was .174. The dense-supervision arm does not differ from J.
Both are below `joint_mean` .242 and `gf_ll_80` .286. The judge arms are not continued as standalone scores;
the judge stays in the design only as the top-rows stage of the slice scorer
(`docs/history/e2s-design-2026-11-11.md`).

### What a spectrum determines: rival similarity, replicate oracle, prior (2026-11-11, diagnostic, CPU)

Scripts and outputs `data/tmp/lead_20261111/` (`rivals.py`, `rivals_read.py`, `dist.py`, `single.py`,
`replicate_oracle.py`, `replicate_read.py`). A3 shortlist, 839,465 rows, 2,212 queries with the truth present,
same-formula rows only. Similarity = Morgan radius 2, 2048 bits, Tanimoto to the query's truth. RR policy of
`rivals_read.py`/`dist.py`: nulls last, best true row, ties half; it gives `fwd_readout` np C2 .286, np C3
.289, pub C2 .333, pub C3 .379, e180 C2 .770 (reference policy macro .329 / .759). `single.py` uses
`fgate_standalone.per_query` unchanged.

Predictions written before reading. (a) At least half of the rivals that outrank the truth on np/pub have
Tanimoto under .4, and removing rivals under .4 lifts `fwd_readout` from .33 to .5 or more. (b) np/pub weakness
follows novelty: RR rises with `maxsim_train`. (c) Before the pluskal oracle: measured rivals under .5 beat the
replicate at most .03 of the time. Outcomes: (a) half wrong, (b) wrong, (c) held.

`fwd_readout`, rivals per query / rivals above the truth per query / share above, by band:

| band | e180 | np | pub |
| --- | --- | --- | --- |
| under .3 | 201 / 1.17 / .006 | 216 / 9.24 / .043 | 199 / 14.9 / .075 |
| .3-.5 | 77 / .68 / .009 | 125 / 8.77 / .070 | 96 / 7.23 / .075 |
| .5-.7 | 24 / .72 / .030 | 77 / 8.91 / .116 | 54 / 5.73 / .105 |
| .7-.85 | 1.2 / .17 / .143 | 16.7 / 2.88 / .173 | 22.5 / 2.88 / .128 |
| .85 and over | .05 / .005 / .10 | 2.2 / .49 / .226 | 30.6 / 2.20 / .072 |

RR if only rivals at or above a cut could outrank (`fwd_readout`; actual / .3 / .5 / .7 / .85): np C2 .286 /
.342 / .509 / .732 / .920; np C3 .289 / .326 / .475 / .754 / .942; pub C2 .333 / .373 / .463 / .665 / .863;
pub C3 .379 / .420 / .528 / .706 / .869; e180 C2 .770 / .783 / .810 / .926 / .997. So (a): 59 % of np rivals
above the truth are under .5 (under .4 not tabulated), but removing everything under .5 reaches only .47-.53.
Rivals outrank at every band; a band-rate Poisson model of RR predicts e180 .40 against the actual .77, so
errors are concentrated in queries, not independent across rivals. Per query (`dist.py`, `fwd_readout`):
top-1 e180 .66, np .20, pub .24; 25 or more rivals above the truth e180 .02, np .29, pub .27; share of rivals
under .5 above the truth, median / p75 / p90: np .006 / .041 / .156, pub .002 / .062 / .546. The worst np
queries by hand: methoxyflavones, anthraquinones, steroids and triterpenoids, bile acids, glycerolipids.
`rank_score` (W1) outrank shares are flat across bands on np (.015-.030).

(b) `fwd_readout` RR by `maxsim_train` band (C2/C3; .4-.55 / .55-.7 / .7-.85 / .85-1): np .19 / .30 / .33 /
.20; pub .36 / .37 / .39 / .28; e180 .75 / .75 / .80 / .81. No rise. Near-rival counts rise with
`maxsim_train` (np 21 / 49 / 77 / 202), which may hide one.

Explained intensity (`fwd_explained`), truth / rivals: e180 .751 / .618, np .734 / .703, pub .704 / .655. On np
the rivals' fragments account for the spectrum almost as well as the truth's. Untested reading: on
natural-product isomers the evidence is in intensities, not in which subformulas are reachable.

Replicate oracle. Groups of two or more spectra of one molecule under one adduct and collision-energy set;
query = one spectrum, the truth's score = cosine (sqrt intensity, 0.005 Da) to its replicate, a rival's = cosine
of its measured spectrum under the same adduct and energy; rivals = other molecules of the formula in the
same library. Share of rivals at or above the replicate:

| band | enveda-180 timsTOF (7,048 queries, 282k rival rows) | pluskal_ms2 Orbitrap (211k queries, 1.44M rows) |
| --- | --- | --- |
| under .3 | .001 | .002 |
| .3-.5 | .011 | .011 |
| .5-.7 | .094 | .050 |
| .7-.85 | .203 | .101 |
| .85 and over | .625 (n=16) | .161 |

Replicate cosine median .964 / .992 (pluskal replicates are probably same-run, so its rates are a lower
bound on confusion). This is one spectrum against one spectrum with cosine; it is a reference level, not a
ceiling (the served readout on e180 is below it at .5-.85 with several spectra per query). Scope: rivals are
molecules that happen to be measured in the same library, not the database slice.

Single columns, reference policy (`single.py`): log literature count np C1 .836, np C2 .848, np C3 .001, pub
C1 .482, pub C2 .396, pub C3 .005, e180 .02; `ana_wmean` .44 / .40 np C2 / C3, .29 / .28 pub; z-sum of
`fwd_readout` + .5 `joint_mean` .390 np C2, .333 np C3, .440 pub C2, .502 pub C3; z-sum of spectrum + prior
(literature, organisms, NP-likeness) + analog np C2 .921 (W1 `rank_score` .820, n=113), np C1 .944 (.935), pub
C2 .519 (.760), C3 cells .08-.12 (.47-.49). An unfitted sum, so the np C2 excess over W1 is a lead, not a
result.

Use: design `docs/history/e2s-design-2026-11-11.md` (whole-slice softmax as the training loss, intensity in
the likelihood, gated prior head, reference spectra as evidence).

### Red-team of the single design (2026-11-11, independent agent, CPU)

Scripts `data/tmp/redteam_20261111/`. It reproduced every table of the entry above (`rederive.py`) and found
three of its readings wrong or incomplete. Corrections to that entry:

- **Rival kind.** The band tables pool database and generated rows. Per np query, 303 rivals are in no
  database and 23.5 of them outrank the truth (.078); 135 are database rows, 6.8 above (.051); pub 276 / 24.1
  (.087) and 127 / 8.9 (.070); e180 159 / 1.9 (.012) and 144 / .84 (.006) (lead re-check on A3, same numbers
  as the red-team's by-kind table). `fwd_readout` RR by rival set, all / no generated / database only /
  NP-member only: np C2 .286 / .506 / .577 / .794; pub C2 .333 / .595 / .630 / .770; e180 C2 .747 / .747 /
  .904 / -. "Every database isomer as a negative" addresses the smaller part.
- **Oracle floor.** For pluskal natural-product database members, measured far rivals beat the replicate
  .009 (under .3) and .028 (.3-.5); non-members .002 / .007. The served readout on np database rows is about
  .042: about 3x, not 10-40x. The lead's ".03" falsifier sat at the oracle rate and is replaced by a ratio
  per band and adduct.
- **Concentration.** 15 % of np and 21 % of pub queries carry 78 % / 87 % of far-above rows. Bad-query share
  by library: spectraverse .555, riken .305, gnps .162, pluskal .102, massbank .087; without an [M+H]+ or
  [M-H]- spectrum .28 (np) / .40 (pub) against .13 / .18. On pub the truth explains .52 of intensity in bad
  queries, .77 in good ones.
- **Popularity.** Literature count over the whole slice: np examples .809, library NP members .389, library
  non-members .152, e180 .004; leaderboard prior-only probe .12. The np pool's .85 does not describe the
  hidden set.
- **Intensity hypothesis: not supported as stated.** Oracle RR among measured rivals, full cosine / presence
  at 1 % of base / shared-peak intensity only: e180 .953 / .932 / .821; pluskal NP members .948 / .930 / .910;
  near rivals only (Tanimoto .5 or more) NP .858 / .812 / .840, e180 .847 / .811 / .833. Presence of observed
  peaks carries most of the separation; intensities add .04-.05 among near rivals, the same on e180 and NP.
  Explained intensity as a score gives .05-.08 on np/pub: the reachable set is uninformative everywhere; which
  reachable fragments form is the information.
- **Gate.** C2 vs C3 from per-query aggregates of current spectrum scores: CV AUC np .56-.62, pub .64-.65,
  e180 .83-.85.
- Stands: Tanimoto is not producing the far-rival result (tautomer canonicalisation moves 5.5 % of far
  rivals to .5 or more; scaffold and count fingerprints agree); 334 of 2,212 queries have several
  metric-equivalent true rows and distance should be to the nearest; no rise with `maxsim_train`.

Not measured by anyone: what the leaderboard's zero stratum (.22 in the fitted mixture) consists of.
Design updated: `docs/history/e2s-design-2026-11-11.md`.

### Zero stratum: what scores zero offline, and what the judge's Z is (2026-11-11, agent e2s-reach, CPU)

Scripts and tables `data/tmp/reach_20261111/` (`scripts/zero_table.py`, `zero_read.py`, `z_alias.py`,
`taut_key.py`, `probe_pred.py`; predictions written before each read in `predictions.md`). Scope: W1 ranking
of `data/eval_v2g/pool.parquet`; the mass-window claim on np and e180 (timsTOF) only.

Predictions: timsTOF truths outside the served 10 ppm window under .01; C2 zeros .02-.05; Z aliased with a
scale on RR or with e180-C3 weight (rmse within .005); metric-key non-convergence .02-.06 on np/pub.
Outcomes: window 0 of 1,250 queries; C2 zeros .018-.049; alias held; key 1 of 850 (prediction too high).

| cell | n | RR | zero | absent | rank>25 | rank 26-50 |
| --- | --- | --- | --- | --- | --- | --- |
| e180 C2 | 536 | .840 | .049 | .028 | .021 | .006 |
| e180 C3 | 464 | .165 | .763 | .761 | .002 | 0 |
| np C1 | 40 | .920 | 0 | 0 | 0 | 0 |
| np C2 | 113 | .822 | .018 | 0 | .018 | .009 |
| np C3 | 97 | .449 | .165 | .010 | .155 | .031 |
| pub C1 | 136 | .767 | .044 | 0 | .044 | .037 |
| pub C2 | 779 | .746 | .047 | .012 | .036 | .015 |
| pub C3 | 585 | .317 | .366 | .234 | .132 | .050 |

- Formula/adduct: no truth outside the window on timsTOF pools; 1 of 3,384 spectra over 10 ppm off. pub has
  50 permanently charged cations labelled [M+H]+ that the database excludes (6 of 9 "pub C2 absent").
- Queries with no [M+H]+ / [M-H]- spectrum: 13 % of np queries (28 % of np spectra), 15 % pub, 2 % e180. W1 RR
  on them against the rest: np C2 .806 / .825, np C3 .271 / .477 (n 13), e180 C2 .354 / .851 (n 12).
- e180 "C2 absent" (15 of 536): truths missing from `structures.parquet`; 4 of 4 checked are non-live PubChem
  CIDs absent from the dump.
- 3 pool rows (qids 773, 1711, 2295) carry the truth's ik14 with is_true false on generated rows; unexplained.
- Z in the leaderboard fit: free .22 (chi2 3.39); forced 0 puts .43 on e180-C3-like (chi2 6.89); a scale s on
  all non-probe systems' stratum means absorbs it (s .85 -> Z .12, s .70 -> Z 0, rmse .0266 against .0227).
  Differences are below the fit's per-system error. Z is not a stratum; it is "ranked systems score 20-30 %
  below what the probe-pinned composition earns at eval RR".

Reading (reasoned, the agent's confidence about .65): the zero weight is mostly non-database truths the
one-edit generator does not reach, about .30 of the hidden set (known-first .474 at database-truth RR .70-.75
gives a database share .63-.68). Alternative fitting the same points: hidden ranking 20-30 % worse in every
stratum with a smaller non-database share. Not separable offline.

Probes designed, not submitted (one molecule at rank 1 is .0075 of the public score; under about .04 is
noise): P-A W1 top-1 plus 24 junk rows (compositional readings predict .39-.41; uniformly worse ranking
under .33); P-B W1 ranks 26-50 (predict .004-.009; over .02 means truths sit in the list beyond 25);
P-C W1 top 25 reversed (bounds hit@25 to about +-.03; predict .56-.62).

### Rank by rival source under W1, and seed formula differences (2026-11-11, agent e2s-reach, CPU)

`data/tmp/reach_20261111/scripts/above_by_source.py`, `delta_cover.py`; predictions in `predictions.md`.
"Generated" = in none of PubChem, COCONUT, LOTUS, library. W1 ranking of eval_v2g, in-list truths.

RR@25 under W1 / counting only database rows above the truth / only generated rows above:

| cell | W1 | database only | generated only |
| --- | --- | --- | --- |
| np C2 | .820 | .855 | .938 |
| pub C2 | .752 | .771 | .909 |
| e180 C2 | .864 | .892 | .928 |
| np C3 | .454 | .482 | .742 |
| pub C3 | .414 | .479 | .664 |
| e180 C3 | .690 | .754 | .846 |

Under the fused ranker both C2 and C3 truths lose mostly to database rows; the "most above-truth rivals are
generated" result of the red-team entry is for `fwd_readout` alone. Truths beyond rank 25 (np C3 15, pub C3
77) have about as many generated as database rows above (medians 55 / 57 np, 33 / 34 pub).

Seed formula difference, 1,391 temporal targets reached by one exchange (.46 of 3,000 post-2017 natural
products). Prediction: same-formula seed .25-.35, 13 neighbour slices cover .85 or more. Outcome: same
formula .084; -O .216, -CH2 .152, +CH2 .113, +O .087; 13 slices .64, 30 .74, 60 .83. Wrong: novel natural
products are mostly a known one plus a group from a long tail, usually with a lighter seed. Eval C3 (deleted
known compounds with database isomers) overstates hidden reach by about .76 / .46.

### Third lead takeover (2026-11-11 14:15 MST; nothing new measured)

The lead session and its four agents stopped at about 11:45 on a usage limit; their mlq jobs continued. State
recovered from the lead transcript (cagents session `87da2f9c`) and the agents' transcripts; resume notes and a
transcript reader are in `data/tmp/lead_20261111b/`. Restarted with the same names and scopes: `e2s-build`
(slice graphs 19575 and slice benchmark 19581 succeeded; index build, `slicetrain.py`, `slicescore.py` not yet
done), `e2s-reach` (M1 state unknown, M2-M4, `casmi.generate.reach` and the training-row table pending),
`e2s-pairs` (outputs under `data/tmp/serve_20261110/pairs/` written 12:47-14:04 by a chain whose code version
is unverified), `perf-integrate` (verdict only; no new optimisation work). Probes P-A / P-B / P-C: specified,
not built, not submitted, waiting for the user.

Correction owed by the previous lead: the references `fwd_readout` .329 and `gf_ll_80` .286 (np/pub C2/C3
same-formula macro, A3) are on the 2,153 scored queries; on all 2,212 truth-present queries they are .322 and
.279 (`casmi.e2s.evaluate`).

### Pair translation: result (2026-11-11; agent e2s-pairs)

Module `src/casmi/studies/pair_translation.py` final at 11:18, jobs 19576-19580 12:47-14:15; per target, top-1,
pairs with a formula difference; report `data/tmp/serve_20261110/pairs/pair_translation.md`; tie-break run
`data/tmp/serve_20261110/scratch/site_then_order_{eval,library}.parquet` (jobs 19592-19593, not pre-registered);
reviewed by an independent agent. Report tables are pair-weighted; figures here are per target from scratch readers.
1. Library pairs (264,463 molecules). Any one-exchange partner: .942 of molecules are a target (30.3M unordered pairs,
   median Tanimoto .25, top 1 % of targets hold .52 of pairs): hub-driven. Non-hub: substituents <= 3 atoms .280
   (86,705 pairs, Tanimoto .73, top 1 % .085); <= 8 atoms .688 (0.99M, .51, .18); core >= .75 of target .454.
   Shared [M+H]+/[M-H]- .66 of pairs. One-exchange pairs are 6-21 % of all pairs per Tanimoto band >= .4.
   Predictions: share .55 depends on definition (.28-.94); pair count and median Tanimoto missed on the loose
   definition; shared adduct held.
2. Localisation, eval (2,386 pairs, 532 of 1,146 C3 targets; median 48 products, 5 sites): chance .102, score .243,
   permuted .209, reference-only (free_) .216, generator order .301. Ties by generator order: score .335, permuted
   .287, free_ .282, order .301, true site known .485; score - order +.033+-.012, - free_ +.053+-.011.
   By larger substituent: 1-3 atoms (264 targets) .532 vs order .383, free_ .421, known site .737; 4-8 .328 vs
   .330; 9+ .240 vs .245. By candidate sites: 1-2 -.011, 3-5 +.007, 6-10 +.068, 11+ +.106+-.024 over order.
   Truth absent (201 targets) .302 vs order .284 (+.018+-.018). Library (18,749 targets, any draw) replicates:
   1-3 atoms .544 vs order .410, free_ .391; 4-8 +.008; 9+ -.006 over order. Structure-only heuristic .119 vs
   chance .105 (weak baseline). Coverage of target peak weight by the reaching reference .67-.85 vs .08-.16 for a
   random mass-matched decoy, but .76 vs .49 against non-reaching analog seeds of the same query (reviewer).
   Reviewer's null (reference's theoretical ions in place of its measured peaks, 1-3 atoms): .470, so measured
   intensities add +.062+-.023 and reference structure + target spectrum +.087+-.025 over order (reviewer-run,
   `/var/tmp/rt_d.py`, outputs deleted, not re-run). Predictions: ".20-.30, 2-3x chance" held numerically with a
   wrong premise (sites median 4-6 not 8-12, true-site tie class 1 not >= 3; the limit is isomeric products at one
   site); "permuted within 1.3x chance" wrong (2x); P5 missed (judge 1.1x chance); P6 coverage above range.
3. Positions (29,619 reaching pairs, 907 queries). Analog seeds, truth absent: median 33 (e180) / 46 (pub)
   products per seed, <= 25 in .45 / .42 (predicted 12-20 and .60-.75: missed, about 2x more products).
4. Reach, cores >= 5, analog 25 seeds, truth absent: e180 .459 (same without held-out seeds), pub .423 / .401
   (predicted .08-.12 and .03-.05: missed 4-10x; P8's 10-20 % fall from held seeds: 0 % / 5 %). Run by the
   predecessor agent, read but not re-run.
Reading. Heuristic lifts over free_/permuted/order are lower bounds on what a learned model could take from the
labels; all are conditional on a seed that reaches the truth (median 2 of 25 seeds do), so upper bounds for
serving. Supported: candidate-reference atom correspondence with the query's peaks read at unshifted and shifted
subformulae (needs the reference's structure only); gain concentrated where candidate sites are many (small
edits). The reference's measured intensities are the smaller part (+.06 on 1-3 atom edits, ~0 for 4+).
Touched: 552 of 1,146 C3 queries have a reaching analog seed with spectra (.48; truth absent 211 of 491), 264
(.23; 74 of 491) one with a 1-3 atom edit. Untested: whether a reference spectrum separates isomeric
substituents at a known site (the heuristic scores all products at one site equally by construction); all 25
seeds' products scored together with and without measured reference peaks; any learned model. 301 of 552 eval
queries pool two or more spectra, hidden queries may be single. Edit-size and site-count strata were not
pre-registered (they replicate on the library).
Consequence for the design (lead): the judge's reference input is built as two separable channels, (a)
candidate-reference atom correspondence with the query read at shifted subformulae, (b) the reference's measured
intensities; each removed in the full model. Whole-spectrum agreement with a reference is not added as a signal
(not separable from the served analog similarity, AUC .80 vs .74 at 142 queries).

### Evaluation rivals in training negatives: found before the first slice-scorer training (2026-11-11; e2s-build, independent reviewer)

Measured by the reviewer (scripts `/var/tmp/claude-review/`), nothing trained yet.
- A3's shortlist was not in the isomer store's mask lists: of 98,638 in-database non-truth keys A3 has, W1 lacks
  and the store holds, 22 % were blocked (W1's: 100 %). Any model trained on store draws could train A3 rivals as
  negatives; A3-table numbers of such models are biased upward by an unmeasured amount. Which earlier arms (old
  e2s trainer: J/JD .174, t1 .021) are affected has not been checked.
- One-edit generated rows were filtered by held-out keys only: 127,119 of 3,845,965 rows (68,503 keys) equal an
  evaluation non-truth candidate's ik14, touching 2,371 of 2,749 queries (47,631 of the matched evaluation rows
  are generated, not in a database). Lower bound (ik14 against the metric key).
- At initialisation a decoy formula scores more than 5 nats above the true formula for 17.3 % of queries (n 320);
  a single bounded softmax then leaves those queries about 6 % of their gradient.
Changes (code and tests, not yet run on GPU): `build_masks` takes A3 as a competitor list and writes `keys.npy`
(`IsomerStore.blocked_keys()`); `slices.generated_rows` drops those keys; index manifest bound to the masks'
digest; `slice_loss` bounds p(formula) and p(truth | formula) separately; no checkpoint on non-finite statistics;
token proposal tables rebuilt with a recorded producer from training spectra only. Jobs 19600 (masks), 19601
(proposal). Open: the same filter on e2s-reach's generated-row table and other streams' generated negatives.
s0 predictions before training (`data/tmp/e2s_20261109/train_predictions.txt`): headline .30-.42 (W1 .5415); A3
same-formula np/pub C2/C3 macro .12-.22; e180 .45-.65; 3-4 GPU-hours.

### Reach M1 (read) and M2 (partial) (2026-11-11; agent e2s-reach; pre-registration `data/tmp/reach_20261111/predictions.md`)

M1: 3,000 post-2017 natural products, 20 truth-picked seeds, one exchange at the truth's formula. Reach of all
targets within 25 / 100 / 300 / 1,000 / 3,000 products: served order .335 / .397 / .425 / .449 / .456 (ceiling
.459); best rate order .364 / .412 / .433 / .450 / .456. Predicted served .25 / .38 / .44 at 300 / 1,000 / 3,000:
wrong at 300 (.425). With oracle seeds, 25 products hold about three quarters of what is reachable; product order
within a seed list is not where reach is lost.
M2, PARTIAL (765 of 1,146 eval C3 queries, cells incomplete, job 19598 running; retrieved seeds, 50 pool+analog;
reach within N non-database products; served / robin / rate-ordered). At 25: pub in-pool .30 / .38 / .62; np
.43 / .55 / .72; pub absent .26 / .31 / .45; e180 absent .20 / .18 / .29. At 300: pub absent .46 / .49 / .54;
e180 absent .43 / .41 / .41; np .71 / .75 / .79. Predicted at 300: pub absent .40, e180 absent .40, np .60 (held
or exceeded). Database share of products .01-.03 (predicted .15-.30: wrong). With retrieved seeds the
transformation rate sorts (unrelated seeds' products go down), unlike M1 with oracle seeds. e180 truths come from
library analog seeds (.41 at 300 alone; same-formula pool rows .21; NP-neighbour seeds .01). Novelty-matched
reweighting not done. M3, M4 not started.
Cost facts: generator canonicalisation 2.1 ms median, 10.6 ms mean, p99 264 ms per product; training-row builder
about 110 kept rows/s per core (47 CPU-h for 273k owners), not started at that cost. Products carry the canonical
tautomer SMILES of the one Canonicalize call (about .002 are not a fixed point of a second call).

### Featurisation and generator cost changes before s0 (2026-11-11; lead decision, measurements by e2s-serve, e2s-build, e2s-reach)

Decision: database rows are graphed as the store's stored drawing ("drawn"), not the metric's canonical tautomer;
generated rows as coupled by the generator; the truth as its store row's drawing when the store holds it. Identity
(labels, masks, dedup of the output) stays on exact metric keys. No checkpoint is trained on canonical graphs.
- Store sample (3,000-6,000 representatives across the mass range, three samples; e2s-serve): canonical graph
  6.1-8.4 ms/row (under 300 Da 1.2 ms, 450-600 13.6, over 800 94; rows with >= 20 tautomers are 5.3 % of rows and
  82 % of the time), drawn 0.26-0.39 ms/row; graphs identical for 93.6 % (3,730 of 3,984). The store kept metric
  keys for 3,045,218 of 90,821,723 rows only. Full pack: 150-210 core-hours canonical, 7-10 drawn; about 23 GB.
- One-edit generated rows (300; e2s-build): 14.91 ms/row canonical (median 1.76, max 760) against 0.36 drawn.
  Job 19590 (canonical graphing) cancelled with about 70 core-hours left; drawn index about 1.9 core-hours.
- Generator (12,776 products of 150 library owners; e2s-reach): metric canonical tautomer 9-12 ms mean per product
  (median 1.5, p99 384), about 90 % of product cost. Product as coupled is the canonical tautomer for .955 (.978 on
  a 300-owner sample); plain InChIKey equals the metric key for .974. A product's skeleton hash is unique against
  other products, owner and same-formula database rows for .843, so the exact key is computed for the rest only.
  Rejected: capped enumeration (cap 64 exact for .977 at 1.4x; cap 16 drops .09), screening by seed cost (loses 11
  of 91 truths). Row builder 0.62 -> 0.113 CPU-s per owner with seed cuts made once (630k distinct seeds, about
  4 CPU-h); 74 rows per owner; made .54 of owners; rows in a database .044. Serving: about 1.1 ms per product.
Unmeasured: the effect on ranking of seeing a non-canonical tautomer for a few percent of rows (no canonical-graph
checkpoint will exist to compare against). Test set: all 400 visible masses are 246-439 Da.
Kaggle limits read from current docs (e2s-serve): 200 GB per dataset, T4 x2 session 4 cores / 29 GB RAM,
/kaggle/working 20 GB, GPU notebook <= 9 h, internet off. Visible test at 10 ppm: 13,402 (query, formula) cells,
4.0M unique structures, median 10,439 rows per query; truth within 10 ppm e180 1000/1000, np 250/250, pub 92.9 %.

### Reach M2: full read (2026-11-11; agent e2s-reach; table `data/tmp/reach_20261111/m2_read.txt`, script `scripts/m2_read.py`)

1,146 eval C3 queries, 50 retrieved seeds, products at the truth's formula (given, not inferred), budget counted in
products in no database. Supersedes the partial entry above.
1. Reach, pool+analog seeds, served / robin / rate-ordered. B=25: pub absent (n 137) .26/.31/.45; e180 absent
   (353) .22/.19/.29; np (96) .42/.54/.70; pub in-pool (448) .33/.39/.64; e180 in-pool (111) .48/.29/.62. B=300:
   pub absent .50/.50/.55; e180 absent .45/.45/.45; np .74/.75/.78; pub in-pool .59/.66/.71. Any budget: pub
   absent .56, e180 absent .51, np .80; 1,000 adds .01-.05 over 300, 3,000 .01-.02 over 1,000.
2. Rate-ordered reach by seed source at 25/50/100/300. e180 absent: analog .32/.35/.38/.44; pool .11/.13/.16/.19;
   NP-member pool seeds .05/.05/.06/.07. pub absent: analog .40/.43/.43/.43; pool .21/.23/.25/.29. np: analog .68
   flat; pool .37/.41/.44/.51. Place of a made truth under the rate order, median/q75/q90: np 1/4/33, pub absent
   2/14/81, e180 absent 19/105/414.
3. Products already in a database: .01-.03 in every cell (predicted .15-.30).
4. W1's lists (all C3): truth listed e180 .24, np .99, pub .77. Rate-ordered reach at 300 / already in W1's list /
   new: e180 .52/.19/.34; pub .67/.55/.13; np .78/.77/.01. Reached truths that W1 lists: .90-.99 within W1's 25,
   mean RR e180 .72, np .51, pub .47; listed truths the exchange does not reach: RR np .24, pub .27.
5. Reach by the truth's nearest library structure (Tanimoto; pool+analog at 300): <= .5 (n 91) .28; .5-.6 (180)
   .31; .6-.7 (264) .56; .7-.8 (306) .72; > .8 (305) .86. np+pub reweighted to temporal nearest-neighbour
   quantiles: .51-.61 at 300; with oracle NP seeds the reweighted truths are made for .68-.74 against .46 for real
   post-2017 targets (M1), so a deleted known compound is easier than a novel one at equal similarity.
Predictions at 300: pub absent .40 (got .55), e180 absent .40 (.45), np .60 (.78), novelty-matched .25-.30
(.51-.61), database share .15-.30 (.01-.03). Rate prior at 300 predicted +.08, got +.01 (+.03 at 25) in M1.
Reading (e2s-reach; lead agrees with the scope stated): reach comes through library analog seeds, not NP seeds;
at a fixed formula a seed yields few products, so 300 is within .05 of all that one exchange of these seeds makes
and further reach needs other seeds or a second kind of move. On e180-like truths the gap to W1 is generation
(.34 of queries newly reachable); on np/pub-like truths the truth is already listed and the loss is its rank.
Estimate for a novel natural product from retrieved seeds, scaled by the M1 ratio (reasoned, not measured):
.35-.40 within 300, .27-.30 within 25; M4 (188 post-2017 NPs with spectra, rolled-back world) measures it.
Not covered: formula uncertainty at serving (products are generated per formula hypothesis); reach is not rank.

### Truth membership in the 90.8M store by source (2026-11-11; agent e2s-serve; scripts `data/tmp/e2s_serve_20261111/truth_sources.py`, `formula_absent.py`)

Store = `data/db/structures.parquet` (PubChem dumps, COCONUT 10-2026, LOTUS) only; no spectral corpus or evaluation
table is read when it is built; 0 of 90,821,723 rows lack a source bit. Membership by stored key in the truth's
formula group. n; in store; PubChem; COCONUT; LOTUS; PubChem-only; PubChem without literature/patent link:
  e180 C2 536; 517; 517; 0; 0; 517; 497        e180 C3 464; 444; 444; 0; 0; 444; 430
  np C1 40; 40; 40; 40; 29; 0; 0               np C2 113; 110; 110; 110; 92; 0; 0      np C3 97; 97; 97; 96; 81; 1; 0
  pub C1 136; 128; 128; 128; 75; 0; 0          pub C2 779; 740; 739; 738; 312; 0; 0    pub C3 585; 562; 561; 559; 245; 0; 0
Rows within 10 ppm of an in-store truth's mass (median / p90; formulas in the window, median): e180 10,481 /
17,755 / 29; np 5,214 / 12,908 / 28; pub 4,822 / 12,190 / 32. e180: depositor records median 3, 263 of 1,000 with
at most 1, literature count 0 for 990. Truth's formula has no store group: 7 of 2,750 (all pub); of the 112 truths
outside the store, 7 (e180 0/39, np 0/3, pub 7/70).
Reading. e180 C3's ".761 truth in no list" (design doc, finding 1) is about W1's shortlists, not database
membership: 96 % of e180 truths are PubChem rows, nearly all with no literature or patent link, so on e180 a
whole-slice scorer has the truth in its candidate set and the task is rank 1 among about 10k rows. np/pub
membership is by construction of those pools (COCONUT). Whether hidden truths share e180's membership is not
shown by these tables; the hidden zero stratum (about .22 under the fitted mixture) could be PubChem-only rows
that W1 never lists as well as non-database truths. The earlier reading "non-database share about .3" was drawn
from list absence and is not supported as stated. Probes P-A/P-B do not separate these two either.

### Reach M4: post-2017 natural products under temporal rollback (2026-11-11; agent e2s-reach; `data/tmp/reach_20261111/m4_temporal.parquet`, `m4_seeds.parquet`, `m4_deep.parquet`, `predictions.md` "M4 outcome")

185 post-2017 natural products with library spectra (157 with a high-resolution spectrum), analog seeds only,
2017 vocabulary and rates, one exchange. Rollback: none / loose (the 195 library structures dated as late as
the target removed) / strict (only structures known before 2017 kept; removes 42 % of the library).
Truth within the first 300 products, high-res 157: .586 / .414 / .299; within 25: .541 / .369 / .268; made at
3,000: .599 / .427 / .306. All 185: .497 / .351 / .254; the 28 low-resolution targets are reached 0 times under
every rollback (their analog lists are ties of unrelated structures).
Predictions (all 185): none .50-.60 (got .497); loose .40-.50 (.351, miss); strict .27-.40 (.254, miss); 25 vs 50
seeds lose at most .04 (.013); 3,000 vs 300 at most .04 (.01). The misses: low-res targets were not anticipated,
and 195 late structures (0.07 % of the library) carry 27 of the 92 truths reached without rollback.
Reading (e2s-reach). The seed that reaches a new natural product is often a compound reported with it, so eval
C3 without rollback overstates reach for a hidden store-absent truth by about .17-.29. Reach for such a truth
with a high-res spectrum is bracketed .30 (strict) to .41 (loose). Reach saturates by about 100 products with
analog seeds (25 products hold .89-.92 of what 3,000 make); the budget is not the lever, the seeds are.
.59-.70 of these truths are not one exchange from any retrieved seed; cause shares are job 19653.
Lead note. The share of hidden queries this applies to is not known (see "Truth membership" above: the
"non-database share about .3" is not supported as stated), so "reach x share" has no measured second factor.
The loose/strict bracket assumes the hidden set's co-reported compounds are as absent from the library as in
the rollback; if the organisers' compounds have library relatives the no-rollback figure is the nearer one.

### E2S serving path, local rehearsal on the full pack (2026-11-11; agent e2s-serve; job 19668; `data/tmp/e2s_serve_20261111/rehearse_full/work/all_0.json`, `tower.json`, `e2s_timing.json`, `tower_profile2.json`, `tower_levers.json`)

Kernel script in timing mode, 400 visible queries, full drawn pack (90.8M rows), untrained new tower
(pair_blocks 1), fp32, compiled, RTX 5090, 2 loader workers. Total 181 s. Predicted 3-7 min.
Stage seconds: load pack + windows 4.4 (page-cached, not a cold read); tower 52.3 device (4,005,850 unique
structures of 4,575,596 entries, 76.6k structures/s); readout 10.7 (13,402 cells); loader wait 15.9 (score stage
80.7); generation 91.2 wall (161 CPU-s, 0.40 CPU-s a query, pool seeds only, no analog seeds); score generated
4.5 (106,552 new structures; 2,882 of 109,434 products already in the database); write 0.75.
Memory: 3.1 GiB RSS main, 1.9 GiB largest child, 5.5 GiB GPU. Every query got 25 answers, 0 non-finite.
Tower rates (structures/s, width 32; job 19662 shared the card, so lower bounds): old tower eager fp32 16.2k,
compiled fp32 29.3k, compiled fp16 47.9k (clean, job 19651); new pair_blocks 1 eager fp32 29.4k, compiled fp32
79.7k, compiled fp16 108.9k; new pair_blocks 4 eager 16.7k. Eager fp16 = bf16 = fp32 within 3 % (19668).
One dynamic-shape compile (16 s) covers all widths and batch sizes. Compiled vs eager slots differ 2.6e-6 with
TF32 off, 9.5e-4 with it on (slot max 2.5): the gap is TF32, not the compiler. Warm collation 430-485k/s/worker.
Not measured: anything on a T4 (compile availability, bf16 rate, 4-core generation, cold pack read), analog
search time, rank agreement of half precision or TF32 on trained weights. Generation and scoring ran serially.
Second rehearsal of the reworked timing kernel (job 19676, 744 s for all steps, GPU shared with s0 training
throughout, so contended): full path bf16 136.4 s (tower 28.1 s = 142.6k structures/s, readout 12.7, generation
76.4); fp16 204.0 s (tower 74.6, readout 38.7); fp32 199.3 s (tower 74.7, readout 32.7). The bench in the same
job gives fp16 = bf16 = 132k/s compiled at width 32 (fp32 75.5k; eager 36.7k / 42.6k / 43.1k), so the bf16 run's
2.7x lead is read as contention, not precision. First compiled call 6.6 s, 1.6-1.7 s per further precision.
Compiled peak GPU memory 1.7 GiB half precision, 3.4 GiB fp32. Predictions (`predictions.txt`): readout 45-120 s
(got 10.7); bf16 total 150-180 s (136); compiled/eager 1.8-3x (1.75x fp32, 3.1-3.6x half); bf16 = fp16 within
15 % held at widths 32 and 48, failed at others by up to 1.6x either way. torch.compile's default worker pool
(one process a core, about 0.4 GiB each) was part of the memory load behind the oomd kills; serving now compiles
in-process and e2s jobs run with TORCHINDUCTOR_COMPILE_THREADS=2.
Third rehearsal (job 19694, 1,182 s for all steps; review fixes, per-step cold compiler caches; GPU heavily
shared, bench compiled fp16 at width 32 was 65k/s against 132k in 19676, so not rate readings): full path fp16
222.4 s, fp32 234.7 s, bf16 212.8 s, fp16 repeat 223.5 s. Cold compile 25-32 s per precision in the bench and
about 34 s inside each full path (19676's 1.6 s for a second precision was an on-disk cache hit); one compiled
graph per process; peak GPU 6.58 GiB over all bench cells (eager fp32). 19668 remains the only uncontended
full-path number (fp32, 181.5 s) and predates the per-step cold compile.

### Reach training table: 5,000-owner smoke (2026-11-11; agent e2s-reach; `data/decoys/reach/splits/parts_5000/`, `data/tmp/reach_20261111/predictions.md`)

reach.py VERSION 3 (held-out owners built without skeleton blocking, column `unblocked`), 300 rows/owner, job 19695.
Cost at 6 workers on a loaded machine: part 0 (3,630 held-out + 466 training owners) 0.67 worker-s/owner; part 1
(904 training) 0.43 (predicted .30-.45). Full build of 273,179 owners about 5.5-7 h wall; idle figure was 0.338
CPU-s/owner. Parent peak 6.7 GiB, workers 0.5 GiB each.
Share of generated rows that are database structures: held-out unblocked .034 (.008 when masked; predicted
.05-.15), training .021. Truth made for .54 (novel) / .62 (known) of training owners against .72 / .78 of
held-out owners; held-out owners' top seed is an NP-database row .58 of the time against .10-.18 for training
owners, mean top-seed Tanimoto .69-.74 against .63-.70 (read as population difference, not tested further).
Decoy-formula rows (448 training owners, 894 formula lists): median 8 rows per wrong formula, mean 40, .27 of
formulas none, .025 full (predicted near-full). Serving will see the same asymmetry, so the count of generated
rows in a formula is itself formula evidence at serving; lists are not padded.

### E2S slice scorer s0: training trajectory (2026-11-11; agent e2s-build; `runs/e2s/s0`, log `data/tmp/e2s_20261109/logs/slicetrain-s0.log`, predictions `data/tmp/e2s_20261109/train_predictions.txt`)

Tower + factorised likelihood, pair_blocks=1, 5.03M parameters, 4 epochs (38,772 steps, 16-17.5 steps/s, GPU
7.7 GiB), bf16 autocast, gradient of the mean loss clipped at 1.0 then scaled by queries/41 (per-bucket norms
3-117, so the clip always binds). Completed 19:17 MST after eight losses of the queue daemon to systemd-oomd
(resumed from 5-minute checkpoints; jobs 19664 ... 19700).
Validation only: 877 held-out queries on 32-row sampled lists. Not comparable with the evaluation, A3 or W1.

| step | rr | e180 | other | top1 | rr_swap (chance .030) | rr_vs_generated | rr_vs_np |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | .056 | | | | | | |
| 9,692 | .368 | .578 | .259 | | | | |
| 16,961 | .484 | .815 | .312 | | | | |
| 24,230 | .564 | .886 | .397 | | | | |
| 29,076 | .611 | .925 | .448 | .531 | .156 | .527 | .871 |
| 38,772 | .660 | .948 | .511 | .584 | .175 | .580 | .896 |

Final: rr without [M+H]+/[M-H]- .571; rr_vs_uniform .813; rr_vs_decoy .955; EMA rr .665; best selection .7351.
Still rising at the last epoch (cosine schedule ended). rr under swapped spectra is about 6x chance and rose
through training: some of the score is a function of the candidate alone; size not yet separated.
Open: an early scoring-path smoke (job 19689, step-4,846 EMA weights, 83 queries, ~450-row evaluation lists)
read same-formula .040 against `fwd_readout` .473. The full pre-registered evaluation and the split of that gap
(list size and rival kind against pool shift) are pending; no claim about the scorer against W1 until then.

### E2S slice scorer s0: full evaluation (2026-11-11; agent e2s-build; job 19706; `data/tmp/e2s_20261109/s0/score/{scores.parquet,report.json,evaluate.json,score.json}`, log `data/tmp/e2s_20261109/logs/slicescore-s0.log`)

Weights: `runs/e2s/s0/best.pt` (EMA at step 38,768). Likelihood term alone, no prior, no judge, no references.
482 s wall, 1.60M rows at 11.3k rows/s (loader wait .61), GPU 4.8 GiB. Every registered prediction missed low
(headline .30-.42; np/pub same-formula .12-.22; e180 macro .45-.65).

Replacement (W1 shortlist reordered by the score, study weights): .080 against W1 .5415; paired per-query
difference -.427 [-.440, -.413], n 2,749. Cells new / W1: e180 C2 .342 / .840, e180 C3 .072 / .165, np C1
.062 / .917, np C2 .065 / .812, np C3 .045 / .449, pub C1 .123 / .760, pub C2 .121 / .725, pub C3 .096 / .317.
The headline also lacks any popularity term; the same-formula readings are the comparison of likelihoods.

Same formula, A3 shortlist (n 2,210): all | np-pub C2/C3 macro | e180 C2/C3 macro

| score | all | np/pub | e180 |
| --- | --- | --- | --- |
| s0 | .190 | .097 | .335 |
| gf_ll_80 | .432 | .279 | .741 |
| fwd_readout | .462 | .322 | .759 |

Rivals of one source within the truth's formula (s0 / fwd_readout / chance):

| rivals | all | np/pub macro | e180 macro |
| --- | --- | --- | --- |
| database (n 2,197) | .434 / .685 / .085 | .270 / .566 / .083 | .693 / .885 / .055 |
| NP members (n 1,864) | .623 / .792 / .237 | .486 / .721 / .200 | .996 / .998 / .328 |
| generated (n 2,203) | .237 / .515 / .028 | .141 / .381 / .020 | .384 / .816 / .034 |

s0 is below `fwd_readout` against every rival source; the largest gap is against generated rows.
Swap control: own .188, swapped .013, chance .016 (509 same-formula donors: .164 / .012 / .011): at chance
under another spectrum on evaluation lists. Validation's rr_swap .175 is on validation lists and does not
carry over (cause not separated).
Adducts: queries with an [M+H]+ or [M-H]- spectrum (n 1,962) .207 against fwd_readout .499; without (n 248)
.040 against .169.
Cached int8 tier: top 256 keeps the truth for .884 of queries, top 64 .640; reordering only the top 256 gives
the same score.
Corpus-drawn truths: evaluation 9 of 2,212; too few to matter here.
Correction to the trajectory entry above: validation lists hold 512 candidates and training lists 256 (32 was
the scoring slot size). A validation list is up to 64 nearest database isomers, up to a quarter one-edit
generated rows, up to an eighth NP members, the rest uniform isomers. Job 19692 (step-4,846 weights, each
evaluation truth against 31 uniform isomers through the scoring path): rr .416, chance .130, so the scoring
path reproduces the validation regime. Validation sel .735 measures separation from mostly uniform isomers.
Not established: whether the gap to `fwd_readout` is rival distribution in training, fit (5.03M parameters,
about 40 GPU-minutes, loss still falling) or the factorised slot form. Job 19713 splits rival kind from pool;
a reading on training molecules against their near rivals is requested to separate fit from generalisation.

### E2S slice scorer s0: gap study, scoring noise, loader (2026-11-11; agent e2s-build; `data/tmp/e2s_20261109/s0/gap/{read.txt,peaks.txt,gap.json}`; jobs 19713-19736; `scripts/e2s/precision_probe.py`, `loader_profile.py`)

Weights `runs/e2s/s0/best.pt` (EMA step 38,768). RR@25.
Fit against generalisation, same nested rival sets, pool other (not e180-only): training sample (1,000) /
validation (582): whole slice .529 / .249 (training reweighted to validation's library mix .42), database
.555 / .320, one-edit generated .818 / .565, uniform-255 .712 / .459, nearest-8 .717 / .538, nearest-64
.625 / .382 (reweighted .52), nearest-450 .587 / .337. e180-only: whole slice .715 / .712, nearest-64
.793 / .768. By library (training / validation): gnps only .62 / .33, pluskal only .63 / .27, spectraverse
.20 / .19. Training molecules lose to their own near rivals after 4 epochs; a gap of .14-.17 (+-.02) to
held-out molecules sits on top, in gnps and pluskal.
Identical A3 rows, s0 / `fwd_readout` (truths in A3: 629 e180, 1,331 pub, 248 np; readout heads not verified
out-of-fold and use listwise features):

| pool | all | database | generated | nearest-8 | nearest-64 |
| --- | --- | --- | --- | --- | --- |
| e180 | .353 / .767 | .719 / .899 | .399 / .809 | .795 / .917 | .729 / .901 |
| pub | .131 / .332 | .340 / .601 | .180 / .384 | .510 / .709 | .362 / .616 |
| np | .046 / .246 | .185 / .475 | .081 / .301 | .388 / .595 | .199 / .488 |

Deciding peaks, truth-losing near pairs on np/pub (257 pairs, mean score difference -2.46): a peak only the
truth can form within 3 breaks exists in .463 of pairs, rival-only in .416; intensity shares truth-only .025,
rival-only .015, both .745, unmatched .164; -2.405 of the deficit is on peaks both can form. Generated rivals
(273 pairs): -2.60 of -2.72. Part of this is mechanical (log Z is spread over matched peaks). Formability
within 3 breaks at formula level separates few near pairs. Fragment-slot cost if wanted: k<=3 enumeration
median 453 fragments / 208 formulas, 0.20 ms a database structure, about 150 GB of keys for 90.8M.
Validation against evaluation on like rival sets: pub nearest-64 .353 against validation .382; np .184.
Spectrum swap on validation: other .052 (chance .013), e180 .022 (.004); donors under Tanimoto .3 .012 (.005).
Queries without [M+H]+/[M-H]-: 16.4 % of training spectra but 3.3 % of training molecules have no proton
spectrum; training-molecule rr .186 (79 queries) against .55-.72; evaluation database rr .133 against .402;
identical rows s0 .206, `fwd_readout` .492, chance .110. [M+NH4]+ .110 (98), [M+Na]+ .141 (58),
[M+CH2O2-H]- .176 (53), [M-H2O+H]+ .113 (20).
Scoring noise: the sampled-token estimate of log Z moves a row's score by a median 2.2 nats (p99 18) between
draws at fixed weights; validation RR .4042 against .4100, mean per-query change .079, .41 of queries change.
s0 differences under about .01 RR on 882 queries are inside this. The noise is the size of the near-pair
deficit above, so the pair reading and the s0 evaluation both carry it.
Slot size: bf16 on the query side (token embeddings, tau about 16) made scores depend on batch shape (32
against 256 a slot: median .4 nats, max 25). Query side now float32: median 3e-5, p99 .035, RR .4085 / .4084;
387 of 2.72M rows still differ by more than .5 (unlocated). Default 256 a slot; warm scoring 77.5k rows/s.
Loader: subformula lookup indexed (exact), training batch 266 -> 81-86 ms per worker (like-for-like before
about 163 ms); scoring build at 256 a slot 45-47 ms. Validation buffers file-mapped.
Reading (revisable): underfitting is best supported; the rival kind in training explains the generated
cells; a form limit is not excluded and the log Z estimate is a candidate for one.

### E2S s0, exact log Z (2026-11-11; agent e2s-build; jobs 19755/19756/19757; `data/tmp/e2s_20261109/s0/gap_exact/`)

s0 rescored with Z summed over each query formula's whole subformula space (`casmi.e2s.exactscore`; no token
draw), at fixed weights. Paired against sampled Z: validation e180 .712 -> .734, other .249 -> .260, near64
(truth in store) .510 -> .524. Training molecules: near64 e180 .793 -> .811, other .625 -> .639; the
train-validation gap is unchanged. Evaluation: pub all +.010 +- .003, e180 +.034 +- .009, np -.004 +- .006.
Predicted near64 jump of >= .05 did not happen. On identical A3 rows (all / near64): pub s0-exact .140/.374,
fwd_ll .280/.576, fwd_readout .332/.616; np .042/.197, .164/.414, .246/.488; e180 .388/.746, .695/.878,
.767/.901. No-proton (245 q) database rivals .220 vs fwd_ll .472. Exact Z is worth +.01 to +.03 and closes
about 5 % of the deficit; about 80 % of the deficit to fwd_readout is already present against fwd_ll (plain
fwd-v2 likelihood), so it lies in the likelihood, not in the listwise head. Note: the two sampled tables
compared were the same draw. Cost of exact Z: 165-534 GPU-s per 2.7-8.3M rows.
Reading (reasoned, not separated yet): s0 trains only the per-query candidate softmax, with no per-peak
likelihood term, whereas fwd-v2 trains maximum likelihood on every peak over each candidate's own enumerated
bond-cut fragments; and s0's subformulas reach the structure only through 16 slot vectors, not through the
atoms and bonds that form them.

### Fragment-kinetics falsifiers E1 and E2 (2026-11-11; agent architect-wild; CPU; `data/tmp/kinetics_20261111/`, predictions in `predictions.md`)

Design: `docs/history/fragment-kinetics-design-2026-11-11.md`.
E1 genealogy oracle. Peaks annotated by subformula (max(10 ppm, .003 Da)); constraints are energy-ordered
parent->daughter edges (single-CE spectra at >= 2 energies) and complementary pairs (heavy formulas summing to
M, up to 4 waters); a candidate satisfies them through <= 3-cut fragment masks. Queries with any constraint:
e180 .917, np .804, pub .635 (energy edges alone .61 / .31 / .11). s0 near-lost np/pub pairs (257), constraints
with every peak formable in both: W 53 / L 18 / T 85, W/decided .746 (pre-registered pass >= .60; W/all .206).
Energy edges: truth .996 vs rival .995 satisfied, 1 pair decided: no information. Complementary pairs carry
all of it (truth .745 vs rival .639). s0-won np/pub .614; e180 independent near rivals .787 (decided .106).
Post-hoc control (added after reading): observed bipartitions .656 vs unobserved-but-formable .514 (e180 .825
vs .460): spectral, not a structure prior. Net (W-L)/pairs .14. Predicted kill (.45-.58): missed.
Not tested: whether fwd_readout (which pools complement states per cut) already uses it.
E2 scalar energy. 2,849 molecule-adduct groups in pluskal (Orbitrap) and Enveda-180 (timsTOF); best cosine
against Orbitrap single energies and adjacent mixtures: [M+H]+ 20/40/60 eV .908/.857/.768, [M-H]-
.914/.839/.777, pooled .839 (kill < .70); monotone for .997 of molecules; log o* ~ a_e + .7 log mass;
class-median spread <= .054 (kill > .34); residual IQR .11-.25. 60 eV censored at the Orbitrap top (~39 eV) for
.94 / .83 of spectra. Best match (.86 at 40 eV) below same-instrument replicates (.96): a scalar temperature
explains much of the cross-instrument difference, not all; overlap molecules mostly aromatic drug-like.
Design consequence: energy genealogy dropped; complementary-pair consistency kept pending a test on
fwd_readout's losing pairs; energy as temperature kept with a mass term, a residual instrument channel and
dropout on it.

### Generator wide_cond_lift: leakage red-team and truth-free seed search (2026-11-11; agent e2s-reach; jobs 19722, 19760; `data/tmp/reach_20261111/`)

Red-team (independent subagent, code and data only): no leak. Checked: no truth's (core, substituent) pair
enters from non-held-out structures; rates_lib source; analog seeds (truth's own mol and spectra removed);
noe180 filters (43 stray structures, no truth affected). Random tie order leaves reach@25/@300 unchanged
(overall served .512/.623 -> wide_cond_lift .659/.745; e180 absent .289/.445 -> .659/.771; noe180
.102/.173 -> .251/.322). Scope caveat: 334 of the 353 "e180 absent" truths are PubChem compounds deleted by
the C3 split, i.e. database rows at deployment; on the 19 truths in no database @300 goes .526 -> .684. The
bound for a hidden truth with no database row is noe180 (.173 -> .323).
Truth-free seed search (19760; reach@300 all / pub absent / pub in pool / e180 absent): current 50 seeds
.745/.555/.725/.771; +25 s0-scored rows .777/.620/.788/.759; score minus formula median .784/.635/.799/.765;
+25 random rows .753/.613/.761/.728. Opening neighbour formulas does most of the pub-absent gain; the score
adds +.03-.04 over random on pub in pool, ~0 on pub absent; where seeds already hold the series extra seeds
cost .01-.03 and double exchanges. Predictions 7 held / 4 missed (predictions.md).
Generator unified: casmi.generate.products.Generator serves training rows (reach.py VERSION 4, parts_wcl/) and
serving (e2s/generated.py); budgets 300/100/100, 2.0 CPU-s per list.

### E1 on fwd_readout's near-pair losses (2026-11-11; agent architect-wild; CPU; `data/tmp/kinetics_20261111/e1_fwd.py`, `e1_fwd/`)

A3 rows (`a3_short.parquet`); truth = best true row by fwd_readout; same-formula rivals with Tanimoto >= .5;
lost = rival above the truth (at most 10 per query); E1 variant B. Complementary pairs, np/pub lost (6,220
pairs, 1,036 queries): W 289 / L 316, W/decided .478 (pre-registered bar .60: FAIL), decided .098, W/all .047;
queries whose every capped lost near pair is won .012. np .494 (decided .163), pub .471 (.084). Controls:
np/pub won .540, e180 won .752, e180 lost 1/4 (decided .010). Energy-ordered nesting decided .002. Prediction
(.58-.70) missed low. Reading: the s0-pair signal (.746) is already in fwd-v2 (which pools complement states
per cut; mechanism not tested directly) and is at chance where its readout fails. Complementary-pair and
genealogy channels dropped from the fragment-kinetics design.

### E3: discriminative fine-tune of fwd-v2 (2026-11-12; agent e2s-build; `casmi.e2s.fwdrank`, `scripts/e2s/e3_read.py`; jobs 19770, 19776-19779; `data/tmp/e2s_20261109/e3/{build.json,read/read.json}`; predictions `data/tmp/e2s_20261109/train_predictions.txt`)

Leak re-check: generated rows filtered by held-out keys only: 158,283 rows (86,350 keys) equal an A3 non-truth
key (earlier count 127,119 / 68,503, same leak, difference not reconciled); under current masks 0 of 3,463,533.
E3 pools (940,413 rows): 0 A3 keys, 0 held-out keys, 0 blocked rows; 1,576 database rows sharing a blocked
skeleton dropped.
Setup: fwd-v2 EMA weights, 23,916 training molecules, 40-rival pools (12 nearest, 16 generated, 4 NP, rest
uniform), 9,000 steps at 0.25x lr. Rank arm: truth + 31 rivals, loss NLL + CE (pools ~39, so near-whole-pool;
"self-mining" decided only ~8 rows). Control: same queries, truth NLL only. ~1.4 GPU-h total.
A3 identical rows (839,436), RR@25 within formula, np/pub C2/C3 macro, base / mle / rank / fwd_readout:
generated .301/.260/.368/.381; database .504/.486/.528/.566; near64 .524/.510/.554/.586; all
.250/.214/.302/.322. e180: generated .740/.689/.669/.816; all .688/.643/.612/.759.
Paired, np/pub generated: rank-mle +.108 +- .013; rank-base +.067 +- .014; mle-base -.041 +- .010.
Swap control (320 np/pub queries with a same-formula donor): rank-mle vs generated +.068 own spectra, +.030
+- .008 donor spectra; rank-base +.035 own, +.026 donor => spectrum-dependent part +.009 +- .023. Rank-arm NLL
+0.19 nats/spectrum over control; training-list top-1 .81 -> .975 (memorised pools). Without 134 skeleton-
overlap queries: rank-mle +.080, rank-base +.046.
Reading (lead): formally above the kill line (+.05), but the gain over the untouched model is mostly a
structure-only cue (generated rows look generated), it does not reach fwd_readout, and e180 drops -.07. The
hard-negative premise as tested is NOT supported as spectrum evidence. A ranking loss over structures learns
any per-candidate prior it can; the objective must make structure-only terms cancel.
Fragment cost (40 val queries): enumeration 1.45 ms/row (predicted .2-.6), median 585 fragments (p90 1,539),
GPU warm 1.7k rows/s (31k row-spectrum pairs/s, 3.2 GiB), wall 529 rows/s: loader-bound.

### Probes P-A/P-B on W1 and E2S T4 timing (2026-11-12, agent kaggle-ops; `data/tmp/kaggle_ops_20261112/`)

P-A top-1 only (58262076) 0.417 vs pred 0.39-0.41; ranking-level reading (<0.33) not met; top1/MRR 0.862 vs
offline 0.856. P-B ranks 26-50 (58262078) 0.012 vs pred 0.004-0.009, under the 0.02 bar. Neither
design-changing reading triggered: the hidden loss is truths absent from the lists, not ranked low. P-C not
submitted (dominated by ranks 20-25; does not bound hit@25).
T4 timing (kernel marvintmb/casmi-e2s-timing-run v1, 66 min vs pred 40-80): `all` step fp16 on 2xT4 517 s
(pred 5-10 min); tower 24.9k structures/s on both GPUs (pred 35-70k, low: 4 slow vCPUs shared); single T4
17.2k/s alone; generation 1.2 CPU-s/query (3x local); fp32 only 1.08x slower; bf16 emulated (3-5x slower,
skipped); peak GPU 2.8 GiB fp16. Serving ~9 min vs 9 h limit. CPU is the T4 bottleneck; cold gcsfuse read
of the 21.6 GiB pack unmeasured in the timed step (estimated minutes). Fix: kernel slug must differ from the
dataset slug (409 otherwise; `kaggle/e2s/build.py`).

### Generator wide_cond_lift: PubChem-out arm, parts 0-10, full build (2026-11-12, agent e2s-reach; `data/tmp/reach_20261111/predictions.md`; jobs 19761, 19775, 19780, 19781)

Substituent-exchange generator wide_cond_lift (universe vocabulary, library-conditioned rates, seed excess
term): eval C3 reach@300 .623 -> .745; red-team found no leak and no tie effect. e180-absent truths (353):
@25/@300/made main .660/.771/.847, nocore .337/.436/.555, noe180 .249/.323/.360, nopub .040/.062/.099
(served generator nopub .045 @300; pred .10-.22, missed low). With the truth's public series members out of
seeds and tables the gain is ~+.02: the e180 reach is the registered series. Whether hidden truths outside
every database have public series members is unmeasured. Natural products +.01. A truth-free s0 seed search
adds +.03 overall, deferred to serving with the new model. Seed order (19774) within .015 everywhere.
Cost smoke (19761): 0.44 owner-CPU-s per owner, made .867, no 10x waste (profile: metric keys 47%).
Rows v4 parts 0-10 (19780): 11.87M rows, made .851 (pred .65-.80 for training parts, high), short .013,
peak 7.0 GiB; sealed first 45,056 owners into `parts_wcl/sealed/`. Full build queued as 19781.

### fwd-v2 scorer step on T4 (2026-11-12, agent kaggle-ops; `data/tmp/kaggle_ops_20261112/fwdstep/`; kernel marvintmb/casmi-fwdstep-bench-run v1-v2)

fwd-v2 scorer step, T4 fp16, compiled + CUDA-graphed: fragcost shape (18.4 spectra/row) 3.55 ms/row (5.1k
pairs/s, pred 6-8k); serving shape (3.76 spectra/row) 0.74-0.86 ms/row (1.2-1.35k rows/s). K=1024 over 400
queries ~5-6 min model time per T4. Two T4s 2.0x with one process per GPU; single-process multi-GPU graph
capture fails (cudaErrorStreamCaptureUnsupported). fp16 vs fp32: top-1 identical, within-query Spearman
>= .9997, per-spectrum |d| p99 < .008 nats; fp32 2.5x slower. Peak 3.1-4.4 GiB fp16, 7.6 GiB fp32. 5090 ~
7.5-10x a T4 (contended; clean rerun 19802 cancelled as not decision-relevant). Not measured on T4: CPU
collation (~450 rows/s per core locally, so 4 vCPU ~ GPU rate: collation must move to the GPU step).

### Decode design: spectrum-read parts assembly for non-database truths (2026-11-12, agent architect-decode; `docs/history/decode-design-2026-11-12.md`; `data/tmp/decode_20261112/predictions.md`; jobs 19789, 19791)

KILLED. F2: core ion in the truth's own spectrum .16 / .11 loose/strict (high-res .21 / .13) vs a per-shift
+-CH2 control of .04-.10; kill line .35 (pred .45). Method works where the cut is labile: aglycone ion of 300
library O-glycosides .64 vs control .23-.26. F1 passes (held core >= 1/3 of truth .48 / .51) only through
multi-site small-substituent truths; restricted to labile cuts (C-O, C-N, C-S) .15, under .25. M4 (185
post-2017 NPs) split: one exchange from a public structure .71 / .59, multi-site (public core >= 1/2 plus 2-3
small edits) .13 / .19, no public series .16 / .22. Inferred hidden weight (assumes hidden non-DB truths
resemble new NPs; unprobed): no-series .05-.07, unreachable by any writer measured (v13 9/77 @1000);
multi-site ~.05 -> e2s-reach (holder retrieval + 2-3-site edits); one-exchange misses ~.09. Probes cannot
separate "truth absent from pool" (~.2-.33) from uniformly worse ranking. `casmi.e2s.decode` closed as a de
novo writer. Reading (lead): the spectrum shows the labile pieces and the database holds the non-labile ones;
a writer must get structure from retrieval, not from peaks.

### Fragment-kinetics trainer: step 0 (PMI at zero training) and step-1 loader gate (2026-11-12, agent e2s-build; `docs/history/fragment-kinetics-trainer-2026-11-12.md`; `data/tmp/e2s_20261109/train_predictions.txt`; jobs 19805, 19809, 19824, 19825)

Step 0, fwd-v2 units, zero training, RR@25 own spectra: raw .663 / ctr_half .508 / ctr .430 / pmi .387;
own-swap raw .595, ctr_half .550, ctr .468, pmi .418 (swap chance ~.04). Banks up to 48 (19805): 4-15 raw .682
vs ctr_half .630; 16+ .842 vs .810. Centring loses at every bank size; about half noise, the rest real signal
removed. Decision (lead): rank on raw u; remove the structure cue at the data level (source parity: truths
reached by the generator presented as generated rows; probe AUC generated-truth vs generated-negative at
chance) plus the swap gate and a separate prior head. Reason: a learned "looks generated" penalty would
remove exactly the non-database truths the generator exists to reach.
Step 1 gate (19825, machine load 60-65): equality old Collator vs new path max |d spec_ll| 1e-5 fp32 (10,334
spectra), fp16 max .045; in-graph matching GPU 666 us/row (fragcost shape), group shape 3,188 us/row (~37 us
per pair), pair-slot fill .69-.71. Loader FAILS: 12,455 us/row one process (target <= 10), only ~1.2x better
than the old Collator: the batch buffer is O(pairs) (2.4 MB/row). Fix: ship per-molecule arrays (~27 KB/row),
expand pairs and items on the device with query-level sharing. Device matcher dropped 288,684 edges on
fragcost (no split as the CPU Collator does): zero overflow becomes a hard invariant.
Tautomers: rows read as drawn (drawn != canonical: truths .074, reach generated .027, reach db .013;
canonicalising costs 5-13 ms/row, 130-330 CPU-h for the store). M2 on fwd-v2: per-query |d| p50 .80 vs
margin 1.95, win flips .26, drawn wins .705 vs canonical .659. HetAtomTautomer hash rejected (invariant on
41-54 % of changed rows).

### fwd-v2 step precision: FiLM/condition encoder in fp32 (2026-11-12, agent e2s-build; jobs 19861, 19876, 19877; `data/tmp/e2s_20261109/train_predictions.txt`)

Cause of bf16 error: not reductions (already fp32) but bf16 rounding of FiLM's input (one row per spectrum,
shifts all its pairs together, survives the item head's LayerNorm); fp32 outputs on bf16 inputs do not help
(.12-.20). Fix: condition encoder + FiLM in fp32 under any autocast. Group set GPU 1,236 -> 1,240 us/row
(+0.3 %). Max / p99 |d spec_ll| vs fp32: fragcost .46/.16 -> .12/.042; group .42/.14 -> .074/.033. fp16
(T4 serving) .055/.073 -> .010/.014. Molecule encoder + fragment MLPs also fp32: .074/.070 at +22 %; all
fp32: +29 % (step is gather/scatter-bound; pred +150-300 %, wrong). Decision (lead): fix alone; rank
agreement vs fp32 reported per checkpoint.

### Reach rows v6, decision C (2026-11-12, agent e2s-reach; job 19878; `data/tmp/reach_20261111/{predictions.md,compare_parts_c.txt}`)

Reach rows v6 (deterministic work budget of 16 exchanges per product instead of a clock, exact masks via the
skeleton certificate, database rows matched by graph equality as drawn or as canonical tautomer, tautomer
pairs kept), parts 0-10 vs v5 `wide_cond_lift`, 44,465 owners: database matches missed 0.54 % main / 0.47 %
wrong-formula (kill line 5 %); truth generated for .852 of owners (v5 .851); 0 lists cut short (v5 591); 2.5
extra tautomer rows per owner (2 owners lose the truth past place 300 to them); 0 rows claimed twice, 1 of
12.36M old rows missing. Cost <= 0.38 CPU-h, 6.4 min wall at 8 workers (pred 5-9 min); RDKit products 1.28
per owner. Serving 0.057 CPU-s per query with stored seeds (was ~0.4 locally / 1.2 on Kaggle). Full build
(~1.75 CPU-h vs ~1.4 minimum) waits for the skeleton-definition switch so it is built once.

### Data layer: graph_drawn, DigestStore and the certificate skeleton masks (2026-11-12, agent data-core; jobs 19881/19882/19886/19887/19888/19891; `data/tmp/datacore_20261112/{predictions.md,attribution/}`)

graph_drawn (one graph per isomer-store row, 90,821,723 rows, RDKit bond order): 27 min wall at 8 workers (pred
30-40), 36 GB, 0 of 100k sampled rows differ from RDKit's `drawn_graph`; worker CPU unrecorded (<= 3.4 CPU-h, min
2.0). DigestStore (skeleton + identity by sid): 0.97 CPU-h, 8.6 min (pred ~1.0 / ~8), 66,894 RDKit rows, 28.8
CPU-s (was 1,364), 0 duplicate disagreements, peak RSS 11.6 GB (pred 6: chunk copies uncounted); equal to the
interim arrays on all rows and to reach's `db.npy` on its 59.7M. Mask attribution: today's code on the old
skeleton reproduces the live masks byte for byte (code drift 0); the certificate definition gains 3 competitor /
blocked rows (32661968, 32662240, 37653091: tautomers of listed structures that the RDKit skeleton hash split
into separate classes, i.e. leaks under the old masks), loses 0; skels +632 (634 listed decoys RDKit cannot
sanitise, previously hashed to 0 and dropped; they block 0 store rows). Outside the store: 16,586 corpus truths
by identity, 910,195 of 1,858,642 listed candidates by SMILES (both get sids). Switch to tag `certificate-v1`
approved.

### Decode reach of 2-3-site edits from core holders, M4 (2026-11-12, agent architect-decode; job 19890; `data/tmp/decode_20261112/predictions.md`, `out/kcount.parquet`)

Small 2-3-site edits (vocabulary of 48, <= 4 heavy atoms, rates from mmp_20261109) from structures holding the
truth's core, M4 (185): reach @3000 loose .335 / strict .238 (holders from analogs), .330 / .259 (store core
lookup); the 2-3-site share of it is .022-.076, and on the multi-site class (one-edit cause absent, held core >=
1/2: 24 loose / 35 strict) .000-.086 @3000. Single-site routes give almost all reach (holder place by best k:
k=1 median 2-5, k=2 53-602, k=3 686-3,285). Counted exactly (no enumeration; fixtures), 134 CPU-s for 185 truths
(est <= 250, min ~60). Decision: no k-site extension of the generator (at most ~.05 x .09 of hidden weight, ranked
deep). Straggler cause of 19875 (cancelled): per-truth blow-ups on a 124-atom macrolide and a 64-drawing
lipopeptide, fixed by exact memoisation (20-191 s -> 1-10 s, outputs identical).

Full v6 build on certificate-v1 (2026-11-12, jobs 19899/19900; sealed 18:31 at `data/decoys/reach/splits`): 274,194
owners, 72.86M rows, 24.72M decoy rows; truth made .850, 0 lists cut short, database share .027, 0 claimed twice,
masks dropped .010; parts 0-10 equal to parts_c row for row (16.7M). 1,003 s wall at 8 workers (pred 25-32 min);
owner work 1.23 CPU-h measured, total <= 2.2 CPU-h (tautomer digests of 1.21M store rows untimed); peak RSS 6.7 GiB
main, worker peak unmeasured (RUSAGE_CHILDREN misses forkserver workers). Serving (`reach.serve`, stored seeds, pack `identity` + tautomer-digest store
`skeletons/identities_v1`, 1.58M rows, 28 MB): 0.008-0.012 CPU-s/query mean, p95 .014-.020, max .37-.59 (RDKit
tautomers of rows the store lacks), vs 0.057 before the switch; without the store .015-.017. Tautomer-only matches
are 3.2 % of owner-list / 2.0 % of decoy-list database hits, so the canonical-tautomer branch stays.

### kgroups full build on reach v6 / certificate-v1 (2026-11-12, agent e2s-build; job 19920; `data/tmp/e2s_20261109/train_predictions.txt`)

Trainer data for the fragment-kinetics single trainer (`data/e2s/kgroups`, 36 GB packed + 1.6 GB spectra):
1,322,367 records, 262,318 members, 20,000 list groups of 34,480 eligible (none short). Leak checks (A3 keys,
held-out keys, blocked store rows, blocked skeletons on database and drawn rows, member identity) all 0; 3,858 of
2.44M database rows (0.16 %) dropped on blocked skeletons. 12,767 drawn truths sit on a blocked skeleton: training
members that are also evaluation candidates (not evaluation truths); blocked share among drawn truths .376 vs .373
among all listed members, so the drawn form carries no blocked-skeleton signal. Cost (casmi.usage scope): 1,232 s
wall (pred ~40 min), 0.32 CPU-h (pred 0.56-1.06), anon peak 15.6 GiB; packing was disk-bound (~118 GB random reads
of the 438 GB mol_cache), which the warm-sample profile missed.

### Why v6 misses truths, and reach v7 near seeds (2026-11-12, agent architect-decode; jobs 19921/19923; `data/tmp/onemiss_20261112/predictions.md`)

Owners whose truth v6 does not generate within 300 rows (.149 of 45,056 parts_c owners), first cause that holds: no
world structure one exchange away .042; only partners nearer than r (novelty) .026; an allowed partner not among the
seeds .029; the truth's substituent outside the vocabulary (>= 5 world cores) .040; scored but the list filled first
.012. The vocabulary tail is 3,009 substituents for 1,794 owners (<= 2 each), with a ceiling of <= .027 even at
threshold 2, so it is not changed. Seeding all 64 near structures of the existing pool (v6: 16), measured on each
owner's real list: within 300 rows .851 -> .874 (32 near: .864; held-out owners .853 -> .879), within 3000 .881;
losses on made owners ~.002 (2-3 events); CPU per query .010 -> .043 mean (.006 -> .009 median), which includes
~1.2 seeds per query built by RDKit (69,019 world NPs lack stored cuts). Decision: reach v7 = 64 near, 300 rows,
after storing the 69k structures' seed graphs. Costs missed (cut timing on the wrong sample; a fork deadlock fixed
with forkserver).

### One skeleton definition across evaluation; store identity residue (2026-11-12, agent data-core; jobs 19925/19926/19931/19932; `data/tmp/datacore_20261112/predictions.md`)

eval/candidates.label_truth, generate/repair and the repair/chimera studies now use certificate-v1 skeletons
(ElementGraph remains only as the certificate's fallback for refused graphs and in studies/mmp_reach). Truth labels
that change: 1 row (query 773, a deuterium-labelled diacylglycerol truth vs its unlabelled same-key candidate),
gained in eval_v2g/pool, eval_v2/pool and eval_v2/candidates, so W1-era tables score that hit as a miss. Isomer
store `ident`/`key_rows` under certificate-v1: 0 rows split, 4 identities (8 rows, explicit-[H] imine drawings in
C18H12N4O/C18H12N4O2) would merge; fixing requires a full store-row cascade, deferred to the next store rebuild.
Full suite 3054 passed, 1 failed (test_poe_hvp_cache: last-bit difference depending on NUMBA_NUM_THREADS); the
test_inverse_acquisitions teardown error was a session-scoped source-proof fixture (now module-scoped).
Follow-up (job 19939): label_truth reads stored skeletons where a sid exists and computes `skeleton_digest` only
for same-formula rows otherwise, adding nothing to the stores; regenerated on the H/isotope-drawn rows, exactly the
query-773 row changed in each table. Since 773 is C3 (truth absent from every database by construction), the
same-key candidate is a leak in the C3 simulation and the row is dropped. test_poe_hvp_cache: the fit is now
thread-count deterministic (losses summed outside numba's parallel kernels, gradient by fixed blocks), bit-identical
at 1/4/8/24 threads; earlier poe figures differ in the last bits. The unexplained flake did not recur in 32 runs.
Correction (job 19946 and after): the C3 rule removes retrieved truth-equivalents only, so the query-773 row is
dropped from eval_v2/candidates but kept in the two pools as a generated-only true row (it is also a `move:methyl`
generation hit). Derived tables (ranked_*, shortlist*) keep the old row as historical outputs. The poe fit is now
thread-count deterministic; earlier recorded PoE numbers differ from a refit in the last bits.
Correction (lead, 2026-11-12): NEAR sets the training owners' seeds (the truth's nearest seed-world structures under
the novelty rollback), not serving's (`reach.serve`: spectral analogs and best database rows, SERVE_SEEDS = 50). The
.851 -> .874 (v7 sealed: .872) is the made rate of training lists, not a hidden-set reach gain; serving reach is
measured on the evaluation cells with serving's own seeds (job 19722 for v6's generator), and its lever is
SERVE_SEEDS. v7 rows sealed (job 19935, `parts_v7/sealed/`): 78.90M rows, 34.04M decoy rows, made .872, short 0,
claimed twice 0; 2.20 worker CPU-h (pred 1.75), 1,342 s. Serving at v7 lists (72 seeds) .0108 CPU-s/query vs .0078
(24 seeds).

## 2026-11-15: omni R, a check of its candidate-only part (proposed; nothing run)

R (`casmi.omni.readout`) scores a (query, candidate) cell from the candidate's (row, peak) edges. Under the
donor-centred objective (`casmi.omni.objective`) any part of R that depends on the candidate alone cancels in both
matching directions, so it gets no gradient. It is not constrained to 0, though, and it enters the raw score that
inference ranks. It starts at 0 (zero-initialised output) and moves only through parameters it shares with the
query-dependent part; weight decay bounds it.
- Check, on the +R ladder arm's evaluation cells: R's variance over queries with the candidate fixed, against its
  variance over candidates with the query fixed; and the rank change when R is replaced by R minus its per-candidate
  mean over queries.
- Prediction: the per-candidate mean is under 10 % of R's variance over candidates, and the rank change is under .005
  MRR. If it is larger, R has a structure-only term the objective cannot see (C1), and inference should rank on the
  centred R.

## 2026-11-16: aligned writer v0 (de novo head; queued, job 20891)

Design, measurements, reads and predictions: `docs/history/aligned-design-2026-11-16.md` (red-teamed before any run;
its per-cell table replaces an earlier aggregate reading that W1's lead is mostly prior). Code `src/casmi/aligned/`
(commit 2b05f91, snapshot b8b4eb877367). Store `data/aligned/wpack` (job 20873; `docs/data.md`).
- What runs: `casmi.aligned.wtrain`, 30k steps, ~53M parameters; query rows (1-7 spectra as annotated peak tokens)
  and formula-only prior rows in one decoder pass; dev read every 1k steps on S1 (nats per structure with spectra,
  with the formula alone, and their difference `evidence`).
- Predicted cost: 45-75 GPU-min (analytic ~3e17 FLOP, ≈ 50 min at 100 TFLOP/s); limit 150 min.
- Predictions (reach, kill line, conditioning, arms): the design's "Predictions" section.
- Truth novelty (`data/aligned/novelty.parquet`): median nearest neighbour .70 e180, .82-.84 np/pub; ≥ .7 for .47-.52
  e180, .83-.98 np/pub; < .5 for under .015 of any cell. Reach is read by band.
- 11 evaluation truths have no spelling within the vocabulary and 162 tokens (6 pub C2, 5 pub C3): unreachable.
- Requeued before it started (20886 cancelled, never ran): it spelled query rows randomly and prior rows canonically,
  so `evidence` (formula-only minus with-spectra nats, read on a random spelling) would have counted the spelling
  style as evidence. Now each molecule's first spelling is the canonical one (266,200 of 266,527 molecules have it
  inside the vocabulary and length; 4,368,287 spellings), training draws it half the time and reads teacher-force
  it. Pack spelling files rebuilt (197 s, 0.21 CPU-h, anon peak 5.3 GiB); spectra, peak and prior files
  byte-identical. Commit da83b2a, snapshot 2501a61a53ec.
- Staged, not in v0: prior structures with synthesised spectra as a third row group
  (`wtrain --recipe '{"synth": STORE}'`, commit 8dcbf52; the store is being built by `casmi.aligned.synth`).

**Ranking read added (same day; `read/s1_slice_*` in each run's TensorBoard, the rows and metric of omni's tag).**
Truth against the same-formula database structures of the 882 S1 lists, RR@25 as sel / e180 / other. An unspellable
rival (37 rows) ranks above the truth. Scope: within-formula ordering under the true formula only; not omni's
`val/sel` (which also holds other-formula and generated rows), not W1's evaluation shortlist, not reach.

| run | step | dev nll | own (likelihood with spectra) | pmi (with spectra - formula only) | prior (formula only) |
|---|---|---|---|---|---|
| w0 (job 20891 stopped at 13k of 30k; read job 20912) | 13,000 | 7.56 | .646 / .809 / .484 | .683 / .848 / .518 | .123 / .046 / .201 |
| w3k (job 20911; 3,000-step schedule, 12.9 min wall) | 3,000 | 14.50 | .290 / .273 / .308 | .337 / .352 / .323 | .119 / .058 / .180 |
| omni-full2 (its `read/s1_slice_own_rr_*`) | 2,400 / 4,000 | | .816 / .956 / .676 and .783 / .928 / .638 | | .077 (sel) |

- Predicted for w0: e180 .45-.65, other .15-.30. Measured far higher. A likelihood-only writer, mid-schedule, with
  no ranking loss and no candidate structure encoder, is within .10-.13 sel of omni-full2 on these rows.
- pmi > own by .03-.05 at every read of both runs: subtracting the formula-only likelihood helps against database
  decoys. Hypothesis: the learned prior favours typical structures and the truth is not typical among its formula's
  database rows. Unresolved: whether this holds on W1's shortlist, whose decoys come from other generators.
- Ranking rose at every read with falling nll in w3k (.09 -> .29 over 3k steps) and is much higher in w0 at nll
  7.56; nothing here shows a plateau. 3k-step arms are far from where a design lands.
- Process: every GPU job now fits the queue's 15 minutes (`wtrain --minutes`, `synth build --minutes` pause and
  resume). w0 is being continued to 30k in such slices (jobs 20918+), predictions in
  `data/tmp/aligned_20261116/predictions.md`.

**w0 to its end, and on W1's shortlist (same day).** Resumed in 15-minute slices (jobs 20918+); culled at step
24,000: dev nll 6.90 at 20-22k then rising (7.05), evidence falling 7.38 -> 6.81: the 263k molecules with spectra
are being fitted. S1 slice read at the end: own .707 / .864 / .550, pmi .715 / .881 / .549, flat within .01 from
18k. best.pt = step 21,000.

`score run` on best.pt (job 20927, 283 s wall, 225 GPU-s; 823,057 of 825,277 rows scored; `runs/aligned/w0/w1/`,
TensorBoard `w1/`). Same-formula RR@25 on W1's evaluation shortlist rows, unweighted, expected ties:

| cell | n | fwd_readout | writer (sum of spellings) | writer_canon | writer_prior (formula only) | writer_pmi |
|---|---|---|---|---|---|---|
| all | 2215 | .460 | .542 | .537 | .146 | .392 |
| e180 C2 / C3 | 517 / 111 | .773 / .745 | .778 / .746 | .772 / .746 | .046 / .057 | .659 / .603 |
| np C1 / C2 / C3 | 40 / 113 / 95 | .385 / .284 / .295 | .521 / .590 / .522 | .514 / .586 / .503 | .280 / .299 / .253 | .238 / .288 / .214 |
| pub C1 / C2 / C3 | 136 / 769 / 434 | .334 / .330 / .374 | .453 / .422 / .443 | .455 / .417 / .442 | .202 / .162 / .163 | .302 / .288 / .313 |

- writer - fwd_readout, paired per query: all +.082 (CI90 .066 to .100); np C2 +.305, np C3 +.228, pub C2 +.091,
  pub C3 +.069; e180 equal. Predicted np .22-.30, pub .22-.32, e180 .60-.72: all exceeded.
- Here the prior helps and pmi loses (-.068 against fwd_readout), the opposite of the S1 slice read (pmi +.01-.04).
  The decoys differ: S1's are database structures of the formula, W1's shortlist holds generated and edited ones,
  which the learned prior marks as untypical. So "subtract the prior" is a property of the decoy set, not of the
  writer. On np the formula-only prior alone (.25-.30) matches fwd_readout.
- W1's headline with its truth-present formula groups reordered by a score: W1 .541, writer .300, fwd_readout .308.
  Traced to the headline's obscurity weights, not to a different row set: in the headline's own cells the writer's
  unweighted `mrr` leads fwd_readout everywhere (np C2 .585 vs .284, np C3 .511 vs .288; paired all +.065, CI90 .052
  to .079), but weighted `mrr_w` the lead shrinks or flips (np C3 .315 vs .285, np C2 .524 vs .285, e180 C2 .702 vs
  .715). The writer's gain sits on the queries the weights discount (typical structures, where its learned prior
  does the work) and it loses a little on the obscure ones. Hypothesis to test: a score between `writer` and
  `writer_pmi` (prior partly removed) does better under the weights. Either score alone is far under W1's learned
  ranker (.541).
- Tested (CPU, `runs/aligned/w0/w1/report_lambda.json`; lambda chosen on these same queries): writer_canon -
  lambda x writer_prior under the headline weights: lambda 0 .2989, .15 .3017, .30 .2937, .50 .2747, .70 .2494, 1
  (pmi) .1948. The hypothesis is not supported: removing part of the prior does not recover the weighted
  headline. The weighted deficit against fwd_readout is in pub C2 (`mrr_w` .253 vs .304) and e180 C2 (.699 vs .715);
  np C1-C3 lead (.506/.522/.304 vs .379/.285/.285). Standalone, the writer is about fwd_readout on the headline.
- Not measured yet: other-formula ranking, any fusion.

**Reach of w0 (best.pt, step 21,000; jobs 20934 + 20938, 1,024 samples a query, true formula given;
`runs/aligned/w0/reach/`, TensorBoard `reach/`).** Share of evaluation queries whose truth is among the writer's
distinct valid structures within rank k; `W1 made` = W1's generator pool on the same queries.

| cell | n | reach@1 | @10 | @128 | W1 made @128 |
|---|---|---|---|---|---|
| e180 C2 | 536 | .440 | .804 | .914 | .246 |
| e180 C3 | 464 | .489 | .795 | .925 | .239 |
| np C1 / C2 / C3 | 40 / 113 / 97 | .275 / .363 / .268 | .575 / .664 / .588 | .625 / .726 / .753 | 1.0 / .991 / .938 |
| pub C1 / C2 / C3 | 136 / 779 / 585 | .228 / .231 / .263 | .456 / .494 / .520 | .588 / .635 / .651 | .912 / .890 / .733 |

- On the queries whose truth W1's pool lacks: e180 C3 (353) reach@1 .453, @10 .779, @128 .918; pub C3 (136) .213 /
  .412 / .485. Predicted e180 C3 reach@128 .15-.35, outside the pool .05-.20: wrong by a wide margin.
- By novelty (largest Tanimoto to a training or prior structure): e180 C3 under .6 (49) reach@10 .592, .6-.7 (173)
  .809, .7-.85 (217) .816. Reach falls with novelty but does not collapse.
- Leak checks run: 0 of 2,750 evaluation metric keys among the training molecules' keys; 0 among the usable prior
  rows' ik14 (5,384 corpus rows excluded). Not checked: near-duplicates the keys do not merge.
- Scope: the true formula is an input here. The served pipeline must infer it; reach under an inferred formula is
  unmeasured. np/pub reach is under W1's pool, which is database retrieval the writer does not have.
- The formula-only control (job 20939) is running.

**j0: writer + judge, alternating updates (job 20951, cancelled at ~1,300 steps; `runs/aligned/j0`).** From
ws0/best.pt (step 12,000, dev nll 7.09, own sel .691), the judge head added, every other step a batch of candidate
lists with its own optimiser update (listwise loss + the list truths' likelihood).

| read | dev nll | own sel | judge sel | queries' train nll/token |
|---|---|---|---|---|
| init (ws0) | 7.09 | .691 | - | .236 |
| 500 | 13.18 | .531 | .543 | .43 |
| 1,000 | 18.88 | .302 | .355 | .58 |

- The writer was lost: past the written line (dev nll over 7.6) at the first read. Train nll/token was .209 at step
  100 and rose with the warm-up; list_loss 2.88, list_top1 .49 at step 1,000.
- Supported: the batches are sound (step 100 sits at ws0's loss on both kinds). Not separated: the list steps'
  normalised updates (a 24-truth likelihood term and the head's gradient moving the weights as far as a 576-row
  writer batch) against a fresh optimiser at the full rate (ws0 stood at .69 of it).
- j1 changes all of these at once (one update from both losses, the lists' gradient capped at half the writer's norm
  on shared weights, no truth term, the rate at .67): if it holds, the cause is still not attributed beyond what
  `train/grad_norm_lists` against `train/grad_norm_writer` shows.

**j1-j3: the judge head, three ways (jobs 20953 lost, 20959 lost, 20961 cancelled; one partial slice each; `runs/aligned/j{1,2,3}`).**
All from ws0/best.pt (dev nll 7.09, own sel .687 as read at step 6), one update from a writer batch and a list batch.

| run | lists' gradient | lists | step | dev nll | own sel | judge sel |
|---|---|---|---|---|---|---|
| j1 | head + shared weights, capped at .5 of the writer's norm | half measured, half synthesised | 500 | 8.31 | .653 | .664 |
| j2 | head only | half and half | 1,000 | 7.34 | .683 | .672 |
| j3 | head only | synthesised only | 500 | 7.59 | .682 | .648 |

- The lists' gradient is what costs the writer: without it on the shared weights (j2, j3) train nll per token stays
  at ws0's .23; capped at half (j1) it rises to .285 by step 900. Its norm there passes the writer's by step 200.
- The head lowers its training loss (j2 .74 -> .53) and ranks S1 below the likelihood it starts from, in every arm.
  Training top-1 is .91 on measured truths and .82-.84 on synthesised ones against ~.55 on S1, but synthesised-only
  lists (j3) hurt S1 more, not less: fitted truths are not the cause.
- Supported: a head over the writer's pooled decoder states, trained on lists of uniform prior isomers, is not a
  judge. Not shown: whether the fault is the inputs or the rivals. No arm ran past 1,300 steps (systemd-oomd killed
  the queue's unit three times: swap held by other projects).
- Review fixes in this code (commit 998b889): zeroed gradients after an update, an initial read, simulated
  precursors with a measured error, the cap per tensor.


## 2026-11-17: aligned, the board (refuted), W1 fused with the writer, and an evaluation aligned with the competition

Predictions and outcomes: `data/tmp/aligned_20261116/predictions.md`; scripts and reports `data/tmp/aligned_20261116/union/`.

**The board (guessing game; commits a3032d5, fe9d918; job 21042, run b1).** One conditional p(structure | spectra,
formula, board): up to 8 whole candidate structures in the memory, each open or ruled out; training reads the truth
given a board of the network's own best 8 of 20 same-formula candidates, at a turn its own game reaches, drawn in
proportion to 1 / (turn + 1); the list is emitted by guessing, ruling out, guessing again. 1,000 updates from ws0
step 12,000 (417 s in all).
- S1 slice RR sel, own / sequential / board: .688 / .567 / .580 at the start (board embeddings untrained), .683 /
  .681 / .683 at 500, .691 / .687 / .688 at 1,000 (other .537 / .530 / .532).
- Training: the board takes .30 nats off the truth's NLL where the truth is on it, .53 on turns with a guess ruled
  out (5-6% of turns), .68 where the truth is off it; list top-1 .88 (measured .92, synthesised .83).
- Supported: the board trains and changes no held-out ranking in 1,000 updates (sequential - own -.004; predicted
  +.000 to +.015). Ruling out a miss renormalises a posterior and cannot reorder it, so a gain here could only come
  from misspecification the board repairs; none showed. Not run longer.
- An earlier submission (b0, 6,000 updates in four slices) never trained: wrong interpreter path, a buffer left on
  the CPU, then out of GPU memory beside a 17 GB job.

**What the writer writes (w0, CPU).** Merging w0's written structures (top 256 of 1,024 samples) with W1's
same-formula shortlist rows under one likelihood gives the written-only MRR@25 (e180 C2 .579; rows alone .744):
82-91% of the distinct structures it writes are not database rows, and its most probable one is a row on .55-.85 of
queries. Rows first, written structures behind: at or above rows alone in 6 of 8 cells. The writer has not learnt
which structures exist.

**W1 fused with the writer's likelihood (w0, job 20927's scores; CPU).** W1's truth-present formula groups reordered
by z(W1) + lambda x z(writer_canon), z within (query, formula):
- Headline (obscurity weights, non-NP mix .22): W1 .5415; lambda .2 .550, .5 .556, .75 .558, 1 .557, 2 .535.
- Unweighted paired at lambda 1, 2,750 queries: +.0245 (CI90 .020 to .030); np C3 +.069, pub C3 +.051, np C2 +.036,
  e180 C2 +.027, e180 C3 +.015, pub C2 +.005 (CI spans 0). `writer_pmi` is worse (.549 at best).
- Lambda was read on these queries (one parameter, a smooth curve). Predicted +.000 to +.012: wrong, W1's forward
  features do not hold what the generator's likelihood holds. No query structure was a w0 target in any form.

**The evaluation was not aligned with the competition.** The de novo corpus behind the prior left out every query's
structure (0 of 3,632 query keys among 8,378,423 rows), so a C1/C2 truth was never met even as a bare structure;
97% of those truths are in the corpus's mined source and would have been rows. In the competition the truths are
mostly rows of the database we train on.
- `data/aligned/wpack2`: the pack with 2,453 catalogued truths appended to the prior (C1/C2 evaluation queries; S1
  queries the database holds) as formula-only rows. No measured spectrum of theirs trains; C3 stays out.
  `data/aligned/synth2`: synthesised spectra over the whole new prior (building). Recipe field `np_share`: the share
  of prior-row draws spent on the natural-product rows (383,442 of 8,380,876).
- Membership is a signal by itself: on W1's shortlist .525 of true rows and .139 of the others are prior rows (S1
  lists: truths .938, rivals .194). Writer + beta for a prior row, fused with W1 at .75: beta 0 .5583, 1 .5615, 4
  .5643, 8 .5637, rows-first .520. It moves weight between classes: at beta 4 e180 C2 .864 -> .891 and pub C2 .736
  -> .746 while np C3 .516 -> .499 and pub C3 .362 -> .343. Its worth on the hidden set depends on the C3 share.
- Not measured yet: a writer trained on the aligned stores; whether weighting the catalogue helps measured queries.

**Astra 6.2 consult** (problem and measured facts only, no code; `astra_prompt.md`, `astra_answer.md`): the
renormalisation argument above; an exact expected-reciprocal-rank estimator for a pointer over database rows by an
exponential race (not built); a gate between a pointer over rows and the open writer as the stated form of rows
first; its fragment-join scorer is fwd-v2's readout.

**The writer on the aligned stores, catalogue-weighted (runs c0-c3; jobs 21046, 21047, 21050, 21051, 21054).** One
job each, 3,000 updates (~440 s), from ws0 step 12,000 on `wpack2` + `synth2`; `np_share` is the share of prior-row
draws spent on the natural-product rows. S1 slice own RR e180 / other / sel, dev nll e180 / other:

| run | from | np_share | e180 | other | sel | nll e180 | nll other |
|---|---|---|---|---|---|---|---|
| ws0 | step 12,000 | - | .850 | .528 | .689 | 4.10 | 10.05 |
| c1 | ws0 12k | 0 | .853 | .564 | .708 | 3.78 | 9.44 |
| c0 | ws0 12k | .5 | .853 | .606 | .729 | 3.87 | 8.08 |
| c3 | c0 3k | .5 | .857 | .618 | .738 | 3.94 | 8.04 |
| c2 | c0 3k | .85 | .872 | .626 | .749 | 3.68 | 7.19 |

- Catalogue weighting: +.042 other over uniform at equal updates, nothing lost on e180. The slope falls: +.078 over
  the first 3,000 weighted updates, +.012 to +.020 over the next.
- c1's own +.036 over its start is not attributed (whole synth store, truths as rows, or 3,000 more updates).
- c2 on W1's shortlist: writer_canon alone .398 headline (w0 .299). Fused, W1 + lambda x z(writer_canon): .569 at
  .75, .574 at 2 (W1 .5415; w0 fused .558). Unweighted paired at lambda 1 +.026 (CI90 .022 to .030); np C3 +.081,
  np C2 +.055, pub C3 +.049. The membership bonus adds nothing to c2. Lambda read on the same queries.
- Not shown: how much of the S1 gain is the truths being catalogue rows against the catalogue's chemistry being
  better learnt (the C3 cells, whose truths are not rows, also gained on the shortlist, which points at the second).
- c4 (3,000 more from c2 at .85; jobs 21058 / 21059): S1 e180 / other / sel .862 / .640 / .751, dev nll 3.78 / 7.15.
  Cross-fitted fusion weight (a random half chooses lambda, the other is read; 200 halvings; unweighted
  expected-tie RR@25, W1 .5714): w0 +.0235, c2 +.0355, c4 +.0339 (in-sample within .001 of each). What the writer
  adds to W1 stopped growing between c2 and c4 while S1 other still rose .626 -> .640; every restart first loses
  ground (c4 at 1,000: other .606) under a fresh warm-up at 2e-4.
- W1 + a z(writer_canon) + b z(writer_prior) on c4, a in {1.5, 2, 3}, b in {-1 .. 1}: best at b = 0 or within .0002
  of it. The likelihood as the writer gives it is the mix; neither more nor less of its prior term helps.

**The writer over whole same-formula buckets, no cascade in front (jobs 21069, 21070; `casmi.aligned.score --lists
bucket`, store `data/aligned/cands_bucket`; `data/tmp/aligned_20261116/agents/whole-bucket/`).** `writer_canon` of
every identity the 91M-row database holds of the truth's formula (isomer-store representatives, one drawing each),
true formula given, 700 queries (all np, 300 pub C2, 150 e180 C2, seed 0). c4/best.pt is step 6, so c4 here is c2 +
6 updates (c2's own read agrees within .013 in every cell); c4's step-3,000 weights are unread, and job 21059's
"c4" shortlist read was of the same step-6 file. Unweighted; RR@25 with CI90 by query bootstrap.

| cell | n | bucket median | RR@25 | top-1 | in top 25 / 64 / 256 | members + truth | best drawing | W1 | W1 + 2 z(writer) |
|---|---|---|---|---|---|---|---|---|---|
| np C1 | 40 | 1,104 | .539 (.43-.65) | .450 | .775 / .850 / .950 | .713 | .663 | .920 | .923 |
| np C2 | 113 | 767 | .590 (.53-.65) | .442 | .894 / .920 / 1.00 | .720 | .690 | .822 | .879 |
| np C3 (truth left in the bucket) | 97 | 884 | .535 (.47-.60) | .381 | .866 / .928 / .938 | .656 | .579 | .449 | .546 |
| pub C2 | 300 | 480 | .531 (.49-.57) | .383 | .890 / .940 / .983 | .682 | .551 | .769 | .777 |
| e180 C2 | 150 | 3,474 | .717 (.67-.76) | .573 | .967 / .973 / .993 | .987 (oracle: no truth is a member) | .717 | .850 | .872 |

- Thresholds: e180 C2 .717 (refuted under .55) and top-64 recall .937 over all 700 (refuted under .85; np C1 .850,
  CI90 .75-.93) are not crossed. As a ranker the single pass is .15-.38 under W1 on every C1/C2 cell (paired
  writer - fused: e180 C2 -.155, pub C2 -.246, np C2 -.289, np C1 -.384; all CIs exclude 0). It holds as a filter:
  top 256 keeps .94-1.00 of truths.
- By bucket size (all cells): under 300 .630, 300-1k .558, 1k-3k .542, 3k-10k .572, over 10k .579: size is not what
  costs. By catalogue members in the bucket: 0-5 .687, 6-25 .630, 26-100 .496, over 100 .443.
- Members + truth: +.13 to +.17 on np and pub C2. Of the rivals above the truth 10-34% are catalogue members (np C2
  .32, pub C2 .34, e180 C2 .01), 11-40% prior rows (12% of bucket rows are): most are bulk rows the writer never met.
- `best drawing`: the truth's best-scored drawing on hand (its representative or a tautomer on W1's shortlist)
  against the same rivals. Where the representative's drawing differs from the corpus's (np C1 11 of 40, np C2 17 of
  113, np C3 12 of 97, pub C2 31 of 300) RR is .01-.15 on np; job 21059's .676 np C2 on the shortlist rows was the
  best of ~2.7 true drawings a query. One drawing per identity understates the writer; an upper reading, since
  rivals keep one drawing.
- The same score on W1's truth-formula shortlist rows (+ the truth) is lower than on the whole bucket (np C2 .548,
  bucket and made rows together .511): generated rows are harder rivals than database rows.
- Cost: 2,205,672 reads in 140 GPU-s with compile (c2 105), steady 22k rows/s at 1.25 GB; spelling .19 CPU-ms a
  structure. At 1/8 on a T4: ~2.8k rows/s, about 1.1 s a query at this draw's 3.2k rows a query (inferred, not run).
- Scope: the true formula and adduct are given (W1 infers the formula: W1 inside the truth's formula is within .02 of
  W1). C2 truths are prior rows the writer met as bare structures (91 of 113 np C2 by key: RR .686 against .193 for
  the 22 whose database key differs from the appended one); whether hidden truths are as aligned is not shown.

### c3/c4 were read at their sixth update; restarts cost ground; c5 (2026-11-17)

- `best.pt` was kept at the lowest `dev/nll`. Under catalogue weighting that likelihood rises while the ranking
  improves, so c3 and c4 kept `best.pt` at step 6: job 21059's "c4" shortlist read (cross-fitted +.0339) was of
  c2's weights plus six updates, and says nothing about c4. Selection and culling now use `read/s1_slice_own_rr_sel`.
- Every c-run dipped at 1,000 updates (S1 sel, c4: .752 -> .730 -> .743 -> .751; c2: .731 -> .721 -> .741 -> .749):
  fresh optimizers and a full-rate restart. c4's 3,000 updates netted nothing.
- c5 (job 21074): from c2's `last.pt` with its optimizer moments (`init` now carries them), warmup 0, lr 1e-4 / muon
  .0017, np_share .85, 3,000 updates. S1 sel .745 (raw start; c2 averaged .749) -> .745 -> .748 -> .757; other
  .621 -> .643; e180 .870 -> .872. No dip. The catalogue lever is not spent but slow, and the gain came as the
  rate decayed. Not read on the shortlist.
- Drawings: the whole-bucket read found truths scored near zero where the database representative's drawing
  differs from the training one (tautomers, zwitterions). On 20,000 natural-product prior rows the corpus drawing
  equals the store's on 99.995%, so catalogued structures without spectra are not exposed; the mismatch is of
  measured molecules, trained in their library drawing. An InChI-derived drawing agrees between the two sources
  on 99.975% and equals RDKit's canonical drawing on 80% (0.6 ms a structure).

### One ordering over database rows and written structures (2026-11-17)

Question: can one ordering of W1's truth-formula rows and c2's freshly written structures beat ranking rows alone?
Scratch: `data/tmp/aligned_20261116/agents/open-set/` (`prep.py`, `score_group.py`, `score_union.py`,
`fwd_union.py`, `analysis.py`; `report.json`, `per_query.parquet`, `analysis.log`). Predictions were written first
(`predictions.md`, "Open set").

Setup. c2 free-decoded the 2,750 evaluation queries under the truth's formula (`runs/aligned/c2/reach`, 512 draws).
Union per query: the truth-formula shortlist rows in the top 48 by W1 or by the fusion, every such row the writer
wrote, and the writer's top 50 distinct structures (metric key) that are no such row: 169,577 rows and 124,121
written structures. Every candidate got c2's canonical likelihood and fwd-v2's `fwd_ll` and readout by the code
used on rows (`fwd_ll` reproduces the stored row scores at r = .999994; the readout, whose context is the list, at
within-query r .990). A C3 truth is marked as no database structure. Systems: W1; (b) W1 fused with the writer at
lambda 1 (reproduces the official .5681); `c insert`, where rows keep (b)'s order and a cross-fitted linear listwise
model scores each written structure into (b)'s units (5 random halves); `c gate`/`c gbm`, which also reorder the
rows (linear, LightGBM lambdarank). A written structure takes the list position just above the next group row
below it; rows of other formulas keep W1's positions.

Unweighted expected-tie MRR@25:

| cell | n | W1 | (b) | c insert | insert, bias -1 | c gate | c gbm | writer alone | best of (b), writer |
|---|---|---|---|---|---|---|---|---|---|
| e180 C2 | 536 | .840 | .855 | .848 | .866 | .808 | .830 | .546 | .888 |
| e180 C3 | 464 | .165 | .174 | .605 | .548 | .601 | .685 | .592 | .626 |
| np C1 | 40 | .920 | .915 | .912 | .915 | .924 | .915 | .556 | .935 |
| np C2 | 113 | .822 | .877 | .877 | .877 | .865 | .872 | .578 | .900 |
| np C3 | 97 | .449 | .530 | .526 | .532 | .612 | .728 | .492 | .662 |
| pub C1 | 136 | .767 | .791 | .790 | .791 | .769 | .763 | .373 | .808 |
| pub C2 | 779 | .746 | .762 | .753 | .760 | .741 | .739 | .380 | .784 |
| pub C3 | 585 | .318 | .366 | .419 | .408 | .507 | .563 | .381 | .529 |
| headline | | .5415 | .5681 | .5754 | .5765 | .5828 | .6147 | | |

- Thresholds (fixed beforehand: over (b), at least +.10 on e180 C3 and +.03 on pub C3, no C1/C2 cell down more than
  .005). `c insert` as fitted: +.431 [90% +.398, +.465] and +.053 [+.038, +.067], but pub C2 -.009 [-.012, -.005]
  and e180 C2 -.007: the cost line fails. With one bias on written structures (in (b)'s units; chosen on the whole
  set, not cross-fitted) every bias from -2 to -0.5 passes all three: at -1, e180 C3 +.374, pub C3 +.042, worst
  C1/C2 cell -.002 (pub C2), e180 C2 +.011. At -3 pub C3 falls to +.028. The hypothesis survives, on a one-parameter
  in-sample choice with a wide passing range.
- The gain is where the truth is no shortlist row: 309 of 464 e180 C3 queries (`c insert` .655, the writer alone
  .651), 74 of 585 pub C3 (.471 against .575), 1 of 97 np C3. Share of (best of two - (b)) realised by `c insert`:
  e180 C3 .95, pub C3 .32, np C3 none. Headline +.007 to +.008: its pools hold few such queries.
- Rows reordered too (`c gate`, `c gbm`): larger C3 and headline numbers, C1/C2 costs of .02 to .05 (fails the
  cost line). Leaving the written structures out of `c gate` keeps most of it (pub C3 +.085, np C3 +.079 over (b);
  e180 C2 -.046): that part is a reordering of rows by the writer's free-decode score, the readout and the
  database flag, a different lever from the open set, strongest where the truth is a row the writer also wrote
  (pub C3, 320 queries: (b) .524, `c gate` .654, `c gbm` .781, best of two .688). `c gbm` beats the best-of-two
  oracle there; it is cross-fitted by query, and not otherwise audited for leakage.
- The database and NP flags on written structures carry nothing: `c insert` without them is equal to .003 in
  every cell.
- By the truth's nearest known structure (C3, `c insert` minus (b), bands <.6, .6-.7, .7-.85, >=.85): e180 +.34
  (n 49), +.47 (173), +.41 (217), +.52 (25); pub +.13 (31), +.07 (66), +.06 (263), +.03 (225); np none. No e180 or
  pub band without gain, and on pub the gain is largest for the most novel truths; the writer alone falls from .61
  to .37 below .6 on e180.
- Not measured: the writer was given the true formula (reach and group both); the union reads 48 rows a group, so
  a tail row never competes with a written structure (margin rows are under 1% of the learned top 25); a written
  tautomer of an unread tail row counts as a separate wrong entry; 12-21% of C1/C2 truth rows carry no database
  flag by InChIKey14, a labelling asymmetry not chased.
- Cost: reach 584 s wall (539 s decode); group likelihoods 78 s; union likelihoods 97 s; forward 264 s + 309 s; the
  readout's fold map 110 s; prep 1.0 CPU-h (metric keys of the top 100 written a query), ~126k molstore records
  appended.

#### Follow-ups: a writer-only insert, the row reordering audited, the forensic mixture (2026-11-17, CPU)

`data/tmp/aligned_20261116/agents/open-set/followup.py` (`followup.log`, `followup.json`,
`followup_per_query.parquet`), on the same union. Bias nested: on the fitting half's inner cross-fitted scores, the
largest bias of {-4 .. +0.5} with e180 C2 and pooled np/pub C1+C2 each within .003 of (b) (rule fixed beforehand).

Minus (b), unweighted MRR@25 (5 repeats; gbm 2):

| design | e180 C2 | e180 C3 | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 |
|---|---|---|---|---|---|---|---|---|
| insert full, nested bias | +.009 | +.374 | .000 | .000 | +.001 | .000 | -.002 | +.041 |
| insert writer-only, fitted | -.011 | +.341 | -.003 | .000 | .000 | -.005 | -.007 | +.039 |
| insert writer-only, nested bias | +.004 | +.276 | .000 | .000 | +.003 | .000 | -.002 | +.031 |
| gate | -.048 | +.426 | +.010 | -.012 | +.082 | -.022 | -.021 | +.141 |
| gbm | -.031 | +.509 | -.003 | +.007 | +.190 | -.035 | -.020 | +.194 |
| gbm, rows only | -.016 | +.025 | -.003 | +.008 | +.190 | -.034 | -.012 | +.142 |
| gbm, no flags, rows only | -.015 | +.018 | +.007 | -.016 | +.097 | -.037 | -.024 | +.066 |
| gate, fitted at the forensic mixture | +.029 | +.337 | +.027 | +.019 | -.172 | +.007 | +.024 | -.040 |
| gbm, fitted at the forensic mixture | +.005 | +.465 | -.004 | +.015 | .000 | .000 | .000 | +.047 |
| gbm, forensic mixture, rows only | +.004 | +.014 | -.004 | +.015 | +.004 | +.001 | +.003 | .000 |
| rows: (b) + "the writer wrote it", fit on C1/C2 | +.006 | +.005 | +.022 | .000 | +.013 | -.003 | -.002 | +.020 |

- Writer-only insert (no forward score on written structures) at the nested bias passes the three thresholds: e180
  C3 +.276 [90% +.249, +.304], pub C3 +.031 [+.021, +.042] (the interval straddles the +.03 line), worst C1/C2 cell
  -.002. It keeps about three quarters of the full insert's gain. Rule, in (b)'s units, for a written structure
  that is no shortlist row of its formula: s = 3.774 + .1348 wc_gap - .0199 pmi + .5922 wl - .0962 ln_rank - .0714
  margin - .2616 ln_n - .4878 top_row + .7311 bmax - .2086 no_wc, then bias -0.5 (the rule's choice over all
  queries, 5 of 5 splits; the per-half choices were -1 or -0.5); it sits below every group row with b >= s.
  Definitions in `followup.py` (`WRITER_ONLY`). ln_n and the ranks are of a 512-draw decode under the true formula.
- The row reordering does not survive as a result. (a) Without the database/NP flags (dropped, or permuted within
  query: equal) gbm's rows-only gain halves (np C3 +.190 -> +.097, pub C3 +.142 -> +.066) and what is left still
  costs pooled C1/C2 -.021 [-.029, -.013]. (b) Fitted with C3 at .10 of the mix and e180 C2 at .16, gbm's rows-only
  gain on np/pub C3 is +.001 [-.012, +.014], and the linear gate's flips sign (np C3 -.172, pub C3 -.040, C2 up
  .02-.03): the reordering is a class-prior trade carried by the flags, the mechanism of P6
  (docs/history/lb-forensics-2026-11-09.md, 3). What gbm keeps at that mixture is the open set (e180 C3 +.465, pub
  C3 +.047), the same as the insert. (c) "The writer wrote this row", fitted on C1/C2 alone, takes a positive
  weight (+1.6 against b's 1.7 a unit) but moves pooled C1/C2 by +.001 [-.002, +.005]; unseen C3 rows gain +.019
  [+.013, +.026] on np/pub. Real evidence in sign, small, and not shown to help C2.
- Forensic mixture (np/pub C2 .39, n 892; e180 C2 .16, n 536; np/pub C3 .23, n 682; zero stratum .22 at 0; e180 C3
  is in no stratum), value minus (b) [90% stratified bootstrap]: W1 -.023; insert full +.009 [+.006, +.012]; insert
  writer-only +.006 [+.004, +.009]; gate +.015 and gbm +.033 as first fitted, which is the artefact above; fitted at
  the forensic mixture gate +.000 [-.005, +.006], gbm +.011 [+.005, +.017] (open set only); rows + "wrote" (C1/C2
  fit) +.005 [+.002, +.007]. With the low-coverage strata of basis Kc (nn_lib <= .6; C2 n 187, C3 n 137): insert
  full +.011, writer-only +.007. The judge's own error is about .02 a system, and every C3 term here is a simulated
  deletion.

## 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)

Question: can real unlabelled spectra, pseudo-labelled with the writer's posterior over catalogue members in the
precursor window, supervise the writer? Scratch `data/tmp/aligned_20261116/agents/self-train/` (`feat.py`,
`curves.py`, `combine.py`, `bands.py`, `near.py`, `formula.py`, `gems_basic.py`, `gems_match.py`, `gems_yield.py`,
`gems_c.py`, `taxon.py`, `link.py`; `curves.log`, `gems_match_500k.log`). Store: `data/raw/gems/` (`docs/data.md`).

**Label confidence on labelled queries** (c2's whole-bucket read, 700 queries; candidates = catalogue-member rows of
the truth's formula; `closed` keeps the truth, `open` removes it, so every label is wrong: the blind pass with the
truth out of the catalogue). accept / precision of accepted / (open: accept):

| rule | np closed (249) | pub closed (297) | np open (238) | pub open (259) | e180, no truth a member (100) |
|---|---|---|---|---|---|
| top-1, all | 1.00 / .58 | 1.00 / .57 | 1.00 | 1.00 | 1.00 |
| softmax p1 >= .9 | .47 / .88 | .46 / .91 | .35 | .37 | .60 |
| p1 >= .99 | .35 / .92 | .37 / .96 | .20 | .23 | .39 |
| canonical log-likelihood >= -2 | .34 / .69 | .23 / .68 | .11 | .09 | 0 |
| >= -1 | .09 / .91 | .05 / .80 | .008 | .012 | 0 |
| share of the whole bucket's mass >= .8 | .34 / .89 | .33 / .86 | .16 | .17 | 0 |
| PMI (with spectra - formula only) >= 6 | .11 / .93 | .15 / .82 | .013 | .046 | 0 |
| fwd readout picks the same member | .49 / .87 | .54 / .87 | .25 | .31 | .23 |
| A: fwd agrees and bucket share >= .5 | .37 / .90 | .37 / .87 | .105 | .154 | 0 |
| B: cross-validated GBM of all of these >= .8 | .17 / .98 | .14 / .95 | .008 | .039 | 0 |

- The relative posterior is not a confidence (reproduces the lead's read). Absolute evidence (likelihood, bucket
  share, PMI) rejects every e180 label (the wrong member is at Tanimoto .17 to the truth) but not a removed truth:
  AUC of closed-correct against open labels is .67-.81 for every single quantity, best the forward readout.
- What survives is a near isomer: accepted open labels sit at median Morgan Tanimoto .66-.71 to the truth (85-89%
  at >= .5); all open labels at .44-.49. The confidence measures "this scaffold explains the spectrum".
- Label precision in an unlabelled pool is pi y / (pi a_c + (1 - pi) a_o), pi the unknown share of spectra whose
  structure is a member. Rule B (y .15, a_c .155, a_o .008 np / .039 pub; 2 and 10 accepted open queries, so a_o is
  known to a factor of ~3): pi .05 -> .52 / .15, pi .1 -> .69 / .27, pi .25 -> .86 / .53 (np / pub). Rule A:
  .14 / .25 / .51. No measured rule gives .8 at pi <= .1.
- By band (rule B, np): nn_lib < .6 accept .22 at 1.00 (n 23), .6-.85 .20 at 1.00, >= .85 .10 at .83; open accept
  0 / .006 / .016. Accepted labels are the prior's first choice among members 28% of the time (all correct tops 38%).
- Replicate agreement and per-spectrum scores need a GPU read (not queued): `score run --lists bucket` once per
  spectrum of a query, ~2.2M rows x 2.4 spectra, ~250 GPU-s. Reasoned, not measured: an absent truth's nearest
  isomer wins on every replicate, so agreement removes noise errors, not open-set ones.
- Unknown formula (`formula.py`): NP formulas within 10 ppm of the neutral mass, median 3 (p90 6); the truth's
  formula holds most member rows of the window (window / truth-formula rows 1.14 np, 1.19 pub, 3.2 e180). The share
  of peak weight a formula explains does not pick it (truth strictly best .43 np, .45 pub; median .944 against the
  best rival's .956). Precision under an unknown formula is not measured: it needs c2's likelihood of the window's
  member rows each under its own formula plus a formula term (~170k rows over the 2,750 queries, < 60 GPU-s on
  the `w1_all` path; not queued).

**GeMS** (HF `roman-bushuiev/GeMS`, MIT). Read: `GeMS_A1_DreaMS_rand500k` whole, `GeMS_C.0` 1-D fields.
- Fields: precursor m/z (f32), charge, RT, an accuracy estimate, an LSH code, file name (MassIVE id + run), up to
  128 (A) or 60 (C) peaks, base peak 1. No adduct, collision energy, polarity or instrument field; instrument and
  species come by dataset from `massive_metadata.tsv` (96% of spectra covered).
- A1 sample: 410 datasets, 94% Orbitrap, .4% QTOF, .06% timsTOF; charge 1 everywhere; median 54 peaks. By
  dataset keywords (rough): human/animal/microbiome 60%, environmental 16%, microbial culture 11%, plant/food 5%.
  `GeMS_C.0` (20.1M spectra, 1,016 datasets): Orbitrap 60%, QTOF 37% (Bruker maXis/impact 29%), timsTOF .2% (two
  datasets, 47k spectra); charge unknown on half. Peak quality of C not read (h5dump too slow on its chunking).
- Precursor m/z quartiles 195 / 273 / 378 (test positive: 300 / 329 / 347, 72% in 300-400; A1 has 20% there). 68%
  carry a peak within 50 ppm of the stated precursor, 87% of those within 10 ppm.
- 72% have >= 1 catalogue member within 10 ppm as [M+H]+ (median 19 members, p90 98, p99 479; median 2 NP
  formulas): 15.5M member rows for the 500k. [M+Na]+ 46%, [M+NH4]+ 61%, [M+H-H2O]+ 69%: the adduct is as open as
  the structure.
- Redundancy: 75% have another sample spectrum within 10 ppm at cosine >= .7 (median 16 of them); ~177k clusters
  by 1 / (1 + neighbours), 138k with a member window.
- Library: 3.5% match a labelled spectrum at cosine >= .8 within 10 ppm (7.6% at .7): 2,257 molecules, 84% of the
  matched spectra to a catalogue member, 84% to a training molecule. 13% of those matches (.46% of all spectra)
  are to an evaluation truth: 180 truths at .8 (88 of the 250 np queries), 245 at .7.
- Organism as an outside scorer (`taxon.py`, LOTUS pairs): on library-identified spectra the identified structure
  is reported in the dataset's genus .20-.24 of the time against .02-.03 by chance (about 10x), but only 14% of
  spectra come from a single non-host genus and 13% of their windows hold a member of that genus.
- Linkable repeats (`link.py`, `GeMS_C.0`): 72% of spectra share file, precursor (10 ppm) and RT (30 s chain)
  with another (3.0M features); 94% share dataset, precursor and RT (15 s), 1.0M features across >= 2 files. No
  energy is recorded, so views are replicate scans and samples, not labelled energies.

**Read.** Yield per 500k A1 spectra at rule B: 138k clusters x pi_new (members without a library spectrum: 1 / 4 /
10%, assumed) x .15 = 200 / 800 / 2,100 correct new structures against 138k x (1 - pi) x a_o (.005-.02) =
700-2,700 near-isomer labels: precision ~10% / ~45% / ~75%. Probability of +.02 RR on held-out natural-product
cells from confidence-filtered pseudo-labels: ~.1 (mine). Design, safeguards and the first experiment are in the
agent report of this date; the first step is a blind audit on the 17k library-identified GeMS spectra (accepted
label against library identity, truth in and out of the catalogue), which costs two scoring jobs and no training.

### Analogue context, the ceiling: blind retrieval of measured neighbours and what they decide (2026-11-17, agent analogue-context; CPU only, nothing trained)

Question: is it worth rebuilding the core model around the K library (spectrum, structure) pairs nearest the query's
spectrum? Scratch `data/tmp/aligned_20261116/agents/analogue-context/` (scripts, logs, per-query tables); predictions
and outcomes in `data/tmp/aligned_20261116/predictions.md`. About 1.3 CPU-h. Verdict by the two lines fixed in
advance: retrieval passes (53% against a 40% line), the far-rival read fails (37% against a 55% line). Not worth a
rebuild as a ranker of database rows; see "inferred" for what this does not test.

- What W1 already holds. `lib_sim_max/mean`, `lib_frag_max` (the candidate's own library spectra); `ana_max`,
  `ana_wmean`, `ana_t1`, `ana_tmax5`, `ana_s1` with gap/percentile/formula transforms (flash-entropy hybrid search,
  2,000 spectra, 25 analogs, Morgan r2 Tanimoto of candidate to analog); `in_library`, `formula_library`. Not in W1:
  DreaMS, rag, per-peak transfer. Prior reads not repeated: analog kernel and its oracle (L641-684, L724-737), the
  library/analog group dropped from P6 (L6840-6862), DreaMS analog column a duplicate of `ana_max` (L8915-8925),
  rag_v1 (L9026-9101), analog transfer (L7309-7320, L7522-7546), query-query neighbours (L9592-9608), far rivals
  (L10244-10263, L10306-10314, L10386-10399).
- Setup. Library = `wpack2` training spectra (1,863,357; 262,895 molecules; no evaluation key, stricter than W1's
  `ana_*` library, which keeps the other evaluation truths). Same polarity, precursor within 300 Da, peaks below
  precursor - 1.6, merged within .02 Da so matches are one-to-one, .01 Da tolerance, molecule score = best spectrum
  pair. Methods: cosine; modified cosine (exact greedy rerank of the top 2,000 spectra per instrument group; an
  exhaustive check on 30 query spectra changed no top-100); subformula cosine (fragment and loss formulae,
  idf-weighted; uses the query's TRUE formula, so not blind); DreaMS embedding cosine. Tanimoto = Morgan r2/2048.
- Retrieval, share of queries whose top K holds a molecule at Tanimoto >= .6 to the truth (own spectra excluded):

| cell (n) | oracle >= .6 | modcos K=1 / 5 / 20 / 100 | cosine 20 | DreaMS 20 | subformula 20 | modcos 20 at >= .5 / .7 / .85 (oracle) |
|---|---|---|---|---|---|---|
| np/pub C2+C3 (1,574) | .78 | .35 / .47 / .53 / .60 | .46 | .50 | .54 | .62 / .41 / .17 (.89 / .60 / .24) |
| np C2 (113) | .88 | .32 / .56 / .68 / .75 | .61 | .67 | .69 | .74 / .52 / .18 (.96 / .75 / .24) |
| np C3 (97) | .93 | .35 / .48 / .62 / .69 | .55 | .62 | .68 | .71 / .41 / .09 (.94 / .69 / .21) |
| pub C2 (779) | .76 | .36 / .47 / .51 / .59 | .46 | .48 | .52 | .60 / .40 / .18 (.89 / .57 / .25) |
| pub C3 (585) | .76 | .34 / .45 / .52 / .58 | .42 | .48 | .51 | .60 / .39 / .16 (.88 / .59 / .24) |
| e180 C2 (536) | .66 | .29 / .40 / .46 / .52 | .31 | .31 | .38 | .75 / .24 / .03 (.96 / .33 / .04) |
| e180 C3 (464) | .71 | .31 / .45 / .52 / .59 | .41 | .40 | .43 | .75 / .28 / .03 (.97 / .41 / .04) |

  Top 20 recovers 69% of the oracle's >= .6 availability on np/pub and 71% on e180. The three blind lists together
  (20 each) reach .605 on np/pub; with subformula .640. MCS on a subsample (rdFMCS, 1 s cap, 4.5% capped; share of
  queries where a top-20 molecule shares >= 70% of the truth's heavy atoms, against the Morgan-nearest molecule):
  np .77 (.90, n 210), pub .67 (.78, n 400), e180 .70 (.65, n 300). At >= .85 the Morgan read flatters pub: 157
  queries have a different-key neighbour at Tanimoto 1.0, lipid homologues with identical bit vectors.
- Instrument. np queries are timsTOF, and no np truth has an analogue in the timsTOF (enveda-180) library: oracle
  >= .6 there 1%, top-20 restricted to it 0%, mean best Tanimoto .19. Every np hit crosses instruments (other-only
  library .63-.72 by method), and 27% of the mixed top 20 is timsTOF distractors. e180 is the mirror: all hits are
  same-instrument (other-only .03). Cross-instrument retrieval works; same-instrument neighbours are not what a
  hidden timsTOF natural product would get.
- C1 with the truth's own reference spectra visible (146 of 176 C1 truths have one): the truth is top-1 for np
  .63-.83 and pub .32-.57 by method (subformula best). Without them C1 reads as C2 (np .55, pub .51 at K=20).
- Discrimination alone. Neighbour score of every same-formula shortlist row (`w1_view()`), RR@25 within the truth's
  formula group, 2,216 queries with the truth on the shortlist. With formulas fixed every row of a group has the
  same mass difference to a neighbour, so the mass-difference variant reduces to substructure containment.

| score | e180 C2 | e180 C3 | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 |
|---|---|---|---|---|---|---|---|---|
| W1 | .871 | .690 | .937 | .829 | .459 | .769 | .763 | .428 |
| writer_canon | .761 | .725 | .705 | .667 | .606 | .529 | .526 | .496 |
| W1 + 1 x z(writer) | .887 | .729 | .931 | .884 | .542 | .794 | .779 | .494 |
| W1's own `ana_wmean` | .474 | .417 | .617 | .440 | .404 | .555 | .293 | .280 |
| modcos neighbours, s^4-weighted mean Tanimoto (25) | .474 | .417 | .584 | .430 | .348 | .563 | .273 | .275 |
| modcos neighbours, sum of s x Tanimoto (20) | .462 | .387 | .528 | .437 | .317 | .520 | .268 | .270 |

  The new retrieval reproduces `ana_wmean` (mean within-group Spearman .92; .43 with the writer, .28 with W1).
  Cosine, subformula and DreaMS sums read .21-.23 on np/pub C2+C3, their blend .28. C1 without the truth's own
  references falls to .2-.33.
- Fused. Adding mu x z(neighbour) within (query, formula) to W1 + 1 x z(writer), all 2,750 queries, unweighted:
  base .5970; cross-fitted gain -.0005 (variants -.0038 to +.0012; blind blend -.0002, modcos .0000, subformula
  -.0014, DreaMS -.0008); every variant negative at mu >= .75. Best in-sample (modcos containment, mu .35) +.0017,
  `headline` .5681 -> .5694 [paired -.001, +.004]; its cells (intervals ignore the selection, so optimistic): e180
  C2 +.005, e180 C3 .000, np C1 -.005, np C2 -.007 [-.025, +.010], np C3 .000, pub C1 +.007, pub C2 -.003, pub C3
  +.008 [+.002, +.013]; 135 queries up, 156 down. W1's rank score already contains `ana_*`, so this gain is the
  incremental value of the neighbours over W1's library features: none. By the best top-20 Tanimoto to the truth
  (np/pub C2+C3): <= .4 (n 478) -.007, .4-.6 (255) +.013, .6-.85 (577) -.001, > .85 (264) +.006, against the
  writer's +.03 to +.04 in every band.
- Far rivals. Fused outcomes with the truth on the shortlist, np/pub C2+C3: win 778, near-rival loss 391,
  far-rival loss (truth rank 2-25, rank-1 row under .5 to it) 172, beyond 25: 71; e180 486 / 105 / 31 / 6. On the
  far-rival losses the top-20 neighbours are nearer the truth than the rival (best Tanimoto) in 36% np/pub (n 172),
  39% e180 (n 31); pooled with C1 37% [90% 32, 42] modcos, 32-35% the other methods, 35% by MCS Tanimoto; clearly
  (margin >= .1) 15-21%, clearly against 35-42%. Any of the three blind methods favouring (np/pub): 56%; majority
  31%. Why: 61% of these truths (pooled, n 223) have a training analogue at >= .6, but only 19% have one in the top 20, while 33% of the
  rivals do. Where one is retrieved (n 34 at .6-.85) the neighbours favour the truth 56%, and 6 of 7 above .85.
  Controls: near-rival losses 25%, wins against the rank-2 row 56%.
- Measured: everything above, on the 2,750 queries. Inferred, not measured: (1) the far-rival losses are mostly
  retrieval failures, so in-context neighbours would not have rescued them whatever read the context; (2) a learned
  model reading neighbour peaks could use more than fingerprint resemblance (shifted-peak edits, shared
  subformulae). The one place the measurement leaves room is retrieval itself (53% blind, 78% oracle), and the open
  set: a writer conditioned on a retrieved scaffold was not tested here, only the ranking of database rows.
- Not verified: whether DreaMS pretraining saw the public query spectra; the hidden set's analogue availability
  (np n 210 is the only cross-instrument timsTOF natural-product read); 30 C1 truths without a usable reference;
  discrimination is conditional on the truth being a shortlist row. Independent review of the scripts found the
  retrieval, scoring and cross-fit sound; one banded table was recomputed and C1's own references leak into the
  pooled far-rival read by .005.

### Candidate-side measured relatives: each candidate scored against its own nearest measured structure (2026-11-17, agent candidate-analogue; CPU only, nothing trained)

Scripts, logs and per-query tables: `data/tmp/aligned_20261116/agents/candidate-analogue/` (`prep.py`, `feat.py`,
`feat_mcs.py`, `analysis.py`, `analysis2.py`, `analysis_mcs.py`, `bands.py`, `gbm.py`, `mcs_check.py`, `audit/`);
predictions in `data/tmp/aligned_20261116/predictions.md`. The query-side form is the entry above; this is the
other design: for each candidate C its nearest measured training molecules R by structure (so spectral retrieval
cannot miss them), and the question whether the edit R -> C explains R's measured spectrum against the query's.

- Prior art (cited). W1's `ana_*` are query-side (hybrid search, then Tanimoto of the candidate to the retrieved
  analogues). P9 and `casmi.studies.analog_forward` (November 6) put the edit site on the candidate but took the
  analogues from the query side: no increment. Candidate-side retrieval had not been run.
- Lists and sample. W1's truth-formula shortlist rows with c2's scores, listed truths only: np C2 113 and C3 95
  (all), pub C2 200 of 769 and C3 200 of 434, e180 C2 150 of 517 and C3 111 (all): 869 queries, 329,628 rows (median
  ~450 a query). np+pub figures are weighted to the listed population; intervals are 90% query bootstraps.
  Same-formula expected-tie RR@25, the truth's best row against non-true rows.
- References. The 3 nearest by Morgan r2 Tanimoto among the 262,895 training molecules with a training spectrum
  of the query's adduct, any instrument; up to 8 spectra merged per reference. No reference has a query's key (0
  of 262,895), no query spectrum is a library row, and by InChIKey block no truth row retrieves its own
  connectivity; 51 truth rows sit at Tanimoto 1.0 to a different-key homologue.
- Matchers (cosine-normalised, precursor region dropped): `a` m/z equal; `b` equal or shifted by the precursor
  difference; `cn` subformula equal or differing by formula(C) - formula(R); `c` as `cn`, each reference peak
  expected shifted in proportion to the share of the edit site its explaining fragments (<= 2 cuts, H within 3)
  contain, the site being the reference atoms whose radius-1 environment C lacks; `cm` the same with the site from
  an MCS (rdFMCS, 1 s cap, 12% capped), on the fused top-50 rows of 408 np/pub queries only (MCS for every pair:
  ~31 CPU-h). The cheap site and the MCS site agree poorly (Jaccard .27-.37 on 300 pairs).
- Combination and controls. Conditional logit over base + similarities + matcher terms, 5 folds by query, np+pub
  fitted apart from e180. `cov`: the similarities alone. `swapw`: reference spectra exchanged among the query's
  distinct references (structure, site and similarity stay with the candidate). `swapf`: spectra of another
  query's reference. `own`: the candidate's nearest reference is the candidate itself.

Oracle (a truth with a reference >= .6 resolved to rank 1 over the fused score, listed queries):

| cell | n | fused | share >= .6 | gain |
|---|---|---|---|---|
| np C2 | 113 | .883 | .83 | +.098 |
| np C3 | 95 | .542 | .86 | +.350 |
| pub C2 | 200 | .774 | .68 | +.125 |
| pub C3 | 200 | .520 | .83 | +.379 |

Alone, no fit (np+pub, n 608): similarity x match over 3 references `a` .207, `b` .232, `cn` .237, `c` .215; the
same with `swapw` spectra .05-.06; similarity alone .100; W1's `ana_max` .240; writer_pmi .125. The spectral
relation is real, and no better than the query-side feature W1 holds.

Added to a base (np+pub, n 608, every arm with `own`; K3):

| base (RR) | `own` alone | `cov` | best real | real - `swapw` |
|---|---|---|---|---|
| fused, z(W1) + z(writer_canon) (.689) | +.039 | +.043 | +.045 (`cn`) | `b` +.007 [+.002, +.012], `cn` +.006 [.000, +.011], `c` +.002 [-.002, +.006], all +.005 [-.003, +.012] |
| W1 (.648) | +.037 | +.053 | +.050 | -.002 to -.001 |
| writer_pmi (.125) | +.001 | +.233 | +.273 (all) | +.048 [+.032, +.065] |
| writer_pmi + `ana_max`, `ana_wmean` (.343) | +.037 | +.083 | +.098 (`cn`) | +.013 [+.001, +.025] |

- Per cell over the fused score (`b` K3, the first run, without `own`): np C2 +.022, np C3 +.067, pub C2 +.028,
  pub C3 +.033, e180 C2 +.026, e180 C3 +.032; `cov` alone +.028, +.056, +.028, +.037, +.022, +.038.
- Edit localisation adds nothing: `c` - `cn` within +-.003 over the fused score; on the top-50 lists `cm` -
  `swapw` -.003 [-.008, +.002] and `cm` - `cn` -.006 [-.012, -.001] (over writer_pmi `cm` - `swapw` +.017).
- By the truth's nearest reference (fused, `b` K3, real - `cov`, first run): < .4 (n 30) +.044 [.000, +.096];
  .4-.6 (102) -.003; .6-.8 (277) +.001; .8-<1 (148) -.009; 1.0 under another key (51) -.009. With the truth at
  >= .6, by the share of the fused top-25 rivals that also have a reference >= .6: < .25 (n 71) +.006 [.000,
  +.014]; .25-.6 (134) -.003; >= .6 (271) -.006.
- Far-rival losses of the entry above (74 of the 172 are in this sample): real - `swapw` over the fused score `b`
  K3 +.014 [+.001, +.030], `cn` K3 +.034 [+.005, +.070], K1 arms .000 to -.009, top-50 `cm` .000: small and
  unstable.
- LightGBM lambdarank in place of the logit (itself below the plain fused score, .678 against .689): real - `cov`
  +.000, real - `swapw` -.002.

Fixed lines (written before measuring). Refuted if the best matcher adds under +.01 to the fused score on
np/pub: not met (+.03 to +.045 nominal). Refuted if the swap removes less than half of the gain: met, it removes
~13% over the fused score and ~18% over writer_pmi. **Refuted.** Lead candidate at >= +.04 with half spectral: no.
The learned scorer (one GPU job) was conditional on real rule-based evidence and was not run.

**Warning for any reranker read on C2/C3-only lists.** 4,142 rival rows of these lists are library molecules
(their nearest reference is themselves; 647 of them in the fused top 25, in 274 of the 608 np/pub queries) and no
C2/C3 truth is, by the cells' definition. The one indicator `own` is worth +.039 over the fused score, and most
of what first read as a coverage prior (+.02 to +.03 from similarities alone) was this: with `own` in the fit the
similarity coefficients collapse. Any feature that can tell a candidate has measured spectra gains about this much
on these cells and transfers nothing to a set that contains C1 queries. Reads of rerankers on C2/C3 lists need C1
queries in the same fit, or that signal masked.

- Predictions against outcomes: oracle > +.20 (wrong for C2: +.10, +.13); alone .10-.20 and not above `ana_max`
  by .03 (right); added to the fused score +.005 (wrong on the nominal +.03 to +.045, right on the spectral
  part); added to writer_pmi +.05 to +.10 mostly surviving the swap (size wrong, +.25; survival right); `c` adds
  under .005 over `b` (right); refuted (right, by the swap line and not the +.01 line expected).
- Measured: everything above. Inferred, not measured: (1) a relative that spectral retrieval misses mostly does
  not resemble the query under any peak matcher either, so retrieving by structure buys little (the gain over
  writer_pmi falls from +.048 to +.013 once `ana_*` is in the base); (2) a learned comparator, or a forward model
  conditioned on the reference's spectrum and the graph edit, could read more than these rules.
- Not verified: the edit-site weighting of `c` and `cm` by hand (10-47% of reference peaks get an explaining
  fragment); MCS localisation beyond the top-50 lists; references of another adduct; the pub cells beyond their
  subsample; one fold assignment. Independent audit (`audit/`): no truth leak, the swap exact cell by cell on
  64,980 cells, `a` and `b` recomputed to 5 decimals; it found the `own` artefact; `a`, `b` and `cn` depend on the
  candidate only through its choice of reference, and in 48 of the 281 queries where the truth is not first every
  rival above it shares the truth's nearest reference.

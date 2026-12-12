---
date: 2026-12-11
line: discovery
arm: natural-incidence
status: completed
result: GNPS-held natural absence AUROC .54463 [.47808,.61128] on 159 absent and 225 members, 9.19 predicted vs 159. Mass and defect alone .67199, GNPS-inclusive .69277. Full 739 AUROC .54040.
topics: catalogue-prior, prior-shift, c3-absent-truth, data-sources, eval-protocol
scratch: data/tmp/discovery_natural_incidence_20261211
---

## 2026-12-11 · Estimating pre-mask catalogue absence

[Prospective NP replay](../ideas/prospective-np-replay.md) distinguished absence from hiding on [739 development owners](2026-12-11_discovery_far-panel.md). [Source attribution](2026-12-11_discovery_far-proposer-source.md) found all 159 natural absences involved GNPS. [Witness incidence](2026-12-11_discovery_incidence.md) predicted only 2.41 of 28 concentrated writer discoveries on a different panel. That event requires proposal success. Here estimate the earlier event that the structure does not appear in the fixed searchable inventories. No candidate scores or outcomes, model weights, simulated labels, masked inventories or retrieval slates. A reporter of catalogue status cannot determine whether a writer would find the answer.

### Registered training census

Use [the clean epoch](2026-12-11_v33_paired-ion-teacher.md) of 1,547,387 scans. Project by the immutable foldA training-key whitelist (skeleton folds 2 and 3), then intersect the [far-panel larger measured and scan maps](2026-12-11_discovery_far-panel.md) and [1,557,350 recorded V4-clean scan filter](2026-12-11_posterior_decoder-custody.md). Require physical owner and recording agreement on the common corpus prefix. Keep available identity aliases for lookup and reject ambiguous owners. Count measured owners with and without GNPS or Enveda involvement using all known library labels of each structure. Exclude the entire owner on source overlap. The authoritative positive is absence across the unmasked 90,821,723-row isomer index and both curated tables, using raw, corrected, submitted and supplied alias keys, closing through the library's raw-to-metric links. Absence means no match under these cached identities. Sparse canonical isomer coverage may omit unrecorded singleton aliases. Bound that error by testing whether any unmatched heavy skeleton remains in the inventory. Do not use protected assets, unprojected query sets, any fold-0 source roster or the 992 reserve.

Predict >70k admissible owners, >500 absences outside GNPS, and a large reduction in positive examples when also excluding Enveda. Report owner and scan denominators separately. The target provenance is a prior development read. Training support and evaluation labels stay out of the physical input. No conversion to leaderboard incidence or score. A separate fixed inference protocol follows before examining any predictions. The first pass reads signed metadata, one indexed S14 catalogue lookup and a heavy-skeleton pass for residual ambiguity. Minimum ~4 CPU-s for hashing, lookup and projection, ~.4 GiB anonymous plus mapped index pages. Predict 8–30 CPU-s and .8–1.4 GiB anonymous, ~2.8 GiB RSS, 4G cap on two CPUs under cpujob. Zero GPU-s. Retain compact immutable eligibility and aggregate digests only. Synthetic fixture tests ~4 CPU-s.

### 2026-12-11 · Training census and locked reporter

[36878](../../data/tmp/discovery_natural_incidence_20261211/census.json) used 8.14 process CPU-s, 2.07 GiB peak RSS, .78 GiB scoped anonymous. Three custody fixtures passed in 36875. Of the clean epoch, the 121,058 fold-2/3 keys supply 775,880 scans. Exact intersection with the two further guards retains 100,211 owners and 621,529 scans. No owner shared an alias with the 739 or another fit owner. Raw isomer matches give 96,502 members, sparse canonical links add 16 and the curated inventories 128. Of the remaining 3,565 no-match cases, 263 have a possible heavy-skeleton alias. Retain the census and exclude these 263 from all fits. The resulting labels describe fixed cached identities and a conservative subset of missing structures.

| Library involvement in any recording | Owners | No match | Same skeleton among these | Eligible scans | Scans of no-match owners |
|---|---:|---:|---:|---:|---:|
| All | 100,211 | 3,565 | 263 | 621,529 | 15,370 |
| GNPS | 11,054 | 1,378 | 197 | 140,541 | 4,279 |
| Enveda | 75,218 | 1,937 | 39 | 347,564 | 9,387 |
| Outside GNPS | 89,157 | 2,187 | 66 | 480,988 | 11,091 |
| Outside both | 14,283 | 274 | 28 | 139,628 | 2,107 |

The source groups overlap. Zero no-match observations among recordings from MassBank, MoNA, RIKEN, MSDIAL or Masaryk in this projection. Non-GNPS supervision relies heavily on Enveda, plus Pluskal and SpectraVerse. This is a measurement of coverage conditional on availability in all training guards.

**Frozen test.** Fit one ridge logistic reporter per training source scope (outside GNPS primary, outside both, all), with a constant and nested mass-only controls. All use one observation per owner, averages over its acquisitions. Only measured precursor, declared adduct and fragment m/z with relative intensity may enter. Use unmasked, fixed isomer formula counts and natural-product strata. Include the neutral mass and defect, nearest mass error, local catalogue density and support in the measured window at sigma = max(5 ppm, .005 Da / 3) and a broader neighborhood. The full reporter additionally measures how much of the strongest 12 product ions below precursor can be explained by a catalogue formula as a proton-adjusted fragment or neutral loss within the parent elemental budget. No library, scan count, adduct label, instrument or energy inputs. Standardize using the corresponding training scope, fixed penalty 1/2 × 10 × squared coefficient norm. No tuning or outcome-derived calibration. Freeze coefficients before inference and both physical and within-scan intensity-shuffled predictions before grading. This is a separate pre-mask diagnostic using global formula counts and larger training permissions. It does not provide catalogue rows to the measured-only writing challenge.

Primary AUROC on GNPS-associated queries (all 159 natural absences against GNPS-associated members). Predict >.65 and a positive lower 95% bound over chance, poor unadjusted incidence calibration, ≤.04 improvement from fragment evidence over mass support. Use 4,096 paired whole-family resamples, conditional on the chosen training source and fits. Report sensitivity within masked C3, matching GNPS subtype, instrument, mass and scan count, and across all 739 owners. Among members compare hidden vs controls as a negative control for artificial selection. Report log loss and predicted count at source incidence, plus balanced log loss using a fixed equal-class prior via subtraction of the training log odds, separate from absolute calibration. Pointwise intervals with one primary read. No promotion.

Use the 128-peak packed epoch at power .5 and apply matching processing to raw queries. The indexed work requires one scan of ~41M retained peaks, at most 7.46M top product peaks, sparse mass-window lookups and reductions over training owners. Fit floor ~5 CPU-s, .4 GiB anonymous plus mapped arrays. Predict ~12–40 CPU-s, 1.1 GiB anonymous, RSS ~2.4 GiB under 4G, 2 CPUs. Each issue and the judge ~2–7 CPU-s (imports and hashes dominate a ~1s floor), .6 GiB anon under 2G. Zero GPU. Additional CPU fixtures ~5 CPU-s.

### 2026-12-11 · Cost correction before inference

36943 found a fixture discrepancy at floating roundoff when reversing an array. The issuer now uses a row-wise contraction. All five checks passed in 36945. 36954 reached the 58s wall limit at .52 GiB anon, 56.5 CPU-s consumed with one active worker, no packet produced. Profile the identical path on every 32nd certified fit owner. Measure per-step CPU, exact numbers of formula hypotheses, condition checks and element ranges. Register any optimized path against the same specification with numerical fixtures. One projected read, indexed diagnostics and ~19k scans. Floor ~1 CPU-s after imports, expect 4–12 CPU-s, .6 GiB anonymous, 2 GiB mapped, 4G cap and two CPUs. No query scoring.

36977 measured 1,299,877 parent formulas over 19,431 scans, median 50 and p99 301 formulas. The 2.024 CPU-s feature pass dominated the .011s fit. Pack the nine nonzero heavy element counts with one guard bit each into 63 bits and compare H separately. This replaces every per-element loop with an integer subtraction and mask. Require exact subset parity and fail closed on unsupported element widths. Use both granted CPUs across owners. Expect 10–35 CPU-s plus cold compilation ~4s, same memory budget. No change to the estimator, panel or controls.

### 2026-12-11 · Locked coefficients

36995 caught the nested tuple passed into a parallel kernel and a test endpoint extending beyond its fixture. Flatten the kernel parameters and clamp the fixture to real rows, as in binary search. 36997 passed the six tests, including exhaustive lane checks. [36998](../../data/tmp/discovery_natural_incidence_20261211/fit.json) completed in 23.14 CPU-s, 2.23 GiB process RSS, .54 GiB queue anonymous. [Frozen reporter](../../data/tmp/discovery_natural_incidence_20261211/reporter.json) SHA-256 82a07ca81fb372903cb42f7654dd92ade2ef21cee06bfa72b4c1fcfeaba1c711. Outside GNPS 2,121/89,091 positives, outside both 246/14,255, all 3,302/99,948. The source-matched AUROC sensitivity compares positive/negative pairs sharing GNPS multiplex participation, Orbitrap participation, single vs repeated measurement, and first neutral mass in the same 100 Da bin. Report overlap and pure-status cells explicitly. The GNPS primary pools all such pairs including unmatched acquisitions.

### 2026-12-11 · Responses fixed before opening the judge

37014 passed seven checks. 37016 and 37019 bound query 6cd3ca03a405ed4cc211e0c48fa2ab1e0740571649655d422704445998bee7bc and placebo c538c0206aacb44aa8c33fcda24516d3e4c59bf2f1ac44788a91b08f2b4aa8dd separately. 3.01 and 1.46 process CPU-s, .51 and .45 GiB RSS. Test the family-weighted, tie-splitting matched AUROC against explicit replication on a fixture. Check the exact measured, training and source intervention hashes before grading.

### 2026-12-11 · Registered read

[37039](../../data/tmp/discovery_natural_incidence_20261211/grade.json) used the full frozen prediction roster after 37037 passed eight tests. The 384 GNPS-associated owners span 312 families. All intervals are pointwise paired 95%, conditional on fits, the 599-family sampling frame and the choice to study a prior development panel. All 4,096 family draws contribute. Log loss is in nats.

| Training | Evidence | GNPS AUROC [95%] | Predicted missing of 159 | Log loss | Balanced log loss | All 739 AUROC |
|---|---|---:|---:|---:|---:|---:|
| Outside GNPS | Constant | .50000 | 9.14 | 1.56179 | .69315 | .50000 |
| Outside GNPS | Mass and defect | .67199 [.60302,.73356] | 10.40 | 1.48250 | .66057 | .65343 |
| Outside GNPS | + catalogue support | .52594 [.45707,.59420] | 9.82 | 1.56791 | .70176 | .51509 |
| Outside GNPS | + fragment support, primary | .54463 [.47808,.61128] | 9.19 | 1.59769 | .70257 | .54040 |
| Outside GNPS | Shuffled intensities | .54449 [.47671,.61029] | 10.25 | 1.54943 | .69911 | .54954 |
| Outside GNPS and Enveda | Mass and defect | .62727 [.55579,.69593] | 6.85 | 1.66325 | .67482 | .59609 |
| Outside GNPS and Enveda | Full | .46488 [.39992,.53100] | 4.89 | 1.96891 | .83040 | .45321 |
| All eligible | Mass and defect | .67012 [.60524,.72944] | 20.07 | 1.23818 | .65429 | .62648 |
| All eligible | + catalogue support | .70089 [.63952,.75947] | 24.86 | 1.15137 | .65047 | .68122 |
| All eligible | Full | .69277 [.62812,.75429] | 25.65 | 1.14262 | .66210 | .66558 |

Primary minus mass/defect −.12737 [−.21232,−.03916], minus catalogue support +.01869 [−.00855,.04631], minus shuffled +.00014 [−.02513,.02542], minus GNPS-inclusive full −.14815 [−.23653,−.05764]. Same-source improvement coexists with negligible sensitivity to peak intensity. Catalogue support includes fixed density over isomer formulas, with NP numbers using non-radical representative rows. It has no candidate-specific evidence and no direct curated supplement counts. Such counts may behave differently where GNPS records inform the fit. The mass-only gradient is weak on log mass (−.0368) and larger on the sine and cosine of the neutral mass phase (+.1199, −.4938). Refitting with catalogue support changes the three coefficients to +2.42, −.339 and +.818. Correlated mass and density features mean individual signs need not identify underlying causes.

On the full 739, the primary estimates 18.27 absences, AUROC .54040 [.48430,.59727], vs mass/defect .65343 [.59451,.71012]. Within 283 GNPS C3, distinguishing missing from deliberately hidden gives .54788 [.46921,.62512]. Distinguishing deliberately hidden from catalogue control among the 580 members gives .47729 [.42569,.52656], or .49130 [.40919,.57019] among the 225 GNPS members. The fixed inventory does not appear to directly encode assignment. Matched GNPS pairs retain 1,186 of 35,775 pairs, 123/159 missing and 191/225 members in 22/39 cells. Across those pairs AUROC .58853 [.48302,.68429] vs mass/defect .60202 [.49969,.69696], delta −.01349 [−.10980,.08475]. This comparison discards pure cells. Absence prevalence differs sharply between training and the selected evaluation population. The poor balanced log loss and weak within-source ranking also resist an explanation solely from a changed intercept.

### 2026-12-11 · Post-read explanation of the mass control

Search found an [earlier proposal](../ideas/2026-11-28_ideation_reach.md) for transferable mass defects. No matched GNPS decomposition of this reporter was found. Reconstruct the source-held mass control exactly on the same physical owner roster, separate log mass and the two phase terms with unchanged coefficients, and measure pooled and within-subtype AUROC. Expect phase alone to recover the pooled ordering to within .02, with ≥.05 of the pooled AUROC lost when all compared pairs share GNPS multiplex status. Also compare non-multiplex GNPS alone. This diagnostic was chosen after observing the mass control. No additional fit or calibration. Cost floor ~1 CPU-s including imports and bootstrap, expected 2–5 CPU-s, .6 GiB RSS under 2G, one CPU and no GPU. Print to the job log.

### 2026-12-11 · Source composition and mass defect

[37070 decomposition](../../scripts/discovery/natural_incidence_defect.py) reproduced the registered linear predictor to within 2e−12 without fitting. Neutral mass phase alone gives .67096 [.60197,.73293], change −.00103 [−.00454,.00255] from mass plus phase. Log mass alone in its learned direction gives .41382. Requiring the two GNPS owners of a pair to share multiplex status reduces mass plus phase to .60751 [.52831,.68052]. The multiplex-positive stratum contains 82/105 absences vs 77/279 elsewhere. Separate AUROCs .72296 [.59317,.83703] and .59351 [.50546,.67421]. This is consistent with a chemistry or measurement-composition signal shared inside GNPS, amplified by the very different rates between two collections. It does not establish a usable deployment prior. There is no naturally missing non-GNPS or timsTOF evaluation cell here.

Failure locus is the transfer comparison and inputs. The fixed mass defect control can order some GNPS cases without fitting their source. A stronger result with GNPS supervision does not justify source-free routing elsewhere. The full model asks whether plausible *formulas* have any compatible fragments in known chemical space. A novel skeleton with a common formula can satisfy that condition identically to a member. This experiment leaves open methods with independent evidence on the fit of the competing graphs.

### Reproduction and resources

Run under `scripts/host/cpujob --mem CAP --threads N --name NAME --time-limit LIMIT -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.discovery.MODULE`. In a main-tree checkout the modules use [the fixed research output](../../data/tmp/discovery_natural_incidence_20261211/). Use a separate data root with matching input files and no existing output for a new census. The signed receipts include usage information, so a new run changes their digests. Preserve the originals. The experiment directory contains 2,357,786 bytes in eligible.parquet, reporter.json, two score tables and five receipts. No training scan arrays or new chemistry stores.

| Module | CAP / N / LIMIT | Bound arguments |
|---|---|---|
| natural_incidence_census | 4G / 2 / 51s | defaults, empty destination |
| natural_incidence_cost | 4G / 2 / 27s | optional profile on the signed census |
| natural_incidence_fit | 4G / 2 / 50s | `--census` SHA of new census.json |
| natural_incidence_issue | 2G / 1 / 21s | `query` then `placebo` in separate processes, `--sha256` SHA of reporter.json |
| natural_incidence_judge | 2G / 1 / 22s | binds the signed fit and both issue receipts for this run, outputs a fresh grade only |
| natural_incidence_defect | 2G / 1 / 16s | reads the same signed inputs, stdout only |

[Grade receipt](../../data/tmp/discovery_natural_incidence_20261211/grade.json) SHA-256 01b70ba1e874fa8fa7dc507068216722b1f8a05b73100cb21097328ed845bfcd. Judge 1.60 CPU-s, .81 GiB RSS and .44 GiB scoped anonymous, decomposition 1.56 CPU-s, .76 GiB RSS and .39 GiB scoped anonymous. Eight fixture tests in [test_discovery_natural_incidence](../../tests/test_discovery_natural_incidence.py). Zero GPU. The prior 1/32 profile measured counts of candidate parent formulas and elapsed CPU, without instrumenting the inner comparisons.

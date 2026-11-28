---
date: 2026-11-27
line: specworld
arm: substructure-v2
status: completed
result: V1 depth-128 union reaches .89803 W1 and .86573 disjoint. V2 passes fixed-right rho .12946 but misses archive perm .11346. Projected W1 disjoint R@128 .63730 vs .68512 for v2 formula odds. Four epochs in 174.7 s, 36.9% attributed GPU busy.
topics: architecture, training-recipe, shortcut-leakage, retrieval-recall, analogs
code: scripts/specworld/pack_substructure_v2.py, scripts/specworld/train_substructure_v2.py, scripts/specworld/evaluate_substructure_v2.py
scratch: data/tmp/specworld_substructure_v2_20261127/
---

## 2026-11-27 · Complementarity and signed v2 design

The [v1 frozen query tape](../../data/tmp/specworld_substructure_20261127/eval/queries.parquet) records both legacy Stage-1 membership and the posterior top-128 credit. At cutoff ties the fractional posterior credits all occur where legacy already retained the truth. Union reach of the two depth-128 lists is exactly 2,457/2,736 (.89803) W1, 1,483/1,713 (.86573) W1 donor-disjoint, 486/500 (.97200) NP500 and 143/154 (.92857) H1. The posterior adds 363, 300, 6 and 17 truths respectively. These sets can include up to 256 identities and the read says nothing about a reranker truncated back to 128.

V1 already transferred the uniform mean of up to eight donors' own cached radius-2 Morgan bits. Keep the existing guarded physical donor IDs and use the query's own zero-shift and precursor-shift fragment support to weight each donor's fingerprint. Keep a uniform fallback when no donor peaks align. Keep 2,048 radius-2 bits so candidates, V4 targets and existing donor caches share the exact same signed representation. Additional fingerprint families are absent from the whole catalogue's packed store and are outside this comparator. Train with Bernoulli posterior and formula prior BCE using four complete traversals of the 240,400 signed V4 owners.

Place a compact signed scan bank and role indices on the GPU once. Use static B192 shapes and captured device gathers plus BCE, AdamW and EMA. The last batch uses an explicit valid-owner mask. Budget 12 minutes for multi-epoch fit and measure full-lease per-job GPU activity, device-span and host-span timing. Keep scan and analog precomputation on a CPU job. The resident bank's raw lower bound is 1,601,698 × 64 × 6 bytes ≈ 615 MB for FP32 m/z and FP16 sqrt-intensity, plus 62 MB for packed target bits and <100 MB for acquisition metadata and signed roles. Estimate 120–220 CPU-s for sparse raw sorting and role filtering, 1.5 GiB anon including the signed join and source stores. Declare 3G host, two CPUs, and a 5 min prep limit. A 48-update resident profile will size full admission.

Evaluate calibrated bit odds with formula-centered L2 candidate representations and remove the remaining linear dependence of every score on candidate bit count. Estimate common logit directions using fit-only acquisition nuisance covariates and signed nearest-mass distinct-formula controls. Test against the archived K64 and fixed-right swap before any full-catalogue job. Compare the unchanged v2 formula odds to the normalized and swap-calibrated score. Frozen gates are archived perm MRR ≤ .090 and fixed-right median rho ≤ .15. Also report fixed-right permutation MRR. The perm archive has different formulas for all 500 partners. Uniform nominee-only tie-aware MRR is .10099 on the archived perm slate and .12782 on fixed-right, so a flat or independent score is insufficient. Treat any null movement without held recall as diagnostic. Keep H2 sealed.

CPU pack job 28202 took 39 s under admission and peaked at 1.07 GiB anon, preserving the signed 1,601,698 scans in 779 MB including role tapes. Job 28209 added the nearest-mass swap tape in 9 s at 1.08 GiB anon. Both acquisition views and the other view's analogs are checked for shared keys and scan-copy roots. Calibration and diagnostics use distinct fit-owner subsets.

Profile 48 actual resident B192 updates using the same graph-captured optimizer and EMA as the full fit. At 145 active peaks per owner the dense trunk minimum is around 0.54 TFLOP per step, or 5.4 ms at 100 effective BF16 TFLOP/s. Three-scan fixed padding can raise the upper arithmetic envelope toward 0.78 TFLOP. Expect <4 GiB device working set including the resident bank, use 5G with 3G host and a 5-minute limit for the first compiled capture.

Resident profile 28217 completed with 3.48 GiB VRAM and 1.94 GiB anon. Aggregate warm replay was .8533 s across 45 timed replays (18.96 ms wall and 18.95 ms device timeline per update), separate from 25.9 s of startup. Full-lease pmon busy was 6.2% on the short compile-heavy profile. For 5,012 B192 updates expect around 95 GPU timeline seconds before co-tenancy and the fit-only calibration. Declare 5 GiB VRAM, 3G host and an 8 min attempt limit. Measurement compares full-lease busy against 70% and end-to-end wall against 12 minutes.

The held read stages open signed rosters and materialize only 4,390 spectral and donor roles on CPU, encode spectra on GPU, then score cached fingerprints and archive controls on CPU. Held GPU work is two spectrum passes over 4,390 rows, around 13 TFLOP before padding or about .13 GPU-s at 100 effective TFLOP/s. Use a 4 min limit for format-bound compilation and a 3G/2.5 GiB admission. Whole-slice CPU scoring visits at least 2.12 GB of packed bits and about 370M set bits, with exact candidate norms and bit-count slopes obtained from the packed dot-product identities. Fixed K64 uses the same full-formula centering, norm and bit-count projection.

The fixed CPU read uses two 24,787-row slates and the full packed slices behind their 500 formulas to derive a common score transform. Even if those slices represented the entire 8.26M, reading their 2.12 GB and packed dot products would stay bounded by one formula at a time. Declare 3G and two CPUs with a 3 min limit. Full CPU scoring, if informative after that fixed read, uses the same transform with no GPU admission.

The fixed K64 score tape (job 28235) finished first. The primary calibrated score passed matched rho (.12946) and missed archived perm MRR (.11346), with .14697 on the fixed-right replay. Run the CPU-only whole slice to quantify the independent recall contribution and the projection's recall cost. Keep the already declared primary and archive the formula-odds, geometry-only and centered controls on the same prediction tape. The additional paired score heads take a shared packed scan. Budget 3G host, two CPUs and a 3 min limit.

## 2026-11-27 · Completed fit and paired reads

Fit 28222 completed 5,012 updates and 961,600 owner visits across four full epochs (snapshot `02c79c3a4409`). The fit-only null calibration used 16,380 pairs with 8,188 independent pairs for the calibration audit. Active matched primary precursor gaps had median .00790 Da. Squared query-logit cosine in that audit fell from .37525 to .11193 after conditional centering and .06105 after projecting away 16 shared directions. This is agreement in bit-logit space, before candidate fingerprints and nonlinear ranks. The fitted controls are more tightly mass matched than the archive's swaps.

| NP500 frozen K64 method | Right MRR@25 | Archived perm | Fixed-right replay perm | Fixed-right median rho (usable) |
|---|---:|---:|---:|---:|
| V1 conditional odds | .30147 | .12019 | .17257 | .53172 (495) |
| V2 formula odds | .29386 | .13545 | .17916 | .53260 (495) |
| V2 formula geometry | .27839 | .13013 | .17438 | .49217 (486) |
| V2 geometry and swap-conditioned centering | .28489 | .12766 | .17380 | .38700 (487) |
| **V2 with shared-direction projection** | **.27608** | **.11346** | **.14697** | **.12946 (487)** |
| V2 projection, donor context off | .15351 | .10559 | .12827 | .69771 (486) |

The fixed CPU job completed before whole-slice scoring. The additional score projection clears matched rho ≤ .15 and lowers permutation MRR on both rosters relative to v1. The archived MRR stays above .090, so the joint serving gate fails. Geometry may produce tied scores for formula slices without bit variation, and the table reports finite-rho coverage for every arm.

| All 8,261,601 drawings, true-formula R@128 | V1 centered | V2 formula odds | V2 geometry | V2 swap-centered | V2 projected | V2 projected, donor context off |
|---|---:|---:|---:|---:|---:|---:|
| W1 strict (2,736) | .68690 | .72390 | .71143 | .70016 | .68015 | .46346 |
| W1 donor-disjoint (1,713) | .65149 | .68512 | .67833 | .65886 | .63730 | .47422 |
| NP500 (500) | .81400 | .79800 | .78000 | .78800 | .77800 | .65200 |
| H1 (154) | .71429 | .74675 | .75325 | .71429 | .71429 | .61688 |
| W1 legacy K128-pruned (111) | 72 | 78 | 74 | 67 | 67 | 57 |

Whole-slice CPU job 28238 matched all 3,390 v1 signed query roles, candidate drawing counts and flags. Unprojected v2 formula odds reached .68512 W1 disjoint against .69060 incumbent retention, while projected odds lost .04782 from the same EMA's unprojected recall. Projected v2 recovered 52/91 disjoint legacy misses versus 57/91 in v1. Its depth-128 complement union recovered 2,449/2,736 W1, 1,474/1,713 W1 disjoint, 486/500 NP500 and 144/154 H1. Toggling the same v2 model's analog lane raised projected W1 disjoint R@128 by .16308, with donor count also changing the calibrator input. The result compares full recipes across v1/v2. It does not isolate donor-alignment weighting from differences in batch size, four-pass fit and calibration.

The fit met the 12-minute requirement at 174.7 s wall and missed the ≥70% utilization target at 36.9% full-lease job-attributed GPU busy. Replay averaged 29.336 ms host wall and 29.335 ms on the CUDA timeline per update across 5,009 replays. Neither equals isolated kernel occupancy. Startup took 2.41 s. In 18 overlapping job-attributed GPU samples, whole-card utilization averaged 96.9%, other jobs averaged 58.6 points of sampled busy share and this job peaked at 59.6%. Fit peaked at 2.53 GiB anon and 5.39 GiB VRAM. The latter exceeded the 5 GiB forecast. The 3.48 GiB profile omitted signed calibration, and the full job's device peak was not sampled separately by phase.

Held CPU prep took 16 s scoped at 1.35 GiB anon. GPU encoding took 24.9 s scoped (17.78 s in process, including compilation), 1.22 GiB VRAM and 5.4% full-lease GPU busy. Candidate score math and reporting stayed outside the GPU lease. Fixed CPU read took 11.05 s in process at about 1.0 GiB anon. Whole rank scoring took 16.24 s in process, 22 s scoped, with .70 GiB anon. No full-slice fingerprint was regenerated. Twenty-four focused tests passed, and H2 stayed sealed.

[Fit](../../data/tmp/specworld_substructure_v2_20261127/fit/fit.json) · [Fixed slate](../../data/tmp/specworld_substructure_v2_20261127/eval/fixed.json) · [Whole slice](../../data/tmp/specworld_substructure_v2_20261127/eval/whole.json) · [Digests](../../data/tmp/specworld_substructure_v2_20261127/SHA256SUMS)

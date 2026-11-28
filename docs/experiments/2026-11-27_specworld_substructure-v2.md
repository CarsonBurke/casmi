---
date: 2026-11-27
line: specworld
arm: substructure-v2
status: planned
result: unknown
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

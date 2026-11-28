---
date: 2026-11-27
line: specworld
arm: substructure-v1
status: planned
result: unknown
topics: architecture, training-recipe, shortcut-leakage, neural-ranker, retrieval-recall, analogs
code: src/casmi/specworld/substructure.py, scripts/specworld/train_substructure.py, scripts/specworld/evaluate_substructure.py
scratch: data/tmp/specworld_substructure_20261127/
---

## 2026-11-27 · Signed Bernoulli Morgan posterior for exact formula-slice scoring

[Core centered](2026-11-27_specworld_core-centered.md) stayed near uniform on K17, including its rank-only opening. [Spec2FP](2026-11-24_spec2fp_held-ranking-gates.md) saw permutation rho .481 under formula-prior odds, so formula odds alone are an insufficient null control. This arm drops candidate-list supervision and estimates a fit-only conditional mean in bit-logit space.

Use the shared 256-wide, four-layer SpecAnalogTrunk with up to three measured scans, 64 query peaks per scan, and up to eight guarded analogs with 48 peaks each. Fuse signed analog fingerprint consensus and the normal spectrum trunk state. The transfer path is masked with zero donors. Use every Morgan r2/2048 bit with unweighted proper Bernoulli BCE as the only criterion. One formula-only prior predicts bit marginals; the spectrum posterior models the residual from that detached prior. Fit three complete traversals of the 240,400 signed V4 owners, B64, 11,271 updates, with the fixed final EMA. No held weights, H2 access, candidate bags, fit swap loss or per-row fingerprint generation.

The audited canonical corpus drawing crosswalk has 240,400 of 240,400 nonempty cached fingerprint rows. The kgroups spellings had 86,327 misses, so use the signed owner ID and the canonical corpus drawing. Both K64 rosters have 39,945 of 39,945 physical drawings in the same cache via the signed native tape. The whole catalogue consumes the packed isomer cache directly. A shared-cache sample matched 1,233 of 1,233 overlapping isomer fingerprints byte-for-byte. Morgan packing is MSB-first. No persistent repack is planned.

Calibrate the frozen EMA with ridge regression of the trained residual bit logits on formula, precursor mass spline, adducts, collision energy, scan count and analog availability. Use the first 256 fit-only B64 batches of a separate signed acquisition traversal and audit the next 48 batches. No donor identities or bits enter the calibration model. For one formula, exact ranking by independent Bernoulli LLR is the cached bit vector dotted with the centered posterior-minus-prior logits. The Bernoulli all-zero intercept is constant within each formula and cannot change that ranking. Subtracting a slate-wide score constant also cannot change its ranking. Dependence among hashed bits is outside the independent Bernoulli score.

Judge the 8,261,601-drawing true-formula read against Core v1, with W1 donor-disjoint R@128 and legacy prune recovery as the primary metrics. Compare raw posterior, formula-prior odds and conditional calibration on both NP500 K64 slates and the fixed-right acquisition swap. Compare the same calibrated EMA with donor context disabled on the whole-slice panels. Targets are beating Core v1 recall on W1, NP500 and H1 and moving toward the legacy stage's incumbent retention, plus archive and fixed-right perm MRR ≤ .095 and median rho ≤ .15. Predict denser supervision will improve held recall, with uncertain remaining null correlation because acquisition covariates and correlated bits can leave shared directions.

### Compute

A 64-owner batch with 120 active peaks per owner and four 256-wide layers has about 148 GFLOP of training trunk work, including the two adjoints, before padding and the posterior heads. Three traversals require roughly 1.7 PFLOP (17 GPU-s at 100 effective BF16 TFLOP/s). Measure 48 real signed batches using the published shape and role schedule to size the full queue job. Packed owner targets occupy 61.5 MB, and peaks and donors stream in bounded batches. The fit profile allowance is 6 min, 4G host and 4 GiB device including compile variance.

### Signed profile and full admission

Job 28182 completed 48 real updates and 3,072 owner visits, including 1,748 with valid analogs. It measured 55.2 s wall including compile, 72.1 CPU-s, 2.15 GiB anon and 1.43 GiB device. Logged steady stages span roughly 15–29 ms wall and 7–12 ms device, with rated trunk work up to 220 GFLOP/update. The full fit adds EMA, the last partial batch and 304 fit-only calibration/audit batches. Budget 3.5G host and 2.5 GiB device, with a 15-minute limit covering the forecast 300–550 wall-s and recompilation variability.

The formula scorer reads 8.26M × 256 packed bytes (2.12 GB lower-bound read), then expands bits on-device and performs FP32 score matmuls. Two analog lanes over roughly 10.06M per-query drawings require about 82 GFLOP of score math. Allow six minutes including signed roster joins, array I/O and spectrum trunk passes. Predict less than 3 GiB anon and 1.5 GiB device. Run held evaluation only if the fixed fit artifact writes successfully.

---
date: 2026-11-27
line: specworld
arm: substructure-v1
status: completed
result: Whole-slice posterior R@128 .68690 W1 strict, .65149 disjoint, .814 NP500, .71429 H1 and 72/111 W1 prune recoveries. Calibrated K64 perm .12019, fixed-right replay .17257 and rho .53172 fail.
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

## 2026-11-27 · Fit and held read

Fit 28183 ran all 11,271 updates (snapshot `4b3b2b2e5a41`) and visited 721,200 signed owners across three traversals, 410,245 with valid guarded donors. The runtime corpus-drawing digest matched the signed Guard-v2 input digest. The frozen EMA calibration used 16,384 fit owners, with the next 3,072 fit-only owners reserved for its audit. Formula-only BCE was .07140 and posterior BCE .05834, with posterior Brier .01351. Conditional centering lowered mean squared residual logit from 2.50943 to 1.10199 on that same audit. These are resubstituted fit-owner probability diagnostics, since the trunk trained on the entire signed corpus. They do not establish calibration on held structures.

Held read 28185 (snapshot `edebd1a2be6f`) evaluated all 8,261,601 catalogue drawings. It matched Core v1 on all 3,390 signed query IDs, per-query drawing counts and legacy flags. Reported recall is conditional on the known true formula. [Fit receipt](../../data/tmp/specworld_substructure_20261127/fit/fit.json) · [Held receipt](../../data/tmp/specworld_substructure_20261127/eval/report.json) · [Digests](../../data/tmp/specworld_substructure_20261127/SHA256SUMS)

| Panel | Queries | Legacy retained | Core v1 R@128 | Posterior R@48 | Posterior R@128 | Without analogs R@128 | Paired R@128 gains / losses vs v1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1 strict | 2,736 | 2,094 | .38568 | .58099 | .68690 | .52413 | 938 / 112 |
| W1 donor-disjoint | 1,713 | 1,183 | .37264 | .54309 | .65149 | .52638 | 548 / 69 |
| W1 legacy K128-pruned | 111 | 0 | 65/111 | 48/111 | 72/111 | 61/111 | 19 / 12 |
| W1 legacy K128-pruned, donor-disjoint | 91 | 0 | 53/91 | 39/91 | 57/91 | 51/91 | 13 / 9 |
| NP500 | 500 | 480 | .68200 | .69800 | .81400 | .76000 | 89 / 23 |
| H1 | 154 | 126 | .72078 | .62987 | .71429 | .64935 | 16 / 17 |

Gain/loss counts use per-query tie-aware credit. Relative to v1, expected-tie MRR@25 rose from .04290 to .22545 on W1, .04863 to .21626 on W1 donor-disjoint, .13076 to .24666 on NP500, and .15635 to .18415 on H1. Legacy retention was .76535 W1 strict, .69060 W1 disjoint, .96000 NP500 and .81818 H1. The posterior remains below those archived retention rates. Disabling analog context on the same EMA lowered R@128 on all panels. W1 donor-disjoint lost .12511 and NP500 lost .05400. This paired ablation includes the corresponding donor-count change in the calibration input.

| NP500 K64 | Right MRR@25 | Archived perm MRR@25 | Permuted acquisitions on right nominees | Matched median Spearman |
|---|---:|---:|---:|---:|
| Raw posterior | .21420 | .09728 | .11848 | .84098 |
| Formula-prior odds | .30612 | .14161 | .17970 | .47652 |
| Conditionally centered odds | .30147 | .12019 | .17257 | .53172 |
| Centered odds without analogs | .23399 | .13124 | .18328 | .87161 |

The archive tail policy left the K64 MRRs unchanged. Formula-prior subtraction lowered rank agreement markedly relative to the raw posterior but raised permutation MRR. The additional fit-only residualization reduced both permutation MRR measures versus formula odds, while increasing matched rank agreement. A lower mean-squared residual in the calibration population did not guarantee lower held rank agreement. Analog context increased matched-slate sensitivity relative to the same calibrated model without analogs. Dense bit supervision with analogs improved recall over the Core v1 result on W1 and NP500, but this single arm changes the objective, representation and analog readout together. The same-EMA ablation isolates the effect of engaging the analog path. The serving gate failed and H2 stayed sealed.

| Job | Wall s | CPU-s | Peak anon GiB | Peak VRAM GiB | GPU busy |
|---|---:|---:|---:|---:|---:|
| Signed profile 28182 | 55.2 | 72.1 | 2.15 | 1.43 | 5.1% |
| Full fit and calibration 28183 | 187.6 | 378.9 | 2.75 | 1.40 | 29.8% |
| Whole-slice and K64 read 28185 | 78.4 | 102.9 | 2.11 | 1.22 | 2.0% |

The read time includes opening frozen rosters, analog indexing, spectrum inference and three K64 tape reports. The GPU activity measure is the sampled share of the lease, not an isolated timing of the catalogue matrix products. No exclusive fit power samples were available.

---
date: 2026-11-27
line: specworld
arm: substructure-v4-swap
status: planned
result: unknown
topics: architecture, shortcut-leakage, neural-ranker
code: scripts/specworld/substructure_swap.py
scratch: data/tmp/specworld_substructure_v4_20261127/swap/
---

## 2026-11-27 · Combine signed shared-direction projection with exact null variance

[V2 shared-mode projection](2026-11-27_specworld_substructure-v2.md) reduced matched K64 rho to .12946. [V3 exact drawing variance](2026-11-27_specworld_substructure-v3-null.md) reduced rho by .11767 against the same centered numerator but raised archived permutation MRR. Test their combination on the frozen 8,192-bit v3 EMA, with no source features or gradient updates.

Replay the existing signed 16,380 V4 fit-only cross-formula, copy-disjoint acquisition swaps and 8,188 audit swaps. Estimate the wrong-spectrum acquisition logit mean, the symmetric right/swap common covariance's leading directions and the exact wrong-spectrum population covariance. Extract 32 directions with a deterministic three-block Krylov projection and report the Ritz residual. Compare k=0/16/24/32, with and without exact population variance of the projected drawing feature. Reuse a full packed-bit quadratic form and apply the exact low-rank projection correction for each k. The same denominator is used for both acquisitions. All source inputs stay out of this lane, and H2 stays sealed.

Evaluate the archived perm MRR ≤ .095 and matched Spearman ≤ .12 on frozen NP500 K64 first. Evaluate all 8,261,601 drawings for any fixed-gate survivor, with true-formula R@128 requirements of at least .68 W1 disjoint, .82 NP500 and .77 H1. If no score law survives the fixed falsifier, withhold the expensive expanded exact whole-slice arm. Uniform rank expectation is .10099 MRR on the archive; neither marginal moment matching nor projection guarantees the gate.

The K64 exact quadratic feature read is about 6.65 TFLOP (about .07 GPU-s at 100 effective TFLOP/s). Calibration replays the saved signed pairs and uses bounded B192 spectrum tiles. The resident tensors, logits, fit covariance and K64 tiles need several GiB total. Declare 4G host/6 GiB device, two or more compile CPUs and a four-minute limit. Full exact 8,192-bit standardization would require roughly 1.11 PFLOP in addition to decompressing the full catalogue. This is a checkpoint read and has zero optimizer updates.

### Diagnostic whole-slice amendment after the fixed read

The fixed K64 falsifier (28278) returned no survivors. The strongest prespecified projection depth, k=32, nonetheless yielded rho .04519 by itself and .07825 after exact variance normalization, with archive MRR .10736 and .10412 respectively. The user asked to quantify simultaneous recall retention. Evaluate these two k=32 laws on all 8,261,601 drawings as diagnostics of the tradeoff, without reusing the held results to fit coefficients or tune k. This extends the initial fixed-gate stop rule. The scoring run is spectrum-only and has no serving eligibility.

Fit-only replay stays fixed. Stream the full 8,192-bit raw feature in 8,192-drawing tiles by published DB shard, projecting the covariance once using the exact low-rank correction. The exact stage adds 1.11 PFLOP, or roughly 11 GPU-s at 100 effective TFLOP/s, before memory/packing costs. Existing cached inputs account for at most about 5.55 GB of CSR and r2 scans, with another pass for packed numerators. Forecast several dozen GPU timeline seconds under normal contention and under two CPU minutes of bounded staging/ranking. The K64 job peaked at 6.97 GiB device and 2.83 GiB anon, so admit 9 GiB device and 4G host for the larger run. Four-minute attempt cap.

While the whole-slice job was still queued, remove the avoidable extra right/wrong logit copies from signed replay. Preallocate both GPU tapes once, residualize in place and release the calibration-only allocator cache before the catalogue pass. This preserves the covariance estimator while eliminating up to roughly 2.1 GiB of simultaneous buffers. Cancel the unstarted 9 GiB attempt and declare 7 GiB, reflecting the fixed read's 6.97 GiB pre-optimization peak and the new tile footprint.

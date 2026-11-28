---
date: 2026-11-27
line: specworld
arm: substructure-v4-swap
status: completed
result: Frozen v3 k32 plus exact z passes rho .07825 but misses perm .10412 and whole-slice recall (.63456 W1 disjoint, .788 NP500, .70130 H1).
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

### Fixed K64 result

Job 28278 ran for 34.0 s scoped, with 46.8 CPU-s, 2.83 GiB anon and 6.97 GiB peak VRAM. That exceeded the declared 6 GiB before the calibration tape memory fix. The shared-direction basis had relative Ritz residual 3.03e−5. Median exact standardized SD for k=32 was 1.00000 on the fit bank and 1.00903 on independent signed audits. The median absolute audit mean was .01672.

| Spectrum-only score | Right K64 MRR | Archived perm MRR | Fixed-right replay MRR | Matched median rho |
|---|---:|---:|---:|---:|
| V3 formula odds | .28704 | .12120 | .15941 | .55765 |
| Centered, k=0 | .29437 | .13162 | .17707 | .43320 |
| Exact z, k=0 | .31204 | .14023 | .18579 | .35714 |
| Project k=16 | .29641 | .10988 | .14319 | .14757 |
| Project and z, k=16 | .29435 | .11045 | .14489 | .14735 |
| Project k=24 | .30027 | .11199 | .14820 | .12981 |
| Project and z, k=24 | .29945 | .11395 | .15046 | .12234 |
| Project k=32 | .30625 | .10736 | .14072 | .04519 |
| **Project and z, k=32** | **.29400** | **.10412** | **.14061** | **.07825** |

All rows used 495 finite-rho queries. Both k=32 scores cleared the .12 rho threshold. Neither cleared .095 archived permutation MRR. The exact variance correction improved the k=32 archived perm MRR by .00324 and worsened rho by .03306. Increasing from 16 to 32 modes helped both archived metrics under this checkpoint. This run compares fitted mode ranks and zero-retrain variance. It does not measure a direct wrong-spectrum training loss.

### Whole-slice K32 diagnostic

Job 28289 scored all 8,261,601 drawings, with the same 3,390 signed query identities and flags as the source read and all source scores excluded. The in-place control replay reproduced the fixed job's reported basis residual and moment audit. Relative to original unprojected spectrum odds, K32 z lost .03444 W1 donor-disjoint, .03400 NP500 and .07143 H1 R@128. Exact variance mostly redistributed ranks compared with projection alone.

| True-formula panel | Frozen v3 R@128 | Project k=32 R@128 | Project and z k=32 R@128 | Spectrum-only requirement |
|---|---:|---:|---:|---:|
| W1 strict | .71784 | .68019 | .68385 | — |
| W1 donor-disjoint | .66900 | .63339 | .63456 | ≥ .68 |
| NP500 | .82200 | .78200 | .78800 | ≥ .82 |
| H1 | .77273 | .71429 | .70130 | ≥ .77 |
| W1 legacy K128-pruned | 73/111 | 68/111 | 66/111 | — |

The combined method missed all three retention thresholds alongside its archived permutation miss. The whole read took 67.9 s scoped (62.28 s in process), with 38.1 CPU-s, 2.87 GiB anon and 4.31 GiB VRAM. Job-attributed GPU busy was 21.0%. The compact buffers reduced measured peak VRAM by 2.66 GiB even with the whole catalogue stage added. No retraining, source features or H2 access.

[Fixed](../../data/tmp/specworld_substructure_v4_20261127/swap/fixed.json) · [Whole](../../data/tmp/specworld_substructure_v4_20261127/swap/whole/whole.json)

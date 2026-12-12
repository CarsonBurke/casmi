---
date: 2026-12-12
line: discovery
arm: cleavage-base
status: completed
result: "38761 and 38768. Exact 38664 residual memories and supervised FIT offsets for 70,902 owners. Maximum regularized NLL error 3.59e−9. Both 38680 roles read in place with exact bit parity."
topics: inverse, architecture, training-recipe, eval-protocol
code: scripts/discovery/cleavage_base.py, scripts/discovery/cleavage_base_issue.py
scratch: data/tmp/discovery_cleavage_base_20261212/
---

## 2026-12-12 · Reproduce the first energy exactly before learning a physical correction

A search for transfer-residual and 38684 found [38664](2026-12-12_discovery_transfer-residual.md) and [the two graded roles](2026-12-12_discovery_transfer-grade.md). The joint model reached .641480 RR@25 on supplied compositions but lost .07383 in masked C3 versus the search projection. The model without catalogue attributes reached .591109. Keep two parallel experimental conditions. Each uses one frozen energy and its corresponding outside score as an additive offset for the newly supervised part. Never feed the values as learned features, combine these two models or use the FIT likelihood as generalization evidence.

The existing [signed parameters](../../data/tmp/discovery_transfer_residual_20261212/fit/fit.json) `68664e894da21229aa3a7d6ced33d394cc4d43e75e16f49399e398b914cce123` were supervised on all 70,902 FIT examples. Those coefficients are parameters of the same model. Only the conditional memory and [search projection](2026-12-12_discovery_rel-oof.md) underlying each training example exclude its family. For FIT fold 1 use donors from 2 and search trained on 3+4, reverse for fold 2. Folds 3 and 4 exchange roles using search trained on 1+2. Retain existing unlabelled catalogue exclusions and the 6,577 outside events. Use the complete training memory only as a byte-level integrity check. No receiver outcomes, raw reserve, feature selection or second-layer parameter fitting in this issuance. Reuse [38680](2026-12-12_discovery_transfer-residual.md) receiver and historical scores from their original immutable releases, storing neither again.

Before computation predict equality on all 1,790 active ion coordinates and both aggregate memory tensors, agreement with final regularized order losses 2.36090183 transfer and 2.04596833 joint and support losses .25114756 and .25026951 within .00001. Independently calculate candidate energies and outside logits in FP64 and demand agreement within .001 logit. Reconstruct the exact scale-weighted penalties used in training, verify the factorization of the unpenalized posterior log loss and keep absolute logit offsets rather than recentering either tensor. Verify 8,848,807 finite candidate positions per arm.

### Admission forecast

[38657 and 38664](2026-12-12_discovery_transfer-residual.md) already profiled the production traversal. Reuse the fused kernels and measure this projection directly, timing the role, four real cross-fit blocks, FP32 inference and independent checks. No optimizer or repeated profiling. Bound transient FP64 buffers by processing groups of 2,048 owners. Forecast 8–15 GPU-s and .004 CPU-h, 4.5 GiB RSS including mapped physical sites, 2.0 GiB sampled anonymous and 10–13 GiB on device. Minimum 4.62s input authentication and upload plus 1.16s measured accumulation and projection. Signed graph codes 2.33 GB, ions .44 GB, moment tables, public rows, 1.16 GB residual features and one current design plus framework. Use expandable allocator segments, MLQ gpuscope 5 GiB host, 14 GiB device, two CPUs, 36s including launch and file variance. CPU fixtures and final release validation via cpujob 3 GiB, 2 CPUs, 26s each, combined .003 CPU-h and 1.6 GiB peak RSS against 1.5s and .5 GiB import minimum plus three score releases.

### 2026-12-12 · Exact offsets and independent likelihood reconstruction

38757 passed five fixtures for full-posterior factorization, raw energy offsets, terminal masks, unknown roles and immutable sharing, 3.78 pytest seconds and .48 GiB sampled anonymous. 38761 issued [FIT offsets](../../data/tmp/discovery_cleavage_base_20261212/scores.json) `d1a17d754ef54e440c381b68b6d266a83574655c138619dd47eeaf5342c597e0`, 73,176,462 bytes. Four blocks with 17,662, 17,614, 17,727 and 17,899 owners. The independently pinned OOF first-stage models exclude both query and donor families. Active coordinates and both recomputed aggregate memory tensors matched the stored checkpoint bitwise. The global learned coefficients are the original supervised values for this single energy, fixed throughout the physical-head experiment. There is no claim of an out-of-fold score for those fitted coefficients.

An independent [FP64 calculation](../../scripts/discovery/cleavage_base_issue.py) reproduced absolute energies, outside likelihood and training loss. Conditional NLL uses 64,325 hits, missed-key NLL and complete posterior NLL all 70,902 observations. Training replication adds the penalty in each solver's original standardized coordinate system. Native scores are never centered for storage.

| Condition | Maximum candidate error | Maximum outside error | Conditional NLL | Miss NLL | Full NLL | Regularized conditional | Regularized miss |
|---|---:|---:|---:|---:|---:|---:|---:|
| transfer | .00000797 | .00000661 | 2.360554 | .251015 | 2.392599 | 2.360901824 | .251147559 |
| joint | .00000912 | .00000895 | 2.045611 | .250126 | 2.105982 | 2.045968333 | .250269514 |

The largest absolute error versus the four final regularized losses in 38664 was 3.59e−9. Direct complete-menu NLL and the support-plus-key factorization agreed within 2.85e−15 on every example. Construction used 8.785s total including 6.308s preparation and 1.556s projection, 11.534 process CPU-s, 4.085 GiB process RSS, 1.857 GiB sampled anonymous and 8.973/9.264 GiB allocated/reserved on device. The authenticated inputs and GPU kernels dominate the work. Use one CPU for this procedure.

38768 [verified](../../scripts/discovery/cleavage_base_verify.py) the [consumer](../../scripts/discovery/cleavage_base.py) on FIT, receiver and historical roles. During FIT loading, Python file auditing observed exactly the 14 allowed data paths, including two shared catalogue structure mappings and no answer files. This check covers the loader's Python open events. It does not apply to the earlier supervised construction step, which consumes FIT labels as required. Receiver and historical views match the original immutable 38680 storage bit-for-bit by independent offsets. Validity counts 8,848,807 / 2,249,921 / 34,615 per arm. Verification used 3.799 CPU-s, 1.130 GiB process RSS, .621 GiB sampled anonymous. No other energy release was materialized.

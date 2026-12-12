---
date: 2026-12-12
line: discovery
arm: scan-marks
status: running
result: unknown
topics: architecture, inverse, training-recipe, dev-panels
code: src/casmi/inverse/scan_marks.py, scripts/discovery/scan_marks_fit.py
scratch: data/tmp/discovery_scan_marks_20261212/
---

## 2026-12-12 · Use the missing measurements to disambiguate assignments

Records search for repeated fragment, echo, full-scan, 96 peaks, mass-error conditioning and path-scan-context found [39833/39](2026-12-12_discovery_path-scan-context.md), [39821](2026-12-12_discovery_observed-tail-inventory.md), [39705](2026-12-12_discovery_observed-tail-power.md), [39313](2026-12-12_discovery_yield-reader.md), [39644](2026-12-12_discovery_acquisition-hazard.md), [39845](2026-12-12_discovery_cross-formula.md) and the [original input bottleneck](../reports/opt-ions-2026-12-12.md). 39845 moved historical raw .47916→.50067 across formulas but within-candidate differences remained elusive. Unit weight on every extra peak ruins the previous 96-peak likelihood. A strong repeated ion may already be known to be important from intensity and signed offsets. A repeat can still show which origin to trust. Both possibilities must be checked.

[Scan-conditioned marks](../ideas/scan-conditioned-marks.md). Preserve the signed 96 measurements, route identities and all 39845 measured competitors. Use all admitted scans, intensities, local clutter, isotope and loss coincidences, and leave-one-measurement-out drift estimates on each retained anchor, including weaker unselected observations. Context cannot resolve a completely omitted-only path. 48 measured features per anchor project into the 16 cue reliability preactivation, the assignment encoders of K1 and K2, or both. Centralize each mark response on the corresponding original measurement. Embeddings start at zero. Use real blind product retrieval 70,902 FIT, four passes, catalogue prior. Four learned-context conditions and one marginal control. Fit fully activity-integrated competition at both conditional levels, separately with and without the added measurement path. Reissue 39845 cross as control. Remove context and scramble its association with measured peaks within each scan for the complete fit. Reversal preserves scan assignment and context population. Compare both raw policies on 845/1,438 and original geometry as secondary check. No held data.

Primary complete vs cross, then assignments vs reliability, integrated vs nominal, paired effects and specificity after reindexing measurements. Prediction .730 raw products vs .72435, .507 historical vs .50067. Integrated .731/.511. Supplied catalogue .783 vs .77871. I expect reliability-only +.002, assignments +.003, +.009 on multiscan, little on scarce repeats. Main risks are confounding with scan count, sparse evidence for heavy NP chemistry, and already near-exhaustive discrimination from the observed 96-peak response. 39833 found omitted direct support for only 25% of historical anchors vs 47% on the 1,438. Predeclare the original full competition. Uncertainty within the new contrast family, exposed roles only.

Unit fixtures and plan .006 CPU-h vs .002, 1GiB vs .5 imports. 39840 4.8ms base + assignment-context gathers ~1.0ms and integrated activity .5ms, five fits ~78–103s GPU, estimated minimum ~64s load and replay. Profile B128 96 steps per arm 20–31 GPU-s, 19.5 GiB device vs 15 base and .62 contexts, 3 GiB anonymous and 3.5 RSS vs ~1.7/2.7. Both supplied and raw independent issuance 16–24 GPU-s each vs 11s verification+compute, 2.5 GiB anonymous vs 1.7, 8GiB device. Grades .018 CPU-h vs .005, 3GiB vs .8 imports. Reassess from profile.

### 2026-12-12 · Gradient check and replay budget

39938 exposed an unnecessary second zero map in the reliability branch. 39942 then confirmed one remaining, intentional constant initial ion probability. The new channel now enters the hidden reliability state in parallel. 39958 passed 20 checks including equality, erasure and gradients immediately after opening the shared reliability readout. 39943 final plan. 39948 measured 14.33s for validation, staging, CUDA graph capture and real profile, 1.81GiB anonymous vs 2.84 RSS, 15.70 allocated vs 17.08 reserved. B128×48 warm .230/.266/.267/.244/.283s. Estimated 59.6s updates plus 15s preflight and receipt, cap 122s with load and concurrency variance, 4G host and 19GiB VRAM.

---
date: 2026-11-27
line: specworld
arm: substructure-v3-null
status: planned
result: unknown
topics: architecture, shortcut-leakage, neural-ranker, retrieval-recall
code: scripts/specworld/null_standardize.py
scratch: data/tmp/specworld_substructure_v3_20261127/null/
---

## 2026-11-27 · Per-drawing empirical null moments without a refit

[Substructure v2](2026-11-27_specworld_substructure-v2.md) cleared the fixed-right rho gate by projecting away 16 shared query directions but lost .04782 W1 donor-disjoint R@128 against its own formula odds. Test whether variance normalization preserves more recall while reducing wrong-spectrum rankings.

Freeze the exact v2 EMA and held bit-logit tape. Replay its 16,380 signed different-formula fit swaps and 8,188 independent diagnostic pairs using the wrong acquisition's own guarded analogs and the original query formula. Subtract v2's fit-only nuisance logit baseline and the remaining fit-bank mean. Score each drawing's raw Morgan bit vector with the dot product of the resulting query logits divided by the square root of its exact population null quadratic form plus a fixed epsilon (0.0001 times mean per-bit variance). On the empirical pooled bank, this provides zero mean and unit variance up to numerical rounding and the floor. It does not establish conditional unit variance by adduct or mass, or independence across candidate scores.

Compare against the identical numerator without rescaling, against v2's formula odds, and against a rank-64 factor with exact diagonal correction. The exact covariance is the primary gate. Use the frozen NP500 K64 archive and fixed-right acquisitions, then the 8,261,601-drawing true-formula W1/NP500/H1 tape. Require archived permutation MRR ≤ .095 and matched median Spearman ≤ .12. The known uniform expected archived MRR is .10099, so these marginal moments alone do not imply a pass. Check exact fit and independent signed-audit moments on 1,024 cached fit-owner drawings and report recall versus the v2 projection. H2 stays sealed.

Zero optimizer updates. The only spectrum computation is the fit-only EMA null replay. Scan 2.12 GB of existing packed catalogue fingerprints, with a bounded 16,384-drawing FP32 tile. The full exact quadratic forms cost about 69 TFLOP including the dense multiply, .69 GPU-s at an idealized 100 TFLOP/s, plus actual matrix, transfer and CPU ranking work. Expect tens of seconds with the frozen tapes. Allow 4 min for compilation, I/O variation, and the paired whole read. Estimate under 3 GiB device and 2 GiB anon, declare 4 GiB and 3G. The rank-64 comparison saves the dense product for a serving variant and incurs no new fit or fingerprint cache.

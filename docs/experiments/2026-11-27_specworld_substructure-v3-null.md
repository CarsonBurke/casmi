---
date: 2026-11-27
line: specworld
arm: substructure-v3-null
status: completed
result: Exact v2 null moments replay gives NP500 archived perm .12711 and fixed-right rho .37179, both fail. W1 disjoint R@128 .64945, against .63730 projected and .68512 raw odds.
topics: architecture, shortcut-leakage, neural-ranker, retrieval-recall
code: scripts/specworld/null_standardize.py
scratch: data/tmp/specworld_substructure_v3_20261127/null/
---

## 2026-11-27 · Per-drawing empirical null moments without a refit

[Substructure v2](2026-11-27_specworld_substructure-v2.md) cleared the fixed-right rho gate by projecting away 16 shared query directions but lost .04782 W1 donor-disjoint R@128 against its own formula odds. Test whether variance normalization preserves more recall while reducing wrong-spectrum rankings.

Freeze the exact v2 EMA and held bit-logit tape. Replay its 16,380 signed different-formula fit swaps and 8,188 independent diagnostic pairs using the wrong acquisition's own guarded analogs and the original query formula. Subtract v2's fit-only nuisance logit baseline and the remaining fit-bank mean. Score each drawing's raw Morgan bit vector with the dot product of the resulting query logits divided by the square root of its exact population null quadratic form plus a fixed epsilon (0.0001 times mean per-bit variance). On the empirical pooled bank, this provides zero mean and unit variance up to numerical rounding and the floor. It does not establish conditional unit variance by adduct or mass, or independence across candidate scores.

Compare against the identical numerator without rescaling, against v2's formula odds, and against a rank-64 factor with exact diagonal correction. The exact covariance is the primary gate. Use the frozen NP500 K64 archive and fixed-right acquisitions, then the 8,261,601-drawing true-formula W1/NP500/H1 tape. Require archived permutation MRR ≤ .095 and matched median Spearman ≤ .12. The known uniform expected archived MRR is .10099, so these marginal moments alone do not imply a pass. Check exact fit and independent signed-audit moments on 1,024 cached fit-owner drawings and report recall versus the v2 projection. H2 stays sealed.

Zero optimizer updates. The only spectrum computation is the fit-only EMA null replay. Scan 2.12 GB of existing packed catalogue fingerprints, with a bounded 16,384-drawing FP32 tile. The full exact quadratic forms cost about 69 TFLOP including the dense multiply, .69 GPU-s at an idealized 100 TFLOP/s, plus actual matrix, transfer and CPU ranking work. Expect tens of seconds with the frozen tapes. Allow 4 min for compilation, I/O variation, and the paired whole read. Estimate under 3 GiB device and 2 GiB anon, declare 4 GiB and 3G. The rank-64 comparison saves the dense product for a serving variant and incurs no new fit or fingerprint cache.

## 2026-11-27 · Zero-update read

Job 28251 used v2 EMA SHA-256 `6906c5c58ccad530cdb2df1337eac0e877b0e8e458a3f412e5b1e8e4fdbbdfb9` and the v2 held query weights. The candidate null moments checked out on 1,024 sampled owner fingerprints. On the 16,380-fit-swap bank the maximum absolute standardized mean was 1.03e−8 and median SD was 1.00000. On the separate 8,188 audit swaps, median absolute standardized mean was .01958 and median SD was 1.02066. No scored drawing approached the variance floor. The rank-64 sketch retained .89215 of covariance trace, with .00777 median relative SD error on a fixed systematic sample of evaluated drawings.

| NP500 K64 | Right MRR@25 | Archived perm MRR@25 | Fixed-right replay MRR@25 | Fixed-right median rho |
|---|---:|---:|---:|---:|
| V2 formula odds | .29386 | .13545 | .17916 | .53260 |
| Same centered numerator, raw bits | .28663 | .12397 | .17293 | .48947 |
| Exact null z | .30132 | .12711 | .17247 | .37179 |
| Rank-64 plus diagonal | .30237 | .12515 | .17043 | .37143 |
| Prior V2 shared-direction projection | .27608 | .11346 | .14697 | .12946 |

Each new read had 495 finite-rho queries. From the identical numerator, exact standardization reduced rank agreement by .11767 while raising archived permutation MRR by .00314. Neither arm passed .095 and .12. Marginal null variance differences explain part of the correlated headline without resolving the shared-direction problem.

| True-formula whole slice | V2 formula odds R@128 | Centered raw R@128 | Exact null z R@128 | Rank-64 R@128 |
|---|---:|---:|---:|---:|
| W1 strict | .72390 | .70028 | .69588 | .69588 |
| W1 donor-disjoint | .68512 | .65951 | .64945 | .64945 |
| NP500 | .79800 | .80800 | .80000 | .79800 |
| H1 | .74675 | .72078 | .74026 | .74026 |

Exact null z recovered 73/111 W1 prune misses and 56/91 donor-disjoint. It gained .01214 W1 donor-disjoint R@128 over the earlier projection and still trailed unprojected v2 formula odds by .03567. The rank-64 sketch has nearly the same recall and null outcomes as the exact calculation. No promotion. H2 stayed sealed.

Wall was 36.3 s including 9.22 s fit-only replay and 14.64 s whole slicing in process. The job used 38.5 CPU-s, 2.43 GiB peak anon, 2.54 GiB peak VRAM and 3.3% job-attributed GPU busy under shared admission. [Null audit](../../data/tmp/specworld_substructure_v3_20261127/null/null.json) · [Fixed](../../data/tmp/specworld_substructure_v3_20261127/null/fixed.json) · [Whole](../../data/tmp/specworld_substructure_v3_20261127/null/whole.json)

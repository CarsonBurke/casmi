---
date: 2026-12-12
line: discovery
arm: atom-intervene
status: completed
result: "41712/38 view-zero RR .29677→.64053 intact, .52603→.66086 recovered. 41737/41 W1 −.00561 and H1 −.01922."
topics: inverse, neural-ranker, generation, training-recipe
code: scripts/discovery/atom_intervene.py
scratch: data/tmp/discovery_atom_intervene_20261212/
---

## 2026-12-12: atom-intervene (discovery)

[Donor-mask](../ideas/donor-mask.md) and [41675](2026-12-12_discovery_rival-mask.md) generated viable answers for 429 of 3,531 held leaders after withdrawing the correct entry. 140 won on native price before alias checks. [41565](2026-12-12_discovery_atom-events.md) K2 .86036 on listed-only internal but losses H1/NP500. Train this network against the joint set of 15 DB and up to 8 actual generated competitors. One intact observation for every owner with a payable answer, including naturally absent. Also include every successful target deletion, and thin random single-rank withdrawals independent of the target as controls for slate disruption. Use one in eight owners with a uniform slot selected by hash, excluding repeat slates and any without payable targets. This deliberately overweights recovered answers. No intervention, slot, graph address, rank, parent, group, origin or missing count given as a feature. Physical support and raw OOF native score on the same scale for all, centered by the best. Number of valid offers and nomination can indirectly identify selection. No originals with hash-held families in any training view.
Hold out the same families from all views. Select on full mean view-zero NLL. Predict intact .78, recovered .58 among payable, >.03 improvement on each vs native raw. Also test .25 updates to existing exposed leaders as 41565, +.003 history +.005 prospective +.002 W1 −.001 H1 −.003 NP500. Measure generated vs listed movements explicitly. A change in prior or competition set at serving can change results. Unit 3G 2 CPUs 31s .003 CPU-h ~1 GiB RSS vs .55 imports. Profile actual widths 96 updates plus widest, 6G host 20 GiB device 2 CPUs 65s .008 CPU-h 24 GPU-s ~3.4 GiB RSS vs 6s base 2.3 GiB anon plus .35 GiB incremental bank and real mixed gathering.

### 2026-12-12 · Exact label accounting

41700 after alias validation yields 456/3531, 147 both. Replaces pre-alias 429, 140. 41703 fixture passed, .48 GiB anonymous. All invalid zero placeholders become the graph store's −1 sentinel before gathering. 1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d released.

### 2026-12-12 · 41705 profile and release

54,441 intact, 6,942 recovered, 6,358 controls train. Held 3,537/456/418. 32.52s incl ~25s first calls across five widths, 32.84 CPU-s 2.86 GiB RSS 2.10 anon 13.44 device. L24/32 median 9.94/12.01ms ×678/358 per epoch. 24 × 1059 updates expect 344 GPU-s .096 CPU-h 3.1 GiB RSS vs 280s training, ~45s validation, 7s setup 2.1 anon. 5G host 17 GiB device 2 CPUs 512s with scheduling variance. Issuer 5G 8 GiB device 2 CPUs 54s 17 GPU-s .005 CPU-h 3 GiB RSS vs 12s CPU 2 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs ~10s 1 anon. Held assay 5G 10 GiB device 2 CPUs 59s 21 GPU-s .006 CPU-h 3.1 GiB RSS vs 7s setup plus 3 inference paths. Family-cluster paired SE. Compare native, graph, global, full, physical blank, rolled by 47, before list interaction. View zero. Full retained and withdrawn denominators also needed for search interpretation. Cannot identify efficacy on genuinely novel structures by deletion.

### 2026-12-12 · Issued measurements

The held direct starting price is poor. [41733](2026-12-12_discovery_mask-offset.md) conditional offset alone .64441 intact vs .27062 recovered. [41746](2026-12-12_discovery_atom-routing.md) holding origins fixed still loses .00182 W1.

Fit 333.97s epoch 9 selected NLL 1.668160. Assay reruns view zero with batch 32 vs 8. Internal held families at the final learner. Pooled upstream receiving folds can share supervision. Oversampled withdrawals and held intact rows must be read separately.

Held RR in order prior, graph, global, joint, empty, rotated and before competition. Then paired joint minus prior and family SE, joint first and share selecting edits.

- all 4411 0.32285 0.38255 0.44341 0.64444 0.43243 0.57355 0.56869 | +0.32160 ±0.00765 | 0.45772 0.37837
- intact 3537 0.29677 0.36009 0.42425 0.64053 0.41581 0.56625 0.55892 | +0.34376 ±0.00721 | 0.45066 0.35030
- retained 3531 0.29697 0.36037 0.42460 0.64123 0.41616 0.56679 0.55947 | +0.34426 ±0.00722 | 0.45143 0.35033
- recovered 456 0.52603 0.56223 0.58982 0.66086 0.56588 0.61898 0.62941 | +0.13483 ±0.01659 | 0.48026 0.66886
- control 418 0.32183 0.37660 0.44587 0.65962 0.42753 0.58579 0.58507 | +0.33780 ±0.01926 | 0.49282 0.29904
- natural 5 0.19333 0.20705 0.23413 0.25667 0.21389 0.27500 0.25556 | +0.06333 ±0.02809 | 0.00000 0.40000

Held 10.24 CPU-s 2.60 GiB RSS 1.85 anon 6.92 device reserved.


**intervene** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history -0.002577 [-0.010690, +0.006044] 16/13 | -0.00329 -0.00325 -0.00258 -0.00856 -0.00419 -0.00498
- prospective +0.001502 [-0.003335, +0.006287] 20/18 | -0.00164 +0.00016 +0.00150 -0.00273 -0.00185 -0.00155
- w1 -0.005606 [-0.011748, +0.000187] 16/6 | -0.00140 -0.00363 -0.00561 -0.00628 -0.00914 -0.00539
- h1 -0.019223 [-0.033304, -0.006830] 3/0 | +0.00421 -0.00022 -0.01922 -0.01581 -0.02343 -0.01138
- np500 -0.009602 [-0.018043, -0.001752] 9/3 | -0.00093 -0.00745 -0.00960 -0.01777 -0.01390 -0.01535

fit 328.49 CPU-s 2.86 GiB RSS 2.04 anon 13.44 device reserved.
issue 8.09 CPU-s 2.74 GiB RSS 1.94 anon 2.26 device reserved.
grade 10.76 CPU-s 2.47 GiB RSS 1.00 anon.


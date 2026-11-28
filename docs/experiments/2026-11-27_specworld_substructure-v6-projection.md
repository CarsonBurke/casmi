---
date: 2026-11-27
line: specworld
arm: substructure-v6-projection
status: completed
result: V5 k4/8/12/16 shared projections all missed both SwapGuard gates and lost 2.10–4.67 pp W1 donor-disjoint R@128. K8 gained 4.55 pp H1 R@128 (95% CI +.68 to +8.28 pp).
topics: architecture, shortcut-leakage, retrieval-recall
code: scripts/specworld/substructure_projection.py
scratch: data/tmp/specworld_substructure_v6_20261127/projection/
---

## 2026-11-27 · Light shared modes on frozen native V5

[V5 native](2026-11-27_specworld_substructure-v5-listwise.md) lowered archived permutation MRR to .095157 and matched rho to .28203. The [older V4 projection](2026-11-27_specworld_substructure-v4-swap.md) needed 32 modes to get matched rho below .12 and lost between .034 and .071 R@128 across W1 donor-disjoint, NP500 and H1 with exact variance scaling. Test whether the stronger native V5 weights need few enough shared modes to retain recall.

Learn the leading 16 eigenvectors of symmetric mean-centered right/wrong cross-covariance from the existing signed V4 fit-only matched controls. The wrong spectrum supplies its guarded analog context and uses the receiver's formula, as in native V5 fitting and evaluation. Audit controls and outer held spectra stay outside the fit. Apply orthogonal projection at k=4, 8, 12 and 16 to the original V5 query coefficients, leaving coefficients in the orthogonal complement unchanged. Test the same original coefficients as the native comparison. No nuisance regression, empirical mean subtraction at score time, variance scaling or source feature changes enter this diagnostic. H2 stays sealed.

Freeze both layout and benchmark criteria. Evaluate archived NP500 K64 permutation MRR ≤ .090 and matched fixed-right Spearman rho ≤ .12, alongside real K64 MRR and fixed-right null MRR. On all 8,261,601 true-formula drawings report all four arms against native V5 R@128 and the one percentage point absolute retention allowance. Predict that removing the first few modes will lower rho but may still miss the archive gate. The whole-slice read is mandatory even if none passes.

### Compute

No optimizer or new fingerprints. Replay 32,760 fit spectrum views in B192 BF16 (171×2 forwards), and form the approximate shared eigensystem with five symmetric thin covariance products, about .22 TFLOP in float32. A single forward is estimated at under one third of the V5 training step's 0.55 TFLOP of trunk arithmetic, or roughly 32–57 TFLOP total before masked donor work. At 100 effective BF16 TFLOP/s the arithmetic floor is below one GPU second, with control packing, graph launches and cold compilation expected to dominate the measured 25–55 s scoped wall. The two float32 logit arrays, on-device resident views and target store are about 2.1 GiB minimum. Declare 5 GiB VRAM, 3.5G host and four CPUs with a two-minute cap.

Evaluate CPU-only using one read of the existing packed r2 and CSR r3/AP catalogue shards (up to 5.55 GB) and five exact accumulated query scores per candidate and query pair. Projected slopes occupy about 530 MiB before the sparse scoring copy. The original four-lane V5 score spent 38 s in process with one spectrum slope per query and guarded Tanimoto. This read needs more sparse dot products but has no analog or source provenance pass. Allow 2.5 CPU minutes (~.042 CPU-hours), 3.5G host and two CPUs, with a three-minute cap. Persist the 512 KiB basis and compact query and K64 score tables only.

## 2026-11-27 · Result

None of the four light projections passed either fixed K64 threshold or the all-panel absolute recall allowance. Native reproduced all 74,361 fixed scores and all 3,390 V5 pure query placements exactly. The fixed matched Spearman denominator remained 495 usable pairs.

| Frozen V5 spectrum-only law | Right K64 MRR | Archive perm MRR | Fixed-right null MRR | Matched median rho |
|---|---:|---:|---:|---:|
| Native | .33337 | .095157 | .13259 | .28203 |
| k=4 | .33758 | .10671 | .13742 | .28095 |
| k=8 | .33182 | .10346 | .13532 | .28727 |
| k=12 | .33163 | .10719 | .14312 | .32537 |
| k=16 | .33357 | .10519 | .13932 | .29831 |

| Frozen V5 spectrum-only law | W1 strict R@128 | W1 donor-disjoint | NP500 | H1 | W1 prune misses |
|---|---:|---:|---:|---:|---:|
| Native | .79313 | .76941 | .83600 | .73377 | 71/111 |
| k=4 | .77449 | .74723 | .83400 | .77922 | 69/111 |
| k=8 | .77449 | .74839 | .83600 | .77922 | 69/111 |
| k=12 | .76023 | .72971 | .82600 | .76623 | 69/111 |
| k=16 | .75292 | .72271 | .82800 | .75974 | 67/111 |

Absolute deltas from native V5 R@128 on W1 strict, donor-disjoint, NP500 and H1 were −.01864/−.02218/−.00200/+.04545 at k=4, −.01864/−.02102/.00000/+.04545 at k=8, −.03289/−.03970/−.01000/+.03247 at k=12, and −.04020/−.04670/−.00800/+.02597 at k=16. K8 gained eight and lost one H1 truth (formula-cluster 95% CI +.00676 to +.08282) and gained 24 and lost 60 donor-disjoint W1 truths (CI −.03112 to −.01054). The top shared fit directions carry some transferable W1 ranking evidence. Removing them reverses part of the H1 dip while increasing archived null ranking. These observations concern orthogonal projection on centered right/wrong bit-logit covariance and leave other subspace estimators unresolved.

GPU job 28372 used 16,380 signed fit swap pairs and reached relative Ritz residual 6.37e−5. It took 33.6 s scoped, 26.1 s in process, 39.1 CPU-s, 2.04 GiB anon and 3.14 GiB device peak. Job-attributed GPU busy was 7.8% over the cold lease. CPU job 28377 reused one cached drawing stream for all five score laws, finishing in 51 s scoped, 44.5 s in process, at 2.19 GiB anon and 2.25 GiB resident peak. A fixture matched batched packed scores to a dense orthogonal projector at all four depths. H2 stayed sealed.

[Basis and fit receipt](../../data/tmp/specworld_substructure_v6_20261127/projection/basis.json) · [Fixed K64](../../data/tmp/specworld_substructure_v6_20261127/projection/fixed.json) · [Whole slice](../../data/tmp/specworld_substructure_v6_20261127/projection/whole.json) · [Digests](../../data/tmp/specworld_substructure_v6_20261127/projection/artifact-digests.sha256)

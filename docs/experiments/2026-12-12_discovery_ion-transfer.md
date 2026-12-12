---
date: 2026-12-12
line: discovery
arm: ion-transfer
status: completed
result: "38457 TRAIN 18,038 receiver owners. Adaptive vs original split 9.235% vs .847% of repeat signal and 99.09% vs 56.53% of ±11.2334 mDa shifts. 13,463 admit exact energy permutation. 38469 proves a joint mass-loss ambiguity."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/ion_transfer.py, tests/test_discovery_ion_transfer.py
---

## 2026-12-12 · Before any measurement

Records search for 38428, 2 ppm, same-adduct boundary and adjacent precision found the [single 99.09 boundary](2026-12-11_discovery_stem-scale.md), [frozen historical perturbation](2026-12-12_discovery_challenge-live.md) and [a writer coverage read](2026-12-11_discovery_writer-input.md). The [new mass partition](2026-12-12_discovery_mass-grid.md) maximizes local resolution under a representation budget. These findings leave open whether a higher-resolution embedding table identifies aliases at measurement scale. [Ion transport](../ideas/ion-transport.md) concerns the inverse representation. [Scan calibration](../ideas/cross-peak-mass-error.md) addresses a related uncertainty in physical forward models.

On signed TRAIN receivers only, score the geometry of the fine fragment channel before truncation. Never use structures, held labels, candidate scores or the reserve. For each measured singly charged fragment below precursor minus .55, contrast its routed bin at ±2 ppm with that at ±.0112334 Da (a small fixed, nominal-mass-preserving chemical-scale displacement where the shifts do not cross half-integers). Apply the latter regardless of nominal boundary, as a resolution probe without claims of physical availability. Average both signs, weight by normalized intensity with equal scan mass per owner. Empirically compare nearest preceding same-adduct acquisitions for each scan when precursors agree within ten ppm. Match peaks uniquely in both directions within five ppm, weight by geometric mean normalized intensity divided by owner scan count. These are likely repeat ions, potentially different species or CE, with no identity guarantee.

Report weighted incidence of different bins and normalized angular cost 1 − cosine between the two mass rows conditional on a change and across all measurements. Analyze the two fixed Structure and mass fits as weights only, no inference. Compare their crossed rows against adjacent and broadly permuted coordinates to test whether learning collapses spurious boundaries. Include an exact two-acquisition collision where all eight coordinates and the mass replacement agree but a physically informative conditional changes. This tests representability, not the prevalence of such collisions. Predict old → adaptive boundary incidence .02 → .30 at ±2 ppm, .50 → .97 at ±.0112334, .02 → .25 for repeats. I predict crossed-repeat cosine below .35 in both fits because initialization and parameter sharing differ from continuous encoders. A high learned cosine would undermine concern about splitting replicate measurements.

Use CPU only. Synthetic checks under cpujob 2 CPUs 4 GiB 42s, 3–14 CPU-s (.004 CPU-h), 1.1 GiB RSS against imports/JIT 2s/.50 GiB. One authenticated acquisition traversal under cpujob 2 CPUs 5 GiB 58s. Expected 10–30 CPU-s (.0084 CPU-h), 4.4 GiB mapped process RSS and 1.45 GiB sampled anonymous vs minimum 4s and .65 GiB anonymous for reading the approved physical stream, new partition, two verified checkpoint manifests and 256 MiB total mass rows. Accumulate sparse transition histograms and read the weights by memory map without executing a model. No new store. Retain reproducible script and results here.

### 2026-12-12 · Before access, symmetry support

Count receivers where at least one same-adduct acquisition pair has positive, distinct mean-energy bins and a different dominant non-intact m/z nominal coordinate. Exchanging just the recorded energy vectors gives a second assignment to the same measured peaks, leaves all eight pooling channels unchanged and changes which ion dominates at each of those energy bins. Predict >15% of receivers admit this witness. Collision energy might still be predictable from peak shape. A representational ambiguity does not establish a molecular mistake. Also report a matched precursor restriction within ten ppm.

### 2026-12-12 · 38449 and 38457

38449 passed three tests, including exact identity of the CSR bytes before and after the energy permutation on the released encoder and its adaptive replacement with a fixture grid. 5.98s pytest, .53 GiB sampled anonymous. 38457 read the signed [38350](2026-12-12_discovery_adaptive-fit.md) Structure and [38446](2026-12-12_discovery_mass-fit.md) mass tables. No downstream model execution. 12.49 process CPU-s, 11.30 scope CPU-s, 3.78 GiB process RSS, .68 GiB sampled anonymous. Inputs are the signed TRAIN measurement source, physical receiver assignment `9e3d5abee26f9718884e89174676567d2a682b5b9adbe87f94794c3f869861d9` and mass grid `4d0eaf8c51897288a162e678834678558c176ad54c1c44f4cc859d61d8cd536b`.

16,653,871 eligible fragments in 18,038 owners. 4,490,775 reciprocal window matches from 79,476 eligible scan pairs across 17,489 owners. 13,463 receivers (74.64%) admit the energy swap with different dominant nominal singly charged peaks, retaining all 13,463 when conditioning on precursor agreement within ten ppm. This is a count of observable inputs with at least one possible exchange. Different chemical labels are neither observed nor implied. The synthetic witness is a proof of lost information.

| Test | Old split | Mass split | Old crossed cosine | Mass crossed cosine | Old mean 1 − cos | Mass mean 1 − cos |
|---|---:|---:|---:|---:|---:|---:|
| ±2 ppm | .01716 | .16027 | .00343 | .12103 | .01710 | .14087 |
| ±.0112334 Da | .56533 | .99091 | −.05512 | −.00431 | .59649 | .99519 |
| Repeated windows | .00847 | .09235 | .00241 | .13253 | .00845 | .08011 |

These are mass-channel weights before the cap. Counts are independent of weighting. Unconditional adjacent-row cosine .01574→.02643, half-width shift baseline .00012→.00026. The learned table does partially align the repeat-prone boundaries in the new partition. The angular penalty is still 9.48× the coarse table's on empirical matches despite less splitting than forecast. Distinct chemical alternatives need not occur at the synthetic offset, and matched peaks are not verified elemental identities. The first learned projection may be compensated by other coordinates or later layers. This identifies a measurement tradeoff in one channel, with no numerical prediction of the withheld score from these measurements alone.

Reproduce with the registered 2 CPU, 5 GiB, 58s cpujob and `env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m scripts.discovery.ion_transfer --mass 3399248635034230cf3a4688f1b52051a8733cec0cf87874c637ecf24ad5bfaf`.

### 2026-12-12 · Three-precursor counterexample before running

No prior article matching the exact three-adduct and loss construction appeared in records search. Test a stronger algebraic failure. Take singly positive H, Na, K precursors p0,p1,p2 of a common neutral, each with one observed product. Use fragments (b,b+p2−p0,b+p2−p1) and their right rotation. Both the fragment multiset and exact loss multiset must coincide, while the matching changes in all three scans. Predict byte identities on both encoders with a fixture ordered grid and unequal conditional losses. This is an input-domain proof without an assertion about generated molecules. Re-run all tests with the original 2 CPU, 4 GiB, 42s fixture budget.

### 2026-12-12 · 38469

All four tests passed in 1.98s pytest, .44 GiB sampled anonymous. The right rotation preserved the exact loss multiset within 1e−12 Da floating arithmetic and all three CSR arrays byte for byte in both encoders while changing every fragment assignment. Any deterministic downstream map of the pooled input must identify this pair. [Interpretation and proposed replacement](../reports/opt-ions-2026-12-12.md).

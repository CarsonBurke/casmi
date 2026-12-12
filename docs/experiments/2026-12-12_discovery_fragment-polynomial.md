---
date: 2026-12-12
line: discovery
arm: fragment-polynomial
status: completed
result: "42035/37/38 held 4008 detector NLL 5.80086. RR@25 history +.00447 [.00151,.00808], prospective +.00249, W1 −.00118 H1 −.00345 NP500 −.00240."
topics: architecture, neural-ranker, forward-model
code: src/casmi/inverse/poly_cuda.py
scratch: data/tmp/discovery_fragment_polynomial_20261212/
---

## 2026-12-12: fragment-polynomial (discovery)

[41971](2026-12-12_discovery_atom-prism.md) a normalized free detector model NLL 8.39. [42004](2026-12-12_discovery_cohort-emission.md) .97265 measured isomers but .24672 fixed leading v13. [41382–90](2026-12-12_discovery_atom-bridge-store.md) and [41424](2026-12-12_discovery_atom-two-store.md) address low cut orders explicitly. Search percolation, stochastic cuts, generating function and characteristic function found no equivalent automated mass law. [Charge localization](../ideas/charge-localization.md) addresses which sites retain charge.
Test the [fragmentation polynomial](../ideas/fragmentation-polynomial.md). Given a tree, choose an initial site by its learned probability and retain each edge with a specified probability. Read the mass of the connected component of the starting site. No limit on boundary size. With F representing the component containing an atom and G its charge-weighted mass transform, combining child pair C,D with current parent A,B across open probability p yields A(1−p+pC), B(1−p+pC)+ApD. Add (1−p)D to the global transform to account for charge leaving the propagation tree. Initialize with each atom phase and its phase times charge, and finish with the root's G. Components containing charge can connect to a retained parent on either side. Exact for a tree independently of root. Cyclic bonds omitted only for the component process via four spanning trees, while all graph layers see the full molecular graph. A mixture over projected trees is not an exact percolation calculation on a ring. Begin with unshifted component masses on fixed frequencies, no per-boundary transfers. Extend to learned charge and hydrogen effects. Predict normalized generative likelihood and discrimination lift from chemistry after factoring learned background, sensitive to which edges are joined and to the charged site. Commit complete molecular predictions after operator and schedule checks.
Test CPU enumeration versus differentiable recurrence and chemical fixtures via 3G 2 CPUs 36s .003 CPU-h .9 GiB RSS vs .55 imports. CUDA complex forward plus adjoint unit tests, boundary lengths and grids, adversarial symmetry and singular factors. 4G 2 CPUs 4 GiB device 47s .004 CPU-h 13 GPU-s 1.6 GiB RSS vs 4s runtime, ~1s compilation, ~1 GiB framework. Predict FP32 output absolute error <.0001 on probability amplitudes, gradient absolute tolerance .0005 over small fixtures. Cost profile at real molecule frequencies after validation.

### 2026-12-12 · Detector design before training

14 CPU fixtures pass. 42014/17 test admission errors corrected by marking GPU and initializing Torch probe helpers. 42018 six GPU fixtures pass with complex adjoints, root-only trees, nonaligned tiles and singular factors. Remove deprecated stream wrapping and retest. Inject the charge-selected component into two complementary detectors. The first observes nominal atomic mass modulo 2048 with nearest integer bins on the observed ion. The second projects precise atomic masses modulo an incommensurate period of about 8 Da with ~4 mDa spacing. Apply a detector blur in Fourier space before inverting, renormalizing roundoff. Component mass in either coordinate is shifted by proton or carrier with hydrogen changes −3..3, normalized. A graph network predicts charge weights, edge transmission and shift probabilities conditional on observed precursor, charge, adduct and collision energy. Use three latent fragmentation regimes including a scaffold-preserving regime, and learn a shared background. Steering no per-ion abundance to these parameters. Conditional distributions are normalized on each detector separately. Their mean log probability is a composite, not a joint mass probability.
Sample an actual scan uniformly per owner, 128 systematic peak draws at original sublinear quadrature weights. No negative molecules. Training 61,952 FIT, choose on a deterministic acquisition of 4008 held families by composite NLL. 32 passes. Randomize the four tree choices during training. Predict held NLL <6.2 vs 7.625 uniform. Calendar-free cost decisions after measured profile. Compare complete, only fine, only nominal, no edge specificity (mean transmission), equal charge sites, fixed spanning tree and alternative spanning tree. Conditional effects with learned latent shifts and all remaining graph inputs held. Predict .25 prefix repair +.004 prospective +.004 history +.002 W1 +.002 H1 +.002 NP500 at effective 8 ions, tree variation >.001 W1. No confidence claim without support on common full comparisons. Primary inference averages across all variants before taking logs. Retain missing and padded. No protected use.

### 2026-12-12 · Initial device profile

42020 six tests pass in 2.72s on the current stream adapter. [42022](2026-12-12_discovery_poly-tree.md) signed postorders for 65,960 FIT positions and the five 15-wide exposures, every graph edge represented in the union. Some choices of tree are identical. CUDA operator uses explicit shared memory and stores both pre-merge messages for the adjoint, so singular subtrees do not require a special case. Fine rate 243.719 ticks per Da, 2048 cyclic positions, Fourier Gaussian sd 1.45 ticks. Simple nominal rounded m/z modulo 2048. Three retention regimes with shared graph states and adduct/carrier adjustments plus acquisition-only learned background. One FFT per lattice per owner after integrating latent paths. Hold first acquisition and first tree fixed at validation. Profile includes CUDA graphs, one pass through every shape, 32 representative steps, validation up to 96 per shape. 5G 2 CPUs 10 GiB device 103s .013 CPU-h 37 GPU-s 3.0 GiB RSS vs ~6s staging and 256×32×3×24×2050 evaluations at ≥64B per node, .05s at peak bandwidth, .9 GiB largest stored tile. Diagnose actual bandwidth and instruction costs. No accuracy claim before fitting.

### 2026-12-12 · Register variant

42026 confirms register stack maximum five. Replace per-lane shared memory of all atom states with a bounded shift register of live child messages. Save multiplication operands consecutively at each merge and recover primal and adjoint without division on reverse traversal. Only use with authenticated molecular postorder, one component with trailing padding. Repeat GPU tests with stack variants through L128 and 2050 frequencies. Same fixture CPU/GPU costs and 4 GiB limits. Profile full molecular path as 42025 alongside shared-memory implementation. Prefer the faster numerically matched one.

42028 10 tests pass, including 2050-frequency CUDA complex VJP at nonaligned tile sizes and max live stack. Pair 42025 real-path profile for the shared implementation with an interleaved comparison of captured detector gradients at L24/32/48 via scripts.discovery.poly_benchmark on up to 128 FIT examples each. Check max density error <1e−5 and gradient relative error <.01. Predict at least 1.6× from the stack implementation, 16 GPU-s .008 CPU-h 3 GiB RSS vs ≥6s staging, each path captures fixed buffers, 11 GiB device 5G host 2 CPUs 76s. Shared occupancy and backward memory traffic measured at the same batch and weights, with initial CUDA compilation excluded.

### 2026-12-12 · 42025/29

Corrected collision energy mean over up to six positive entries before profile. Shared profile 33 batches 3.58s incl capture, 14.73 process CPU-s and 3.97 GiB RSS, 3.32 reserved. Medians 6.57/7.87ms L24/32. Shared vs stack interleaved at equal weights median ratios 1.058×, 1.148×, 1.218× (L24/32/48). 8.94s, 13.98 CPU-s, 3.76 GiB RSS 2.21 anon and 5.32 reserved. Density error ≤1.87e−8, parameter gradient relative error ≤.000522. Use stack. Nominal atomic rounding can differ by one bin from final rounding. Fine projection has no nominal rounding. Main remaining analytic gap is memory traffic writing two complex pairs per merge, moving repeated atom phases across latent regimes and rereading both in the reverse pass.
Fit scripts.discovery.atom_lab poly. 32 × 242 updates expect 65 GPU-s .021 CPU-h 4.0 GiB RSS vs measured common concurrent ~46s work plus ~10s init and ~5s validation. At least 61,952×32×23×2050×3×64 bytes ~18 TB for current adjoint, ~10s at peak bandwidth. Device 7 GiB, 6G host 2 CPUs, 123s limit. Issue profile via scripts.discovery.poly_issue profile on all scheduled shapes ≤128 positions per bucket. Controls include rolling four trees under mean edge and equal initial charges separately. Host 5G 2 CPUs 9 GiB device 68s .007 CPU-h ~19 GPU-s 2.8 GiB RSS vs 41978 setup 6s and sparse unpadded single-acquisition transforms, largest 8192 candidate-atoms live.

### 2026-12-12 · Exposure budget

42036 all 5 profiles 4.89 CPU-s including setup. Per bucket up to 128 positions. Peak .996 GiB reserved. Full 55,919 candidates × each acquisition × four trees × three versions. 5G host 2 CPUs 6 GiB device 122s .017 CPU-h ~53 GPU-s 2.9 GiB RSS vs ~3s input plus about 2.4 million transformed detector pairs at ~10 μs per molecule per pass on the trained hardware, no materialized detector predictions outside a batch. Grade 5G 2 CPUs 54s .004 CPU-h 2.5 GiB RSS vs 41981 ~9 CPU-s. Column order graph/global/joint/independent/uniform/isolated/blind means fine, nominal, joint, equal transmission, equal charge, first tree and fourth tree. Code verifies both CUDA digests against the fit axis.

### 2026-12-12 · Issued measurements

Selected epoch 32. [Receipt](../../data/tmp/discovery_atom_poly_20261212/grade.json) 5428f8964f6e9c04cc34293fdb0253e09dbb557992c5f8859d07e294facb524b. Columns after bar as registered, excluding last tree. Transmission differences explain much of the improvement over the scalar on history. W1 remains negative using either detector or their mean. Normalized ion prediction has no explicit feedback from observed peaks about whether this molecule or a structural rival is plausible. This loss is compatible with miscalibration and substantial redundancy with v13 evidence. Follow [transfer](2026-12-12_discovery_fragment-transfer.md).
**poly** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.004469 [+0.001509, +0.008083] 1/5 | +0.00384 +0.00326 +0.00447 +0.00061 +0.00346 +0.00370
- prospective +0.002493 [-0.000343, +0.005445] 6/9 | +0.00261 +0.00317 +0.00249 +0.00120 +0.00206 +0.00241
- w1 -0.001183 [-0.004839, +0.001419] 2/2 | -0.00160 -0.00182 -0.00118 -0.00108 -0.00136 -0.00166
- h1 -0.003446 [-0.007861, +0.000042] 0/0 | -0.00075 -0.00324 -0.00345 +0.00189 -0.00279 -0.00235
- np500 -0.002403 [-0.007751, +0.002953] 4/2 | -0.00336 -0.00295 -0.00240 -0.00300 -0.00219 -0.00315

fit 58.71 CPU-s 3.07 GiB RSS 2.16 anon 3.88 device reserved.
issue 17.54 CPU-s 2.88 GiB RSS 2.06 anon 1.25 device reserved.
grade 8.86 CPU-s 2.55 GiB RSS 0.94 anon.


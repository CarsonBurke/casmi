---
date: 2026-12-12
line: discovery
arm: fragment-posterior
status: completed
result: "42060/61/62 held 4008 C .85159 vs A+B .83863 and raw .84986. B+D prospective +.01059 [.00528,.01594], W1 −.00329 NP500 −.02162 [−.03253,−.01195]."
topics: architecture, forward-model, neural-ranker
code: scripts/discovery/poly_folds.py
---

## 2026-12-12: fragment-posterior (discovery)

[42035](2026-12-12_discovery_fragment-polynomial.md) historical +.00447 W1 −.00118. [42041](2026-12-12_discovery_fragment-transfer.md) loss 5.75979. Records search Fisher and conditional fragmentation found [38684](2026-12-12_discovery_transfer-residual.md) surface context residuals, [reaction memory](../ideas/reaction-memory.md), no bond posterior inversion of the percolation process. Test [fragmentation posterior](../ideas/fragmentation-posterior.md).

Backpropagate measured log likelihoods through the probability of charge origin, edge transmission, H exchange, adduct shifts and the mixture. Gradients with respect to local logits give posterior minus prior statistics. Predict that a learner reading their alignment with local chemistry can beat direct likelihoods on isomers. Train on the 15 highest price FIT slots, forcing the answer for supervision when missing. Validate forced and natural membership separately. No new access to protected roles. Preserve the same physical candidates across controls.

Out-of-family feature generation for training. Split 61952 by next hash bit after the four-bit validation designation. Two models each see half and predict the complementary half. Hold 4008 out of all gradient updates. Fixed pass 32, no checkpoint choice from validation in feature extraction. Evaluate held and exposed panels with 42041 for full sample size. Also measure transfer at matched fold sizes before relying on that extrapolation. Predict each half achieves mean NLL <5.87. Same trainer, forward, kernels, acquisition draw and batching as 42041, 5G host 6 GiB device 2 CPUs 99s per fit, .012 CPU-h ~35 GPU-s 3.1 GiB RSS, minimum ~24s updates by 42041 and ~6s validation and staging. Two independent queue jobs.

### 2026-12-12 · Forward models

42045/46 trained 30813 and 31139 owners, held 4008 NLL 5.80088 and 5.79524. Parallel elapsed 58.22 and 58.39s (~29s each normalized to exclusive device throughput), 63.02/63.16 process CPU-s incl concurrent waits on device, RSS 3.04 GiB each, 2.14/2.16 GiB anonymous and 2.77 device each.
Features average four paired observations by crossing each of four trees with the corresponding midpoint quartile of acquisition index. This is approximate quadrature, not a Cartesian product. Use upward- and downward-oriented H logit gradients at opposite endpoints, summed across incident edges, and global shift and mixture evidence. Charge prior and gradient are native. Average with uniform weights including repeat acquisitions when few exist. A score function relates to posterior occupancy under each normalized detector separately and includes the derivative of the normalization term. No joint nominal/fine likelihood claim. Apply to the complete FIT slate, full model validation and one matched-size model on validation (select the opposite hash bit just as in training).
Test endpoint derivatives against a manual VJP on small controlled tree inversions, detector normalization and correct padding. GPU 4G host 5 GiB device 2 CPUs 54s .004 CPU-h 13 GPU-s 2 GiB RSS vs 42039 fixture and network construction. Cost profile on up to 8192 actual FIT positives from the validation and training schedules, 5G host 7 GiB device 2 CPUs 73s .009 CPU-h 18 GPU-s 3.2 GiB RSS vs 42040 setup and 32768 transforms.

42052 CPU tangent and GPU root symmetry tests both passed. 42054 profiles using real graph buckets from 8192 FIT positions, first tile repeated with and without capture. L24/32 cost 9.50/9.76ms per 128 live positions eager vs 5.69/6.36 captured with same scores. 9.71 CPU-s, 2.84 GiB RSS, 1.81 anon, 4.07 device. [42050](2026-12-12_discovery_poly-rivals.md) supplies 989400 positions. 42055 independent replay. Extract via scripts.discovery.poly_extract 6G host 2 CPUs 12 GiB device 155s. Predict 77 GPU-s .022 CPU-h 3.6 GiB RSS 7 GiB device vs ~53s necessary on profile rate, 6s common setup, ~1.5 GB packed atom writes plus graph capture. ~1.4 GiB device for compact local features, storing 32 FP16 channels once per atom and global features once per position. No positional feature, schedule address, tree origin or price. Held insertions 477/4008. Address validation and fit by original flat physical positions.

### 2026-12-12 · Discriminative test

Separate a structural score A (native graph and local prior probabilities, including scan context but no observed product masses), global score B (detector likelihoods, shifts, regimes and their score functions), and an increment D that reads local posterior gradients at each site. Predict A on its own, B on its own, A+B, then A+B+D with both logits detached in the last loss. Shared chemistry receives supervision from local and structural pathways. No slot or rank features. Use C=A+B+D for full validation. Primary complement to incumbent B+D, weight .25. Seven tapes A, B, B+D, D, A+B, C, fixed 8× mean detector log score from the same draws. Compare standalone C with A+B. Prediction internal conditional forced 4008 RR C>.73, C−(A+B)>.008, B+D >.56, using full emitter. Report unforced 3531 and forced 477. On exposed slates expect .25(B+D) history +.005, prospective +.006, W1 +.001, H1 +.001 and NP500 +.001 relative to existing anchor. No deployment without evidence across shifted roles. Use 16 epochs selecting CE on 4008 at full emitter size. Test atom permutation and padding invariance on CPU 3G 1 CPU 36s .003 CPU-h .85 GiB RSS vs imports. Profile 32 steps through each width 6G host 2 CPUs 13 GiB device 99s ~27 GPU-s .011 CPU-h 4 GiB RSS vs ~7s staging, 8192×15 candidates ×25 atoms ×5 graph blocks, packed resident features plus temporary activations.

42056 extraction 61.86 scoped CPU-s, 66.29 process CPU-s, 3.05 GiB RSS 2.02 anon 5.68 device. [Receipt](../../data/tmp/discovery_fragment_posterior_20261212/receipt.json) bd5800a1ee5009282388102aa609d517b9162303f15999106b1d5d0c371a389c. 42057 invariance and gradient isolation passes. 42058 trainer clock assertion expected the chemical projection to be named start, corrected for 42059. 33 steps and both validations 4.28s incl staging. L24/32 medians 8.58/10.77 ms. Fit 16 epochs, 6G host 2 CPUs 13 GiB device 108s. Predict 54 GPU-s .017 CPU-h 3.7 GiB RSS vs 37s profiled training + 6s staging + 6s validations. Issue in one pass on exposed data at five roles via cached evidence. 5G host 2 CPUs 6 GiB device 52s .006 CPU-h 12 GPU-s 2.8 GiB RSS vs ~5s setup and ~.3s classifier without gradients, host axis checks. Grade as 42047, 5G 2 CPUs 54s .004 CPU-h 2.55 GiB RSS vs 10.8 CPU-s.

### 2026-12-12 · Issued measurements

Pass 10 chosen on full-generator 4008 CE. [Receipt](../../data/tmp/discovery_atom_posterior_20261212/grade.json) e71a56ebfc10faa021b174eb960e3c69e5480290594f1fa3e4fc32fe7b2398b0. Each row follows the seven registered columns. Natural 3531 and forced 477. Matched uses complementary half-size emitters for validation. Full uses 42041, which has never seen held families in its optimization but selected pass by NLL on them. A single acquisition at a time sampled across four schedules.

- matched all 0.30229 0.82618 0.84057 0.50455 0.82728 0.84203 0.83191
- matched natural 0.30461 0.82867 0.84481 0.51436 0.82999 0.84616 0.83503
- matched forced 0.28511 0.80772 0.80917 0.43190 0.80715 0.81139 0.80880
- matched ce 2.60810 0.78630 0.71311 2.15978 0.77829 0.71160 1.17153
- full all 0.29804 0.84218 0.85572 0.50147 0.83863 0.85159 0.84986
- full natural 0.30063 0.84475 0.85822 0.50985 0.84210 0.85535 0.85520
- full forced 0.27888 0.82316 0.83721 0.43940 0.81292 0.82376 0.81034
- full ce 2.62140 0.71794 0.65273 2.16432 0.72220 0.66224 1.10187
The local increment adds .01296 to full C vs A+B, but the unlearned detector already achieves .84986. Strong improvement in NLL over raw is mostly calibration at the registered 8-ion scale. B+D without A performs best here. D alone moves less in the exposed contests. The strong prospective lift is accompanied by a clear NP500 loss with nineteen firsts spoiled and one rescued. This implementation does not justify a release. Test [actual cycles](2026-12-12_discovery_cluster-circuit.md).

**posterior** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.002326 [-0.004537, +0.008997] 11/8 | -0.00064 +0.00448 +0.00233 -0.00071 +0.00646 +0.00148 +0.00365
- prospective +0.010593 [+0.005283, +0.015940] 15/33 | +0.00167 +0.00800 +0.01059 +0.00447 +0.00956 +0.00974 +0.00374
- w1 -0.003285 [-0.009822, +0.002005] 9/7 | -0.00049 -0.00461 -0.00329 +0.00046 -0.00408 -0.00517 -0.00260
- h1 +0.001197 [-0.011687, +0.014538] 1/2 | -0.00095 -0.00058 +0.00120 -0.00170 -0.00785 -0.00538 +0.00304
- np500 -0.021622 [-0.032531, -0.011954] 19/1 | +0.00015 -0.01824 -0.02162 +0.00036 -0.01393 -0.01560 -0.00968

fit 43.58 CPU-s 3.15 GiB RSS 1.87 anon 4.54 device reserved.
issue 3.47 CPU-s 2.54 GiB RSS 1.68 anon 0.72 device reserved.
grade 8.74 CPU-s 2.55 GiB RSS 0.98 anon.


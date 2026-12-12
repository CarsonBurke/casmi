---
date: 2026-12-12
line: discovery
arm: exchange-loss
status: completed
result: "38328 TRAIN 18,038 supplied formula RR@25 .541350 vs .541350, Δ+.00000042 [−.001842,+.001843] simultaneous. Both correct 51 vs 49 of 169 matched, 124 vs 124 of 438 close."
topics: inverse, training-recipe, neural-ranker
code: src/casmi/inverse/exchange.py, tests/test_inverse_exchange.py
---

## 2026-12-12 · Predeclared conditional feature discrimination

[38151](2026-12-11_discovery_isomer-weights.md) got the assignment right for 130 of 175 matched measured drawings but chose both independently only 47 times. Subtracting a global query mean left that count unchanged. The [worst-direction objective](2026-12-11_discovery_pair-objective.md) improves pressure on the losing endpoint, but the whole-molecule margin gives no credit assignment between distinctive structural facts. With [rotation](2026-12-11_discovery_rotation-grade.md), 49/169 matched catalogue pairs had both choices right, the same count as on fixed draws. The [earlier architecture treatment](2026-12-11_discovery_isomer-energy.md) changed both normalization and precision. Records searches on distinguishing bits, structural contrast and isomer objectives found no balanced coordinate-wise exchange applied inside the same scorer.

### Frozen comparison

Add the [feature discrimination objective](../ideas/conditional-bit-exchange.md) to the intact paired catalogue control, one joint network. The four original diagnostics stay unchanged in slots 1–4. The rotating rival draw, pair margin, prevalence-adjusted ordinary bit BCE, optimizer, 24 passes and 1,680 updates are shared. Use 70,902 TRAIN fit owners, 424,020 measurements. Independent issue and grade handled by the parent experiment. All controls use the same 18,038 repeatedly inspected TRAIN receivers with supplied composition and 446 unavailable answers. No reserve, deployment, or leaderboard claim.

For one formula with n measured spectra in a batch and d varying fingerprint bits, select a varying bit uniformly. Select a positive and a negative measured endpoint uniformly within that bit. Let a and b be their pre-normalization evidence for this feature, obtained by subtracting the fit log odds from the full BCE logits. Optimize the mean of softplus(−a) and softplus(b). The evidence difference e = (a−b)/2 cancels any common feature preference. The offset h = (a+b)/2 is the shared preference on these two examples. At fixed e the loss is strictly minimized at h = 0 by strict convexity. For e > 0 both independent signs are right exactly when e > |h|. This decomposition is a mathematical property of these logits. It cannot establish chemical causality or ensure that every feature sign controls the final ranking. Catalogue scoring still uses the same normalized query and structure vectors plus the learned path.

Compute all pair expectations by counting feature occupancy once. If side t has m examples, each contributes n/(2 d m) times its logistic loss for this bit. So a batch group has n units of weight regardless of its size or motif prevalence. Ignore fixed bits, groups without a contrast and inactive rows exactly. This conditioning puts equal mass on the two states. A feature-only constant classifier minimizes the loss at zero even at 1-to-31 imbalance. An unmeasured rival cannot supply a fake opposite example. The existing retrieval and expanded denominators still expose it. Distinctive bits can be correlated or be hash collisions. Equal-prior local discrimination may conflict with the global auxiliary or amplify an acquisition artifact.

**Point predictions before fit.** RR@25 .5460 vs .54135 matched baseline, 55/169 both correct vs 49, 141/438 both over all close pairs, assignment change within three of baseline on the 169 and +.008 nearest win at ≥.80. The small [measured support](2026-12-11_discovery_isomer-coverage.md) of 1,723 close pairs at ≥.65 and 155 at ≥.80 limits direct learning. The intended read requires generalization of structural features. Compare with family/component intervals on the same full catalogue, nearest comparisons and matched measured choices. An assignment-only gain fails to demonstrate improved independent decisions.

**Budget.** CPU fixtures via cpujob one CPU, 3 GiB, 30s, no GPU, estimate 2–6 CPU-s (.0017 CPU-h) and .8 GiB RSS against 1.5s and .4 GiB minimum imports. Integrated GPU use owned by the round fit. At 1,024 owners and 9,216 bits, use one binary membership × bit matrix product for counts, 19.3 GFLOP and O(batch × width) workspace. No explicit pair × bit tensor, shared model forward. Estimate 1.5 GPU-s per full fit incremental cost and .35 GiB transient scratch versus ~.3s for counts, reading evidence and writing gradients at peak bandwidth, ~.08 GiB for count and derivative. Check against actual interleaved profile.

## 2026-12-12 · Exact objective checks

38304 passed 7/7 [fixtures](../../tests/test_inverse_exchange.py) in 1.12 pytest seconds, 2s under cpujob, .35 GiB sampled anonymous, .36 GiB resident with file cache included. FP64 values and gradients agree with explicit positive-negative pair enumeration. FP32 model gradients agree with paired control plus the separate enumerated term. All four control diagnostics match bitwise in FP32 and CPU BF16 autocast. At 256-to-1 prevalence a constant response gives equal and opposite total gradients. A second construction has the same normalized explicit score matrix before and after hiding a distinction and the new objective strictly prefers the version resolving both signs. Fixed bits, isolated groups and padding have zero gradient. Ruff passed.

Reproduce with `scripts/host/cpujob --threads 1 --mem 3G --time-limit 30s --name exchange-loss -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_inverse_exchange.py --tb=short`. [Challenge fits](2026-12-12_discovery_challenge-fit.md) own the new paired and joint treatments. The [independent grade](2026-12-12_discovery_challenge-grade.md) measures each against the same 38224 paired checkpoint.

### 2026-12-12 · Shared full fit

38315 completed all 1,680 steps. Epochs 2–24 averaged .6033s vs .5539s on the earlier 38224 pair control, a nominal 1.19s cost over 24 passes within the 1.5s estimate. They ran under separate admissions. Last-pass global BCE .06273 vs .06344, retrieval loss .01457 vs .01476, catalogue CE .04915 vs .05061. The sum of reciprocal-pair and structural losses fell from 2.446 to .450. No separate estimate of the structural loss is recoverable from the five original channels. [Direct mechanistic read](2026-12-12_discovery_exchange-read.md) uses separate TRAIN endpoints.

### 2026-12-12 · 38328 and 38329

The [matched grade](2026-12-12_discovery_challenge-grade.md) found RR@25 .541350336 vs .541349914, Δ+.00000042 [−.001842,+.001843]. Of 18,038 receivers, 1,934 improved and 1,866 declined. The .546 forecast missed. Nearest win at ≥.80 changed −.00533 [−.01967,+.00901]. All 438 close measured pairs gave 124 double wins in both arms, 8 gained and 8 lost. On 169 matched pairs assignment stayed at 132. Both independently correct increased 49→51, Δ+.01183 [−.03638,+.06005]. Intervals simultaneous across the five treatment changes for each metric and population. At the [individual feature level](2026-12-12_discovery_exchange-read.md), exchange improves independent signs and reduces shared preference cost. The magnitudes are much smaller than forecast. Independent labels for selected features did move the learned coordinate response. Those signs by themselves are an insufficient training target for ordering the complete candidate inventory.

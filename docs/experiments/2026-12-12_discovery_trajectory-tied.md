---
date: 2026-12-12
line: discovery
arm: trajectory-tied
status: completed
result: "38854 TRAIN supplied formula 18,038. Both RR@25 .578157 vs Structure .576972, Δ+.00118 [−.00396,+.00633]. Paid +.00649 [+.00213,+.01084]. Historical 845 mixed .177830 vs .182112."
topics: inverse, training-recipe, architecture, dev-panels, shortcut-leakage
code: scripts/discovery/trajectory_tied*.py
scratch: data/tmp/discovery_trajectory_tied_20261212/
---

## 2026-12-12 · Learn common mass updates from independent molecular contrasts

Records searches for fingerprint covariance, random projection, gradient alignment and isomer exchange found [38693](2026-12-12_discovery_trajectory.md) and [38684](2026-12-12_discovery_transfer-grade.md), plus [scan moments](2026-12-11_discovery_scan-grade.md). No matched intervention found. [38314](2026-12-12_discovery_acquisition-loss.md) counted losses at the 128-bin cap and [38348](2026-12-12_discovery_recurrence-spectra.md) demonstrated recovery of repeated coordinates. The polar update exposed substantial overfit including 57→47 independent wins in the combined optimizer trial despite a 133→142 change in correct assignment on the same 169 measured pairs. Conditional transfer on the search shortlist improves held-formula RR, chiefly via provenance. Its ion-only mechanism shows .84855 direction on 449 independent same-acquisition pairs. Can a spectral representation learn about those contrasts upstream of search?

[Transfer ion gradients](../ideas/ion-gradient-transfer.md) before the first shared hidden layer. Estimate a fixed low-rank linear predictor of molecular **differences within each formula**, over complementary FIT molecular families. Give the spectrum a learned low-rank correction from that predictor. If two mass positions imply the same fingerprint contrasts, changes to the shared factor transfer between them even when they occur on different owners. Preserve original input amplitudes and the original independent weight per mass. All extra learned input rows start at zero.

Use a fixed 256-dimensional sign sketch of the 9,216-bit, unit-norm molecular target. For each of four preexisting disjoint FIT family folds center these vectors within full composition and fold. For each observed coordinate form numerator sum(x · centered target) and denominator sum(x²). One full-power owner equivalent of ridge in the denominator. For each training query sum moments from only the three other folds. The served artifact sums all four. There is no direct contribution of an owner's own or its family's label to its correction features. Jointly train the same downstream network on all 70,902 owners with all 24 full passes, 32 rotated negatives and the existing paired objective. The correction is trainable, each lookup is fixed. Compare pooled bins alone, novel ion moments alone, both and unchanged Structure. Use one acquisition with the available 96 tuples per owner, no receiver during training. Predict supplied-formula RR@25 .586/.591/.597 vs .576972 on the whole 18,038 including 446 missing. Expect independent wins 59/60/63 of 169. Historical 845 retained mixed .191/.196/.201 vs .182112. All standalone score models, no public interpretation. Report family-adjusted uncertainty and 5,003 prior negative contacts separately.

**Measurements.** Retain 16 moments per nominal fragment and loss for each of 2,048 nominal integers, including continuous phase harmonics at 1, 4, 16 and 64 cycles / Da, energy, polarity and partner context. Preserve the 96 raw top scan-covered [tuples](../../scripts/discovery/rel_ions_encode.py) together. Signed contributions retain co-occurrence across differing adduct, energy or partner assignments to the same mass. A real loss is still possible when the top 96 exclude a weak ion or distinct tuples yield equal moments. First audit FIT raw tuples against the existing pooled fine channel. Count high-mass resolution collisions above 500 Da and any loss or collision at lower masses. Expect at least 1,000 of 70,902 FIT owners with measured high-mass values separate by ≥.010 Da in the same old coarse cell, and >10,000 with such a collision anywhere or at least one lost m/z in the 96. Also ask whether distinct raw mass locations appear preferentially on differing fingerprint targets among same-composition peers. Predict positive signal even at fixed nominal precursor. If support is small, interpret ion moments as broader contextual information. No outcomes before sealing.

**Cost.** Reuse signed four-fold bytes from [38664](2026-12-12_discovery_transfer-residual.md). CPU fixtures, fold authorization and support census via cpujob, 2 CPUs 4G cap 37s each. Expect 4–12 CPU-s / .0034 CPU-h and 2.2 GiB RSS, minimum ~1.9 CPU-s / .42 GiB for imports, .91 GB for the two signed input stores and ~2s for scanning ~45M observations. Analytical profile 2 × (fold statistics and complementary prediction) over 70,902 × 65,536 × 256 BF16 multiply-adds, 9.52 TFLOP, 37GB matrix traffic. Stream slices to avoid dense resident inputs. Forecast GPU profile 21–29s with 3 × 140 real updates, ~.009 CPU-h, 3.1 GiB RSS and 22.5 GiB reserved. Minimum 17.6s setup and warm from 38622, plus extra 436 MB authenticated inputs, dense statistics and scoring, and 2 extra full passes of those tensors. GPU cap 36s 2 CPUs 5G host, 26G VRAM priority 2. Full admission follows profile.

### 2026-12-12 · 38765 FIT resolution and 38783–38784 validation

6,652,999 FIT m/z tokens in 96-tuples. 69,468 m/z occurrences absent from the original pooled fine channel affect 33,094 owners. At least one occupied fine cell has within-owner span ≥.010 Da for 38,238 owners. The union reaches 52,527. High m/z was much rarer than forecast. Only 806 owners have any retained m/z ≥500 and 127 had such a collision there. Distinguish subcell mass over the full range. Runtime 2.47 CPU-s, 1.558 GiB peak RSS, 1.177 GiB sampled anonymous.

Within formula sort by FIT owner index, pair cyclically. 60,340 with another owner. Of the latter, 55,969 shared a pooled m/z cell among non-intact incoming ions. On 27,048 an incoming m/z is more than .010 Da outside the existing range of one shared cell. Mean full-bit Tanimoto on the directed pairs with zero such discrepancies vs at least one. For 1–3 matches .202/.197, 4–15 .210/.203, 16–39 .240/.219, 40+ .476/.380. Incoming count allows repeated scans. The counts indicate possible information, with different chemistry, repeatability and acquisition multiplicity all confounded. Only one of the 80,556 individual discrepancies was above 500 Da.

**Exact projection.** The appended weight matrix has two 256-dimensional channels. Holdout-complement predictions occupy these coordinates with the same dropout as the other inputs before one trainable map. Each correction vector r uses r / sqrt(1+4 ||r||²), so its norm cannot exceed .5. This limits a receiver with few measured neighbors or many mass repetitions. The nonlinear norm and additional tuple moments prevent folding all parameters into the existing 65,536 mass rows. The extra rows start at zero, preserve the previous input features, add 524,288 parameters (0.53%) and leave the learned candidate vector exactly the same shape. Each 16-vector per fragment and absolute loss carries an intercept, four pairs of phase harmonics with exp(−.5 (frequency × 2π × sigma)²) attenuation at sigma=max(.002, 5 ppm), signed polarity, tanh of mean CE centered at 30 over scale 15, product, partner phase at frequency four and CE interaction with frequency four. Preserve the sign of the loss, attenuate intact m/z and ignore near-zero loss. Sum within nominal cell using 21 fractional bits, then normalize each full row. The byte-signed family labels are used strictly for held-out statistics. Diagnostic before training, predict directional agreement >.57 on adjacent within-composition FIT peers for both representations. No use of answer-dependent features from any evaluation query.

38783 eight fixtures passed in 2.84s, .48 GiB sampled anonymous. 38784 fixed pin e2ca004b and source cdc2cebd, .44 GiB sampled anonymous. Exact complement test perturbs every target in one fold and requires bitwise equality of that fold's transfer outputs. Other checks distinguish energy partners despite identical marginals, enforce bounded output, identical initial projection, exact inactivity of the unused branch, high-mass response and collision counting.

### 2026-12-12 · 38790 fit profile

Two passes in each arm, 140 real updates each covering every width. No model published. 15.05s worker, 16.15 CPU-s, 2.608 GiB RSS, 1.594 GiB sampled anonymous, 14.96 GiB CUDA allocated, 21.20 GiB reserved. Upload 5.22s, extra loading and compression .854s, complementary regression and measurement .872s. Across the four FIT folds, direction on adjacent same-formula peers .808–.811 for pooled and .812–.814 for tuples. Both strict .625–.633 vs .635–.640. Assignment on those pairs .944–.951 vs .938–.944. This exceeds forecasts. Many of these are distant drawings, so do not compare directly to 169 hard receiver pairs. This comparison uses held-out family sketches of fingerprint differences and does not read receiver outcomes or any end-to-end rankings.

Warm passes 1.0581/1.0576/1.0576s. Measured lower bound ~76.2s training plus setup. Predict 90–104 GPU-s with controller, .029 CPU-h and 3.6 GiB anonymous, 4.1 GiB RSS with three complete CPU state dictionaries using 1.4 GB. Admit full through mlq priority 2, 5G host 23G device 2 CPUs 125s including cold variance. For catalogue profile and history, 4G host 8G device one CPU 25s. Predict 7–12 GPU-s, .0033 CPU-h and 2.9 GiB RSS each vs 38665's ~6s, 2.2 GiB and 6.34 GiB device, with an additional 111 MB signed tuple payload on catalogue. Full estimate 45–55 GPU-s solo, .0153 CPU-h, 129s limit at prior under-sharing throughput, exact numbers after profile. CPU grade only after frozen price publication, 2 CPUs 5G cap, 41s. 7–14 CPU-s and 2.5 GiB RSS vs prior measured 9.50/9.32 CPU-s and 1.388/2.393 GiB on the same amount of data.

### 2026-12-12 · 38805 incomplete publication

The 125s limit expired while writing weights. No producer receipt, fit receipt or price tape issued. The partial 841 MB weight file was unusable. Removed only the incomplete write, preserving the original [recipe](../../data/tmp/discovery_trajectory_tied_20261212/aborted-38805.json) separately. No change to FIT role or source. gpulog shows 38813 active over the final ~70s at 21 GiB total occupied. 3.4 GiB anonymous and 3.5 GiB resident, 8,203 memory.high reclaims, peak 1 CPU. The weight stream requires 1.40 GB additionally before hashing and releasing the file cache. Retain a single CPU, 6G host and 23G VRAM. Given 76s required device kernel time, up to 152s shared plus 14s controller and setup, 9s publication and 16s I/O variance, use 191s limit (.053 CPU-h bound). Predict 99–139 GPU-s and 3.5 GiB anonymous under sharing.

### 2026-12-12 · 38824 complete fit and 38842–38843 frozen issuance

[Frozen weights](../../data/tmp/discovery_trajectory_tied_20261212/fit/fit.json) dafdbc0daac1bf1c7a0e9556211af6ed8d0af93984951a4035db4bdb5e19ec57. The unchanged 1,680-step fits used 25.88/25.39/25.43s, full worker 85.49s, controller scope 89.95 CPU-s, sampled 3.389 GiB anonymous. Preparation and fitting of the extra matrices .743s and .856s. Final losses 2.895/2.930/2.909. 38834 passed 11 fixtures in 4.35s pytest, .50 GiB sampled anonymous.

38842 .621/.562/.552s per 32-tile profile, verified native first-tile and exact equality of the three physical projections. 2.430 GiB RSS, 1.565 GiB sampled anonymous, 7.138 GiB allocated and 8.627 GiB device reserved. The reservation exceeded the initial 8G forecast. Use 10G device with 4G host and one CPU. Forecast 45.91s full sweep and 52–58 GPU-s, .0162 CPU-h, 2.6 GiB RSS. Limit 129s including sustained GPU sharing as in 38670. 38843 historical 5.82s in worker, 8.55 CPU-s, 2.576 GiB RSS, 1.624 GiB sampled anonymous, 3.506 GiB GPU reserved.

### 2026-12-12 · 38848 historical read and hard pair diagnostic

[Historical input issuance](../../data/tmp/discovery_trajectory_tied_20261212/live/receipt.json) c8914db377a8546877e82c74136b315b05d8c80b8f397e57e27e0d414d81e165. [Grade](../../data/tmp/discovery_trajectory_tied_20261212/live-grade.json). 845 exposed historical questions, exact control replay. Retained mix .182112/.187223/.177527/.177830 for Structure/pooled/ions/both. Pooled Δ+.005111 [−.014175,+.022674] vs Structure, ions −.004585 [−.025698,+.012676], both −.004282 [−.023981,+.013135]. Bonferroni intervals over seven paired effects. Expanded .146952/.150456/.143627/.144058. No known contact families, retained .211447/.214167/.202630/.204887. Masked .263996/.261223/.240396/.262898. Matched formula and active-bit count 3,841 pairs, native .67051/.66020/.65508/.65357. 8.87 CPU-s, 2.438 GiB RSS and .981 GiB sampled anonymous.

Records search for paired phase diagnostics found no matched raw test. On the 438 close and nested 169 acquisition-matched reciprocal pairs examine the **fixed transfer vectors themselves** vs fingerprint sketch differences. Use the same physical candidate at each endpoint as the exchange judge and the exact frozen projection matrices. No learned neural forward. For a diagnostic remove the fine phase terms (16 and 64) and remove contextual features (energy, polarity, partner phase and their interactions) separately before normalizing and applying the original basis. Predict assignment .62–.73 and both .22–.29 for the 169 matches. Removing high frequencies or context changes assignment by <.04. If this is near chance despite .94 assignment on neighboring training peers, the high number partly measures the peer mix and cannot explain local transfer. Also compare the RMS scale of the added direction and base projected hidden state at the first linear layer. Use CPU 2 CPUs 4G cap 41s via cpujob. Expect 6–15 CPU-s (.0042 CPU-h), 2.5 GiB RSS. Minimum .4 GiB imports plus 111 MB raw and ~100 MB pooled input and ~130 MB active matrices, 200 GFLOP for 5 projections and 1.4 GB digest. No price changes or model training.

### 2026-12-12 · 38847 and 38854 exact catalogue read

[Issued](../../data/tmp/discovery_trajectory_tied_20261212/issue/scores.json) 915b82f803c1d9bbcd640a3e6892e029570b3a8bf9fe8bac9126ee0ca542ff23, [grade](../../data/tmp/discovery_trajectory_tied_20261212/grade/grade.json) 3e765de76bd861403f4cec4ebac5d6fd218ede9fc07bd0e71d33ee55fd47c397. Full supplied-formula TRAIN development, all 88,171,434 prices each. The primary score did not resolve a gain. 4,096 family draws and simultaneous intervals across seven effects per metric. The historical result above is on different, short candidate lists and a different acquisition distribution.

| Arm | RR@25 | Change and simultaneous 95% | First | Paid @25 | Assigned /169 | Both independently | Both catalogue first |
|---|---:|---|---:|---:|---:|---:|---:|
| Structure | .576972 | | .456204 | .868001 | 133 | 57 | 27 |
| Pooled | .575351 | −.001621 [−.006668,+.003426] | .451796 | .870717 | 137 | 52 | 23 |
| Ions | .573891 | −.003081 [−.008341,+.002179] | .449191 | .871078 | 140 | 50 | 17 |
| Both | .578157 | +.001185 [−.003956,+.006326] | .454818 | .874487 | 133 | 56 | 26 |

All three point forecasts were too optimistic. Both changed paid @25 by +.006486 [+.002131,+.010841]. RR interaction +.005886 [−.000865,+.012638]. RR for 2,931 unseen formulas .538675→.549643, for 5,003 negative-contact keys .637685→.635810, for 12,589 covered never-contacted keys .573285→.575728, for ≥.80 similarity .379529→.394583 and width ≥10,000 .542507→.534415. Subsets overlap, with no multiplicity correction across the subsets.

38847 sweep 41.959s including 4.216s reads, 46.89 CPU-s, 2.442 GiB RSS and 1.463 GiB anonymous. Reserved 8.627 GiB. 38854 8.35 CPU-s, 1.365 GiB RSS and .676 GiB sampled anonymous. The original 169 matched paired decisions were independently reproduced for all four models.

**Follow-up.** After observing higher paid @25, measure exact stable deterministic retrieval at 25/64/128/256 via counts of greater prices and earlier equal prices on each owner. Verify every Structure top-128 target slot physically against the fixed [38539](2026-12-12_discovery_rel-issue.md) shortlist. Forecast +.0035 at depth 128 for Both, with a wider interval than needed to prove .003. Use 12-contrast simultaneous family bands. CPU 2 threads 4G 41s, ~5–14 CPU-s (.0039 CPU-h), 1.8 GiB RSS vs 2s/.5 GiB imports, one principal pass over 352.69M FP32 values and reference digests.

### 2026-12-12 · 38863 deterministic depths and 38869 direct probe

[Stable comparison](../../scripts/discovery/trajectory_tied_depth.py) reproduced every original Structure target slot from the fixed 128-position release exactly. Zero-based rank counts all strictly greater FP32 prices and earlier exact ties, with all 446 absent targets kept as misses. The effect at depth 25 largely disappeared at 128, below forecast.

| Depth | Structure | Pooled | Ions | Both | Both in/out | Δ fraction and simultaneous 95% |
|---|---:|---:|---:|---:|---|---|
| 25 | 15,657 | 15,706 | 15,712 | 15,774 | 517 / 400 | +.00649 [+.00185,+.01112] |
| 64 | 16,463 | 16,462 | 16,499 | 16,506 | 294 / 251 | +.00238 [−.00128,+.00605] |
| 128 | 16,850 | 16,850 | 16,874 | 16,869 | 201 / 182 | +.00105 [−.00204,+.00415] |
| 256 | 17,143 | 17,126 | 17,163 | 17,146 | 116 / 113 | +.00017 [−.00221,+.00254] |

[Direct projection](../../scripts/discovery/trajectory_tied_probe.py) compares the pre-neural vectors to the independently sketched unit fingerprints. These scores have no trained comparison head. Assignment means a positive sum of the two correct-direction margins. Directional counts average the two endpoint signs. On 804 distinct owners weighted equally, the additional inputs in Both contribute first-layer RMS .01293 vs .04679 from original rows, ratio .2764, joint .04832. Numerical replay casts the measured vectors through BF16 and uses CPU FP32 products, with a fixed-point sum inside the continuous features.

| Projection | 169 assignments | 169 both | 169 direction | 438 assignments | 438 both | 438 direction |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 112 | 15 | 89.5 | 266 | 42 | 228.5 |
| Ions | 109 | 18 | 92 | 262 | 62 | 242 |
| Ions, no context | 106 | 18 | 90.5 | 259 | 57 | 234.5 |
| Ions, no 16/64 per Da | 103 | 13 | 89.5 | 252 | 51 | 237.5 |
| Ions, nominal only | 100 | 13 | 88 | 246 | 42 | 228 |

For the acquisition-matched 169 pairs, RMS of half the sum of correct-direction margins (response) .00445/.00442 for pooled/ions, vs .01832/.01975 for half the difference (shared preference). The raw ion response is much weaker than its offset on this close subset. Both-correct counts fell well below forecast. Neither these diagnostics nor the observational FIT peer counts establish a ceiling. 38863 used 4.07 CPU-s, 1.340 GiB RSS and .577 GiB sampled anonymous. 38869 used 9.17 CPU-s, 2.421 GiB RSS and 1.758 GiB sampled anonymous.

### 2026-12-12 · Are 256 sketch dimensions limiting the direct comparison?

Records search on random projection and collision yielded no identical attempt. After 38869, test the underlying transferable signal before concluding the pressure on the first layer was unhelpful. Restrict to its 169 matched same-formula pairs. For a fixed candidate pair let d denote their unit-fingerprint difference in 9,216 dimensions. In the direct comparison compute the held-out response to d by projecting each of the 70,902 normalized FIT fingerprints on d, then centering within its own composition and family fold, then applying the exact observed-input ridge sufficient statistics. Repeat with P Pᵀ d for the original 256-coordinate sketch P in the same arithmetic. This order avoids constructing a 65,536 × 9,216 matrix. The two responses compare the unnormalized predictor, so both strict wins and directional rates remain invariant to a positive scalar per spectrum. Assignment can differ from the normalized-vector read in 38869. Reproduce the original sketch decisions within two pairs to allow for BF16 summation and promotion before interpreting. Diagnostic only with all prices frozen, no offers, learned fit or grade modified.

Forecast 256→full improves directional count by 4–10 of 169 and assignment by 8–15. Unit fixture through cpujob 2 CPUs 4G, 37s, .002 CPU-h vs .001 CPU-h for imports and ~1 GiB RSS. Full CPU read 4 CPUs 5G cap, 124s. Forecast 50–176 CPU-s (.049 CPU-h) and 2.7 GiB peak RSS, ~1.9 GiB anonymous. Minimum .91 GB for authenticated raw inputs, ~.45 GiB imports, ~220 GFLOP dense target projections, ~38M ×338 nonzero products, plus the measured moments for 6,652,999 raw tuples. Compute only active query support for each cell. Use CPU here to avoid holding a GPU during repeated input validation. No persistent arrays.

### 2026-12-12 · 38906 exact 9,216-coordinate check

[Direct full contractions](../../scripts/discovery/trajectory_tied_exact.py) used all 70,902 FIT targets, immutable donor fold and composition, 326 distinct receivers and 11,616 active ion coordinates. The 256-dimensional control reproduced all four old strict-double and directional counts exactly. Rank crossings below are before applying the spectrum-specific positive saturation factor. The factor cannot change either endpoint's sign. The two variants share all inputs, response geometry, normalization of individual fingerprint vectors and signs. No neural training, control mixing or new candidate prices.

| Measurement | Representation | Assignment /169 | Both | Direction | RMS response | RMS offset |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Sketch | 116 | 15 | 89.5 | .01137 | .04861 |
| Pooled | Full bits | 116 | 16 | 90 | .00750 | .02561 |
| Raw ions | Sketch | 111 | 18 | 92 | .01788 | .07999 |
| Raw ions | Full bits | 111 | 16 | 91 | .01313 | .04284 |

The forecast large gain from avoiding the sketch failed. Offsets shrank in full coordinates, but still dominate the response. This limits the case for a larger sketch with this estimator. The direct arithmetic does not test end-to-end training on raw moments as independent features. 38904 all 22 trajectory fixtures passed in 3.73s pytest with .50 GiB anonymous. 38906 67.97 CPU-s, 2.003 GiB RSS and 1.556 GiB sampled anonymous. Only active receiver coordinates needed a dense covariance, avoiding the full 65,536 × 9,216 product.

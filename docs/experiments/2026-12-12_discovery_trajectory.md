---
date: 2026-12-12
line: discovery
arm: trajectory
status: completed
result: "18,038 TRAIN supplied-formula RR@25 vs Structure .576972. Support .577529 Δ+.00056 [−.00355,+.00467], polar .543590 Δ−.03338 [−.03927,−.02749], joint .546624. Historical 845 joint .185850 vs .182112."
topics: training-recipe, inverse, architecture, dev-panels
code: scripts/discovery/trajectory_weights.py
scratch: data/tmp/discovery_trajectory_20261212/
---

## 2026-12-12 · Can a better optimizer learn evidence which a larger network missed?

Records search for Muon and modded-nanogpt found [earlier forward-model improvements](2026-10-01_legacy_forward-model-modded-nanogpt-recipe.md), with several simultaneous changes. [Catalogue rotations](2026-12-11_discovery_rotation-grade.md) gained .009814. [The Structure fit](2026-12-12_discovery_adaptive-fit.md) at 99.64M parameters gained .01529 over a smaller structure tower. [The learned score](2026-12-12_discovery_tower.md) previously showed a narrow linear participation ratio despite broader spectral encoding. [Density](2026-12-11_discovery_density.md) supplies no evidence on this optimizer. Search for SparseAdam found nothing. Test whether the normalized score wastes most of its intermediate directions and whether learning at common mass bins distorts rare evidence.

Inspect only the fixed 38350 checkpoint and its physically isolated 70,902 FIT observations. Measure squared singular value participation, with channel-wise input second moments and independent-coordinate linear surrogates. No nonlinear decoder, cross-input covariance, normalization, or new ranking is inferred from these algebraic diagnostics. Predict participation below 250 of 1,024 for the learned product vs above 350 for explicit on unweighted input. Expect support variation of >10,000 between common and rare cells and some mass rows never reached in FIT. Count support as distinct fitting owners per cell.

CPU audit via cpujob 2 threads, 4 GiB, 32 s. Predict 4–13 CPU-s (.0037 CPU-h), 1.65 GiB RSS, .85 GiB anonymous. Floor .36 GiB simultaneous mapped model and .36 GiB role inputs, ~2 GiB weight file digest and 3 × 137 GFLOP for three input Grams plus smaller products. No GPU. Reader input tensors stay in immutable role stores. Additional fits and scope to be registered before training.

### 2026-12-12 · 38602 weight audit and intervention

[Static values](../../data/tmp/discovery_trajectory_20261212/weights.json) under [38350](2026-12-12_discovery_adaptive-fit.md). Linear participation on equally weighted coordinates was 541.92 for the mass map, 93.34 after the explicit head (much lower than my >350 forecast), 147.17 after the query map and 52.24 after the learned structure product. Reweighting by measured FIT squared input power gives 645.61 / 269.58 / 144.38 / 53.35. Two limitations may coexist. The learned surrogate concentrates energy, and weakly supported rows can carry arbitrary response. Of 65,536 mass rows, 19,325 are unvisited with median fitted RMS .03775 versus initialization .04. For 1–9 visits, 9,211 rows have median .06037 vs .03678 on the 894 rows with ≥10,000 visits. Those rare rows represent .37% of input power in FIT. Precursor cells alone have 6,512 unvisited of 8,192. Maximum support 66,569. Neither mass-row size nor linear participation proves what the ranking loss will do. Cost 8.148 CPU-s, 1.913 GiB RSS and 1.11 GiB sampled anonymous. Difference vs forecast includes the temporary weighted mass map. The static source later labels adjacent-pair zip truncation explicitly.

Use a fixed 2×2 design with the 38350 control from the [same physical input](2026-12-11_discovery_fit-projection.md), exact architecture, losses, schedules, 24 visits and 32 rotated rivals. Full exposures, no receiver for fit, no reserve. Every point below is an independently trained, indexable single model except the first which reuses the unchanged signed control. Estimates are uncertain by at least .01 for the supplied-inventory panel and .02 for the historical 845. Evaluate all pair contrasts and factorial interaction against signed controls. Score all 88,171,434 positions on 18,038 TRAIN owners with formula given, including 446 misses and 5,003 receiver keys met as negatives, then the separate 845 exposure-limited menus. No public interpretation.

| Arm | Intervention | Predicted RR@25 | Predicted 845 mixed | Matched independent wins /169 |
|---|---|---:|---:|---:|
| Structure | Original | .576972 measured | .182112 measured | use control |
| support | Sparse observation confidence | .581 | .198 | 53 |
| polar | Paired momentum scales and polar updates | .589 | .200 | 57 |
| joint | Both | .593 | .218 | 59 |

Support. For each token let k=(sum v²)² / sum v⁴ over its FIT owner weights. This is the effective independent count under an input-power surrogate. Use sqrt(k/(k+c)), where c = 70,902/(1,024 × 10), for the amplitude learned per cell. c is one expected encounter within the nominal Adam first-moment horizon. A repeated dominant acquisition in few molecules may carry less transferable information than its raw occurrence count suggests. Treat the coefficient as an inductive bias on the full parameter and its update. Apply it to inputs during training and fold it into the embedding at publication, with exact zero on unobserved cells. Compact those zero rows out of the training multiplication and restore the physical vocabulary at inference.

Polar. Keep AdamW on token and fingerprint axes, scalars, vectors and heads. On the six hidden MLP matrices and square query comparison map use two velocity estimates at different scales, inspired by [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) local snapshot 4ea6b937337a4889b8cfe3f38a93d120048d8f71. Equal blend of .85 and one-epoch EMA, with .9 Nesterov lookahead. Apply the established [Polar Express](https://arxiv.org/abs/2505.16932) coefficients in the local optimizer. Use the [Moonlight](https://arxiv.org/abs/2502.16982) update scale .2 sqrt(max(rows, cols)) times Adam's schedule. Preserve identical decoupled decay. [NorMuon](https://arxiv.org/abs/2510.05491) addresses nonuniform row norms. Our first test isolates the polar and timescale change without per-neuron second moments. The expected gain comes from responding to multiple independent spectral contrasts. A testable counterexample is increased linear rank without better matched decisions.

CPU unit fixtures, registration and post-fit static reads each under cpujob 2 CPUs 4 GiB, 34s. Forecast 2–8 CPU-s (.0022 CPU-h), .9 GiB RSS, floor 1.5 CPU-s and .36 GiB imports before loading real payloads. GPU profile only for cost and parity, two physical epochs of all arms via mlq 2 CPUs, 5G host, 26G device, 36s. Forecast 15–25 GPU-s and .006 CPU-h, ~3 GiB RSS, 2 GiB sampled anonymous, 17 GiB device allocated, 23 reserved. Floor from 38347 ~5.7s shared upload and three 1.05s passes for each of two epochs before additional arithmetic. Each polar step costs ~.35 TFLOP on 13.6M dense coordinates. Full fits forecast 90–116 GPU-s, .032 CPU-h and 4.0 GiB anonymous vs ~75s for three baseline fits and ~1.12 GiB saved weights alone. Final admission follows measurement.

### 2026-12-12 · Fit preflight

38615 identified float64 narrowing in the fixture polar map. Promote accumulation to at least FP32, preserving double fixture precision. 38620 passed all seven fixtures, 2.32s pytest, .45 GB anonymous. 38616 plan superseded by 38619 before GPU allocation. Plan 4e00d89d and source cf283eaf. 38622 normalized error 2.85e−6 against independent fused-step formula. Compressed 46,211 observed mass rows padded to 46,336. Every arm used all four widths and exactly 140 real profile updates without publication. Warm .99219 / 1.25872 / 1.19595 s per 70 batches. Upload and preparation 8.42s, worker 17.59s, 2.58 GiB RSS, 1.774 GiB sampled anonymous, allocated and reserved device 14.416 and 20.533 GiB. Lower bound from measured computation 82.72s for 24 passes plus upload, controller and serialization. Predict 97–105 GPU-s and .03 CPU-h, 3.8 GiB RSS, ~3.5 GiB anonymous with controller and 1.114 GiB weights. Submit full fit as 5G host, 23G device, 2 CPUs, 129s limit including cold I/O variation.

Issuance on all 88,171,434 receiver comparisons and the 845 historical archive uses those standalone checkpoints with the primary whole-structure score, graph and ion policy unchanged. Independent issue and grade after sealing. [38460](2026-12-12_discovery_mass-issue.md) used the same shapes. Forecast 7–11 GPU-s and .003 CPU-h catalogue profile, followed by 43–54 GPU-s and .015 CPU-h full. Lower bound 3s for ~25 GB cold sequential reads per pass on a 7 GB/s disk plus 1.7 PFLOP dense candidate maps and >1 GB score publication. Expect 3.6 GiB RSS, 1.45 GiB sampled anonymous, 9 GiB device. Profile 2 CPUs, 5G host and 12G VRAM, 23s limit. The historical issue cost is dominated by imports and tape validation, ~5–9 GPU-s and .003 CPU-h vs 3.3s issuer overhead, 2.7 GiB RSS vs 1.1 GiB weights mmap. Use 4G host, 8G VRAM, 2 CPUs and 22s. CPU grades and postfit reads through cpujob, 2 CPUs with 5G, 41s. Forecast 6–20 CPU-s each, ≤.0056 CPU-h, 2.45 GiB RSS vs 1.1 GB FP32 tape and ~2s imports.

### 2026-12-12 · 38638 fit and 38665 catalogue profile

[Frozen fits](../../data/tmp/discovery_trajectory_20261212/fit/fit.json) b5b9e9a7a34af9d4d6ef1336789dd0f719a7628a5445031fe7d8d2497398a54c. 1,680 updates each in 24.17/30.37/28.72s. Final fit losses 2.935/2.218/2.256. Worker 91.93s, CPU 96.65s, 2.99 GiB anonymous. Profile on 96 of 2,540 tiles, original 20,785,817 candidate representatives. Exact native checks passed. .593/.590/.553s including .093/.072/.074s reads on three 32-tile windows, 2.20 GiB RSS, 1.122 GiB sampled anonymous and 6.34 GiB reserved. Expect 45.93s sweep, 51–59 GPU-s in total, .017 CPU-h, 2.3 GiB RSS and 1.2 GiB anonymous. Admit priority 2 with 1 CPU, 3G host, 8G device, 69s limit based on this profile and 38460. Newly measured times supersede initial estimates.

### 2026-12-12 · Full sweep admission correction

38670 reached the third progress mark (12.58M of 20.79M) and expired at 69s before writing any prices. Peak 1.1 GiB anonymous and .99 CPU. gpulog shows 38669 active throughout the reported samples, 368–500 W with 80–100% GPU activity. The short profile missed sustained GPU sharing. Retain backfill at 3G host, 8G VRAM, one CPU. At the measured 12.58M in ≤69s, forecast ≤114s shared wall, .032 CPU-h, single-job minimum still ~46s sweep. Use 129s limit including cold variance. The historical release and its separate judge have completed, with no bearing on frozen score issuance.

### 2026-12-12 · 38682 and 38693 complete supplied-formula catalogue

[Issued](../../data/tmp/discovery_trajectory_20261212/issue/scores.json) 6856d6d7066df9ab8691f9c15afd9921ed1622f6b8a0137d782aa0841a0af7ba. [Grade](../../data/tmp/discovery_trajectory_20261212/grade/grade.json) 016148df200532a36eea3a800aea4519240c3405e5692961b228f437cd82849e. All 88,171,434 slots per network measured. Exact comparator replay of original 38350 ranks and counts. Original 18,038 TRAIN development, 446 absent and 5,003 correct keys in prior rotated negatives. No admission or reserve use. Primary simultaneous 95% bands over seven effects per metric from 4,096 molecular family draws. The checkpoints were training treatments and were scored alone.

| Arm | RR@25 | Change vs Structure and simultaneous 95% | First | Recall25 | Exchange assignment /169 | Both independently /169 | Both first /169 |
|---|---:|---|---:|---:|---:|---:|---:|
| Structure | .576972 | | .456204 | .868001 | 133 | 57 | 27 |
| support | .577529 | +.000557 [−.003553,+.004666] | .455677 | .870274 | 133 | 53 | 24 |
| polar | .543590 | −.033382 [−.039272,−.027492] | .419780 | .848930 | 136 | 53 | 20 |
| joint | .546624 | −.030348 [−.036393,−.024303] | .422580 | .852090 | 142 | 47 | 22 |

Support on 2,931 formulas absent in FIT gained .006745 [−.001949,+.015438] in that slice's three comparisons. On 12,589 covered keys never in rotations gained .001420 [−.003678,+.006518]. Conversely, on 2,881 menus with at least 10,000 entries support lost .006245. These exploratory slices have many comparisons. Polar lost .04179 on 5,003 keys encountered as negatives and .03122 on 12,589 never encountered. The paired interaction of support and polar was +.002477 [−.004057,+.009011].

[Static read](../../data/tmp/discovery_trajectory_20261212/post.json) 1c72bbead6c8031ab8d13cf6f89e39610cc3aef08c5609349a3ccb09d9e70a58. At 1–9 observations support shrank median row RMS .06037→.02731. Zeroing all 19,325 unobserved rows did not materially change aggregate retrieval in this joint intervention. FIT power weighted explicit participation 269.58→278.22/50.36/50.21 for support/polar/joint. Unweighted explicit 93.34→87.97/111.22/98.73. Learned product 53.35→53.91/52.08/52.12 with power weighting. Optimizing the hidden maps with this polar update plus the paired momentum, schedule and scale produced lower training loss, much narrower explicit directions under measured power and worse generalization. Actual activation rank is still unidentified by this linear analysis. In 169 measured close pairs, more joint relative preferences survive subtracting a shared offset, while fewer win independently. These counts offer a potential next diagnostic, with raw offsets, real covariances and nonlinear responses measured explicitly. They cannot identify the source of a shared preference.

### 2026-12-12 · 38666 and 38677 historical transfer

[Issued](../../data/tmp/discovery_trajectory_20261212/live/receipt.json) 326b5c50b4d32dd3a704a8b1d46629eda895b65dd4b3ab9bf0dd068c86943bd3. [Historical grade](../../data/tmp/discovery_trajectory_20261212/live-grade.json) 2d2518f9c00a21bfe371d92d1cce3d8e7f5a24d2f548373e29636be74f958eb5. Previously exposed 845, fixed .85 member + .15 masked RR@25, exact control replay. Family bootstrap 4,096 paired draws, historical pointwise 95% intervals.

| Arm | Member | Masked | Retained mix | Δ mix and 95% | Expanded mix | No known family contact retained |
|---|---:|---:|---:|---|---:|---:|
| Structure | .16766 | .26400 | .18211 | | .14695 | .21145 |
| support | .17300 | .25487 | .18528 | +.00317 [−.00726,+.01315] | .14970 | .21447 |
| polar | .17140 | .24017 | .18171 | −.00040 [−.01559,+.01538] | .14565 | .21146 |
| joint | .17574 | .24314 | .18585 | +.00374 [−.01217,+.01888] | .15050 | .21051 |

On 3,841 same-formula same-bit-count comparisons for 713 owners, native rates .67051/.67055/.63543/.65128. Mean fingerprint BCE on the 792 supported targets .10347/.10245/.10907/.10749. Ranking on these short menus shifts far less for polar than the complete-catalogue read suggests. Keep Structure unchanged. These are development probes with fixed lists and earlier training exposure, insufficient to forecast leaderboard credit.

**Cost.** 38682 41.72s sweep including 5.88s reads on 2,540 tiles, 234,695,464 rectangular comparisons per arm. 44.35 CPU-s, 2.249 GiB peak RSS, 1.149 GiB sampled anonymous and 6.340 GiB reserved. 38693 CPU grade 9.50 CPU-s, 1.388 GiB peak RSS, .752 GiB sampled anonymous. 38687 static 18.13 CPU-s, 2.274 GiB RSS, .984 GiB sampled anonymous. 38666 historical issue 3.97s in worker, 6.62 CPU-s, 2.395 GiB RSS, 1.278 GiB sampled anonymous, 3.814 GiB reserved. 38677 historical grade 9.32 CPU-s, 2.393 GiB RSS, .889 GiB sampled anonymous. 38695 all nine fixtures passed, 4.25s pytest, .52 GiB anonymous. CPU timing from usage.process(), sampled anonymous from usage.Scope().

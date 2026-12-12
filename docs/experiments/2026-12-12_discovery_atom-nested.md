---
date: 2026-12-12
line: discovery
arm: atom-nested
status: completed
result: "41933/68/69/72 held 4411 strong .78985 full .79839. Conditional .25 W1 +.00051 [−.00047,+.00138], prospective +.00361 [+.00095,+.00651]."
topics: inverse, neural-ranker, instrument-shift, training-recipe
code: scripts/discovery/atom_nested.py
scratch: data/tmp/discovery_atom_nested_20261212/
---

## 2026-12-12: atom-nested (discovery)

[41652](2026-12-12_discovery_atom-weak.md) erasing low-amplitude matches at inference changes W1 by .00038, H1 .00322 and NP500 .00148. Weak ions still participate in learning and all global embeddings and in the competition for total peak influence. [41756](2026-12-12_discovery_atom-repriced.md) mixed K2 .84147 intact and .44498 recovered, harms incumbent. [40362 and correction](2026-12-12_discovery_recurrence-contrast.md) concern windowed rates on repeated fragments. Search conditional weak, peak thinning and scan trajectory found no twin posterior experiment on these inputs. Latent-collision-energy and 2026-11-29 Forward-v5 physics-v3 treat missing energy. Here the signed quadrature carries the measured summary per scan but omits which peaks were seen together.
Learn conditional posterior increments on real observations as they are revealed. Train the same physical classifier twice at shared prices and shared structure embeddings. Keep major peaks above or equal to 1% of sampled maximum and their scan context, then use the full sample. Preserve the common acquisition frame, sample size, threshold and induced sampling of stronger ions. Suppress all information from the weak sampled positions in the first branch after sampling. Learn per-scan contextual interactions including cross-scan mass agreement, comparing within-scan and pooled attention. Recompute visible statistics and ion weights on just the included ions. The logit difference predicts conditional evidence if both posteriors are calibrated. No independence assumption between the two measurements. This conditional ratio need not be incremental over v13 which can itself see low-abundance signals.
Use [41740](2026-12-12_discovery_atom-repriced.md) prices and K2 geometry. Select on joint NLL across 16 passes with the same decay schedule. Predict within schedule RR gain over strong .017 and NLL drop .05. Predict .846 intact .457 recovered. Exposed assessment on exact frozen 15-way slates, compare .25 conditional, full and strong updates with default and no external price. Predict +.002 W1 +.003 H1 +.002 NP500 +.005 prospective +.002 history for conditional, larger full gain prospective, smaller W1. Distinguish coordinate evidence from preserving learned embeddings while suppressing matching only. CPU tests masking and attention, 3G 2 CPUs 38s .003 CPU-h ~1 GiB RSS vs .55 imports. Profile and budget after scan integration.

41915 passed three key and gradient tests, 41918/19 branch construction and CPU/interpreter checks. Accumulate 64 owners in subbatches of 32 through L32, 16 through L64, 8 at L96. This shrinks the auxiliary contrastive pool. Full optimizer unchanged. Profile 96 updates plus extreme widths on both observations. Estimate .014 CPU-h ~43 GPU-s incl cold shapes, 3 GiB RSS vs 41740 7s load, 96×~17ms, 2.1 anon. Host 5G 2 CPUs device 13 GiB vs 13.44 previously for L96×64 single branch, here bounded at 1024 owner-atoms vs 6144 with double spectral interactions. Limit 115s for compiling and possible 41908 concurrency.

41921 cancelled unstarted, 13 GiB plus 41908 and display would block the queue. Shrink simultaneous B×L bound from 1024 to 768, B16 up to L48 and B8 longer, shorten auxiliary contrastive groups accordingly. Four or eight substeps still apply one optimizer update per 64. Estimate 5.6 GiB storage plus 2×.125×8 GiB live and ~2 GiB workspace & CUDA. 12 GiB device, same host and wall cap.

41925 cancelled before start. Controller reserves 3 GiB VRAM plus display, so 12+17 is over nominal capacity. Dense geometry occupies less than 6.76 GiB for the three-store 41886 verification. Here only two stores survive append, and 1/8 of the longest atom work per branch relative to 41740. Forecast ~10 GiB including CUDA, use 11 GiB declaration, unchanged code. Concurrent fits may more than double elapsed cost. No reservation for other draws.

41927 98 updates and 75 validation rows captured all shapes, 17.76s 18.01 CPU-s 3.06 GiB RSS 2.35 anon. Memory pressure at staging was page cache, 2.32 GiB file. Only 8.16 GiB reserved. Shared median 56.6/61.0 ms L24/32 vs 10.0/12.0 ms single branch alone. Test increasing common groups to 32, L48 and L64 to 16 (1024 owner-atoms upper bound), keeping L96 at 8. Expected 42/48 ms shared, ~23 GPU-s .007 CPU-h 3.1 GiB RSS 9.5 device, 6G host 2 CPUs 11 device 67s. Use wider groups if faster, largest 96 shape unchanged, active memory measured and warm.

41930 98 steps 6.56s vs 9.14. 39.11/43.81 ms common, 8.40 GiB vs 8.16 reserved. 3.00 GiB RSS. Test fully saturated B64 L24/32 and B32 L48, keep L64/96 B16/8 to bound maximum to 2048. Expect 32/37 ms and ~10.4 GiB given <.3 difference for 256 extra B×L. 6G 2 CPUs 11 device 66s .006 CPU-h ~19 GPU-s ~3.1 GiB RSS. Use fastest observed at common shapes.

41930 uses 14.94 CPU-s, 2.24 GiB anon. 41931 fully saturated 31.13/36.32 ms same traffic, also 75.89 ms for 21 L48 steps. 13.14s elapsed 13.60 CPU-s, 2.95 RSS, 2.23 anon and 9.50 reserved. Use saturated. Forecast full 16 passes 650 GPU-s .184 CPU-h 3.1 GiB RSS beside transport, 6G 2 CPUs 11 device 822s vs 16×35.7 training at measured medians plus validation ~4s/pass and ~8s setup. Use the complete selected internal assay (strong and full paired, erasure, assignments) 6G 2 CPUs 11 device 76s .008 CPU-h ~24 GPU-s 3.1 GiB RSS vs ~8 setup and ~7s comparisons. Issue via atom_dynamic_issue 6G host 2 CPUs 9 GiB device 93s .012 CPU-h ~35 GPU-s 3.3 GiB RSS vs 41904 5.88 CPU-s for two versus seven reader calls plus two acquisition variants. Grade atom_dynamic_grade 5G 2 CPUs 54s .005 CPU-h 2.6 GiB RSS vs 41905 10.97 CPU-s. Capture exact archive addresses.
Independent review clarified information set includes normalized sampled amplitudes and strong multiplicities. Signed exposed field order graph / global / joint / independent / uniform / isolated / blind means full update / strong update / full minus strong / match alone / increment without scan-local attention / increment remaining after matching / increment computed without external prices. All added with .25 in these fields. The field named full uses coefficient 1 on the increment, standalone ranks the increment but with provisional price present in calculating contrasts.

### 2026-12-12 · Issued measurements

Selected checkpoint on pass 8 of 16. Held NLL strong 1.03032 full .96594. Held full rises to 1.13045 at end despite a further fall in training full from .89043 to .50148. Final learner overfits. Smaller RR improvement than predicted. The paired rerun below uses a different batch size.

Fit 634.90s epoch 8 selected NLL 0.965944. Assay reruns view zero with batch 32 vs 8. Internal held families at the final learner. Pooled upstream receiving folds can share supervision. Oversampled withdrawals and held intact rows must be read separately.

Held RR in order prior, global plus price, strong only, joint, empty, rotated and erased weak lookup. Then paired joint minus prior and family SE, joint first and share selecting edits.

- all 4411 0.60694 0.65297 0.78985 0.79879 0.63573 0.73555 0.79196 | +0.19186 ±0.00586 | 0.68125 0.03967
- intact 3537 0.64441 0.69038 0.83029 0.84009 0.67358 0.77728 0.83198 | +0.19568 ±0.00608 | 0.74385 0.02290
- retained 3531 0.64519 0.69118 0.83131 0.84107 0.67434 0.77815 0.83293 | +0.19588 ±0.00609 | 0.74511 0.02294
- recovered 456 0.27062 0.31547 0.42847 0.44553 0.30004 0.37674 0.43214 | +0.17491 ±0.01281 | 0.14693 0.18640
- control 418 0.65673 0.70464 0.84191 0.83470 0.68169 0.77379 0.84577 | +0.17796 ±0.01729 | 0.73445 0.02153
- natural 5 0.20988 0.23690 0.25833 0.30190 0.24048 0.29524 0.30190 | +0.09202 ±0.03023 | 0.00000 0.00000

Held 11.02 CPU-s 2.59 GiB RSS 1.88 anon 6.93 device reserved.


**nested** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.000686 [-0.002378, +0.004733] 1/3 | +0.00008 -0.00089 +0.00069 +0.00085 +0.00155 -0.00097
- prospective +0.003611 [+0.000946, +0.006508] 3/11 | +0.00496 +0.00179 +0.00361 +0.00358 +0.00320 +0.00184
- w1 +0.000506 [-0.000471, +0.001383] 0/1 | -0.00268 -0.00132 +0.00051 +0.00008 +0.00046 +0.00049
- h1 +0.001835 [-0.007971, +0.011443] 1/1 | -0.00607 -0.00536 +0.00183 +0.00337 +0.00183 -0.00157
- np500 +0.000159 [-0.000072, +0.000550] 0/0 | -0.01126 -0.01106 +0.00016 +0.00033 +0.00116 +0.00019

fit 629.38 CPU-s 2.47 GiB RSS 2.24 anon 9.50 device reserved.
issue 17.95 CPU-s 2.72 GiB RSS 1.93 anon 3.42 device reserved.
grade 11.91 CPU-s 2.47 GiB RSS 0.95 anon.

Six secondary columns use the last declared order without blind. For N-free O≥4 (253 W1 questions identified on the signed 845 full roster) −.000165 conditional. Prospective simultaneous interval [−.00063,+.00785]. Retained NLL change conditional vs matching-only by row order +.00124/−.00631, −.00639/−.00424, −.00387/−.00623, +.00220/−.00295, +.00036/−.00220. All five improve under matching-only and three worsen under the increment attributable to context and weighting only, with a fourth worsening on W1. Pooled attention retains most conditional ranking gain. No established advantage over 41652.

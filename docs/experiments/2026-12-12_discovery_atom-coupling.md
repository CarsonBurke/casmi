---
date: 2026-12-12
line: discovery
arm: atom-coupling
status: completed
result: "41634/44/46 assignment contrast .85706 internal, W1 −.00179 [−.00610,+.00151], NP500 −.00295, prospective −.00053."
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_coupling.py
scratch: data/tmp/discovery_atom_coupling_20261212/
---

## 2026-12-12: atom-coupling (discovery)


Search spectrum swap, conditional prior and permutation residual gave [41577](2026-12-12_discovery_atom-unprior.md) graph-only removal insufficient. [41625](2026-12-12_discovery_atom-placebo.md) paired difference of the real K3 score against a within-owner rotation mean improves W1 by .002 and H1 by .00185 but loses NP500 .00302. All are exposed controls. Train the paired difference directly as a potential term with zero expected update under random matching of ions to structural witnesses. The original learned graph, global and chemical scores cancel additive offsets identically, preserving only how much assignments of complementary fragments to individual ions matter. Rotate by uniform nonzero offsets in training, deterministic offset 47 at inference. No absolute position features. Same K3 native 15 choices and splits as 41589. Compare against full uncorrected scores and released price, direction-reversal control and count. Predict .817 internal, +.005 W1, +.005 H1, +.001 NP500, +.000 history, +.005 prospective. Need consistent transfer without harming listed/nonmember choices. Profile ~15 GPU-s .005 CPU-h ~3 GiB RSS vs 6s setup 2.2 anon. 6G 2 CPUs 18 GiB device 49s for 96+ high length steps. Test equal signal and equated witness cancellation by unit fixture 3G 2 CPUs 31s .003 CPU-h 1 GiB RSS vs .5 imports.

### 2026-12-12 · 41632/33

Rotation and shared offset cancellation fixtures pass. Warm training 10.17/11.76ms L24/32, 98 steps 2.74s with graph captures. 11.08 CPU-s 3.00 GiB RSS 2.25 anon 13.04 device reserved. 20,376 steps plus validation ~274 GPU-s .078 CPU-h 3 GiB RSS vs 220s measured warm training 6s setup and ~40s validation. 5G 16 GiB device 2 CPUs 346s. Issue 5G 9 GiB device 2 CPUs 58s ~21 GPU-s .006 CPU-h ~3 GiB RSS vs 6s setup 2.1 anon. Grader 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 10s ~1 anon. Standard control labels independent = real uncancelled, uniform = opposite shift residual, isolated = average of two corrections.

### 2026-12-12 · Issued measurements

Epoch 13 internal NLL .67014. Fit 282.67s. Uncancelled W1/H1/NP500 +.00422/+.01696/+.01116. This comparison includes different effective scale.

**coupling** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.001703 [-0.004120, +0.007457] 9/7 | -0.00126 -0.00341 +0.00170 +0.00186 +0.00137 +0.00158
- prospective -0.000527 [-0.005084, +0.003929] 19/14 | -0.00028 +0.00239 -0.00053 +0.00288 +0.00079 -0.00051
- w1 -0.001793 [-0.006095, +0.001507] 5/3 | -0.00126 -0.00343 -0.00179 -0.00601 -0.00132 -0.00197
- h1 -0.003800 [-0.008881, +0.000466] 0/0 | -0.00125 -0.00303 -0.00380 -0.02076 -0.00540 -0.00321
- np500 -0.002953 [-0.008248, +0.001643] 4/1 | -0.00072 -0.00476 -0.00295 -0.01411 -0.00462 -0.00527

fit 277.79 CPU-s 3.01 GiB RSS 2.22 anon 13.04 device reserved.
issue 13.48 CPU-s 2.97 GiB RSS 2.07 anon 2.25 device reserved.
grade 9.25 CPU-s 2.54 GiB RSS 1.04 anon.

### 2026-12-12 · Correction to relative effects

The uncancelled changes vs anchor in the signed grade, fourth auxiliary column, are −.00601/−.02076/−.01411 on W1/H1/NP500. The +.00422/+.01696/+.01116 in the previous paragraph are the paired score differences of cancellation minus uncancelled, not uncancelled minus anchor. Thus cancellation helps over the uncancelled control on those panels, though both lose to the anchor.

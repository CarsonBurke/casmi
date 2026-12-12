---
date: 2026-12-12
line: discovery
arm: atom-coupling
status: planned
result: unknown
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_coupling.py
scratch: data/tmp/discovery_atom_coupling_20261212/
---

## 2026-12-12: atom-coupling (discovery)


Search spectrum swap, conditional prior and permutation residual gave [41577](2026-12-12_discovery_atom-unprior.md) graph-only removal insufficient. [41625](2026-12-12_discovery_atom-placebo.md) paired difference of the real K3 score against a within-owner rotation mean improves W1 by .002 and H1 by .00185 but loses NP500 .00302. All are exposed controls. Train the paired difference directly as a potential term with zero expected update under random matching of ions to structural witnesses. The original learned graph, global and chemical scores cancel additive offsets identically, preserving only how much assignments of complementary fragments to individual ions matter. Rotate by uniform nonzero offsets in training, deterministic offset 47 at inference. No absolute position features. Same K3 native 15 choices and splits as 41589. Compare against full uncorrected scores and released price, direction-reversal control and count. Predict .817 internal, +.005 W1, +.005 H1, +.001 NP500, +.000 history, +.005 prospective. Need consistent transfer without harming listed/nonmember choices. Profile ~15 GPU-s .005 CPU-h ~3 GiB RSS vs 6s setup 2.2 anon. 6G 2 CPUs 18 GiB device 49s for 96+ high length steps. Test equal signal and equated witness cancellation by unit fixture 3G 2 CPUs 31s .003 CPU-h 1 GiB RSS vs .5 imports.

### 2026-12-12 · 41632/33

Rotation and shared offset cancellation fixtures pass. Warm training 10.17/11.76ms L24/32, 98 steps 2.74s with graph captures. 11.08 CPU-s 3.00 GiB RSS 2.25 anon 13.04 device reserved. 20,376 steps plus validation ~274 GPU-s .078 CPU-h 3 GiB RSS vs 220s measured warm training 6s setup and ~40s validation. 5G 16 GiB device 2 CPUs 346s. Issue 5G 9 GiB device 2 CPUs 58s ~21 GPU-s .006 CPU-h ~3 GiB RSS vs 6s setup 2.1 anon. Grader 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 10s ~1 anon. Standard control labels independent = real uncancelled, uniform = opposite shift residual, isolated = average of two corrections.

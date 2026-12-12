---
date: 2026-12-12
line: discovery
arm: atom-origin
status: completed
result: 41597 .97496 internal, prospective +.00588 [+.00067,+.01111], W1 −.00742 and NP500 −.01243 simultaneous [−.02471,−.00016].
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_origin.py
scratch: data/tmp/discovery_atom_origin_20261212/
---

## 2026-12-12: atom-origin (discovery)


Search peak ownership, ion assignment loss, per-ion supervision and noise contrastive found no exact matches. [41581](2026-12-12_discovery_atom-reciprocal.md) balanced measured blocks gave .97256 internal but NP500 −.01414. [41577](2026-12-12_discovery_atom-unprior.md) graph prior removal alone insufficient. [41183](2026-12-12_discovery_v13-scalar-audit.md) Forward per-ion readout contributed on common keys. Force a local model to price every observed point independently under proper conditional log loss, retaining intensity, charge, mass and CE. No cross-peak attention, position, scan summary or graph-only prior. Normalize against other measured spectra with the same formula during training. Each observation receives the same sampling mass after 41581 quadrature and scan selection. The implied point distribution is the sampled one. Measurement platform and energy can remain shortcuts. Shared negatives are not independent.

Same 52,061 owners, identical measured choices and epochs as 41581. Primary loss mean ion source NLL. Also train an aggregator using detached point predictions, differences from competing hypotheses, and measurement descriptors. It learns spectral dependence without changing the ion likelihood. Fixed controls include simple averaging, no relative channels, and replacing learned event weights with counts. Train global fine spectrum reconstruction and association as auxiliary representations, never supply whole-scan features to the ion predictor. Compare leading native 15 on all five prior policies. No protected roles. Predict internal .947 RR, .55 single-ion NLL vs 1.68 constant, .25 W1 +.002, H1 +.006, NP500 +.001, +.003 prospective, +.002 history. Need consistent improvement on hard incumbent alternatives. Predict learned vs mean direction strongest on large scans. Cost CPU tests 3G host 2 CPUs 32s .003 CPU-h .9 GiB RSS vs .5 imports. Profile 96 steps + all widths on same hardware as 41579, predict 13 GPU-s .004 CPU-h 2.9 GiB RSS vs upload 6s 2.1 GiB anon, 4G 2 CPUs 10 GiB device 46s.

### 2026-12-12 · 41595/96

CPU per-point counterexample passes, .55 GB anon. 96 updates 2.06s including cold graph capture. Warm medians 4.65/5.15ms lengths 24/32. Use same 19,536 steps and selection on held complete-block aggregate NLL. Estimate 120 GPU-s .035 CPU-h 2.9 GiB RSS vs ~95s observed dense + 6s upload, 2.1 GiB anon. 4G 8 GiB device 2 CPUs 157s. Mean score control occupies independent, global uses global vector only, uniform and isolated use fixed readout without posterior or other-structure information respectively. Graph score is identically zero. Issue atom_challenge_issue origin with additional count. 41586 5.59 CPU-s, expect 12 GPU-s .004 CPU-h ~2.8 GiB RSS vs 5s upload ~2 GiB anon, 4G 8 GiB device 2 CPUs 39s. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs .95 anon 8.6s reference.

### 2026-12-12 · 41597/41607/08

41596 profile 6.50s 6.70 CPU-s 2.70 RSS 2.00 anon 5.45 reserved. 41597 selected epoch 19 .97496 joint .96138 global .62055 zero graph. Training single-point NLL 1.11373 there vs 1.65742 on initial profile, substantially higher than the .55 forecast. Whole-block NLL .08853 on validation. Point prediction includes intensity and acquisition and is trained under the actual sampled distribution. It cannot be read as unconditional chemical yield. Fit 07c3902fb3f7d777e8b4b361e4a4070c657abe1b7181c824c13336a8153603e4. Issue 38c2933914157b755d0e0de27c997ac73f38a2bb30468481d3914e057fb6f392.

| panel | .25 all delta [95%] | lost/restored heads | vs mean | vs counts |
|---|---:|---:|---:|---:|
| history |+.00312 [−.00448,+.01105]|11/12|+.00488|+.00615|
| prospective |+.00588 [+.00067,+.01111]|16/29|+.00527|+.00304|
| W1 |−.00742 [−.01502,−.00118]|11/7|+.01120|+.00108|
| H1 |−.00282 [−.01565,+.00870]|2/1|+.01624|+.00966|
| NP500 |−.01243 [−.02113,−.00490]|12/2|+.01297|+.00745|

The point effects vs averaging and count-only agree in direction on all five panels. Removing relative cues at the aggregator improves W1/H1/NP500 by .00616/.00410/.01065, while hurting database slates. No submission. 118s training 116.54 CPU-s 2.73 GiB RSS 2 anon 5.45 reserved, issue 5.74 CPU-s 2.69 RSS 1.93 anon 1.86 reserved, grade 10.11 CPU-s 2.54 RSS .92 anon.

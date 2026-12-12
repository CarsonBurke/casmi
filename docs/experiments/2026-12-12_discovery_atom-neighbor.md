---
date: 2026-12-12
line: discovery
arm: atom-neighbor
status: completed
result: "41799/41801/02 ion accuracy .74303 NLL .47149. History +.00250 [+.00051,+.00483] prospective +.00106 W1 −.00116 NP500 −.00394"
topics: forward-model, training-recipe, neural-ranker
code: scripts/discovery/atom_neighbor.py
scratch: data/tmp/discovery_atom_neighbor_20261212/
---

## 2026-12-12: atom-neighbor (discovery)

[41774](2026-12-12_discovery_atom-amplitude.md) predicts which peak gets which intensity .694. [41597](2026-12-12_discovery_atom-origin.md) normalizes an ion against measured isomers. Search decoy mass and mass translation found no direct equivalent. Charge retention located [40670](2026-12-12_discovery_charge-localization.md). Instead of conditioning on which two peaks are present, estimate per-ion density along a symmetric finite set of chemical mass differences, conditional on measured intensity. Same architecture as 41774, using intensity input and one scalar output. Real versus translated m/z at fixed precursor, observed acquisition and intensity. Symmetric interior domain restricted to single charge, both endpoints m/z ≥30 and loss ≥1. This does not ensure chemically feasible formulas. Decoys can occur elsewhere in the same scan. A discriminative prior for common formulas can be shared by all candidates. Control by neutralizing physical matches, reversing the observed choice, contrasting weak and strong, and using only the improvement over neutralized matches. No learned competition. FIT as 41774. Uniform per-scan then per-ion sampling, 64 pairs × 8 views. Predict ≥.80 pair ordering. 32 mean log conditional probabilities as evidence, .25 history +.003 prospective +.004 W1 +.001 H1 +.001 NP500 +.001. 24 passes selected validation conditional NLL.
Unit fixture 3G 2 CPUs 32s .003 CPU-h .95 GiB RSS vs .55 imports. 96 steps plus all widths host 5G device 8 GiB 2 CPUs 58s .005 CPU-h 16 GPU-s 2.7 GiB RSS vs 41766 ~6s setup and 1.9 anon. Full fit after profile.

41797 fixture passed. 41798 profile 5.11s, 5.98 CPU-s 2.65 GiB RSS 1.98 anon 4.59 reserved. Batches L24/32 155/81 ×3.79/4.03ms. 24 passes ~23s training plus ~5 setup and 2 validation. Estimate 31 GPU-s .010 CPU-h 2.7 GiB RSS 5G 7 device 2 CPUs 54s. Issue 5G 7 device 2 CPUs 51s ~13 GPU-s .004 CPU-h 2.8 GiB RSS vs 41794 5.26 CPU-s 1.92 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 RSS vs 41795 8.95 CPU-s 1.05 anon.

### 2026-12-12 · Issued measurements

Selected epoch 24 on 238,168 validation comparisons across 4,008 owners. Columns with physical matches neutralized, reversed, joint, joint less neutral, ≥1% and below 1% absolute abundance. The weak slice is positive on four panels but one small W1 decline. No release.

**neighbor** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.002501 [+0.000507, +0.004830] 1/3 | +0.00232 -0.03368 +0.00250 +0.00004 +0.00178 +0.00053
- prospective +0.001063 [-0.001175, +0.003252] 4/4 | +0.00065 -0.03781 +0.00106 +0.00030 +0.00025 +0.00165
- w1 -0.001159 [-0.003133, +0.000509] 1/0 | -0.00136 -0.03396 -0.00116 -0.00001 -0.00009 -0.00067
- h1 -0.001456 [-0.005587, +0.002395] 0/0 | +0.00019 -0.04033 -0.00146 -0.00149 -0.00308 +0.00170
- np500 -0.003938 [-0.008890, +0.000091] 4/0 | -0.00004 -0.02007 -0.00394 -0.00256 -0.00424 +0.00134

fit 29.56 CPU-s 2.67 GiB RSS 2.00 anon 4.59 device reserved.
issue 5.53 CPU-s 2.59 GiB RSS 1.79 anon 1.74 device reserved.
grade 9.07 CPU-s 2.54 GiB RSS 0.94 anon.


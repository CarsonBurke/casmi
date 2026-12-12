---
date: 2026-12-12
line: discovery
arm: atom-wager
status: completed
result: "41793/94/95 validation .60694→.71113 on 4,411. W1 −.00437 [−.00888,−.00075] prospective −.00264 NP500 −.00257"
topics: forward-model, neural-ranker, generation, training-recipe
code: scripts/discovery/atom_wager.py
scratch: data/tmp/discovery_atom_wager_20261212/
---

## 2026-12-12: atom-wager (discovery)

[41774/78](2026-12-12_discovery_atom-amplitude.md) predicts the right of two assignments .69365 on validation but does not consistently improve molecular ranking. Search amplitude assignment located [production diagnostic](2026-12-12_discovery_atom-response.md). [41756](2026-12-12_discovery_atom-repriced.md) calibrated prior improves .60694→.80006 with access to the entire spectrum and mixed menus. Can we select from the exact same menus if we permit only updates that reverse sign under within-scan intensity exchange? No graph intercept, no opportunity-only or presence-only update. The average binary log probability itself can penalize a candidate regardless of measured direction by producing very large absolute logits, so use half the log odds of the two assignments for the molecular decision. Optimize conditional molecular log loss on all 23 slots plus 4 times the binary assignment NLL on the known structure. Initialize from 41774. This objective can still exploit common peak patterns with predictable amplitude order and is not guaranteed to be calibrated. Evaluate relative to unchanged conditional prior. Predict .70 validation all, ≥.05 gained by the signed response; bigger on intact. .25 effects +.003 history +.003 prospective +.002 W1 +.001 H1 and .000 NP500. Auxiliary columns unchanged prior, opposite direction, joint, likelihood rather than signed, strong and weak. 64 pairs, effective weight 32. Fit 12 epochs selected validation NLL.
Tests 3G host 2 CPUs 31s .003 CPU-h ~1 GiB RSS vs .55 imports. 96 steps including high-water widths, host 6G 15 GiB device 2 CPUs 61s ~22 GPU-s .007 CPU-h ~3.1 GiB RSS vs 7s setup + 2.1 anon per 41740 and measured K2 activation. Issue and grade estimates after profile.

41787 fixture passed. 41788 profile 8.82s, 9.15 CPU-s, 2.72 GiB RSS, 2.02 anon, 11.49 device reserved. Minimum 12 × (5.0+3.3+.4+.14)s from bucket medians plus ~7 setup and 21s validation. Expect 155 GPU-s .045 CPU-h, 3.0 GiB RSS, 6G host, 15 device, 2 CPUs, limit 243s allowing for epoch overhead. Issue 5G 7 device 2 CPUs 51s ~13 GPU-s .004 CPU-h 2.8 GiB RSS vs 41776 5.43 CPU-s 1.95 anon and grade 5G 2 CPUs 51s .005 CPU-h 2.6 RSS vs 41778 9.95 CPU-s 1.04 anon.

### 2026-12-12 · Issued measurements

Epoch 6 conditional NLL 1.39076, reverse .19065 RR. The signed contribution provides real within-training-panel ranking power, yet restoring the candidate-dependent normalizer in the binary likelihood performs better on four exposure policies, including W1 +.00057. Columns prior, reversed, joint, binary likelihood, strong only and weak only (at least one weak).

**wager** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.003301 [-0.001246, +0.007969] 6/7 | +0.00000 -0.01095 +0.00330 +0.00363 +0.00437 -0.00137
- prospective -0.002638 [-0.006822, +0.001316] 17/10 | +0.00000 -0.00869 -0.00264 +0.00059 -0.00357 +0.00097
- w1 -0.004372 [-0.008884, -0.000751] 6/0 | +0.00000 -0.00115 -0.00437 +0.00057 -0.00211 -0.00183
- h1 -0.002986 [-0.007449, +0.000694] 0/0 | +0.00000 -0.00510 -0.00299 -0.00137 -0.00117 -0.00101
- np500 -0.002565 [-0.007536, +0.001780] 3/1 | +0.00000 +0.00029 -0.00257 -0.00048 -0.00129 -0.00050

fit 129.01 CPU-s 2.64 GiB RSS 1.98 anon 11.49 device reserved.
issue 5.26 CPU-s 2.64 GiB RSS 1.92 anon 1.81 device reserved.
grade 8.95 CPU-s 2.54 GiB RSS 1.05 anon.


---
date: 2026-12-12
line: discovery
arm: atom-neighbor
status: planned
result: unknown
topics: forward-model, training-recipe, neural-ranker
code: scripts/discovery/atom_neighbor.py
scratch: data/tmp/discovery_atom_neighbor_20261212/
---

## 2026-12-12: atom-neighbor (discovery)

[41774](2026-12-12_discovery_atom-amplitude.md) predicts which peak gets which intensity .694. [41597](2026-12-12_discovery_atom-origin.md) normalizes an ion against measured isomers. Search decoy mass and mass translation found no direct equivalent. Charge retention located [40670](2026-12-12_discovery_charge-localization.md). Instead of conditioning on which two peaks are present, estimate per-ion density along a symmetric finite set of chemical mass differences, conditional on measured intensity. Same architecture as 41774, using intensity input and one scalar output. Real versus translated m/z at fixed precursor, observed acquisition and intensity. Symmetric interior domain restricted to single charge, both endpoints m/z ≥30 and loss ≥1. This does not ensure chemically feasible formulas. Decoys can occur elsewhere in the same scan. A discriminative prior for common formulas can be shared by all candidates. Control by neutralizing physical matches, reversing the observed choice, contrasting weak and strong, and using only the improvement over neutralized matches. No learned competition. FIT as 41774. Uniform per-scan then per-ion sampling, 64 pairs × 8 views. Predict ≥.80 pair ordering. 32 mean log conditional probabilities as evidence, .25 history +.003 prospective +.004 W1 +.001 H1 +.001 NP500 +.001. 24 passes selected validation conditional NLL.
Unit fixture 3G 2 CPUs 32s .003 CPU-h .95 GiB RSS vs .55 imports. 96 steps plus all widths host 5G device 8 GiB 2 CPUs 58s .005 CPU-h 16 GPU-s 2.7 GiB RSS vs 41766 ~6s setup and 1.9 anon. Full fit after profile.

41797 fixture passed. 41798 profile 5.11s, 5.98 CPU-s 2.65 GiB RSS 1.98 anon 4.59 reserved. Batches L24/32 155/81 ×3.79/4.03ms. 24 passes ~23s training plus ~5 setup and 2 validation. Estimate 31 GPU-s .010 CPU-h 2.7 GiB RSS 5G 7 device 2 CPUs 54s. Issue 5G 7 device 2 CPUs 51s ~13 GPU-s .004 CPU-h 2.8 GiB RSS vs 41794 5.26 CPU-s 1.92 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 RSS vs 41795 8.95 CPU-s 1.05 anon.

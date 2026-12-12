---
date: 2026-12-12
line: discovery
arm: atom-placebo
status: completed
result: 41625 K3 physical residual prospective +.00667 [+.00281,+.01052], NP500 −.00810 [−.01534,−.00191], W1 −.00219. Subtracting mean rotated assignments yields +.00200 W1.
topics: inverse, neural-ranker, forward-model, dev-panels
code: scripts/discovery/atom_placebo.py
scratch: data/tmp/discovery_atom_placebo_20261212/
---

## 2026-12-12: atom-placebo (discovery)


Search null spectra, permutation residual and spectrum swap found [41278](2026-12-12_discovery_retrieval-null.md) FIT mean subtraction ineffective, [41577](2026-12-12_discovery_atom-unprior.md) graph-only subtraction weak, [41589](2026-12-12_discovery_atom-triad.md) new K3. The molecular opportunity to explain spectra can leak through non-graph branches. Quantify the physical witness contribution by subtracting the same score after erasing all physical assignments. Separately compare against scrambling the links of each peak to another real peak within this spectrum, maintaining the exact set of physical supports and counts, and against withholding the physical witnesses alone. No swapping spectra across owners, no interventions in the spectral encoder, views unchanged. Fix a 47-position rotation on the 128 sampled ions, paired reverse-direction sensitivity. The physical delta is a diagnostic of learned reliance, not by itself a calibrated likelihood. All five leading slates. Compare .25 residuals and full residual vs v13. No fitting or protected role. Require exact intact replay against 41591 within 1e−4. Forecast at .25 +.002 W1, +.005 H1, +.001 NP500, +.002 history, +.007 prospective for the physical residual; expect weaker benefits against shuffled assignment.

41591 issue 9.17 CPU-s 2.98 RSS 2.07 anon. Five calls per view plus prior control with K3. 5G host 9 GiB device 2 CPUs 52s. Predict 18 GPU-s .006 CPU-h ~3 GiB RSS vs 6s setup, 2.1 GiB anon. atom_challenge_grade placebo 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs .98 anon 8.57s.

### 2026-12-12 · 41623/25

Issue d0a25d7023242299d33c0491f0ccb34f81cefd9c71f8475a5e36d18dba79754a verified intact replay. Physical residual uses measured joint minus same network with the physical charge set to zero, leaving the encoded charge and observation unchanged. On the standard challenge tape graph = intact update, global = physical charge zero, joint = residual, independent/uniform = residual against +47/−47, isolated = residual against the rotation mean. No fitted mapping.

| panel | physical residual vs prior [95%] | lost/restored | vs prior with rotation mean subtracted |
|---|---:|---:|---:|
| history |+.00065 [−.00499,+.00602]|8/7|−.00060|
| prospective |+.00667 [+.00281,+.01052]|7/22|+.00125|
| W1 |−.00219 [−.00725,+.00179]|5/3|+.00200|
| H1 |−.00203 [−.00824,+.00336]|0/0|+.00185|
| NP500 |−.00810 [−.01534,−.00191]|7/1|−.00302|

Conditional routing alters the direction on some priors. Erasing all assignment opportunities also changes the score scale. No release. Issue 12.70 CPU-s 2.94 GiB RSS 2.06 anon 2.25 reserved. Grade 10.12 CPU-s 2.49 RSS .98 anon.

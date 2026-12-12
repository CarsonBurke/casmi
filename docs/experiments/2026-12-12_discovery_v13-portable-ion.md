---
date: 2026-12-12
line: discovery
arm: v13-portable-ion
status: running
result: unknown
topics: forward-model, kaggle-serving, neural-ranker
code: scripts/discovery/v13_portable_ion*.py
scratch: data/tmp/discovery_v13_portable_ion_20261212/
---

## 2026-12-12: v13-portable-ion (discovery)

Find 41652 and 41672 (no text match for 41672) recovered [conditional weak physical evidence](2026-12-12_discovery_atom-weak.md), [41642 Triad](2026-12-12_discovery_atom-triad.md), [41088 and 41147](2026-12-12_discovery_v13-portable.md). [Idea](../ideas/v13-portable-ion.md). No refits, grades, uploads, reserve, hidden, or external calls. Rebuild raw spectra into all 8 systematic quadratures preserving adduct, charge, CE and peak fields, map by qid → molecule_id, gather 15 distinct native metric leaders with actual v13 priors. Use the full joint minus the strong-only physical match response for each view then average. Remove the prior once. Risk is context dependence of graph, K3 and selected list, particularly literal order or scan grouping.

Reference matching H1 8 owners 20,30,34,40,44,94,132,143. Verify on pre-existing signed 15-way H1 controls and separately on actual live8 offers which may differ. Compare BF16 conditional updates against original issued prices, FP16 (T4 path) against BF16. Predict 120/120 distinct offers within 0.1 max and .02 RMS, no prefix disagreements at .25. Log outliers even if criterion passes. Do not claim full T4 equivalence without that device. Target unique-drawing generation once in memory, no candidate tape retention. Geometry helper independently owned by reader.

CPU package, feature and fixture jobs each 2 CPUs 3G cap, forecast .003–.009 CPU-h, 1.2 GiB anonymous, 2.2 GiB RSS vs .62 GiB torch, one 64 MiB state load and representative scan views. Profile full exposed 8-owner route using GPU after host proof and geometry review, priority 2, forecast 12–33 GPU-s .009 CPU-h and 2.3 GiB anonymous, 3.1 RSS with 3 GiB peak device, floor CUDA+Triton startup, 8×128 positions, 120 unique graph encodings, two masked reads against each sampled ion and view. CPU geometry compilation paid separately with shared cache before GPU when possible.

### 2026-12-12: Exact scan and prefix check

41693 model.json 0a50731705d09fbd432946ac7b5d06501d9fedaf910e5afd876dff14ce77acef.
Only the generative training projection is removed, remaining weights strict load 28,840,374 bytes.
41697 host.json a02ab1e0bd50cf05b4df9c7cfa87cce15b5a7227fa44f829b50524be75aea6bf.
Pinned v13 isolated import exact on 1,997 scans, 75,488 peaks, 154 H1 owners, all acquisition fields
and 8×128 sampling eligibility. The signed D1 and hosted 8-owner issue share 118/120 selected
drawings with 86 in identical positions. Do not compare scores across those menus. Synthetic
reversal preserved aliases and swapped the intended order on live8 (zero aliases there).
The two CPU jobs cost 3.24 and 8.81 CPU-s, .92 and 1.37 GiB peak RSS, .47 and .68 anonymous.

41701 candidate/release.json 812f1702e1e6e02ec3aa97dc936fcba992841f2e0ca77b1372121a4f09391f38
with the geometry source and explicit prior shape check, unsupported graph owner abstention.
5.07 CPU-s, 1.00 GiB RSS, .55 anonymous. 41706 candidate/cpu.json
207dc3df7baf6267467ae976d406f27acf0398249e07d1f0a5ffa6c061b8f910.
21.48 CPU-s, 1.37 RSS and .84 anonymous, including 15.02s cold graph compilation,
112 unique structures across both rosters, 966,667 K3 products, no unsupported leaders.

GPU priority 2, 3 GiB host, 4 GiB device, time limit 53s for Triton specialization and
variable cache warmth. Keep original .009 CPU-h and 12–33 GPU-s prediction. One set
of physical tables reused across three reads (D1 BF16, live BF16, live FP16) and live
BF16 all-control issuer. Compare only D1 to its signed tape and live8 to its own original
issuer, same anchor and candidate positions. No predictions or labels saved.

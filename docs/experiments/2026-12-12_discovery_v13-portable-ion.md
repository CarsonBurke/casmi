---
date: 2026-12-12
line: discovery
arm: v13-portable-ion
status: completed
result: "41709/26 weak BF16 exact on 8 live H1 menus, sealed H1 .00501 RMS with no .25 rank differences. Integrated v13 moved 10/120 positions and no heads."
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

### 2026-12-12: Device parity and local full issue prediction

41709 candidate/cuda.json. On the D1 prefix the sealed conditional max/RMS difference
was .024830/.005011, intact .043583/.011984. On the actual archived v13 issue, the
original seven-control issuer and the two-control port were bit-identical on both arms.
FP16 vs BF16 on this roster gave max/RMS .028993/.007134 conditional, .113241/.026455
intact. Zero ranking differences across all three comparisons using .25 conditional.
10 changed prices vs v13. Geometry 1.38 s warm, restore .030 s, first BF16 1.87 s,
warm BF16 .053 s and first FP16 14.16 s (new specialization), .141 GiB device reserved,
22.62 CPU-s, 2.74 GiB RSS, 1.95 GiB anonymous. FP16 here ran on the 5090.

Full staged integration offline/release.json 54f8622d2fd1588196185a16e4c8b0dc5185eb51da58b211d87bbd8060040be5,
95,759-byte script. One visible local issue using archived seven-engine prices on H1 8q.
Predict same ten changed scores, no changes below 15, same score multiset. GPU priority 2,
2 GiB VRAM, 4 GiB host, .010 CPU-h, 26–45 GPU-s including the obligatory single-process
engine merger and first Numba compilation. Floor 11.66 s merger per 41147 plus 15 s cold
geometry and .05 s physics. 63 s limit allowing Triton specialization. Expect 3 GiB RSS,
2.1 GiB anonymous against ~1.45 GiB merger and model imports, small 120-graph working set.
Local staging only, no model version created externally.

### 2026-12-12: Integration and boundary tests

41726 offline/integration.json c1bdc20b144d8b390605f8baf487ab6ef34695e3dc1bbde716ca57151beab88d.
Kernel SHA 5537162feb5f85e51cb02e6afff324e72e4cdcf83f16811cc3193130a703c255.
Same 4,166 rows and score multiset. Three lists changed with 10 positions moved within
the first 15, no new leaders or tail changes. 20.668 s hook comprising 1.56 s prefix,
.010 s scan reconstruction, 15.80 s cold geometry, .110 s model and 3.09 s issue,
22.09 s merger and issue total. 23.34 CPU-s, 2.81 GiB RSS, 1.91 anonymous, .141
device reserved. The harness import formatting was cleaned after this receipt.
41719 independently regenerated the signed geometry with no pre-existing caches and
matched all physical paths up to equal-mass permutation. No external upload or push.

Synthetic boundary cases 2 CPUs, 3G cap, predict .002 CPU-h 1.2 GiB RSS .8 anonymous
against ~.6 GiB scientific imports. Check a demoted key with both early and late aliases,
strictly eligible reorder, same-score boundary and shorter list abstention.

41727 all four synthetic tests passed, 4 s .45 GiB anon. Independent review requested
an all-unsupported batch test. Reuse 41706 Numba specialization for a CPU-only H1
single-owner view with synthetic unsupported finalists. Predict .003 CPU-h, 1.4 GiB RSS,
.8 anonymous at floor torch and geometry imports plus full eight spectrum encodes,
3G cap 2 CPUs. Require zero residual on both entirely unsupported and mixed slates.

41728 passed both zero eligible cases, 5.63 CPU-s, 1.23 GiB RSS, .66 GiB anonymous.
As reviewed, conflicting query identities and nonfinite incoming prices raise errors.
Short lists, tied leader scores, a tie across the boundary, unavailable scan rows or
unsupported physical graphs leave that owner unchanged. Positions after 15 never
participate in the exchange. The hook exchanges existing distinct leader scores
to preserve competition with the tail, shifts earlier aliases by the same amount,
and does not treat assigned differences as logits for further fusion.

### 2026-12-12: Local package and reuse

The offline folder contains the private model payload `model/triad.pt` (28,840,374 bytes,
SHA 5c5738bc86fee77be868d4043935521a2bfa738b6840b7c06b05db66d1307384) and staged
kernel for `marvintmb/casmi-discovery-inverse/pytorch/triad/1` as a proposed mount.
No hosted version is implied. `v13_portable_ion_provider.recipe()` emits the same
sources. Only the .25 conditional arm is selected. Its module's `install(input_root)`
returns the verified runtime module and weights. Use `runtime.prefix` to choose live
leaders, `runtime.measurements` to obtain query indices and packed measurements,
`geometry.build` with the selected positions to obtain K1/K2/K3 tables, then `predict`
to obtain unscaled intact and conditional updates. Combine any competing evidence
on the aligned price table before one call to `Prefix.delta`. A different checkpoint
needs its own strict load and issue check. The eight queries give neither an RR estimate
nor a full-slate memory bound. Cold T4, pinned runtime libraries and hosted full-cardinality
memory remain unmeasured. 41709 receipt SHA bbeaa904c8c369c9b81e725041685a599c30166e1353046261094f60519a44d5.

---
date: 2026-12-12
line: discovery
arm: ion-depth
status: completed
result: "41089 held 18,038 supplied RR@25 Duplex .60215, pooled .60315, depth .59998 (−.00217 [−.00701,.00267]). Fixed physical .79070→.79307."
topics: inverse, architecture, retrieval-recall
code: scripts/discovery/ion_depth.py
scratch: data/tmp/discovery_ion_depth_20261212/
---

## 2026-12-12 · Reaction progress as the scan coordinate

Search for precursor survival found [ordinal activation](2026-11-28_ideate-order_ordinal-activation.md), where fractional loss depth ordered reported scalar activation .979 on W1 eligible comparisons. Energy moments found [38118](2026-12-11_discovery_energy-grade.md), aligned +.015 over reversed and only +.00128 against the base, and [38138](2026-12-11_discovery_scan-grade.md), scan covariance −.00278 against catalogue. Recurrence found [38364](2026-12-12_discovery_recurrence-spectra.md) −.01297. [40887](2026-12-12_discovery_retrieval-amplitude.md) found preserving weak ion magnitude in a second channel helped where widening alone did not. Test [ion paths](../ideas/ion-depth-projection.md) at fixed signed 40887 support, unchanged formula-supplied exposed TRAIN development, 70,902 FIT and 18,038 receivers. Follow 40887 protocol including all misses, nominal retrieval RR@25 primary, physical transfer on 39981 and recall@128 secondary, rotation-contact and clear cells, 4,096 family simultaneous intervals across three pair contrasts per metric. Seal both treatments on all 88,171,434 positions before judging. No protected role or board inference.

Reuse 38138 nominal scan rows. Approximate depth by the share of intensity-weighted mass on the loss side after the original precursor attenuation, charge projection and clipping. Pair each L2-normalized fourth-root scan with centered depth within the owner's bundle, stabilizing near-identical acquisitions. Feed the ion mean and this signed cross moment into the Duplex signal via a linear projection. Matched pooled control erases the moment. Depth can encode adduct, mass, clipping and co-occurrence as well as reaction progress. This read cannot distinguish those explanations. Predict .607 pooled, .612 depth vs .60215 Duplex, .793 and .795 fixed physical vs .79070. FIT stays at 24 passes, 1,680 updates and identical rotated exposure.

Budget from 40844/55/68/74/87. Fixtures and plan via cpujob each 2 CPUs 3 GiB 27s, .002 CPU-h, .9 GiB RSS vs .45 GiB imports. Profile 2 full passes per arm 2 CPUs 5 GiB host 26 GiB VRAM 39s, .007 CPU-h 21 GPU-s vs ~6s replay, 3.3 GiB RSS vs 1.5 GiB anon plus signed mmap. Expect full ~83–100 GPU-s, .03 CPU-h 4.2 GiB RSS, ~74s replay plus staging 1.7 GB weights, adjust from profile. Issue profile/full 2 CPUs 5 GiB host 10 GiB VRAM 29/108s, 11/69 GPU-s .005/.021 CPU-h, 3.3 GiB RSS vs 5/31s sweep and ~1.4 GiB anon. Grade via cpujob 2 CPUs 4 GiB 38s, .005 CPU-h 2 GiB RSS vs ~8s/.85 GiB anon.

### 2026-12-12 · 41053/54/55

Two fixture tests passed. Plan a8db0e28e4551a30e0a56bdde55fbc98b6471199d1ef3b47469cbb0a3e11a7f9, sources ec05af04ae45eac802a1e2ffd651f3d145ce8ab8e4506223d138ba286f81c9ce. Two real passes 3.81/3.09s, 14.51s total, 14.94 CPU-s, 2.89 GiB RSS and 1.72 GiB anon, GPU 16.88 allocated and 22.82 reserved. Predict 83s replay plus 16s setup, 4.2 GiB RSS, .03 CPU-h. Allow 132s under contention, 6 GiB host 25 GiB device.

### 2026-12-12 · 41062/76/81/89 results

[Fit](../../data/tmp/discovery_ion_depth_20261212/fit/fit.json) efd0f9f78df46d6467445bc5eb46345b9dacf6607a929dad3a357ae62e194006. Both arms as planned, 37.72/36.74s replay, final expanded loss .01484/.01413. Worker 84.25 CPU-s 3.57 GiB RSS, 3.36 GiB sampled anon, some file-cache reclaim. Profile 10.31 CPU-s 2.81 GiB RSS 1.34 anon, three blocks .89/.86/.84s. [Issue](../../data/tmp/discovery_ion_depth_20261212/issue/scores.json) 708576effaf9eb3cfbfa7b61e9fd863e157a64b3034a45114432adc542ef1c48, sweep 28.82s including 3.79s reads, 34.39 CPU-s 2.84 GiB RSS 1.35 anon, 6.39 GiB device reserved. [Judge](../../data/tmp/discovery_ion_depth_20261212/grade.json) 25d5355f58ffa6fde04be7639b1feab64b48190d2609a6a1a2e4aa47acf7377d 8.16 CPU-s 1.59 GiB RSS .88 anon.

|Arm|RR@25|First|Recall@128|Physical RR|5,003 contact native / joint|13,035 clear native / joint|
|---|---:|---:|---:|---:|---:|---:|
|Duplex|.60215|.48373|.93569|.79070|.65701 / .82982|.58109 / .77569|
|Pooled|.60315|.48572|.93691|.79094|.65568 / .83015|.58299 / .77589|
|Depth|.59998|.48284|.93580|.79307|.65613 / .83299|.57842 / .77775|

Depth minus pooled −.00317 simultaneous [−.00751,.00116], fixed joint +.00212 [−.00049,.00474]. Against Duplex joint +.00237 [−.00043,.00516]. No standalone gain established. The compressed depth branch helps the training criterion while the retrieval effect predicted from ordering reported activation failed. Preserve Duplex.

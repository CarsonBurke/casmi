---
date: 2026-12-12
line: discovery
arm: ion-measure
status: running
result: unknown
topics: inverse, forward-model, training-recipe
code: scripts/discovery/ion_measure.py
scratch: data/tmp/discovery_ion_measure_20261212/
---

## 2026-12-12 · Which component of an observed spectrum constrains the missing chemistry?

Search 41180 found [the independent decoder](2026-12-12_discovery_ion-decoder.md), +.01111 on 18,038. [40887](2026-12-12_discovery_retrieval-amplitude.md) suggests that the weak peaks can matter beyond the native amplitude, [41121](2026-12-12_discovery_retrieval-frame.md) suggests the orientation of learned vectors matters under sparse observations. Estimate the effect of applying more pressure on the free molecular head, and of replacing the normalized native amplitudes by their square roots or squares. Predict sharpening hurts information on weak peaks and flattening spends too much effort on noise.

All three retain the exact free parameterization, scale forward cross entropy by 4 instead of 1. Match the FIT log base measure to the target power, no other change to 41180. Repeat the same 70,902 exposures and 24-pass procedure on the same 88,171,434-position complete index. No serving changes. Predict native .620, compressed .615, power .609 vs free .61326 and Duplex .60215 on all 18,038 supplied queries, primary RR@25. Predict fixed 39981 joint .797/.795/.792. Freeze before answers. Keep 446 misses zero, 5,003 overlaps, clear, first, recall@128, weak and sparse as 41121, 4,096 family resamples simultaneous over ten contrasts among Duplex, free and three new arms. No protected data.

From 41113/18/54/60/80. Fixtures and plan cpujob 2 CPUs 3 GiB 28s .002 CPU-h/.9 GiB RSS vs .45 GiB imports each. 140-step real profile per arm gpuscope 2 CPUs 5 GiB host 27 GiB device 42s .008 CPU-h ~23 GPU-s 3.1 GiB RSS vs ~11s replay + 1.7 GiB anon. Expect full ~149 GPU-s .044 CPU-h 4.6 GiB RSS vs 133s replay and 2.43 GB saved, adjust to profile. Issue via gpuscope 2 CPUs 6 GiB host 11 GiB VRAM 32/145s profile/full, 12/87 GPU-s .005/.026 CPU-h vs 6/43s uncontended, 3.6 GiB RSS vs 1.7 anon. Grade cpujob 2 CPUs 5 GiB 51s .008 CPU-h 2.6 GiB RSS vs 14s/1.2 anon.

### 2026-12-12 · 41193 and 41199

--pin 79e0d60f120cf8d5efb944a41c3b80189fa5c63b8aa945ee2ef5cbbde3c1b085 --sources b0f66dcdb511f00c5f349ac6392fd2b47e9b1fafdf76c31035952e3b285df969. Profile 20.37s 20.87 CPU-s 2.78 GiB RSS and 1.93 GiB sampled anon. 16.20 GiB allocated and 23.53 reserved. Three warm passes 1.800/1.801/1.801s, anticipate 129.65s replay plus 15s fit setup, .043 CPU-h, 4.4 GiB RSS. Limit 186s under contention, 7 GiB host 25 GiB device.

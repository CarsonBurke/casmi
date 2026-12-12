---
date: 2026-12-12
line: discovery
arm: ion-measure
status: completed
result: "41251 TRAIN supplied 18,038. 4× CE native .60531 vs free .61326 Δ−.00795 [−.01357,−.00233], compressed .60249, power .59869. Fixed joint .79122 vs .79355."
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

### 2026-12-12 · 41213/28/29/51

[Fit](../../data/tmp/discovery_ion_measure_20261212/fit/fit.json) 25fe8adb63ec8dec0874f5556c02040e297fdfdda147c14251dbc35ae1c253cb, replay 44.41/43.23/43.23s 140.95 CPU-s 4.20 GiB RSS and 4.11 anon. Issuer profile 13.05 CPU-s 3.53 GiB RSS 1.35 anon and 7.41 reserved device. [Issue](../../data/tmp/discovery_ion_measure_20261212/issue/scores.json) c238a6da30153c844741b1bc193e23e61ad0b305bf7b73cce12f49ee24e8e0ee, 41.97s including 4.35s reads, 49.76 CPU-s 3.51 GiB RSS 1.34 anon. [Grade](../../data/tmp/discovery_ion_measure_20261212/grade.json) 690486678814ca94eae1a03229ef5e41de29b724a8cb59d3437cc6a7d5893428 11.87 CPU-s 1.85 GiB RSS 1.25 anon.

|Arm|RR|First|Recall@128|Joint|Contacts|Clear|Sparse|Weak joint|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Duplex|.60215|.48373|.93569|.79070|.65701|.58109|.35733|.53269|
|Free|.61326|.49443|.93907|.79355|.66608|.59298|.37103|.56041|
|Native ×4|.60531|.48154|.93974|.79122|.66097|.58394|.37745|.55685|
|Compressed ×4|.60249|.48024|.93752|.79100|.66181|.57972|.36967|.55385|
|Power ×4|.59869|.47436|.93985|.79004|.65810|.57588|.37875|.56606|

At 4× weight native had .02723 expanded NLL vs .01654 free, yet decoder CE fell 5.710→5.562. Excess reconstruction pressure compromised retrieval even in sample. Compressed and power minus free simultaneous [−.01663,−.00491] / [−.02056,−.00858]. Power minus native [−.01189,−.00135]. The forecast got the ordering at high weight right but overestimated all three absolute scores. Keep 41180.

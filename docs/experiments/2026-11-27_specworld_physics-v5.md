---
date: 2026-11-27
line: specworld
arm: physics-v5
status: completed
result: "Three full passes (4,805,094 draws) in 281.66 s. SwapGuard passes (perm .08965, rho .13939). Held MRR@25 rises to W1 .26997, NP500 table .58418, NP500 K128 .58260 and H1 .18006, with all four below Forward-v4.0."
topics: forward-model, architecture, shortcut-leakage, formula-adduct, eval-protocol, training-recipe, speed
code: src/casmi/specworld/packed_physics.py, scripts/specworld/train_physics_v5.py, scripts/specworld/evaluate_physics_v5.py
scratch: data/tmp/specworld_physics_v5_20261127
---

## 2026-11-27: Packed positive-only HybridFragPhysics

The [v4 assay](2026-11-27_specworld_physics-v4.md) spent 4,215 s on 953,416 acquisition visits and scored .528 NP500 table and .117 H1. [Guarded Forward-v3](2026-11-26_forward-v3_guarded-full-model.md) spent 303.5 s on 4,805,094 physical draws using two packed shapes and positive likelihood alone. It scored .562 NP500 table, .154 H1, .08679 perm and .15410 rho. [Forward-v4.0](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) added the oriented cut/cascade head and trained for 12 full passes. This arm combines dense physical exposure, removal of contrastive and wrong-view loss, and the native packed architecture. The comparisons do not isolate any one cause.

Train fresh weights on three full passes of the exact signed 1,601,698-scan tape. Use the six-layer d256 eight-head native molecule encoder with q/k RMS normalization, ReLU², zero-initialized residual projections, full atom categories and cut-bond geometry. Reuse the native oriented cut, complement and same-formula cascade operators, affine item head and candidate-blind PeakNoise(128,2). Native acquisition conditioning includes adduct, instrument, polarity and precursor m/z. Add a zero-initialized correction indexed by all finite CE ordinals. Apply .35 complete CE dropout and packed sqrt-intensity weights. Train on generative NLL alone. Qualify the fixed native isotope-order envelope on its existing signed hit/edge capacities. The packed molecular state bridge exposes the same trained graph encoder to the MolState interface, using a supplied retrieval-slot head.

Predict better right-spectrum ranking than v4, with held targets W1 ≥ .310, NP500 table and K128 ≥ .597, H1 K128 ≥ .216, perm ≤ .090 and median rho ≤ .15. H2 stays sealed. The held replay uses the registered native acquisition and candidate ordinals, including retained peaks and normalized sqrt weights. The v4 component used more raw peaks on some rows. Replay geometry and scoring law will remain fixed across all five panels. The previous padded wave failed its score-parity gate. A native replay optimization must independently qualify against the signed baseline before use.

Profile 96 real positive batches over both signed shapes, including two fully warm 32-step windows, before fitting. A full pass has 812 updates, about 1.014B fragment–scan pairs, 407.1M parent item rows and 459.1M signed archived edges. Fixed isotope rows can expand the parent axis by up to four-fold within those edge/hit caps. Compare actual warm wall and CUDA times, CUDA-event share and PID-specific sampled GPU utilization where available. The monoisotopic reference used about 65 ms CUDA at native cascade capacity. Predict .09–.22 s warm wall with isotope expansion, 3–6 GiB host anon plus compiler variance, and 12–22 GiB device peak. Declare 9G host and 22 GiB VRAM for profiling, with an 11-minute compile-inclusive limit. Reprice the fit after the measured profile against the 720 s wall budget.

### 2026-11-27 preflight

The current filesystem uses the registered device rebind for the unchanged signed inputs. CPU admission verified 812 updates per pass, 1,601,698 acquisitions, two fit shapes and hit cap 17. GPU profile 28362 uses that receipt. The 46 focused CPU tests passed in job 28360. The five held metadata lanes match the signed 464,268 drawings and 1,750,180 acquisition pairs. The native replay already shares candidate encoding within each tile. A pair-count audit bounds an unbounded cross-tile candidate cache to 2.13% fewer W1 fragment encodes. The prior padded-wave timing cannot be used as native replay evidence.

### 2026-11-27 measured profile and full-run resource forecast

Profile 28362 executed 96 real updates over 184,874 acquisitions in 152.61 s. The first 32 updates included both cold compiles and took 142.93 s. Two fully captured windows averaged 134.89 ms wall and 131.87 ms CUDA stream time per update, with 97.76% warm device-interval share. The independent PID pmon samples averaged 63.53% warm SM utilization (30 readings) and 24.80% including compilation. Torch reserve peaked at 11.41 GiB, allocated memory at 10.81 GiB and host anonymous memory at 3.55 GiB.

The 2,436-step fit projects 329 s warm wall and a 321 GPU-s event floor at the measured pace, with forecast 350–500 s total depending on cache and shared load. Declare 5G scope memory, 6G mlq memory and 13 GiB device. Limit execution to 660 s to preserve room for compile variance. The held replay floor is 183 s for the archived native mono geometry and projects 220–320 s warm with fixed isotope expansion. Forecast another 90–660 s for 15 inference shapes. Declare 6G scope memory, 7G mlq memory and 8 GiB device with a 1,140 s execution cap. The report uses bounded two-CPU joins of the 464,268 held rows, with a 6 CPU-s floor and forecast 8–40 CPU-s, 1.3–2 GiB anon and a 3G cap.

Run 28395 fits the three-pass endpoint. Replay 28396 depends on its success and scores only the five sealed held panels.

### 2026-11-27 full fit

Job 28395 completed all 2,436 scheduled updates and 4,805,094 draws, exactly 1,601,698 per pass, with 2,436 AdamW and EMA updates. Fit wall was 281.66 s including startup and cached compilation, versus 4,215 s in v4 for 953,416 visits. Across 2,404 fully captured updates, wall and CUDA stream time averaged 103.93 and 103.76 ms per step, with 99.84% CUDA event interval share (249.43 s). Median and p90 warm CUDA were 83.38 and 154.91 ms. PID pmon averaged 70.07% warm SM utilization (870 samples) and 63.91% fit-wide (969 samples), so the 70% target holds for warm training only. Host anonymous peak was 2.98 GiB, with 11.45 GiB Torch reserve and 10.78 GiB allocated. The fixed endpoint is 31,039,596 bytes. It has no ranking or swap loss.

Mean training NLL by pass was 1.3231, .3828 and .1957. The endpoint was fixed in advance at three passes, so this run does not measure a held-loss plateau.

### 2026-11-27 held verdict

Jobs 28396 and 28426 sealed 464,268 candidate drawings and 1,750,180 candidate–acquisition pairs over the five registered panels. The 574,402,263 runtime isotope edges exactly matched the signed archive counts on each panel, with zero edge or hit overflows. Replay took 690.91 s summed across panel scopes including inference compilation. Peak Torch reserve was 3.79 GiB and host anon was 5.02 GiB. The two-minute replay objective missed. The CPU reduction used 1.74 CPU-s and under 1 GiB host anon.

| Panel or control | Physics v4 | Physics v5 | Forward-v4.0 | v5 gate |
| --- | ---: | ---: | ---: | --- |
| W1 MRR@25 | .20307 | .26997 | .30971 | Miss ≥ .310 |
| NP500 table MRR@25 | .52788 | .58418 | .59727 | Miss ≥ .597 |
| NP500 K128 MRR@25 | .52304 | .58260 | .59651 | Miss ≥ .597 |
| H1 K128 MRR@25 | .11658 | .18006 | .21624 | Miss ≥ .216 |
| NP500 table perm MRR@25 | .08447 | .08965 | .09589 | Pass ≤ .090 |
| Median right/wrong Spearman rho | .14286 | .13939 | .20140 | Pass ≤ .15 |

The paired W1 gap is −.03974, with a formula-bootstrap 95% interval [−.04953, −.03066]. The intervals for NP500 table [−.03264, +.00513], NP500 K128 [−.03396, +.00448] and H1 [−.07411, +.00198] include zero. Perm drifted +.00518 versus HybridFragPhysics v4 and clears its gate by .00035. Both null metrics beat the Forward-v4.0 point estimates.

NP500 K128 sodium is .45465 versus .46842 (174 queries), and ramped CE is .86618 versus .87996 (67). W1 ramped CE remains −.04667 below the incumbent (1,023 queries), and W1 missing CE remains −.04033 (906). W1 chloride is .35308 versus .25647 on 23 queries, with a wide paired interval [−.06165, +.25739]. H1 is entirely missing CE. These cohorts do not isolate the effects of exposure, loss, peak retention, architecture, or training duration. Forward-v4.0 received 12 full passes. The current arm measures packed exact physics, with no continuous residual and no joint SpecWorld evaluation.

[Profile](../../data/tmp/specworld_physics_v5_20261127/profile-isotope/result.json) · [Fit receipt](../../data/tmp/specworld_physics_v5_20261127/fit/result.json) · [Signed replay](../../data/tmp/specworld_physics_v5_20261127/held-scores/scores.json) · [Held report](../../data/tmp/specworld_physics_v5_20261127/eval/report.json)

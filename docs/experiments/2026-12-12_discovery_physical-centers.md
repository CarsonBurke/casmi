---
date: 2026-12-12
line: discovery
arm: physical-centers
status: running
result: unknown
topics: inverse, architecture, formula-adduct, training-recipe
code: src/casmi/inverse/physical_centers.py, scripts/discovery/physical_centers_fit.py
scratch: data/tmp/discovery_physical_centers_20261212/
---

## 2026-12-12: Calibrate product and metadata mass through detached TRAIN targets

Searches for calibrated proton, isotope sign, carrier electron, mass regression, shift and precision-path located [39856](2026-12-12_discovery_acquisition-regime.md), [39825](2026-12-12_discovery_fit-routes-two.md), [39996](2026-12-12_discovery_residual-background.md), [40231](2026-12-12_discovery_precision-path.md) and [40266](2026-12-12_discovery_precision-mechanism.md). On high-power unique Enveda true hits, the owner-discriminative affine correction shifts positive product and metadata by −.229 and −.277 mDa despite observed +.50 and +.72. Shifts alone reduce measured-product log-density by .0445 nats, width alone improves .0935. The observed RR difference Calibrated vs fixed Conditioned is small. First audit physical proton, electron, loss and heavy isotope transport signs directly in both polarities, then train location by a separate regression.

Retain the exact signed 70,902 TRAIN cross-formula owner task. Compare Width (free positive resolution, centers fixed) to Physical (same resolution, detached affine product and metadata centers). Predict the same centers for every assignment of a scan. Use a separate small acquisition network whose gradients come exclusively from robust true-placement residuals. Use the already signed K1 and K2 truth incidence, once per distinct measured anchor when the signed residual pair is unique, censor saturated endpoints. A plausible product criterion favors ions between .10 and .80 parent m/z, weighted by square-root relative intensity up to 1% of total power. Use one bounded-influence location score per owner with scale combining .5 mDa and 2 ppm and require the observed precursor match within a broad supported window. Measured source labels never enter the network. The predictor uses all measured context including polarity and scan alignment. The trainer selects the physical truth address only after obtaining the complete response. No influence from a target-specific mask on any forward score. Unreached or padded owners have no location or ranking gradient.

Predict the signed fixtures retain product ±36 and loss ∓23 ticks, e=±13 to within one tick, for both channels and both polarities under 0/1/2 heavy carbons. Predict strong Enveda positive mean product correction +.35 to +.65 mDa and positive metadata correction +.4 to +.9 mDa. Expect lower TRAIN conditional mass error versus zero displacement, and raw structure NLL gain ≥.005 on high-drift groups over Width. Predict raw ranking ∣Δ∣ <.002 on the full, heavily tied set against 40231. Larger expected impact on log loss and on previously ambiguous products. Grade new trained contrasts only after parity and budget review. No reserve/test exposure or submission.

Unit fixtures and plan 2 CPUs 3 GiB 45s .005 CPU-h, 1.1GiB RSS and .8 anonymous vs .5 imports. Profile 96 B128 steps each on signed exposures, including full measured target parity against packed Torch reductions, priority 2 4 CPUs 4 GiB host 22 device 46s cap. Estimate 18–24 GPU-s vs ~11s minimum authenticated staging and .94s physical replay, 2.2 GiB anonymous 3 GiB RSS, 16 GiB allocated / 18 reserved vs 15.79 allocated and 17.26 reserved measured 40231. Training-only regression selects ~128 truth slots and 12,288 candidate-peak scalars per step from resident CSR. Minimum extra ~.1MB reductions and ≤1.5M signed incidences in worst case. Expect +<.3ms per update. Extrapolate full fit and independent issue after measured profile, no authorization implied.

### 2026-12-12: Sign and regression checks, full budget

40350 passed 15 fixtures. For [M+H]+, [M−H]−, [M+Na]+ and [M+Cl]− each carrying zero, one or two heavy carbon atoms, independently calculated signed product and complement masses on both K1 and K2 return ±36, ∓23 ticks and ±13 ticks metadata to within 1 tick, with each allowable isotope allocation present. Neutral H 1.00782503223 less one electron .000548579909065 gives 1.007276452320935. This excludes an arithmetic sign reversal in the tested paths. An observed domain bias need not be a bug in the arithmetic.

40352 plan. [40357](../../data/tmp/discovery_physical_centers_20261212/profile.log) exact lookup and signed-pair bounds versus independent Torch reductions on 473/473 reached owners and 21,519 targets, 96 B128 updates each. Warm 4.93/5.07ms, width vs physical robust per-owner cost 2.7114 vs 2.2713, order NLL 1.29430 vs 1.29125, 9.92s signed stage, 1.75 GiB anonymous, 2.87 RSS, 15.80 allocated device. Width serves as the unshifted target baseline and stop-gradient is checked on both parameter groups.

Approved priority 2 full fits and blind issues. 4 GiB host 20 device 64s cap, estimated 40 GPU-s vs ≥32s measured uploads plus 4,432 updates. 2.4 GiB anonymous, 2.8 worker RSS, 15.8 allocated / 17.5 reserved device. Two issues with exact earlier controls and three frozen interventions, estimated 15 and 20 GPU-s vs ≥10s signed stage and measured assignment replays from 40243/44. Supplied 4 GiB host 8 device 35s cap vs 1.92 GiB anonymous, 2.71 RSS and 6.37 device. Raw 4 GiB host 4 device 37s cap vs 2.23 anonymous, 3.12 RSS and 1.79 device. Width estimates the same precision scale as Physical without any displacement. Stationary fixes location, Unit_width fixes width and Zeroed fixes both in the Physical reader. Grade elsewhere.

### 2026-12-12: Full signed fit, shutdown status and independent confirmation plan

40372 printed the final signed Frozen header and closed fit.json, SHA 718a9594a618c05fa3a1760dd8712f82ce8c6507c1fec29048285209bd56a1bc. mlq sent signal 15 during shutdown, 64s wall cap. With 40378 concurrent, physical fourth-pass step time was 10.09ms vs 5.07ms profile. Before proceeding require the ordinary independent CPU event_fit.verify challenge to the entire signed ancestry, strict parameter loading and complete finite reports for both arms. Estimated .002 CPU-h, 1 GiB RSS and .7 GiB anonymous vs .5 imports under 2 GiB cap, 2 CPUs, 31s.

### 2026-12-12: Both arm seals verify

40402 verified the full saved parent, input and code ancestry using event_fit.verify and strict state loading. Weights 50713a1d37659839b29c0a48fdbfc6a1633ff576d4ae57789d8659aec267f8fd, both 2,216 steps, all four passes at exactly 65,960 reached, all trainable parameters and all metric histories finite. .47 GiB anonymous, .93 RSS. Fourth-pass conditional order loss .875859 Width and .876373 Physical. Robust location score 2.71315 vs 2.21006. This complete signed artefact is usable despite mlq termination after publication. The ordinary independent issuers verify the same ancestry again before emitting any score. Full fit 53.42s worker, 67.51 CPU-s and 2.35 GiB anonymous. 40374 passed all declared intervention order checks.

### 2026-12-12: Retry interrupted raw issue under measured contention

40407 reached three of four raw policy blocks then timed out before publishing any receipt. Under contention with 40384 and 40386, measured 8.80s, 7.92s and 8.72s against 40244 at ~2.4s each. 2.2 GiB anonymous and 1.65 GiB device. Approved retry with measured declarations 3 GiB host / 3 device and a 58s ceiling for four × 9s, 10s checks and ~25% margin. Preserve ordinary deterministic control replays. No change to signed input, ranking or issue policy.

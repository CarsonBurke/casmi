---
date: 2026-12-11
line: discovery
arm: energy-fit
status: completed
result: "38115 fit and 38118 grade, TRAIN supplied formula 18,038. Aligned .52973 vs flipped .51462. Gain over catalogue +.00128 [−.00314,.00573]. Nearest win .58721 vs .58866."
topics: inverse, training-recipe, eval-protocol, shortcut-leakage
code: scripts/discovery/energy_fit.py, scripts/discovery/energy_inputs.py, scripts/discovery/fit_worker.py
scratch: data/tmp/discovery_energy_fit_20261211/
---

## 2026-12-11 · Which ions grow or disappear as energy rises?

[The original input projection](2026-12-11_board_refit-spectra.md) retains an acquisition histogram plus pooled peak measurements. Swapping all peaks between two scans at the same precursor and adduct but different collision energy (CE) leaves both unchanged. This can destroy information even if every owner vector in the observed dataset is unique. [Stepped CE](2026-12-03_physics_top8-tautomer-and-stepped-ce.md) and [latent CE](2026-12-03_forward_latent-ce-zeroce.md) investigate different readers. [38066](2026-12-11_discovery_isomer-grade.md) found a strong overall catalogue gain but no resolved gain on the closest isomers.

**Design.** Preserve the [catalogue arm](2026-12-11_discovery_isomer-fit.md), its fitting role, 24 passes, priors, optimizer and [fixed uniform catalogue alternatives](2026-12-11_board_isomer-support.md). Extend the spectrum input with centered first-order collision energy moments of fragment and neutral-loss evidence. Use 4,096 additional channels. Aligned uses the physical sign. Flipped uses an independent deterministic owner sign on all moments of that owner, retaining the identical absolute vector, ordering and sparsity. No labels enter sign choice. Both arms use the same augmented width. This control tests whether consistency of the direction across molecules helps. It preserves unsigned sensitivity and within-owner co-variation. Adding channels also affects initialization and the dropout path versus the older model.

**Fit isolation.** Use a fresh process with a verified FIT projection and a single inherited weight file descriptor after the parent has independently checked the complete physical stream. The controller still observes mixed raw measurement blocks to route pairs. Only the selected projection is loaded in the model worker. This is a loader separation within the same operating system account. Exclude the separate reserve and protected panels from every stage.

**Prediction before fitting.** Primary aligned .5315, flipped .5285 against catalogue .52845 on the same 18,038 TRAIN receivers with the correct composition. Among queries with measured energy spread, aligned minus flipped +.006 and nearest ≥.80 pair win fraction .596 aligned vs .589 flipped overall. I would view improved orientation transfer as informative only if aligned beats both references on eligible owners and the paired sign contrast excludes zero. A negative result leaves ion resolution and nonlinear energy behavior open. A different worker grades, with exact controller reproduction and frozen inputs before any new answers are read.

**Budget.** CPUjob fixtures, 1 CPU 3G 32s, 2–6 CPU-s/.65 GiB RSS vs about 1s and .35 GiB import floor. CPU plan under 3G one CPU 24s, expected 2–5 CPU-s/.65 GiB vs same minimum. Profile real updates in mlq with gpuscope 4G 14G VRAM 1 CPU, expected 8–16 GPU-s, 26s cap. One warm arm over two epochs measures captures and device throughput. Estimate 2.1 GiB anonymous plus mappings, 11.8 GiB peak reservation vs ~1.8 GiB anonymous and 3.5 GiB resident device storage needed. Both fits together ~32–41 GPU-s (2 × 1680 steps × .008 s plus staged validation and publication), .014 CPU-h, 3.2 GiB anonymous. Use the measured profile to bind the final limit. Compute floor ~26 GPU-s from 38055's 7.73ms steady step plus changes in projection and upload.

## 2026-12-11 · Bound fit after profiling

38093 passed all four fixtures at .71 GiB anonymous. 38107 fixed the signed training plan. 38108 measured 2.072 s upload, 1.812 s with captures then .551 s per 70 warm steps, 5.065 s total. Peak 1.866 GiB anonymous, 2.543 GiB worker RSS, 8.645 GiB reserved and 3.710 GiB allocated on device. 48 epochs require about 26.4 GPU-s of steady work, plus two sets of graphs, transfer and checks. Predict 33–61 GPU-s including possible concurrent scoring and .019 CPU-h or less. Allow 72 s, 1 CPU, 4 GiB host and 12 GiB device. Expect 3.3 GiB host and 10 GiB reserved, minimum 1.86 GiB host for one staged fit including the controller and 3.71 GiB active device memory. [38112](2026-12-11_discovery_energy-moments.md) recovered the artificial sign on 97% of nonempty vectors. This tests ease of reading direction. A tie cannot exclude useful energy information.

## 2026-12-11 · 38115 and independent grade

Both arms trained 1,680 steps. [Receipt](../../data/tmp/discovery_energy_fit_20261211/fit/fit.json) SHA-256 145627f88fbac874d01854e20755b641d7b77d72dfcb8481c02d8e22b8ad4151. The 17,422,317 new entries cover 66,452 fitting owners. Upload 3.13s, aligned 14.54s and flipped 13.22s, 31.71s in total. Worker RSS 2.64 GiB, controller peak 3.73 GiB including mappings, scope peak 2.41 GiB anonymous, 34.52 CPU-s. Two sets of captures retain additional device memory, 3.71 GiB allocated and 11.42 GiB reserved. Training curves ended at .05876 and .05915 BCE.

[38118](2026-12-11_discovery_energy-grade.md) measured .52973 aligned vs .51462 flipped. I overpredicted both, particularly flipped by .01388. The signed vs flipped difference among 16,760 active receivers was +.01581 [.01194,.01957]. Aligned minus catalogue +.00128 [−.00314,.00573] across 18,038, nearest eligible threshold ≥.80 over all 1,032 −.00145 [−.03197,.02836]. Keep the simpler comparator. The model is vulnerable to a corrupted coordinate. We have no established benefit over dropping that coordinate, and the control can reveal its own sign.

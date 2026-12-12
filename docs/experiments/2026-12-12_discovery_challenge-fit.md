---
date: 2026-12-12
line: discovery
arm: challenge-fit
status: completed
result: "38315 trained 5 separate fits in 107.20s. 38328 TRAIN 18,038 supplied formula. Tower .561678 vs .541350, Δ+.020328 simultaneous [.014131,.026525]. Joint .546755, risk .527478."
topics: training-recipe, inverse, architecture, dev-panels, eval-protocol
code: scripts/discovery/challenge_fit.py
scratch: data/tmp/discovery_challenge_fit_20261212/
---

## 2026-12-12 · What should one network learn to keep?

The [rotation trial](2026-12-11_discovery_rotation-grade.md) measured .541350 on a repeated, supplied-formula TRAIN catalogue after expanding the number of training alternatives at unchanged steps. Only 49 of 169 close measured pairs were independently correct at both ends. [38151](2026-12-11_discovery_isomer-weights.md) found a large advantage for assignment over independent choices. [38161](2026-12-11_discovery_stem-scale.md) traced an individual distinction to the split between adjacent bins. [38204](2026-12-11_discovery_round-grade.md) could not establish a gain for separate half-view training, worst-endpoint loss or smoothing. The [historical transfer](2026-12-11_discovery_inverse-live.md) failed outright. The new comparisons ask whether ingredients of a better single model help within this controlled task.

Replace four assumptions, test each alone and integrate all of them during training of one model. Every treatment has one spectrum path, one candidate embedding and one energy at inference. Each fit starts from scratch and all five are judged independently against 38224 rot_pair. No combination of predictions. Use exactly the 70,902 training targets and 424,020 scans, 48.20M distinct rotating query-rival pairs on the original 24-pass schedule. Score after 1,680 optimizer updates each. Train-only physical views for acquisition and joint. No new reader in testing and no answer-conditioned selection. No extra fits or selection by the evaluation panels.

| Order | Change to training or representation | RR@25 forecast | Both correct among 169 |
|---|---|---:|---:|
| risk | Account for overconfident mass approximation when one dangerous alternative is rarely sampled | .545 | 50 |
| exchange | Independent contrasts on distinguishing fingerprint bits, with attention to shared score bias | .549 | 55 |
| acquisition | Retain evidence from either complementary set of measured acquisitions even when pooling dilutes it | .551 | 55 |
| tower | Allow a 1,024-dimensional spectral bottleneck while keeping the molecular representation indexable | .555 | 53 |
| joint | Learn the three objectives together on that wider spectrum representation | .562 | 60 |

The most uncertain part is the interaction between the objectives. A stronger auxiliary signal could displace identification gradients, and the wider representation could simply memorize training facts. Record final loss components and compare held assignments, independent wins, first, paid and full denominator with simultaneous intervals. Use these numerical forecasts in addition to the separate architectural predictions. This experiment measures neither raw formula selection nor de novo generation, no holdout or public interpretation.

### Compute budget

Paired cap 24 GiB for 38224 delivered .55s per epoch, 33.15s total for two fits, 2.5 GiB worker peak RSS, 3.76 GiB controller, 1.94 GiB anonymous. Five complete fits expect 78–129 GPU-s and .038 CPU-h, against 68s replaying the original architecture plus input setup and extra kernels. Views and two wider weight sets should take sampled anonymous to 3.1 GiB and controller RSS to 4.1 GiB including mappings. Use exactly one packed rotation upload and one complementary-view upload. Capture memory can be shared within one model because steps are serialized, optimizer state and every output that survives a replay are external to the graph, gradients are recreated in each step. Validate optimizer steps and finite loss across all arms.

Before fitting, exercise each capture and the real computation for all width buckets across two passes for profile only. Discard every resulting tensor. Profile mlq and gpuscope priority 2, 2 CPUs, 5 GiB host and 27 GiB VRAM, 47s deadline, predict 14–31 GPU-s, .009 CPU-h and 2.65 GiB RSS vs 12s/1.45 GiB minimum import, input and replay. Each fixtures or planning job via cpujob 2 CPUs 4 GiB, 35s, anticipate 3–9 CPU-s and 1.4 GiB RSS vs 1.8s and .6 GiB. Use observed preflight for full admission. Seal separate producer code and authenticated weights through the nested fit controller.

### 2026-12-12 · 38310, 38311, 38313

The joint gradient fixture and registry guard both passed. Fitting plan `74e213bf1e73243676c1f51fdb12d708b14db4f9ed1c5d89c2e18c07da42295a` with code `cd3e8b7f412bc1ee4191a784dd9301014a87c2f6fc1b0375105a2b97d19da509`. 38313 exercised every real shape, 8,192 to 11,648 alternatives, over 700 profile steps. Upload 5.109s, total 16.396s, worker 16.79 CPU-s, 2.677 GiB RSS and 1.737 GiB sampled anonymous. Peak 15.008 GiB device allocated, 20.449 GiB reserved with graph-shared workspace. No weights retained. Epoch replay times in declared order .545, .604, .835, .775, 1.321s. Extrapolated 97.91s of warm replay, plus 7.5s upload and capture and ~5s for controller and weights. Expect 106–121 GPU-s, .033 CPU-h, 3.6 GiB worker RSS, 4 GiB controller RSS and 3.2 GiB anonymous. Use priority 2, 2 CPUs, mlq and gpuscope 5 GiB host and 24 GiB device, 144s cap allowing replay contention, startup and variance in I/O.

### 2026-12-12 · 38315 fit and issue admission

All five independent 1,680-step fits complete, authenticated release `1b260aa505b0630f218e01bdbcb45473cba10c54a0bbe124fab16e75beb0fe6a`. 107.202s elapsed worker, 110.64 CPU-s scope, 2.988 GiB sampled anonymous. Replay took 14.40s for risk, 14.84s exchange, 20.14s acquisition, 18.62s tower and 31.80s joint. The tower fit reached .02959 sampled catalogue loss vs .04416 joint, .04915 exchange, .05028 acquisition and .06479 risk. These are training diagnostics.

[38323 projection](2026-12-12_discovery_challenge-issue.md) used .307/.293/.257s on three representative 262,144-row windows. Full sweep predicted 22.65s at these rates plus 6–9s to load, check and write, ~.009 CPU-h. Projected peak 2.2 GiB RSS and 1.4 GiB anonymous versus 2.04 GiB RSS and 1.15 GiB measured. Use 2 CPUs 3 GiB host 10 GiB device 43s limit under normal admission.

### 2026-12-12 · What transferred

Worker peak RSS 2.922 GiB, controller peak 3.753 GiB. 38327 issued [all five score rows](2026-12-12_discovery_challenge-issue.md) in one physical pass. [38328](2026-12-12_discovery_challenge-grade.md) found +.020328 [.014131,.026525] for widening the spectrum representation. The risk gradient lost .013872 [.008987,.018756]. Exchange effectively tied, acquisition −.001955, combined +.005405 [−.000835,+.011645]. Every estimate uses the same original .541350 comparator.

[38325](2026-12-12_discovery_tower.md) found explicit effective rank increased, but the implicit comparison concentrated. [38329](2026-12-12_discovery_exchange-read.md) shows that the explicit directional improvement is masked by growth of the raw logit norm. [38351](2026-12-12_discovery_challenge-live.md) found .175893 vs .177994 for the two independent scores on 845 reused historical menus. The gain is on a different set of competitors. [Adaptive training](2026-12-12_discovery_adaptive-fit.md) tests representation changes and the remaining sampling deficiency.

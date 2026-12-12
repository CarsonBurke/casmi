---
date: 2026-12-12
line: discovery
arm: rel-reader
status: running
result: unknown
topics: training-recipe, inverse, architecture, dev-panels
code: scripts/discovery/rel_reader_fit.py
scratch: data/tmp/discovery_rel_reader_20261212/
---

## 2026-12-12 · Does assigning ions to the same atom matter?

Search for read-depth, mass-fit, rooted-ion-credit and posterior-award found [the conditional .93414 ceiling at depth 128](2026-12-12_discovery_read-depth.md), [a loss after moving the mass bins](2026-12-12_discovery_mass-fit.md), [the failure of a single relative energy coefficient](2026-12-12_discovery_structure-envelope.md) and [the risk of fitting a posterior on sampled rivals](2026-12-12_discovery_objective-audit.md). Use the full [proposed test](../optimum-2026-12-12.md) of ordering on a label-blind catalogue shortlist. Separate [completion](2026-12-12_discovery_rel-completion.md) from this test. No generated hypotheses, supplied composition throughout the 18,038. No reserve, public score conversion or promotion.

The cheap projection of the model is the frozen [Structure network](2026-12-12_discovery_adaptive-fit.md). Train the conditional part on top 128 per FIT owner chosen by family-excluded replicas of exactly this projection, with misses retained. Only the full FIT projection participates at inference. Each candidate's hypothesis is its original projection energy plus a learned correction. Each ion contributes its mass and loss together with acquisition and abundance. Attend within scan before learning 16 ion summaries. Learn a separate response to the atom state and each of three expanding bond neighborhoods, then combine at the same site. Each summary allocates an explanation across the sites or background. Two summaries can agree through a common site. A separate null outcome competes with the distinct answer keys. Parameter sharing and relative differences across rivals, no input position, structure ID, owner ID, source or reference frequency.

Fit three models on the same signed 70,902 menus, order, batches, and learning rates. Joint uses NLL plus smoothed expected reciprocal utility, CE removes the award, prior learns graph and search plausibility with a constant spectrum. Each is evaluated alone. At fixed joint weights disrupt the alignment of different radii within a candidate, preserving every radius histogram. Separately reassign scan membership and CE together within the owner. These interventions diagnose dependence including distribution shift. This is a conditional reader test with the index frozen. It cannot test whether flow back into first-pass retrieval improves reach.

Prediction before training. Joint .595, CE .592, prior .584 on all 18,038 supplied-composition TRAIN queries, versus .576972. Joint minus misaligned sites +.008, minus scan disruption +.004. Historical 845 mixed RR .220 joint, .214 CE, .195 prior vs .18211 native on exposed menus. Expect real improvement to require learned priors plus cross-evidence and to transfer only imperfectly between half-data and full-data search distributions. No choice by receiver score.

Cost prior. CPU fixtures and role plan .004 CPU-h, .7 GiB anon predicted, floor .0006 CPU-h and .25 GiB imports, no local GPU. Profile the real path at batch 256 across all treatments, estimate 11–28 GPU-s, 3 GiB host peak and 11 GiB accelerator, floor 4 GPU-s for interpreter, device setup, digesting and transferring up to 3.4 GB physical sites and 436 MB ions. Training 12 passes of all owners per model, 9,972 total updates. Estimate 70–165 GPU-s before profiling, 4 GiB host, 13 GiB device, .023 CPU-h. Resident minimum one signed observation and site/code table + batch and runtime. Each epoch has ~435M site rows, 7B responses and four neighborhood lookups per response. Dense atom lookup alone would cost at least 55 GB reads and 111 GB gradient writes per epoch before reuse, plus 70,902 × 16 × 16,384 table coordinates. Measure capture and warm execution separately. No update from profiling is published.

### 2026-12-12 · Integrity and out-of-support rows before fitting

38522 passed seven reader fixtures. 38544 passed 36, two CUDA-only tests skipped, .50 GiB anonymous. [38516 and 38519](2026-12-12_discovery_rel-pool.md) verified the CUDA kernel and measured a median .793 ms forward plus backward vs 11.752 ms in the PyTorch implementation at batch 256 on synthetic menus. 38539 supplied OOF prices, 38548 placed 64,325 of 70,902 answers within the 128, with .471986 RR and 6,577 missing events. The two training replicas each use about half the data. Their calibration may differ from the larger retrieval network. Four known duplicate exceptions were checked, none returned together.

[38547](2026-12-12_discovery_rel-live.md) showed 89 of the 845 historical cases encounter a categoric cell unseen in FIT vs 12 of 18,038 on the receiver. Before fitting, zero learned embedding rows unvisited by any FIT tuple so they cannot contribute random evidence at inference. Keep the continuous physics channels. All profiles and final models use this policy. Reader issuance on 18,038 observations and 2,249,921 actual kept positions × five rows expected 5–12 GPU-s, .003 CPU-h, 2.1 GiB host and 4 GiB device. Floor 2.8s, .7 GiB anon for framework and identity checks, .75 GB unique graph input + labels-free scores and model activations. Verify hashes and exact support before grade. All training and inference use one CPU thread per math library.

### 2026-12-12 · Profile and full fit

38556 FIT preparation sealed 6,577 outside targets, physical role 3b285cd0, source d293db00. 38557 passed the seven controller and vocabulary fixtures. 38558 verified all three CUDA graphs on the two-pass real cost profile, 1,790 active nominal ion cells and 16 adducts. Warm passes of 70,902 menus cost .9351/.8567/.6293s. The analytic sum for 12 visits on the measured kernels is 29.05 GPU-s. Include one capture, one device upload, identity checks and checkpoint I/O. Forecast 39–47 total GPU-s and .013 CPU-h under two CPUs with a 63s limit. Profiled 4.10 GiB peak RSS (including 2.21 GiB mapped sites), 1.60 GiB anon, device reservation ~4.3 GiB. Expect ~2.4 GiB anon with separate physical role controller plus mapped inputs. Admit 4G host and 7G device.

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

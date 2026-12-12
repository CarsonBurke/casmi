---
date: 2026-12-12
line: discovery
arm: rel-issue
status: running
result: unknown
topics: inverse, eval-protocol, retrieval-recall, training-recipe
code: scripts/discovery/rel_issue.py, scripts/discovery/rel_issue_grade.py, scripts/discovery/rel_issue_oof.py
scratch: data/tmp/discovery_rel_issue_20261212/
---

## 2026-12-12 · Model-selected competition before the reader

Search for adaptive-grade, rotation-support and read-depth found [38364](2026-12-12_discovery_adaptive-grade.md), [38214](2026-12-11_discovery_rotation-support.md) and [38485](2026-12-12_discovery_read-depth.md). A perfect second read of the first 128 Structure hypotheses reaches .93414 on 18,038 supplied inventories. The previous 32 alternatives per passage were sampled. The new reader must face the highest-scoring rivals in its own index, including the chance that none is correct.

Receiver first. Select the best 128 physical representatives per query by descending raw [38360](2026-12-12_discovery_adaptive-issue.md) Structure score, then ascending physical representative ID within exact ties. Preserve every owner, all 88,171,434 positions examined, no answer-dependent changes. Forecast exactly 2,249,921 nonpadding slots, .9341 hit rate at 128, parity of first 25 identities and .576972 RR@25 with [38420](2026-12-12_discovery_join-grade.md). Retain a signed menu of physical IDs, scores and owners with source and checkpoint binding. Attach a target index or explicit miss only after opening this release in a different process. Confirm old measured scores with the original tie tolerance. Do not open protected, private, reserve or submission answers.

FIT uses the same physical ordering on all 70,902 owner inventories, held out by family in [rel-oof](2026-12-12_discovery_rel-oof.md), with the [rel-bank](2026-12-12_discovery_rel-bank.md) catalogue. Expect 360,990,403 comparisons, 8,848,807 nonpadding slots, .92 hit rate at 128 and .55 RR@25, potentially lower with less positive training data. No injected target. Truth outside the top 128 gets the same target as no catalogue match. Keep FIT and receiver independent and bind each score to the actual parent. These are supplied-formula development measurements.

CPU fixtures, receiver issue, separate verification and FIT postprocessing each via cpujob 2 CPUs, 4 GiB cap. Forecast 3–8 CPU-s (.0023 CPU-h) per small job versus 1.6s to import, .9–1.5 GiB peak RSS vs .5 GiB minimum. Checking the five-row receiver tape requires one hash pass over 1.76 GB. FIT selection scans 1.44 GB scores once, forecast 7–15 CPU-s (.0042 CPU-h) and up to 2.8 GiB peak RSS, versus 3s to import, authenticate and select. GPU budget to follow after binding the exact bank and fold layout.

### 2026-12-12 · Receiver handoff and FIT budget

38494 passed ten ordering, tie, physical-slot and integrity fixtures in 1.96s at .44 GB sampled anonymous. 38495 issued [receiver](../../data/tmp/discovery_rel_issue_20261212/receiver/menu.json) `5d586a96fde657cbea08a0fb613434995d2c82ae497c3e7f7f623236e127e19d`, 18,544,759 bytes, 2.269 process CPU-s and 1.126 GiB peak RSS. 38502 authenticated 2,249,921 positions, exact parity of every top-25 identity and per-owner tie-aware credit against 38420. Hit 16,850/18,038 (.934139), 446 absent and 742 additional pruned. Structure first .456204, paid .868001, RR .576972, 10,668 families. 2.024 CPU-s, .866 GiB RSS and .426 GiB sampled anonymous. [Judge](../../scripts/discovery/rel_issue_grade.py) hash of bound release and labels `49c2ceba07c742a1b123072f81f87662371c3e5a638d493b156891b972ba9ee4`.

FIT profile and complete sweep use mlq priority 2 and gpuscope, 2 CPUs, 5 GiB host, 14 GiB device. Use the exact FP32 evaluation arithmetic of [38360](2026-12-12_discovery_adaptive-issue.md) for the pinned search policy. No training or mixed model. For each measured owner, encode only with the checkpoint that excluded its family. Group the routed queries by physical formula. For each tile stream only one copy of the fixed features. Learnable projections used by both routes must run twice. Single-route compositions require one projection. Selectively crop the per-route matrix and count redundant projections. Measure three disjoint 262,144-row windows plus authentication and complete query encoding, checking optimized vs native parity on both routes. Forecast 6–15 GPU-s, .0045 CPU-h, 2.4 GiB peak host RSS, 1.45 GiB sampled anonymous and 8–10 GiB device reserved. Profile limit 34s. Floor 4 GPU-s and 1.2 GiB host RSS for interpreter, authenticity checks and loads. Full sweep forecast 30–58 GPU-s, .016 CPU-h, 2.9 GiB RSS and 1.7 GiB sampled anonymous. Lower bound from one 36.68 GB physical read, .8 GB weights, 2.90 GB encoded queries, 1.44 GB device scores, ~867 TFLOP for one candidate projection over the bank before repeats on both routes. Preserve a signed tape in query order and authenticate again under cpujob before top-128 publication. Revisit forecasts after profile.

---
date: 2026-12-11
line: discovery
arm: scan-weights
status: running
result: unknown
topics: inverse, neural-ranker, checkpoints-ema, eval-protocol
code: scripts/discovery/weight_pairs.py, scripts/discovery/scan_weights.py
scratch: data/tmp/discovery_scan_weights_20261211/
---

## 2026-12-11 · Did the relation survive the learned projection?

[Legacy weight-first](2026-11-07_legacy_weight-first-checkpoint-reading.md) inspected 665 tensors. [Follow-up](2026-11-08_legacy_weight-space-reading-of-inverse-forward-readouts-and-poe.md) found an instrument shortcut only after interventions. [38072](2026-12-11_discovery_isomer-mechanism.md) measured learned channel shares. [38138](2026-12-11_discovery_scan-grade.md) compared different training runs and could not establish an improvement from adding the measured pair statistic. Here read the frozen 38135 weights directly first and then replace specific activations in the *same* checkpoint. Do not fit weights, select a policy, change a threshold using outcome labels or touch any protected panels.

**Prediction before reading weights.** The learned scalar on the scan branch began at .025. I predict it ends below .022 on both fits. Predict >20 effective channels by participation ratio out of the 48 input directions, under 15% of the absolute squared input-table change above nominal mass 600, and no greater than 2× median norm difference between loss and fragment projections. Expect little specialization in auxiliary mixing (effective rank ≥80 of 256). Compare each arm only against its own deterministic initialization and against the matching shape. Report exact state and projection hashes. Weight magnitude alone is not effect.

**Separate intervention.** On the TRAIN fold-0 diagnostic bank from [37947](2026-12-11_discovery_refit-model.md), load the recorded drawings of the 18,038 measured owners and study all unordered same-formula pairs. No catalogue candidates or misses represented on this conditional bank. Expect 823 owners involved in ≥.65 pairs. This differs from [38122](2026-12-11_discovery_isomer-exchange.md) in coverage and drawing. Share the exact R2 roster with the catalogue weight study. Apply the original measured table, the diagonal-imputed table, the mean product alone and the base spectrum alone with all learned parameters fixed, preserving the other input branch. Include the diagonal-trained reader as a direction control. Measure movement relative to the base projected signal, representation change, directions flipped, correct assignments and both direct choices on ≥.65. Only compare to single-scan controls at identical weights. Predict median branch norm under .20 of base, median paired-minus-imputed change under .05, and <5% of close directional wins changed by removing only off-diagonal terms. Predict at least twice as many decisions changed by dropping the full branch. A branch causing movement without a net improvement indicates a discrimination or supervision problem. No extrapolation from this deliberately closed support.

**Budget.** One cpujob 2 CPUs 4 GiB 32s computes signed measured-pair roster and verifies raw parameters against initial state. Forecast 2–9 CPU-s (.0025 CPU-h) / 1.9 GiB RSS, .9 GiB anonymous vs 1.5s/.7 GiB for role and state reads. Synthetic intervention tests 1 CPU 3 GiB 30s, 2–5 CPU-s .7 GiB RSS vs 1.5s .4 GiB imports. GPU via mlq and gpuscope for real physical projection and sparse pair scores. Estimate 8–18 GPU-s, 9–19 CPU-s, 2.7 GiB RSS, 5.5 GiB reserved against 4s and 1.8 GiB RSS authentication and activation floor from 38136. Use 2 CPUs, 4 GiB host, 8 GiB device, 29s limit. Profile the full sparse path on these formulas once. No 23.95 GB catalogue expansion, no repeats except a failed validation. Preserve compact roster and aggregate results only.

---
date: 2026-12-12
line: discovery
arm: observed-tail-contrast
status: running
result: unknown
topics: inverse, architecture, dev-panels
code: scripts/discovery/observed_tail_contrast.py
scratch: data/tmp/discovery_observed_tail_contrast_20261212
---

## 2026-12-12 · Candidate-specific recurrence outside the original evidence

Searches for omitted-only, recurrent anchor, same route and ppm drift locate [39821](2026-12-12_discovery_observed-tail-inventory.md), [39760](2026-12-12_discovery_charge-calibration.md), [39833](2026-12-12_discovery_path-scan-context.md) and [the visible assay](2026-12-12_discovery_prospective-observation-loss.md). 83.09% of prospective omitted repeat pairs lack a retained matching path. Same-route incidence within the wide window is common even in a shifted-control pairing. Assess the strength and specificity of tight physical support on raw history and prospective, before any labels. No grades or model updates.

Use connected components of the measured 5ppm reciprocal pairs on compatible parent and adduct. Keep components with ≥2 distinct scans, no duplicate occurrence in the same scan, no retained mark anywhere in the component. On each active candidate require two directly linked observations share the same oriented fragment, isotope, H transfer and carrier. Count that component once. Compare broad, direct ≤5ppm, and direct with complementary residual ≤5ppm × hypot(parent, product), all in absolute Da after scale conversion. Direct plus complementary residual equals the parent residual, so this is an admissibility test and never two independent observations. Apply the same test to ±11.2334 mDa shifts of the whole cluster with opposite loss shifts. Unlike the earlier pairing null, it preserves all repeat opportunities and precursor masses. Repeat diagnostically after subtracting [the unlabelled scan drift](2026-12-12_discovery_charge-calibration.md) in the two deemed coordinates. The drift may include the measured responses themselves. The uncorrected joint contrast is primary.

Count candidate-specific singletons and exposure of tied same-formula identities. Measure pair resolution among ties in the retained 96 under broad and narrow support. Count hidden interactions which already have a retained broad route separately. Measure support opportunities against both matched displacements. Predict tight raw joint matches on 15–45% of omitted components, at least 2× the mean symmetric null. Predict <15% of same-formula binary ties will separate, and less than 20% of supported components will isolate exactly one candidate. Keep all raw positions and no reserve, test or protected owners.

Synthetic fixtures via 1 CPU, 2 GiB 49s, predict ~.004 CPU-h and .9 GiB RSS vs .4 GiB imported runtime plus JIT. Census using the 39821 aligned incidences and the signed drift projection under cpujob 2 CPUs 5 GiB 109s. Estimate .014 CPU-h 3.2 GiB RSS 1.7 GiB anonymous vs 16.99 CPU-s and 1.25 GiB anonymous for 39821 plus candidate component masks. Avoid dense event products and retain aggregate summaries only. No GPU.

---
date: 2026-12-12
line: discovery
arm: recurrence-grid
status: completed
result: "40395 grid probe. Below 100 Da the BF16 pair reveals phase at .859 and .882 accuracy. Centered fixed-support integer-shift perturbation p99 .00446 and .00612 raw log evidence, ungraded products."
topics: inverse, architecture, dev-panels
code: scripts/discovery/recurrence_grid.py
scratch: data/tmp/discovery_recurrence_grid_20261212
---

## 2026-12-12 · Can sub-tick roundoff disclose the intervention?

Searches for quantization, phase leak, recurrent displaced and phase found [39916](2026-12-12_discovery_observed-tail-contrast.md), [40162/70](2026-12-12_discovery_recurrence-routes.md) and [40342](2026-12-12_discovery_recurrence-batch.md). No grid-only test found. The phase is excluded from [location inference](2026-12-12_discovery_recurrence-contrast.md). But each signed residual is quantized at 10 µDa and then shifted by ±11.2334 mDa or 0 before recoding in 1/127 units of 5 ppm. So every displacement arm is on its own grid, especially visible at low m/z. No explicit phase feature is required to identify it. A phase-sensitive grid probe could invalidate a high-capacity discriminator as a test of positional evidence.

Before reading grades, measure whether the two BF16 inputs mean component m/z and direct residual, on their own, recover the intervention. Predict ≥70% balanced 3-class accuracy below 100 Da, near-chance above 250 Da and above .45 overall. Equal weight each distinct supported component-window, route effects averaged within it. Exact recorded strongest m/z is a more informed probe. No fit, grade, labels, reserve or test.

Separately measure whether the shallow learned head could exploit such differences. For each certified state, derive an analytic log-rate sensitivity from the absolute MLP weights, activation derivative ceiling 1.100 and output derivative ceiling 1. For one direct or complementary residual code step, multiply each signed and absolute input weight jointly by its BF16 code change. Predict a <.2 conditional upper bound per code step on both coordinates. Evaluate on real physical m/z including the largest possible code movement from shifting back to an integer tick, at fixed membership. For the centered arm, which has no hidden conditioning, measure the signed location-denominator perturbation from re-centering shifted residual values. Use the inferred nearest raw tick for ambiguous observations, keeping all support, clipping and exposures frozen. This is a within-model perturbation for a specified counterfactual, excluding a retraining effect, support changes and internal BF16 arithmetic error. Expect median absolute candidate effect <.001 and p99 <.03. Condition on all products slots with supported displaced measurements. No further scaling by owner acquisition count for this diagnostic, so per-structure effects are larger than under the reader normalization.

CPU/GPU estimate .005 CPU-h / zero GPU-s for synthetic grid, code, support, bound tests. 1 CPU 2 GiB 38s, .7 GiB anonymous vs ~.5 GiB import. Both exposed products on the same pass over 5.8M events CPU 2 CPUs 3 GiB 57s, .009 CPU-h expected, 1.7 GiB RSS .95 GiB anonymous vs ~.6 GiB imports and authenticated mapped 132 MB. Lower bound one read of 5.8M 12-byte events, reduction to component and position, two passes through the 32×16 matrix and fixed CPU checkpoint authentication. Stream by virtual block. No edits to upstream sources.

### 2026-12-12 · 40395 fractional displacement is visible

[40393](../../data/tmp/discovery_recurrence_grid_20261212/grid-test.log) passed both fixtures. [40395](../../data/tmp/discovery_recurrence_grid_20261212/grid.json) ungraded historical 845 and prospective 1,438 on signed fit 7e59540f and [40170](2026-12-12_discovery_recurrence-routes.md). 5.82 CPU-s, 1.16 GiB mapped RSS, .60 anonymous. Weighted nearest-grid phase accuracy in the three mass bands and overall follows. Balanced chance .3333.

| Panel and m/z source | Below 100 | 100–250 | 250+ | All |
|---|---:|---:|---:|---:|
| History BF16 component | .85873 | .51379 | .31680 | .50309 |
| History strongest mark | .94073 | .53270 | .29538 | .51931 |
| Prospective BF16 component | .88249 | .51854 | .31174 | .51942 |
| Prospective strongest mark | .95048 | .53339 | .29396 | .53386 |

Both residual axes admit an original tick consistent with the signed bytes for all 438,600 and 2,370,905 shifted events. Snapping the fractional shift to integer ticks at fixed incidence changes encoded values for 212,438 and 1,256,249 events. Conditional weights imply an analytic log-rate change ≤.03943 for one code step on both residuals in continuous arithmetic, holding learned hidden states fixed. For actual inferred code movements the bound at p99 was .02641 and .02637. In the centered head, with BF16 input precision then FP32 activations, median absolute candidate log-denominator movement .000445 and .000706, p99 .00446 and .00612 and maximum .01345 and .07358. 33,042 and 102,029 offers with at least one displaced event. The observed grid allows a nonlinear test to detect treatment. The current smooth centered head has small sensitivity on the measured configuration. These results do not cover support changes, retraining, extra capacity or exact BF16 layer arithmetic. For future displacement designs choose exact integer ticks, e.g. ±11.2300 mDa, at the point of support formation. No policy outcomes used.

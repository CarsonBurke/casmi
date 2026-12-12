---
date: 2026-12-12
line: discovery
arm: precision-mechanism
status: completed
result: "40266 TRAIN Enveda strong positive n=85,831. Learned product shift −.229mDa opposes measured +.50. Shift alone −.0445 nats, width alone +.0935, both +.0418."
topics: inverse, architecture, formula-adduct
code: scripts/discovery/precision_mechanism.py
scratch: data/tmp/discovery_precision_mechanism_20261212/
---

## 2026-12-12: Does the fitted calibration recover a physical measurement displacement?

Searches for precision-path, precision calibration and residual-mixture located [40090](2026-12-12_discovery_residual-mixture.md), [39996](2026-12-12_discovery_residual-background.md) and [40218/40231](2026-12-12_discovery_precision-path.md). On Enveda-180 strong positive products, an additive correction of +.57 mDa product and +.70 metadata improved mean fitted log density by .0187 nats in 39996. The response heavily favored the loss kernel. A discriminative fit can increase the likelihood ratio of a true structure by shifting spurious routes, widening nuisance peaks, suppressing true common ions or changing the resolution of isolated products. This mechanism read checks whether the inferred shifts agree with unambiguous signed products at all.

Use only authorized TRAIN labels through the signed 40231 FIT chain. Use exactly the same uniformly spaced 4,096 owners each with and without any Enveda acquisition from [40090](2026-12-12_discovery_residual-mixture.md). Among retained charge-compatible anchors at 10–80% parent, ordinary declared carrier, unique signed mass pair on truth, separate positives and negatives and require ≥1% power for strong subset. Assign the strongest same-inventory prior rival as in 40090. Apply the signed scan context and raw observations to frozen 40231 response. Report measured and predicted direct, metadata and loss displacement, median absolute errors before and after each, density change from shifted centers alone, widths alone and jointly versus disabling both at fixed weights. Also compare the background-adjusted density on singly identifiable hypotheses and the true-minus-rival preference when candidates have distinct unique masses. This local conditional log-density is distinct from the structure log-loss, which needs all route rates and offers and is measured on the independent issue grades.

Predict mean gain ≥.005 nats from enabling calibration on strong positive Enveda products. Expect median product displacement ≥+.20 mDa and positive metadata displacement at least as large, negative shifts smaller by ≥.20 mDa. Predict lower absolute corrected loss error but unresolved direct error because the response mostly conditions on observed precursor deviation. Predict the nuisance and integrated width terms absorb more of the observed structure gain than a physically interpretable shift does. Assess actual reliability and width by cohort without assigning a causal explanation to an arbitrary mixture probability.

CPU-only fixtures 2 GiB cap, 2 CPUs, 33s, .003 CPU-h and .8 GiB anon/1.1 RSS vs .5 imports. Full sparse read 4 CPUs 6 GiB cap, 69s, .011 CPU-h, ~2.4 GiB anonymous vs 1.6 archive verifier and signed context, ~6 GiB mapped RSS. Minimum ~.005 CPU-h to authenticate, gather two slots and execute the two models over 8,192×96 anchors. Reuse signed graphs, packed assignments, source order, scan features and cohort selection. Compute only the selected 8,192 slot pairs, no new per-owner artefact.

### 2026-12-12: Opposite shift, narrower width

40261 passed two fixtures including directions and nuisance. [40266](../../data/tmp/discovery_precision_mechanism_20261212/fit.json) SHA 31182fef3d1f93c38820fd730a01a09d329522fc76919a2a7b130a359df602a9. All 12 cohorts and every distinct rival count matched the 40090 specification. These are local response probes with the fitted parameters loaded into a CPU float32 model. Scan context uses signed BF16 payloads. Per-point density is evaluated at float64. The reported errors are medians of absolute errors (key mae). The metadata displacement and product displacement below are medians taken separately, so the difference of medians need not equal median loss shift.

| Strong unique TRAIN group | N | Observed product / metadata mDa | Predicted product / metadata mDa | Width median | Δ log-density shifts | Width | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda positive | 85,831 | +.50 / +.72 | −.229 / −.277 | .956 | −.0445 | +.0935 | +.0418 |
| Enveda negative | 18,802 | −.01 / +.25 | −.210 / −.165 | .700 | −.0124 | +.0409 | +.0232 |
| Other positive | 102,886 | −.10 / .00 | −.242 / −.070 | .740 | −.0147 | +.1639 | +.1399 |
| Other negative | 34,209 | −.56 / +.01 | −.220 / −.138 | .646 | −.0145 | +.0682 | +.0523 |

The combined effect exceeds .005 nats in all strong groups. The displacement prediction failed. Enveda positive median absolute residuals for product, metadata and loss rise from .770/.720/.520 to .974/.998/.602 mDa. Negative rise from .620/.280/.730 to .701/.430/.765. Shift-only mean log-density is lower than frozen zeroing in every group, including low-power and repeated slices. The strongest negative cohort hides a −.0272 nat overall Enveda negative joint effect. Width alone favors the high-power groups. A common learned shift cannot be interpreted as an estimate of a physical instrument bias from these weights.

Enveda positive strong learnt probabilities .501/.017/.008/.462 direct broad / narrow / proportional / loss and .045 chemically assigned null. The same-peak reliability averages .617. Mean background-adjusted gain in log score +.0444, split into −.0337 by shifts alone and +.0860 width alone. On 8,020 paired distinct unique signatures the conditional log-score margin is 2.6199 frozen, 2.5970 shifts, 2.7478 width, 2.7174 both. All four prefer truth in 78.95% of these pairs. These are observed-product preferences. The source-conditioned displacement mismatch motivates physically supervised regression decoupled from the owner competition.

4 CPUs, 42.16 CPU-s total measured in scope, 1.90 GiB anonymous and 3.45 mapped RSS. 6.78s signed setup, 3.88s sparse signature selection, 8.23s frozen probe including .176s first block. No new per-owner cache or fitted update.

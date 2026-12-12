---
date: 2026-12-11
line: discovery
arm: isomer-weights
status: running
result: unknown
topics: inverse, architecture, checkpoints-ema, eval-protocol
code: scripts/discovery/isomer_weights.py
scratch: data/tmp/discovery_isomer_weights_20261211/
---

## 2026-12-11 · Where does the shared winner enter the catalogue score?

### Predictions before opening weights

The [static weight reading](2026-11-07_legacy_weight-first-checkpoint-reading.md)
found strong common directions in other models. The [subsequent probes](2026-11-08_legacy_weight-space-reading-of-inverse-forward-readouts-and-poe.md)
showed that seemingly physical domain inputs could identify a library.
[38072](2026-12-11_discovery_isomer-mechanism.md) found little net change
from removing the contribution of shared explicit bits in near pairs.
[38122](2026-12-11_discovery_isomer-exchange.md) showed catalogue assigned
313/438 ≥.65 measured pairs correctly but got both rows right in 118.
It chose the same candidate on both observations in 304, including 195
positive exchanges. Other measured owners at the same formula gave a
weak centering correction. No prior measurement found isolating the
38057 spectrum mean and nonlinear structure path on these pairs.

Read only the frozen catalogue scorer from the authenticated
[38057 fit](2026-12-11_discovery_isomer-fit.md) and its physical training
projection. Compute an owner-weighted mean normalized query on the
70,902 fitting owners, before loading the separate TRAIN fold-0 receivers.
Use [weight_pairs](../../scripts/discovery/weight_pairs.py) on
`refit_model_data.receiver(plan)` with all 18,038 owners. Here the candidates
are the actual recorded owner drawings, including keys missing from the
large database. This changes both the drawing and eligibility relative to
38122. No catalogue rebuild, extra candidate, new fit, parameter search,
held-panel contact or deployment. Establish the denominators anew.

Primary set is every unordered same-formula pair of recorded Morgan-2
Tanimoto ≥.65. Include the broad population, ≥.80 and a full recorded
acquisition-bundle match at ≥.65 as controls. Replicate the 38122 exact
assignment, strict both-correct and same-winner conventions. For margin
u of A over B on A and v of B over A on B, call (u + v) / 2 the exchange
and (u − v) / 2 the intercept. The latter includes any shared spectral
features as well as a possible structure-only bias. Compare equal-weight
pairs, joining pairs through either endpoint's family. Use 4,096 paired
whole-component draws with at least 20 effective components. Report
diagnostic, conditional intervals without multiplicity adjustment.

Read the actual masses-to-hidden, explicit readout, learned query,
first structure map and residual weights. Report matrix energy ranks and
alignment of linear query-to-bit maps. Compare measured spectral,
hidden, normalized query and learned structure directions. Use the
checkpoint's exact log-odds projection L and Gram LᵀL to compute the
explicit score via a 256-dimensional representation. Keep the original
BF16 rounding of observed sparse coefficients and FP32 encoders. Verify
the compressed scores against native full-vector forward scores on close
pairs. Compute the exact contributions of the two heads to exchange and
intercept. Decompose the structure residual after the last normalization,
holding its actual denominators fixed, and distinguish that attribution
from rerunning with the residual bypassed.

Primary intervention subtracts the fitting-set mean query from both
endpoints. Test the change to both correct, holding exchange fixed. Also
subtract the deterministic no-input query or the pair-average query
using just precursor neutral mass and acquisition channels. The latter
is a privileged metadata control. Measure exact preservation of exchange.
Separately compare explicit-only, learned-only, bypassing the structure
residual, removing the learned query bias, omitting precursor/context
inputs, context alone and equalizing the two explicit bit-count denominators.
These can change exchange. Compare candidate preferences to fingerprint
cardinality and the checkpoint's fitting bit prevalence. The stored BCE
prior does not enter the ranking score directly.

Forecast 450–580 close pairs and 45–75 very close pairs. At ≥.65 predict
assignment .72, both .28, same winner .68. I expect the learned branch to
have ≥3× the RMS intercept of the explicit branch. Expect query cosine
>.75 on the learned branch. I predict the global fitting mean removes
<15% of intercept mean square and changes both correct by +.01. Removing
precursor/context inputs may shift assignments by less than .03. I expect
the nonlinear structure branch to increase intercept RMS by ≥15% compared
with bypassing its residual, with at most .04 gain in assignment. A large
positive change from subtracting a spectrum-independent direction would
motivate a different study from a loss localized to observation-dependent
interactions. A paired diagnostic cannot predict a full-ranking gain.

### Compute declaration

CPU only. Synthetic fixtures via cpujob 2 CPUs 3G, 32s, predicted
2–7 CPU-s, .68 GiB RSS, imports floor 1.5 CPU-s and .4 GiB. Main assay
via cpujob 2 CPUs 5G, 63s, estimated 9–40 CPU-s (.0111 CPU-h) and
2.2 GiB RSS. Minimum ~5 CPU-s and 1.35 GiB for signed checkpoint and
physical projections, ~49 GB sparse weight traffic and ~0.2 TFLOP on
the query and structure networks. Use a representative input slice
inside this single job for a measured projection rate, then consume those
same activations. No repeated dense structure or score store. Keep only
the aggregate and integrity hashes. Total grant .08 CPU-h.

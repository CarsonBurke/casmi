---
date: 2026-12-11
line: v35
arm: relation-mechanism
status: running
result: unknown
topics: architecture, forward-model, neural-ranker, eval-protocol
code: scripts/v35/relation_mechanism.py, tests/test_v35_relation_mechanism.py
scratch: data/tmp/v35_relation_mechanism_20261211/
---

## 2026-12-11: relation-mechanism (v35)

### 2026-12-11 · Prediction before inspecting learned weights or activations

The [Protenix review](../protenix-review-2026-12-11.md) motivates communication through shared
elements. The [relation fit](2026-12-11_v35_relation.md) established a working contraction.
The [transfer result](2026-12-11_v35_relation-transfer.md) compared separately fitted models.
The [V34 activation study](2026-12-11_v34_activations.md) showed why a within-model intervention
helps localize a change. No prior relation-mechanism record found.

For a bounded activation probe use 1,024 whole acquisitions of width at least four selected
uniformly without replacement in the native 01677907 fit grid by NumPy generator 37632. Use
only offsets, globals and observations, no outcomes or other population. Retain every rival,
including zero-ion scans if sampled. Report the subset with raw top-two gap ≤1 nat separately.
Score the frozen e182def8 fit in float64 on CPU after the usual float32 preparation. Use identical
batch shapes and slot order within each comparison. Verify reconstruction against the actual
module. No training, selection, CUDA, held observations or transfer scores.

Keep each trained network fixed. For paired and recycled replace the shared-ion product with
the product of the two marginal means in every pass. This subtracts the channel covariance.
Also remove the entire gated message projection. In a third control restore only the diagonal
covariance, separating dependence on other drawings from the same drawing's two channels.
For recycled also bypass the recycle projection alone, or remove shared ions only in the first
or last pass. Report module weight norms and movement from common initialization. Track the
shared-ion change relative to the native relation, gated return, pooled representation,
learned correction and logits. Center across recipients within each acquisition to isolate
discriminative changes. Compare RMS values over equally weighted scans. Compare each
counterfactual shift of the intact top-two margin to its gap, and record winner changes
with ties and a separate 1e−11 numerical guard. Include the separately trained local logits for scale.

Predict the median absolute shared-ion shift under 10% of the top gap, less than 2% strict
winner changes, and smaller contrast than removing the whole gated return. Expect first-pass
covariance to have a smaller effect than last-pass covariance. These lesions are outside the
fit distribution. Common-mode cancellation, self terms, normalization and nonlinear interaction
make weight norms, intermediate RMS and full-minus-lesion differences insufficient for causal
attribution of a between-fit score difference. A sensitivity on anonymous fit observations is
neither an accuracy measurement nor evidence of transfer.

Synthetic fixtures via cpujob, 2 CPUs, 3G, 35s, ~3–8 CPU-s (.0023 CPU-h) and .75 GiB RSS
against the import and small contractions floor of 1.5 CPU-s and .4 GiB. Probe via cpujob,
2 CPUs, 3G, 54s. Expect 6–24 CPU-s (.0067 CPU-h) and 1.3 GiB RSS. Minimum ~3 CPU-s and
.6 GiB for imports, authenticating the 410 MB grid, gathering ~350k candidate-ion rows,
shared intermediate contractions and the distinct counterfactual readouts. Batch the signed
preparation and slice the activation computations to bound peak memory. Both jobs use 0 GPU-s.
Retain one aggregate report, no per-scan tape.

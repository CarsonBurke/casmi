---
date: 2026-12-11
line: v35
arm: relation-mechanism
status: completed
result: "1,024 width≥4 training scans, fixed weights. Removing shared-ion covariance shifted the top gap by a median 3.70% paired / 3.46% recycled and changed 0 / 1 winners. First-pass effect .310 RMS logits vs last .154. No labels."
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

### 2026-12-11 · Synthetic verification before reading fit activations

Job 37664 passed all five tests in `tests/test_v35_relation_mechanism.py`. Each lesion
agreed with a separate intervention in the native module to 1e−13, including the
sender-by-sender construction of the self-only control. Also checked complete sampling,
padding, empty ion axes, ties and third-place reversals. The job used 2.01 CPU-s and
.44 GiB peak anonymous and resident memory.

### 2026-12-11 · Fit activations and counterfactual decisions

37686 used [the probe](../../scripts/v35/relation_mechanism.py) on 1,024 acquisitions,
8,608 slots and 405,906 candidate ions. The reconstructions agreed with the original
model in native fit order to 1.43e−14 maximum absolute logit error. All fitted leaders
cleared the numerical guard. The median raw gap was 2.41 nats. Median fitted gaps were
17.29 paired and 17.20 recycled.

The shared-ion term had measurable amplitude. With identical incoming states, removing
covariance changed 24.1% of the paired relation RMS and 19.7% of the gated return RMS.
Recycled first pass gave 23.6% and 19.3%, last pass 19.1% and 11.9%. The paired and
recycled gated projections moved .787 and .761 in Frobenius norm from initialization.
The recycle projection learned norm 1.461 from zero, spectral norm .865 and stable rank
2.85. The corresponding unused matrix stayed exactly zero in both single-pass fits.

Each row compares the intact fit to a specific intervention, keeping all weights fixed
except in the separately trained local comparison. RMS changes use candidate-centered
values with equal weight per acquisition. The shift columns divide each absolute change
of the original top-two margin by that acquisition's intact gap. Winner changes count
any new candidate beating the prior leader by more than 1e−11.

| Fit | Intervention | Δ pooled / pooled RMS | Δ logit RMS | Median shift | P90 shift | Winner changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Paired | Independent ions | 7.48% | .515 | 3.70% | 10.43% | 0 |
| Paired | Keep self covariance only | 3.82% | .227 | 1.12% | 3.82% | 0 |
| Paired | Remove entire message | 35.92% | 2.872 | 39.61% | 56.39% | 5 |
| Paired | Separately trained local | — | .354 | 3.09% | 8.68% | 0 |
| Recycled | Independent ions | 5.05% | .390 | 3.46% | 8.48% | 1 |
| Recycled | Keep self covariance only | 2.49% | .173 | 1.11% | 3.63% | 1 |
| Recycled | Remove entire message | 25.46% | 1.873 | 25.19% | 41.53% | 4 |
| Recycled | Bypass recycle projection | 36.54% | 2.970 | 39.82% | 51.24% | 4 |
| Recycled | Independent first pass | 3.76% | .310 | 2.91% | 7.09% | 1 |
| Recycled | Independent last pass | 2.28% | .154 | 1.24% | 4.50% | 1 |
| Recycled | Separately trained local | — | .512 | 5.26% | 15.03% | 1 |

Removing shared ions changed 8.31% / 6.34% of the learned correction RMS and
6.67% / 5.06% of the whole logit RMS. Even among the 169 scans with raw gap ≤1 nat
(median .46), median fitted gaps were 7.14 / 6.40. Median relative shifts were
4.76% / 4.31% and all 0 / 1 winner changes fell in this subset. The prediction of
small relative changes held. The first pass had a larger effect than the last, reversing
the pass-specific prediction. A signal can survive recycling and rarely determine a
choice in this training population.

The self-only control includes the marginal rival terms, so the smaller effect of
removing off-diagonal covariance measures sensitivity to shared ions across drawings.
These ratios compare distinct representations. They cannot be multiplied into a retention
fraction or added as explained variance. The fixed-weight interventions can put a
model outside its training distribution. A differently fitted model can compensate
through its other channels. Large fitted margins motivate checking whether the training
contrasts are hard enough. This probe cannot identify which choices were right or the
cause of any transfer difference.

[Aggregate report](../../data/tmp/v35_relation_mechanism_20261211/report.json), 20,116 bytes,
SHA-256 `dccb9fdac971bdee34acb6f56e78553b0a32d8c6f980048b6ce6e8fc885a4baf`.
37686 used 8.36 CPU-s in mlq, .89 GiB process peak RSS and .90 GiB peak cgroup memory
including mapped pages. Peak anonymous memory was .57 GiB in the sampled scope. No GPU.

```sh
scripts/host/cpujob --mem 3G --threads 2 --time-limit 35s --name v35-relation-mechanism-tests -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q --tb=short tests/test_v35_relation_mechanism.py
scripts/host/cpujob --mem 3G --threads 2 --time-limit 54s --name v35-relation-mechanism -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.v35.relation_mechanism
```

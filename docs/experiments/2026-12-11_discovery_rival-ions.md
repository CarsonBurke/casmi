---
date: 2026-12-11
line: discovery
arm: rival-ions
status: planned
result: unknown
topics: forward-model, neural-ranker, eval-protocol
code: scripts/discovery/rival_ions.py
---

## 2026-12-11: rival-ions (discovery)

Can one same alternative explain a candidate's unexplained peaks across scans? [37918](2026-12-11_v35_common-forward.md) preserved 11,316,076 scan-candidate-peak cells. [37935](2026-12-11_discovery_common-e.md) pooled to 6,268,106 then scored. The [common choice](2026-12-11_discovery_common-choice.md) head sees two new physical values. [Legacy observation](2026-11-19_legacy_toy-observe.md) found .962 RR for the E180 replicate comparison on measured rivals and withdrew extrapolation to the whole database. [Ion residual](2026-12-11_discovery_ion-residual.md) failed on a restricted challenge set. [Relations](2026-12-11_v35_relation.md) improved local ambiguous RR by .00252 with transfer −.00448. No presumption of transfer here.

Following the [Protenix review](../protenix-review-2026-12-11.md), keep each *same opponent* fixed across observations before reducing. Conditional on observed ions, measure whether an entire challenger explains multiple intense failures together, whether supporting peaks cohere across different measurements and if candidate-specific relative intensities agree. Use the ranker's actual rivals, no true ion or parent labels. A posterior here is a model output. Only the external listwise judge can learn how much to trust it. Preserve the candidate axis, unknown formulas, all menu sizes, common E and Forward release. Avoid answer, identity, prior rank, acquisition source, held score or teacher targets.

Diagnostics without identification grades. Measure candidate-discriminating observed support and intensity mass before vs after E peak selection, explainable disagreement between close rivals and within formulas, spread and residual variance of each column after the two scalar gaps, on complete 845 development input only. Predict E omits over 20% by count and less than 15% by safe weight of high-contrast observations. Expect at least a quarter of within-menu variance in standardized pair evidence left after linear projection against the two supplied scalar gaps. A residual can be noise. No search over identification grades, features and ridge scales freeze before the external judge. The model's coverage of latent missing ions cannot be established here.

All CPU via cpujob, no GPU. A streamed 232 MB authenticated native array plus one menu of at most 41 candidates over 256 peaks per scan and its small pairwise Gram matrix costs .22 GiB mapped plus ~.45 GiB anonymous for numeric and Torch imports. Minimum one pass over 11.3M cells and Gram operations at 41 rivals for ~.9G flop per matrix type. Expect 2–9 CPU-s per full read, 1.4 GiB RSS, .65 GiB anonymous, 3G cap with one BLAS thread. Synthetic tests via cpujob 2G one CPU, expect 1–5 CPU-s .45 GiB RSS vs .5 CPU-s and .12 GiB imports. Total .04 CPU-h including one complete real profile, audit, tests and verification. Read v8 physical arrays, common E and numerical formula slot axis only. No new persistent assets.

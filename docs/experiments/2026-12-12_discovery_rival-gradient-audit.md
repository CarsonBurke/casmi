---
date: 2026-12-12
line: discovery
arm: rival-gradient-audit
status: completed
result: "40421 synthetic 5 of 5. Physical-key derivative reference within 1e-12, +6 candidate shift changed query update by over .001. 40481 separate casts restored BF16. Narrow FP32 measured dC drifted 3.815e-6."
topics: inverse, training-recipe
code: tests/test_discovery_rival_gradient_audit.py, scripts/discovery/rival_gradient_precision_audit.py
---

## 2026-12-12 · Independent physical-key derivative test

Records search rival-gradient, exposure and reciprocal found [the registered training treatment](2026-12-12_discovery_rival-gradient.md) and [the reciprocal diagnostic](2026-12-12_discovery_crossfit-mass-reciprocal.md). Independently exercise the training update on identical physical keys that appear in both shared and private columns. One unique parameter row per physical drawing. An arbitrary scalar per drawing contributes additively to every query through a final constant-one query coordinate. Construct a dense surrogate with each query contrasted against the literal live group and compare both gradients including the unmodified ordinary loss. Exercise inactive peers, singleton formulas, measured-only denominators, exact and partial random inventories, noncontiguous group rows and multiple overlap counts. Predict equality of the projected update to this tangent surrogate in float64 within 1e-12, and equality of additive candidate derivative to the original uniform one, while actual score-bias interventions can alter the extra query update through the probabilities.

Synthetic CPU only. No data, fitted models, outcomes or GPU. 1 CPU, 3 GiB 31s cpujob. Expect .001–.003 CPU-h, .9 GiB RSS and .6 GiB anonymous vs ~3s and .45 GiB imports. Tiny exhaustive gradients under .1 CPU-s.

### 2026-12-12 · Exact tangent, conditional sensitivity

40421 passed all five fixtures in 1.89s with .36 GiB anonymous. Both gradient modes matched the explicit shared-identity reference with and without the +6 bias shift within 1e−12. Full measured and compact controls and per-candidate additive gradients matched, including inactive and singleton formulas. The additional query gradient still changed by >.001 when only the test rival's identity offset changed, because a candidate's absolute score affects both normalizers. The fixture makes no empirical claim about frequency or transfer of this mechanism in real spectra. Recheck after binding the test helper's enclosing loop variables explicitly for linting. Same CPU budget.

### 2026-12-12 · Precision path diagnosis

40439 repeated all five physical-key checks in 1.78s, .38 GiB anonymous. The upstream [40425 exact-support fixture](2026-12-12_discovery_rival-gradient.md) nevertheless found a last-bit FP32 gradient drift and BF16 drift reaching 4 in a mass embedding. Isolate both sources on its synthetic 8-query input. Compare separate and shared low-precision query casts, and identical or unpadded normalizer widths. Predict the BF16 difference follows the shared cast and the smaller residual follows uniform branch reduction geometry. Trace literal uniform price, measured and sampled gradients and spectrum derivative against the original. No real examples. 1 CPU, 3 GiB 31s, 2–5 CPU-s, .8 GiB RSS and .4 GiB anonymous, dominated by PyTorch imports.

### 2026-12-12 · Separate narrow and strided derivatives

40451, .82 CPU-s, .52 GiB RSS and .28 GiB anonymous. With shared BF16 query casts, logit derivatives were exact but upstream query gradient diverged by .00390625 and mass by 4. Separate casts restored bitwise equality. Full FP32 logit, query and mass gradients were exact. At least one other FP32 parameter drifted by 1.53e−5 regardless of reduction width. Compare narrow and wide measured contractions with the literal PyTorch layout, checking each structure activation. Predict the first divergence on the learned candidate derivative or its normalization backward. Same synthetic CPU budget.

### 2026-12-12 · First differing operation

40481, .89 CPU-s, .55 GiB RSS and .31 GiB anonymous. Measured derivative `(G.T @ Q)[:,8:]` matched native exactly through every layer, including when made contiguous. `G.T @ Q[:,8:]` diverged by 3.815e−6 at the first matrix product, 1.907e−6 at the next normalization derivative and up to 1.526e−5 on the structure parameters. Both equivalent transposed products had the same maximum roundoff. Repeated the exact BF16 parity under separate casts. The FP32 difference on this tiny CPU example reflects a change in the matrix product dimensions. It gives no evidence about numerical error on GPU.

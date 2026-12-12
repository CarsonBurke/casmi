---
date: 2026-12-12
line: discovery
arm: rival-gradient-audit
status: completed
result: "40421 synthetic 5 of 5. Centered and query updates matched a physical-key reference within 1e-12. A +6 additive candidate shift changed the extra query gradient by over .001 despite unchanged additive derivative."
topics: inverse, training-recipe
code: tests/test_discovery_rival_gradient_audit.py
---

## 2026-12-12 · Independent physical-key derivative test

Records search rival-gradient, exposure and reciprocal found [the registered training treatment](2026-12-12_discovery_rival-gradient.md) and [the reciprocal diagnostic](2026-12-12_discovery_crossfit-mass-reciprocal.md). Independently exercise the training update on identical physical keys that appear in both shared and private columns. One unique parameter row per physical drawing. An arbitrary scalar per drawing contributes additively to every query through a final constant-one query coordinate. Construct a dense surrogate with each query contrasted against the literal live group and compare both gradients including the unmodified ordinary loss. Exercise inactive peers, singleton formulas, measured-only denominators, exact and partial random inventories, noncontiguous group rows and multiple overlap counts. Predict equality of the projected update to this tangent surrogate in float64 within 1e-12, and equality of additive candidate derivative to the original uniform one, while actual score-bias interventions can alter the extra query update through the probabilities.

Synthetic CPU only. No data, fitted models, outcomes or GPU. 1 CPU, 3 GiB 31s cpujob. Expect .001–.003 CPU-h, .9 GiB RSS and .6 GiB anonymous vs ~3s and .45 GiB imports. Tiny exhaustive gradients under .1 CPU-s.

### 2026-12-12 · Exact tangent, conditional sensitivity

40421 passed all five fixtures in 1.89s with .36 GiB anonymous. Both gradient modes matched the explicit shared-identity reference with and without the +6 bias shift within 1e−12. Full measured and compact controls and per-candidate additive gradients matched, including inactive and singleton formulas. The additional query gradient still changed by >.001 when only the test rival's identity offset changed, because a candidate's absolute score affects both normalizers. The fixture makes no empirical claim about frequency or transfer of this mechanism in real spectra. Recheck after binding the test helper's enclosing loop variables explicitly for linting. Same CPU budget.

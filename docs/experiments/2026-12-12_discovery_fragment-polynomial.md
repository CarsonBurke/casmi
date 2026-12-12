---
date: 2026-12-12
line: discovery
arm: fragment-polynomial
status: planned
result: unknown
topics: architecture, neural-ranker, forward-model
code: src/casmi/inverse/poly_cuda.py
scratch: data/tmp/discovery_fragment_polynomial_20261212/
---

## 2026-12-12: fragment-polynomial (discovery)

[41971](2026-12-12_discovery_atom-prism.md) a normalized free detector model NLL 8.39. [42004](2026-12-12_discovery_cohort-emission.md) .97265 measured isomers but .24672 fixed leading v13. [41382–90](2026-12-12_discovery_atom-bridge-store.md) and [41424](2026-12-12_discovery_atom-two-store.md) address low cut orders explicitly. Search percolation, stochastic cuts, generating function and characteristic function found no equivalent automated mass law. [Charge localization](../ideas/charge-localization.md) addresses which sites retain charge.
Test the [fragmentation polynomial](../ideas/fragmentation-polynomial.md). Given a tree, choose an initial site by its learned probability and retain each edge with a specified probability. Read the mass of the connected component of the starting site. No limit on boundary size. With F representing the component containing an atom and G its charge-weighted mass transform, combining child pair C,D with current parent A,B across open probability p yields A(1−p+pC), B(1−p+pC)+ApD. Add (1−p)D to the global transform to account for charge leaving the propagation tree. Initialize with each atom phase and its phase times charge, and finish with the root's G. Components containing charge can connect to a retained parent on either side. Exact for a tree independently of root. Cyclic bonds omitted only for the component process via four spanning trees, while all graph layers see the full molecular graph. A mixture over projected trees is not an exact percolation calculation on a ring. Begin with unshifted component masses on fixed frequencies, no per-boundary transfers. Extend to learned charge and hydrogen effects. Predict normalized generative likelihood and discrimination lift from chemistry after factoring learned background, sensitive to which edges are joined and to the charged site. Commit complete molecular predictions after operator and schedule checks.
Test CPU enumeration versus differentiable recurrence and chemical fixtures via 3G 2 CPUs 36s .003 CPU-h .9 GiB RSS vs .55 imports. CUDA complex forward plus adjoint unit tests, boundary lengths and grids, adversarial symmetry and singular factors. 4G 2 CPUs 4 GiB device 47s .004 CPU-h 13 GPU-s 1.6 GiB RSS vs 4s runtime, ~1s compilation, ~1 GiB framework. Predict FP32 output absolute error <.0001 on probability amplitudes, gradient absolute tolerance .0005 over small fixtures. Cost profile at real molecule frequencies after validation.

---
date: 2026-11-28
line: ideate-prior
arm: joint-mixture
status: completed
result: "All eight frozen prior policies fall below +.02 at every joint class/ion point-mean reweight allowed by either proxy. Broad registry is strongest, +.00533 to +.01811, but lacks portability to exact H1 or capped W1."
topics: catalogue-prior, board-probes, dev-panels, prior-shift
---

## 2026-11-28 · Bounds under unknown class and acquisition association

The [serve-errors board prior](2026-11-28_serve-errors_failure-mode-ranking.md) supplies two illustrative acquisition compositions. The visible Enveda-180 placeholder gives .645/.0625/.1975/.095 (pos, neg, both, carrier). W1 probe-chemistry gives ~.4205/.1041/.1338/.3416. The marginal C1/C2/C3 weights are .16/.45/.39. Neither set of ion frequencies identifies the hidden chemistry-by-acquisition association. Compute the smallest and largest gain compatible with each fixed set of class/ion marginals under the fixed W1 cell means. These are partial-identification bounds on a proxy, not a new hidden-board observation or a fit.

Use the immutable W1 replay output for the following arms only: six registries, absolute popularity, local popularity, residual product, NP-likeness, reverse tilt conditional on ion, and the exact full/nopop midpoint or gate. Report the independent-marginal point and the attainable min/max from a four-by-four transportation problem. Row weights are .16, .45, .39 − z and z for C1, C2, W1-represented C3 and genuine absence, with z in {0, .20, .27}. Give absent row zero delta and arbitrary ion mix, and keep the other row means unchanged. The weighted ion evidence can reallocate a small class into a rare cell almost completely. Tabulate exact cell support, and flag extrema assigning more than .02 absolute mass to any W1 cell with fewer than 20 owners. Do not shrink or choose arms based on those cells. Derive bounds without trusting the visible placeholder as hidden chemistry, without any fit or new exposures. This differs from evaluating a mixture estimator against prior board contrasts.

**Before scoring.** I expect registry broad to remain the only consistently positive four-cell correction under independent poststratification (P=.7). I expect no supported joint upper bound over +.02 for every arm other than broad registry and expect every arm's joint lower bound under +.02 (P=.85). If potential .02 depends on concentration in tiny W1 cells or contradicted H1 transfer, retain the current board control. If an arm clears positive net gain even near the worst feasible mix and held-panel portability, promote its reproducible comparable replay as the board research lead.

Estimate 1–5 CPU-s and .3–.5 GiB anon, floor about 1 CPU-s for bound receipt reads and the small linear programs. No model fitting, GPU, or H2 use.

### 2026-11-28 · Read

W1 ion cells pos/neg/both/carrier contain C1 29/6/8/24, C2 469/80/116/242 and C3 397/63/98/181. Two C1 cells are sparse.

| Prior correction | Visible proxy, z=.20 feasible range | Probe-chemistry proxy, z=.20 feasible range |
| --- | ---: | ---: |
| Six registries | +.00587 to +.01658 | +.00540 to +.01707 |
| Absolute popularity | −.00053 to +.00536 | −.00138 to +.00553 |
| Local popularity | −.00576 to +.00068 | −.00684 to −.00036 |
| Residual product | −.00328 to +.00363 | −.00324 to +.00381 |
| NP-likeness | −.00286 to +.00439 | −.00394 to +.00778 |
| Conditional reverse tilt | −.04118 to +.00332 | −.07240 to −.00212 |
| Matched midpoint | −.03237 to −.01673 | −.04776 to −.01717 |
| Matched ion gate | −.01373 to +.00386 | −.03789 to +.00361 |

All arms stay below +.02 even at the most favorable point-mean composition over both marginals and every tested z. The largest bound is broad registry +.01811 under probe chemistry at z=0. The smallest broad-registry bound is +.00533 under probe chemistry at z=.27. It is the only arm positive under every independent poststratification. Exact H1 and capped W1 show negative deltas, evidence of shifts beyond this W1 acquisition composition. Adding a .02 absolute-weight cap to cells with fewer than 20 owners lowers the favorable probe NP-likeness bound at z=.20 from .00778 to .00079. The six-registry bound changes by ≤.00051. The forecasts held.

Failure locus: data. Two plausible acquisition marginals and the class targets leave substantial joint uncertainty. The transportation bounds hold each conditional mean fixed and leave unobserved chemistry shifts unconstrained.

The CPU calculation took under one wall second in a low-resource process. No fits or GPU.

[Code](../../data/tmp/ideate_prior_20261128/joint_mix.py) · [Extremal mass assignments](../../data/tmp/ideate_prior_20261128/joint-mixture.json)

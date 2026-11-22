---
date: 2026-11-12
line: legacy
arm: november-5-6-p6-convex-spline-poe-replaces-a3-s-stage-2-bag
status: legacy
result: P6 convex spline PoE replaces A3 stage-2 bag: headline .5649 -> .5962 (+.0313, 90% CI [+.0079,+.0549]) at smooth .01; np/C3 .354 -> .550 (97 queries); stage-2 replacement only
topics: decision-layer-2q, ranker-gbdt
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6779 at b2b89c7b
---
### November 5–6: P6 convex spline PoE replaces A3's stage-2 bag on its own shortlist (completed)

Protocol: [redesign log](docs/history/compute-efficient-redesign-2026-11-05.md#2026-11-05--p6-implemented-convex-spline-poe-on-a3s-shortlist),
`src/casmi/studies/poe.py`. Frozen A3 shortlist (2,749 queries, 1.37M rows), A3's 5-fold map, headline
weights `wh`, expected-tie RR@25 at 0.78 as-is / 0.22 NP-cleared. Reference: A3's OOF bag `rank_score`
on identical rows. Paired, (pool, cls)-stratified bootstrap, 4,000 draws. 1,410 parameters, unique optimum;
v2 = trust-region Newton on the exact Hessian, all 30 fits converged (grad ≤ 1.5e-8). Outputs
`data/tmp/poe_20261105/poe_v2.{log,json}`.

| smooth | headline | Δ vs A3 (.5649) | 90% CI | P(Δ>0) |
|---|---|---|---|---|
| 3 | .5841 | +.0192 | [−.0038, +.0432] | .91 |
| 0.3 | .5880 | +.0231 | [+.0001, +.0473] | .95 |
| 0.03 | .5946 | +.0297 | [+.0066, +.0536] | .98 |
| 0.01 | .5962 | +.0313 | [+.0079, +.0549] | .99 |

Cells at smooth 0.01 (mass, Δ): np/C1 .080 −.023, np/C2 .020 +.005, **np/C3 .145 +.196** (.354 → .550),
pub/C1 .080 +.017, pub/C2 .430 −.011, pub/C3 .245 +.033. Familiar +.065, novel +.023.
v1 (L-BFGS, knot-value ridge, different penalty geometry) gave .5988 / +.034 at smooth .01 and .5857 at .001.

Measurement caveats: smooth was picked from 6 values on the same OOF readout. The curve is monotone, so the
selection effect is small next to +.03 but not zero. The np/C3 cell is 97 queries. A3's bag also trains on
`wh` (`rank.py:525`), so the gap is not an objective-weighting mismatch.

np/C3 diagnosis (`data/tmp/poe_20261105/diag/`), CPU only:
- Held-out truths carry no DB metadata (`in_*` = 0, `pc_*` = 0, organism counts null), so there is no direct leak.
- Of A3's 97 np/C3 queries, 29 rank the truth first, 22 have exactly one rival above it and 8 have two;
  none are exact ties. 21 of the rank-2–3 queries move to rank 1 under PoE.
- A3's beating rival is usually an in-PubChem structure within a hair on `fwd_ll` and `inv_mean`.
- PoE's per-group truth-minus-rivals contribution on np/C3: db −.89, gen +.56, env +.45, fwd +.26,
  lib +.15, inv +.09. It ranks these truths despite DB membership pointing the other way, mostly through
  generation-route and environment terms.

Interpretation (revisable): a convex, query-relative combiner breaks C3 near-ties that the GBM bag gets
wrong, and gives back some np/C1 and pub/C2. The substrate is A3's own shortlist and features, so this is a
stage-2 replacement result, not a full-chain one. Whether np/C3's generation-route signal transfers to the
test depends on how realistic the C3 simulation is (truth held out, analogs kept as seeds).


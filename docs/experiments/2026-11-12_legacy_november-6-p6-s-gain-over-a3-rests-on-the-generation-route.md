---
date: 2026-11-12
line: legacy
arm: november-6-p6-s-gain-over-a3-rests-on-the-generation-route
status: legacy
result: P6 gain over A3 (+.030) rests on generation-route features: np/C3 .351 without them vs A3 .354; pub/C3 gain +.114 for truths with 2+ routes vs +.016 otherwise; forward is the largest contributor (-.077 when dropped)
topics: decision-layer-2q, shortcut-leakage
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6846 at b2b89c7b
---
### November 6: P6's gain over A3 rests on the generation-route features (feature-group drops)

Same protocol as the P6 entry above, smooth 0.03 (base .5946, +.0297 vs A3). Each arm drops one feature group
from P6 and refits all 5 folds; A3's reference bag keeps every feature, so Δ is P6-minus-group vs full A3,
not a matched ablation of both. mlq 18078–18082; `data/tmp/poe_20261105/abl_*.log`. The `inv` and `env`
arms were cancelled for run economy (the per-group contribution read above already covers them roughly).

| dropped | prefixes | headline | Δ vs A3 [90% CI] | np/C3 Δ | pub/C2 Δ | C1 Δ |
|---|---|---|---|---|---|---|
| none (P6 base) | | .5946 | +.030 [+.007, +.054] | +.192 | −.009 | −.012 |
| generation/route/seed | `generated guided edit_kind guided_kind seed_ n_routes` | .5536 | −.011 [−.029, +.007] | −.003 | −.009 | −.021 |
| database priors | `in_* pc_ coconut_ lotus_ formula_literature` | .5596 | −.005 [−.032, +.021] | +.203 | −.088 | −.007 |
| forward | `fwd_` | .5173 | −.048 [−.080, −.015] | +.072 | −.103 | −.038 |
| library/analogs | `lib_ ana_ in_library` | .5874 | +.023 [−.001, +.047] | +.157 | −.010 | −.017 |

- **All of P6's np/C3 gain goes through the generation-route group.** Without it, np/C3 is .351 against A3's
  .354. A3 has the same features but extracts less from them. Leakage audit #1 (above) flags exactly this
  signal as simulation optimism: eval C3 truths keep known derivatives in COCONUT/LOTUS that regenerate
  them through many routes, and a novel test compound mostly won't. The residual route-only C3 MRR after
  v2's seed exclusions is .11 on np.
- Outside C3 (the C1 and C2 cells, 0.61 of the mass), full P6 contributes −.006 to the headline vs A3
  (−.009 averaged over that mass), mostly np/C1 (−.043) and pub/C2 (−.009). pub/C3's +.031 also disappears without the route group (−.016).
- Forward evidence is the largest single contributor: −.077 off P6's headline, about half of it from pub/C2
  (.430 × −.093). Database priors carry pub/C2: that cell falls .079 without them (headline −.035).

Reading (revisable): the low-capacity convex combiner reaches about A3's quality off C3 with 1,410 parameters
and seconds of fitting. That is the compute claim, and it mostly holds. Its headline gain, though, is a
stronger reliance on the most simulation-exposed feature group, so the eval can't distinguish it from
overfitting to the C3 simulation. It is not evidence of a better test score. A fair test would be P6 vs A3
both without the route group, or both on a C3 split whose truths have no known derivatives (the
novelty-capped slices of "Shifts the eval cannot measure").

Zero-compute slice on the saved OOF RR (unweighted means, A3 / P6 / P6 without the route group), by the
truth's `n_routes`: pub/C3 with ≤ 1 route (347 queries) .295 / .311 / .294; pub/C3 with ≥ 2 routes (238)
.414 / .528 / .365; np/C3 ≤ 1 (23) .510 / .667 / .482; np/C3 ≥ 2 (74) .476 / .667 / .447. On pub, where n
is readable, P6's gain is +.016 for truths that are not multiply regenerated and +.114 for those that are.
That fits route exploitation. Conditioning on a truth attribute is a stratification, not an estimate of
the test mix.


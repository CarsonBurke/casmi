---
idea: forward-tautomer-marginalization
title: Marginalize Forward over equivalent chemical states
status: open
since: 2026-11-28
pitch: Average observation likelihood over chemically equivalent graph states with a normalized physical prior.
---

# Marginalize Forward over equivalent chemical states

## Claim

Represent each candidate identity as a distribution over its
tautomers and protonation states at acquisition. A reader predicts
fragment likelihood conditional on each graph state and its ion
form. Integrating those predictions removes arbitrary catalogue
spelling choices and lets the observed products identify the
underlying connectivity. The same latent state can account for
consistent evidence across scans and extend to an unlisted graph.

## Attempts

### 2026-11-29: Frozen Forward-v4 with up to eight neutral forms

Rank 1,181 signed W1 same-formula bags with the exact-key forms
and an original-form replay to control numerical differences.
The five held-family folds each select max, which moves MRR@25
.45740→.45510, −.00229 [−.00994,+.00547]. Both NP500 K64
SwapGuard tests pass with wrong .09190 and rho .20000. The
+.005 W1 gate fails, so the five-checkpoint combination remains
untested. [Experiment](../experiments/2026-11-28_ideate-chem_forward-tautomer-aggregation.md)

Failure locus: objective. Fixed aggregation of neutral tautomer
likelihoods failed this ranking gate. An acquisition-conditioned
prior over charge and graph states was outside the frozen model.

### 2026-12-03: Top-8 v11-Unify finalists on frozen Forward-v5-10xData-ZeroCE and SpecUni v29 (up to 4 ScoreTautomer-sorted exact-mkey forms)

Restricted tautomer marginalization to exact Top-8 `v11-Unify` finalists
across `W1 EnvNP_250` (`78.8%` multistate, `90.0%` of queries), `H1`
(`74.9%`, `90.9%`), `NP500` (`77.1%`, `90.8%`), and `SwapGuard` (`NP500-K64`),
filtering RDKit `tautomer_enumerator(16)` by exact `metric_key` equality and
sorting by `ScoreTautomer` (`max_tautomers=4`). Both engines showed large
within-molecule tautomer score spread (`Forward-v5` median `0.39–1.99` nats;
`SpecUni v29` median `0.85–1.52`), yet fixed aggregators (`mean`,
`lse_norm(0.5/1.0/2.0)`, `rdkit_prior`, `max`) degraded standalone Top-8 MRR@8
on `Forward-v5` (`EnvNP -0.004..-0.022`, `H1 -0.006..-0.025*`, `NP500
-0.005..+0.002`) and lane-isolated `SpecUni v29` (`EnvNP -0.008..-0.019`,
`H1 -0.006..-0.018`, `NP500 -0.001..+0.006` NS; Head-3 PeakDuel lost on all 3
panels), and `v11-Unify` Top-8 delta injection was null/negative. Across every
panel, wrong rivals beat their original drawing via an alternate tautomer more
often than truths (`Forward-v5` `48.9–57.4%` vs `43.8–49.6%`; `SpecUni v29`
`65.7–66.8%` vs `41.0–60.9%`).
[Experiment](../experiments/2026-12-03_physics_top8-tautomer-and-stepped-ce.md)

Failure locus: training-signal. Frozen models trained solely on single
canonical catalogue drawings treat alternate RDKit tautomers as OOD bond-order
perturbations, degrading true-molecule fit more than rivals; any physical-form
marginalization requires tautomer-aware training or a learned acquisition-state
prior rather than frozen post-hoc pooling.

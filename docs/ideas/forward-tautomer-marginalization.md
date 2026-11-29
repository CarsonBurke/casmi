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

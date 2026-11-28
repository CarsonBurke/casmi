---
idea: shared-lattice-forward
title: Shared-lattice structure-conditioned forward model
status: open
since: 2026-11-27
pitch: calibrated intensities over the precursor formula's subformula lattice, shared by every candidate of a query, with structure the only path into the logits
topics: forward-model, architecture
code: .worktrees/latticefrag (f0119272, src/casmi/latticefrag)
---

# Shared-lattice structure-conditioned forward model

## Claim

Every candidate of a query has the same precursor formula, so they share one subformula lattice: its masses,
isotope envelopes, adduct and charge-carrier states, and the assignment of observed peaks to lattice nodes are
computed once per query (cached per formula). A forward model predicts a normalised distribution over that lattice
(plus an "other" bucket for noise and unexplainable mass) from the candidate's structure, and structure is the only
path into the logits: logit(f | G) = g(lattice_emb(f), reach(G, f)), with no candidate-independent term besides a
per-query bias that cancels in ranking.

What this buys:
- Absence is native. A normalised distribution charges a candidate for every predicted peak the spectrum lacks,
  without a bolted-on term. On near-isomers the separating evidence is which minor peaks are present or absent
  (Tanimoto >= .70 pairs: shared-peak intensity AUC .52, presence/absence .66; CE-matched .45-.70 pairs AUC .91).
- Fragments outside the cut grammar are expressible. On queries every engine misses, about 18% of total intensity
  is real same-adduct subformulas outside 3 cuts (lattice, 4-cut, CO/CO2/CH2O chains), and [M+Na]+ is about 48%
  unexplained. reach(G, f) is hierarchical: exact k-cut enumeration gives R0 with bond, ring and H-shift features;
  a closure under a small learned neutral-loss vocabulary, one or two steps, gives R1, each shifted node carrying its
  parent's structural embedding and the loss's, so rearrangement products stay structure-specific.
- Peak-level contrast for free. Because the lattice is shared, the truth-versus-rival comparison lands per
  subformula, and the cross-candidate loss (CE over log p(S | G) against same-formula hard rivals, with a learned
  temperature) comes out of the same pass as the per-query generative NLL.
- Isotopes as an exact, parameter-free convolution per node (Br, Cl, S stop being unexplained mass), and carriers
  {H+, Na+, radical} as node states, so Na-retaining charge-remote fragments are ordinary nodes.
- Collision energy as a per-scan latent (see `latent-collision-energy`).

Cost is K = |R1| (a few thousand nodes, not the ~17k of a heavy formula's full lattice) times atoms per candidate,
with the lattice side shared across the query.

## First test

- Fails if: same-formula candidates get near-identical lattice predictions (the simdata failure mode: logits that
  read the subformula rather than the structure). Measure the between-candidate variance of logits per node.

## Attempts

### 2026-11-27: LatticeFrag-v1 built (codex worker, `.worktrees/latticefrag`, f0119272)

Built from this design; not yet evaluated.

Failure locus: pending


### 2026-11-27: LatticeFrag-v1 stopped unevaluated; isotope and adduct parts folded into physics v3

LatticeFrag-v1 was not run after the architecture consolidated into SpecWorld; its isotope convolution and adduct/charge-carrier ideas were folded into SpecWorld `HybridFragPhysics v3` (`28101`/`28102`), while the full shared precursor subformula lattice + learned neutral-loss closure remains untested.

Failure locus: pending

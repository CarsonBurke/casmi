---
idea: shared-lattice-forward
title: Shared-lattice structure-conditioned forward model
status: parked
parked: inputs: Structure specificity on H1 and wrong-spectrum controls remained insufficient with the reachability-masked lattice residual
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

### 2026-11-28: Measured mass-support gap on signed development spectra

The monoisotopic lattice admits 91.23% [90.30, 92.08] of W1 TIC and 90.89% [89.08, 92.49] on z_np. It adds 6.77 [6.28, 7.31] and 12.10 [9.53, 14.97] percentage points over the actual Forward-v4 support, respectively. The cascade shares that support. Isotope feasibility raises W1 to 93.19% [92.40, 93.90]. Since the same-formula box is shared across isomers, a useful reader needs structure-specific mass probabilities and non-emission evidence from within the added support.

Failure locus: inputs

[Ceiling audit](../experiments/2026-11-28_lead_ceiling-audit.md)
### 2026-11-28: Uncapped lattice geometry on the signed outer panels

Across identical supported truth drawings, full-lattice raw product TIC improved over the native cascade by +4.65 pp [4.14, 5.19] on W1 disjoint, +9.33 [8.00, 10.69] on NP500 K128, and +6.17 [4.85, 7.71] on H1 K128. NP500 sodium and ≥550 Da gained +14.01 and +13.94 pp. Reusing the native carrier set retained over 97.8% of the overall gains across all three panels. [Geometry record](../experiments/2026-11-28_specworld_physics-v6-ceiling.md)

Failure locus: none. Fixed cut support leaves substantial measured TIC unexplained. Geometry alone leaves 20.62% of NP500 sodium TIC and 37.72% of H1 sodium TIC unmatched on all supported acquisitions. A −0.5 Da control reaches 39.40% on heavy H1, so counting mass matches cannot resolve same-formula structure or validate a likelihood.

### 2026-11-28: Normalized exact count-trie fit

The [v6 fit](../experiments/2026-11-28_specworld_physics-v6-lattice.md) normalizes across the full precursor count box by carrier and per-element conditionals. Count prefixes query learned atom and bond pools. Sparse parent-trie geometry scores all matching nodes without evaluating absent leaves for the partition. Twelve complete signed passes lowered independent probe NLL from 3.19223 to a best 2.38133 at pass 11, with 2.38806 at pass 12.

Failure locus: budget. The fit finished at the one-stale-pass budget boundary and the protocol requires two. Larger geometric coverage was measured separately. Discrimination against the Forward-v4.0 incumbent remains unmeasured.

### 2026-11-28: Plateau-qualified lattice ranking

[The continuation](../experiments/2026-11-28_specworld_physics-v6-continuation.md) validated plateau and retained the parent EMA. Standalone W1 disjoint MRR@25 was .07565 versus .31537 for Forward-v4.0, and NP500 table was .30666 versus .59727. The fixed E2E blend lost aggregate MRR on all four right-spectrum lanes. Perm .10193 missed and rho .08404 passed SwapGuard.

Failure locus: unexplained. The exact lattice improves mass coverage, but this graph-conditioned count-trie likelihood did not recover competitive ranking. The outcome leaves the failure mechanism open.

### 2026-11-28: Exact H1 K512 slate comparison

The pass-11 lattice EMA reached .19044 MRR@25 against cascade Physics-v5
.57580 on 38,814 common offers across 154 H1 queries. The paired deficit
was .38535 [.31825, .45241] with 128 truths present in both arms.
[Fixed-slate record](../experiments/2026-11-28_specworld_physics-v6-h1-k512.md)

Failure locus: unexplained. The ranking deficit persists under exact
proposal, drawing, acquisition and aggregation controls. The comparison
changes the likelihood parameterization and training objective together.

### 2026-11-28: Same-formula likelihood spread at pass 11

W1 truth-formula variance relative to between-query variance was .0535
for v6 and .3275 for Forward-v4.0 after acquisition normalization.
The truth beat 69.8% of decoys in v6 and 88.3% in v4. V6 beat the
same-width random MRR by .0730 [.0609, .0855].
[Structure-spread diagnostic](../experiments/2026-11-28_specworld_physics-v6-structure-spread.md)

Failure locus: unexplained. The model has useful candidate variation,
with weak separation from the highest-scoring decoys.

### 2026-11-28: Normalized graph reachability and same-formula listwise loss

The joint fit nearly doubled the W1 within/between likelihood variance
ratio to .1028. It improved W1 same-formula MRR by +.03920
[.02327, .05461] and fixed-slate H1 K512 by +.08257 [.03510, .12988].
The W1 truth remained .17935 nats per acquisition behind its highest
scoring rival on average. [One-fit record](../experiments/2026-11-28_specworld_physics-v7-reachable-listwise.md)

Failure locus: unexplained. Improving average structure discrimination
left the strongest wrong candidates competitive. The joint design
does not isolate the effects of reachability and rank supervision.

### 2026-11-28: Highest-scoring rivals change after the joint fit

On 1,089 competitive W1 losses, v7's highest rival is the v6 highest
rival 8.36% of the time and in v6's top five 26.08%. Forward-v4.0
rejects that v7 rival in 83.10% of the cases. [Fixed-slate audit](../experiments/2026-11-28_specworld_lattice-hard-rivals.md)

Failure locus: unexplained. The current scoring errors move among
same-formula candidates. W1 observations and archived score order do
not identify the missing bond or atom evidence.

### 2026-11-28: Reachable lattice residual over frozen Physics-v5

Adding the residual only for unmatched peaks improved W1 same-formula
MRR@25 from .41229 to .43382 (paired +.02153 [.01181, .03158]).
On the identical H1 K512 offers it changed MRR by −.00676
[−.02237, +.00824], to .56903. Permutation MRR .09713 and median rho
.16905 both failed. [One-fit record](../experiments/2026-11-28_specworld_physics-v8-hybrid.md)

Failure locus: inputs. Structure specificity from the lattice and
reachable-fragment prior was insufficient across H1 and the swapped
spectrum control even with frozen explicit fragment likelihood. Park
this lattice line. The W1 gain shows the residual can discriminate
some isomers, and the experiment does not isolate which missing
structural distinctions would fix the failures.

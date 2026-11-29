---
idea: formula-conserving-graph-prior
title: Generate formula-conserving graphs from spectra
status: open
since: 2026-11-28
pitch: "Learn a prior over legal graph construction actions and use the observed spectrum to allocate probability among all formula-compatible connected structures."
topics: generation, np-chemistry, writer, c3-absent-truth
---

# Generate formula-conserving graphs from spectra

## Claim

Learn a probability distribution over connected molecular graphs under
a precursor formula. A model trained on admissible NP structures learns
recurring connectivity without requiring an exact scaffold in its
training catalogue. Measured MS/MS then updates decisions about bonds,
ring closures and attachment sites. Ambiguous fragments enter as soft
evidence, so structures remain representable when no product-ion
assignment or candidate scaffold is identifiable.

## Construction

- Condition on each formula in the blind menu. Track remaining atoms,
  possible hydrogen counts and formal charge, while placing bonds and
  closing rings. Require chemical validity and the exact formula at
  completion. A spanning-tree order followed by closure and bond-order
  choices provides a legal representation for connected graphs in scope.
  Check coverage on the signed stored drawings, including uncommon
  charge and valence states, before using the representation.
- Pretrain the action prior on the 320,401 admitted COCONUT/LOTUS-style
  structures. Include multiple construction orders. Give the issued
  exact key one probability contribution by pooling distinct sampled
  paths. A finite traversal sum is a lower bound unless the paths have
  been marginalized exactly.
- Learn a spectral residual on the V4 measured role with exact and
  acquisition-copy closure. Read a distribution over possible product
  compositions and compatible subgraphs while advancing the graph.
  Keep one open branch with no committed fragment or donor. Preserve
  mass and formula lane allocation across comparisons.
- Issue up to 48 distinct exact keys at a matched per-query budget.
  Track legal completion, valid formula, raw exact appearance, first
  rank, K48 retention and losses against the incumbent. Keep H2 sealed
  and exclude NIST and third-party weights.

Earlier graph bridges lost reach at known near seeds, and the
[fixed-point repair](../experiments/2026-11-28_specworld_gen-v5-combined-repair.md)
made zero raw recoveries on 55 W1 cases. This proposal learns a prior
over complete graphs from the admitted roster and can generate without
a whole seed. Its architecture earns no credit from those results.

## Evidence required to reopen

**Parked.** NP pretraining is a plausible source of broader chemical
support. The current matched-dose Writer receives a 3% subjective
chance of +.02 board MRR. The graph-action design has no measured
reach curve and no scheduled work.

1. Read the already registered plateau-qualified native NP36,
   measured36 and zero-dose controls at matched spectrum exposure,
   formula routes, strict grammar, donor context and wall cost.
   Require raw exact progress on the signed far residuals. Fewer than
   ten incremental raw keys and a flat dose curve end the current
   dose-extension case.
2. Compare the same frozen exact keys under actual, acquisition-
   matched foreign and formula-only evidence, with donor geometry
   fixed. Require a positive lower paired family-bootstrap interval
   for actual evidence. An exact hit after a donor-changing redraw
   cannot isolate spectral selectivity.
3. A candidate graph-action arm must beat the qualified native
   control on raw exact and issued K48 reach, including all 204
   z_np owners with the 109 certified-far routed misses as a
   prespecified attribution slice. At .45 mean net RR, +.01 needs
   17–23 complementary K48 keys and +.02 needs 34–46 for .20–.27
   absent board weight. Charge displaced keys directly and verify
   transfer over chemistry, source and acquisition families.

The cheapest next read is CPU-only over np-denovo's signed plateau
tapes after publication. Allow 8–45 CPU seconds per tape plus up to
20 seconds for paired intervals. Any graph-action fit requires
separate profiling and admission. No fit is requested here.
[Matched-dose protocol](../experiments/2026-11-28_np-denovo_prior-dose.md) ·
[Budget arithmetic](../experiments/2026-11-28_ideate-reach_de-novo-throughput-target.md)

## Attempts

### 2026-11-28: Closeout of the motivating evidence

NP36 improves certified-far sequence likelihood by 1.80 nats
[.05,3.80] against the equal-dose measured prior. Same-formula
rival wins change by −2.50 pp [−8.71,+3.54]. Strict masks add
median .033 nats and leave all evaluated truth spelling sums
below .00044. Among 109 far clean Writer misses, nine lack the
true prompt, 97 have the prompt but no exact draw, and three
sampled truths disappear at K48. These results bound the
current decoder and evaluation objectives. The distinct
graph-action generator remains untested.

Failure locus: objective and inputs for the current exact-draw distribution

[Far prior selectivity](../experiments/2026-11-28_ideate-reach_far-prior-selectivity.md) ·
[Native mask replay](../experiments/2026-11-28_ideate-reach_masked-prior-support.md) ·
[Far loss attribution](../experiments/2026-11-28_ideate-reach_far-loss-attribution.md)

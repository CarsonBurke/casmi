---
idea: crossfit-catalogue-mass
title: Show a model the rivals that would beat it on a held family
status: open
since: 2026-12-12
pitch: Identify the truly confusable structures from every native inventory in a family-blind search and keep them in the training denominator at unit mass alongside an unbiased sample of the remainder.
topics: inverse, neural-ranker, training-recipe
---

# Show a model the rivals that would beat it on a held family

## Claim

Give one network the training pressure of an exhaustive public inventory even on the rare, unmeasured structures that actually win against it. For each training query, first make an independent retrieval decision using a replica trained with that query's whole family and every downstream receiver family excluded from all supervised inputs. Preserve each high-scoring unmeasured rival as an identity and discard its price. Train a fresh network to score the spectrum and those structures directly. Include the head exactly once at unit mass on every pass. Keep the long tail, including rivals whose import emerges as the network improves, with full coverage and a known inclusion probability. At prediction time the network searches on its own.

For a head H and eligible population size N, reuse a shared uniform size-m draw S. Charge the sum of current exponentiated logits over H plus N/m times the sum over S outside H. The second summand has expectation equal to the entire complementary mass conditional on the chosen head and fixed current scores. This keeps the pressure of a frequent true near-tie without paying for its rarity twice. Keep known positive structures separate in the exact batch denominator. Extend H to cover novel products, plausible precursor states and the smallest plausible exchanges that could overturn the correct order. Resolve membership by physical structure and eventual metric identity.

The head should explain the search errors a new spectrum can face. [38318](../experiments/2026-12-12_discovery_risk.md) found uniform draws missed almost all strongest-rival pressure on wide catalogues, while correcting only the rare observed impulse increased gradient variance. [38350](../experiments/2026-12-12_discovery_adaptive-fit.md) replayed leaders discovered within those limited draws. [39573](../experiments/2026-12-12_discovery_fit-structure.md) and [39580](../experiments/2026-12-12_discovery_fit-structure-issue.md) supply a family-excluded search over every FIT query's full supplied-formula inventory with donor-only proposal exclusions. The resulting score order determines which comparisons deserve persistent coverage. It never supplies a target, numerical logit or feature to the new model.

## Attempts

## Revision 2026-12-12

The formula draw is shared across training queries. It must use a fresh randomization domain independent of the ranks that selected H. A common deterministic PCG64 domain inherited from an earlier replica can correlate selection with the learned head even when the donor exclusions differ. Preserve the existing distribution and batch sharing but regenerate the tail draw from the complete native intervals. The conditional-expectation statement concerns fixed model scores under this fresh draw. A logarithm, a changing model trained on previous passes or partial wraps can introduce gradient bias. Test the resulting decision directly.

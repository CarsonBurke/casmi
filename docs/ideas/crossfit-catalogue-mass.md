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

### 2026-12-12: Independent leader identities and finite-population residual variance

[Crossfit mass](../experiments/2026-12-12_discovery_crossfit-mass.md) takes eight exact independent alternatives and corrects remaining uniform draws for overlap. A second treatment also applies the finite-population correction .5 log(1+V/Z²) to the sampled log normalizer.

Failure locus: pending.

### 2026-12-12: Analytical check on the log correction

[39691](../experiments/2026-12-12_discovery_catalogue-uncertainty-audit.md) exactly summed subset counts on 919 synthetic inventories. Adding half the log of one plus estimated relative variance kept all rival derivatives nonnegative and reduced median L1 error of expected gradients from .03029 to .00977. A direct second-order expansion reversed signs on 84 cells. A tied rival outside the head still got under .65% of its exhaustive gradient when 10,000 tail alternatives competed.

Failure locus: objective. Reduced bias coincided with increased individual logit-gradient squared error throughout this grid. The estimator cannot recover unseen decisive rivals without higher coverage.

### 2026-12-12: Stratify 31 ranked positions using eight projections

[39728](../experiments/2026-12-12_discovery_catalogue-strata.md) found median relative mass variance .00643 versus .05763 for eight exact leaders on the frozen 39580 FIT tape. Broad inventories improved in 11,382 of 11,551 cases. The residual beyond rank 31 produced .03853 of the stratified mean .03981, so residual coverage still matters.

Failure locus: pending. The result measures denominator uncertainty conditional on a fixed ranking. Marginally unbiased mass still permits biased log risk and changing rankings during training.

### 2026-12-12: Matched transfer after full training

[39872](../experiments/2026-12-12_discovery_crossfit-mass-grade.md) found −.00735, −.00568 and −.00960 RR@25 versus fresh uniform for leaders, uncertainty and stratification respectively. [39870](../experiments/2026-12-12_discovery_crossfit-mass-pressure.md) found most of the loss on repeated head answers came from reduced probability of the entire exposure group. Other answers lost within group.

Failure locus: training-signal. Repeated pressure on a fixed collection of exclusively negative identities let the network reduce their scores across queries. Candidate-independent pressure diagnostics improved while exposed ranking deteriorated. Keep the identified rivals, but require an update tied to the spectrum that can justify moving the pair.

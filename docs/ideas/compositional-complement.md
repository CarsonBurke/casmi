---
idea: compositional-complement
title: Infer the missing chemical region between supported ends
status: open
since: 2026-12-11
pitch: Convert partially identified terminal fragments into complete structures by finding the intervening chemistry that jointly explains precursor and fragment ions.
---

# Infer the missing chemical region between supported ends

## Claim

When neither intact partner exists in the training library, infer a plausible attachment and recover the unsupported region between independently identifiable subgraphs. Combine constraints from metabolite chemistry, recurring units, intermediate fragments, precursor mass, competing attachment sites and multiple polarities. Rank full products before pruning to the submission budget. Quantify support and ranking separately under physical source exclusion.

## Attempts

### 2026-12-11: Independent two-port grammar

[415 chemical connectors](../experiments/2026-12-11_discovery_complement.md) raised exact matched-source mixed support from 34 to 49 of 159 naturally absent owners. The best fixed 25-list lost three without offsetting gains in that stratum. Across all 739 owners the new grammar contributes 25 answers unavailable to the entire preceding union, with five selected by standalone scores.

Failure locus: objective. The fixed score confuses alternative chemical decompositions before the best site is considered. Even granting the best score among isomers of each correct terminal-mass decomposition, just three of the fifteen newly attainable natural absences clear the observed 25th-place energy. A trained spectrum-conditioned estimate for each decomposition would address this earlier decision.

## Revision 2026-12-11

Use every eligible donor both as a measured structure and as a source of supervised cleavage examples. On molecules outside the queried source, learn how often a simultaneous set of terminal and intervening fragments explains a precursor relative to plausible wrong decompositions. Apply that evidence to *every* compatible chemical class before a single isomer is expanded. Include the direct join in the comparison and check whether learning only chemical priors would explain the result.

### 2026-12-11: Projected supervised fragment competition

[Learned corrections](../experiments/2026-12-11_discovery_complement-learn.md) improved compact sampled fragment ranking on held fit ordinals from .249 to .691. On source-held development they moved standalone hits 39→33, RR −.00782 [−.01580,−.00093]. Two natural absences outside the entire mixed grammar appeared, one outside all previous grammars. New hits did not offset losses.

Failure locus: comparison. The fit task evaluates one attachment element under exact formula conditioning with a compact partition of alternatives. The application competes against all measured classes and uses donor and isomer terms. A same-owner diagnostic isolates this mismatch.

---
idea: splice-density
title: Discount accidental joins by marginalizing which bond a writer created
status: open
since: 2026-12-12
pitch: Infer which molecular joins the writer may have invented and correct each complete graph by the probability of observing those connections in real molecules relative to generating them.
---

# Discount accidental joins by marginalizing which bond a writer created

## Claim

Give each proposed structure a probability correction for the particular changes that produced it. A generator often takes real parts from separate molecules and connects them at sites where those contexts rarely meet. A score for each piece in isolation cannot distinguish this shortcut from evidence of a real joined structure. Compare the joint distribution of attached atom environments in measured molecules to the distribution obtained by selection and independent attachment. A candidate whose neighboring sites make sense under true joint selection can earn a higher rank.

Marginalize over all ways search could have constructed the same key, including rearrangements. If a real drawing drawn from p is perturbed at one of k equally plausible locations, and r_j is the likelihood ratio of real versus perturbed local environments at location j, the mixture perturbation density is p times the mean of 1/r_j. A source prior that simply averages the r_j would favor a drawing because of its best unrelated bond. Use the inverse mean reciprocal ratio instead. Extend this to posterior inference of the edits from the full search procedure, observed ions, and the unmodified chemistry, including local explanations within a ring. Estimate search probabilities on independent family complements. Keep the correction integrated into the candidate energy and maintain explicit unobserved mass.

## Attempts

### 2026-12-12: A physical likelihood ratio for single bridge replacement

[Bridge density](../experiments/2026-12-12_discovery_rel-completion-density.md) measures products from the original additive and conditional rooted searches against a distribution of actual balanced cuts on the 70,902 FIT owner axis.

Failure locus: pending

### 2026-12-12: Full contrast on two search policies

[38595](../experiments/2026-12-12_discovery_rel-completion-density.md) adds .03325 missing RR on original Structure proposals and .02848 on conditional rewrites, both resolved under simultaneous family bands. The observed-prevalence change under fixed normalization is close to zero. Concentrating a conserved mass on likely individual fresh keys lowered raw indexed RR even further. The next test needs an actual search law rather than independent pair marginals and must protect the catalogue.

Failure locus: objective

### 2026-12-12: Integrate all endpoint assignments with scaffold held fixed

[Matched attachment likelihoods](../experiments/2026-12-12_discovery_rel-rewire.md) compare both physical densities on the retained 128 distinct catalogue positions over all signed TRAIN receivers.

Failure locus: pending

### 2026-12-12: Catalogue control read

[38658](../experiments/2026-12-12_discovery_rel-rewire.md) corrected all catalogue positions at the same coefficient as the generated positions. RR@25 .576972 declined by .01272 independent and .01413 matched. A counterfactual on assembled chemistry does not transfer unchanged to existing structures.

Failure locus: objective

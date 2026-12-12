---
idea: unresolved-product-mass
title: Competing fragment explanations for each measured ion
status: open
since: 2026-12-12
pitch: Recover reliable structural evidence when some measured products have no explicit path by learning their distribution over unresolved chemistry shared with competing structures.
topics: inverse, architecture, formula-adduct
---

# Competing fragment explanations for each measured ion

## Claim

Every measured product carries a question. Which part can the physical path model explain, and which part carries information common to a wider chemical class? A score for a single drawing only exposes its enumerated cuts. A real ion may instead come from internal migration, competing sequential chemistry, or a dissociation the physical inventory cannot represent. Repeatedly awarding full evidence to a rival that happens to allow that ion can overwhelm the correct molecule.

Give each measured product an unresolved alternative drawn from the distribution of chemically plausible reactions for the whole spectrum and for its neutral formula. Estimate this shared response from what the completion process, wider catalogue, measured neighbors and explicit pathways can explain collectively. Integrate the alternative into each local measurement before multiplying observations. Preserve unambiguous differential evidence, including strong contradictions where the shared explanation is improbable. Let a complete structural likelihood and the inferred covariance of unresolved chemistry train together. Separate the posterior for the inventory from the posterior over actual atom arrangements. Infer the amount of structure-specific signal from acquisition, uncertainty in reaction coverage, intervening chemistry and the observed resolution of the question, without seeing the true identity.

## Attempts

### 2026-12-12: Pool unresolved chemistry across formula or acquisition

[Unresolved products](../experiments/2026-12-12_discovery_unresolved-products.md) learns from the relative intensities of competing physical pathways, using either the same molecular formula or the whole admitted support for each measured peak.

Failure locus: pending

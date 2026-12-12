---
idea: integrated-fragment-hazard
title: Normalize ion evidence against all chemically available fragment routes
status: open
since: 2026-12-12
pitch: Each measured peak can arrive via a specific physical fragmentation path or background. Normalize those alternatives over every available path, including unmeasured products.
topics: architecture, inverse, forward-model
---

# Normalize ion evidence against all chemically available fragment routes

## Claim

Given a spectrum, the number of opportunities to record an ion is itself observable. A molecule with many cleavable bonds has many chances to produce a spurious assignment. The evidence for a route is its rate multiplied by the density ratio of observing this particular product and mark under the route versus background. Integrate rates over every feasible path before conditioning on the number of observed ions. Let the same latent event explain repeated evidence for its products, so that a bond supported in several scans can anchor the next fragmentation step.

For a pair of boundaries, factor the route rate into independent propensities for the two boundaries, with a shared chemical state determining the observed product. The total of their pair rates is half the difference between squared total rate and total squared rates. Ring arcs have two complementary products per pair inside their own series class. Carry out this exact partition in linear time per graph. The model then needs to evaluate the chemical context of an ion only at its actual measured matches. Normalize routes for all structures identically, including newly written ones.

## Attempts

### 2026-12-12: Conditional ion count and directional chemistry

[Ion hazard](../experiments/2026-12-12_discovery_ion-hazard.md) tests the conditional partition before introducing a second boundary.

Failure locus: pending

### 2026-12-12: Integrating secondary paths

[Path reader](../experiments/2026-12-12_discovery_path-reader.md) integrates all available pairs of physical cuts while learning which first-cleavage assignments should affect the probability of an observed two-boundary product.

Failure locus: pending

### 2026-12-12: Single boundary conditional result

[39138–39](../experiments/2026-12-12_discovery_observed-event.md) raised raw upstream development RR by .02000 [.00748,.03252] using learned movement of charge and smooth environment. The count switch alone gained .00659. Historical gains were less certain and the reader still overpenalizes some molecules with many possible breaks.

Failure locus: none

### 2026-12-12: Real peak competition between two-boundary products

[39199 and 39213](../experiments/2026-12-12_discovery_path-reader.md) measured +.02576 supplied and +.02316 raw over the smooth one-boundary likelihood. Ring openings and consecutive losses both contribute. The learnable response to first-stage assignments gained +.00105 [−.00065,.00275] over independent rate fitting. Heavy molecules, historical NLL and exact primary aliases still expose errors.

Failure locus: unexplained

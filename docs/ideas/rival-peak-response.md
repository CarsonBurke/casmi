---
idea: rival-peak-response
title: Learn which candidates can explain a peak by comparing every proposed structure at once
status: open
since: 2026-12-11
pitch: Let all rival structures explain the same measured ion, learn what remains diagnostic and infer the best joint explanation of the scan.
---

# Learn which candidates can explain a peak by comparing every proposed structure at once

## Claim

The same measured peak can seem definitive when one rival cannot explain it, yet be common to a large family of wrong answers. A strong test of a structure uses the entire distribution of explanations offered by competing structures. Every peak should receive messages from its strongest explanations and every candidate should learn which of the shared peaks are diagnostic in context. Evidence for different peaks is conditionally dependent on the same cleavage, acquisition and missing-ion mechanisms. Feed global compatibility back into the messages at individual peaks. Reuse the local physics with a fresh comparison every time an alternative is added. Training on the complete measured competition can teach the messages to retain a useful physical scale at new widths, unlike summing independently trained decisions after the fact.

## Attempts

### 2026-12-11: Complete measured competition with summed and attended ions

[Four neural models](../experiments/2026-12-11_v35_choices.md) shared a uniform physical projection. Attention drew even with the matched linear score on 2,998 held choices (−.000022), and improved on raw by .015045 under strict transfer on 845. The simultaneous interval includes zero. Full vs unary changed sign across strict and unrestricted interventions.

Failure locus: training-signal. Median leading likelihood gaps are 2.3734 vs .03166 nats, with mass difference and directional agreement changing together. Candidate count and coarse molecular similarity explain only part of this.

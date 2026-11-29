---
idea: fragment-isotope-composition
title: Infer subgraph composition from product-ion isotope envelopes
status: open
since: 2026-11-28
pitch: Use product-ion isotope envelopes to infer elemental counts for subgraphs when monoisotopic masses permit competing assignments.
---

# Infer subgraph composition from product-ion isotope envelopes

## Claim

Infer elemental composition of product ions from their isotope envelopes conditional on precursor isolation and ion channel. When two subgraph proposals explain the same monoisotopic mass, an isotope envelope can constrain which elements and how many atoms the product retained. Score the whole measured envelope jointly with monoisotopic mass and transmit its uncertainty into graph completion, preserving fragments without a recorded envelope.

## Attempts

### 2026-11-28: Census fixed z_np residual graph rivals

Thirty routed residual queries have product-ion M+1 spacing, but no
observed peak with two locally plausible graph compositions differing by
at least two carbons occurs on the fixed rivals. Formula-level spacing
availability is larger than this graph discrimination opportunity.

Failure locus: inputs

[Residual isotope opportunity](../experiments/2026-11-28_ideate-reach_fragment-isotope-availability.md)

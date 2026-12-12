---
idea: inverse-query-rank
title: Preserve spectral detail all the way to candidate comparison
status: open
since: 2026-12-12
pitch: Carry the independently resolvable directions of a spectrum to structure scoring, retaining the weak differences that separate chemically close drawings.
---

# Preserve spectral detail all the way to candidate comparison

## Claim

A broad readout cannot restore discriminative evidence once two spectra share the same projected coordinates. Preserve every independently informative spectral direction in the learned score through its comparison with the molecular candidate. Keep the dimension needed to represent a measurement independent of the cost of encoding a catalogue entry. A searchable model can precompute a reusable molecular representation and read thousands of spectrum-dependent structural directions without forcing every bit of the fingerprint, every peak, and every residual comparison through the same small hidden state. In the limit the compression can discard only directions that carry no information for any molecular comparison.

## Attempts

### 2026-12-12: Separate the width of the spectral encoder from learned candidate coordinates

[The first treatment](../experiments/2026-12-12_discovery_tower.md) lifts the projection, residual processing and fingerprint log-odds map to 1,024 spectral dimensions. It preserves the molecular network, 256 learned query coordinates and the 9,472-dimensional search key. An equal-width fixture recovers the exact control. A synthetic collision survives the first eight coordinates yet changes its rankings when the wider input passes the remaining evidence to the bit logits.

Failure locus: pending full-catalogue comparison and signed matrix analysis.

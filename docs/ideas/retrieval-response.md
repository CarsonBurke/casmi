---
idea: retrieval-response
title: Learn the amplitude response of each spectral channel
status: open
since: 2026-12-12
pitch: Infer when a trace ion should outweigh the base peak by learning an acquisition-dependent response curve for each type of evidence.
---

# Learn the amplitude response of each spectral channel

## Claim

A weak loss, isotope pair or intact fragment can be diagnostic while the dominant product tells us only the source adduct. Learn which amplitude ranges matter separately for each type of observation and which response to use given the depth and diversity of the spectrum. Two encodings of the same ion need not agree in sign after projection. A weighted difference can represent a window of near-threshold evidence, an acquisition-invariant motif or a signal that is persuasive only near saturation. Learn these functions jointly with the candidate likelihood so the definition of a diagnostic ion follows the structure distinctions that matter.

## Attempts

### 2026-12-12: Linear splines in log amplitude

[Response trial](../experiments/2026-12-12_discovery_retrieval-response.md). Learn one curve per pathway, then per physical channel, then conditional on soft support of the full observed vector. Preserve the signed Duplex map at initialization and the candidate path throughout.

Failure locus: pending

### 2026-12-12: 41083 response transfer

[Global, physical and conditional curves](../experiments/2026-12-12_discovery_retrieval-response.md) all lost against Duplex on 18,038 supplied TRAIN owners (−.01643, −.03464 and −.03701), also in the 1,265 sparse owners without negative contact.

Failure locus: objective. Amplitude curves optimized against training draws amplified near-threshold ions and transferred poorly. The causal role of that amplification remains unresolved.

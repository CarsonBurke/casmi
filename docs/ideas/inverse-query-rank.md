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

### 2026-12-12: Widening improved ranking but mostly separated distant alternatives

[38328](../experiments/2026-12-12_discovery_tower.md) measured .561678 vs .541350 on 18,038 supplied-inventory TRAIN owners, +.02033 [.01413,.02653] simultaneous. [The static read](../experiments/2026-12-12_discovery_tower.md) found 24.70% of the squared singular-value mass of the explicit linear product beyond mode 256. The learned linear product instead narrowed from effective rank 57.87 to 50.93.

The remaining limitation is shared preference on close drawings. Of the .02034 improvement on the ≥.65 subset, .01842 came from fewer losses against more distant molecules. Matched isomer double wins on 169 pairs moved 49 → 45. The downstream 256-coordinate learned comparison remained narrow in both treatments.

Failure locus: unexplained

### 2026-12-12: Independently expand the learned comparison and the shared spectral representation

[Capacity treatments](../experiments/2026-12-12_discovery_capacity.md) lift the spectral representation from 1,024 to 2,048 or the learned comparison from 256 to 1,024. Keeping the original spectral projection at initialization in the latter treatment isolates the effect of a wider rank throughout query and molecular comparison. The combined arm also tests recurring observations and online replay.

Failure locus: pending

### 2026-12-12: Independent width effects and limits of the linear approximation

[38364](../experiments/2026-12-12_discovery_capacity.md) measured +.01529 [.00983,.02076] simultaneous RR@25 from making the learned comparison 1,024 wide. Doubling the spectral width to 2,048 alone changed +.00116 [−.00455,.00687] and raised matched isomer double wins from 45 to 64 of 169. The learned comparison's linear surrogate moved 50.93 → 52.24 effective dimensions with only .60% of energy beyond mode 256. The mechanism of the overall gain remains ambiguous. In particular a broader nonlinear structure representation can help even if the linear response is concentrated.

Failure locus: unexplained

### 2026-12-12: Make the extra bandwidth encode weak evidence separately

[Amplitude comparison](../experiments/2026-12-12_discovery_retrieval-amplitude.md) tests 2,048 spectral coordinates and 1,024 learned candidate coordinates on the original schedule. The second treatment uses equal spectral bandwidth for the original amplitude and a compressed dynamic range. Let the encoder infer whether weak evidence agrees with the strongest peaks instead of losing this distinction before its first nonlinearity.

Failure locus: pending

### 2026-12-12: The second amplitude scale helped even at fixed width

[40887](../experiments/2026-12-12_discovery_retrieval-amplitude.md). Duplex .60215 vs Broad .57414 at the same 202,415,104 parameters, +.02801 [.02291,.03312] on 18,038 supplied TRAIN owners, +.00582 [.00268,.00895] under direct native-energy substitution on fixed geodesic joint menus. Separately passing the native and compressed amplitudes let the model respond differently to weak coordinates. Whether two pathways are needed and which weak signals transfer is unresolved.

Failure locus: none

### 2026-12-12: Full deployment training with both amplitude scales

[Production projection](../experiments/2026-12-12_discovery_retrieval-production.md) tests the unchanged Duplex transformation with all 141,564 weighted assignments.

Failure locus: pending

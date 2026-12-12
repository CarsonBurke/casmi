---
idea: measurement-assignment
title: Train the structural likelihood on permutations of real isomer acquisitions
status: open
since: 2026-12-12
pitch: Teach a single structural likelihood to discriminate interchangeable measured structures, preserving the calibration of individual scores and including the cases that retrieval omitted.
topics: inverse, forward-model, training-recipe
---

# Train the structural likelihood on permutations of real isomer acquisitions

## Claim

A difficult measured structure need not occur in its training search to teach the model which chemistry generated its peaks. Collect acquisition sets from different actual molecules under the same composition, instrument, carrier and excitation conditions. Price every authentic spectrum against every recorded structure in the set. Train the joint probability of their assignment conditional on observed multiplicities. Sum over alternative assignments, including mixtures of outcomes when two molecular drawings are indistinguishable. A structure preference, reference frequency or overall spectrum quality that changes all assignments equally cancels from this objective. In a cycle of three or more isomers an implausible third competitor can identify which missing relation is blocking the whole match. Retain the entire ion series and carrier transitions as one physical observation for attribution.

Individual decisions remain necessary. At the same time learn the posterior of the correct structure on each acquisition, including unmeasured competitors and the unresolved outcome. The permutation likelihood supplies an independent measurement of how much discrimination the data justify. Compare its implied score differences against calibrated individual predictions, learning when a preference covers a real chemical advantage and when it overwhelms evidence. Derive the normalization for each training objective from the actual mechanism selecting those competitors. No acquisition in this auxiliary objective is inserted into another search or used as an inference feature. Learn the same evidence on structures never present in a catalogue, then apply the learned likelihood to every evaluated and generated hypothesis.

## Attempts

### 2026-12-12: Decompose errors and price usable exchanges

The [opportunity census](../experiments/2026-12-12_discovery_measurement-assignment.md) separates assignment from individual decision errors using genuine same-composition acquisitions at compatible settings.

Failure locus: pending

### 2026-12-12: Conditioning removes much of the remaining error

[40019](../experiments/2026-12-12_discovery_measurement-assignment.md) found .9955 correct exchanges on N-bearing pairs, .6864 around close chemistry and only .4965 on close N-free peers. Fully matched three-way opportunities are absent for N-free chemistry. Only 11 of 2,043 indexed oxygen-rich N-free first-choice mistakes have their actual winner among any measured disjoint peers.

Failure locus: training-signal. Strictly matched assignment cannot supply most of the supervision of interest from this projection. This leaves looser conditioning with explicit acquisition uncertainty and measured chemistry analogs open.

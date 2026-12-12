---
idea: two-sided-isomer-loss
title: Teach the weaker independent choice between measured isomers
status: open
since: 2026-12-11
pitch: Train a spectrum reader to solve both individual decisions in a measured pair by making the more vulnerable direction set the cost of a rival.
topics: inverse, training-recipe, neural-ranker
---

# Teach the weaker independent choice between measured isomers

## Claim

A reader can distinguish which of two spectra belongs with which molecule and still give both spectra the same answer. In each pair of real measurements, require enough evidence for the correct one-to-one assignment to exceed the model's common preference for either structure. Make the more vulnerable direction determine the cost of that rival. Train against many competing structures simultaneously, with full competition among catalogue alternatives retained.

The learning signal comes from two actual spectra of different structures. Inference needs one spectrum at a time. Apply the same principle to models which can explain an attachment or a missing substructure directly, with equivalent molecules identified before forming a rival and acquisition conditions held fixed whenever possible. Arbitrary familiarity with a structure cannot rescue the worse of the two decisions. Generalizing that property to unseen molecules would let the reader identify rare structures even against a very common alternative.

## Attempts

### 2026-12-11: Within-batch reciprocal competition

[Pair objective](../experiments/2026-12-11_discovery_pair-objective.md) tests the training signal on the catalogue inverse with both original ranking terms retained. Only distinct measured keys at a common formula in the same fitting batch can contribute. There is no separate restriction on collision energy or library.

Failure locus: pending. The comparison tests the utility of concentrating an extra loss on the worse endpoint of measured pairs. It cannot identify unmeasured alternatives that the underlying representation conflates.

### 2026-12-11: First full catalogue read

[38204](../experiments/2026-12-11_discovery_round-grade.md) observed +.003104 RR@25, simultaneous [−.001296,+.007504] across the 18,038 exposed TRAIN receivers, including 446 unavailable catalogue answers. Both-correct among matched pairs rose 46 → 49 out of 169. Assignment rose 126 → 133. The local mechanism and broader gain remain uncertain.

Failure locus: comparison. Pairing also increases total weight on measured rival keys. The observed comparison cannot attribute the movement specifically to the weaker-direction penalty or resolve transfer to the closest unmeasured competitors.

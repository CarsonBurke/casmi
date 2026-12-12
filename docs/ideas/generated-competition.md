---
idea: generated-competition
title: Train the spectral discriminator on rivals selected by the actual search
status: open
since: 2026-12-11
pitch: Learn which molecules still explain a spectrum after every rival has already passed the chemistry search.
topics: generation, neural-ranker, eval-protocol
---

# Train the spectral discriminator on rivals selected by the actual search

## Claim

Mass-consistent generated products survive search precisely because they match some of the observation. The evidence that distinguishes the correct structure in this selected population differs from the evidence that separates naturally occurring isomers sampled without looking at the query. Let the deployed search generate hard rivals for every supervision example using only sources and molecules outside its own acquisition and structural family. Train a conditional molecular likelihood on those rivals. Compare competing explanations through all feasible cuts while respecting ambiguity of assignment and the chemistry prior carried by each search score. When a positive is absent from the beam, a supervised conditional choice can still teach the model how the measured molecule differs from the false positive set. Train the writing policy and reader together on these distinctions and measure progress both at exact candidate discovery and final placement.

## Attempts

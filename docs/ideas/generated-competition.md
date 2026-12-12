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

### 2026-12-11: Matched conditional fits against actual source-projected searches

[37540](../experiments/2026-12-11_discovery_generated-competition.md) compared 96 measured to 5,690 search-selected negatives on the same 77 training questions. On 304 compact owners from a held source and disjoint families the search produced no exact answer, although 288 formulas were present. The separately registered post-lock diagnostic inserted the correct graph. Physical-only conditional RR rose .459246→.569000, +.109754 [.062978,.158128]. Within 288 actual same-formula competitions it rose .513247→.625713. Expanding supervision to 536 generated competitions yielded .683941 across all injected sets.

Failure locus: inputs. The primary search supplied no held identities among 22,470 options. The constructed sets cannot establish transfer to naturally generated positives. A policy that can generate answers outside its training chemistry and an attribution check against the natural-versus-generated label shortcut remain necessary.

### 2026-12-11: Replace the acquired spectrum with a close-precursor observation

[37559](../experiments/2026-12-11_discovery_generated-competition.md) swapped observations on the same fixed constructed choices. Matching index was computed without target fields. The matched training advantage fell from +.109754 to +.010050. The interaction +.099704 [.057250,.143570] is paired across 73 groups linking families that supplied each other's observations. The geometry-only comparison stayed identical.

Failure locus: comparison. The control identifies sensitivity to the particular measurement on constructed choices. It cannot supply naturally generated positives, and the original observations already determined the rival menus. No later control changes the all-zero raw result.

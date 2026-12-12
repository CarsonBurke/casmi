---
idea: opponent-transfer
title: Learn to search for the same rivals that defeat the production model
status: open
since: 2026-12-12
pitch: Match the distribution of unlabeled isomer contests between deployment and training by actively searching for hard alternative molecules.
topics: training-recipe, neural-ranker
---

# Learn to search for the same rivals that defeat the production model

## Claim

Which pairs survive to compete for first place depends on the search and earlier models. Learn that distribution without the answer by comparing unordered graph pairs, overlapping atom environments, shared or distinguishing reactions and supported observations at matched acquisition quality. Find the closest missing kinds of opponents in the full training inventory and in chemically valid completions. Reproduce complete contests drawn from this population using independent training donors, and teach both generation and adjudication to resolve exactly these distinctions. Learn the search and the reader together so each is continually exposed to the other’s most convincing errors.

## Attempts

### 2026-12-12: Unordered isomer selection
[42000](../experiments/2026-12-12_discovery_opponent-transfer.md) found same-scan v13 leaders and challengers share greater bridge mass and atom environment support than the independent listed search. Choosing a closer rival with little ion current exclusive to either side reduced acquisition-matched FIT vs W1 pair AUC .789→.599.
Failure locus: comparison. This fixed discriminator can be fooled even without improving judgment. Matching leaves other acquisition and source differences. [Opponent race](../experiments/2026-12-12_discovery_opponent-race.md) tests the ranking effect using independent FIT nominations.

### 2026-12-12: Condition on the same leader
[42023](../experiments/2026-12-12_discovery_opponent-transfer.md) keeps 344 identical spectra and leader metric keys. Choosing a closer listed challenger reduces v13 bridge overlap gap +.0895→+.0040, exact runner-up matches 38→50. A retrained classifier still detects matched FIT vs W1 at .642 AUC and matched raw product identification worsens.
Failure locus: inputs. Matching inventories by overlap does not supply the same candidates or force identical competing reaction sites.

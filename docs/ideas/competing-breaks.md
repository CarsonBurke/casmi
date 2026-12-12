---
idea: competing-breaks
title: Integrate competing next breaks before scoring a fragmentation path
status: open
since: 2026-12-12
pitch: After the first cleavage, the next surviving ion is determined by competition among physically eligible dissociations and stabilization routes.
topics: inverse, architecture, forward-model
---

# Integrate competing next breaks before scoring a fragmentation path

## Claim

A molecule with many cleavable sites may follow many different routes, but a particular product ion descends from one history. Model dissociation as a process over charged fragments. Each break leaves a chemically conditioned survivor with its own internal energy, charge, already open rings and available reactions. A hazard at each physically possible next site competes with all other sites and with stabilization, detection and unmodeled rearrangement. Integrate over unresolved time and charge. Sum the alternative histories that reach an observed ion exactly once in that ion's likelihood and charge the total transition probability once per parent. A long molecule may have quadratically many distinct internal fragments while the total probability of reaching a second break per primary event remains bounded. Apply the same logic recursively to longer routes and encode competing histories without enumerating all unlabeled products.

A tractable case admits one partner from the same eligibility class. With first propensity r_i and partner intensity x_i equal to the class total minus r_i, the probability of at least one further event is 1−exp(−x_i) over unit time. Conditional on that event, the next site j has probability r_j/x_i. Marginalize both possible orders of the two breaks by averaging the attenuation (1−exp(−x))/x over their two endpoints. The total mass is available in linear time per component even as measured fragment assignments retain specific break identities. This generalizes to competing stopping times, hidden energy and reaction-class-specific transitions.

## Attempts

### 2026-12-12: Frozen primary, tree and ring hazards

[Path opportunity](../experiments/2026-12-12_discovery_path-opportunity.md) tests two waiting-time distributions directly in the likelihood of the independent second-boundary reader. The first approximation uses all other bridges as eligible on a chain, and other ring edges in the same equivalence class for an arc.

Failure locus: pending

### 2026-12-12: Independent two-boundary reader

[39347/48](../experiments/2026-12-12_discovery_path-opportunity.md) measured prospective/history mixture RR gains +.00058/+.00012 for fixed observation time, +.00265/−.00042 with exponential stopping, all simultaneous intervals including zero. Exponential stopping gave +.0256 on the 38 prospective NP examples (+.0195 with prior formula mass fixed) but −.0077 on the 79 heavy historical owners. Primary opportunity mispricing dominates those heavy historical firsts lost after introducing K2. On 16 retained prospective NP misses the primary share is balanced, chains and rings disfavor the answer by 1.80 and 3.38 score units.

Failure locus: implementation. The decomposition keeps a frozen first hazard and lets any bridge on a chain compete with every other bridge, irrespective of survivor, charge, energy or detection. This simple attenuation is small where the primary hazard itself is mispriced. A competition model should distinguish branch survival from the rate of the original event.

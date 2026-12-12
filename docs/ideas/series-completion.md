---
idea: series-completion
title: Recover unlisted compounds by completing observed chemical series
status: building
since: 2026-12-12
pitch: Infer missing molecules as missing edges of recurrent chemical series and search those edges directly by measured ions.
---

# Recover unlisted compounds by completing observed chemical series

## Claim

A rooted scaffold A observed with group C and a different scaffold D observed with C and B give a site-specific reason to propose A with B. Across millions of observations, independent exchange paths can reveal which groups substitute, on which cores, and in what spectra. Complete the bipartite graph of legal structures directly under ion constraints. Concentrate observed and missing products alike using evidence from their chemical series. Search entire side chains, moving beyond the one-atom neighbourhood without enumerating unconstrained fragment pairings.

## Attempts

### 2026-12-12: [Measured exchange](../experiments/2026-12-12_discovery_series-completion.md)

41917 separated supported cores, both rooted pieces and three-source paths. Of 97 masked natural products, 94/93/91 have the respective support, versus 37/13/5 of 141 masked Enveda and 19/14/13 of 89 genuine unindexed cases.

Failure locus: inputs. Natural product public representatives did not supply the necessary substituents for most masked Enveda compounds. This is a support ceiling before blind nomination.

### 2026-12-12: [Blind substitution proposals](../experiments/2026-12-12_discovery_series-completion.md)

41928 global frequency with recurring-site pressure and cross-cut agreement achieved .51380 on masked natural products, .06708 on genuine unindexed. Learned transfer .30844/.06461. Direct mass search reached nine of 40 unindexed unknown formulas without an indexed route.

Failure locus: objective. Degree-normalized co-substitution sacrificed ten masked NP contacts and 23 firsts against direct prevalence, which already captures plausible common substituents. This comparison changes both admission and relative votes. Strong standalone on natural series does not establish integration benefit.

### 2026-12-12: [Placement transfer](../experiments/2026-12-12_discovery_series-prior.md)

41934 adds two of 89 genuine cases over earlier raw writers. 41938 uncensored v13 contact prior +.06219 masked NP, −.003986 on ordinary controls. Constraining to hypothesis positions reduces the effect to +.000186 overall.

Failure locus: comparison. The exposure protocol deletes observed NP edges only on the simulated domain. A symmetric leave-one-drawing-out index is needed to test whether chemistry transfers when the truth is listed.

### 2026-12-12: [Every candidate as a missing edge](../experiments/2026-12-12_discovery_series-site.md)

41949/50/52 mixed common-site bonus +.003035 exact W1, −.00327 H1 and +.00100 NP500. Counting distinct public parents caused substantial loss on NP500. Listed-only effects were all negative.

Failure locus: objective. Aggregate site recurrence lacks a mechanism for location-specific chemistry. Multiple plausible placements across one scaffold can all benefit from the same popularity.

### 2026-12-12: [Mobile index](../experiments/2026-12-12_discovery_series-portable.md)

41960–66 295.67 MB for both directions. Exact parity on all 568880 forward positions and four self-excluded site indicators across 2014 W1 spellings.

Failure locus: none. Local portability verification, no hosted timing or submission.

### 2026-12-12: [Conflicting precursor rescue](../experiments/2026-12-12_discovery_series-rescue.md)

41980 strict gate fired 26/845 historical, 1/1438 prospective. No paid gains. A relaxed head-only test cost firsts on both panels.

Failure locus: inputs. A close declared mass match among many incidental candidates suppresses the gate. Correct incumbent structures sometimes need alternative adducts or tolerate large measurement residuals.

### 2026-12-12: Site-conditioned exchange revision

Predict the exact placement of a transferred group on a matched capped residual. Infer group-vs-H competition from other molecular compositions at several context scales and normalize among viable positions. All positional isomers should compete with one another rather than receive independent grants from family prevalence.

[41984/88/91](../experiments/2026-12-12_discovery_series-placement.md) exact placement directions .688/.453/.651 on W1/H1/NP500. At .25, exact differences never overcome the gap. General sum over sites swings the three head tests −.02024/−.02435/−.02291.

Failure locus: objective. Conditional attachment odds are local. Summing across multiple cuts counts overlapping environments, and the predictive direction mostly duplicates the incumbent ordering. In the broad assay, after matching on rank and gap the W1 and NP500 directions are near chance.

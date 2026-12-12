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

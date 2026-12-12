---
idea: fragmentation-posterior
title: Read molecular compatibility from posterior fragmentation paths
status: open
since: 2026-12-12
pitch: Learn which bonds and charge sites the ions require and whether those explanations are collectively credible.
---

# Read molecular compatibility from posterior fragmentation paths

## Claim

Condition the distribution of latent fragment histories on the observed spectrum. Each edge of each candidate then has evidence about whether a real peak required it to break, stay connected or exchange a hydrogen. Distinct structures may predict similar peak probabilities but imply radically different local reactions. Learn to read the collection of those reactions against its chemical contexts, and let the resulting posterior point directly to structural revisions wherever no credible reaction history explains the observations.

## Attempts

### 2026-12-12: [Atom posterior](../experiments/2026-12-12_discovery_fragment-posterior.md)

42060/61/62 held 4008 C .85159 vs A+B .83863 and raw .84986. B+D prospective +.01059 [.00528,.01594], W1 −.00329 NP500 −.02162 [−.03253,−.01195].

Failure locus: comparison. Local evidence helps conditional identification relative to A+B on held FIT, while aggregate evidence transfers poorly to NP500. No proof of robustness against production rivals.

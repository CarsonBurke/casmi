---
idea: nested-acquisition
title: Recover the additional molecular evidence as each scan is revealed at full depth
status: building
since: 2026-12-12
pitch: Learn the probability of a molecule as progressively richer measurements arrive, isolating the information that can legitimately update a previous analysis.
---

# Recover the additional molecular evidence as each scan is revealed at full depth

## Claim

Model the whole measurement as nested observations. Each ion belongs to an acquisition, changes intensity with energy and can repeat across acquisitions. A partial reader sees the major species. A second sees all the same data and the smaller signals. A third can see relationships among the observations. When both posteriors are right, their log odds difference is the conditional likelihood ratio of the new evidence. The contributions telescope even if small ions are nearly perfectly correlated with previously seen fragments. A single model can learn the complete molecular posterior and give an existing interpretation just the evidence it missed.

## Attempts

### 2026-12-12: [Two observations of a shared measurement](../experiments/2026-12-12_discovery_atom-nested.md)

Learn full and strong-only posterior odds with identical encoders, query, candidate menu and initial prices, recomputing scan summaries.

Failure locus: pending

### 2026-12-12: [Expanded acquisition training](../experiments/2026-12-12_discovery_atom-horizon.md)

Complement the selected mixed contest with broad sampled rivals and spectra containing underrepresented chemistry. Joint physical matching at two observations on 136,622 owners.

Failure locus: pending

### 2026-12-12: [Atom nested](../experiments/2026-12-12_discovery_atom-nested.md)

41933/68/69/72 held 4411 strong .78985 full .79839. Conditional .25 W1 +.00051 [−.00047,+.00138], prospective +.00361 [+.00095,+.00651].

Failure locus: comparison. Adding the full new posterior worsens v13. Calibrating the weak contribution by the stronger branch does not establish incremental evidence over preserving contextual embeddings and erasing only the corresponding physical matches.

### 2026-12-12: [Atom horizon](../experiments/2026-12-12_discovery_atom-horizon.md)

42006/12/13 production .25 conditional prospective +.00632 simultaneous [+.00157,+.01106], history −.00027 W1 −.00061 [−.00461,+.00245].

Failure locus: comparison. Broader coverage and sampled alternatives yield positive prospective changes on a related production pipeline, without transferring a benefit to W1. This does not identify the individual effects of changed chemistry, duration or sampling.

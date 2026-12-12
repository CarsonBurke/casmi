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

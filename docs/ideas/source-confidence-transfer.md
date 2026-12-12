---
idea: source-confidence-transfer
title: Transfer isomer order while preserving source confidence
status: open
since: 2026-12-11
pitch: Transfer physical rankings without importing their concentrations, and move mass between sources only on robust evidence at their competing leaders.
---

# Transfer isomer order while preserving source confidence

## Claim

The credibility of proposing a particular isomer and the credibility of a discovery source can have different transport laws. A physical model may identify the better isomer while assigning an unreliable probability to the winning key. Use the incumbent conditional score distribution as a constraint. Transfer only supported pairwise order changes among keys of the same formula and source, preserving every conditional score quantile, including the peak. Treat a change in discovery odds as a separate observable decision about the best competing explanations. Require physical corroboration at both endpoints and bound the new confidence by the weakest supported reversal. This makes physical improvements interpretable even when a training corpus has a different fraction of novel compounds.

## Attempts

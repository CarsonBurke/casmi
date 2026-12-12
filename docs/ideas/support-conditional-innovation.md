---
idea: support-conditional-innovation
title: Separate retrieval evidence by exact measured support
status: open
since: 2026-12-12
pitch: Condition the retrieval correction on the observations that a graph can explain and preserve the value of stronger ion evidence on each fixed support pattern.
topics: inverse, architecture, formula-adduct
---

# Separate retrieval evidence by exact measured support

## Claim

The inverse response may echo a physical model when two proposed graphs explain very different observations, yet distinguish positions or chemistry that produce the same measured events. Marginalize over candidates belonging to the same support class within a composition. Estimate the fraction of the retrieval energy that repeats information distinguishing classes, leaving the remaining within-class evidence available. An increase in the physical log likelihood of one structure at fixed support and prior should always increase its odds relative to every competitor. Make that condition an analytic property of the decision and its training objective. This generalizes to learned support representations built from the incidence of all measured events and a transition model for unobserved events.

## Attempts

### 2026-12-12: Exact observed class in exposed 128-offer competition

[Support-preserving innovation](../experiments/2026-12-12_discovery_observed-support-innovation.md) tests two variants at fixed signed weights. One uses a fixed class correction, one holds each class mass at the learned scalar model's probability.

Failure locus: pending

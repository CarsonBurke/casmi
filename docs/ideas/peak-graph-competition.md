---
idea: peak-graph-competition
title: Competition between intact peak explanations and local graph environments
status: building
since: 2026-12-12
pitch: learn the conditional information each measured peak contributes to each rival after comparing their mechanism-specific predictions
topics: inverse, architecture, neural-ranker
---

# Competition between intact peak explanations and local graph environments

## Claim

A spectrum can identify which bond neighborhood is present because only that local environment explains the *joint* changes across measured ions and acquisitions. Let a peak transformer see each candidate's marked fragmentation likelihood at every measured peak. Let the alternatives compete to explain each ion and communicate their residuals to the intact acquisition. Query the resulting evidence with local graph states, attending to peaks whose reliability changes when other peaks identify the mechanism. Optimize the complete posterior on real competing structures. The local graph states can explain unresolved chemistry even when no enumerated mechanism places an ion. The same conditional read can drive search toward missing structures by identifying atom environments that rival graphs cannot supply.

## Attempts

### 2026-12-12: Cross-attention on restored physical offers

[Peak and graph competition](../experiments/2026-12-12_discovery_peak-graph-competition.md) uses frozen marked path likelihoods, local environments and intact measured peak tuples.

Failure locus: pending

### 2026-12-12: Tie local states directly to their measured ions

[Directed competition](../experiments/2026-12-12_discovery_directed-peak-competition.md) removes the graph-only scoring path and uses states from the actual candidate-specific retained ends. Conserve formula evidence so every new correction must discriminate same-formula rivals.

Failure locus: pending

### 2026-12-12: Rapid overfitting when peak and root evidence remain separate

[40858/40901/40905](../experiments/2026-12-12_discovery_peak-graph-competition.md) changed retained Enveda-180 .907889→.911965, with .545742 vs .545285 historical .85/.15. Erasing path marks at fixed weights costs .00807/.00679 historical/prospective. Removing the pooled root dictionary gives .55026/.75879. The extra five passes after the selected second pass cut training NLL from .608 to .198 but cost .513 internal validation nats.

Failure locus: inputs. A separate set of summed per-peak signals and pooled candidate roots cannot show which directed environment supplied each measured ion. The assessment of graph-only memorization remains confounded with learning familiar local chemistry.

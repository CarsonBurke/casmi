---
idea: cluster-circuit
title: Propagate fragment masses over every cyclic connectivity state
status: open
since: 2026-12-12
pitch: Resolve each molecular cycle exactly by summing connected marked components on a graph decomposition with small separators.
---

# Propagate fragment masses over every cyclic connectivity state

## Claim

The charged fragment is the single marked connected component in a randomly thinned molecular graph. At a graph separator, distinguish atoms outside the fragment from the partition of the remaining atoms by connectivity through the processed subgraph. Sum all internal outcomes inducing the same state. The number of live separator atoms limits computation even when the molecule contains many rings. This recovers normalized probabilities of ions formed by arbitrary cuts, allows hydrogen exchange only across their real boundaries, and resolves alternate channels around rings that destroy the physical meaning of apparent bridge cuts. Differentiate the circuit so bond retention, boundary reactions and charge origin learn from every observed ion.

## Attempts

### 2026-12-12: Native cyclic elimination schedules

[42074, 42091, 42096](../experiments/2026-12-12_discovery_cluster-order.md) verified contiguous elimination on all 121,879 positions including every original bond. Lower and upper width agree on 121,877. Every FIT positive has width ≤3.

Failure locus: inputs. Four challenge positions exceed width 3, one cubic core accounts for most predicted saved states, and even its improved width-10 order exceeds a ten-atom key. Message counts only bound the partition part of the circuit. They leave predictive efficacy unresolved.

### 2026-12-12: Held competitor projection

[42102](../experiments/2026-12-12_discovery_cluster-held.md) all 60,120 held FIT validation positions fit width ≤3. Every ordered bond endpoint and message separator matched native replay.

Failure locus: comparison. The 4,008 validation owners include 477 replacements of candidate 15 with the answer. This exposure isolates same-menu discrimination while requiring independent assessment of candidate reach.

### 2026-12-12: End-to-end connectivity

[42212 and 42265](../experiments/2026-12-12_discovery_cluster-circuit.md) +.01719 on 4008 held, +.02217 W1 raw prefix, −.00442 NP500.

Failure locus: objective. Fitting the marginal observed ion law rewards explanation of peaks shared by all rivals. The model gives up .50766 RR to the incumbent on identical W1 prefixes.

### 2026-12-12: TRAIN rivals as intact cyclic inputs

[42327](../experiments/2026-12-12_discovery_cluster-train-order.md) all 929,280 TRAIN competitor graphs have certified width at most three. Every native bond and separator matched exact replay.
Failure locus: inputs. Circuit construction can preserve every cycle on this training exposure. The forced answer replacement remains a potential shortcut if the reader sees nomination order or address information.

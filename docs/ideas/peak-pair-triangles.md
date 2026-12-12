---
idea: peak-pair-triangles
title: Pair representation and triangle updates over peaks
status: open
since: 2026-11-11
pitch: peak-pair states with triangle updates learn a soft fragmentation tree: transitivity of neutral losses as an operation
topics: architecture
---

# Pair representation and triangle updates over peaks

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

Pair representation + triangle updates over peaks. Peak-pair features = mass difference (neutral loss
formula candidates). Fragmentation is transitive: loss(i->k) = loss(i->j) + loss(j->k); triangle
multiplicative/attention updates are exactly the operation that enforces/learns that consistency, i.e. a
learned soft fragmentation tree (SIRIUS solves this combinatorially; MIST attends over pairs without
triangle updates). Same on the candidate side: atom-pair states with triangle updates (the tower).

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: drop (formula transitivity is exact and cheap; isomer discrimination needs the candidate graph).

Failure locus: review

### 2026-12-12: candidate-conditioned event assignment

[Cleavage reader](../experiments/2026-12-12_discovery_cleavage-reader.md) ties each peak pair to a common separating bond. A peak-to-bond assignment receives other peak evidence for its directed fragment and its complement. Integrate over the competing assignments with a clutter event. The intervention preserves masses and peak support while disrupting links.

Failure locus: pending

### 2026-12-12: Evidence from 38852 and 38853

The [directed event reader](../experiments/2026-12-12_discovery_cleavage-reader.md) gained .00409 [.00218,.00600] paired over single on 18,038 supplied-composition searches, with .00285 among owners whose rivals cover exactly the same observed peaks. Of the 2,490 rescues over the nonphysical transfer offset, only 115 displaced equal-coverage rivals.

Failure locus: inputs. Only one-bond separations were represented. Competing equal signatures and historical natural products motivate higher-order fragments and chemical context across multiple roots.

### 2026-12-12: Signed interactions through shared boundaries

[Withheld ion](../experiments/2026-12-12_discovery_withheld-ion.md) retains a relation among all assignments of K1 and K2 through common endpoints, removes direct self-messages, compares with within-candidate sharing.

Failure locus: pending

### 2026-12-12: Measured 39425 and 39484

[Attribution and raw grades](../experiments/2026-12-12_discovery_withheld-ion.md). The endpoint control retained evidence, but a global control with different concentration was .00199 better supplied, and neither resolved the historical raw panel. The 160 alias pairs contain only five changed decisions.

Failure locus: unexplained

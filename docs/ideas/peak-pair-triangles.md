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

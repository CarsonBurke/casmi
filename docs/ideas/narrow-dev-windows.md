---
idea: narrow-dev-windows
title: Dev windows are narrower and their rivals farther than the board's
status: open
since: 2026-11-23
pitch: dev scores are inflated because dev windows hold few, distant same-formula rivals, so dev must be read at board-like window width and rival geometry
topics: dev-panels, eval-protocol
---

# Dev windows are narrower and their rivals farther than the board's

## Claim

A query is as hard as the number and nearness of its same-formula rivals. If dev windows are narrow and their
rivals far (on bench's NP-series bags, median 205 identities against 767 on hidden-like NP; nearest-rival Tanimoto
.66 against .73), dev overstates every component, and the dev-to-board deficit is mostly geometry rather than
model quality. Thinning bench to dev widths lifts .26 to .55. Read at the board's geometry, dev would predict the
board, and every comparison would be made where the board is decided.

Split from `famous-truth-selection-prior` (assumption 2 of the 2026-11-23 record).

## Attempts

### 2026-11-23: W, reweighting the eval pools to np-ex's width and rival geometry

[Record](../experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md). Over the full eval catalogue
pools (2,750 queries), reweighting e180 and pub to np-ex's distribution: width -.0019 [-.0036, -.0002], width plus
near-rival count +.0064 [-.0001, +.0126], about 0 of the .27 deficit (registered -.02 [-.05, 0]). The eval
windows are not narrow (np-ex median W 2,378; 86% of np-ex and 81% of pub have W >= 767). The 205-against-767
contrast belongs to bench's NP-series dev bags (one representative per IsomerStore identity, COCONUT-member
scope), not to the eval pools. For the eval pools, the premise does not hold; for bench, it stands.

Failure locus: data

---
idea: database-as-memory
title: The database as memory the model attends to
status: open
since: 2026-11-09
pitch: the 91M structures and every library spectrum as cached latents the model searches exactly from inside its forward pass
topics: retrieval-recall, architecture
---

# The database as memory the model attends to

## Claim

**The database as memory the model attends to.** Not a shortlist handed to the model: the 91M structures
and every library spectrum as cached latents, searched exactly on the card from inside the forward pass
(by the spectrum, by each candidate, by each peak), with retrieved entries entering as tokens and
gradients reaching the tower through the top-k. Further: multi-hop (what the first read returns shapes
the second query); memory that includes the test queries' own spectra and the model's confident answers
for them (7 and 4, done by attention instead of a graph algorithm); a memory of fragments (every
substructure seen under every peak formula) that generation assembles from (17).

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-28: Truth-formula catalogue and nomination audit

W1 disjoint legacy R@128 reaches 70.42% [68.38, 72.51] of catalogue-present truths. Substructure-v6 reads the whole truth-formula slice and reaches 88.68% [87.21, 90.15]. The NP500 and H1 legacy comparators retain more exact keys at K128. Whole-slice access removes the legacy parent restriction, while the learned reader still has to rank the relevant keys. The native catalogue contains zero of 204 z_np metric keys. The architecture needs a writable proposal path for that regime.

Failure locus: inputs

[Ceiling audit](../experiments/2026-11-28_lead_ceiling-audit.md)

### 2026-11-28: Structure metadata complement to the clean Writer

The frozen 10 ppm MassSpecGym metadata list adds 19 exact metric keys beyond the clean V5
K48 z_np list, 9.31 pp [5.13, 14.29]. The marginal keys are present in the additional
inference catalogue. Their ranking and overlap with the deployed v7-fix portfolio remain open.

Failure locus: none

[Admitted NP support](../experiments/2026-11-28_ideate-reach_admitted-np-support.md)

### 2026-11-28: Check MassSpecGym source concentration

Of 19 incremental z_np exact keys, 18 come from GNPS-only queries and one from Spectraverse.
The frozen z_np selection does not use MSG membership, but its acquisition population shares
upstream collections with MSG. All four timsTOF bags miss and the separate 22-query W1
native-index-absent census has no MSG keys. The official MSG train split contains 14 of the 19.

Failure locus: comparison

[Source-provenance challenge](../experiments/2026-11-28_ideate-reach_msg-provenance-transfer.md)

### 2026-11-29: Exact incumbent present-key location census

Only 5/672 catalogue-present W1 timsTOF C1/C2 truths miss the
v7-fix issued list, with one on the shelf and four in the wider
pool. Holding out the Stage-2 booster raises the prewriter count
to 10 on identical shelves. H1 has 36/154 misses and all nine
off-shelf truths are reached by the wider ranking. Its scans are
Orbitrap. This evidence did not trigger the 8% timsTOF gate for
a matched-budget whole-formula experiment.

Failure locus: comparison. W1's release uses in-sample boosters
and its timsTOF present C2 cell is predominantly e180. The
census does not establish the hidden present-key tail.

[Incumbent location census](../experiments/2026-11-29_retrieval-tail_incumbent-locations.md)

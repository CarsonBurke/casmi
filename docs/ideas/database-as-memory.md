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

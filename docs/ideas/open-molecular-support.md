---
idea: open-molecular-support
title: Preserve an independent path to every representable answer
status: open
since: 2026-12-11
pitch: Carry raw acquisition evidence through reversible search and let an unconstrained starting graph compete with retrieval at every decision.
topics: generation, architecture, writer, retrieval-recall
---

# Preserve an independent path to every representable answer

## Claim

For every interface ask which correct identities can still be returned with a perfect continuation. Preserve access to the original acquisitions and a constructive route from an empty graph, so a wrong formula, retrieved scaffold or reference cannot veto the answer. Keep revisable hypotheses over precursor interpretation, formula and missing atoms. Generate whole structures and propose local repairs from the same learned peak and atom relations. Feed unresolved peaks and violated constraints back into the next round. At finite cost spend search according to expected score after writing and reordering. Train the independent path even when the correct answer is absent from all current proposals.

The [open posterior](open-support-key-posterior.md) defines the decision. Here the goal is to keep viable continuations available to the computation and distinguish losing a satisfiable solution from merely making it less likely.

## Attempts

### 2026-12-11: An independent route from a blank structure

[37620–37654](../experiments/2026-12-11_discovery_free-writer.md) ran the learned formula and token decoders without donor context on every query. At 256 draws a question the independent arm found 191/238 masked answers vs 201 with analogs. The five free-only answers were already recovered by search. Both menus covered 236 questions. [The previous legal-path audit](../experiments/2026-12-11_discovery_writer-grammar.md) found 236/236 compatible answers representable, so the vocabulary alone does not explain most losses.

Failure locus: objective

### 2026-12-11: Measured-window routes outside the formula bank

[37728](../experiments/2026-12-11_discovery_open-formula-score.md) added a composition absent from a synthetic V5 bank without displacing any of the three native slots. The adapter scores the caller's inclusive count box around the measured neutral mass. It still depends on the precursor interpretation, box and head vocabulary. Generating a valid graph and choosing among such routes remain unmeasured.

Failure locus: implementation

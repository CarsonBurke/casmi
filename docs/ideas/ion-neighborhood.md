---
idea: ion-neighborhood
title: Identify the measured product among chemically adjacent alternatives
status: open
since: 2026-12-12
pitch: Learn the conditional density of an observed product ion on a graph of related chemical formulas, with every acquisition providing supervision regardless of available candidate molecules.
topics: forward-model, training-recipe, neural-ranker
---

# Identify the measured product among chemically adjacent alternatives

## Claim

A precursor can allocate an oxygen, a methylene or a hydrogen pair to one side of a cleavage or to the other. Its local chemistry determines which products form, which retain charge and at what abundance. Put an edge between adjacent fragment inventories at fixed precursor mass and acquisition. Ask which endpoint was measured. Every measured ion teaches conditional log density differences on this graph, including ions of molecules without an observed isomer. Integrating the learned differences over a common mass support prices each candidate on exactly the same alternatives. Within each connected component the unknown partition function cancels under a conditional query. Use the confidence and correlations of these contrasts to identify the most informative products and place specific substituents in the molecular answer.

## Attempts

### 2026-12-12: [Atom neighbor](../experiments/2026-12-12_discovery_atom-neighbor.md)

41799/41801/02 ion accuracy .74303 NLL .47149. History +.00250 [+.00051,+.00483] prospective +.00106 W1 −.00116 NP500 −.00394

Failure locus: objective. The neutralized model keeps nearly the entire historical gain. Features unrelated to physical matching can distinguish formula translations, and rare alternatives need not compete at plausible probabilities on this instrument.

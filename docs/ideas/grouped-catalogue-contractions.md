---
idea: grouped-catalogue-contractions
title: Share compact catalogue products across queries of the same composition
status: open
since: 2026-12-12
pitch: Contract only the active composition blocks of the catalogue objective, reusing packed fixed bits across every query in a block and differentiating through the learned suffix exactly.
topics: speed, inverse, training-recipe
---

# Share compact catalogue products across queries of the same composition

## Claim

Score every relevant rival of a query during training at cost proportional to the within-composition interactions, keeping the denominator and all gradients intact. A sampled catalogue has a small rectangular block per composition. Its query rows can be discontiguous in a minibatch, and one composition can cross multiple chunks. Build its ordered query indices and shared candidate interval from the already signed batch schedule. Keep query order fixed in the model. Reuse the same index for scoring and the backward pass.

For each active block, a GPU program reads a tile of query rows, the candidate's fixed packed binary fingerprint and normalized learned suffix. Reconstruct the fixed coordinates in registers using the row's rounded normalization factor. Accumulate the dot product over both parts in the original feature order. Return a compact score matrix aligned to each query's local positions. A block reuses the same rival tile for its entire query set. A query-gradient program contracts only the corresponding block of score derivatives. A transposed program takes the same derivatives by candidate, accumulating over all its query rows in fixed order to return only the learned-suffix derivative. Keep a single writer for every output element, including shared candidates used by multiple chunks. Empty inventories produce zero gradients. The measured-candidate retrieval objective retains its global connections.

[38350](../experiments/2026-12-12_discovery_adaptive-fit.md) and [39778](../experiments/2026-12-12_discovery_crossfit-mass.md) share the same row and bucket hashes. At batch size 1,024 the 15,462,528 padded candidate projections imply 15,833,628,672 query-rival edges. The active 54,002,784 account for 0.341%. For 10,240 coordinates and a 1,024-coordinate learned suffix, forward, query gradient and suffix gradient amount to 681 TFLOPs dense or 2.32 TFLOPs on the active edges. Directly gathering dense BF16 coordinates twice per edge would read 2.21 TB of candidate data. Reading the 14,445,344 shared active candidates twice per formula block with one 1,152-byte fingerprint, one two-byte normalization and 2,048 learned bytes per candidate costs 92.5 GB before tile repetition. More complete coverage of difficult alternatives then competes mainly against the neural projection cost.

## Attempts

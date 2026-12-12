---
idea: ion-gradient-transfer
title: Share updates between ions that imply the same structural contrasts
status: open
since: 2026-12-12
pitch: Let each mass or acquisition context borrow a learning signal from all measured ions carrying the same transferable structural contrast.
topics: inverse, training-recipe
---

# Share updates between ions that imply the same structural contrasts

## Claim

Use independent molecule families to learn which fragments carry common information about structural substitutions. A network trained on those directions can apply an update triggered by an abundant feature to its rare structural relatives. Repeated composition with different molecular drawings isolates spectral variations that distinguish the structures. Complementary families guard against direct self-identification. A learned factor maps the shared response back into the spectral encoder, preserving an independent residual for genuinely new evidence. Where a linear mass basis suffices, fold the result into the single searchable model. For additional raw acquisition evidence, retain the structural directions as a compact learned path into the same encoder.

## Attempts

### 2026-12-12: First measure support and transfer of reduced-rank directions

[The tied estimation](../experiments/2026-12-12_discovery_trajectory-tied.md) uses the existing Structure embeddings and independent FIT owner families to decide which observations can support a transferable direction.

Failure locus: pending

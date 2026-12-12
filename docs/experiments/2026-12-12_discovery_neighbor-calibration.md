---
date: 2026-12-12
line: discovery
arm: neighbor-calibration
status: running
result: unknown
topics: analogs, library-matching, inverse, eval-protocol
code: scripts/discovery/neighbor_adaptation_calibration*.py
scratch: data/tmp/discovery_neighbor_adaptation_20261212/
---

## 2026-12-12 · Conditional odds of spectral and chemical agreement

Records find analog-geometry-kernel, neighbor-adaptation and mask-offset. [40943](2026-12-12_discovery_analog-geometry-kernel.md) Gram fit on eight neighbors left gains under reversed responses. [40980](2026-12-12_discovery_analog-direction.md) screened neighbor contributions barely improved. [41818](2026-12-12_discovery_neighbor-adaptation.md) and [41835](2026-12-12_discovery_neighbor-edits.md) stronger raw nearest-neighbor signal than corrections based on OOF failure. [Proposed idea](../ideas/neighbor-adaptation.md). Are broad spectral correlations uninformative in distant chemistry, or do they point actively away from the truth? Can fitted symmetric and assigned evidence transfer across differences in menu selection?

Build physical and structural agreements on all 54,319 training queries retaining the answer among the first 15 of 39785, exactly the intact DB targets used by 41832. For each of four FIT OOF folds retrieve 16 of 48 using 41804, restricting donors to 61,952 strictly training outside the entire receiving fold, with the same copy checks. Preserve exact-contact data for coverage diagnostics, exclude every such donor from scores. Reuse 41816 token and kernel computation. Include the 15 listed logits from both original OOF and stronger 41812/13 K2 intact mixed exposures. No extra labels, withdrawn or generated observations. Earlier stages can still share supervision between folds. Use same 4008 and five authorized exposed roles separately via 41804 on frozen 15-slot receiver positions, no reserved inputs or release. No receiver price selection. Estimate expected distant support from query-to-any-donor max Tanimoto among top 15 after exact suppression, bins <.25, [.25,.40), ≥.40. Forecast NP500 and H1 majority <.25, FIT-held majority ≥.25. Pricing procedure will be locked before learning.

First issue one signed training table from existing charge, graph and acquisition stores. Four CPUs 6 GiB 162s, .032 CPU-h and 3.8 GiB mapped RSS/2.2 anonymous. Lower bound from 41804 4.6 CPU-s per 3,880, scaled by .75 donor universe plus four posting builds. All needed 41816 graphs ≤820k ×100 tokens (~650MiB), final 54,319 ×16×15 similarities ~50 MiB, authenticated menu and model offsets. Use each distinct structure once. Profile first actual fold with its outputs retained. No GPU. Archive similarity and match features, bind labels and teacher prices separately. No promotion.

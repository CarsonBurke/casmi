---
idea: conditional-ion-lattice
title: Infer elemental composition through calibration-aware product and complementary-loss evidence
status: open
since: 2026-12-12
pitch: Score every candidate root by its ability to explain linked measured product and loss ions under shared uncertainty in the carrier, isotope, instrument shifts and background.
topics: formula-adduct, retrieval-recall, forward-model
---

# Infer elemental composition through calibration-aware product and complementary-loss evidence

## Claim

Each acquisition observes many noisy differences from a common constrained elemental inventory. A plausible carrier and isotope choice must explain the precursor, assigned daughter ion compositions, their complementary losses, their changes across energies and repeated assignments under other carriers. Resolve the products and complementary losses jointly under count conservation, with shared uncertainty in mass calibration and isolation. Distinguish an informative family of co-occurring assignments from accidental coverage by a dense elemental lattice by integrating over background, decoys and missing families. Preserve posterior uncertainty on every root, including unlisted roots. Expose the ion-level explanations and rejected alternatives to structural inference and generation. A chemically inconsistent interpretation of one precursor or adduct can then be revised from the rest of the data, including monomer products from multimer acquisitions.

## Attempts

### 2026-12-12: Conserved ion and loss likelihood for raw inventory search

[Composition evidence](../experiments/2026-12-12_discovery_composition-evidence.md) tests measured physical root ranking conditional on catalogue coverage.

Failure locus: pending

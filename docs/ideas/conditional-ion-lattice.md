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

### 2026-12-12: Conserved products improve composition and whole-pool rank

[39003/04](../experiments/2026-12-12_discovery_composition-evidence.md) improved mean reciprocal rank at the full physical inventory by .01278 on the history mixture and .01120 on upstream. Product evidence alone exceeded the primary fit with added elemental priors. Complementary isotope conservation and relative ppm shifts survived. The kernel uses the dominant assignment for product incidence and averages over measured spectra, with one response per peak. Joint path inference, generation and mechanisms for chemically unsupported or missing inventory remain untested.

Failure locus: none

### 2026-12-12: Distinguish true extra atoms from accidental support

[Composition anatomy](../experiments/2026-12-12_discovery_composition-anatomy.md) measures atom sets, atom inventories, lattice size and physical measure errors on the frozen product decisions.

Failure locus: pending

### 2026-12-12: Physical opportunity explains much of density

[39098–39102](../experiments/2026-12-12_discovery_composition-anatomy.md) found no wrong product lead with all truth atoms plus extras, and little evidence for excess lattice density beyond native opportunity. Excess heavy atom count and substitutions within .0014 Da were common. A stronger reading should account for a common calibration shift across products and carrier interpretations. The remaining within-formula ranking loss is much larger than disagreement between retained formulas.

Failure locus: none

### 2026-12-12: Carrier decomposition at the structural input

[Composition fallback](../experiments/2026-12-12_discovery_composition-fallback.md) tests physical charge-preserving loss and partition loss hypotheses under true dimer and multiple-charge parent masses on otherwise unreadable acquisitions.

Failure locus: pending

### 2026-12-12: Single-model structural recovery of unsupported owners

[39233](../experiments/2026-12-12_discovery_composition-fallback.md) offered 8/8 dimer answers. Only 2/8 reached the first 128 after a charge partition changed the loss reference, and one reached first. Four double-charge-only structures were absent from the physical inventory. There are no dimer-only visible unlabelled queries in the 400. The unchanged model has no training exposure to the relation between a cluster and its dissociated products.

Failure locus: inputs

### 2026-12-12: Held family product evidence before structural learning

[Products crossfit](../experiments/2026-12-12_discovery_products-crossfit.md) refits conserved product evidence on exact family complements, including future extended physical root menus at inference.

Failure locus: pending

### 2026-12-12: Complete excluded-family readout

[39719](../experiments/2026-12-12_discovery_products-crossfit.md) released 42,592,158 observed root prices from four independent held-family likelihoods, including all carrier and isotope alternatives in 39409. Conditional declared-root OOF NLL .21469 against .76456 mass and inventory alone. Every one of the 5,481,391 held declarations and 1,233,537 pilot coordinates matched exactly. The transfer question for the full physical structure loss remains separate.

Failure locus: none

### 2026-12-12: How much ion-path identity survives ideal calibration?

[Physical isotope paths](../experiments/2026-12-12_discovery_path-isotope.md) compare ambiguity of real K1/K2 isotope, H-transfer and carrier explanations under ideal product and precursor calibration, then recover displaced support from the alternative measured channels.

Failure locus: pending

### 2026-12-12: Conditional isotope and mass resolution on the actual TRAIN path support

[39838](../experiments/2026-12-12_discovery_path-isotope.md) found that exact composition and isotope count still leave .18182 path-selection error on matched candidate-peaks under uniform physical paths. Resolving the heavy split recovers .03382 on heavy parents and .000031 over all peaks. In the current 9,075,427 offers only 4,814 admit another measured precursor channel. An optimistic coherent carrier change gains 8,830 supported candidate-peaks of 445.8 million. These findings are about single-peak ambiguity after the measured retrieval rule. They leave open cross-peak routing, exposure versus accidental matches and alternate support in earlier retrieval.

Failure locus: inputs

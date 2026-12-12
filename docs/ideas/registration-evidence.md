---
idea: registration-evidence
title: Distinguish persistent, independently registered chemistry from repeated naming
status: open
since: 2026-12-12
pitch: Reconstruct evidence of a physical sample from independent registrations, systematic versus ordinary names, standardized identifiers and corroborating product catalogues across stereochemical variants.
topics: catalogue-prior, popularity, prior-shift
---

# Distinguish persistent, independently registered chemistry from repeated naming

## Claim

The same number of public names can describe a virtual structure repeated across enumerated libraries, a synthesized intermediate, a conventional assay standard and an isolated natural product. Estimate the chance a physical sample existed by distinguishing independent acts of registration, common naming, quality standardization and non-spectral catalogue publication across stereochemical forms. These acts encode different evidence and have different selection biases. Condition on the evidence the incumbent already sees. A raw count need not track how independently suppliers and regulators endorsed one molecular identity.

## Attempts

### 2026-12-12: Reconstruct evidence across PubChem stereochemical forms

[Source selection](../experiments/2026-12-12_discovery_source-selection.md) uses check-digit-valid registry numbers, word-form aliases, regulated identifiers and whitelisted catalogue sources. Compare the incremental evidence after counts, independent of the downstream benchmark outcomes.

Failure locus: pending

### 2026-12-12: Registration shape and supplier transfer

[41312/27/33/39–42](../experiments/2026-12-12_discovery_source-selection.md) registered aliases and word structure improved FIT conditional log loss .0310 over controls. v13 RR changed −.00073/+.00046/−.00088 on W1/H1/NP500. Prospective raw retained DB log loss improved .00912, RR +.00111 external.

Failure locus: inputs. The additional evidence changes calibration without resolving close leading isomers across panels. A valid numeric alias says little about the physical sample, and the filtered alias file has no record of which source supplied each name.

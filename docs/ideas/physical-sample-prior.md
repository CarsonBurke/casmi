---
idea: physical-sample-prior
title: A label needs a physical sample
status: open
since: 2026-11-10
pitch: every hidden truth is a physical sample someone held, so standard vendors and isolators are a prior popularity only approximates
topics: catalogue-prior
---

# A label needs a physical sample

## Claim

Every test truth was confirmed by someone holding the compound. The truths are standards that can be bought, or
compounds the host isolated. PubChem records who deposited each structure, so the vendors of natural-product
standards (ChemFaces, BioCrick, Biopurify, TargetMol, MCE, Selleck, Cayman, TimTec, AnalytiCon, PhytoLab,
Extrasynthese, ChromaDex, NPDepo) and the isolating collections are a selection prior on the truths. Popularity
counts only approximate it.

That matters most where popularity fails. The hidden NP truths are less famous than np-ex's (board prior-only .121,
against np-ex's near-perfect literature order), so popularity cannot be what orders them. Vendor stocking is the
selection mechanism, and literature counts are only its shadow. A prior read from who holds the compound ranks an
obscure stocked standard above an equally obscure structure that nobody has ever made, which is exactly where the
spectrum leaves same-formula rivals tied.

Sources that deposit because spectra exist (MassBank, MoNA, GNPS, HMDB, NIST, Golm, mzCloud, MetaboLights,
NORMAN, spectral databases) are a leak, not this prior.

## First test

Depositor categories of evaluation truths against their rivals, inside literature bins (0, 1-10, 11-100, > 100) so
popularity is held fixed, on a panel whose truths are genuinely low-literature and not drawn from a vendor plate.

- Unparks a ranker feature and a board probe if: the truth-over-rival rate of any NP-standard vendor deposit at
  literature 0-10 is >= 1.5, and a conditional logit with depositor indicators gains >= +.01 RR@25 (CI above 0)
  over the popularity control.

Merged here: `vendor-depositor-prior` (the same idea, filed again on 2026-11-23 as F1).

## Attempts

### 2026-11-20: rethink depositor read

[Record](../experiments/2026-11-20_legacy_rethink-frame-label-audit-dedupe-salts-depositors-rank-shape.md). np-ex at
literature 0-10 shows no enrichment, but those rows are alternate drawings of famous molecules, so a low-popularity
NP selection prior is untested, not refuted. NP-standard vendors are 2-3x at literature 0-100 (n 82).

Failure locus: data

### 2026-11-23: F1 depositor falsifier, withdrawn on red team before running

[Record](../experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md). The design read depositors per
ik14 on the pub and np pools against a popularity-controlled conditional logit. The red team found the read cannot
decide the idea on these panels. The pub libraries are vendor plates (Selleck, Prestwick, MCE, NIH-NP, MSnLib), so a
vendor deposit marks "measured from this plate". np-ex has no genuine low-literature truths: at literature 0-10, MCE
truth .03 against rival .03 (n 65, alternate drawings of famous molecules); at 11-100, .88 against .39; at 101-1000,
.91 against .76, which is leftover popularity. The COCONUT collections were already at 1.03x (2026-11-18
organism-and-collection). 60% of np-ex is family-linked, and the MDE is about +-.047 at n 113.

That is a statement about the panels, not the prior: no measurement was made. The idea needs a panel with obscure,
non-plate truths (the hidden board is one; see the D1 `rows_lowlit_np` probe in `famous-truth-selection-prior`).

Failure locus: data

### 2026-12-12: Applicant-independent evidence and non-spectral deposits

[Source selection](../experiments/2026-12-12_discovery_source-selection.md) separates registration and word-form features from allowlisted suppliers and excludes recognized source plates. Performance by collection remains descriptive, with an additional family-isolated FIT test.

Failure locus: pending

### 2026-12-12: Opposite supplier effects under real isomer competition

[41339–42](../experiments/2026-12-12_discovery_source-selection.md) full FIT supplier-aware odds change v13 W1 −.00991, H1 +.03381, NP500 −.01531, all three simultaneous intervals exclude zero. Doubling odds on ChemFaces, BioCrick or TargetMol presence alone gives +.00118, +.01160 and −.00082, plus prospective Duplex +.00316 [.00007,.00626]. Both prospective Enveda cells unchanged by the three-supplier cue.

Failure locus: data. The enrichment on analytical standards does not bound acquisition effects for natural isolates. Even the three-supplier cue's small prospective gain comes from other sources. Public registrations do not identify who actually held a sample.

# Spectraverse: a curated, harmonized public MS/MS library

| | |
|---|---|
| Authors, venue, year | Gupta, Qiang, Chung, Herbst, Skinnider (Princeton); Anal. Chem. 2026, 98, 3934-3943, published 26 Jan 2026; CC BY |
| Links | DOI 10.1021/acs.analchem.5c06256; PMC12903054; data Zenodo 10.5281/zenodo.17870921 (v1.0.1); code https://github.com/skinniderlab/spectraverse-analysis |
| Full text | [full/spectraverse.md](full/spectraverse.md) (main text + Supporting Information, PDF edition from the PMC OA bucket) |
| Task | dataset / library curation (no model) |
| Input → output | 1,672,217 public MS/MS spectra from 21 sources → 488,630 curated spectra of 44,237 standardized molecules |

## Claim in one paragraph

Public MS/MS libraries are fragmented, inconsistently annotated and full of duplicates. Spectraverse pools 21 open
sources (GNPS, MSnLib, MS-DIAL, MoNA, RIKEN, MassBank, HMDB, FooDB and 13 literature libraries). It harmonizes
metadata, standardizes structures, filters bad spectra and removes near-duplicates (same compound, cosine > 0.99).
The result is 488,630 spectra of 44,237 molecules in both polarities over 9 adducts. Against MassSpecGym (231,104
spectra, of which 77,774 are near-duplicates; 28,929 molecules) and NPLIB1, it is larger and more diverse. In a library
search of 29.1M human-blood spectra it annotates the most spectra at any cosine threshold (Fig. 4). The paper trains no
models.

## Method

Curation pipeline (Sec. 2, Supp. Fig. S1-S3):

1. Metadata standardization by hand plus GNPS API lookups. 19,574 spectra (2,090 compounds) curated manually.
2. Drop zero-intensity peaks and peaks with m/z outside 10-1000.
3. matchms 0.27.0, pass 1: harmonize, derive and repair metadata; normalize intensities to the base peak.
4. Drop spectra with uniform intensities, precursor > 1000, or no SMILES.
5. RDKit standardization: sanitize, cleanup, FragmentParent (largest fragment), strip stereochemistry, canonical
   tautomer, neutralize (with fixes for sulfoxides and phosphoryls). Zwitterion records are duplicated so both forms
   resolve.
6. Keep 9 adducts: [M+H]+, [M+Na]+, [M+K]+, [M+NH4]+, [M]+, [M-H]-, [M+Cl]-, [M+FA-H]-, [M+Hac-H]-. Neutral-loss
   "adducts" (for example [M-H2O+H]+) are removed.
7. Drop low-resolution spectra (m/z with ≤ 2 decimals), spectra whose fragments are all above the precursor, and
   single-fragment spectra whose fragment is within ±1.6 of the precursor.
8. matchms pass 2: parent mass within 0.1 Da of the SMILES mass; adduct consistent with precursor m/z (0.1 Da) and
   ion mode.
9. Precursor error ≤ 10 ppm. Triple-quadrupole spectra removed.
10. Near-duplicates: within the same InChIKey14 and polarity, any pair with cosine > 0.99 keeps only the spectrum
    with more peaks.
11. Peak filtering: relative intensity floor 0.1% of base peak; keep the top 4,096 peaks.
12. Collision energy: up to three CE fields stored in eV and NCE (ramped: min/max; stepped: min/mid/max). NCE is
    converted by CE(eV) = m × NCE / 500, with m the precursor m/z.

Tuning of the processing choices (Supp. Fig. S3): candidate centroiding, electronic-noise removal and top-n peak
filtering were evaluated by the AUROC of cosine for separating same-compound from different-compound spectrum pairs
at matched precursor (10 ppm). Centroiding and denoising slightly lowered the AUROC, which is about 0.748, so neither
was applied. The top-n effect saturates by n = 4096.

## Data

Retained spectra by source (Supp. Fig. S1a):

| Source | Spectra |
|---|---|
| GNPS | 171,212 |
| MSnLib | 96,656 |
| MS-DIAL | 95,411 |
| MoNA | 47,555 |
| RIKEN | 36,110 |
| MassBank | 31,527 |
| HMDB | 3,238 |
| FooDB | 1,783 |
| Literature libraries | Zheng 1,575; Su 883; Phapale 602; MiMeDB 586; Artyukhin 373; Olivier-Jimenez 342; Li 306; Liu 232; Narayanaswamy 188; Wang 151; Beisken 43; Roux 20; Popov 4 |

- Totals: 488,630 spectra (Fig. 3a gives 488,797); 44,237 molecules.
- Instruments: Orbitrap 290,183; QTOF 169,380; ion trap 16,181; unspecified 13,053. timsTOF records are mapped to the
  QTOF class; there is no separate timsTOF label.
- No splits are provided.
- **NIST and proprietary data:** NIST is not named as a source. The GNPS export (matchms.mgf) likely includes
  GNPS-NIST14-MATCHES, which is allowed for us. HMDB (allowed by host ruling) is included; whether the HMDB records are
  experimental only or include predicted spectra is not stated. The MS-DIAL public aggregate mixes many sources, and
  its provenance and licensing per record are not described. FooDB and MiMeDB are included and need a licence check
  before use. The DEREPLICATOR library is explicitly excluded.

## Results

- Size and redundancy (Fig. 3):
  - MassSpecGym has 231,104 spectra, of which 77,774 are near-duplicates (153,330 unique).
  - NPLIB1 has 10,709 spectra (10,680 unique).
  - Molecules: Spectraverse 44,237; MassSpecGym 28,929; NPLIB1 8,553.
- MassSpecGym is positive mode only, with [M+H]+ and [M+Na]+ only.
- NPLIB1 spectra are merged across multiple CEs and carry many low-intensity peaks (Fig. 3e,g; Supp. Fig. S4).
- Library search of 29.1M human-blood MS/MS spectra (Fig. 4): Spectraverse annotates more spectra than any single
  source library or MassSpecGym at every cosine threshold.
- No model training or ML benchmark is reported, so no comparison with ICEBERG, GLACIER or any inverse model is
  possible.

## Limitations and caveats

- Stereochemistry is stripped, so stereoisomer spectra are merged under one structure.
- Near-duplicate removal at cosine > 0.99 is within compound and polarity only. It does not touch CE replicates, which
  are mostly below 0.99, so CE ladders survive.
- The AUROC of about 0.75 for same-versus-different compound at the same precursor shows how weak raw cosine is as an
  identity signal. That is a property of spectra plus cosine, not of the library.
- The instrument classes are coarse (timsTOF folded into QTOF) and the CE metadata is reconstructed. Some converted
  eV values rest on assumed NCE semantics.
- Provenance of aggregate sources (MS-DIAL, GNPS) is not audited per record. Overlaps across sources are handled only
  by the near-duplicate rule.

## Relevance to CASMI

- **Usability.** Most retained spectra come from sources allowed for us: GNPS (including GNPS-NIST14-MATCHES), MoNA,
  MassBank, MSnLib, RIKEN and HMDB. Before ingesting the Zenodo release whole:
  - check the MS-DIAL public library component for NIST-derived or vendor records;
  - check FooDB and MiMeDB licences.
  A safe route is to take only records whose source field is in our allowed list.
- **Instrument conditioning.** The library cannot supply a timsTOF condition, since timsTOF is folded into QTOF.
  Enveda-180 is the timsTOF source; Spectraverse adds breadth (more NP and metabolite chemistry) under other
  instruments. A forward model should keep the instrument class as a conditioning input and treat these spectra as
  related-condition data.
- **CE handling.** The rule CE(eV) = m × NCE / 500 is a useful common scale for mixing Orbitrap HCD spectra with eV
  spectra. Stepped and ramped CEs stored as min/mid/max match how we would serve stepped hidden queries as a mixture
  of per-CE predictions. NPLIB1 merged spectra are a warning: training on merged spectra as if they were single-CE
  blurs CE dependence.
- **Curation rules worth adopting** for any training corpus we build:
  - near-duplicate removal within compound at cosine > 0.99 (MassSpecGym itself is a third near-duplicates, which
    inflates the effective training size and weights some molecules heavily);
  - a 10 ppm precursor check against the structure;
  - removal of neutral-loss pseudo-adducts.
- **Intensity.** The 0.1% relative floor here differs from the about 1% floor we measured in the Enveda-180 release.
  A forward model trained on both should be told which floor applies, or should be scored only above the stricter
  floor.
- **Evidence about similarity.** Cosine separates same from different compounds at matched precursor with AUROC only
  about 0.75. That is consistent with our finding that many serving rivals cannot be separated by spectral similarity
  alone. It also argues against cosine-based analog scoring as a strong standalone feature (inference).

# Enveda-180: an open timsTOF MS/MS, ion-mobility and retention-time library of 184k drug-like compounds

| | |
|---|---|
| Authors, venue, year | Krettler, Kind, DeBloois, et al., Healey (Enveda Biosciences); ChemRxiv preprint v1, 4 June 2026 (latest version at fetch), CC BY 4.0 |
| Links | DOI 10.26434/chemrxiv.15004319/v1; data as cited in the paper: Zenodo 10.5281/zenodo.20436851 (we use record 21346580, see Data); GitHub README fetched with the paper; raw files on MassIVE "pending" |
| Full text | [full/enveda-180.md](full/enveda-180.md) (main text + Supporting Information, PDF edition) |
| Task | reference spectral library / dataset (no model) |
| Input → output | 184,330 Enamine compounds → 1,158,293 curated MS/MS spectra at 20/40/60 eV in both polarities, with CCS (1/K0) and RT |

## Claim in one paragraph

The authors acquire LC-PASEF MS/MS on Bruker timsTOF instruments for the Enamine HLL-200 hit-locator library. Each
precursor is fragmented at three collision energies (20, 40 and 60 eV) in both polarities. Compounds are pooled 40 per
well, and the pools are designed to avoid isobaric overlap. After SIRIUS-based QC they release 1,158,293 spectra of
184,330 compounds (22,269 formulas, about 8 isomers per formula) over 14 adduct types. 96.3% of the spectra carry a
trapped-ion-mobility CCS, and every spectrum has an RT on one fixed C18 gradient. The pitch is scale (the
largest open experimental MS/MS library per Supp. Table 1), multi-CE coverage on one instrument family, and orthogonal
RT/CCS dimensions: 48.3% of random isomer pairs are unresolved by RT or CCS alone, but 94.5% are resolved by both. The
paper trains no models and runs no benchmarks.

## Method

### Source compounds and pooling (Sec. 2.1)

- Enamine HLL-200: 200,000 compounds, 10 mM in DMSO, plated with an Echo 655 acoustic handler.
- 13 campaigns × 384-well plates × 40 compounds per pool. Pools are designed so members do not share a nominal
  precursor or isobaric window. About 5,000 pools and about 10,000 LC-MS files.
- The compounds are drug-like, from combinatorial screening-library chemistry. They are not natural products (Supp.
  Text 1 physchem; TMAP figure).

### Acquisition (Sec. 2.2)

- Instruments: Bruker timsTOF Pro2 and timsTOF HT, timsControl 6.0.0.5. Positive and negative ESI (HESI source,
  300 °C, capillary 4500 V).
- MS1 range m/z 20-1300; quadrupole low-mass cutoff m/z 20. Mobility range 1/K0 0.3-1.45 V·s/cm².
- PASEF DDA. A modified vendor Python plugin duplicates each MS/MS frame across three CEs, 20, 40 and 60 eV, for
  the same precursor set. So per precursor there are up to three separate MS/MS events, one per CE. CE is not ramped
  with mobility within one event as far as the text states.
- LC: Waters ACQUITY H-Class; BEH C18 2.1 × 50 mm, 1.7 µm; water/ACN with 0.1% formic acid; 5-95% ACN over 5.5 min,
  7 min run; 0.5 mL/min; 5 µL injection.
- QC: methanol blank every 12 injections; a Waters QC standard per batch. Runs failing mass accuracy or with
  uncorrectable RT shift are excluded.
- **Not reported:** precursor isolation width, TOF resolution, the MS/MS intensity threshold or noise filter, and
  the per-CE accumulation time.

### Processing (Sec. 2.3)

- A Prefect pipeline on Azure. Targeted extraction of the expected 14 adducts (Supp. Table 3) at ±5 ppm:
  - positive: [M+H]+, [M+Na]+, [M+NH4]+, [M+K]+, [2M+H]+, [2M+Na]+;
  - negative: [M-H]-, [M+Cl]-, [M+Br]-, [M+FA-H]-, [M+Hac-H]-, [2M-H]-, [2M-H+FA]-, [2M-H+Hac]-.
- An RT envelope is set per adduct. MS/MS events are merged across micro-scans, and the TOF signal is centroided by
  intensity-weighted averaging.
- Per event, the mobilogram gives a 1/K0 centroid, converted to CCS. Overlapping isolation windows are grouped into
  mobility "species", and the most intense species provides the primary CCS.
- SIRIUS runs in explain mode (known formula) and predict mode. Spectra are retained if all of these hold:
  - SIRIUS score > 3.5;
  - explained intensity > 30%;
  - ≥ 3 peaks;
  - base peak intensity > 1,000;
  - precursor error < 20 ppm.
  The pipeline also checks normalized spectral entropy, precursor-to-fragment intensity ratio and RDKit round-trip
  InChIKey consistency.

## Data

### Released library (Sec. 3, Supp. Figs S3-S7)

- 1,158,293 spectra; 184,330 compounds; 183,476 unique InChIKey14 (the rest are stereoisomers); 22,269 formulas.
- [M+H]+ and [M-H]- make up about 67% of spectra.
- 6.3 spectra per compound on average (median 6, 95th percentile 12); 99.3% of compounds have ≥ 2 spectra.
- CE ladder (Supp. Fig. S5, over 351,024 (IK14, adduct, polarity) triples):
  - the full {20, 40, 60} set in 78.3%;
  - {40, 60} only in 12.7%;
  - other patterns in 9.0%.
  - Marginal coverage: 40 eV 96.5%, 60 eV 92.2%, 20 eV 82.4%. 20 eV is missing most often. The text suggests weak
    fragmentation at low CE fails the ≥ 3 peaks / explained-intensity filters, but that is my reading.
- Mobility: 96.3% of spectra (1,115,892) have a CCS. 56.0% of these have ≥ 2 mobility species and 31.5% have ≥ 3.
  The ΔCCS between species has median 11.8 Å² (6.6%) and 95th percentile 82.5 Å² (46.7%). The authors attribute
  this to monomer/dimer, protomers, stereoisomers and conformers.
- CCS against ML-predicted CCS, median absolute relative error:
  - [M+H]+ 1.93% (n = 156,225; MAE 5.72 Å²);
  - [M-H]- 2.19% (n = 64,879);
  - [M+Na]+ 2.89% (n = 8,678).
  Against METLIN-CCS overlap, Pearson 0.8863 (Supp. S7).
- Annotation quality: the rank-1 SIRIUS tree explains a median 88.6% of intensity. 91.4% of spectra are above 70%
  and 98.1% above 50%. Median normalized entropy is 0.44.
- Isomers: 12,754 formulas have ≥ 2 isomers. Over 1,000 random isomer pairs, 48.3% are unresolvable by RT (< 4 s)
  or CCS (2%) alone, and 94.5% are resolvable with both.
- Physchem (Supp. Text 1): MW median 330, clogP 2.33, TPSA 67.6, QED median 0.85, Fsp3 0.44, about one third
  halogenated. 90,445 generic scaffolds, 71.3% of them singletons.
- Supp. Table 1 compares spectrum and compound counts with open libraries (MoNA, GNPS, MassBank, MSnLib, etc.); per
  the authors, Enveda-180 is larger than any of them. The TMAP shows expansion into drug-like chemical space.

### What we measured on our local release (not in the paper)

File: data/raw/enveda180_zenodo/enveda-180-filtered.parquet (record 21346580). Sample: every 10th row of the first
400k (40,000 spectra), plus a 60k-row check of CE patterns. Scratch scripts are in
data/tmp/litspec_20261119/e180_{stats,ce}.py.

- Our file holds 1,175,202 spectra of 184,088 molecules with 33 ion labels. The paper reports 1,158,293 / 184,330
  over 14 adducts, and the GitHub README lists extra labels ([M-H2O+H]+, [M-H4O2+H]+, [M-H2O-H]-, [M]+). The release
  differs from the paper's numbers; I did not resolve why.
- The release ships per-CE spectra and a merged spectrum per (compound, adduct). CE strings include "20", "40",
  "60" and "20,40,60". The most common group pattern is {20, 20+40+60, 40, 60} (7,974 of 18,293 groups), and merged
  rows are about 27% of the sample. Negative-mode CEs are written as negative numbers.
- Peaks per spectrum (5/25/50/75/95th percentiles): 4 / 8 / 14 / 25 / 58.
- Intensities are integer counts: median spectrum minimum 2,661, median maximum 205,113. Relative to the base peak,
  the 1st percentile of peak intensity is 0.0102, and the max/min ratio has median 89 and 95th percentile 99. So the
  release cuts peaks below about 1% of base peak; the field is labelled noise-floor filtered. The paper does not state
  this threshold.
- Minimum m/z gap within a spectrum: 1st percentile 0.0019, 5th percentile 0.0028.
- SIRIUS fragment error: median absolute 3.5 ppm (95th percentile 7.6). Explained intensity median 0.89; entropy
  median 0.44 (matches the paper).
- Metadata: instrument "Bruker timsTOF Pro 2", instrument_type "Q-TOF".
- One unexplained value: the 5th percentile of precursor_ppm is -5,978. This is probably loss-type labels whose
  precursor is computed differently; not investigated.

### Licensing and sources

- Source compounds are commercial (Enamine); the spectra are Enveda's own acquisitions. No NIST or vendor library
  spectra are involved. CC BY 4.0 (the data statement has the typo "CS BY 4.0").
- docs/history/external_data_sources.md records record 21346580 as host-approved and used opt-in as a reference
  source. We use only the 3,717 molecules / 14,341 spectra whose InChIKey14 is absent from the competition file
  (library_build --enveda180 adds 13,911 spectra of 3,706 structures). 9,082 of those spectra repeat a corpus
  spectrum of another structure. Nothing in the paper contradicts that record. The Zenodo DOI the paper cites
  (20436851) differs from ours (21346580), probably an earlier version or the unfiltered record; not checked.

## Results

There are no models, splits or benchmarks, and no cross-instrument spectral comparison (for example timsTOF versus
Orbitrap cosine for shared compounds). The quantitative results are the coverage and QC statistics listed under Data.
Claims about how its spectra differ from other libraries are limited to scale, chemical space (TMAP) and the CCS/RT
dimensions.

## Limitations and caveats

Author concessions:
- Pooling 40 compounds per well risks chimeric spectra, mitigated by the isobaric-avoiding design and SIRIUS
  explained-intensity filters.
- No technical replicates.
- CCS comes from calibrated TIMS, not drift-tube (DTIMS) primary measurement.
- Transfer to natural-product space is open, since the library is drug-like.

My doubts:
- Isolation width, resolution and the MS/MS noise threshold are not reported. The 1% relative floor is visible only in
  the release.
- The QC filters select spectra that SIRIUS explains well (explained intensity > 30%; in practice median 89%) and
  that have ≥ 3 peaks. That biases the library toward spectra explainable by combinatorial fragmentation, and drops
  low-CE spectra with few fragments.
- Released counts, adduct label sets and the DOI do not match the paper. A reader cannot reproduce the paper's tables
  from the released file without reconciling these.
- About half of spectra have multiple mobility species. The paper uses the primary species for CCS. Whether MS/MS of
  co-mobile isomers or dimers is mixed into one spectrum is not quantified.

## Relevance to CASMI

The hidden test instrument is this acquisition condition. Per docs/diagrams.md and history/lead-2026-11-12.md, the
hidden set is about 400 queries on timsTOF at 20/40/60 eV plus stepped, 79% [M+H]+, about 3 spectra per molecule, and
precursor m/z 247-440 (median 329), a narrower range than Enveda-180's. What follows is inference unless marked as
measured.

- **Instrument conditioning.** Enveda-180 is the only large open corpus acquired on the target instrument with the
  target CE ladder. A forward model trained mostly on MassSpecGym/GNPS (Orbitrap HCD plus mixed QTOF) learns another
  CE scale and other intensity statistics. Spectraverse, for example, folds timsTOF into a generic "qtof" class. So an
  instrument token that separates "timsTOF, Enveda pipeline" from generic QTOF and Orbitrap, trained with Enveda-180
  included, is the direct way to serve the hidden condition. We cannot measure from this paper how large the
  instrument shift is; the paper has no cross-instrument comparison. Our own corpus could measure it for compounds
  shared between Enveda-180 and MassSpecGym.
- **Multi-CE modelling.** The library has separate spectra at 20, 40 and 60 eV for 78% of (compound, adduct) groups,
  plus a merged spectrum. Our records show the 20 versus 60 eV cosine for one molecule is .01-.23, and the stepped
  spectrum is close to the sum (.94-.99). So:
  - a forward model should emit per-CE intensities and serve stepped queries as a (weighted) sum of the per-CE
    predictions, not as a separate condition;
  - the training loss should use every CE of a molecule jointly, since the CEs are three nearly independent views.
  A scorer that reads only the first CE discards most of this. That matches the brief's "first CE, about 68% of
  sqrt-intensity weight" finding.
  - Caveat: 20 eV is missing for 17.6% of groups. It is missing exactly where the molecule fragments poorly, so
    missingness is informative. A model should not treat it as missing at random.
- **Intensity modelling.** Measured on the release: peaks below about 1% of base peak are removed, counts are integers
  (median base about 2×10^5), and a median spectrum has 14 peaks. This floor is a property of the released table
  only. The visible e180 rehearsal placeholder (`test.parquet`, 1,213 scans, not the hidden rerun) does not share it
  (checked 2026-11-19, `data/tmp/toys_20261119/astra/challenge_blockers/floor.json`): 92.6% of 400,707 positive peaks
  lie below 1% of base, 391 of 400 molecules have such peaks, the median scan minimum is about .006% of base, and the
  median scan has 230 peaks. The threshold therefore depends on the pipeline or release product within Enveda data.
  For the hidden set neither "floored" nor "low peaks retained" is established, so a forward model must hold under
  both: estimate a per-scan detection curve (replicate persistence, matched ions, local censoring) rather than
  assume a floor. Whether the
  sub-1% peaks carry structural signal is unmeasured.
  The SIRIUS filters (explained intensity median 0.89) describe the curated release, not the hidden spectra. With a
  median of 230 peaks and most of them far below 1% of base, the visible rehearsal spectra are not shown to be
  equally clean; how much of their low-intensity tail is explainable fragments vs noise or co-isolated ions is unmeasured.
- **Mobility and RT.** The hidden-set inputs we have do not include CCS or RT (docs/inputs.md lists spectrum, CE,
  precursor and adduct). So the CCS/RT results here do not give us features. They do say that MS/MS alone leaves
  isomers ambiguous often enough that orthogonal dimensions matter, which agrees with our view that near-isomers need
  a prior.
- **Chemical domain.** Enveda-180 is drug-like Enamine chemistry (halogenated, amide-rich, QED 0.85). The hidden set is
  natural products. Training on it teaches the instrument and CE response, but gives few NP-like scaffolds. Extrapolation:
  fragment-level physics (bond-cleavage propensities per CE) transfers better than scaffold-level priors, so it is more
  useful to a fragment-based forward model than to an inverse retrieval model that memorises scaffolds.
- **Usability.** Allowed: CC BY 4.0, host-approved, no NIST. Correction (lead, 2026-11-19): the competition
  training file already contains the Enveda-180 acquisitions (816,362 timsTOF training spectra, all labelled
  enveda-180; audit_20261119/scorers.md V1), and forward-v2, F and the inverse model train on them as the `e180`
  pool. The Zenodo release adds only the 3,717 molecules / 14,341 spectra the competition file lacks, used opt-in as
  reference rows. So the timsTOF condition is not an unused lever; what the paper adds is the acquisition facts
  (20/40/60 eV ladder, a ~1% base-peak floor in the release that the visible rehearsal spectra do not share,
  40-compound non-isobaric pools) that bear on how F
  conditions on CE and on a detection (missing-ion) term. The 9,082 Zenodo spectra that duplicate another
  structure's corpus spectrum and the pool-chimera risk still need a check (SIRIUS explained-intensity threshold
  plus our own cross-structure duplicate test) before the extra rows are used for training.

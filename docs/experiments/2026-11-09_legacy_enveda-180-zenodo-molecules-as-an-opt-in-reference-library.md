---
date: 2026-11-09
line: legacy
arm: enveda-180-zenodo-molecules-as-an-opt-in-reference-library
status: legacy
result: Enveda-180 Zenodo ingestion (opt-in, nothing scored): 13,911 spectra of 3,706 new structures kept; 9,082 repeat a corpus spectrum of a different structure (cos>=.9), 13 of 2,750 queries affected; ranking effect not measured
topics: data-sources, library-matching
moved_from: ABLATIONS.md line 9610 at b2b89c7b
---
## 2026-11-09: Enveda-180 Zenodo molecules as an opt-in reference-library source (ingestion only; nothing rebuilt or scored)

Code: `casmi.data.enveda180` (reader), `casmi.data.library_build --enveda180` (opt-in; the default build and `data/library` are unchanged), lib `enveda-180_ext` aliased to the `enveda-180` conditioning row. Scripts: `data/tmp/lead_20261109/zenodo_ingest/{survey,evidence,dryrun,mirrors}.py` (jobs 19268, 19279; the dry run of both sources took 72 s, 3.9 GB peak RSS, and wrote no library).

- Read: the 14,341 spectra of the 3,717 molecules whose InChIKey14 competition train lacks. `normalized_smiles` (RDKit Normalizer, stereo removed, canonical) reproduces train's spelling on 181,176 of 181,176 (release SMILES, train SMILES) pairs of shared molecules.
- Kept by the library filters: 13,911 spectra, 3,706 new structures (positive 12,993, negative 918; all high-res, precursor error p99 5.1 ppm, max 6.6). Dropped: 394 dimer spectra ([2M+Na]+ 235, [2M+H]+ 106, [2M-H]- 51, [2M+Hac-H]- 2) and 36 duplicates. MassBank's 3,082 rows and 146 structures keep their spec ids, mol ids and order; the Enveda rows follow them.
- Adducts: every single-molecule label is kept. 8,207 kept spectra are in the corpus adduct vocabulary ([M-H2O+H]+ 2,820, [M+H]+ 1,376, [M-NH3+H]+ 1,115, [M-H4O2+H]+ 921, [M+NH4]+ 874, [M-H2O-H]- 561, [M-H]- 221, [M+Na]+ 156, ...); 5,704 are not (adduct id -1: [M-CH3OH+H]+ 700, [M-H2+H]+ 664, [M+H2+H]+ 631, [M+O+H]+ 538, [M+2H2+H]+ 466, ...). Only 791 of the 3,706 structures have an intact-molecule ion ([M+H]+, [M-H]-, Na, NH4, K, Cl, formate, acetate).
- Integrity: 0 of the new metric keys occur among corpus structures, MassBank-added structures, or the queries and held-out structures of the 11 `data/splits*` sets; 0 added rows land on a corpus mol id. A release structure that did share a corpus key would take the corpus mol id and be withheld with it (unit-tested).
- **Not expected: 9,082 of the 13,911 kept spectra (2,628 of 3,706 structures) repeat a corpus spectrum of a different structure** (same mode, precursor within 3 mDa, binned cosine >= .9; >= .95: 6,315). The partner is an `enveda-180` train row in 12,460 of 12,556 matching pairs, usually its [M+H]+ against the release's [M-H2O+H]+ (2,074), [M+NH4]+ (818), [M-H4O2+H]+ (761), [M+H2+H]+ (515). The two files assign one ion to two structures. 13 of the 2,750 `data/splits` queries hold such a spectrum, so with the source on, library search has an unwithheld near-identical row under a structure that is not the truth, in evaluation and at serving alike. 1,078 structures (3,749 spectra) have no repeat; 198 of those have an intact-molecule ion.
- Shared molecules (180,371), not ingested: 78,439 release spectra sit in (molecule, ion, CE) cells train lacks, about 66k of them in ion types train never uses; 71,028 train enveda-180 spectra sit in cells the filtered release lacks, and 2,618 train enveda-180 molecules are absent from it. The filtered release has a median 14 peaks per spectrum against train's 138.
- Not measured: any ranking effect (library search, analogs, `in_library`, candidate pools), which assignment of a repeated ion is right, the unfiltered release (not downloaded).


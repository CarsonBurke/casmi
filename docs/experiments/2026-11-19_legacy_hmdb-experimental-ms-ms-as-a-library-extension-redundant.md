---
date: 2026-11-19
line: legacy
arm: hmdb-experimental-ms-ms-as-a-library-extension-redundant
status: legacy
result: HMDB MS/MS is redundant: 65,030 records -> 243 admissible new spectra on 113 structures (112 already referenced), one new first reference; generation deleted, not adopted
topics: data-sources, library-matching
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11176 at b2b89c7b
---
### HMDB experimental MS/MS as a library extension: redundant with the library (2026-11-19, agent basin; `data/tmp/hmdb_20261119/` `coverage.json`, `ceiling.json`, `usage.json`)

Question: what HMDB's experimental MS/MS (HMDB 5.0, 65,030 records; allowed since the Oct 17 clarification) adds to
reference coverage (L_cov). Build: `casmi.data.hmdb` + `library_build --hmdb` -> `data/library_hmdb/` (library/ row for
row, then the additions; deleted after measurement, see below). Provenance traced per record to the record HMDB copied (MassBank catalog by accession,
MoNA LC-MS/MS export by DB#). Records 65,030 -> admissible 22,575; refused: NIST 6,516 (CannabisDB "spectra from
NIST14"), vendor 721 (Bruker-Sumner MetaboBASE, bruker.com, iTree), untraced 23,976 (no source id; none of these has
a precursor m/z or ion type), unlicensed 9,112 (MoNA records without a license comment), ion type differs from the
copied record 1,788 (1,650 MassBank positive records HMDB files as [M-H]-), label differs 5, no precursor 337,
predicted 0. Through the library filters: 243 new spectra (hmdb-mona_ext 130, hmdb-massbank_ext 113; positive 190,
negative 53; QTOF 142, QFT 96, ITFT 5; [M+H]+ 190, [M-H]- 53; all high-res) on 113 structures, 112 of which already
had references. First reference: 1 structure (NP-database and PubChem member; in decide's B eligible set of 431,864,
not among its 4,000 draws).
Ceiling, independent of the filters (`ceiling.json`): HMDB's records cover 3,598 metric keys; 53 lack a library
reference, 30 of them only through NIST-derived CannabisDB records, 22 only through untraced records without a
precursor, 1 admitted. No license or relabelling rule is costing coverage. Reading: HMDB's experimental spectra are
re-deposits of MoNA/MassBank/GNPS, which the corpus and massbank_ext already hold; HMDB does not move L_cov. The
generation was not adopted and was deleted (coordinator, 2026-11-19: one structure does not justify a parallel
generation); the reader and `--hmdb` stay, so a later HMDB release can be measured the same way. Costs: build 336 CPU-s, 122 s wall, anon peak 2.5 GiB (predicted
~600 CPU-s, 3-4 GiB; 195 CPU-s of it in the RDKit structure pool, which recomputes SMILES the metric-key cache holds); coverage 56 CPU-s;
ceiling 75 CPU-s. Open defect, not fixed: the 195 CPU-s of RDKit in `corpus.build_structures` recompute metric keys
the cache already holds and recur on every `library_build` run (`docs/data.md`, `library_hmdb/` row).


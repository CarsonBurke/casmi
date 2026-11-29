---
date: 2026-11-29
line: absent-coverage
arm: local-catalogues
status: completed
result: "Copy-closed V4 exact catalogue increment 0/467 timsTOF (95% Wilson 0–0.82%) and 38/941 QTOF (2.96–5.49%), 36 from MassSpecGym. QTOF transfer prices at +.0036–.0049 with RR .45. +.01 gate fails on both panels."
topics: data-sources, c3-absent-truth, instrument-shift, metric-key, retrieval-recall
code: scripts/absent_coverage/audit.py
runs: 30437, 30439, 30441
scratch: data/tmp/absent_coverage_20261129
---

## 2026-11-29 · Prediction before membership read

Predict 0–5% incremental exact-key reach over the active catalogue on copy-closed timsTOF PubChem absences, and 5–15% on QTOF absences. Predict the four staged external catalogues add at most two percentage points on timsTOF, because almost all of their standard keys already exist in the primary database. Expect MassSpecGym metadata to lead the QTOF increment, with shared public-library provenance inflating its transport to the board. The +.01 gate requires 8.23–11.11% newly reachable keys at in-list RR .45 and absent mass .27–.20, before displacement.

Reuse the frozen [W1 masking census](2026-11-29_ideate-chem_c3-membership-counterfactual.md), the [source audit](2026-11-24_iso-rag_open-source-c3.md), and the [instrument provenance check](2026-11-28_ideate-reach_msg-provenance-transfer.md). Widen those anchors with the signed V4 protected corpus. Use recorded acquisition ordinals and copy vetoes, audit family exposure, and collapse repeated scans and overlapping panels to one exact key per instrument. Keep the evaluation label source out of independent catalogue reach. Measure exact membership independently of formula availability and report the added exact-formula ordering load. H2 remains sealed.

Compute floor is one projected signed roster read, a scan of existing catalogue skeleton or key indexes, and formula-group reads. Forecast about .02–.10 CPU-h for the roster and source comparisons with warm caches, at most 2 GiB anonymous peak and 5 GiB including file cache, with zero GPU. Use bounded CPU admission for catalogue comparisons.

The signed native census is the first stage. For source membership, reuse formula annotations and cached metric keys, compute keys only for selected formula bags or skeleton-compatible drawings elsewhere, and check raw primary rows omitted by the isomer index. Budget .05–.20 CPU-h, with the minimum about .015 CPU-h for source projections, digest lookups and formula-group joins. Forecast 180 s wall, 3.5 GiB anon and 6 GiB including mapped pages. Use four CPUs and a 270 s limit.

## 2026-11-29 · The staged catalogues add zero timsTOF keys

| Instrument | V4 eligible keys | PubChem-absent keys | In primary COCONUT/LOTUS | In audited union | Outside audited union | New over primary, same formula |
|---|---:|---:|---:|---:|---:|---:|
| timsTOF | 11,557 | 467 | 0 (0–0.82%) | 0 (0–0.82%) | 467 (99.18–100%) | 0 (0–0.82%) |
| QTOF | 9,740 | 941 | 13 (0.81–2.35%) | 51 (4.15–7.06%) | 890 (92.94–95.85%) | 38 (2.96–5.49%) |

Intervals are two-sided 95% Wilson intervals with the PubChem-absent denominator. The QTOF increment is 36 MassSpecGym metadata keys and two structural catalogue keys, one COCONUT alternate and one ChEBI key. Of the 36 MassSpecGym keys, 35 have GNPS-only acquisition provenance and one is RIKEN. Among 454 QTOF keys with a cyclic Murcko scaffold unseen in the V4 fit, 19 are new (2.70–6.44%). Among the 335 comparable timsTOF keys, zero are new (0–1.13%). The charged QTOF cases add zero, giving 38/925 on neutral QTOF (3.01–5.59%).

All 467 timsTOF absences are Enveda-180 development chemistry, with 446 distinct Murcko scaffolds and 2,080 independent acquisition roots. Collapsing further to one observation per scaffold gives 0/446 (0–0.85%). The 37 W1 timsTOF absences include 20 C3 and 17 published C2 labels. The four z_np timsTOF owners are disjoint from W1 and add to the 37 for 41 anchor keys. Both are nested in the 467. W1 alone gives 0/37 (0–9.41%). The 250 timsTOF `enveda-np-examples` owners in the eligible roster all have PubChem witnesses. All three PubChem-absent NP500 keys are QTOF, enter the broader roster, and already have exact primary-catalogue witnesses. Z_np QTOF gains 14/126, z_other QTOF 2/225, and W1 QTOF zero of eight. H1/CASMI-2022 is Orbitrap. The independent Enveda external holdout is part of H2 and stayed sealed.

The owner roster requires a corrected metric key in the signed V4 veto and neither a legacy nor a corrected alias among positive fit owners. Scans are high-resolution with at least eight peaks, in the signed acquisition veto, and outside all fitted copy roots. The replay independently recovers the fitted roots and removes 224 selected scans in conflicting or unresolved cross-label components. Deduplication is by exact key per instrument, after closure over the registered exact and processed copies. V4's signed negative-list audit also excludes protected keys. Family is the existing Murcko scaffold and describes the measured fit exposure. Acyclic and unknown families are reported separately in the receipt. The 941 QTOF keys include 122 unknown families. H2 files, reference-library label lookups for candidate reach, private spectra, and SID data play no part. [V4 manifest](../../data/tmp/omni_np_v4_20261125/corpus/manifest.json) · [Native census](../../data/tmp/absent_coverage_20261129/native.json)

The exact identity is the stereo-free, tautomer-canonical InChIKey-14 used by `casmi.metric`. Primary absence is from the staged October PubChem layer. The join screens every index row and the 226,692 exceptional primary rows by heavy skeleton before exact key comparison. A separate standard-key check found no measured alias in the 91M rows for any of the 467 timsTOF absences, and 12/941 for QTOF, all of them already exact-primary-present. PubChem draws that vanished upstream of the staged table and the live PubChem inventory are outside this claim. The independent source union is the staged public structure and spectral-label inventories listed below. Rejoining a target to the corpus or its Enveda label release would count its label as catalogue recovery. [Source receipt](../../data/tmp/absent_coverage_20261129/catalogues.json) · [Coverage receipt](../../data/tmp/absent_coverage_20261129/coverage.json)

### Serving and ordering cost

The 91,048,415-row primary DB retains one representative per standard connectivity key. COCONUT and LOTUS contribute candidates. The other four source tables annotate the prior and ranker via `curated_flags.parquet`. Those flags do not add rows to the primary DB. The current local runner also nominates COCONUT and ChEBI alternate drawings via the sidecar added in `c6eb5d9d` after the scored v7-fix. Its two QTOF exact additions are part of the 38 and zero of its candidates reach any new timsTOF key. [Structure builder](../../src/casmi/data/structure_db.py) · [Curated flags](../../src/casmi/data/curated.py) · [Variant retrieval](../../src/casmi/eval/candidates.py)

Admitted standard connectivity keys already in the 91M table are ChEBI 116,430/117,466, HMDB 192,122/192,154, LIPID MAPS 39,749/39,792 and NPAtlas 32,840/32,905. The four-table deduplicated standard-key union has 1,168 of 307,637 absent. Standard-key overlap and an exact scoring-key drawing can disagree. The controlled truth and bag census below uses scoring keys. [Frozen overlap table](../../data/tmp/iso_rag_20261124/open-source-c3-exact/catalogue-counts.parquet) · [Four-table union receipt](../../data/tmp/data_survey_20261108/db_report.json)

Each exact or formula entry is a count and Wilson 95% interval in percent. A formula hit means the source has at least one candidate with the truth formula. Added load is the mean / p95 / maximum number of distinct scoring keys added over primary same-formula candidates. The median addition is zero for every row. The union deduplicates between sources. Formula bags use normalized source formula fields and the native grouped neutral store plus keyable exceptional rows. They measure candidate load at the correct formula before ppm filters, learned nomination, or ranking.

| Source | timsTOF exact | timsTOF formula | timsTOF added | QTOF exact | QTOF formula | QTOF added |
|---|---:|---:|---:|---:|---:|---:|
| COCONUT + alternate drawings | 0 [0, 0.82] | 320 [64.17, 72.57] | .004 / 0 / 1 | 13 [0.81, 2.35] | 536 [53.78, 60.09] | .019 / 0 / 3 |
| LOTUS | 0 [0, 0.82] | 89 [15.75, 22.87] | 0 / 0 / 0 | 11 [0.65, 2.08] | 395 [38.86, 45.16] | 0 / 0 / 0 |
| ChEBI | 0 [0, 0.82] | 245 [47.93, 56.95] | .009 / 0 / 1 | 4 [0.17, 1.09] | 446 [44.22, 50.59] | .005 / 0 / 2 |
| HMDB | 0 [0, 0.82] | 119 [21.74, 29.62] | 0 / 0 / 0 | 2 [0.06, 0.77] | 245 [23.33, 28.93] | 0 / 0 / 0 |
| LIPID MAPS | 0 [0, 0.82] | 2 [0.12, 1.55] | 0 / 0 / 0 | 0 [0, 0.41] | 148 [13.54, 18.19] | .001 / 0 / 1 |
| NPAtlas | 0 [0, 0.82] | 66 [11.27, 17.59] | 0 / 0 / 0 | 0 [0, 0.41] | 274 [26.30, 32.10] | .003 / 0 / 2 |
| Four staged external tables | 0 [0, 0.82] | 254 [49.85, 58.85] | .009 / 0 / 1 | 4 [0.17, 1.09] | 472 [46.97, 53.35] | .010 / 0 / 2 |
| MassSpecGym v1/v1.5 labels | 0 [0, 0.82] | 212 [40.94, 49.93] | .011 / 0 / 1 | 39 [3.05, 5.62] | 301 [29.09, 35.04] | .058 / 0 / 3 |
| Allowed public GNPS matched labels | 0 [0, 0.82] | 8 [0.87, 3.34] | 0 / 0 / 0 | 0 [0, 0.41] | 21 [1.46, 3.39] | 0 / 0 / 0 |
| All external sources | 0 [0, 0.82] | 350 [70.82, 78.66] | .024 / 0 / 1 | 51 [4.15, 7.06] | 593 [59.89, 66.04] | .087 / 1 / 3 |

The local ChEBI sidecar, newer LIPID MAPS release, and screened HMDB and LIPID MAPS experimental labels are included in the all-source union. The four staged tables add just one new QTOF key, from ChEBI. The primary bags already supply the formula for 467/467 timsTOF (99.18–100%) and 843/941 QTOF (87.47–91.38%). Their median / p95 / maximum sizes are 3,054 / 14,633 / 29,181 and 160 / 9,339 / 32,856, respectively. All 38 incremental QTOF keys have the truth formula. [Per-owner joined evidence](../../data/tmp/absent_coverage_20261129/coverage.parquet)

### Price and prospective sources

At .45 issued RR and .20–.27 absent weight, the measured timsTOF increment prices at zero. Its Wilson upper limit prices at +.00073–.00099 under the same assumptions. Transporting even the full QTOF point estimate yields +.0036–.0049, with the most favorable Wilson endpoint +.0067 at .27 weight. The two structural additions alone price at +.00019–.00026 using the QTOF denominator. These are reach scenarios before displacement. No Forward/F0 scores were fitted or measured. The synthetic Enveda-180 stratum constrains local catalogue recovery under that distribution. It leaves the coverage of actual hidden isolates unidentified. The .01 gate has no support here.

The local assets contain one dated PubChem snapshot and no later compound-creation inventory. CID order and the previous publication-year study cannot identify when a compound was first added to PubChem. The optional post-snapshot stress is unmeasured. No new catalogue was downloaded.

| Candidate | Licence and budget | Implication |
|---|---|---|
| ChEMBL | CC BY-SA 3.0. Open for this non-commercial audit with attribution and share-alike duties. Release 36 structure-only SDF is about 0.94 GB compressed. Stream properties and prune by formula/skeleton before keys. | The smallest plausible new-source audit; the historical PubChem overlap and board reach remain unmeasured. [Licence](https://www.ebi.ac.uk/chembl/) · [Download formats](https://chembl.gitbook.io/chembl-interface-documentation/downloads) |
| SureChEMBL | Product FAQ says CC BY 4.0, while EMBL-EBI flags contributing-owner restrictions. Confirm that the chosen compounds export has the stated licence. Project only compound SMILES and mass, without patent joins. The metadata projection would be several GB at tens of millions of compounds. | Potentially eligible by file after confirmation. [FAQ](https://chembl.gitbook.io/surechembl/faq) · [Owner terms](https://www.ebi.ac.uk/licencing/) · [Compound schema](https://chembl.gitbook.io/surechembl/downloads/bulk-data) |
| ZINC22 | Public access and local research use under the provider's terms. Major portions need written permission for redistribution. Some subsets have access restrictions. At 54.9B rows, just 30 bytes per uncompressed row would be 1.65 TB. | Only a cleared public 2D subset with selective retrieval merits pricing. Catalogue membership concerns tangible vendor structures, independently of the ban on closed vendor spectra. [Terms](https://www.docking.org/) · [Scope](https://cartblanche22.docking.org/) |
| GDB | Free research download with attribution, no patent use, and restrictions on redistributing major portions. GDB-17's 50M sample is 484 MB. The listed GDB-20 heavy-atom shards total 69.7 GB compressed. | GDB-17 has a zero size ceiling on the 467 timsTOF absences. GDB-20 can at most cover 53/467 (11.35%) by heavy count, before its element, chemistry and enumeration limits and the isomer ordering cost. [Terms, inventory and sizes](https://gdb.unibe.ch/downloads/) |

CPU job 30437 used 34.58 CPU-s, 2.77 GiB sampled peak anon and 4.76 GiB including cache. Source job 30439 used 191.15 CPU-s and 3.27/6.65 GiB. Warm job 30441 separated the original external tables from companions and combined formula-group reads. It preserved all 38 new truth keys and used 13.03 CPU-s and 2.17/4.66 GiB, at zero GPU.

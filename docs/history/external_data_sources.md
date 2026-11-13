# External data and model sources (license audit)

> [!IMPORTANT]
> **October 17, 2026 Host Clarification Update (Topic 750330 & 748270):**
> On October 17, competition host David officially removed the restriction against open-source non-commercial datasets:
> *"We’ve received many inquiries regarding use of external data, and have decided to remove the restriction on noncommercial license open source data (for example, CC-BY-NC)... from here on, solutions can use external data that is open sourced with noncommercial provisions. External data that is not open source, is not freely available to all, or is proprietary remains against the rules. We have in particular received questions regarding NIST. NIST is not permitted, as it is not open or freely available and the data including derivatives such as model weights cannot be redistributed."*
>
> **Explicitly Approved Datasets & Pretrained Models:**
> - **Candidate Databases & Prior Annotations:** PubChem, COCONUT, LOTUS (CC0/CC-BY), ChEBI, LIPID MAPS, and open-source natural product/metabolite databases (e.g. NPAtlas, HMDB).
> - **Spectra & Pretrained Models:** MassSpecGym (v1/v1.5) and open models trained on it (GLACIER, ICEBERG, DreaMS, MIST-CF), Enveda-180 Zenodo release, GNPS-NIST14-MATCHES, CFM-ID 4, and public MoNA/MassBank/GNPS releases.
> - **Strictly Disallowed:** NIST (NIST20/23/etc.) and proprietary instrument vendor libraries.

Researched 2026-10-01. Every URL in the "Direct URL" columns returned HTTP 200 to a `curl -sIL` HEAD request on that date.
Sizes come from server `Content-Length`, the FTP index, or the Zenodo and HuggingFace APIs. "M"/"G" in the PubChem listing are the
FTP index's rounded units.

Competition rule being checked: the data must be freely and publicly available, and its license must permit commercial use and
redistribution. CC0, CC BY, MIT, Apache and BSD pass. CC BY-NC, NIST, and "academic only" fail. The host has explicitly approved PubChem
structures and COCONUT. Anything derived from NIST is banned.

Verdict legend: **OK** = license permits commercial use and redistribution. **NO** = it does not. **CHECK** = ambiguous or inherited
restriction; ask the host or avoid.

## Summary table

| # | Source | Latest release (as of 2026-10-01) | Direct URL(s) | Format / size | License (as stated) | Verdict |
|---|---|---|---|---|---|---|
| 1 | PubChem Compound Extras | Regenerated 2026-09-27 (CID-PMID.gz is stale, 2025-08-29) | `https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/<file>` (full list below) | gzip TSV; 2.9 MB to 6.9 GB per file | NCBI: "NCBI itself places no restrictions on the use or distribution of the data" (with a submitter-IP caveat) | OK (host-approved) |
| 1b | PubChem Literature | 2026-09-25 | `https://ftp.ncbi.nlm.nih.gov/pubchem/Literature/cid_literature.tsv.gz` | gzip TSV (pclid, cid), 275 MB | Same NCBI disclaimer | OK |
| 2 | PubChemLite for Exposomics | 2026-09-25 (Zenodo v3.3.0, record 22953038) | `https://zenodo.org/records/22953038/files/PubChemLite_exposomics_20260925.csv`; CCS variant: `https://zenodo.org/records/22953182/files/PubChemLite_CCSbase_20260925.csv` | CSV, 200.1 MB / 225.3 MB | CC BY 4.0 (Zenodo metadata) | OK |
| 3 | COCONUT 2.0 | Monthly; 10-2026 published 2026-10-01 | `https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv-10-2026.zip` (plus other files below) | CSV/SDF zip 199 to 777 MB; SQL dump 37.9 GB | Download page says CC0, docs and Zenodo say CC BY 4.0 (both allow commercial use) | OK (host-approved) |
| 4a | NPAtlas | v2024_09 (files dated 2024-09-13) | `https://www.npatlas.org/static/downloads/NPAtlas_download.tsv` (.sdf, .json) | TSV 33.7 MB, SDF 183 MB, JSON 476 MB | "licensed under a Creative Commons Attribution-Noncommercial 4.0 International License" | **NO** |
| 4b | LOTUS (Wikidata export) | 2026-04-13 (Zenodo 19360665, concept 5794106) | `https://zenodo.org/records/19360665/files/260413_frozen_metadata.csv.gz`, `.../260413_frozen.csv.gz` | gzip CSV, 90.3 MB / 20.6 MB | CC BY 4.0 (Zenodo); Wikidata itself is CC0 | OK |
| 4c | SuperNatural 3.0 | 2022 (NAR 2023) | `http://bioinf-applied.charite.de/supernatural_3` (unreachable 2026-10-01) | CSV | No explicit data license found; the NAR article is CC BY-NC 4.0 | **NO / CHECK** (treat as not usable) |
| 4d | NPASS 3.0 (2026 update) | 2026 | `https://bidd.group/NPASS/` | TSV | CC BY-NC (per NAR 2026 article and Database Commons) | **NO** |
| 4e | HMDB (structure source used by several pretraining sets) | — | — | — | "All data and metadata in the HMDB are released under the Creative Commons (CC) Attribution-NonCommercial (NC) 4.0" | **NO** |
| 5a | DreaMS code | GitHub `pluskal-lab/DreaMS` | `https://github.com/pluskal-lab/DreaMS` | Python | MIT | OK |
| 5b | DreaMS weights | Zenodo 10997887 (2024-04-19); HF `roman-bushuiev/DreaMS` (updated 2026-04-15) | `https://zenodo.org/records/10997887/files/ssl_model.ckpt`, `.../embedding_model.ckpt`; `https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/embedding_model_massspecgym.ckpt` | .ckpt, 1.24 to 1.39 GB | Zenodo CC BY 4.0; HF card MIT | OK by license; see NIST note |
| 5c | GeMS dataset (+ DreaMS Atlas) | HF `roman-bushuiev/GeMS` (2026-01-18) | `https://huggingface.co/datasets/roman-bushuiev/GeMS/tree/main/data` | HDF5, about 528 GB total | MIT (HF card) | OK; skip the `*_nist20*` Atlas file |
| 6 | MassSpecGym (v1 + v1.5) | HF `roman-bushuiev/MassSpecGym` (2026-08-07) | `https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/data/MassSpecGym1.5.tsv` (plus others below) | TSV/MGF/JSON/HDF5, about 52.8 GB total | MIT (HF card and GitHub) | **NO** without a user decision: NIST-filtered, includes HMDB and GNPS-NIST14-MATCHES spectra (section 6) |
| 7a | MSnLib | Zenodo 21105617 (2026-07-01; concept 11163380) | `https://zenodo.org/records/21105617/files/<file>` | MGF/JSON, 73 files | CC BY 4.0 | OK |
| 7b | FragHub OMSL output | Zenodo 18888110 (2026-03-06, "March 2026") | `https://zenodo.org/records/18888110/files/POS_LC_Mars2026_msp.zip` etc. | MSP/JSON/CSV zips | Zenodo CC BY 4.0, but it aggregates inputs with mixed licenses | CHECK |
| 7c | GNPS ALL_GNPS_NO_PROPOGATED | Last-Modified 2026-03-29 | `https://external.gnps2.org/gnpslibrary/ALL_GNPS_NO_PROPOGATED.mgf` (.msp, .json) | MGF 2.23 GB, MSP 2.11 GB, JSON 5.07 GB | "All GNPS Reference spectra contributed directly to GNPS by default will have the CC0 license"; third-party imports vary | CHECK (contains GNPS-NIST14-MATCHES) |
| 8 | Open spectrum/structure model weights | see section 8 | | | | |

---

## 1. PubChem FTP

### 1.1 Complete listing of `https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/`

Fetched 2026-10-01. Every data file also has a `.md5` sibling of 43 to 70 bytes.

| File | Last modified | Size | Contents (from README-Extras) |
|---|---|---|---|
| CID-Biologics.tsv.gz | 2026-09-27 | 54M | CID, type, biologic line notation (IUPAC condensed, LINUCS, HELM, ...) |
| CID-Component.gz | 2026-09-27 | 124M | CID, then its component CIDs (neutralized covalent units) |
| CID-Date.gz | 2026-09-27 | 315M | CID, creation date (YYYY-MM-DD) |
| CID-IUPAC.gz | 2026-09-27 | 1.7G | CID, computed IUPAC name |
| CID-Identifiers.tsv.gz | 2026-09-27 | 94M | CID, third-party identifier, identifier type |
| CID-InChI-Key.gz | 2026-09-27 | 6.9G | CID, InChI, InChIKey |
| CID-LCSS.xml.gz | 2026-09-27 | 456M | LCSS (safety) summaries, XML |
| CID-Mass.gz | 2026-09-27 | 1.3G | CID, formula, monoisotopic mass, exact mass |
| CID-MeSH | 2026-09-27 | 2.9M | CID, then MeSH terms (uncompressed) |
| CID-PMID.gz | **2025-08-29 (stale)** | 311M | CID, PMID, type (1 = depositor, 2 = MeSH, 3 = publisher, 4 = BioAssay) |
| CID-Parent.gz | 2026-09-27 | 520M | CID, parent CID |
| CID-Patent.gz | 2026-09-27 | 6.1G | CID, patent publication number (Google format), one row per link |
| CID-Preferred.gz | 2019-04-16 | 12M | dead CID, new preferred CID |
| CID-SID.gz | 2026-09-27 | 1.9G | CID, SID, type (1 = standardized form, 2 = component) |
| CID-SMILES.gz | 2026-09-27 | 1.4G (1,486,837,335 B) | CID, isomeric SMILES |
| CID-Synonym-filtered.gz | 2026-09-27 | 931M | CID, name (names inconsistent with structure removed) |
| CID-Synonym-unfiltered.gz | 2026-09-27 | 1.5G | CID, name (all names, best first) |
| CID-Title.gz | 2026-09-27 | 1.8G | CID, title |
| Drug-Names.tsv.gz | 2025-07-21 | 837K | DailyMed drug names to CID |
| MeSH-Pharm | 2026-09-27 | 389K | MeSH term to pharmacological actions |
| PubChem-Reference-Collection.tsv.gz | 2026-09-28 | 60M | Reference Collection records |
| README-Extras | 2026-04-15 | 9.0K | Documentation |

### 1.2 Per-CID prior signals: which files to use

| Signal | Recommended file | Notes |
|---|---|---|
| Patent count | `Compound/Extras/CID-Patent.gz` (6.1 GB) | Count rows per CID; it streams fine with `zcat`/`polars` and needs no full decompression. Links between patents and very common chemicals (found in more than 100k patents) are restricted to title/abstract/claims mentions. The affected chemicals are listed in `https://ftp.ncbi.nlm.nih.gov/pubchem/Patents/Google-restricted.tsv` and `SureChEMBL-restricted.tsv` (columns: SID, original count, restricted count, CID). Use those original counts to patch the heavy hitters. |
| Literature count (current) | `https://ftp.ncbi.nlm.nih.gov/pubchem/Literature/cid_literature.tsv.gz` (275 MB, 2026-09-25) | Two columns: `pclid`, `cid`. PCLID is PubChem's literature ID and covers PubMed plus non-PubMed literature. Count distinct pclid per CID. Use this instead of the stale CID-PMID.gz. |
| PMID count (legacy) | `Compound/Extras/CID-PMID.gz` (311 MB) | Not regenerated since 2025-08-29. The type column lets you separate depositor, MeSH, publisher, and BioAssay links. Type 2 (MeSH) inflates counts for MeSH-indexed compounds. |
| Synonym count | `Compound/Extras/CID-Synonym-filtered.gz` (931 MB) | Count rows per CID. The unfiltered file (1.5 GB) is a noisier alternative. |
| Depositor/SID count | `Compound/Extras/CID-SID.gz` (1.9 GB) | Count type-1 SIDs per CID. This is a strong "known compound" prior. |
| Age | `Compound/Extras/CID-Date.gz` | CID creation date. |
| Ready-made counts | PubChemLite (section 2) | Has PatentCount, PubMed count, and annotation counts, but only for a curated, annotation-filtered subset (entry count not checked; the CSV is 200 MB). |

Other potentially useful PubChem directories:
- `https://ftp.ncbi.nlm.nih.gov/pubchem/Literature/` holds `cid_with_literature.tsv.gz` (1.3 GB, with literature metadata), `literature_linked_to_cid.tsv.gz` (1.5 GB), and others.
- `https://ftp.ncbi.nlm.nih.gov/pubchem/Cooccurrence/literature/` and `.../patents/` hold co-occurrence and occurrence evidence. They also contain `cid_parentConnectivityGroupRepCid.tab.gz`, which maps each CID to a representative CID for its connectivity group (11 MB in literature/, 537 MB in patents/) and is useful for collapsing stereo/salt variants.
- `https://ftp.ncbi.nlm.nih.gov/pubchem/Patents/ID-Date-Family.tsv.gz` (628 MB) gives patent priority dates and families, so you can deduplicate patent families.
- `https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/CURRENT-Full/SDF/` holds full SDF shards of about 190 to 470 MB each. You don't need them if you have CID-SMILES and CID-InChI-Key.

### 1.3 License

README-Extras and every PubChem FTP README carry the same disclaimer: "NCBI itself places no restrictions on the use or distribution of the data contained therein. However, some submitters of the original data may claim patent, copyright, or other intellectual property rights in all or a portion of the data they have submitted. NCBI is not in a position to assess the validity of such claims..." The same language appears at https://www.ncbi.nlm.nih.gov/home/about/policies/.

The host has explicitly approved PubChem structures. **Gotcha:** the approval is for PubChem *structures*. Patent, literature, and synonym counts come from the same NCBI FTP under the same terms, so they should be fine, but it may be worth confirming with the host that "PubChem metadata (counts)" is covered too.

## 2. PubChemLite (Schymanski lab, Univ. Luxembourg)

- **Latest:** "PubChemLite for Exposomics" v3.3.0, published 2026-09-25, Zenodo record 22953038 (concept DOI record 5995885).
  - `https://zenodo.org/records/22953038/files/PubChemLite_exposomics_20260925.csv`: 200.1 MB CSV.
  - CCS variant (predicted CCS for 11 adducts from CCSbase), record 22953182: `https://zenodo.org/records/22953182/files/PubChemLite_CCSbase_20260925.csv`, 225.3 MB.
- **License:** CC BY 4.0 (Zenodo `license.id = cc-by-4.0` on both records; https://zenodo.org/records/22953038).
- **Contents:** a PubChem subset drawn from 11 annotation categories (AgroChemInfo, BioPathway, DrugMedicInfo, FoodRelated, PharmacoInfo, SafetyInfo, ToxicityInfo, KnownUse, DisorderDisease, Identification, ChemClass). Description: "PubChemCIDs have been collapsed by InChIKey first block, reporting the structure from the most annotated CID, plus related CIDs... The Patent and PubMed ID counts are extracted from files on the PubChem FTP site."
- **Gotchas:** it is biased toward exposomics (environmental, drug, food) rather than natural products. Salts, disconnected structures, and transition metals have been removed. Its main value is ready-made PatentCount and PubMed-count columns plus annotation-category counts, which make a good candidate-prior feature. Coverage is limited to annotated compounds, so most COCONUT-only natural products will be absent.

## 3. COCONUT 2.0

- **Latest:** 10-2026, files Last-Modified 2026-10-01 (released monthly; 09-2026 and 08-2026 are still online at `.../prod/downloads/2026-09/` and `2026-08/`).

| File | URL | Size (bytes) |
|---|---|---|
| CSV (full) | `https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv-10-2026.zip` | 247,959,854 |
| CSV lite | `https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv_lite-10-2026.zip` | 199,096,787 |
| SDF 2D | `https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_sdf_2d-10-2026.zip` | 776,844,003 |
| SDF 2D lite | `https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_sdf_2d_lite-10-2026.zip` | 315,987,333 |
| SDF 3D | `https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_sdf_3d-10-2026.zip` | 375,152,147 |
| PostgreSQL dump | `https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut-dump-10-2026.sql` | 37,876,914,074 |

- **Size:** the stats page (https://coconut.naturalproducts.net/stats) shows 738,795 unique molecules, 71 collections, 73,137 organisms, and 38,869 revoked molecules.
- **License (inconsistent, but both versions are permissive):**
  - The download page (https://coconut.naturalproducts.net/download) says: "COCONUT data is released under the Creative Commons CC0 license, allowing for free use, modification, and distribution without any restrictions. No attribution is required when utilizing this data."
  - The docs (https://steinbeck-lab.github.io/coconut/license.html) say: "The data in this repository is released under the CC BY 4.0 Attribution 4.0 International license." The code is MIT.
  - The Zenodo archive (concept 13382750; latest Zenodo copy is 10-2024, record 13897048) is tagged CC BY 4.0.
  - To be safe, attribute as if CC BY 4.0.
- **Gotchas:**
  - COCONUT aggregates 71 source collections, including NPAtlas (CC BY-NC). The host explicitly approved COCONUT, so this is covered, but don't separately pull NPAtlas to "fill gaps."
  - The monthly snapshot changes and molecules get revoked. Pin one snapshot (10-2026) for reproducibility.
  - The "lite" variants drop columns. Use the full CSV if you want organism or citation counts as priors.
  - The Zenodo copies stop at 10-2024. Current releases exist only on the uni-jena S3.

## 4. Other natural-product structure DBs

| DB | URL | License statement (where) | Verdict |
|---|---|---|---|
| **NPAtlas** v2024_09 | `https://www.npatlas.org/static/downloads/NPAtlas_download.{tsv,sdf,json,xlsx}` (TSV 33.7 MB, SDF 183 MB, JSON 476 MB; files dated 2024-09-13); older versions at Zenodo DOI 10.5281/zenodo.3530792 | "Data downloaded from the Natural Products Atlas is licensed under a Creative Commons Attribution-Noncommercial 4.0 International License" (https://www.npatlas.org/download, https://www.npatlas.org/terms) | **NO** |
| **LOTUS** (Wikidata export) | Zenodo record 19360665 (2026-04-13, concept 5794106): `https://zenodo.org/records/19360665/files/260413_frozen.csv.gz` (20.6 MB: InChIKey, organism QID, reference QID triples), `https://zenodo.org/records/19360665/files/260413_frozen_metadata.csv.gz` (90.3 MB: InChI, SMILES, formula, mass, NPClassifier, ClassyFire, taxonomy, PubChem properties, DOI/PMID). The change report shows 674,151 triplets (+39,530 / -23,881 vs the previous version). | Zenodo `cc-by-4.0`. The underlying Wikidata is CC0. The older 2022 frozen set (record 7534062, 304 MB) is also CC BY 4.0. | OK |
| **SuperNatural 3.0** | `http://bioinf-applied.charite.de/supernatural_3` (timed out 2026-10-01) | No data-specific license found. The NAR 2023 article is CC BY-NC 4.0 ("For commercial re-use, please contact journals.permissions@oup.com"). That covers the article, not necessarily the DB, so the DB's terms are unknown. It also contains NP-like *derivatives*, not just natural products. | **NO / CHECK** (avoid) |
| **NPASS 3.0** | https://bidd.group/NPASS/ | CC BY-NC (NAR 2026 update; Database Commons) | **NO** |
| **HMDB** | https://hmdb.ca/downloads | "All data and metadata in the HMDB are released under the Creative Commons (CC) Attribution-NonCommercial (NC) 4.0 International Licensing condition" (https://hmdb.ca/about, via search snippet; direct fetch returned 403) | **NO** |
| Dictionary of Natural Products, KNApSAcK | — | Commercial or no redistribution | **NO** |
| Wikidata (direct) | SPARQL / dumps | CC0 | OK (LOTUS is the convenient export) |

## 5. DreaMS / GeMS (Bushuiev et al., Nat. Biotechnol. 2025)

**Code:** https://github.com/pluskal-lab/DreaMS is MIT (GitHub license API; last push 2026-06-05).

**Weights:**

| File | Where | Size | License |
|---|---|---|---|
| `ssl_model.ckpt` (self-supervised pretrained backbone) | `https://zenodo.org/records/10997887/files/ssl_model.ckpt`; also HF | 1,392.7 MB | Zenodo: CC BY 4.0; HF card: MIT |
| `embedding_model.ckpt` (contrastively fine-tuned embedding) | `https://zenodo.org/records/10997887/files/embedding_model.ckpt`; also HF | 1,241.3 MB | same |
| `embedding_model_massspecgym.ckpt` | `https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/embedding_model_massspecgym.ckpt` | 1,241.3 MB | MIT |
| `DreaMS_embedding_model_torchscript.pt` / `.zip` (+ settings json) | HF `roman-bushuiev/DreaMS` | 468.5 MB / 435.0 MB | MIT |
| `DreaMS_embedding_model_MassSpecGym.ckpt` (MSG v1.5 "data-safe" retrain) | `https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/models/DreaMS_embedding_model_MassSpecGym.ckpt` | 1,241.3 MB | MIT (MassSpecGym dataset card) |

Zenodo record 10997887 is the only version under concept 10997886.

**NIST involvement (important, with some uncertainty):**
- **SSL pretraining data** is GeMS (unannotated spectra mined from MassIVE/GNPS), not NIST.
- **Contrastive fine-tuning** for `embedding_model.ckpt` used "a subset of 5,500 molecules from MoNA" (per the paper and the GeMS card: "filtered subset of MoNA"). It was not trained on NIST.
- **But NIST20 was used for validation during training.** `dreams/models/dreams/dreams.py` logs `[NIST20]` correlation and kNN validation metrics on `NIST20/nist20_clean_A.pkl` every validation epoch. If checkpoint selection or early stopping used those metrics, NIST indirectly influenced which weights were released. This could not be verified from the code alone. The gradients come only from GeMS and MoNA.
- **DreaMS-Fluorine** was trained on NIST20 and is shared only with NIST license holders (tutorial `dreams_fluorine.ipynb`). Do not use it.
- **DreaMS Atlas** contains `nist20_mona_clean_merged_spectra_dreams_hidden_nist20.hdf5` (508 MB) and NIST-annotated neighbor files. Do not use those.
- **MoNA itself has mixed per-record licenses**, some of them CC BY-NC(-SA). That restriction is inherited by anything trained on MoNA, and arguably by the competition train set too.
- **Recommendation:** the cleanest option is `DreaMS_embedding_model_MassSpecGym.ckpt` or `embedding_model_massspecgym.ckpt`, both released under MIT as MSG-trained. `ssl_model.ckpt` (GeMS only) is also clean apart from the NIST-validation caveat. Ask the host about it if you plan to use it.

**GeMS dataset:** HF `roman-bushuiev/GeMS` (`https://huggingface.co/datasets/roman-bushuiev/GeMS/tree/main/data`), license MIT (dataset card), about 528 GB total. Key files:
- `GeMS_A/GeMS_A10.hdf5`: 14.6 GB.
- `GeMS_A/GeMS_A.hdf5`: 24.4 GB.
- `GeMS_A1_DreaMS_rand50k/500k/5M`: 0.22, 2.2, and 22.1 GB.
- `GeMS_B/GeMS_B.hdf5`: 38.9 GB.
- `GeMS_C/GeMS_C.{0..9}.hdf5`: about 9.3 GB each.
- `GeMS_C1_DreaMS.{0..9}.hdf5`: about 32.4 GB each.
- DreaMS Atlas files: 1.6 GB `.npz` and 2.4 GB clusters CSV.
- `auxiliary/MassSpecGym_DreaMS.hdf5`: 1.54 GB.

The underlying MassIVE public data is user-deposited, and MassIVE public datasets are generally CC0. That was not verified per dataset.

Mostly Orbitrap/QTOF; GeMS is not timsTOF-specific.

## 6. MassSpecGym

- **Repo:** https://github.com/pluskal-lab/MassSpecGym (MIT). **Data:** HF `roman-bushuiev/MassSpecGym`, license MIT (dataset card), last modified 2026-08-07, about 52.8 GB total.
- **Spectra sources:** MoNA, MassBank, GNPS, and in-house MSnLib. The paper says: "The National Institute of Standards and Technology (NIST) provides ... libraries ... but cannot be used for machine learning due to licensing restrictions." No NIST spectra are distributed, but NIST20/23 was used to filter spectra (Supp. 2.3, datasheet 5.4). The inputs also include `GNPS-NIST14-MATCHES.mgf` (labels likely from NIST14 matches), `HMDB.mgf` and `CASMI.mgf`, and the released TSV has no per-spectrum source column to drop them. Under AGENTS.md, training or validating on MassSpecGym is therefore **NO** without an explicit user decision (see [../papers/massspecgym.md](../papers/massspecgym.md)).
- **v1.5 (2026):** SMILES are re-standardized with RDKit, retrieval candidates are re-standardized, pretraining molecule sets were added, and "data-safe" retrained MIST-CF, ICEBERG, and DreaMS weights were released. Companion paper: "MassSpecGym in the Wild" (arXiv 2606.19624). It reports evaluation pitfalls such as DreaMS exploiting SMILES-canonicalization artifacts, ICEBERG augmentation leakage, and MIST padding-mask bugs plus an unreproducible checkpoint used by DiffMS.

**Candidate sets (yes, PubChem-based):** retrieval candidates are sampled by mass or formula, hierarchically from a 1M "biological and environmental" set, then a 4M set, then all 118M PubChem molecules, up to 256 per query.

| File (under `https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/`) | Size |
|---|---|
| `data/MassSpecGym.tsv` / `data/MassSpecGym1.5.tsv` | 262.3 / 261.2 MB |
| `data/auxiliary/MassSpecGym.mgf` / `MassSpecGym1.5.mgf` | 309.1 / 308.0 MB |
| `data/auxiliary/MassSpecGym_fragmentation_trees.zip` | 886.5 MB |
| `data/auxiliary/MassSpecGym_ms_files.zip` | 294.3 MB |
| `data/auxiliary/all_smiles_mces.hdf5` | 2,415.8 MB |
| `data/auxiliary/MassSpecGym_classyfire_all.tsv` | 22.9 MB |
| `data/molecules/MassSpecGym1.5_retrieval_candidates_mass.json` / `_formula.json` | 454.4 / 370.3 MB |
| `data/molecules/MassSpecGym_retrieval_candidates_mass.json` / `_formula.json` (v1) | 454.7 / 370.7 MB |
| `data/molecules/candidate_pools/MassSpecGym_retrieval_molecules_1M.tsv` | 290.9 MB |
| `data/molecules/candidate_pools/MassSpecGym_retrieval_molecules_4M.tsv` | 309.2 MB |
| `data/molecules/candidate_pools/MassSpecGym_retrieval_molecules_pubchem_118M.tsv` | 11,355.5 MB |
| `data/molecules/MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv` | 1,248.4 MB |
| `data/molecules/MassSpecGym1.5_pretraining_molecules_2.5M_tani070.txt` | 707.3 MB |
| `data/molecules/MassSpecGym1.5_pretraining_molecules_50M_tani070.txt` | 16,626.5 MB |
| `data/spectra/GeMS_A10.hdf5` | 14,625.2 MB |
| `models/DreaMS_embedding_model_MassSpecGym.ckpt` | 1,241.3 MB |
| `models/mist_cf_msg.ckpt`, `models/mist_cf_fast_filter.ckpt` | 1.8 / 2.4 MB |

**Gotchas:**
- **Inherited licenses on the molecule sets.**
  - The 2.5M pretraining set is "aggregated from DSSTox, HMDB, COCONUT, and MOSES". HMDB is CC BY-NC, so this set is **CHECK**.
  - The 50M set is "sampled from ZINC and UniChem". ZINC's terms were not verified here, so this set is **CHECK**.
  - The `_pubchem_118M.tsv` pool is pure PubChem and is OK.
  - The 1M and 4M pools' provenance (likely includes HMDB and other biological DBs) was not verified, so they are **CHECK**.
- **Inherited licenses on the spectra.** They come from MoNA/MassBank/GNPS, where some MoNA and MassBank records are CC BY-NC(-SA). The MIT label on the aggregate does not override upstream terms. The competition train set has the same issue.
- **Instrument mismatch.** MSG is mostly Orbitrap/QTOF, while the competition data is timsTOF.

## 7. Spectral libraries: newer releases?

The competition train set already aggregates these. The question here is whether anything after about Sept 2026 adds substantial new spectra. Short answer: **no. None of these sources has had a release with substantially more spectra since about Aug 2025 to Mar 2026.**

**MSnLib** (Brungs et al., Nat. Methods 2025), spectral-library concept record 11163380, CC BY 4.0.
- Latest record is **21105617 (2026-07-01)**, with 73 files: `https://zenodo.org/records/21105617/files/<file>` (e.g. `20250828_mcediv_50k_sub_pos_ms2.mgf` 245 MB, `20250828_mcediv_50k_sub_pos_msn.mgf` 2.08 GB, `20250828_targetmol_hts_np_*`, plus all `20241003_*` libraries and `20250828_9libraries_only_detected_cleaned.parquet` 57.6 MB).
- Version history:
  - 2024-10 (56 files)
  - 2025-06-17 (adds `20250228_*`)
  - 2025-08-28 (72 files, adds `20250828_targetmol_hts_np` and `20250828_mcediv_50k_sub`; this is "MSnLib v7", record 16984129)
  - 2026-07-01 (73 files, same library set plus a parquet)
- **No new compound libraries since 2025-08-28.**
- Raw/mzML are in separate records (10966404 raw pos, 10967081 raw neg, 10966280 mzML; latest mzML version 15683784, 2025-06-17).
- Orbitrap ID-X, flow injection.

**FragHub**, concept 10837522.
- Latest output is record **18888110 (2026-03-06, "March 2026")**, CC BY 4.0 on Zenodo.
  - 1,480,786 POS and 610,800 NEG experimental spectra.
  - 302,616 unique 2D InChIKeys.
  - Inputs: MSnLib, GNPS2, ISDB, systemomicslab, MoNA, MassBank, Metaboanalyst.
- Files: `POS_LC_Mars2026_{msp,json,csv}.zip` (777/837/744 MB), `NEG_LC_...` (187/201/179 MB), `fraghubSirius.zip` 9.3 GB.
- **CHECK:** the CC BY tag sits on top of inputs with mixed licenses: MoNA/MassBank NC records, ISDB (in silico), and MS-DIAL/Metaboanalyst kits.
- A separate record, 21257250 (2026-07-08, "Open Mass Spectrometry reference library": GNPS 2026-03, MoNA 2026-03, MassBank 2026.03, MS-DIAL kit), has **no license** on Zenodo. Do not use it.

**GNPS:** `https://external.gnps2.org/gnpslibrary/ALL_GNPS_NO_PROPOGATED.{mgf,msp,json}`.
- Sizes: 2,226,992,929 / 2,114,491,194 / 5,067,966,154 bytes. `ALL_GNPS.mgf` (with propagated spectra) is 4.53 GB.
- **Last-Modified 2026-03-29.** Nothing newer was published by 2026-10-01.
- License (https://ccms-ucsd.github.io/GNPSDocumentation/downloadlibraries/): "All GNPS Reference spectra contributed directly to GNPS by default will have the CC0 license." and "Third party libraries imported may not conform to the CC BY license and should be verified by users."
- **Gotcha: the GNPS library set includes `GNPS-NIST14-MATCHES`** ("5,763 High confidence matches to NIST14 MS/MS library spectra", https://ccms-ucsd.github.io/GNPSDocumentation/gnpslibraries/). These are user spectra whose annotations come from NIST matching, which is arguably NIST-derived. Filter by `LIBRARYQUALITY`/library name and drop that library to be safe. Check whether the competition train set already drops it.

**MassBank 2026.03 (MassBank/MassBank-data GitHub release), in use since November 8 as reference spectra.**
`casmi.data.massbank` reads `MassBank_NISTformat.msp` (an MSP layout, not NIST data; sha256 `cf49e1b2…`) and the
per-record licenses of the Bioschemas catalog `MassBank.json` (sha256 `104444a8…`) into `data/raw/massbank/`.
- 139,006 records; 138,857 admissible. Refused: 149 without a license (all Metabolon). No record names NIST in its
  accession, name or citation (a whole-word search of both MSP layouts finds none).
- Licenses: CC BY 48,360; BY-NC-SA 33,476; BY-SA 20,912; dl-de/by-2-0 20,658; BY-NC 8,432; CC0 7,019. Vendor
  contributors (Waters, Agilent, JEOL, GL Sciences) deposit their own measurements under these licenses and are kept;
  the competition train set already holds NC and vendor MassBank records.
- `casmi.data.library_build` adds 3,082 spectra (146 new structures) that pass the corpus filters and are no duplicate of
  a corpus spectrum of their structure (`data/library/library.json` counts every filter). Models do not train on them.

**Enveda-180 Zenodo release (record 21346580, DOI 10.5281/zenodo.21346580, 2026-07-13, CC BY 4.0, host-approved), an
opt-in reference source since November 9.** Krettler, Kind, DeBloois, Killian, Prince, Taylor, Gadiya,
Domingo-Fernández, "Enveda-180: generation of a large open multimodal MS/MS and ion mobility spectral library for
drug-like small molecules". `casmi.data.enveda180` reads `data/raw/enveda180_zenodo/enveda-180-filtered.parquet`
(md5 `d9554379…`; its `.gz` matches Zenodo's `8a802a36…`): 1,175,202 peak-filtered spectra, 184,088 molecules, Bruker
timsTOF Pro 2, 33 ion labels.
- Only the 3,717 molecules (14,341 spectra) whose InChIKey14 the competition file lacks are read; none shares a
  metric key with a corpus structure, a MassBank-added structure, or a query or held-out structure of any
  `data/splits*`. `casmi.data.library_build --enveda180` adds 13,911 spectra of 3,706 new structures as lib
  `enveda-180_ext` (dropped: 394 dimer spectra, 36 duplicates). Without the flag the library is unchanged.
- Every single-molecule ion label is kept, as the corpus keeps the competition file's: 8,207 added spectra are in
  the corpus adduct vocabulary; the rest are loss, solvent and redox labels ([M+H2+H]+, [M+O+H]+, ...). Only 791 of
  the 3,706 structures have an intact-molecule ion ([M+H]+, [M-H]-, Na, NH4, K, Cl, formate, acetate).
- **9,082 of the 13,911 added spectra (2,628 structures) repeat a corpus spectrum of another structure** (same mode,
  precursor within 3 mDa, binned cosine >= .9; 12,460 of the matching corpus rows are `enveda-180`, mostly [M+H]+):
  the release and the competition file assign the same ion to different structures and adducts. 1,078 structures
  (3,749 spectra) have no such repeat. Which assignment is right is not established; no ranking effect is measured.
- Not downloaded: the unfiltered `enveda-180.parquet.gz` (2.64 GB against 0.37 GB filtered) and the MGF files.

**Matchms-cleaned full GNPS + MoNA + MassBank + MSnLib:** record 19217442 (2026-03-25), **CC0** on Zenodo. `clean_spectra.mgf` is 4.12 GB and holds 1,855,770 spectra. Upstream mixed licenses still apply, same as above.

## 8. Open model weights trained only on open data

| Model (task) | Weights | Trained on | License | Verdict / notes |
|---|---|---|---|---|
| **ICEBERG 2.1 / GLACIER** (forward spectrum prediction; GLACIER is the formula-level variant) | MassSpecGym-trained weights on Dropbox, linked from https://github.com/coleygroup/ms-pred README: ICEBERG `https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61` and GLACIER `https://www.dropbox.com/scl/fo/ta99j0mp1w7qzek5zvy3w/AFCLQNO8W2EP7ZDMOj9nxWI?rlkey=563zxtyvvhwfu1uyz6n10n2ui` (both return HTTP 200). The MassSpecGym README links an older (10/2025) Dropbox folder. | MassSpecGym (`msg_simulation` / `msg_all`) | Code MIT. The Dropbox weights carry no separate license statement; presumably MIT via the repo. | OK-ish. **Do not use** the NIST'20/23 ICEBERG weights (by email only to NIST licensees). The "In the Wild" paper flagged augmentation leakage in earlier MSG ICEBERG numbers, so use the v1.5 retrain. |
| **FIORA OS v1.0.0** (forward spectrum prediction, GNN) | Bundled in the repo: `https://raw.githubusercontent.com/BAMeScience/fiora/HEAD/fiora/resources/models/fiora_OS_v1.0.0.pt` (53.8 MB) + `_params.json` (+ older `fiora_OS_v0.1.0`) | `"training_library": "MSnLib v7"`. v0.1.0 was trained on MSnLib v1.0. | MIT (https://github.com/BAMeScience/fiora) | **OK, the cleanest option.** Trained on MSnLib only (CC BY 4.0). Instrument is HCD (Orbitrap). |
| **DreaMS (MSG)** (spectrum embedding / retrieval) | See section 5 | MassSpecGym | MIT | OK |
| **MIST-CF (MSG)** (formula prediction) | `models/mist_cf_msg.ckpt`, `models/mist_cf_fast_filter.ckpt` in the MassSpecGym HF dataset | MassSpecGym | MIT (dataset card); code `samgoldman97/mist-cf` MIT | OK |
| **DiffMS** (de novo structure generation) | Zenodo 15122968: `https://zenodo.org/records/15122968/files/diffms_checkpoints.tar.gz` (939.6 MB) + `msg_preprocessed.tar.gz` (780 MB) | Fine-tuned on MSG (and NPLIB1/CANOPUS). Decoder pretrained on fingerprint-to-molecule pairs from DSSTox, HMDB, COCONUT, and MOSES. Encoder is MIST-based. | MIT (Zenodo + repo) | **CHECK.** The decoder pretraining used HMDB structures (CC BY-NC). The "In the Wild" paper says DiffMS relied on an unreproducible MIST checkpoint. |
| **MADGEN** (scaffold-conditioned de novo generation) | Zenodo 17115068: `msgym.ckpt` (67.1 MB), `canopus.ckpt` (40.3 MB) + processed data | MSG / NPLIB1 | Zenodo CC BY 4.0; code MIT (HassounLab/MADGEN) | OK for `msgym.ckpt`. NPLIB1 data provenance is GNPS-derived, but its license is not formally stated. |
| **JESTR** (spectrum-molecule joint embedding for candidate ranking) | In repo: `HassounLab/JESTR1/data/MassSpecGym` and `data/NPLIB1` | MSG / NPLIB1 | MIT | OK for the MSG weights. |
| **MIST** (fingerprint and contrastive models) | Zenodo 8316682: `mist_fp_canopus_pretrain.ckpt` (60.8 MB), `mist_contrastive_canopus_pretrain.ckpt` (65.0 MB) | canopus_train (NPLIB1, GNPS-derived) + ICEBERG-augmented spectra | Code MIT. The Zenodo record license is "other-open" (not specified). | CHECK (license string ambiguous). Do not use any csi2022-trained model, since csi2022 includes NIST. |
| **MS2DeepScore** (spectral similarity) | Zenodo 17826783: `ms2deepscore_model.pt` (416.1 MB) + embedding evaluator. For MS2DeepScore 2.6 and later, see zenodo.org/uploads/17826815 (not checked). | Cleaned GNPS + MoNA + MassBank + MSnLib (Zenodo 16882111) | Model CC BY 4.0; code Apache-2.0 (matchms/ms2deepscore) | OK by license. Upstream MoNA NC caveat applies. |
| MS2Query 2 library | Zenodo 19206616 (embeddings 2.06 GB, model, metadata) | Same as above | CC BY 4.0; code Apache-2.0 | OK by license. |
| **FraGNNet** | Repo https://github.com/FraGNNet/fragnnet (BSD-2-Clause) | The checkpoint script pulls NIST20 runs from W&B. No public MSG checkpoint was found. | — | **NO public open-data weights.** |
| MassFormer (Roestlab/massformer, BSD-2) | NIST-trained | NIST | — | **NO** |
| SIRIUS / CSI:FingerID, CFM-ID | — | — | SIRIUS: commercial license needed for non-academic use (not re-verified here) | Avoid |

## Caveats and uncertainty

1. **License inheritance.** MIT or CC BY labels on aggregates (MassSpecGym, FragHub, matchms-cleaned GNPS, DreaMS fine-tuning data) do not erase upstream per-record licenses. MoNA and MassBank include some CC BY-NC(-SA) records. The competition train set aggregates the same sources, so the host has implicitly accepted this. If in doubt, ask the host whether "trained on MassSpecGym / MSnLib / GNPS" models are acceptable.
2. **DreaMS NIST validation.** NIST20 metrics were logged during DreaMS training. It is not verified whether they drove checkpoint selection. The MSG-trained DreaMS checkpoints are the safer choice.
3. **COCONUT license** is stated inconsistently (CC0 vs CC BY 4.0). Either one passes.
4. **Not verified:** ZINC's terms (for the MSG 50M set), the provenance of the MSG 1M/4M pools, the SuperNatural 3.0 data license (site unreachable), and the MassIVE per-dataset licenses behind GeMS.
5. Every claimed size or URL came from live HEAD or API responses on 2026-10-01. Nothing was downloaded.

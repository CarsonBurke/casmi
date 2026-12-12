---
date: 2026-12-12
line: discovery
arm: botanical-release
status: completed
result: 39351 found 50 N-free oxygen-rich keys outside public aliases, 7 survived family checks on 308 Rypar scans. 39488 vetoed all 7 by formula, 5 by acquisition. Zero admitted.
topics: training-recipe, instrument-shift, shortcut-leakage, inverse
code: scripts/discovery/botanical_release.py
scratch: data/tmp/discovery_botanical_release_20261212/
---

## 2026-12-12 · Which direct plant standards add independent evidence?

Search for external prior, library extension, flavonoids, prenylated, WeizMass, BMDMS and plant metabolite found [39114](2026-12-12_discovery_external-isomer-prior.md) only 247 owners after chemistry and contact checks, [GNPS imports](2026-11-20_legacy_gnps-ext-gnps-libraries-as-a-library-extension-not-adopted.md) and [class transfer limits](2026-11-19_legacy_toy-discriminate.md). No prior release of these two collections found. [Independent standards](../ideas/open-botanical-standards.md) test the supply of observed energy series outside those libraries. [Validation](../validation.md#single-inverse-and-de-novo-search) is unchanged. No held rosters, spectra, labels or model calls here.

[Kaggle §6](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules) and [overview](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview) permit freely accessible external inputs. Apply the [project exclusions](../history/external_data_sources.md) and accept only independently measured public standards with explicit rights here. Both sources are open CC BY 4.0 with downloadable files and producer descriptions. Preserve attribution and document all transformations. [Rypar et al. 2025](https://zenodo.org/records/16762591) measured flavonoids on two Orbitrap instruments over multiple energies and polarities. [Li et al. 2023](https://zenodo.org/records/6916522) provide [measurements of 544 plant standards](https://pmc.ncbi.nlm.nih.gov/articles/PMC9916794/). A public instrument file format does not establish rights. The licenses and primary measurements here do. Refuse undocumented inputs, proprietary libraries, NIST derivatives and permission-only archives.

Predict 50–180 physical metric keys new to the complete 413,901-owner Library Open v2, 30–100 of them nitrogen-free with at least four oxygens. Predict only 0–15 survive disjoint raw identifiers, canonical aliases, skeleton and scaffold and Morgan similarity vetoes against *every* existing public owner. Expect the flavonoid core to be particularly overrepresented. Require supported single-charge, high-resolution MS2 acquisitions with complete positive finite measurements, verified structure and precursor assignment, internal ambiguity audit. Any additional unresolved membership or acquisition guard keeps the data ineligible. Report each loss, candidate and acquisition counts, independent of score.

Input transfer 24.7 MB at recorded upstream hashes, no credentials. Inspect static metadata and pinned layouts, no third-party code execution. CPU fixtures and small metadata under .003 CPU-h and .35 GiB RSS compared with .001 CPU-h and .1 GiB framework minimum. Full chemistry and structure screening through cpujob with bounded masked projections. Initial forecast .008 CPU-h, 2 GiB RSS, .9 anonymous vs .002 CPU-h, .5 GiB for 413,901 names and mapped fingerprints. Additional confirmation via an opaque exclusion stage only after support. GPU-s 0.

### 2026-12-12 · Before chemistry and owner exclusions

Producer MD5s match independently, SHA-256 df568e41 (Rypar) and 2f32b743 (Li). Initial partial transfer timed out and was resumed to the exact pinned 18,770,115 bytes. 7,787 and 1,897 scans. Of 239 and 421 literal connectivity identifiers, 53 and 24 respectively are absent among public metric keys and recorded parent aliases, before re-keying and physical screening. This checks only supply. Rypar's CHARGE field is always 0-, so rely on concordant ion labels and nominal precursor assignment. Li's database has no mzCloud links, 1,896 scans point to local instrument files and one is unassigned. No explicit adduct. Only [M+H]+ and [M-H]- are considered there, with required structure-precursor agreement within 20 ppm. 707 of its assigned records have strictly positive power at a zero mass and are quarantined. Parameters, chemistry identities and masses derive from cached stores. Close sibling refusals, including unresolved and unsupported charges, after checking chemistry.

[GNPS](https://ccms-ucsd.github.io/GNPSDocumentation/downloadlibraries/) warns imported data rights may differ. [BMDMS-NP](https://github.com/chalbori/bmdms-np) now requires contacting its authors for the original data and the [deposited publication](https://zenodo.org/records/8295963) has restricted files. Existing imports are excluded. [WUR](https://zenodo.org/records/20552933) is also request-only. [LEAFBot](https://pmc.ncbi.nlm.nih.gov/articles/PMC13250824/) and [PhenolicsDB](https://zenodo.org/records/8409039) are already imported via GNPS.

39342 passed five fixtures. The all-public audit uses the same cached projections as 38932. Mapped memory estimate revised to 4 GiB given the 3.117 GiB measured in 38901, .9 GiB anonymous, 2 CPUs, 6 GiB cap, 65s bound. 10–32 CPU-s above about 5 for public structure, scaffold and certificate joins. Existing family.hits profiles then processes each remaining row once. No protected source or private access.

### 2026-12-12 · 39351 inventory and 39488 closed custody

[Original signed inventory](../../data/tmp/discovery_botanical_release_20261212/admission/receipt.json), SHA-256 333ad6d28e882d976ef3070c7215ca84578dd9b5f769f034be7cd2fdcc7eb5bd. [Rypar MGF](../../data/tmp/discovery_botanical_release_20261212/flavonoids.mgf), [Li database](../../data/tmp/discovery_botanical_release_20261212/crop.db), [source-specific metadata and parser](../../scripts/discovery/botanical_sources.py), [audit](../../scripts/discovery/botanical_release.py). 9,684 physical rows. Counts refer to unique connectivity under competition normalization. Each owner requires at least one supported acquisition in the row under consideration.

|Stage|Metric keys|N-free ≥4 O|Observed scans|Formulas|
|---|---:|---:|---:|---:|
|Assigned physical evidence|481|298|8,080|341|
|Outside all aliases|54|50|2,150|40|
|Also unseen skeleton|51|47|2,018|37|
|Also unseen nonempty scaffold|11|11|484|10|
|Family veto and all siblings|7|7|308|6|
|Independent approval|0|0|0|0|

[Independent guard](2026-12-12_discovery_prospective-botanical-guard.md) tested the surviving [structures](../../data/tmp/discovery_botanical_release_20261212/admission/Rypar/structures.parquet) and [acquisitions](../../data/tmp/discovery_botanical_release_20261212/admission/Rypar/spectra.parquet). All seven have neutral formulas previously represented in the broad chemistry universe. Eleven acquisitions on five owners cross at least one similarity threshold with physical or raw measurements, despite zero exact BOKU accessions in public MassBank 2026.11. Similarity alone cannot establish a literal copied acquisition. H2 certification remains unresolved outside the stored mask. The [veto receipt](../../data/tmp/discovery_prospective_botanical_guard_20261212/receipt.json) overrides any pending status. **No use including as control examples.** The gap between plausible additional coverage and actual independent admissibility is material even on explicitly licensed new datasets.

39351 process 16.24 CPU-s, 15.47 CPU-s within Scope, 3.268 GiB RSS .605 GiB anonymous. Pinned raw and audit files total 24,723,200 bytes. No protected openings or model work. The 54 new alias-distinct keys were near the bottom of the forecast and the final seven before custody inside forecast. Scaffold overlap rather than lack of oxygenated chemistry explains much of the narrowing.

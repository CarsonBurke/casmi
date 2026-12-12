---
date: 2026-12-12
line: discovery
arm: botanical-release
status: running
result: unknown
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

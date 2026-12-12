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

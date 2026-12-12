---
date: 2026-12-12
line: discovery
arm: oxygen-standards
status: running
result: unknown
topics: inverse, data-sources, shortcut-leakage
code: scripts/discovery/oxygen_standards.py
scratch: data/tmp/discovery_oxygen_standards_20261212/
---

## 2026-12-12 · Do authentic lipid standards provide independent high-resolution spectra?

Records search for LIPID MAPS found a [candidate database audit](2026-11-24_iso-rag_open-source-c3.md) and [GNPS extension](2026-11-20_legacy_gnps-ext-gnps-libraries-as-a-library-extension-not-adopted.md), no direct examination of incremental authentic lipid acquisitions against Library Open v2. [Botanical standards](2026-12-12_discovery_botanical-release.md) found 54 new identities with usable measurements, only seven chemically isolated families' entries before contact vetoes. Extend [the controlled standards idea](../ideas/open-botanical-standards.md) to a different class under [the same controls](../validation.md#single-inverse-and-de-novo-search).

[LIPID MAPS Standards Spectra DB](https://lipidmaps.org/index.php/databases/standardspectraDB/download) publishes CC BY 4.0 experimental MS/MS standards including depositor, instrument and structure metadata, separately from theoretical predictions. The advertised download link serves a direct public file without credentials. This satisfies the source conditions of [Kaggle §6](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules), [overview](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview) and [project restrictions](../history/external_data_sources.md). Preserve depositor and LIPID MAPS attribution. Reject missing provenance, closed references, ambiguous structures, imputed precursors or malformed spectra. No protected inputs or role-sensitive fields. No training, evaluation or release.

Predict over half the acquisitions miss the panel precision requirement or precursor closure ±20 ppm. Among acceptable drawings anticipate 5–45 nitrogen-free identities with ≥4 oxygens outside public aliases, ≤5 after the heavy skeleton, scaffold and Tanimoto controls. Physical comparison and any use remain subject to separate authorization. Query only official material. Expected public input ≤50 MB. Initial source inventory ≤.002 CPU-h, .3 GiB RSS vs .0004 CPU-h/.1 GiB parsing floor. Fixtures 1 CPU 2 GiB cap 25s, .002 CPU-h .5 GiB vs .001 CPU-h .2 GiB imports. Full chemistry join per 39351 .005 CPU-h 3.5 GiB mapped RSS .7 GiB anonymous vs .0015 CPU-h .35 GiB for one pass through public aliases, cached scaffolds and Morgan projections, 2 CPUs 6 GiB cap 65s. Zero GPU.

---
date: 2026-12-12
line: discovery
arm: oxygen-standards
status: completed
result: 39478 finds 40 of 221 compatible LIPID MAPS identities outside public aliases, 26 N-free oxygen-rich. None survive the complete family guard. Inventory only.
topics: inverse, data-sources, shortcut-leakage
code: scripts/discovery/oxygen_standards.py
scratch: data/tmp/discovery_oxygen_standards_20261212/
---

## 2026-12-12 · Do authentic lipid standards provide independent high-resolution spectra?

Records search for LIPID MAPS found a [candidate database audit](2026-11-24_iso-rag_open-source-c3.md) and [GNPS extension](2026-11-20_legacy_gnps-ext-gnps-libraries-as-a-library-extension-not-adopted.md), no direct examination of incremental authentic lipid acquisitions against Library Open v2. [Botanical standards](2026-12-12_discovery_botanical-release.md) found 54 new identities with usable measurements, only seven chemically isolated families' entries before contact vetoes. Extend [the controlled standards idea](../ideas/open-botanical-standards.md) to a different class under [the same controls](../validation.md#single-inverse-and-de-novo-search).

[LIPID MAPS Standards Spectra DB](https://lipidmaps.org/index.php/databases/standardspectraDB/download) publishes CC BY 4.0 experimental MS/MS standards including depositor, instrument and structure metadata, separately from theoretical predictions. The advertised download link serves a direct public file without credentials. This satisfies the source conditions of [Kaggle §6](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules), [overview](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview) and [project restrictions](../history/external_data_sources.md). Preserve depositor and LIPID MAPS attribution. Reject missing provenance, closed references, ambiguous structures, imputed precursors or malformed spectra. No protected inputs or role-sensitive fields. No training, evaluation or release.

Predict over half the acquisitions miss the panel precision requirement or precursor closure ±20 ppm. Among acceptable drawings anticipate 5–45 nitrogen-free identities with ≥4 oxygens outside public aliases, ≤5 after the heavy skeleton, scaffold and Tanimoto controls. Physical comparison and any use remain subject to separate authorization. Query only official material. Expected public input ≤50 MB. Initial source inventory ≤.002 CPU-h, .3 GiB RSS vs .0004 CPU-h/.1 GiB parsing floor. Fixtures 1 CPU 2 GiB cap 25s, .002 CPU-h .5 GiB vs .001 CPU-h .2 GiB imports. Full chemistry join per 39351 .005 CPU-h 3.5 GiB mapped RSS .7 GiB anonymous vs .0015 CPU-h .35 GiB for one pass through public aliases, cached scaffolds and Morgan projections, 2 CPUs 6 GiB cap 65s. Zero GPU.

### 2026-12-12 · Source inventory

The dated [live export](https://lipidmaps.org/index.php/download/files/standards_spectra.mgf) reports 1,991 unique spectrum identifiers, including 789 named Orbitrap records from four credited groups. 352 lack a PI and precursor. The archived CC0 LIPID MAPS identifiers TSV matches all 1,987 nonempty literal SMILES under the stated LMSD identifiers. Four missing drawings are from an uncredited low-resolution source. Attribute these measurements to LIPID MAPS and the [named depositors](../../scripts/discovery/oxygen_standards.py) for the recorded accession group. 4,396,884 bytes SHA-256 9fd7bf64. 39442 five tests passed. No distinction between measured and theoretical precursor fields in this release, so count mass compatibility and rounding to 4 places only. No admissions.

### 2026-12-12 · CC0 registry consistency

39449 refused repeated LMSD identifiers before structural processing. The CC0 table contains 394 rows for 195 repeated current IDs. All have identical keyed SMILES within ID but several obsolete aliases. Deduplicate these exact projections before requiring uniqueness, adding the contradictory case to fixtures. Same work and peak estimates.

### 2026-12-12 · Empty records

39458 passed six fixtures. 39464 exposed 352 explicitly declared zero-peak entries with absent PI and precursor. Preserve these as typed empty arrays for refusal and chemical closure. Require exact agreement with declared peak count even for empty spectra. Add a regression fixture and retain prior resource forecasts.

### 2026-12-12 · 39478 experimental inventory

39477 passed seven tests. [Aggregate](../../data/tmp/discovery_oxygen_standards_20261212/summary.json) SHA-256 858e7865680b2dfefb600f2b5af851ef0963ad2a6cd8675d136e4d9b627a17bc. Of 1,991 total records, 1,202 missed the named high-resolution, source and mode requirements. 109 failed formula, 15 missed precursor closure, 5 had empty or unordered positive peaks, one an unsupported drawing or key. 659 met the metadata and precision screen on 221 metric identities, including 136 N-free with ≥4 O. Of these, 40 on 69 scans (26 N-free ≥4 O) survived direct alias exclusion. 29 survived heavy skeleton and 25 also scaffold exclusion. Transitive family expansion and the Morgan2 threshold of .65 removed every survivor. No admission or physical guard necessary. Missing or unusable records cannot be selectively removed from related candidates to rescue their group. A detector based only on the metadata must also contend with 512/659 precursors coinciding with theoretical m/z to ±.00005 Da. This observation alone does not establish the source of any particular mass.

9.77 process CPU-s, 9.16 CPU-s in scope, 3.233 GiB peak mapped RSS, .633 GiB anonymous. 5.704 GiB total cgroup peak including pages from previously populated caches. [The official input](../../data/tmp/discovery_oxygen_standards_20261212/standards_spectra.mgf) with the attribution list and license in the receipt stays isolated. No spectra, models or labels promoted.

Other prospects were checked separately. The [44-standard triterpenoid study](https://www.mdpi.com/2223-7747/13/23/3278) supplies [a PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC11644824.1/plants-13-03278-s001.zip) rather than raw records. [RefMetaPlant](https://pmc.ncbi.nlm.nih.gov/articles/PMC10767953/) aggregates reference spectra from several prior repositories including ReSpect and FiehnLib, outside this direct-data study.

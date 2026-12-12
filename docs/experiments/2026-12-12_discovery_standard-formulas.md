---
date: 2026-12-12
line: discovery
arm: standard-formulas
status: completed
result: 39529 measured 89 Utrecht metadata-compatible literal keys, 4 outside public aliases, none oxygen-rich or formula-new among those 4. 28 charge conflicts. Zero eligible.
topics: inverse, data-sources, shortcut-leakage
code: scripts/discovery/standard_formulas.py
scratch: data/tmp/discovery_standard_formulas_20261212/
---

## 2026-12-12 · Are independent neutral formulae available before physical screening?

No records found on either 21394919 or 9m89d3wjj5. [39351](2026-12-12_discovery_botanical-release.md) and [39488](2026-12-12_discovery_prospective-botanical-guard.md) had zero formula-novel candidates among seven apparent chemical discoveries. [39478](2026-12-12_discovery_oxygen-standards.md) found all lipid candidates vetoed by relatedness. Apply [the standards hypothesis](../ideas/open-botanical-standards.md) to two direct standard series. Require formula novelty against all ordinary public Library Open v2 owners before structural and physical checks. No grade-associated metadata, held credentials, protected content, or allocation data. Any positive figure is an upper bound before historical, physical, closure and holdout certification. No training or evaluation.

[Schwaninger, Begemann, Folberth, Othman and Jöhren 2020](https://data.mendeley.com/datasets/9m89d3wjj5/1) report over 4,000 Q Exactive scans on 506 standard metabolites at six energies. [Della Vedova and Berkers](https://zenodo.org/records/21394919) report 2,324 acquisitions from 101 references. Both are direct experimental collections with CC BY 4.0 licensing and authenticated public download. [Kaggle rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules) and [external data restrictions](../history/external_data_sources.md) apply unchanged. No closed spectra or annotations from external vendor libraries.

Predict fewer than 10 new literal nitrogen-free ≥4 O keys across these central metabolites and ≤2 with a formula absent from Library Open v2. Require producer-declared molecular identifiers, formulas, source and acquisition metadata before expansion. Download only the ≈10.5 MB of primary files and inspect metadata statically by pinned hash. Minimum work one projected public alias and formula pass, two literal-key intersections, no molecular recomputation. Estimate 2 CPU-s, .35 GiB resident vs ~.8 CPU-s/.16 GiB floor, 1 cpujob CPU 2 GiB cap 18s. Formula parsing and missing-label fixtures <.002 CPU-h .4 GiB vs imports ~.001 CPU-h .2 GiB. No GPU.

### 2026-12-12 · Published files and supplemental diagnostic

The public Mendeley metadata lists MS2_library.db at SHA-256 4eea28e6, 8,338,432 bytes, but the file route returned HTTP 403 and the published archive API required authentication. No Mendeley data acquired. Only the [Utrecht MGF](https://zenodo.org/records/21394919/files/UU_QE_Metabolomics_Standards_Lib_noRT_public.mgf?download=1) is tested. Producer MD5 fdc4f78a3f913c9b84e4895a7678aaa6 confirmed. The declared adduct table includes 41 double-proton annotations with only 13 doubly charged scans despite all 2,324 being measured on the same system. Count assignment disagreement and the precision of precursor rounding independently of structure matching. Expect at least 28 charge disagreements. Treat disagreement conservatively and do not generate replacement annotations.

### 2026-12-12 · Omitted identities

39527 stopped at a missing connectivity identifier before writing results. 35/2,324 records entirely omit structure metadata. Count refusals explicitly and require missing identities never be assigned a key. Keep charge disagreement ahead of structural checks. Same resource bounds.

### 2026-12-12 · 39529 results

Three tests passed. On the [Utrecht export](../../data/tmp/discovery_standard_formulas_20261212/UU_QE.mgf), SHA-256 c8494b950b7b94a34ec740183d2735aa7c49d59144c677da015e3d02aad9c019, [metadata projection](../../scripts/discovery/standard_formulas.py) found 2,324 scans assigned to 99 named connectivity keys plus 35 unlabelled scans. 1,963 rows compatible at metadata level represent 89 keys, including 16 nitrogen-free with at least four oxygens. Of those 89, four literal keys lie outside all Library Open v2 raw aliases. None of the four has a novel formula or meets the oxygen criterion. 286 assignments have unsupported carrier or multiplicity, 28 a charge conflict, 35 missing identity, 12 an unsupported neutral formula. Total is measured before any physical spectrum check. No expansion to structural caching, no approval and no grade or panel reads. .38 process CPU-s, .20 CPU-s inside Scope, .246 GiB peak RSS and .151 GiB anonymous. The [official MassBank repository](https://github.com/MassBank/MassBank-data/releases) remains at the already available 2026.11 release.

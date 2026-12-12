---
date: 2026-12-12
line: discovery
arm: standard-formulas
status: running
result: unknown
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

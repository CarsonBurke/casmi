---
date: 2026-12-12
line: discovery
arm: partition-custody
status: running
result: unknown
topics: inverse, data-sources, shortcut-leakage
code: scripts/discovery/gnps_partition_audit.py
---

## 2026-12-12 · How does the new public catalogue describe its isomer sets?

Records search for partition-7 found nothing. Multiplex search found [the original licensing survey](2026-11-20_legacy_gnps-ext-gnps-libraries-as-a-library-extension-not-adopted.md), [the physical transfer diagnostic](2026-12-12_discovery_multiplex-transfer.md) and the approved [source parser](../../src/casmi/data/gnps.py). [Patan et al.](https://praj.it/papers/Patan%2B2025.pdf) and that parser identify six ALL partitions. The current [catalogue](https://library.gnps2.org/libraries) additionally lists a seventh, absent there. [GNPS policy](https://ccms-ucsd.github.io/GNPSDocumentation/downloadlibraries/) permits open deposits but states that imported records can carry separate conditions. The seventh entry has unspecified provenance, so exclude it from acquisition and use under [project restrictions](../history/external_data_sources.md) and [Kaggle rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules). Never infer rights from neighbouring deposits or the upload service.

Count only naming and attribution fields of the [public catalogue metadata](https://library.gnps2.org/api/libraries/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-7/spectra) in transit. No peak payload requests, no retention of rows, structures, identities or other source data. No access to assignments, protected spectra, training or evaluation. Check both rendered and submitted multiplicities. A row declaring zero other isomers can have several chromatographic peaks. Repeated names are assignments, not physically distinct acquisitions. Count how many literal raw first blocks already exist in the union of ordinary public Library Open v2 connected keys and raw aliases, without rekeying. Predict ≥95% use the same naming convention, ≥20% of rows declare no known isomers, ≥10% of those report multiple chromatographic peaks and >50% of declared distinct owner keys already occur in that public union.

A 103,263,994-byte JSON metadata response, streamed once in chunks. No catalogue cache on disk. Estimate 6 CPU-s, .4 GiB RSS vs ~2 CPU-s / .15 GiB floor for incremental decode, metadata projection and keyed set. Wall capped at 114s from 1–8 MB/s published transfer route. One cpujob CPU 2 GiB. Small fixture reads <.002 CPU-h .35 GiB vs ~.001 CPU-h .2 GiB imports. Zero GPU.

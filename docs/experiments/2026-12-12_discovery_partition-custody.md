---
date: 2026-12-12
line: discovery
arm: partition-custody
status: completed
result: 39433 naming only. 59,014/133,671 P7 assignments declare zero other isomers, 18,450 also one peak. 2,957/55,079 literal keys overlap public aliases. Provenance unresolved, zero admitted.
topics: inverse, data-sources, shortcut-leakage
code: scripts/discovery/gnps_partition_audit.py
---

## 2026-12-12 · How does the new public catalogue describe its isomer sets?

Records search for partition-7 found nothing. Multiplex search found [the original licensing survey](2026-11-20_legacy_gnps-ext-gnps-libraries-as-a-library-extension-not-adopted.md), [the physical transfer diagnostic](2026-12-12_discovery_multiplex-transfer.md) and the approved [source parser](../../src/casmi/data/gnps.py). [Patan et al.](https://praj.it/papers/Patan%2B2025.pdf) and that parser identify six ALL partitions. The current [catalogue](https://library.gnps2.org/libraries) additionally lists a seventh, absent there. [GNPS policy](https://ccms-ucsd.github.io/GNPSDocumentation/downloadlibraries/) permits open deposits but states that imported records can carry separate conditions. The seventh entry has unspecified provenance, so exclude it from acquisition and use under [project restrictions](../history/external_data_sources.md) and [Kaggle rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules). Never infer rights from neighbouring deposits or the upload service.

Count only naming and attribution fields of the [public catalogue metadata](https://library.gnps2.org/api/libraries/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-7/spectra) in transit. No peak payload requests, no retention of rows, structures, identities or other source data. No access to assignments, protected spectra, training or evaluation. Check both rendered and submitted multiplicities. A row declaring zero other isomers can have several chromatographic peaks. Repeated names are assignments, not physically distinct acquisitions. Count how many literal raw first blocks already exist in the union of ordinary public Library Open v2 connected keys and raw aliases, without rekeying. Predict ≥95% use the same naming convention, ≥20% of rows declare no known isomers, ≥10% of those report multiple chromatographic peaks and >50% of declared distinct owner keys already occur in that public union.

A 103,263,994-byte JSON metadata response, streamed once in chunks. No catalogue cache on disk. Estimate 6 CPU-s, .4 GiB RSS vs ~2 CPU-s / .15 GiB floor for incremental decode, metadata projection and keyed set. Wall capped at 114s from 1–8 MB/s published transfer route. One cpujob CPU 2 GiB. Small fixture reads <.002 CPU-h .35 GiB vs ~.001 CPU-h .2 GiB imports. Zero GPU.

### 2026-12-12 · Read path

Six fixture tests passed. 39432 received HTTP 403 through Python urllib. Use the advertised public URL with standard curl, which succeeded at metadata discovery. No credentials or headers. Keep the bounded stream, flat-field checks and original forecast.

### 2026-12-12 · 39433 results

[GNPS2](https://library.gnps2.org/api/libraries) lists 133,671 assignments in partition 7 dated Dec 10. [Direct catalogue read](../../scripts/discovery/gnps_partition_audit.py), SHA-256 8fbd56aeed3c2d3d4038a4f722f8794cc776764f1fcc4fe43ceec5aa5f63fda9. Every assignment reports unknown instrument. All submitted and rendered names have parseable matching counts. Of the 59,014 (44.1%) declaring zero other isomers, 21,250 (36.0%) have multiple isobaric peaks, 19,314 report zero and 18,450 report one. Across all assignments, 39,033 report zero. Authenticate this field on verified releases before assuming zero and one mean the same thing.

Only 2,957 (5.4%) of 55,079 literal keys overlap public raw aliases, far less than >50% expected. They represent 13,146 assignments. 24,625 keys are only called singleton, 1,884 receive both singleton and multiset names. 9,367 literal keys absent from public aliases are only called singleton and have at least one assignment with one peak. Re-keying or physical contact could lower this number. None of the above establishes source rights, experimental origin or the presence of a unique molecular product. Do not import partition 7. Future reconsideration requires explicit affirmative producer confirmation of rights, attribution, methods and multiplicity conventions. No metadata rows stored and no spectra taken for this study. 1.24 process CPU-s, 1.22 CPU-s inside Scope, .236 GiB peak RSS and .142 GiB anonymous.

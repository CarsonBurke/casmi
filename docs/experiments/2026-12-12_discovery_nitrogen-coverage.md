---
date: 2026-12-12
line: discovery
arm: nitrogen-coverage
status: completed
result: B4 contains 11,781 N-free owners and 169,098 scans vs FIT 326 and 5,437. Other approved local sources contribute at most 71 fresh N-free keys before complete custody. No model score.
topics: inverse, training-recipe, data-sources, instrument-shift
code: scripts/discovery/nitrogen_coverage.py
scratch: data/tmp/discovery_external_prior_20261212/
---

## 2026-12-12 · Where measured nitrogen-free structures disappear

Search for natural MassSpecGym, nitrogen coverage, low resolution, GNPS extension, GeMS and MassBank 2026.11 found [the audited supplementary sources](2026-11-24_iso-rag_open-source-c3.md), [the 2026-12-02 open release](2026-12-02_analogs_reflib-open-v2.md), [uncertainty about GeMS labels](2026-11-24_gems-pl_calibration-windows.md) and [the FIT chemistry census](2026-12-12_discovery_observed-anatomy.md). There are only 326 nitrogen-free FIT owners, 175 with four or more oxygen. Measured source value depends on admissible novel compounds and product certainty. Count the chemistry that disappears from the open, high-resolution, V4, B4 and fitted source populations, considering physical prefix and genuinely new suffix separately. Distinguish the effects of measurement filtering and identity-level exclusions. A full open-library row count is only an aggregate materials ceiling. It cannot relax any reserve, prospective or development restriction.

Look for additional open measured sources among earlier audited LIPID MAPS standards, open HMDB experimental, Enveda-180, GNPS-NIST14-MATCHES and the public November MassBank update. Use only admissible high-resolution metadata, formulas or literal atom counts on the trusted source projection. No hidden split columns or protected rosters. Require standard and metric key novelty against the complete existing library. [Prior source assessment](2026-11-24_iso-rag_open-source-c3.md) found MassSpecGym v1 and v1.5 accessions identical and all keys shared. Count this source once through the current release. GeMS has no authoritative structures and cannot enter a labelled count. No new training release or score. Predict ≥5,000 nitrogen-free single-label aggregate owners on B4, ≥1,000 oxygen-rich, ≥60% lost on the way to FIT. Expect strictly fewer than 300 nitrogen-free incremental measured owners across the additional sources before heavy-skeleton and assignment vetoes, with LIPID MAPS or MassBank largest.

CPU census via 2 CPUs 5 GiB cap 42s, expected .003 CPU-h, 2.3 GiB mapped and .9 GiB anonymous vs ~.001 CPU-h and .4 GiB from imports, signed metadata and cached identity lookups. Exact source inventories and joins replace spectrum comparisons here. Synthetic formula and spelling fixtures 1 CPU 3 GiB cap 25s, ~4 CPU-s/.55 GiB vs imports ~2 CPU-s/.3 GiB. No per-owner exports.

### 2026-12-12 · 39308 material ceiling

39304 passed spelling checks, .43 GiB anonymous. [39308](../../data/tmp/discovery_external_prior_20261212/nitrogen.json), SHA 37c4ae101d31baa67bcc456112e83eb9911195da57e4c130b80a6ec9f04082d0, compared the registered open-library and additional source metadata. 10.76 CPU-s, 2.35 GiB mapped peak RSS and .81 GiB anonymous. The aggregate ceiling includes materials unavailable to development training. The fixed FIT sample is a different role, with no subset assumption relative to B4.

| Open source projection | Measured owners | N-free | Also ≥4 O | N-free scans |
| --- | ---: | ---: | ---: | ---: |
| All recorded | 410,018 | 51,560 | 46,182 | 568,577 |
| High resolution | 407,747 | 50,881 | 45,674 | 516,787 |
| V4 | 306,710 | 25,848 | 22,087 | 205,602 |
| B4 | 242,552 | 11,781 | 9,034 | 169,098 |
| B4 prefix | 227,881 | 10,301 | 8,032 | 166,102 |
| B4 suffix | 14,671 | 1,480 | 1,002 | 2,996 |
| FIT | 70,902 | 326 | 175 | 5,437 |

B4's leading nitrogen-free source counts are GNPS 4,823 owners, SpectraVerse 2,887, RIKEN 2,848 (69,483 scans), MoNA 2,632 and Pluskal 2,392. There is overlap. The ambiguity screen explains 14,019 of 15,499 N-free V4 suffix losses while retaining almost all V4 prefix nitrogen-free owners (10,301/10,349). The existing FIT role includes 147 GNPS and 78 RIKEN N-free owners. Even a small independent selection of the measured prefix could dwarf the other additions. This requires its own custody decision and cannot inform protected comparison.

Incremental public sources with standard and metric keys absent from the complete library contribute 71 unique N-free owners, 47 also ≥4 O, before additional acquisition, family and role vetoes. No unresolved metric keys on novel raw spellings. LIPID MAPS standards contribute 42 owners on 67 scans, 30 ≥4 O, after the prior equal-count mirror screen. November MassBank contributes 29 on 176, 17 ≥4 O, without a corpus copy determination. HMDB experimental, Enveda-180 and the allowed public GNPS matched source contribute zero N-free. No newly admitted training data. Eligibility beyond source requires a separate release.

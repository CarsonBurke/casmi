---
date: 2026-12-12
line: discovery
arm: isolation-dating
status: completed
result: "42064 only 27,056 of 91,377 valid LOTUS DOI dateable. Late 2020–24 prior 2017 repeat keys 688 (406 new genus), 3,859–4,503 possible first, 7 repeat key matches in FIT."
topics: np-chemistry, catalogue-prior, shortcut-leakage, eval-protocol
code: scripts/discovery/isolation_dating.py
scratch: data/tmp/discovery_isolation_dating_20261212/
---

## 2026-12-12: isolation-dating (discovery)

Search future-isolation, temporal-reach, reference year, DOI year, rediscovery, publication date, occurrence-lineage, static plant and 42004. [Reset](../reports/opt-reset-2026-12-12.md) asks what new supervision would predict natural products. [Rollback](2026-11-09_legacy_lead-takeover-temporal-reach-of-new-natural-products.md) used DOI years, explicit NPAtlas years and CID thresholds for structural reach. [Occurrence](2026-11-28_ideate-prior_occurrence-lineage.md) and [isolation](2026-12-12_discovery_isolation-resolution.md) found little gain from counts and specificity at a single time. [42004](2026-12-12_discovery_cohort-emission.md) illustrates why a surrogate win alone is insufficient. Assess dates and support for [future reports](../ideas/future-isolation.md) before fitting anything.

Read local permitted LOTUS, COCONUT and NPAtlas reporting fields only. Normalize DOI and deduplicate across spellings and imported citations at DOI × IK14. Reject conflicting LOTUS work IDs and conflicting NPAtlas article identities. A single DOI with multiple taxa remains one report per identity. NPAtlas article year is a reference where available. Compare each publisher DOI parser in temporal_reach with explicit article years over distinct articles. Quarantine unvalidated rules (<50 papers or >2% outside ±2y), remove large deviations and ambiguous assignments, and track which events lack dates. Dates on other sources are proxies, even where the publication year agrees in this check. Treat all multi-source links as correlated. LOTUS occurrences constitute the primary natural-product evidence. COCONUT DOI only records can indicate a missing earlier report, but need not refer to isolation. Distinct DOI does not imply a new extraction, acquisition, or lab. Count manuscript and work aliases where observed.

Forecast years 2012–2014, 2016–2018, 2020–2024 on predictors ending 2009, 2013, 2017 respectively. Audit the exact events eligible for retrospective first reports (no other earlier or undated references) versus recurrence (some earlier dated), including different reported genera. Count all undated cases and the bound when missing records could precede a putative first. Denote the first indexed report as such only inside these partial files. No historical PubChem entry dates available. CID ordering proxy must be qualified, with late chemistry explicitly retained as misses if used. Count support in the [FIT-only](2026-12-11_discovery_fit-projection.md) metric key axis, without opening spectra or development owner data. Apply the [41333](2026-12-12_discovery_source-selection.md) dual mask before using reported identities. Do not use public event targets for a transferred fit unless admitted later. No evaluation rosters, no protected panels, no network.

Predict 40–75% of valid distinct LOTUS works dateable, at least two DOI rules measurable on >500 papers each with median absolute error ≤1 year, >500 distinct late repeat identities and <25% of dated LOTUS keys eligible in FIT. Profile projection and parser by reading NPAtlas plus 60k prefix each of LOTUS and COCONUT using the bounded Arrow reader from 41360. 2 CPUs 4G 39s .004 CPU-h ~1.8 GiB RSS / 1.3 anonymous vs 41360 1.23/.76 GiB plus NPAtlas and year grouping. Whole release 3 CPUs 5G 81s .014 CPU-h, 3.3 GiB RSS/2.5 anonymous vs ~6 CPU-s 41361 and ~3 CPU-s FIT/mask validation plus group joins on ~1.6M rows ~.4 GiB. Fixture one CPU 2G 27s .002 CPU-h .8 GiB RSS near project imports. Zero GPU.

42063 profile .60 scope CPU-s/4.92 inclusive, 1.44 GiB RSS/.96 anonymous. Eleven of twelve parser rules accepted. The publisher indexed 10 (10.1055) had only 26 reference overlaps, six beyond two years. Temporal reach's 10.1080 rule often runs early by two years, confirming the need for a gap. LOTUS names the plant-containing kingdom Archaeplastida, not Plantae as assumed in the profile (1304/1500 prefix lines), so correct that vocabulary before full projection. This includes algae. Require ≥1 known earlier genus for cross-genus credit. FIT is a coverage census of key-string intersections only at this step.

### 2026-12-12 · 42064 retrospective chronology

Signed issue fb16752fd7a03a0e97b464829035a40cb2613b50cdf8e60f813b4f5f29939b87. 101,040 unique valid DOI, 228 with ambiguous work, title, PMID or dates. NPAtlas supplied 13,886 unambiguous article years. Of 6,685 with year rules, 4,639 exact, 2,018 early, 6,542 within one and 16 beyond two years, including 6/26 for excluded 10.1055. Application to other taxa or journals than NPAtlas's mainly microbial reports is an assumption. Report date from year code when no explicit year, with no interval ordering within a year. 30% LOTUS dating fell below the forecast.

| Source | Distinct physical keys | Valid works | Dated works | Key-work links incl blank collapsed per key | Dated links |
|---|---:|---:|---:|---:|---:|
| LOTUS | 151885 | 91377 | 27056 | 443204 | 140214 |
| COCONUT | 479690 | 96735 | 31017 | 824945 | 161884 |
| NPAtlas | 33497 | 14041 | 13869 | 34660 | 34314 |

The table's NPAtlas dated works are determined from the signed counts field. 403,818 links shared across LOTUS and COCONUT including common blank links. Union 864,726 records across 480,073 physical prefixes, 173,599 dated. The dual W1 excluded prefix set leaves 858,755. Completely undated keys matter for the first-report interpretation. Article sparsity gets severe in the tail. 4,487 retained LOTUS links dated 2014, 1,303 in 2022 (1,145 with explicit NPAtlas date), 200 in 2023 and 40 in 2024. A departure from stable ascertainment, even if the underlying event rate were stable.

| Earlier through → target | Works | Events | Distinct keys | Earlier LOTUS / plus other genus | First strict–upper | Repeat FIT key matches |
|---|---:|---:|---:|---:|---:|---:|
| 2009 → 2012–14 | 2851 | 12941 | 10640 | 3130 / 1964 | 5302–7108 | 20 |
| 2013 → 2016–18 | 2403 | 11992 | 10218 | 2602 / 1596 | 5762–7296 | 16 |
| 2017 → 2020–24 | 1546 | 5463 | 5290 | 688 / 406 | 3859–4503 | 7 |

First upper means no earlier dated entry in the three files including intervening years. Strict excludes any unresolved date including blanks. Neither establishes global novelty. Cross-genus counts require a named new genus against some earlier named genus. The overlap check joins the physical publication prefix to the FIT metric string. It is not a certified molecule crosswalk. Only 20, 16 and 7 recurrence matches before filtering for rivals, aliases and family imply little empirical scope for a transferred supervised training run. Use a parameter-free posterior update with no cross-identity fitted parameters for transfer. The proof of FIT disjointness for 18,038 receivers alone would not certify the three v13 archives.

42064 8.52 scope CPU-s, 12.78 inclusive, peak 4.09 GiB RSS/1.63 anonymous. RSS exceeded prediction with the signed key, authority and mask mappings. 42065 two fixture checks passed, .57 GiB anonymous. Retain 13,479,619 bytes masked ledger and issue in scratch.

Correction from counts.atlas.dated_works in 42064. The NPAtlas table cell transposed the digits of 13,886. The body and signed file have the correct count.

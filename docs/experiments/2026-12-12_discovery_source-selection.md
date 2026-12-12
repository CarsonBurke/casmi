---
date: 2026-12-12
line: discovery
arm: source-selection
status: running
result: unknown
topics: catalogue-prior, popularity, prior-shift, dev-panels
code: scripts/discovery/source_selection*.py
scratch: data/tmp/discovery_source_selection_20261212/
---

## 2026-12-12 · A raw count does not distinguish registry entries from repeated names

Search synonym, supplier, depositor, vendor, CAS registry, UNII. [38689–91](2026-12-12_discovery_transfer-prior.md) held synonym AUC .756 and [count channels](2026-11-28_ideate-prior_count-channels.md) H1 knockout costs .119. [Naming versus reporting](2026-11-28_ideate-prior_naming-vs-reporting.md) synonym tilt +.01148 H1 but negative W1 and NP500. [Rethink](2026-11-20_legacy_rethink-frame-label-audit-dedupe-salts-depositors-rank-shape.md) found broad NP supplier effects entangled with popularity, [F1](2026-11-23_ideate_selection-and-ionisation-falsifiers.md) correctly withdrew on vendor plates. No direct registration-number age or word-shape experiment found. Test [registration evidence](../ideas/registration-evidence.md) alongside the [physical sample prior](../ideas/physical-sample-prior.md).

Use only local, public October PubChem CID-InChI-Key, CID-Synonym-filtered, SID-Map and Source-Names. No spectra or supplier library, no query text or overlap with a spectral database as evidence. Aggregate across exact first-block InChIKey matches. An IK14 can contain multiple stereo forms and some drawings excluded from db/structures. Count only numeric aliases passing a CAS-format checksum and distinguish coarse number ranges, a registration sequence proxy without asserting date or uniqueness. Identify short and ordinary word forms by shape, never fit tokens, hand-select individual names or use spectrum source codes. Whitelist chemical registries and suppliers from Source-Names excluding known plates (MCE, Selleck, Prestwick, NIH and Enamine), all spectral sources and database labels. A catalogue deposit does not establish availability or that a lab measured a compound. Use suppliers as a secondary arm. Plate overlaps may remain.

Acquire candidates without answer lookup. [41148](2026-12-12_discovery_physical-list-calibration.md) signed FIT top 16 nominees, plus [41244–46](2026-12-12_discovery_retrieval-free.md) exact v13 member positions W1 raw 845, H1 154 and NP500 500, plus full 41019 prospective database competition 1,438. W1 keep blocklist and metadata off all generated or written hypotheses lacking catalogue membership. Enforce physical and metric mask before applying the prior. No reserve or protected panel. No held labels used for fitting. Fit a conditional logit on FIT to estimate incremental log odds beyond incumbent counts, flags and spectral retrieval, keep a count-only control and isolate source indicators. Evaluate the frozen increment within same-formula member positions only, verified control RR and family-paired simultaneous bands. All historical v13 replays have development exposure. No promotion. Forecast prospective held NLL improvement over counts .005–.03, +.008 H1, +.002 NP500, +.001 W1, all RR lower intervals ≤0. Lock final features and scales before fitting.

Projection cost. Same source compression and membership joins as 11/20 rethink run 2 (153 CPU-s on 11 GB, .47 GiB anon for 51k matched CIDs). ~2M physical names, allowlisted SIDs and max ~5M matched CIDs. Sequential streaming SQL with small hash lookups on the right, extract integer evidence before the group reduction. Estimate .07–.12 CPU-h, 3.2 GiB RSS / 2.1 anonymous, floor ~140 CPU-s compressed scans and ~.8 GiB for hashes, joins and imports. Use 4 CPU 5G 248s; all spill under own scratch. Before full pass profile first 2M rows per gzip, actual proposal axes and output shape 3 CPUs 4G 49s .008 CPU-h 2.7 GiB RSS vs menu verification ~6s and 1.2 GiB. Fixtures 1 CPU 2G 24s .002 CPU-h, 1.0 GiB RSS vs imports .5. No GPU.

### 2026-12-12 · 41310 partial archive throughput

1,333,060 unique candidate IK14s. 3.38s roster, 2M records from each public table produced 134,521 CID matches, 4,974 keys with names and no matching whitelisted source in that partial join. Profile 5.25 scoped CPU-s, ~10s incl imports, 2.43 GiB RSS / .85 anonymous. Proceed with the registered full budget, floor ~145 CPU-s plus 12.0 GB hashing and aggregation. An empty supplier join in the full release would trigger an extraction audit.

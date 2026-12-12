---
date: 2026-12-12
line: discovery
arm: analog-sites
status: completed
result: "39169 measured donors admit exact-grammar formula changes for 398/845 history and 825/1438 prospective. 161 and 358 with site contrast at declared ±5 ppm or 1 mDa. Topology untested."
topics: analogs, library-matching, generation, architecture
code: scripts/discovery/analog_memory_sites.py
scratch: data/tmp/discovery_analog_raw_20261212/sites/
---

## 2026-12-12 · Route measured support to a particular edit

Records search for localization, in-context-library, donor and attachment-shift found [39074](2026-12-12_discovery_analog-anchors.md), [localized analog maps](2026-11-24_analog-ctx_mapped-fragments.md), [site-diff](2026-11-26_codex-modifinder-align_site-diff.md), [second donor](2026-11-25_w1-autopsy_donor-edit-alignment.md), [nested support](2026-11-28_ideate-reach_nested-fragment-localization.md), [same-class attachment](2026-12-11_discovery_attachment-rank.md), and [context reader](2026-12-12_discovery_context-reader.md). Previous atom mapping on 101 np500 pairs changed tie-adjusted accuracy by −.025 with interval spanning zero. One-edit nominations succeeded with multiple measured sources. The 18,038 supplied-composition analog diagnostic retained a positive conditional slope only for localized support and broad drawing similarity. Unknown whether the observed site of change adds information, whether preferences survive ambiguous assignments, and whether the actual target edit is reachable.

Route all [38920/21](2026-12-12_discovery_analog-raw.md) measured matches to the native positions of the parent drawing, independent of available products. For direct correspondences, retained atoms disfavor a change. For shifted correspondences, complementary atoms disfavor a change. Each peak receives one allocation across the competing hypotheses. Omit orientation when both direct and shifted could align the same pair. Average possible origins by residual reliability, retain symmetric alternatives, and compare against the uniform-site expectation. No formula filter from labels. Use all represented active formula branches admitting zero, one addition, one deletion or one exchange of a non-H atom. Hydrogen feasibility and topology remain with the exact writer. Branch eligibility is an upper bound on production, since two topology-consistent candidates could still share a site.

On the same 845 history and 1,438 prospective raw owners, predict .15–.45 admit at least one measured supplier within the formula bound, .05–.20 with resolvable nonzero site contrast. Measure support and availability only here, without touching identities or outcomes. A donor-only completion route can recover molecules absent from all catalogues. The limited donor count and fragmented molecules omitted by the bridge operator are the two most likely bottlenecks.

Reuse signed donors, assigned raw pair axes, physical graph masks, formula index and owner ordering. CPU-only. Three orientation, multiplicity and formula checks plus malformed fixtures forecast .002 CPU-h, .7 GiB RSS versus .0005 CPU-h and .3 GiB minimum imports. Admission 1 CPU 3 GiB 35 s. Profile the complete history and prospective path in one issue with an internal warm repeated history projection before publication. The two raw roles together contain at most 18,264 parents and 1.75M aligned pairs, 9.36 MiB for raw site weights. Forecast .004 CPU-h 1.9 GiB RSS, 1.1 GiB anonymous. Minimum .0012 CPU-h signed verifications and .6 GiB imports plus signed library views. Admission 2 CPUs 4 GiB 48 s. No GPU.

39132 passed three combined checks with .43 GiB anonymous. [39128's graph upper bound](2026-12-12_discovery_novel-witness.md) reports formulas absent even from the represented index. Before issuing, expose the same edge search on arbitrary proposed compositions, retaining the externally supplied row ordinal. The predeclared availability numbers remain about the represented inventory only.

### 2026-12-12 · Include compositions absent from the index

39144 issued [history](../../data/tmp/discovery_analog_raw_20261212/sites/history/receipt.json) b9dff9d4 and [prospective](../../data/tmp/discovery_analog_raw_20261212/sites/prospective/receipt.json) bc54272b with bitwise repetition of the history projection at .00691 s warm, 2.322 s cold. 5,850/6,744 and 10,468/11,399 matched parents retain oriented support. 25 and 62 have at least one unresolved orientation. No banned parents. Physical IDs refer to the literal signed drawing in graph_cache, typically outside the isomer-store prefix (6,724 and 11,330). 585/845 and 1,192/1,438 owners admit a composition displacement under the broad non-H condition, 561 and 1,159 with contrast above 1e-6. Both clear the forecasts by large margins. An arbitrary hydrogen shift and a mean 758 and 698 competing formula branches per owner respectively make this a weak test. Peak 2.84 GiB RSS, 2.28 GiB anonymous for 11.36 CPU-s. Both memory figures exceed predictions. The product of 1,003,643 raw branches by eight donors and 16 elements created several copies of a 245 MiB array. Never expand this product in the writer.

Instead intersect mass-shift intervals of [the exact local grammar](../../src/casmi/inverse/local_transduction.py) with individual donor and acquisition pairs. Use the same observation channels and likelihood pool as [observed_search](../../src/casmi/inverse/observed_search.py). Expose all branch rows for the writer, including compositions absent from the index, and evaluate owner support before topology. Forecast .20–.50 with at least one nonzero orientation and admissible hydrogen displacement, .10–.35 at ±5 ppm or 1 mDa from the declared channel. Verify original broad counts in bounded slices and validate arbitrary formula proposals against the signed site API. Two CPU 3 GiB 46s, .003 CPU-h, 1.6 GiB RSS, 1.2 GiB anonymous forecast, floor .001 CPU-h, .6 GiB imports and signed raw observation views. No GPU. Test arithmetic with one CPU 3 GiB 32 s .001 CPU-h and .6 GiB RSS vs .0004 CPU-h and .3 GiB imports.

### 2026-12-12 · Sparse measured displacement

39164 passed two multi-carrier, empty and malformed cases. 39169 [report](../../data/tmp/discovery_analog_raw_20261212/sites/grammar.json) verified all proposed compositions against single-atom displacements and all represented counts against 39144. Bounded physical branches at 16,384 per slice reduced peak RSS to 1.38 GiB and anonymous usage to .85 GiB over 6.83 CPU-s including the independent verification. The direct writer interface [edits](../../scripts/discovery/analog_memory_routes.py) takes .103 and .393 s on the two roles with the actual observation parser. Its moves carry the native atom axis of the literal measured parent. The registry separates absent owners from padded slots.

| Physical opportunity | History 845 | Prospective 1438 |
|---|---:|---:|
| Parent and rule combinations | 1,532 | 3,126 |
| Owners with compatible mass | 398 | 825 |
| Owners with site contrast | 382 | 794 |
| Declared within ±5 ppm or 1 mDa | 166 | 370 |
| Declared tight and site contrast | 161 | 358 |
| Above and site contrast >.01 | 150 | 342 |
| Unrepresented in original active routes | 13 | 25 |
| Unrepresented, tight with site contrast | 0 | 1 |

The prospective site-contrast fraction .552 exceeds the .50 forecast. Both tight fractions (.191 and .249) lie in the forecast range. Availability falls sharply when enforcing the declared carrier. Although the route works without any represented formula, only one tight opportunity with a nonzero contrast was outside the represented index across both panels. Missing parents could prevent reaching the catalogue-absent formulas found by [39128](2026-12-12_discovery_novel-witness.md). No answer reads, candidate generation or coverage claims in this arm.

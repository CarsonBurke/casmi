---
date: 2026-11-25
line: omni-np
arm: heavy-fragment-support
status: completed
result: Bounded third cuts and four local neutral losses add zero tight-window exclusive retained TIC on 91 adverse NP500 and 47 adverse H1 heavy same-formula pairs. The +.005 support gate misses.
topics: omni, forward-model, np-chemistry, spectrum-density, eval-protocol
---

## 2026-11-25 · New fragment support in heavy natural products

The [fallback census](2026-11-25_omni-np_engine-a-conserved.md) found that either drawing uses lower-cut fallback on 15/61 NP500 and 15/38 H1 adverse V4 LL pairs at ≥650 Da. Many heavy errors have full native cut depth. [Matched forward simulation](2026-11-24_simdata_matched-forward-read.md) found that an earlier rearrangement mixture beat its acquisition-only comparator on H1 while trailing the native incumbent. The [clean-sheet audit](../history/redteam-clean-sheet-2026-11-25.md) identifies the native water-only palette. The measurable first question is whether chemically restricted new support helps measured truth peaks more than it expands the same rival's support.

**Prediction before reading.** At ≥550 Da choose the best finite V4 LL physical truth drawing and highest distinct metric-key rival with the same formula when present. Record mixed-formula fallback separately. Both sides get exactly the original scans, peak cap and ion eligibility from the signed packs. Preserve native coverage and verify its edge count per acquisition and drawing. For status-1 drawings add bounded three-cut subsets with at least two of the top 16 labile bonds, prioritizing non-ring heteroatom single bonds and carbonyl-adjacent single C–C bonds, with at most 512 enumerated component draws. In separate arms permit CO, CO2, NH3 and CH3OH loss only with a graph-local pendant witness near a native cut, a retained connected product, and a concrete local H transfer where needed. Read applicable signed monoisotopic ion forms, deduplicating against the native ion palette by charged composition and the native occupied peaks. Keep original isotope competition in the denominator. Hexose, pentose and other loss chemistry remain outside this conservative first palette.

Compare net truth-minus-rival newly exclusive peak weight under the native 30 ppm/.003 Da and narrow 5 ppm/.001 Da windows, with retained sqrt, retained linear and full raw linear intensity. Summarize per scan and per query, with panels, mass, fallback, same-formula and adverse-margin strata. Expect a positive tight-window mean on the adverse same-formula NP500 cohort, especially around status-1 geometry, and more two-sided additions in H1. The practical gate for adding an arm to a learned model is at least +.005 net tight-window native-linear weight on adverse same-formula pairs in at least one panel, with no deficit >.005 in the other, and the same sign in the broad-window counterpart. Treat smaller changes and narrow, sparse positive strata as evidence for restricting support. A chemically possible mass match gives no direct measurement of its abundance or the correctness of its mechanism.

**Compute before running.** Reuse the existing signed packed molecules, exact drawing cache when needed and the registered raw spectra. Forecast up to 250 fixed pairs, 500 drawing roles and 5,000 matched drawing–scan instances, 40–165 CPU-s (floor 25–35), 1.4–2.7 GiB host (floor .8) and zero GPU. Use a 3.5 GiB cap and two CPU slots with 285s admission limit. The focused chemistry and coverage fixtures have a separate 95s cap at 2.5 GiB and two slots, forecast 7–22 CPU-s (floor 4), .7–1.4 GiB host (floor .55), and zero GPU.

### 2026-11-25 · CPU geometry validation

CPU `26321` passed four fixtures at .57 GiB anon over 9 wall-s. The H1 pack has a signed named molecule-store generation. The older NP500 pack binds the historical verifier table and its packed and spectrum archive paths; the audit additionally hashes every drawing slice it reads.

### 2026-11-25 · Added support misses the registered gate

CPU `26322` signed all baseline counts across 3,782 matched drawing–scan instances, with 29 wall-s, 32.17 scoped CPU-s, 1.03 GiB sampled anon, and 3.33 GiB including file cache. H1 has all 49 heavy truth/rival pairs, with 476 physical spectra. NP500 has 161 finite truth/rival pairs among 166 heavy queries, with 1,415 physical spectra. Three NP500 drawings lacked available exact neutral geometry. The eligible comparison uses 158 NP500 pairs and 49 H1 pairs, all same-formula. It preserves 91 and 47 adverse pairs, respectively, including 15 actual fallback cases in each adverse subset.

| Adverse pairs | Added support | Newly covered retained TIC, truth / rival, native window | Net exclusive retained TIC, native / tight windows |
| --- | --- | ---: | ---: |
| NP500, 91 | Bounded third cuts | 0 / 0 | 0 / 0 |
| NP500, 91 | Four local losses | 0 / .00000192 | −.00000192 / 0 |
| H1, 47 | Bounded third cuts | 0 / 0 | 0 / 0 |
| H1, 47 | Four local losses | .000795 / .000795 | 0 / 0 |

At the tight window the combined arm has zero net exclusive weight in both adverse panels, versus the registered +.005 threshold. H1's local losses cover the same new peaks on both sides, including .00247 retained TIC on each side in the 15 adverse fallback pairs. Third cuts add zero new adverse-pair retained TIC at both tolerances. On all 158 eligible NP500 pairs, the tight-window third-cut lift is +.00000373, from one pair already correctly ordered. The cap bound 29 H1 and 48 NP500 drawing roles. These results close the proposed bounded enumeration and pendant-loss arm. They leave other mechanisms, broader cleavage policies, and differing intensities on already-supported peaks open. Do not allocate a GPU fit to this arm.

[Input and output proof](../../data/tmp/omni_engine_a_20261125/heavy-support/manifest.json) · [Paired results](../../data/tmp/omni_engine_a_20261125/heavy-support/summary.parquet)

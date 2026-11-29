---
date: 2026-11-28
line: ideate-reach
arm: same-carrier-complement
status: completed
result: "11/131 routed z_np residuals have a complementary same-carrier true pair, 13 have a rival pair, and four are truth-only against at least one rival. Same-view paired advantage +.0036 [−.0236,+.0297]."
topics: c3-absent-truth, forward-model, spectrum-density
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Prediction before paired product read

The [opposite-polarity W1 assay](2026-11-28_ideate-order_opposite-polarity-cut.md)
found 18 true-axis one-cut witnesses in 258 native scan pairs and
zero exclusive votes. [Catalogue fragment complement](2026-11-24_c3-evolve_fragment-complement-selection.md)
generated few z_np truths even before ranking. Ask whether two observed
complementary product ions from independent precursor molecules under
the same protonated carrier provide more coverage among unreached
structures. This tests directly whether a measured two-sided partition
can anchor composition and connectivity. The particles can fragment in
the same acquisition, or one side can occur in another independent
scan. It does not require an alternate polarity or emission of both
charged products from one individual precursor ion.

Reuse the frozen 131 routed V5/MSG misses, their fixed same-formula K4
rivals, and the 100 native matched right/foreign protonated views.
For each proposed drawing read only cached one-cut complementary
component masks. Each theoretical ion gets a proton; allow integer
hydrogen transfers of up to three between the two sides, preserving
total hydrogen. Require two distinct ion masses with both seen among
the observed top 32 at 5 ppm / 1 mDa and no isolation-precursor region.
Test matched foreign spectra and paired shifts of ±.033 Da in opposite
directions, preserving the theoretical sum. Input specimen and candidate
menus are fixed before fragment scoring. Measure both individual views
and disjoint scan pairs within each query. Group by query and bootstrap
families. This inserted-truth diagnostic has no proposal or ranking credit.
A match is a compatible explanation with chance and rearrangement
alternatives, even under both controls.

Predict 4–20 queries with a same-scan true-drawing complement, fewer
than ten with any real exclusive truth-versus-rival complement, and
fewer than ten new true-drawing opportunities across separate scans.
Advance only with ≥20 robust right-spectrum queries and a positive
paired lower interval over the score on foreign views. At .50 net RR,
20/204 projects +.0098–.0132. Prior P(+.01)=5% given the different
polarity null and weaker known core assay. If coverage fails, keep
optional compositional cues only and retire a hard complementary anchor.

Forecast 5–20 CPU-s, floor ~4 for cached fragment projections and 200
native views, ≤1.2 GiB anon. One CPU, 2.5 GiB cap, 75s. No fit, cache
fills or GPU.

### 2026-11-28 · Result

All 368 drawings resolve in cache. The single-view test has 58
comparable queries. Actual scans co-observe a true one-cut product
pair in 11, a rival pair in 13. Four queries have a truth-only pair
for at least one frozen rival, and two a rival-only pair. These sets
can overlap across rival pairs. Foreign views have zero for either
drawing. A shifted same-sum control hits two true and one rival
queries. The paired right-minus-foreign accuracy excess is +.0036
[−.0236,+.0297], identical after the shift correction.

Only eight owners provide two comparably matched independent views.
Disjoint scan pairing supplies a true pair for six, all already
observed in the single-scan assay. Its paired excess is +.0260
[0,+.0625], with two exclusive truths and no exclusive rival.
All three forecasts hold and the 20-query gate fails. Most observed
complements signal a fragmentation channel shared by competing
graphs. Even treating all 11 as convertible at .50 net RR implies
+.0054–.0073. Using the four exclusive truth endpoints reduces that
optimistic projection to +.0020–.0026.

CPU 29958 used 5.32 CPU-s and .665 GiB anon. Registered aggregate
receipt: `same-carrier-complement.json`.

Failure locus: inputs for a discriminative hard anchor

---
date: 2026-11-28
line: ideate-reach
arm: nested-fragment-localization
status: completed
result: "Full 368-drawing reach probe yields 13/131 qualified z_np query pairs. Equal-marginal nested-origin pair accuracy .423 right vs .554 foreign, difference −.131 [−.465,+.231]; same-ring difference −.216 [−.561,+.155]. Fails the coverage and positive-localization gates."
topics: generation, forward-model, c3-absent-truth, eval-protocol
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Prediction before scoring

The [assembly attachment study](2026-11-19_legacy_assembly-attachment-test-does-the-spectrum-pick-the-true.md)
looked for the true join given true parts. It missed its added head's gain target.
The [fixed-core audit](2026-11-28_ideate-reach_fragment-localization-challenge.md)
finds too few exact retrieved pieces. The chemistry here uses nesting of small ambiguous
fragment origins, with no known part or assigned site. A connected neutral-loss path can
discard candidate explanations even where each endpoint mass is individually matched.

Use up to four clean V5 K48 same-formula rival keys by their archived rank on the 131
correctly top-five-routed z_np residuals. Report ring-count agreement but do not select
on it. Insert the known truth for the pair-only diagnosis. Use saved foreign match
ordinals from the [formula swap](2026-11-25_c3-iterate_formula-loss-graph.md), only
paired-use positive protonated views within 2% precursor mass and the same domain.
Use the min precursor to select peaks. On each real or foreign view enumerate the
predeclared common neutral loss links. Keep only links whose two peaks both match
at least one native origin in both drawings. Reuse cached fragment masks, match a
protonated mass with the native ±3 H transfer and no water additions, and compute
the fraction of possible origin pairs with strictly nested heavy atoms. Subtract the
nesting probability of uniformly relabelled atoms within each heavy element. Average
votes by rival, acquisition and query. Accidental common losses and bounded origin
geometry may reduce signal. This tests plausibility of a graph-local read conditional
on identical peaks and exact formula. It gives no reach credit for inserted truths.

Predict at least 35 of 131 bags retain a right/foreign comparison, observed-spectrum
pair accuracy above .55 and a right-minus-foreign accuracy difference of at least
+.06 after the composition-only nesting control. To advance, require 35 qualified
pairs of query outcomes and a positive lower family-bootstrap bound, with a positive
signal also on same-ring-count rivals. If capacity fails or the interval crosses
zero, stop this implementation as evidence for a broad standalone route. Weaker
states can still contain transferable joint signal.

The minimum is one indexed graph gather, two short peak matches per drawing and
an origin containment reduction per shared link. Forecast 8–60 CPU-s (floor ~5)
and .7–1.4 GiB anon (floor .45), one CPU and 2 GiB cap through cpujob with a 110 s
attempt. Keep cache misses explicit and do not build geometry during this read.
Zero GPU and no fits.

### Cache binding correction

Initial CPU 29851 bound 74 paired bags with 368 requested drawings but resolved zero
geometry rows. The source tree was deliberately bound to this worktree, which also made the
cache default point into its otherwise empty local data directory. Repeat with the signed main
cache root explicitly bound. The initial run is a coverage failure before any localization
scores. Preserve the same protocol and prediction and avoid further worktree-local caches.

### Cache-only pilot and coverage completion

CPU 29852 resolves 204/368 requested drawings in the shared cache. The supported
subset has 10 qualified query pairs, right .410 versus foreign .583, difference
−.174 [−.492, +.179]. Same-ring pairs yield −.157 [−.478, +.196]. These intervals are
wide and cache admission may select easy structures. Complete the same 164 missing
drawing records in the existing fragment cache, using its drawn-graph store, and
repeat the identical frozen test. Predict 12–24 qualifying queries after the fill,
still short of 35 because most real/foreign edge sets lack simultaneous
mass support. Preserve the 35-query gate and the right-spectrum predictions.
Use one CPU and 2.5 GiB under cpujob, 140 s for 8–70 CPU-s expected, floor ~6 CPU-s
for the indexed misses and score replay. One process touches each missing drawing
once and persists it only in the existing cache. Zero GPU and no fits.

### Full cache read

All 368 requested drawings resolve after the scoped geometry fill. There are 100
same-ion matched views over 80 residual queries, with rival slates on 74 bags.
Only 13 bags have at least one rival with an eligible edge on both the measured
and matched foreign view, giving 82 drawing-view comparisons. The query-averaged
pair accuracy is .423 right and .554 foreign, delta −.131 [−.465,+.231].
The same-ring subset yields 11 bags and 73 comparisons, .409 versus .625, delta
−.216 [−.561,+.155]. Ties count half. Intervals resample scaffold families.

The predicted original coverage, absolute accuracy and paired specificity gates
all miss. The revised prediction of 12–24 qualified queries holds after filling
geometry. This is a small test with wide uncertainty. It rejects this fixed
edge vocabulary and hard requirement for bilateral marginal support as an
incremental standalone mechanism. An open objective that learns varied neutral
losses or takes partly unmatched edges remains untested. The main mechanism
has yet to show direct graph-local signal under fixed formula; revise its
subjective +.02 probability downward. [Full receipt](../../data/tmp/ideate_reach_20261128/nested-fragments.json)
· [Cache-only pilot](../../data/tmp/ideate_reach_20261128/nested-fragments-cache-only.json)

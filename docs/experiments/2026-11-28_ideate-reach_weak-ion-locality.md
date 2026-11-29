---
date: 2026-11-28
line: ideate-reach
arm: weak-ion-locality
status: completed
result: "z_np routed residuals: 21 paired queries have ions at ranks 41–128, raw paired accuracy +.021 [−.084,+.127] and density-controlled −.018. Six queries beyond 128, no measured discrimination."
topics: c3-absent-truth, forward-model
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Prediction before read

The [inseparable-isomer study](2026-11-22_omnirow_isomer-discriminator.md)
found within-cap weak-peak information on W1, while
[omni-p512](2026-11-20_omni2_omni-p512-against-omni-kin2-512-against-128-peaks-gpu.md)
found no W1 gain from reading beyond 128. Test whether weak ions can distinguish
local graph completions on the 131 correctly routed V5/MSG z_np residuals.
This differs from cap scaling and from nested loss adjacency: marginal
graph-derived ion masses vote after the major ions fail to separate a
fixed truth and same-formula wrong drawing.

Reuse the frozen K4 rivals and same-adduct, domain and formula-matched
foreign view assignment. A view needs eight eligible positive ions in
the band below the common precursor window and at most .10 absolute
truth-minus-rival match fraction across the top 40 in each view. Compare
right versus foreign pair accuracy, counting ties as half. Check adjacent
nominal-mass controls at ±1 Da, exact head equality, and same-cycle rivals.
Summarise by query and bootstrap query families. Truth-side drawings enter
only this late diagnostic. It supplies zero generation or board credit.

Predict at least 35 jointly eligible queries in ranks 41–128 and a paired
right-view accuracy excess of at least .05. Continue only if the paired
95% family bootstrap has positive lower bound, corrected accuracy agrees,
and the same-cycle excess stays positive. Predict 20 or fewer jointly
eligible queries past rank 128 and no positive paired lower bound there.
If the first gate passes, 35/204 queries at .20 net RR imply about
+.0069–.0093 on the hidden board by source weight alone. Rounded upper
stretch at .30 net RR is +.0103–.0139. Prior P(+.01)=8%. No fitting.

Forecast 6–30 CPU-s, floor ~4 CPU-s for existing graph reads and native
peak projection. One CPU, 2.5 GiB cap, 90s limit, anon ≤1.4 GiB.

### 2026-11-28 · Result

All 368 candidate graphs resolve. The 100 paired native views yield 21 eligible
queries in ranks 41–128. Right and foreign accuracies are .535 and .515,
paired +.021 [−.084,+.127]. The nominal mass control gives −.018, and the
same-cycle control gives +.024 [−.084,+.129]. Exactly equal head fits leave
only nine queries and give +.058 [−.151,+.287]. There are six paired queries
past rank 128, with +.156 [−.177,+.552]. Since only 21 physically had enough
ions at 41–128 before filtering on drawing fit, the coverage miss cannot be
recovered by changing the drawing gate. The head same-cycle interval is
positive on raw mass matches but crosses zero after the density control.
This exploratory head read cannot rescue the tail hypothesis.

For the observed 21 queries, even .30 net RR would imply only
+.0062–.0083 at .20–.27 hidden weight. This is conditional on representative
coverage and successful graph completion. CPU 29902 used 5.50 CPU-s and
.654 GiB anon. Registered receipt: `weak-ion-tail.json`.

Failure locus: inputs

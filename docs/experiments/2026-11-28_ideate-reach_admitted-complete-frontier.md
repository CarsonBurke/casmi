---
date: 2026-11-28
line: ideate-reach
arm: admitted-complete-frontier
status: completed
result: "Complete signed ≤6 pair frontier finds 5 near / 161 far / 27 unresolved z_np V5 misses, 3/150/21 after MSG, and 31/326/59 W1 C3 historical parent misses. Pair-specific search caps preserve unresolved counts."
topics: c3-absent-truth, editsearch-guided, retrieval-recall
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Prediction before complete six-edit threshold replay

The corrected [categorical projection](2026-11-28_ideate-reach_whole-roster-graph-bounds.md)
has 2,823 retained pairs over all z_np and 27,143 over disjoint W1 C3.
[Shortlist verification](2026-11-28_ideate-reach_admitted-near-frontier.md)
took .954 CPU-s for 695 graph comparisons. The pre-release input count
therefore justifies an exhaustive six-edit frontier instead of another
retrieved shortlist. This closes the unknown near-donor part of the
original characterization when the bounded kernel certifies it.

Use exactly the corrected signed NP roster and drawn graph representation.
For V5 K48 z_np misses and historical W1 parent misses, recover every
categorically possible donor at six. Check the full cardinality against
the original signed graph bound. Visit the best known lower-bound
candidates first, then all other survivors. Reuse validated extrema
from the prior reads. Evaluate with the same 30,000-node bound per
pair, preserving any incomplete certificate on timeout. Early exit
only on a global lower–upper equality. Give counts at cutoffs 2, 4,
6 before and after MassSpecGym. Spot check coarse-bound parity and
never replace a prior valid lower or upper with a weaker bound. Leave
true distances above six bounded rather than extrapolated. This oracle
condition has zero release or retrieval credit.

Predict zero to five further z_np V5 residuals with a witness at six,
fewer than eight unresolved after exhausting the frontier, and 18–75
W1 misses with a verified near neighbour, with at least 10 above the
Morgan K4 yield. Keep board interest only if at least 25 z_np residuals
beyond both V5 and MSG are verifiably near, or if the W1 near cohort
can support an independent tractable blind repair test under current
roles. At .39 C3 weight, 64 additional W1 C3 queries at .30 net RR
across 739 imply about +.0101. Prior P(+.01)=3% for strict admitted
z_np and 8% for W1 proxy, conditional on a defined transfer mechanism.

Forecast 35–140 CPU-s total, floor ~22 for signed graph projection and
all possible rows. Limit solving to 180 CPU-s. Use two CPUs for sparse
graph screening and one solve loop, shared mapped cache, 4 GiB cap,
and 230s wall. No fit, GPU, external data or new graph builds.

### 2026-11-28 · Result

The complete sparse reprojection matches all 283 active query
cardinalities, totaling 10,586 pairs. Before pruning by existing
certificates the frontiers are 2,823 pairs on all z_np and 27,143 on
all disjoint W1 C3. The exact pass evaluates 7,557 pairs. No query
hits the aggregate loop cap. The per-pair branch cap still leaves
unresolved distances.

| Cohort | n | Cutoff | Feasible at/below | Certified above | Unresolved |
|---|---:|---:|---:|---:|---:|
| z_np V5 misses | 193 | 2 | 0 | 190 | 3 |
| z_np V5 misses | 193 | 4 | 3 | 174 | 16 |
| z_np V5 misses | 193 | 6 | 5 | 161 | 27 |
| z_np V5/MSG misses | 174 | 2 | 0 | 172 | 2 |
| z_np V5/MSG misses | 174 | 4 | 1 | 160 | 13 |
| z_np V5/MSG misses | 174 | 6 | 3 | 150 | 21 |
| W1 C3 historical parent misses | 416 | 2 | 0 | 408 | 8 |
| W1 C3 historical parent misses | 416 | 4 | 14 | 376 | 26 |
| W1 C3 historical parent misses | 416 | 6 | 31 | 326 | 59 |

Global near distances are exactly known for four z_np V5 misses, two
of which are beyond MSG, and 19 W1 misses. The one new z_np upper
witness changes one heavy atom, two bonds and two hydrogen/charge
labels. The W1 proof adds 13 witnesses beyond the first four Morgan
neighbours. Seven of those 13 conserve all heavy atoms. The other six
need one or two atom changes. The counts do not specify a named
reaction or its applicability.

One additional z_np witness and 31 W1 near witnesses fall within the
forecast. The fewer-than-eight unresolved forecast misses. Even if
all 21 unresolved post-MSG z_np queries were within six, the maximum
24 candidates at .30 net RR would contribute +.0071–.0095. On
observed support, the three post-MSG near queries give +.0009–.0012
and all 31 W1 admitted witnesses give +.0049 at .30 net RR. W1
is an upper-case historical proxy before clean Writer overlap. The
strict z_np input gate fails even closing every unresolved pair in
its favor. No further exact solver depth is needed for that decision.

CPU 29941 used 26.42 CPU-s and .808 GiB anon, 6.87 CPU-s in
post-index comparison and reductions. Scope fell below forecast.
The registered `admitted-complete-frontier.json` receipt binds
drawings and the interval tape.

Failure locus: inputs for short edits from the strict admitted roster

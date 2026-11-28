---
date: 2026-11-28
line: ranker-union
arm: c3-reach-vs-order
status: completed
result: "W1 disjoint C3, 739 queries: 416 have no legal generated truth on the signed shelf, 6 below 25, 76 at 2–25 and 241 first. Proposal .43708 [.39356,.48139], ranking-only ceiling gain .07679 [.06082,.09398] C3 MRR."
topics: c3-absent-truth, retrieval-recall, neural-ranker, writer, eval-protocol
parent: 2026-11-28_ranker-union_incumbent-shelf-replay.md
scratch: data/tmp/ranker_union_20261128/incumbent-plus/c3-reach-vs-order.json
---

## 2026-11-28: c3-reach-vs-order (ranker-union)

Decompose the signed Stage2-v5.3 W1 donor-disjoint C3 score into
no generated truth on shelf, generated truth below 25, ranks 2–25,
and first. Bind the independent generated or guided witness and
collapse alternate drawings to their query and exact metric key.
Compare the same C3 owners in the two incumbent-plus arms. Report
proposal recall, MRR conditional on proposal, and the gain of
perfect ranking on the same shelf under 5,000 family resamples.

Predict that more than half of C3 queries have no legal truth on
the signed shelf, and that any reached-query ranking headroom
comes chiefly from positions 2–25. The earlier three-engine C3
autopsy reports reach 365/439 on the narrower parent-absent scope
before its router and pool cap. The current wider C3 shelf can
locate how much loss occurs before admission and how much can be
fixed by reranking admitted drawings. A missing admission does
not identify whether upstream decoding or routing dropped it.

This uses the existing signed archive, 384 truth drawings, and
the paired query tape. Forecast 1–6 CPU-s (1 CPU-s floor), under
.5 GiB anonymous, no fit or GPU.

[Earlier three-engine routing analysis](2026-11-27_writer-analog_c3-conversion-autopsy.md).

### 2026-11-28 · Signed W1 C3 outcome

| C3 arm | No generated truth on shelf | Truth below 25 | Truth at 2–25 | Truth first | MRR@25 given truth on shelf |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical incumbent | 416 | 6 | 76 | 241 | .82432 |
| Old shelf plus fresh features | 416 | 5 | 73 | 245 | .83101 |
| Extended shelf plus fresh features | 416 | 6 | 76 | 241 | .82510 |

The archive has 384 physical truth drawings, collapsing to 323
exact queries. All three arms retain these same legal generated
or guided offers. The historical C3 MRR is .36029 and its perfect
ranking ceiling on the fixed shelf is .43708. This leaves .07679
[.06082,.09398] MRR from ordering and .56292 [.51861,.60644]
from truth absent on shelf, measured as headroom to perfect MRR
over the 739 C3 queries. Six lost proposals are outside the rank
cut. Most remaining ordering headroom is within that cut.

This measures the cumulative loss before a legal draw reaches
the archived shelf. The historical portfolio analysis also saw
substantial routing and cap attrition. Recording clean Writer V5
output before and after each stage can distinguish those losses
from absent decoded truths on the same 739 owners.

[Signed class decomposition](../../data/tmp/ranker_union_20261128/incumbent-plus/c3-reach-vs-order.json).

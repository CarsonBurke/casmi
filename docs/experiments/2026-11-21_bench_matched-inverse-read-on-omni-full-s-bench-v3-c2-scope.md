---
date: 2026-11-21
line: bench
arm: matched-inverse-read-on-omni-full-s-bench-v3-c2-scope
status: unknown
result: unknown
---
## 2026-11-21: Matched inverse read on omni-full's bench v3 C2 scope

Before reading refit scores, freeze the NP strict HELD_EXCLUDE set
from omni-full's signed query and catalogue-count table and the
truth-formula roster from eval_v2g. Use expected-tie, metric-key
MRR@25 on catalogue keys (PubChem, COCONUT, LOTUS, library and
truth) and on all keys on that same formula. Compare matching inverse
components and acquisition reductions. Pair resampling by query.
Optional e180 C2 uses the same construction and reads separately.

A catalogue result near .32 supports the hypothesis that NP-series
dev is easier for the clean model than this bench slice. A result
near .51 would show an advantage over the reported inv_v3 score on
the matched scope, conditional on training exposure and equivalent
scores. Predict a penalty from adding generated rivals. The e180
anchors are .78–.80 incumbent and .84 refit on its separate panel.
First count roster rows and scan pairs and check refit exposure
without reading scores. This metadata pass needs one projected pool
scan and a query join, 5–45 CPU-s and under 1 GiB anon, zero GPU.

Resume the already-priced whole-source donor replay from the three
sealed base packs. They contain 12M of 39.27M pairs and used 910.81
CPU-s. The remaining base packs cost about .6–.9 CPU-h, with measured
single-worker anon peaks around 3.3 GiB. For base scoring expect
about 10–16 leased GPU-min across bounded parts, including reloads,
against about 670 GPU-s using the qualified catalogue parts'
end-to-end rate before per-lease startup. Keep one current and
one upcoming pack live, and retire each pack after its signed read.
The previously approved scope includes the clean ranker and F.

The historical incumbent-supported identity census reproduces each
recorded catalogue and all-key count. NP is 113 queries, 281 scans
and 3,274,978 pairs over 1,169,666 rows. e180 is 517 queries, 1,475
scans and 10,372,479 pairs over 3,629,276 rows. All 630 truth owner
IDs are in the clean inverse fit's exclusion array. No acquisition
is in its selection array. The permanent metric-key projection does
not cover 3,318 NP and 2,880 e180 physical drawings. Use the existing
literal cache for only rank-relevant uncovered drawings. Predict
.05–.12 CPU-h and 45–150 leased GPU-s for the NP read, with about
55 GPU-s at the admitted per-pair end-to-end rate, one 4 GiB scoped
pack worker, about 3 GiB anon and 10–18 GB native wire. e180 is a
separate optional read priced from the same rate at about 180 GPU-s
plus startup.


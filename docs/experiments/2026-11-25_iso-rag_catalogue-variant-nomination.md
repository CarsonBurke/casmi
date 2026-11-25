---
date: 2026-11-25
line: iso-rag
arm: catalogue-variant-nomination
status: completed
result: Live variant nomination adds 26 rows across 18 blind z_np queries and all three known exact omissions; archived reach union rises 15/204 to 18/204
topics: data-sources, metric-key, retrieval-recall, catalogue-prior
scratch: data/tmp/iso_rag_20261125/variant-nomination
---

## Feed exact catalogue drawing variants to candidate retrieval

The [drawing preservation read](2026-11-25_iso-rag_catalogue-variant-preservation.md)
published a generation-bound 805,663-row alternate drawing
index. It resolves both suppressed COCONUT keys and ChEBI
CHEBI:94744 through constrained mass lookup. The runtime
candidate and scorer joins require unique 14-byte physical
`(qid, ik14)` row identifiers. Keep exact metric identity,
source standard key and the validated physical candidate
handle distinct. Apply the existing neutral formula, mass
window and holdout predicates before nomination. Use actual
source accessions. Credit an independent library only on
the alternate drawing's exact identity.

Predict all three known supported omissions enter their
production mass/formula candidate pools when their formulas
are reached. An unchanged model may still score an alternate
below the shortlist or the issued 25 slots. Compare measured
candidate reach before asserting a ranking improvement.

### Blind production mass-window replay

Use the signed 204-query guarded z_np acquisition roster.
Compute the production median neutral mass from each query's
actual allowed scans. Run the normal 10 ppm production DB
candidate builder with the signed variant index and no C1
reference evidence. Freeze nominations before attaching
the exact target keys and the registered latest structural
reach. Retain the scanless case in the denominator.
Forecast at least two recovered exact omissions, depending
on the actual blind mass windows. No scorer changes or
candidates forced into the ranking ladder in this replay.

Compute floor one projected DB pass and a primary SHA
(~12 CPU-s), plus exact keying for only the matched windows.
Forecast 70–260 CPU-s depending on cold enumerations,
5.8 GiB inclusive, four CPUs, 215 s and zero VRAM.

## Blind result

Job 25629 retained all 204 guarded z_np queries, with 203
measured mass windows. The production builder retrieved
857,403 primary candidate rows and added 26 exact alternate
rows across 18 queries. Three had the exact measured truth
formula and metric key, all previously omitted by the
archived latest slate. The union of that slate and the new
drawings reaches 18/204, up from 15/204. It is a candidate
reach read. Survival at the scoring shortlist and MRR are
unmeasured.

The recovered rows are q18135 (CHEBI:94744, BPMVRAQIQQEBLN),
q240975 (CNP0557645, XANGUWZDVSQSOX) and q256822
(CNP0556096, YLQAIUOJWNYATH). Production nomination uses a
reserved physical row-ID namespace and keeps the standard
source key and scoring key explicit. Library transfer uses
exact ownership, preserves exclusions, and gives each
issued metric key one slot.

The first-time lookup and frozen DB pass used 234.95 scoped
CPU-s, 2.78 GiB peak anon and 5.70 GiB inclusive. The signed
nominee and query ledgers are in
`data/tmp/iso_rag_20261125/variant-nomination/`.

### Shared-cache repeat

Verify the normal repeated lookup of the same signed production
windows. It should reproduce all 26 alternate rows and three
recoveries using the shared cached exact keys. This tests the
runtime of the retrieval change once physical drawings have
been resolved. Forecast 12–35 scoped CPU-s, floor ~12,
2.8 GiB anon, 6G inclusive, four CPUs and 80 s, zero VRAM.

Job 25656 reproduced both ledgers byte for byte. The warm
full retrieval used 17.89 scoped CPU-s, 1.40 GiB anon
and 4.11 GiB inclusive. The repeat receipt is
`data/tmp/iso_rag_20261125/variant-nomination-warm/manifest.json`.

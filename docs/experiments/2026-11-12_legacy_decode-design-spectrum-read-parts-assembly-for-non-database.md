---
date: 2026-11-12
line: legacy
arm: decode-design-spectrum-read-parts-assembly-for-non-database
status: legacy
result: killed: de novo core-ion decode from the truth's spectrum reaches .16/.11 loose/strict (kill line .35); works for labile cuts (O-glycoside aglycone .64); no-series hidden weight ~.05-.07 unreachable by any writer
topics: generation, inverse
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10890 at b2b89c7b
---
### Decode design: spectrum-read parts assembly for non-database truths (2026-11-12, agent architect-decode; `docs/history/decode-design-2026-11-12.md`; `data/tmp/decode_20261112/predictions.md`; jobs 19789, 19791)

KILLED. F2: core ion in the truth's own spectrum .16 / .11 loose/strict (high-res .21 / .13) vs a per-shift
+-CH2 control of .04-.10; kill line .35 (pred .45). Method works where the cut is labile: aglycone ion of 300
library O-glycosides .64 vs control .23-.26. F1 passes (held core >= 1/3 of truth .48 / .51) only through
multi-site small-substituent truths; restricted to labile cuts (C-O, C-N, C-S) .15, under .25. M4 (185
post-2017 NPs) split: one exchange from a public structure .71 / .59, multi-site (public core >= 1/2 plus 2-3
small edits) .13 / .19, no public series .16 / .22. Inferred hidden weight (assumes hidden non-DB truths
resemble new NPs; unprobed): no-series .05-.07, unreachable by any writer measured (v13 9/77 @1000);
multi-site ~.05 -> e2s-reach (holder retrieval + 2-3-site edits); one-exchange misses ~.09. Probes cannot
separate "truth absent from pool" (~.2-.33) from uniformly worse ranking. `casmi.e2s.decode` closed as a de
novo writer. Reading (lead): the spectrum shows the labile pieces and the database holds the non-labile ones;
a writer must get structure from retrieval, not from peaks.


---
date: 2026-12-11
line: discovery
arm: free-cost
status: running
result: unknown
topics: writer, generation, speed, eval-protocol
---

## 2026-12-11 · Where does paired decoding spend its work?

[Paired Writer](2026-12-11_discovery_free-writer.md) job 37620 already finished in 227.18 s at 477 W mean and 87% GPU utilization. The [earlier prefix read](2026-11-28_np-denovo_prefix-decode.md) amortized repeated budgets but did not report how many of the concurrent sequences were active. [Live Writer](2026-12-11_discovery_live-writer.md) also demonstrates why preserving draw streams matters. A cache must never merge conditioning across owners, formula choices or arms, even if the next emitted token agrees.

### Before accessing the tapes

Read only the signed 37620 native 635d7bbd and free 1c778006 token receipts, their route tables and chunks. No answers, eligibility masks, identity tables, chemistry, persistent cache, fitted weights or repeat generation. Do not touch the running resolver. Verify source, every file digest, opaque axis, completed flags and exact observed stopping boundaries. The [frozen loop](../../scripts/discovery/free_draw.py) emits EOS repeatedly after termination until the whole batch stops. PAD can only occupy an unexecuted suffix. Count work in decoder positions across all 32 × 32 lanes including final-slab padding. Charge the first EOS and every attempted position of a truncated sample. Exclude graph construction and compiler work from token counts. Reconcile wall cost from the shared and per-arm receipts, identifying first-call costs separately.

Predict fewer than half the executed positions belong to active sequences. Expect the maximum over 1,024 streams to cost more than EOS rounding. Predict more than 10% repeated active prefixes within a single query and formula, with larger sharing under native conditioning. Count complete spellings at full and fixed half-budget prefixes and repeated formula routes separately. A unique token tape is only an upper bound on distinct released molecular keys. Compare cache calls for exhaustive spellings to the K16 frontier's output demand without resolving chemistry. No quality or candidate recall read.

Compare the observed schedule against deterministic online compaction of whole queries or individual lanes only after each 23-step check. Do not use future stopping lengths. Preserve logical RNG indices and route order. Measure a shorter check period and idealized prefix reuse as control bounds. Predict >25% fewer decoder positions with whole-query compaction. Report KV movement or footprint and distinguish token equivalents from wall-time forecasts. No new GPU jobs. A tiny scalar reference must match the branch accounting and verify stopping and padding counterexamples.

CPUjob only. One fixture and one full read each at 2 CPUs, 3G, 43 s limit. Forecast 2–7 CPU-s for tests and 4–16 CPU-s for 432,640 rows, <.007 CPU-h together. The minimum includes imports and a sequential digest pass over roughly 75 MB, ~1 CPU-s and .2 GiB. Allow .6–1.1 GiB RSS for sorting, imports and active buffers. Keep only the aggregate in this record and leave the signed source tapes untouched.

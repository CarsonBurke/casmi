---
date: 2026-11-24
line: iso-unified
arm: serve-k128-throughput
status: planned
topics: kaggle-serving, speed, architecture, compute-infra
code: src/casmi/isoformer/serve.py
result: unknown
---

## 2026-11-24: serve-k128-throughput (iso-unified)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Whole-query K128 serving qualification

Use the existing [counted W1 mixed-formula union](2026-11-24_iso-unified_w1-packed.md). The [withdrawn Stage 2 run](2026-11-24_iso-unified_serve-shared.md) gives historical cost clues only. It spent 0.19 s waiting for collation, with 15.6 s in first-bucket head intervals and 34% whole-lease utilization. Synchronization also occurs in active-row discovery, the edge prefix, peak-to-instance boolean gathers, list-score compaction and pageable output indices. Feed the exact CPU cell/scan slots, active rows and counted edge bound into inference, with a device-side bound check. Upload on a side stream and use static list statistics on distinct acquisition lists. Pack multiple intact queries under fragment and instance limits. An optional captured Omni backbone reuses the existing fixed-shape graph infrastructure.

Freeze 512 existing nonempty W1 queries by evenly spaced positions (including both endpoints) after sorting on candidate × scan instances and query ID. Keep all candidate identities and their archived order. Run CPU fixture parity on padded queries and the list head, then profile the representative W1 set in fp16 at max two intact units per batch. Use the eligible Stage 1B EMA Step 2973 (SHA ef778b0b…) as a performance control while clean Stage 2 is in admission. Report complete identities, peak VRAM, query width, batch count, lease busy, and native numerical probes. The control uses different weight and activation dimensions from Stage 2. The Stage 2/3 deployment claim requires their clean checkpoints and physical T4 verification.

**Compute.** The label-free cohort projection reads the existing W1 table and query ledger once and should need 0.5–3 CPU-s and .15–.5 GiB anon (floor .3 CPU-s and .1 GiB). The mixed-formula profile requires roughly 45–100 GPU-s of model and exact edge work, with a ~28 GPU-s floor from the old K64 edge stream scaled by candidate–scan instances and the known narrower Stage 1 body. Forecast 70–200 s wall, 8–11 GiB VRAM with a ~5 GiB working-set floor, and 2.5–4 GiB host anon with a ~1 GiB floor. Declare 13.5 GiB VRAM, 5 GiB host, three CPUs, priority 2 and a 300 s attempt to account for cold compile and capture. The utilization gate is ≥80% whole lease. Do not qualify K128 VRAM or parity from the old K64 result.

The frozen cohort contains 65,416 nominees and 161,160 candidate–scan instances over 512 queries, with up to 128 candidates and seven scans. Job 25359 is the CPU test gate. GPU job 25364 uses snapshot 618b29125b91 and depends on the CPU gate; it profiles two-unit packing with captured Omni buckets. [Cohort receipt](../../data/tmp/iso_unified_20261124/serve/w1-k128-qual.json)

CPU job 25359 passed. Review found that the original parity hook selected the eager warmup, before replay. Cancelled 25364 before admission. The replacement uses the same frozen read and budget, compares the first captured replay in each eligible bucket, and also compares static and compact Omni list scores on the probe. A single-use bucket reports its eager check explicitly.

Review also found that the new copy stream could get arbitrarily far ahead of scoring, deferring device allocations even with a bounded CPU future queue. Cancelled 25367 before admission. The replacement limits submission to three in-flight batches via reusable completion events and records any enqueue wait. Cohort, output, hardware control, and compute declaration stay fixed.

Job 25371 uses snapshot 501b6318c102. The main worktree also retains periodic CPU mmap release in graph mode. The test gate ran 32 tests in 9.13 s and included a padded active-row result with nonzero Omni list weights.

A CPU layout read on the frozen 512-query cohort produced 512 batches at one unit, 293 batches at two units (219 pairs and 74 singletons), and 207 batches at four units. The two-unit configuration reduces batch dispatches by 42.8%. Its three buckets hold 25.9, 31.6 and 40.5 MiB input slabs. The largest bucket reserves 1,966,080 edge slots due to a heavy singleton, so an instance/fragment threshold on adding a second query does not bound every single-query working set.

Job 25371 ended before producing scores (23 s, 8.5 GiB device peak, 2.4 GiB peak anon). FlexAttention recorded an fp32 input tensor in the atom modifier closure, then lowered its masked scalar in fp16 under autocast. The float32 branch's finite −1e9 overflowed. Use negative infinity in the three FlexAttention hard masks. Each query retains a self or atom-zero key, so no row is fully masked. The regression invokes the real modifier with float32 inputs and a half-precision lowered score. Retry the same 512 queries, checkpoints, graph mode and GPU budget to isolate the compiler fix.

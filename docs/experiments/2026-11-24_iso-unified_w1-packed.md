---
date: 2026-11-24
line: iso-unified
arm: w1-packed
status: completed
topics: shortlist, speed, compute-infra, eval-protocol
code: scripts/iso_unified/pack_w1.py
result: Projected all 351,632 W1 union rows and 864,784 cached instances across 2,750 queries, with 2,107 truths and no featurization or edge recount.
---

## 2026-11-24: w1-packed (iso-unified)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Whole-query shared kinetic W1 pack

The [frozen W1 union](2026-11-24_setrank_multi-reader-nomination.md) spans three packed variants. Project exactly 351,632 nominations and their 2,750-query ledger into one store, with the one empty query explicitly preserved. Retain original scan IDs and native peak payloads, compact existing graph records without recomputing molecular features, and remap pre-existing edge-count rows. Reuse aliases only after packed byte identity proof. Check repeated spectra and shared pair counts for equality and refuse missing native geometry. Maintain the candidate's physical lineage, metric key and signed source choice for review.

**Compute.** Native offsets predict 344,224 source records and up to 11.97 GiB selected payload before exact duplicate reuse. One selected read and write is the analytic minimum, plus .1 GiB companion arrays and keys. Predict .04–.11 CPU-h, 45–155 s wall including sparse-source read amplification, 1.4–2.5 GiB anon (minimum .6 GiB for read plans, bounded staged chunks and runtime), four CPU slots, 3.5 GiB cap and 360 s bound. Zero GPU or RDKit regeneration.

## 2026-11-24 · Exact projection

CPU job 25218 retained all 351,632 candidate rows, 2,749 nonempty query units in the full 2,750-query ledger, 2,107 truths, and all 864,784 required cached candidate/acquisition instances. It reused 2,699 identical graph aliases and verified 3,631 acquisitions present in multiple source stores. The output has 341,525 packed records, 6,758 retained physical scans and 12,787,386,778 graph payload bytes. No RDKit or edge kernel ran. The build used 37.83 CPU-s, .89 GiB peak anon and 3.33 GiB including file cache. Its publisher is data/tmp/iso_unified_20261124/w1-packed/projection.json.

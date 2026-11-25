---
date: 2026-11-24
line: iso-unified
arm: serve-shared
status: planned
topics: kaggle-serving, speed, architecture, compute-infra
code: src/casmi/isoformer/serve.py
result: unknown
---

## 2026-11-24: serve-shared (iso-unified)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · One shared Omni and IsoFormer inference pass

The [held Omni serving record](2026-11-23_omnirow_omni-serve-held-process.md) isolates the cost of graph/edge materialization. Prototype one shared graph encoder, Q and kinetic E pass that emits both Omni and the exact IsoFormer read, using cached molecule/scan arrays and known edge counts. The input is the frozen Stage 2 right-spectrum NP500 nominees, all 500 queries and 24,787 scored physical rows, up to K64. Assert exact full-roster alignment and compare native and joint values for the first real batch per shape bucket. Use an immutable Stage 2 3411 checkpoint with the exact Kin2 backbone SHA. Common basis np500/table/ already contains all required graphs, acquisitions and edges.

The Stage 2 trained checkpoint needs partner revision 594c25ec. Its literal −1e9 fill overflows autocast fp16 on dense mask branches. Qualify local serving only with a pinned partner fix or a separately signed dtype-safe experimental patch in the disposable profiling tree. Keep that patch outside the line's deliverable until the partner owns its integration. CPU fp16 fixture checks reproduce the raw failure and cover the shared/native equality on the main runtime. A 5090 local result qualifies numeric parity and scaling of the adapter only. A physical T4 runtime and SM75-compatible attention are required for the Kaggle budget read.

**Compute forecast.** Prepare the exact nominee keys from the existing parquet with negligible CPU and <1 MiB output. For one real whole-query unit per batch, forecast 40–130 useful GPU-s, lower bound ~26 GPU-s at measured Omni physical edge rate and one structure/backbone/kinetic path per query. Expect some startup/compilation and bounded native parity probes, a 250 s limit, CPU cap 5 GiB, anon estimate 2.5–4 GiB (.9 GiB minimum), 12.5 GiB VRAM (expected 8–10 GiB, analytic model and packed working set ~4 GiB), three CPU slots and priority 2. Earlier two-unit Stage 2 right/perm benchmark peaked at 15 GiB. The one-unit qualification is intentionally within the expected T4 memory envelope.

The partner supplied 88f68dc7 with fp16-safe masks and a native dense/SDPA fallback on SM75. Cancelled the queued disposable patch run 25212 before it started. The same frozen official 500-query profile uses pinned checkpoint/runtime and source snapshot f425ab0c0abd as job 25220. Its predictions and resource declarations stay unchanged.

The same reader can consume w1-packed/ after the Stage 2 runtime and exact joint checkpoint are installed. It uses the current prebuilt whole-query slate. The public entry point is python -m casmi.isoformer.serve with --ckpt, --table and --out. Its single activation path is downstream of nomination and avoids a second backbone scoring pass at that point. A prior Omni pass used to nominate from a larger pool has a distinct input population and cost.

## 2026-11-24 · SM75-path retry registration

Job 25220 ended before scoring. On SM120, forcing fp16 still selected FlexAttention. Its atom score modification attempted to create a half-precision −1e9 scalar during Inductor lowering. The failure receipt `data/tmp/iso_unified_20261124/serve/profile-25220.json` binds job 25220, its source snapshot and its 32.8 s attempt (anon 2.51 GiB, VRAM 3.13 GiB, 4.1% GPU busy). The memory figures describe initialization through the failure.

Retry the same full 500-query nomination and checkpoint in the same disposable checkout of 88f68dc7. Override only its local `_can_flex` dispatch to select the same dense/SDPA branches as a T4. The pinned production source and the shared worktree retain hardware-based dispatch. Both shared and native parity passes use fp16 and those same branches, with a 0.002 absolute and 0.0005 relative tolerance on finite active cells. The normal 5090 native run selects bf16 and FlexAttention. This comparison measures the adapter with deployment precision and attention branches on a 5090. T4 kernel time depends on SM75 hardware.

Keep one whole query per unit and the original priority-2 recipe (250 s, 5 GiB host, 12.5 GiB VRAM, three CPU slots). Peak memory prediction remains 8–10 GiB plus margin. The dense path adds exact atom and peak attention matrices bounded by unit width, head count, peak cap, and atom bucket. The main analytic lower bound remains roughly 26 GPU-s for the 500 shared graph/spectrum/kinetic passes at observed local edge rates, plus the exact dense attention and three native spot checks. Success requires 24,787 finite rows, exact roster match and the registered native comparisons through all buckets.

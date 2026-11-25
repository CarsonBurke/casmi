---
date: 2026-11-24
line: iso-unified
arm: serve-shared
status: invalidated
topics: kaggle-serving, speed, architecture, compute-infra
code: src/casmi/isoformer/serve.py
result: "Retracted all ranking and serving qualification claims from 25253: the Stage 2 weights and both parity paths shared a formula-padding leak into molecule slot 0."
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


## 2026-11-24 · Registered shared-path result

Job 25253 (snapshot `39ac40655967`, pinned 88f68dc7 with the disposable SM75 dispatch override) scored all 24,787 candidates across 500 NP500 queries and preserved the exact frozen row order. The three fp16 native comparisons covered one real batch per bucket. Two were bitwise equal. The third had maximum absolute differences of 8.30e−5 in total score, 9.54e−7 in weighted kinetic likelihood, 8.36e−5 in residual, and zero in the likelihood gate. All values passed the registered tolerance. The signed receipt `data/tmp/iso_unified_20261124/serve/profile-25253.json` binds the log, source patch, checkpoints, edge-count basis, slate and `scored.parquet`.

| Measure | Result |
| --- | ---: |
| Scoring call / queue attempt wall | 60.87 s / 67.3 s |
| First batch per bucket, joint Omni and IsoFormer intervals | 9.41 s + 6.20 s |
| Remaining 497 batches, joint Omni and IsoFormer intervals | 31.09 s + 10.25 s |
| Steady incremental IsoFormer interval | 20.6 ms/query |
| Loader wait / native parity extra wall | 0.187 s / 0.354 s |
| Peak process VRAM / host anon | 9.38 GiB / 2.67 GiB |
| GPU busy, lease telemetry / independent host samples | 34% / 31.2% |

GPU busy missed the 80% goal. First-bucket startup accounted for 15.61 s across the measured head intervals, and loader waits accounted for 0.187 s. The CUDA event intervals include host enqueue gaps. This qualification used the SM75 attention branches on an RTX 5090. Physical T4 runtime and K128 memory and numeric parity remain unmeasured.

The archived read (25120, 594c25ec, native bf16/FlexAttention and up to two units per batch) and the profiled read agree on 457/500 first choices. A descriptive join on the 24,787 shared nominees gives MRR@25 .7029 archived and .7619 profiled. This join jointly changes runtime revision, precision, attention dispatch and packing. The registered parity comparison is the same-precision, same-geometry three-bucket check above.

## 2026-11-24 · Retract Stage 2 serving qualification

The partner's placement controls on Step 10355 measured .8096 MRR@25 in the original K64 order, .3229 under spectrum permutation, and .6109 in the reordered K64+64-random control. The archived NP500 table puts the truth at position 0 for all 500 queries. `gpumatch` writes molecule index 0 into unused formula slots, and both readers previously let those slots enter molecule 0's RowContext attention. K64 versus K64+64-random changes both order and composition. The controls support the padding diagnosis alongside the explicit mask failure. [Stage 2 protocol](2026-11-24_gemini_isoformer-stage2-fragbind-rebal.md)

Job 25253 used the withdrawn Step 3411 checkpoint. Its parity matched two affected implementations. Discard the ranking numbers and prior release qualification, including the archived-score comparison. Retain timings and telemetry only as historical measurements of the affected implementation. The local `serve/RETRACTED.json` binds the withdrawn score and profile bytes. The physical slate and original count pack remain valid inputs to a new read.

Main revision 05d57bcb added an explicit live-formula mask to the native and shared heads. The serving adapter now takes the same count-derived mask directly from the packed batch, and blocks both the withdrawn checkpoint location and all five distinct checkpoint SHA-256 identities. The packed fixture forces formula padding and checks exact native/shared mask and score parity. A clean trained checkpoint and a fresh serving measurement are required for qualification.

The Stage 3 warm-start entry point uses the same withdrawal check. CPU job 25310 passed all 29 focused IsoFormer tests, including the padded packed-batch comparison and rejection of copied revoked weights in serving and warm-start. The first test attempt exposed the existing CPU optimizer fixture's CUDA discovery, so the successful run explicitly hid CUDA.

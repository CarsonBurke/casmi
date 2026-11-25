---
date: 2026-11-25
line: iso-kaggle
arm: trainer-active-rows
status: stopped
topics: architecture, speed, compute-infra
code: src/casmi/isoformer/data.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/stage3_data.py
result: "22 CPU fixture tests passed, including bit-exact padded scores and ABSENT. The GPU comparison did not establish exact training state or a throughput gain. CPU active rows stay off the training path."
---

## 2026-11-25: trainer-active-rows (iso-kaggle)

The [pipelined serving reader](2026-11-24_iso-unified_serve-k128-throughput.md) supplies host-computed active indices to avoid reading `active_q.all()` and a dynamic `nonzero` back from the device. Training already computes the same live candidate mask via `decode_units` and the same peak validity in loader workers. Carry the exact row indices from those existing inputs through the pinned batch payload. Use the model's existing compaction, including dense and empty cases. No padding, scoring, optimizer or dropout change. The next unavoidable sync remains the dynamic kinetic edge count whenever there is no host-bound equivalent.

The packed, padded reader fixtures check the exact active indices against native scores through both Stage 2 and Stage 3, including ABSENT calibration and nonzero evidence. Exercise the guarded library metadata, fixed train, and resumed donor path. CPU forecast 8–25 wall s, 7–24 CPU-s, .65–1.35 GiB RSS, zero VRAM and 0% busy. The packed chemistry/reference checks need at least 5 CPU-s and .5 GiB RSS. Use two CPUs, 3 GiB and 55 s via `cpujob`. Measure the effect separately from uploader ordering once the registered Stage 2 baseline is available.

CPU 25615 passed all 22 cases in 8.09 wall s, 6.88 CPU-s and .63 GiB peak RSS, with zero MemoryHigh, VRAM and GPU busy. The fresh CPU indices exactly reproduced the expected sparse active roster and native output on all three packed forward fixtures.

The [same-lease Stage 2 comparison](2026-11-25_iso-kaggle_trainer-prefetch-order.md) tested active rows as C on top of ready-first delivery (B). C averaged 234.34 ms/update versus 221.07 ms for B. Original-path final states also varied across repeats. The CPU fixture evidence remains applicable to compaction. This profile provides no basis to promote the training path.

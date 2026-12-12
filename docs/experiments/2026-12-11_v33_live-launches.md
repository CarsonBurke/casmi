---
date: 2026-12-11
line: v33
arm: live-launches
status: completed
result: "CPU K4 matched 463 fields. CUDA eight K128 cases 171.27→134.94 ms per training call, same top one and top-25 sets. Some lower ranks moved on repeats and treatment."
topics: speed, forward-model, training-recipe
---

## 2026-12-11: live-launches (v33)

### 2026-12-11 · Registration

[SpecUni](2026-11-30_specuni-makefast_v2.md) measured 323.9→203.8 ms/step after atomic reductions, fusion and transfer changes. Its graph differs from this one. [Earlier live scoring](2026-12-11_v33_live-scoring.md) verified CPU K4 parity and GPU ordered mass lookup. That diagnostic excluded optimizer, EMA and decay. [Frozen host](2026-12-11_v33_frozen-prefetch.md) measured .69 ms/bag warm host wait with a simulated 32 ms consumer. This targets device-side repetition and synchronization inside the live step.

Use 540e8c770 as the source for the complete joint and bilateral reference implementation. Compare identical foldA step-one Forward checkpoint and first pretrain_25k_fold1_only training position under the [36084](2026-12-11_v33_live-scoring.md) K4 Kgrad2 CPU policy (26, four scans). No other spectra or optimizer updates. Check every output, target, selected row, absence mask, loss, metric, active parameter gradient, stochastic state and selected intermediate activations exactly. Keep auxiliary loss and all drift gates. Count eager dispatcher work by forward, loss, backward, logged decay and the EMA operation on the actual parameter inventory. Distinguish CPU dispatches from GPU kernels. Count model metadata uploads, retained sampled-grid bytes and readbacks separately. Include projected operation counts at the registered accumulation of eight bags and log interval ten. Additional synthetic controls cover dropped truths, nonuniform batches, mixed template presence, zero-width fragments, BF16 and additive versus decoupled penalties. Compare arithmetic and exact gradients with and without compaction. We expect ≥900 fewer single-tensor arithmetic operations per bag where the repeated decoupled diagnostic was active, at most two bulk transfers of static metadata, one loss metrics read, and an approximately Kgrad/K fraction of gradient-bearing grid bytes for full rectangular selections. No score or GPU speed claims.

CPU reference minimum one checkpoint, one training shard and two forwards and backwards with bounded outputs of the reference. Estimate 13–35 CPU-s vs ~8 s for one import and two minimal passes, peak RSS 2–3 GiB vs ~1.2 GiB for runtime, retained tensors and model. CPU-only cap 4G / 2 CPUs / 66s. CPU fixtures under 3G, two CPUs, 54s per focused set. Estimate 7–28 CPU-s and .8–1.3 GiB each vs 3s/.5 GiB import floor. No persistent data, validation read or GPU.

### 2026-12-11 · First work counts

36314 passed 50 tests, .70 GiB anonymous. 36331 ran the pinned comparison at position 26, slot digest d15c4901…18fd0b. Four candidates, four scans, 4096 padded slots and 6144 pairs. Every one of the 463 outputs, PF inputs, first-layer activation, RNG states and parameter gradient tensors (399 active) equal on CPU, including a perturbed readout. Dispatches for the loss fell from 1566 to 154 plus 1410 once per logged update. Forward 12903→12843. Backward 7152→7163. EMA update had 403 independent lerps versus one foreach dispatch. Decay arithmetic 564→26. Compact sampled-grid bytes 548928→274464. At 8 microbatches per update and logging every tenth update this predicts ~1646 fewer dispatcher calls per bag (7.5% including metadata operations, excluding optimizer internals). CPU 12.12s, 2.41 GiB RSS with 1.87 GiB anonymous. This count leaves many body operations untouched.

Next group the bilateral rival comparisons and share the indices and denominators across all four listwise terms. Keep same-formula tie gradients and support intersections, missing-identity cases and separate temperature divisions. Check CPU equality under the identical real profile and synthetic tied peaks. Predict ≥60 fewer eager dispatches before backward, conditional on preserving every active gradient. If gradients diverge, test shared labels only. CPU floor as above, expected 12–20 CPU-s and 2.4 GiB RSS per real comparison, 4G / two CPUs / 39s. No GPU.

### 2026-12-11 · Joint comparisons rejected on ties

36346 reached 12715 forward, 105 loss and 7111 backward dispatches with concatenated rival comparisons. All 463 fields were equal on position 26, 12.61 CPU-s and 2.41 GiB RSS. 36358 exposed a gradient difference on synthetic ties. 36374 compared directly against 540e8c770 with tied channels at C7 and C128, measuring up to 9.54e−7 absolute gradient difference despite exact activations. Grouping altered accumulation order. Discard that change. Share only non-differentiable labels, candidate counts and rival memberships. Repeat both comparisons under the same budget as above.

### 2026-12-11 · Final CPU comparison

36386 compared against 540e8c770 again. Exact tied gradients at C7 and C128 for every full and margin-only probe. The simplified fixture in 36381 omitted the clamp and the original gradient graph, so its mismatch was inconclusive. The permanent fixture retains the full computation and compares reused versus independently rebuilt group memberships.

36395 used [profile_live_launches.py](../../scripts/v33/profile_live_launches.py) on training position 26, identical inputs to 36331. All 463 fields including 399 active gradients matched exactly, gradient cosine 1, no ranks moved, same scalar losses and RNG. 13.28 CPU-s, 2.41 GiB peak RSS, 1.82 GiB anonymous under 4G. The case has 4 measured scans and 4 candidate slots. This establishes exactness on that case only.

| Eager dispatches | 540e8c770 | Changed |
|---|---:|---:|
| Forward | 12903 | 12813 |
| Loss | 1566 | 105 |
| Backward | 7152 | 7163 |
| Logged decoupled penalty, extra | 0 | 1410 |
| EMA update including state reads | 1209 | 404 |
| Decoupled update including metadata | 1128 | 308 |

Under 35964's 8 microbatches per update and 10 updates per log, projected cost is 21913.125→20187.625 dispatches per bag, down 1725.5 or 7.87%. Most savings come from reading an invariant function of pre-update Forward parameters only when reported. Additive losses still differentiate on every call. The standalone joint loss still reports its requested diagnostic. Of the EMA and decoupled updates, 403 single lerps became one foreach operation and 564 single sub/add arithmetic calls became 26 foreach calls over bounded chunks. The metric path uses one stacked host read instead of eight scalar reads. Reference and drift reads each went from 282 scalars to one list. The counter includes cheap views and excludes Python list conversions. A foreach dispatch may launch several CUDA kernels. The old optimizer internals and any physical I/O costs are outside this count.

Two static uploads carry all candidate, peak and template metadata for the microbatch. Absent-ion selection still uses the entire slate, with a single packed mass/probability/scan read instead of three. The full judge input and selection are preserved. The sampled gradient grid went from 548928 to 274464 bytes and gathered only the active adjoint rows. At K128/Kgrad32 a rectangular selected grid would use one quarter of the former payload. This estimate excludes the full-slate judge and all physical model intermediates.

36385 passed 134 of 136 joint, frozen, exchange, live and packing tests. Both failures were from the old auxiliary-miss fixture intercepting an unused helper. 36393 passed 65 of 65, including the nine gradient-budget cases with main's separately committed 127944e86 fixture repair, for 192 distinct passing cases in total. .74 and .70 GiB anonymous under 3G. One pre-existing estimator fixture cost 2.15 CPU-s. 36405 passed all five sampling tests after enumerating three single-tail outcomes instead of four on the same six candidates. The complete estimator test took 1.34s, with .63 GiB anonymous for that job. No training, scoring of held questions or GPU work.

### 2026-12-11 · Optional hardware comparison for separate admission

Use the same script with `--device cuda` from a checkout containing 540e8c770. Interleave ABBA over the eight K128/Kgrad32 training examples of 36090 (positions 0, 2, 4, 5, 8, 9, 11, 13). One warmup per arm. Both arms use BF16, the same initialized weights, prepacked inputs and train-time randomness. Time synchronized forward, loss and backward only. Exclude the changed diagnostic evaluated on every 80th bag, EMA, decay, optimizer, packing and scalar comparisons. Require unchanged masks, slots and top-1, and compare score and gradient deltas to A/A. Predict 0–12% lower synchronized time and gradient cosine above .99999. Floor ~6 GPU-s for 32 measured calls. Estimate 25–70 GPU-s and .02 CPU-h including warmup, import, model initialization, digests and checks. Minimum host footprint of one checkpoint, one streamed shard and two retained output sets about 1.5 GiB, expect 3–4 GiB. Expected VRAM 7–12 GiB from the smaller training roster with ≤98304 padded slots and ≤196608 pairs. Proposed admission 6G host, two CPUs, 15 GiB VRAM, 110s cap, priority 2. No hardware result yet.

### 2026-12-11 · CUDA with nonzero judge readouts

36425 ran the preregistered 0d77966b5 launcher. A 2.7403s and B 2.1590s over 16 calls apiece (171.27→134.94 ms, 21.21% lower). Seven of eight ABBA pairs favored B, median A/B 1.225. Two ratios exceeded 1.7. The effect exceeds the prediction on this small and contended sample. A and B include changes since 540e8c770, both with deliberately perturbed readouts. The [previous profile](2026-12-11_v33_live-scoring.md) has different initial conditions and cannot be multiplied into this result.

All 431 returned fields including 399 gradients covered with discrete values identical. No change of first or top-25 sets. The repeated original changed 14 total-score slots vs its own first call. Both B calls together changed 22 relative to the first A. Maximum total score difference .00153 on A and .00180 on B. Minimum gradient cosine .9999871 on A and .9999880 on B, below prediction for both. BF16 arithmetic and scheduling can move internal ranks on this path. Profile CPU 14.37s, 3.34 GiB RSS, 2.8 GiB anon, allocated GPU peak 2.12 GiB, process peak 4.5 GiB. Outer mlq received a unitless 15 (parsed as 1M floor), while gpuscope enforced the intended 15 GiB. Use an explicit G suffix in mlq. No OOM, training, or promotion.

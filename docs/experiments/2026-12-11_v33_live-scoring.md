---
date: 2026-12-11
line: v33
arm: live-scoring
status: completed
topics: speed, forward-model, compute-infra
result: "CUDA ABBA 36149 at initialization, K128/Kgrad32 forward + loss + backward 149.49→119.60 ms/bag (8 questions), full multi-scan dev 484.10→308.10 (3). Zero slot changes, minimum gradient cosine .99999827."
---

## 2026-12-11: live-scoring (v33)

### 2026-12-11 · Prediction

[Joint arm](2026-12-11_v33_joint-forward-pairformer-factorial.md) 35964 entered epoch three after 2,042.43 seconds of training, about 191 ms/bag including first touch. CUDA logged a failed 1.5 GiB allocation in epoch one and recovered. The live hybrid pass already runs no-grad scoring once per training batch. It retains the full discovery state while building a gradient graph and, when the truth is missed, computes posterior features used only by the ranking path. Multi-chunk evaluation repeats the entire Forward graph for every chunk except the last. [CPU input profile](2026-12-11_v33_panel-host-packing.md) covered host work only. The [earlier shape experiment](2026-11-26_codex-perf_e2e-structure-parity-diagnosis.md) found that changing atom token extent can move BF16 logits. Preserve the exact chunk policy and candidate order here.

Measure how much work can be removed while keeping slate-dependent absent selection and the projected posterior exact. Compare the original dense m/z table, full valid-ion sort and Python binning with indexed matching and sparse binning on CPU. Use the first four multi-scan dev questions of shard zero from eval_1012_v13cond at K128, one scan each, up to 80k formula rows per fixture. Use registered molecule and spectrum stores. Use real formula masses, carrier and validity, 64 queries per candidate at uniformly spaced precursor fractions, and synthetic selected probabilities for binning. Check every matched edge, including order. Alternate old and new twice per question with one native thread. Expect >2× for matching on heavy cases. No inference on measurement fidelity, candidate quality or GPU speed. Validate loss, output fields, gradients and call counts with synthetic CPU tests including forced multi-chunk slates, missing targets and bounded reuse.

0 GPU-s. CPU profile floor one shard, four packs and sixteen passes over at most 5.12M lanes each. Estimate 12–40 CPU-s including PyTorch and Numba imports, 1.5–3 GiB peak RSS vs resident minimum of imports, one shard, one buffer, one table plus index arrays. Cap 4G, two CPUs, 80s via cpujob. CPU fixture tests under independent 3G two-CPU cap, 10–25 CPU-s, approx. 1 GiB peak. Use scheduler logs for evidence, no persistent tensors.

### 2026-12-11 · Host lookup and next contrast

36028 used questions 0, 2, 3, 4. 80,000, 32,768, 32,768, 32,768 mass rows including padding. The first table truncates at the row cap. 8,192 queries per question. All 9,140, 1,500, 4,144 and 1,368 matched edges agreed exactly in query, row, column and order. Mean CPU lookup time over two ABBA readings per treatment was 100.24 → 21.46 ms, 4.67×. By question 271.34 → 26.98, 37.97 → 20.90, 50.63 → 20.04, 41.01 → 17.90. Synthetic binning 0.640 → 0.313 ms. 5.36 CPU-s, .97 GiB anon, 1.58 GiB peak RSS and 2.43 GiB incl page cache. Measurements on the CPU isolate the algorithms. GPU launches and memory behavior differ.

36045 exposed a pre-existing cascade replay failure on the CPU with gradient checkpointing. Backward runs after the original forced math SDPA context exits. Reenter it in the recomputation. 36043 caught a misplaced no-grad decorator during this edit. Restored before 36049, which passed 67 focused CPU tests including gradient and likelihood-only parity, weak references proving release of hybrid discovery tensors and all 23 → 12 Forward invocations for a forced 12-chunk evaluation. No GPU claims.

Next compare copying a full posterior grid per chunk with disjoint in-place writes. Keep partial sums local when scans of one candidate cross chunks and preserve original slot order. Predict >2× reduction in CPU assembly work on one 576-candidate, three-scan, 64 observed and 64 absent columns and 257 posterior channels fixture, across eight chunks. Interleave ABBA and pin one native thread. Compare all grid fields exactly against 304594bca, repeat with the actual joint model on tiny CPU fixtures in eval, full-grad and hybrid modes including target −1. Analytical floor one 76 MiB posterior grid plus one chunk of sources and runtime. Forecast 8–25 CPU-s, 1.5–2.5 GiB peak RSS vs PyTorch, Numba, two retained reference grids and scratch. Cap 4G, two CPUs, 60s. No GPU, no persistent tensors. Further focused unit tests up to 30 CPU-s, 1 GiB peak under a separate 3G cap.

### 2026-12-11 · Grid results and hardware profile registration

36064 measured 538.87/535.25 ms for baseline vs 33.18/32.03 ms for the shared grid, 16.47× on the synthetic CPU assembly only. Equal in every field, including split scans. As a separate control, identical 29 forward outputs, loss metrics and gradient or absent-gradient state across 207 parameters on the small CPU joint fixture in full-grad, hybrid and eval against 304594bca. Peak RSS 1.30 GiB, .66 GiB anon, 7.98 CPU-s.

Use [profile_live.py](../../scripts/v33/profile_live.py) to compare the original joint module from git object 304594bcaa410f7116894577c8fb202d6ce5b48a against the current scorer, same active dependencies, identical prepacked host inputs, same initial Pairformer weights and dropout draws, foldA stage1 Forward, no optimizer steps. Retain the default .02 floor. Use only shard zero of pretrain_25k_fold1_only/train and eval_1012_v13cond. Report one question at a time, including exact boolean-mask agreement, maximum error, gradient cosine, score cosine, changed slot ranks, top-1 flips and top-25 overlap. Ranks use stable positions on raw candidate slots to detect implementation drift, with no truth grading or transfer claim. Compare A and B with the same-arm A repeat to quantify the numerical floor. Timing covers scoring, loss and backward on training questions, scoring alone on dev. It excludes input loading, metric calculation, optimizer, EMA and readout. All comparisons at initialization. No confirmation or public test inputs.

CPU fixture on real trained Forward weights, FP32. Use the first two shard-zero training cases retaining truth at fixed prefix four with a maximum 512 fragments per molecule and the first two eligible multi-scan dev cases under the same fragment cap. Kgrad 2. No added truths. Pin the math SDPA backend during the CPU backward for the original scorer's checkpoint compatibility. Run A B B A, one thread, no warmup. Validate host preparation and dimensions of each CUDA case separately. Predict identical scores, ranks and gradients. 0 GPU-s. Rough floor one checkpoint read, two shards, 16 forwards and eight backwards over minimal padded 4,096-slot fragment batches. Forecast 12–50 CPU-s. Expected 1.5–3 GiB peak RSS, minimum PyTorch, one streamed shard and neural states, one batch and two stored gradient vectors. Cap 4G, two CPUs, 85s.

CUDA hardware profile for separate lead admission. Use BF16 K128 Kgrad32 on the first eight training questions with padded ≤140k slots and ≤240k pairs. Full evaluation on multi-scan development positions 2, 3 and 4. Interleave A B B A per question, one extra warmup per arm on the first training and first dev cases. Predict 0–12% overall improvement in hybrid, 10–40% in multi-chunk full evaluation. Expect no top-1/25 changes and gradient cosine >.99999, floating drift similar to A/A. Floor about 6 GPU-s for 32 measured one-question hybrid forward/backward passes plus 5–15 GPU-s for the three full evaluation slates repeated four times. Estimate 40–110 GPU-s including compilation and warmup, ~.03 CPU-h, ~3–4 GiB host, ~7–12 GiB VRAM. Minimum ~1.5 GiB resident runtime, imports, shard, checkpoint and outputs, several GiB for packed tensors and gradients. Use 6G, 15 GiB VRAM and two CPUs at 178s, priority 2. No persistent checkpoints or tensors. Keep mlq logs.

### 2026-12-11 · Host-only hardware roster check

Use `scripts/v33/profile_live.py --device cpu --check-inputs` to report shapes and hashes without scoring. Same CUDA question policy as above. Expect at least one development case requiring more than one chunk. Floor two shards, SHA reads of the two shards and checkpoint, and 11 host packs. Expect ~8–18 CPU-s, 2–3 GiB RSS vs ~1 GiB runtime and one shard plus a pack. 4G cap, 2 CPUs, 55s. 0 GPU.

### 2026-12-11 · Real-input CPU read

36084 used the foldA Stage-1 checkpoint be0e1c8a…103bee with a newly initialized judge and the FP32 K4 prefix. Training positions 26, 31 both had four scans. Dev positions 2, 10 had three and two scans. In every comparison and A/A repeat, max absolute difference 0 for every watched tensor including training loss and every parameter gradient, score and gradient cosine 1.0, no top-1 change or other slot movements. With K4 the top-25 metric trivially covers the entire slate. Totals per training arm 18.24 vs 17.55 seconds, dev 4.14 vs 4.13. No meaningful throughput conclusion at K4 where CPU attention dominates. 48.21 CPU-s, 1.64 GiB anon, 2.10 GiB incl page cache.

36090 confirmed CUDA roster shapes without running CUDA. Training positions 0, 2, 4, 5, 8, 9, 11, 13 at K128, up to 98,304 padded slots and 196,608 pairs, 1–4 scans. Dev positions 2, 3, 4 with 608, 596, 601 candidates and 3, 2, 2 scans in 3, 2, 3 Forward chunks. 5.07 CPU-s, .68 GiB anon, 3.38 GiB including page cache. Lock the measured checkpoint and shard hashes in the profile. Recheck that the original git blob and registered data resolve in a linked checkout after the path repair. Same 4G/2 CPUs, ≤15 CPU-s, 0 GPU-s. No change to training or experiment inputs.

### 2026-12-11 · Linked checkout and fixture cost

36110 resolved the common repository root and loaded the pinned original module from a linked checkout, then rechecked all 11 host inputs and hashes from main. 4.20 CPU-s, .72 GiB anon, .76 GiB peak resident, no GPU. The linked checkout was read only.

36081's chunk-retention fixture alone used 2.35 CPU-s. Four single-instance chunks suffice to check split candidates, zero, partial and full retention and release. 36099 passed all 13 live scoring tests in 1.82 CPU-s combined, including the shortened case. One failure among the 110 wider tests was an outdated single-candidate exchange CLI fixture rejected by the new full-slate gate. After updating that fixture, 36112 passed all 100 tests covering exchange, served slates, training slates, masked replay, outside loss and serving. The CUDA comparison remains unmeasured.

### 2026-12-11 · Register isolated matching on shared hardware

The [CPU result above](#2026-12-11--host-lookup-and-next-contrast) measured ordered matching separately from the neural model. Small GPU batches could reverse that result if kernel launches and host synchronization outweigh sorting. Use this same bounded mass sample for a CUDA kernel comparison while the full profile awaits its separate admission.

First recover 36028's precursor-fraction grid and verify its four row, valid lane and match counts using CPU-only preparation. That run's scratch was removed after reporting. The old record gives uniformly spaced fractions and counts, leaving the endpoints to identify. Check candidate fraction ranges against the first shard question, then require agreement with all four count triples before treating it as a reproduction. Hash each selected ordered mass, carrier, charge, row, validity and query tensor. Run with two CPUs, 3G host cap, ≤25 CPU-s and 0 GPU-s. Expect ~1–1.6 GiB RSS with imports, one question and at most 80,000 × 64 ions in memory. The minimum is the store reader, one loaded shard, a CPU host pack and one ion table.

As a separate input condition add up to 64 real observed m/z values for the same scan, choosing highest intensity with stable tie order. The two conditions measure synthetic absent-window proxies and real spectral coordinates on real formula rows. Neither uses truth nor claims to be the model-selected absent axis. Use the pinned git module and the indexed matcher from the active tree. Time lookup only with all inputs including the original table already resident, excluding host preparation, H2D transfer and result checks. Interleave ABBA on each condition and question. Compare every ordered query, row and column including duplicates, with an independently hashed CPU reference. Report total and per-question wall and event times, allocated, reserved and process VRAM. Expect ordered equality and a speedup on the largest case, uncertain on the smaller three. No inference about ranking or end-to-end throughput.

### 2026-12-11 · Matching kernel controls and limits

36123 recovered 36028's published counts for every shard question using float64 linspace(.01, .99, 64) times the first scan precursor m/z. With one thread, mass packing and CPU indexed check took 3.93 CPU-s, .73 GiB anon, .75 GiB resident. Use these positions (0, 2, 3, 4), K128 prefix, scan zero, max 80,000 formula rows, .015 Da and 20 ppm. Check prior valid and match counts. On CPU run one ABBA block per question and condition to lock the input and CPU dense-reference edge hashes. 2G, two CPUs, 30s cap. Expect 6–14 CPU-s and ~1 GiB anonymous memory, versus a minimum of runtime, one host pack, one 39 MiB table and the largest sort's key and index workspace. Recheck CPU hashes after pinning under the same budget. No CUDA for either check.

GPU run separately admitted by the lead via mlq and gpuscope. Warm both arms once per question and condition, then four ABBA blocks each, 144 lookups total. Expect 0.3–3 GPU-s spent on lookups, floor one pass per matched condition through 2.83M or fewer sorted lanes or 524,288 or fewer interval searches with duplicate expansion. Estimate 6–15 CPU-s (~.004 CPU-h), 9–20 GPU-s including process start, context init, input loading and readout, 37s cap, 2G host and 2 CPUs. Minimum same imports and host pack as CPU check plus one CUDA context, ~46 MiB persistent device inputs and up to ~260 MiB transient sort indices, workspace and lookups. Expect ~1.2 GiB host anon and 0.8–1.6 GiB VRAM. Declare 2400 MiB including context. Abort before initialization below 4.25 GiB free. Bound PyTorch's allocator to ≤800 MiB and leave ≥384 MiB extra beyond measured context. No GPU run on the worker's authority.

### 2026-12-11 · Isolated matching CPU controls

[profile_ion_match.py](../../scripts/v33/profile_ion_match.py) loaded 304594bcaa as the reference. 36132 pinned eight combined SHA256 digests over the input tensors and reference edge triples. 36134 verified them, including every duplicate and position in both orders. The 64 strongest observed peaks generated 117215, 29259, 90731 and 76740 matches versus 9140, 1500, 4144 and 1368 on the sweep. The new CPU ratios are 3.46× then 3.57× on the sweep and 2.30× then 2.39× on observed windows. Question 4 on observed windows was close to even (0.97× then 1.00×). CPU times and resident peaks were 5.39 CPU-s, .97 GiB and 5.79 CPU-s, .78 GiB. 36132 touched MemoryHigh with page cache at 1.88 GiB and .96 GiB anon. The repeat stayed below it with 1.45 GiB incl page cache and .77 GiB anon. Keep the 2G host cap for CUDA. Only the setup and post-case checks consult process VRAM, outside timed lookup. Profile SHA256 d2350bd693f19d7d6ef43e8a7c03cbc0b9c71a6377c79b89fe7d061bbf1c4ab3.

### 2026-12-11 · CUDA lookup on the shared card

36138 (mlq attempt 30078, [profile_ion_match.py](../../scripts/v33/profile_ion_match.py) d2350bd6, dense A at 304594bcaa, indexed B at ion_index.py dc0a202b) ran alongside 35964. All eight input and ordered-edge hashes matched the CPU reference. A and B agreed exactly on every query, row and column including ties and duplicate matches in every repetition. The four questions produced 16,152 matched edges on the precursor sweep and 313,945 on observed coordinates per pass.

Means in ms per lookup after one warmup per arm, four ABBA blocks per cell, eight measured calls per arm. Each call used 8,192 queries and up to 80k formula rows from 128 candidates on the first scan.

| Shard position | Windows | Wall A → B | CUDA events A → B | Wall A/B |
| --- | --- | ---: | ---: | ---: |
| 0 | Sweep | 2.771 → 1.815 | 2.764 → 1.813 | 1.53× |
| 2 | Sweep | 8.130 → 2.116 | 8.123 → 2.109 | 3.84× |
| 3 | Sweep | 1.068 → 1.028 | 1.064 → 1.024 | 1.04× |
| 4 | Sweep | 0.949 → 1.053 | 0.946 → 1.049 | 0.90× |
| 0 | Observed | 4.496 → 2.658 | 4.492 → 2.653 | 1.69× |
| 2 | Observed | 2.192 → 2.232 | 2.188 → 2.229 | 0.98× |
| 3 | Observed | 2.203 → 2.683 | 2.199 → 2.678 | 0.82× |
| 4 | Observed | 2.406 → 2.022 | 2.403 → 2.014 | 1.19× |

Pooled wall times for 32 calls per arm were 103.35 → 48.10 ms (2.15× sweep) and 90.38 → 76.76 ms (1.18× observed). CUDA event totals were 103.18 → 47.96 ms and 90.25 → 76.59 ms. The comparable CPU recheck 36134 gave 3.57× and 2.39×. CUDA times varied sharply. The sweep at position 2 had three A calls taking 16.95–19.70 ms and one taking 0.46 ms. As a sensitivity check after observing that variation, the median of the 16 within-block A/B ratios was 1.21× on the sweep (B faster in 11/16 blocks) and 1.03× on observed windows (8/16). These repeats share only four questions. The heaviest case improved under both conditions, while a general gain on observed windows remains uncertain.

Initial context used 500 MiB with 5,662 MiB free before initialization. Highest sampled process VRAM was 932 MiB including context. PyTorch peaked at 271.6 MiB allocated and 304 MiB reserved under the 800 MiB allocator limit. Host 5.74 CPU-s, 7.05 s wall, 1.14 GiB anon, 1.24 GiB peak resident and 1.88 GiB including page cache. MemoryHigh recorded 686 reclaims under the 2G host cap. No OOM. Shared-card scheduling and host reclaim could affect individual timings. Neither proxy reconstructs the model-selected absent axis. Timing excludes table construction, transfers, neural scoring, loss and backward. The full CUDA ABBA is a separate measurement.

### 2026-12-11 · Full-scorer profile admission

Job 36149 is queued on the pinned 5b160c113 checkout after terminal 35964. Profile scoring only, no optimization or reserved outcomes. The ion-lookup timing above cannot establish end-to-end benefit.

### 2026-12-11 · CUDA full scorer

36149 succeeded (mlq attempt 30352, stdout SHA256 248c4786…429ca). [Profile](../../scripts/v33/profile_live.py) c444b646 compared A from 304594bcaa to B from 5b160c113 (joint 661c20f8, ion index dc0a202b), with common dependencies, the registered shard and checkpoint hashes, .02 floor and BF16. Both saw the same host packs. ABBA gave two timed calls per arm per question after one warmup per arm on the first case in each mode.

| Synchronized wall time | Questions | A ms/bag | B ms/bag | Pooled A/B | Median question A/B | Faster B |
|---|---:|---:|---:|---:|---:|---:|
| K128/Kgrad32 forward + loss + backward | 8 | 149.49 | 119.60 | 1.250× | 1.231× | 7/8 |
| Full 596–608 candidate dev scoring, 2–3 scans | 3 | 484.10 | 308.10 | 1.571× | 1.400× | 3/3 |

Training calls totaled 2.3918→1.9137 s, 19.99% less wall time, exceeding the predicted 0–12% reduction. Dev 2.9046→1.8486 s, 36.36% less, inside the predicted 10–40%. Forward and backward were timed together. These measurements exclude worker packing, optimizer, EMA, the decoupled L2-SP diagnostic and output comparisons. Each question has one ABBA block. Two A repeats were particularly variable, 127.8 and 322.0 ms at training position 9, 660.3 and 347.5 ms at dev position 3. Excluding those whole questions post hoc gives 1.169× and 1.356×. Training position 0 went from 128.68 to 134.33 ms.

All watched candidate, peak, absence and gradient masks matched. Against the first A, both B calls and the A repeat had zero changed ranks for every valid slot in all three score columns, top-25 overlap 1 and minimum score cosine >.99999999999999. Maximum score differences B/A vs A/A were 1.91e−6 vs 3.81e−6 on training and 7.63e−6 in both on dev. Minimum gradient cosine .999998266 vs .999997881 clears .99999. Maximum absolute gradient differences .001533 vs .001219 and loss differences 1.91e−6 vs 0 show finite drift. Ranking at initialization is a limited check because both residual outputs start at zero. The experiment compares two implementations under the same hybrid policy. It does not measure trained ranking, hybrid versus full derivatives or generalization.

PyTorch peak allocated GiB was 2.17→2.04 in training and 3.87→4.29 on dev. Retaining chunks costs memory. The roster excludes large training shapes by design. Do not size training from these peaks. Job wall 31.19 s, CPU 24.97 s, peak resident 2.85 GiB, anonymous 2.73 GiB, 4.22 GiB including page cache. No MemoryHigh events. Three shared-card gpulog windows including 36148 averaged 113.6 W, max window memory 7.07 GiB, with 36149 busy 15.1% of 30 sampled seconds. These coarse samples include setup and output checks.

Use B as the speed baseline for future live work. The later [activation retention](2026-12-11_v33_gradient-cost.md) and [dispatch changes](2026-12-11_v33_live-launches.md) need their own CUDA comparisons. Their estimated savings cannot be added to this result. [35964](2026-12-11_v33_joint-forward-pairformer-factorial.md) completed training on 15e36b13b and failed checkpoint eligibility. Its exact hybrid comparison differed by 1.91e−6. Independent CUDA repeats here show similar noise, but the separate pre-substitution relative discrepancy .14971 exceeded .05. Under BF16 the printed .09714 absolute difference was diagnostic. Isolate repeat noise and shape dependence on the same trained rows, matching padded dimensions across the selected and discovery paths before changing the implementation. Keep the locked gates. Same-formula swap AUROCs .545 physical and .623 total, and training rival bias −.1571 nats independently block release.

---
date: 2026-12-12
line: discovery
arm: atom-reduce
status: completed
result: 41239 captured forward and gradient, 256×4×128×8×48 BF16 2.618→.243 ms (10.79×), L=32 1.263→.151 ms (8.38×), FP32 maximum gradient error 1.74e−6.
topics: architecture, inverse, neural-ranker
code: src/casmi/inverse/atom_reduce.py
scratch: data/tmp/discovery_atom_reduce_20261212/
---

## 2026-12-12 · Exact local atom reduction

[Atom-ion](2026-12-12_discovery_atom-ion.md) compares each of 128 observed peaks with all valid atoms of eight molecules on four heads. Records search logsumexp found earlier [tautomer aggregation](2026-11-28_ideate-chem_forward-tautomer-aggregation.md), a different axis. Fuse scale, mask, local log-mean-exp and influence averaging, recomputing normalizers in FP32 on backward. All reductions have a fixed order, zero result and gradient for empty graphs. Compare to the direct FP32 function on identical inputs with FP32 and BF16 data. Expect <2e−5 forward, dot and influence absolute errors on standard-normal FP32, BF16 norm error <.001 vs float oracle cast to caller dtype. Compare direct and fused at [the actual architecture](../../src/casmi/inverse/atom_ion.py) shape, with CUDA graph replay and repeatability. Expect ≥2x on forward and backward combined. No outcome data.

CPU fixture 5 CPU-s (3s imports), .6 GiB RSS vs .4 imports, cap 2 GiB, 26s. GPU profile 12 GPU-s including JIT, 13 CPU-s and 1.5 GiB RSS / .9 anonymous vs ~.65 GiB interpreter, 3 GiB host 5 GiB device and 45s guard. For 256×4×128×8×48 BF16 50.3M inputs, minimum forward+backward 302MB traffic for streaming logits twice and writing gradients once, .17ms at 1.79 TB/s, plus FP32 reductions, gradient of influence and activation reload. Compare actual mixed precision and full precision controls, capture repeated passes. Call only on forward tensors, preserve shape contract. Use tolerances instead of requiring bitwise match to low-precision accumulation.

### 2026-12-12 · 41235 and 41239

41235 CPU oracle passed .36 GiB anonymous. [41239 profile](../../scripts/discovery/atom_reduce_profile.py), source e2f205bf, 4.961s, 5.28 CPU-s, 1.60 GiB RSS and .96 anonymous. GPU reserve .934 GiB (sampled peak 1.4 GiB), board power 277 W sampled during 41229+41239+41243. All six repeated output and gradient triples identical, including inactive rows, singleton atoms, non-power-of-two peak counts and strided incoming gradients. Max FP32 discrepancy vs oracle 8.94e−8 value, 1.86e−9 logits gradient, 1.74e−6 influence gradient. Max BF16 relative norm error for logits gradient 4.49e−6 vs cast FP32 oracle. Arithmetic differs from original low-precision reduction, including scale applied directly after converting logits to FP32.

Captured timing interleaves torch and fused forward + backward, 120 iterations apiece, 256 owners four heads 128 ions eight candidates. At 48 atom slots 2.618→.2427 ms, 10.79×. At 32 slots 1.263→.1507 ms, 8.38×. These timings exclude first-use compilation, score GEMM and upstream model. The test used random masks, one candidate always empty, and one singleton per owner. CUDA warned of an AccumulateGrad stream mismatch during graph setup. Replay completed. Numerical repeat checks preceded capture. Use an explicit current stream for captures in training. [Implementation](../../src/casmi/inverse/atom_reduce.py) assumes finite active inputs and supports fixed lengths through 128.

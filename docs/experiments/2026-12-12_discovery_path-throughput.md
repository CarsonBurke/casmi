---
date: 2026-12-12
line: discovery
arm: path-throughput
status: running
result: unknown
topics: speed, architecture, training-recipe
code: scripts/discovery/path_throughput.py
---

## 2026-12-12 · Forward and backward through directed complements

Search for path-reader, hazard, 39112 and BF16 scatter found [39112](2026-12-12_discovery_path-reader.md), [39013](2026-12-12_discovery_cleavage-two-pack.md) and [36618](2026-12-11_v33_grad-order.md). 39112 measured 35.53–44.17 ms/update per 128 × 128 at 162,304 bridges, 239,104 primary, 259,840 ring and 1,305,344 secondary events. 39013 measured 3.94 billion events/s for packing and features alone. CUDA sums can vary even between identical operands. Preserve all implications of the directed links, opposite roots, two precursor hypotheses, mark channels, coupled gradient and integrated absence. Preserve individual hidden units, parameter names, BF16 rounding and interventions. No training, target, protected roster, raw answers or score estimation. Run the release on the signed receiver inputs only, 128 × 128 balanced in exactly its two-axis sampler. Directional derivatives use synthetic upstream values independent of answers. Scope is through full neural output and backward, no optimizer.

At 1,305,344 events, one BF16 [E,16] intermediate is 41.77 MB. Each of two BF16 [E,32] input blocks costs 83.54 MB. Two reads of each for forward and backward, one pass over both [E,2] edges, two atomic endpoint gradients in FP32, reading the hidden and rate values and emitting each peak mass makes a conservative ~640 MB working lower bound for the secondary path with already prepared descriptors. A single step moves several GB even if most of the intermediates remain in cache. At the hardware stream ceiling near 1.8 TB/s the secondary path alone has a ~.36 ms physical traffic floor before reduction, transposition and recomputation. At ~1.3 billion multiply-adds for each input transform and weight adjoint pair, tensor arithmetic should be well below one ms. Predict either the highly recurrent endpoint gradient scatter or a very tall, narrow matrix parameter reduction contributes at least half the observed update and can be replaced. Target ≥3× whole-reader warm replay acceleration and equivalent dispatch under graph capture. Retain the original signed reader and provide new opt-in code.

GPU through mlq priority 2 + gpuscope, 2 CPUs, 3 GiB host, 9 GiB VRAM, 35s cap, initial measured trace forecast 14–25 GPU-s incl 6–10s authenticated source, 3s cold JIT and capture and ≤2s actual work. CPU .005 h expected vs .002 h import/source minimum, 3.2 GiB mapped RSS and 1.65 GiB anonymous expected vs ~1.05 GiB anonymous runtime + 1.5 GiB resident source and features. Device ~6.8 GiB incl ~4 GiB resident, ~1 GiB intermediate and CUDA runtime. Interleave forward/backward and captured single-call latency, avoid timing on concurrently running exclusive jobs. Keep only aggregate timings in the record and authenticated mlq logs.

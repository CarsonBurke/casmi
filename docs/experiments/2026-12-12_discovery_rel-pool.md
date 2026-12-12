---
date: 2026-12-12
line: discovery
arm: rel-pool
status: completed
result: "38519 synthetic B256×K128×S48 BF16 CUDA graphs. Shared-site forward and backward .793 ms vs 11.752 ms Torch (14.82×), max abs forward 1.43e−6, relative gradient L2 2.98e−5. 11 tests passed."
topics: inverse, architecture
code: src/casmi/inverse/rel_pool.py
---

## 2026-12-12 · Shared-site likelihood and correlation pooling

Search for site and triton found no same-operator trial. [Rooted evidence](../ideas/rooted-ion-credit.md) needs the joint affinity of two channels to the same site. [38485](2026-12-12_discovery_read-depth.md) motivates 128 offers. Compare explicit FP32 PyTorch operations to the fused reduction, including backward. For each valid site add its four root scores and divide by two. Return the live-site mean, log mean exponential with a zero background site, and the joint log mean exponential of each adjacent channel pair with both marginals subtracted. Background participates in the joint event too. Empty candidates yield zero and cannot backpropagate. Reduce duplicate contributions in FP32.

Prediction before execution. On 256 × 128 offers of up to 48 sites each, 16 channels and 16,384 codes, I expect under 2e−5 absolute forward error at unit input scale and under .001 relative L2 gradient error with BF16 input and duplicate codes. Expect fused forward plus backward below 2 ms and over 4× the throughput of direct eager PyTorch using interleaved CUDA graphs. Costs are synthetic kernel costs, without dataset labels or model outputs. Include a repeated-key head and a sparse tail, empty rows, permutation and a held shape with unusual magnitudes. Check CUDA graph replay and report measured maxima.

CPU fixtures via cpujob, 1 CPU, 2G. Expect .001 CPU-h and .5 GiB anon, minimum .0004 CPU-h and .25 GiB for Torch imports. GPU profile via gpuscope, priority 2, 2 CPUs, 4G host and 8G VRAM. Expect .003 CPU-h, 9 GPU-s inclusive of cold JIT, 1.2 GiB anon and 5 GiB VRAM. Floor .0005 CPU-h and .4 GiB host startup. A complete fused read and gradient must at least touch dense 134 MB BF16 scores and gradient, 12.6 MB of codes, and two 6.3 MB result arrays, about .16 ms at 1.79 TB/s for dense accesses alone. Full FP32 gradient scratch adds 268 MB. Torch control alone writes 403 MB gathered FP32 and its gradient per step. A practical profile with both paths and warmups has a compute floor near .04 GPU-s, excluding process startup and compilation. No data products.

### 2026-12-12 · Fixture import

38511 CPU passed 9 with .35 GiB anon. 38513 stopped in GPU fixture setup because the common test harness expected torch.utils._triton to have been imported before the cache reset. Added this import to the new test. Same parity question and predictions. Expect 5 GPU-s for a separate small-shape test with the same startup floor, 3G/3G cap.

### 2026-12-12 · Paired measured costs and numerical error

[38516](../../tests/test_inverse_rel_pool.py) passed both GPU cases for FP32 and BF16, giving 11 total tests with CPU. The malformed-index case produced a nonfinite result without reading outside the score table. The CPU fixtures include a pair with identical marginal evidence and changed shared-site association. The sign changed as expected when both channels favored the same site versus different sites.

[38519](../../scripts/discovery/rel_pool_profile.py) used 12 paired replays per arm in alternating order. It measured the [fused kernel](../../src/casmi/inverse/rel_pool.py) at **.793 ms** median forward plus backward against **11.752 ms** in native Torch with the same CUDA graph capture, a ratio of 14.82. The synthetic profile chooses uniform site counts 0…48 apart from mandatory empty and full endpoints. Coarse codes repeat over 63 values, with progressively wider ranges at other radii. This is a throughput comparison. Code and fixture digests begin 8521e4e702a6 and 2d9e9c3cec92 respectively.

| Input | Max absolute forward error | Max absolute gradient error | Relative L2 gradient error |
|---|---:|---:|---:|
| BF16 unit scale | 1.43e−6 | .00390625 | 2.98e−5 |
| BF16 replaced table and reversed sites on captured graphs | 1.43e−6 | .00390625 | 2.48e−5 |
| FP32 scale 120, 3×29×47 | 1.53e−5 | 2.70e−5 | 2.71e−6 |

All empty results and all padding gradients were exactly zero. Duplicate addresses use FP32 atomic addition before the final cast to the input dtype. Finite-precision order differences are possible. The reader still needs its own fit and held-owner measurement.

MLQ reported 38516 and 38519 each at 5.04 measured seconds, 4.83 and 3.81 CPU-s, .95 and .99 GiB anon. The profiler process measured 1.65 GiB peak RSS, .526 GiB CUDA peak allocated for fused alone, 1.33 GiB allocated with the comparator and 2.27 GiB reserved. The original VRAM estimate overcounted overlapping lifetimes of transient tensors. Declare 2G host, 3G VRAM and one CPU for repetitions of this profile. Correction to the analytic cost above. Dense input scores are a storage requirement in this interface, while the actual gathers visit only active codes. The dense gradient path unconditionally writes 268 MB of FP32 zeros then reads 268 MB and writes 134 MB to cast the result. This represents about .37 ms at nominal bandwidth before atomics and cache effects.

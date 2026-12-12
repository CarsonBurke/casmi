---
date: 2026-12-12
line: discovery
arm: rel-pool
status: running
result: unknown
topics: inverse, architecture
code: src/casmi/inverse/rel_pool.py
---

## 2026-12-12 · Shared-site likelihood and correlation pooling

Search for site and triton found no same-operator trial. [Rooted evidence](../ideas/rooted-ion-credit.md) needs the joint affinity of two channels to the same site. [38485](2026-12-12_discovery_read-depth.md) motivates 128 offers. Compare explicit FP32 PyTorch operations to the fused reduction, including backward. For each valid site add its four root scores and divide by two. Return the live-site mean, log mean exponential with a zero background site, and the joint log mean exponential of each adjacent channel pair with both marginals subtracted. Background participates in the joint event too. Empty candidates yield zero and cannot backpropagate. Reduce duplicate contributions in FP32.

Prediction before execution. On 256 × 128 offers of up to 48 sites each, 16 channels and 16,384 codes, I expect under 2e−5 absolute forward error at unit input scale and under .001 relative L2 gradient error with BF16 input and duplicate codes. Expect fused forward plus backward below 2 ms and over 4× the throughput of direct eager PyTorch using interleaved CUDA graphs. Costs are synthetic kernel costs, without dataset labels or model outputs. Include a repeated-key head and a sparse tail, empty rows, permutation and a held shape with unusual magnitudes. Check CUDA graph replay and report measured maxima.

CPU fixtures via cpujob, 1 CPU, 2G. Expect .001 CPU-h and .5 GiB anon, minimum .0004 CPU-h and .25 GiB for Torch imports. GPU profile via gpuscope, priority 2, 2 CPUs, 4G host and 8G VRAM. Expect .003 CPU-h, 9 GPU-s inclusive of cold JIT, 1.2 GiB anon and 5 GiB VRAM. Floor .0005 CPU-h and .4 GiB host startup. A complete fused read and gradient must at least touch dense 134 MB BF16 scores and gradient, 12.6 MB of codes, and two 6.3 MB result arrays, about .16 ms at 1.79 TB/s for dense accesses alone. Full FP32 gradient scratch adds 268 MB. Torch control alone writes 403 MB gathered FP32 and its gradient per step. A practical profile with both paths and warmups has a compute floor near .04 GPU-s, excluding process startup and compilation. No data products.

### 2026-12-12 · Fixture import

38511 CPU passed 9 with .35 GiB anon. 38513 stopped in GPU fixture setup because the common test harness expected torch.utils._triton to have been imported before the cache reset. Added this import to the new test. Same parity question and predictions. Expect 5 GPU-s for a separate small-shape test with the same startup floor, 3G/3G cap.

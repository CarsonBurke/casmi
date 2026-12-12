---
date: 2026-12-12
line: discovery
arm: transfer-kernel
status: completed
result: "38636 two deterministic site reductions, B256×K128 BF16 .181 ms vs 1.386 ms (7.66×), B128×K41 FP32 .0494 ms vs .1575 ms (3.19×). Both 5/5 exact graph replays, seven tests passed."
topics: inverse, architecture
code: src/casmi/inverse/residual_kernel.py
---

## 2026-12-12 · Deterministic moments of the competitive support

The records search found [38519 shared-site pooling](2026-12-12_discovery_rel-pool.md) and [38570 loss on the complete conditional reader](2026-12-12_discovery_rel-reader-grade.md). The new [residual](2026-12-12_discovery_transfer-residual.md) needs a membership moment per query and code, and a sum of eight indexed values per query, candidate and radius. For each positive code take the total search mass, fraction of nonempty offers containing the code, and membership of the selected offer. A candidate with zero mass can be live. Assign zero selected mass for misses and no contribution from ID zero. Inputs have already masked repeated codes in each offer. Recover these statistics with integer membership bitsets and fixed-order FP32 subset sums. Check accumulation on real production shapes with synthetic inputs and no model or panel outputs.

Forecast before execution. 256 × 128 offers × 48 × 4 codes per batch, about 22 active sites, IDs in 1…16383. Expect maximum probability error under 2e−6, exact chosen membership, uniform error under 1e−7 and maximum FP32 sum error under 2e−5 at unit input scale. Require identical fused replays. Expect combined forward below 1 ms and >3× acceleration versus eager Torch on captured graphs. Include actual 41-wide shape, candidate indices 31/32 and 127, all empty cases, a miss, repeated codes across candidates, zero-probability active candidates, scattered radius padding and mutated graph buffers.

CPU via cpujob 1 CPU and 2G. Predict .001 CPU-h and .5 GiB anonymous memory, startup floor .0003 CPU-h and .25 GiB. GPU unit checks and paired graph profile via gpuscope priority 2, 1 CPU, 2G host and 3G VRAM per launch. Predict .0015 CPU-h, 1.1 GiB anon and 6 GPU-s per launch including cold compilation, minimum .0004 CPU-h and .4 GiB startup. At 256 × 128, mandatory code input and moments output total 62.9 MB. Dense map construction and reading 67.1 MB of membership each way adds 134.2 MB. Reading each active BF16 site row once per occurrence adds 46.1 MB. Ideal transfer floor ~.14 ms per pair at 1.79 TB/s, ignoring atomic scatters, cache and lookup overhead. Dense Torch gather is 201 MB FP32 per replay plus masks and sums. Expect under 1.6 GiB peak allocated including both controls. No persistent data generated.

### 2026-12-12 · Measured agreement and throughput

[38624 and 38627](../../tests/test_inverse_residual_kernel.py) passed five CPU and two GPU tests. [38636](../../scripts/discovery/transfer_kernel_profile.py) compared the two reductions combined in 12 paired CUDA graph replays per path with alternating order. Both shapes also repeated bitwise on all five consecutive fused replays. The membership path atomically combines integer bit masks and counts, then adds subset masses in fixed order. Only the native Torch comparator has unordered floating additions. These timings exclude construction of the unique site codes, inference tables and probabilities.

| Owners × offers | Table | Mean sites per radius | Fused median | Torch median | Speed ratio | Max error p | Max error uniform | Max error summed evidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 256 × 128 | BF16 | 22.13 | .18086 ms | 1.38560 ms | 7.66 | 5.96e−7 | 2.98e−8 | 1.91e−6 |
| 128 × 41 | FP32 | 22.44 | .04941 ms | .15747 ms | 3.19 | 2.38e−7 | 5.96e−8 | 3.81e−6 |

Chosen membership agreed exactly. Error maxima include the altered code IDs, probabilities, choices and table after graph capture. Fractions and probability sums use FP32 arithmetic. Integer identity checks for ubiquitous features should allow for rounding below one. The synthetic data exercise masking and duplicate incidence across candidates. No ranking or training outcome is inferred. SHA-256 prefixes 06fd4c101f1f for the [kernel](../../src/casmi/inverse/residual_kernel.py), cb6bb54d6649 for the profile and 5e5065906801 for the tests.

MLQ reported CPU seconds 2.04, 5.64 and 3.31 and peak anonymous .36, .85 and 1.01 GiB for 38624, 38627 and 38636 respectively. GPU leases ran 6.06s and 3.03s in measured usage. The profile process measured 1.60 GiB peak RSS and .188 GiB fused CUDA allocations, .365 GiB including the comparator. Short transient gather lifetimes leave the combined peak below the original budget. A repeat can use 2G host, one CPU and 2G VRAM.

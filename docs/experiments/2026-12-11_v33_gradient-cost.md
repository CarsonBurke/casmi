---
date: 2026-12-11
line: v33
arm: gradient-cost
status: completed
topics: speed, forward-model, training-recipe
result: "512 training shapes at 1 GiB predict 1577/3010 avoided K32 replay blocks vs 1412 in stress. One real CPU K4 reduced invocations 18 → 12 with all 399 gradients exact. No CUDA test."
---

## 2026-12-11 · Prediction

[Arm A](2026-12-11_v33_joint-forward-pairformer-factorial.md) 35964 finished its first three training epochs at 1063.43, 2042.43 and 3332.93 cumulative seconds for 2010 updates of eight distinct microbatches each except the trailing partial update. Eight separate calls per full update and one failed 1.5 GiB allocation near the start. The pinned foldA/s1 uses identical per-batch activation checkpointing across three 256-channel cascade layers and up to four collision energy heads regardless of packed size. The [Protenix review](../protenix-review-2026-12-11.md) identifies gradient paths as scientific choices. Preserve every path and live updated weight. The [lookup timings](2026-12-11_v33_live-scoring.md) do not establish that one isolated kernel could change whole-loop cost by an order of magnitude.

Test [shape-aware gradient reuse](../ideas/shape-aware-gradient-reuse.md) against the identical checkpoint policy at 5b160c113. Predict saved activation capacity on the typical selected K32 pack suffices to avoid at least half the repeated cascade and energy blocks with an additional 1 GiB working allowance. Estimate a ceiling using gradient-pass shapes and candidate sharing across the discovery pass. Expect dramatically less than 10× from checkpointing alone. Measure precise module call counts, parameter gradients and every returned tensor on small CPU fixtures including the missed-truth pass, full gradient and mixed K-grad. Weight updates and label policy unchanged. No GPU, holdout or scoring runs.

First derive shapes on all fold-1 shard-zero training bags, using only scan IDs, spectrum metadata, ordered candidate IDs and registered atom, bond, formula and fragment store sizes. Do not read training truth for selection. K128 all, K32 balanced random positions as a work proxy, K32 largest structures to stress the tail. Preserve actual per-bag scan count up to four and report active energy width from recorded conditions. One shard, sorted unique store lookups, layout planning, no neural inference. Floor 2–4 CPU-s and ~.65 GiB runtime plus one loaded shard and size arrays. Forecast 5–24 CPU-s, ~1.5 GiB resident, cap 3G and two CPUs for 45s. Small tests under 3G two CPUs, ~5–22 CPU-s vs imports and a few CPU backward passes, ~1 GiB RSS. No persistent tensors.

### 2026-12-11 · Shapes and predicted work ceiling

36153 measured all 512 training questions in shard zero, ordered molecule rows SHA256 0d3cac3c…fb0e, 65,004 unique rows. 511 slates of 128 and one of 10. 160/136/122/94 questions have 1/2/3/4 scans. Calibrated energy widths from the raw scan conditions are 123/7/191/191 questions with 1/2/3/4 live energies, treating missing energies as four quadrature nodes. 4.52 CPU-s, .53 GiB resident, .52 GiB anon and 2.02 GiB including page cache.

| Pass | Median / max padded fragment slots | Median / max fragment-scan pairs | Total slots | Total pairs × active energy widths |
| --- | ---: | ---: | ---: | ---: |
| K128 discovery | 65536 / 1048576 | 131072 / 2097152 | 45000704 | 288918528 |
| Random K32 proxy | 16384 / 262144 | 32768 / 524288 | 11294720 | 72291840 |
| Largest K32 by fragment count | 24576 / 262144 | 49152 / 786432 | 13135872 | 84835840 |

Random K32 approximates gradient volume. Actual selected rows depend on live scores. The largest structures give a stress comparison. Padding ratios are 1.24× for slots and 1.21× for pairs in discovery. A processed-row model with backward costing twice forward has replay share G/(D+4G) for discovery D and gradient subset G. Erasing all replay would save 12.5% for both proxy slot and energy work, up to 13.6% for stress. An upper bound inside this model only. Launch overhead favors reducing dispatch, while non-checkpointed phases reduce the whole-step gain. Activation reuse alone cannot plausibly explain an order-of-magnitude change.

Next estimate removable replay at 512, 1024 and 2048 MiB per joint graph, using separate shape costs for cascade blocks and energy heads. Rank cascade before energy by dense arithmetic per saved byte. Preserve checkpointing on the heavy tail and use native PyTorch autograd where the shape allowance permits. No PyTorch device allocation queries or caches between invocations. Reuse the 36153 preflight and budgets once to count activation decisions. Compare all real gradients on the first eligible train prefix from the earlier [CPU read](2026-12-11_v33_live-scoring.md) with the same foldA Stage 1 weights, FP32 and a fresh judge. Compare checkpointed training and large allowance without optimization, record exact gradients and actual saved tensor bytes via diagnostic hooks. Expect an exact CPU match. Counts and saved tensor diagnostics only, no CUDA timing projection. Predicted 12–35 CPU-s for the CPU check versus two Forward and backward passes on K4/Kgrad2, 2.4 GiB RSS vs imports, one checkpoint, one shard and gradients. Cap 4G, two CPUs, 60s. 0 GPU.

### 2026-12-11 · Shape policy and exact checks

36165 reran the 512 input shapes with [grad_cost_shapes.py](../../scripts/v33/grad_cost_shapes.py). 3.95 CPU-s, .52 GiB resident. In the K32 random proxy the total replay opportunities are 1536 cascade blocks and 1474 energy blocks. In this analysis a block represents one pass over the selected shape, even when split internally into smaller matrix multiplies. The allowance charges the padded slots and actual number of energies. It covers estimated retained activations only. Outside workspace, allocator reserve and other neural layers can still dominate. Shape estimates below use the 256-channel FlexAttention BF16 configuration.

| Allowance | Avoided cascade calls | Avoided energy calls | Avoided cascade slot work | Avoided energy pair work | No retention |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 MiB | 650 | 143 | 28.3% | 3.9% | 32 questions |
| 1024 MiB | 1238 | 339 | 62.7% | 9.2% | 9 questions |
| 2048 MiB | 1476 | 1065 | 84.8% | 49.5% | 1 question |

At 1 GiB that is 1577/3010 replay blocks in the random proxy and 1412/3010 for the largest-fragment K32 stress selection. The half-coverage prediction holds only in the random proxy. The full K128 discovery pass still runs once without gradients. Its work is excluded from those percentages. Padding, live top-K selection and neural operator costs prevent interpreting counts as speed ratios.

36172 [grad_cost_parity.py](../../scripts/v33/grad_cost_parity.py) used foldA/s1 checkpoint be0e1c8a…103bee and training position 26 in shard zero, row hash d15c4901…fd0b, first four candidates with four scans and Kgrad2. In CPU FP32, the gradient-selected pass retained all permitted blocks under an intentionally large 8 GiB allowance because the non-Flex path charges dense padded attention. Cascade and energy module invocations including discovery fell from 9 and 9 to 6 and 6. Max absolute error zero on every watched score, intermediate, loss and all 399 active parameter gradients. Gradient cosine 1 and no slot movement. The hooks counted 803835637 → 1168497823 bytes of unique saved storages, excluding model parameters and buffers. This count differs from peak memory. 12.48 CPU-s, 1.87 GiB peak resident and 1.86 GiB anon.

36180 passed 21/21 synthetic CPU tests including full-gradient, hybrid missed truth with auxiliary likelihood, missing target, BF16 and FP32 derivatives and RNG preservation. The training option `--grad-reuse-mib` defaults to zero. No additional tensor survives across joint calls or optimizer updates. No measured GPU memory or throughput gain yet. Verify partial energy retention and serving import closure with the same fixture budget, up to 24 CPU-s, two CPUs, 3G.

### 2026-12-11 · Partial retention and packaging

36188 passed all 34 tests, including the serving import closure, all joint Forward fixtures and the partial retention control. One saved energy head reduced six invocations to five with exact loss and parameter gradients. CPU 14.97 s, .71 GiB peak resident, .70 GiB anon. PyTorch warned that the CPU BF16 RMSNorm used a fallback for FP32 weights. The implementation is commit 88d750fb73 on feat/v33-gradient. Keep the policy opt-in pending matched GPU profiling on real gradient subsets. No CUDA or held-out owner reads in this experiment.

### 2026-12-11 · Integrated sampler fixture

36266 on main, 703 passes plus three failures across 71 files in 84.48s, peak anon 1.48 GiB. Both auxiliary missed-target budget fixtures still patched the old public selector after importance weighting moved the model to a shared two-output sampler. Force a clear top candidate through the actual sampler and check the selected slot, both auxiliary and joint gradient budgets and every gradient and RNG result. Same fixture budget. The third failure concerns ordered ion inputs and is tracked in the [ion study](2026-12-11_v33_ion-teacher-fit.md).

---
date: 2026-12-11
line: v33
arm: grad-retention
status: completed
result: "CUDA 36497, 1 GiB saved 21/29 replays on 5 K128 training bags. Backward 33.76→29.58 ms, total 106.35→102.11. Gradient agreement gate failed on 5/10 B/A and 2/5 A/A. Keep opt-in."
topics: speed, forward-model, training-recipe
---

## 2026-12-11: grad-retention (v33)

### 2026-12-11 · Registration

[Shape study](2026-12-11_v33_gradient-cost.md) 36165 predicted that 1 GiB retains 1577 of 3010 checkpointed blocks on 512 random K32 subsets. 36172 confirmed exact gradients on a small CPU prefix with an 8 GiB allowance. Actual selection is score-dependent. [Live scoring](2026-12-11_v33_live-scoring.md) 36149 measured 119.60 ms for prepacked K128/Kgrad32 training on eight cases before subsequent dispatch changes. Measure [activation retention](../ideas/shape-aware-gradient-reuse.md) on the current live hybrid scorer. No fitting, optimizer, EMA, validation or confirmation data. Only the estimated activation allowance changes, zero for A vs 1024 MiB for B.

Use [profile_grad_retention.py](../../scripts/v33/profile_grad_retention.py), the pinned foldA Stage 1 checkpoint and fold-1 shard zero. Reuse each immutable pack. Both arms share one model with the same nonzero initial judge readouts, full K128 discovery, the label-blind K32 sample and matched generator states. Measure the first five registered training cases from 36149 at positions 0, 2, 4, 5 and 8 (one to four scans, 6144–98304 discovery slots, 24576–196608 pairs). These exclude the largest tail. The CPU comparison uses the single registered training prefix at 26, K4/Kgrad2, with the same 1 GiB setting. CPU FP32 charges dense attention, so the eligible blocks can differ from CUDA BF16.

Warm A and B once on each case with hooks counting the forward and replay calls, padded slots and pairs, and the budget charged across selected and auxiliary passes. Remove all hooks before timed ABBA. Measure synchronized elapsed forward, loss and backward together. Also report stage intervals using CUDA events or CPU wall time. The primary ratio is the sum of A times over the sum of B times. Also report paired means, median question ratio, allocated and reserved peaks. Exclude diagnostics, preparation and output comparisons from timed spans. Predict 2–10% lower pooled time and fewer cascade or energy replays. A negative or unstable speed result means no evidence to change the default from this sample. The activation charge is a policy estimate. Peak memory can include workspace outside that allowance.

Compare B and the A repeat with first A for all outputs, active parameter gradients, masks and RNG states. Require exact CPU parity. Expect GPU gradient cosine >.99999, no top-1 or top-25 changes, no mask or RNG difference and score shifts comparable with A/A. Any material disagreement or no actual replay reduction blocks a throughput recommendation. No numerical guard changes. Diagnostics at initialization cannot address the separate trained model gates of 35964.

CPU script estimate 24–45 CPU-s, 2.4–3 GiB RSS, minimum ~18 CPU-s and 1.5 GiB for imports, shard, checkpoint, one live graph and two gradient vectors. Use cpujob 4G, two CPUs, 70s. Small CPU fixtures target 4–10 CPU-s and .8 GiB, minimum ~3 CPU-s and .5 GiB to import the model and run one tiny comparison. Use 2G, one CPU, 23s. Zero CUDA worker jobs. No persistent outputs beyond queue logs.

For separate lead admission, CUDA floor ~3.6 GPU-s for 30 calls at the earlier K128 rate plus loading the same inputs, compilations and readouts. Expect 18–45 GPU-s, .006–.015 CPU-h, 3–4 GiB peak host vs ~1.5 GiB minimum, 4.5–6 GiB VRAM vs ~2 GiB for the prior profile's allocated tensors and the device context. Use mlq priority 2, 2 CPUs, `--memory 5G --vram 7G --time-limit 76s` and the command below from a pinned checkout with the shared venv.

```sh
scripts/host/gpuscope --mem 5G --vram 7 --time-limit 76s -- .venv/bin/python scripts/v33/profile_grad_retention.py --device cuda
```

### 2026-12-11 · CPU evidence

36480 used script SHA256 345e6a5d…44a30e, joint scorer be3f463a and training position 26 (d15c4901…18fd0b). With K4, four scans and Kgrad2, both arms processed 4096 discovery slots and 6144 pairs, then 4096 selected slots and 3072 pairs. B charged 95502336 bytes, saving three energy replays. All three dense cascade layers still replayed. There was no auxiliary miss on this question. All returned fields, loss, masks, RNG states and 399 parameter gradients matched exactly in every comparison. Means 4116.09→4169.57 ms per bag on one CPU, no demonstrated CPU speed benefit. 28.92 CPU-s, 2.23 GiB process peak RSS, 1.70 GiB anonymous. The CUDA FlexAttention policy has a different cost estimate.

36486 exposed an incorrect test expectation that two dense padded blocks costing over 512 MiB each would both fit the single 1 GiB allowance. 36489 passed 3/3 after checking that one replays on the forced auxiliary miss, .55 GiB anonymous. Other checks cover changed identities, RNG, gradients, ranking, over-budget auxiliary charges and removal of all instrumentation before timing. The aggregate passed flag tests numerical agreement and some replay reduction. Timing requires a separate read.

### 2026-12-11 · CUDA time and failed gradient agreement

36497 on 95e537374 (mlq attempt 30434, stdout SHA256 31169ed5…bdd298) finished all five ABBA blocks and exited 1 on the registered gradient criterion. The script and scorer matched 36480. Every measured call produced 399 active parameter gradients. K128 discovery, selected K32 shapes, masks and RNG states agreed. None of these five cases exercised an auxiliary miss.

| Training position | Scans | Selected slots | Selected pairs | Cascade + energy replays saved | A→B mean wall ms | A→B backward event ms |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 8192 | 8192 | 3 + 4 | 106.06→97.11 | 37.22→29.45 |
| 2 | 3 | 12288 | 49152 | 3 + 1 | 97.84→94.94 | 29.08→26.82 |
| 4 | 2 | 16384 | 24576 | 3 + 0 | 109.17→107.30 | 32.78→29.44 |
| 5 | 1 | 24576 | 24576 | 2 + 0 | 131.38→128.68 | 39.15→36.41 |
| 8 | 4 | 4096 | 6144 | 3 + 2 | 87.30→82.50 | 30.59→25.77 |

Wall 1063.48→1021.07 ms over ten calls per arm, 3.99% lower within the prediction. Faster on all five question means. Pooled A/B 1.0415× and median paired 1.0305×. Mean CUDA event times in ms were 72.10→72.05 forward, .472→.465 loss and 33.76→29.58 backward. Backward fell 12.4%. Retention spared 14/15 cascade replays and 7/14 energy replays, corresponding to 87.5% of replayed cascade slots and 35.4% of replayed energy pairs. The full discovery pass stayed unchanged. The five shapes fit more retained blocks than 36165's 512-question proxy. A result on these small cases cannot determine the cost on heavy training tails.

The gradient cosine requirement >.99999 failed against the first A on 5/10 B calls and 2/5 A repeats. Both B calls and repeated A failed at positions 2 and 8. The second B also failed at position 4. Minimum cosines .999987099 B/A and .999987774 A/A. Maximum absolute gradient differences .01264 and .00879. Maximum total logit differences .001726 and .002178, Forward-only .000003815 and .000001907, loss .001653 and .001511. All top-1 slots and top-25 memberships were preserved. Internal ranks moved by at most one. These nonzero residual heads expose movement even on repeated baseline calls. This comparison cannot isolate a retention-specific cause or certify unchanged training trajectories. Keep the default at zero. Diagnose same-arm repeatability under fixed shapes and nonzero judge heads before interpreting a smaller gradient change. No gate adjustment.

Allocated peaks 2.03→2.74 GiB. Reserved peak 4.22 GiB in both arms sharing the warmed allocator. Host 3.26 GiB process peak RSS, 2.64 GiB anonymous, 3.94 GiB including page cache, 14.85 CPU-s and 16.11 s wall. Two 10-second gpulog samples tagged while 36497 was running averaged 38.2 W, including startup. Its last kernels appear in the following 99.2 W window after the queue dropped the job ID. These windows do not yield a reliable power measurement of the timed span.

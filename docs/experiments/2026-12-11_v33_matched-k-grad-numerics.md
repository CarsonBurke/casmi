---
date: 2026-12-11
line: v33
arm: matched-k-grad-numerics
status: completed
result: 36525 on 35964 EMA, BF16 K32/128, two dev bags direct and one hybrid. Matched replay reduced raw max relative error from .149714 to zero and hybrid max absolute error from 1.90735e−6 to zero on the same mask. Both probe AUROCs .5.
topics: forward-model, training-recipe, eval-protocol, checkpoints-ema, speed
---

## 2026-12-11 · Does replaying the same packed shapes remove the trained K32 discrepancy?

[35964](2026-12-11_v33_joint-forward-pairformer-factorial.md) reached epoch 5 and step 3350. Its [last validation](../../runs/v33_joint_e2e/arm_a_20261211_live/summary.json) reported same-input max 1.90735e−6, pre-substitution max .0971384 and relative .149714, hybrid versus serve max 1.90735e−6 and leakage probe AUROC .5. Both the pre-substitution relative and exact hybrid criteria failed. The .97617 Forward gradient cosine from 35954 measured the initialization on 16 training bags at K32/64. It cannot settle a trained K32/128 numerical comparison. The records search for `pre_sub` and `35954` found that protocol and the current-state notes. No matched replay was found for these weights.

### Predictions before queueing

On the same final EMA and the existing development probe, predict the normal compact path's largest raw relative error exceeds .05, likely in the fragment posterior or an attribution field. Predict the matched path's raw relative error falls below .01, same-size max stays below 1e−4, and its post-substitution hybrid max is exactly zero. Predict both leakage AUROCs ≤.52 and equal selected-mask hashes. Failure of the normal path to reproduce the discrepancy leaves revision effects unresolved. If the two masks differ, do not interpret the error change as a paired comparison on fixed rows. A still-failing matched path would motivate inspecting the first divergent field and kernels before another training run.

### Bound inputs and contrast

Use [the live last checkpoint](../../runs/v33_joint_e2e/arm_a_20261211_live/last.pt), SHA-256 `4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c`, with its EMA state, saved architecture and epoch. The [launcher](../../scripts/v33/submit_35964_numerics.sh) pins the summary and the previously frozen Arm A split `6a15a883cf4d652ff1e5e6a7f0548df181304e6f7634121ee1271ac7aee2a368`. Keep the existing fold-A Forward stage 1, fold-1 training identities, acquisition store and development shards. Recheck all registered hashes and disjointness. Only the first two retained development bags feed direct parity, and only the first of them feeds the hybrid contrast, in the original order with epoch seed 2111 and probe seed 2112. No optimizer, weight update, new ranking read, confirmation shard, confirmation claim or test path. The [validation contract](../validation.md) and every original gate remain in force. Even perfect parity here cannot clear 35964 or repair the swap and rival-bias failures.

Run pinned `7530b8520b7f8fba2d1ba5e4e296a855d06ca34b` once with `--audit-k-grad-replay-pair`. One process shares verified input loading and CUDA setup. Restore RNG state after each case. BF16, K128, K_grad 32, label-blind half top and half random, 4 scans maximum, 32 projected fragment coordinates, same absent axis policy, no cleavage branch in this historical checkpoint.

| Case | Activation in the trainer | Forward passes and memory |
|---|---|---|
| Normal | `matched_k_grad_replay=False` | Full no-grad discovery, compact 32-candidate gradient pack and optional missed-truth auxiliary, then independent served scoring. At 128 ion positions and 257 raw coordinates the reference moment grid uses 16.1 MiB and the compact rows 4.0 MiB. Predict 3–7 GiB active device peak. |
| Matched | `matched_k_grad_replay=True` | Independent no-grad scoring and checkpointed gradient replay use the same packed chunks and row order as serving, including unsampled distractors. Apply the sampled gradient mask only after the raw comparison. Use ordered segment reductions on the ion, posterior and score paths. Both moment grids use 16.1 MiB each. At 160k fragment slots and 320k pair rows the per-chunk FP32 slot moments and conditional logits alone cost about 157 and 78 MiB. Predict 4–9 GiB active peak. No backward replay in this diagnostic. |

Both cases also score the direct grad/no-grad comparison in blocks of at most 128 scan instances. Score same-size max ≤1e−4, hybrid max exactly zero, pre-substitution relative ≤.05 with the current per-field BF16 guards, and probe AUROC ≤.52. Keep the recorded absolute diagnostic and its .01 scale. Log per-field absolute and relative errors, selected-mask digest and post-substitution differences. Ordered sums and shape matching change together. A difference isolates the combined numerical path, without attributing a fraction to either mechanism. CUDA peak allocations above each pre-case baseline include transient working storage. The reserved pool may survive across cases. Compare wall times only as costs, since the second case can reuse compiled kernels.

### Cost and execution

[35954](../../data/tmp/v33_attribution_20261211/serve_latency.json) measured 139.3 ms per K128 development bag and 2.86 GiB peak allocated at batch four. Its larger gradient and latency job used 75.45 s wall, 73 CPU-s, 3.1 GiB anonymous and 3.24 GiB resident. The 25.9 GiB high water of 35964 includes optimization, training backward and long-tail owners. Here the floor for both modes is about 2 GPU-s for four direct bag equivalents plus gradient copies, two independent serve passes and two discovery/replay pairs. Allow 3–9 GPU-s active including short launches, 20–75 GPU-s allocated with compilation and verification. One pass over registered hashes, shards, runtime imports and two probes costs at least .003 CPU-h, forecast .007–.022 CPU-h. Runtime and live mappings require roughly 2 GiB, predict 3–4 GiB peak RSS with the 456 MiB checkpoint mapped read-only. One job, 5G host, 2 CPUs, 14 GiB VRAM including context and allocator reserve, priority 2, one attempt, 122s limit including cold-start allowance. The command uses controlled admission and gpuscope. Keep the normal and matched observations together.

From the main repository root, `scripts/v33/submit_35964_numerics.sh --print` checks pins and prints the exact detached checkout and mlq command. The lead runs `scripts/v33/submit_35964_numerics.sh --submit` once. Save the [paired JSON](../../data/tmp/v33_matched_numerics_20261211/k_grad_numerics.json) and append job id, measured resources, both cases and limits here. The launcher has no confirmation dependency.

## 2026-12-11 · Paired result on the final EMA

[Job 36525](../../data/tmp/v33_matched_numerics_20261211/k_grad_numerics.json) exited 0. The two cases used the same epoch 5 checkpoint, split, probe seed 2112 and selected mask (SHA-256 `92c7c49358b590427a562df58343edf98ee8945b6a19eb8c8f38969b32338079`). All numerical predictions held.

| BF16 K32/128 | Direct max abs, two bags | Raw max abs, first bag | Raw max relative, first bag | Hybrid max abs, first bag | Probe AUROC | Numerical gates |
|---|---:|---:|---:|---:|---:|---|
| Normal | 9.53674e−7 | .0971384 | .149714 | 1.90735e−6 | .5 | Failed |
| Matched | 0 | 0 | 0 | 0 | .5 | Passed |

Normal reproduced 35964's raw and hybrid maxima. The largest raw relative error occurred in `frag_post` before the learned projection (.0715656 absolute). `peak_explained` also exceeded .05 relative (.0520201). The largest absolute change occurred in `attrib` (.0268433 relative). After substitution, `ll_fwd` and `ll_obs` still differed from serving by 1.90735e−6. Matched replay gave zero difference in all 11 direct, 10 raw and 6 hybrid fields. The combined changes to packing and reduction order suffice to remove the observed drift on these rows. This pair cannot separate their contributions.

The read covers forward values only. It leaves backward gradients, training effects, leakage outside this probe and ranking quality untested. The original swap and rival-bias failures still stand. No confirmation data were used and 35964 remains ineligible.

`mlq show 36525` reported 28.18 s wall, 26.30 CPU-s (.00731 CPU-h), 2.73 GiB peak resident, 2.63 GiB anonymous, 4.75 GiB including cache and 4.2 GiB peak VRAM. The normal and matched cases took 15.44 and 2.48 s, with 2.51 and 2.47 GiB peak allocated, respectively (2.42 and 1.49 GiB above baseline). Both reserved 3.59 GiB. Active peaks were below forecast. Normal ran first and matched could reuse compiled kernels and the allocator pool, so the times do not establish a speedup.

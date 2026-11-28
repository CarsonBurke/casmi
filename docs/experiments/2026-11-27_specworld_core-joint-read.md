---
date: 2026-11-27
line: specworld
arm: core-joint-read
status: completed
result: Joint EMA whole-slice retrieval trails Core v1 (W1 disjoint R@128 .32166 vs .37264, 53/111 vs 65/111 W1 prune recoveries). NP500 archived perm .09193 passes, fixed-right replay .13318 and median rho .67875 fail.
topics: architecture, neural-ranker, retrieval-recall, shortcut-leakage, analogs
code: scripts/specworld/evaluate_stage1.py, scripts/specworld/train_stage1.py, scripts/specworld/analog_stage1.py
scratch: data/tmp/specworld_core_joint_read_20261127/
---

## 2026-11-27 · Shared retrieval from the joint SpecWorld checkpoint

[Core v1](2026-11-27_specworld_core-v1.md) recovered 65/111 legacy W1 K128-pruned truths at rank 128 with their formulas supplied and had .37264 W1 donor-disjoint R@128. Its matched NP500 median Spearman was .75165. [Core v2b](2026-11-27_specworld_core-v2b.md) failed its early ranking gate, leaving the joint-vs-standalone read as the relevant comparison.

Read the final EMA of joint fit 28068 (`data/tmp/specworld_generator_20261127/shared/ema_fixed.pt`, SHA-256 `22640cd8d046b06e6f96c556a39cdd395fcf1de8ec79495afb73bb58468659c4`, step 4,000). The fit used 4000 sampled updates and jointly supervised physics, judge, and retrieval. Its logged retrieval CE includes 1.0654 at step 400 and .3524 at 2200, with 1.3735 at the final logged batch. These sampled batches establish neither an improving final trend nor a held advantage.

Load the joint checkpoint's two trunk subtrees strictly and preserve its dot-product retrieval. Other head versions are irrelevant to this read. Follow 28068's input conventions of shortest-path-plus-bond graph codes, three scans and 64 measured peaks per scan. Active held analogs use independently guarded acquisition-bound Flash nominees and the registered eight-donor, 48-peak cap. The joint fit used analog peaks without analog atom states. Compare whole slices with and without the same checkpoint's peak analog inputs using the same candidate slots. Wrong-spectrum K64 is an acquisition-matched stress test, including the independently bound donor lane, whereas the joint fit disabled analog context on its wrong view.

Use the same signed 3,390 held queries, full true-formula catalogue slices (8.26M drawings), fixed K64 rank tapes, and W1 pruning cohorts as core v1. H2 stays sealed. Predict joint training lifts W1 disjoint R@128 and fixed right NP500 MRR relative to v1. This comparison changes the trained objective, input conventions and fit draws together, so its paired gains cannot attribute a causal effect to either downstream loss. Promotion still needs NP500 perm MRR ≤ .095 and matched median rho ≤ .15, with true formulas treated as an oracle input.

### Compute

The graph and slot path visits 8.26M drawings once per formula across the panels. Dense graph encoding requires about 1.4 PFLOP in the v1 budget, or about 14 GPU-s at 100 effective BF16 TFLOP/s before padding and launch overhead. Additional graph CPU work is capped shortest-path BFS from existing cached atoms and bonds. It is measured on sparse representative catalogue tiles before admission. Plan 5G host and 2.5 GiB VRAM from the prior read and profile, with an 18 min attempt allowance including cold compile and graph collation.

The CPU preflight loaded both real trunk trees and verified the 22 recorded adduct embeddings. Warm catalogue collation of 65,664 representative drawings (1,724,554 atoms) took 2.18 s in job 28109. Linear extrapolation bounds typical per-pass graph packing at roughly 274 CPU-s before model inference, with one tile prefetched on a bounded thread to overlap this cost with GPU work. No new permanent graph cache was built. Eighteen focused tests passed after correcting the uint8 distance-code assembly found in the first preflight.

### 2026-11-27 · Query shape handling

Job 28112 finished the fixed K64 read. The whole-slice query path then exceeded Dynamo's guarded recompile limit when interleaving bare scans and peak-only analog calls across variable acquisition shapes. Keep joint query encoding eager. It runs on the 3,390 held acquisitions, while the 8.26M-drawing molecular hot path remains compiled. Rerun the same registered checkpoint and slate without changing scoring or the protocol.

## 2026-11-27 · Held read

Job 28113 completed using snapshot `b4ac70d0865e` (commit `42e48bc6`). It evaluated 8,261,601 catalogue drawings across distinct true-formula slices. All 3,390 held query IDs, per-query drawing counts and legacy flags matched v1 one-to-one. [Score report](../../data/tmp/specworld_core_joint_read_20261127/eval/report.json) · [Resources](../../data/tmp/specworld_core_joint_read_20261127/usage.jsonl) · [Digests](../../data/tmp/specworld_core_joint_read_20261127/SHA256SUMS)

| Panel | Queries | Core v1 R@48 | Joint R@48 | Core v1 R@128 | Joint R@128 | Joint without analogs R@128 | Joint R@128 gains / losses vs v1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1 strict | 2,736 | .26011 | .20938 | .38568 | .33634 | .33242 | 142 / 280 |
| W1 donor-disjoint | 1,713 | .25926 | .22012 | .37264 | .32166 | .31757 | 74 / 162 |
| W1 K128-pruned | 111 | 49/111 | 40/111 | 65/111 | 53/111 | 52/111 | 4 / 16 |
| W1 K128-pruned, donor-disjoint | 91 | 42/91 | 34/91 | 53/91 | 45/91 | 45/91 | 3 / 11 |
| NP500 | 500 | .52600 | .51700 | .68200 | .67400 | .66600 | 38 / 42 |
| H1 | 154 | .55844 | .47403 | .72078 | .66883 | .66883 | 6 / 14 |

Gains and losses count query-level differences in tie-aware credit. Expected-tie MRR@25 changed from .04290 to .03013 on W1 strict, .04863 to .03720 on W1 disjoint, .13076 to .11450 on NP500, and .15635 to .12888 on H1. Adding analog peaks to the same joint EMA recovered 12 W1 queries (8 donor-disjoint) and 4 NP500 queries at 128. It recovered one legacy-pruned W1 truth, outside the donor-disjoint cohort. Across ranks the analog effects were mixed, including lower W1 R@48 and no change at H1 R@128. The comparison used at least one guarded donor on 2,049 W1, 434 NP500 and 143 H1 queries.

| Fixed NP500 K64 · 500 queries | Core v1 | Joint | Joint gate |
|---|---:|---:|---|
| Right MRR@25 | .17367 | .16170 | — |
| Archived perm MRR@25 | .11077 | .09193 | Pass at .095 |
| Permuted acquisitions on the right nominees | .14986 | .13318 | Fail at .095 |
| Matched median Spearman (495 usable) | .75165 | .67875 | Fail at .15 |

The eager query retry changed fixed MRRs by at most .00035 relative to the interrupted compiled attempt. The final run kept the same data and score equations. Joint training did not yield the predicted held retrieval lift for this checkpoint. The comparison does not isolate shared-gradient effects from training budget, sampled slates or input settings. The fixed-right replay still shows substantial ranking agreement under the wrong acquisition. Do not promote the checkpoint on this read. H2 remained sealed.

The completed run took 256.0 s wall and 657.4 CPU-s, with 2.49 GiB peak anon, .91 GiB VRAM and 12.1% GPU busy under co-tenancy. The v1 replay took 122.4 s wall and 279.8 CPU-s under a different mix of concurrent jobs. The new path adds shortest-path packing and two query lanes. The gap from the dense arithmetic floor is largely host work and is measured for this diagnostic path. The GPU power log had no exclusive samples for the completed job, so board power could not be attributed.

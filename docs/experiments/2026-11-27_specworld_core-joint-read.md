---
date: 2026-11-27
line: specworld
arm: core-joint-read
status: planned
result: unknown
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

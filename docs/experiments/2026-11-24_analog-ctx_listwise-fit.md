---
date: 2026-11-24
line: analog-ctx
arm: listwise-fit
status: completed
topics: analogs, architecture, neural-ranker, shortcut-leakage
result: "Completed 2,048 updates, mean list CE 2.212 and final-256 about 2.177. Device peak 1.50 GiB and 18% GPU busy over 28.7 s lease due to cold compile."
code: scripts/analog_ctx/train.py
scratch: data/tmp/analog_ctx_20261124/fit
---

## 2026-11-24 · AnalogCtx listwise fit

`casmi.records find analogs` identified the [judge donor channel](2026-11-19_legacy_judge-analog-channel.md), which reduces donor graphs to pooled vectors, and `find 'neural-context-pack'` identifies the [signed physical arrays](2026-11-24_analog-ctx_neural-context-pack.md). The hard [mapped-fragment witness](2026-11-24_analog-ctx_mapped-fragments.md) was weak on np500 near-isomers. This fit uses learned cross-attention over mapped/changed candidate and donor atoms and peak alignments. Graph neighborhoods and atom-pair states are conditioned by measured spectral evidence. A null reference returns zero embedding and score when all templates are absent. The objective is listwise classification over the registered same-formula training lists and a within-list variation penalty under randomized peak/annotation association. Draw one radius and one uniform template count per query per update, including zero, and apply them consistently across candidates.

**Prediction.** Four measured donors per supported query and a 16-position same-formula list should reduce the mean training cross-entropy from near log(16) = 2.77 to 2.45–2.70 over the final 256 updates. Expect shuffled-evidence mean score variance below 1.0. This is a training read. The independent gate is held-out MRR and spectrum permutation from the brief.

**Compute.** Fit BF16 with a compiled objective, captured CUDA update, 2,048 updates × 16 lists and AdamW. 32,768 list presentations are eight equivalent passes. Prediction 35–105 GPU-s of updates (0.017–0.051 s per update) plus compile and CUDA context setup. Arithmetic floor is approximately 6–15 GPU-s for two evidence arms and backward across 1,024 candidate–donor pairs per update at width 32, and both graph message-passing layers. The graph has 128 atom slots, so padding and gather traffic must be accounted for in the profile. GPU payload floor about 0.4 GiB of staged arrays and estimated reserved peak ≤2.8 GiB. Expected host anon 2.8 GiB with minimum 0.55 GiB during load. Use a 4 GiB host declaration, 4 GiB VRAM and priority 2. Set a 10-minute limit for the measured compute envelope plus cold compile variability.

### 2026-11-24 · Result

Job 24944 completed all 2,048 updates and wrote the 69,496-byte checkpoint (SHA-256 `a1898d49d8f131ae846aeac98759388873f3c599b3bfce9a4a48800059dd3d5d`). Mean list cross-entropy was 2.212. The last 256 updates averaged about 2.177 with shuffled-score variance .571, inferred from successive cumulative logs. The whole-run variance was 5.935 because of a large transient around updates 768–1024. The classification loss alone cannot settle the prior-leakage gate.

The replayed updates took 4.99 s. Compilation and three warm updates took 16.95 s. End-to-end lease was 28.7 s at 18% GPU busy, 1.50 GiB device peak and 1.53 GiB anonymous peak. The training lease missed the 80% target because compilation and setup dominated. The VRAM declaration was 2.7× the measured peak. [Fit receipt](../../data/tmp/analog_ctx_20261124/fit/fit.json)

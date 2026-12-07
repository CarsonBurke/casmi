---
date: 2026-12-06
line: track-c
arm: stage1-core-retriever
status: completed
topics: retrieval-recall, np-chemistry, forward-model, writer, architecture
result: "NO-GO (0/80 blind FH Top-2 exact-key hits vs 0/80 prior & 0/80 v4clean; core retriever beats controls 2.4-3.1x MRR on z_np [0.0237 vs 0.0097 prior / 0.0082 wrong] and hits 66.7% R@8 on libopen2 heavy>=500 disjoint-scaffold val, but z_np dark-matter core R@12=1/21 + frozen HeavyFragAsm v1.1 2-step beam ceiling 0/15 [3/16 blind FH Top-2 total] cap blind recovery)"
---

## 2026-12-06: stage1-core-retriever (track-c)

### Question
Can a fast, V4+H2-alias-clean Spectrum-to-Core Multi-Label Retriever over the Stage-0 `21,896`-core bank (`libopen2` `1cut_4065_h`, `count >= 10`) combined with frozen `HeavyFragAsm v1.1` and frozen `Forward-v6b-v2-AliasClean` reranking recover blind exact canonical `metric_key`s on the 80 heavy `>= 550 Da` `z_np` queries (where single-donor `GC v4` / `v4clean` whole-donor completion gets `0 / 80`) and strictly beat all 3 controls (`v4clean` whole-donor, formula-only prior, polarity-matched fixed-formula wrong-spectrum)?

### Pre-run Predictions & Compute Budget
- **Stage 1A (CPU dataset build):** ~120s wall on 4 CPUs, ~2.5 GB peak anon RSS. Exact `21,896` cores, `0` V4/H2/`z_np` leaks, `0` shared scaffolds/copy-keys across train/val.
- **Stage 1B (GPU Retriever, B=1024, c_sub=64, BF16 + `torch.compile`, 3,000 steps):** target `>= 450–480 W`, peak VRAM `<= 16 GiB`, wall ~8–9 min. Disjoint-scaffold val (1-scan, zero-CE): Recall@8 > 2x formula-prior baseline on both all-val and heavy `>= 500 Da` val.
- **Stage 1C (Blind Kill Gate on 80 heavy `>= 550 Da` `z_np`, `<= 32` distinct keys/query):** PASS bar: strictly beat all 3 controls with target `>= 8–15 / 80` blind `FH Top-2` exact canonical `metric_key` recoveries.

### Stage 1A Measured Result (2026-12-06, `cpujob` mlq 33793)
- **Wall / RSS:** `116.25 s` on 4 CPUs, `2.16 GB` peak anon RSS (5G cap).
- **Zero-leakage checks:** `167,270` strict forbid keys (`v4_h2_znp_leak_check = 0`, `h2_file_access = 0`).
- **Core bank:** `306,536` clean `libopen2` owners (`174` excluded) -> `248,369` unique `1cut_4065_h` cores -> exact **`21,896`** cores at `count >= 10`.
- **Multi-label owners:** `205,155` labeled owners (`84,043` heavy `>= 350 Da`, `19,764` heavy `>= 500 Da`, `624,558` owner-core pairs, mean `3.044` cores/owner), `994,354` pre-packed top-64 scans.
- **Disjoint Union-Find `(Bemis-Murcko scaffold, copy_keys)` split:** `195,146` train / `10,009` val (`shared_scaffolds = 0`, `shared_copy_keys = 0`).
- **Formula-subset shrinkage on 80 heavy `>= 550 Da` `z_np`:** `40-65%` mask shrinks `21,896` cores to median `1,771` (mean `1,834.7`, min `415`, max `4,119`).
- Artifact: `data/tmp/track_c_core_retriever_20261206/stage1a/stage1a_report.json`.

### Pre-Training Oracle-Bank Beam Ceiling Check (`cpujob` mlq 33801, `54.1 s`, `0.91 GB` anon)
- Evaluated frozen `HeavyFragAsm v1.1` (`runs/heavy_frag_asm_v1_1/best.pt`, `beam_2step=12`, `@32` proposal cap) directly on **oracle-selected cores from the actual `21,896`-core bank** (`21/80` reachable all-80, `16/80` FH Top-2 covered):
  - **`oracle_formula`:** `@1=1, @8=4, @24=5, @32=5 / 21` (**`5 / 6`** on 1-step bank cores, **`0 / 15`** on 2-step bank cores!).
  - **`blind_fh_top2`:** `@1=0, @8=3, @24=3, @32=3 / 16` (**`3 / 5`** on 1-step FH-covered cores, **`0 / 11`** on 2-step!).
- **Diagnosis of `0/15` 2-step misses:** `ModularBeamAssembler._find_two_step_first_mids` truncates each formula bucket to `mids[:4]` and total first-step candidates to `sorted(set(valid_mids))[:512]` (dropping rare modules > 512 out of 248,676), and `beam_2step=12` is too narrow across 15–20 heavy-molecule attachment sites even for frequent `(mid=61, mid=395)` pairs.
- Artifact: `data/tmp/track_c_core_retriever_20261206/oracle_bank_beam_ceiling.json`.

### Stage 1B Measured Result (GPU Micro-Benchmark & Full Training)
- **64-step micro-benchmark v1 (`mlq 33794`, B=512, c_sub=384):** `151.05 ms/step`, `3,389.6 samples/s`, `419.4 W` mean, `7.75 GiB` VRAM (bottlenecked by slow CUDA multi-pass `topk(k=384)` and `[B, N, 16]` formula-mask allocation).
- **64-step micro-benchmark v2 (`mlq 33799`, B=1024, c_sub=64 warp-level topk + fused `formula_subset_mask_torch`):** `142.09 ms/step`, **`7,206.6 samples/s`** (`2.13x` throughput), **`485.9 W` mean (`490.9 W` max)**, `14.02 GiB` peak VRAM.
- **Full training (`mlq 33803`, 3,000 steps, B=1024, lr=8e-4, BF16 + `torch.compile`, 24.10M params, ZERO `owner_count` in Core Tower):**
  - Wall: `521.5 s`, **`473.1 W` mean (`543.9 W` max)**, `14.02 GiB` peak VRAM. Checkpoint: `runs/track_c_core_retriever_v1/best.pt`.
  - **Disjoint-scaffold `libopen2` val (1-scan, zero-CE):**
    - `ALL val` (mean `7,301` compat cores): **`R@1=0.234, R@8=0.506, R@16=0.587`** vs formula-prior `R@8=0.022` (`23x` gain).
    - `HEAVY >= 500 Da val` (mean `3,172` compat cores): **`R@1=0.420, R@8=0.667, R@16=0.727`** vs formula-prior `R@8=0.213` (`3.1x` gain).

### Stage 1C Blind Kill Gate & Core Retrieval Attribution (80 Heavy `>= 550 Da` `z_np`, ZERO Truth Anchors)
- **End-to-end Blind `FH Top-2` (`<= 32` distinct `metric_key`s/query, `Top-12` cores -> frozen `HeavyFragAsm v1.1` -> frozen `Forward-v6b-v2-AliasClean`, `mlq 33810`):**
  - `control_0_v4clean_whole_donor`: `@1/@8/@24/@32 = 0 / 0 / 0 / 0`
  - `formula_prior_only`: `RAW = 0/0/0/0`, `FWD6B = 0/0/0/0` (compat mean `1,752.6`)
  - `track_c_real`: `RAW = 0/0/0/0`, `FWD6B = 0/0/0/0` (compat mean `1,752.6`)
- **Core Retrieval Attribution on the `21` Stage-0 bank-reachable heavy `z_np` queries (`stage1c_core_retrieval_diag.json`, fixed query formula menu for `wrong_spectrum`):**
  - `blind_fh_top2`:
    - `track_c_real`: median rank `117.0`, `R@8=1`, `R@12=1`, `R@16=2`, `R@32=3`, `R@64=6`, **`MRR=0.0237`**
    - `formula_prior_only`: median rank `122.0`, `R@8=0`, `R@12=0`, `R@16=0`, `R@32=0`, `R@64=5`, `MRR=0.0097`
    - `wrong_spectrum` (fixed formula): median rank `218.0`, `R@8=0`, `R@12=0`, `R@16=0`, `R@32=1`, `R@64=3`, `MRR=0.0082`
  - `oracle_formula`:
    - `track_c_real`: median rank `151.0`, `R@8=1`, `R@12=1`, `R@16=1`, `R@32=3`, `R@64=5`, **`MRR=0.0227`** (e.g. `qid=154877` rank `4` vs `35` prior / `274` wrong; `qid=136490` rank `17` vs `46` / `543`; `qid=152166` rank `25` vs `123` / `2061`)
    - `formula_prior_only`: median rank `199.0`, `R@8=0`, `R@32=0`, `R@64=5`, `MRR=0.0085`
    - `wrong_spectrum` (fixed formula): median rank `250.0`, `R@8=0`, `R@32=1`, `R@64=3`, `MRR=0.0074`

### Verdict & Root-Cause Attribution
**DECISIVE `NO-GO`** on Track C Stage 1 as-is (`0 / 80` blind `FH Top-2` hits vs `8–15 / 80` target), with two cleanly isolated bottlenecks:
1. **Frozen `HeavyFragAsm v1.1` 2-step beam ceiling (`3/16` blind FH Top-2, `0/15` on 2-step bank cores):** Even an oracle core retriever cannot exceed `3/80` blind until 2-step modular assembly fixes `valid_mids[:512]` truncation and expands 2-step site/module search.
2. **Dark-matter NP core-retrieval domain gap (`66.7%` R@8 on `libopen2` heavy `>= 500 Da` disjoint-scaffold val vs `4.8%` [1/21] R@8 on `z_np` heavy `>= 550 Da`):** Although the retriever learns genuine spectral signal (`2.4x–3.1x` MRR over both `formula_prior_only` and fixed-formula `wrong_spectrum`), `z_np` heavy NPs are genuinely novel natural products whose cores lie deep in the frequency tail (`formula_prior_only` gets `0/21` at `@32`) under `96%` `all_nan_ce` single-scan spectra; scaling to a stronger pretrained spectral backbone (e.g., `SpecEmbed-v3` / `Forward-v6b` representations) + fixing 2-step assembly are prerequisites before retrying blind core-to-molecule assembly.

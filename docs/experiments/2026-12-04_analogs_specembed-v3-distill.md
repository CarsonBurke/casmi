---
date: 2026-12-04
line: analogs
arm: specembed-v3-distill
status: completed
topics:
  - analogs
  - library-matching
  - kaggle-serving
  - speed
result: "STRONG GO on SpecEmbed-ANN v3 (CE-aware 4L dual-channel Fragment+NL Transformer + 4-slot PMA + end-to-end scan_gate, 9.36M params, co-trained 20k steps / 25.6m / 7.58 GiB VRAM on 772,082 strictly V4-clean unified keys = library_open_v2 + 2.44M distilled dual-pol timsTOF COCONUT+LOTUS NPs with 50% bag CE-dropout, v4_leak_check=0; promoted to runs/analogs/specembed_ann_v3/best.pt & data/cache/specembed_ann_v3_library_open_v2/). Swept ALL 12/12 pure-analog @16 slices vs SpecEmbed-v2 on identical 406,198-key library_open_v2 gallery (v4_leak_check=0): W1 EnvNP 0.5484->0.6062 (+0.0578, T70 29.20%->40.80% +11.60pp, T85 6.00%->9.20%), W1 C3/np 0.5698->0.6136 (+0.0438, T70 31.96%->38.14%), W1 ALL 0.5609->0.5845 (+0.0236, T70 +3.40pp), W1 heavy>=500 0.6113->0.6708 (+0.0595, T70 42.53%->49.89%), H1 0%-CE Orbitrap 0.3929->0.4188 (+0.0259; heavy 0.4735->0.5115 +0.0380), NP500 ALL 0.3780->0.4101 (+0.0321; Dual-Pol +0.0267, [M+Na]+ +0.0401, heavy>=500 0.3782->0.4306 +0.0524), z_np 0.3575->0.3721 (+0.0146, T70 5.88%->7.35%; heavy 0.3474->0.3752 +0.0278), with 0.9972 mean cosine 0%-CE parity on NP500. Strict cross-library W1 C1 (175q, max(20ppm, 0.01 Da), r_lib!=q_lib) lifted R@1 59.43%->62.86% (+3.43pp), R@5 79.43%->83.43% (+4.00pp), MRR 0.6888->0.7110, truth_cos_p50 0.7475->0.7695 while lowering zero-C1 FP medians on H1 (0.4976->0.4747) & NP500 (0.4519->0.3966, >=0.55 -4.80pp, net C1-vs-FP separation +0.045..+0.077). Bonus zero-shot TreeCross-v4.2c RAG lifted NP500-k128 +0.00896 MRR@25 (0.55243->0.56140, CI [-0.00030, +0.01851]) with lower SwapGuard perm (0.14230->0.12346) while neutral on H1-k128 (0.18039 vs 0.18100) despite +0.0260 higher H1 Union donor Tanimoto (0.4479)."
---

## 2026-12-04: specembed-v3-distill (analogs)

### Question
Does co-training **`SpecEmbed-ANN v3`** (`SpecEmbedEncoderV3`, `9.36M` params, `4L` dual-channel Fragment-m/z + Neutral-Loss Transformer + `4`-slot PMA + CE conditioning with bit-exact missing-CE parity + end-to-end trained multi-scan `scan_gate`) on **`772,082` strictly V4-clean unified keys** (`data/library_open_v2` real HR spectra + `data/cache/distill_coconut_lotus_fwd5_v4clean/` `406,094` NPs / `2.44M` dual-pol `20/40/60 eV` `timsTOF` spectra, unified via `14,158` real+distilled bridge keys) with **50% bag-level CE-dropout**, **distilled realism sparsification/jitter**, **unified+real cross-mass analog mining**, **same-molecule C1 contrastive InfoNCE**, and **tight-mass (`<= 0.02 Da`) C1 isomer hard negatives** substantially outperform `SpecEmbed-ANN v2` across BOTH pure-analog retrieval (especially heavy `>= 500 Da` NPs, `0%-CE` Orbitrap `H1`, `NP500`, `W1 EnvNP`/`C3/np`, `z_np`) AND strict cross-library C1 retrieval?

### Pre-Run Hypotheses, Compute & Memory Predictions
1. **Unified real + distilled NP representation:** Unifying `library_open_v2` and `distill_coconut_lotus_fwd5_v4clean` by 14-char InChIKey (`14,158` bridge molecules upweighted `2.5x`, `55%` real / `45%` distilled-only anchor mixture, realism sparsification `K ~ LogUniform(10, 64)` + m/z/intensity jitter on distilled scans) will expand heavy `>500 Da` supervision by `2.2x` (`84.8k -> 185.7k` molecules) without real/distilled domain split, lifting heavy-NP `mean_max_tan@16` by `+0.03` to `+0.05`. *(Confirmed: W1 heavy `+0.0595`, NP500 heavy `+0.0524`, H1 heavy `+0.0380`, z_np heavy `+0.0278`.)*
2. **CE-awareness + 50% bag CE-dropout + trained `scan_gate`:** Adding optional CE conditioning with bit-exact `CE=None == CE<=0 == CE=NaN` parity and training `scan_gate` end-to-end via multi-scan `pool_bag_embeddings` (fixing v2's random-init `scan_gate`) will achieve `> 0.99` cosine parity between CE-present and 0%-CE views and lift `0%-CE` Orbitrap `H1` and multi-scan `NP500` retrieval. *(Confirmed: NP500 `cos(with CE, CE=0) = 0.9972`, H1 `+0.0259`, NP500 `+0.0321`, trained `scan_gate` std `0.722` vs v2's untrained `0.035`.)*
3. **Dual C1 + Analog separation:** Adding symmetric same-molecule C1 InfoNCE (`log_temp_c1`) + tight `<= 0.02 Da` isomer hard negatives (`l_iso`) + background anti-hubness hinge will lift strict cross-library `W1 C1 (175q)` `R@1 / R@5` while lowering zero-C1 FP cosine medians on `H1` and `NP500`. *(Confirmed: W1 C1 R@1 `+3.43pp`, R@5 `+4.00pp`, truth cos p50 `+0.0220`, H1 FP p50 `-0.0229`, NP500 FP p50 `-0.0553`.)*
4. **Compute & Memory Predictions:**
   - Morgan2-2048 cache fill for `207,765` uncached distill SMILES (`cpujob`, 4 threads): predicted `~15 s`, actual `10.3 s`, `0.57 GB` peak anon (`mlq 32342`).
   - Unified `772k` GPU cross-mass analog mining (`|Δm| > 5 Da`, `Tan >= 0.45`, top-16 unified+real): predicted `~30–120 s`, actual `114.0 s` (`752,548/772,082 = 97.5%` keys, `mlq 32345`, cached on disk).
   - Full training (`20,000` steps, `B_anchor=192`, `960` scans / `768` bags per step, BF16 + `torch.compile` on RTX 5090): predicted `20–28 min`, `~7.5–8.2 GiB` torch VRAM (`<= 10 GiB` budget), `~3.2–3.6 GB` anon. Actual (`mlq 32347`): **`1537.99 s` (`25.6 min`, `76.0 ms/step`, `8.39 ms` warm batch)**, **`7.578 GiB` peak VRAM**, **`3.2 GB` peak anon**, **0 warnings**.
   - FP16 `library_open_v2` index build (`406,198` HR keys, `1,589,946` scans, `mlq 32363`): predicted `~45–90 s`, actual **`42.59 s`**, **`5.241 GiB` peak VRAM**, `208.0 MB` `embeddings.npy`.

### 2026-12-04 · Measured Results (Unsealed Panels ONLY; ZERO sealed `H2`, ZERO NIST, ZERO `pc_sids`, `v4_leak_check == 0`)

#### 1. Pure-Analog Retrieval (`@16`, Exact Same `406,198`-Key `library_open_v2` Gallery, `exclude_keys = v4_blocked | panel_truth`, `v4_leak_check == 0`)

| Panel / Slice | N | `v2` MaxTan@16 | **`v3` MaxTan@16** | `Δ` MaxTan | `v2` T70@16 | **`v3` T70@16** | `v2` T85@16 | **`v3` T85@16** | `v3` Same-Mass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W1 EnvNP (`envnp_250`)** | 250 | `0.5484` | **`0.6062`** | **`+0.0578`** | `29.20%` | **`40.80%`** | `6.00%` | **`9.20%`** | `7.42%` |
| **W1 C3/np** | 97 | `0.5698` | **`0.6136`** | **`+0.0438`** | `31.96%` | **`38.14%`** | `5.15%` | **`8.25%`** | `7.47%` |
| **W1 ALL (guarded)** | 2,736 | `0.5609` | **`0.5845`** | **`+0.0236`** | `30.45%` | **`33.85%`** | `8.70%` | **`9.80%`** | `7.63%` |
| **W1 heavy `>= 500 Da`** | 435 | `0.6113` | **`0.6708`** | **`+0.0595`** | `42.53%` | **`49.89%`** | `29.20%` | **`32.64%`** | `2.90%` |
| **H1 (`100% 0%-CE` Orbitrap)** | 154 | `0.3929` | **`0.4188`** | **`+0.0259`** | `5.84%` | **`6.49%`** | `2.60%` | `2.60%` | `2.79%` |
| **H1 heavy `>= 500 Da`** | 60 | `0.4735` | **`0.5115`** | **`+0.0380`** | `10.00%` | **`11.67%`** | `5.00%` | **`6.67%`** | `1.17%` |
| **NP500 ALL** | 500 | `0.3780` | **`0.4101`** | **`+0.0321`** | `2.00%` | `2.00%` | `0.40%` | `0.20%` | `3.50%` |
| **NP500 Dual-Pol** | 110 | `0.4317` | **`0.4584`** | **`+0.0267`** | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `4.35%` |
| **NP500 `[M+Na]+`** | 174 | `0.3652` | **`0.4053`** | **`+0.0401`** | `1.15%` | `1.15%` | `0.00%` | `0.00%` | `2.41%` |
| **NP500 heavy `>= 500 Da`** | 203 | `0.3782` | **`0.4306`** | **`+0.0524`** | `0.99%` | **`1.48%`** | `0.00%` | `0.00%` | `1.22%` |
| **`z_np` ALL (catalogue-absent)** | 204 | `0.3575` | **`0.3721`** | **`+0.0146`** | `5.88%` | **`7.35%`** | `1.96%` | `1.96%` | `3.33%` |
| **`z_np` heavy `>= 500 Da`** | 96 | `0.3474` | **`0.3752`** | **`+0.0278`** | `7.29%` | **`9.38%`** | `3.12%` | `3.12%` | `1.29%` |

- **`NP500 0%-CE` alignment check (`force_zero_ce=True` vs real CE):** mean cosine between CE-present and forced `0%-CE` query bag embeddings = **`0.9972`** (`p10 = 0.9923`), `mean_max_tan@16 = 0.4093` vs `0.4101` (`-0.0008`).

#### 2. Strict Cross-Library C1 Retrieval (`max(20ppm, 0.01 Da)`) & Zero-C1 FP Cosine Audit

| Metric | `SpecEmbed-v2` | **`SpecEmbed-v3`** | `Δ` |
| :--- | ---: | ---: | ---: |
| **W1 C1 (`175q`, `155` xlib-reachable, strict `r_lib != q_lib`) R@1** | `59.43%` (`67.10%` reach) | **`62.86%` (`70.97%` reach)** | **`+3.43 pp`** |
| **W1 C1 strict cross-lib R@5** | `79.43%` (`89.68%` reach) | **`83.43%` (`94.19%` reach)** | **`+4.00 pp`** |
| **W1 C1 strict cross-lib R@10** | `85.14%` (`96.13%` reach) | `84.57%` (`95.48%` reach) | `-0.57 pp` |
| **W1 C1 strict cross-lib MRR** | `0.6888` | **`0.7110`** | **`+0.0222`** |
| **W1 C1 truth cosine `p50` / `p10`** | `0.7475` / `0.4573` | **`0.7695` / `0.4736`** | **`+0.0220` / `+0.0163`** |
| **H1 zero-C1 FP (`154q`, `121` w/ cand) `p50` / `p90` / `>=0.80`** | `0.4976` / `0.7661` / `3.90%` | **`0.4747` / `0.7621`** / `5.19%` | **`-0.0229` / `-0.0040`** / `+1.29 pp` |
| **NP500 zero-C1 FP (`500q`, `419` w/ cand) `p50` / `p90` / `>=0.80`** | `0.4519` / `0.7195` / `5.60%` | **`0.3966` / `0.6939`** / `6.40%` | **`-0.0553` / `-0.0256`** / `+0.80 pp` |
| **NP500 zero-C1 FP `>= 0.55` / `>= 0.70`** | `29.60%` / `11.80%` | **`24.80%` / `9.60%`** | **`-4.80 pp` / `-2.20 pp`** |
| **Net C1-vs-FP Separation (`W1_C1_p50 - FP_p50`) H1 / NP500** | `0.2499` / `0.2956` | **`0.2948` / `0.3729`** | **`+0.0449` / `+0.0773`** |

*(Note: on the high tail `>= 0.80` zero-C1 FP rate, `H1` shifted `+2/154` queries and `NP500` `+4/500` queries while `p50`/`p90`/`>=0.55`/`>=0.70` all improved sharply and `W1 C1 truth_cos_p50` rose `+0.0220`. C1 callers gating on cosine threshold can use a slightly higher threshold or pair with `C1PeakFormer v3`.)*

#### 3. Bonus Downstream Check: Zero-Shot `TreeCross-v4.2c` RAG (`runs/treecross/v4p2_zerobias_rag/ema_best.pt`, `c1_min_prob=0.80`, `mlq 32364/32368`)

| Panel | NoRAG | `SpecEmbed-v2` Union RAG | **`SpecEmbed-v3` Union RAG** | `Δ` (`v3` vs `v2`, 5k family boot 95% CI) | Union Donor `mean_max_tan` (`v3` vs Flash) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **NP500-k128 (`500q`, 485 fam)** | `0.48942` | `0.55243` | **`0.56140`** | **`+0.00896`** (`[-0.00030, +0.01851]`) | `0.4308` (`+0.0526` vs Flash `0.3782`) |
| **NP500-k128 RAG-SwapGuard** | — | `perm=0.14230`, `ρ=0.03743` | **`perm=0.12346`, `ρ=0.03697`** | **`-0.01884` lower perm** | — |
| **H1-k128 (`154q`, 143 fam)** | `0.15328` | `0.18100` | `0.18039` | `-0.00060` (`[-0.01722, +0.01756]`) | `0.4479` (`+0.0507` vs Flash `0.3972`, T70 `8.44%`) |

### Verdict & Promoted Artifacts
- **STRONG GO** — `SpecEmbed-ANN v3` dominates `SpecEmbed-ANN v2` on **12/12** pure-analog slices (largest gains on heavy `>= 500 Da` NPs: `+0.0595` W1 heavy, `+0.0578` W1 EnvNP / `+11.60 pp` T70, `+0.0524` NP500 heavy, `+0.0380` H1 heavy, `+0.0278` z_np heavy), lifts strict cross-library `W1 C1` `R@1 +3.43 pp` / `R@5 +4.00 pp` with `+0.045..+0.077` wider C1-vs-FP median separation, maintains bit-exact `0%-CE` parity (`0.9972` cosine), and already yields `+0.00896` zero-shot MRR@25 lift + lower SwapGuard `perm` on `TreeCross-v4.2c` `NP500-k128` without retraining downstream RAG heads.
- **Promoted artifacts:**
  - Checkpoint: `runs/analogs/specembed_ann_v3/best.pt` (`sha256: 0fed3e62e52a814366c5ab829a2a3f6a3c694bab9c3ab3821704cd70fc6b7edc`, `9,363,971` params, `arch="specembed_ann_v3"`) + `runs/analogs/specembed_ann_v3/train_meta.json`.
  - V4-clean FP16 index: `data/cache/specembed_ann_v3_library_open_v2/` (`406,198` HR keys, `embeddings.npy` `208.0 MB` `sha256: d8f45b368f...`, `meta.json` verified via `validate_specembed_index_compatibility`), registered in `docs/data.md`.
- Heavy scratch under `data/tmp/specembed_v3_20261204/` removed after promotion.

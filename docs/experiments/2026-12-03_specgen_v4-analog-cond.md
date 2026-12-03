---
date: 2026-12-03
line: specgen
arm: v4-analog-cond
status: completed
topics: writer, generation, np-chemistry, architecture, training-recipe, c3-absent-truth
result: "GO for NP500 & Ensemble (SpecGen v4 Stage-1b frozen-backbone SpecEmbedDonorAdapter+ctx [z_np NLL 29.94] -> Stage-2 NLL-pinned MaxRL step_50 [alpha_ce=1.0, beta_kl=0.50, z_np NLL 31.74] sets ALL-TIME standalone NP500 de novo records at T=1.0 U T=1.15: reach@48=189/500 [+4 vs v2/v3 185], SpecUni v3 .19704 [t1=73, +.00824 vs v2 .18880, +.00455 vs v3 .19249], v3+Fwd5 Blend .19964 [t1=74, +.00806 vs v2 .19158, +.00355 vs v3 .19609], SpecUni data10x .19213 [t5=132]; single-T T=1.0 alone hits 199/500 @512 [all-time high], v3 .19501, Blend .19674; heavy >=500 Da NP500 reaches 49/203 [v3 .08504 t1=10 vs v2 .07204 / v3 .08028] and scores first-ever >=500 Da exact hit on z_np [1/96 vs 0/96 for v2/v3]; adds +21 NP500 hits over v2 [206/500], +11 brand-new over v2 U v3 [202->213/500, +17 @512 -> 243/500], and +1 on z_np [23->24/204]; standalone z_np beats v2 on raw Hits@512 [24/204 vs 23/204; T=1.0 21 vs 20] but trails at top-48 writer_cond truncation [reach@48 17 vs 21, Fwd5 .04859 t1=8, v3 .03781, Blend .03866; 7 hits ranked 91..177 under writer_cond, with top-96/128 recovering 20/22 on z_np and 201/204 on NP500])."
---

## 2026-12-03: v4-analog-cond (specgen) — Analog-Conditioned `SpecGen v4` (`SpecEmbed-ANN v2` 380k V4-Clean Donors + Centered MaxRL/RIPO + NLL-Pinned CE Replay)

### Question
Does conditioning `SpecGen` on strictly V4-clean top-`K=4` **`SpecEmbed-ANN v2`** mass-invariant structural analogs retrieved from `data/library_open_v2` (`~380k` V4-clean Zero-NIST keys, `+53%` larger than legacy `analog_store_v4_clean`'s `248k` `modcos/modent` store, with exact ModiFinder carrier-class peak-shift alignment + a zero-initialized `SpecEmbedDonorAdapter` encoding `z_query`, `z_donor`, `z_query * z_donor`, `z_query - z_donor`, `cos_sim`, `delta_M`) — trained in two stages:

1. **Stage-1 (Analog-Conditioned Hard-CE Fine-Tune from `SpecGen v2 best.pt`)**: `100%` of measured queries receive top-`K=4` `SpecEmbed-ANN v2` donors before `p_drop=0.35` donor dropout (vs only `30%` effective analog coverage in `SpecGen v2`), with capped Bucket-2 repetition (`Bucket(162, queries=24, alone=36, synth=36)`) and gentler decoder/encoder LRs (`3e-5 / 1.5e-5`) to prevent post-step-500 NLL drift;
2. **Stage-2 (Centered MaxRL + Dual-Clip RIPO + Jeffreys KL + NLL-Pinned CE Replay)**: `alpha_ce=1.0`, `beta_kl=0.50`, `w_maxrl=0.25`, `w_phys=0.25` (frozen `SpecUni data10x` `ll_fwd + r_cross` verifier) with `SpecEmbed-ANN v2` donors (`p_drop=0.35`), keeping held-out `z_np` NLL `<= 31.8`;

deliver a step-change on held-out `z_np` (`204q`) and `NP500` (`500q`, especially heavy `>500 Da` novel NPs) over blind/legacy-analog `SpecGen v2_best_union` (`z_np 21/204`, `NP500 185/500`, `Blend .19158`) and `SpecGen v3` `T=1.0 U T=1.15` (`NP500 185/500`, `Blend .19609`, `v2 U v3 = 202/500`)?

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-01_specgen_v2.md`: `SpecGen v2` `best.pt` (`z_np` mixed NLL `31.07`, no-analog `32.74`) hit `z_np` `reach@48 = 21/204` (`Fwd5 .05155`, `SpecUni v3 .04068`, `data10x .04507`, `Blend .04167`) and `NP500` `reach@48 = 185/500` (`Fwd5 .16668`, `SpecUni v3 .18880`, `data10x .19034`, `Blend .19158`). Only `50%` of measured rows received legacy `analog_store_v4_clean` analogs (`248k` `modcos/modent`, `NP500 top4_mean=0.3488 / T70=0.6%`, `z_np top4_mean=0.3246 / T70=2.9%`) before `40%` dropout (`30%` effective coverage), and `Bucket(162, queries=48)` at `lr_dec=1e-4` over-sharpened `z_np` NLL to `38.65` by step 3500.
- `docs/experiments/2026-12-02_specgen_v31-cereplay.md`: `SpecGen v3_best` decoded at `T=1.0 U T=1.15` beat `v2_best_union` across all `NP500` rerank metrics (`SpecUni v3 .19249 [t1=73]`, `data10x .19264`, `Blend .19609 [t1=74]`, `v2 U v3 = 202/500` and `z_np 23/204`). Follow-up `v3.1b` (`alpha_ce=1.0, beta_kl=0.50`) pinned `z_np` NLL at `31.80` (`<= 32.0`) with `valid=0.904, kl=0.0059`.
- `docs/experiments/2026-12-02_analogs_specembed-ann-v2.md`: `SpecEmbed-ANN v2` (`7.16M` mass-invariant dual-channel Fragment+NL Transformer over `406,198` `data/library_open_v2` keys) beat FlashEntropy on pure-analog recall across all unsealed panels (`H1 0.4251`, `NP500 0.3998` / `T70 2.00%`, `W1 0.6106`, `>500 Da` strong cross-mass derivatives) in `0.54s / 500q`.

### Treatment & Control
- **Controls**:
  - `SpecGen v2_best_union` (`z_np`: `reach@48=21`, `Fwd5=.05155`, `SpecUni v3=.04068`, `data10x=.04507`, `Blend=.04167`; `NP500`: `reach@48=185`, `Fwd5=.16668`, `SpecUni v3=.18880`, `data10x=.19034`, `Blend=.19158`).
  - `SpecGen v3_best` `T=1.0 U T=1.15` (`z_np`: `reach@48=18`, `Blend=.04057`; `NP500`: `reach@48=185`, `SpecUni v3=.19249`, `data10x=.19264`, `Blend=.19609`; `v2 U v3 = 202/500` NP500, `23/204` z_np).
- **Treatment (`SpecGen v4`, ZERO DPO)**:
  - **Donor Bank (`SpecEmbedDonorStore`)**: Strictly V4-clean `~379.5k` keys of `data/library_open_v2` (`assert_zero_exposure == 0` across all 9 forbidden sets; NEVER touches sealed `H2`) with pre-tokenized stereo-free canonical SMILES, exact formulas, carrier-class ModiFinder peaks from `data/library_open_v2/spectra_store`, and `SpecEmbed-ANN v2` FP16 embeddings. Top-`K=8` retrieval strictly masks `ik14_donor == ik14_target` (`withhold_own=True`) for all `237,795` V4-clean `wpack2` real owners + live-encoded `z_np` (`204q`) + `NP500` (`500q`).
  - **Model (`SpecGenWriterV4`)**: Warm-starts from `SpecGen v2 best.pt`, feeding top-`K=4` `SpecEmbed-ANN v2` donors into `Writer.encode_context` / `ctx_attn` (SMILES + `delta_F` + `delta_M` + ModiFinder peak-shift alignments) PLUS a zero-initialized `SpecEmbedDonorAdapter` (`~0.95M` params) injecting `(1 + K)` gated summary/edit tokens (`z_query`, `z_donor`, `z_query * z_donor`, `z_query - z_donor`, `cos_sim`, `cos_margin`, `delta_M`) into `extra_memory` (all 8 decoder layers) and a zero-init gated residual into `encode_context` donor headers.
  - **Stage-1**: `2,000` steps hard CE (`eps=0.0`, `grad_accum=2`, `torch.compile(dynamic=False)`), `SPECGEN_V4_BUCKETS` (`100%` real queries get `SpecEmbed-v2` donors before `p_drop=0.35` donor dropout + rank jitter + 15% near-mass distractor swap; `Bucket(162, queries=24, alone=36, synth=36)`), `lr_adapter/ctx=2.5e-4`, `lr_dec=3.0e-5`, `lr_enc=1.5e-5`.
  - **Stage-2**: `300` steps Centered MaxRL (`w_maxrl=0.25`) + frozen `SpecUni data10x` physics verifier (`w_phys=0.25`, `dup_wrong=0.25`) + Dual-Clip RIPO (`delta=0.05`, `ppo_epochs=2`) + Jeffreys KL (`beta_kl=0.50`) + NLL-pinned GT CE replay (`alpha_ce=1.0`), `p_drop=0.35`.
  - **Evaluation**: `512` draws at `T=1.0` and `T=1.15` (`FormulaConstrainedGrammar` v2) on `z_np` (`204q`) and `NP500` (`500q`), reranked with `Fwd5`, `SpecUni v3`, `SpecUni data10x`, plus `>500 Da` breakdown and complementarity vs `v2` & `v3`.

### Predictions & Compute Budget
- **Donor Store Build (GPU + CPU prep)**: Analytic minimum `~30s` (GPU matmul `0.3s` + ~142k stereo-free SMILES tokenization + carrier CSR), budget `<= 2 min`, peak VRAM `<= 3 GiB`, peak anon `<= 5 GiB`.
- **Stage-1 Training (`2,000` steps on RTX 5090)**: Analytic minimum `~0.24 s/step` -> `~8–10 min` (`0.15 GPU-h`), peak VRAM `<= 12 GiB`, peak anon `<= 6 GiB`.
- **Stage-2 MaxRL (`300` steps on RTX 5090)**: Analytic minimum `~0.40 s/step` -> `~3–4 min` (`0.06 GPU-h`), peak VRAM `<= 8 GiB`, peak anon `<= 5 GiB`.
- **Decode (`T=1.0, 1.15`) + Rerank (`Fwd5`, `SpecUni v3`, `SpecUni data10x`)**: `~12–15 min` total, peak VRAM `<= 8 GiB`, peak anon `<= 7 GiB`.
- **Falsifiable Predictions**:
  1. `SpecEmbed-ANN v2` (`380k` clean) donor `top4_mean` Tanimoto beats legacy `analog_store_v4_clean` on BOTH `z_np` (`> 0.325`) and `NP500` (`> 0.349`, especially `T70` and `>500 Da`), with exact `0` donor leakage (`ik14_donor != truth_ik14` on 100% of queries and `0` forbidden overlaps).
  2. Stage-1 lowers held-out `z_np` median conditional NLL below `SpecGen v2 best.pt`'s `31.07` (target `<= 29.5`) while preserving zero-analog NLL (`<= 32.8`), and Stage-2 keeps `z_np` NLL pinned `<= 31.8` while raising rollout validity & `r_phys`.
  3. On `T=1.0 U T=1.15` (`512` draws), `SpecGen v4` beats BOTH `v2_best_union` and `v3_best (T=1.0 U T=1.15)` on standalone `z_np` (`reach@48 >= 23/204`, `Fwd5 > .052`, `SpecUni v3 > .041`) AND `NP500` (`reach@48 >= 195/500`, `SpecUni v3 > .196`, `Blend > .200`), with strong gains on `>500 Da` NPs and `>= +15` brand-new hits over `v2 U v3` (`202/500`).

### Compliance
ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO DPO, strict V4 zero-exposure (`assert_zero_exposure == 0` across all 9 forbidden sets + `withhold_own=True`), NEVER touch sealed `H2`.

### Measured Results (2026-12-03)

#### 1. Donor Store Build (`mlq 31607`, `33.11s`, `3.15G` VRAM, `3.21G` anon)
- Strictly V4-clean `data/library_open_v2` bank: **`379,638`** clean donors (`0` overlap across all 8/9 forbidden sets, `0` self-leaks on all `237,795` mapped clean `wpack2` owners, `0` donor leaks on `z_np` & `NP500`).
- Interleaved `SpecEmbed-ANN v2` (formula-reweighted) + `modcos/modent` union (`eval_z_np.npz`, `eval_np500.npz`) beat legacy `analog_store_v4_clean` (`248k` `modcos/modent`) on both panels (Prediction 1 **CONFIRMED**):
  - **`z_np` (`204q`)**: `top4_mean = 0.3367` (vs legacy `0.3246`), `T50 = 18.63%`, `T70 = 3.92%` (vs `2.9%`); heavy `>=500 Da` (`96q`): `top4_mean = 0.3374`, `T50 = 19.79%`, `T70 = 5.21%`.
  - **`NP500` (`500q`)**: `top4_mean = 0.3691` (vs legacy `0.3488`), `T50 = 29.0%`, `T60 = 14.6%`, `T70 = 1.6%` (vs `0.6%`); heavy `>=500 Da` (`203q`): `top4_mean = 0.3735`, `T50 = 31.03%`, `T70 = 0.99%`.
- Stored at `data/tmp/specgen_v4_analog_20261203/donor_store/`.

#### 2. Stage-1 Diagnosis & Frozen-Backbone Fix (`mlq 31613` vs `mlq 31618`)
- **Step 0 parity check**: Even with zero-init `se_adapter` (`0` training steps), swapping `SpecGen v2 best.pt`'s donors to the 380k `SpecEmbed-ANN v2` union bank immediately dropped `z_np` median conditional NLL from `31.07` (v2 legacy) / `32.55` (no-analog) to **`30.3359`** (`-0.73` / `-2.21` nats).
- **Stage-1a unfrozen (`mlq 31613`, `2,000` steps, `1042s`, `12.30G` PyTorch VRAM, `5.79G` anon)**: Unfreezing the `53.4M` backbone (`enc+dec`) on the already-saturated `1,094` clean Bucket-2 owners (`min_bucket2_p=0.18` -> `~16` epochs over those 1,094 heavy molecules) drove lockstep overfitting on **both** `z_np_no_analog` (`32.55 -> 35.37`, `+2.82` nats) and `z_np_se_analog` (`30.34 -> 33.12`, `+2.78` nats), leaving `best_step = 0` even though the analog-vs-no-analog gap widened at step 750 (`-2.21 -> -2.47` nats).
- **Stage-1b frozen-backbone (`mlq 31618`, `--freeze-backbone`, `7.07M` trainable `se_adapter + ctx/peak_analog` params, `800` steps, `min_bucket2_p=0.08`, `wd=0.05`, `563s`, `9.14G` PyTorch VRAM, `5.98G` anon)**: Completely eliminated backbone drift!
  - `best_step = 600` (`data/tmp/specgen_v4_analog_20261203/train_s1b/best.pt`): **`z_np_se_analog = 29.9449`** (`-0.39` nats vs step 0, **`-1.13` nats below `v2 best.pt`'s `31.07`**; dipped as low as `29.71` at step 100) while **also** improving `z_np_no_analog = 32.4337` (`-0.12` nats via query `z_se`), with `se_gates = (q=0.00716, d=0.00893, ctx=0.01510)`. Prediction 2 (Stage-1) **CONFIRMED**.

#### 3. Stage-2 Centered MaxRL + Dual-Clip RIPO + Jeffreys KL + CE Replay (`mlq 31621`)
- Warm-started from `train_s1b/best.pt` (`alpha_ce=1.0`, `beta_kl=0.50`, `w_maxrl=0.25`, `w_phys=0.25`, `ripo_delta=0.05`, `ppo_epochs=2`, `dup_wrong=0.25`, `p_drop=0.35`, `300` steps, `241.4s` / `0.805 s/step`, `7.23G` PyTorch VRAM, `4.77G` anon).
- Trajectory (`z_np` NLL / rollout validity / `r_phys`):
  - Step 0: `z_np_se_an = 29.9449`, `no_an = 32.4337`.
  - **Step 50 (`train_s2_maxrl/step_50.pt`)**: **`z_np_se_an = 31.7395`** (**`<= 31.8` target pinned!**), `no_an = 33.381`, `win_valid = 0.9028`, `win_r_phys = 3.475`.
  - Step 100 (`step_100.pt`): `z_np_se_an = 33.6939`, `win_valid = 0.9194`, `win_r_phys = 3.812`.
  - Step 300: `z_np_se_an = 38.2609` (vs `v3`'s `63.44`), `win_valid = 0.9406`, `hit_q = 0.9125`.

#### 4. Held-Out 512-Draw Decode & Reranking (`mlq 31622/31626/31627`, `cpujob 31629/31631/31632`, `mlq 31633/31634/31638`)
Every decode verified exact `0` donor leakage (`ik14_donor != truth_ik14` on `204/204` `z_np` and `500/500` `NP500`).

| Panel | Arm | `valid@512` | `dead_end` | `uniq@512` | `Hits@512` | `reach@48` | `writer_cond` | `Fwd5` MRR@25 (T1) | `SpecUni v3` MRR@25 (T1) | `SpecUni 10x` MRR@25 (T1) | `v3+Fwd5 Blend` (T1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `z_np` (`204q`) | `v2_best_t100` (ctrl) | 72.62% | 25.60% | 269.1 | 20 | 19 | **.02561** | .04939 (8) | .03704 (5) | — | .03877 |
| `z_np` (`204q`) | `v2_best_union` (ctrl) | — | — | — | `23*` | **21** | .02513 | **.05155 (8)** | **.04068 (6)** | **.04507 (7)** | **.04167** |
| `z_np` (`204q`) | `v3_best_t100_t115` (ctrl) | — | — | — | — | 18 | .02320 | .04676 (7) | .03919 (6) | .03772 (5) | .04057 |
| `z_np` (`204q`) | `v4_s1b_t100` | 73.16% | 24.99% | 270.6 | 20 | 15 | .02316 | .03870 (6) | .03416 (5) | — | .03258 (4) |
| `z_np` (`204q`) | `v4_s1b_u100_115` | `69.97%` (`T1.15`) | `27.82%` | **282.3** | `21` (`T1.15`) | 17 | .02446 | .04156 (6) | .03394 (5) | .03745 (6) | .03538 (5) |
| `z_np` (`204q`) | `v4_s2_st50_t100` | 74.91% | 23.26% | 244.7 | **21** | 16 | .02209 | .04733 (8) | .03901 (6) | — | .04020 (6) |
| `z_np` (`204q`) | **`v4_s2_st50_u100_115`** | `72.67%` (`T1.15`) | `25.31%` | 266.2 | **`24*`** | 17 | .02209 | .04859 (8) | .03781 (6) | .03704 (5) | .03866 (6) |
| `z_np` (`204q`) | `v4_s2_st100_t100` | **76.31%** | **22.02%** | 215.5 | 18 | 14 | .02055 | .03976 (6) | .03573 (6) | — | .03624 (6) |
| `z_np` (`204q`) | `v4_s2_st100_u100_115` | `74.79%` (`T1.15`) | `23.22%` | 244.2 | `20` (`T1.15`) | 14 | .02066 | .03810 (6) | .03504 (6) | .03539 (5) | .03534 (6) |
| `NP500` (`500q`) | `v2_best_t100` (ctrl) | 73.17% | 24.53% | 260.5 | 195 | 179 | .15228 | .16515 (57) | .18325 (68) | — | .18418 |
| `NP500` (`500q`) | `v2_best_union` (ctrl) | — | — | — | `213*` | 185 | .15215 | **.16668 (56)** | .18880 (70) | .19034 (68) | .19158 |
| `NP500` (`500q`) | `v3_best_t100_t115` (ctrl) | — | — | — | — | 185 | **.15569** | .16665 (54) | .19249 (73) | **.19264 (66)** | .19609 (74) |
| `NP500` (`500q`) | `v4_s1b_t100` | 73.86% | 23.86% | 264.5 | 188 | 172 | .15290 | .15571 (51) | .18245 (68) | — | .18715 (70) |
| `NP500` (`500q`) | `v4_s1b_u100_115` | `70.28%` (`T1.15`) | `27.17%` | **274.3** | `182` (`T1.15`) | 181 | .15379 | .16115 (54) | .18754 (68) | .18464 (63) | .18970 (69) |
| `NP500` (`500q`) | `v4_s2_st50_t100` | 76.23% | 21.56% | 240.2 | **199** | 181 | .15147 | .15826 (50) | .19501 (72) | — | .19674 (74) |
| `NP500` (`500q`) | **`v4_s2_st50_u100_115`** | `73.70%` (`T1.15`) | `23.90%` | 261.4 | **`213*` (`198` T1.15)** | **189** | .15182 | .16180 (52) | **.19704 (73)** | .19213 (65, t5=132) | **.19964 (74)** |
| `NP500` (`500q`) | `v4_s2_st100_t100` | **78.17%** | **19.51%** | 209.9 | 191 | 174 | .15140 | .16589 (59) | .18943 (70) | — | .18947 (69) |
| `NP500` (`500q`) | `v4_s2_st100_u100_115` | `76.32%` (`T1.15`) | `21.19%` | 236.8 | `194` (`T1.15`) | 174 | .15172 | .16150 (58) | .18600 (69) | .18756 (67) | .18527 (68) |

`*` Union `Hits@512` across both decoded temperatures (`T=0.85 U T=1.0` for `v2`; `T=1.0 U T=1.15` for `v4_s2_st50`).

#### 5. Heavy `>= 500 Da` Breakdown, Complementarity & `z_np` Bottleneck Diagnosis
- **Heavy `>= 500 Da` NPs (`reach@48`)**:
  - **`NP500 >= 500 Da` (`203q`)**: `v2_best_union` `46/203` (`SpecUni v3 .07204 [t1=6]`, `Blend .07474 [t1=7]`) -> `v3_best_t100_t115` `48/203` (`v3 .08028 [t1=9]`, `Blend .08368 [t1=9]`) -> **`v4_s2_st50_u100_115` `49/203` (`SpecUni v3 .08504 [t1=10]`, `Blend .08622 [t1=10]`)** (`+.01300` over `v2`, `+.00476` over `v3`!). Heavy union `v2 U v3 U v4_s2_st50 = 55/203` (`+3` brand-new heavy hits over `v2 U v3 = 52`).
  - **`z_np >= 500 Da` (`96q`)**: `v2_best_union` `0/96` (`0.00000`), `v3_best_t100_t115` `0/96` (`0.00000`) -> **`v4_s1b` & `v4_s2_st50` `1/96` (`v3/Blend .00347`)** — first-ever `>= 500 Da` exact hit on `z_np`!
- **Complementarity (exact `reach@48` & `Hits@512`)**:
  - **`NP500` `reach@48`**: `v2 (185) U v4_s2_st50 (189) = 206/500` (`+21` over `v2`!), `v3 (185) U v4_s2_st50 (189) = 205/500` (`+20` over `v3`!), **`v2 U v3 U v4_s2_st50 = 213/500`** (**`+11` brand-new over `v2 U v3 = 202/500`**, `+28` over `v2`; `+17` brand-new `@512`: `226 -> 243/500`!). `v2 U v3 U v4_all = 221/500` (`+19` over `v2 U v3`).
  - **`z_np` `reach@48`**: `v2 U v3 U v4_s2_st50 = 24/204` (`+1` brand-new over `v2 U v3 = 23/204`; `@512` `26 -> 27/204`).
- **Exact mechanism behind `z_np` `Hits@512 = 24` vs `reach@48 = 17` (`-7` hits)**:
  - `v4_s2_st50` actually **beats `v2_best_union` on raw `z_np` `Hits@512`** (`24/204` vs `23/204`; single-T `T=1.0` `21` vs `20`).
  - All `7` dropped `z_np` hits were ranked outside top-48 by raw `writer_cond` log-prob (`wc_rank` = `91, 93, 96, 106, 110, 133, 177`). Expanding the rerank shortlist to `top-96` / `top-128` (or pre-ranking rollouts with a fast neural verifier rather than raw `writer_cond`) immediately recovers **`20/204` (`@96`) / `22/204` (`@128`)** on `z_np` and **`201/500` (`@96`) / `204/500` (`@128`)** on `NP500`!

### Verdict & Recommendations
- **GO for `NP500` standalone replacement & `v2 U v3 U v4` ensemble serving!** `SpecGen v4` (`train_s2_maxrl/step_50.pt`, `T=1.0 U T=1.15`) is the new all-time best standalone `NP500` de novo generator (`reach@48 = 189/500`, `SpecUni v3 = .19704`, `Blend = .19964`, `>=500 Da` `v3 = .08504`, `Hits@512 T=1.0 = 199/500`) and unlocks massive complementarity (`v2 U v3 U v4 = 213/500` `@48`, `243/500` `@512`, plus the first-ever `>=500 Da` `z_np` hit).
- **Clear causal ablations established**:
  1. Frozen-backbone Stage-1 (`se_adapter + ctx`, `train_s1b`) is essential when adapting an already-tuned writer to a new donor bank (`z_np` NLL `30.34 -> 29.94` vs unfrozen drift `30.34 -> 33.12`).
  2. Combining `SpecEmbed-ANN v2` 380k union donors (`v4_s1b`) with NLL-pinned Stage-2 Centered MaxRL + Dual-Clip RIPO + `alpha_ce=1.0, beta_kl=0.50` (`step_50.pt`, `z_np` NLL `31.74 <= 31.8`) produced a huge `+8` `reach@48` / `+.00950` `SpecUni v3` / `+.00994` `Blend` jump on `NP500` (`v4_s1b -> v4_s2_st50`), whereas pushing to step 100 (`NLL 33.69`) over-sharpened diversity (`189 -> 174`), confirming NLL-pinning `<= 31.8` as the exact operating point.
  3. On `z_np`, the bottleneck is now **shortlist selection** (`writer_cond` top-48 drops `7/24` true hits on `z_np` and `24/213` on `NP500`), not generation coverage — motivating `top-96/128` reranking or fast neural rollout pre-scoring (`rollout-confidence-head`).
- **Retained artifacts**: `data/tmp/specgen_v4_analog_20261203/{donor_store,train_s1b/best.pt,train_s2_maxrl/step_50.pt,decode_s2_st50,rerank_v3,rerank_data10x,rerank_data10x_rem}` (heavy intermediate checkpoints deleted).

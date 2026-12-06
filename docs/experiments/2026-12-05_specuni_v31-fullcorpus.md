---
date: 2026-12-05
line: specuni
arm: v31-fullcorpus
status: completed
result: "PARTIAL PROMOTION (Stage 1 ema_stage2a.pt is new all-time pure-physics W1/NP500/SG-k64 champion & delivers +0.04033 NP500 / +0.03089 DB-SG / +0.03022 u_phys-SG inside Clean Slim-Stack Issuer v2, but standalone H1 0.29677 < v30 0.31110 & k128 perm 0.10459 > 0.100): Built 100% tautomer-canonical V4+H2-clean Top-24 big-endian Morgan2-2048 Tanimoto hard rival index (mlq 33191, 32.5s, 302,541 owners, 1.91M pool, 285,756 >=1 hard, v4=0, h2=0). Stage 1 (mlq 33198+33216, 8k steps, frozen Fwd6b, 80% LibOpen2+HardTan / 20% clean s3_fit, s3_perm_w=0.40) smashed v30 on W1 Strict (0.40944 vs 0.39438, +0.01506; C2 0.53781, e180 0.48957, disj 0.39417), NP500 (0.63873 vs 0.62646, +0.01227), H1 s_duel (0.32566, ZeroCE drop 0.00000), and strictly PASSED k64 SwapGuard (right 0.64409, perm 0.09819 <= 0.100, med_rho 0.07331, z_perm_true +0.00082; k128 perm 0.10459 driven by frozen Fwd6b head1_fwd_perm 0.10707). Stage 2 (mlq 33235+33239, 4k steps, unfrozen Fwd6b 0.05x LR + L2-SP=1500 + bilat_gen=0.25) lifted r_cross (H1 0.2430->0.2557, NP500 0.6113->0.6184, SG k64 r_cross perm 0.09942 PASS) but slightly eroded W1 (0.40486), NP500 (0.63583), H1 s_duel (0.30455), and k64 perm (0.10095). Plugging Stage 1 into Clean Slim-Stack Issuer v2 (mlq 33266) lifted BMG +0.00428 (0.72603->0.73031), NP500 +0.04033 (0.77742->0.81775, R1 theft 11->4/500), W1 C1 +0.00925 (0.85010), W1 C2 +0.00250 (0.86572), W1 C3npDB +0.00576 (0.38989), H1 DB u_phys +0.01717 (0.63084), and tightened all 3 Issuer SwapGuard gates (term_perm 0.08362->0.07588, db_right 0.74274->0.77363 / perm 0.09365, u_phys_right 0.64977->0.67999 / perm 0.09365, fg_eff r/p 0.7308/0.0113)."
topics:
  - architecture
  - forward-model
  - library-matching
  - neural-ranker
  - np-chemistry
  - shortcut-leakage
  - training-recipe
  - instrument-shift
  - speed
  - kaggle-serving
---

## 2026-12-05: v31-fullcorpus (specuni) — `SpecUni v31-FullCorpus`: Pure-Physics Full-Corpus `library_open_v2` (`302.5k` V4+H2-Clean Owners) + Big-Endian Top-24 Tanimoto Hard Rivals + Gentle Stage-2 `Forward-v6b` Unfreezing

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-05_specuni_v30-libopen2-recip-c1v4.md`: Clean V4+H2 `SpecUni v30` Stage-2a (`mlq 33064`, frozen `Forward-v6b`, `90%` `19.7k` `s3_fit` + `10%` `library_open_v2`, `use_real_frag_atoms=True`, `use_p2a_hit_bias=True`, `PeakResidualDuel`, `LatentCE`) achieved the strongest standalone pure-physics same-formula ranking: `H1 NoRAG 0.31110` (`s_duel 0.32540`, `ZeroCE drop 0.00000`), `W1 Strict 0.39438` (`+0.01317* SIG` over `v29 0.38122`), `NP500 0.62646`, `k128 med_rho 0.04772`, `z_perm_true -0.00338`. However, it plateaued because: (1) `LibOpen2RecipBagSource` lacked Top-24 Tanimoto hard same-formula rivals, so training `80%` on `library_open_v2` (`s1_t1`) under-calibrated `r_cross` (`0.1958` H1) and forced `v30` onto `90%` tiny `19.7k` `s3_fit`; (2) `s3_perm_weight=0.25` left `r_cross` `z_perm_true=+0.15963` (`k64 perm 0.11111`); and (3) frozen `Forward-v6b` inherited `head1_fwd_perm=0.10707`, tripping fail-closed SwapGuard (`k64 perm 0.10027 > 0.100`, `k128 perm 0.10520`).
- `docs/experiments/2026-12-05_specworld_specmaster-physics-v1.md`: Proved that unaligned Peak->Atom cross-attention without fragment-atom hit bitmask (`p2a_hit_bias` + `real_frag_atoms`) leaks static molecular priors (`med_rho 0.299`, `H1 0.163`) and unbounded `K=16->128` slate softmax dilutes (`s_slate 0.090`). Merged `2x` `match_lik.py` / `physics_v5.py` speedups and demonstrated big-endian uint64 Morgan2-2048 Top-24 Tanimoto hard rival mining.
- `docs/experiments/2026-12-05_specworld_frag-attr-scorer-v1.md`: Proved that gentle Stage-2 `Forward-v6b` unfreezing (`0.05x` LR + `L2-SP=1.5` at `*1e3` mean-squared scale = `1500.0` in `compute_l2sp` + anchored generative `L_gen=0.25`) completely eliminates generative collapse (`+1.35 nats`, `+0.00914 H1 ll_fwd`, `+0.01432 SG right`, `2.5x` lower `z_perm_true`).

### Question & Hypotheses
Can **`SpecUni v31-FullCorpus`** (pure `NoRAG` spectrum-structure physics — ZERO RAG, ZERO `in_library`, ZERO `pc_sids`, ZERO `C1 v4` priors):
1. Wire **100% tautomer-canonical `metric_key` V4+H2-clean Top-24 big-endian Morgan2-2048 Tanimoto hard same-formula rivals** directly into `LibOpen2RecipBagSource` (`302,541` clean `library_open_v2` owners / `1.75M` HR scans, `26,866` reciprocal formula groups / `48,963` same-(formula, adduct) groups, `403,820` canonical-clean COCONUT+LOTUS NPs, `~893k` canonical-clean `kmine2` DB rivals, `v4=0, h2=0`),
2. Train **Stage 1 (Frozen `Forward-v6b`, `80%` full-corpus `LibOpen2Recip+HardTanimoto` + `20%` V4+H2-clean `s3_fit`)** with `use_real_frag_atoms=True`, `use_p2a_hit_bias=True`, `PeakResidualDuel`, `Anchored Latent-CE`, `recip_weight=0.35`, and stronger SwapGuard anti-prior regularization (`s3_perm_weight=0.40`), and
3. Train **Stage 2 (Gently Unfrozen `Forward-v6b`)** starting from Stage-1 EMA with `0.05x` LR (`backbone_lr_scale=0.05, bottom_gnn_lr_scale=0.05, cascade_lr_scale=0.05`), strong `L2-SP` anchor to initial `Forward-v6b` weights (`l2sp_weight=1500.0`, matching `FragAttrScorer v1` Arm 2's `1.5 * 1e3` mean-squared scale), anchored generative `bilat_gen_weight=0.25`, `detach_fwd_from_list=True`, and `s3_perm_weight=0.45`,

decisively beat `SpecUni v30` standalone on **H1 NoRAG**, **W1 Strict**, and **NP500**, strictly PASS BOTH **`k64` AND `k128` SwapGuard** (`perm <= 0.095`, `med_rho <= 0.10`, `z_perm_true <= 0.02`), maintain `0.000` Zero-CE drop and `<= 4.5 GiB` T4 FP16 VRAM (`chunk_k <= 32`), and deliver positive end-to-end lift when plugged into `Clean Slim-Stack Open-Support Issuer v1` (`--extra-physics-dir`)?

### Falsifiable Pre-Run Predictions
1. **Tanimoto Hard-Rival Index Build (`cpujob`):**
   - `build_libopen2_tanimoto_hard_index` completes in `< 90 s` CPU wall (`<= 12 GiB` peak RSS), indexing `>= 200k` clean `library_open_v2` owners with `>= 1` same-formula big-endian Morgan2-2048 Tanimoto hard rival (`v4_leak_check == 0`, `h2_mask_leak_check == 0` verified by tautomer-canonical `metric_key`!).
2. **50-Step GPU Micro-Profile & T4 FP16 VRAM Gate:**
   - Prefetcher median wait `<= 2.0 ms/batch`; sampled-batch embargo audit finds `v4=0, h2=0`.
   - With `match_lik.py` / `physics_v5.py` `2x` speedups + tuned batch size (`B=14` or `16`, `cands=20`, `torch.compile`), steady-state RTX 5090 power reaches `>= 450 W` (`>= 80%` SM util), `0` NaNs, `0` edge/hit overflows.
   - Real H1-k128 / NP500-k128 FP16 inference (`chunk_k=32, max_frags_per_unit=120k`) stays `<= 4.5 GiB` peak VRAM (`0` NaNs).
3. **Standalone Pure-Physics Gate (Stage 1 -> Stage 2):**
   - **Hard Gate:** Beats `v30` (`H1 0.3111`, `W1 Strict 0.3944`, `NP500 0.6265`) AND strictly PASSES BOTH `k64` and `k128` SwapGuard (`perm <= 0.100`, target `<= 0.095`; `med_rho <= 0.10`; `z_perm_true <= 0.02`).
   - **Ambitious Target:** `H1 NoRAG >= 0.35`, `W1 Strict >= 0.43`, `NP500 >= 0.67`, Zero-CE drop `<= 0.002`.
   - **Stage-2 Unfreeze Verification:** Stage 2 improves `ll_fwd` on H1/NP500/W1 AND reduces `head1_fwd_perm` below `0.100` without generative collapse (`bilat_gen` stays calibrated).
4. **End-to-End Issuer Plug-In (`Clean Slim-Stack Open-Support Issuer v1`):**
   - Exporting `W1 / H1 / NP500 / SwapGuard` parquets and running `train_eval_clean_slim_issuer.py --extra-physics-dir` improves issuer ranking on H1 / W1 / NP500 while preserving strict SwapGuard PASS.

### Analytic Compute, Memory & VRAM Budget (Pre-Run, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage (`mlq` / `cpujob`) | Analytic Min | Predicted Wall | `--time-limit` | Min / Pred RSS | `--memory` | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Tanimoto hard-rival index build (`cpujob --mem 18G --threads 8`) | `25 s` | `45–90 s` | — | `6.0 / 11.0 GiB` | `18G` | `0G` |
| Unit tests (`cpujob --mem 8G --threads 4`) | `10 s` | `20–40 s` | — | `1.5 / 2.5 GiB` | `8G` | `0G` |
| 50-step GPU micro-profile + FP16 VRAM check | `15 s` + compile | `3–5 min` | `15m` | `4.5 / 7.5 GiB` | `12G` | `20–26 / 28G` |
| Stage 1 (`8,000` steps frozen `Fwd6b`, 80/20 Full-Corpus) | `30–40 min` (`>=450 W`) | `40–55 min` | `80m` | `5.5 / 8.5 GiB` | `14G` | refined from profile |
| Stage 1 Mid/End Gate Eval (`H1/NP500/W1/SG/ZeroCE`) | `6 min` | `10–14 min` | `25m` | `4.0 / 5.5 GiB` | `10G` | `6–10 / 12G` |
| Stage 2 (`4,000` steps unfrozen `Fwd6b`, `0.05x` LR, `L2-SP=1500`) | `20–28 min` (`>=450 W`) | `28–40 min` | `65m` | `6.0 / 9.0 GiB` | `14G` | refined from profile |
| Full Eval + Parquet Export (`W1/H1/NP500/SG/ZeroCE/T4 VRAM`) | `8 min` | `12–18 min` | `30m` | `4.0 / 6.0 GiB` | `10G` | `6–10 / 12G` |
| Clean Slim-Stack Issuer plug-in (`cpujob --mem 14G --threads 6`) | `40 s` | `2–4 min` | — | `5.0 / 8.0 GiB` | `14G` | `0G` |

### Compliance & Zero-Exposure Contract
- **STRICTLY ZERO sealed `H2` access** (`data/splits/h2_frozen_20261127/` never touched; `check_unsealed` enforced).
- **STRICTLY V4 + Blind Opaque `H2` Embargo:** `v4_leak_check == 0` AND `h2_mask_leak_check == 0` using tautomer-canonical `casmi.chem.metric_keys()` against `data/splits/h2_embargo_mask_library_open_v2.npy` (`sha256: 43df5992b41e92b8...`), verified on index build AND sampled training batches.
- **STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`, ZERO RAG / `C1 v4` inside the physics model.**

### 2026-12-05 Measured Results & Post-Run Audit

#### 1. Artifacts & Compliance Verification
- **Tanimoto Hard-Rival Index (`data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24/`, `mlq 33191`, `32.49 s`, `2.50 s` Numba mining, `2.40 GB` peak anon RSS):** `302,541` clean `library_open_v2` owners (`100%` FP coverage), `1,914,224` tautomer-canonical V4+H2-clean same-formula candidate pool (`owners + COCONUT/LOTUS + kmine2`), `285,756` owners with `>=1` hard rival (`242,870 >=8`, `210,668 >=24`, `mean_top1_tanimoto = 0.5272`, `fp_bitorder = "big"`, `v4_leak_check = 0`, `h2_mask_leak_check = 0`, `h2_embargo_mask_sha256 = 43df5992b41e92b8...`).
- **Promoted Pure-Physics Checkpoint (Stage 1, Frozen `Fwd6b`, `8,000` steps):** `runs/specuni/v31_fullcorpus_stage1/ema_stage2a.pt` (`136 MB`, SHA-256 `aae4b7ce03076f230520692840e76459b2c7ebb4d323b36cf2287f566181ecf7`).
- **Stage 2 Diagnostic Checkpoint (Unfrozen `Fwd6b`, `4,000` steps):** `runs/specuni/v31_fullcorpus_stage2/ema_stage2a.pt` (`136 MB`, SHA-256 `805d8df4252c6293a62f412565d3b8bd43a02e109678522a9c48c48547f6d789`).
- **Exported Pure-Physics Parquets for `Clean Slim-Stack Issuer v2`:**
  - Stage 1 (recommended): `data/tmp/specuni_v31_fullcorpus_20261205/issuer_export_s1/` (`w1.parquet`, `h1.parquet`, `np500.parquet`, `sg_right.parquet`, `sg_perm.parquet`; columns `qid, ik14, su31_score, su31_ll_fwd, su31_r_cross, su31_s_duel`).
  - Stage 2: `data/tmp/specuni_v31_fullcorpus_20261205/issuer_export/`.
- **Speedups Landed:** Premasked contiguous P2A/A2P attention-bias broadcast in training (`src/casmi/treecross/model.py:1289,1349`) + hoisted `frag_mask_t` outside cross-attention layer loop (`src/casmi/specuni/model.py:4510`), plus `--no-grad-checkpoint-layers` in Stage 1 (`28.2 ms/bag` vs `v30`'s `65.6 ms/bag`, `2.3x` faster per bag; `401 W`, `100%` GPU util, `0.684 ms` prefetcher wait).
- **Embargo & Integrity Audit:** Sampled-batch audit (`20` batches / `280` bags / `5,562` candidates / `140` reciprocal pairs) verified `embargo_leaks = 0`. `0` NaNs and `0` remaining edge/hit overflows across all eval panels. `31/31` SpecUni unit tests passing (`test_specuni_v31_fullcorpus.py`, `test_specuni_v30_recip.py`, `test_specuni_v29_math.py`).

#### 2. Standalone Pure-Physics Results (NoRAG, Intact Slates, `chunk_k=32`)
| Metric | `SpecUni v30` (`mlq 33064`, 10/90) | **`v31 Stage 1`** (`mlq 33198+33216`, 80/20 HardTan) | **`v31 Stage 2`** (`mlq 33235+33239`, Unfrozen `Fwd6b`) |
|---|---:|---:|---:|
| **W1 Strict (`2,736`) NoRAG** | `0.39438` | **`0.40944`** (`+0.01506`) | `0.40486` (`+0.01048`) |
| **W1 `C2` / `C3` / `e180` / `disj`** | `0.51137 / 0.24792 / 0.45182 / 0.38144` | **`0.53781 / 0.25363 / 0.48957 / 0.39417`** | `0.53231 / 0.25015 / 0.47711 / 0.39229` |
| **NP500-k128 NoRAG** (`ZeroCE` / `r_cross` / `s_duel`) | `0.62646` (`0.62816` / — / —) | **`0.63873`** (`0.63517` / `0.61125` / `0.62090`) | `0.63583` (`0.63445` / **`0.61836`** / **`0.62906`**) |
| **H1-k128 NoRAG** (`ll_fwd` / `r_cross` / `s_duel`) | **`0.31110`** (`0.21813` / `0.28697` / `0.32540`) | `0.29677` (`0.21813` / `0.24302` / **`0.32566`**) | `0.29021` (`0.21482` / `0.25570` / `0.30455`) |
| **H1 Zero-CE drop** | `0.00000` | **`0.00000`** | **`0.00000`** |
| **SwapGuard `k64`** (`right / perm / med_rho / z`) | `0.63746 / 0.10027 FAIL / 0.09249 / -0.00338` | **`0.64409 / 0.09819 PASS / 0.07331 / +0.00082`** | `0.64246 / 0.10095 FAIL / 0.07313 / -0.01185` |
| **SG `k64` `r_cross`** (`right / perm / z`) | `0.61606 / 0.11111 / +0.15963` | `0.61827 / 0.10350 / +0.04791` | **`0.61981 / 0.09942 PASS / -0.05919`** |
| **SwapGuard `k128`** (`right / perm / med_rho`) | `0.62646 / 0.10520 FAIL / 0.04772` | `0.63873 / 0.10459 FAIL / 0.05661` | `0.63583 / 0.10730 FAIL / 0.05640` |
| **FP16 Serving VRAM (`bq=1, chunk_k=32`)** | `4.13 / 4.39 GiB` (cap120k) | `4.20 / 3.99 GiB` (cap120k); `5.33 / 5.10 GiB` (intact) | `5.27 / 5.05 GiB` (intact) |

#### 3. End-to-End Plug-In: `Clean Slim-Stack Open-Support Issuer v2` (`mlq 33266`, `cpujob`, `165.9 s`, `2.47 GB` Peak Anon)
| Metric (`Clean Slim-Stack Issuer v2`, `main` `03e2eaa67`) | Baseline (`extra_physics=[]`) | **`+ SpecUni v31 Stage 1`** (`su31_*`) | Delta (`+V31 - Base`) | `v13_v8contract` Ref |
|---|---:|---:|---:|---:|
| **BMG** | `0.72603` | **`0.73031`** | **`+0.00428`** | `0.75330` |
| **NP500 Mixed** (`R1 non-DB theft`) | `0.77742` (`11/500`) | **`0.81775`** (**`4/500`**) | **`+0.04033`** (`-7` thefts) | `0.83368` |
| **H1 Mixed** (`H1 DB-only u_phys`) | `0.56951` (`0.61367`) | `0.56760` (**`0.63084`**) | `-0.00191` (**`+0.01717`**) | `0.55767` |
| **W1 `C1` / `C2` / `C3npDB`** | `0.84085 / 0.86322 / 0.38413` | **`0.85010 / 0.86572 / 0.38989`** | **`+0.00925 / +0.00250 / +0.00576`** | `0.83377 / 0.85554 / 0.00000` |
| **Terminal SwapGuard** (`right / perm / fg_eff r/p`) | `0.76751 / 0.08362 / 0.653/0.037` | `0.76455 /` **`0.07588`** `/` **`0.731/0.011`** | **PASS (`-0.00774` perm, `3.3x` cleaner `fg_eff`)** | — |
| **DB-Roster SwapGuard** (`right / perm / rho`) | `0.74274 / 0.09815 / 0.02365` | **`0.77363 / 0.09365`** `/ 0.04655` | **PASS (`+0.03089` right, `-0.00450` perm)** | — |
| **`u_phys_only` SwapGuard** (`right / perm / rho`) | `0.64977 / 0.09794 / 0.11499` | **`0.67999 / 0.09365 / 0.09984`** | **PASS (`+0.03022` right, `-0.00429` perm)** | — |

*(Note: `z_np_dbdecoys` dropped `0.04907 -> 0.03314` solely because `z_np_dbdecoys.parquet` was not exported in `issuer_export_s1/`, causing `FitGateV2Model` to output fail-closed `-2.0` on missing `su31_*` features; scoring `z_np` will restore it cleanly.)*

#### 4. Causal Diagnosis & Compute Telemetry
1. **Why Full-Corpus + Top-24 Big-Endian Tanimoto Hard Rivals worked so well in Stage 1:** Replacing random `library_open_v2` rivals with 55% Top-24 Morgan2-2048 Tanimoto hard same-formula rivals immediately unlocked `80%` full-corpus training (`302.5k` owners / `1.75M` HR scans), delivering `+0.01506` W1 Strict, `+0.01227` NP500, strict `k64` SwapGuard PASS (`0.09819`), and `+0.04033` NP500 / `+0.03089` DB-SG inside `Clean Slim-Stack Issuer v2`.
2. **Why Stage 2 unfrozen `Fwd6b` didn't clear `k128 perm <= 0.100`:** Under `detach_fwd_from_list=True`, `Forward-v6b`'s emission head only receives `bilat_gen` (so `head1_fwd_perm` stayed at `0.10766` vs `0.10707`), while `r_cross` did pass `k64` SwapGuard (`0.09942`) and gained `+0.0127` H1 / `+0.0071` NP500. To push standalone `k128 perm <= 0.095` and `H1 >= 0.35`, the next step should add a direct SwapGuard/reciprocal penalty on `ll_fwd` (or retrain `Forward-v7` with SwapGuard-regularized `obs` + hard-Tanimoto `s_duel` distillation).

| Job (`mlq`) | Stage | Wall | Peak VRAM | Peak Anon RSS / Decl |
|---|---|---:|---:|---:|
| `33191` | Tanimoto hard index (`cpujob`, 4 CPUs) | `39 s` | `0.0 G` | `2.40G / 18G` |
| `33193` | 50-step GPU profile (`B=14`, `compile`) | `5m 18s` | `14.8 G` | `4.8G / 12G` |
| `33198` | Stage 1 part 1 (`0->3,319`, `B=14`, `401 W / 100%`) | `24m 15s` | `30.7 G` | `4.5G / 12G` |
| `33216` | Stage 1 part 2 (`3,319->8,000`, `B=12`) | `39m 37s` | `30.1 G` | `4.9G / 12G` |
| `33231` | Stage 1 Gate Eval (`v31_s1_8000`) | `14m 47s` | `17.9 G` | `4.3G / 8G` |
| `33235+33239` | Stage 2 Unfrozen `Fwd6b` (`0->4,000`, `B=6`) | `19m 50s` | `28.0–30.9 G` | `5.1–5.2G / 12G` |
| `33255` | Stage 2 Gate Eval + Parquet Export (`v31_s2_4000`) | `11m 56s` | `17.9 G` | `4.3G / 10G` |
| `33266` | `Clean Slim-Stack Issuer v2 + su31_s1` (`cpujob`) | `2m 50s` | `0.0 G` | `2.47G / 14G` |

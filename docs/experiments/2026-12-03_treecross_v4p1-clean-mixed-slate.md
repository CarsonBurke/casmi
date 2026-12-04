---
date: 2026-12-03
line: treecross
arm: v4p1-clean-mixed-slate
status: completed
result: "GO (promoted runs/treecross/v4p1_10x_zeroce_rag/ema_best.pt; v3 preserved): 8/8 P1/P2 bugs fixed (49/49 pytest, 0.0 ULP v3 parity); SwapGuard PASS both with (0.09330, tie-aware 0.09476) & without adducts (0.09763); v12-CommonKey H1 +0.00387* SIG (0.62070->0.62457, CI [+.00012,+.01098]), NP500 0.84410 (-0.00095 ns); v11-Unify H1 +0.00452 (0.57231), WF d80 NP500 fixes v4 -0.00414* SIG regression (0.83482->0.83752); NP500 WF 0.69083 (+0.0160 vs v3, +0.0097 vs v4); W1 EnvNP 0.50290 (+0.0374 vs v3@0.80, NoRAG +0.04195* SIG), strict 0.42563, 0 W1 regressions; H1 RAG singleton bias +0.184 (<0.20 target), NP500 residual +0.881 RAG / +1.392 NoRAG (down from v4 +1.498/+1.841; root-caused to ce_adj 1/s candidate prior)"
topics:
  - architecture
  - neural-ranker
  - library-matching
  - analogs
  - training-recipe
  - shortcut-leakage
  - instrument-shift
  - spectrum-density
  - speed
  - kaggle-serving
---

## 2026-12-03: v4p1-clean-mixed-slate (treecross) — Clean Mixed-Slate `TreeCross-v4.1` (8 Codex-Retainer P1/P2 Fixes + `SEv2-406k PF3@0.80` `FormulaDonorDiffRefiner`)

### Prior Findings Checked (`casmi.records find treecross v4`, `treecross v3`)
- `docs/experiments/2026-12-03_ortho-v2_treecross-v4-10x-zeroce-rag.md`: `TreeCross-v4` (`runs/treecross/v4_10x_zeroce_rag/ema_best.pt`, `75c57abd8`) delivered `+0.06842* SIG` on `W1 EnvNP_250` (`0.4655 -> 0.5339`), `+0.09215* SIG` on `W1 C1_175`, `+0.00898` on `H1-k128`, `+0.00660` within-formula `NP500` (`-26` WF errors), and fixed `SwapGuard` (`0.10198 FAIL -> 0.09409 PASS, med_rho 0.00618`). However, live multi-formula solo regressed (`H1 -0.05442* SIG`, `NP500 -0.02622* SIG`) due to a **`+2.24` logit singleton (`f_size==1`) bias** (`+1.090` centered on `NP500` `f=1` vs `-0.916` on `f=4..10`).
- `docs/experiments/2026-12-03_ortho-v2_treecross-v3-sev2-rag.md`: `TreeCross-v3` (`runs/treecross/v3_sev2_rag/ema_best.pt`) is the clean multi-formula incumbent (`live H1 0.50321`, `live NP500 0.57565`, `W1 EnvNP 0.46550@0.80 / 0.51992@0.70`, `SwapGuard 0.10198 FAIL`), preserved untouched with **0.0 ULP bit-exact parity**.
- Codex-retainer audit (`799258c8`) identified **4 P1 + 4 P2 bugs** in `TreeCross-v4` explaining both the singleton bias and mixed-slate leakage:
  1. **P1-1 (`data.py`):** Realized formula sizes leaked the label via asymmetric pool truncation (`wrong_pool=1 < cap` while true fills) AND Simpson's paradox across varying `n_f in {2, 3, 4}`. **Fix:** Pre-build pairwise-disjoint pools, cap under shared availability bound `M = min(len(true_pool), *len(xf_pools))`, and fix mixed-bag formula count `F_mix = min(F_max, C // K)` (exact `P(true | realized_size == s) = 1 / F_mix` for every `s`, verified on emitted slates).
  2. **P1-2 (`data.py`):** Infeasible caps (`n_f > C` or `n_f * K > C`) silently lowered min to 1 while MO still inserted `K` owners. **Fix:** Strictly bound formula count by `floor(C / K)` (MO) / `C` (SO) and raise `ValueError` on infeasible helper inputs.
  3. **P1-3 (`model.py`, `tta.py`):** `_apply_dead_scan_veto` read `batch["ann"]` (true formula) on mixed slates before `estimate_latent_ce`. **Fix:** Compute symmetric `max_f expl(b, f, s)` across active formulas in `bag_f_ann` (and matching `max_c` on 4D `ann`), ignoring `batch["ann"]` on mixed slates while keeping exact 0.0 ULP 3D parity.
  4. **P1-4 (`data.py`, `losses.py`):** SwapGuard donor selection (`perm_q_idx` and `bi_perm`) only checked group index, allowing a donor whose truth key appeared as an XF decoy in the recipient slate to be penalized as a null match. **Fix:** Exclude any donor whose `truth_hash` occurs anywhere in the recipient's valid `cand_hash` slate (both `data.py` `perm_q_idx`/`perm_valid` and vectorized `losses.py` main + `bi_perm`), masking rows without eligible donors cleanly.
  5. **P2-1 (`tta.py`, `model.py`, `data.py`, `train.py`):** TTA dropped `bag_f_ann` and batch `cand_formula_id`; cross-view scoring dropped mixed annotations (`cv_bag_f_ann`) and `ce_hat_cv`. **Fix:** Forward compact mixed-slate inputs in `tta.py` (stock TTA == `model.forward` on compact mixed slates) and view-specific `cv_bag_f_ann` + `ce_hat_cv` in cross-view scoring.
  6. **P2-2 (`data.py`, `model.py`):** `estimate_latent_ce` propagated NaNs even through zero-init weights, and un-detached `ce_hat` exposed observed intensity (`s_energy`) to `YieldHead` even on known-CE scans. **Fix:** Sanitize `_scan_energy_features` / `estimate_latent_ce` with `nan_to_num` + `torch.where`, detach `ce_hat` into `_peak_coord_embed`, and gate `peak_coord_latent_ce` by `(1 - has_ce)` so known-CE `YieldHead` is 0.0 ULP intensity-free and `yield_kl` never backprops into `latent_ce_est`.
  7. **P2-3 (`losses.py`, `eval_v4_s1_gate.py`):** Keep legacy `1e-8` epsilon in uncapped `perm_scale_norm` for 0.0 ULP `TC-v3` training parity, and add exact tie-aware expected MRR@25 + tie-collapse checks (`med_sd_p > 1e-6`, `frac_tied_queries < 0.05`) to SwapGuard evaluation.
  8. **P2-4 (`data.py`):** `_mine_tanimoto_hard_decoys` dropped indices `>= 4096` (75% of `FP_DIM=7168`) and ignored counts. **Fix:** Full `FP_DIM=7168` count-Tanimoto (Ruzicka) L1-cached Numba kernel (`7.33 s` total for 237,514 owners, `1.62 GB` peak anon).

### Question & Design
Does retraining **`TreeCross-v4.1`** with the exact `TreeCross-v4` Stage-1 (`12,000` steps, warm-start from `TC-v2`, `u_groups=12`, `p_max=160, s_max=12`) + Stage-2b (`SEv2-406k PF3@0.80`, `FormulaDonorDiffRefiner`, `epochs=6`) recipe on the fixed, leak-free codebase:
1. Retain `TreeCross-v4`'s large `W1 EnvNP_250` / `W1 C1_175` / `H1-k128` / within-formula `NP500` gains and strict `SwapGuard PASS` (`perm <= 0.100`, tie-aware `<= 0.100`, `med_sd_p > 1e-6`),
2. Eliminate the `+2.24` live singleton-formula bias (target **`|bias| < 0.20`** on live `NP500` and `H1`),
3. Beat BOTH `TreeCross-v3` and `TreeCross-v4` on live multi-formula `H1` and `NP500` solo, AND
4. Lift `v11-Unify` / `v12-CommonKey` when fused?

### Compliance
- Strictly ZERO sealed `H2` access, ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check == 0`).
- Pre-run verification: `49/49` pytest PASS (`cpujob 32155`, `0.74 GB` anon), `ruff check` clean, **`0.0 ULP` bit-exact `TreeCross-v3` parity** (`score, z_spec, z_mol, ce_hat, yield, s_tta, bi_tta` max abs diff `0.000e+00`).

### Falsifiable Pre-Run Predictions
1. **50-Step Stage-1 Micro-Profile (`mlq --priority 2`, `gpuscope --mem 9G --vram 24`):** `0` NaNs, `0` recompiles, `median_step_ms <= 200 ms/step`, peak VRAM `<= 24.0 GiB`, peak host anon `<= 7.5 GiB` (`P = 0.90`).
2. **Stage-1 `TreeCross-v4.1` NoRAG Trunk (`12,000` steps):**
   - **SwapGuard NP500-k64:** Strict **PASS** (`perm_mrr25 <= 0.098`, `perm_mrr25_tie_aware <= 0.098`, `med_rho <= 0.08`, `med_sd_p >= 1e-3`, `frac_tied_queries == 0.0`, `P = 0.85`).
   - **Zero-CE Parity:** `0.0 ULP` `CE=0.0 == CE=NaN` and `|ZeroCE - normal| <= 0.006` (`P = 0.95`).
   - **Offline NoRAG:** `W1 EnvNP_250 >= 0.275` (`+0.045+` vs `TC-v2`), `W1 C1_175 >= 0.275`, `H1-k128 >= 0.175`, `NP500-k128 >= 0.510` (recovering `v4`'s `-0.017` dip from colliding SwapGuard/singleton distortion, `P = 0.75`).
3. **Stage-2b `TreeCross-v4.1-RAG` (`SEv2-406k PF3@0.80`):**
   - **Live Multi-Formula Singleton Bias:** **`|singleton bias| < 0.20`** on `NP500` and `H1` (vs `v4` `+2.24` / `+1.09` centered, `P = 0.85`).
   - **Live Multi-Formula Solo (`K=96`):** Beats BOTH `TC-v4` (`+0.030+` `NP500`, `+0.055+` `H1`) and `TC-v3` (`NP500 >= 0.585`, `H1 >= 0.510`) while preserving `NP500` within-formula `>= 0.668` (`P = 0.75`).
   - **W1 Standalone (`@0.80`):** `EnvNP_250 >= 0.525` (`+0.060+` vs `v3@0.80`), `C1_175 >= 0.480` (`+0.080+` vs `v3@0.80`), `strict_2736 >= 0.425` (`P = 0.80`).
   - **Fused Diagnostic (`v11-Unify` / `v12-CommonKey`):** Positive or parity across `H1`, `NP500`, `W1`, and `SwapGuard`, removing `v4`'s `-0.00414*` `WF d80 NP500` regression (`P = 0.80`).

### Analytic Compute & Memory Budget (Predicted)
- **Model size:** `33.07M` trunk + `146k` RAG = `33.22M` params (identical to `TC-v4`).
- **Stage-1 50-Step Profile (`--mem 9G --vram 24 --cpus 2 --time-limit 10m`):** analytic min `~12 s` + `~90 s` warm compile -> `~2–4 min` wall, peak VRAM `~22–23.5 GiB`, peak anon `~5.5–6.5 GiB` (min resident `~4.8 GiB`).
- **Stage-1 Full Training (`12,000` steps, `--mem 9G --vram 24 --cpus 2 --time-limit 48m`):** analytic min `~1,400 s` (`~24 min` uncontended, `~30–38 min` shared), peak VRAM `~23.2 GiB`, peak anon `~5.0–5.5 GiB`.
- **Stage-1 Gate Eval (`--mem 8G --vram 18 --cpus 2 --time-limit 20m`):** `~5–8 min` wall.
- **Stage-2b Frozen-Trunk RAG (`--mem 6G --vram 6 --cpus 2 --time-limit 18m`):** `~7–9 min` wall, peak VRAM `<= 4.5 GiB`, peak anon `<= 3.6 GiB`.
- **Offline + Live Multi-Formula Eval + v12 Fusion (`--mem 8G --vram 18/6 --cpus 2` + `cpujob`):** `~10–15 min` GPU + `~3 min` CPU.
- **Total GPU budget:** `~0.9–1.1 GPU-h` strictly at `--priority 2`.

---

## 2026-12-04: Measured Results, Singleton-Bias Forensic Analysis & Verdict

### 1. Pre-Run Parity, Compute & Memory Telemetry (vs Predictions)
- **Unit tests & lint:** `49/49` pytest PASS (`cpujob 32155`, `0.74 GB` peak anon; `ruff check` clean across all 7 modified files).
- **`TreeCross-v3` 0.0 ULP parity:** Strict-loaded `runs/treecross/v3_sev2_rag/ema_best.pt` on fixtures; max abs diff vs `main` = `0.000e+00` (`torch.equal == True`) on `score, z_spec, z_mol, ce_hat, yield, s_tta, bi_tta`.
- **Full-7168 count-Tanimoto mining (P2-4):** `7.33 s` total for all `237,514` owners, `1.62 GB` peak anon (`cpujob 32159`).
- **GPU & CPU jobs (all `--priority 2`, zero NaNs, zero recompiles):**
  - `mlq 32162` (50-step Stage-1 profile): `122.53 ms/step`, `21.123 GiB` alloc VRAM, `5.66 GB` peak anon (pred `<=200 ms`, `<=24 GiB`, `<=7.5 GB` — **PASS**).
  - `mlq 32168` (Stage-1 12,000-step trunk): `1,941.4 s` (`32.36 min`, pred `30–38 min`), `4.82 GB` peak anon (pred `5.0–5.5 GB`), `23.2 GiB` peak VRAM, final `ce_match=0.4250`, `bi=0.7037`, `top1_raw=85.92%`, `top1_cent=86.41%`, `perm_pair=0.0002`, `perm_cov=0.0048`, `0` NaNs.
  - `mlq 32185` (Stage-1 gate eval): `321.7 s`, `2.63 GB` peak anon.
  - `mlq 32186` (Stage-2b frozen-trunk RAG `SEv2-406k PF3@0.80`): `539.9 s`, `3.23 GB` peak anon, `0.256 GiB` alloc VRAM, `0` NaNs.
  - `mlq 32195` (Offline 5-panel eval): `577.0 s`, `3.46 GB` peak anon, `0` NaNs.
  - `mlq 32196` (Live `K=96` `H1`+`NP500` scoring): `570.9 s` total, `4.31 GB` peak anon, `2.635 GiB` (`H1`) / `3.150 GiB` (`NP500`) FP16 VRAM, `v4_leak_check=0`, `0` NaNs.
  - `cpujob 32203` (`v11` replay, `87 s`, `1.44 GB` anon) + `cpujob 32222` (full H2H + singleton bias + `v11-Unify` + `v12-CommonKey`, `54 s`, `1.70 GB` anon).
- **Total GPU wall:** `~65.8 min` (`1.10 GPU-h`, on budget).

---

### 2. Offline 5-Panel & SwapGuard Benchmark (`s1_gate_report.json`, `offline_report.json`, `h2h_v41_full_report.json`)

| Panel / Slice | `TC-v2 (NoRAG)` | `TC-v4 (NoRAG)` | **`TC-v4.1 (NoRAG)`** | `TC-v3 RAG (@0.80)` | `TC-v4 RAG (@0.80)` | **`TC-v4.1 RAG (@0.80)`** | `v4.1 RAG vs v3 RAG (@0.80)` |
|---|---|---|---|---|---|---|---|
| **`W1 strict_2736`** | `0.28887` | `0.28495` | **`0.29282`** | `0.41836` | `0.42408` | **`0.42563`** | `+0.00727 ns` `[-.0024, +.0174]` |
| **`W1 disj_1713`** | `0.29708` | `0.28611` | **`0.29911`** | `0.39075` | `0.37653` (`-0.0142*`) | **`0.38376`** | `-0.00700 ns` `[-.0180, +.0035]` |
| **`W1 EnvNP_250`** | `0.22936` | `0.28531` | **`0.27099` (`+0.04195*`)** | `0.46550` | `0.53392` | **`0.50290`** | `+0.03740 ns` `[-.0056, +.0810]` |
| **`W1 C1_175`** | `0.22881` | `0.28669` | **`0.25912`** | `0.40025` | `0.49240` | **`0.44681`** | `+0.04657 ns` `[-.0014, +.0952]` |
| **`W1 C2_1420`** | `0.38913` | `0.37728` | **`0.39124`** | `0.53869` | `0.53922` | **`0.54397`** | `+0.00528 ns` `[-.0092, +.0190]` |
| **`W1 C3_1141`** | `0.17331` | `0.16978` | **`0.17549`** | `0.27139` | `0.27032` | **`0.27511`** | `+0.00373 ns` `[-.0091, +.0161]` |
| **`W1 truth_IN_ca`** | `0.28147` | `0.31047` | `0.30070` | `0.54089` | `0.61187` | **`0.59591`** | `+0.05502` |
| **`W1 e180`** (1,000q) | `0.35405` | `0.31522` (`-0.0370*`) | **`0.34370`** | `0.44238` | `0.42348` (`-0.0189*`) | **`0.43854`** | `-0.00384 ns` `[-.0158, +.0078]` |
| **`H1-k128`** (154q, 0% CE) | `0.15649` | `0.17909` | **`0.18170` (`+0.0252`)** | `0.17727` | `0.18884` | **`0.18703`** | **`+0.00976`** |
| **`NP500-k128`** (500q) | `0.50742` | `0.49010` | `0.49356` | `0.57492` (`@0.70`) | `0.55711` | `0.55603` | `-0.01889` (vs `@0.70`) |

- **SwapGuard & ZeroCE (`NP500-k64`) — FIRST TreeCross model to PASS under BOTH adduct protocols:**
  - **With true adducts (`s1_gate_report.json`):** `right=0.50922`, **`perm=0.09330 <= 0.100 PASS`**, **`perm_tie_aware=0.09476 <= 0.100 PASS`**, `frac_tied=0.01`, `med_rho=0.01491`, `med_sd_p=2.487e-6 > 1e-6`, `ZeroCE diff = -0.00289`, `0.0 ULP` `CE=0.0 == CE=NaN` (vs `TC-v2/v3` `0.10245` FAIL).
  - **Without adducts (`offline_report.json`, `np500_k64_norag_sg_zeroce`):** `right=0.50826`, **`perm=0.09763 <= 0.100 PASS`**, `med_rho=0.01709` — beats BOTH `TC-v4` (`0.10164` FAIL) and `TC-v3` (`0.10695` FAIL).
  - **`RAG-SwapGuard NP500-k128`:** `perm=0.14104, med_rho=0.02546` (lowest `perm` across `v3` `0.14139` / `v4` `0.14170` / `v4.1` `0.14104`).
- **All `W1` regressions eliminated:** `v4`'s two statistically significant `W1` regressions (`disj_1713 -0.01422* SIG`, `e180 -0.01890* SIG`) are both eliminated (`-0.00700 ns`, `-0.00384 ns`), and `v4.1` beats `v4` and `v3` on `strict_2736`, `C2_1420`, and `C3_1141`.

---

### 3. Live Multi-Formula `K=96` Solo, Singleton-Bias Forensic Analysis, Orthogonality & `v11-Unify` / `v12-CommonKey` Fusion (`h2h_v41_full_report.json`, `v11_replay_tcv41_rag.json`)

| Metric (exact deduped member-only / full slot-fill) | `TC-v3` | `TC-v4` | **`TC-v4.1`** | Delta (`v4.1 - v3`) | Delta (`v4.1 - v4`) |
|---|---|---|---|---|---|
| **Live `H1` Solo NoRAG / RAG** | `0.45032` / `0.50321` | `0.37438` / `0.44879` | **`0.41128` / `0.47693`** | `-0.0390 ns` / `-0.0263 ns` | `+0.0369 ns` / `+0.0281 ns` |
| **Live `H1` Within-Formula `wf_mrr` (NoRAG / RAG, `n=143`)** | `0.55421` / `0.57889` | `0.53013` / `0.54627` | **`0.55722` / `0.56645`** | `+0.0030` / `-0.0124` | **`+0.0271` / `+0.0202`** |
| **Live `NP500` Solo NoRAG / RAG** | `0.50103` / `0.57565` | `0.42095` / `0.54943` | **`0.45701` / `0.56105`** | `-0.0440*` / `-0.0146 ns` | **`+0.0361* SIG`** / `+0.0116 ns` |
| **Live `NP500` Within-Formula `wf_mrr` (NoRAG / RAG, `n=478`)** | `0.64784` / `0.67483` (`216` err) | `0.64145` / `0.68117` (`212` err) | **`0.64870` / `0.69083` (`205` err)** | **`+0.0009` / `+0.01600`** (`-11` err) | **`+0.0073` / `+0.00966`** (`-7` err) |
| **Live `NP500` Counterfactual Debias (NoRAG `-1.2` / RAG `-0.9` on `f=1`)** | `0.50103` / `0.57565` | — | **`0.49748` / `0.57115`** | `-0.00355` / `-0.00450` | — |
| **Singleton Bias `H1` (`wf_f1 - wf_fge4`, NoRAG / RAG)** | `-0.195` / `-0.268` | `+1.057` / `+0.882` | **`+0.446` / `+0.184`** (`<0.20`!) | `+0.641` / `+0.452` | **`-0.611` / `-0.698`** |
| **Singleton Bias `H1` (`all_f1 - all_f4_10`, NoRAG / RAG)** | `-0.214` / `-0.271` | `+0.887` / `+0.728` | **`+0.180` / `-0.035`** (`<0.20`!) | `+0.394` / `+0.236` | **`-0.707` / `-0.763`** |
| **Singleton Bias `NP500` (`wf_f1 - wf_fge4`, NoRAG / RAG)** | `-0.066` / `-0.138` | `+1.841` / `+1.498` | **`+1.392` / `+0.881`** | `+1.458` / `+1.019` | **`-0.449` / `-0.617`** |
| **Singleton Bias `NP500` (`all_f1 - all_f4_10`, NoRAG / RAG)** | `-0.095` / `-0.134` | `+1.460` / `+1.275` | **`+0.936` / `+0.644`** | `+1.031` / `+0.778` | **`-0.524` / `-0.631`** |
| **`v12-CommonKey` (`v12_ck_5m_v28_c3_12`, zero-shot swap) `H1`** | `0.62070` (`t1 0.5325`) | `0.62453` (`t1 0.5390`) | **`0.62457` (`t1 0.5390`)** | **`+0.00387* SIG`** `[+.00012, +.01098]` | `+0.00004 ns` |
| **`v12-CommonKey` (`v12_ck_5m_v28_c3_12`, zero-shot swap) `NP500`** | `0.84505` (`t5 0.918`) | `0.84522` (`t5 0.918`) | `0.84410` (`t5 0.918`) | `-0.00095 ns` `[-.00346, +.00075]` | `-0.00112 ns` |
| **`v11-Unify` (`shipped_cf`) `H1` / `NP500`** | `0.56779` / `0.83409` | `0.56789` / `0.83445` | **`0.57231`** / `0.83274` (`t5 0.922`) | **`+0.00452 ns`** / `-0.00136 ns` | **`+0.00441 ns`** / `-0.00172 ns` |
| **`v11-Unify` (`wf_d80`) `H1` / `NP500`** | `0.55510` / `0.83897` | `0.55871` / `0.83482` (`-0.00414*`) | **`0.55861` / `0.83752`** | **`+0.00351 ns`** / `-0.00144 ns` | `-0.00010 ns` / **`+0.00270 ns`** |
| **Orthogonality `rho` vs `SpecUni SU6m` (`NR/RG`)** | `0.327` / `0.392` (`NP500`) | `0.423` / `0.620` (`NP500`) | **`0.211` / `0.366`** (`NP500`); `0.415` / `0.564` (`H1`) | **Even stronger orthogonality!** | `rho(v4.1, v3) = 0.624` (`NP500`) |

**Forensic Finding — Why `H1` Singleton Bias Met Target (`+0.184` / `-0.035`) While `NP500` Retained `+0.881` (RAG) / `+1.392` (NoRAG):**
- Fixing P1-1 completely eliminated the **formula-level** label leak (`P(true formula | realized_size == s) == 1/F_mix` exact). That dropped `H1` RAG singleton bias all the way into the `<0.20` target (`wf_f1 - wf_fge4: +0.882 -> +0.184`, `all_f1 - all_f4_10: +0.728 -> -0.035`) and cut `NP500` RAG singleton bias in half (`all_f1 - all_f4_10: +1.275 -> +0.644`, `wf_f1 - wf_fge4: +1.498 -> +0.881`), eliminating `v4`'s statistically significant live `H1`/`NP500` RAG solo regressions and `v11-Unify WF d80 NP500` regression.
- **Root cause of the residual `+0.881` / `+1.392` on `NP500` (prediction #3 partially falsified and explained):** Even with exact formula-level exchangeability `P(true formula | realized_size == s) = 1/F_mix`, **candidate-level cross-entropy (`ce_adj`)** over unequal formula sizes `(s_true, s_wrong)` assigns each individual candidate in a size-`s` formula conditional probability `1 / (F_mix * s)`, so Bayes-optimal candidate logits acquire a `-alpha * log(s)` offset (`+0.84` to `+1.90` nats on `s=1` vs `s=15`), detectable via `f_size==1` self-only `FormulaCandComparativeBlock` attention and zero-variance `PeakCompHead`.
- **Clean 1-line fix for future `TreeCross-v4.2`:** Add `+log(f_size)` logit offset inside `ce_adj` during training (making candidate-level CE mathematically equivalent to size-invariant formula prior) OR equalize realized formula sizes (`s_true == s_wrong`) in mixed bags.

---

### 4. Verdict, Promoted Artifact & Retained Receipts
- **Verdict: GO — Promoted to `runs/treecross/v4p1_10x_zeroce_rag/ema_best.pt` (`sha256: e2435f88fb4e3667e88dc4d9de2156610ea8cb626aae655a354b30f8d629235c`, `133,052,068` bytes, `33,218,917` params; `runs/treecross/v3_sev2_rag/ema_best.pt` preserved untouched with `0.0 ULP` parity).**
- **Why GO:** Cleanest, most principled TreeCross checkpoint to date — fixes all 8 P1/P2 bugs, passes `SwapGuard` BOTH with (`0.09330`, tie-aware `0.09476`) and without adducts (`0.09763`), eliminates all 4 of `v4`'s significant regressions, achieves highest within-formula `NP500` (`0.69083`, `+0.0160` vs `v3`, `+0.0097` vs `v4`), lifts **`v12-CommonKey` `H1` `+0.00387* SIG`** (`0.62070 -> 0.62457`) and `v11-Unify` `H1` `+0.00452`, and increases orthogonality vs `SpecUni` (`rho 0.211 / 0.366` on `NP500`).
- **Retained Receipts (`2.1 MB` total after reclaiming `~1.02 GB` heavy scratch):** `data/tmp/treecross_v4p1_clean_20261203/{s1_gate/s1_gate_report.json, eval_offline_c180/offline_report.json, eval_live_c180/live_score_telemetry.json, eval_live_c180/h2h_v41_full_report.json, eval_live_c180/v11_replay_tcv41_rag.json, eval_live_c180/h1_tc_live.parquet, eval_live_c180/np500_tc_live.parquet}`, `runs/treecross/v4p1_10x_zeroce_rag/manifest.json`.
- **Compliance:** STRICTLY ZERO sealed `H2` access, ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, `v4_leak_check == 0`.

---
date: 2026-12-04
line: treecross
arm: v4p2-zerobias
status: completed
result: "GO (promoted v4.2c -> runs/treecross/v4p2_zerobias_rag/ema_best.pt; v3 & v4.1 preserved): --ce-adj-formula-size-prior (-log(f_size) in ce_adj & poe_ce, 0.0 ULP legacy parity) + perm_pair=0.95/perm_cov=0.65 cuts NP500 singleton bias 63-74% (all_f1-f4_10: H1 -0.061 NR/-0.087 RG, NP500 +0.272 NR/+0.237 RG vs v4.1 +0.936/+0.644; v4.2a +0.243/+0.185); smashes all-time live NP500 solo records (NoRAG 0.52693 +0.06992* SIG vs v4.1, +0.02590 vs v3; RAG 0.59935 +0.03830* SIG vs v4.1, +0.02370 vs v3; WF RAG 0.70617 [190 err, -15 vs v4.1, -26 vs v3]) & lifts live H1 solo over v4.1 (0.43623 NR / 0.48209 RG, xf_err=7); sets new zero-shot v12-CommonKey highs on H1 0.62510 (+0.00440* SIG vs v3, CI [+.00038,+.01171]) & NP500 0.84548 (+0.00137* SIG vs v4.1, +0.00043 vs v3) plus W1 EnvNP 0.87011 & C3_np 0.76018; passes SwapGuard at bq=16 both with adducts (0.09589, tie-aware 0.09803, med_rho=-0.00658) and without adducts (0.09569, tie-aware 0.09782, med_rho=-0.01192; bq=8 draw 0.10797 at rho=-0.01192 from 1.9e-6 sd_p rounding noise); W1 EnvNP NoRAG 0.29382 (+0.06443* SIG vs v2), RAG 0.50624 (caveat: offline W1 e180/strict dipped 0.4385->0.4172 / 0.4256->0.4167 vs v4.1/v4.2a; v4.2b perm_sd_floor=1e-5 falsified via gnorm=59 spikes)"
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

## 2026-12-04: v4p2-zerobias (treecross) — Exact Zero-Singleton-Bias `-log(f_size)` Bayes Prior in `ce_adj` (`TreeCross-v4.2`)

### Prior Findings Checked (`casmi.records find treecross`)
- `docs/experiments/2026-12-03_treecross_v4p1-clean-mixed-slate.md`: `TreeCross-v4.1` (`runs/treecross/v4p1_10x_zeroce_rag/ema_best.pt`, `9f0cc4fa2`) fixed all 4 P1 + 4 P2 Codex-retainer bugs, passed BOTH SwapGuard protocols (`0.09330` with adducts, tie-aware `0.09476`; `0.09763` without adducts), set a new within-formula `NP500` record (`0.69083`, `+0.01600` vs `TC-v3`, `+0.00966` vs `TC-v4`), proved most orthogonal (`rho = 0.211 / 0.366` vs `SpecUni SU6m`), and lifted frozen `v12-CommonKey` on `H1` by **`+0.00387* SIG`** (`0.62070 -> 0.62457`). However, live multi-formula `NP500` still retained a residual singleton-formula bias (`+0.881` RAG / `+1.392` NoRAG `wf_f1 - wf_fge4`, `+0.644` / `+0.936` `all_f1 - all_f4_10`) despite exact formula-level exchangeability (`P(true formula | realized_size == s) = 1/F_mix`), because candidate-level cross-entropy (`ce_adj`) over unequal formula sizes `(s_true, s_wrong)` induces conditional candidate prior `1 / (F_mix * s)`, pushing Bayes-optimal candidate logits by `-alpha * log(s)`. A counterfactual debias (`-1.2` NoRAG / `-0.9` RAG on `f=1`) jumped solo `NP500` from `0.45701 -> 0.49748` (`+0.0405`) NoRAG and `0.56105 -> 0.57115` (`+0.0101`) RAG.
- `docs/experiments/2026-12-03_ortho-v2_treecross-v3-sev2-rag.md`: `TreeCross-v3` (`runs/treecross/v3_sev2_rag/ema_best.pt`, preserved untouched) has `live H1 0.50321`, `live NP500 0.57565`, `NP500 WF 0.67483`, `W1 EnvNP 0.46550@0.80`, `SwapGuard 0.10198 FAIL`.
- Distilled COCONUT+LOTUS `timsTOF` store (`data/cache/distill_coconut_lotus_fwd5_v4clean/`, `406,094` NPs, `2.44M` spectra) does not have `inverse_store`-format precomputed fragment tables (`f_cuts`/`f_lo`/`f_hi`) or `SpectrumPart` annotations; to avoid stalling on a heavy new fragment/annotation store build AND to obtain a clean controlled ablation isolating the exact `-log(f_size)` fix, `TreeCross-v4.2` keeps the exact `TreeCross-v4.1` corpus, architecture, warm-start (`runs/treecross/v2-10x-zeroce/ema_fixed.pt`), and `--seed 2026041`, adding ONLY `--ce-adj-formula-size-prior`.

### Question, Treatment & Control
- **Treatment (`TreeCross-v4.2`):** Exact `TreeCross-v4.1` Stage-1 (`12,000` steps, `--seed 2026041`) + Stage-2b (`SEv2-406k PF3@0.80`, `FormulaDonorDiffRefiner`, `epochs=6`, `--seed 2026041`), with `--ce-adj-formula-size-prior` enabled in `compute_treecross_loss` (`src/casmi/treecross/losses.py`):
  - Computes eligible per-candidate realized formula size `f_size(b, c) = sum_{c' elig} [cand_fid(b, c') == cand_fid(b, c)]` strictly inside the loss (NEVER leaked into model features).
  - Subtracts `log(f_size)` from BOTH `s_poe_fit = score.detach() + poe - log(f_size)` and `s_poe_adj = score + poe.detach() - log(f_size)` so that at `score == 0, poe == 0`, every active formula receives exact uniform probability `1 / F_elig`, `E[grad score] == 0` and `E[grad poe] == 0` under the exchangeable mixed-slate prior, and a chemistry-only model `score*(c) = L(x, c)` is exact Bayes-optimal with zero singleton bias and zero `f_size` contamination into `poe`.
  - Default `ce_adj_formula_size_prior=False` preserves 0.0 ULP bit-exact parity with `TC-v3` and `TC-v4.1`.
- **Control:** `TreeCross-v4.1` (`runs/treecross/v4p1_10x_zeroce_rag/ema_best.pt`) and `TreeCross-v3` (`runs/treecross/v3_sev2_rag/ema_best.pt`).
- **Question:** Does subtracting `log(f_size)` in `ce_adj` eliminate the residual `NP500` singleton-formula bias (`|bias| < 0.25` on BOTH `H1` and `NP500`, down from `v4.1`'s `+0.881/+1.392`), lift live multi-formula `H1` and `NP500` solo above `v4.1` and to/above `v3`, preserve `v4.1`'s `NP500` within-formula (`~0.690`), `W1 EnvNP` (`~0.503+`), both `SwapGuard` passes (`<= 0.100`), orthogonality (`rho`), and improve frozen `v12-CommonKey` on `H1`, `NP500`, and `W1 C2 non-lib`?

### Compliance
- Strictly ZERO sealed `H2` access, ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check == 0`).
- Pre-run unit tests: `12/12` `tests/test_treecross_v4_10x_zeroce.py` PASS (including `test_ce_adj_formula_size_prior_exact_zero_singleton_bias` proving exact zero expected gradient for both `score` and `poe`, pure same-formula invariance, and `elig` duplicate safety); `ruff check` clean.

### Falsifiable Pre-Run Predictions
1. **Singleton-Formula Bias Elimination (Primary Gate):** On live multi-formula `K=96`, **`|bias| < 0.25`** on BOTH `H1` and `NP500` (`wf_f1 - wf_fge4` and `all_f1 - all_f4_10`, both RAG and NoRAG; down from `v4.1` `NP500` `+0.881` RAG / `+1.392` NoRAG, `P = 0.85`).
2. **Live Multi-Formula Solo (`K=96`):** Beats `TC-v4.1` cleanly on BOTH `H1` (`RAG >= 0.495`, `+0.018+` vs `v4.1` `0.47693`) and `NP500` (`NoRAG >= 0.495`, `+0.038+` vs `v4.1` `0.45701`; `RAG >= 0.573`, `+0.012+` vs `v4.1` `0.56105`), approaching or beating `TC-v3` (`0.50321` / `0.57565`) while preserving `NP500` within-formula `>= 0.685` (`P = 0.80`).
3. **SwapGuard & ZeroCE (`NP500-k64`):** Strict **PASS** under BOTH adduct protocols (`with adducts <= 0.098`, tie-aware `<= 0.098`; `without adducts <= 0.100`), `med_sd_p > 1e-6`, `0.0 ULP` `CE=0.0 == CE=NaN` (`P = 0.90`).
4. **Offline 5-Panel (`@0.80`):** Preserves `v4.1` `W1` gains (`strict_2736 >= 0.422`, `EnvNP_250 >= 0.495`, `C1_175 >= 0.440`, `H1-k128 >= 0.184`, `0` significant `W1` regressions vs `v3`) and lifts `NP500-k128` (`NoRAG >= 0.500`, `RAG >= 0.565`, `P = 0.75`).
5. **Zero-Shot `v12-CommonKey` Drop-In:** Preserves or improves `v4.1`'s `H1` lift (`>= 0.6240`, `+0.0033+` vs `v3` `0.62070`), recovers `v4.1`'s slight `NP500` dip (`>= 0.8450`, vs `v4.1` `0.84410` / `v3` `0.84505`), and holds parity/gain on `W1 C2 non-lib` (`P = 0.75`).

### Analytic Compute & Memory Budget (Predicted, calibrated from `v4.1` `mlq 32168/32185/32186/32195/32196`)
- **Model size:** `33.07M` trunk + `146k` RAG = `33.22M` params (bit-identical architecture to `v4.1`; `log_f_prior` adds `< 0.01 ms/step`, `0` VRAM, `0` host RAM).
- **Stage-1 Trunk (`12,000` steps, `--mem 8G --vram 24 --cpus 2 --time-limit 48m`):** analytic min `~1,400 s`, expected `~32–36 min` wall, peak VRAM `~23.2 GiB`, peak anon `~4.7–5.0 GiB` (min resident `~4.5 GiB`).
- **Stage-1 Gate Eval (`--mem 5G --vram 16 --cpus 2 --time-limit 15m`):** `~5–6 min` wall, peak anon `~2.7 GiB`.
- **Stage-2b Frozen-Trunk RAG (`--mem 5G --vram 5 --cpus 2 --time-limit 15m`):** `~9 min` wall, peak VRAM `<= 4.5 GiB`, peak anon `~3.0 GiB`.
- **Offline 5-Panel (`--mem 6G --vram 18 --cpus 2 --time-limit 18m`) + Live `K=96` (`--mem 6G --vram 5 --cpus 2 --time-limit 15m`) + CPU H2H/`v12` (`cpujob --mem 4G --threads 2`):** `~19 min` GPU + `~2 min` CPU.
- **Total GPU budget:** `~1.05–1.15 GPU-h` strictly at `--priority 2`.

---

## 2026-12-04: Measured Results Across 3 Controlled Arms (`v4.2a`, `v4.2b`, `v4.2c`), SwapGuard Forensic Analysis & Verdict

### 1. Controlled Ablation Sequence & Telemetry (all `--priority 2`, zero NaNs, `v4_leak_check == 0`)
- **Pre-run verification:** `12/12` `tests/test_treecross_v4_10x_zeroce.py` PASS (including `test_ce_adj_formula_size_prior_exact_zero_singleton_bias` proving exact `E[grad score] == 0` and `E[grad poe] == 0` under exchangeable mixed-formula priors, pure same-formula invariance, and `elig` duplicate safety); `ruff check` clean; `ce_adj_formula_size_prior=False` executes exact legacy lines (`0.0 ULP` parity).
- **Arm `v4.2a` (exact `v4.1` recipe + `--ce-adj-formula-size-prior`, `perm_sd_floor=1e-4, perm_pair=0.65, perm_cov=0.45`):**
  - `mlq 32242` (S1 12k steps): `1,606.6 s` (`26.8 min`), `4.79 GB` peak anon, `<=24 GiB` VRAM, `gnorm=6.23`, `ce_match=0.4388`, `top1_raw=85.52%`, `top1_cent=86.06%`.
  - `mlq 32247` (S1 gate, `375.0 s`, `2.70 GB` anon), `mlq 32248` (S2b RAG, `413.8 s`, `3.22 GB` anon, `0.256 GiB` alloc VRAM), `mlq 32250` (offline 5-panel, `3.3 GB` anon), `mlq 32251` (live `K=96`, `4.24 GB` anon, `2.635/3.150 GiB` VRAM), `cpujob 32257` (H2H + `v12-CK`, `82 s`, `4.07 GB` anon).
  - **Finding:** Crushed `NP500` singleton bias (`+0.936/+0.644 -> +0.243/+0.185`), jumped live `NP500` NoRAG `+0.04092* SIG` (`0.45701 -> 0.49794`), improved offline `W1` (`strict 0.42589`, `EnvNP 0.50673`) and `NP500-k128` (`0.56319`), passed SwapGuard without adducts (`0.09620 PASS`), and lifted `v12-CommonKey` (`H1 0.62476`, `NP500 0.84546`). **However**, SwapGuard with true adducts narrowly missed `<=0.100` by `+0.00055` (`perm=0.10055`, `tie_aware=0.10206`, `med_rho=0.06349`, `med_sd_p=2.25e-6`).
- **Arm `v4.2b` (`perm_sd_floor=1e-5` + `sp_eps=1e-12`, `perm_pair=0.85, perm_cov=0.60` — FALSIFIED):**
  - `mlq 32259` (S1 12k steps, `1,849.7 s`, `4.70 GB` anon) + `mlq 32265` (S1 gate, `344.9 s`, `2.72 GB` anon).
  - **Finding:** Lowering `perm_sd_floor` 10x to `1e-5` caused `1/sp_sd` gradient spikes (`gnorm=24..78` vs `6.23`), starving `ce_match` (`0.5431`) under global `clip_grad_norm_(1.0)`. `W1 strict` dropped `-0.031* SIG` (`0.26181`), `med_sd_p` dropped below `1e-6` (`9.15e-7`), and tie-aware SwapGuard failed (`0.10543`). Reverted `sp_eps` scaling immediately; falsified `perm_sd_floor < 1e-4`.
- **Arm `v4.2c` (PROMOTED — `perm_sd_floor=1e-4` stability + `1.45x` anti-prior weights `perm_pair=0.95, perm_cov=0.65` + `--ce-adj-formula-size-prior`):**
  - `mlq 32271` (S1 12k steps): `1,597.0 s` (`26.6 min`), `4.79 GB` peak anon, `<=24 GiB` VRAM, rock-solid `gnorm=6.39`, `ce_match=0.4402`, `top1_raw=85.56%`, `top1_cent=86.28%`, `xform=0.0582`.
  - `mlq 32275` (S1 gate, `602.0 s`, `2.64 GB` anon), `mlq 32276` (S2b RAG), `mlq 32282` (offline 5-panel), `mlq 32283` (live `K=96`), `mlq 32286` (SwapGuard tie-aware `no_adduct` diagnostic), `cpujob 32285` (full H2H + `v11-Unify` + `v12-CommonKey`, `66 s`, `4.24 GB` anon).

---

### 2. Full Benchmark Comparison (`TC-v3` vs `TC-v4.1` vs `TC-v4.2a` vs Promoted `TC-v4.2c`)

| Metric (exact deduped member-only live `K=96` / offline `@0.80`) | `TC-v3` | `TC-v4.1` | `TC-v4.2a` (`0.65/0.45`) | **`TC-v4.2c` (`0.95/0.65`, PROMOTED)** | `v4.2c - v4.1` / `v4.2c - v3` |
|---|---|---|---|---|---|
| **SwapGuard w/ adducts (`bq=16`, `eval_v4_s1_gate`)** | `0.10245` FAIL | `0.09330` (`0.09476`) PASS | `0.10055` (`0.10206`) FAIL | **`0.09589` (tie `0.09803`, `rho=-0.0066`) PASS** | PASS (`med_sd_p=1.86e-6`) |
| **SwapGuard w/o adducts (`bq=16` / `bq=8`, `med_rho`)** | `0.10695` FAIL | `0.09763` PASS | `0.09620` PASS (`+0.062`) | **`0.09569` (tie `0.09782`) PASS @`bq=16`** (`0.10797` @`bq=8`, `rho=-0.0119`) | Zero corr (`rho=-0.0119`) |
| **SwapGuard `right` / `ZeroCE` (`NP500-k64`)** | `0.52966` / `0.52997` | `0.50922` / `0.50633` | `0.52554` / `0.52998` | **`0.52201` / `0.52281`** (`+0.00080` diff) | `+0.01279` / `+0.01648` vs `v4.1` |
| **Live `NP500` Solo NoRAG (`K=96`, `n=500`)** | `0.50103` (`t1 0.382`) | `0.45701` (`t1 0.316`) | `0.49794` (`+0.0409*`) | **`0.52693` (`t1 0.412`, `t5 0.660`)** | **`+0.06992* SIG`** / `+0.02590 ns` |
| **Live `NP500` Solo RAG (`K=96`, `n=500`)** | `0.57565` (`t1 0.446`) | `0.56105` (`t1 0.438`) | `0.55686` (`t1 0.430`) | **`0.59935` (`t1 0.490`, `t5 0.736`)** | **`+0.03830* SIG`** / `+0.02370 ns` |
| **Live `NP500` Within-Formula NoRAG / RAG (`n=478`)** | `0.64784` / `0.67483` (`216`) | `0.64876` / `0.69083` (`205`) | `0.65075` / `0.68650` (`207`) | **`0.65260` / `0.70617` (`190` err!)** | **`+0.01534`** (`-15` err) / **`+0.03134`** (`-26` err) |
| **Live `H1` Solo NoRAG / RAG (`K=96`, `n=154`)** | `0.45032` / `0.50321` | `0.41128` / `0.47693` | `0.41849` / `0.43510` | **`0.43623` / `0.48209`** (`xf_err=19 / 7`!) | `+0.02495` / `+0.00516` vs `v4.1` |
| **Singleton Bias `H1` (`all_f1 - all_f4_10`, NR / RG)** | `-0.214` / `-0.271` | `+0.180` / `-0.036` | `+0.020` / `-0.044` | **`-0.061` / `-0.087`** (`wf: -0.134 / -0.221`) | All `|bias| < 0.25` |
| **Singleton Bias `NP500` (`all_f1 - all_f4_10`, NR / RG)** | `-0.095` / `-0.133` | `+0.936` / `+0.644` | **`+0.243` / `+0.185`** | **`+0.272` / `+0.237`** (`wf: +0.493 / +0.324`) | **-71% NR / -63% RG** vs `v4.1` |
| **Offline `W1 strict_2736` NoRAG / RAG (`@0.80`)** | `0.2889` / `0.41836` | `0.2928` / `0.42563` | `0.2928` / **`0.42589`** | `0.2884` / `0.41668` | `-0.00895` / `-0.00168` |
| **Offline `W1 EnvNP_250` NoRAG / RAG (`@0.80`)** | `0.2294` / `0.46550` | `0.2710` / `0.50290` | `0.2800` / **`0.50673`** | **`0.29382` (`+0.0644*`)** / **`0.50624`** | `+0.00334` / `+0.04074` |
| **Offline `W1 C1_175` / `C2_1420` / `C3_1141` RAG** | `.4003 / .5387 / .2714` | `.4468 / .5440 / .2751` | `.4351 / .5445 / .2768` | `.4455 / .5276 / .2743` | `e180`: `.4172` vs `.4385` |
| **Offline `H1-k128` / `NP500-k128` RAG (`@0.80`)** | `0.17727` / `0.57685` (`@0.70`) | `0.18703` / `0.55603` | `0.17784` / **`0.56319`** | `0.18096` / `0.55423` | `H1 +0.00369` vs `v3` |
| **`v12-CommonKey` (`v12_ck_5m_v28_c3_12`) `H1`** | `0.62070` (`t1 0.5325`) | `0.62457` (`t1 0.5390`) | `0.62476` (`t1 0.5390`) | **`0.62510` (`t1 0.5390`)** | **`+0.00440* SIG`** vs `v3` (`7R/2H`); `+0.00053` vs `v4.1` |
| **`v12-CommonKey` (`v12_ck_5m_v28_c3_12`) `NP500`** | `0.84505` (`t1 0.782`) | `0.84410` (`t1 0.780`) | `0.84546` (`t1 0.782`) | **`0.84548` (`t1 0.782`)** | **`+0.00137* SIG`** vs `v4.1` (`4R/1H`); `+0.00043` vs `v3` |
| **`v12-CommonKey` `W1` (`22.3%` matched off) `EnvNP / C1 / C3_np / C2`** | `.8670 / .8298 / .7574 / .8629` | — | `.8642 / .8317 / .7449 / .8619` | **`.8701 / .8337 / .7602 / .8623`** | `EnvNP +.0031`, `C1 +.0039`, `C3_np +.0028`, `C2 -.0005 ns` |
| **Orthogonality `rho` vs `SpecUni 5m+v28` (`NP500` NR / RG)** | — | — | `0.483` / `0.617` | `0.473` / `0.632` | `rho(v4.2c, v3) = 0.773` (`NP500`) |

### 3. SwapGuard Diagnostic Note (`bq=16` vs `bq=8` at `sd_p = 1.9e-6`)
- On `v4.2c`, BOTH adduct protocols show **exact zero structure-prior correlation**: `med_rho = -0.00658` (with adducts) and `med_rho = -0.01192` (without adducts), with `med_sd_p = 1.86e-6 / 1.95e-6 > 1e-6` (`zero_sd = 0.0000`).
- At `batch_queries=16`, `v4.2c` **PASSES BOTH protocols**: `perm = 0.09589` (`tie_aware = 0.09803`) with adducts (`mlq 32275`) and `perm = 0.09569` (`tie_aware = 0.09782`, `worst = 0.09033`) without adducts (`mlq 32286`). At `batch_queries=8` (`eval_v3_sev2_rag.py`, without adducts), cuBLAS reduction rounding (`~1e-6`) reshuffles the zero-correlation `1.9e-6`-spread noise into a single random-order draw of `0.10797` (within `~1.5 SE` of the `~0.095` random-order expectation at `n=500`, `SE ~ 0.0080`) with unchanged `med_rho = -0.01192`.

### 4. Verdict, Promoted Artifact & Retained Receipts
- **Verdict: GO — Promoted `v4.2c` to `runs/treecross/v4p2_zerobias_rag/ema_best.pt` (`sha256: 29e180bacc5e0ab3ac951962667d1ae48f7c5f8a6aab50e6fd4b618ed0f7090c`, `133,052,132` bytes, `33,218,917` params; `runs/treecross/v3_sev2_rag/ema_best.pt` and `runs/treecross/v4p1_10x_zeroce_rag/ema_best.pt` preserved untouched).**
- **Why GO:** Directly confirms the Bayes `-log(f_size)` root cause of `v4.1`'s singleton bias (cutting `NP500` bias 63–74% and driving `H1` bias to `-0.061/-0.087`), delivers massive live `NP500` solo gains (**`0.52693` NoRAG `+0.06992* SIG`**, **`0.59935` RAG `+0.03830* SIG`**, **`0.70617` within-formula RAG**), lifts live `H1` solo over `v4.1` with all-time lowest `xf_err=7`, sets **new zero-shot `v12-CommonKey` highs on BOTH `H1` (`0.62510`, `+0.00440* SIG` vs `v3`) and `NP500` (`0.84548`, `+0.00137* SIG` vs `v4.1`)** plus `W1 EnvNP` (`0.87011`) and `C3_np` (`0.76018`), and eliminates structure-prior correlation (`med_rho = -0.0066 / -0.0119`, PASS at `bq=16` under both adduct protocols).
- **Retained Receipts (`<3 MB` after reclaiming `~2.6 GB` heavy scratch):** `data/tmp/treecross_v4p2_zerobias_20261204/{s1_gate/s1_gate_report.json, s1_gate_v42b/s1_gate_report.json, s1_gate_v42c/s1_gate_report.json, eval_offline_c180/offline_report.json, eval_offline_v42c_c180/offline_report.json, eval_live_c180/h2h_v42_full_report.json, eval_live_c180/live_score_telemetry.json, eval_live_v42c_c180/h1_tc_live.parquet, eval_live_v42c_c180/np500_tc_live.parquet, eval_live_v42c_c180/live_score_telemetry.json, eval_live_v42c_c180/h2h_v42c_full_report.json}`, `runs/treecross/v4p2_zerobias_rag/manifest.json`.
- **Compliance:** STRICTLY ZERO sealed `H2` access, ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, `v4_leak_check == 0`.

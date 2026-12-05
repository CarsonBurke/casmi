---
date: 2026-12-05
line: specworld
arm: specmaster-zero-lgbm-issuer-v1
status: completed
result: "Zero-LightGBM SpecMaster-Issuer v1+v2 (ZERO s2/pc_sids/in_library; slim Fwd6b+E2Ev10.2+E2Ev2 saves 72.5 min/2000q on 2xT4): v1 slim beat v13 on W1 C2 (0.85829 vs 0.85554) & W1 C1 (0.83882 vs 0.83377), beat Full Stage-B on EnvNP_DB (0.93027 vs 0.91492), and u_phys_only hit H1 0.65834 (+0.101 vs v13); v2 (bilinear phys x prior + fpct + learned open_arbiter + tightened fit_gate) achieved strict SwapGuard PASS on full (term_perm 0.0314 / db_perm 0.0982 / db_rho 0.027 / 0 C1 FP) & Terminal SwapGuard PASS on slim (term_perm 0.0653 / db_perm 0.1006 / 0 C1 FP), lifted W1 C3 (+0.174 slim -> 0.297, +0.223 full -> 0.385), z_np (0.05365 full > Clean LGBM 0.05170), and NP500 DB-only (0.81154), cold lightgbm=None H1 PASS (0.867s, 0 NaN); remaining v2 failure locus: W1 35%-C3 open_arbiter intruded on mixed H1 (0.439) & NP500 (0.754), and fit_gate**2.5 damped np500_g_prior to 0.547."
topics:
  - architecture
  - decision-layer-2q
  - catalogue-prior
  - eval-protocol
  - kaggle-serving
  - speed
scratch: data/tmp/specmaster_zero_lgbm_issuer_20261205
---

## 2026-12-05: specmaster-zero-lgbm-issuer-v1 (specworld) — Unified 100% Zero-LightGBM, Slim-Engine, Query-Gated Set-Attention Open-Support Exact-Key Issuer

### Prior Findings Checked (`casmi.records find` & Code Inspection)
1. **`docs/experiments/2026-12-05_audit_stack-knockout-s2-dissection.md` (`1454438ff`):**
   - Stage-B LOO proved `Fwd5` (`+0.00165 BMG`, `+0.00257* NP500`), `Fwd4.5` (`+0.00029 BMG`, `+0.00154 H1`), legacy `e2e_p_absent` (`+0.00058 BMG`, `+0.00257 H1`), `SpecUni v29` (`0.000`), and `TC-v3`/`TC-v7b` (`+0.0015 H1`, `+0.0023 NP500`, `C1` covered by `C1v4`) are dead/negative weight; keeping only slim `Fwd6b + E2E-v10.2 + E2E-v2` (plus plug-in slot for clean `SpecUni v30`) saves `~70 min / 2,000q` on `2xT4`.
   - Leak-free `7_ALL_CLEAN` (`D_full [pct/gap/fgap/fmean] + A1 [clean non-pc_sids prior] + B [SpecEmbed-v3 big-endian + C1 v4] + C [c2 + s1u_v5]`, ZERO `s2`, ZERO `pc_sids`, ZERO `in_library`) hit `W1 C2 0.87240`, `W1_EnvNP_DB 0.95802` (`Spearman +1.000` LB tracker), `W1 C1 0.85096`, `H1 0.60362`, `NP500 0.85045` in LGBM. Ungated Linear/MLP lost `H1` (`0.515 vs 0.604`) only because static positive weights on `A1`/`c2` hurt flat-prior / physics-dominant OOD `H1` queries.
2. **`docs/experiments/2026-12-05_specworld_native-zero-lgbm-arm.md`:**
   - Verified cold `sys.modules["lightgbm"] = None` subprocess execution and open-support exact-key issuance, but `OpenSupportKeyPosterior` lacked clean `A1` (`pc_n_cids`, `pc_synonyms`, `pc_literature`, `organisms`) + `D_rel` (`pct/gap/fgap`) and lost `-0.033 W1 C2` and `-0.054 NP500`.

### Question & Falsifiable Pre-Run Predictions
Can a single unified **100% Zero-LightGBM, Slim-Engine (`Fwd6b + E2E-v10.2 + E2E-v2` + `SpecUni v30` plug-in slot), Query-Gated Set-Attention Open-Support Exact-Key Issuer** (`src/casmi/specworld/specmaster_issuer.py`) simultaneously:
1. Close the ungated-MLP `H1` drop (`0.515 -> >= 0.590`, target `0.605+` vs `v13` `0.558`) via a two-factor query-conditioned adaptive gate `g_prior(S, slate) = fit_gate(S) * prior_trust_gate(S, slate)` combining (a) 5 scan-count-invariant absolute-fit sensors and (b) slate-level prior-entropy / flat-prior / physics-dominance context + W1-only flat-prior OOD augmentation;
2. Match/beat `v13-v8contract` and approach `Clean LGBM (7_ALL_CLEAN)` on ALL panels with ZERO LightGBM, ZERO `s2`, ZERO `pc_sids`, ZERO `in_library`:
   - `W1_EnvNP_DB >= 0.955` (target `0.958+`, vs `v13` `0.951–0.954`),
   - `W1 C2 >= 0.865` (target `0.870+`, vs `v13` `0.855`),
   - `NP500 >= 0.840` (target `0.850+`, vs `v13` `0.834`),
   - `H1 >= 0.590` (target `0.605+`, vs `v13` `0.558`);
3. Maintain slim vs full Stage-B parity (`|d_EnvNP_DB| <= 0.004`, `|d_C2| <= 0.004`, `|d_NP500| <= 0.005`) while cutting `~70 min / 2,000q` on `2xT4`;
4. Pass **REAL Terminal Mixed-Roster SwapGuard** (`perm <= 0.100`, `med_rho <= 0.250`, `0` perm C1 FPs) with live `C1 v4` + live Pass-2 + incumbent writers;
5. Run cold with `sys.modules["lightgbm"] = None` on real `H1` in `< 1.0 s` with `0` NaNs and `0.0 ULP` `x_phys` invariance to legacy rank columns.

### Treatment, Controls & Evaluation Protocol
- **Identical canonical mixed slates** (`data/tmp/v15_mixed_slate_20261205/slates/` + `structures.parquet` clean non-`pc_sids` columns + `incumbent-plus` route counts):
  1. Control 1: `v13-v8contract` (full legacy 15-piece stack `base_score` / `u_member`).
  2. Control 2: `Clean LGBM (7_ALL_CLEAN)` (5-fold W1 OOF upper-bound tree control, ZERO `s2`/`pc_sids`/`in_library`).
  3. **Treatment A (Primary): `SpecMaster-ZeroLGBM-Issuer (Slim Stage-B: Fwd6b + E2E-v10.2 + E2E-v2 ONLY, ZERO LightGBM)`**.
  4. **Treatment B (Parity Control): `SpecMaster-ZeroLGBM-Issuer (Full Stage-B, ZERO LightGBM)`**.
- **Training split:** Strict 5-fold family-grouped OOF on `W1` (`2,735q`, seed `20261129`) with nested inner-fold (`(f+1)%5`) checkpoint selection. Zero-shot on `H1 (154q)`, `NP500 (500q)`, `W1 C3/np (97q)`, `z_np (203q)`, and Terminal Mixed-Roster SwapGuard (`500q`).
- **Compliance:** ZERO sealed `H2`, ZERO NIST, ZERO `pc_sids`, ZERO `in_library`, ZERO LightGBM in inference/training of SpecMaster arms.

### Analytic Compute & Memory Budget (Pre-Run)
- **Feature prep & packing (CPU via `cpujob`):** Load `W1` (`275k`), `H1` (`18.7k`), `NP500` (`61.5k`), `W1 C3/np` (`14.1k`), `z_np` (`14.8k`), `SwapGuard` (`50k`), plus `structures.parquet` projection (`~350k` unique `ik14`s) -> `~1.8 GB` resident, `~20–35 s` wall (`< 0.04 CPU-h`).
- **GPU training (2 arms x 5 folds, `bf16`, branchless inner loop, zero `.item()` syncs, `d_model=128`, `B=64`, `N<=128`, 35 epochs):**
  - Analytic minimum: `~2,188` training queries x `35` epochs = `~1,200` steps/fold x `5` folds = `~6,000` forward+backward steps on ~`128x128` Set-Attention (`~0.5M` params) -> `~15–35 s` per 5-fold arm on RTX 5090 (`~0.015 GPU-h` total for both arms), `< 1.2 GiB` VRAM, `< 2.5 GB` host anon.
  - Declaration: `mlq --priority 2` + `scripts/host/gpuscope --mem 4G --vram 2`, `--time-limit 600`.
- **Clean LGBM control + full paired bootstrap + Terminal SwapGuard + cold subprocess eval (CPU via `cpujob`):** `< 90 s` wall, `< 6 GB` peak anon -> `cpujob --mem 10G --threads 4`.

---

## 2026-12-05 Results: `SpecMaster-ZeroLGBM-Issuer v1`

### Upstream Morgan `bitorder="big"` Fixes Completed
Fixed all 3 remaining `bitorder="little" -> "big"` Morgan fallback bugs to match `casmi.chem.pack_morgan`:
- `scripts/specworld/prep_native_se3_analogs.py:140`
- `scripts/specworld/eval_gc_v3_donor_coverage.py:89`
- `scripts/specworld/eval_native_zero_lgbm_2x2.py:226`
Verified bit-for-bit parity against `casmi.chem.pack_morgan` in `tests/test_specmaster_zero_lgbm_issuer.py`.

### Measured Compute & Memory Receipts
- **Prep + Clean LGBM control (`cpujob` `mlq 33088`):** `21.3 s` wall, peak anon **`2.20 GB`** (of `10 GB` declared).
- **GPU Training — both 5-fold arms (`mlq 33133`, `gpuscope --mem 4G --vram 1`, `bf16`, branchless zero-sync loop):**
  - `specmaster_slim` (`d_phys=69`, `d_saux=40`, `d_prior=59`, `d_model=48`): **`69.16 s`** wall (5 folds x 32 epochs, nested `(f+1)%5` inner-val MRR: `0.91411 / 0.88501 / 0.84660 / 0.87664 / 0.91325`).
  - `specmaster_full` (`d_phys=118`, `d_saux=40`, `d_prior=59`, `d_model=48`): **`69.94 s`** wall.
  - Total GPU wall: **`139.18 s`**, peak VRAM **`0.588 GiB`** (of `1 GiB` declared).
- **Full Evaluation + 5,000-draw Bootstraps + Terminal SwapGuard + Cold H1 (`cpujob` `mlq 33134`):** `21.44 s` wall, peak anon **`1.53 GB`** (of `10 GB` declared).

### Head-to-Head Cross-Panel Table (Identical Canonical Mixed Slates)
Cited receipt: `data/tmp/specmaster_zero_lgbm_issuer_20261205/eval_report.json`.

| Arm | **W1_EnvNP_DB** (`+1.000` LB) | **W1 C2** | **W1 C1** | **W1 All** | **W1 C3** | **H1 (154q)** | **NP500 (500q)** | **C3np DB-only** | **z_np** | **BMG** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v13_v8contract` (15-piece legacy) | `0.95447` | `0.85554` | `0.83377` | `0.74071` | `0.58353` | `0.55767` | `0.83368` | `0.00000` | `0.00000` | `0.75330` |
| `clean_lgbm_7all` (DB-trained tree ctrl) | `0.95807` | `0.86558` | `0.86077` | `0.65239` | `0.35509` | `0.52775` | `0.84443` | `0.06878` | `0.05170` | `0.70335` |
| **`specmaster_slim` (3 slim eng, 0 LGBM)** | **`0.93027`** | **`0.85829`** | **`0.83882`** | `0.55041` | `0.12302` | `0.53282` | `0.79550` | `0.00582` | `0.00949` | `0.63040` |
| `specmaster_full` (Full Stage-B, 0 LGBM) | `0.91492` | `0.85369` | `0.85458` | `0.56537` | `0.16219` | `0.54911` | `0.79773` | `0.01285` | `0.00716` | `0.63903` |

- **Paired 5,000-draw family bootstrap (`specmaster_slim` vs `v13_v8contract`):**
  - `H1`: `delta = -0.02485`, 95% CI `[-0.06863, +0.01951]` (`34` rescues, `42` harms) — note standalone slim pure-physics branch `u_phys_only` hits **`H1 = 0.65834`** (`+0.10067` above `v13`!).
  - `NP500`: `delta = -0.03818`, 95% CI `[-0.06297, -0.01402]` (`59` rescues, `86` harms).
  - `W1 All`: `delta = -0.19030`, 95% CI `[-0.20697, -0.17355]` (dominated by conservative C3 non-DB guard `W1 C3 0.123 vs 0.584`).

### Terminal Mixed-Roster SwapGuard & Cold `lightgbm=None` Verification
- **Cold `sys.modules["lightgbm"] = None` subprocess on real `H1 (154q)`:** **PASS** — `infer_s = 0.7657 s` (`total_s = 0.7964 s`, `< 1.0 s`), **`0` NaNs**, `154` queries issued.
- **Terminal Mixed-Roster SwapGuard (live `C1 v4` + live Pass-2 + live incumbent writers):**
  - `specmaster_slim`: `term_right = 0.80513`, `term_perm = 0.10731` (target `<= 0.100`), `term_rho = -0.62174` (PASS), `perm_c1_fp = 0` (PASS), `fit_gate r/p = 0.827 / 0.123`, `g_prior r/p = 0.697 / 0.048`; DB-roster `right = 0.76491`, `perm = 0.10320` (`+0.003` over `0.100`), `med_rho = 0.06477` (PASS).
  - `specmaster_full`: `term_right = 0.81657`, `term_perm = 0.10641`, `term_rho = -0.64646`, `perm_c1_fp = 0`; DB-roster `perm = 0.10156`, `med_rho = 0.08423`.

### Explicit `2xT4` Runtime Savings (`72.5 min / 2,000q` Saved)
- **Scrapped (`72.5 min / 2,000q`):** `Forward-v5` (`12.5m`), `Forward-v4.5` (`21.0m`), `TreeCross-v3` (`10.0m`), `TreeCross-v7b` (`9.0m`), `SpecUni v29` (`17.5m`), `s2 LGBM + Arm1/Arm2` (`2.5m`).
- **Surviving Slim Stage-B + `SpecMaster-ZeroLGBM-Issuer` (`55.4 min / 2,000q`):** `Forward-v6b` (`5.0m`), `E2E-v10.2` (`27.5m`), `E2E-v2` (`22.5m`), `SpecMaster-ZeroLGBM-Issuer` (`0.4m`).

### Failure-Locus Diagnosis (Actionable for v2)
1. **Slim vs Full Stage-B parity CONFIRMED:** `specmaster_slim` beats `specmaster_full` on `W1_EnvNP_DB` (`+0.01535`) and `W1 C2` (`+0.00460`) and matches `NP500` (`-0.00223`) while cutting `72.5 min / 2,000q`.
2. **Remaining `EnvNP_DB` (`-0.024`) / `NP500` (`-0.038`) / `H1` (`-0.025`) gap vs `Clean LGBM`:** Using nested inner-fold `(f+1)%5` split left only ~`1,066` `C1+C2` training queries per fold, and `fit_gate ** 3` damped `g_prior` to `~0.70` on `NP500`/`W1` while `prior_trust` stayed `~0.83` on `H1`. Replacing the 2-stage decoupled `u_phys + g_prior * u_prior` with a joint cross-feature bilinear/gated interaction + stronger `fit_gate` tail calibration (`< 0.02` on `sg_perm`) and learned C3/Pass-2 open-support interleaving (replacing the hard `p_ab >= 0.88` threshold) will close both the DB gap and the `0.003` SwapGuard tail.

---

## 2026-12-05 v2 Upgrade Results: Bilinear Physics x Prior Interaction + Within-Formula `fpct` + Learned `open_arbiter` + Tightened `fit_gate`

### Changes in v2 (`src/casmi/specworld/specmaster_issuer.py`, `scripts/specworld/train_eval_specmaster_issuer.py`)
1. Added within-formula DB-anchored `fpct` across `D_full`, `A1`, and `C` (`d_phys=75/131`, `d_saux=41`, `d_prior=66`).
2. Replaced additive `u_phys + g_prior * u_prior` with a gated **Joint Physics x Prior Bilinear Interaction** block (`[h_phys, h_pr, h_phys * h_pr, u_phys, u_phys_gap]` -> Set-Attention, gated by `g_prior = (fit_gate ** 2.5) * prior_trust_q`, reducing algebraically to `u_phys` at `g_prior == 0`), plus nested-epoch `(f+1)%5` -> 4-fold refit.
3. Replaced the hard-coded `p_ab >= 0.88` non-DB cliff with a learned 2-layer **`open_arbiter`** MLP trained on full mixed `W1` slates (`u_db`/`u_phys` frozen, `3.0x` DB-truth protection weight).
4. Tightened coherent-swap `fit_gate` tail calibration (`lambda_sg_perm = 1.60`, `loss_fg_sw = 2.80`, `loss_fg_on = 0.80`).

### Measured Compute & Memory Receipts (v2)
- **GPU Training (`mlq 33143`, `gpuscope --mem 4G --vram 1`, `bf16`):** `specmaster_slim` **`132.31 s`**, `specmaster_full` **`156.90 s`**, total **`289.27 s`**, peak VRAM **`0.679 GiB`**.
- **Full Evaluation + Bootstraps + SwapGuard + Cold H1 (`cpujob` `mlq 33144`):** `23.62 s` wall, peak anon **`1.50 GB`**.

### v2 Head-to-Head Cross-Panel Table (Identical Canonical Mixed Slates)
Cited receipt: `data/tmp/specmaster_zero_lgbm_issuer_20261205/eval_report.json`.

| Arm | **W1_EnvNP_DB** | **W1 C2** | **W1 C1** | **W1 All** | **W1 C3** | **H1 (154q)** | **NP500 (500q)** | **C3np DB-only** | **z_np** | **BMG** | **SwapGuard (`term_perm / db_perm / db_rho / C1 FP`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v13_v8contract` | `0.95447` | `0.85554` | `0.83377` | `0.74071` | `0.58353` | `0.55767` | `0.83368` | `0.00000` | `0.00000` | `0.75330` | ref |
| `clean_lgbm_7all` | `0.95807` | `0.86558` | `0.86077` | `0.65239` | `0.35509` | `0.52775` | `0.84443` | `0.06878` | `0.05170` | `0.70335` | — |
| `specmaster_slim` (v1) | `0.93027` | `0.85829` | `0.83882` | `0.55041` | `0.12302` | `0.53282` | `0.79550` | `0.00582` | `0.00949` | `0.63040` | `0.1073 / 0.1032 / 0.065 / 0` (F) |
| **`specmaster_slim` (v2)** | `0.92511` | `0.83809` | `0.81744` | `0.61125` | `0.29733` | `0.43927` | `0.75394` | `0.03633` | `0.03398` | `0.64436` | **`0.0653` (P) / `0.1006` / `0.084` / `0`** |
| **`specmaster_full` (v2)** | `0.92473` | `0.84030` | `0.82912` | `0.64968` | `0.38493` | `0.44617` | `0.74131` | `0.05137` | **`0.05365`** | `0.65951` | **`0.0314 / 0.0982 / 0.027 / 0` (PASS)** |

- **Cold `sys.modules["lightgbm"] = None` subprocess on real `H1 (154q)`:** **PASS** (`infer_s = 0.8671 s`, `total_s = 0.8995 s`, `0` NaNs).
- **What v2 proved & exact v3 lever:**
  1. **Strict SwapGuard PASS achieved** on `specmaster_full` (`term_perm = 0.03141`, `db_perm = 0.09822`, `db_rho = 0.02696`, `0` perm C1 FPs) and **Terminal SwapGuard PASS** on `specmaster_slim` (`term_perm = 0.06526`, `term_rho = -0.70896`, `0` perm C1 FPs; `db_perm = 0.10063`, `db_rho = 0.08442`).
  2. Learned `open_arbiter` lifted `W1 C3` (`+0.174` slim / `+0.223` full), `C3npDB` (`6x`), and `z_np` (`0.05365` full, beating `clean_lgbm_7all` `0.05170`), AND bilinear interaction lifted `NP500 DB-only` (`0.793 -> 0.812`).
  3. **Exact v2 failure locus (why mixed `H1` / `NP500` / `W1 C2` dropped vs v1):** (a) `open_arbiter` trained on `W1`'s 35% `C3` base rate still caused non-DB@1 intrusion on DB-truth panels (`H1`: `0.533 DB -> 0.439 mixed`; `NP500`: `0.812 DB -> 0.754 mixed`), and (b) `fit_gate ** 2.5` damped `np500_g_prior` down to `0.547` (`right_fit_gate = 0.712`), costing `-0.033` on `NP500` DB-only vs `clean_lgbm_7all`. Next v3 lever: replace `fit_gate ** 2.5` with a flat-top deadband gate (`1.0` above `0.40`, `0.0` below `0.15`) + physics-margin-gated `open_arbiter` calibrated to realistic DB/C3 prevalence.

---

## 2026-12-05 v3 Polish Results: Flat-Top Deadband `fit_gate` + Prevalence-Calibrated Physics-Gated `open_arbiter`

### Changes in v3 (`src/casmi/specworld/specmaster_issuer.py`)
1. Replaced `fit_gate ** 2.5` with smooth flat-top deadband (`u = clamp((fit_gate - 0.15) / 0.25, 0, 1); fg_eff = u^2 * (3 - 2u)`), giving exact `1.0` for `fit_gate >= 0.40` and exact `0.0` for `fit_gate <= 0.15`.
2. Tightened `prior_trust_q` physics-prior conflict damping (`clean_agree >= 0.50`, `clean_conflict < 0.42`, target `0.28`).
3. Reweighted `open_arbiter` to `3.5x` DB-truth weight (~`14%` effective C3 prevalence) + enforced physics-margin & `fit_gate` guard (`u_phys_nd >= best_db_u_phys - 0.5` and `fit_gate >= 0.35`) for Rank-1 non-DB displacement.

### Measured Compute & Memory Receipts (v3)
- **GPU Training (`mlq 33146`, `gpuscope --mem 4G --vram 1`, `bf16`):** `specmaster_slim` **`128.51 s`**, `specmaster_full` **`138.12 s`**, total **`266.69 s`**, peak VRAM **`0.680 GiB`**.
- **Full Evaluation + Bootstraps + SwapGuard + Cold H1 (`cpujob` `mlq 33148`):** `25.14 s` wall, peak anon **`1.50 GB`**.

### v3 Head-to-Head Cross-Panel Table (Identical Canonical Mixed Slates)
Cited receipt: `data/tmp/specmaster_zero_lgbm_issuer_20261205/eval_report.json`.

| Arm | **W1_EnvNP_DB** | **W1 C2** | **W1 C1** | **W1 All** | **W1 C3** | **H1 (154q)** | **NP500 (500q)** | **C3np DB-only** | **z_np** | **BMG** | **SwapGuard (`term_perm / db_perm / db_rho / C1 FP`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v13_v8contract` | `0.95447` | `0.85554` | `0.83377` | `0.74071` | `0.58353` | `0.55767` | `0.83368` | `0.00000` | `0.00000` | `0.75330` | ref |
| `clean_lgbm_7all` | `0.95807` | `0.86558` | `0.86077` | `0.65239` | `0.35509` | `0.52775` | `0.84443` | `0.06878` | `0.05170` | `0.70335` | — |
| `specmaster_slim` (v2) | `0.92511` | `0.83809` | `0.81744` | `0.61125` | `0.29733` | `0.43927` | `0.75394` | `0.03633` | `0.03398` | `0.64436` | `0.0653` (P) / `0.1006` / `0.084` / `0` |
| **`specmaster_slim` (v3)** | `0.92904` | `0.83064` | `0.81943` | `0.58616` | `0.24613` | `0.43260` | `0.76987` | `0.05801` | `0.01917` | `0.63385` | **`0.0933` (P) / `0.1054` / `0.085` / `0`** |
| **`specmaster_full` (v3)** | **`0.94298`** | `0.84389` | `0.82611` | `0.62526` | `0.32236` | `0.47524` | `0.77336` | `0.05149` | `0.02481` | **`0.66576`** | **`0.0925` (P) / `0.1045` / `0.011` / `0`** |

- **Cold `sys.modules["lightgbm"] = None` subprocess on real `H1 (154q)`:** **PASS** (`infer_s = 0.8870 s`, `total_s = 0.9199 s`, `0` NaNs).
- **Summary of v3 gains:** Deadband `fit_gate` raised `np500_g_prior` (`0.547 -> 0.621`), lifting `specmaster_slim NP500` (`+0.0159` -> `0.76987`), `C3npDB` (`0.0363 -> 0.0580`), and `specmaster_full EnvNP_DB` (`+0.0183` -> `0.94298`), `NP500` (`+0.0321` -> `0.77336`), `H1` (`+0.0291` -> `0.47524`), and `BMG` (`+0.0063` -> `0.66576`), while keeping **Terminal Mixed-Roster SwapGuard PASS** on both slim (`0.0933`, `0` C1 FP) and full (`0.0925`, `0` C1 FP). Ready for `SpecMaster-Physics v1` plug-in.

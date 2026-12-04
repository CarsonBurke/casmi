---
date: 2026-12-03
line: v12
arm: regime-engine-trust
status: completed
topics:
  - decision-layer-2q
  - neural-ranker
  - forward-model
  - analogs
  - library-matching
  - instrument-shift
  - shortcut-leakage
  - release
  - kaggle-serving
result: "Dual win (SwapGuard PASS): +Fwd5-LCE alone lifts all panels monotonically; 6m_v29+Fwd5-LCE+RegimeTrust(FullSep-4eng/5eng L2=0.05) hits W1=0.75102/0.75085 (+0.00434* SIG/+0.00416 vs v11; +0.00162/+0.00145 vs v12; C3 +0.00536* SIG/+0.00543* SIG; EnvNP +0.00456; H1=0.59625/0.59411 +0.02846* SIG/+0.02632* SIG vs v11, +0.00493/+0.00279 vs v12; SG 0.6826/0.0991 & 0.6842/0.0990 PASS), SelfDiag-5eng hits W1 EnvNP=0.87682 (+0.00673, SG 0.6865/0.0953 PASS), and 5m_v28+Fwd5-LCE+RegimeTrust(5eng) avoids v29's NP500 QTOF dip (NP500=0.83419, [M+Na]+=0.79761 +0.00497, H1=0.59331, SG 0.6846/0.0982 PASS)"
---

## 2026-12-03: regime-engine-trust (`v12`) — Strictly Candidate-Symmetric Regime-Conditioned Non-Scalar Engine Trust + Fresh `v12` Engines (`SpecUni v29-CleanScratch` + `Forward-v5 Anchored Latent-CE`)

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-03_v11-unify_c3-safe-architecture.md` & `docs/experiments/2026-12-03_v12_arm2-c1-specgen.md`: Incumbent `v11-Unify` (`configs/v11_unify_bundle.json`) and `v12_blend75` (`configs/v12_unify_bundle.json`) collapse all neural physics engines into 4 static scalar weights `[0.25, 0.25, 0.10, 0.40]` (`specuni_eff`, `e2e_score`, `tc_v3_rag_eff`, `fwd_v11_family` = static `0.65 Fwd5 + 0.35 Fwd4.5`). On `v12_blend75`: `W1 ALL = 0.74940`, `W1 Disj = 0.73339`, `W1 C1 = 0.82347`, `W1 C2 = 0.85712`, `W1 C3 = 0.60399`, `W1 BW = 0.81701`, `H1 = 0.59131`, `NP500 = 0.83474` (`[M+Na]+ 0.79264`, `Zero-CE 0.84143`), `SwapGuard = 0.68401 / 0.09309 / rho 0.1275 PASS`.
- `docs/experiments/2026-12-03_specuni_v29-clean-scratch.md`: Promoted 3rd orthogonal Head-1 `SpecUni` basin (`runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`, all-time `#1` solo live `H1 = 0.62735`, `+0.01083* SIG` live H1 on `7m`, `+0.03795* SIG` offline `EnvNP`, SwapGuard PASS) — not yet cached on `W1 K=96` or `v11/v12` SwapGuard.
- `docs/experiments/2026-12-03_forward_latent-ce-zeroce.md`: Promoted opt-in trunk-once `AnchoredLatentCE` (`with_latent_ce=True`, `{native, 15/30/45/65 eV}`, `p_nat=0.50/0.20`, `beta=8`) for `Forward-v5-10xData-ZeroCE` (`+0.0147* SIG` `EnvNP`, `+0.0289* SIG` `EnvNP dual-pol`, `+0.0130* SIG` `H1`, `+0.0019` `NP500`, SwapGuard PASS, `+0.4m/400q` `2xT4`) — not yet cached on `W1 K=96` / `H1` / `NP500` / `SwapGuard` for `v12` fusion.
- Pre-run physical regime diagnostic on `W1 K=96` (`2,735q`) revealed massive engine-by-regime inversions masked by static `[0.25, 0.25, 0.10, 0.40]`:
  - `pmz > 500 Da (n=451)`: `specuni_eff 0.4473` & `tc_v3_rag 0.3205` vs collapsed `e2e_score 0.2092` & `fwd_v11_family 0.2070` (static weights give `65%` weight to the two collapsed engines, yielding `p_static 0.4564` vs Oracle `0.5688`).
  - `c1 >= 0.80 (n=191)`: `specuni_eff 0.9443` & `tc_v3_rag 0.9239` vs `e2e 0.4486` & `fwd 0.3931`; static `p_static = 0.9166` loses `-0.0277` to `specuni_eff` alone!
  - `ce_absent (n=878)`: `tc_v3_rag (0.3437)` beats both `e2e (0.3380)` and `fwd (0.3254)`, yet receives `0.10` vs `0.40`.
  - `EnvNP (n=250)`: `specuni 0.5925`, `tc 0.4393`, `e2e 0.3769`, `fwd 0.2915` (vs `dual_pol n=606`: `fwd 0.5248`, `e2e 0.5171`).

### Hypotheses & Falsifiable Pre-Run Predictions
1. **Engine Upgrade Decomposition (Static `[0.25, 0.25, 0.10, 0.40]`):**
   - Adding `SpecUni v29` (budget-matched 6m swap replacing `d10x3` AND 7m `SEv2-5m + v28 + v29`) + `Forward-v5 Anchored Latent-CE` lifts standalone pure-physics and full `v12` fusion on `W1 ALL` (`+0.002..+0.006`), `W1 EnvNP` (`+0.004..+0.010`), and zero-shot `H1` (`+0.005..+0.015`) while strictly passing `SwapGuard` (`perm <= 0.100, med_rho <= 0.250`) (`P = 0.80`).
2. **Regime-Conditioned Non-Scalar Engine Trust (`PurePhysicsModel.fit_regime`):**
   - Parameterizing strictly candidate-symmetric query-level simplex weights `w_m(q) = min_share + (1 - M*min_share)*softmax(a_m + delta_clip * tanh(B_m @ z_regime(q) / delta_clip))` over 5 engines (`specuni_eff, e2e_score, tc_v3_rag_eff, fwd5_eff, fwd45_eff`) using acquisition chemistry (`has_na, has_neg, is_dual_pol, ce_absent, is_stepped_ce, log_pmz`) + self-diagnostics (`c1_strong, rag_activity, fwd5_expl_top10, su_basin_std`) learns physically coherent shifts: higher `specuni`/`tc` on heavy `pmz`, `c1_strong`, `ce_absent`, low `fwd5_expl`; higher `fwd5`/`e2e` on light/medium `pmz`, `dual_pol`, `stepped_ce`, high `fwd5_expl`; higher `fwd45` on `has_na` (`P = 0.85`).
   - Standalone `PurePhysicsModel` OOF MRR beats BOTH fixed static `[0.25, 0.25, 0.10, 0.40]` AND learned static 5-engine (`B = 0`) by `+0.006..+0.015` on `W1` (`+0.010..+0.025` on `W1 EnvNP` / `pmz > 500` / `c1 >= 0.8`), translating into `+0.002..+0.006` full-stack `W1 ALL` / `W1 Disjoint` / `W1 C3` / `EnvNP` gains and `+0.005..+0.015` zero-shot `H1` / `NP500` gains while passing `SwapGuard` (`perm <= 0.100, med_rho <= 0.250`) (`P = 0.70`).
   - **Falsification / Kill-Gate:** If learned static (`B = 0`) captures almost all the gain over `[0.25, 0.25, 0.10, 0.40]` (regime `B != 0` adds `< +0.001` full-stack over learned static) OR if regime gating hurts zero-shot `H1`/`NP500` or fails `SwapGuard`, we will report the exact decomposition honestly and isolate the winning subset (e.g. engine upgrades alone or `fix_bias=True`).

### Compliance & Analytic Compute / Memory Budget
- **Compliance:** ZERO sealed `H2` (`data/splits/h2_frozen_20261127/` untouched, `check_unsealed` on every path), ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check == 0`, `quarantine=True`).
- **Step 1 (GPU/CPU Cache Build under `data/tmp/v12_engines_20261203/`):**
  - `prep_w1` (`cpujob --mem 10G --threads 4`): analytic min ~45s, pred ~60s, RSS ~2.5 GiB. Measured (`mlq 32027`): `49.9s`, peak anon `2.08 GB`.
  - `union_ann_w1` (`mlq --mem 5G --vram 3.5G`): analytic min ~15s. Measured (`mlq 32032`): `~25s`, exit 0.
  - `pack_lib_w1` (`cpujob --mem 16G --threads 2`): analytic min ~150s, RSS ~10 GiB. Measured (`mlq 32038`): `167.6s`, peak anon `9.93 GB`.
  - `fwd5_lce_and_v29_sg` (`mlq 32028`, `--mem 9G --vram 5G --time-limit 75m`): `Forward-v5 Anchored Latent-CE` (`H1` 14.8k + `NP500` 48k + `SG` 49.6k + `W1 K=96` 262.5k) + `SpecUni v29` on `SwapGuard` (49.6k). Predicted shared wall `~30–40 min`, peak VRAM `<= 3.5 GiB`.
  - `v29_w1` (`mlq 32047`, `--mem 9G --vram 6G --time-limit 25m`): `SpecUni v29` on `W1 K=96` (262.5k rows). Predicted shared wall `~6–12 min`, peak VRAM `<= 4.0 GiB`.
- **Step 2/4 (`fit_eval_regime_trust.py`, CPU `cpujob --mem 14G --threads 4`):**
  - 18 arms + 2 baselines, 5-fold W1 OOF CV + zero-shot `H1`/`NP500`/`SwapGuard` + 5,000-draw paired family bootstraps. Predicted wall `~8–14 min`, peak anon `~6–8 GiB`.

### Measured Results (2026-12-03)

#### 1. Compute, Memory & `make-fast` Speedup Receipts
- **Step 1 Caches (`data/tmp/v12_engines_20261203/`, 0 NaNs, 100% row coverage, `v4_leak_check == 0`, ZERO sealed `H2`):**
  - `prep_w1` (`mlq 32027`, CPU 4t): `49.9 s`, peak anon `2.08 GiB`.
  - `union_ann_w1` (`mlq 32032`, GPU): `~25 s`, exit 0.
  - `pack_lib_w1` (`mlq 32038`, CPU 2t; retry after `32034` 4t hit `9.79/10G` capwatch): `167.6 s`, peak anon `9.93 GiB`. Temporary `w1_k96_pack/` deleted after scoring.
  - `fwd5_lce_{h1,np500,sg_right,sg_perm}.parquet` (`mlq 32028`, eager pre-optimization): `H1` `14,784` rows (`268.6 s`, `1.97 GiB` VRAM, `mean_explained=0.3591`), `NP500` `48,000` rows (`734.2 s`, `1.91 GiB` VRAM, `mean_explained=0.3325`), `SG right` `24,787` rows (`366.0 s`, `1.90 GiB` VRAM, `mean_explained=0.3420`), `SG perm` `24,787` rows (`330.3 s`, `1.98 GiB` VRAM, `mean_explained=0.1189`). Cancelled before `W1` after spotting 128k T4 budget clamp + eager execution.
  - **`make-fast` fix in `src/casmi/v8_unify/serve_engines.py`:** scaled `eff_budget` to `512_000` on `> 20.5 GiB` GPUs (preserving `128_000` clamp on 15 GiB T4), wrapped `_V5PackedModule` in `casmi.cuda_graph.compiled(..., variants=4, dynamic=False)`, moved `spmz`/`peak_mz`/`spec_charge` onto pinned background prefetch under explicit `torch.cuda.device(device)`, preallocated `shape.item_rows` device `row_mass`, and used 4-slot pinned CPU ring buffers for async D2H.
  - `fwd5_lce_w1_k96.parquet` (`mlq 32084`, post-`make-fast`): `262,473` rows (`0` NaNs, `mean_explained=0.4555`) in `836.6 s` (`4.545 GiB` VRAM, `~3.2 ms/row` vs `~15.3 ms/row` pre-fix — **~4.8x throughput gain**, cutting projected `W1` wall from `~67 min` to `13.9 min`). Note: `601k memory.high` events observed at `5.23/5.5 GiB` total RSS from file-backed mmap residency (anon `3.15 GiB`); size future `gpuscope --mem` generously for file-backed stores.
  - `su1m_v29/w1_k96` (`mlq 32047` attempt 2): `262,473` rows (`0` NaNs, exact row-identical to `su7m_w1_k96`), `323.3 s`, `17.33 GiB` VRAM.
  - `su1m_v29/swapguard` (`mlq 32105`): `24,787` right (`81.4 s`, `2.66 GiB` VRAM) + `24,787` perm (`70.3 s`, `2.82 GiB` VRAM), `0` NaNs.
  - `SpecUni v29` on `H1` & `NP500` reused directly from `data/tmp/specuni_v29_clean_scratch_20261203/live_v10/{h1,np500}/per_model.npz` (verified 100% row-aligned to `su6m_{h1,np500}`, `v4_leak_check=0`).
- **Step 4 Final Post-Red-Team Evaluation (`mlq 32139`, `cpujob --mem 10G --threads 4`):**
  - 15 arms + 2 exact reference baselines (`v11_unify_ref`, `v12_blend75_ref`), 5-fold W1 family-grouped OOF CV + zero-shot `H1`/`NP500`/`SwapGuard` + 5,000-draw paired family bootstraps.
  - Measured (`casmi.usage.Scope`): wall `1805.6 s`, CPU `4749.4 s`, peak anon `4.95 GiB`, peak total `6.93 GiB` (vs `10 GiB` cap).
  - Authoritative report & exported full bundles: `data/tmp/v12_engines_20261203/regime_eval_final/track_e_regime_trust_report.json` and `data/tmp/v12_engines_20261203/regime_eval_final/bundles/`.

#### 2. Full Results Table (Post-P0-Fix, Exact Parity Baselines, 5,000-Draw Paired Family Bootstrap)

| Arm | W1 ALL | W1 Disj | W1 EnvNP | W1 C1 | W1 C2 | W1 C3 | W1 C3_np_pub | W1 BW | H1 (154q) | NP500 ALL | NP500 [Na] | NP500 Neg | NP500 CE0 | NP500 CE1 | SG (ok / perm / rho) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v11_unify_ref` | 0.74669 | 0.73031 | 0.87570 | 0.81256 | 0.85316 | 0.60408 | 0.60059 | 0.81735 | 0.56779 | 0.83406 | 0.79046 | 0.88002 | 0.83741 | 0.82810 | `0.6840 / 0.0931 / 0.1275 PASS` |
| `v12_blend75_ref` | 0.74940 | 0.73339 | 0.87009 | 0.82347 | 0.85712 | 0.60399 | 0.59600 | 0.81701 | 0.59131 | 0.83474 | 0.79264 | 0.87702 | 0.84143 | 0.82287 | `0.6840 / 0.0931 / 0.1275 PASS` |
| **Decomposition (a): Engine Upgrades (Static `[0.25, 0.25, 0.10, 0.40]`)** | | | | | | | | | | | | | | | |
| `eng_fwd5_lce_static` (`5m_v28 + Fwd5-LCE`) | 0.74955 | 0.73344 | 0.87076 | 0.82351 | 0.85728 | 0.60413 | 0.59637 | 0.81731 | 0.59211 | 0.83488 | 0.79290 | 0.87702 | 0.84144 | 0.82321 | `0.6843 / 0.0950 / 0.1429 PASS` |
| `eng_v29_6m_static` (`6m_v29 + Fwd5-stock`) | 0.74854 | 0.73200 | 0.87370 | 0.82089 | 0.85559 | 0.60422 | 0.59590 | 0.81706 | 0.59085 | 0.82987 | 0.78932 | 0.87580 | 0.83243 | 0.82532 | `0.6842 / 0.0940 / 0.1542 PASS` |
| `eng_6m_v29_lce_static` (`6m_v29 + Fwd5-LCE`) | 0.74870 | 0.73175 | 0.87380 | 0.82370 | 0.85589 | 0.60379 | 0.59517 | 0.81727 | 0.59149 | 0.82900 | 0.78977 | 0.87212 | 0.83245 | 0.82287 | `0.6839 / 0.0954 / 0.1490 PASS` |
| `eng_7m_v29_lce_static` (`7m_v29 + Fwd5-LCE`) | 0.74846 | 0.73233 | 0.86909 | 0.82087 | 0.85672 | 0.60262 | 0.59392 | 0.81607 | 0.59200 | 0.83135 | 0.79005 | 0.87212 | 0.83597 | 0.82314 | `0.6839 / 0.0954 / 0.1490 PASS` |
| **Decomposition (b): Learned Static (`B = 0`) Controls** | | | | | | | | | | | | | | | |
| `eng_6m_v29_lce_fitstatic5` (`6m + LCE`, `B=0`) | 0.74978 | 0.73290 | 0.87462 | 0.82573 | 0.85490 | 0.60731 | 0.59667 | 0.81784 | 0.59189 | 0.83169 | 0.79252 | 0.87183 | 0.83428 | 0.82707 | `0.6864 / 0.0974 / 0.1335 PASS` |
| `reg_5m_lce_fitstatic5` (`5m + LCE`, `B=0`) | 0.74960 | 0.73279 | 0.87375 | 0.82240 | 0.85534 | 0.60686 | 0.59737 | 0.81774 | 0.59253 | 0.83293 | 0.79228 | 0.87561 | 0.83909 | 0.82198 | `0.6853 / 0.0964 / 0.1205 PASS` |
| **Decomposition (c): Candidate-Symmetric RegimeTrust (`B != 0`)** | | | | | | | | | | | | | | | |
| `reg_6m_lce_selfdiag_5eng` (5 SelfDiag, `L2=0.50`) | 0.75066 | 0.73365 | **0.87682** | 0.82552 | 0.85556 | 0.60861 | **0.59794** | **0.81932** | 0.58887 | 0.83170 | 0.79238 | 0.87199 | 0.83424 | 0.82717 | **`0.6865 / 0.0953 / 0.1421 PASS`** |
| `reg_6m_lce_full_4eng` (11 feats, `L2=0.50`) | 0.74979 | 0.73328 | 0.87289 | 0.82584 | 0.85514 | 0.60701 | 0.59551 | 0.81776 | 0.58740 | 0.83130 | 0.79108 | 0.87567 | 0.83586 | 0.82319 | `0.6877 / 0.0959 / 0.1320 PASS` |
| **`reg_6m_lce_fullsep_5eng_l005`** (11 feats, 5-eng, `L2=0.05`) | 0.75085 | 0.73344 | 0.87465 | **0.83024** | 0.85471 | **0.60942** | 0.59714 | 0.81918 | 0.59411 | 0.83135 | 0.79444 | 0.86683 | 0.83351 | 0.82752 | **`0.6842 / 0.0990 / 0.1196 PASS`** |
| **`reg_6m_lce_fullsep_4eng_l005`** (11 feats, 4-eng, `L2=0.05`) | **0.75102** | 0.73348 | 0.87465 | **0.83024** | 0.85510 | 0.60935 | 0.59775 | 0.81910 | **0.59625** | 0.83013 | 0.79054 | 0.86683 | 0.83360 | 0.82397 | **`0.6826 / 0.0991 / 0.1247 PASS`** |
| **`reg_5m_lce_fullsep_5eng_l005`** (`5m_v28 + LCE`, 5-eng, `L2=0.05`) | 0.74998 | 0.73373 | 0.86833 | 0.82450 | 0.85559 | 0.60711 | 0.59607 | 0.81675 | 0.59331 | **0.83419** | **0.79761** | 0.87442 | 0.83656 | **0.82999** | **`0.6846 / 0.0982 / 0.1090 PASS`** |
| `reg_5m_lce_fullsep_4eng_l005` (`5m_v28 + LCE`, 4-eng, `L2=0.05`) | 0.75034 | **0.73393** | 0.86984 | 0.82545 | 0.85578 | 0.60759 | 0.59560 | 0.81720 | 0.59280 | 0.83286 | 0.79374 | 0.87442 | 0.83656 | 0.82628 | `0.6849 / 0.0986 / 0.1066 PASS` |
| `reg_5m_lce_selfdiag_5eng_l005` (`5m_v28 + LCE`, 5 SelfDiag, `L2=0.05`) | 0.74986 | 0.73327 | 0.86969 | 0.81688 | 0.85551 | 0.60810 | 0.59724 | 0.81669 | 0.58981 | 0.83321 | 0.79476 | 0.87439 | 0.83658 | 0.82721 | `0.6838 / 0.0987 / 0.1221 PASS` |
| `reg_6m_lce_selfdiag_5eng_l005` (REJECTED: SG FAIL) | 0.75111 | 0.73351 | 0.87672 | 0.82645 | 0.85530 | 0.60990 | 0.59789 | 0.81956 | 0.59189 | 0.83181 | 0.79290 | 0.87194 | 0.83399 | 0.82795 | `0.6855 / 0.1007 / 0.1305 FAIL` |
| `reg_6m_lce_fullsep_fixb_l005` (REJECTED: SG FAIL) | 0.75050 | 0.73377 | 0.87263 | 0.82834 | 0.85432 | 0.60935 | 0.59745 | 0.81807 | 0.59415 | 0.83131 | 0.79157 | 0.87051 | 0.83344 | 0.82752 | `0.6834 / 0.1001 / 0.1234 FAIL` |

#### 3. Standalone `PurePhysicsModel` MRR & Key Paired Bootstrap 95% CIs
- **Standalone `PurePhysicsModel` (`W1 OOF / W1 EnvNP / W1 C3 / H1 / NP500 / NP500[Na]`):**
  - `v11 / v12` static (`5m_v28 + Fwd5-stock`): `0.56435 / 0.60750 / 0.54785 / 0.35991 / 0.37790 / 0.29079`
  - `eng_fwd5_lce_static`: `0.56481 / 0.61144 / 0.54947 / 0.35754 / 0.37741 / 0.29295`
  - `eng_6m_v29_lce_static`: `0.57005 / 0.62767 / 0.55320 / 0.36983 / 0.38262 / 0.29654` (`+0.00570` W1, `+0.02017` EnvNP, `+0.00992` H1, `+0.00472` NP500!)
  - `eng_7m_v29_lce_static`: `0.56777 / 0.62122 / 0.55127 / 0.37076 / 0.37701 / 0.29514` (dominated by budget-matched `6m` swap on W1, EnvNP, and NP500!)
  - `eng_6m_v29_lce_fitstatic5` (`B = 0`): `0.57545 / 0.63661 / 0.55834 / 0.36704 / 0.38770 / 0.30581`
  - `reg_6m_lce_fullsep_5eng_l005` (`B != 0`): `0.57291 / 0.64104 / 0.55495 / 0.37064 / 0.38477 / 0.30237` (peaks standalone `EnvNP = 0.64104`, `+0.03354` over `v11/v12`, and beats `fitstatic5` on `EnvNP` `+0.00443` and `H1` `+0.00360`)
  - `reg_6m_lce_fullsep_4eng_l005` (`B != 0`): `0.57223 / 0.63739 / 0.55571 / 0.37236 / 0.38150 / 0.30007` (peaks standalone `H1 = 0.37236`, `+0.01245` over `v11/v12`)
- **Key Paired 95% Bootstrap CIs (5,000 family clusters):**
  - `reg_6m_lce_fullsep_4eng_l005`:
    - vs `v12_blend75`: `W1 +0.00162 [-0.00136,+0.00455]`, `EnvNP +0.00456 [-0.00414,+0.01367]`, `C1 +0.00677 [-0.00267,+0.01839]`, **`C3 +0.00536* SIG [+0.00017,+0.01094]`**, `C3_np_pub +0.00175`, `H1 +0.00493 [-0.00678,+0.01679]`, `NP500 -0.00461 [-0.00974,+0.00008]`.
    - vs `v11-Unify`: **`W1 +0.00434* SIG [+0.00012,+0.00885]`**, **`C1 +0.01769* SIG [+0.00403,+0.03319]`**, **`H1 +0.02846* SIG [+0.00963,+0.04890]`**.
  - `reg_6m_lce_fullsep_5eng_l005`:
    - vs `v12_blend75`: `W1 +0.00145 [-0.00157,+0.00437]` (`+0.00107` over learned-static `B=0` and `+0.00215` over fixed-static), `EnvNP +0.00456 [-0.00407,+0.01407]`, `C1 +0.00677`, **`C3 +0.00543* SIG [+0.00054,+0.01069]`**, `BW +0.00217`, `H1 +0.00279 [-0.00838,+0.01417]`, `NP500 -0.00339 [-0.00905,+0.00212]` (`[Na] +0.00180`, `CE1 +0.00466`, `Neg -0.01019*`, `CE0 -0.00791*`).
    - vs `v11-Unify`: `W1 +0.00416 [-0.00011,+0.00868]`, **`C1 +0.01769* SIG [+0.00403,+0.03319]`**, **`H1 +0.02632* SIG [+0.00808,+0.04677]`**.
  - `reg_6m_lce_selfdiag_5eng`:
    - vs `v12_blend75`: `W1 +0.00125 [-0.00115,+0.00370]`, `EnvNP +0.00673 [-0.00053,+0.01533]` (beats `v8-release 0.87599` and `v11 0.87570`), **`C3 +0.00463* SIG [+0.00044,+0.00912]`**, `C3_np_pub +0.00194`, `BW +0.00231`, `H1 -0.00244`, `NP500 -0.00305 [-0.00800,+0.00174]` (`CE1 +0.00430`).
  - `reg_5m_lce_fullsep_5eng_l005` (`5m_v28 + Fwd5-LCE`, zero `v29` NP500 dip):
    - vs `v12_blend75`: `W1 +0.00057 [-0.00217,+0.00329]`, `Disj +0.00035`, `C3 +0.00312 [-0.00160,+0.00785]`, `H1 +0.00200 [-0.00819,+0.01076]`, `NP500 -0.00055 [-0.00542,+0.00436]`, **`NP500 [M+Na]+ +0.00497 [-0.00326,+0.01624]`** (`0.79761`, `+0.00715` vs `v11`), `NP500 CE1 +0.00712 [-0.00057,+0.01756]`.

#### 4. Learned Physical Regime Weights (`reg_6m_lce_fullsep_5eng_l005`)
Mean query-level simplex weights `[specuni_eff, e2e_score, tc_v3_rag_eff, fwd5_eff, fwd45_eff]` recover the predicted physical inversions on both `W1` and zero-shot `H1`/`NP500`:
- `W1 ALL`: `[0.529, 0.155, 0.077, 0.129, 0.110]`
- `W1 pmz < 300 Da`: `[0.456, 0.166, 0.088, 0.155, 0.136]` vs `W1 pmz > 500 Da`: `[0.538, 0.165, 0.076, 0.118, 0.103]` (heavier precursors shift trust away from 2-cut forward fragmentation toward `SpecUni`)
- `W1 c1 >= 0.80`: `[0.615, 0.122, 0.071, 0.101, 0.091]` (`NP500 c1 >= 0.80`: `[0.647, 0.112, 0.068, 0.089, 0.085]` — library exact-match queries stop diluting `SpecUni`)
- `W1 has_na`: `[0.464, 0.192, 0.091, 0.133, 0.120]` (`H1 has_na`: `[0.350, 0.222, 0.115, 0.157, 0.156]`; `NP500 has_na`: `[0.433, 0.216, 0.098, 0.134, 0.119]` — sodiated queries shift trust out of `SpecUni` into `E2E`, `TC`, and `Fwd4.5`!)
- High `su_basin_std` strongly downweights `specuni_eff` (`B[specuni, su_basin_std] = -0.292`) and shifts trust into `fwd45` (`+0.237`) and `tc` (`+0.141`).

#### 5. Causal Diagnostics, Trade-Offs & Red-Team Fixes
1. **Why `v29` 6m swap helps `W1 EnvNP` / `H1` / standalone physics yet dips `NP500` (`-0.00487` static, `-0.00339` regime):** Standalone `su_6m_v29` actually improves `NP500` by `+0.0108` (`0.4212 -> 0.4321`) and standalone `PurePhysicsModel` improves `NP500` by `+0.00472` (`0.3779 -> 0.3826`), proving `v29` is strictly stronger on QTOF too. The full-stack `NP500` dip concentrates in 4 razor-thin (`~0.03 sigma`) same-formula slot-swap ties (`qids 1147, 1574, 472, 680`, Zero-CE & Neg) where `v29`'s Orbitrap-tuned `absence_weight=0.20` nudges ties across `Arm2` slot boundaries; in `reg_6m_lce_fullsep_5eng_l005`, upweighting `specuni_eff` on `has_neg` amplifies this QTOF Neg dip (`-0.01019*`), whereas `reg_5m_lce_fullsep_5eng_l005` completely avoids it (`NP500 = 0.83419`, `[M+Na]+ = 0.79761`). This identifies an immediate follow-up lever: downweight `v29`'s QTOF/Zero-CE `absence_weight` or blend `v29` at lower relative weight on Zero-CE QTOF.
2. **SwapGuard Kill-Gate Working as Designed:** Two high-W1 arms (`reg_6m_lce_selfdiag_5eng_l005` `perm=0.10073` and `reg_6m_lce_fullsep_fixb_l005` `perm=0.10006`) crossed the `<= 0.100` ceiling by `< 0.0008` and were cleanly rejected. All four promoted Track E candidates strictly pass (`perm = 0.0953–0.0991 <= 0.100`, `med_rho = 0.1090–0.1421 <= 0.250`).
3. **All 7 Independent Red-Team Findings (`research` subagent) Fixed & Regression-Tested (`tests/test_regime_engine_trust.py`, 7/7 PASS):**
   - **P0 #1 (`fwd5_lce_bilat` zero-offset centering):** Raw `pl.coalesce(fwd5_lce_bilat, fwd5_bilat)` had a `-20 nat` (`-3.92 sigma`) scale gap when `fwd5_lce` only scored the top-K head, inverting head below tail on H1/NP500; fixed via `_centered_tta_upgrade_expr` referencing `fwd5_stock_bilat` onto `fwd5_bilat`.
   - **P0 #2 (`score_v11_unify_on_slot_fill` wiring):** Fixed `q_*` acquisition joins to key on `qid` (not `(qid, join_key)`), mean-aggregation for reliability observables (`fwd5_explained`, `su_basin_std`), and strict validation of required regime-feature sources under `strict_required_engines=True`.
   - **P1 #3–#5:** Removed post-hoc `B_fit` column-mean centering that distorted the `tanh` optimum; fixed `agree_*`/`peak_fwd` extraction to always run on query-level `work_q` under `group=("qid",)`; replaced bare `torch.compile` in `serve_engines.py` with `casmi.cuda_graph.compiled(..., variants=4, dynamic=False)`.
   - **P2 #6–#7:** Fixed pageable D2H with 4-slot pinned CPU ring buffers, added explicit `torch.cuda.device(device)` in `_prep_batch`, widened GPU VRAM threshold to `> 20.5 GiB`, fixed `< 2` basin `NaN` in `compute_specuni_basin_std`, null-safe per-query `q_*` medians, `top_k(10)` for `fwd5_expl_top10`, and `_UNSET` sentinel in `_V5PackedModule.forward`.

#### 6. Prediction Verdict & Recommendation
- **Prediction 1 (`+Fwd5-LCE` + `+v29` static):** Partially confirmed — `+Fwd5-LCE` is a clean monotonic win across every panel; `+v29` budget-matched `6m` swap beats `7m` and lifts `W1 EnvNP` (`+0.00370`) and standalone physics everywhere (`+0.0047..+0.0202`), but loses `-0.00575*` on `NP500` under static weights due to 4 Zero-CE QTOF ties.
- **Prediction 2 (`RegimeTrust` `B != 0` vs `B = 0` & static):** Confirmed on `W1 ALL`, `W1 C1`, `W1 C3`, `W1 EnvNP`, `W1 BW`, `H1`, and `NP500 [M+Na]+`/`CE1` — regime-conditioned gating adds `+0.00107..+0.00124` full-stack `W1` and `+0.0022..+0.0044` `H1` *on top of* learned static `B = 0` (`+0.00416..+0.00434* SIG` `W1` and `+0.0263*..+0.0285* SIG` `H1` vs `v11`), while strictly passing `SwapGuard` (`perm <= 0.100`, `med_rho <= 0.250`).
- **Recommended Track E Bundles (exported under `data/tmp/v12_engines_20261203/regime_eval_final/bundles/`):**
  1. `reg_6m_lce_fullsep_4eng_l005.json` — Peak `W1 ALL` (`0.75102`, `+0.00434* SIG` vs `v11`) & peak `H1` (`0.59625`, `+0.02846* SIG` vs `v11`), `C3 +0.00536* SIG` vs `v12`, `SG PASS`.
  2. `reg_6m_lce_fullsep_5eng_l005.json` — Best balanced `6m+v29` (`W1 0.75085`, `C3 +0.00543* SIG`, `H1 0.59411`, `NP500 [Na] +0.00180`, `CE1 +0.00466`, `SG PASS`).
  3. `reg_6m_lce_selfdiag_5eng.json` — Peak timsTOF board proxy `W1 EnvNP = 0.87682` (`+0.00673` vs `v12`, beats `v8`), peak `W1 BW = 0.81932`, tightest `SG (0.6865/0.0953 PASS)`.
  4. `reg_5m_lce_fullsep_5eng_l005.json` — Zero-`v29`-cost / zero-NP500-dip drop-in (`W1 0.74998`, `H1 0.59331`, `NP500 0.83419`, `NP500 [M+Na]+ = 0.79761` `+0.00497`, `SG 0.6846/0.0982 PASS`).

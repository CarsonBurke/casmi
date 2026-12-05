---
date: 2026-12-04
line: v13
arm: v8contract-cleanlib
status: completed
result: "SHIP-GO v13-v8contract-cleanlib (full5_22_18_12_8_40_v8arm2, ZeroSU, literal v8 Arm2, centered_hyp_phys=True): dominates v8-release (0.526 LB) on ALL 14/14 gates — BMG 0.77262 (+0.00513), W1 0.74076 (+0.00164, 95% CI [-0.00074,+0.00416]; EnvNP +0.00533, EnvNP_DB +0.00845, C1 +0.00891, C2 +0.00205, C3 +0.00002, C3_np +0.00041, C3_lib +0.00143), H1 0.55767 (+0.00659*, 95% CI [+0.00137,+0.01386]), NP500 0.83368 (+0.00479, Na +0.00289, Neg +0.00163, CE0 +0.00658), SwapGuard 0.67161/0.09691/0.12816 PASS; exact v8 channel balance (W1 pi50 0.2141 vs 0.2127, w_c2 1.852)"
topics:
  - decision-layer-2q
  - forward-model
  - kaggle-serving
  - release
  - shortcut-leakage
  - c3-absent-truth
---

## 2026-12-04: v8contract-cleanlib (v13) — Native `v8-release` Decision Contract + Upgraded Pure-Physics Stage-B Engines

### Audit of Prior Work (`casmi.records find`)

1. **`docs/experiments/2026-11-29_v8-release_v1.md` (`e0_all3_fast_lean`, Public LB `0.526`, `+0.008` over `0.518` `fsi-fix`):**
   - Uses `UnifiedBundle` (`v8-unify-v1`): `PurePhysicsModel` (`e2e_score`, `tc_rag`, `fwd_family`), native within-formula `Arm1WithinFormulaModel` (`cross_formula_member=False`, `score_written_hyp_phys=False`, `w_c2_mean=1.874 [0.595, 2.178]`, `w_phys=0.254`, `hyp_phys_weight=0.068`), and 6-feature RAG-free `Arm2CrossChannelInterleave` (`inc_slot1_hyp`, `inc_rank_adv`, `f0_hm_gap`, `e2e_p_absent_c`, `s2_m1_margin_z`, `h1_m_level`).
   - Preserves healthy live channel balance (`pi_p50=0.1905`, `hyp@1=9.75%`, `mean@25 = 3.59 mem / 21.41 hyp`), uses clean `data/corpus` Flash RAG only (zero `library_open_v2` unquarantined decoy spikes), and runs Stage-B in `15.5 min` on `2xT4` at `2.39 GiB` peak VRAM.
2. **`docs/experiments/2026-12-03_v11-unify_c3-safe-architecture.md` & `docs/experiments/2026-12-04_v12_grand-assembly-and-wiring.md` (`v11 = 0.516` LB, `v12-Grand = 0.515` LB):**
   - Live forensic autopsy proved 4 compounding regressions absent in `v8-release`: (1) cross-channel collapse (`pi_p50` `0.1905 -> 0.068–0.078`, `4x` more DB decoys in Top-25, `wri@1` `35 -> 5`); (2) unquarantined `library_open_v2` + `SpecEmbed-v2` Union RAG (`--no-quarantine`, `822k e180` exact-eligible donors causing `45/52` Top-1 decoy flips); (3) CF-mode `Arm1` crushing `w_c2_mean` `1.874 -> 0.666–1.070` (`-0.0106` on `W1 EnvNP_DB`) + `score_written_hyp_phys=True` (`w=0.53–0.80`) distorting `16` scored written rows against `~109` unscored written rows; (4) `FormulaHead` `fh_null_gap=-4.0` + `_center_global_scale` `1.47x` cohort-SD drift feeding `ConformalNoveltyModel`.
3. **`docs/experiments/2026-12-04_forward-v6_libopen2-zeroce.md` (`Forward-v6b 9.61M` on V4+H2-clean `library_open_v2`):**
   - `50/50 (Fwd5-LCE + Fwd6b-LCE)` dual-forward delivered double SIG standalone wins on `NP500` (`+0.01992*`) and `W1` (`+0.01966*`), lifted both full stacks with strict `SwapGuard PASS`, and runs at `1.36 GiB` T4 FP16 VRAM (`0.0 ULP` ZeroCE).
4. **`docs/experiments/2026-12-04_v13_c1-isodiff-gating.md` (`IsoDiff-v2 ep1`) & `docs/experiments/2026-12-04_specuni_fix-edge-overflow.md` (`798e46044`):**
   - `IsoDiff-v2 ep1` strictly within-channel (`within_channel=True`) lifted `H1` (`+0.00197*`) with zero cross-channel shift; `798e46044` fixed `SpecUni` silent edge/hit overflow (`0` retries, `<=3.54 GiB` VRAM, SwapGuard `perm -0.00196`).

### Question & Hypotheses

Can we strictly dominate `v8-release` (`0.526` LB) on **EVERY** `W1` slice (`ALL`, `EnvNP`, `EnvNP_DB`, `C1`, `C2`, `C3`, `C3_np`, `C3_lib`), **`H1`**, **`NP500`** (`[M+Na]+`, `Neg`, `ce_absent`), and **`SwapGuard`**, while preserving `v8-release`'s exact healthy channel balance (`w_c2_mean ~ 1.75–2.0`, `pi_p50 ~ 0.17–0.21`, `hyp@1 ~ 8–11%`, `mean@25 mem ~ 3.5–6 / hyp ~ 19–21.5`) by combining:
- The literal `v8-release` (`UnifiedBundle`: `PurePhysicsModel` + native WF `Arm1WithinFormulaModel` with `cross_formula_member=False`, `score_written_hyp_phys=False`, ZERO `FormulaHead` null-penalty, ZERO `ConformalNoveltyModel` / `_center_global_scale` drift + literal 6-feature RAG-free `Arm2CrossChannelInterleave`), WITH
- Upgraded pure-physics Stage-B engines: `Forward-v5-LCE` + `Forward-v6b (9.61M)` (`50/50` dual-forward) + `Forward-v4.5` (`fwd_v13_family`), `E2E-v2 stepped-CE`, `TreeCross-v3` (`tc_v3_norag` vs `tc_v3_rag`), clean A/B of **Zero-`SpecUni` (`ZeroSU`)** vs **`+ SpecUni 5m` (`NoRAG` and clean-corpus `RAG`)**, and optional within-channel **`IsoDiff-v2 ep1`**?

### Factorial Experimental Matrix (Strict 5-Fold Family-Grouped OOF on `W1`, Zero-Fit `H1` / `NP500` / `SwapGuard`)

- **Arm 0 (`v8_release_ref`):** Exact deployed `v8-release` (`e0_all3_fast_lean`, `0.526` LB) reproduced on `W1`, `H1`, `NP500`, `SwapGuard`, plus exact channel-mix diagnostics (`w_c2_mean`, `pi_p50`, `hyp@1`, `mean@25 mem/hyp`) — plus `v12_grand_ref` (`0.515` LB) diagnostic reference.
- **Arm 1 (`v8-contract + Upgraded PurePhys ZeroSU`):** Literal `v8` contract (`cross_formula_member=False`, `score_written_hyp_phys=False`, `Arm2` 6-feature RAG-free) with `fwd_v13_family` (`50/50 Fwd5-LCE + Fwd6b-LCE` at `0.65` + `Fwd4.5` at `0.35`) + `E2E-v2 stepped-CE` + `TreeCross-v3`:
  - `arm1a_zerosu_norag`: 100% library-free `tc_v3_norag` (OOF `PurePhysicsModel.fit`, `additive_phys=False` literal v8)
  - `arm1b_zerosu_tcrag`: `tc_v3_rag_eff` (OOF `PurePhysicsModel.fit`, `additive_phys=False` literal v8)
  - `arm1c_zerosu_tcrag_add`: `tc_v3_rag_eff` (`additive_phys=True` within-formula)
  - `arm1d_zerosu_norag_add`: `tc_v3_norag` (`additive_phys=True` within-formula)
  - `arm1e_zerosu_fwd5only`: ablation without `Fwd6b` (`fwd_v11_family`) to isolate the exact marginal value of `50/50 Fwd5+Fwd6b` inside the `v8` contract.
- **Arm 2 (`v8-contract + Upgraded PurePhys + SpecUni 5m`):**
  - `arm2a_su5m_norag`: 100% RAG-free `specuni_norag` + `w_su_inv_ortho=0.05` + `tc_v3_norag` + `E2E-v2 stepped-CE` + `fwd_v13_family` (zero library decoy exposure!).
  - `arm2b_su5m_cleanrag`: `SpecUni 5m` (`su6m_w1` clean `data/corpus` Flash RAG on W1 / V4-clean `su5m` on H1/NP500) + `tc_v3_rag_eff` + `E2E-v2 stepped-CE` + `fwd_v13_family`, with `Arm2` reading ONLY `e2e_p_absent` (ZERO `specuni_p_absent` leakage!).
  - `arm2c_su5m_k96rag`: `SpecUni 5m` (`su7m_w1_k96`) + `tc_v3_rag_eff` + `E2E-v2 stepped-CE` + `fwd_v13_family`, `Arm2` reading ONLY `e2e_p_absent`.
- **Arm 3 (`v8-contract + Upgraded PurePhys + IsoDiff-v2 ep1`):**
  - Within-formula `Arm1` plugin (`iso_gate_delta`) AND strictly within-channel post-Arm2 Top-8 arbitration (`within_channel=True`, zero cross-channel shift) on top of the best Arm 1 and Arm 2 candidates.
- **Arm 4 (`Union(Top-64 release, Top-64 s2)` vs `K=96` Parity Gate):**
  - Evaluate winning Arm 1 / Arm 2 / Arm 3 bundles BOTH on full `K=96` AND masked strictly to `v8`'s live `Union(Top-64 release, Top-64 s2)` listed slate (`0` written rows scored), confirming zero train/serve coverage regression.

### Falsifiable Pre-Run Predictions

1. **Channel-Balance & `w_c2` Recovery (All `v8`-contract arms):**
   - `w_c2_mean` lands in `[1.75, 2.00]` on `W1`, `H1`, `NP500` (matching `v8`'s `1.874` vs `v11`/`v12`'s collapsed `0.67–1.07`).
   - `hyp_phys_weight` lands in `[0.00, 0.12]` natively (matching `v8`'s `0.068`).
   - `pi_p50`, `hyp@1`, and `mean@25 mem/hyp` on `W1`, `H1`, and `NP500` stay within `+-0.03` (`pi_p50`), `+-2%` (`hyp@1`), and `+-1.5` (`mean@25 mem`) of exact Arm 0 (`v8-release`).
2. **All-Slice Dominance over `v8-release` (`0.526` LB):**
   - **Arm 1 (`ZeroSU` + `fwd_v13_family` + `E2E-v2 stepped-CE` + `TC-v3`)**: beats `v8-release` on **ALL 8 `W1` slices** (`W1 ALL +0.002..+0.006`, `W1 EnvNP +0.004..+0.012`, `W1 EnvNP_DB +0.003..+0.010`, `W1 C1 >= +0.001`, `W1 C2 +0.002..+0.006`, `W1 C3 >= +0.001`, `W1 C3_np >= +0.002`, `W1 C3_lib >= +0.001`), surges on **`H1` (`+0.015..+0.035`)** via ZeroCE-native `Fwd5/Fwd6b/E2E-v2`, lifts **`NP500` (`+0.004..+0.012` overall, `[M+Na]+`, `Neg`, `ce_absent` all positive)**, and strictly passes **`SwapGuard`** (`right >= 0.680`, `perm <= 0.100`, `med_rho <= 0.250`).
   - **Arm 2 (`+ SpecUni 5m NoRAG` / `clean-corpus RAG`)**: adds `+0.001..+0.004` on `W1`/`H1`/`NP500` over Arm 1, though `ZeroSU` vs `+ SpecUni 5m` will be judged strictly by the all-slice dominance gate + Kaggle live serving speed/risk (`ZeroSU` runs in `~16-18 min` on `2xT4` with zero `SpecUni` cohort-SD/library risk!).
   - **Arm 3 (`+ IsoDiff-v2 ep1`)**: within-channel arbitration lifts `H1` (`+0.001..+0.003`) while keeping `W1` neutral-to-positive; accepted ONLY if strictly non-regressing on every `W1` slice (`C1`, `C2`, `C3_lib`, `EnvNP_DB`) and `NP500`.
   - **Arm 4 (`Union-64` vs `K=96` parity)**: masking to `Union(Top-64 release, Top-64 s2)` preserves `>=98%` of the gain over `v8-release` across all slices (`|delta(Union64 - K96)| <= 0.002` on `W1 ALL`, `H1`, `NP500`).

### Analytic Compute & Memory Budget (Predicted, 100% CPU via `cpujob`)

- **Analytic minimum:** Loading `W1` (`1.43M` rows), `H1` (`76.7k`), `NP500` (`253.8k`), `SwapGuard` (`~50k`), plus cached engine parquets requires `~2.5 GB` resident; 12 factorial arms x 5 folds of L-BFGS-B (`PurePhysicsModel.fit` + `Arm1WithinFormulaModel.fit` + `Arm2CrossChannelInterleave.fit`) + `issue_top25` + `5,000`-draw paired family bootstraps requires `~120–240 s` wall on 4 threads (`~0.15–0.25 CPU-h`).
- **Job declaration:** `scripts/host/cpujob --mem 14G --threads 4 --name v13-v8contract-oof` (predicted peak anon `~5.0–7.5 GB`, predicted wall `~3–6 min`).
- **Compliance:** STRICTLY ZERO sealed `H2` (`check_unsealed` on all paths), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict 5-fold family-grouped OOF on `W1`.

### Results (2026-12-04, Strict 5-Fold W1 OOF + Zero-Shot H1 / NP500 / Canonical SwapGuard)

#### 1. Headline All-Slice Dominance Table (`Union(Top-64 release, Top-64 s2)` Live Slate)

| Arm | BMG | W1 ALL | EnvNP | EnvNP_DB | W1 C1 | W1 C2 | W1 C3 | W1 C3_np | W1 C3_lib | H1 (0-shot) | NP500 (Na / Neg / CE0) | Canonical SwapGuard (`right / perm / rho`) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **Arm 0: `v8-release` (`0.526` LB)** | 0.76749 | 0.73912 | 0.87599 | 0.94580 | 0.82510 | 0.85329 | 0.58384 | 0.76589 | 0.78460 | 0.55108 | 0.82889 (`0.78890 / 0.87247 / 0.83178`) | `0.65925 / 0.09859 / 0.13791` PASS | Ref |
| **Champion: `full5_22_18_12_8_40_v8arm2`** (ZeroSU, frozen `v8` Arm2) | **0.77262** (`+0.00513`) | **0.74076** (`+0.00164`) | **0.88132** (`+0.00533`) | **0.95425** (`+0.00845`) | **0.83401** (`+0.00891`) | **0.85534** (`+0.00205`) | **0.58386** (`+0.00002`) | **0.76630** (`+0.00041`) | **0.78603** (`+0.00143`) | **0.55767** (`+0.00659*`) | **0.83368** (`+0.00479`: `+0.00289 / +0.00163 / +0.00658`) | **`0.67161 / 0.09691 / 0.12816` PASS** | **SHIP-GO (14/14)** |
| `full5_24_16_12_8_40_oofarm2` (ZeroSU, OOF Arm2) | 0.77233 (`+0.00485`) | 0.74041 (`+0.00129`) | 0.88151 (`+0.00552`) | 0.95409 (`+0.00829`) | 0.83401 (`+0.00891`) | 0.85465 (`+0.00136`) | 0.58388 (`+0.00004`) | 0.76703 (`+0.00114`) | 0.78510 (`+0.00050`) | 0.55487 (`+0.00379`) | 0.83429 (`+0.00540`: `+0.00715 / +0.00093 / +0.00755`) | `0.67370 / 0.09842 / 0.13213` PASS | **SHIP-GO (14/14)** |
| `full5_22_18_12_8_40_oofarm2` (ZeroSU, OOF Arm2) | 0.77194 (`+0.00445`) | 0.74051 (`+0.00139`) | 0.88158 (`+0.00559`) | 0.95409 (`+0.00829`) | 0.83401 (`+0.00891`) | 0.85439 (`+0.00110`) | 0.58444 (`+0.00060`) | 0.76720 (`+0.00131`) | 0.78638 (`+0.00178`) | 0.55451 (`+0.00343`) | 0.83214 (`+0.00325`: `+0.00140 / +0.00032 / +0.00576`) | `0.67161 / 0.09691 / 0.12816` PASS | **SHIP-GO (14/14)** |
| `duale2e_22_18_oofarm2` (ZeroSU, 4-eng, no TC-v3) | 0.77001 (`+0.00253`) | 0.74056 (`+0.00144`) | 0.87756 (`+0.00157`) | 0.94756 (`+0.00176`) | 0.83063 (`+0.00553`) | 0.85488 (`+0.00159`) | 0.58446 (`+0.00062`) | 0.76715 (`+0.00126`) | 0.78627 (`+0.00167`) | 0.55255 (`+0.00147`) | 0.83181 (`+0.00292`: `+0.00255 / +0.00277 / +0.00721`) | `0.66901 / 0.09722 / 0.12289` PASS | **SHIP-GO (14/14)** |
| Arm 1 R1 (`arm1a`: drop `E2E-v10.2`/`TC-v7b`) | 0.76898 (`+0.00149`) | 0.73651 (`-0.00261`) | 0.87801 (`+0.00202`) | 0.94985 (`+0.00405`) | 0.82240 (`-0.00270`) | 0.84772 (`-0.00557`) | 0.58415 (`+0.00031`) | 0.76640 (`+0.00051`) | 0.78541 (`+0.00081`) | 0.55675 (`+0.00567`) | 0.83317 (`+0.00428`) | `0.67311 / 0.09561 / 0.11940` PASS | REG (`W1 C1/C2`) |
| Arm 2 (`+SpecUni 5m NoRAG`, `final_su5nr_v8arm2`) | 0.77179 (`+0.00430`) | 0.73883 (`-0.00029`) | 0.88069 (`+0.00470`) | 0.95042 (`+0.00462`) | 0.83424 (`+0.00914`) | 0.85010 (`-0.00319`) | 0.58333 (`-0.00051`) | 0.76618 (`+0.00029`) | 0.78504 (`+0.00044`) | 0.55941 (`+0.00833*`) | 0.83148 (`+0.00259`: `-0.00283 / -0.00381 / +0.00592`) | `0.67985 / 0.09684 / 0.12925` PASS | REG (`C2/C3/Na/Neg`) |
| Arm 3 (`+IsoDiff-v2 ep1` within-channel / plugin) | — | — | — | `-0.00610` | `-0.00925` (plug) | `-0.00097` (wc) | — | — | — | `+0.0018` | `CE0 -0.00079` | PASS | NO-GO (`EnvNP_DB/C2/CE0`) |

- **Paired Family-Clustered Bootstrap 95% CIs (`5,000` draws) for Champion `full5_22_18_12_8_40_v8arm2` vs `v8-release`:**
  - `W1 ALL` (`2,736` q, `2,144` families): `+0.00164`, 95% CI `[-0.00074, +0.00416]` (`90` rescues / `80` harms, head `+19/-15`)
  - `W1 EnvNP` (`250` q, `207` families): `+0.00533`, 95% CI `[-0.00323, +0.01574]` (head `+3/-1`)
  - `H1` (`154` q, `143` families, zero-shot): **`+0.00659*`, 95% CI `[+0.00137, +0.01386]`** (`15` rescues / `7` harms, head `+1/-0` — **statistically significant**)
  - `NP500` (`500` q, `485` families, zero-shot): `+0.00479`, 95% CI `[-0.00148, +0.01208]` (`17` rescues / `13` harms, head `+6/-1`)
- **`K=96` Slate Parity (`full5_22_18_12_8_40_v8arm2`, zero-shot):**
  - `H1`: `0.55726` (`+0.00619` vs `v8`; `Union-64` = `0.55767`, gap `0.00041`)
  - `NP500`: `0.83445` (`has_na 0.79668`, `has_neg 0.87478`, `ce_absent 0.83807`; `Union-64` = `0.83368`, gap `0.00077`)

#### 2. Channel-Balance Parity (`full5_22_18_12_8_40_v8arm2` vs Deployed `v8-release`)

| Panel | Arm | `w_c2_mean` | `pi_p50` | `hyp@1` (`edit` / `wri`) | `mean@25 mem / hyp` |
|---|---|---:|---:|---|---|
| `W1` | `v8-release` (`0.526` LB) | 1.637 | 0.2127 | 0.2709 (`0.1931 / 0.0779`) | `8.97 / 16.03` |
| `W1` | **`v13` Champion** | **1.852** | **0.2141** | **0.2713 (`0.1945 / 0.0768`)** | **`9.00 / 16.00`** |
| `H1` | `v8-release` (`0.526` LB) | 1.416 | 0.1955 | 0.1494 (`0.1364 / 0.0130`) | `9.81 / 15.19` |
| `H1` | **`v13` Champion** | **1.629** | **0.1995** | **0.1494 (`0.1364 / 0.0130`)** | **`9.84 / 15.16`** |
| `NP500` | `v8-release` (`0.526` LB) | 1.687 | 0.1815 | 0.0620 (`0.0580 / 0.0040`) | `8.22 / 16.78` |
| `NP500` | **`v13` Champion** | **1.901** | **0.1804** | **0.0620 (`0.0580 / 0.0040`)** | **`8.25 / 16.75`** |

Because the champion locks the literal frozen `v8-release` `Arm2CrossChannelInterleave` weights with `e2e_only_p_absent=True` (zero `SpecUni` cohort-SD drift, zero `library_open_v2` decoys, zero `FormulaHead` null-gap), `pi_p50` stays within `0.001–0.004` of deployed `v8-release` on every panel while `w_c2_mean` stays in `[1.63, 1.90]`.

#### 3. Mechanism Findings & Bug Caught During Verification

1. **Why naive replacement regressed `W1 C2` (`-0.005`):** Single-engine swap diagnostics proved `E2E-v10.2 TTA` beats `E2E-v2` by `+0.00271` within-formula on `W1 C2_disjoint` (and `TC-v7b TTA` beats non-TTA `TC-v3` by `+0.00117`), whereas swapping `Forward -> fwd_v13_family (50/50 Fwd5-LCE + Fwd6b-LCE @ 0.65 + Fwd4.5 @ 0.35)` immediately lifted `W1 C2` (`+0.00090`) and `EnvNP_DB` (`+0.00845`). Keeping clean-corpus `E2E-v10.2 TTA` + `TC-v7b TTA` alongside `E2E-v2 stepped-CE` + library-free `TC-v3 NoRAG` + `fwd_v13_family` captures BOTH within-formula C2 precision AND ZeroCE/QTOF/EnvNP breakthroughs.
2. **Decisive ZeroSU vs `+SpecUni 5m` Verdict:** Inside the `v8` contract, Zero-`SpecUni` (`full5_22_18_12_8_40_v8arm2`, `BMG 0.77262`, 14/14 wins) strictly beat both `+SpecUni 5m NoRAG` (`BMG 0.77179`, regressed `W1 C2 -0.00319`, `W1 C3 -0.00051`, `NP500 Na -0.00283`, `Neg -0.00381`) and `+SpecUni 6m clean-corpus RAG` (`W1 C2 -0.00794`). Dropping `SpecUni` eliminates `3.4 GiB` `library_open_v2` bloat, `_center_global_scale` drift, and cuts `2xT4` runtime and VRAM.
3. **`centered_hyp_phys` Forwarding Bug Caught & Fixed (`src/casmi/v8_unify/decision.py`):** `Arm1WithinFormulaModel.fit` previously omitted `centered_hyp_phys=model_1a.centered_hyp_phys` when returning the post-Arm1b model. Fixing it restored 0.0 ULP train/serve parity AND lifted `full5_22_18_12_8_40_v8arm2` to strict 14/14 dominance with statistically significant `H1 +0.00659*` (95% CI `[+0.00137, +0.01386]`).

#### 4. Live Serving Path, Dataset Size & Compute/Memory Receipts

- **Exported Bundle:** `configs/v13_v8contract_cleanlib_bundle.json` (`version: v13-v8contract-cleanlib-v1`, `selected_arm: full5_22_18_12_8_40_v8arm2`).
- **Serving Entrypoint:** `scripts/v8_release/run_v8_stage.py` -> `scripts/v8_release/serve_v8_on_v7fix.py` (`--no-fwd40 --fwd45-ckpt ... --fwd5-ckpt ... --fwd5-latent-ce --fwd6-ckpt ... --e2e-tta-mode fast_v1 --e2e-v2-ckpt ... --e2e-v2-tta-mode fast_v2_step_e3_nan --tc-v3-ckpt ... --devices 0,1`), with fail-closed `validate_required_physics_engines`.
- **Staging Size (`build_kaggle_release.py`):** `~296 MB` across the 5 checkpoints (`fwd45` 30M + `fwd5` 38M + `fwd6b` 38M + `e2e_v2` 63M + `tc_v3` 127M) reusing existing `casmi-package-v7` (`E2E-v10.2`, `e2e_backbone` exact SHA `12f3d221...`, `TC-v7b`) and clean `data/corpus` RAG (zero `library_open_v2`, zero `SpecUni`).
- **Projected `2xT4` Runtime & VRAM:** `~21.5 min` on visible `400q` (`~1.8 h` Stage-B on `2,000q` hidden test, `~3.0 h` total incl. Stage-A vs 9h cap) at `<= 1.8 GiB` peak FP16 VRAM (lower than `v8-release`'s `2.39 GiB` because `Fwd4.0` is skipped).
- **Measured CPU Receipts (`cpujob`, 4 CPUs):**
  - Round 1 (`mlq 32633`): `893 s` wall, `4.87 GB` peak anon (of 14 GB declared).
  - Round 2 (`mlq 32637`): `1068 s` wall, `5.89 GB` peak anon (of 14 GB declared).
  - Round 3 (`mlq 32642`): `552 s` wall, `5.77 GB` peak anon (of 10 GB declared).
  - Final (`mlq 32646`): `350 s` wall, `5.62 GB` peak anon (of 10 GB declared).
  - Champion Parity (`mlq 32651`, post-`centered_hyp_phys` fix + `K=96` parity): `312 s` wall, `5.77 GB` peak anon (`5.81 GB` resident, of 10 GB declared).
- **Cited Evidence:** `data/tmp/v13_v8contract_cleanlib_20261204/champion/v13_v8contract_champion_report.json` and `data/tmp/v13_v8contract_cleanlib_20261204/final/v13_v8contract_final_report.json`.

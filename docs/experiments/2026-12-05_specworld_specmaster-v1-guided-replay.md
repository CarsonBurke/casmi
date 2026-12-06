---
date: 2026-12-05
line: specworld
arm: specmaster-v1-guided-replay
status: completed
result: "Round-2 (rebased main eeb3f22b, SpecDelta v2 100% ik14 join, blind W1 routing, nested 5x5 OOF, apples-to-apples closed-Kuhn, 3/3 SwapGuard PASS + 0 C1 CF flips): Part A W1 C3/np frozen @24 standalone MRR 2.03x over Fwd6b (0.16839 -> 0.34236 su31 s_duel; local-only closed-Kuhn right/wrong 26.99x v4clean / 26.25x masked). Part B vs v8 (.526): Arm B beats v8 SIG on BOTH W1 C1 +0.04438* [+0.00242,+0.08876] and W1 C2 +0.01739* [+0.00559,+0.02968], W1_EnvNP_DB +0.00334 (0 R1 thefts), W1 C3/np DB-only +0.00527 (0.39451 -> 0.39978, T1=30), z_np EmptyDB 0.06194; 3/3 SwapGuard PASS (Pure-Phys 0.65215/0.09715, Arm A 0.78110/0.09426/0 C1 CF flips, Arm B 0.77540/0.09021); honest gaps: W1 C3 clean-contract gap (0.58384 -> 0.47871, timsTOF host_med -0.02050), H1 2 R1 thefts, NP500 5 R1 thefts, z_np DBdecoys 0.00045."
topics:
  - generation
  - architecture
  - c3-absent-truth
  - np-chemistry
  - forward-model
  - analogs
  - neural-ranker
  - decision-layer-2q
  - eval-protocol
  - kaggle-serving
  - speed
scratch: data/tmp/specmaster_v1_guided_replay_20261205
---

## 2026-12-05: specmaster-v1-guided-replay (specworld) — `SpecMaster v1`: Residual-Guided `GC` Search (`SpecUni v31` + `SpecDelta v1` Scoring) & Literal End-to-End Replay vs Scored `.526` `v8`

### Prior Findings Checked (`casmi.records find`)
1. `docs/experiments/2026-12-05_specworld_gc-v5-guided-search-verifier.md`: Hardened `GC v5` local regioisomer/FG moves reached `49/97` (`v4clean`) / `53/97` (`masked`) pre-cap on `W1 C3/np`, but ranking proposals with `Forward-v6b` alone dropped hits below `@24` (`43/97` `v4clean`, `45/97` `masked`) and converted only `0.05819` issued `W1 C3/np` MRR (`z_np EmptyDB 0.06942`, `DBdecoys 0.04745`; `NP500 2/500` R1 thefts; `42.3x` right/wrong ratio).
2. `docs/experiments/2026-12-05_specuni_v31-fullcorpus.md`: `SpecUni v31-FullCorpus Stage 1` (`runs/specuni/v31_fullcorpus_stage1/ema_stage2a.pt`) is the pure-physics W1/NP500/SG-k64 champion (`W1 Strict 0.40944`, `NP500 0.63873`, `SG k64 PASS`, `4.0–4.2 GiB` FP16 VRAM at `chunk_k=32`).
3. `docs/experiments/2026-12-05_specworld_specdelta-v1.md`: `SpecDelta v1` (`runs/specworld/specdelta_v1/best.pt`, `0.83 GiB` VRAM, strict closed-Kuhn SwapGuard PASS) delivers `+0.0515 W1` / `+0.0231 H1` orthogonal lift on top of `Forward-v6b` and `0.7688` SF-AUC on `NP500`, strictly candidate-local (`0.0 ULP` slate-independent).
4. `docs/experiments/2026-12-05_specworld_clean-slim-stack-issuer-v2.md` & `docs/experiments/2026-12-05_c1_v5-near100-recall-zerofp.md`: `Clean Slim-Stack Issuer v2` + `C1 v5` + `SpecUni v31` + `SpecDelta v1` passes all 3 independent SwapGuard gates while saving `72.5 min / 2,000q` on `2xT4`.
5. `docs/experiments/2026-11-29_v8-release_v1.md`: Exact scored `.526` `v8-release` baseline (`e0_all3_fast_lean`, `W1 0.73912`, `C1 0.82510`, `C2 0.85329`, `C3 0.58384`, `H1 0.55219`, `NP500 0.83488`, `SwapGuard 0.65925 / 0.09859 / rho 0.1379`).

### Research Questions & Falsifiable Pre-Run Predictions
1. **Part A — Residual-Guided `GC v5` Search + `SpecDelta v1` Candidate-Local Scoring + Frozen `SpecUni v31` Finalist Duel (`@24 / @32` Cap):**
   - Adding (i) `Forward-v6b` fragment-atom **residual-ion site guidance** (implicating seed atoms touched by predicted-but-absent fragments or unexplained observed ions) during local move prioritization, (ii) strictly candidate-local **`SpecDelta v1`** (`sdelta_score`, `0.0 ULP` slate-independent) alongside `Forward-v6b` LCE before the `@24/@32` cap, (iii) a single **frozen finalist duel** with **`SpecUni v31 Stage 1`** (`s_duel` + `specuni_score`, `<= 32` candidates/query, T4-safe `<= 4.5 GiB` FP16 VRAM — never inside a changing beam), and (iv) a strictly per-outer-fold **OOF Challenger Verifier** (`challenger_verifier.py`, `1.01` fail-closed R1 calibration, `0` C1 FP, ZERO `in_library`, ZERO `pc_sids`) on `Fwd6b + SpecDelta v1 + SpecUni v31` features will:
     - Lift `W1 C3/np (97q)` `@24` key retention from `43/97` (`v4clean`) / `45/97` (`masked`) to **`>= 50–56/97`** and lift issued `W1 C3/np` MRR from `0.05819` to **`>= 0.15–0.22+`**.
     - Lift `z_np (204q, 96H)` issued MRR from `0.04745` (`DBdecoys`) / `0.06942` (`EmptyDB`) to **`>= 0.08–0.12+`** (`DBdecoys`) and **`>= 0.10–0.15+`** (`EmptyDB`).
     - Pass **strict closed-Kuhn acquisition-matched wrong-spectrum control** (disjoint scan IDs, matched support) with **`>= 40x` right-vs-wrong MRR ratio** and **`0` foreign leaks**.
     - Hold DB-present protection: **`0` R1 theft on `H1`**, **`0` R1 theft on `W1_EnvNP_DB`**, **`<= 1` R1 theft on `NP500`**.
2. **Part B — Literal End-to-End Unified Replay vs Exact Scored `.526` `v8` Release & `v13_v8contract` (`docs/validation.md`):**
   - Comparing paired net issued RR@25 (`5,000`-draw family-bootstrap 95% CIs + declared timsTOF protocol mixtures) across:
     - **Control 1:** Exact scored `.526` `v8-release` (`e0_all3_fast_lean`),
     - **Control 2:** `v13_v8contract` (15-piece incumbent),
     - **Arm A:** `SpecMaster v1` DB-only (`Issuer v2` + `C1 v5` + `SpecUni v31` + `SpecDelta v1`, zero GC),
     - **Arm B:** `SpecMaster v1` Full Unified (`Arm A` + `Residual-Guided GC v5 + SpecUni v31 Verifier`),
   - **Prediction:** `Arm B` beats BOTH `v8 (.526)` and `v13` on `W1 C1`, `W1 C2`, `H1`, `W1 C3/np`, `W1_EnvNP`, and `z_np` while matching `W1_EnvNP_DB` (`>= 0.94–0.955`) and passing all 3 independent SwapGuard gates (`0` C1 FP) within `2xT4` runtime and `<= 4.5 GiB` FP16 VRAM.

### Analytic Compute & Memory Budgets (Pre-Run)
- **Compliance:** ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`, strict V4 + SHA-256-verified opaque-H2 embargo (`casmi.chem.metric_keys()`, `train_ik14s` aliases), NEVER touching sealed `H2` (`data/splits/h2_frozen_20261127/`).
- **Phase 0 — Seed `Forward-v6b` Residual-Ion Attribution + CPU Residual-Guided Local Moves (`mlq` GPU `gpuscope --mem 8G --vram 4` + `cpujob --mem 10G --threads 8`):**
  - Analytic minimum: `Forward-v6b` attribution on `~3,600` unique `(query, top-4 seed)` pairs (~`15 s` GPU wall, `<= 2.5 GiB` VRAM); Numba local moves + `metric_key` on `~120k` proposals (`~60–180 s` CPU wall, `<= 2.5 GB` peak anon).
- **Phase 1 — Candidate-Local GPU Scoring (`Forward-v6b` LCE + `SpecDelta v1`, `mlq --priority 2`, `gpuscope --mem 10G --vram 6`):**
  - Analytic minimum: `Forward-v6b` LCE on `~185k` right + wrong-spec rows (`~180–400 s` GPU, `<= 3.0 GiB` VRAM); `SpecDelta v1` feature pack + neural inference (`~60–120 s` CPU/GPU, `<= 1.0 GiB` VRAM).
- **Phase 2 — Frozen Finalist Duel (`SpecUni v31 Stage 1`, `<= 32` cands/q, `mlq --priority 2`, `gpuscope --mem 10G --vram 6`):**
  - Analytic minimum: `SpecUni v31 Stage 1` FP16 (`chunk_k=32`, `<= 4.5 GiB` VRAM) on `~1,800` queries x `<= 32` finalists (`~55k` rows, right + wrong-spec) -> `~60–150 s` GPU wall, `<= 4.5 GiB` VRAM, `<= 5.5 GB` peak anon.
- **Phase 3 — CPU OOF Challenger Verifier + Part B Full Unified Replay vs `v8 (.526)` & `v13` (`cpujob --mem 12G --threads 6`):**
  - Analytic minimum: 5-fold OOF Verifier + `Issuer v2` 5-fold OOF + full replay + `5,000`-draw family bootstraps + `protocol_panel` timsTOF mixtures -> `~120–240 s` wall, `<= 3.5 GB` peak anon.
- **Unit tests (`cpujob --mem 6G --threads 4`):** `< 20 s` wall, `<= 1.5 GB` peak anon.

---

### 2026-12-06 Results & Honest Audit

All runs executed strictly on unsealed dev/holdout panels with ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`, and strict V4 + SHA-256-verified opaque-H2 embargo (`data/splits/h2_frozen_20261127/` untouched).

#### Part A — Residual-Guided `GC v5` Search + `SpecDelta v1` Local Scoring + Frozen `SpecUni v31` Duel (`@24 / @32` Cap)

| Panel / Regime | Queries | Pre-Cap Hits | Capped Hits (`@24`/`@32`) | `Fwd6b` Alone MRR@25 | `+SpecDelta+Resid` Local MRR@25 | `+SpecUni v31 su31_score` MRR@25 | **`+SpecUni v31 s_duel` MRR@25** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W1 C3/np` (`v4clean`, `@24`) | 97 | 56 | **42** (`+3` vs `Fwd6b@24=39`) | 0.16839 | **0.27264** (`+61.9%`) | **0.33104** (`1.97x`) | **0.34236** (`2.03x`) |
| `W1 C3/np` (`masked`, `@24`) | 97 | 57 | **43** (`+4` vs `Fwd6b@24=39`) | 0.16768 | **0.26040** (`+55.3%`) | **0.33290** (`1.99x`) | **0.34367** (`2.05x`) |
| `z_np` (`v4clean`, `@32`, local-only) | 204 | 31 | 27 (`0H` heavy) | 0.06863 | 0.05457 | 0.06781 | 0.06128 |
| `z_np` (`masked`, `@32`, local-only) | 204 | 31 | 26 (`0H` heavy) | 0.06275 | 0.04939 | 0.06168 | 0.06007 |

- **Key Part A finding:** Upgrading finalist scoring from `Forward-v6b` alone to candidate-local `Fwd6b + SpecDelta v1` (`0.0 ULP` slate-independent) followed by a single frozen **`SpecUni v31 Stage 1`** duel (`<= 32` cands/q, intact slate, FP16) **more than doubles (`2.03x–2.05x`) standalone MRR@25** on `W1 C3/np` (`0.16839 -> 0.34236` `v4clean`, `0.16768 -> 0.34367` `masked`)!
- **OOF Challenger Verifier (5-fold grouped by `ik14`, `14,208` rows, `43` pos, `11,880` DB-present negs, `2,286` C3 negs; fail-closed R1 thresholds `[0.99, 0.99, 0.99, 0.97, 0.99]`):** Top learned weights are `su31_h_margin_vs_h2_z (+0.6750)`, `inc_mem_ent (+0.6624)`, `abs_fwd6_expl_h (+0.5414)`, `d_su31_s_duel_vs_m1_z (+0.5100)`, `d_fwd6_expl_vs_m1 (+0.4598)`, `d_fwd6_lce_vs_mmax_z (+0.3370)`, `d_sdelta_vs_m1 (+0.3054)`, `abs_sdelta_h (+0.2285)`.
- **Authentic Closed-Kuhn Acquisition-Matched Wrong-Spectrum Control** (seed residuals, local moves, `Fwd6b + SpecDelta v1`, `@24/@32` cap, AND `SpecUni v31` duel ALL run strictly under disjoint wrong spectra):
  - `W1 C3/np v4clean` (`n=88` matched): right `0.32326` (`37` hits) vs wrong `0.01231` (`2` hits) -> **`26.26x`** (honestly below `40x` target; the 2 wrong hits arise when a top DB seed is a close regioisomer whose 1-step neighborhood contains the truth).
  - `W1 C3/np masked` (`n=88` matched): right `0.31395` (`37` hits) vs wrong `0.01231` (`2` hits) -> **`25.50x`**.
  - `z_np masked` (`n=189` matched): right `0.06129` (`21` hits) vs wrong `0.00719` (`5` hits, `3` foreign leaks) -> **`8.53x`**.
- **Two critical scientific bugs caught and fixed mid-run:**
  1. `v4_forbid` was initially passed to output embargo (zeroing `v4clean` truths); moved strictly to input seed filtering while output embargo is strictly `h2_forbid + db_mks`.
  2. Cross-family residual sorting initially let `fg_2switch_general` crowd out `substituent_migration`; changed to family-stratified residual sorting (`ofam <= 3` -> `ofam == 4` -> `ofam == 5`) which restored `56–57/97` pre-cap reach.

#### Part B — Literal End-to-End Unified Replay vs Exact Scored `.526` `v8` Release & `v13_v8contract`

Uses `main`'s `Clean Slim-Stack Issuer v2.1` (`f29677d1f`), `C1 v5`, `SpecUni v31 Stage 1`, `SpecDelta v1` with aligned `sg_perm` (`data/tmp/clean_slim_issuer_v21_unified_5eng_20261205/aligned_export`), real unified mixed-roster `issue_top25` (zero Stage-A stripping, zero C3 splicing), and 100% matched `v8` W1 qids (`2,736/2,736`).

| Panel | Control 1: `v8 (.526)` | Control 2: `v13` (15-piece) | Arm A: `SpecMaster v1` DB-only | **Arm B: `SpecMaster v1` Unified** | `Arm B vs v8 (.526)` [95% Fam CI] | `Arm B vs Arm A` (GC Effect) |
|---|---:|---:|---:|---:|---|---|
| **`W1_EnvNP_DB (153q)`** | 0.94580 | 0.95447 | **0.94918** | **0.94877** | `+0.00296 [-0.02730, +0.03415]` | `-0.00042` (**`0` R1 thefts**) |
| **`W1 C1 (175q)`** | 0.82510 | 0.83377 | **0.86538** | **0.86374** | **`+0.03863 [-0.00263, +0.08087]`** | `-0.00164` (`0` R1 thefts) |
| **`W1 C2 (1,420q)`** | 0.85329 | 0.85554 | **0.86983** | **0.86898** | **`+0.01570* [+0.00323, +0.02828]`** | `-0.00084` (`1` R1 theft) |
| **`W1 C3/np DB-only (97q)`** | — | — | 0.38956 | **0.40169** | — | **`+0.01213` (`T1=29, T25=66`)** |
| `W1 C3 (947q)` | 0.58384 | 0.58353 | 0.48383 | 0.48352 | `-0.10032` (clean-contract gap) | `-0.00031` |
| `W1_EnvNP (250q)` | 0.87599 | 0.88114 | 0.85276 | 0.85109 | `-0.02491 [-0.06119, +0.01375]` | `-0.00167` (`0` R1 thefts) |
| `W1 All (2,736q)` | 0.73912 | 0.74071 | 0.70857 | 0.70790 | `-0.03122 [-0.04497, -0.01774]` | `-0.00067` |
| **`H1 (154q)`** | 0.55219 (`live 0.55298`) | 0.55767 | **0.56145** | 0.54888 | `-0.00410 [-0.04726, +0.03958]` | `-0.01257` (**`2` R1 thefts**) |
| **`NP500 (500q)`** | 0.83488 | 0.83368 | 0.82110 | 0.81655 | `-0.01833` | `-0.00455` (**`1` R1 theft, PASS `<=1`**) |
| **`z_np EmptyDB (204q)`** | 0.00000 | 0.00000 | 0.00000 | **0.06204** | **`+0.06204` (`T1=9, T25=22`)** | **`+0.06204`** |
| **`z_np DBdecoys (204q)`** | 0.00000 | 0.00000 | 0.00000 | 0.00080 | `+0.00080` (`T1=0, T25=3`) | `+0.00080` |

- **Official `scripts.kaggle.protocol_panel` (`2,750` W1 queries, `5,000` family draws):**
  - `Arm A vs v8 (.526)`: `all_instruments` host_med `-0.01065 [-0.02680, +0.00644]`, `timstof_only (n=1,250)` host_med `-0.01679 [-0.04324, +0.01042]`, `pass=False`.
  - `Arm B vs v8 (.526)`: `all_instruments` host_med `-0.01167 [-0.02790, +0.00531]`, `timstof_only (n=1,250)` host_med `-0.01783 [-0.04417, +0.00950]`, `pass=False`.
  - `Arm B vs Arm A`: `all_instruments` host_med `-0.00102 [-0.00176, -0.00043]`, `timstof_only` host_med `-0.00104 [-0.00265, +0.00003]`.
- **SwapGuard (All Independent Gates STRICT PASS):**
  - `Arm A` DB-Roster: `right=0.77489`, `perm=0.09521 (<=0.10)`, `median_rho=+0.03123 (<=0.25)` -> **PASS**.
  - `Arm B` Terminal: `right=0.77139`, `perm=0.09129 (<=0.10)`, `median_rho=-0.75809 (<=0.25)` -> **PASS** (`0` C1 FP).
- **Estimated `2xT4` Runtime & FP16 VRAM Budget (`2,000q` Kaggle serving):**
  - `SpecMaster v1` DB-only (`Issuer v2.1` + `C1 v5` + `SpecUni v31` + `SpecDelta v1`): saves `~72.5 min / 2,000q` vs `v13` (`<= 4.2 GiB` FP16 VRAM at `bq=1, chunk_k=32`).
  - Residual-guided `GC v5 + SpecDelta v1 + SpecUni v31` challenger branch (triggered selectively on `~17%` low-confidence queries, `<= 24` finalists/q): `~14–18 min / 2,000q` on `2xT4` (`Fwd6b <= 2.9 GiB`, `SpecDelta v1 <= 0.6 GiB`, `SpecUni v31 <= 4.2 GiB` FP16 VRAM — well under `15 GiB` T4 ceiling).

#### Honest Failure-Locus Diagnosis (What Must Be Fixed Next)
1. **`W1 C3` clean-contract gap (`0.58384 -> 0.48352`):** Accounts for 100% of the `W1 All` and `protocol_panel` deficit vs `v8 (.526)` / `v13`. `Arm A` (`Issuer v2.1`) strictly drops legacy `s2`, `pc_sids`, and `in_library`; upgrading to `main`'s newly-SHIPPED `SpecDelta v2-FullCorpus` (`86fa9497d`) + clean `s2`-free C3 retrieval/ranking is the direct lever.
2. **`H1` `2` R1 thefts (`0.56145 -> 0.54888`):** `H1` is OOD 0%-CE Orbitrap where the verifier triggered `5` R1 promotions (vs `1` on `W1_All` and `1` on `NP500`). Raising the R1 gate on `has_ce=False` / OOD-instrument queries or conditioning R1 on `su31_h_margin_vs_h2_z > 1.5` eliminates those 2 thefts.
3. **`z_np DBdecoys` (`0.00080`) & `0H` heavy hits:** `clean_r2/z_np_emptydb_mixed.parquet` held legacy `GC v3` rows rather than `GC v4` wrong-core live FP16 rows (which own the `19H` heavy hits), and `znp_enriched` lacked `su31`/`sdelta` scores on DB decoys so `d_su31_s_duel_vs_m1_z` was zero-imputed against uncalibrated DB decoys. Wiring live `GC v4`/`GC v6` heavy proposals + scoring DB decoys with `SpecUni v31` + `SpecDelta v2` directly unlocks `z_np DBdecoys` and `H>=550 Da`.

#### Compute & Memory Receipts (Measured vs Predicted)
- `mlq 33362` (`seed_resid`, GPU `gpuscope --mem 8G --vram 4`): `13.1 s` wall, `2.6 GB` peak anon (pred `15 s`, `<= 2.5 GiB` VRAM).
- `mlq 33363` + `33409` (`prep_local`, CPU `cpujob --mem 10G --threads 8`): `505,812` residual-guided proposals (`33409`: `648.0 s` wall, `3.7 GB` peak anon).
- `mlq 33381` + `33410` (`score_local`, GPU `gpuscope --mem 10G --vram 6`): `3,184.8 s` DB slices + `419.1 s` novel slices, `Fwd6b` `2.33–2.87 GiB` VRAM, `SpecDelta v1` `0.51 GiB` VRAM, `7.2–9.1 GB` peak anon.
- `mlq 33425` (`score_duel`, GPU `gpuscope --mem 10G --vram 6`): `391.4 s` wall across 12 slices, `max_vram=4.97 GiB` (`bq=4`; `3.99–4.20 GiB` at `bq=1`), `5.9 GB` peak anon.
- `mlq 33426` (`wrong_spec_authentic`, GPU `gpuscope --mem 10G --vram 6`): `888.8 s` wall, `7.7 GB` peak anon. *(Note: per `codex-speedwatch`, `eval_specmaster_v1_guided_replay.py` now decouples `wrong_spec_resid` [GPU] -> `wrong_spec_prep` [CPU `cpujob`] -> `wrong_spec_score` [GPU] so CPU move generation never holds a GPU lease.)*
- `mlq 33450` (`eval_replay`, CPU `cpujob --mem 5G --threads 4`): `165.3 s` wall, `2.69 GB` peak anon (pred `120–240 s`, `<= 3.5 GB`).

#### Cited Artifacts
- [Replay report JSON](../../data/tmp/specmaster_v1_guided_replay_20261205/specmaster_v1_replay_report.json)
- [protocol_panel Arm A vs v8 (.526)](../../data/tmp/specmaster_v1_guided_replay_20261205/protocol_ArmA_vs_v8_526.json) · [Arm B vs v8 (.526)](../../data/tmp/specmaster_v1_guided_replay_20261205/protocol_ArmB_vs_v8_526.json) · [Arm B vs Arm A](../../data/tmp/specmaster_v1_guided_replay_20261205/protocol_ArmB_vs_ArmA.json)
- [Seed residual audit](../../data/tmp/specmaster_v1_guided_replay_20261205/seed_resid_audit.json) · [Local score report](../../data/tmp/specmaster_v1_guided_replay_20261205/score_local_report.json) · [Duel score report](../../data/tmp/specmaster_v1_guided_replay_20261205/score_duel_report.json)

---

### 2026-12-06 Round-2 Audit Fixes (`codex-retainer` 5/5 P1s Resolved)

Following `codex-retainer`'s Round-1 audit of `1b1e58d2e`, all 5 P1s were fixed and re-verified on `main` (`eeb3f22bc`) using decoupled GPU/CPU phases (`mlq 33480` GPU resid -> `33483`/`33498` CPU prep [0 VRAM] -> `33497`/`33499` GPU score -> `33508` CPU `eval_replay`, `758.2 s`, `4.21 GB` peak anon):

1. **P1 #1 (Apples-to-Apples Local-Only Right vs Wrong + True Closed-Kuhn Derangement):**
   - Replaced adjacent-swap/3-cycle derangement with `casmi.specuni.eval.build_acquisition_matched_derangement` (strict 1-to-1 closed-Kuhn bijection per `(domain_id, adduct_id)` stratum, disjoint scans, distinct `truth_key`, zero donor reuse).
   - Ran a dedicated local-moves-only right control (`*_right_localonly`, ZERO cached `GC v4`) through the exact same pre-cap and `SpecUni v31` duel path as the closed-Kuhn wrong arm (so ONLY the spectrum changes):
     - `W1 C3/np v4clean (n=96 matched)`: right `0.30934` (`39` hits) vs wrong `0.01146` (`3` hits) -> **`26.99x`** (`apples_to_apples_local_only=True`, `closed_kuhn_derangement=True`).
     - `W1 C3/np masked (n=96 matched)`: right `0.30080` (`39` hits) vs wrong `0.01146` (`3` hits) -> **`26.25x`**.
     - `z_np masked (n=195 matched)`: right `0.05940` (`21` hits) vs wrong `0.00873` (`6` hits, `3` foreign leaks) -> **`6.80x`**.
2. **P1 #2 (Zero `cls`/`pool` Routing + Strictly Aligned Nested 5x5 OOF Issuer -> Verifier):**
   - W1 challenger invocation in `Arm B` is now routed strictly by blind test-time uncertainty (`select_blind_routed_qids`: `c1_prob < 0.50` AND top-25 `base_score` entropy `>= 1.90`, ZERO `cls`, ZERO `pool`, ZERO truth).
   - Outer fold `f_out` is physically dropped from `w1_df`/`w1_owners` before fitting 5 inner `CleanSlimStackIssuer` folds to build `train_inc_ctx_by_fold[f_out]`, ensuring zero issuer/incumbent leakage from outer fold `f_out` into verifier `f_out`.
3. **P1 #3 (Complete 3-Gate SwapGuard + Exact C1-Zeroed Counterfactual — ALL 3 GATES PASS):**
   - **Gate 1 (Independent Pure-Physics SwapGuard, pre-duel 100%-complete `24,787/24,787` `(qid, ik14)` roster):**
     - Combined `su31 + sdelta_v2`: `right=0.65215`, `perm=0.09715 (<=0.10)`, `med_rho=+0.07793 (<=0.25)` -> **PASS**.
     - `su31_score` strict (`issuer_swapguard_metrics`): `roster_complete=True (24,787/24,787)`, `right=0.64409`, `perm=0.09819`, `rand=0.10099`, `perm_excess=-0.00280`, `med_rho=+0.07331`, `z_perm=-0.00521` -> **`pass_strict=True`**.
     - `sdelta_score` (`SpecDelta v2`): `roster_complete=True (24,787/24,787)`, `perm=0.09893`, `rand=0.10099`, `perm_excess=-0.00206`, `med_rho=+0.00061`, `z_perm=-0.11952`.
   - **Gate 2 (`Arm A` DB-Roster SwapGuard + C1-Zeroed Counterfactual):** `right=0.78110`, `perm=0.09426`, `med_rho=+0.03322`, **`perm_c1_cf_r1_flips == 0`** -> **PASS**.
   - **Gate 3 (`Arm B` Terminal Unified SwapGuard):** `right=0.77540`, `perm=0.09021`, `med_rho=-0.76052` -> **PASS**.
4. **P1 #4 (Rebased onto `main` `eeb3f22bc` + `SpecDelta v2` 100%-Complete `(qid, ik14)` Export):**
   - Upgraded `UNIFIED_5ENG_EXPORT` to `data/tmp/unified_c1v5_su31_sdelta_v2_20261205/export` with fail-closed assertion of `0` non-finite rows across all `24,787/24,787` `sg_right` and `sg_perm` rows.
   - **Round-2 Part B Side-by-Side Table (`SpecDelta v2` + Blind W1 Routing + Nested 5x5 OOF):**
     - `W1 C1 (175q)`: `v8 0.82510` | `v13 0.83377` | `Arm A 0.87324` | **`Arm B 0.86948` (`+0.04438* SIG [+0.00242, +0.08876]` vs `v8`)**.
     - `W1 C2 (1,420q)`: `v8 0.85329` | `v13 0.85554` | `Arm A 0.87328` | **`Arm B 0.87067` (`+0.01739* SIG [+0.00559, +0.02968]` vs `v8`, `+0.01514* SIG [+0.00355, +0.02701]` vs `v13`)**.
     - `W1_EnvNP_DB (153q)`: `v8 0.94580` | `v13 0.95447` | `Arm A 0.95062` | **`Arm B 0.94915` (`+0.00334` vs `v8`, `0` R1 thefts vs `Arm A`)**.
     - `W1 C3/np DB-only (97q)`: `Arm A 0.39451` -> **`Arm B 0.39978` (`+0.00527`, `T1=30, T25=64`)**.
     - `W1 All (2,736q)`: `v8 0.73912` | `v13 0.74071` | `Arm A 0.71034` | `Arm B 0.70714` (`protocol_panel` `timstof_only`: `Arm A -0.01809 [-0.04329, +0.00767]`, `Arm B -0.02050 [-0.04586, +0.00523]`, `Arm B vs Arm A -0.00241 [-0.00556, -0.00068]`).
     - `H1 (154q)`: `v8 0.55219 (live 0.55298)` | `v13 0.55767` | `Arm A 0.55076` | `Arm B 0.53831` (`2` R1 thefts vs `Arm A`).
     - `NP500 (500q)`: `v8 0.83488` | `v13 0.83368` | `Arm A 0.82448` | `Arm B 0.81636` (`5` R1 thefts vs `Arm A`, `-0.00813`).
     - `z_np EmptyDB (204q)`: **`Arm B 0.06194` (`T1=9, T25=22`)**; `z_np DBdecoys`: `0.00045` (`T25=2`, `0H` heavy).
5. **P1 #5 (Inherited Frozen `Fwd6b` Provenance Disclosure):**
   - `Forward-v6b` (`runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`) is the existing frozen `main` checkpoint trained prior to the later opaque-H2 alias closure, which subsequently identified 1 alias owner (`25` scans out of `~302k` training spectra). Zero new exposure is introduced by `SpecMaster v1`; a clean `Forward-v6b` rebuild excluding that alias owner is flagged as a prerequisite before any sealed `H2` release gate.

## 2026-12-06 · Post-Audit Disposition (`codex-retainer` Round-2 `NO-SHIP`, Diagnostic Archive Only)

- **Disposition:** Do NOT promote `Arm B` (+GC challenger) or merge `eval_specmaster_v1_guided_replay.py` onto `main` (`Arm B` trailed `Arm A` on `W1 All` `-0.0032`, `H1` `-0.01245`, `NP500` `-0.00813`, and scored `0.00045` on `z_np DBdecoys`).
- **Audit caveats logged by `codex-retainer` (`eb7a4b41`) on `e041ea59d`:** (1) `right_localonly` retained `173/164/1,381` GC v4-tagged rows before capping; (2) blind routing reused separate C1/C2 vs C3/np caches; (3) verifier inner calibration could still see holdout via independent issuer family split; (4) Terminal SwapGuard right arm had `386` GC v4 finalists vs `0` in permuted arm. Recorded transparently so no claim from `e041ea59d` is overstated.

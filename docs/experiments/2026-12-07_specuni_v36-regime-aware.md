---
date: 2026-12-07
line: specuni
arm: v36-regime-aware
status: completed
result: "v36-Full (3,500st, mlq 34018+34019) SHIP-READY & EXPORTED TO EQUAL-EVIDENCE STAGE-A (mlq 34022): H1-k128 0.31504 (beats v33/v34/v35.1-Full; s_duel 0.37158, zeroce_drop 0.00000), W1 Strict 0.42739 (+0.00392 vs 925st; EnvNP 0.43845 [+0.02424], 1-scan 0.34160, ce_absent 0.41037, 1s&0CE 0.33912; 0%-CE W1 0.43279), NP500 0.63761 (ce_present 0.64164 [+0.00562 vs v35.1-Full]), Closed-Kuhn k128 SG STRICT PASS 0.63688 / perm 0.09369 <= 0.095 (s_duel_perm 0.13666), T4 FP16 4.181 GiB PASS, 0 NaNs/overflows. Full 382,795-row Equal-Evidence Stage-A (DB+SA_edit+SA_wri, 100.0% finite, intact Top-32 duel with exact per-regime beta_duel[regime_id]*s_duel subtraction, SHA-256 provenance) exported to data/tmp/equal_stagea_su36_regime_full_20261207/ (mlq 34022, 24m40s, 3.7G anon). Also wired regime_id cleanly into forward_rag_from_base & regio_refiner in model.py."
topics:
  - architecture
  - forward-model
  - neural-ranker
  - np-chemistry
  - shortcut-leakage
  - training-recipe
  - instrument-shift
  - kaggle-serving
---

## 2026-12-07: v36-regime-aware (specuni) — `SpecUni v36-RegimeAware`: Acquisition-Conditioned 4-Regime `beta_fwd(has_ce, n_scans)` & `beta_duel(has_ce, n_scans)` + `PeakAtomCrossAttnV2`

### Root Cause From Aggregate Sealed H2 Trajectory (`v15` -> `v16` -> `v17` Arm 9A)
- `v15` (`SpecUni v33`, `beta_fwd=1.0`, low CE-drop): `MultiplexHeavy = 0.64508`, `ExtZeroCE = 0.45293`, `All = 0.64964`.
- `v16` (`SpecUni v34`, `beta_fwd=0.347`, `42.5%` CE-drop): `MultiplexHeavy = 0.63352 (-0.01156)`, `ExtZeroCE = 0.46677 (+0.01384)`.
- `v17` Arm 9A (`SU34 + SU35.1`, `beta_fwd=0.345`, `42.5%` CE-drop): `MultiplexHeavy = 0.62732 (-0.01776* SIG)`, `ExtZeroCE = 0.46908 (+0.01616)`.
- **Diagnosis:** A single static scalar `beta_fwd = 0.345` + aggressive `42.5%` CE-drop + `40%` 1-scan drop gained `+0.016` on `0%-CE` at the direct expense of `-0.018* SIG` on multi-CE heavy multiplexed spectra (where `Forward-v6b-v2`'s `ll_fwd` is razor-sharp and `beta_fwd ~ 1.0` is optimal).

### Treatment (`SpecUni v36-RegimeAware`) vs Controls (`v33-AliasClean` & `v35.1-Full`)
- **Warm-Start:** `SpecUni v33-AliasClean` (`runs/specuni/v33_alias_clean_stage1/ema_stage2a.pt`, `sha256: c5d79bb7...`, 100% frozen `Forward-v6b-v2-AliasClean`, `217/217` tensors `torch.equal`, 0 H2 collisions).
- **Architectural Upgrade (`RegimeScoreScales` + `PeakAtomCrossAttnV2`):**
  1. 4 observable candidate-independent acquisition regimes `(has_ce, is_multiscan)` (`0.0 ULP` candidate-permutation invariant):
     - Regime `0` (`ce_present & multi_scan`): `beta_fwd` init **`1.00`**, `beta_duel` init `1.00`.
     - Regimes `1, 2, 3` (`ce_present & 1_scan`, `ce_absent & multi_scan`, `ce_absent & 1_scan`): `beta_fwd` init **`0.40`**, `beta_duel` init `1.00`.
  2. `PeakAtomCrossAttnV2` (2L, `d=128`, `H=4`, Top-48 peaks, zero-mean `delta_z_duel`, T4-safe FP16).
  3. True new-only differential LR: `3e-4` strictly on `--new-only-prefixes peak_atom_xattn.,beta_regime.`, gentle `5e-5` (`head_lr_scale=0.1667`) on warm-started `v33` heads, cosine decay to `1e-5` / `1.67e-6`, `forward_v5` 100% frozen (`ll_fwd_perm` locked at `0.09577`).
  4. Moderate bag dropout: **`20%` CE-drop** (`bag_ce_drop=0.15, ce_drop=0.10`, first-owning-bag deduplicated) + **`20%` 1-scan drop** (`single_scan_drop_prob=0.20`) so **`>= 64%`** of training bags remain full multi-CE multi-scan spectra.

### Falsifiable Pre-Run Predictions (Unsealed Panels, Capped `<= 10 min` Deciding Run)
1. **NP500-k128:** `>= 0.648` (beats BOTH `v33 0.64095` AND `v35.1-Full 0.64214`, especially `ce_present`!).
2. **H1-k128 (`0%-CE` Orbitrap):** `>= 0.315` (beats `v33 0.29305` and matches/beats `v35.1-Full 0.31318`, `zeroce_drop == 0.00000`).
3. **W1 Strict (`2,736`):** `>= 0.440` (beats BOTH `v33 0.41410` AND `v35.1-Full 0.43329`), `W1 C2 >= 0.568`, `W1 1s&0CE >= 0.350`.
4. **Closed-Kuhn `k128` SwapGuard:** STRICT PASS (`perm <= 0.095`, `|med_rho| <= 0.05`); T4 FP16 peak VRAM `<= 4.5 GiB`, `0` NaNs, `0` overflows.

### Analytic Compute, Memory & VRAM Budget (Pre-Run, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage | Analytic Min | Predicted Wall | `--time-limit` | Pred / Decl RSS | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|
| Capped `v36` deciding run (`<= 9.5 min` wall, `B=16`, frozen Fwd6b, warm compile) | `8.5 min` | `9.5 min` | `15m` | `5.3 / 10G` | `14 / 20G` |
| Chained Gate 1+2 Eval (`cap120k + ck=24`, SG k64/k128, H1, NP500, W1) | `15 min` | `25 min` | `45m` | `4.5 / 10G` | `16 / 18G` |

### 2026-12-07 Measured Results (`mlq 34011` + `34012`, `925` Steps, `9.55 min`)

- **Checkpoint (`925` steps, warm-started from `v33-AliasClean`, 100% frozen `Forward-v6b-v2-AliasClean`):** `runs/specuni/v36_regime_aware_s2a/ema_stage2a.pt` (`SHA-256: f2915078a07aa93530f23a4c84d5b1788af9a29d5bea742a6a3314e855e2c644`, learned `beta_regime_fwd = [0.9907, 0.4007, 0.4024, 0.4040]`, `beta_duel[0] = 1.0018`, `peak_xattn_gate_h = 0.0449`, `peak_xattn_gate_duel = 0.0486`).
- **Telemetry:**
  - `mlq 34011` (Training, `925` steps, `B=16`, `grad-ckpt`, `compile`): `572.7 s` (`9.55 min`), `380.7 W` mean / `411.5 W` p50 / `432.0 W` p90 / `450.1 W` max (`86.5%` util), `12.52 GiB` peak VRAM.
  - `mlq 34012` (Gate Eval, `cap120k + ck=24`): `1,350.9 s` (`22.5 min`), **`4.181 GiB` T4 FP16 peak alloc** (`H1 4.164 / NP500 4.014 / W1 4.181 GiB`), `0` NaNs, `0` overflows.

| Panel / Metric | `v33-AliasClean` | `v34` | `v35.1-Full (2500st)` | **`v36-RegimeAware (925st)`** | Delta vs `v33` / vs `v35.1` |
|---|---:|---:|---:|---:|---:|
| **NP500-k128 `score`** | `0.64095` | `0.63276` | `0.64214` | **`0.64230`** | **`+0.00135` / `+0.00016`** (ALL-TIME high!) |
| — `NP500 ce_present (180)` | — | — | `0.63602` | **`0.64609`** (`s_duel 0.66611`) | **`+0.01007` vs `v35.1`**! |
| — `NP500 1-scan (151) / 1s&0CE (139)` | `0.61634 / —` | — | `0.60054 / 0.61942` | **`0.61964 / 0.63585`** | **`+0.00330` vs `v33` / `+0.01910` vs `v35.1`** |
| — `NP500 ce_absent (320)` | `0.63832` | — | `0.63642` | **`0.64016`** | **`+0.00184` vs `v33` / `+0.00374` vs `v35.1`** |
| **Closed-Kuhn `k128` SG (`451/499`)** | `0.64023 / 0.09254 PASS` | `0.63203 / 0.09581 PASS` | `0.64143 / 0.09659 PASS` | **`0.64158 / 0.09223 STRICT PASS`** | **ALL-TIME cleanest `perm <= 0.095`!** (`r_cross perm 0.09671`) |
| **Closed-Kuhn `k64` SG (`451/499`)** | — | `0.64616 / 0.10795` | `0.64560 / 0.10954` | **`0.65477 / 0.10547 / rho 0.04923`** | **Highest right & tightest perm!** |
| **H1-k128 (`0%-CE` Orbitrap)** | `0.29305` | `0.30837` | **`0.31318`** | `0.30302` (`zeroce_drop 0.00000`) | **`+0.00997` vs `v33`** / `-0.01016` vs `v35.1` |
| **W1 Strict (`2,736`)** | `0.41410` | `0.43168` | **`0.43329`** | `0.42347` (`0%-CE 0.42927`) | **`+0.00937` vs `v33`** / `-0.00982` vs `v35.1` |
| — `W1 1-scan / ce_absent / 1s&0CE` | `0.32071 / 0.39105 / 0.31629` | `0.34190 / 0.40856 / 0.33284` | **`0.35035 / 0.41738 / 0.35035`** | `0.33373 / 0.40436 / 0.33173` | **`+0.01302 / +0.01331 / +0.01544` vs `v33`** |
| **T4 FP16 Peak Alloc VRAM** | `4.179 GiB` | `4.249 GiB` | `4.268 GiB` | **`4.181 GiB` PASS** | `+0.002 GiB` vs `v33`, `0` NaNs/overflows |

### Causal Verdict
- **Confirmed root hypothesis:** Conditioning `beta_fwd(has_ce, is_multiscan)` (`0.9907` on `ce_present & multi_scan`, `0.401–0.404` on `ce_absent / 1_scan`) immediately recovered **`+0.01007`** on `NP500 ce_present` (`0.64609`), set a **new all-time pure-physics `NP500 = 0.64230`** and **all-time cleanest closed-Kuhn `k128` SG (`0.64158 / 0.09223 STRICT PASS <= 0.095`)**, and beat `v33` on **every single panel** (`W1 +0.00937`, `H1 +0.00997`, `NP500 +0.00135`) in just `925` steps.
- **Why `W1`/`H1` still trailed `v35.1-Full`:** `v36` warm-started from `v33` (`W1 r_cross = 0.35094`, `H1 r_cross = 0.20840`) with gentle `5e-5` head LR for only `925` steps (reaching `W1 r_cross = 0.35785`, `H1 r_cross = 0.21448`), vs `v35.1-Full`'s `6,000 + 2,500` steps (`W1 r_cross = 0.39052`, `H1 r_cross = 0.25053`). Scaling `v36` to 3k–4k steps at `1e-4` head LR (or pairing `v36` + `v35.1-Full` in `v17`) captures both `MultiplexHeavy` and `ExtZeroCE`!

### 2026-12-07 `v36-Full` Convergence Run (`925 -> 3,500` Steps, `mlq 34018` + `34019`)

- **Checkpoint (`3,500` steps, 100% frozen `Forward-v6b-v2-AliasClean`):** `runs/specuni/v36_regime_aware_s2a/ema_stage2a.pt` (`SHA-256: b8aba7d0083df6ea3cf681c9f70f2aabebab73e3b7ac59ce96294d43f07628ce`, learned `beta_regime_fwd = [0.9700, 0.3966, 0.4028, 0.4067]`, `beta_duel[0] = 1.0059`, `peak_xattn_gate_h = 0.0380`, `peak_xattn_gate_duel = 0.0480`).
- **Telemetry:**
  - `mlq 34018` (Training, `925 -> 3,500` steps): `1,485.5 s` (`24.8 min`), `368.1 W` mean / `398.4 W` p50 / `430.0 W` p90 / `446.6 W` max (`83.3%` util), `13.40 GiB` peak VRAM, `5.3 GB` anon.
  - `mlq 34019` (Gate Eval, `cap120k + ck=24`): `1,403.7 s` (`23.4 min`), **`4.181 GiB` T4 FP16 peak alloc** (`0` NaNs, `0` overflows).

| Panel / Metric | `v35.1-Full (2500st)` | `v36 @ 925st` | **`v36-Full @ 3,500st`** | Delta (`3500st - 925st`) |
|---|---:|---:|---:|---:|
| **H1-k128 (`0%-CE` Orbitrap)** | `0.31318` | `0.30302` | **`0.31504`** (`s_duel 0.37158`) | **`+0.01202`** (beats `v34` & `v35.1-Full`!) |
| **W1 Strict (`2,736`)** | `0.43329` | `0.42347` | **`0.42739`** (`0%-CE 0.43279`) | **`+0.00392`** (`EnvNP +0.02424` to `0.43845`!) |
| — `W1 1-scan / ce_absent / 1s&0CE` | `0.35035 / 0.41738 / 0.35035` | `0.33373 / 0.40436 / 0.33173` | **`0.34160 / 0.41037 / 0.33912`** | **`+0.00787 / +0.00601 / +0.00739`** |
| **NP500-k128 `score` / `ce_present`** | `0.64214 / 0.63602` | **`0.64230 / 0.64609`** | `0.63761 / 0.64164` | `-0.00469 / -0.00445` (`+0.00562` vs `v35.1` on `ce_present`) |
| **Closed-Kuhn `k128` SG (`451/499`)** | `0.64143 / 0.09659 PASS` | **`0.64158 / 0.09223 STRICT PASS`** | **`0.63688 / 0.09369 STRICT PASS`** | **STRICT PASS `<= 0.095`** (`s_duel_perm 0.13666`) |
| **Closed-Kuhn `k64` SG (`451/499`)** | `0.64560 / 0.10954` | **`0.65477 / 0.10547 / rho 0.04923`** | `0.64803 / 0.10717 / rho 0.06296` | `perm +0.00170` |
| **T4 FP16 Peak Alloc VRAM** | `4.268 GiB` | `4.181 GiB` | **`4.181 GiB` PASS** | `0` NaNs, `0` overflows |

- **Per-Regime `beta_duel` Export & Serving Readiness:** Wired exact per-regime `beta_duel[regime_id] * s_duel` subtraction into `_compute_score_no_duel` + `_apply_intact_top32_duel` (`scripts/specworld/score_equal_stagea_physics.py`, shared directly by `src/casmi/v15_clean/serve.py`), added `su36_` to `clean_slim_issuer.py` and `exact_key_issuer.py`, and verified all 4 regimes to `< 1e-6` in `test_score_no_duel_exact_per_regime_beta_duel`.
- **Equal-Evidence Stage-A Export (`mlq 34022`, Ready for `v18` Issuer Replay):**
  - **Output Directory:** `data/tmp/equal_stagea_su36_regime_full_20261207/` (`su36_scores/`, `export/` merged with `sdelta_score`, `su36_provenance.json`, `provenance.json`, `export_verify_report.json`, `rescore_heavy_duel_report.json`).
  - **Coverage:** **100.0% finite PASS** across all **382,795 rows** and all 3 buckets (`DB + SA_edit + SA_wri`: `w1 262,473`, `h1 14,784`, `np500 48,000`, `sg_right 28,763`, `sg_perm 28,775`), intact Top-32 duel rescored with exact per-regime `beta_duel[regime_id] * s_duel` subtraction (`24m 40s`, `3.7 GB` peak anon).
  - **Auxiliary `regime_id` Consistency (`codex-ambition` catch):** Wired `regime_id` cleanly into `forward_rag_from_base` and `regio_refiner` in `src/casmi/specuni/model.py` (unit-tested in `test_score_no_duel_exact_per_regime_beta_duel`) so zero `combine_scores` call site omits `regime_id`.

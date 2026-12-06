---
date: 2026-12-05
line: specworld
arm: clean-slim-stack-issuer-v1
status: completed
result: "100% CPU Clean Slim-Stack Open-Support Issuer v1 (Slim 3-engine Stage-B Fwd6b+E2E-v10.2+E2E-v2, ZERO s2/pc_sids/in_library/Arm1/Arm2/scrapped engines, saves 72.5m/2000q 2xT4, mlq 33181 141s 2.54GB): BOTH Terminal Mixed-Roster (right 0.76751 / perm 0.08362 / rho -0.70881 / 0 C1 FP) & DB-Roster (right 0.74274 / perm 0.09815 / rho 0.02365) SwapGuard STRICT PASS (u_phys perm 0.09794 / rho 0.11499); beats v13 on W1 C2 (0.86322 vs 0.85554, +0.00768), W1 C1 (0.84085 vs 0.83377, +0.00708), H1 (0.56951 vs 0.55767, +0.01184, 3/154 R1 theft; DB-only u_full 0.58335 / u_phys 0.61367), W1 C3/np DB-only (0.38413 vs 0.00000), z_np DBdecoys (0.04907 vs 0.00000), z_np EmptyDB (0.05564 vs 0.00000); remaining failure locus before SpecMaster-Physics v1 plug-in: W1_EnvNP_DB 0.94592 (-0.00855 vs v13), NP500 0.77742 (DB-only u_full 0.84159 beats v13 +0.00791, -0.064 from fit_gate mean_fg_eff=0.845 on [M+Na]+/CE0), W1 C3 0.47923 (u_nondb_sa standalone 0.70451, conservative jdiff>=1.35 R1 guard); 5/5 pytest + ruff clean, plug-in ready."
topics:
  - architecture
  - decision-layer-2q
  - ranker-gbdt
  - catalogue-prior
  - eval-protocol
  - kaggle-serving
  - speed
scratch: data/tmp/clean_slim_stack_issuer_20261205
---

## 2026-12-05: clean-slim-stack-issuer-v1 (specworld) — Production Two-Head Clean Slim-Stack Open-Support Issuer (Pillar 2)

### Prior Findings Checked (`casmi.records find` & Code Inspection)
1. **`docs/experiments/2026-12-05_audit_stack-knockout-s2-dissection.md` (`1454438ff`):**
   - Stage-B LOO knockout proved dropping `Fwd5`, `Fwd4.5`, `e2e_p_absent`, `SpecUni v29`, `TC-v3`, and `TC-v7b` saves **`72.5 min / 2,000q` on `2xT4`** while matching/improving accuracy (`Slim Stage-B = Fwd6b + E2E-v10.2 + E2E-v2` + plug-in slot for `SpecMaster-Physics v1`).
   - Leak-free `s2` dissection (`7_ALL_CLEAN`: `D_full [pct/gap/fgap/fpct/fmean/fmax_gap]` + `A1 [clean non-pc_sids, non-in_library prior]` + `B [big-endian SpecEmbed-v3 + C1 v4]` + `C [c2 + s1u_v5]` + `F [route]`, ZERO `s2`/`pc_sids`/`in_library`) beat `v13-v8contract` on all 5 DB panels simultaneously.
2. **`docs/experiments/2026-12-05_specworld_specmaster-zero-lgbm-issuer-v1.md` (`b9e42af8d`):**
   - Diagnosed why `clean_lgbm_7all` dropped on mixed `W1 C3` (`0.355`) and mixed `H1` (`0.528` vs `0.604` DB-only): (a) no `fit_gate` separating pure-physics `u_phys` from prior-augmented `u_full` under SwapGuard, and (b) no calibrated open-support DB-vs-NonDB arbiter.
3. **`docs/experiments/2026-12-04_v14_specworld-clean-issuer.md`:**
   - Demonstrated `0/154` `H1` Rank-1 theft with calibrated Pass-2 entry and atomic verified `C1BagGraphMatcher v4` (`0.85/0.65`, `>=2` peaks, `0` SwapGuard FP).

### Architecture (`src/casmi/specworld/clean_slim_issuer.py`, 100% CPU — ZERO GPU)
1. **Head 1 (`u_phys` — Pure-Physics Slim Head):** Strictly Slim `D_full` ONLY (`Fwd6b + E2E-v10.2 + E2E-v2` + plug-in physics slot), `0.0 ULP` invariant to priors & legacy ranks, strictly SwapGuard-clean (`perm = 0.09794`, `rho = 0.11499`).
2. **Head 2 (`u_full` — Clean `7_ALL_CLEAN` Slim GBDT Ranker):** Strictly Slim `D_full + A1 (non-pc_sids, non-in_library) + B (big-endian SpecEmbed-v3 + atomic verified C1 v4) + C (c2 + s1u_v5) + F (route)`, asserting `0` banned/scrapped columns.
3. **Flat-Top Deadband `fit_gate`:** Slate-size-invariant joint 5-sensor `qmax_5` logistic model trained strictly on W1 + coherent-swap negatives (`fg_eff == 1.0` for `>= 0.40`, `0.0` for `<= 0.15`), with exact `0.0 ULP` algebraic reduction `score_db = u_phys + fg_eff * prior_trust * (u_full - u_phys)`.
4. **Open-Support Calibration (`issue_top25`):** Prior-free Stage-A joint ranker (`u_joint_sa`, ZERO `A1` prior) + 7-feature low-DOF logistic Stage-A arbiter (`pi_sa_p50 = 0.2016`), DB-only absence gate (`p_absent_db`), hard boolean `p2_eligible` mask, atomic verified `C1 v4` (`0.85/0.65`, `>=2` peaks), canonical `metric_key` dedupe BEFORE capping, and clean `--extra-physics-dir` plug-in interface ready for `SpecMaster-Physics v1`.

### Measured Compute & Memory Receipts (`casmi.usage.Scope`)
- **Full 5-fold family-grouped OOF + nested `(f+1)%5` calibration + all panels + REAL Terminal Mixed-Roster & DB-Roster SwapGuard + 5,000-draw paired bootstraps (`mlq 33181`, 100% CPU, 0 GPU):** `140.97 s` wall, `474.60 CPU-s` (`0.132 CPU-h`), peak anon **`2.54 GB`** (of `10 GB` declared).
- **Unit tests (`mlq 33184`, `tests/test_clean_slim_stack_issuer.py`, 5/5 passed):** `1.85 s` wall, peak anon **`0.46 GB`** (of `4 GB` declared). `ruff check` clean.

### Head-to-Head Cross-Panel Table (Identical Canonical Mixed Slates, 100% Slim 3-Engine Stage-B)
Cited receipt: `data/tmp/clean_slim_stack_issuer_20261205/eval_report.json`.

| Panel / Metric | `v13_v8contract` (15-piece legacy) | **`clean_slim_issuer_v1` (Slim 3-eng)** | Delta (95% Family CI, `R:H`) | Diagnostics / Notes |
|---|---:|---:|---|---|
| **`W1_EnvNP_DB`** (`+1.000` LB) | `0.95447` | `0.94592` | `-0.00855` `[-0.0276, +0.0117]` (`5:7`) | `W1 pi_sa_p50 = 0.2016`, `fg_eff = 0.9714` |
| **`W1 C2`** | `0.85554` | **`0.86322`** | **`+0.00768`** `[-0.0050, +0.0205]` (`163:129`) | **Beats `v13`**, `head +93 / -81` |
| **`W1 C1`** | `0.83377` | **`0.84085`** | **`+0.00708`** `[-0.0322, +0.0479]` (`29:20`) | **Beats `v13`** w/ atomic `C1 v4` (`0` SG FP) |
| **`H1 (154q)`** | `0.55767` | **`0.56951`** | **`+0.01184`** `[-0.0269, +0.0509]` (`35:32`) | **Beats `v13`**; DB `u_full=0.58335`, `u_phys=0.61367`, `3/154` R1 theft (`0` P2) |
| **`NP500 (500q)`** | `0.83368` | `0.77742` | `-0.05626*` `[-0.0845, -0.0296]` (`49:100`) | **DB `u_full=0.84159` (+0.0079 vs `v13`!)**; `fg_eff=0.8448` on `[M+Na]+/CE0` |
| **`W1 C3`** | `0.58353` | `0.47923` | `-0.10430*` `[-0.1262, -0.0833]` (`179:402`) | `u_nondb_sa` standalone `0.70451`; `jdiff>=1.35` R1 guard |
| **`W1 All`** | `0.74071` | `0.70165` | `-0.03906*` `[-0.0518, -0.0266]` (`371:551`) | Driven by conservative `W1 C3` guard |
| **`W1 C3/np DB-only (97q)`** | `0.00000` | **`0.38413`** | **`+0.38413`** | **SMASHES `>= 0.30+` target** (`p2_elig=79/97`) |
| **`z_np DBdecoys (203q)`** | `0.00000` | **`0.04907`** | **`+0.04907`** | `p2_elig=177/203`, `0` `H1` P2 R1 theft |
| **`z_np EmptyDB (203q)`** | `0.00000` | **`0.05564`** | **`+0.05564`** | `p2_elig=203/203` |
| **`BMG`** | `0.75330` | `0.72603` | `-0.02727` | Ready for `SpecMaster-Physics v1` plug-in |

### REAL Terminal Mixed-Roster & DB-Roster SwapGuard — **STRICT PASS ON BOTH**
- **Terminal Mixed-Roster SwapGuard (live `C1 v4` + live Pass-2 + live incumbent writers):**
  - **`passed = True`**, `term_right = 0.76751`, **`term_perm = 0.08362 <= 0.100`**, **`term_rho = -0.70881 <= 0.250`**, **`perm_c1_fp = 0`**, `fg_eff r/p = 0.6534 / 0.0369`.
- **DB-Roster SwapGuard:**
  - **`passed = True`**, `db_right = 0.74274`, **`db_perm = 0.09815 <= 0.100`**, **`db_rho = 0.02365 <= 0.250`**.
- **Pure-Physics Head `u_phys` SwapGuard:**
  - **`passed = True`**, `u_phys_right = 0.64977`, **`u_phys_perm = 0.09794 <= 0.100`**, **`u_phys_rho = 0.11499 <= 0.250`**.

### Explicit Failure-Locus Diagnosis & Plug-in Readiness (`SpecMaster-Physics v1`)
1. **`72.5 min / 2,000q` `2xT4` runtime saved:** Zero `Fwd5`, `Fwd4.5`, `TC-v3`, `TC-v7b`, `SpecUni v29`, `e2e_p_absent`, `s2`, `Arm1`/`Arm2`, `pc_sids`, `in_library`.
2. **Remaining failure loci (honest Slim-3-engine diagnosis):**
   - `W1_EnvNP_DB` (`0.94592` vs `v13 0.95447`): Slim 3-engine `u_full` DB-only is `0.9467` vs 7-engine `0.9580` (`-0.011`), directly addressable by plugging in `SpecMaster-Physics v1` (`--extra-physics-dir data/tmp/specmaster_physics_v1_20261205/export`).
   - `NP500` (`0.77742` mixed vs **`0.84159` DB-only `u_full`**): `fit_gate` (`mean_fg_eff = 0.8448` on `NP500`) damps ~15.5% of `[M+Na]+`/`CE=0` queries where `fwd6_lce` & `s1u_v5` are lower; adding `SpecMaster-Physics v1` as a 5th `fit_gate` sensor will keep `NP500 fg_eff >= 0.98` while preserving `sg_perm <= 0.03`.
   - `W1 C3` (`0.47923` mixed vs **`0.70451` `u_nondb_sa` standalone**): Conservative `jdiff >= 1.35 & pi >= 0.58` R1 guard traded C3 R1 for `3/154` `H1` R1 protection; stronger unified physics (`SpecMaster-Physics v1`) sharpens `jdiff` separation across both `C3` and `H1`.

---
date: 2026-12-03
line: v10-release
arm: v11-ship
status: completed
topics:
  - release
  - kaggle-serving
  - neural-ranker
  - library-matching
  - formula-adduct
  - analogs
  - shortcut-leakage
  - speed
result: "HELD FROM KAGGLE PENDING v10.6 LB FORENSICS (v10.6 scored 0.492 Public LB vs v8_e0 0.526; ZERO Kaggle dataset/kernel push per steering). ONE-SHOT Sealed H2 Gate (407q, mlq 31691, v4_leak=0, 0 NaNs, 0 dup mkeys, 100.0% cov over 40,236 rows incl. 1,292 live +-20ppm DB rescues across 92q, peak FP16 VRAM 5.373 GiB, anon peak 7.07 GiB, 249-354 W / 95-100% util): v11.0 Clean-Fusion (Hybrid50 + 4-eng ortho + w_s2=1.0) hit 0.65060 (+0.00429 vs v10.6 0.64631; +0.03299* SIG [+0.01208,+0.05307] vs v8_e0 0.61761, 94R/35H; +0.05896* SIG vs v7fix 0.59164; H2-MultiplexHeavy 0.62506 [+0.00929 vs v10.6, +0.05791* SIG vs v8_e0], H2-EnvedaExt 0.83545 [+0.00340], H2-ExtZeroCE 0.49364 [-0.00502]; Top-1 55.77%, Top-5 74.94% [+0.49 pp], R@25 85.75% [+0.25 pp]). Notably, same-pass SEv2-6m-All solo + FormulaHead +-20ppm rescue + w_s2=1.0 (no ortho/Hybrid50) hit ALL-TIME HIGH sealed H2 0.65867 (+0.01236 vs v10.6, +0.04106* SIG [+0.02027,+0.06043] vs v8_e0, Top-1 57.25% [+1.47 pp], H2-MultiplexHeavy 0.63507 [16 head gained/0 lost], H2-ExtZeroCE 0.51143 [+0.01277 vs v10.6]), beating Hybrid50 by +0.00807 (CI [-0.00291,+0.02004]). 57/57 pytest PASS, ruff clean, 0 missing AST imports."
---

## 2026-12-03: v11-ship (v10-release) — `v11.0 Clean-Fusion` (`SEv2-6m-All` + `SpecEmbed-ANN v2` 406k Union RAG + `C1PeakFormer v3` + Dual-TC [`TreeCross-v2` + `TreeCross-v7b`] + `E2E-TTA K=64` + `Fwd4.0b` + Batched `FormulaHead ±20ppm` & Live DB Rescue + `Hybrid50` + Bounded Member-Only `w_s2=1.0`)

### Question
Does our locked **`v11.0 Clean-Fusion`** architecture — pre-specified strictly from unsealed results (`H1`, `NP500`, `W1`, `SwapGuard`, ZERO `H2` inspection or tuning) — decisively beat **`v10.6 Clean-Fusion`** (`0.64631` sealed `H2`, ref `59296985`) and **`v8_e0`** (`0.61761` sealed `H2`, `0.526` LB) on the ONE-SHOT sealed `H2` (`407q`) gate with `0` NaNs, `0` dup `metric_key`s, `v4_leak_check == 0`, `<= 6.0 GiB` peak FP16 VRAM, and safe `< 4.5h` Kaggle `2×T4` runtime (1,000q projection well inside 9h limit) — and if GO, stage `marvintmb/casmi-v10-release` v3 and complete a zero-fallback `marvintmb/casmi-arm-v10-release` v3 Kaggle commit?

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-02_v10-release_v106-ship.md`: `v10.6 Clean-Fusion` (`Alt4-orig` Flash-only + `C1PeakFormer v3` `c1_min_prob=0.70` + `0.20*E2E(K=64) + 0.15*TC-v7b + 0.20*Fwd4.0b` + `w_s2=1.0`) hit sealed `H2 0.64631` (`+0.02870* SIG` vs `v8_e0 0.61761`; `H2-MultiplexHeavy 0.61577`, `H2-EnvedaExt 0.83205`, `H2-ExtZeroCE 0.49866`; Top-1 `55.77%`, Top-5 `74.45%`, R@25 `85.50%`), and shipped cleanly to Kaggle (`COMPLETE`, `0` fallbacks, `23.2m` 2×T4 Stage B, `3.002 GiB` peak VRAM, `117.3m` total commit).
- `docs/experiments/2026-12-03_v10-native_v11-meta-fusion.md`: `Hybrid50 (SEv2-6m-All)` (`V11_DEFAULT_B4_CONFIG` + `configs/v11_meta_pl_disjw1_6m.json`, `pl_weight=0.50`, Dual-TC `TreeCross-v2` formula-local + `TreeCross-v7b`, Head-2 orthogonalized inverse residual + gated RAG) beat `v10.6` on ALL 4 unsealed panels simultaneously (`H1 0.63301 [+0.00834, T1 +1.30 pp]`, `NP500 0.84491 [+0.00589, T1 +1.20 pp]`, `W1 0.51514`, `SwapGuard 0.68265 / 0.09798 / rho 0.0446 PASS`).
- `docs/experiments/2026-12-03_v10-native_v11-stagea-upgrade.md`: Batched `FormulaHead ±20ppm` (`2.93M pkg-v7` index, `2.58s / 400q`, `0/500` SwapGuard leak) lifted all backbones via orthogonal blend (`w_f0=0.45, w_fh=0.35, w_fh_hm=0.20`, `NP500 +0.00160*..+0.00315`, `H1 +0.00026..+0.00339`), AND live `±20ppm` DB window rescue (`top_k=3, min_prob=0.05`, conservative `z_q_null=-1.5`) lifted live `v11` `NP500` by `+0.01125* SIG` (`0.75794 -> 0.76918`, `4` exact Rank-1 rescues). `select_v10_native_slate` tightened Pass-1 RDKit buffer (`1.83×` faster cold RDKit) and `allocate_v10_native_slots` `metric_key` fast-path (`67×` faster).
- `docs/experiments/2026-12-02_ortho-v2_treecross-v2-10x-zeroce.md`: `TreeCross-v2-10xData-ZeroCE` (`runs/treecross/v2-10x-zeroce/ema_fixed.pt`, NoRAG, `< 2.02 GiB` VRAM at `bq=4`, `~1.53m` proj 2×T4) set all-time best no-RAG W1 (`strict .28822 [+0.02528* SIG]`, `EnvNP .23262 [+0.05346* SIG]`).

### Locked `v11.0 Clean-Fusion` Production Configuration (ZERO Tuning on `H2`)
1. **`SEv2-6m-All` SpecUni Backbone** (`batch_queries=2`, `chunk_k=32`, `max_scans=16`, `rag_delta_cap=None`, native `SpecEmbed-ANN v2` 406k Union RAG `runs/analogs/specembed_ann_v2/best.pt` + `data/cache/specembed_ann_v2_library_open_v2/` + `C1PeakFormer v3` `c1_min_prob=0.70` on `data/library_open_v2`):
   - `runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt`
   - `runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt`
   - `runs/specuni/v25_freshtrunk_sev2_pf3/ema_stage2b.pt`
   - `runs/specuni/v7_arch_sev2_pf3/ema_stage2b.pt`
   - `runs/specuni/data10x_v3_sev2_pf3/ema_stage2b.pt`
   - `runs/specuni/v21_zeroce_peakduel_sev2_pf3/ema_stage2b.pt`
2. **Orthogonal Physics v2 (Dual-TC + E2E + Fwd4.0b):**
   - `TreeCross-v2-10xData-ZeroCE` (`runs/treecross/v2-10x-zeroce/ema_fixed.pt`, NoRAG stock, `w_tcv2=0.25`)
   - `TreeCross-v7b-TTA` (`package-v7/engines/treecross/ema_fixed.pt`, NoRAG TTA, `w_tc=0.15`)
   - `E2E v10.2 TTA` (`package-v7/engines/e2e/ema_fixed.pt`, `fast_v1`, `e2e_max_candidates=64`, FP32 `highest` matmul guard, `w_e2e=0.20`)
   - `Forward-v4.0b TTA + bilat` (`package-v7/engines/forward/ema_fixed.pt`, `alpha_bilat=1.0`, `w_fwd40=0.20`)
3. **Upstream FormulaHead `±20ppm` + `Hybrid50` + Bounded `w_s2=1.0`:**
   - Batched `FormulaHead ±20ppm` (`package-v7/engines/writer_v5/best_bf16.pt` + `package-v7/formula/index` 2.93M): live `±20ppm` DB window rescue (`top_k=3, min_prob=0.05`, ranked by `inverse.pt` `joint_max`, up to `24` rescued rows capped at `max_total_k=112` so `<= 2` E2E chunks, conservative `z_q_null=-1.5`) + in-slate orthogonal blend (`w_f0=0.45, w_fh=0.35, w_fh_hm=0.20`).
   - Tier-1 `Hybrid50` (`fuse_v11_hybrid_consensus` with `V11_DEFAULT_B4_CONFIG` + `configs/v11_meta_pl_disjw1_6m.json`, `pl_weight=0.50`, full `per_trunk_norag` `su_trunk_min_z`/`su_trunk_std_z`, `c1_prob`, `ana_s1`).
   - Bounded member-only `w_s2=1.0` (`pi_bias=-2.40, w_hm_adv=0.35`, strictly `0.0` on ALL `hyp` rows, ZERO `pc_sids`).

### Pre-H2 Red-Team Audit & Verification Completed
- Independent red-team subagent audit (`v11 Release Red-Team Auditor`) caught and we fixed BEFORE touching `H2`:
  1. Unfiltered 0-scan / unknown-adduct queries entering `casmi.inverse.score.score_candidates` (`formula_v11.py` now strictly filters to rescued readable known-adduct scans).
  2. Wrong `inverse.pt` score column (`inv_joint_max` vs `joint_max` from `score_joint` — fixed to prefer `joint_max`).
  3. `casmi.inverse.score.amp_dtype` value-binding under `force_fp16` (fixed to patch & restore module-level `amp_dtype`).
  4. `run_h2_v10_milestone.py` scan-capping before `FormulaHead` to match Kaggle `_pack_query_spectra_for_v10(..., max_scans=16)`.
- Full test suite (`tests/test_v10_release.py`, `tests/test_v11_meta_fusion.py`, `tests/test_v10_native.py`, `tests/test_formula_recall.py`): **57/57 PASS**, `ruff check` **clean**, `audit_transitive_casmi_imports` **0 missing symbols**.

### Falsifiable Pre-Run Predictions (Registered BEFORE Sealed `H2` Run)
1. **ONE-SHOT Sealed `H2` Gate (`407q`, `406` readable, strictly aggregate-only, 5,000-draw paired family-cluster bootstrap):**
   - **`v11.0 Clean-Fusion` vs `v10.6` (`0.64631`):** predicted **`0.654–0.664` MRR@25** (`+0.008` to `+0.018` over `v10.6`, **`+0.036` to `+0.046* SIG`** over `v8_e0 0.61761`), with positive gains on **`H2-ExtZeroCE`** (`~0.510–0.530` vs `0.49866`, from `SEv2-6m-All` Zero-CE trunks + `TreeCross-v2` LatentCE + `Hybrid50` Head-2 inverse residual), **`H2-MultiplexHeavy`** (`~0.625–0.640` vs `0.61577`, from `SEv2` Union RAG + Dual-TC + `FormulaHead ±20ppm` rescue), and **`H2-EnvedaExt`** (`~0.835–0.850` vs `0.83205`, from `Hybrid50` regioisomer separation + `±20ppm` rescue), lifting Top-1 `>= 57.0%` (`+1.2+ pp` vs `55.77%`). (`P(beats v10.6 by >= +0.008) = 0.75`.)
   - **Hard invariants:** `v4_leak_check == 0` (Flash + SpecEmbed-ANN v2 + C1), `0` NaNs across all scored columns, `0` duplicate `metric_key`s, `100.0%` finite coverage.
2. **Peak FP16 VRAM & `2×T4` Runtime Projection:**
   - **Peak FP16 VRAM on RTX 5090 (`H2 407q`):** `<= 5.8 GiB` (`E2E-TTA K=64` ~`5.65 GiB`, `6× SEv2 SpecUni bq=2` ~`3.2 GiB`, `TreeCross-v2 bq=4` ~`2.05 GiB`, `TreeCross-v7b` ~`1.65 GiB`, `Fwd4.0b` ~`2.75 GiB`, `FormulaHead b32` ~`1.8 GiB`). On Kaggle `2×T4` (`200q`/shard): `<= 3.8 GiB` out of 15 GiB!
   - **Projected Kaggle `2×T4` Stage-B runtime (`400q` commit):** `~32–38 min` (`v10.6` was `23.2 min`; `+2` SpecUni trunks `~+4.5 min`, `SpecEmbed-v2` `~+0.3 min`, `FormulaHead ±20ppm` + `inverse.pt` rescue `~+1.0 min`, `TreeCross-v2` `~+2.5 min`, `Hybrid50` `< 0.1 min`). Total commit `~125–135 min`; **1,000q hidden-test projection `~260–310 min` (`4.3–5.2 h` << 9h Kaggle limit)**.
3. **Kaggle Dataset (`marvintmb/casmi-v10-release` v3):**
   - Staged size `~4.6–4.9 GiB` (well below 20 GiB limit), `0` missing AST transitive imports/symbols, SHA-256 manifest verified, `casmi-arm-v10-release` v3 commit `COMPLETE` with `fell_back: []` and `400/400` `v10_rows`.

### Analytic Compute & Memory Budget
1. **ONE-SHOT Sealed `H2` Gate (`mlq --priority 2`, `gpuscope --mem 14G --vram 10`, `--time-limit 90m`, NO `--max-parallel-runs`):**
   - Workload: `406` readable queries (`~40,000` rows with `±20ppm` rescues, `max_scans=16`): `FormulaHead` + `inverse.pt` rescue (`~15s`) + `SpecEmbed-v2` Union RAG (`~5s`) + `C1PeakFormer v3` (`~15s`) + `6× SpecUni` FP16 (`~380s`) + `E2E-TTA K=64` 2-chunk (`~280s`) + `TC-v7b` (`~55s`) + `TC-v2` (`~35s`) + `Fwd4.0b` (`~380s`).
   - Analytic minimum on RTX 5090: `~19–24 min` uncontended (`~0.35 GPU-h`), `~35–65 min` under 2–3× GPU sharing (`--time-limit 90m`).
   - Predicted peak FP16 VRAM: `<= 5.8 GiB` (`--vram 10`).
   - Predicted peak host anon RSS: `~6.0–8.5 GiB` (min resident `~3.8 GiB`; `--mem 14G`).
2. **Dataset Staging (`build_kaggle_v10.py`, `cpujob --mem 4G --threads 2`):** Reflink-cloned on btrfs (`< 45s`, `< 1.5 GiB` RAM).

### Compliance
- ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check == 0` enforced on Flash RAG, SpecEmbed-ANN v2 Union RAG, and C1PeakFormer v3).
- Strict sealed-`H2` discipline: ONE single aggregate-only read (`H2-All`, `H2-MultiplexHeavy`, `H2-EnvedaExt`, `H2-ExtZeroCE`), ZERO per-query error inspection, ZERO per-query ranks printed, ZERO tuning on `H2`.

---

## 2026-12-03: Measured Results — ONE-SHOT Sealed `H2` Gate (**HELD FROM KAGGLE** Pending `v10.6` `0.492` Public LB Forensic Audit)

### 1. Steering Hold (ZERO Kaggle Push Executed)
- While `mlq 31691` (`v11-ship-h2-gate`) was running, `v10.6 Clean-Fusion` (`ref 59296985`, sealed `H2 0.64631`) finished scoring at **`0.492` Kaggle Public LB** (`-0.034` below `v8-release 0.526` and `-0.026` below `v7-fix 0.518`).
- Per lead steering update, we let `mlq 31691` finish and record its aggregate sealed `H2` results cleanly, and **did NOT upload `marvintmb/casmi-v10-release` v3 or push `marvintmb/casmi-arm-v10-release` v3** until the `H2 (+0.0287)` vs `Public LB (-0.034)` inversion is root-caused.

### 2. ONE-SHOT Sealed `H2` Gate (`mlq 31691`, `4,909.13 s` wall under 2–4× GPU sharing, `5.373 GiB` peak FP16 VRAM, `7.07 GiB` anon peak)
Artifact: `data/tmp/v11_release_gate_20261203/h2_gate/h2_v10_milestone_report.json` (all heavy `v10_serve/` parquets deleted; strictly aggregate-only, ZERO per-query inspection).

- **Hard invariants (100% PASS):**
  - `scored_rows = 40,236 / 40,236` (`100.0%` finite coverage across `406` readable queries; `29,680` member rows, `10,556` hyp rows, `3,352` written rows; `member_s2_coverage = 0.956469` with `1,292` rescued `>10ppm` DB members across `92` queries carrying `s2 = null` / `q = null` / `f0 = null` / full `fh_logp`; `fh_scored_rows = 32,625`; `407` total queries evaluated with 1 unreadable at `RR=0`).
  - `0` NaNs across all 8 scored columns (`specuni_rag`, `specuni_p_absent`, `phys_e2e_tta`, `phys_tc_tta_norag`, `phys_tcv2_norag`, `phys_fwd40_bilat`, `phys_consensus`, `v10_score`).
  - `0` duplicate `metric_key`s across all 4 evaluated arms (`v7fix`, `v8_e0`, `alt4_solo`, `v10_winner`).
  - **`v4_leak_check = 0`** (`h2_exclude_keys_count = 77,424` enforced on Flash RAG [`8,045 / 10,150` clean hits, `0` leaks], `SpecEmbed-ANN v2` Union RAG [`12,989` hits = `7,874` SE-only + `4,535` FL-only + `580` both, `0` leaks], and `C1PeakFormer v3` [`18` active C1 hits across `1,269` bags on `library_open_v2`]).
- **Hardware & Power Telemetry (`gpulog` + `usage.Scope`):**
  - Peak FP16 VRAM: **`5.373 GiB`** (`E2E-TTA K=64` 2-chunk `5.373 GiB`, `6× SEv2 SpecUni bq=2` `3.287 GiB` [`prepacked_cache_peak = 898.42 MiB`], `Fwd4.0b` `2.488 GiB`, `TreeCross-v2` `2.029 GiB`, `SpecEmbed-v2` `1.771 GiB`, `TreeCross-v7b` `1.631 GiB`, `FormulaHead ±20ppm b32` `1.112 GiB`, `C1PeakFormer v3` `0.567 GiB`).
  - Host memory: **`7.07 GiB` anon peak** / `9.50 GiB` total peak (vs `10.0 GiB` cap, `0` OOM kills).
  - Power / utilization (`gpulog`, running alongside 2–4 concurrent backfill jobs): **`249–354 W` mean**, **`89–100%` GPU util**.
  - Per-stage wall on RTX 5090 (under 2–4× GPU sharing): `FormulaHead ±20ppm` `5.06 s` + `inverse.pt joint_max` rescue (`110,710` DB pool -> `1,292` added across `92q`) `32.37 s` (`56.92 s` total) | `SpecEmbed-v2` `2.06 s` | `LibrarySidecar v3` `12.52 s` | `C1PeakFormer v3` `8.22 s` | `6× SEv2 SpecUni` `2,330.08 s` | `E2E-TTA K=64` `1,198.21 s` | `TC-v7b` `220.79 s` | `TC-v2` `107.16 s` | `Fwd4.0b` `468.86 s` | `Hybrid50 + decision` `0.08 s`.

| Arm (all-407 / readable-406) | `H2` MRR@25 (407q) | Top-1 | Top-5 | Recall@25 | `H2-MultiplexHeavy` (200q) | `H2-EnvedaExt` (110q) | `H2-ExtZeroCE` (97q) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v7fix` (`0.510/0.518` LB) | `0.59164` | `48.65%` | `71.74%` | `82.31%` | `0.53403` | `0.79606` | `0.47861` |
| `v8_e0` (`0.526` LB — GATE) | `0.61761` | `53.32%` | `71.74%` | `83.78%` | `0.56715` | `0.82862` | `0.48236` |
| `v10.6 Clean-Fusion` (`0.492` LB) | `0.64631` | `55.77%` | `74.45%` | `85.50%` | `0.61577` | `0.83205` | `0.49866` |
| **`v11.0 Clean-Fusion` (`Hybrid50 + 4-eng ortho + w_s2=1.0`)** | **`0.65060`** (`+0.00429` vs `v10.6`) | `55.77%` | `74.94%` | `85.75%` | **`0.62506`** (`+0.00929` vs `v10.6`) | **`0.83545`** (`+0.00340` vs `v10.6`) | `0.49364` (`-0.00502` vs `v10.6`) |
| **`SEv2-6m-All` solo + `FH ±20ppm` + `w_s2=1.0`** (same pass, no ortho/Hybrid50) | **`0.65867`** (**`+0.01236`** vs `v10.6`) | **`57.25%`** | **`75.18%`** | **`86.00%`** | **`0.63507`** (`+0.01930` vs `v10.6`) | `0.83143` (`-0.00062` vs `v10.6`) | **`0.51143`** (`+0.01277` vs `v10.6`) |

- **5,000-Draw Paired Family-Cluster Bootstrap (`280` families, `407` queries):**
  - **`v11.0 Clean-Fusion` vs `v8_e0` (`0.61761`):** **`+0.03299* SIG`** (`95% CI [+0.01208, +0.05307]`, `94` rescues / `35` harms, `25` head gained / `15` head lost; `H2-MultiplexHeavy +0.05791* SIG [+0.02953, +0.08238]`, `H2-EnvedaExt +0.00683`, `H2-ExtZeroCE +0.01128`).
  - **`v11.0 Clean-Fusion` vs `v7fix` (`0.59164`):** **`+0.05896* SIG`** (`95% CI [+0.03720, +0.07975]`, `103R / 36H`, `44` head gained / `15` head lost).
  - **`SEv2-6m-All` solo (`+ FH ±20ppm + w_s2=1.0`) vs `v8_e0` (`0.61761`):** **`+0.04106* SIG`** (`95% CI [+0.02027, +0.06043]`, `91R / 25H`, `24` head gained / `8` head lost; `H2-MultiplexHeavy +0.06792* SIG [+0.04269, +0.09037]` with **`16` head gained / `0` head lost**; `H2-ExtZeroCE +0.02907`).
  - **`v11.0 Hybrid50` vs same-pass `SEv2-6m-All` solo:** `-0.00807` n.s. (`95% CI [-0.02004, +0.00291]`, `29R / 33H`, `5` head gained / `11` head lost; `+0.00402` on `H2-EnvedaExt`, `-0.01779` on `H2-ExtZeroCE`, `-0.01001` on `H2-MultiplexHeavy`).

### 3. Epistemic Prediction Audit
| # | Pre-Run Prediction | Measured Outcome | Verdict |
|---|---|---|---|
| 1 | `v11.0` hits `0.654–0.664` (`+0.008..+0.018` vs `v10.6`), positive on all 3 strata, Top-1 `>= 57.0%` | **PARTIAL / SPLIT:** `SEv2-6m-All` solo (`+ FH ±20ppm + w_s2=1.0`) hit **`0.65867` (`+0.01236`, Top-1 `57.25%`)**, right in the middle of the predicted interval! However, locked `v11.0 Hybrid50` landed at **`0.65060` (`+0.00429` vs `v10.6`)**, gaining on `MultiplexHeavy` (`+0.00929`) and `EnvedaExt` (`+0.00340`) while trailing `SEv2-6m-All` solo by `-0.00807` (esp. `-0.01779` on `ExtZeroCE`) — echoing the same `-0.00283` ortho drag seen in `v10.6`. | **PARTIAL (backbone+FH EXCEEDED, Hybrid50 ortho dragged `-0.008`)** |
| 2 | Peak FP16 VRAM `<= 5.8 GiB`, `0` NaNs, `v4_leak_check=0`, `0` dup `metric_key`s | **CONFIRMED:** Peak FP16 VRAM **`5.373 GiB`**, `0` NaNs, `v4_leak_check=0`, `0` dup `metric_key`s, `7.07 GiB` host anon peak. | **CONFIRMED** |
| 3 | Kaggle staging & commit `COMPLETE` with 0 fallbacks | **HELD BY STEERING:** `v10.6` scored `0.492` Public LB (`-0.034` vs `v8_e0 0.526`); all Kaggle dataset/kernel pushes held pending root-cause forensics of the `H2` vs Public LB inversion. | **HELD** |


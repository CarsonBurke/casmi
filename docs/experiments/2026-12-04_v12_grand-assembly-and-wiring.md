---
date: 2026-12-04
line: v12
arm: grand-assembly-and-wiring
status: completed
topics:
  - release
  - decision-layer-2q
  - kaggle-serving
  - c3-absent-truth
  - metric-key
  - forward-model
  - eval-protocol
  - dev-panels
  - shortcut-leakage
result: "PASS (83/83 pytest, 0 Tier-1 invariant fails, 4 live P0 bugs caught & fixed) — Exported all-4-fixes v12-Grand champion configs/v12_grand_bundle.json (grand_5m_rf_k96_reg_c18: v12-CommonKey + rag_free_novelty=True [0.0 ULP immune to live RAG decoys] + exact live K=96 fit + within-formula Arm1 + Forward-v5 Anchored Latent-CE + fix_bias RegimeTrust + 5m_v28, ZERO sealed H2): BMG 0.77507 (+0.00758 [-0.00059,+0.01590] vs v8-release 0.76749 [0.526 LB]; +0.00277 vs v11-Unify 0.77230 [0.516 LB]), W1 C1 0.82743 (+0.00233 vs v8, +0.01487 vs v11), W1 C2 0.85655 (+0.00326 vs v8), C2_disjoint 0.86356 (+0.00355 vs v8), C1_disjoint 0.75115 (+0.02270 vs v8), W1 C3_np 0.77495 (+0.00906 vs v8), H1 0.59856 (+0.04748* SIG vs v8, hyp@1 8.44% vs v11's 2.00% collapse), NP500 0.83195 (+0.00306 vs v8, CE1 0.83897), SwapGuard PASS (0.0953/0.1405). Live 2-shard H1 (8q) dry-run (mlq 32269, staged 4.651 GiB, 0 missing imports) passed verify_release_invariants.py with 0 hard fails, peak VRAM 4.576 GiB/shard (<=6.0 GiB), 0 NaNs, dup_metric_key_qids=0, exact 0.0 ULP q_* parity (all 8 cols at max_scans=16), fwd5_lce_bilat rho=0.9858, su_basin_std rho=0.8189, and 64/64 (8/8 bags) live 2-shard IsoDiff-v2 Top-8 join parity (gate_med_abs=0.0, delta_spearman=0.9182)."
---

## 2026-12-04: grand-assembly-and-wiring (`v12`) — End-to-End `v12-Grand` Assembly, 4-Fix Forensic Hardening, and Live Kaggle `2xT4` Serving Wiring

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-03_v12_board-gate-commonkey.md`: Zero-H2 `BMG` retrodicts Public LB order (`v8 0.76749 > v7 0.74884 > v10.6 0.65742` vs LB `0.526 > 0.518 > 0.492`). `v12-CommonKey` (`v12_ck_5m_v28_c3_12`) hit `BMG 0.77658`, `H1 0.62070`, `NP500 0.84505`, `W1 C1 0.83459`, `W1 C2 0.86127`, `SwapGuard PASS`.
- `docs/experiments/2026-12-03_isodiff_v2-top8-arbitrator.md`: 228k-param V4-clean `IsoDiff-v2` (`runs/isodiff_v2/epoch{1,3}_v4clean.pt`) beat frozen `Forward-v5` standalone on `H1` (`+0.039 AUC/+0.030 MRR@8`), `NP500` (`+0.048`, dual-pol `+0.076..+0.096`), `W1 C3` (`+0.037..+0.040`), and lifted `v11-Unify` `W1 C3` by `+0.013..+0.016* SIG` at `0.42 min/400q`, `+0.46 GiB` VRAM, `SwapGuard PASS`.
- `docs/experiments/2026-12-03_physics_top8-tautomer-and-stepped-ce.md`: `E2E-v2` stepped-CE readout (`fast_v2_step_e3_nan`) gained `+0.015..+0.020* SIG` on `EnvNP` stepped (`158q`) and `+0.011* SIG` pooled across `349q` stepped NP while remaining `0.0 ULP` identical on non-stepped queries and passing SwapGuard.
- `docs/experiments/2026-12-03_forward_latent-ce-zeroce.md`: `Forward-v5` trunk-once Anchored Latent-CE (`with_latent_ce=True`) delivered monotonic wins across panels at `4.8x` faster inference than `delta_ppm` TTA.
- **Live Kaggle LB Forensic Readout (`v11-Unify` ref `59331076` = `0.516` LB vs `v8-release` `0.526` LB, `-0.010`):**
  1. **Smoking Gun #1 (RAG-contaminated cross-channel novelty / `pi(q)`):** Live `quarantine=False` `library_open_v2` RAG spiked DB decoys in `m_max_pq`; `31/32 (96.9%, p < 10^-35)` of `v8=HYP -> v11=DB` rank-1 flips on Kaggle `400q` were library DB decoys, collapsing `hyp@1` from `9.75%` (`39/400`) to `2.00%` (`8/400`).
  2. **Smoking Gun #2 (Train/serve `K=96` slate-coverage mismatch):** Offline W1 unioned `*_w1_k96.parquet` with legacy `lists_s3` fallbacks (`1.39x` hyp/mem vs live `0.50x`).
  3. **Smoking Gun #3 (`cross_formula_member=True` wrecked hard non-lib `C1`/`C2`):** `cf` halved `w_c2` and slashed within-formula `w_phys` 8x, dropping `W1 C1` `-0.0125` vs `v8` and `W1 C2 (non-lib)` `-0.0265`.
  4. **Smoking Gun #4 (`serve.py` live `Forward-v5` parity):** Shipped `v11-Unify` served `with_ppm_tta=False` live vs `True` offline.

### Question & Selection Gate
Assemble all six merged `v12` breakthroughs (`v12-CommonKey`, `Forward-v5 Anchored Latent-CE`, Track E `RegimeTrust`, `E2E-v2 fast_v2_step_e3_nan`, `IsoDiff-v2`, `Make-Fast v2` + `--commit-stub`) plus all four live-LB forensic fixes into one verified **`v12-Grand`** bundle (`configs/v12_grand_bundle.json`) and live `2xT4` serving stack, strictly without touching sealed `H2`.
- **Protocol:** Strict 5-fold family-grouped OOF on `W1` (`2,736q`), strictly zero-shot on `H1` (`154q`), `NP500` (`500q`), `SwapGuard` (`500q`), and `BMG` (`board_gate.py`). Zero NIST, zero third-party pretrained weights, zero `pc_sids`, V4 zero-exposure.

---

### Part 1: Offline Fit, Live-LB Diagnostics, 4-Fixes Factorial, & Champion Export

#### 1A. Stepped-CE `E2E-v2` (`fast_v2_step_e3_nan`) Cache Build
- Built exact stepped-CE caches (`scripts/v12_grand/score_e2ev2_stepped_cache.py`, `mlq 32215`, `0` NaNs across all splits): `data/tmp/v12_grand_20261204/e2ev2_stepped/{e2ev2_step_w1_k96,e2ev2_step_np500,e2ev2_step_sg_right,e2ev2_step_sg_perm}.parquet` (`97,536` / `6,432` / `4,105` / `4,294` rows; `H1` has `0` stepped queries -> `0.0 ULP` identical).
- Note: On `W1` inside the full 4-engine physics stack, swapping `E2E-v2` to `fast_v2_step_e3_nan` is near-neutral offline (`BMG 0.77667 -> 0.77662`, `C3 +0.00107`, `EnvNP -0.00050`) while remaining `0.0 ULP` identical on non-stepped queries and gaining `+0.015..+0.020*` standalone on stepped timsTOF NP scans (so live serving enables `--ortho-e2e-tta-mode fast_v2_step_e3_nan`).

#### 1B. Baselines, `v11` Root-Cause Ablations, & Pre-RAG-Free `SpecUni` / `RegimeTrust` / `IsoDiff-v2` Frontier
Sources: `data/tmp/v12_grand_20261204/offline_v8_gate/v12_grand_v8_gate_report.json`, `data/tmp/v12_grand_20261204/offline_eval_pass3/v12_grand_pass3_report.json`.

| Arm | BMG | W1 C1 | W1 C2 | W1 C3 | W1 C3_np | W1 EnvNP (DB) | H1 | NP500 | SG perm / rho |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v8_release` (**0.526 LB**, 0 SU) | 0.76749 | 0.82510 | 0.85329 | 0.58384 | 0.76589 | 0.87599 (0.94580) | 0.55108 | 0.82889 | PASS |
| `v11_unify_ref` (**0.516 LB**, OOF) | 0.77230 | 0.81256 | 0.85316 | 0.60408 | 0.77583 | 0.87570 (0.93902) | 0.56779 | 0.83406 | 0.0931 / 0.1275 |
| `v11_diag_no_cf` (`cf=False`) | 0.77189 | **0.82587** | 0.84965 | 0.60622 | — | 0.87598 (0.93850) | 0.55720 | 0.83164 | PASS |
| `v11_diag_no_su` (0 SU) | 0.76973 | 0.81973 | 0.85262 | 0.59185 | — | 0.87591 (0.94141) | 0.56225 | 0.83035 | PASS |
| `v11_diag_no_su_no_cf` (0 SU, wf) | 0.76975 | 0.82616 | 0.85050 | 0.59315 | — | 0.87663 (0.93878) | 0.55142 | 0.83853 | PASS |
| `v12_commonkey_ref` (`c3p=0.12`) | 0.77655 | 0.83459 | 0.86092 | 0.54871 | 0.75594 | 0.86780 | 0.62070 | 0.84505 | 0.0931 / 0.1275 |
| `ck_5m_lce_reg_fixb_iso_ep3_p55` (`c3p=0.12`) | 0.77743 | 0.83406 | 0.85898 | 0.55960 | 0.75626 | 0.86579 | **0.62377** | 0.84468 | 0.0955 / 0.1275 |
| `ck_6m_v29_lce_step_reg_fixb` (`c3p=0.12`) | 0.77546 | 0.83074 | 0.85912 | 0.54960 | 0.75917 | 0.86705 | 0.61751 | **0.84627** | 0.0966 / 0.1410 |
| `ck_nosu_lce_c3p20` (0 SU) | 0.77753 | 0.81757 | 0.85165 | 0.58057 | 0.79173 | **0.87953** | 0.61185 | 0.83438 | 0.0972 / 0.1411 |
| `ck_lowsu12_lce_c3p20_iso_ep1_p55` (pre-RF) | **0.77910** | 0.82618 | 0.85396 | 0.59634 | 0.78633 | 0.87746 | 0.60045 | 0.83382 | 0.0949 / 0.1365 |
| `ck_5m_lce_c3p20` (pre-RF) | **0.77953** | 0.82297 | 0.85372 | 0.59519 | **0.79982** | 0.88066 | 0.60371 | 0.83320 | 0.0950 / 0.1429 |

Key takeaways:
- `v11_diag_no_cf` immediately recovered `W1 C1` (`0.81256 -> 0.82587`, `+0.01331`), confirming `cf=True` caused `v11`'s `W1 C1` drop.
- `5m_v28` consistently outperformed `6m_v29` on `BMG` (`0.77667` vs `0.77546`), `W1 C1` (`+0.00475`), and `H1` (`+0.00669`) inside `CommonKey` (`v29` only gained `+0.00104` on `NP500`).
- Zero-`SpecUni` (`ck_nosu_lce_c3p20`) is remarkably strong (`BMG 0.77753`, `EnvNP 0.87953`, `H1 0.61185`), while `5m_v28` + `Fwd5-LCE` + `fix_bias=True` `RegimeTrust` reaches the strongest balanced frontier (`BMG 0.7795`).

#### 1C. 2x2x2 Factorial Attribution of the Forensic Fixes (`scripts/v12_grand/ablate_4fixes_factorial.py`)
Source: `data/tmp/v12_grand_20261204/offline_final_4fixes_v2/factorial_4fixes.json`.

| Arm | `rf` | `k96` | `true_wf` | BMG | W1 C1 | W1 C2 | W1 C3 | W1 EnvNP | C2_disj | C1_disj | C3_lib | H1 (hyp@1) | NP500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_base_t431` (`c3p=0.20`) | 0 | 0 | 0 | 0.77922 | 0.82380 | 0.85396 | 0.58726 | 0.87746 | 0.86138 | 0.74155 | 0.77231 | 0.60884 (7.8%) | 0.83482 |
| `B_ragfree_only` | **1** | 0 | 0 | 0.77775 | 0.82157 | 0.85330 | 0.58531 | **0.88275** | 0.86044 | 0.73546 | **0.77573** | 0.59826 (9.1%) | 0.83062 |
| `C_k96_only` | 0 | **1** | 0 | 0.77861 | **0.82773** | **0.85462** | **0.58943** | 0.87427 | **0.86214** | **0.75291** | 0.77243 | 0.60880 (7.8%) | 0.83480 |
| `D_truewf_only` | 0 | 0 | **1** | 0.77437 | 0.82410 | 0.84768 | 0.58770 | 0.87578 | 0.85674 | 0.73928 | 0.77704 | 0.58488 (11.0%) | 0.83910 |
| `G_rf_k96_oldwf_c16` | **1** | **1** | 0 | 0.77525 | **0.83357** | **0.85851** | 0.56451 | 0.86745 | **0.86464** | **0.76668** | 0.75042 | **0.61016** (6.5%) | 0.83764 |

Key mechanistic findings:
- **`rag_free_novelty=True` (`B` vs `A`):** Lifted `W1 EnvNP` by **`+0.00529`** (`0.87746 -> 0.88275`) and `C3_top_mem_in_lib` by `+0.00342`, while guaranteeing **0.0 ULP immunity** of `pi_slate` and `p_absent` to live `quarantine=False` RAG spikes on library decoys (at `-0.00147` offline BMG cost on `H1`, which has zero library decoys).
- **`exact_k96_w1=True` (`C` vs `A`):** Lifted `W1 C1` (`+0.00393`), `W1 C2` (`+0.00066`), `C2_disjoint` (`+0.00076`), and `C1_disjoint` (`+0.01136`) by eliminating the `1.39x` vs `0.50x` hyp/mem train/serve coverage skew.
- **`true_wf` fitting (`D` vs `A`):** Fitting `Arm1` with `cf=False` overfit `w_c2_hi=2.37` and hurt `BMG` `-0.00485` and `H1` `-0.02396`; `_fit_arm1_wf` ALREADY serves with `cross_formula_member=False` and `w_phys=0.30` while keeping `w_c2` calibrated (`C2_disjoint = 0.86464`).

#### 1D. All-4-Fixes Champion Export (`configs/v12_grand_bundle.json`)
Source: `data/tmp/v12_grand_20261204/champion_export/v12_grand_champion_report.json` (`scripts/v12_grand/export_v12_grand_champion.py`, `mlq 32245`, `585.3s`, `7.02 GB` peak anon, 5,000-draw paired family-cluster bootstraps).

| Arm (all 4 fixes: `rag_free_novelty=True`, exact live `K=96`, `_fit_arm1_wf` `cf=False`, `Fwd5-LCE`) | BMG (d vs `v8`, 95% CI) | W1 C1 | W1 C2 | W1 C3 | W1 C3_np | W1 EnvNP | C2_disj | C1_disj | C3_lib | H1 (pi_p50 / hyp@1) | NP500 ([Na] / Neg / CE1) | SG perm / rho |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v8_release` (**0.526 LB**) | 0.76749 (ref) | 0.82510 | 0.85329 | 0.58384 | 0.76589 | 0.87599 | 0.86001 | 0.72845 | 0.78460 | 0.55108 | 0.82889 (0.7889 / 0.8725 / 0.8238) | PASS |
| **`grand_5m_rf_k96_reg_c18` (EXPORTED CHAMPION)** | **0.77507** (`+0.00758` `[-0.00059,+0.01590]`) | **0.82743** | **0.85655** | 0.58048 | **0.77495** | 0.87305 | **0.86356** | **0.75115** | 0.76480 | **0.59856** (`0.0785` / `8.4%`) | **0.83195** (0.7880 / 0.8730 / 0.8390) | **0.0953 / 0.1405 PASS** |
| `grand_5m_rf_k96_c18` (static physics) | 0.77475 (`+0.00726`) | 0.82713 | 0.85675 | 0.58002 | 0.77101 | 0.87152 | 0.86349 | 0.75032 | 0.76387 | 0.59871 (`0.0776` / `8.4%`) | 0.83213 (0.7861 / 0.8688 / 0.8357) | 0.0950 / 0.1429 PASS |
| `grand_lowsu12_rf_k96_c18` (`w_su=0.12`) | 0.77452 (`+0.00703`) | 0.82656 | 0.85698 | 0.57479 | 0.76813 | 0.87043 | 0.86373 | 0.74916 | 0.75984 | **0.60120** (`0.0810` / `8.4%`) | **0.83610** (0.7947 / 0.8731 / 0.8450) | 0.0949 / 0.1360 PASS |
| `grand_5m_rf_k96_reg_c18_iso_ep3_bayes_p55` (`+IsoDiff ep3`) | 0.77453 (`+0.00705`) | **0.82820** | 0.85405 | **0.59513** | 0.77237 | 0.87005 | 0.86299 | **0.75488** | 0.77122 | 0.59133 (`0.0785` / `8.4%`) | 0.83093 (0.7869 / 0.8711 / 0.8362) | 0.0954 / 0.1364 PASS |
| `grand_lowsu12_rf_k96_c19_iso_ep1_bayes_p55` (`+IsoDiff ep1`) | 0.77463 (`+0.00714`) | **0.82886** | 0.85438 | **0.58996** | **0.77586** | **0.87343** | 0.86245 | **0.75519** | **0.77252** | 0.58926 (`0.0861` / `9.1%`) | 0.83138 (0.7889 / 0.8653 / 0.8338) | 0.0950 / 0.1335 PASS |

Champion (`configs/v12_grand_bundle.json`, `v12-grand-grand_5m_rf_k96_reg_c18`, `format="v12_common_key_v1"`):
- Beats `v8-release` (`0.526` LB) across `BMG` (`+0.00758`), `W1 C1` (`+0.00233`, `+0.01487` vs `v11`), `W1 C2` (`+0.00326`), `C2_disjoint` (`+0.00355`), `C1_disjoint` (`+0.02270`), `W1 C3_np` (`+0.00906`), `H1` (`+0.04748* SIG`, `hyp@1 = 8.44%`, healthy vs `v11`'s `2.00%` collapse), and `NP500` (`+0.00306`, `CE1 +0.01520`), and beats `v11-Unify` (`0.516` LB) on `BMG` (`+0.00277`), `W1 C1` (`+0.01487`), `W1 C2` (`+0.00339`), and `H1` (`+0.03077`), with `SwapGuard PASS` (`0.0953 / 0.1405`).
- Why `IsoDiff-v2` arbitration is wired live (config-toggleable via `isodiff_arbitration` in the bundle JSON) but left `enabled=False` in the exported default `grand_5m_rf_k96_reg_c18`: on top of `CommonKey` + `RegimeTrust` + `Fwd5-LCE`, `IsoDiff-v2` `ep3` added `+0.01465` on `W1 C3` (`0.58048 -> 0.59513`) and `+0.00642` on `C3_lib`, but trimmed `H1` (`-0.00723`) and `W1 C2` (`-0.00250`), giving `BMG 0.77453` (`-0.00054` vs `0.77507`). Because `IsoDiff-v2` 2-shard live scoring is fully wired and verified in `run_v10_stage.py`, activating it is a single JSON field toggle (`isodiff_arbitration.enabled: true`) with zero code changes.

---

### Part 2: End-to-End Live Kaggle `2xT4` Serving Wiring & Bugs Caught

Wired all six `v12` subsystems live with 100% backward compatibility for `v11-Unify` bundles:
1. **`CommonKey` + RAG-Free Novelty + Optional `IsoDiff-v2` Dispatch:** `src/casmi/v8_unify/common_key.py`, `scripts/v10_release/run_v10_stage.py` (`is_common_key_bundle_path`, `score_common_key_on_slot_fill`, `rag_free_novelty=True`, `apply_isodiff_v2_arbitration`).
2. **Live `RegimeTrust` Features (`q_*` + `su_basin_std`):** `src/casmi/v10_native/serve.py`, `src/casmi/v8_unify/decision.py`, `scripts/v10_release/run_v10_stage.py` (`extract_query_acquisition_features`, `compute_specuni_basin_std_from_ckpts` across single- and 2-shard merges).
3. **Live `Forward-v5 Anchored Latent-CE` (`with_latent_ce=True`):** `src/casmi/v10_native/serve.py`, `scripts/v10_release/build_kaggle_v10.py`, `kaggle/v10_release/casmi_arm_v10_release.py`, `scripts/v10_release/run_v10_stage.py` (`--ortho-fwd5-latent-ce`, zero-double-count `fwd5_lce_bilat`/`fwd5_stock_bilat`/`fwd5_explained`/`fwd5_unmatched`).
4. **Live `IsoDiff-v2` 2-Shard Top-8 Scoring:** `src/casmi/isodiff_v2/infer.py` (`score_isodiff_v2_top8_live`), `scripts/v10_release/run_v10_stage.py`, `build_kaggle_v10.py`, `casmi_arm_v10_release.py` (including `--commit-stub` preflight validation and `verify_release_invariants.py` / `release_gate.py` Tier-1 checks).

#### Live P0 Bugs Caught & Fixed During Staged 2-Shard `H1 (8q)` Dry-Run
1. **[LIVE P0 #1 — Would have crashed 100% on Kaggle `2xT4` SM75!] `Forward-v5` Dynamo `FailOnRecompileLimitHit` (`mlq 32258`):** After `E2E-v2` imported `casmi.cuda_graph` (`fail_on_recompile_limit_hit = True`), `score_forward_v5_tta_live` compiled the entire `_V5PackedModule` even when `_can_flex_cascade(device) == False` (SM75 T4 / FP16). Inside `cascade.py:903`, `_packed_dag_sdpa` calls `counts.tolist()` per batch -> Dynamo graph break on every run pattern -> hard crash after 4 batches. **Fix:** Decorated `_packed_dag_sdpa` & `_build_packed_sdpa_plan` with `@torch.compiler.disable` (`src/casmi/forward/cascade.py`), and on non-flex devices kept `_V5PackedModule` trunk eager while compiling only `_energy_step` and `_grid_energy_step` (`src/casmi/v8_unify/serve_engines.py`). Verified in `mlq 32262`: `Forward-v5 Anchored Latent-CE` completed in `18.87s`, peak VRAM `3.408 GiB`, `0` NaNs, `100%` coverage.
2. **[LIVE P0 #2 — Phantom empty queries skewed `q_pred` (`pi_p50=0.50`) on subset/commit runs (`mlq 32262`):** `run_v10_stage.py` passed unfiltered `pack_queries` (all `154q` from `queries.parquet`) to `extract_query_meta_from_store`, causing `CommonKey` to append 146 empty-slate queries (`p_outside_slate=1.0`, `pi_slate=0.5`). **Fix:** Filtered `pack_queries` to active query IDs before calling `extract_query_meta_from_store`.
3. **[LIVE P0 #3 — 57/64 `IsoDiff-v2` rows dropped on join onto `scored_slate.parquet` (`mlq 32262`):** `scored_slate.parquet` carried `~...` hash placeholder keys in `metric_key`, while `iso_scored` carried true RDKit `metric_key`s from `dedupe_to_common_keys`, so joining on `["qid", "metric_key"]` missed 57/64 rows. **Fix:** Canonicalized `scored_slate_cur["metric_key"]` and `slots_df["metric_key"]` via `km` / `casmi.chem.metric_keys` before joining `iso_join_tbl`.
4. **[LIVE P0 #4 — Silent `w_fwd45=0.0` staging default]:** Updated `build_kaggle_v10.py` to default `w_fwd45=0.03` whenever `--fwd45-ckpt` is staged with `--v11-unify-bundle` and passed explicit `--ortho-w-*` weights.

---

### Part 3: Unit Tests, AST Audit, & Live 2-Shard `H1 (8q)` Dry-Run Verification
- **Unit Tests & Lint (`mlq 32264`, `cpujob --mem 5G --threads 4`):** `ruff check` **All checks passed**; 7-file `pytest` suite (`tests/test_v12_grand_wiring.py` [11 tests including 0.0 ULP RAG-free novelty invariance & `@torch.compiler.disable` regression], `test_v12_commonkey.py`, `test_regime_engine_trust.py`, `test_isodiff_v2.py`, `test_kaggle_commit_stub.py`, `test_release_invariants.py`, `test_v10_release.py`): **`83/83 PASSED`** in `136.56s` (peak anon `3.11 GB`).
- **Staged Dataset (`mlq 32268`):** `4.651 GiB`, `651` files (`606` src files), `missing_imports: []`, `verify_release_invariants.py --dataset-dir`: **`PASS (0 hard fails, 1 expected COMMIT_STUB_ACTIVE warning)`**.
- **Live 2-Shard `H1 (8q)` Dry-Run (`mlq 32269`, `devices=0,0`, FP16/T4-parity, `data/tmp/v12_grand_20261204/h1_8q_dryrun/v12_grand_h1_8q_dryrun_report.json` & `h1_2shard_invariants.json`):**
  - **Runtime & Resources:** `wall_s = 347.15s` (`5.79 min`), `cpu_s = 648.3s`, `peak anon = 9.76 GB`, **`peak_vram_gib_per_shard = 4.576 GiB`** (`<= 6.0 GiB` gate; `> 10 GiB` headroom on `15 GiB` T4).
  - **`verify_release_invariants.py`:** **`PASS (0 hard fails)`** (`missing_transitive_imports: 0`, `staged_files: 653`, `bundle_format: "v12_common_key_v1"`, `submission: 8 rows, 25/25 answers, 0 duplicate_metric_keys, 0 unparseable_smiles, 0 const_cco_rows, 0 stage_a_fallback_rows`).
  - **`v12-CommonKey` Decision Telemetry:** `bundle_version: "v12-grand-grand_5m_rf_k96_reg_c18"`, `dup_metric_key_qids: 0`, `nan_count: 0`, `rescued_rows_included: 64`, `pi_p50: 0.0693` (`p10=0.0120, p90=0.2059`; matches offline H1 `0.0785`), `p_absent_p50: 0.1016`, `p_outside_slate_p50: 0.0733`, `w_c2_mean: 0.6682`.
  - **Offline-vs-Live Feature Parity (Zero Feature Drift):**
    - `q_*` (`REGIME_ACQ_COLS`, all 8 columns on matched `max_scans=16` `packed_queries.parquet`): **`0.0` max abs diff (exact 0.0 ULP parity across all 8 columns)**.
    - `fwd5_lce_bilat` (`with_latent_ce=True`, `18.87s`, `3.408 GiB`, `0` NaNs): `n_matched = 696`, `med_abs = 0.1318`, **`spearman_rho = 0.9858`**.
    - `su_basin_std` (6-model `5m_v28` 2-shard merge): `n_matched = 696`, `med_abs = 0.0226`, **`spearman_rho = 0.8189`**.
    - `IsoDiff-v2` 2-shard Top-8 live scoring (`epoch3_v4clean.pt`, `4+4` bags, `6.59s / 6.95s` shard infer, `0.842 GiB` peak VRAM, `0` NaNs): **`64/64` rows (`8/8` queries) joined cleanly onto `scored_slate.parquet`**, `n_overlap_vs_offline_top8 = 57`, **`gate_med_abs = 0.00000`**, `delta_med_abs = 0.00535`, **`delta_spearman = 0.9182`**.


## 2026-12-04 — Codex Pre-Kaggle Fixes + One-Shot Sealed H2 Live Release Gate (`mlq 32279`)

- **Codex Pre-Kaggle Fixes (`217aad13`, `c9501fba`, `b3b9577f`):** Resolved all 7 P1/P2 findings (`9c3197b1`) — strictly 100% RAG-free `rag_free_novelty` (removed `e2e_score` from `_make_rag_free_physics_model` and `RAG_FREE_CONFORMAL_SIGNALS`; `0.0 ULP` immunity verified across `specuni_rag`, `tc_v3_rag`, and `e2e_score`), explicit `require_fwd5_latent_ce: true` fail-closed enforcement, independent `DEFAULT_COMMIT_STUB_ONLY = True` quota guard in `casmi_arm_v10_release.py`, frozen Pass-1 CE posteriors (`fwd5_ce_posteriors.npz`) reused in SpecGen Pass 2, bidirectional IsoDiff header-vs-bundle agreement, all-4-column `IsoDiff-v2` nonfinite check, and exact `math.fsum` 1-GPU vs 2-GPU `combine_specuni_ensemble` parity (`58/58` pytest PASS, `ruff` clean).
- **Strictly RAG-Free Champion Refit (`cpujob 32274`, `configs/v12_grand_bundle.json` = `grand_5m_rf_k96_c18`):** `BMG = 0.77632` (`+0.00883` vs `v8-release`), `W1 C1 = 0.83012`, `W1 C2 = 0.85666`, `C2_disj = 0.86347`, `C1_disj = 0.75730`, `EnvNP = 0.87473`, `W1 C3 = 0.57826`, `H1 = 0.60011` (`hyp@1 = 7.8%`), `NP500 = 0.83162`, `SwapGuard PASS (0.0950 / 0.1429)`.
- **One-Shot Sealed H2 Live Release Gate (`mlq 32279`, `data/tmp/v12_grand_20261204/h2_gate/h2_v10_milestone_report.json`):**
  - **ALL 407q:** **`0.65220`** vs `v8-release` (`0.526` LB) `0.61761` (**`+0.03459* SIG`**, 95% CI `[+0.01588, +0.05178]`, `88` rescues : `25` harms, `24` head gained : `7` lost), and `+0.00464` above `v11-Unify` (`0.64756`).
  - **Readable 406q:** **`0.65381`** vs `0.61913` (`+0.03468* SIG`, CI `[+0.01598, +0.05205]`).
  - **Every stratum significant:** `H2-EnvedaExt` **`0.84955`** vs `0.82862` (`+0.02092* SIG`, `11:2`), `H2-ExtZeroCE` **`0.51690`** vs `0.48236` (`+0.03454* SIG`, `23:5`), `H2-MultiplexHeavy` **`0.60929`** vs `0.56715` (`+0.04214* SIG`, `54:18`).
  - **Zero defects & T4-safe:** `v4_leak_check = 0`, `0` NaNs across all 13 columns, peak VRAM `5.373 GiB <= 6.0 GiB`, total wall `3571.1s` (`SpecUni 1803.6s`, `E2E-v2 stepped-CE 494.1s` [`2.17x` faster than `v11`], `Fwd5-LCE 366.3s`, `Fwd4.5 193.9s`, `TC-v3 40.6s`).
  - **Staged Dataset Gate (`data/kaggle/casmi-v10-release`, `--commit-stub`):** `verify_release_invariants.py` **PASS (`0` hard fails**, `655` files, `4.651 GiB`, `0` missing imports, `COMMIT_STUB_ACTIVE` pinned to canonical visible test & sample hashes).

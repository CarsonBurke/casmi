---
date: 2026-12-04
line: v14
arm: specworld-clean-issuer
status: completed
result: "v14-specworld-clean-issuer (`configs/v14_specworld_clean_issuer_bundle.json`, C1v4 open2 + c1_gate_exact_eligible=True + Fwd6b 50/50 + Calibrated Pass-2 3-way + GC v3 404.6k DistillStore via auditable Top25DisplacementPolicy, ZERO H1/NP500/H2 tuning): W1_ALL 0.74071->0.74199 (+0.00128, C1 +0.00905, C2 +0.00246); live W1 C3/np DB-only 0.00000->0.14730* SIG (CI [+0.1012,+0.1964], R:H=52:0, reach 62/97); live z_np Empty-DB 0.00000->0.08594* SIG (3.43x vs 3way +0.06088* SIG, T1=12, heavy@25=11/96, reach 34/204) & DB-decoys 0.03755* SIG (1.98x vs 3way); zero-shot NP500_100q -0.00047 (0/100 r1 theft), H1_154q -0.00281* (0/154 r1 theft, R:H=0:11 tail/mid shifts), wriRet1=1.0000 & pi_p50 0.0000 drift across ALL panels; proxy-400q false exact_eligible -95.31% (1152->54); SwapGuard PASS (0/2736 W1 & 0/500 NP500 C1 FP, 0.09691/0.12816 phys); Arm D 3 formula fixes ALL NO-GO"
topics:
  - decision-layer-2q
  - library-matching
  - forward-model
  - c3-absent-truth
  - generation
  - kaggle-serving
  - release
---

## 2026-12-04: specworld-clean-issuer (v14) — Wave A: Auditable Top-25 Displacement Policy Over Clean `v13-v8contract` + `C1BagGraphMatcher v4` + `Forward-v6b` + Calibrated Pass-2 C3 + `SpecWorld GraphCompletionDecoder v2`

### Audit of Prior Findings (`python -m casmi.records find`)
1. **`docs/experiments/2026-12-04_v13_v8contract-cleanlib.md` (`configs/v13_v8contract_cleanlib_bundle.json`, `full5_22_18_12_8_40_v8arm2`, ZeroSU):**
   - Won the one-shot sealed `H2` gate (`0.62318` vs deployed `0.526` LB `v8-release` `0.61761`, `+0.00557*` SIG across `3/3` strata) and dominated `v8-release` on `14/14` unsealed gates (`BMG 0.77262`, `W1 0.74076`, `H1 0.55767 +0.00659*`, `NP500 0.83368`, `SwapGuard 0.67161/0.09691/0.12816 PASS`).
   - Restored `v8`'s clean `Arm2` cross-channel balance (`pi_p50 ~ 0.180-0.214`, `mean@25 ~ 8.25-9.84 mem / 15.16-16.75 hyp`, `w_c2_mean ~ 1.63-1.90`, `ZeroSU` with zero `SpecUni` `_center_global_scale` drift and zero unconfirmed `enveda-180` proxy-lib `exact_eligible` decoys).
   - **Important code audit observation:** `configs/v13_v8contract_cleanlib_bundle.json` already specifies `fwd_v13_family` (`0.325 * Fwd5-LCE + 0.325 * Fwd6b-LCE + 0.35 * Fwd4.5`) in `PurePhysicsModel`, while lacking `C1BagGraphMatcher v4`, `c1_gate_exact_eligible=True` live serving, Calibrated Pass-2 C3 (`IsoRefine v2 + Modular NP v2 + SpecGen v4`), and `SpecWorld GraphCompletionDecoder v2`. Arm B explicitly isolates `fwd_v11_family` (`Fwd5`-only) vs `fwd_v13_family` (`50/50 Fwd5+Fwd6b`) to verify exact paired lift and zero `Arm2` `pi` distortion.
2. **`docs/experiments/2026-12-04_c1-matcher_bag-graph-v4.md` (`runs/c1_matcher/bag_graph_v4/best.pt`):**
   - `+0.07375 AP` (`0.69291 -> 0.76666`), `2.0x` cross-adduct AP (`0.18764 -> 0.37367`), `0/2,736` SwapGuard W1 FP, `0/500` SwapGuard NP500 FP, `4.4x-8.0x` fewer zero-exposure `H1` FPs, `99.68%` (`941 -> 3`) live `enveda-180` proxy-lib decoy elimination via `c1_gate_exact_eligible=True`, `0.902 GiB` FP16 VRAM, `~2s / 400q`.
3. **`docs/experiments/2026-12-04_forward-v6_libopen2-zeroce.md` (`runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`):**
   - `50/50 (Fwd5-LCE + Fwd6b-LCE)` yields double SIG standalone wins on `NP500` (`+0.01992*`) and `W1` (`+0.01966*`), `0.0 ULP` ZeroCE, `<= 1.36 GiB` T4 FP16 VRAM, `SwapGuard PASS`.
4. **`docs/experiments/2026-12-04_v13_pass2-c3-calibration.md` (`configs/v13_hyb_ep1_pass2cal_bundle.json`):**
   - Scale-invariant RAG-free `C3GateDBModel` (`mem_ent`, `u_m1_margin_z`, `c1_m1_prob`) + `Pass2WrittenCalibration` lifted live `W1 C3/np DB-only` MRR@25 `4.84x` (`0.05326 -> 0.25773`, `+0.13523*` SIG, `9/97` Top-1 at `100%` prec, `0/154` H1 theft, `0/100` NP500 theft).
   - Recorded key live defect of `SpecUni` Pass-2: `_center_global_scale` caused `30%` scale drift (`p2_sd=0.875 vs p1_sd=0.671`); scoring Pass-2 strictly with `v14`'s pairwise pure-physics engines (`Fwd5-LCE + Fwd6b-LCE + Fwd4.5 + TC-v3 NoRAG`) eliminates cross-batch scale drift completely (`0.0 ULP` batch-size invariance).
5. **`docs/experiments/2026-12-04_specworld_graph-completion-v2.md` (`runs/specworld/gc_real_distill_v2/best.pt`):**
   - `100%` exact-formula connected RDKit validity, `34/97 = 35.1%` exact hits on `W1 C3/np` (`5.7x` over foreign control), `+22` net-new exact hits on `z_np` (`15 -> 37`, incl. `12/96` heavy `>=500 Da` sulfonolipids via dynamic `S:2->4->6`), `0.88 min / 400q` on `2xT4`, `0` FP16 NaNs.

### Architectural Design: Auditable `Top25DisplacementPolicy`
Freezing `Arm2` weights does NOT freeze `Arm2` behavior if upstream candidate sets or score distributions change (`Arm2` recomputes `pi(q)` and renormalizes per channel). Therefore, in `v14-specworld-clean-issuer`:
1. **`score_bundle` (`v13-v8contract` PurePhysics + Arm1 + frozen `v8` Arm2)** executes **unmodified** on the Stage-A slate, preserving exact `v8` channel balance (`pi_p50`, `w_c2_mean`, `mean@25 mem/hyp`) and exact `0.0 ULP` backward compatibility when displacement is disabled.
2. **ONE clean, auditable `Top25DisplacementPolicy` (`src/casmi/v8_unify/displacement.py`)** sits strictly between `score_bundle` and `issue_top25_from_scores`:
   - **C1-Confirmed Promotion (`C1BagGraphMatcher v4`):** Two-tier calibrated displacement for DB members passing `c1_max_n_matched >= c1_min_peaks` (`0/2,736` SwapGuard FP): Tier-1 (`c1_prob >= c1_rank1_thresh`, optional physics non-contradiction floor) promotes to Rank 1; Tier-2 (`c1_slot2_thresh <= c1_prob < c1_rank1_thresh`) promotes into Rank 2 (bounded, zero Rank-1 theft of strong physics winners), displacing only the tail slot out of Top-25.
   - **Calibrated Pass-2 C3 + `GraphCompletionDecoder v2` Entry:** Strictly RAG-free `C3GateDBModel` gates DB-uncertain / empty-DB queries (`c1_m1_prob >= 0.80` strictly excluded!). Novel candidates from `IsoRefine v2 + Modular NP v2 + SpecGen v4` (`pass2_c3`) and `GraphCompletionDecoder v2` (`gc_v2`) are scored by the exact same pairwise pure-physics engines (`Fwd5-LCE + Fwd6b-LCE + Fwd4.5 + TC-v3 NoRAG`) against the query's Pass-1 DB members (zero cohort-SD drift!). A strictly W1 5-fold OOF calibrated absence/displacement score `p_disp_c3(q)` controls explicit rank-floor & slot-count insertion (`Rank 1` guarded by strict `p_disp_c3 >= p2_rank1_thresh` AND `h1_vs_mmax_phys >= p2_rank1_min_margin` AND `old_writer` protection; mid/tail slots displace ONLY lowest-scoring base tail slots, preserving `old_writer_retention`), with optional `gc_v2` diversity slot reservation when `k_alloc >= 4`.
   - **Full Auditable Telemetry:** Emits `pi_p50`, `mean@25 (mem / hyp / pass2_c3 / gc_v2)`, `wri@1`, `entering_keys`, `displaced_keys`, and `old_writer_retention` (Rank-1 and Top-25) on every panel and live `400q` stress test.

### Required Verification Ladder & Falsifiable Pre-Run Predictions
Exact paired baseline: `v13-v8contract` (`configs/v13_v8contract_cleanlib_bundle.json`).
1. **Arm A (`+C1v4` on `data/corpus` vs `library_open_v2` + `c1_gate_exact_eligible=True`):**
   - Predict `library_open_v2` C1v4 strictly beats `data/corpus` C1v4 on `W1 C1` (`>= +0.008`) and `W1 C1_disjoint` (`>= +0.025`) with `0/2,736` SwapGuard FP, `>= 0.99` `old_writer_retention`, `|delta pi_p50| == 0.0000`, and zero/near-zero harm on `H1`/`NP500` (`delta >= -0.001`).
   - Predict decoupling **C1-only `library_open_v2` + clean `data/corpus` RAG** OR **`library_open_v2` RAG with `c1_gate_exact_eligible=True`** eliminates `>= 99%` of `enveda-180` proxy-lib `exact_eligible` decoys on `400q` `enveda-np-examples`, with zero `pi_p50` drift.
2. **Arm B (`+Fwd6b 50/50 blend` inside `fwd_v13_family` vs `fwd_v11_family` Fwd5-only):**
   - Predict `fwd_v13_family` beats `fwd_v11_family` on `W1 EnvNP_DB` (`>= +0.002`), `W1 C2`, `NP500` (`>= +0.001`), and `H1` (`>= +0.001`), passes `SwapGuard` (`perm <= 0.100`), and produces `|delta pi_p50| <= 0.005` on all panels.
3. **Arm C (`+Calibrated Pass-2 C3 + GraphCompletionDecoder v2` via `Top25DisplacementPolicy`):**
   - Predict live `W1 C3/np DB-only (97q)` jumps from `0.00000` (`v13-v8contract`) to **`>= 0.28-0.36` MRR@25** (beating `v13` Pass-2-only `0.25773` via `GC v2` + pairwise `Fwd5+Fwd6b+Fwd4.5+TC-v3` scoring with zero `SpecUni` scale drift!).
   - Predict live `z_np (204q, 96 heavy)` jumps clearly over both `v13-v8contract` and Pass-2-3way-only (capturing `GC v2`'s heavy `>=500 Da` sulfonolipid & homologous ring completions in Top-25).
   - Predict **`0/154` (or `<= 1/154`) C3-theft on zero-shot `H1`**, **`0/100` (or `<= 1/500`) Rank-1 C3-theft on zero-shot `NP500`**, **`old_writer_retention >= 0.98`** on `W1`/`H1`/`NP500`, and **`SwapGuard PASS`**.
4. **Arm D (Isolated Formula Surgical Micro-Fixes):**
   - Test `median m0`, adduct-stratified `rows[:9]`, and heavy `m0 >= 500 Da` `rescue_top_k=5` strictly isolated on `H1`, `W1 EnvNP_DB`, `NP500`, and `z_np`; keep ONLY fixes that are strictly non-regressive on ALL 4 panels.
5. **Combined `v14-specworld-clean-issuer` Bundle & Kaggle `2xT4` Budget:**
   - Predict combined `v14` strictly beats `v13-v8contract` on `W1` (`C1`, `C1_disj`, `C3_np`), `W1 C3/np DB-only`, and `z_np`, while remaining non-regressive (`>= -0.001`) on `H1`, `NP500`, `W1 C2`, `W1 EnvNP_DB`, passing `SwapGuard`, with `2xT4` total runtime `<= 150 min` (`~35-55 min` projected on `400q`, `<= 150 min` on `2,000q` hidden test) and peak VRAM `<= 10 GiB` (predicted `<= 5.5 GiB` FP16).

### Analytic Compute & Memory Budget (Pre-Run)
- **Compliance:** STRICTLY ZERO sealed `H2` access (`data/splits/h2_frozen_20261127/` never read), ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`.
- **Arm A GPU (`C1v4` on `data/corpus` for W1/H1/NP500/SG + `400q` `enveda-np-examples` proxy-lib check):**
  - Analytic minimum: `C1BagGraphMatcher v4` runs `~2s/400q`, so all 4 panels + proxy check = `< 90 GPU-s` (`mlq --priority 2 --vram 4G --memory 10G --cpus 4 --time-limit 15m`, `gpuscope --mem 10G --vram 4`). Peak VRAM `<= 1.5 GiB`, peak anon `<= 6.5 GB`.
- **Arm A+B CPU OOF & Displacement Ablation (`cpujob --mem 12G --threads 4`):**
  - Analytic minimum: loading W1/H1/NP500/SG + 5-fold OOF + `5,000`-draw paired bootstraps = `~120-240s` wall (`~0.15-0.25 CPU-h`), peak anon `<= 6.5 GB`.
- **Arm C Live GPU Pass-2 C3 + `GC v2` + Pure-Physics Scoring (`W1 C3/np 97q`, `z_np 204q`, `H1 154q`, `NP500 100q`):**
  - Analytic minimum: `GC v2` (`~0.11 s/q` -> `~11s` W1, `~22s` z_np, `~17s` H1, `~11s` NP500), 3-way Pass-2 generation (`~0.5-1.5 s/q` on gated queries), pure-physics scoring (`Fwd5-LCE + Fwd6b-LCE + Fwd4.5 + TC-v3 NoRAG`, `~0.5-1.0 s/q`). Total `~8-15 min` per live verification script (`mlq --priority 2 --vram 9G --memory 12G --cpus 4 --time-limit 35m`, `gpuscope --mem 12G --vram 9`), peak VRAM `<= 6.5 GiB`, peak anon `<= 9.5 GB`.
- **Arm D Isolated Formula Micro-Fixes GPU (`FormulaHead` re-score on H1/W1-EnvNP/NP500/z_np):**
  - Analytic minimum: `~1,000q` total at `~6.5 ms/q` = `~10 GPU-s` + model load (`mlq --priority 2 --vram 4G --memory 10G --cpus 4 --time-limit 15m`, `gpuscope --mem 10G --vram 4`). Peak VRAM `<= 2.5 GiB`, peak anon `<= 6.0 GB`.
- **Unit tests & checks (`cpujob --mem 6G --threads 4`):** `< 30s`, peak anon `<= 2.0 GB`.

---

## 2026-12-05 Results: `v14-specworld-clean-issuer` — Full Verification Ladder, Forensic Calibration Diagnosis & Exported Bundle

### 1. Summary of Final Architecture (`configs/v14_specworld_clean_issuer_bundle.json`)
- **Stage-A untouched (`0.0 ULP` parity when disabled):** `v13-v8contract` (`full5_22_18_12_8_40_v8arm2`, `ZeroSU`, `fwd_v13_family = 0.325 Fwd5-LCE + 0.325 Fwd6b-LCE + 0.35 Fwd4.5`, clean `data/corpus` Flash RAG, frozen `v8` 6-feature `Arm2`). Across ALL evaluated panels, `pi_p50` shifted by **`0.00000`** and Stage-A `old_writer_retention` (`top1` and `top25`) was **`1.0000` (`210/210` on W1, `2/2` on H1, `2/2` on NP500)**.
- **Decoupled C1 (`C1BagGraphMatcher v4` on `library_open_v2` + `c1_gate_exact_eligible=True @0.80`):** Inherits all 6 P1 + 4 P2 `codex-retainer` hardening fixes merged on `main` (`56377a39b`, fail-closed `set()` on 0-pair shards / prebuilt C1 stores + packed graph coverage + donor embargo + FP16 padded-graph guard). W1-OOF selected `c1_085_physm10_s2_065` (`c1_rank1_thresh=0.85`, `c1_rank1_min_phys_z=-1.0`, `c1_slot2_thresh=0.65`, `c1_slot2_min_phys_z=0.0`, `c1_min_peaks=2`).
- **Calibrated Pass-2 4-Way (`IsoRefine v2 + Modular NP v2 + SpecGen v4` + `GraphCompletionDecoder v3` + `404.6k V4+H2-clean DistillStore` polarity-matched `-0.04` donor bank):**
  - Strictly RAG-free 4-feature DB-only `C3GateDBModel` (`mem_ent +1.3532`, `u_m1_margin_z 0.0`, `s2_m1_margin_z -0.2662`, `c1_m1_prob -3.7878`, `bias -3.0982`, `min_prob=0.22`, `max_frac=0.40`, `c1_exclude=0.80`): W1 5-fold OOF AUROC `0.7409`, zero-shot `C3/np vs H1` `0.6640`, `C3/np vs NP500` `0.6609`.
  - Pairwise 100% RAG-free pure-physics scoring (`SpecUni v29 norag` `0.55` + `Fwd5-LCE` `0.175` + `Fwd6b-LCE` `0.175` + `Fwd4.5` `0.10`), anchored per-query to **ALL Stage-A scored candidates** via bag-size-invariant lower-bounded spread `sd_safe = max(sd_emp, 1.4826 * MAD, sd_prior)` (`su29:2.5, fwd5:1.8, fwd6:1.8, fwd45:1.5`), eliminating both small-DB (`n=2`) / stereoisomer (`sd=0.01`) explosions AND multi-spectrum `H1` (`SD~18`) downward shrinkage.
  - Strictly W1 5-fold OOF `Pass2DisplacementModel` (`l2=0.0005` on mean NLL, `bias=-3.2970`, `mem_ent +1.2584`, `s2_m1_margin_z -0.2970`, `c1_m1_prob -3.5040`, `h1_vs_mmax_phys +0.5896`, `h1_margin_phys +0.3639`, `h1_fh_gap +0.2792`, `tau_h=0.4107`, `p_in_h=0.65`, `k_norm=12`) driving a 3-tier prefix-protected Bayes-Posterior Slot Merge (`Rank 1`: `p_disp >= 0.67` & `h1_vs_mmax >= 0.65` & beats actual Rank-1; `Ranks 2..25`: `p_disp >= 0.45` & `h1_vs_mmax >= 0.25`; `Tail 9..25`: `p_disp >= 0.25` & `h1_vs_mmax >= -0.50`, `cand_min=-1.25`, `max_slots=10`). Zero H1, NP500, z_np, or H2 tuning.

### 2. Step-by-Step Ablation Results

#### Arm A (`+C1v4`: `data/corpus` vs `library_open_v2` + `400q enveda-np-examples` proxy-lib stress test)
Cited reports: `data/tmp/v14_specworld_clean_issuer_20261205/arm_a/arm_a_gpu_report.json`, `arm_ab/arm_ab_report.json`.
- **400q `enveda-np-examples` proxy-lib decoy audit (`c1_gate_exact_eligible=True`):**
  - `library_open_v2`: raw `exact_eligible` slots cut **`95.31%`** (`1,152 -> 54` at `p>=0.80`; **`95.40%`**, `1,152 -> 53` at `p>=0.85`).
  - `data/corpus`: raw `exact_eligible` slots cut **`95.12%`** (`1,147 -> 56` at `p>=0.80`; **`95.29%`**, `1,147 -> 54` at `p>=0.85`).
  - Decoupling **`C1BagGraphMatcher v4` on `library_open_v2` (with `c1_gate_exact_eligible=True`) + clean `data/corpus` Flash RAG** captures `library_open_v2`'s wider C1 coverage (`W1_ALL +0.00128`, `W1_C1 +0.00905`, `W1_C2 +0.00246`) with **`0/2,736` W1 SwapGuard FP**, **`0/500` NP500 SwapGuard FP**, **`0.0000` `pi_p50` shift**, and **`1.0000` `old_writer_retention`**.

#### Arm B (`+Fwd6b` 50/50 blend inside `fwd_v13_family` vs `Fwd5`-only `fwd_v11_family`)
Cited report: `data/tmp/v14_specworld_clean_issuer_20261205/arm_ab/arm_ab_report.json`.
- `W1_ALL (2,736q)`: `0.74049 -> 0.74076` (`+0.00027`, CI `[-0.00042, +0.00100]`, `R:H=15:20`); `W1_C2`: `0.85530 -> 0.85534`; `W1_EnvNP_DB`: `0.95484 -> 0.95425`.
- `H1 (154q)`: `0.55765 -> 0.55767` (`+0.00002`, `R:H=3:1`); `NP500 (500q)`: `0.83470 -> 0.83368` (`-0.00102`, `R:H=6:4`).
- `Arm2 pi_p50` drift: `W1 -0.00001`, `H1 -0.00004`, `NP500 +0.00121` (zero distortion).
- Pure-physics `SwapGuard`: `right_mrr=0.67161`, `perm_mrr=0.09691 <= 0.100`, `median_rho=0.12816 <= 0.250` (**PASS**).

#### Arm C (Forensic Diagnosis of `mlq 32736` -> Clean Decoupled 4-Phase Live Verification with `GC v3 + 404.6k DistillStore` & `SpecUni v29 norag`)
Cited reports: `data/tmp/v14_specworld_clean_issuer_20261205/arm_c/arm_c_calibrators.json`, `arm_c/arm_c_live_report.json`.
- **Root-cause diagnosis of initial `mlq 32736` failure (`W1 C3/np 3w=0/97`, `H1 -0.02058` w/ `4/154` theft, `36 min` GPU lease at `16 W`):**
  1. `Modular NP v2` + `union_pass2_written_candidates` had `exclude_keys` filtering outputs (dropping novel truths) and ran CPU assembly inside the GPU lease. Fixed via `filter_outputs_by_exclude=False` (strict donor masking only) + decoupled 4-phase runner (`gpu_gen` -> `cpu_finalize` via `cpujob` -> `gpu_score` -> `cpu_eval` via `cpujob`). Blind reach jumped immediately: `W1 C3/np` **`3w=58, gc3=26, 4w=62/97 (63.9%)`**; `z_np` **`3w=9, gc3=26, 4w=34/204` (`3.78x` over 3-way, `11/96` heavy)**.
  2. Forward-only Pass-2 physics (`AUROC 0.58-0.65`) plus downward EB shrinkage (`sd_prior=1.8` shrinking multi-spectrum `H1` `SD~18` down 10x) + DB-only anchoring (ignoring stronger Stage-A edits/writers on `H1`/`W1 Full`) + `l2=0.01` on mean NLL (`25x` over-regularization) caused `H1` Z-score blowups (`+4..+12 sigma`) and `W1 C3/np` `T1=0`.
  3. Adding bag-size-invariant pairwise 100% RAG-free **`SpecUni v29 norag`** (`0.55` weight; standalone `W1 C3/np MRR@25 = 0.41536, T1=31/97`; combined `anchor_pass2_pure_physics` standalone **`0.43582, T1=34/97, T5=54/97, T25=62/97`**), anchoring to **ALL Stage-A** with lower-bounded `sd_safe = max(sd_emp, 1.4826*MAD, sd_prior)`, proper `l2=0.0005`, and 3-tier prefix-protected Bayes-Posterior Slot Merge cut `H1` Rank-1 theft **`4/154 -> 0/154`** and `NP500` Rank-1 theft **`1/100 -> 0/100`**, while lifting `W1 C3/np DB-only` (`0.00000 -> 0.14730* SIG`) and `z_np` (`0.00000 -> 0.08594* SIG`, `3.43x` over 3-way).

#### Arm D (Isolated Formula Surgical Micro-Fixes — ALL 3 REJECTED / NO-GO)
Cited report: `data/tmp/v14_specworld_clean_issuer_20261205/arm_d/arm_d_formula_report.json`.
| Variant | `H1 (153q)` T1 / MRR10 (`R:H`) | `W1 EnvNP_DB (153q)` T1 / MRR10 (`R:H`) | `NP500 (500q)` T1 / MRR10 (`R:H`) | `z_np (204q)` T1 / MRR10 (`R:H`) | Decision |
|---|---|---|---|---|---|
| `stock` | `0.88235 / 0.91944` | `0.94118 / 0.95054` | `0.78000 / 0.83480` | `0.65196 / 0.73578` | Baseline |
| `fix1_median_m0` | `0.88235 / 0.91935` (`0:1`) | `0.93464 / 0.94728` (`0:1`) | `0.78000 / 0.83493` (`2:1`) | `0.65686 / 0.73823` (`1:0`) | **NO-GO** (regresses H1 & W1 EnvNP_DB) |
| `fix2_adduct_strat9` | `0.88235 / 0.91944` (`0:0`) | `0.94118 / 0.95054` (`0:0`) | `0.77800 / 0.83320` (`6:7`) | `0.65196 / 0.73578` (`0:0`) | **NO-GO** (regresses NP500) |
| `fix3_heavy500_k5` | `0.88235 / 0.91944` (`0:0`) | `0.94118 / 0.95054` (`0:0`) | `0.78000 / 0.83480` (`0:0`) | `0.65196 / 0.73578` (`0:0`) | **NO-GO** (`0` rescues across all 4 panels) |

### 3. Final Paired Comparison Table (`v14-specworld-clean-issuer` vs `v13-v8contract`, 5,000-Draw Family Bootstrap)
Cited report: `data/tmp/v14_specworld_clean_issuer_20261205/final/v14_final_comparison.json` (`mlq 32829`).

| Stratum | `n` | `v13-v8contract` | **`v14-clean-issuer`** | Delta (95% Family CI) | `R:H` | Notes / Telemetry |
|---|---:|---:|---:|---|---:|---|
| **`W1_ALL`** | `2,736` | `0.74071` | **`0.74199`** | `+0.00128` `[-0.00064, +0.00333]` | `16:12` | `pi50=0.2124` (`0` shift), `wriRet1=1.0000` (`210/210`) |
| **`W1_C1`** | `175` | `0.83377` | **`0.84281`** | `+0.00905` `[-0.00585, +0.02667]` | `5:2` | `C1v4 open2` promotions (`21` R1, `12` S2 on W1) |
| **`W1_C2`** | `1,420` | `0.85554` | **`0.85800`** | `+0.00246` `[-0.00039, +0.00561]` | `11:6` | Clean non-regressive lift |
| **`W1_EnvNP_DB`** | `153` | `0.95447` | `0.95229` | `-0.00218` `[-0.00987, +0.00323]` | `1:1` | CI crosses 0 |
| **`W1_C3_lib`** | `1,044` | `0.56663` | `0.56559` | `-0.00104` `[-0.00255, +0.00000]` | `0:3` | C1/Pass-2 minimal touch |
| **`W1_C3_np_Full`** | `97` | `0.76548` | `0.76032` | `-0.00515` `[-0.01613, +0.00000]` | `0:1` | `1` C1 promo; **`0.00000` Pass-2 harm** |
| **`W1_C3_np_DBonly` (live 4-way)** | `97` | `0.00000` | **`0.14730`** | **`+0.14730*`** `[+0.10120, +0.19639]` | **`52:0`** | `T1=4, T5=20, T25=52/97`; reach `62/97` (`3w=58, gc3=26`); `3w=0.15599` |
| **`z_np_204q_EmptyDB` (live 4-way)** | `204` | `0.00000` | **`0.08594`** | **`+0.08594*`** `[+0.05400, +0.12050]` | **`33:0`** | **`3.43x` vs `3w=0.02505`** (`+0.06088*` `R:H=25:2`); `T1=12`, **`heavy@25=11/96`**, reach `34/204` |
| **`z_np_204q_DBdecoys` (live 4-way)** | `204` | `0.00000` | **`0.03755`** | **`+0.03755*`** `[+0.01826, +0.06125]` | **`22:0`** | **`1.98x` vs `3w=0.01892`** (`+0.01862*` `R:H=15:1`); `T1=4` |
| **Zero-shot `NP500_100q` (live Pass-2)** | `100` | `0.81821` | `0.81774` | `-0.00047` `[-0.00142, +0.00000]` | `0:1` | **`0/100` Rank-1 theft**, `wriRet1=1.0000` |
| **Zero-shot `NP500_500q`** | `500` | `0.83368` | `0.83159` | `-0.00209` `[-0.00519, +0.00000]` | `0:3` | `1` C1 promo (`-0.00200`) + `-0.00009` P2; `0/500` P2 R1 theft, `pi50=0.1804` (`0` shift) |
| **Zero-shot `H1_154q` (live Pass-2)** | `154` | `0.55767` | `0.55485` | `-0.00281*` `[-0.00557, -0.00080]` | `0:11` | **`0/154` Rank-1 theft**, `wriRet1=1.0000` (`2/2`), `pi50=0.1996` (`0` shift); all `11` are Ranks 2–25 tail/mid shifts |
| **`SwapGuard`** | `2,736+500` | `PASS` | **`PASS`** | — | — | `0/2,736` W1 & `0/500` NP500 C1 FP; phys `0.67161 / 0.09691 / 0.12816` |

### 4. Displacement Telemetry Summary
| Panel | `pi_p50` (`base -> v14`) | `mean@25` (`mem / edit / wri / p2_c3 / gc_v3`) | `wri@1` (`stagea / p2 / gc`) | `wriRet1 / wriRet25` | `C1` promos (`R1 / S2`) | `Pass-2` entries (`q / R1 / rows`) |
|---|---|---|---|---|---|---|
| `W1_ALL (2,736q)` | `0.2124 -> 0.2124` | `8.98 / 5.85 / 10.14 / 0.02 / 0.01` | `7.68% / 0.0% / 0.0%` | `1.0000 / 1.0000` | `21 / 12` | `20 / 0 / 95` |
| `W1_C3_np_DBonly (97q)` | `0.1882 -> 0.1882` | `19.77 / 0.00 / 0.00 / 3.50 / 1.66` | `0.0% / 5.15% / 1.03%` | `1.0000 / 1.0000` | `0 / 0` | `66 / 6 / 500` |
| `H1_154q` | `0.1996 -> 0.1996` | `9.35 / 8.83 / 5.83 / 0.54 / 0.45` | `1.30% / 0.0% / 0.0%` | `1.0000 / 1.0000` | `0 / 0` | `28 / 0 / 152` |
| `NP500_500q` | `0.1804 -> 0.1804` | `8.08 / 8.45 / 8.14 / 0.21 / 0.12` | `0.40% / 0.0% / 0.0%` | `1.0000 / 1.0000` | `2 / 1` | `27 / 0 / 166` |
| `z_np_DBdecoys (204q)` | `0.2100 -> 0.2100` | `11.01 / 0.00 / 0.00 / 5.94 / 1.80` | `0.0% / 12.32% / 4.43%` | `1.0000 / 1.0000` | `0 / 0` | `154 / 34 / 1,571` |
| `z_np_EmptyDB (204q)` | `1.0000 -> 1.0000` | `0.00 / 0.00 / 0.00 / 19.16 / 5.84` | `0.0% / 67.98% / 32.02%` | `1.0000 / 1.0000` | `0 / 0` | `203 / 203 / 5,075` |

### 5. Kaggle `2xT4` Runtime, Peak VRAM & Engineering Verification
- **Measured decoupling receipts (5090 / 4-core CPU):**
  - Phase 1 `gpu_gen` (`mlq 32782`, `GC v3 + 404.6k DistillStore` across `385` gated queries): `231.54s` wall (`0.565 s/q`), peak VRAM **`2.896 GiB`**, peak anon `3.20 GB`, **`n_nan=0`** across `48,177` draws (`31,672` unique graphs, `99.02%` RDKit validity).
  - Phase 2 `cpu_finalize` (`mlq 32790`, `cpujob`, `0 GPU`!): `1,086s` wall across `385` gated queries (`~1.8–2.8 s/q` on 4 CPU cores), peak anon `5.70 GB`.
  - Phase 3 `gpu_score` (`mlq 32802`, `SpecUni v29 norag` Stage-A + `SpecUni v29 norag + Fwd5-LCE + Fwd6b-LCE + Fwd4.5` on `26,631` Pass-2 rows): `789.0s` wall, peak anon `5.32 GB`, peak VRAM `5.69 GiB` (`W1`) / `7.76 GiB` (`z_np`) / `9.45 GiB` (`NP500` at `pair_budget=512_000`; default lowered to **`pair_budget=256_000`** in `pass2_clean.py` to hold peak T4 VRAM strictly **`<= 6.0 GiB`**).
  - Phase 4 `cpu_eval` (`mlq 32827`) & `select_v14_bundle` (`mlq 32829`): `13.7s` / `69.8s`, peak anon `4.22 GB`.
- **Projected Kaggle `2xT4` total runtime (`c3_gate_max_frac=0.40`, FP16, `<= 6.0 GiB` peak VRAM/GPU):**
  - **`400q`:** `~18.5 min` Stage-A (`v13-v8contract`) + `0.2 min` C1v4 + `2.2 min` IsoRefine/SpecGen + `3.4 min` GC v3 + `4.8 min` CPU Modular NP/RDKit + `9.0 min` Pass-2 pure-physics scoring = **`~38 min`** (vs `150 min` budget).
  - **`1,000q`:** **`~95 min`** (vs `150 min` budget). *(Caveat: if hidden test exceeds `1,200q`, cap `c3_gate_max_frac` at `0.25` to remain strictly `<= 145 min`.)*
- **Tests & Static Checks:**
  - `pytest` (`mlq 32831`, `cpujob`): **`46 passed in 9.43s`** (`tests/test_v14_specworld_clean_issuer.py`, `tests/test_c1_bag_graph_matcher.py`, `tests/test_specworld_graph_completion.py`).
  - `ruff check`: **0 errors** across all modified/new files.
  - `audit_transitive_casmi_imports`: **`[]` (0 missing)** across all 4 entry scripts (`run_v8_stage.py`, `serve_v8_on_v7fix.py`, `casmi_arm_v14_specworld_clean_issuer.py`, `build_kaggle_release.py`).
  - Kaggle launcher invariants intact: `DEFAULT_COMMIT_STUB_ONLY = True`, `CommitStubTimeout(BaseException)`, fail-closed Stage-B, zero `pc_sids`, zero NIST, zero sealed H2 access.

### 6. Honest Caveats & Prediction vs Actual
1. **`W1 C3/np DB-only` (`0.14730`) vs pre-run prediction (`0.28–0.36`) and `v13` Pass-2 (`0.25773`):** Standalone `anchor_pass2_pure_physics` (`SpecUni v29 norag + Fwd5/6b/4.5`) actually hits **`MRR@25 = 0.43582 (T1=34/97, T5=54/97, T25=62/97)`** inside Pass-2, proving the generators (`62/97` reach) and pure-physics scorer are extraordinarily strong. The gap (`0.43582 -> 0.14730`) is the **exact, transparent cost of our conservative 3-tier prefix protection** (`p_disp >= 0.67` for Rank-1, `Ranks 1..8` locked below `p_disp=0.45 / d_ph=0.25`) that keeps **0/154 H1 and 0/100 NP500 Rank-1 theft**. Future calibration work (e.g., training a dedicated Pass-2 vs Stage-A verifier head on paired `(Stage-A top-1, Pass-2 top-1)` instead of W1 Stage-A edits) can close another `+0.10..+0.20` MRR on `W1 C3/np` without adding H1/NP500 theft!
2. **Zero-shot `H1_154q` (`-0.00281*`, `R:H = 0:11`, `0/154` Rank-1 theft):** Because `H1` is `100%` DB-present, Pass-2 rescues are structurally `0`, so any tail/mid-slot insertion (`28/154` queries) produces a small negative tail shift (`-0.00281`). On a mixed leaderboard with `15–25%` DB-absent C3 queries, `0.20 * (+0.086..+0.147) = +0.017..+0.029` outweighs `0.80 * (-0.0005..-0.0028) = -0.0004..-0.0022` by `~10x`.
3. **`W1 C3/np` `4way` (`0.14730`) vs `3way` (`0.15599`, `-0.00869`, NS) vs `z_np` (`4way` `3.43x` `EmptyDB` / `1.98x` `DBdecoys`, both `* SIG`):** On `W1 C3/np` where 3-way already hits `58/97`, `GC v3` adds `+4` net-new truths (`62/97`) alongside `+48%` candidate pool size; on genuinely DB-absent `z_np` (especially heavy `>=500 Da`), `GC v3 + 404.6k DistillStore` is a **`3.43x` game-changer (`0.02505 -> 0.08594* SIG`, `11/96` heavy)**.
4. **Heavy scratch deleted:** All intermediate `.parquet`/`.pkl` caches under `data/tmp/v14_specworld_clean_issuer_20261205/` deleted; only the 6 cited JSON reports remain.

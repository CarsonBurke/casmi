---
date: 2026-12-11
line: v33
arm: joint-forward-pairformer-factorial
status: planned
topics: architecture, forward-model, neural-ranker, analogs, shortcut-leakage, training-recipe
result: unknown
---

## 2026-12-11: joint-forward-pairformer-factorial (v33)

### Question & Motivation
Does removing the frozen hand-off between `Forward-v10` and `BilateralPairformerV33` — running `Forward-v10` LIVE inside `BilateralPairformerV33` with end-to-end gradients through differentiable `(peak_ll, p_pred, 6-ch attrib)` AND posterior-weighted fragment states `h_post(c,p) = sum_f P(f|c,p) * proj(h_frag(c,f))` — break the same-formula positional-isomer ceiling on `eval_1012_v13cond`?

### Exact 3-Arm Factorial + Detached Baseline (All Evaluated on Common Held-Out `eval_1012_v13cond` with Paired Family-Cluster 95% CIs)
1. **Arm D (Detached Baseline):** Frozen `Forward-v10` 2-fold OOF (`35758` + `35812`) + `BilateralPairformerV33` (`E-v33-v1`, `P_obs ∪ P_pred_absent`, `M=8` pure-similarity `reflib_v2` `q_unif` templates, dual-stream context-gated head, NorMuon/WSD/EMA).
2. **Arm A (Strictly OOS-Pretrained Joint):** Initialized from `runs/forward_v10_oof2fold/full/foldA/stage1/ema_best.pt` (trained strictly on folds `{2, 3}`, `0` overlap with `{0, 1}`), trained end-to-end strictly on **fold-1** `JointBagSpec` bags (100% OOS for Forward, NO `--allow-in-sample-forward-train`), validated on **fold-0** + `eval_1012_v13cond`.
3. **Arm B' (Full-Data Pretrained Joint, Matched Fold-1 Data & Steps):** Initialized from `35815` (`runs/forward_v10_alldata/stage1/ema_best.pt`, 100% clean spectra, `eval_1012` + `extra_2148` + H2 explicitly excluded), trained end-to-end on the **EXACT SAME fold-1 bags and steps** as Arm A (`--allow-in-sample-forward-train`). **Arm A vs Arm B'** isolates whether in-sample Forward pretraining causes over-trust!
4. **Arm B (Full-Data Pretrained Joint, Full Folds `{1, 2, 3}`):** Same `35815` init, trained on all folds `{1, 2, 3}` (3x joint data; plus scaling to `105k` with `pt80k` if positive). **Arm B vs Arm B'** isolates joint data scaling.
5. **Ablation Axes (Rule 8 / Rule 9):** `w_l2sp ∈ {1.0, 2.0, 10.0}` (decoupled decay toward pretrain anchor), `w_aux_nll ∈ {0.0, 0.1}`, `K_grad ∈ {16, 32}`, `frag_post_dim ∈ {0, 32}`, `context_mode ∈ {dual_stream, context_in_trunk, posthoc_pi_only}`, `--freeze-forward` (exact apples-to-apples detached comparison).

### Pre-Registered Predictions (Rule 2, Anchored to `v31_anchor (35660) = 0.7336 BCM_v13cond <-> LB 0.494`, `v32_zeroshot = 0.7590 BCM_v13cond <-> LB ~0.515`)
- **Arm D (Detached `E-v33-v1` with `Forward-v10` + `P_pred_absent` + `M=8` `q_unif` templates):**
  - Predicted `BoardClassMix_v13cond`: **`0.785–0.805`** (`+0.026–0.046` vs `v32_zeroshot`), `v13_C2(zp)`: **`+0.030–0.050`**, projected LB **`0.535–0.555`**.
- **Arm A / B' / B (`JointForwardPairformerV33` with live `h_post(c,p)` + end-to-end Forward gradients):**
  - Predicted `BoardClassMix_v13cond`: **`0.810–0.840`** (`+0.020–0.035` over Detached Arm D), `v13_C2(zp)`: **`+0.025–0.045`** over Detached Arm D, projected LB **`0.560–0.595`** on 25.5k bags (scaling toward **`0.62–0.70+`** with 105k union bags + context tokens + 1-step recycling).
- **Mandatory Gates (Fail-Closed, Block `best.pt` & Panel Eval Exit 2 on Failure/Vacuous):**
  - `k_grad_numerics_parity`: `max_abs_diff == 0.0`, `hybrid_max_abs_diff == 0.0`, `pre_sub_max_rel_diff <= 1e-3`, `k_grad_probe_auroc <= 0.52`.
  - `joint_same_formula_swap` (`ll_phys` AND `ll_total` with DB priors cleared & `c1_*` permuted): AUROC `<= 0.52` (bootstrap 95% CI reported).
  - `train_truth_rival_bias` (merging Forward pretrain truths + joint train truths): `|bias| <= 0.15` nats, non-vacuous.
  - All 7 Rule-1 cells (`np250, np_lowlit, np_highlit, heavy550_notwin, pub, e180, c3`) + `cho_only` + `v13_C2(zp)` + per-route C3-truth MRR reported with paired family-cluster bootstrap 95% CIs.

### Analytic Compute & Memory Budget (RTX 5090, 32 GiB VRAM)
- **Code:** `.worktrees/v33-joint-e2e` (`feat/v33-joint-e2e`, `8db1b0bb` + `34d6704f` + A/B/C patch; `43/43` unit tests).
- **Pre-launch GPU BF16 smoke check:** 200 steps on fold-1 real `JointBagSpec` bags (`~1 min` GPU, verifies scale-aware pre-sub parity under real BF16 + `K_grad=32 / K_total=128` VRAM).
- **Predicted Training Cost (`B=2, accum=4, K_grad=32, K_total=128`):**
  - Analytic VRAM: `~4–10 GiB` peak (`--vram 18`, `--mem 12G`), `~28–42 ms/bag` -> fold-1 (`~5.5k` retained bags) = **`~3–4 min/epoch` (`~15–20 min` for 5 epochs)**; folds `{1,2,3}` (`~16.5k` bags) = **`~10–12 min/epoch` (`~30–36 min` for 3 epochs)**.
- **Predicted Serve Cost (`eval()`, `no_grad`, `K_total=128`):** `~12–18 ms/bag` on RTX 5090, `~30–45 ms/bag` on `2xT4` (`< 1 min` for 1,000 test bags).

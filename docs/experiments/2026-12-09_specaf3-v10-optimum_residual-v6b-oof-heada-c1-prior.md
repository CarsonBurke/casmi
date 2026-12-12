---
date: 2026-12-09
line: specaf3-v10-optimum
arm: residual-v6b-oof-heada-c1-prior
status: planned
topics: forward-model, retrieval-recall, library-matching, catalogue-prior, neural-ranker
result: unknown
---

## 2026-12-09: residual-v6b-oof-heada-c1-prior (specaf3-v10-optimum)

### Question
Does fixing all five measured root causes of `SpecAF3-v9-Optimum`'s `-0.26..-0.45` gap vs `v13_shipped` in one unified, lossless model (`SpecAF3-v10-Optimum`, branch `specaf3-v9-optimum @ 1a1f19c2`):
1. Preserving and freezing clean `v6b` (`runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_fixed.pt`) for BOTH `model.forward_v5` and `model.latent_ce_est` (`--preserve-clean-forward-v5 --fwd-lr-mult 0.0`) + restoring `FastBagPacker(denoise_cfg='ABC')` serving parity;
2. Adding a calibrated, bag-max-centered live residual `ll_fwd` skip (`softplus(raw_w_fwd_res) = 0.60`, zero-init residual head) in `JointOptimumPosteriorHead`;
3. Unblinding honest 4-fold skeleton-disjoint OOF `head_a_v4` (`Spec2FP-v4`, `ov_ik=0, ov_sk=0`, verified `+0.147` 2-fold OOF lift on `timstof_nhood_DB` in `mlq 34662`);
4. Activating clean 6-D OOF `stage_a_prior_head` (`a1_priors_u8.npy`, zero `pc_sids`/`in_library`, verified `+0.153` `R@64` lift on `writer_unexposed_DB` in Track 41) + content-excluded `data/library` C1 union (`FastC1LibraryIndex`) in BOTH OOF slate mining and serving (`train == serve`);
5. Enforcing `--v9-sg-weight 0.35` (`force_drop_prior=True`, preserved across `B=1` splits), `2.5M` `B=1` frag-cap, and `--dilution-alarm-every 500` (anchored to step-0 frozen `v6b` `ll_fwd` on 100 skeleton-disjoint owners excluded from training & all gate strata);

close the gap to and surpass `v13_shipped` (`0.529` LB) on paired full-90.8M `metric_key` promotion gates?

### Treatment, Control & Data/Code
- **Code:** `.worktrees/specaf3-v9-optimum` (`1a1f19c2`, 54/54 targeted tests green).
- **Controls (paired on identical query sets, `metric_key` scoring, 2,000-draw family bootstrap 95% CIs):**
  - `v13_shipped` (board `0.529`, ref `59392985`): `dedup_h2_enveda_ext = 0.8385`, `writer_unexposed_DB = 0.7122`, `w1_c1 = 0.8338`, `timstof_nhood_DB = 0.9100` (`e180 = 0.9118`, `np = 0.9545`, `h2 = 0.8385`).
  - `v13_pure_phys_db` (pure physics, no C1/prior/`c2`): `dedup_h2_enveda_ext = 0.7689`, `writer_unexposed_DB = 0.5477`, `w1_c1 = 0.5324`, `timstof_nhood_DB = 0.7759` (`e180 = 0.8493`, `np = 0.5238`, `h2 = 0.7689`).
  - `Spec2FP-v4` 90.8M baseline (`metric_key`-fixed, `mlq 34683`): `dedup_h2_enveda_ext = 0.5131` (`R@128=0.8716`), `writer_unexposed_DB = 0.2826` (`R@128=0.7460`), `w1_c1 = 0.4208` (`R@128=0.8571`), `timstof_nhood_DB = 0.5972` (`R@128=0.9173`).
  - Note: we explicitly retire the miscalibrated `present * 0.72` board screen (which over-projects `v13_shipped` itself at `0.910 * 0.72 = 0.655` vs `0.529` actual board).
- **Strict Embargo:** Dual-identity (`raw ik14` UNION `metric_key`) zero-overlap assertion against `V4 + H2 + W1 + H1 + NP500` on both OOF slate owners and `stage_a_prior_head` fit owners. Zero NIST, zero third-party weights, zero `pc_sids`/`in_library`.

### Pre-Registered Predictions & Stop/Promotion Bars

#### Stage 0: `v10` Step-0 Gate (`mlq 34691`, frozen clean `v6b` + `denoise='ABC'` + `head_a_v4`, zero prior/C1/training)
- **Measured quantities:** `in_k` AND `all` MRR@25 for `ll_fwd_clean`, `head_a_v4`, and 2-fold family-OOF `(ll_fwd_clean + head_a_v4)` across every stratum, reporting `e180`, `np`, and `h2` separately.
- **Predictions:**
  - `ll_fwd_clean` alone reaches `~0.72–0.80` on `dedup_h2_enveda_ext` (full 109q) and `~0.68–0.76` on `timstof_nhood_DB` (`all`).
  - 2-fold OOF `(ll_fwd_clean + head_a_v4)` clears `v13_pure_phys_db` (`0.776` all / `0.830` `in_k`) on `timstof_nhood_DB` (`P ~ 0.65`) and approaches `0.80+` on `dedup_h2_enveda_ext`.
  - If `ll_fwd_clean + head_a_v4` stays below `0.75` `in_k` on `timstof_nhood_DB`, diagnose `forward_v5` ceiling before committing full `v10` GPU budget.

#### Stage 1: Trained `v10` Gate (fixed budget `<= 5.0 GPU-h` / `10,000` steps on 5090)
- **Required promotion bars (paired 2,000-draw family bootstrap 95% CI, `metric_key` scoring):**
  1. **Standing single-channel & 2-weight OOF fusion parity:** On every gate stratum, `v10_posterior >= max(ll_fwd_clean, head_a_v4)` AND `v10_posterior >= oof_2weight(ll_fwd_clean, head_a_v4)` with `ci_lo >= -0.01`.
  2. **Vs `v13_pure_phys_db`:** Statistically significant win (`ci_lo > 0`) on `dedup_h2_enveda_ext`, `writer_unexposed_DB`, `timstof_nhood_DB_np`, and `w1_c1`.
  3. **Vs `v13_shipped` (decision / stop rule — DB-present slices of W1/H2, with board-calibrated `timstof_nhood_W1` `r=0.86` & `writer_unexposed_W1` `r=0.95` full-W1 checks before any Kaggle submission):**
     - **Promotion to full 25k convergence & Kaggle 2xT4 rehearsal:** paired 95% CI vs `v13_shipped` has `ci_hi >= 0.0` (statistical tie or win) on `dedup_h2_enveda_ext`, `writer_unexposed_DB`, and `timstof_nhood_DB` (reporting `e180`, `np`, `h2`, and `low_lit_np` readouts separately), AND `w1_c1` within `-0.03`.
     - **Hard stop rule:** If at 10k steps (`<= 5.0 GPU-h`) the paired 95% CI upper bound vs `v13_shipped` is `< -0.03` on `dedup_h2_enveda_ext` OR `writer_unexposed_DB` OR `timstof_nhood_DB`, **stop iterating on this `v10` formulation** and diagnose/pivot rather than spending further GPU-hours.
     - **Step-0 early read:** Report `v10` step-0 (`mlq 34696`, frozen clean `v6b` `ll_fwd_clean` + 2-fold OOF `ll_fwd_clean + head_a_v4`) on all primary strata AND on the secondary `low_lit_np` (`is_np_a1 & lit <= 10`) readout next to `v13_pure_phys_db` and `v13_shipped` with paired 95% CIs.
     - **Board-read offset note:** A DB-only (`enable_head_c=False`) `v10` starts `~0.06–0.07` behind `v13_shipped` on the board (`58641629` / `59109045`); any full board bid must either include `HeadC1StepProposer` (`8c9ffa41`) or explicitly pre-register that DB-only offset.
  4. **Calibration & SwapGuard:** Both prior-on (`force_drop_prior=False`) and prior-off (`force_drop_prior=True`) SwapGuard pass (`z_perm_true <= 0.0`, `perm_mrr25 <= 0.100`), with non-degrading `cond_nll`, `top1_ece`, and `absent_brier`.

### Compute & Memory Budget (Predicted vs Analytic Minimum)
- **4-fold skeleton-disjoint OOF `Spec2FP-v4` (`mlq 34653–34656`):** `~3.5 GPU-h` total (`~52 min/fold` at `4,940 bags/s`, `500 W`, `12.1 GiB` VRAM, `4.4 GiB` anon RSS; analytic min `~3.2 GPU-h` at 5090 BF16 matmul throughput).
- **OOF 90.8M `K=64/128` slate mining + OOF `stage_a_prior_head` + C1 union:** `~0.15 GPU-h` (`~6–9 min`, `<= 8 GiB` VRAM, `<= 6 GiB` anon RSS).
- **`v10` 10k-step training (`--fwd-lr-mult 0.0`, frozen `forward_v5` + `latent_ce_est`):** `~3.0–4.5 GPU-h` (`~40%` less backward compute & VRAM than unfrozen `v9`; peak VRAM `<= 18 GiB`, peak anon RSS `<= 8 GiB`).
- **Step-0 / 10k 1,182q full-90.8M promotion gate:** `~8–10 min` (`8 GiB` VRAM, `3.3 GiB` anon RSS).

### 2026-12-09 Stage-0 Readout (`mlq 34696`, `v10` step-0, full `1,182` queries, `metric_key`, `denoise='ABC'`, `K=128` plain Head-A)
- **Artifact:** `data/tmp/v10_step0_1182q_gate/summary.md` (`git_sha=50f66479`, `wall=2420.62s` co-scheduled with Fold 3, peak RSS `4.43 GiB`, peak VRAM `3.47 GiB`).
- **Clean `v6b` (`ll_fwd_clean`) & 2-weight OOF `(ll_fwd_clean + head_a_v4)` vs `v13_pure_phys_db` (zero training, zero prior, zero C1):**

| Stratum | N (`in_K`) | `ll_fwd` ALL / `in_K` | `head_a` ALL / `in_K` | `oof_fwd+heada` ALL | `v13_pure_phys_db` ALL / `in_K` | `v13_shipped` ALL / `in_K` |
|---|---:|---:|---:|---:|---:|---:|
| `dedup_h2_enveda_ext` | 109 (95) | **`0.7770` / `0.8915`** | `0.5181` / `0.5944` | `0.7658` | `0.7689` / `0.8559` | `0.8385` / `0.9296` |
| `timstof_nhood_DB` | 798 (732) | `0.7414` / `0.8083` | `0.5984` / `0.6524` | **`0.7623`** (`~0.831` `in_K`) | `0.7759` / `0.8283` | `0.9100` / `0.9430` |
| `timstof_nhood_DB_e180` | 536 (511) | `0.8434` / `0.8846` | `0.6632` / `0.6956` | **`0.8533`** (`~0.895` `in_K`) | `0.8493` / `0.8866` | `0.9118` / `0.9372` |
| `timstof_nhood_DB_np` | 153 (126) | `0.3590` / `0.4360` | `0.4287` / `0.5206` | **`0.4832`** (`~0.587` `in_K`) | `0.5238` / `0.5712` | `0.9545` / `0.9765` |
| `c2_nhood70_462q` | 462 (433) | **`0.8138` / `0.8683`** | `0.6043` / `0.6447` | **`0.8181`** | `0.8213` / `0.8668` | `0.8886` / `0.9279` |
| `writer_unexposed_DB` | 378 (282) | `0.4451` / `0.5966` | `0.2840` / `0.3807` | `0.4428` | `0.5477` / `0.6270` | `0.7122` / `0.7844` |
| `w1_c1` (DB-only, no C1) | 175 (150) | `0.4564` / `0.5325` | `0.4209` / `0.4911` | `0.5093` | `0.5324` / `0.5707` | `0.8338` / `0.8486` |

- **SwapGuard (`n=95`, right-vs-permuted spectra on `specaf3_use_cep_head=True` step-0):** `z_perm_true_prior_on = -0.12174`, `z_perm_true_prior_off = -0.12174`, `perm_mrr25 = 0.02056` (**PASS**; right-vs-permuted `absent_auroc = 0.98105`, NOT present-vs-absent calibration). Note: Sections 2/2b posterior rows of `summary.md` were affected by stale `af3_cep_head` and are superseded once rebuilt with `specaf3_use_cep_head=False`.
- **Stage-0 Verdict:** **Parity with `v13_pure_phys_db` on `in_K` (zero training, zero prior, zero C1).** Clean `v6b` (`ll_fwd_clean`) beats `v13_pure_phys_db` on `dedup_h2_enveda_ext` (`0.7770 / 0.8915` vs `0.7689 / 0.8559`) and ties on `c2_nhood70` `in_K` (`0.8683` vs `0.8668`); 2-weight OOF `(ll_fwd_clean + head_a_v4)` ties `v13_pure_phys_db` `in_K` on `timstof_nhood_DB` (`~0.831` vs `0.8283`) and trails on `all` where plain Head-A reach is lower (`writer_unexposed_DB`: `0.443` vs `0.548` all, `0.597` vs `0.627` `in_K`, before `stage_a_prior_head` + C1 union).
- **Diagnostic catch in `ema_step0.pt` builder:** The ad-hoc step-0 checkpoint inherited `specaf3_use_cep_head=True` from `v8_ckpt` (whereas `run_specaf3_v9_optimum.py:360` sets `specaf3_use_cep_head=False`), injecting stale `v8` Sobol probit noise (`-0.075..-0.193` on `posterior` vs `ll_fwd`). Rebuilt `ema_step0.pt` with `specaf3_use_cep_head=False` so step-0 `posterior == ll_fwd` bit-exact.

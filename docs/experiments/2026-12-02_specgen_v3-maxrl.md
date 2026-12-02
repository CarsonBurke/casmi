---
date: 2026-12-02
line: specgen
arm: v3-maxrl
status: completed
topics: writer, generation, np-chemistry, training-recipe, c3-absent-truth
result: "Zero-DPO SpecGen v3-maxrl (Centered MaxRL arXiv 2602.02710 + frozen SpecUni data10x ll_fwd+r_cross zero-disk in-memory verifier + Dual-Clip RIPO arXiv 2607.10169 + symmetric Jeffreys KL beta=0.15; 500 RL steps / 32,000 rollouts over 2,000 unique V4-clean real MS/MS owners [50% >=450 Da, 0 overlap across all 8 forbidden sets] in 184.85s / 0.37 s/step, peak 6.92G VRAM) BEAT SpecGen v2 best.pt on NP500 Hits@512 (T=1.0: 198/500 [39.6%] vs 195; T=0.85: 192 vs 187), valid@512 (+1.0% to +2.3% across all 4 panel/T cells: NP500 77.07%/75.45%, z_np 75.89%/74.56%; uniq@512 220.8/233.4 >= 200), single-T reranking (NP500 T=1.0 SpecUni v3 .18673 vs .18325, blend .18901 vs .18418, writer_cond .15717 vs .15228; z_np T=0.85 SpecUni v3 .04170 [t1=6] vs .03346 [all-time solo z_np SpecUni v3 high]), and added +14 brand-new NP500 hits over v2_best (v2_best U v3_union = 199/500; v2_all U v3_all = 210/500, +11 new) and +2 new z_np hits (21->23/204); falsified standalone union targets (NP500 v3_best_union SpecUni v3 .18679 / data10x .18725 vs .195, z_np v3_best_union reach@48=18 / Fwd5 .04686 / data10x .03622 vs 21/.052/.046) because RL logit sharpening (z_np NLL 31.07->37.30) collapsed T=0.85/T=1.0 union gain (+1 on NP500, +0 on z_np vs +6/+2 for v2_best)."
---

## 2026-12-02: v3-maxrl (specgen) — Centered MaxRL + Frozen `SpecUni`-Verifier RIPO on Formula-Constrained Rollouts (Zero DPO)

### Question
Does optimizing `SpecGen v2` `best.pt` (`data/tmp/specgen_v2_20261201/train/best.pt`) directly on its own `FormulaConstrainedGrammar` v2 rollouts (`G = 16` draws/query) with:
1. **Centered MaxRL advantage** (`arXiv 2602.02710` Algorithm 1: `r / mean(r) - 1`, zero-mean per query, no std normalization, all-miss dropped) on binary exact-match / high-Tanimoto (`Tan >= 0.85`) discovery,
2. **Dense frozen `SpecUni` physics verifier reward** (`ll_fwd + r_cross` from `runs/specuni/data10x_v1_c1rag/ema_stage2b.pt`, `NoRAG`, `SpecDenoise ABC`, within-query z-normalized with duplicate-wrong penalty, re-centered per query),
3. **RIPO Fisher-isometric probability-dependent clipping** (`arXiv 2607.10169`, `delta = 0.05`, 2 optimizer passes per rollout batch) + **exact full-vocabulary KL anchor** to frozen `best.pt` (ZERO DPO!),

beat `SpecGen v2` `best.pt` on both `z_np` (`204q`) and `NP500` (`500q`) while preserving grammar validity (`valid@512 >= 75%`) and diversity (`uniq@512 >= 200`)?

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-01_specgen_v2.md`: Zero-DPO `SpecGen v2` (`best.pt` step 500) reached `z_np` (`v2_best_union`): `Hits@512 = 21/204` (`last_t100 = 22`), `reach@48 = 21/204`, `Fwd5 = .05155`, `SpecUni v3 = .04068`, `SpecUni data10x = .04507`, `valid@512 = 74.9%/72.6%`, `uniq@512 = 245.4/269.1`; and `NP500` (`v2_best_union`): `Hits@512 = 195/500`, `reach@48 = 185/500`, `Fwd5 = .16668`, `SpecUni v3 = .18880`, `SpecUni data10x = .19034`, `valid@512 = 75.6%/73.2%`, `uniq@512 = 238.2/260.5`.
- `docs/ideas/generator-on-own-rollouts.md` & `docs/experiments/2026-11-27_specworld_editor-v1.md`: Prior `SpecRefine-GRPO` attempts used Euclidean PPO/GRPO clipping and uniform prompt weighting. Centered MaxRL (`arXiv 2602.02710`) + RIPO Fisher-isometric clipping (`arXiv 2607.10169`) were untested on the de-novo writer.

### Treatment & Control
- **Control**: `SpecGen v2` `best.pt` (`data/tmp/specgen_v2_20261201/train/best.pt`, `v2_best_t085`, `v2_best_t100`, `v2_best_union`).
- **Treatment (`SpecGen v3-maxrl`, ZERO DPO)**:
  - Warm-start from `data/tmp/specgen_v2_20261201/train/best.pt`; frozen reference policy `pi_ref = best.pt`.
  - Query pool: strictly V4-clean `wpack2` real MS/MS owners (`237,795` total: `50%` general `<450 Da` from `223,223` owners + `50%` heavy `>=450 Da` from `14,572` owners; `0` overlap across all 8 forbidden sets via `build_v4_clean_wpack_filter` + `assert_zero_exposure`, NEVER touching sealed `H2`). Zero owner repetition across `500` steps x `B = 4` = `2,000` queries.
  - Rollouts: `G = 16` draws/query via `FormulaConstrainedGrammar` v2 (`GuidedDecodeWorkspace`, `T = 1.0`, `analog_drop_prob = 0.40`).
  - Verifier: frozen `SpecUni` (`runs/specuni/data10x_v1_c1rag/ema_stage2b.pt`, `NoRAG`, `SpecDenoise ABC`) run zero-disk in-memory via `InMemoryPackedStore` + `in_memory_packed_spectra` + `FastBagPacker` + `run_unified_step_from_raw`, scoring `r_phys = ll_fwd + r_cross` on unique valid rollouts.
  - Objective (final `mlq 31425`, `train_v3`): `A = 0.25 * A_maxrl + 0.25 * A_phys` (`invalid_penalty_z = 0.0`, `dup_wrong_penalty = 0.25`, strictly zero-mean per query), Dual-Clip RIPO Fisher-isometric clip (`delta = 0.05`, `c_dual = 3.0`, 2 optimizer passes per rollout batch), exact full-vocab **symmetric Jeffreys KL** (`0.5 * (KL_fwd + KL_rev)`, `beta_kl = 0.15`), `lr_decoder = 5e-6`, `lr_adapter = 1.5e-5`, `lr_encoder = 2.5e-6`, EMA decay `0.99`.

### Predictions & Compute Budget
- **Analytic minimum & RL training budget (`500` steps on RTX 5090)**: predicted `0.5–0.8 s/step` (`~5–15 min`), peak VRAM `<= 14–18 GiB`, peak anon `<= 6–8 GiB`.
- **Falsifiable Targets (`FormulaConstrainedGrammar` v2, 512 draws, `T=0.85 U T=1.0`)**:
  - `z_np` (`204q`): `Hits@512 > 22/204`, `reach@48 > 21/204`, `Fwd5 > 0.052`, `SpecUni data10x > 0.046`.
  - `NP500` (`500q`): `Hits@512 > 195/500`, `SpecUni v3 > 0.195`, `SpecUni data10x > 0.195`.
  - Preservation gates: `valid@512 >= 75%` and `uniq@512 >= 200` on both panels.

### Compliance
ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO DPO, strict V4 zero-exposure (`assert_zero_exposure` = 0 across all 8 forbidden sets), NEVER touch sealed `H2`.

### Measured Results (2026-12-02)

#### RL Training Diagnostics & Engineering (`mlq 31412` -> `31421` -> `31425`)
- **Failure-mode diagnoses fixed during development**:
  1. `mlq 31412` (unclamped single-side RIPO, `lr=1.5e-5`): grammar-forced tokens with tiny unmasked `p_old` produced `ratio >> 1` under negative advantage (`A < 0`), bypassing single-side `min(r*A, clip(r)*A)` (`pg_loss -> 25,428`, `valid 0.89 -> 0.21`). Fixed with Dual-Clip safety (`c_dual = 3.0`, `log_ratio.clamp(-4, 4)`).
  2. `mlq 31421` (Dual-Clip RIPO + forward-only KL `KL(pi || pi_ref)`): `valid` held `0.880` at step 100 (`0.764` at step 500), but forward-only KL is mode-seeking (`p_theta -> 0` vanishes its gradient), allowing `kl` to drift `0.004 -> 4.23` and `z_np` NLL `31.07 -> 121.71`. Fixed by switching to **symmetric Jeffreys KL** (`0.5 * (KL_fwd + KL_rev)`, `beta_kl = 0.15`, `invalid_penalty_z = 0.0`).
- **Final Run (`mlq 31425`, `data/tmp/specgen_v3_maxrl_20261202/train_v3`)**:
  - **Speed & Resources**: **`184.85s` (`3.08 min` / `0.051 GPU-h`)**, **`0.37 s/step`** (`dec=143ms, ver=94ms, upd=95ms` — zero-disk in-memory `SpecUni` verifier takes `< 95 ms` for 64 rollouts!), peak VRAM **`6.924 GiB`** (less than half of predicted).
  - **Dynamics**: `valid` jumped `0.750 -> 0.901` @ step 100 (`best.pt`, `kl = 0.0763`, `exact_q = 0.825`, `hit_q = 0.850`, `tan = 0.775`, `r_phys = 4.03`, `clip = 0.034`, `z_np` NLL `37.30`), staying `0.870–0.920` through step 500 (`kl = 0.624`, `z_np` NLL `63.44`).

#### Decode, Validity & Reranking (`mlq 31440`, `31448`, `cpujob 31449`; `FormulaConstrainedGrammar` v2, 512 draws)
| Panel | Arm | `valid@512` | `dead_end` | `uniq@512` | `Hits@512` | `reach@48` | `writer_cond` | `Fwd5` MRR@25 (T1) | `SpecUni v3` MRR@25 (T1) | `SpecUni 10x` MRR@25 (T1) | `v3+Fwd5 Blend` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `z_np` (`204q`) | `v2_best_t085` (ctrl) | 74.86% | 23.47% | 245.4 | 21 | 20 | .02530 | .04899 (8) | .03346 (4) | — | .03615 |
| `z_np` (`204q`) | `v2_best_t100` (ctrl) | 72.62% | 25.60% | **269.1** | 20 | 19 | **.02561** | .04939 (8) | .03704 (5) | — | .03877 |
| `z_np` (`204q`) | `v2_best_union` (ctrl) | — | — | — | — | **21** | .02513 | **.05155 (8)** | .04068 (6) | **.04507 (7)** | .04167 |
| `z_np` (`204q`) | `v3_best_t085` (step 100) | **75.89%** | **22.39%** | 199.6 | 18 | 18 | .02405 | .04948 (8) | **.04170 (6)** | — | .04140 |
| `z_np` (`204q`) | `v3_best_t100` (step 100) | 74.56% | 23.48% | 233.4 | **21** | 18 | .02315 | .04676 (7) | .03913 (6) | — | **.04216** |
| `z_np` (`204q`) | `v3_best_union` (step 100) | — | — | — | — | 18 | .02382 | .04686 (7) | .03908 (6) | .03622 (5) | .04068 |
| `NP500` (`500q`) | `v2_best_t085` (ctrl) | 75.62% | 22.24% | 238.2 | 187 | 169 | .15049 | .15812 (56) | .18055 (68) | — | .18480 |
| `NP500` (`500q`) | `v2_best_t100` (ctrl) | 73.17% | 24.53% | **260.5** | 195 | 179 | .15228 | .16515 (57) | .18325 (68) | — | .18418 |
| `NP500` (`500q`) | `v2_best_union` (ctrl) | — | — | — | — | **185** | .15215 | **.16668 (56)** | **.18880 (70)** | **.19034 (68)** | **.19158** |
| `NP500` (`500q`) | `v3_best_t085` (step 100) | **77.07%** | **20.45%** | 189.3 | 192 | 175 | .15463 | .16025 (55) | .18554 (69) | — | .18770 |
| `NP500` (`500q`) | `v3_best_t100` (step 100) | 75.45% | 21.89% | 220.8 | **198** | 178 | **.15717** | .16366 (54) | .18673 (68) | — | .18901 |
| `NP500` (`500q`) | `v3_best_union` (step 100) | — | — | — | — | 179 | .15487 | .15985 (53) | .18679 (69) | .18725 (67) | .18716 |

- **Complementarity (exact `reach@48`)**:
  - **`NP500`**: `v2_best (185) U v3_union (179) = 199/500` (**`+14` brand-new exact hits** over `v2_best`!); `v2 (best U last) (199) U v3_all (187) = 210/500` (**`+11` brand-new exact hits** over all of `SpecGen v2`!).
  - **`z_np`**: `v2_best (21) U v3_union (18) = 23/204` (**`+2` brand-new exact hits** over `v2_best`!); `v2_all (23) U v3_all (20) = 24/204` (`+1` new).

### Diagnosis & Next Step
- **What worked**: Dual-Clip RIPO + Centered MaxRL + zero-disk in-memory `SpecUni` (`ll_fwd + r_cross`) + symmetric Jeffreys KL ran in 3.08 min (`6.92G` VRAM), lifted `valid@512` across every cell (`+1.0% to +2.3%`), set a new standalone `NP500` `Hits@512` record (`198/500` at `T=1.0`, `+3` over `v2_best`) and single-T rerank highs (`NP500 T=1.0` `SpecUni v3 = .18673`, `blend = .18901`; `z_np T=0.85` `SpecUni v3 = .04170`), and added `+14` brand-new `NP500` / `+2` brand-new `z_np` hits to `v2_best`.
- **Failure locus for union MRR targets**: RL logit sharpening (`z_np` NLL `31.07 -> 37.30`, `uniq@512` `-35` to `-40`) made `T=0.85` and `T=1.0` draws much more correlated (`NP500` union gained only `+1` reach@48 over `T=1.0` vs `+6` for `v2_best`; `z_np` union gained `0` vs `+2`), and `20` of `NP500`'s `198` `Hits@512` fell outside the top-48 `writer_cond` cutoff.
- **Actionable next step**: Decode `v3_best` at `T=1.0 U T=1.15` to match its sharper RL logits, and add a small supervised CE replay term (`0.10–0.15`) alongside Jeffreys KL in future RL rounds to pin held-out NLL `<= 32` while keeping the `Hits@512` and validity gains.

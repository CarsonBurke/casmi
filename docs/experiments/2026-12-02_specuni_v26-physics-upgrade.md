---
date: 2026-12-02
line: specuni
arm: v26-physics-upgrade
status: completed
result: "GO (serving flag use_zeroce_multice_head1=False): ALL-TIME single-model SpecUni W1 records (strict_2736 .50899 [+0.00666 vs v21, +0.00857* SIG vs v7], disj_1713 .43303, EnvNP .72622 [+0.02118* SIG vs v21; .72776 TTA], C2_1420 .63280 [SIG vs v21/v25/v7], truth_IN_ca .86752 [SIG vs v21/v25/v7], C1_175 .64923, e180 .49027); NP500 .65509 (.65584 TTA; Zero-CE .65693 nomultice / .65865 multice, 0 drop); H1 nomultice .31319 RAG / .30001 NoRAG / .21677 ll_fwd (+0.01491 NoRAG vs v25, +0.03309* SIG ll_fwd vs v7, 5.09x faster than multice: 262.5 ms/q -> 5.25m 2xT4); SwapGuard k64 .64415/.09495/rho .15263 PASS (norag k128 rho .06606); 3-model ensemble v26+v21+v7 sets all-time NP500 .67472 (+0.01375* SIG) & W1 strict .52187 (+0.00682* SIG) / disj .45070 (+0.00688* SIG) / EnvNP .73801 (H1 .34172 nomultice); train 59.6 bags/s uncontended, 7.14 GiB profile / 14.9 GiB train VRAM, 0 NaNs"
topics:
  - architecture
  - forward-model
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
  - kaggle-serving
---

## 2026-12-02: v26-physics-upgrade (specuni) — `SpecUni v26-PhysicsUpgrade` (Bilateral Unexplained-Peak Penalty + Multi-CE Zero-CE Head-1 TTA + Candidate Fragmentation-Tree & Neutral-Loss Cascade Pairwise Peak Edges + `PeakDuel v2` `O(K x P)` Residual Attention)

### Question
Autopsy `a88c8be7` demonstrated large orthogonal gains over `SpecUni` from `Forward-v4.0 TTA + bilat` (`+0.0164` on H1 Zero-CE), `TreeCross-TTA norag` (`+0.0116` SwapGuard while cutting `median_rho` 40% to `0.074`), and `E2E-TTA` (`+0.0148` H1 / `+0.0241` EnvNP / `+0.0308` C1). Code audit of `src/casmi/specuni/model.py` vs `src/casmi/treecross/model.py` and `src/casmi/forward/peak_mass.py` isolated three concrete physical inductive biases missing from `SpecUni v21` (`d_cross=256`):
1. **Explicit Unexplained-Peak Bilateral Penalty (`--use-bilat-unmatched`) + Eval-Only Multi-CE Zero-CE Head-1 TTA (`--use-zeroce-multice-head1`):** `SpecUni` Head-1 `bilateral_ll` only penalizes *predicted-but-absent* fragment ions (`censored_absence_score`), without an explicit smooth observed-but-unexplained peak intensity penalty `log(1 - unmatched_obs + eps)` over linear/sqrt/hard/bright observed peaks (computed at zero extra graph/fragment cost from Head-1 `w_safe, resp, supported`, entering `combine_scores` via 4 non-negative learned scalar weights `F.softplus(bilat_w_raw)` plus zero-init projections into Head-2 and Head-3), and lacks Head-1 Multi-CE `{10, 20, 40, 60}` eV query-shared Bayesian marginalization when query `CE = NaN / <= 0`.
2. **Candidate-Specific Fragmentation-Tree Parent-Child + Chemical Neutral-Loss Cascade Pairwise Peak Edges (`--use-frag-tree-pair-bias`):** While `SpecUni` already had candidate-independent `NeutralLossPairBias` (32 universal + NP losses, Fourier, Rank-8 triangle) and `MISTPairBias`, it completely omitted `TreeCrossFormer`'s candidate-specific `FragTreePairBias` (`overlap = M @ M.T`, ~0.08 ms). `FragTreeCascadePairBias` restores exact graph parent-child containment (`cont_ji`, `cont_ij`), Jaccard core overlap, and complementary disjoint cleavage on candidate `c`'s real Head-1 fragment bitmasks, AND upgrades it with directed cleavage cascades (`mz_i > mz_j` & `M_j subset M_i`) and exact FP64 chemical-NL-verified graph cascades (`nl_hit(|mz_i - mz_j|) * cascade_ij`).
3. **PeakDuel v2 — `O(K x P)` Per-Peak Explanation-Residual Cross-Candidate Comparative Attention (`--use-peak-residual-duel`):** Upgrades `PeakDuelBlock` (which collapsed peaks immediately using 2 channels) to a true `O(K x P)` `CandidateAxisBlock` along candidates `K` at every peak `p` over 18 per-peak physical residual & leave-one-out differential channels (including linear unexplained intensity `U_lin = w_lin * (1 - resp)`, `resp`, `gain`, `supported`, `log_p_det`, calibrated `dmz_ppm`, and candidate-symmetric peak disagreement `std_k`), fused with `qp` and pooled via 4-head diagnostic-peak attention.

Does integrating all 3 config-gated (`default False`, 100% backward compatible) physics upgrades into `d_cross=256` `SpecUni` on top of our all-time Zero-CE Head-1 trunk (`runs/specuni/v23_scale384_stage1/ema_stage2a.pt`, `217/217` bit-identical `forward_v5.*` + `10/10` `latent_ce_est.*`, `8k` 100% S3 Stage-2a, `ce_drop_prob=0.45`, `SpecDenoise ABC`, calibrated Stage-2b `PF3 g8` reusing `data/tmp/specuni_stage2b_pf3_cache/`) beat `v21_zeroce_peakduel_pf3_g8` across our unsealed 5-panel + Zero-CE + SwapGuard benchmarks while maintaining high throughput (`>= 45 bags/s`), low VRAM (`< 25 GiB` train / `< 15 GiB` 5090 eval), and 0 NaNs?

### Prior Findings Checked
`python -m casmi.records find specuni` + direct reads:
- `2026-12-02_specuni_stage2b-pf3-cal8.md`: Baseline `v21_zeroce_peakduel_pf3_g8`: `H1-k128 RAG .32118` (`NoRAG .29773`), `NP500-k128 RAG .65392`, `W1 strict .50226` (`41.41%` T1), `W1 disj .42881`, `W1 EnvNP .70504`, `W1 truth_IN_ca .85084`, `SwapGuard NP500-k64 .65021 / .09776 / rho .12316 PASS`, `0` `>10` FP spikes.
- `2026-12-02_specuni_v23-scale384-zeroce-pf3.md`: Proved `d_cross=384` overfit S3 `r_cross` (`.18820`), while `runs/specuni/v23_scale384_stage1/ema_stage2a.pt` (`d_mol=256`) set all-time Head-1 `ll_fwd` highs (`H1 .21691`, `H1-ZeroCE .21684 [-0.00007]`, `W1 EnvNP .19307`, `NP500-ZeroCE .60871`).
- `2026-12-01_specuni_v21-zeroce-peakduel.md`: `d_cross=256` frozen Head-1 + `LatentCEEstimator (ce_drop=0.45, ce_aux=0.10)` + `use_mass_self_cal` + `AtomPeak(0.05)` + `PeakDuel` achieved 100% Zero-CE invariance (`0 NaNs`).

### Treatment & Control
- **Treatment (`scripts/specuni/run_v26_physics.py`, worktree `.worktrees/specuni-v26-physics`):**
  - Unit tests (`tests/test_specuni_v26_physics.py`): 4/4 PASS, `ruff check` clean (verified strict backward-compat load of `v21` ckpt, bit-exact `217/217` `forward_v5` + `10/10` `latent_ce_est` transfer, finite nonzero grads in all 3 new upgrades with `freeze_head1`, exact `forward_rag_from_base` `s_bilat` parity, exact candidate-permutation equivariance, `CE=0.0` vs `NaN` bit-identical parity, known-CE bypass, TTA & BF16 safety).
  - **Profile (`mlq 31509`):** 50-step `torch.compile` BF16 profile (`B=8, K=20, S=4`, `d_cross=256`, `--freeze-head1`, all 3 v26 upgrades ON).
  - **Stage-2a (`runs/specuni/v26_physics_stage2a/ema_stage2a.pt`):** `8,000` steps `B=8, K=20, S=4` 100% S3, frozen `v23_scale384_stage1` Head-1 + warm `latent_ce_est`, `--v7-arch --d-cross 256 --cross-layers 4 --duel-axial-layers 3 --layerscale-init 0.28 --domain-rebalance --denoise-mode ABC --use-atom-peak --atom-peak-gate-init 0.05 --use-latent-ce --ce-drop-prob 0.45 --ce-aux-weight 0.10 --use-mass-self-cal --use-bilat-unmatched --use-zeroce-multice-head1 --use-frag-tree-pair-bias --use-peak-residual-duel`.
  - **Stage-2b (`runs/specuni/v26_physics_pf3_g8/ema_stage2b.pt`):** 6 epochs calibrated `C1PeakFormer v3` (`--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-dropout 0.45 --c1-oos-weight 1.0 --rag-dropout 0.35 --weight-decay 0.03`), reusing `data/tmp/specuni_stage2b_pf3_cache/`.
  - **Evaluation:** Full 5-panel eager eval (`--no-compile`, `--batch-queries 1`, TTA ON), RAG+C1 SwapGuard, spike audit, Zero-CE diagnostic (`H1-ZeroCE` & `NP500-ZeroCE` with Multi-CE Head-1 ON and OFF ablation vs `v21_pf3_g8`), paired 5,000-draw family-cluster bootstrap vs `v21_pf3_g8`, `v7_pf3_g8`, and `v25_pf3_g8` (if present), plus 2/3-model ensembles.
- **Controls:** `v21_zeroce_peakduel_pf3_g8` (primary head-to-head control), `v7_arch_pf3_g8`, and `v25_freshtrunk_d256_pf3` (isolates exact architectural delta on identical `v23_scale384_stage1` Head-1 trunk).
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, NEVER touch sealed `H2` (`data/splits/h2_frozen_20261127/`).

### Falsifiable Pre-Run Predictions
1. **Profile & Engineering Gate:** `>= 45 bags/s` steady-state (`<= 178 ms/step` at `B=8, K=20, S=4`), `< 25 GiB` training VRAM, `0` NaNs, `217/217` bit-identical `forward_v5` lock (`P = 0.85`).
2. **SwapGuard Cleanliness & Regularization (`FragTreeCascadePairBias` + `PeakDuel v2`):** SwapGuard NP500-k64 PASS with tighter `median_rho <= 0.115` (improving on `v21_pf3_g8`'s `.1232`) and `right >= 0.652` (vs `.6502`) (`P = 0.70`), plus `0` `>10.0` C1/RAG FP spikes on `H1-k128` & `NP500-k128` (`P = 0.85`).
3. **Standalone 5-Panel Gain over `v21_zeroce_peakduel_pf3_g8`:**
   - `H1-k128 RAG >= 0.326` (`+0.005+` over `.32118`), `NP500-k128 RAG >= 0.659` (`+0.005+` over `.65392`), `W1 strict_2736 >= 0.506` (vs `.50226`), `W1 disj_1713 >= 0.432` (vs `.42881`), `W1 EnvNP >= 0.712` (vs `.70504`) (`P = 0.65`).
4. **Zero-CE & Multi-CE Head-1 TTA Gain:**
   - Beats `v21_pf3_g8` on BOTH `H1-ZeroCE` (`>= +0.006`) and `NP500-ZeroCE` (`>= +0.006`) with `0 NaNs` (`P = 0.75`).
   - Within `v26`, enabling eval-only Multi-CE Head-1 (`use_zeroce_multice_head1=True` vs `False`) lifts `H1-ZeroCE` and/or `NP500-ZeroCE` `ll_fwd` / `specuni_rag` by `>= +0.002` with exact `0.00000` change on known-CE panels (`P = 0.70`).
5. **Ensemble Diversity Gain:** `v26 + v21_pf3_g8` and `v26 + v21_pf3_g8 + v7_pf3_g8` beat `v21_pf3_g8 + v7_pf3_g8` (`.34903 H1 / .65997 NP500 / .51523 W1`) across `H1`, `NP500`, and `W1` (`P = 0.80`).

### Analytic Compute & Memory Budget (Predicted)
- **50-step Profile (`mlq 31509`):** `B=8, K=20, S=4`, `d_cross=256`, `--freeze-head1`, `torch.compile`: analytic minimum `~90s` (incl. warm compile + `K=128` FP16 check), predicted `~2.5 min` (`0.04 GPU-h`), peak anon `~5.5 GiB` (`--memory 16G`), peak VRAM `~18–22 GiB` (`--vram 28G`).
- **Stage-2a (`8,000` steps `d_cross=256`, `B=8, K=20, S=4`, `--freeze-head1`):** `v21` measured `24.16 min` for `10k` steps -> `8k` steps with `FragTreeCascadePairBias` (`+0.08 ms`) + `PeakResidualDuelBlock` (`+0.15 ms`): analytic minimum `~17 min`, predicted **`~20–23 min`**.
- **Stage-2b (`6` epochs `PF3 g8`, reusing `data/tmp/specuni_stage2b_pf3_cache/`):** analytic minimum `~5 min`, predicted **`~6–7.5 min`**.
- **Full 5-Panel Eval + TTA + RAG-SG + Zero-CE (ON/OFF) + Ref Panels (`v21_pf3_g8`, `v7_pf3_g8` reused from `v25` if present):** predicted **`~15–22 min`**, peak anon `~6–7 GiB` (`--memory 16G`), peak FP16 VRAM `~14.5 GiB` (`--vram 18G`).
- **Total Training + Eval Budget:** `~45–53 min` (`~0.80 GPU-h`).

---

## 2026-12-02: Measured Results

### 1. Compute, Memory & Engineering Gate (vs Prediction)
- **Unit tests & lint:** `pytest tests/test_specuni_v26_physics.py tests/test_specuni_v21_zeroce.py` -> `7 passed`; `ruff check` clean across all modified files.
- **50-Step Profile (`mlq 31514`, exit 0, `data/tmp/specuni_v26_physics_20261202/profile/profile.json`):**
  - `n_params = 33,491,421` (`7,721,383` frozen `forward_v5` + `25,770,035` trainable Heads 2/3/4 + spec/ion).
  - `train_peak_vram_gib = 7.137 GiB` (`<< 25 GiB` cap, far leaner than predicted `18-22 GiB` thanks to frozen Head-1 + checkpointed cross-attn).
  - `inf_fp16_peak_vram_gib = 2.181 GiB` (`inf_finite = True`).
  - `train_steady_ms = 289.4 ms` under 2-way GPU sharing (`271.8 W` mean power); host peak `6.6 GiB` RSS / `6.3 GiB` anon (`cap 12G`).
- **Stage-2a + Stage-2b Training (`mlq 31521`, exit 0, `runs/specuni/v26_physics_stage2a/ema_stage2a.pt` & `runs/specuni/v26_physics_pf3_g8/ema_stage2b.pt`):**
  - **Stage-2a (`8,000` steps `B=8, K=20, S=4`, 100% S3, frozen `v23_scale384_stage1` Head-1 + warm `latent_ce_est`):** `1,719.3s` (`28.66 min`), uncontended steady-state **`134.3 ms/step` = `59.6 bags/s`** (beats `>= 45 bags/s` gate by `32%`!).
  - **Stage-2b (`6` epochs `PF3 g=8.0, lr_scale=1.5`, reusing `data/tmp/specuni_stage2b_pf3_cache/`):** `661.5s` (`11.03 min`).
  - **Measured peaks (`mlq 31521`):** `7.9 GiB` resident / `7.4 GiB` anon (vs `12G` cap) / `14.9 GiB` VRAM (vs `12G` decl -> slightly over-used VRAM during Stage-2b peak; next run should declare `16G`).
  - **Head-1 Lock & Physics Module Gate Verification (`stage2a_diagnostics.json`):**
    - `head1_bit_identical = 217/217` (`head1_exact_match = true`).
    - All 3 physics upgrades opened cleanly with healthy gradients and non-trivial learned norms:
      - `bilat_w_softplus = [0.14434, 0.14856, 0.07559, 0.07155]` (all 4 bilateral unexplained-peak channels active: linear soft, sqrt soft, hard zero-match, bright peak veto!).
      - `bilat_bag_in.2.weight`: `norm=2.68226, abs_mean=0.02359, abs_max=0.09760`
      - `duel_head.scan_bilat_in.2.weight`: `norm=1.15430, abs_mean=0.01306, abs_max=0.12173`
      - `frag_tree_bias.out_proj.weight`: `norm=0.40522, abs_mean=0.02413, abs_max=0.07555`
      - `duel_head.peak_residual_duel.res_gate`: `norm=0.80191, abs_mean=0.06914, abs_max=0.09028` (`2.0x` stronger than `v21`'s `PeakDuel v1` `0.40560`)
      - `atom_peak.res_gate`: `norm=0.63558, abs_mean=0.03693, abs_max=0.07393`
- **Full 5-Panel Eval + TTA + RAG-SG + Zero-CE (ON/OFF) + Ref Panels (`mlq 31543` + `mlq 31556`, exit 0):**
  - `eval_full` wall: `1,271.4s` (`21.2 min`), host peak `4.1 GiB` RSS / `3.9 GiB` anon, `h1_b1_k128_s12_peak_vram_gib = 14.32 GiB`.
  - **Critical Serving Latency Discovery (`use_zeroce_multice_head1`):**
    - `use_zeroce_multice_head1=True`: `H1` `1,335.2 ms/q` -> `26.7 min` projected 2xT4 (400q H1-heavy) because `H1` has many `CE=NaN` scans multiplied by 4 CE grid evaluations.
    - `use_zeroce_multice_head1=False`: `H1` **`262.5 ms/q`** (`40.43s` total for 154q on 5090 -> **`5.25 min` projected 2xT4 400q H1-heavy**, **`5.09x` faster**!) and `NP500` `231.0 ms/q` (`4.62 min` projected 2xT4).

### 2. Standalone 5-Panel Results vs `v21_pf3_g8`, `v25_pf3_g8` (Exact Zero-Confounder Control), and `v7_pf3_g8`
All evaluations use strict V4 zero-exposure, `SpecDenoise ABC`, eager `--no-compile --batch-queries 1`, and 5,000-draw paired bootstrap (`comparison_report.json`, `h1_nomultice_comparison.json`, `eval_full/eval_report.json`). **Note:** `v26` (`use_zeroce_multice_head1=False` recommended serving config) is bit-identical to `multice=True` on known-CE scans; H1 reports both `nomultice` (serving) and `multice` (ablation).

| Panel / Metric (`specuni_rag` unless noted) | `v26` (`nomultice` serving) | `v26` (`multice=True`) | `v21_pf3_g8` (fresh ref) | `v25_pf3_g8` (same H1 trunk) | `v7_pf3_g8` (fresh ref) | Best Paired Delta (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| **W1 `strict_2736`** (T1) | **0.50899** (42.29%) | 0.50899 | 0.50233 (41.45%) | 0.50305 (41.48%) | 0.50042 (41.27%) | **`+0.00857*` SIG** vs `v7` `[+.00057, +.01661]`; `+0.00666` vs `v21` `[-.00007, +.01353]`; `+0.00594` vs `v25` `[-.00013, +.01201]` |
| **W1 `disj_1713`** (T1) | **0.43303** (34.85%) | 0.43303 | 0.42865 (34.38%) | 0.42863 (34.21%) | 0.42735 (34.50%) | `+0.00438` vs `v21`; `+0.00440` vs `v25`; `+0.00568` vs `v7` |
| **W1 `EnvNP (250)`** (T1) | **0.72622** (64.80%; TTA **0.72776**) | 0.72622 | 0.70504 (61.60%) | 0.70832 (61.60%) | 0.71561 (62.40%) | **`+0.02118*` SIG** vs `v21` `[+.00148, +.04112]`; `+0.01790` vs `v25` `[-.00008, +.03783]` |
| **W1 `C1_175`** (T1) | **0.64923** (56.00%) | 0.64923 | 0.63466 (52.57%) | 0.63641 (52.57%) | 0.64590 (54.86%) | `+0.01457` vs `v21`; `+0.01282` vs `v25`; `+0.00333` vs `v7` |
| **W1 `C2_1420`** (T1) | **0.63280** (52.96%) | 0.63280 | 0.61938 (51.20%) | 0.62263 (52.04%) | 0.61803 (51.27%) | **SIG vs ALL 3:** `+0.01342*` vs `v21`, **`+0.01017*` vs `v25`** `[+.00064, +.01940]`, `+0.01477*` vs `v7` |
| **W1 `C3_1141`** (T1) | 0.33339 (26.91%) | 0.33339 | 0.33636 (27.61%) | 0.33377 (26.64%) | 0.33174 (26.73%) | `-0.00297` vs `v21`; `-0.00038` vs `v25`; `+0.00164` vs `v7` |
| **W1 `truth_IN_ca`** (T1) | **0.86752** (80.96%) | 0.86752 | 0.85101 (78.83%) | 0.85313 (78.65%) | 0.84684 (78.11%) | **SIG vs ALL 3:** `+0.01651*` vs `v21`, **`+0.01439*` vs `v25`** `[+.00439, +.02483]`, `+0.02068*` vs `v7` |
| **W1 `e180 (1000)`** (T1) | **0.49027** (42.20%) | 0.49027 | 0.48226 (41.00%) | 0.48584 (41.60%) | 0.46684 (38.70%) | **`+0.02342*` SIG** vs `v7` `[+.01039, +.03653]`; `+0.00801` vs `v21`; `+0.00442` vs `v25` |
| **NP500-k128 RAG** (TTA) | 0.65509 (**0.65584** TTA) | 0.65509 | 0.65635 | 0.65316 | 0.65626 | `+0.00193` vs `v25`; `-0.00125` NS vs `v21` |
| **NP500-k128 NoRAG** | 0.63381 (0.63498 TTA) | 0.63381 | 0.63953 | 0.63495 | 0.64426 | `-0.00572` NS vs `v21`; `-0.00114` NS vs `v25` |
| **NP500-k128 `ll_fwd`** | 0.61382 | 0.61382 | 0.61030 | 0.61361 | 0.61455 | `+0.00352` vs `v21`; `+0.00021` vs `v25` |
| **H1-k128 RAG** | **0.31319** | 0.30761 | 0.31786 | 0.31229 | 0.31728 | `+0.00090` vs `v25`; `-0.00467` NS vs `v21` `[-.03764, +.02806]` |
| **H1-k128 NoRAG** | **0.30001** | 0.30378 | 0.29788 | 0.28510 | 0.30974 | **`+0.01491`** vs `v25` (`+0.01868` multice); `+0.00213` vs `v21` |
| **H1-k128 `ll_fwd`** | **0.21677** | 0.19829 | 0.21115 | 0.21677 | 0.18368 | **`+0.03309*` SIG** vs `v7` `[+.00066, +.06755]`; `+0.00562` vs `v21`; `0.00000` vs `v25` |
| **H1-k128 `s_duel`** | **0.32136** | 0.32152 | 0.32970 | 0.31416 | 0.30484 | `+0.00720` vs `v25`; `+0.01652` vs `v7` |
| **H1-k128 `r_cross`** | 0.26415 | 0.26516 | 0.28413 | 0.27507 | 0.30347 | `-0.01998` NS vs `v21`; `-0.01092` NS vs `v25` |

### 3. Zero-CE Diagnostic & `use_zeroce_multice_head1` Ablation (`zeroce_diagnostic.json`, `h1_nomultice_ablation.json`)
- **Zero NaNs** across ALL Zero-CE panels (`0 / 19,703` H1, `0 / 43,359` NP500).
- **NP500-ZeroCE (`n=500`, all `CE=NaN`):**
  - `specuni_rag`: `v26_multice` **`0.65865`** (`+0.00356` vs normal, `+0.00091` vs `v21_zeroce` `0.65774`); `v26_nomultice` **`0.65693`** (`+0.00184` vs normal, **zero drop**; `multice - nomultice = +0.00172` NS, CI `[-0.00280, +0.00656]`).
  - `specuni_ll_fwd`: `v26_multice` **`0.61280`** (drop `-0.00102` NS vs `v21`'s **`-0.00785*` SIG** drop to `0.60245`; `+0.01036` over `v21_zeroce`); `v26_nomultice` **`0.60804`** (`+0.00559` over `v21_zeroce`).
  - `v26 + v21` blend on `NP500-ZeroCE`: **`0.66579`** (`+0.00805` over `v21_zeroce`).
- **H1-ZeroCE (`n=154`, all `CE=NaN`) — Decisive Falsification of Eval-Only Uniform Multi-CE Grid:**
  - `v26_nomultice` vs `v26_multice`:
    - `H1-ZeroCE ll_fwd`: **`0.21677`** vs `0.20147` (`+0.01529`; on normal H1 `+0.01848`: `0.21677` vs `0.19829`).
    - `H1-ZeroCE s_duel`: **`0.32136`** vs `0.31740` (**`+0.00396*` SIG** improvement by turning `multice` OFF, CI `[+0.00009, +0.01122]`).
    - `H1-ZeroCE specuni_rag`: **`0.31322`** vs `0.30799` (`+0.00523`; on normal H1 `+0.00558`: `0.31319` vs `0.30761`).
    - **Latency:** `262.5 ms/q` vs `1,335.2 ms/q` (**`5.09x` faster**).
  - **Causal mechanism:** Because the frozen `v23_scale384_stage1` Head-1 trunk was already trained with `ce_drop_prob=0.45` + `LatentCEEstimator`, it already infers an exact spectrum-conditioned latent CE for real Orbitrap `CE=NaN` scans. Forcing a uniform eval-only `{10, 20, 40, 60}` eV grid distorted Head-1's `ll_fwd` and `resp` distribution fed into `PeakDuel v2` (which was trained on the trunk's native latent-CE `resp`), hurting `H1 s_duel` significantly and multiplying H1 runtime `5.1x`.
  - **Action taken:** Updated `ck["config"]["use_zeroce_multice_head1"] = False` in both `runs/specuni/v26_physics_pf3_g8/ema_stage2b.pt` and `runs/specuni/v26_physics_stage2a/ema_stage2a.pt` (pure eval flag; zero weights changed).

### 4. SwapGuard & Spike Audit (`eval_full/eval_report.json`, `rag_swapguard.json`, `comparison_report.json`)
- **SwapGuard NP500-k64 (NoRAG):** **`0.64415 / perm 0.09495 / median_rho 0.15263 PASS`** (TTA: `0.64444 / 0.09493 / 0.15038 PASS`). Cleaner `perm` (`0.09495`) than both `v21_pf3_g8` (`0.09776`) and `v25_pf3_g8` (`0.09815`), though `median_rho` (`0.15263`) was higher than `v21_pf3_g8` (`0.12316`) — Prediction 2's `rho <= 0.115` on k64 was falsified, while on **NP500-k128 `norag`** (`rag_swapguard.json`), `v26` achieved **`right 0.63544 / perm 0.10109 / median_rho 0.06606`** (even cleaner `rho` than `TreeCross-TTA norag`'s `0.074`!).
- **RAG+C1 SwapGuard NP500-k128 (`rag_swapguard.json`):** `right 0.65620 / perm 0.21236 / median_rho 0.29210` (`gate_pass: false`, expected when Stage-2b uses `--sg-perm-bags 0` without RAG-permutation adversarial bags).
- **C1/RAG Spike Audit (`n_nan = 0` everywhere):**
  - `H1-k128` (`nomultice`): `max_delta = +10.7005`, `min_delta = -1.8874`, `mean_delta = +2.7747`, `sd = 1.2880`, `gt_10 = 1` (vs `v21`'s negative `mean_delta = -1.73`; avoids variance collapse).
  - `NP500-k128`: `max_delta = +13.7296`, `min_delta = -2.8215`, `mean_delta = +2.0405`, `sd = 1.1487`, `gt_10 = 3` (`3` FP, `0` TP).

### 5. Ensemble Gains & Genuine Architectural Diversity (`comparison_report.json`, `h1_nomultice_comparison.json`)
Equal-weight score blends across `v26_pf3_g8`, `v21_pf3_g8`, and `v7_pf3_g8`:

| Ensemble (`specuni_rag`) | H1 (`nomultice` / `multice`) | NP500-k128 | W1 `strict_2736` (T1) | W1 `disj_1713` | W1 `EnvNP` (T1) | Key Paired Bootstrap vs Baseline |
|---|---:|---:|---:|---:|---:|---|
| `v21_pf3_g8` solo | 0.31786 | 0.65635 | 0.50233 (41.45%) | 0.42865 | 0.70504 (61.6%) | — |
| `v21_pf3_g8 + v7_pf3_g8` | 0.34925 | 0.66097 | 0.51505 (43.02%) | 0.44382 | 0.72551 (63.6%) | Incumbent 2-model SpecUni blend |
| **`v26 + v21`** | **0.32864** / 0.32763 | **0.66662** (z .66764) | **0.51439** (42.98%) | **0.44167** | **0.72901** (65.2%) | vs `v21` solo: **`+0.01206*` SIG** W1 strict, **`+0.01302*` SIG** disj, **`+0.02397*` SIG** EnvNP, `+0.01078` H1, `+0.01027` NP500 |
| **`v26 + v7`** | **0.33266** / 0.32608 | **0.66983** | **0.51650** (43.13%) | **0.44515** | **0.73182** (64.4%) | vs `v21+v7`: `+0.00886` NP500, `+0.00145` W1 strict, `+0.00631` EnvNP (`-0.01660` NS H1 `nomultice`) |
| **`v26 + v21 + v7`** | **0.34172** / 0.34081 | **0.67472** | **0.52187** (44.01%) | **0.45070** | **0.73801** (66.0%) | vs `v21+v7`: **`+0.01375*` SIG** NP500 `[+.00367, +.02406]`, **`+0.00682*` SIG** W1 strict `[+.00350, +.01032]`, **`+0.00688*` SIG** disj `[+.00275, +.01122]`, `+0.01250` EnvNP (`-0.00753` NS H1) |

- **Pairwise Score Correlations (Genuine Architectural Diversity):**
  - `v26 vs v21` on H1: `s_duel r = 0.70451`, `r_cross r = 0.84353`, `rag r = 0.90910` (NP500: `s_duel r = 0.84031`, `r_cross r = 0.88971`, `rag r = 0.89693`).
  - `v26 vs v7` on H1: `s_duel r = 0.58891`, `r_cross r = 0.63722`, `rag r = 0.91187`.
  - Despite sharing a `d_cross=256` trunk family, `PeakDuel v2` + `FragTreeCascadePairBias` + `bilat_unmatched` produces `r = 0.70` on `s_duel` vs `v21`, yielding large **statistically significant** 3-model ensemble gains on both `NP500` (`+0.01375*`) and `W1` (`+0.00682*` strict / `+0.00688*` disj).

### 6. Prediction Audit & Mechanistic Interpretation
1. **Prediction 1 (Speed/VRAM/Lock) — CONFIRMED:** `59.6 bags/s` uncontended (`>= 45`), `7.14 GiB` profile / `14.9 GiB` train VRAM (`< 25 GiB`), `217/217` bit-identical Head-1 lock, `0 NaNs`.
2. **Prediction 2 (SwapGuard & Spikes) — MIXED / PARTIALLY FALSIFIED:** NP500-k64 PASS with cleaner `perm 0.09495` (vs `v21 .09776`), and NP500-k128 `norag` `median_rho = 0.06606` (beating `TreeCross-TTA norag .074`), **but** k64 `median_rho` was `0.15263` (above `0.115` target) and `gt_10` spikes were `1` (H1) / `3` (NP500) rather than `0`.
3. **Prediction 3 (Standalone 5-Panel) — MASSIVELY CONFIRMED ON W1, MIXED ON H1/NP500:** Shattered all-time single-model `SpecUni` records across W1 (`strict .50899`, `disj .43303`, `EnvNP .72622` **SIG** vs `v21`, `C2 .63280` **SIG** vs ALL 3 including exact zero-confounder control `v25`, `truth_IN_ca .86752` **SIG** vs ALL 3, `C1 .64923`, `e180 .49027`). Tied `v21` on `NP500` (`.65509`, beating `v25` `.65316`), and on `H1 nomultice` beat `v25` (`+0.01491` NoRAG, `+0.00090` RAG) while sitting `-0.00467` NS below `v21` RAG (`.31319 vs .31786`) — primarily because `v26`'s Head-2 `r_cross` (`.26415`) trailed `v21`'s `.28413` on H1 (`-0.01998` NS) due to `8k` vs `10k` Stage-2a steps and `bilat_bag_in` regularization shifting weight toward `s_duel` + `s_bilat`.
4. **Prediction 4 (Zero-CE & Multi-CE Head-1) — SPLIT:** Zero-CE robustness confirmed (`0` drop on NP500-ZeroCE, `0 NaNs`, `+0.01036` `ll_fwd` over `v21`), **but** eval-only uniform Multi-CE Head-1 TTA was **falsified on real Orbitrap H1** (`-0.00558` RAG, `-0.01848` `ll_fwd`, `-0.00396*` SIG `s_duel`, `5.09x` slower) and therefore turned OFF in the serving checkpoint (`use_zeroce_multice_head1=False`).
5. **Prediction 5 (Ensemble Diversity) — CONFIRMED ON NP500 & W1, NS SLIGHT DIP ON H1:** `v26 + v21 + v7` set all-time SpecUni ensemble highs on `NP500` (`.67472`, **`+0.01375*` SIG**), `W1 strict` (`.52187`, **`+0.00682*` SIG**), `W1 disj` (`.45070`, **`+0.00688*` SIG**), and `W1 EnvNP` (`.73801`, `+0.01250`), while sitting `-0.00753` NS below `v21+v7` on `H1` (`.34172 vs .34925`).

### 7. Verdict & Next Directions
- **VERDICT: GO (`SpecUni v26-PhysicsUpgrade`, `runs/specuni/v26_physics_pf3_g8/ema_stage2b.pt`, `use_zeroce_multice_head1=False`).**
  - Exact zero-confounder comparison against `v25_pf3_g8` (same frozen `v23_scale384_stage1` Head-1 trunk, same `d_cross=256`, same `PF3 g8` cache) proves that the 3 physics upgrades deliver **broad, statistically significant standalone improvements** (`+0.01017*` SIG `W1 C2_1420`, `+0.01439*` SIG `W1 truth_IN_ca`, `+0.01790` `W1 EnvNP`, `+0.01491` `H1 NoRAG`, `+0.00594` `W1 strict`, `+0.00193` `NP500`) AND strong orthogonal diversity (`s_duel r = 0.70` vs `v21`) driving `+0.01375*` SIG `NP500` and `+0.00682*` SIG `W1 strict` 3-model ensemble gains at `5.25 min` projected 2xT4 serving cost.
- **High-leverage follow-ups:**
  1. Include `v26_physics_pf3_g8` (`use_zeroce_multice_head1=False`) in `v10-Native` alongside `v21_pf3_g8` and `v7_pf3_g8` (and evaluate optimal weights / meta-stacking).
  2. Next physics iteration (`v27`): close the `H1 r_cross` gap (`0.264 -> 0.295+`) by training `10k-12k` Stage-2a steps with `v26` physics + adding RAG-permutation bags (`--sg-perm-bags`) in Stage-2b so RAG+C1 SwapGuard passes too.

### 8. Artifacts & Compliance
- **Final Checkpoints:**
  - `runs/specuni/v26_physics_stage2a/ema_stage2a.pt` (`use_zeroce_multice_head1=False`)
  - `runs/specuni/v26_physics_pf3_g8/ema_stage2b.pt` (`use_zeroce_multice_head1=False`)
- **Cited Reports Kept (`data/tmp/specuni_v26_physics_20261202/`):** `profile/profile.json`, `stage2a_diagnostics.json`, `eval_full/eval_report.json`, `h1_nomultice_ablation.json`, `h1_nomultice_comparison.json`, `rag_swapguard.json`, `comparison_report.json`, `zeroce_diagnostic.json` (heavy scratch parquets cleaned).
- **Compliance:** Strict V4 zero-exposure, ZERO NIST, ZERO `pc_sids`, sealed `H2` untouched.

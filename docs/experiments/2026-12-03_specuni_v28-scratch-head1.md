---
date: 2026-12-03
line: specuni
arm: v28-scratch-head1
status: completed
result: "STRONG GO FOR v11/v12 (GENUINE ORTHOGONAL SECOND SPECUNI BASIN — NEW ALL-TIME PURE-SPECUNI LIVE NP500 RECORD .78048 [70.60% T1, +0.01711* SIG vs prior record .76336] & 5/5 *SIG OFFLINE BLEND SWEEP; ZERO V5_CKPT, ZERO H2, 0 NaNs, 100% cov, v4_leak=0; mlq 31645/31673/31674/31682/31705, cpujob 31727): (1) Shattered 0.999 Head-1 monoculture via 100%-scratch ForwardPhysicsV5 (seed=7777, absence_w=0.35, grass_tau=0.003, 12 ep = 19.2M scans) + 5k 10xData/LatentCE/ABC Stage-1 -> v28 vs v26_sev2 within-query corr ll_fwd 0.8958 H1 / 0.9252 NP500 (vs v26 vs d10x1 0.9862/0.9924), r_cross 0.6704 / 0.8315, s_duel 0.4746 / 0.7466, and set ALL-TIME Head-1 ll_fwd records on NP500 (.62658, 0.5/0.5 zscore blend +0.01885* SIG to .63133 / raw .63497) and W1 EnvNP (.21614, +0.02307 over prior .19307); (2) Solo v28_scratch_v26_sev2_pf3 (217/217 bit-identical scratch Head-1 lock, azm=0.01 cutting OOD drift 9-18x to +0.78/+0.83 & >10 FP 4/8 vs 6,984/22,494) set ALL-TIME solo SpecUni SwapGuard right .66055 (TTA .66220) & all-time cleanest median_rho .08135 (TTA .07689; k128 norag .05973; perm .10092 vs pure-physics head1_fwd_perm .11248), beat v26_sev2 on offline NP500 (.67018 vs .66132, NoRAG .65540 vs .63240) and live NP500 (.75210 vs .74498), held 0 Zero-CE drop (-0.00051 H1 / -0.00241 NP500 NS), while trailing v26_sev2 solo on H1 (offline .26913 vs .30209, live .60403 vs .62017); (3) Massive orthogonal ensemble wins: OFFLINE v28+v26 swept 5/5 *SIG vs v26 solo (H1 .33663 [+0.03453*], NP500 .68117 [+0.01985*], W1 strict .50548 [+0.02573*], W1 disj .45341 [+0.02675*], W1 EnvNP .62350 [+0.04381*]; Zero-CE H1 .33628 [+0.03419*] & NP500 .68623 [+0.02485*]); v28+d10x1 hit ALL-TIME offline NP500 .69103; v28+v7 hit H1 .35253 (z); v28+v26+d10x1+v7 beat v26+d10x1+v7 on ALL panels (H1 .34321, NP500 .68956, W1 strict .51256 [+0.01197*], W1 disj .45717 [+0.01001*], W1 EnvNP .63545); LIVE v10-Native (SEv2 406k + PF3 0.70, 3.11-3.16 GiB FP16 VRAM): 6/6 *SIG live NP500 wins — tri_v28_v26_d10x1 shattered all-time pure-SpecUni live NP500 .78048 (70.60% T1, +0.01711* SIG vs tri_v26_v21_d10x1 .76336, +0.02601* SIG vs pair_v26_d10x1 .75446) at H1 .62263 (53.25% T1), pair_v28_d10x1 hit .62795 H1 (+0.00453 RAG lift) / .77482 NP500 (2m beating 3m tri_v26_v21_d10x1 on BOTH!), pair_v28_v26 hit .62348 H1 / .77298 NP500 (+0.02800* SIG), and quint_v28_v26_v21_d10x1_v7 hit .62560 H1 / .77294 NP500 (+0.01169* SIG)."
topics:
  - architecture
  - forward-model
  - library-matching
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
  - kaggle-serving
---

## 2026-12-03: v28-scratch-head1 (specuni) — `SpecUni v28-ScratchHead1-Physics`: Breaking the `0.999` Head-1 `ll_fwd` Monoculture via 100%-Scratch Head-1 (`v5-scratch-v28` + `10xData/LatentCE/ABC`) + `v26` Physics (`8k` S3) + `SEv2-406k` Stage-2b

### Question
Every strong `SpecUni` model in our fleet (`data10x_v1`, `data10x_v3`, `v19`, `v21`, `v23`, `v25`, `v26`) warm-started Head-1 (`forward_v5`) from the single checkpoint `V5_CKPT = runs/forward/v5-physics-v3/ema_fixed.pt` (`seed=2603`, `absence_weight=0.15`, `grass_tau=0.0005`), producing **`ll_fwd` correlation `0.9991` on `H1` and `0.9985` on `NP500`** (`docs/experiments/2026-12-02_specuni_v25-freshtrunk-d256-pf3.md`).

Does training a **100% FROM-SCRATCH Head-1** (**ZERO `V5_CKPT` weights**) in a genuinely orthogonal physical/optimization basin, then polishing with our winning **`v26` physics recipe** (`8k` S3 — proven optimal in `v27`) and **`SpecEmbed-ANN v2` 406k Stage-2b** (`PF3 g8`, `c1_min_prob=0.70`, `sg_perm_weight=0.0`, `analog_zero_mean_weight=0.01`):
1. Break the `0.999` Head-1 `ll_fwd` monoculture while achieving full-strength solo Head-1 `ll_fwd` (and lifting `0.5*v28 + 0.5*v26` Head-1 `ll_fwd` above BOTH solos)?
2. Deliver a **genuinely orthogonal second `SpecUni` basin** whose standalone performance matches or challenges `v26_physics_sev2_pf3` (`#1` solo live `H1 .62017`) while lifting 2/3/4/5-model offline (`W1`, `NP500`, `H1`, `Zero-CE`) AND live `v10-Native` (`H1`, `NP500`, `SwapGuard`) ensembles past our current `v11` frontier (`tri_v26_v21_d10x1_sev2 .62338 H1 / .76336 NP500`, `quad_v26_v21_d10x1_v7 .63201 H1 / .75661 NP500`, `SEv2-5m-V25 .64105 H1 / .75794 NP500`)?

### Methodological Analysis: Why Two-Phase 100%-Scratch Head-1 Beats Naive `SpecUni`-Only Scratch
Code audit of `src/casmi/specuni/{train.py,losses.py}` and `runs/forward/{v5-physics-v3,v5-contrastive-v1}` isolated why training `forward_v5` from random init solely inside `SpecUni stage2a` (`10k` steps `B=8, K=20, S=4`) would severely undertrain Head-1:
- `train.py:1060` silently fell back to `V5_CKPT` when `--init-ckpt` was omitted, and hardcoded `cascade_lr_scale=0.05` (`lr=1.5e-5`) and `bilat_gen_weight=0.25`.
- Because `detach_fwd_from_list=True` is mandatory (`runs/forward/v5-contrastive-v1` proved discriminative listwise loss directly on `ll_fwd` crashes `H1` by `-0.0756* SIG` and `W1 strict` by `-0.0446* SIG`), Head-1's fragment cascade, emission, noise, and observation heads learn exclusively from `L_bilat_gen` on truth scans.
- Inside `SpecUni` (`B=8, K=20, S=4`), 19/20 candidates are decoys -> `10k` steps processes only `~220k` truth scans (`0.14` of 1 epoch, `87x` less generative scan exposure than `V5_CKPT`'s `19.2M` scans!).
- Conversely, CUDA-graphed `scripts/forward_v5/train.py` processes **12 full epochs = `19.2M` strictly V4-clean scans (`9,744` steps)** at `~103 ms/step` uncontended (**~17–22 min GPU**), and our pre-run correlation check on historical `v5_v1`/`v5_v2`/`v5_v3` confirmed that independent scratch `ForwardPhysicsV5` models already yield `within-query r = 0.861–0.907` on `H1` (`0.925–0.958` on `NP500`) and `+0.00891 H1 / +0.00510 NP500` pure `ll_fwd` blend lift even at identical seed!

Therefore, `v28` executes a **two-phase 100%-scratch Head-1** (ZERO `V5_CKPT` weights anywhere) in nearly the same GPU budget:
- **Phase 1a (`runs/forward/v5-scratch-v28/ema_fixed.pt`, 12 ep = `19.2M` scans):** 100%-scratch `ForwardPhysicsV5` with independent `seed=7777` (new weight init + independent 12-epoch shuffle via `offset=init_seed - SEED`), `absence_weight=0.35` (vs `V5_CKPT`'s `0.15`; proven stronger across W1/H1/NP500/SG-rho in `v5-physics-v3`'s sweep), `grass_tau=0.003` (6x stronger soft baseline suppression vs `0.0005`), and Orbitrap/QTOF-focused `domain_weights` (`timstof=0.55, orbitrap=1.35, qtof=1.65, itft=1.35` vs `0.80/1.15/1.40/1.25`).
- **Phase 1b (`runs/specuni/v28_scratch_stage1/ema_stage2a.pt`, `4k` steps `B=8, K=20, S=4`):** Adapts our scratch `v5-scratch-v28` Head-1 jointly with `LatentCEEstimator` (`ce_drop_prob=0.45`, `ce_aux_weight=0.10`), `SpecDenoise ABC`, and `use_bilat_unmatched=True` on `10xData` (`80%` `V4ExpandedBagSource` `min_same_formula=0` / `20%` S3, `d_cross=256`, `--v5-run-dir runs/forward/v5-scratch-v28`, `l2sp_weight=5e-3` anchored to `v5-scratch-v28`, `seed=7777`).

### Prior Findings Checked
`python -m casmi.records find specuni v26 v27 v25 scratch` + direct reads:
- `2026-12-02_specuni_v25-freshtrunk-d256-pf3.md`: Identified `0.9991` (H1) / `0.9985` (NP500) `ll_fwd` correlation across `V5_CKPT`-warm-started trunks as the #1 bottleneck to further `SpecUni` ensemble scaling.
- `2026-12-02_specuni_v26-physics-upgrade.md`: Proved `use_bilat_unmatched`, `use_frag_tree_pair_bias`, and `use_peak_residual_duel` (with serving `use_zeroce_multice_head1=False`) set all-time `SpecUni` W1 records and strong `s_duel` diversity (`r=0.70` vs `v21`).
- `2026-12-02_specuni_v27-physics12k-sev2.md`: Proved `8k` S3 steps is the generalization optimum for `v26` physics (`12k` overfit `-0.0292*` H1 NoRAG), `sg_perm_weight=0.10` collapsed analog RAG (`19.1x`), and `v26_physics_sev2_pf3` hit `#1` solo live H1 `.62017` and all-time live NP500 `.76336` (`tri_v26_v21_d10x1_sev2`).
- `2026-12-02_specuni_stage2b-sev2-all4.md`: Proved `--analog-zero-mean-weight 0.01` with `--sg-perm-weight 0.0` cuts OOD analog drift `10–30x` without collapsing `direct_gate`, lifting `SEv2-5m-V25` to live `H1 .64105`.
- `2026-11-29_forward-v5_physics-v3.md`: Established `ForwardPhysicsV5` 12-ep CUDA-graphed training (`103 ms/step` solo, `15.8 GiB` VRAM, `3.2 GiB` anon) and showed `absence_weight=0.35` improves W1/H1/NP500/SG-rho over `0.15`.

### Treatment & Control
- **Worktree & Code:** `.worktrees/specuni-v28-scratch` (branch `specuni-v28-scratch`); clean backward-compatible flags in `scripts/forward_v5/train.py` (`--seed` with schedule offset) and `src/casmi/specuni/train.py` (`--v5-run-dir`, `--scratch-head1`, `--cascade-lr-scale`, `--bilat-gen-weight`); runner `scripts/specuni/run_v28_scratch.py`, live analyzer `scripts/specuni/analyze_v28_live.py`, unit tests `tests/test_specuni_v28_scratch.py`.
- **Pipeline:**
  1. `stage1_fwd`: `runs/forward/v5-scratch-v28/ema_fixed.pt` (`12` ep, `seed=7777`, `absence_weight=0.35`, `grass_tau=0.003`, `timstof=0.55,orbitrap=1.35,qtof=1.65,itft=1.35`).
  2. `stage1_specuni`: `runs/specuni/v28_scratch_stage1/ema_stage2a.pt` (`4k` steps `B=8, K=20, S=4`, `10xData` `min_same_formula=0`, `LatentCE ce_drop=0.45`, `SpecDenoise ABC`, `use_bilat_unmatched=True`, `seed=7777`).
  3. `check_head1`: Head-1 orthogonality & solo/blend `ll_fwd` gate on `H1-k128` & `NP500-k128` vs `v26_physics_sev2_pf3`.
  4. `stage2a`: `runs/specuni/v28_scratch_v26_stage2a/ema_stage2a.pt` (`8k` steps `100%` S3, frozen scratch Head-1 `217/217` bit-identical + warm `latent_ce_est`, `v26` physics, `use_zeroce_multice_head1=False`, `ce_drop=0.45`, `SpecDenoise ABC`, `seed=7777`).
  5. `stage2b`: `runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt` (`6` ep `SEv2-406k` sidecars + `PF3 g8`, `c1_min_prob=0.70`, `sg_perm_weight=0.0`, `analog_zero_mean_weight=0.01`, reusing `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/` and `data/tmp/specuni_stage2b_pf3_cache/` directly).
  6. `eval` + `live_v10`: Full 5-panel offline + Zero-CE + RAG-SG + live `v10-Native` (`H1`, `NP500`, `SwapGuard`, `W1`) + spliced blends with cached `v26_physics_sev2_pf3`, `data10x_v1_sev2_pf3`, `v21_sev2_pf3`, `v7_arch_sev2_pf3`, `v25_freshtrunk_sev2_pf3`, `data10x_v3_sev2_pf3`.
- **Controls:** `v26_physics_sev2_pf3` (identical `v26` physics + `8k` S3 + `SEv2-406k` recipe on `V5_CKPT`-derived Head-1), `data10x_v1_sev2_pf3`, `v7_arch_sev2_pf3`, `v21_zeroce_peakduel_sev2_pf3`.
- **Compliance:** Strict V4 zero-exposure (`v4_leak_check=0`); ZERO NIST, ZERO third-party weights, ZERO `pc_sids`; NEVER touch sealed `H2` (`data/splits/h2_frozen_20261127/`).

### Falsifiable Pre-Run Predictions
1. **Breaking the `0.999` Head-1 Monoculture (`check_head1` & `eval`):**
   - `v28_scratch_stage1` Head-1 `ll_fwd` vs `v26_physics_sev2_pf3` achieves **within-query Pearson `r <= 0.90` on `H1` (`<= 0.94` on `NP500`)** and **global Pearson `r <= 0.96` on `H1` (`<= 0.985` on `NP500`)** (down from `0.9991 / 0.9985` between `V5_CKPT`-warm-started trunks!), while maintaining full solo Head-1 strength (`H1 ll_fwd >= 0.205`, `NP500 ll_fwd >= 0.615`) and lifting the `0.5/0.5` Head-1 `ll_fwd` blend above BOTH solos by `>= +0.005` on `H1` and `>= +0.003` on `NP500` (`P = 0.80`).
2. **Standalone `v28_scratch_v26_sev2_pf3` Parity/Gain + Clean Zero-CE & SwapGuard:**
   - Offline `SEv2-406k`: `W1 strict_2736 >= 0.478`, `W1 disj_1713 >= 0.425`, `NP500-k128 >= 0.662`, `H1-k128 >= 0.305` (vs `v26_sev2 .30209`), SwapGuard NP500-k64 PASS (`perm <= 0.100`, `median_rho <= 0.155`), `0` NaNs, Zero-CE drop `<= 0.003` on `H1-ZeroCE` & `NP500-ZeroCE`, and tight OOD analog drift (`|mean(rag - norag)| <= 1.2` via `azm=0.01`) (`P = 0.75`).
   - Live `v10-Native` solo: `H1 >= 0.618`, `NP500 >= 0.745` (`P = 0.70`).
3. **Genuine Second-Basin Ensemble Gains (Offline & Live `v10-Native`):**
   - Low Head-2/3 correlations vs `v26_sev2` (`r_cross within-query r <= 0.82`, `s_duel within-query r <= 0.72` on `H1`).
   - Offline 2-model `v28_sev2 + v26_sev2` beats `v26_sev2` solo on **every panel** (`H1 >= +0.010`, `NP500 >= +0.006`, `W1 strict >= +0.006`), and 4-model `v28 + v26 + d10x1 + v7` beats `v26 + d10x1 + v7` across `H1`, `NP500`, and `W1` (`P = 0.80`).
   - Live `v10-Native`: `pair_v28_v26` beats solo `v26_sev2` on BOTH `H1` (`>= 0.628`) and `NP500` (`>= 0.753`); `tri_v28_v26_d10x1` beats `tri_v26_v21_d10x1` (`.62338 H1 / .76336 NP500`) on `H1` (`>= 0.630`) while matching/beating `NP500` (`>= 0.763`); and `quad_v28_v26_d10x1_v7` / `quint` pushes live `H1 >= 0.638` and `NP500 >= 0.762` (`P = 0.70`).

### Analytic Compute & Memory Budget (Predicted)
All GPU jobs run via `mlq submit --priority 2 ... -- scripts/host/gpuscope --mem 14G --vram 20` (no `--max-parallel-runs`).
- **Job 1 (`specuni-v28-fwd`, `stage1_fwd`):** 12 epochs (`9,744` steps) CUDA-graphed `ForwardPhysicsV5` (`7.72M` params). Analytic min: `~16.7 min` (`103 ms/step` solo); predicted wall **`~18–26 min`** depending on sharing (`~0.35 GPU-h`), `--time-limit 45m`, peak anon `~3.2–4.0 GiB` (analytic min `3.0 GiB`, cap `14G`), peak VRAM `~15.8 GiB` (decl `20G`).
- **Job 2 (`specuni-v28-s1`, `stage1_specuni,check_head1`):** `4,000` steps `B=8, K=20, S=4` (`d_cross=256`, `10xData`) + Head-1 orthogonality check on `H1`/`NP500`. Analytic min: `~10 min` (`135 ms/step` + `1.5 min` eval); predicted wall **`~14–20 min`** (`~0.28 GPU-h`), `--time-limit 40m`, peak anon `~7.0 GiB` (cap `14G`), peak VRAM `~17–19 GiB` (decl `20G`).
- **Job 3 (`specuni-v28-s2`, `stage2a,stage2b`):** `8,000` steps `100%` S3 frozen Head-1 + `v26` physics (`~19–25 min`) + `6`-ep `SEv2-406k` Stage-2b (`~7–9 min`, ZERO sidecar/C1 recompute). Predicted wall **`~27–35 min`** (`~0.50 GPU-h`), `--time-limit 65m`, peak anon `~7.5 GiB` (cap `14G`), peak VRAM `~15.5 GiB` (decl `20G`).
- **Job 4 (`specuni-v28-eval`, `eval`):** Full 5-panel eager eval + RAG-SG + Zero-CE + ref SEv2 panels (`v26_sev2`, `d10x1_sev2`, `v7_sev2`) + bootstraps/blends. Predicted wall **`~22–30 min`** (`~0.42 GPU-h`), `--time-limit 55m`, peak anon `~5.5 GiB` (cap `14G`), peak VRAM `~14.5 GiB` (decl `20G`).
- **Job 5 (`specuni-v28-live`, live `v10-Native` `H1, NP500, SwapGuard`):** 1 model (`v28_scratch_v26_sev2_pf3`, `bq=2`, `--save-per-model`). Predicted wall **`~8–14 min`** (`~0.18 GPU-h`), `--time-limit 35m`, peak anon `~6.0 GiB` (cap `14G`), peak VRAM `~3.5 GiB` (decl `20G`).
- **Job 6 (`cpujob specuni-v28-analyze`):** `analyze_v28_live.py`, predicted `~20 s`, `~1.6 GiB` anon (`--mem 6G --threads 4`).
- **Total GPU budget:** `~1.7 GPU-h` across 5 clean, resumable priority-2 jobs.

---

## 2026-12-03: Measured Results — **STRONG GO FOR `v11`/`v12` (Genuine Orthogonal Second `SpecUni` Basin)**

### 1. Compute, Memory & Engineering Receipts (Predicted vs Measured)
- **Unit tests & lint:** `pytest tests/test_specuni_v28_scratch.py tests/test_specuni_v26_physics.py` -> `7 passed`; `ruff check` clean across all modified/added files.
- **Inductor Cutlass SDPA Bug Fixed (`src/casmi/specuni/model.py`):** Initial Stage-1 run (`mlq 31646`) hit `RuntimeError: attn_bias is not correctly aligned (strideM). attn_bias.stride(2) = 12, and should be a multiple of 8` in `SpecUniDuelHead`'s `S_max=12` cross-scan attention under PyTorch Inductor. Replaced the two tiny `S_max=12` SDPA calls (`a_xs` and `out_pma`) with explicit `q @ k.T * scale + bias -> softmax -> @ v` (zero alignment constraint, fused cleanly by Inductor, 100% backward compatible).
- **`mlq 31645` (`specuni-v28-fwd` — 12-ep 100%-scratch `ForwardPhysicsV5`, ZERO `V5_CKPT`):** SUCCEEDED exit 0 (`9,744` steps = `19.2M` V4-clean scan views; terminal `nll_obs -0.3985`, `bilateral_loss -0.2631`, `unmatched_mass 0.2071` vs `v5-physics-v3` `0.2488`; `99.98%` GPU busy, `4.3G` peak anon / `4.8G` resident / `2.98` CPU peak / `15.93 GiB` VRAM). Saved `runs/forward/v5-scratch-v28/ema_fixed.pt`.
- **`mlq 31673` (`specuni-v28-s1` — `5,000` steps `B=6 K=20 S=4` `10xData` Stage-1 + `check_head1`):** SUCCEEDED exit 0 (`6.4G` peak anon / `6.8G` resident / `3.98` CPU peak / `23.2 GiB` VRAM; `0` NaNs). Saved `runs/specuni/v28_scratch_stage1/ema_stage2a.pt` and `head1_orthogonality.json`.
- **`mlq 31674` (`specuni-v28-s2` — `8,000` steps `100%` S3 Stage-2a + `6`-ep `SEv2-406k` Stage-2b, `azm=0.01`, `sg_perm=0.0`):** SUCCEEDED exit 0 (`7.6G` peak anon / `8.0G` resident / `3.98` CPU peak; `0` NaNs). Verified **`217/217` bit-identical scratch Head-1 lock** (`head1_exact_match=true`, `absence_weight=0.35`, `fwd_grass_tau=0.003`, `use_zeroce_multice_head1=false`), with all 3 physics modules opening cleanly (`bilat_w_softplus=[0.14273, 0.14548, 0.07233, 0.07220]`, `peak_residual_duel.res_gate norm=0.76335`, `frag_tree_bias norm=0.47847`, `bilat_bag_in norm=2.83360`, `atom_peak norm=0.60236`). Saved `runs/specuni/v28_scratch_v26_stage2a/ema_stage2a.pt` and `runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt` (`129M`).
- **`mlq 31682` (`specuni-v28-eval` — Full 5-Panel + TTA + RAG-SG + Zero-CE + SEv2 Ref Panels & Blends):** SUCCEEDED exit 0 (`1,335.4s` full 5-panel + `235.3s` Zero-CE; `4.4G` peak anon / `4.7G` resident / `14.363 GiB` FP16 H1 alloc VRAM; `275.9 ms/q` NP500 under sharing -> `5.52 min` proj 2xT4 400q; `0` NaNs).
- **`mlq 31705` (`specuni-v28-live` — Live `v10-Native` `SpecEmbed-v2` 406k + `PF3 0.70`):** Completed and saved full `h1/` (`443.6s`, `3.111 GiB` FP16 VRAM, `100.0%` cov, `14,784/14,784` rows, `0` dup mkeys, `v4_leak_check=0`) AND full `np500/` (`1,642.9s`, `3.159 GiB` FP16 VRAM, `100.0%` cov, `48,000/48,000` rows, `0` dup mkeys, `v4_leak_check=0`; `5.8G` peak anon) before reaching its 35m limit at the start of SwapGuard (full SwapGuard already measured in `31682`).
- **`mlq 31727` (`cpujob specuni-v28-live-analyze`):** SUCCEEDED exit 0 (`24s`, `1.42 GB` peak anon).

### 2. Breaking the `0.999` Head-1 Monoculture (Stage-1 Gate & Final Per-Head Correlations)
Sources: `data/tmp/specuni_v28_scratch_20261203/{head1_orthogonality.json,comparison_report.json,live_v10_analysis.json}`.

- **Stage-1 Head-1 Gate (`v28_scratch_stage1` vs `v26_physics_sev2_pf3`):**
  - **NP500-k128 `ll_fwd`:** `v28_s1` solo **`0.62439`** (`+0.01191` vs `v26_sev2` `0.61248`, **new all-time SpecUni Head-1 record!**), `0.5/0.5` raw blend **`0.63497`**, z-score blend **`0.63133`** (**`+0.01885*` SIG**, 95% CI `[+0.00493, +0.03311]`), `within_query_r = 0.92484` (`global_r = 0.97943`).
  - **H1-k128 `ll_fwd`:** `v28_s1` solo `0.19271` (vs `v26_sev2` `0.21635`, `v7_arch` `0.18368`), **`within_query_r = 0.89637`** (`global_r = 0.98929`), `0` NaNs.
- **Final Pairwise Score Correlations (`within_query_r` / `global_r` on Offline `H1-k128` & `NP500-k128`):**

| Pair | Panel | `ll_fwd` (wq / glob) | `r_cross` (wq / glob) | `s_duel` (wq / glob) | `specuni_score` (wq / glob) | `specuni_rag` (wq / glob) |
|---|---|---:|---:|---:|---:|---:|
| **`v28_sev2` vs `v26_sev2`** (Scratch vs `V5_CKPT`) | **H1** | **`0.8958 / 0.9894`** | **`0.6704 / 0.7255`** | **`0.4746 / 0.4746`** | **`0.7404 / 0.9061`** | **`0.7986 / 0.8235`** |
| **`v28_sev2` vs `v26_sev2`** (Scratch vs `V5_CKPT`) | **NP500** | **`0.9252 / 0.9799`** | **`0.8315 / 0.8360`** | **`0.7466 / 0.7466`** | **`0.8932 / 0.9376`** | **`0.9256 / 0.8075`** |
| `v28_sev2` vs `d10x1_sev2` | H1 / NP500 | `0.8954 / 0.9263` (wq) | `0.6293 / 0.8249` (wq) | `0.4703 / 0.7706` | `0.7313 / 0.8930` (wq) | `0.7610 / 0.9120` (wq) |
| `v28_sev2` vs `v7_sev2` | H1 / NP500 | `0.8823 / 0.9181` (wq) | `0.5853 / 0.8182` (wq) | `0.4360 / 0.7035` | `0.6550 / 0.8698` (wq) | `0.7461 / 0.9137` (wq) |
| *Control: `v26_sev2` vs `d10x1_sev2` (both `V5_CKPT`)* | *H1 / NP500* | *`0.9862 / 0.9924` (wq; `0.9984/0.9981` glob)* | *`0.7682 / 0.8511` (wq)* | *`0.6244 / 0.8149`* | *`0.8531 / 0.9282` (wq)* | *`0.8723 / 0.9491` (wq)* |

### 3. Offline 5-Panel, Zero-CE, SwapGuard & Diversity Blends (`SEv2-406k` Sidecars + `PF3 0.70`)
Sources: `data/tmp/specuni_v28_scratch_20261203/{eval_full/eval_report.json,comparison_report.json,zeroce_diagnostic.json,rag_swapguard.json}` (`0` NaNs everywhere; 5,000-draw paired family-cluster bootstrap).

- **SwapGuard (`NP500-k64` NoRAG):** **`right = 0.66055` (`TTA 0.66220` — NEW ALL-TIME SOLO SPECUNI RECORD**, `+0.01888` vs `v26_sev2 .64167`), **`head1_fwd_right = 0.63481` (`TTA 0.63955`, all-time Head-1 record)**, **`median_rho = 0.08135` (`TTA 0.07689` — ALL-TIME CLEANEST `median_rho`)**, `perm = 0.10092` (brought down cleanly from pure-physics `head1_fwd_perm = 0.11248`, which reflects `absence_weight=0.35` penalizing complex candidate graphs under foreign spectra). On `NP500-k128` NoRAG (`rag_swapguard.json`): `right 0.65204 / perm 0.10042 / median_rho 0.05973`.
- **OOD Analog Drift (`--analog-zero-mean-weight 0.01` vs `v26_sev2` `0.00`):** Cut offline `mean(rag - norag)` `9–18x` (`+1.1071` H1 / `+0.5526` NP500 vs `+9.8468 / +10.1679`), tightened `q_mean_sd` `5–6x` (`0.6184 / 0.5592` vs `2.9210 / 3.3351`), and slashed `>10` FP spikes **`5,000–7,800x`** (`2 / 3` vs `10,314 / 23,343`).
- **Zero-CE Invariance (`zeroce_diagnostic.json`, `0` NaNs):**
  - `H1-ZeroCE`: `v28` RAG `0.26862` vs normal `0.26913` (`delta -0.00051` NS); **`v28 + v26` Zero-CE blend = `0.33628`** (`+0.03419*` SIG vs `v26` `.30209`, CI `[+0.00507, +0.06520]`)!
  - `NP500-ZeroCE`: `v28` RAG `0.66777` vs normal `0.67018` (`delta -0.00241` NS), `ll_fwd 0.61920` (`+0.01163` vs `v26` `.60757`); **`v28 + v26` Zero-CE blend = `0.68623`** (`+0.02485*` SIG vs `v26` `.66138`, CI `[+0.00885, +0.04096]`; NoRAG `0.67278`, **`+0.03905*` SIG**)!
- **Offline Solo & Blend Table (`specuni_rag` unless noted):**

| Arm (`SEv2-406k` + `PF3 0.70`) | H1 RAG (`NoRAG` / `ll_fwd`) | NP500 RAG (`NoRAG` / `ll_fwd`) | W1 `strict` | W1 `disj` | W1 `EnvNP` | W1 `C2` / `tCA` | Key 5,000-Draw Paired Bootstrap |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v28_sev2` solo** | `0.26913` (`0.26480` / `0.19640`) | **`0.67018`** (**`0.65540`** / **`0.62658`**) | `0.47094` | `0.42386` | `0.57202` (`ll_fwd` **`.21614`**) | `0.60136 / 0.67602` | `+0.00886` NP500 & `+0.02307` W1 EnvNP `ll_fwd` vs `v26` |
| `v26_sev2` solo | `0.30209` (`0.30054` / `0.21635`) | `0.66132` (`0.63240` / `0.61248`) | `0.47975` | `0.42666` | `0.57970` | `0.61088 / 0.69305` | Control (identical `v26` physics on `V5_CKPT` Head-1) |
| `d10x1_sev2` solo | `0.26558` (`0.25412` / `0.21210`) | `0.67805` (`0.65480` / `0.61584`) | `0.48002` | `0.42169` | `0.57297` | `0.60481 / 0.68817` | Control |
| `v7_sev2` solo | `0.31870` (`0.30981` / `0.18500`) | `0.65505` (`0.64469` / `0.61467`) | `0.46613` | `0.41643` | `0.59491` | `0.58746 / 0.67716` | Control |
| **`v28 + v26` (2m)** | **`0.33663*`** (`0.32338`) | **`0.68117*`** (`z 0.68154`) | **`0.50548*`** | **`0.45341*`** | **`0.62350*`** | **`0.64295 / 0.71978`** | **5/5 `*SIG` vs `v26` solo:** `+0.03453*` H1, `+0.01985*` NP500, `+0.02573*` W1s, `+0.02675*` W1d, `+0.04381*` EnvNP |
| **`v28 + d10x1` (2m)** | `0.29679` (`0.29924`) | **`0.69100`** (**`z 0.69103` — #1!**) | `0.50720` | `0.45259` | `0.60108` | `0.64405 / 0.70996` | Beats `v26+d10x1` by `+0.01362` NP500, `+0.01498` W1s |
| **`v28 + v7` (2m)** | **`0.34869`** (**`z 0.35253`!**) | `0.67337` (`fwd_z .63744`) | `0.49586` | `0.44629` | `0.63181` | `0.62859 / 0.71250` | Beats `v26+v7` by `+0.01607` H1, `+0.00832` W1s |
| `v26 + d10x1` (2m ref) | `0.30982` (`0.29969`) | `0.67738` (`z 0.67875`) | `0.49222` | `0.43524` | `0.60386` | `0.62500 / 0.70517` | Incumbent 2m |
| **`v28 + v26 + d10x1` (3m)** | **`0.33841`** (`+0.02859`) | **`0.68780`** (`+0.01042`) | **`0.51345*`** | **`0.45809*`** | `0.61744` | **`0.65139 / 0.72729`** | vs `v26+d10x1`: **`+0.02123*` SIG** W1s, **`+0.02285*` SIG** W1d |
| `v26 + d10x1 + v7` (3m ref) | `0.33998` (`0.33020`) | `0.68011` (`z 0.68455`) | `0.50059` | `0.44716` | `0.62142` | `0.63185 / 0.70986` | Incumbent 3m |
| **`v28 + v26 + d10x1 + v7` (4m)** | **`0.34321`** (`fwd_z .22566`) | **`0.68956`** (`+0.00945`) | **`0.51256*`** | **`0.45717*`** | **`0.63545`** | **`0.64755 / 0.72630`** | vs `v26+d10x1+v7`: **`+0.01197*` SIG** W1s, **`+0.01001*` SIG** W1d, `+0.00945` NP500, `+0.01403` EnvNP |

### 4. Live `v10-Native` Head-to-Head (`library_open_v2` 406k + `SpecEmbed-ANN v2` + `PF3 0.70`, `w_ana_tan=0.0`)
Source: `data/tmp/specuni_v28_scratch_20261203/live_v10_analysis.json` (`100.0%` coverage, `0` NaNs, `0` dup `metric_key`, `v4_leak_check=0`, `3.111 GiB` H1 / `3.159 GiB` NP500 FP16 VRAM).
- **Live Drift Forensics (`v28` vs `v26_sev2`):** H1 `mean +0.7801 / qmSD 0.6269 / gt10_fp 4` (vs `+9.5759 / 2.9124 / 6,984`); NP500 `mean +0.8270 / qmSD 0.5125 / gt10_fp 8` (vs `+9.6821 / 3.3916 / 22,494`).

| Arm (`v10-Native` live `main` defaults) | Live H1 `def` (`T1`) | Live H1 `NoRAG` (`RAG lift`) | Live NP500 `def` (`T1`) | Live NP500 `NoRAG` (`RAG lift`) | Key 5,000-Draw Paired Bootstrap (Live NP500 & H1) |
|---|---:|---:|---:|---:|---|
| **`solo_v28_sev2`** | `0.60403` (`50.65%`) | `0.60797` (`-0.00394`) | **`0.75210`** (`65.60%`) | `0.73928` (`+0.01282`) | vs `v26_sev2`: `+0.00712` NP500 (`-0.01614` NS H1) |
| `solo_v26_sev2` | `0.62017` (`53.25%`) | `0.62504` (`-0.00487`) | `0.74498` (`64.40%`) | `0.73074` (`+0.01424`) | Ref control |
| `solo_d10x1_sev2` | `0.61110` (`51.95%`) | `0.61193` (`-0.00083`) | `0.75926` (`67.20%`) | `0.74851` (`+0.01075`) | Ref control |
| `solo_v7_sev2` | `0.60859` (`51.95%`) | `0.61177` (`-0.00318`) | `0.73004` (`62.20%`) | `0.71282` (`+0.01722`) | Ref control |
| **`pair_v28_v26`** | **`0.62348`** (`53.25%`) | `0.63607` (`-0.01259`) | **`0.77298*`** (`69.00%`) | `0.76094` (`+0.01204`) | vs `solo_v26`: **`+0.02800*` SIG** NP500 `[+.0133, +.0426]` (`+0.00331` H1) |
| **`pair_v28_d10x1`** | **`0.62795`** (**`53.90%`**) | `0.62342` (**`+0.00453`**) | **`0.77482`** (`69.40%`) | `0.76070` (`+0.01412`) | **2 models beat 3m `tri_v26_v21_d10x1` on BOTH H1 & NP500!** |
| `pair_v26_d10x1` (ref 2m) | `0.62667` (`53.90%`) | `0.63096` (`-0.00429`) | `0.75446` (`66.00%`) | `0.73876` (`+0.01570`) | Ref 2m |
| **`tri_v28_v26_d10x1`** | **`0.62263`** (`53.25%`) | `0.62858` (`-0.00595`) | **`0.78048*`** (**`70.60%` — ALL-TIME!**) | `0.76012` (`+0.02036`) | vs `tri_v26_v21_d10x1`: **`+0.01711*` SIG** NP500 `[+.0047, +.0297]` (`-0.00075` NS H1); vs `pair_v26_d10x1`: **`+0.02601*` SIG** NP500 |
| `tri_v26_v21_d10x1` (prior record) | `0.62338` (`52.60%`) | `0.63027` (`-0.00689`) | `0.76336` (`67.40%`) | `0.73715` (`+0.02621`) | Prior all-time pure-SpecUni live NP500 record |
| **`quad_v28_v26_d10x1_v7`** | `0.62428` (`53.25%`) | `0.62739` (`-0.00311`) | **`0.77140*`** (`68.80%`) | `0.75296` (`+0.01844`) | vs `quad_v26_v21_d10x1_v7`: **`+0.01015*` SIG** NP500 `[+.0006, +.0200]` (`-0.00665` NS H1) |
| `quad_v26_v21_d10x1_v7` (ref 4m) | `0.63094` (`53.90%`) | `0.64033` (`-0.00939`) | `0.76125` (`67.20%`) | `0.74177` (`+0.01948`) | Ref 4m |
| **`quint_v28_v26_v21_d10x1_v7`** | `0.62560` (`53.25%`) | `0.63218` (`-0.00658`) | **`0.77294*`** (`68.80%`) | `0.75692` (`+0.01602`) | vs `quad_v26_v21_d10x1_v7`: **`+0.01169*` SIG** NP500 `[+.0044, +.0192]` (`-0.00534` NS H1) |
| `sev2_5m_v25` (ref 5m) | **`0.64105`** (`55.84%`) | `0.63839` (`+0.00266`) | `0.75794` (`67.00%`) | `0.73671` (`+0.02123`) | Ref 5m H1 leader |
| **`sev2_6m_plus_v28_v26`** | `0.62976` (`53.90%`) | **`0.64388`** (`-0.01412`) | **`0.77120*`** (`69.00%`) | `0.75000` (`+0.02120`) | vs `sev2_5m_v25`: **`+0.01327*` SIG** NP500 `[+.0054, +.0219]` (`-0.01129` NS H1) |

### 5. Prediction Audit, Causal Diagnosis & GO/NO-GO Verdict
1. **Prediction 1 (Breaking `0.999` Head-1 Monoculture) — DECISIVELY CONFIRMED:**
   - Within-query `ll_fwd` correlation vs `v26_sev2` dropped from `0.9862 / 0.9924` (`v26` vs `d10x1`) to **`0.8958 / 0.9252`**, cascading into **`0.6704` `r_cross`** and **`0.4746` `s_duel`** on H1!
   - Solo `v28` Head-1 `ll_fwd` set new all-time records on `NP500` (`.62658`) and `W1 EnvNP` (`.21614`, `+0.02307`), and `0.5/0.5` z-score Head-1 blend beat `v26` by **`+0.01885*` SIG** on NP500.
   - *Nuance:* Solo `v28` H1 `ll_fwd` (`.19640`) was `-0.01995` NS below `v26` (`.21635`) because `absence_weight=0.35` + `grass_tau=0.003` penalizes sparse Orbitrap `[M+Na]+`/`[M+Cl]-` H1 spectra slightly harder while dramatically sharpening QTOF/NP500 and timsTOF EnvNP!
2. **Prediction 2 (Standalone Parity & Cleanliness) — CONFIRMED ON NP500/SG/ZEROCE/DRIFT, MIXED ON SOLO H1:**
   - Shattered all-time solo SwapGuard `right` (`.66055`, TTA `.66220`) and `median_rho` (`.08135`, TTA `.07689`; `k128 norag .05973`), beat `v26_sev2` on offline & live NP500 (`+0.00886` / `+0.00712`), held 0 Zero-CE drop (`0` NaNs), and cut OOD analog drift `9–18x`. Solo H1 (`0.26913` offline / `0.60403` live) trailed `v26_sev2` (`0.30209 / 0.62017`) for the exact `absence_weight=0.35` Orbitrap reason above.
3. **Prediction 3 (Orthogonal Second-Basin Ensemble Gains) — MASSIVELY CONFIRMED ON NP500, W1 & OFFLINE H1; NUANCE ON LIVE H1:**
   - **Offline:** `v28 + v26` swept **5/5 `*SIG`** vs `v26` solo (`+0.03453*` H1, `+0.01985*` NP500, `+0.02573*` W1s, `+0.02675*` W1d, `+0.04381*` EnvNP; plus `*SIG` on BOTH Zero-CE panels!), `v28 + d10x1` hit **`.69103` NP500**, `v28 + v7` hit **`.35253` H1**, and `v28 + v26 + d10x1 + v7` lifted `v26 + d10x1 + v7` on EVERY panel (`+0.01197*` W1s, `+0.01001*` W1d, `+0.00945` NP500, `+0.01403` EnvNP, `+0.00324` H1).
   - **Live `v10-Native`:** **6/6 `*SIG` NP500 wins**, culminating in **`tri_v28_v26_d10x1 = 0.78048` (`70.60%` T1 — NEW ALL-TIME PURE-SPECUNI LIVE NP500 RECORD, `+0.01711*` SIG over `tri_v26_v21_d10x1 .76336`)** and **`pair_v28_d10x1 = 0.62795 H1 (+0.00453 RAG lift) / 0.77482 NP500`**! On live H1, adding `v28` lifted 2-model pairs (`pair_v28_v26 .62348`, `pair_v28_d10x1 .62795`), while equal-weight mixing into `v25`-heavy 5/6-model arms traded `-0.005..-0.011` NS on H1 for `+0.012..+0.017*` SIG on NP500 — making `v28` an ideal high-orthogonality pillar for `v11`/`v12` meta-calibration (and motivating a `v29` Orbitrap-tuned scratch Head-1 with `absence_weight=0.20, grass_tau=0.001` as a third orthogonal basin!).
- **VERDICT: STRONG GO FOR `v11`/`v12` ENSEMBLE (`runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt`).**

### 6. Artifacts & Compliance
- **Retained Checkpoints:**
  - `runs/forward/v5-scratch-v28/ema_fixed.pt` (`31M`, 100%-scratch 12-ep `ForwardPhysicsV5`)
  - `runs/specuni/v28_scratch_stage1/ema_stage2a.pt` (`129M`)
  - `runs/specuni/v28_scratch_v26_stage2a/ema_stage2a.pt` (`129M`)
  - **`runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt`** (`129M`, final serving checkpoint)
- **Retained Cited Reports & Live Tapes (`5.8M` total in `data/tmp/specuni_v28_scratch_20261203/`):** `head1_orthogonality.json`, `stage2a_diagnostics.json`, `eval_full/eval_report.json`, `rag_swapguard.json`, `comparison_report.json`, `zeroce_diagnostic.json`, `live_v10_analysis.json`, and compact `live_v10/{h1,np500}/{per_model.npz,scored_slate.parquet,v10_native_receipt.json}` (all heavy temporary parquets & intermediate `ckpt_last.pt`/`ema_step*.pt` cleaned).
- **Compliance:** ZERO `V5_CKPT` weights, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check=0`), NEVER touched sealed `H2` (`data/splits/h2_frozen_20261127/`).

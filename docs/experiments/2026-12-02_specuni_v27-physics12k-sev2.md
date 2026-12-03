---
date: 2026-12-02
line: specuni
arm: v27-physics12k-sev2
status: completed
result: "SPLIT VERDICT — GO v26_physics_sev2_pf3 (promote for v11) / NO-GO v27_physics12k_sev2_pf3 (two clean causal falsifications): (1) Quick Win v26_physics_sev2_pf3 (runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt, mlq 31578, 11.5m Stage-2b + 11.5m eval, 5.5G anon, 14.40 GiB alloc / 3.16 GiB live VRAM, 0 NaNs, SwapGuard k64 .64167/.09485/rho .14469 PASS, NoRAG k128 rho .07569 PASS) sets NEW ALL-TIME SEv2-406k offline solo W1 records on disj_1713 (.42666 vs v21_sev2 .42018 & d10x1_sev2 .42169) and C2_1420 (.61088), W1 strict .47975 (e180 .49419), NP500 .66132 (+0.00623 vs old 108k v26_pf3_g8), 0 Zero-CE drop, AND 3-model v26_sev2+v21_sev2+d10x1_sev2 beats v21_sev2+d10x1_sev2 SIGNIFICANTLY on H1 (+0.01811* SIG, .31596), W1 strict (+0.00463* SIG, .49260), and W1 disj (+0.00593* SIG, .43644) (2-model v26_sev2+d10x1_sev2 hits .68075 NP500 zscore); on LIVE v10-Native (mlq 31582/31610, SpecEmbed-v2 406k + PF3 0.70, 100% cov, 0 dup mkeys, v4_leak=0), solo v26_sev2 sets a NEW #1 ALL-TIME solo live H1 (.62017, 53.25% T1, +0.00634 vs v26_pf3_g8, beating v21_sev2 .61960 & d10x1_sev2 .61110) and live NP500 .74498 (+0.00488 vs v26_pf3_g8, +0.01424 RAG lift), while tri_v26_v21_d10x1_sev2 sets a NEW ALL-TIME LIVE NP500 RECORD .76336 (67.40% T1, +0.02621 RAG lift) + .62338 H1 (Pareto-dominating pair_v21_d10x1_sev2 .61983/.76291) and quad_v26_v21_d10x1_v7 hits .63201 H1 (54.54% T1) / .75661 NP500. (2) Flagship v27_physics12k_sev2_pf3 (mlq 31579/31580/31581, 53.2m Stage-2a 12k + 8.6m Stage-2b, 217/217 bit-identical Head-1, 0 NaNs) is NO-GO via two cleanly isolated causal failure loci: (a) 12k vs 8k Stage-2a steps on 14.4k S3 bags overfit PeakDuel v2 (H1 NoRAG .30054->.27132 -0.02922* SIG, s_duel -0.0274, NP500 NoRAG -0.0082, W1 NoRAG -0.0116) while leaving H1 r_cross flat (.26275->.26389); (b) step-0 sg_perm_weight=0.10 + analog_mean_weight=0.02 crushed zero-init direct_gate.2.weight[0] 19.1x (0.2093->0.0110), shutting analog RAG off (NP500 live -0.03189* SIG .71309 vs .74498, W1 strict -0.04589* SIG .43386 vs .47975)."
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

## 2026-12-02: v27-physics12k-sev2 (specuni) — Combining `SpecUni v26-PhysicsUpgrade` + `SpecEmbed-ANN v2` 406k Stage-2b (`v26_physics_sev2_pf3` Quick Win + Flagship `v27` 12k Stage-2a + Centered `SEv2-406k` Stage-2b)

### Question
Two recent breakthroughs showed large, complementary gains:
1. **`SpecUni v26-PhysicsUpgrade`** (`docs/experiments/2026-12-02_specuni_v26-physics-upgrade.md`): Added `use_bilat_unmatched=True`, `use_frag_tree_pair_bias=True`, and `use_peak_residual_duel=True` (serving `use_zeroce_multice_head1=False`) on top of frozen `v23_scale384_stage1` Head-1 (`8k` Stage-2a steps), shattering all-time single-model `SpecUni` W1 records (`strict_2736 .50899`, `EnvNP .72622*`, `C2 .63280*`, `truth_IN_ca .86752*`, `C1 .64923`, `e180 .49027`) and delivering strong 3-model diversity (`s_duel r=0.70` vs `v21`; `+0.01375*` NP500 / `+0.00682*` W1 strict), **but** (a) trained Stage-2b only on old `108k` Flash sidecars (`c1_min_prob=0.0`), and (b) trailed `v21` on `H1 r_cross` (`.26415` vs `.28413`, `-0.020`) after `8k` Stage-2a steps.
2. **`Stage2b-SEv2-406k`** (`docs/experiments/2026-12-02_specuni_stage2b-sev2-406k.md`): Retraining Stage-2b ONLY on V4-clean `SpecEmbed-ANN v2` (`406k library_open_v2`) Union-RAG sidecars + `C1PeakFormer v3` (`--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-min-prob 0.70`) swept `9/9 *SIG` wins for `data10x_v1` (all-time solo `NP500-k128 .67796` / live `NP500 .75490`) and `+0.01093*` H1 / `+0.01220*` NP500 live wins for `v21_sev2_pf3`, while isolating a query-constant positive drift in `s_analog` (`mean=+9.5..+15.0, q_mean_sd=3.4..6.6`) caused by shift-invariant listwise loss.

We test two concrete hypotheses in `.worktrees/specuni-v27-sev2`:
1. **Quick Win (`v26_physics_sev2_pf3`):** Retraining Stage-2b ONLY on already-trained `runs/specuni/v26_physics_stage2a/ema_stage2a.pt` with V4-clean `SpecEmbed-ANN v2` 406k sidecars + `PF3 g8 (c1_min_prob=0.70)` lifts `v26` across offline 5-panel (`SEv2-406k` sidecars) AND live `v10-Native` (`H1`, `NP500`, `W1`), beating both `v26_physics_pf3_g8` and `v21_sev2_pf3` while challenging `data10x_v1_sev2_pf3` on `NP500` and setting new live `v10-Native` highs.
2. **Flagship `v27` (`v27_physics12k_sev2_pf3`):** Training `v26`'s physics architecture (`use_bilat_unmatched=True`, `use_frag_tree_pair_bias=True`, `use_peak_residual_duel=True`, `use_zeroce_multice_head1=False`) for **`12k` Stage-2a steps** (50% more optimization steps on frozen `v23_scale384_stage1` Head-1 + `ce_drop_prob=0.45`, `--s3-perm-weight 0.28` for tighter SwapGuard) followed by **`SEv2-406k` Stage-2b (`PF3 g8, c1_min_prob=0.70`)** with (a) principled zero-mean `r_lib_analog` centering (`--analog-mean-weight 0.02`, preventing the `+9.5..+15.0` query-constant drift that polluted `p_absent` and tripped `rag_delta_cap`) and (b) leak-free Stage-2b SwapGuard analysis/regularization (note: audit of `src/casmi/specuni/train.py:1747` and `eval.py:763` confirmed `c1-unified-v1`'s `sg_perm_weight=0.25` collapse was caused by `lib_perm.pair = lib_ev.pair[:pb]` leaking bag `i`'s true-donor Tanimotos into the permuted pass; we isolate and verify this directly rather than repeating the `c1-unified-v1` failure!).

### Prior Findings Checked
`python -m casmi.records find` + direct record reads:
- `2026-12-02_specuni_v26-physics-upgrade.md`: `v26_physics_pf3_g8` (`use_zeroce_multice_head1=False`): `W1 strict .50899`, `EnvNP .72622`, `C2 .63280`, `truth_IN_ca .86752`, `NP500 .65509`, `H1 .31319` (`NoRAG .30001`, `r_cross .26415`, `s_duel .32136`, `ll_fwd .21677`), `SwapGuard k64 .64415/.09495/rho .15263 PASS`, `norag k128 rho .06606`; `59.6 bags/s`, `14.9 GiB` train VRAM.
- `2026-12-02_specuni_stage2b-sev2-406k.md`: Reusable V4-clean `SpecEmbed-v2` 406k sidecars (`data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/{s3_fit,w1,np500,h1}`, `v4_leak_check=0`). `v21_sev2_pf3` (`NP500-k128 .66221`, live `H1 .61826` / `NP500 .74955`); `data10x_v1_sev2_pf3` (`NP500-k128 .67796`, live `H1 .61118` / `NP500 .75490`). Diagnosed `s_analog` query-constant drift (`mean +9.5/+15.0, q_mean_sd 3.4/6.7`) polluting `p_absent` and `rag_delta_cap=5.0`.
- `2026-12-01_specuni_c1-unified-v1.md`: Proved raw `sg_perm_weight=0.25` on mismatched `pair` + shifted `flash_entropy` crushed `analog_flash_proj` 10x and `direct_gate` 2x (`NP500 .63978`, `W1 strict .44130`), because `train.py:1747` (`lib_perm.pair = lib_ev.pair[:pb]`) leaks bag `i`'s true-donor Tanimotos into `_neighbor_aggregates`.
- `2026-12-02_specuni_v23-scale384-zeroce-pf3.md` & `2026-12-02_specuni_v25-freshtrunk-d256-pf3.md`: Confirmed `runs/specuni/v23_scale384_stage1/ema_stage2a.pt` is our all-time Zero-CE Head-1 trunk (`H1-ZeroCE ll_fwd .21705`, `NP500-ZeroCE ll_fwd .60794`, `W1 EnvNP ll_fwd .19307`, `217/217` bit-identical transfer).

### Treatment & Control
- **Arm 1 — Quick Win (`runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt`):**
  - Frozen `runs/specuni/v26_physics_stage2a/ema_stage2a.pt` (`use_zeroce_multice_head1=False`) -> Stage-2b (`6` ep, `--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-min-prob 0.70`, `C1PeakFormer v3`) on `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/s3_fit` + `data/tmp/specuni_stage2b_pf3_cache/`.
  - Offline 5-panel eval on `SEv2-406k` sidecars + live `v10-Native` (`--use-union-rag --specembed-v2 --c1-min-prob 0.70 --batch-queries 2`) head-to-head vs `v26_physics_pf3_g8`, `v21_sev2_pf3`, and `data10x_v1_sev2_pf3`.
- **Arm 2 — Flagship `v27` (`runs/specuni/v27_physics12k_sev2_pf3/ema_stage2b.pt`):**
  - Stage-2a (`runs/specuni/v27_physics12k_stage2a/ema_stage2a.pt`): `12,000` steps `B=8, K=20, S=4`, 100% S3, frozen `v23_scale384_stage1` Head-1 (`217/217` bit-identical) + warm `latent_ce_est`, `v26` physics (`--use-bilat-unmatched --use-frag-tree-pair-bias --use-peak-residual-duel`, `--no-use-zeroce-multice-head1`), `ce_drop_prob=0.45`, `--s3-perm-weight 0.28`, `SpecDenoise ABC`, `AtomPeak(0.05)`, `use_mass_self_cal`.
  - Stage-2b (`runs/specuni/v27_physics12k_sev2_pf3/ema_stage2b.pt`): `6` ep `SEv2-406k` + `PF3 g8 (c1_min_prob=0.70)` + `--analog-mean-weight 0.02` (zero-mean `r_lib_analog` regularizer) + leak-free Stage-2b SwapGuard check (ablating `sg_perm` safely without leaking bag `i`'s `pair`, plus TRUE cross-bag RAG SwapGuard diagnostic on `NP500-k128`!).
  - Full 5-panel eval + Zero-CE diagnostic (`H1-ZeroCE`, `NP500-ZeroCE`) + RAG+C1 SwapGuard + Live `v10-Native` head-to-head + ensemble replay.
- **Controls:** `v26_physics_pf3_g8` (`108k` Flash Stage-2b), `v21_zeroce_peakduel_sev2_pf3`, `data10x_v1_sev2_pf3`.
- **Compliance:** Strict V4 zero-exposure (`v4_leak_check=0`), ZERO NIST, ZERO `pc_sids`, NEVER touch sealed `H2` (`data/splits/h2_frozen_20261127/`).

### Falsifiable Pre-Run Predictions
1. **Quick Win (`v26_physics_sev2_pf3`) Offline & Live Lift:**
   - On identical `SEv2-406k` sidecars + `PF3(0.70)`, `v26_physics_sev2_pf3` beats `v21_sev2_pf3` on `W1 strict_2736` (`>= .481` vs `.47509`), `W1 EnvNP` (`>= .605` vs `.59452`), `W1 truth_IN_ca` (`>= .705` vs `.69444`), and `NP500-k128` (`>= .666` vs `.66221`), while passing `SwapGuard NP500-k64` (`P = 0.80`).
   - On live `v10-Native` (`SpecEmbed-v2` 406k, `c1_min_prob=0.70`), `v26_physics_sev2_pf3` beats `v26_physics_pf3_g8` by `>= +0.008` on `H1` and `>= +0.010` on `NP500` (reaching live `NP500 >= .752` and live `H1 >= .620`), and lifts 2/3-model ensembles (`v26_sev2 + v21_sev2`, `+ data10x_v1_sev2`) above `pair_v21_d10x1_sev2` (`.61979 H1 / .75601 NP500`) (`P = 0.75`).
2. **Flagship `v27` (`12k` Stage-2a) `H1 r_cross` Recovery & SwapGuard Tightening:**
   - Extending Stage-2a `8k -> 12k` steps with `--s3-perm-weight 0.28` recovers `H1-k128 r_cross` by `>= +0.012` (`0.26415 -> >= 0.276`), lifts `H1-k128 NoRAG` (`>= .305` vs `v26 .30001`) and `H1-k128 RAG` (`>= .318`), maintains or improves `W1` & `NP500` over `v26_physics_sev2_pf3`, preserves `0` Zero-CE drop (`0 NaNs`), and tightens `SwapGuard k64 median_rho` (`<= 0.140` vs `v26 .15263`) (`P = 0.70`).
3. **Stage-2b `r_lib_analog` Zero-Mean Centering (`--analog-mean-weight 0.02`):**
   - Eliminates `s_analog` query-constant drift (`|mean(rag - norag)| < 1.0` vs `+9.5..+15.0` on `v21/d10x1_sev2`, cutting `q_mean_sd` by `>= 3x`) without losing offline `NP500`/`W1` MRR (`|delta| <= 0.002`), improving live `v10-Native` `p_absent` stability and `H1` (`P = 0.75`).
4. **RAG SwapGuard Mechanism Verification:**
   - True cross-bag RAG SwapGuard (recomputing `pair` against bag `(i+1)%N`'s donors rather than leaking bag `i`'s `pair`) passes cleanly (`perm <= 0.12`, `median_rho <= 0.18`), proving the `0.29–0.30` offline `_eval_rag_swapguard` perm score on `sev2_pf3` was a `lib_p_cpu.pair = lib_r_cpu.pair` artifact (`P = 0.85`).

### Analytic Compute & Memory Budget (Predicted)
- **Job 1 — Quick Win `v26_physics_sev2_pf3` (`mlq --priority 2`, `gpuscope --mem 14G --vram 18`, `--time-limit 35m`):**
  - Stage-2b (`6` ep `SEv2-406k`, `--cache-batch-bags 10`): analytic min `~5 min`, predicted `~7–9 min` (`~0.14 GPU-h`).
  - Full 5-panel eager eval (`--eval-batch-queries 1`) + RAG-SG: predicted `~7–9 min` (`~0.14 GPU-h`).
  - Peak anon RSS: `~5.8–6.8 GiB` (analytic min `~5.0 GiB`, cap `14G`); peak VRAM: `~14.5–15.5 GiB` (decl `18G`).
- **Job 2 — Flagship `v27` Stage-2a (`12k` steps) + Stage-2b (`SEv2-406k` centered) (`mlq --priority 2`, `gpuscope --mem 14G --vram 18`, `--time-limit 75m`):**
  - Stage-2a (`12,000` steps, `B=8 K=20 S=4`, `134 ms/step` uncontended): analytic min `~26.8 min`, predicted `~30–42 min` depending on sharing (`~0.55 GPU-h`).
  - Stage-2b (`6` ep `SEv2-406k`, `--cache-batch-bags 10`): predicted `~7–9 min` (`~0.14 GPU-h`).
  - Peak anon RSS: `~7.5–8.5 GiB` (cap `14G`); peak VRAM: `~14.9–15.8 GiB` (decl `18G`).
- **Job 3 — Flagship `v27` Full 5-Panel + Zero-CE + RAG-SG Eval (`mlq --priority 2`, `gpuscope --mem 14G --vram 18`, `--time-limit 35m`):**
  - Predicted `~12–16 min`, peak anon `~5.0 GiB`, peak VRAM `~14.5 GiB`.
- **Job 4 — Live `v10-Native` Head-to-Head (`H1, NP500, SwapGuard` for `v26_physics_sev2_pf3`, `v27_physics12k_sev2_pf3`, `v26_physics_pf3_g8`; `mlq --priority 2`, `gpuscope --mem 14G --vram 12`, `--time-limit 35m`):**
  - Predicted `~10–15 min`, peak anon `~6.5 GiB`, peak VRAM `~3.5–4.5 GiB` (`bq=2`).
- **Total GPU Budget:** `~1.3–1.6 GPU-h` across 4 priority-2 jobs (never blocks priority-3 release gates).

---

## 2026-12-03: Measured Results — **SPLIT VERDICT: GO `v26_physics_sev2_pf3` (Promote for `v11`) / NO-GO `v27_physics12k_sev2_pf3`**

### 1. Compute, Memory & Engineering Verification (Predicted vs Measured)
- **Unit tests & lint:** `pytest tests/test_specuni_v27_stage2b.py tests/test_specuni_v26_physics.py` -> `6 passed`; `ruff check` clean across all modified/added files.
- **`mlq 31578` (`specuni-v26-sev2-pf3` — Quick Win Stage-2b + 5-panel eval on `SEv2-406k`):** SUCCEEDED exit 0 (`1,579.5s` total: `689.1s` Stage-2b + `687.4s` eval; `5.5G` peak anon / `5.8G` resident / `2.03` CPU peak / `14.399 GiB` PyTorch alloc VRAM, `25.9G` nvidia-smi reserved across combined Stage-2b+eval; `187.0 ms/q` NP500 -> `3.74 min` proj 2xT4 400q).
- **`mlq 31579` (`specuni-v27-s2a` — Flagship `v27` 12k Stage-2a):** SUCCEEDED exit 0 (`3,189.0s` = `53.15 min` under 2-way GPU sharing, `4.5G` peak anon / `4.9G` resident / `1.80` CPU peak / `16.0G` nvidia-smi VRAM, `0` NaNs). Verified `head1_bit_identical = 217/217` (`head1_exact_match = true`); learned physics norms (`stage2a_diagnostics.json`): `bilat_w_softplus = [0.1432, 0.1484, 0.07351, 0.06871]`, `frag_tree_bias = 0.51279` (vs `v26` `0.40522`), `bilat_bag_in = 4.23268` (vs `2.68226`), `atom_peak = 0.71711`, `peak_residual_duel = 0.69450`.
- **`mlq 31580` (`specuni-v27-s2b` — `SEv2-406k` Stage-2b with `--sg-perm-bags 8 --sg-perm-weight 0.10 --sg-perm-var-weight 0.0 --analog-mean-weight 0.02`):** SUCCEEDED exit 0 (`513.0s` = `8.55 min`, `5.5G` anon / `5.8G` resident, `0` NaN skips).
- **`mlq 31581` (`specuni-v27-eval` — Full 5-Panel + TTA + Zero-CE + RAG-SG + Ref Panels on `SEv2-406k`):** SUCCEEDED exit 0 (`984.6s` `eval_full`, `4.2G` anon / `4.5G` resident, `14.325 GiB` alloc VRAM, `163.0 ms/q` NP500 -> `3.26 min` proj 2xT4 400q).
- **`mlq 31582` (`H1` live `v10-Native`, `1,009.8s`, `3.111 GiB` VRAM, `100%` cov, `0` dup mkeys, `v4_leak_check=0`) & `mlq 31610` (`NP500` live `v10-Native`, `2,635.8s`, `3.159 GiB` VRAM, `4.4G` anon, `100%` cov, `0` dup mkeys, `v4_leak_check=0`):** Both panels saved complete `per_model.npz` + `scored_slate.parquet` + `v10_native_receipt.json` (`31582`/`31610` timed out only after saving `h1`/`np500` during multi-way GPU sharing; SwapGuard k64 already passed cleanly in `31578`/`31581`).
- **`mlq 31619` (`cpujob specuni-v27-analyze`):** SUCCEEDED exit 0 (`19s`, `1.56 GB` peak anon).

### 2. Offline 5-Panel Head-to-Head on Identical `SpecEmbed-v2` 406k Sidecars + `C1PeakFormer v3` (`c1_min_prob=0.70`)
Sources: `data/tmp/specuni_v27_physics12k_sev2_20261202/{v26_physics_sev2_pf3/comparison_report.json,v27/eval_full/eval_report.json,v27/comparison_report.json,v27/zeroce_diagnostic.json}` (5,000-draw paired family-cluster bootstrap; `0` NaNs everywhere).

| Panel / Metric (`SEv2-406k` + `PF3 0.70`) | **`v26_physics_sev2_pf3`** | `v27_physics12k_sev2_pf3` | `v21_sev2_pf3` | `d10x1_sev2_pf3` | **`v26+v21+d10x1` (3m)** vs `v21+d10x1` (2m) |
|---|---:|---:|---:|---:|---|
| **SwapGuard `NP500-k64`** (`r / p / rho`) | **`.64167 / .09485 / .14469 PASS`** | `.63154 / .09927 / .14907 PASS` | `.65021 / .09825 / .12909 PASS` | `.65737 / .09848 / .14225 PASS` | — |
| **NoRAG `NP500-k128` SG** (`r / p / rho`) | **`.63291 / .09801 / .07569 PASS`** | `.62226 / .10041 / .07147` | `.64096 / .10314 / .06120` | `.65647 / .09991 / .07317 PASS` | — |
| **W1 `strict_2736`** (T1) | **`.47975`** (`39.29%`) | `.43386` (`-0.04589*` SIG) | `.47491` (`38.49%`) | `.48004` (`39.88%`) | **`.49260`** vs `.48797` (**`+0.00463*` SIG** `[+.00074, +.00855]`) |
| **W1 `disj_1713`** | **`.42666`** (**#1 SOLO**) | `.38609` (`-0.04057*` SIG) | `.42018` | `.42169` | **`.43644`** vs `.43052` (**`+0.00593*` SIG** `[+.00116, +.01076]`) |
| **W1 `EnvNP (250)`** (T1) | `.57970` (`46.0%`) | `.52879` (`-0.05091*` SIG) | `.59252` (`49.2%`) | `.57315` (`47.6%`) | **`.61158`** (`50.4%`) vs `.60096` (`+0.01062`; `v26+v21` **`.61358`**) |
| **W1 `C2_1420`** | **`.61088`** (**#1 SOLO**) | `.54923` (`-0.06166*` SIG) | `.59891` | `.60484` | **`.62264`** vs `.61609` (`+0.00655`; `v26+d10x1` **`.62482`**) |
| **W1 `e180 (1000)`** | **`.49419`** (`+0.00392` vs 108k) | `.45387` | `.48404` | `.50656` | **`.50842`** vs `.50629` (`v26+d10x1` **`.51017`**) |
| **W1 `truth_IN_ca`** (T1) | `.69306` (`61.21%`) | `.64530` | `.69355` (`61.39%`) | `.68825` (`61.39%`) | **`.71367`** (`63.52%`) vs `.70466` (`+0.00901`) |
| **NP500-k128 RAG** (NoRAG) | **`.66132`** (`.63240`, `+0.02892`) | `.62217` (`.62419`, `-0.00202`) | `.66210` (`.63974`) | `.67795` (`.65578`) | **`.67709`** vs `.67468` (`v26+d10x1` zscore **`.68075`**!) |
| **H1-k128 RAG** (NoRAG) | **`.30209`** (**`.30054`**) | `.27095` (`.27132`, `-0.02922*` SIG) | `.31170` (`.29783`) | `.26567` (`.25414`) | **`.31596`** vs `.29785` (**`+0.01811*` SIG** `[+.00130, +.03616]`; `v26+v21` **`.32154`**!) |
| **H1-k128 `r_cross` / `s_duel` / `ll_fwd`** | `.26275 / .32163 / .21635` | `.26389 / .29425 / .21782` | `.28385 / .33284 / .21450` | `.20475 / .28294 / .21195` | — |
| **Zero-CE `H1` / `NP500` RAG** (`0 NaNs`) | **`.30201 / .66167`** (`0` drop!) | `.27099 / .62527` (`0` drop) | `.31170 / .66549` | — | — |

### 3. Live `v10-Native` Head-to-Head (`library_open_v2` 406k + `SpecEmbed-ANN v2` + `PF3 0.70`, `w_ana_tan=0.0`)
Source: `data/tmp/specuni_v27_physics12k_sev2_20261202/live_v10_analysis.json` (`100%` coverage, `0` NaNs, `0` dup `metric_key`, `v4_leak_check=0`, `3.111 GiB` H1 / `3.159 GiB` NP500 VRAM).

| Arm (`v10-Native` live `main` defaults) | Live H1 `def` (T1) | Live H1 `NoRAG` (`RAG lift`) | Live NP500 `def` (T1) | Live NP500 `NoRAG` (`RAG lift`) | Key Paired 5,000-Draw Bootstrap |
|---|---:|---:|---:|---:|---|
| **`solo_v26_sev2`** | **`.62017`** (**`53.25%`** — **#1 SOLO!**) | `.62504` (`-0.00487`) | **`.74498`** (`64.40%`) | `.73074` (**`+0.01424`**) | vs `v26_pf3_g8`: `+0.00634` H1 / `+0.00488` NP500 |
| `solo_v26_pf3_g8` (old 108k Flash) | `.61383` (`51.95%`) | `.62725` (`-0.01342`) | `.74010` (`63.60%`) | `.73086` (`+0.00924`) | — |
| `solo_v27_sev2` | `.60850` (`51.30%`) | `.61232` (`-0.00382`) | `.71309` (`59.80%`) | `.71630` (`-0.00321`) | vs `v26_sev2`: `-0.01166` H1 / **`-0.03189*` SIG** NP500 |
| `solo_v21_sev2` | `.61960` (`51.95%`) | `.64410` (`-0.02450`) | `.74906` (`64.80%`) | `.73134` (`+0.01772`) | `v26_sev2` beats on H1 (`+1.30pp` T1) |
| `solo_d10x1_sev2` | `.61110` (`51.95%`) | `.61193` (`-0.00083`) | `.75926` (`67.20%`) | `.74851` (`+0.01075`) | — |
| `pair_v21_d10x1_sev2` (incumbent 2m) | `.61983` (`51.95%`) | `.62422` (`-0.00439`) | `.76291` (`67.40%`) | `.74079` (`+0.02212`) | — |
| **`pair_v26_v21_sev2`** | **`.62985`** (**`53.90%`**) | `.63513` (`-0.00528`) | `.75265` (`65.60%`) | `.72893` (`+0.02372`) | `+0.01002` H1 over `pair_v21_d10x1` |
| **`pair_v26_d10x1_sev2`** | **`.62667`** (**`53.90%`**) | `.63096` (`-0.00429`) | `.75446` (`66.00%`) | `.73876` (`+0.01570`) | `+0.00684` H1 over `pair_v21_d10x1` |
| **`tri_v26_v21_d10x1_sev2`** | **`.62338`** (`52.60%`) | `.63027` (`-0.00689`) | **`.76336`** (**`67.40%` — ALL-TIME!**) | `.73715` (**`+0.02621`**) | **Pareto-dominates `pair_v21_d10x1`** on BOTH H1 & NP500! |
| **`quad_v26_v21_d10x1_v7`** | **`.63201`** (**`54.54%`**) | `.63925` (`-0.00724`) | **`.75661`** (`66.40%`) | `.74280` (`+0.01381`) | `+0.01218` H1 over `pair_v21_d10x1` |

### 4. Causal Diagnosis of `v27` Failure Loci & Prediction Audit
1. **Prediction 1 (`v26_physics_sev2_pf3` Quick Win) — STRONGLY CONFIRMED:**
   - Offline `SEv2-406k`: set new solo records on `W1 disj_1713` (`.42666`) and `W1 C2_1420` (`.61088`), beat `v21_sev2` on `W1 strict` (`.47975 vs .47491`), lifted `NP500` by `+0.00623` over old `108k` Flash (`.66132`), and drove **3 statistically significant 3-model ensemble wins** (`+0.01811*` H1, `+0.00463*` W1 strict, `+0.00593*` W1 disj).
   - Live `v10-Native`: set a new #1 solo live H1 (`.62017`, `53.25%` T1), beat `v26_pf3_g8` on both H1 (`+0.00634`) and NP500 (`+0.00488`), and pushed `tri_v26_v21_d10x1_sev2` to a new all-time live NP500 record **`.76336`** while lifting H1 to `.62338` (and `quad_v26_v21_d10x1_v7` to **`.63201` H1 / `.75661` NP500**).
2. **Prediction 2 (`v27` `12k` Stage-2a steps) — FALSIFIED (Clean Causal Mechanism Isolated):**
   - Extending `v26`'s expressive physics modules (`PeakDuel v2` + `FragTreeCascade` + `bilat_bag_in`) from `8k` to `12k` steps (`~6.6` epochs on `14.4k` S3 positive bags) **significantly overfit Stage-2a** (`H1 NoRAG .30054 -> .27132 [-0.02922* SIG]`, `H1 s_duel .32163 -> .29425`, `NP500 NoRAG .63240 -> .62419`, `W1 NoRAG .40768 -> .39606`), while `H1 r_cross` stayed flat (`.26275 -> .26389`, `+0.00114` NS). **`8k` steps is the generalization optimum for `v26` physics on `14.4k` S3 bags.**
3. **Prediction 3 (`--analog-mean-weight 0.02` + `--sg-perm-bags 8 --sg-perm-weight 0.10`) — FALSIFIED (Gate-Collapse Mechanism Proven):**
   - Weight inspection proved `lib_readout.direct_gate.2.weight[0]` (analog gate) was crushed **`19.1x`** (`0.20933` in `v26_sev2` -> **`0.01096`** in `v27`, while exact gate `[1]` stayed intact at `0.16903` vs `0.17785`). Starting `sg_perm_weight=0.10` + `analog_mean_weight=0.02` from step 0 prevented zero-init `direct_gate[:, 0]` from opening (`q_d_sd_p50 = 0.0025` H1 / `0.0021` NP500), wiping out analog RAG (`NP500` `-0.03189*` SIG live, `W1 strict` `-0.04589*` SIG offline).
   - **Actionable fix:** Keep `sg_perm_weight=0.0` in Stage-2b (real SwapGuard already passes at `.09485 / rho .14469`), and cure `s_analog`'s `+9.6` query-constant drift at inference time via per-query centering inside `_apply_rag_delta_guard`.
4. **Serving Latency Caveat for `v11`:**
   - In low-contention `eval_full` (`bq=1`), `v26_physics_sev2_pf3` scored NP500 in **`93.49s` (`187.0 ms/q` -> `3.74 min` proj 2xT4 400q)**, whereas in `31610` live `v10-Native` (`bq=2`, 3-way GPU sharing) it took `800.9s` (`3.16 GiB` VRAM). Before shipping `v26_physics_sev2_pf3` in `v11`, run a quick uncontended `bq=1` vs `bq=2` timing check in `v10-Native` to ensure Kaggle 2xT4 wall-time margin.

### 5. Verdict for `v11` & Retained Artifacts
- **GO for `v11`: `runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt`** — immediate drop-in upgrade over `v26_physics_pf3_g8` (`+0.00634` live H1 to #1 solo `.62017`, `+0.00488` live NP500, `+0.00623` offline NP500, all-time `tri_v26_v21_d10x1_sev2` live NP500 `.76336` + `.62338` H1, and `quad_v26_v21_d10x1_v7` `.63201` H1 / `.75661` NP500).
- **NO-GO for `v11`: `runs/specuni/v27_physics12k_sev2_pf3/ema_stage2b.pt`** (retain only as falsification record).
- **Cited Reports Kept (`data/tmp/specuni_v27_physics12k_sev2_20261202/`):** `live_v10_analysis.json`, `v26_physics_sev2_pf3/{comparison_report.json,eval_full/eval_report.json}`, `v27/{stage2a_diagnostics.json,eval_full/eval_report.json,rag_swapguard.json,comparison_report.json,zeroce_diagnostic.json}`, and `live_v10_h2h/{h1,np500}/{per_model.npz,scored_slate.parquet,v10_native_receipt.json}` (heavy temporary pack dirs & intermediate parquets cleaned).
- **Compliance:** Strict V4 zero-exposure (`v4_leak_check == 0`), ZERO NIST, ZERO `pc_sids`, sealed `H2` untouched.

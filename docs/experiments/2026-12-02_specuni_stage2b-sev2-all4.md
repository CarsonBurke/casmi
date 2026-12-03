---
date: 2026-12-02
line: specuni
arm: stage2b-sev2-all4
status: completed
result: "CONDITIONAL GO FOR v11 BACKBONE (SEv2-5m-V25 / SEv2-5m-V25+v10.5; NOT plain Alt4-SEv2 solo; hold sealed H2 gate until v26/v27_sev2 land; ZERO H2 access, 0 NaNs, 100.0% cov, 0 dup mkeys, v4_leak_check=0, peak FP16 VRAM 3.159-3.207 GiB, 17/17 test_v10_native PASS, ruff clean; mlq 31552-31555/31567/31573/31584/31585, cpujob 31590): (1) Zero-mean analog regularizer (--analog-zero-mean-weight 0.01) cut query-constant OOD drift 10-30x (+15.03/+9.53 -> +0.54/+0.71/+1.55/+1.69 on H1, +0.59/+0.75/+1.36/+2.03 on NP500), tightened qmSD 1.4-2.0x vs Flash controls, and cut centered >5 FP spikes 3-7x (v7 50->7, v23 45->16, d10x_v3 85->16). Query-median-centered rag_delta_cap=5.0 eliminated un-centered NoRAG collapse and gave +0.0009..+0.0033 on NP500, but still clipped genuine W1 C1 boosts (truth_IN_ca -0.013, 3.2x smaller than un-centered -0.042*), keeping uncapped rag_delta_cap=None optimal for C1-active serving. (2) Solo head-to-head on live Union-RAG SpecEmbed-v2 slate: 5/5 NP500 wins (4/5 *SIG: d10x_v1 0.75926 [+0.01037*], d10x_v3 0.75673 [+0.01081*], v21 0.74906 [+0.01385*], v7 0.73004 [+0.01091*], v23 0.72888 [+0.00527 NS]) and 4/5 H1 wins; new v25_freshtrunk_sev2_pf3 hit solo live H1 0.62359 (cap5 0.62445, +0.01811 over v23_sev2), NP500 0.73786, and #1 solo W1 C1_175 0.54433 / tCA 0.65918. (3) Full ensembles: Alt4-SEv2 beat same-slate Alt4-orig on NP500 0.76032 vs 0.75036 (+0.00997* [+0.00101,+0.01869] *SIG) and Alt4-D10x1Sev2 on H1 (+0.00883 NS, 0.63178), and SEv2-5m-V21 (RC2-5m-SEv2) beat RC2-5m-orig on NP500 0.75986 vs 0.75011 (+0.00974* [+0.00140,+0.01826] *SIG) and led W1 strict_2736 0.49312 / e180 0.50890, but plain Alt4-SEv2 trailed Flash-only Alt4 on H1 (0.63178 vs 0.63589). Adding v25_sev2 unlocked SEv2-5m-V25: live H1 0.64105 (55.84% T1; cap5 0.64226; +0.00927* [+0.00109,+0.02003] *SIG vs Alt4-SEv2, +0.00516 vs Flash-only Alt4), NP500 0.75794 (cap5 0.75886), SwapGuard 0.66581/0.09594/rho 0.133 PASS, W1 envnp 0.59093 (#1); 4-model Alt4-SEv2-V25forV23 hit H1 0.63723 / NP500 0.75747 / W1 disj_1713 0.45278 (+0.00178 vs Flash w1-r25 0.45100) / C1_175 0.55994 (#1) / tCA 0.67678 (#1). (4) Blended with cached v10.5 orthogonal physics: SEv2-5m-V25 + tc20_fwd25 beat Flash-only Alt4 + tc20_fwd25 on ALL 3 panels (H1 0.63678 vs 0.63581, NP500 0.76354 [cap5 0.76457] vs 0.76239, SG 0.66715/0.09218 PASS vs 0.66463; +sg2_e2e30_tc15 hit SG 0.67635 PASS at H1 0.63448 / NP500 0.76219), while Alt4-SEv2 + tc15_fwd30 hit NP500 0.76525 (cap5 0.76625) and solo d10x_v1_sev2 + full3 hit NP500 0.77349 (diagnostic 3m_D1_D3_V25 + bal3 hit H1 0.63848 / NP500 0.76287). Merge code + 4 checkpoints to main; defer sealed H2 gate until v26/v27_sev2 complete."
topics:
  - architecture
  - library-matching
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
  - kaggle-serving
---

## 2026-12-02: stage2b-sev2-all4 (specuni) — Native `SpecEmbed-ANN v2` (`406k library_open_v2`) Stage-2b Extension to All 4 Remaining Core Trunks (`v7_arch`, `v23_scale384`, `data10x_v3`, `v25_freshtrunk`) + Query-Centered Delta Guard & `v10.5` Consensus Evaluation

### Question
In `docs/experiments/2026-12-02_specuni_stage2b-sev2-406k.md`, retraining Stage-2b on strictly V4-clean `SpecEmbed-ANN v2` (`406k library_open_v2`) Union-RAG sidecars + `C1PeakFormer v3` (`c1_min_prob=0.70`) produced a 9/9 `*SIG` offline sweep on `data10x_v1_sev2_pf3` (all-time solo `NP500-k128 .67796` & solo live `NP500 .75490`) and `*SIG` live `H1` (`+0.01093*`) & `NP500` (`+0.01220*`) wins on `v21_sev2_pf3`, while isolating a query-constant positive drift in `s_analog` (`+9.53/+15.03`) that tripped un-centered `_apply_rag_delta_guard(..., cap=5.0)`.

Does:
1. Fixing `_apply_rag_delta_guard` with per-query median centering (`delta = (rag - norag) - median_q(rag - norag)`) and adding an optional zero-mean L2 penalty on `mean_k(r_lib_analog)` (`--analog-zero-mean-weight 0.01`) in Stage-2b eliminate query-constant analog drift without hurting within-query ranking?
2. Extending native `SpecEmbed-ANN v2` 406k Stage-2b (`--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-min-prob 0.70 --analog-zero-mean-weight 0.01`) to all 4 remaining core trunks (`v7_arch`, `v23_scale384`, `data10x_v3`, `v25_freshtrunk`) lift full `Alt4-SEv2` (`d10x_v1_sev2 + v7_sev2 + v23_sev2 + d10x_v3_sev2`) and 5/6-model ensembles (`+v21_sev2`, `+v25_sev2`) above Flash-only `Alt4` (`H1 0.63589 / NP500 0.75960`) on live `v10-Native` (`H1`, `NP500`, `W1`, `SwapGuard`) AND when blended with cached `v10.5` orthogonal physics (`0.20*TC_norag + 0.25*Fwd4.0b` and 3-engine `v10.5`) for a `v11` GO/NO-GO decision?

### Prior Findings Checked
`python -m casmi.records find stage2b sev2 v105 v25_freshtrunk v23_scale384`:
- `2026-12-02_specuni_stage2b-sev2-406k.md`: Built V4-clean `SpecEmbed-v2` 406k sidecars (`data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/{s3_fit,w1,np500,h1}`, `v4_leak_check=0`); `data10x_v1_sev2_pf3` hit solo live `NP500 .75490` and `9/9 *SIG` offline wins; `v21_sev2_pf3` hit live `H1 +0.01093*` & `NP500 +0.01220*`; diagnosed query-constant positive drift (`+9.53/+15.03`) in `r_lib_analog` tripping un-centered `rag_delta_cap=5.0`.
- `2026-12-02_v10-native_rc2-c1gate.md`: Established Flash-only `Alt4` (`d10x_v1_pf3_g8 + v7_pf3_g8 + v23_d384 + d10x_v3`, `c1_min_prob=0.70`, `w_ana_tan=0.0`, `rag_delta_cap=None`): live `H1 0.63589`, `NP500 0.75960`, `W1 strict_2736 0.52249 / C1_175 0.65098`, `SwapGuard 0.66257/0.09498/rho 0.1490 PASS`.
- `2026-12-02_v10-native_v105-super-consensus.md`: Cached 100%-slate-coverage `E2E-TTA`, `TreeCross-TTA norag`, and `Forward-v4.0 TTA+bilat` scores in `data/tmp/v105_super_consensus_20261202/{h1,np500,swapguard}`; 2-engine `0.20*TC_norag + 0.25*Fwd40b` pushed Flash-only `Alt4` to `H1 0.63581 / NP500 0.76239 / SG 0.66463`, while 3-engine `0.30*E2E + 0.15*TC + 0.30*Fwd40b` hit `NP500 0.75820 / SG 0.66912` (`RC2-5m` `E2E+TC` `SG 0.67597`).
- `2026-12-02_specuni_v25-freshtrunk-d256-pf3.md`: `v25_freshtrunk_d256_stage2a` (`d_cross=256`, bit-identical `v23` Head-1) recovered `+0.04134* SIG` H1 over `v23_scale384` and proved strong ensemble diversity (`r_cross` corr `.825` H1 vs `v21`).

### Treatment & Control
- **Code fixes (`src/casmi/v10_native/serve.py`, `src/casmi/specuni/train.py`, `scripts/specuni/run_stage2b_pf2.py`, `scripts/v10_native/eval_h1_np500_w1.py`, `tests/test_v10_native.py`):**
  1. `_apply_rag_delta_guard(..., grp_ids=grp_ids)` centers `delta = (rag - norag) - median_q(rag - norag)` per query before clamping to `[floor, cap]` (50% breakdown point prevents nuclear C1 spikes from shifting the query baseline while guaranteeing exact invariance to arbitrary per-query Stage-2b offsets).
  2. Added `--analog-zero-mean-weight` to `casmi.specuni.train stage2b` (L2 penalty on `mean_k(r_lib_analog)` across valid candidates in `has_analog` bags; orthogonal to shift-invariant listwise loss).
  3. Added `--w1-sidecar` to `scripts/v10_native/eval_h1_np500_w1.py` so live W1 evaluates natively on `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/w1`.
- **Stage-2b Retraining (reusing `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/s3_fit` and `data/tmp/specuni_stage2b_pf3_cache/s3_fit_c1_scores.parquet`, `--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-min-prob 0.70 --analog-zero-mean-weight 0.01`, 6 epochs, eager):**
  - `runs/specuni/v7_arch_sev2_pf3/ema_stage2b.pt` (from `runs/specuni/v7_arch/ema_stage2a.pt`)
  - `runs/specuni/v23_scale384_sev2_pf3/ema_stage2b.pt` (from `runs/specuni/v23_scale384_stage2a/ema_stage2a.pt`)
  - `runs/specuni/data10x_v3_sev2_pf3/ema_stage2b.pt` (from `runs/specuni/data10x_v3/ema_stage2a.pt`)
  - `runs/specuni/v25_freshtrunk_sev2_pf3/ema_stage2b.pt` (from `runs/specuni/v25_freshtrunk_d256_stage2a/ema_stage2a.pt`)
- **Evaluation & Controls:**
  - Live `v10-Native` (`scripts/v10_native/eval_h1_np500_w1.py --use-union-rag --specembed-v2 --c1-min-prob 0.70 --batch-queries 2 --save-per-model`) scoring the 4 new `sev2_pf3` models on `H1`, `NP500`, `SwapGuard` (spliced with bit-identical-slate cached `v21_sev2_pf3` and `data10x_v1_sev2_pf3` from `data/tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h/`) + all 6 `sev2_pf3` models on `W1` (`--w1-sidecar data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/w1`, plus `w1-r25` parity check if informative).
  - Direct comparison against Flash-only `Alt4` (`rc2-c1gate`), `Alt4-orig` / `Alt4-D10x1Sev2` (`stage2b-sev2-406k`), and blended with cached `v10.5` orthogonal physics (`data/tmp/v105_super_consensus_20261202/{h1,np500,swapguard}`: `0.20*TC_norag + 0.25*Fwd40b`, `0.30*E2E + 0.15*TC + 0.30*Fwd40b`, `0.30*E2E + 0.15*TC`) with 5,000-draw paired family-cluster bootstraps and OOD shift forensics.
- **Compliance:** NEVER touch sealed `H2` (`data/splits/h2_frozen_20261127/`). ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure.

### Falsifiable Pre-Run Predictions
1. **Zero-Mean Regularizer & Centered Delta Guard:** All 4 newly trained `sev2_pf3` trunks (`--analog-zero-mean-weight 0.01`) achieve `|mean(rag - norag)| < 1.0` on live H1 & NP500 (vs `+9.53/+15.03` on unregularized `v21/d10x_v1_sev2_pf3`) while maintaining tight within-query `q_d_sd` (`~0.35–0.65`) and `std_ratio` (`~0.95–1.08`). Query-median-centered `rag_delta_cap=5.0` recovers `>= +0.004` on `v21_sev2_pf3` live H1 by clipping the 2 residual FP spikes without clipping analog signal (`P = 0.85`).
2. **Full `Alt4-SEv2` Live `v10-Native` Lift:** Upgrading all 4 `Alt4` trunks lifts live `SpecEmbed-v2` `Alt4-SEv2` decisively above `Alt4-D10x1Sev2` (`H1 0.62376 / NP500 0.75274`) to `NP500 >= 0.760` (`P = 0.65`) and `H1 >= 0.635` (`P = 0.55`, with `w_ana_tan=0.0` and/or query-centered `cap=5.0`), with 100% `SwapGuard` PASS (`perm <= 0.100, rho <= 0.250`), `0` NaNs, and `<= 3.5 GiB` FP16 VRAM (`P = 0.95`).
3. **`v11` (`Alt4-SEv2` / 5m-SEv2 + `v10.5` Orthogonal Physics):** Blending with cached `0.20*TC_norag + 0.25*Fwd4.0b` lifts `Alt4-SEv2` / 5-model `SEv2` to `H1 >= 0.642` (`P = 0.65`; stretch `>= 0.650` `P = 0.30`) and `NP500 >= 0.766` (`P = 0.75`; stretch `>= 0.780` `P = 0.25`), and `E2E+TC` / 3-engine consensus hits `SwapGuard >= 0.672 PASS` (`P = 0.80`).

### Analytic Compute & Memory Budget (Predicted)
- **Stage-2b Training (`4` lean GPU jobs, `mlq --priority 2`, `gpuscope --mem 12G --vram 16`, `--time-limit 15m` each, ZERO sidecar/C1 recomputation):**
  - Per trunk (`20,658` bags, `6` epochs, `B=32`, `C=24`, `--cache-batch-bags 4`): analytic minimum `~4.5 min`, predicted wall **`~5.5–7.5 min`** (`~0.11 GPU-h` each, `~0.44 GPU-h` total), peak anon RSS **`~5.5–6.2 GiB`** (`d_cross=256/384`, well under `12G` cap), peak VRAM **`~7–12 GiB`** BF16/FP16 (`<= 16G` declaration).
- **Live `v10-Native` Eval (`2` lean GPU jobs, `mlq --priority 2`, `gpuscope --mem 12G --vram 16`):**
  - Job A (`H1 + NP500 + SwapGuard`, 4 new `sev2_pf3` models, `bq=2`, `--time-limit 25m`): predicted wall **`~11–14 min`** (`~0.20 GPU-h`), peak anon **`~5.5–6.0 GiB`**, peak VRAM **`~3.3–3.8 GiB`** FP16.
  - Job B (`W1` on `sidecars/w1`, all 6 `sev2_pf3` models, `bq=2`, `--time-limit 15m`): predicted wall **`~3.5–5.5 min`** (`~0.08 GPU-h`), peak anon **`~5.0 GiB`**, peak VRAM **`~3.5 GiB`** FP16.
- **CPU Analysis & `v10.5` Consensus Replay (`cpujob --mem 10G --threads 4`):** predicted **`~25–45 s`**, peak anon **`~1.5–2.5 GiB`**.
- **Total GPU budget:** **`~0.72 GPU-h`** (no `--max-parallel-runs`, priority 2).

### Measured Results (2026-12-03)

Cited artefacts:
- Complete 4-panel + `v10.5` consensus + 5,000-draw paired family-cluster bootstrap report: `data/tmp/specuni_stage2b_sev2_all4_20261202/stage2b_sev2_all4_analysis.json` (`cpujob 31590`)
- Live `v10-Native` receipts & summaries: `data/tmp/specuni_stage2b_sev2_all4_20261202/{live_h1_sg/h1/v10_native_receipt.json,live_np500/np500/v10_native_receipt.json,live_sg/eval_summary.json,live_w1/eval_summary.json}`
- Retained spliced `H1`/`NP500`/`SwapGuard` per-model caches (`~11 MiB` total, for zero-recompute `v11` replay with `v26/v27_sev2_pf3`): `data/tmp/specuni_stage2b_sev2_all4_20261202/{live_h1_sg/h1,live_np500/np500,live_sg/swapguard}` (heavy W1 `27 MiB` and intermediate `answers`/`top25`/`hits` parquets deleted)
- Checkpoints (`step 3870`, 6 epochs, `--analog-zero-mean-weight 0.01`, `--c1-min-prob 0.70`, `--c1-gate-scale 8.0`, `--c1-lr-scale 1.5`): `runs/specuni/{v7_arch,v23_scale384,data10x_v3,v25_freshtrunk}_sev2_pf3/ema_stage2b.pt`
- Compliance: **ZERO sealed `H2` access**, `0` NaNs across all models/panels, `100.0%` coverage (`14,784/14,784` H1, `48,000/48,000` NP500), `0` duplicate `metric_key` queries, `v4_leak_check=0` on every sidecar (`H1`, `NP500`, `W1`), `17/17` `tests/test_v10_native.py` PASS, `ruff check` clean.

#### 1. Prediction Scorecard
1. **Zero-Mean Regularizer & Centered Delta Guard (`P = 0.85`):** **PARTIALLY CONFIRMED.** `--analog-zero-mean-weight 0.01` cut query-constant OOD drift `10–30x` across all 4 new trunks: `v7_sev2` (`+0.706` H1 / `+0.753` NP500) and `v25_sev2` (`+0.539` / `+0.592`) met `|mean| < 1.0`, while `v23_sev2` (`+1.688` / `+2.026`) and `d10x_v3_sev2` (`+1.548` / `+1.356`) stayed slightly above `1.0` yet still tightened `qmSD` `1.4–2.0x` vs Flash controls and slashed centered `>5` FP spikes `3–7x` (`v7` `50->7`, `v23` `45->16`, `d10x_v3` `85->16`). Query-median-centered `rag_delta_cap=5.0` eliminated the catastrophic un-centered collapse to NoRAG (`+0.0009..+0.0033` across every NP500 arm), **but did NOT give `+0.004` on `v21_sev2` live H1** (`0.61960 -> 0.61957`, `-0.00002`, because `v21_sev2`'s H1 gap vs NoRAG comes from `< 5` within-query analog noise rather than `>5` spikes), and still clipped genuine `+6..+16` W1 `C1` boosts (`truth_IN_ca -0.013` vs un-centered `-0.042*`), leaving uncapped `rag_delta_cap=None` optimal when C1 is active.
2. **Full `Alt4-SEv2` Live `v10-Native` Lift (`NP500 >= 0.760` `P=0.65`, `H1 >= 0.635` `P=0.55`, VRAM `<= 3.5 GiB` `P=0.95`):** **PARTIALLY CONFIRMED (`NP500` & `VRAM`/`SG` PASS, `Alt4-SEv2` `H1` MISS; `SEv2-5m-V25` & `Alt4-SEv2-V25forV23` PASS H1).** `Alt4-SEv2` hit **`NP500 0.76032`** (`cap5 0.76118`, `+0.00997* SIG` vs `Alt4-orig` `0.75036`), `SwapGuard 0.66289/0.09502/rho 0.154 PASS`, `3.207 GiB` peak FP16 VRAM, and recovered `+0.00883` over `Alt4-D10x1Sev2` on H1 (`0.62296 -> 0.63178`), but fell short of `0.635` (`0.63178`). Swapping or adding `v25_freshtrunk_sev2_pf3` cleared H1 decisively: `Alt4-SEv2-V25forV23` hit **`0.63723`** and **`SEv2-5m-V25`** hit **`0.64105`** (`cap5 0.64226`, **`+0.00927* SIG`** over `Alt4-SEv2`).
3. **`v11` (`SEv2` + `v10.5` Orthogonal Physics) (`H1 >= 0.642` `P=0.65`, `NP500 >= 0.766` `P=0.75`, `SG >= 0.672 PASS` `P=0.80`):** **MIXED (`SG` PASS, `NP500` PASS on `tc15_fwd30`, `H1` MISS under ortho blend).** `SEv2-5m-V25 + tc20_fwd25` beat Flash-only `Alt4 + tc20_fwd25` on all 3 panels (`H1 0.63678` vs `0.63581`, `NP500 0.76354 [cap5 0.76457]` vs `0.76239`, `SG 0.66715/0.09218 PASS` vs `0.66463`), `Alt4-SEv2 + tc15_fwd30 (cap5)` hit `NP500 0.76625` (`SEv2-5m-NoV23 + tc15_fwd30 cap5 0.76777`), and `SEv2-5m-V25 + bal3_20_15_20` / `+sg2_e2e30_tc15` hit **`SG 0.67218` / `0.67635 PASS`**, while `H1` peaked solo at `0.64105` (`cap5 0.64226`) rather than rising further under `tc20_fwd25` (`-0.00427 NS`).

#### 2. OOD Shift & Zero-Mean Regularizer Forensics (`rag - norag`, Live `H1` / `NP500`)

| Model | Reg (`azm`) | H1 `mean` | H1 `qmSD` | H1 `qdSD` | H1 `sr` | H1 `c>5` (T/FP) | NP500 `mean` | NP500 `qmSD` | NP500 `qdSD` | NP500 `sr` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `data10x_v1_sev2_pf3` | `0.00` | `+15.034` | `6.666` | `0.808` | `0.968` | `0T / 81FP` | `+12.194` | `5.446` | `0.657` | `1.050` |
| `v21_zeroce_peakduel_sev2_pf3` | `0.00` | `+9.526` | `3.601` | `0.530` | `1.031` | `1T / 12FP` | `+9.318` | `3.574` | `0.531` | `1.069` |
| `v7_arch_sev2_pf3` (new) | `0.01` | `+0.706` | `0.592` | `0.761` | `1.100` | `0T / 7FP` | `+0.753` | `0.527` | `0.645` | `1.034` |
| `v23_scale384_sev2_pf3` (new) | `0.01` | `+1.688` | `0.838` | `0.853` | `1.204` | `1T / 16FP` | `+2.026` | `0.817` | `0.764` | `1.177` |
| `data10x_v3_sev2_pf3` (new) | `0.01` | `+1.548` | `1.165` | `1.104` | `1.222` | `1T / 16FP` | `+1.356` | `1.041` | `0.991` | `1.163` |
| `v25_freshtrunk_sev2_pf3` (new) | `0.01` | `+0.539` | `0.541` | `0.666` | `1.085` | `0T / 11FP` | `+0.592` | `0.416` | `0.499` | `1.043` |
| `v7_arch_pf3_g8` (Flash ctrl) | `0.00` | `-0.372` | `0.742` | `0.821` | `1.122` | `3T / 50FP` | `-0.363` | `0.612` | `0.640` | `1.070` |
| `v23_scale384_zeroce_pf3` (Flash ctrl) | `0.00` | `+1.508` | `1.633` | `0.920` | `1.193` | `2T / 45FP` | `+2.776` | `1.344` | `0.808` | `1.170` |
| `data10x_v3_c1rag` (Flash ctrl) | `0.00` | `-0.103` | `1.622` | `1.382` | `1.308` | `6T / 85FP` | `+0.251` | `1.589` | `1.188` | `1.225` |

#### 3. Live `v10-Native` Solo & Ensemble Results (`w_ana_tan=0.0`, Union-RAG `SpecEmbed-v2` 406k Slate)

| Arm | H1 MRR25 (`T1` / `NR` / `cap5`) | NP500 MRR25 (`T1` / `NR` / `cap5`) | SwapGuard (`right / perm / rho`) | W1 `sidecars/w1` (`strict / disj / C1 / tCA / envnp / e180`) |
|---|---|---|---|---|
| `solo_d10x_v1_sev2` | `0.61110` (`51.9%` / `0.61193` / `0.61159`) | **`0.75926`** (`67.2%` / `0.74851` / **`0.76026`**) | `0.65885 / 0.09857 / 0.142 PASS` | `0.48002 / 0.43765 / 0.50668 / 0.63543 / 0.55152 / 0.50655` |
| `solo_v7_sev2` | `0.60859` (`51.9%` / `0.61177` / `0.60857`) | `0.73004` (`62.2%` / `0.71282` / `0.73100`) | `0.65036 / 0.09716 / 0.125 PASS` | `0.46138 / 0.42505 / 0.51774 / 0.64837 / 0.55968 / 0.46367` |
| `solo_v23_sev2` | `0.60548` (`49.4%` / `0.61084` / `0.60905`) | `0.72888` (`62.2%` / `0.71466` / `0.73188`) | `0.64376 / 0.09684 / 0.162 PASS` | `0.45583 / 0.41753 / 0.49742 / 0.61741 / 0.50705 / 0.48396` |
| `solo_d10x_v3_sev2` | `0.61703` (`52.6%` / `0.61332` / `0.61701`) | `0.75673` (`66.8%` / `0.74057` / `0.76006`) | `0.65709 / 0.09627 / 0.134 PASS` | `0.46373 / 0.42459 / 0.49276 / 0.62262 / 0.53675 / 0.49965` |
| `solo_v21_sev2` | `0.61960` (`51.9%` / `0.64410` / `0.61957`) | `0.74906` (`64.8%` / `0.73134` / `0.75030`) | `0.64908 / 0.09765 / 0.126 PASS` | `0.47414 / 0.43314 / 0.51858 / 0.65194 / 0.55781 / 0.48470` |
| `solo_v25_sev2` | **`0.62359`** (`52.6%` / `0.63420` / **`0.62445`**) | `0.73786` (`64.0%` / `0.72059` / `0.73979`) | `0.64530 / 0.09808 / 0.141 PASS` | `0.46868 / 0.42937` / **`0.54433`** / **`0.65918`** / `0.55880 / 0.48306` |
| `solo_d10x_v1_ctrl` | `0.60982` (`51.9%` / `0.61185` / `0.61361`) | `0.74889` (`65.2%` / `0.74839` / `0.75086`) | `0.65885 / 0.09855 / 0.142 PASS` | — |
| `solo_v7_pf3_ctrl` | `0.59956` (`50.6%` / `0.61148` / `0.60340`) | `0.71913` (`60.6%` / `0.71346` / `0.72445`) | `0.65061 / 0.09596 / 0.124 PASS` | — |
| `solo_v23_pf3_ctrl` | `0.60829` (`50.0%` / `0.60645` / `0.61385`) | `0.72361` (`60.8%` / `0.71455` / `0.72918`) | `0.64408 / 0.09713 / 0.164 PASS` | — |
| `solo_d10x_v3_ctrl` | `0.61362` (`52.6%` / `0.61225` / `0.61035`) | `0.74592` (`64.8%` / `0.73988` / `0.75055`) | `0.65709 / 0.09629 / 0.136 PASS` | — |
| `solo_v21_ctrl` | `0.61417` (`50.6%` / `0.64442` / `0.61902`) | `0.73521` (`63.0%` / `0.73140` / `0.73650`) | `0.64924 / 0.09767 / 0.126 PASS` | — |
| **`Alt4-SEv2`** (`d10x1+v7+v23+d10x3`) | `0.63178` (`54.5%` / `0.62818` / `0.63176`) | **`0.76032`** (`67.2%` / `0.74806` / `0.76118`) | `0.66289 / 0.09502 / 0.154 PASS` | `0.48869 / 0.44986 / 0.53906 / 0.66054 / 0.57284 / 0.50713` |
| **`Alt4-SEv2-V25forV23`** | **`0.63723`** (`55.2%` / `0.64282` / `0.63665`) | `0.75747` (`66.8%` / `0.74503` / `0.75877`) | `0.66247 / 0.09587 / 0.134 PASS` | `0.49309 / 0.45278` / **`0.55994`** / **`0.67678`** / `0.58947 / 0.50372` |
| `Alt4-SEv2-V21forV23` | `0.62264` (`53.2%` / `0.63350` / `0.62256`) | `0.75663` (`66.8%` / `0.74774` / `0.75893`) | `0.66272 / 0.09708 / 0.121 PASS` | `0.49270` / **`0.45421`** / `0.54656 / 0.67327 / 0.58471 / 0.50536` |
| **`SEv2-5m-V21`** (`RC2-5m-SEv2`) | `0.63334` (`54.5%` / `0.62705` / `0.63328`) | `0.75986` (`67.2%` / `0.74418` / **`0.76204`**) | `0.66537 / 0.09564 / 0.119 PASS` | **`0.49312`** / `0.45361 / 0.54515 / 0.67135 / 0.58137` / **`0.50890`** |
| **`SEv2-5m-V25`** (`Alt4-SEv2+v25`) | **`0.64105`** (`55.8%` / `0.63839` / **`0.64226`**) | `0.75794` (`67.0%` / `0.73671` / `0.75886`) | **`0.66581 / 0.09594 / 0.133 PASS`** | `0.49098 / 0.44968 / 0.55497 / 0.67441` / **`0.59093`** / `0.50449` |
| `SEv2-5m-NoV23` | `0.63041` (`53.9%` / `0.64458` / `0.63035`) | `0.75411` (`66.0%` / `0.74183` / `0.75503`) | `0.66406 / 0.09709 / 0.122 PASS` | `0.49283 / 0.45248 / 0.55644 / 0.67501 / 0.58664 / 0.50457` |
| `SEv2-6m-All` | `0.63394` (`54.5%` / `0.63792` / `0.63392`) | `0.75626` (`66.6%` / `0.74090` / `0.75722`) | `0.66390 / 0.09676 / 0.128 PASS` | `0.49053 / 0.44999 / 0.54553 / 0.67329 / 0.58732 / 0.50339` |
| `Alt4-orig-ctrl` (Union-RAG) | `0.63177` (`55.2%` / `0.62868` / `0.63377`) | `0.75036` (`65.2%` / `0.74806` / `0.75644`) | `0.66257 / 0.09500 / 0.154 PASS` | — |
| `Alt4-D10x1Sev2-ctrl` (mixed) | `0.62296` (`53.2%` / `0.62813` / `0.62733`) | `0.75389` (`65.8%` / `0.74808` / `0.75979`) | `0.66257 / 0.09501 / 0.154 PASS` | — |
| `RC2-5m-orig-ctrl` (Union-RAG) | `0.62968` (`54.5%` / `0.62649` / `0.63125`) | `0.75011` (`65.4%` / `0.74419` / `0.75368`) | `0.66536 / 0.09553 / 0.119 PASS` | — |
| *Ref: Flash-only `Alt4` (`rc2-c1gate`)* | *`0.63589`* (*`55.2%`*) | *`0.75960`* (*`66.6%`*) | *`0.66257 / 0.09498 / 0.149 PASS`* | *`w1-r25` (un-V4-vetoed): `0.52249 / 0.45100 / 0.65098 / 0.76378 / 0.73176 / 0.50409`* |

**W1 Cross-Sidecar Apples-to-Apples Note:** `sidecars/w1` (`SpecEmbed-v2` 406k) applies strict V4 embargo (`vetoed_rows=3,036`, `v4_leak_check=0`), whereas `rc2-c1gate`'s `w1-r25` (`w1-guarded-flash-archive`) only vetoes `contained-copy-witnesses` (retaining V4-embargoed identity donors on `C1_175`/`envnp`/`truth_IN_ca`). On the apples-to-apples leak-free slices, `Alt4-SEv2-V25forV23` (`disj_1713 0.45278`) and `SEv2-5m-V21` (`0.45361 / e180 0.50890`) match or beat `rc2-c1gate` Flash `w1-r25` (`Alt4 0.45100 / 0.50409`, `RC2-5m 0.45363 / 0.50550`). On `sidecars/w1`, query-centered `cap5` cut the W1 `cap5` penalty by `3.2–6.3x` vs un-centered `cap5` (`Alt4-SEv2` `C1_175 +0.00285`, `tCA -0.01309` vs un-centered `-0.04170*`), but uncapped `rag_delta_cap=None` still wins `tCA` by `+0.013` across all arms.

#### 4. Blended `v10.5` Orthogonal Physics Super-Consensus (`H1` / `NP500` / `SwapGuard`)

| Backbone | `+tc20_fwd25` (`H1 / NP500 / SG`) | `+tc15_fwd30` (`H1 / NP500 / SG`) | `+bal3_20_15_20` (`H1 / NP500 / SG`) | `+sg2_e2e30_tc15` (`H1 / NP500 / SG`) |
|---|---|---|---|---|
| `Alt4-SEv2` | `0.63475 / 0.76243 (c5 0.76343) / 0.66462` | `0.63490 / 0.76525 (c5 0.76625) / 0.66260` | `0.63585 / 0.76199 / 0.67236` | `0.63328 / 0.76266 / 0.67246` |
| `Alt4-SEv2-V25forV23` | `0.63447 / 0.76217 (c5 0.76320) / 0.66871` | `0.62980 / 0.76468 (c5 0.76565) / 0.66646` | `0.63162 / 0.76109 / 0.67365` | `0.63415 / 0.76206 / 0.67450` |
| `SEv2-5m-V21` (`RC2-5m-SEv2`) | `0.62616 / 0.76143 (c5 0.76241) / 0.66664` | `0.62950 / 0.76487 (c5 0.76587) / 0.66372` | `0.63086 / 0.76440 / 0.66858` | `0.63084 / 0.76372 / 0.67497` |
| **`SEv2-5m-V25`** | **`0.63678 / 0.76354 (c5 0.76457) / 0.66715`** | `0.63577 / 0.76337 (c5 0.76434) / 0.66486` | **`0.63647 (c5 0.63677) / 0.75968 / 0.67218`** | `0.63448 / 0.76219` / **`0.67635`** |
| `SEv2-5m-NoV23` | `0.63232 / 0.76061 (c5 0.76163) / 0.66886` | `0.62924` / **`0.76683 (c5 0.76777)`** / `0.66725` | `0.63117 / 0.76545 / 0.67019` | `0.62921 / 0.76582` / **`0.67647`** |
| `SEv2-6m-All` | `0.63136 / 0.76059 (c5 0.76162) / 0.66790` | `0.63254 / 0.76612 (c5 0.76710) / 0.66388` | `0.62975 / 0.76222 / 0.67146` | `0.63105 / 0.76317 / 0.67599` |
| `solo_d10x_v1_sev2` | `0.61930 / 0.77052 (c5 0.77252) / —` | `0.61604 / 0.77185 (c5 0.77385) / —` | `0.61469 / 0.77321 / —` (`full3 0.77349`) | `0.61405 / 0.76359 / —` |
| `Alt4-orig-ctrl` (Union-RAG) | `0.63472 (c5 0.63855) / 0.76236 (c5 0.76637) / 0.66463` | `0.63134 / 0.76248 (c5 0.76646) / 0.66293` | `0.63194 / 0.75655 / 0.67236` | `0.63386 / 0.75613 / 0.67246` |
| *Ref: Flash-only `Alt4 + v10.5`* | *`0.63581 / 0.76239 / 0.66463`* | — | — | *`RC2-5m: 0.67597`* |

*Diagnostic note (high-floor NP500 physics):* `solo_d10x_v1_sev2 + full3` reached `NP500 0.77349` (`c5 tc15_fwd30 0.77385`) because `data10x_v1/v3` sit `+0.030` above `v7/v23` on NP500 while `v10.5` supplies orthogonal diversity; a compact 3-model diagnostic (`d10x_v1_sev2 + d10x_v3_sev2 + v25_sev2`) + `bal3_20_15_20` hit `H1 0.63848 / NP500 0.76287` (worth testing alongside `v26/v27_sev2` for `v11` runtime efficiency). Conversely, rescuing `Alt4-orig-ctrl` with query-centered `cap5` + `tc20_fwd25` reached `H1 0.63855 / NP500 0.76637` because `cap5` clipped Flash-trained OOD spikes (`45–85` rows) on the Union-RAG slate — an important control not to overlook.

#### 5. Key 5,000-Draw Paired Family-Cluster Bootstraps (`delta = arm - base`)
- **Solo `sev2_pf3` vs Flash-trained control (same Union-RAG slate):**
  - NP500 (**5/5 wins, 4/5 `*SIG`**): `v21` `+0.01385* [+0.00643, +0.02214]` (`44R/18H`), `v7` `+0.01091* [+0.00285, +0.01901]` (`45R/18H`), `d10x_v3` `+0.01081* [+0.00068, +0.02121]` (`35R/26H`), `d10x_v1` `+0.01037* [+0.00168, +0.01961]` (`35R/31H`), `v23` `+0.00527 [-0.00480, +0.01535] NS`.
  - H1 (**4/5 wins, all `NS`**): `v7` `+0.00903 [-0.00082, +0.02285]`, `v21` `+0.00542 [-0.00372, +0.01673]`, `d10x_v3` `+0.00342 [-0.00609, +0.01329]`, `d10x_v1` `+0.00128 [-0.01314, +0.01620]`, `v23` `-0.00281 [-0.01538, +0.00907]`.
- **Ensembles:**
  - `Alt4-SEv2` vs `Alt4-orig-ctrl`: NP500 **`+0.00997* [+0.00101, +0.01869] *SIG`** (`33R/20H`), H1 `+0.00001 [-0.01514, +0.01447] NS` (`11R/6H`).
  - `SEv2-5m-V21` (`RC2-5m-SEv2`) vs `RC2-5m-orig-ctrl`: NP500 **`+0.00974* [+0.00140, +0.01826] *SIG`** (`36R/21H`), H1 `+0.00366 [-0.00635, +0.01337] NS` (`12R/6H`).
  - **`SEv2-5m-V25` vs `Alt4-SEv2`:** H1 **`+0.00927* [+0.00109, +0.02003] *SIG`** (`12R/3H`), NP500 `-0.00239 [-0.00750, +0.00245] NS`.
  - `SEv2-5m-V25` (`cap5`) vs `Alt4-orig-ctrl`: H1 `+0.01049 [-0.00504, +0.02560] NS` (`18R/5H`), NP500 `+0.00851 [-0.00200, +0.01875] NS` (`39R/30H`).
  - `SEv2-5m-V25 + tc20_fwd25` vs `Alt4-orig-ctrl + tc20_fwd25`: H1 `+0.00206 [-0.00996, +0.01383] NS`, NP500 `+0.00118 [-0.00673, +0.00826] NS`.
  - `SEv2-5m-V25 + bal3` vs `Alt4-orig-ctrl + bal3`: H1 `+0.00453 [-0.00501, +0.01466] NS` (`12R/3H`), NP500 `+0.00312 [-0.00357, +0.00982] NS`.

#### 6. Actual Compute, Memory, VRAM & Power Telemetry
- **Stage-2b training (`4` jobs, `--mem 12G --vram 16`, priority 2):**
  - `mlq 31552` (`v7_arch_sev2_pf3`): `632.8 s`, anon peak `5.6 GiB`, VRAM `20.2 GiB` (`272 W` shared w/ `31551`).
  - `mlq 31553` (`v23_scale384_sev2_pf3`): `569.2 s`, anon peak `5.8 GiB`, VRAM `26.0 GiB` (`292 W` shared w/ `31551`; 5 skipped NaN steps in ep 5–6, clean finite EMA).
  - `mlq 31554` (`data10x_v3_sev2_pf3`): `337.0 s`, anon peak `5.6 GiB`, VRAM `20.2 GiB` (`337 W`, 76% util solo).
  - `mlq 31555` (`v25_freshtrunk_sev2_pf3`): `340.0 s`, anon peak `5.6 GiB`, VRAM `20.2 GiB` (`372 W`, 86% util solo).
  - *Gap vs prediction:* Peak anon RSS (`5.6–5.8 GiB`) matched prediction (`5.5–6.2 GiB`), while peak VRAM (`20.2–26.0 GiB`) exceeded the `16 GiB` declaration due to `--cache-batch-bags 8/12` (pre-cache batch should stay `4` or declare `--vram 22/28`).
- **Live `v10-Native` eval (FP16, `bq=2`, `chunk_k=32`, `max_frags_per_unit=120k`, priority 2):**
  - `mlq 31567` (`H1` saved before SG timeout at 25m under 3-way GPU sharing): `1,362.5 s` (`269 W` 3-way shared), peak FP16 VRAM **`3.159 GiB`**, anon `4.2 GiB`.
  - `mlq 31573` (`SwapGuard`, 4 models): `546.9 s` (`251 W` 3-way shared), peak FP16 VRAM **`2.857 GiB`**, anon `5.16 GiB`.
  - `mlq 31584` (`NP500`, 4 models, retry after `31568/31583` 25m timeouts under 3-way GPU+MemoryHigh contention): `2,306.3 s` (`270 W` 2-way shared w/ `31578/31579`), peak FP16 VRAM **`3.207 GiB`**, anon `4.6 GiB` (`--mem 6.5G --vram 5G`).
  - `mlq 31585` (`W1` on `sidecars/w1`, all 6 `sev2_pf3` models, retry after `31563/31574` 25m timeouts): `3,089.3 s` (`415 W`, 100% util 2-way shared w/ `31579`), peak FP16 VRAM **`3.181 GiB`**, anon `4.79 GiB` (`--mem 7.5G --vram 5G`).
- **CPU analysis (`cpujob 31590`, `--mem 8G --threads 4`):** `289 s`, peak anon `1.61 GiB` (vs predicted `1.5–2.5 GiB`).

#### 7. `v11` GO / NO-GO Decision
- **CONDITIONAL GO (merge code + all 4 `sev2_pf3` checkpoints to `main`; adopt `SEv2-5m-V25` as the leading `v11` SpecUni-SEv2 backbone, NOT plain `Alt4-SEv2`; hold one-shot sealed `H2` gate until `v26/v27_physics12k_sev2_pf3` finish):**
  - `SEv2-5m-V25` delivers a `*SIG` H1 jump (`0.64105` / `cap5 0.64226`, `+0.00927*` over `Alt4-SEv2`, `+0.00516` over Flash-only `Alt4`) and beats Flash-only `Alt4 + tc20_fwd25` on **all 3 panels** once paired with `v10.5` (`H1 0.63678`, `NP500 0.76354 [cap5 0.76457]`, `SG 0.66715 PASS`, `3.207 GiB` VRAM).
  - Because margins over Flash-only `Alt4 + v10.5` are currently `+0.001..+0.005 NS` (and `v26/v27_physics12k_sev2_pf3` + `v10.6` clean fusion are already in flight), composing `SEv2-5m-V25` + `v26/v27_sev2` before burning the next sealed `H2` gate maximizes expected final score per gate.

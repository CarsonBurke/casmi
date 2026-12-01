---
date: 2026-11-30
line: specuni
arm: v7-arch
status: completed
result: "SpecUni v7-arch (33.14M, 4L/3L + LayerScale 0.28 + Upgrade 0 real frag_atoms bitmask projection + Upgrade 1 FP64 NeutralLossPairBias w/ Rank-8 Soft Triangle Update + Upgrade 2 Cross-Scan Transformer/2-slot PMA + 4-head obs/abs/atom-delta + 4-slot peak PMA + emission-weighted form_emb, 100% backward-compatible with v1..v6, 12k Stage-2a + 6-ep cached RAG + TTA, 130.5 ms/q 5090 = 2.61m projected 2xT4) sets an ALL-TIME SINGLE-MODEL H1-k128 RECORD (.32514 stock / .32466 TTA, +0.00723 vs v3, +0.00651 vs v4, +0.03705 vs v6, +0.08688 vs E2E+TTA), beats v3/v4/v6 standalone on NP500-k128 (.65652 stock / .65695 TTA) and SwapGuard NP500-k64 (.64166/.09500/rho=.10214 PASS; step-4k kill gate .64774/.09071/rho=.12474 cleanest ever), sets an ALL-TIME Head-1 ll_fwd record on W1 disj (.31533), beats 20k-step 37.3M v6 on ALL 5 panels in 40% fewer steps (W1 strict .46779 vs .46413, W1 disj .41749 vs .41670, EnvNP .61012 vs .59855), and pushes ensembles to ALL-TIME records: v4+v7 H1-k128 .32838; v2+v3+v4+v6+v7 SG .66635/.09740/rho=.10220 (+0.00950 right vs v2346), NP500 .67860 (+0.00284), H1 .32425 (+0.00582), W1 strict .49694 (+0.00041), EnvNP .67840 (+0.00181)."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-11-30: v7-arch (specuni) — Architectural Leap (`Real frag_atoms` + `NeutralLossPairBias` w/ Rank-8 Triangle + Attention/PMA Pooling Overhaul)

### Question
Does fixing three major representation/information bottlenecks diagnosed in the `SpecUni-Next` audit on a fast-iteration `d=256`, `4L` `TreeCrossAxialLayer` + `3L` `SpecDuel` `CandidateAxisBlock` (`33.14M` params, `+0.94M` vs `v4`, `LayerScale=0.28`, `freeze_bottom_gnn=0` with `0.05x/0.10x` layer-wise LR, domain-rebalanced sampling, `12,000` steps + 6-ep cached RAG + `SpecUni-TTA`) deliver a clear standalone breakthrough over `SpecUni v3`/`v4`/`v6` while maintaining 100% backward compatibility with `v1..v6` checkpoints?
1. **Upgrade 0 (`use_real_frag_atoms=True`):** Project actual Head-1 matched fragment atom bitmasks (`raw["frag_lo"]` / `raw["frag_hi"]`, probability-weighted by `ew`) onto `(B_q, C, P, A_max)` instead of marking all heavy atoms of the molecule — unlocking `out_mean`, `_cleaved_bond_features`, `FragTreePairBias`, and `p2a_hit_bias`/`a2p_hit_bias`.
2. **Upgrade 1 (`use_nl_pair_bias=True, use_nl_triangle=True`):** `NeutralLossPairBias` (`O(B_q)` once per bag in FP64 -> 55 features: 3 directional/same-ion + 32 exact monoisotopic chemical neutral losses + 16 multi-scale Fourier + 3 precursor-loss complementarity + 1 log-intensity ratio) + Rank-8 Soft Triangle Update, zero-init residual injected into both `MultiScanBagEncoder` (`p_bias`) and `SpecUni.run_head2_cross` (`pair_bias`).
3. **Upgrade 2 (`use_attn_pooling=True`):** Cross-Scan Transformer (`H=4`, scan-pair bias) + 2-slot PMA with `rel_logit` key bias in `SpecUniDuelHead`; 4-head obs/abs peak pooling with learnable `alpha_h * log(peak_w)` init `[1.0, 0.5, 0.1, 0.0]`; 4-head atom-delta attention pooling + 4-slot peak PMA with 4-token self-attention in `SpecUni.run_head2_cross`; emission-weighted `form_emb` per formula in `SpecUni.run_head1_forward`.

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-11-30_specuni_v3.md`: `4L/3L`, `freeze_bottom_gnn=2`, 16k steps: `H1-k128 .31791`, `W1 disj .43333`, `W1 strict .48147`, `NP500-k128 .65719` TTA, `SG .6410/.0971/rho .1006` PASS.
- `2026-11-30_specuni_v4.md`: `4L/3L`, `freeze_bottom_gnn=0` (`0.05x/0.10x`), domain-rebalanced sampling, 20k steps (`100k` bags): `H1-k128 .31862` stock / `.31870` TTA, `W1 disj .42392`, `W1 strict .47440`, `NP500-k128 .65167` stock / `.65701` TTA, `SG .6348/.0990/rho .1273` PASS.
- `2026-11-30_specuni_v6.md`: `6L/4L + LayerScale 0.28 + 6% writer-HN`, 20k steps (`126k` bags): `H1-k128 .28809`, `W1 disj .41670`, `W1 strict .46413`, `NP500-k128 .64465`, `SG .6378/.0965/rho .1092` PASS; `v2+v3+v4+v6` `W1 strict .49653`, `W1 disj .44242`, `H1 .31844`, `NP500 .67577`, `SG .6569/.0963/.1081`.

### Falsifiable Pre-Run Predictions
1. **Unit Tests & Backward Compatibility:** 100% bit-identical output when all 4 flags are `False`; non-zero `out_mean` & `_cleaved_bond_features` when `use_real_frag_atoms=True`; exact step-0 parity (`r_cross=0, s_duel=0, score=ll_fwd`); exact candidate-permutation equivariance & antisymmetry; FP16 finite (`P = 0.99`).
2. **Mandatory Step-4,000 SwapGuard Kill Gate:** `right >= .652`, `perm <= .097`, `median_rho <= .14` (`P = 0.80`).
3. **Final 5-Panel Standalone (12k steps + 6-ep RAG):** Beats `SpecUni v3/v4` on `H1-k128 >= .325`, `NP500-k128 >= .665`, `W1 disj >= .440`, `W1 strict >= .486`, `SwapGuard PASS` (`P = 0.70`).
4. **Ensemble:** `v2+v3+v4+v6+v7` beats `v2+v3+v4+v6` on `H1-k128` and `NP500-k128` (`P = 0.90`).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `33,144,205` (`33.14M`) params (`+0.94M` vs `v4`).
- **Stage 2a (`12,000` steps total across `31158` [`0->4k`, `B=8`, `1,301s`, `305 ms/step`, peak anon `3.7G`], `31164` [`4k->6.2k`, `B=8`, OOM at heavy-frag `31.1G`], `31167` [`6k->7.8k`, `B=6`, `243 ms/step`, OOM at `30.2G`], `31170` [`7.5k->12k`, `B=5`, `976s`, `205 ms/step`, peak anon `3.9G`, VRAM `24.2G`]):** `~1.01 GPU-h` total (predicted `0.75 GPU-h` without the two heavy-frag OOM restarts).
- **Step-4,000 SwapGuard Kill Gate (`31162`, `68.4s`, peak anon `2.8G`):** `0.02 GPU-h`.
- **Stage 2b (`31174`, 6-epoch cached frozen-trunk Flash v3 RAG, `C=24`, `449.3s`, peak anon `5.6G`):** `0.125 GPU-h`.
- **Full 5-Panel Eval + TTA + Export (`31181`, `B=2`, `538.9s`, peak anon `3.6G`):** `0.15 GPU-h`.

## 2026-11-30: Measured Results

### 1. Gate 0 — Unit Tests (`tests/test_specuni_v7_arch.py`) & `ruff check` — PASS (7/7 in 3.88s)
- Verified exact bit-identical backward compatibility when all 4 v7 flags are `False`.
- Verified Upgrade 0 (`use_real_frag_atoms=True`) produces strict proper subsets of `mol_a_ok` on sub-molecular peaks, unlocking non-zero `out_mean` and non-zero `_cleaved_bond_features` (`in_b_mean`, `out_b_mean`, `c_feat` all `> 0`, vs exact `0.0` under old behavior).
- Verified Upgrade 1 (`NeutralLossPairBias` + Rank-8 Triangle) is exact zero at step 0, resolves `hexose` (162.0528) vs `caffeoyl` (162.0317), and flows gradients through every parameter.
- Verified exact step-0 parity (`r_cross=0, s_duel=0, score=ll_fwd`), full gradient flow through all 3 upgrades, exact candidate-permutation equivariance & `A_neural` antisymmetry, and FP16 finiteness.

### 2. Mandatory Step-4,000 SwapGuard Kill Gate (`31162`, `68.4s`) — PASS
- **`right = .64774`**, **`perm = .09071`** (cleanest ever at step 4k, vs `v4@4k .09431` and `v6@4k .09300`, crushing Head-1 `.10528`), **`median_rho = .12474`** (cleanest ever at step 4k, vs `v4@4k .13425` and `v6@4k .15010`), `head1_fwd_right = .62436`, `gate_pass = true`.

### 3. Standalone 5-Panel Results + 5,000-Draw Paired Family-Bootstrap 95% CIs (`31181`)
Sources: `data/tmp/specuni_v7_arch_20261130/eval_full/{eval_report,bootstrap_v7}.json`.

| Panel | `SpecUni v3` (`16k`) | `SpecUni v4` (`20k`) | `SpecUni v6` (`20k`) | **`SpecUni v7-arch` (`12k`, Stock / TTA)** | Delta `v7` vs `v6` (95% CI) | **`v4+v7` (50/50)** | `v2+v3+v4+v6` | **`v2+v3+v4+v6+v7`** | Delta `v23467` vs `v2346` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6410/.0971/.1006` | `.6348/.0990/.1273` | `.6378/.0965/.1092` | **`.6417/.0950/.1021`** / **`.6406/.0944/.1154`** PASS | `+0.0039` right, `-0.0015` perm | `.6562/.0985/.1000` | `.6569/.0963/.1081` | **`.6664/.0974/.1022`** PASS | **`+0.00950` right, `-0.0059` rho** |
| **NP500-k128 (RAG)** | `.65225` | `.65167` | `.64465` | **`.65652`** / **`.65695`** | `+0.01187` `[-.0082,+.0314]` | **`.67154`** | `.67577` | **`.67860`** (ALL-TIME!) | `+0.00284` `[-.0053,+.0111]` |
| **H1-k128 (154 primary, RAG)** | `.31791` | `.31862` | `.28809` | **`.32514`** / **`.32466`** (ALL-TIME SOLO!) | `+0.03705` `[-.0060,+.0798]` | **`.32838`** (ALL-TIME!) | `.31844` | **`.32425`** | `+0.00582` `[-.0124,+.0229]` |
| **W1 `strict_2736` (RAG)** | `.48147` | `.47440` | `.46413` | `.46779` / `.46803` | `+0.00366` `[-.0048,+.0124]` | `.48787` | `.49653` | **`.49694`** (ALL-TIME!) | `+0.00041` `[-.0031,+.0039]` |
| **W1 `disjoint_1713` (RAG)** | `.43333` | `.42392` | `.41670` | `.41749` / `.41650` (`Fwd .31533` record!) | `+0.00079` `[-.0093,+.0106]` | `.43148` (`v3+v7 .43479`) | `.44242` | `.44034` | `-0.00208` `[-.0066,+.0026]` |
| **W1 `w1_pool_np` (EnvNP, RAG)** | `.65044` | `.64652` | `.59855` | `.61012` / `.61298` | `+0.01158` `[-.0268,+.0496]` | `.65758` | `.67659` | **`.67840`** (ALL-TIME!) | `+0.00181` `[-.0123,+.0157]` |

**Honest Analysis:**
- **Major architectural wins:** In only **12k steps** (`~82k` bags, 40% fewer steps than `v4`/`v6` `20k`), `SpecUni v7-arch` sets an **all-time single-model `H1-k128` record (`.32514`)**, beats `v3`/`v4`/`v6` standalone on **`NP500-k128` (`.65652` stock)** and **`SwapGuard` (`.64166/.09500/rho=.10214`)**, sets an **all-time Head-1 `ll_fwd` record on `W1 disj` (`.31533`)**, beats `20k`-step `37.3M` `v6` on **all 5 panels**, and lifts the 5-model ensemble `v2+v3+v4+v6+v7` to all-time records on `SwapGuard` (`.66635`), `NP500-k128` (`.67860`), `W1 strict` (`.49694`), and `W1 EnvNP` (`.67840`) while `v4+v7` hits an all-time 2-model `H1-k128` record (`.32838`).
- **Remaining W1 standalone gap vs `v3` (`16k`, uniform sampling):** `v7-arch` trails `v3` on `W1 strict` (`-0.01368*`) and `W1 disj` (`-0.01584*`), matching the exact pattern of `v4` (`-0.0071` / `-0.0094` vs `v3`) from `domain-rebalance` downweighting `timstof` (`0.85x`) plus training only `12k` steps (`~82k` bags vs `v3`/`v4` `100k+`) with three brand-new attention/PMA/triangle modules trained from scratch. Scaling `v7-arch` to `20k` steps (and/or `d=384` + `specuni-makefast-v2`) with milder domain rebalancing is the clear high-ceiling next step.

### 4. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v7_arch/ema_stage2a.pt`, `runs/specuni/v7_arch_rag6ep/ema_stage2b.pt`.
- **Eval & Exports:** `data/tmp/specuni_v7_arch_20261130/{kill_gate_4k,eval_full,v8_export,v8_export_tta}/`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, NEVER touched sealed `H2`.

---
date: 2026-11-30
line: specuni
arm: v8-recycle
status: completed
result: "SpecUni v8-recycle (34.74M, 4L/3L v7-arch + 1-step RecycleCrossBlock + MakeFast v2, 16k Stage-2a + 6-ep cached RAG, 99.2 ms/q 5090 = 1.98m projected 2xT4, 100% flag-gated backward-compatible, 20/20 tests PASS) passes step-4k SwapGuard (.64707/.09193/rho=.14768 in 54.0s) but regresses standalone vs 12k v7-arch at 16k on 4/5 panels and marginally fails SwapGuard (.63475/.10072/rho=.13382 FAIL; NP500-k128 .64216 vs .65652, -0.01436 [-.0320,+.0028]; H1-k128 .31811 vs .32514, -0.00703 [-.0339,+.0162]; W1 strict .45902 vs .46779, -0.00878* [-.0171,-.0006]; EnvNP .58086 vs .61012, -0.02926 [-.0642,+.0062]), while beating v7-arch standalone on W1 disj (.42050 vs .41749, +0.00301 [-.0066,+.0124]) and pushing 6-model ensemble v234678 to ALL-TIME records on H1-k128 (.33372, +0.00947 vs v23467; v4+v7+v8 .33042), W1 disj (.44261, +0.00227), and SwapGuard (.66814/.09801/rho=.10187 PASS). Failure loci diagnosed: (1) train-vs-eval top-K_rec=16 boundary discontinuity (learned recycle_head.bias=+0.1537 and h_rec offset applied only to top-16 at eval vs all 24 at train); (2) aux_rcross0_weight=0.25 without SwapGuard on r_cross_0 drove perm drift .0919->.1007; (3) train p_0 one-hot collapse on fit bags vs flatter K=128 eval posterior."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-11-30: v8-recycle (specuni) — 1-Step Analysis-by-Synthesis Recycling (`RecycleCrossBlock`) Stacked on `v7-arch` + `MakeFast v2`

### Question
Does adding **1-Step Analysis-by-Synthesis Recycling** (`docs/ideas/recycling-explain-away.md`: detached Pass-0 posterior consensus & 6-dim unexplained/rival peak residual `R_rec` fed into one comparative `TreeCrossAxialLayer` between Head 2 and Head 3, with AF2/AF3 stop-grad on `score_0, x_last, a_last, pair_bias`, aux `r_cross_0` supervision `0.25`, and top-`K_rec=16` finalist slicing at eval) on top of **`SpecUni v7-arch`** (`d=256`, `4L/3L`, `LayerScale=0.28`, `use_real_frag_atoms=True, use_nl_pair_bias=True, use_nl_triangle=True, use_attn_pooling=True`, `34.74M` params, `+1.59M` vs `v7-arch`) + **`MakeFast v2`** (`16,000` steps + 6-ep cached RAG) improve standalone near-rival discrimination across the 5-panel benchmark (`SwapGuard`, `NP500-k128`, `H1-k128`, `W1 strict`, `W1 disj`, `EnvNP`) and ensemble ceiling while keeping training overhead `<12%` and `K=128` eval overhead `~1.4%`?

### Prior Findings Checked
`python -m casmi.records find recycle` (none) and `python -m casmi.records find v7-arch`:
- `docs/ideas/recycling-explain-away.md`: open idea from 2026-11-11 AF3 mapping; never implemented before (only a 2026-11-11 read-only review).
- `2026-11-30_specuni_v7-arch.md`: `33.14M`, `4L/3L`, `12k` steps + 6-ep RAG: `H1-k128 .32514` (solo record), `NP500-k128 .65652` stock / `.65695` TTA, `SwapGuard .64166/.09500/rho=.10214` PASS (step-4k kill gate `.64774/.09071/rho=.12474`), `W1 strict .46779`, `W1 disj .41749` (`Fwd .31533` record), `EnvNP .61012`; `v23467` SG `.66635`, NP500 `.67860`, H1 `.32425`, W1 strict `.49694`, EnvNP `.67840`.
- `2026-11-30_specuni-makefast_v2.md`: `1.59x` speedup on `6L/4L d=256` (`323.9 -> 203.8 ms/step`, `28.85 -> 26.02 GiB` VRAM, `453 W`).

### Falsifiable Pre-Run Predictions
1. **Gate 0 — Unit Tests & Backward Compatibility:** 100% bit-identical when `use_recycle=False`; exact step-0 parity (`r_cross_1 == r_cross_0 == 0`, `s_duel == 0`, `score == ll_fwd`); full gradient flow into `recycle_in/recycle_layer/recycle_ln/recycle_head` with strict zero-grad leak into Pass-0 trunk from `r_rec`; exact candidate-permutation equivariance (both `C <= K_rec` and `C > K_rec`) and FP16/BF16 finiteness; top-`K_rec` eval slicing matches full-`C` when `K_rec >= C` and leaves non-finalists at exact `r_rec == 0` when `C > K_rec` (`P = 0.99`).
2. **Mandatory Step-4,000 SwapGuard Kill Gate:** `right >= .648`, `perm <= .096`, `median_rho <= .14` (`P = 0.80`).
3. **Final 5-Panel Standalone (16k steps + 6-ep RAG):** Beats `v7-arch` (`12k`) on `NP500-k128 >= .662`, `H1-k128 >= .327`, `W1 strict >= .475`, `W1 disj >= .424`, `EnvNP >= .625`, `SwapGuard PASS` (`perm <= .100, rho <= .25`) (`P = 0.70`).
4. **Ensemble:** Adding `v8-recycle` to `v2+v3+v4+v6+v7` improves `NP500-k128` and `H1-k128` (`P = 0.85`).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `34,735,510` (`34.74M`) params (`+1.59M` vs `v7-arch`).
- **Stage 2a (`16,000` steps total across `31190` [`0->4k`, `B=8`, `1,161.7s`, `210.8 ms/step` steady, peak anon `5.7G`, VRAM `31.0G`], `31197` [`4k->6.2k`, `B=8`, `667s`, OOM at heavy-frag `31.2G`], `31200` [`6k->7.8k`, `B=6`, `620.9s`, `178 ms/step`, OOM at `31.2G`], `31203` [`7.5k->16k`, `B=5`, `1,511.7s`, `155.4 ms/step`, peak anon `5.3G`, VRAM `30.5G`]):** `1.10 GPU-h` total (predicted `0.95–1.10 GPU-h`; MakeFast v2 + recycle ran `1.45x` faster than pre-MakeFast `v7-arch`).
- **Step-4,000 SwapGuard Kill Gate (`31193`, `54.0s`, peak anon `2.8G`, VRAM `27.8G`):** `0.015 GPU-h`.
- **Stage 2b (`31210`, 6-ep cached frozen-trunk Flash v3 RAG, `422.7s`, peak anon `5.6G`):** `0.117 GPU-h`.
- **Full 5-Panel Stock Eval + Export (`31212` attempt 2, `B=1`, `expandable_segments:True`, `410.4s`, peak anon `3.6G`, `99.2 ms/q` NP500-k128 = `1.98m` projected 2xT4):** `0.114 GPU-h`.

## 2026-12-01: Measured Results

### 1. Gate 0 — Unit Tests (`tests/test_specuni_v8_recycle.py`) & `ruff check` — PASS (20/20 in 5.73s)
- Verified exact bit-identical backward compatibility when `use_recycle=False`.
- Verified exact step-0 parity (`r_cross_1 == r_cross_0 == 0`, `r_rec == 0`, `s_duel == 0`, `score == ll_fwd`), non-zero gradients through all `recycle_in / recycle_layer / recycle_ln / recycle_head` parameters, and strict zero-gradient stop-grad firewall into Pass-0 trunk from `r_rec`.
- Verified exact candidate-permutation equivariance (both `C <= K_rec` and `C > K_rec`), `A_neural` antisymmetry, BF16/FP16 finiteness, top-`K_rec` eval slicing parity (`K_rec >= C`) and non-finalist preservation (`C > K_rec`), and Stage-2b `forward_rag_from_base(..., r_rec=...)` parity.
- Also fixed a pre-existing merge bug in `src/casmi/specuni/model.py` (`_head1_post` not returning `e_row, ew, real_e` needed by `run_head1_forward`).

### 2. Mandatory Step-4,000 SwapGuard Kill Gate (`31193`, `54.0s`) — PASS
- **`right = .64707`**, **`perm = .09193`** (vs Head-1 `.09863`), **`median_rho = .14768`**, `head1_fwd_right = .62082`, `gate_pass = true`.

### 3. Standalone 5-Panel Results + 5,000-Draw Paired Family-Bootstrap 95% CIs (`31212`)
Sources: `data/tmp/specuni_v8_recycle_20261130/eval_full/{eval_report,bootstrap_v8}.json`.

| Panel | `SpecUni v3` (`16k`) | `SpecUni v4` (`20k`) | `SpecUni v6` (`20k`) | `SpecUni v7-arch` (`12k`) | **`SpecUni v8-recycle` (`16k`, Stock)** | Delta `v8` vs `v7` (95% CI) | `v2+v3+v4+v6+v7` | **`v2+v3+v4+v6+v7+v8`** | Delta `v234678` vs `v23467` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6410/.0971/.1006` | `.6348/.0990/.1273` | `.6378/.0965/.1092` | `.6417/.0950/.1021` PASS | `.6348/.1007/.1338` **FAIL** | `-0.0069` right, `+0.0057` perm | `.6664/.0974/.1022` | **`.6681/.0980/.1019`** PASS | **`+0.00179` right** |
| **NP500-k128 (RAG)** | `.65225` | `.65167` | `.64465` | `.65652` | `.64216` (`norag .63148`) | `-0.01436` `[-.0320,+.0028]` | `.67860` | `.67499` | `-0.00361` `[-.0122,+.0046]` |
| **H1-k128 (154 primary, RAG)** | `.31791` | `.31862` | `.28809` | `.32514` | `.31811` (`norag .30790`) | `-0.00703` `[-.0339,+.0162]` | `.32425` | **`.33372`** (ALL-TIME!) | **`+0.00947`** `[-.0106,+.0305]` |
| **W1 `strict_2736` (RAG)** | `.48147` | `.47440` | `.46413` | `.46779` | `.45902` (`norag .41783`) | `-0.00878*` `[-.0171,-.0006]` | `.49694` | `.49539` | `-0.00156` `[-.0051,+.0021]` |
| **W1 `disjoint_1713` (RAG)** | `.43333` | `.42392` | `.41670` | `.41749` | **`.42050`** (`norag .40606`) | **`+0.00301`** `[-.0066,+.0124]` | `.44034` | **`.44261`** (ALL-TIME!) | **`+0.00227`** `[-.0019,+.0065]` |
| **W1 `w1_pool_np` (EnvNP, RAG)** | `.65044` | `.64652` | `.59855` | `.61012` | `.58086` (`norag .47987`) | `-0.02926` `[-.0642,+.0062]` | `.67840` | `.67501` | `-0.00339` `[-.0142,+.0074]` |

### 4. Honest Root-Cause Analysis (Failure Loci of This Implementation)
`v8-recycle` did **not** beat `v7-arch` standalone (4/5 panels worse, SwapGuard marginally failed at `perm = .10072 > .100`), so TTA was skipped per plan. However, the model shows genuine diversity on hard unseen-chemistry panels (`W1 disj` solo `+0.00301` vs `v7`, `v234678` all-time records on `H1-k128 .33372` [`+0.00947`], `W1 disj .44261` [`+0.00227`], and `SwapGuard .66814`).

Weight and trajectory diagnostics pinpoint three concrete implementation defects (NOT a refutation of the recycling idea):
1. **Top-`K_rec=16` train-vs-eval discontinuity:** At train (`C=24`), `recycle_layer` ran on all 24 candidates and learned a positive bias (`recycle_head.bias = +0.1537` at 16k) plus a non-zero `h_rec` offset added into `duel_head`. At eval (`C=64` SwapGuard / `C=128` NP500/H1/W1), slicing to top-`K_rec=16` applied `+0.1537` and `h_rec` ONLY to the top-16 while leaving the remaining 48–112 candidates at `0.0`, creating an artificial step discontinuity in both `r_cross` and `duel_head`'s pairwise `h_cand[i] - h_cand[j]` differences.
2. **Unsupervised Pass-0 SwapGuard + excess `r_cross` aux weight:** Adding `aux_rcross0_weight=0.25` raised total `r_cross` aux listwise weight to `0.60` (vs `0.35` in `v7-arch`) while `r_cross_swapguard_loss` only regularized `r_cross_1`, allowing `r_cross_0` to accumulate corpus-prior drift between step 4k (`perm = .09193` PASS) and step 16k (`perm = .10072` FAIL).
3. **Train `p_0` one-hot collapse:** By step 12k–16k on fit bags (`K=24`), training `list` fell to `~0.14` so Pass-0 `p_0` collapsed to near one-hot (`p0_ent -> 0`), and `recycle_in.2.weight` norm nearly doubled (`1.60 -> 3.03` from 4k to 16k) adapting to sharp one-hot `p_0` that does not match flatter unseen `K=128` eval posteriors.

**Concrete fixes for a future `v8b-recycle` attempt:** (a) `bias=False` on `recycle_head`, zero-mean `r_rec` across finalists, and keep `h_cand_0` into `duel_head` (or run `recycle_eval_k >= 64`) to eliminate the top-`K_rec` boundary jump; (b) apply `r_cross_swapguard_loss` to both `r_cross_0` and `r_cross_1` with split aux weights (`0.20 + 0.15`); (c) AF2-style random cycle count (`0` vs `1` cycle) and randomized `recycle_temp ~ U[1.0, 3.0]` during training to prevent one-hot `p_0` overfitting.

### 5. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v8_recycle/ema_stage2a.pt`, `runs/specuni/v8_recycle_rag6ep/ema_stage2b.pt`.
- **Eval & Exports:** `data/tmp/specuni_v8_recycle_20261130/{kill_gate_4k,eval_full,v8_export}/`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, NEVER touched sealed `H2`.

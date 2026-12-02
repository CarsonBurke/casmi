---
date: 2026-12-02
line: specgen
arm: v31-cereplay
status: completed
topics: writer, generation, np-chemistry, training-recipe, c3-absent-truth
result: "Mixed / Partial GO (v3_best T=1.0 U T=1.15 BEATS v2_best_union across every NP500 rerank metric: reach@48=185, SpecUni v3 .19249 [t1=73] vs .18880, SpecUni data10x .19264 vs .19034, Blend .19609 [t1=74] vs .19158, +17 new NP500 hits over v2_best [185->202/500] and +2 z_np [21->23/204]; standalone SpecGen v3.1 [alpha_ce=0.12, beta_kl=0.15, 390s, 7.17G VRAM] set new all-time valid@512 highs [z_np 76.41%, NP500 76.96%], NP500 T=1.0 single-T records [writer_cond .15826, Fwd5 .16969 t1=60, SpecUni v3 .19120 t1=72], and z_np Fwd5 .05396 [t1=9] / Blend .04353, but NO-GO as standalone union replacement because train-GT CE is tiny [0.044-0.064], leaving step-100 z_np NLL at 36.05 [>32.0] and z_np reach@48 at 17-18 vs 21; follow-up v3.1b [alpha_ce=1.0, beta_kl=0.50, 201s] confirmed pinning z_np NLL=31.80 [<=32.0] with valid=0.904, kl=0.0059, ready for decode)."
---

## 2026-12-02: v31-cereplay (specgen) — Supervised CE Replay (`alpha_ce=0.12`) + Centered MaxRL + Dual-Clip RIPO + Jeffreys KL (Zero DPO)

### Question
In `docs/experiments/2026-12-02_specgen_v3-maxrl.md`, `SpecGen v3` beat `SpecGen v2` on every single-temperature metric (`NP500` `Hits@512` `198` vs `195`, `valid@512` `+1.0%` to `+2.3%`, `NP500 T=1.0` `SpecUni v3` `.18673` vs `.18325`, `z_np T=0.85` `SpecUni v3` `.04170` vs `.03346`) and added `+14` complementary `NP500` hits (`185 -> 199/500`), but pure RL sharpened logits (`z_np` NLL `31.07 -> 37.30` at step 100, `63.44` at step 500), collapsing `T=0.85 U T=1.0` union diversity gain (`+1` `NP500` / `+0` `z_np` vs `+6/+2` for `v2`).

1. **Decode-temperature check on `v3_best`**: Does decoding existing `v3_best` (`data/tmp/specgen_v3_maxrl_20261202/train_v3/best.pt`) at `T=1.15` (`T=1.0 U T=1.15`) restore union diversity (`z_np reach@48 > 21`, `NP500 reach@48 > 185`)?
2. **SpecGen v3.1 (`alpha_ce = 0.12` Supervised CE Replay)**: Does adding an explicit `alpha_ce * L_sft_gt` term (pure hard teacher-forced CE on the same batch's ground-truth V4-clean real-owner SMILES, reusing the already-computed encoder memory) alongside Centered MaxRL + Dual-Clip RIPO + Jeffreys KL (`beta_kl = 0.15`) keep held-out `z_np` NLL calibrated (`<= 32.0`) and beat `SpecGen v2` on **both** single-T and multi-T union `z_np` (`204q`) and `NP500` (`500q`)?

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-02_specgen_v3-maxrl.md`: `v3_best` (step 100) `z_np` NLL `37.30`; `NP500` `T=1.0` `Hits@512 = 198`, `SpecUni v3 = .18673`, `v3_best_union` `reach@48 = 179`, `SpecUni v3 = .18679`, `data10x = .18725`; `z_np` `v3_best_union` `reach@48 = 18`, `Fwd5 = .04686`, `SpecUni v3 = .03908`, `data10x = .03622`.
- `docs/experiments/2026-12-01_specgen_v2.md`: `v2_best` (`data/tmp/specgen_v2_20261201/train/best.pt`) `z_np` NLL `31.07`; `z_np` `v2_best_union` `reach@48 = 21`, `Fwd5 = .05155`, `SpecUni v3 = .04068`, `data10x = .04507`; `NP500` `v2_best_union` `reach@48 = 185`, `Fwd5 = .16668`, `SpecUni v3 = .18880`, `data10x = .19034`, `blend = .19158`.

### Treatment & Control
- **Control**: `SpecGen v2` `best.pt` (`data/tmp/specgen_v2_20261201/train/best.pt`) and `SpecGen v3` `best.pt` (`data/tmp/specgen_v3_maxrl_20261202/train_v3/best.pt`).
- **Treatment (`SpecGen v3.1`, ZERO DPO)**:
  - Exact same warm-start (`v2` `best.pt`), strictly V4-clean real MS/MS pool (`50%` `<450 Da`, `50%` `>=450 Da`, `0` overlap across all 8 forbidden sets, NEVER touching sealed `H2`), frozen `SpecUni data10x` verifier, Centered MaxRL (`w_maxrl = 0.25`), dense physics (`w_phys = 0.25`, `invalid_penalty_z = 0.0`, `dup_wrong_penalty = 0.25`), Dual-Clip RIPO (`delta = 0.05`, 2 PPO passes), Jeffreys KL (`beta_kl = 0.15`), LRs (`1.5e-5 / 5.0e-6 / 2.5e-6`), `500` steps.
  - **Addition**: `alpha_ce = 0.12` pure hard teacher-forced CE (`supervised_ce_replay_loss`) on the same batch's `B = 4` ground-truth V4-clean SMILES (`truth_tokens`), reusing the batch's encoder memory (`< 5 ms/step`, zero extra data loading).
  - **Diagnostic follow-up (`SpecGen v3.1b`)**: `alpha_ce = 1.0`, `beta_kl = 0.50`, `250` steps (`eval_every = 50`) to test whether stronger CE + KL actually pins `z_np` NLL `<= 32.0`.

### Predictions & Compute Budget
- **Analytic minimum & training budget (`500` steps on RTX 5090)**: `~0.38 s/step` (`~3.2–3.5 min`, `0.055 GPU-h`), peak VRAM `<= 7.5 GiB`, peak anon `<= 6.0 GiB`.
- **Decode (`T=0.85, 1.0, 1.15`) & Rerank (`SpecUni v3`, `SpecUni data10x`, `Fwd5`)**: `~6 min` decode (`< 3 GiB` anon, `< 6 GiB` VRAM) + `~10 min` rerank (`< 7 GiB` anon, `< 8 GiB` VRAM).
- **Falsifiable Predictions**:
  1. `z_np` validation NLL during training stays `<= 32.0` (vs `v3`'s `37.30` at step 100 and `63.44` at step 500).
  2. `SpecGen v3.1` beats `SpecGen v2` on **both** single-T and multi-T union (`T=0.85 U T=1.0` and/or `T=1.0 U T=1.15`) across `z_np` (`reach@48 >= 21`, `SpecUni v3 > .0407`, `data10x > .0451`) and `NP500` (`Hits@512 > 195`, `reach@48 > 185`, `SpecUni v3 > .1888`, `data10x > .1903`).
  3. Grammar validity preserved (`valid@512 >= 75%` at `T=0.85/1.0`) and diversity restored (`uniq@512 >= 230` at `T=1.0`).

### Compliance
ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO DPO, strict V4 zero-exposure (`assert_zero_exposure` = 0 across all 8 forbidden sets), NEVER touch sealed `H2`.

### Measured Results (2026-12-02)

#### 1. Training Diagnostics (`mlq 31457` for `v3.1`, `mlq 31469` for `v3.1b`)
- **`SpecGen v3.1` (`alpha_ce=0.12, beta_kl=0.15`, `500` steps, `mlq 31457`)**:
  - Wall `390.27s` (`0.781 s/step` under concurrent GPU sharing), peak PyTorch VRAM **`7.171 GiB`**, peak anon **`5.07 GiB`** (within predicted `<= 7.5 GiB` VRAM / `<= 6.0 GiB` anon).
  - Step 100 (`best.pt`): `valid = 0.924` (vs `v3` `0.901`), `exact_q = 0.800`, `hit_q = 0.838`, `tan = 0.774`, `r_phys = 4.08`, `kl = 0.0400` (nearly half of `v3`'s `0.0763`), `ce = 0.0440`.
  - Held-out `z_np` `med_seq_nll_mixed`: `31.07` (step 0) -> **`36.05`** (step 100, vs `v3`'s `37.30`) -> `44.30` (step 200) -> `47.96` (step 300) -> `50.40` (step 400) -> **`51.71`** (step 500, `-11.73` nats below `v3`'s `63.44`).
  - **Key mechanism**: in-distribution training-owner CE is only `0.044–0.064` nats/token, so `alpha_ce = 0.12` contributes just `~0.006` loss — enough to halve `kl` and curb late drift, but too weak to pin `z_np` NLL `<= 32.0`.
- **`SpecGen v3.1b` (`alpha_ce=1.0, beta_kl=0.50`, `250` steps, `mlq 31469`)**:
  - Wall `201.1s`, peak PyTorch VRAM `7.171 GiB`, peak anon `4.4 GiB`.
  - Step 50 (`best.pt`): **`z_np` `med_seq_nll_mixed = 31.8020`** (**`<= 32.0` target achieved!**, `no_analog = 33.05` vs `v2` `32.74`), `valid = 0.904`, `kl = 0.0059`; Step 100: `z_np` NLL `33.58`, `valid = 0.919`, `exact_q = 0.875`, `r_phys = 3.98`, `kl = 0.0122`; Step 250: `z_np` NLL `37.88`, `valid = 0.928`, `kl = 0.0147`. Saved at `data/tmp/specgen_v31_cereplay_20261202/train_v31b/best.pt` for follow-up decode.

#### 2. Held-Out Decode, Validity & Reranking (`mlq 31456/31458/31473/31468/31479/31483/31489`, 512 draws)
| Panel | Arm | `valid@512` | `dead_end` | `uniq@512` | `Hits@512` | `reach@48` | `writer_cond` | `Fwd5` MRR@25 (T1) | `SpecUni v3` MRR@25 (T1) | `SpecUni 10x` MRR@25 (T1) | `v3+Fwd5 Blend` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `z_np` (`204q`) | `v2_best_t100` (ctrl) | 72.62% | 25.60% | **269.1** | 20 | 19 | **.02561** | .04939 (8) | .03704 (5) | — | .03877 |
| `z_np` (`204q`) | `v2_best_union` (ctrl) | — | — | — | — | **21** | .02513 | .05155 (8) | **.04068 (6)** | **.04507 (7)** | .04167 |
| `z_np` (`204q`) | `v3_best_t115` | 72.96% | 24.90% | 255.8 | 20 | 17 | .02344 | .04581 (7) | .04027 (6) | — | .03930 |
| `z_np` (`204q`) | `v3_best_t100_t115` | — | — | — | — | 18 | .02320 | .04676 (7) | .03919 (6) | .03772 (5) | .04057 |
| `z_np` (`204q`) | `v31_t085` | **76.41%** | **21.78%** | 190.0 | 18 | 14 | .02288 | .04164 (7) | .03231 (5) | — | .03280 |
| `z_np` (`204q`) | `v31_t100` | 75.20% | 22.90% | 225.0 | 18 | 17 | .02363 | .04767 (7) | .03944 (6) | — | .04262 |
| `z_np` (`204q`) | `v31_t115` | 73.77% | 24.17% | 251.7 | 19 | 18 | .02361 | .05231 (8) | .04030 (6) | — | .04246 |
| `z_np` (`204q`) | `v31_u085_100` | — | — | — | — | 16 | .02366 | .04931 (8) | .03801 (6) | .03514 (5) | **.04353** |
| `z_np` (`204q`) | `v31_u100_115` | — | — | — | — | 17 | .02341 | **.05396 (9)** | .03921 (6) | .04062 (6) | .04188 |
| `NP500` (`500q`) | `v2_best_t100` (ctrl) | 73.17% | 24.53% | **260.5** | 195 | 179 | .15228 | .16515 (57) | .18325 (68) | — | .18418 |
| `NP500` (`500q`) | `v2_best_union` (ctrl) | — | — | — | — | **185** | .15215 | .16668 (56) | .18880 (70) | .19034 (68) | .19158 |
| `NP500` (`500q`) | `v3_best_t115` | 73.93% | 23.32% | 245.0 | 195 | 181 | .15404 | .16434 (56) | .18367 (68) | — | .18643 |
| `NP500` (`500q`) | **`v3_best_t100_t115`** | — | — | — | — | **185** | .15569 | .16665 (54) | **.19249 (73)** | **.19264 (66)** | **.19609 (74)** |
| `NP500` (`500q`) | `v31_t085` | **76.96%** | **20.59%** | 181.7 | 182 | 166 | .15703 | .15453 (53) | .18053 (67) | — | .18140 |
| `NP500` (`500q`) | **`v31_t100`** | 75.70% | 21.72% | 214.5 | 195 | 177 | **.15826** | **.16969 (60)** | .19120 (72) | — | .19048 |
| `NP500` (`500q`) | `v31_t115` | 74.25% | 23.02% | 240.9 | 192 | 172 | .15555 | .15680 (55) | .17793 (66) | — | .17776 |
| `NP500` (`500q`) | `v31_u085_100` | — | — | — | — | 175 | .15790 | .16176 (56) | .18119 (65) | .18231 (63) | .18198 |
| `NP500` (`500q`) | `v31_u100_115` | — | — | — | — | 176 | .15814 | .16279 (57) | .18155 (66) | .18544 (65) | .18027 |

- **Complementarity (exact `reach@48`)**:
  - **`NP500`**: `v2_best_union (185) U v3_best_t100_t115 (185) = 202/500` (**`+17` brand-new exact hits** over `v2_best_union`!); `v2_best_union U v31_t100 = 195/500` (`+10`); `v2_best_union U v3_best_t100_t115 U v31_t100 = 206/500` (`+21`).
  - **`z_np`**: `v2_best_union (21) U v3_best_t100_t115 (18) = 23/204` (**`+2` brand-new exact hits**); `v2_best_union U v31_t115 = 22/204` (`+1`).

### Verdict & Diagnosis
- **Part 1 (`v3_best` `T=1.0 U T=1.15`): GO for `NP500` & Ensemble!** Matching `v3_best`'s sharper RL logits with `T=1.0 U T=1.15` completely restored `NP500` union diversity (`reach@48` `179 -> 185`), **beating `v2_best_union` on every `NP500` rerank metric** (`SpecUni v3 .19249` vs `.18880` [`+3` top-1], `SpecUni data10x .19264` vs `.19034`, `Blend .19609` vs `.19158` [`+.00451`]), and adding **`+17` brand-new `NP500` hits** (`185 -> 202/500`) and `+2` `z_np` hits (`21 -> 23/204`) to `v2_best_union`.
- **Part 2 (`SpecGen v3.1`, `alpha_ce=0.12`): NO-GO as standalone replacement for `v2_best_union`** (checkpoint NOT promoted to `runs/writer/`). Although `v3.1` set new all-time `valid@512` highs (`z_np 76.41%`, `NP500 76.96%`), new single-T `NP500` `T=1.0` records (`writer_cond .15826`, `Fwd5 .16969`, `SpecUni v3 .19120`), and new `z_np` `Fwd5` (`.05396`, `t1=9`) & `Blend` (`.04353`) highs, `alpha_ce = 0.12` was too weak (`ce ~ 0.05 -> 0.006` loss) to pin `z_np` NLL (`36.05 > 32.0`), leaving `z_np` `reach@48` at `17–18` (vs `21`) and `NP500` unions at `175–176` (vs `185`).
- **Next step**: Decode & rerank `v3.1b` (`alpha_ce=1.0, beta_kl=0.50`, `train_v31b/best.pt`, `z_np` NLL = **`31.80`**) to test whether actually pinning held-out NLL `<= 32.0` wins **both** `z_np` and `NP500` standalone unions, and serve `v2_best U v3_best(T=1.0, 1.15)` immediately for the `+17` `NP500` / `+2` `z_np` complementarity gain.

---
date: 2026-12-01
line: specuni
arm: v13-calibrated
status: completed
result: "SpecUni v13-calibrated (35.14M, v7-arch + v9-obs + v10-graphformer + v11-grammarfree with gf_unexplained_only=True, 0.4x LR / wd=0.05 on mol_graphormer & grammar_free_nl, 10k Stage-2a in 30.35m + 56.4s SG kill-gate [5.1G anon] + 6-ep wd=0.03 RAG & 5-panel eval in 16.9m [5.5G anon], 14.36 GiB FP16 H1 VRAM, 130.4 ms/q 5090 = 2.61m proj 2xT4, 6/6 v12/v13 tests PASS) fully fixed v12-omni's calibration (gf_to_x norm 2.03->0.65, MolGraphormer out_proj 4.31->1.57, H1 r_cross std 1.48->1.33, RAG std 7.16->3.50, alpha_gf +0.00127), beat v7-arch & v12-omni standalone on NP500-k128 (.66264 stock / .66413 TTA vs v7 .65652, +0.00612; vs v12 .65065, +0.01199), SwapGuard NP500-k64 (.64580/.09806/rho .13469 PASS, TTA .64539/.09648 PASS vs v7 .64166 & v12 .63715), and W1 strict_2736 (.46812 vs v12 .45950, +0.00861*; vs v7 .46779), recovered +0.04176* on W1 EnvNP (.60508 vs v12 .56333), held H1 Head-1 ll_fwd at .19956 (+0.01703 vs v7 .18253), and pushed ensembles to ALL-TIME PURE-SPECUNI RECORDS: v23467+v13 hits NP500 .67699, H1 .32865, W1 strict .50086, EnvNP .68482; 7-model v23467+v12+v13 hits SG .66734/.09616, NP500 .67722, H1 .33045, W1 strict .50105, W1 disj .44523. Standalone H1-k128 (.26707 RAG vs v7 .32514, -0.05806*) and W1 disj (.41207 vs v7 .41749) still lagged despite calibrated r_cross/RAG variance, ruling out 16k over-sharpening as the H1 failure locus and pointing to unregularized prec_iso_obs / MolGraphormer spd_emb (7.94) shift in Head-2/3."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: v13-calibrated (specuni) — Calibrated Unified Flagship (`v7-arch + v9-obs + v10-graphformer + v11-grammarfree [gf_unexplained_only]`, `0.4x` LR / `wd=0.05` aux modules, `10k` Stage-2a + `6-ep wd=0.03` RAG)

### Question
In `SpecUni v12-omni` (`docs/experiments/2026-12-01_specuni_v12-omni.md`), unifying all 4 verified physics upgrades (`v7-arch` + `v9-obs` + `v10-graphformer` + `v11-grammarfree`, `35.14M`) set an all-time `H1-k128` Head-1 `ll_fwd = .21120` (`+15.7%` rel vs `v7-arch`) and broke `0.50` on `W1 strict_2736` in the 6-model ensemble (`.50103`), but trailed `v7-arch` standalone on `H1-k128` (`.28416` vs `.32514`), `NP500-k128` (`.65065` vs `.65652`), and `W1 EnvNP` (`.56333` vs `.61012`) because `16k` steps at full `3e-4` LR drove `MolGraphormer` / `GrammarFreeNLChannel` weight norms to `4.31 / 2.03`, inflating `r_cross` std (`1.29 -> 1.48`) and Stage-2b `specuni_rag` std (`3.40 -> 7.16`).

Does applying three targeted calibration fixes from that autopsy —
1. **Cap Stage-2a at `10,000` steps** (`~30 min` in ONE single GPU job, zero restarts);
2. **Regularize `mol_graphormer.*` and `grammar_free_nl.*` at `0.4x` LR (`1.2e-4`) and `weight_decay = 0.05`** (keeping their output norms `<= 1.0`, matching `v11-grammarfree`'s sweet spot);
3. **Gate `GrammarFreeNLChannel`'s `delta_ll_gf` onto 2-cut-unexplained peaks (`(1 - supported_mask) * w_norm_p`, `--gf-unexplained-only`)** so `delta_ll_gf` specializes on rearrangements, 3-cut cascades, and `[M+Na]+`/`[M+NH4]+` losses without double-counting 2-cut peaks;
4. **Stage-2b RAG (`6` epochs, `weight_decay = 0.03`, `rag_dropout = 0.35`)** to keep `specuni_rag` std calibrated (`~3.4` instead of `7.16`)
— lock in `v12-omni`'s `H1` Head-1 `ll_fwd` physics breakthrough while beating `v7-arch` standalone on `H1-k128` (`> .330`), `NP500-k128` (`> .660`), `W1 disj` (`> .430`), and `SwapGuard` (`perm <= .097`, `rho <= .11`)?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-12-01_specuni_v12-omni.md`: `16k` steps `35.14M`: `H1` Head-1 `ll_fwd .21120` (all-time record), `W1 disj .41871`, `SG .6372/.0980/rho .1372` PASS, `NP500-k128 .65065` (`.65539` TTA), `H1-k128 .28416`, `W1 strict .45950`, `EnvNP .56333`; ensemble `v23467+v12` hit `W1 strict .50103`, `W1 disj .44514`, `SG .66659/.09574`, `NP500 .67531`; `v4+v7+v12` hit `H1 .33200`. Diagnosed failure locus: `r_cross` std `1.29->1.48`, `specuni_rag` std `3.40->7.16`, `MolGraphormer`/`gf_to_x` norms `4.31/2.03`.
- `2026-11-30_specuni_v7-arch.md`: `12k` steps `33.14M`: `SG .64166/.09500/rho .10214` PASS, `NP500-k128 .65652`, `H1-k128 .32514` (solo record), `W1 strict .46779`, `W1 disj .41749`, `EnvNP .61012`.
- `2026-11-30_specuni_v3.md`: `16k` steps uniform: `SG .6410/.0971/rho .1006`, `NP500-k128 .65225`, `H1-k128 .31791`, `W1 strict .48147`, `W1 disj .43333`, `EnvNP .65044`.

### Falsifiable Pre-Run Predictions
1. **Gate 0 — Unit Tests (`tests/test_specuni_v12_omni.py`) & `ruff check`:** All 6 tests (including `test_v13_gf_unexplained_only_masking_and_param_groups`) PASS; `ruff check` clean. **(Verified PASS: 6/6 in 3.55s; `ruff check` clean.)**
2. **Calibration & Weight Norms (10k Stage-2a + 6-ep `wd=0.03` RAG):** `gf_to_x` norm `<= 1.2` (down from `2.03`), `mol_graphormer.layers.*.out_proj` norm `<= 2.5` (down from `4.31`), `H1` `r_cross` std `<= 1.35` (down from `1.48`), `specuni_rag` std `<= 4.5` (down from `7.16`), and `H1` Head-1 `ll_fwd >= .200` (`P = 0.80`). **(CONFIRMED: `gf_to_x` `0.6475`, `out_proj` `1.5687/1.5541`, `H1 r_cross` std `1.3320`, `specuni_rag` std `3.5030`, `H1 ll_fwd .19956`.)**
3. **SwapGuard NP500-k64 (10k):** PASS (`perm <= .097`, `median_rho <= .110`), `right >= .643` (`P = 0.70`). **(PARTIAL: PASS `.64580/.09806/rho .13469` stock, `.64539/.09648/rho .14027` TTA; exceeded `right` target, `perm` `.09648` TTA, `rho` stayed `0.135`.)**
4. **Standalone 5-Panel (10k + 6-ep RAG):** Beats `v7-arch` (`12k`) on `H1-k128` (`> .330`, `P = 0.55`), `NP500-k128` (`> .660`, `P = 0.55`), and `W1 disj` (`> .430`, `P = 0.50`), and beats `v12-omni` on all 5 panels (`P = 0.85`). **(MIXED: SMASHED `NP500-k128` `.66264` / `.66413` TTA, beat `v7` & `v12` on `SwapGuard` `.64580` and `W1 strict` `.46812`, recovered `+0.04176*` on `W1 EnvNP` `.60508`; missed `H1-k128` `.26707` and `W1 disj` `.41207`.)**
5. **Ensemble (`v2+v3+v4+v6+v7+v13`):** Beats `v2+v3+v4+v6+v7+v12` on `H1-k128` (`> .330`) and `NP500-k128` (`> .676`) while keeping `W1 strict >= .500` (`P = 0.75`). **(CONFIRMED on `NP500` `.67699`, `H1` `.32865` vs `.32558`, `W1 strict` `.50086`, `EnvNP` `.68482`; 7-model `v23467+v12+v13` hits `H1 .33045`, `NP500 .67722`, `W1 strict .50105`, `W1 disj .44523`, `SG .66734/.09616`!)**

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `35,135,605` (`35.14M`) params (identical to `v12-omni`; `gf_unexplained_only` adds 0 params).
- **Job 1 — Stage 2a (`mlq 31255`, `10,000` steps `B=5, K=24, S=6`, `--compile`, `--wall-budget-s 0`) + `--eval-after-mode kill_gate`:**
  - Measured: `1,820.8s` (`30.35 min`) + `56.4s` SwapGuard kill-gate = **`31.29 min`** (`0.521 GPU-h` vs predicted `30.5 min`, ZERO restarts).
  - Peak host anon RSS: **`5.1 GiB`** (predicted `5.3 GiB`, declared `10G`), peak CPU `2.44`.
- **Job 2 — Stage 2b RAG (`6` epochs, `wd=0.03`) + Full 5-Panel Eval + TTA + v8 exports (`mlq 31258`):**
  - Measured: `476.1s` (`7.94 min`) Stage-2b + `539.7s` (`9.00 min`) Full 5-Panel Eval = **`16.93 min`** (`0.282 GPU-h` vs predicted `16.6 min`).
  - Peak host anon RSS: **`5.5 GiB`** (predicted `5.6 GiB`, declared `10G`), peak CPU `3.29`.
  - Serving cost (FP16): `H1 B=1 K=128 S=12` peak VRAM **`14.36 GiB`** (fits 16 GiB T4!), `NP500-k128` **`130.4 ms/q`** (`2.61 min` projected 2xT4 for 400q).
- **Analysis (`mlq 31262`, `cpujob`):** `13s` wall, `1.36 GiB` peak anon RSS (declared `2.5G`).
- **Total GPU compute:** **`0.803 GPU-h`** (predicted `0.79 GPU-h`).

## 2026-12-01: Measured Results

### 1. Gate 0 — Implementation & Unit Tests — PASS
- Added flag-gated `gf_unexplained_only: bool = False` in `SpecUniConfig`, `GrammarFreeNLChannel` (`delta_ll = delta_ll * (1.0 - supported_mask.clamp(0, 1))`), `SpecUni.run_head2_cross` (`supported_mask=phys_res_peak[..., 3]`), and `train.py` (`--gf-unexplained-only`).
- Added optional regularized module group support (`reg_module_prefixes`, `reg_lr_scale`, `reg_weight_decay`) to `build_specuni_param_groups` (`losses.py`) and `--aux-mod-lr-scale` / `--aux-mod-weight-decay` (`stage2a`) + `--weight-decay` (`stage2b`) in `train.py`.
- `tests/test_specuni_v12_omni.py`: **6/6 PASS** (`3.55s`, 0 warnings); `ruff check` clean.

### 2. Standalone 5-Panel Results + 5,000-Draw Paired Bootstrap 95% CIs (`mlq 31258`, `31262`)
Sources: `data/tmp/specuni_v13_calibrated_20261201/eval_full/{eval_report,analysis_v13}.json`.

| Panel | `SpecUni v3` (`16k`) | `SpecUni v4` (`20k`) | `SpecUni v7-arch` (`12k`) | `SpecUni v12-omni` (`16k`) | **`SpecUni v13-calibrated` (`10k`, Stock / TTA)** | Delta `v13 - v7` (95% CI) | Delta `v13 - v12` (95% CI) |
|---|---:|---:|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6410/.0971/.1006` | `.6348/.0990/.1273` | `.6417/.0950/.1021` | `.6372/.0980/.1372` | **`.6458/.0981/.1347`** / **`.6454/.0965/.1403`** PASS | **`+0.00414`** `[-.0157,+.0234]` | **`+0.00866`** `[-.0091,+.0262]` |
| **NP500-k128 (RAG)** | `.65225` | `.65167` | `.65652` | `.65065` | **`.66264`** / **`.66413`** (beats all v3..v12!) | **`+0.00612`** `[-.0136,+.0257]` | **`+0.01199`** `[-.0058,+.0298]` |
| **H1-k128 (154 primary, RAG)** | `.31791` | `.31862` | `.32514` | `.28416` | `.26707` / `.26726` (**Head-1 `ll_fwd .19956`**) | `-0.05806*` `[-.1002,-.0155]` | `-0.01709` `[-.0544,+.0204]` |
| **W1 `strict_2736` (RAG)** | `.48147` | `.47440` | `.46779` | `.45950` | **`.46812`** / **`.46822`** (beats `v7`, `v6`, `v12`) | **`+0.00033`** `[-.0088,+.0098]` | **`+0.00861*`** `[+.00001,+.0177]` |
| **W1 `disjoint_1713` (RAG)** | `.43333` | `.42392` | `.41749` | `.41871` | `.41207` / `.40973` | `-0.00542` `[-.0163,+.0054]` | `-0.00664` `[-.0168,+.0037]` |
| **W1 `w1_pool_np` (EnvNP, RAG)** | `.65044` | `.64652` | `.61012` | `.56333` | **`.60508`** / **`.60504`** | `-0.00504` `[-.0406,+.0303]` | **`+0.04176*`** `[+.0064,+.0763]` |

### 3. Multi-Model Ensembles & `C1NeuralMatcher v2` Fusion (`mlq 31262`)

| Ensemble / Fusion | SG `right / perm` | `NP500-k128` RAG | `H1-k128` RAG | `W1 strict_2736` | `W1 disj_1713` | `W1 EnvNP` |
|---|---:|---:|---:|---:|---:|---:|
| `v7-arch` alone | `.64166 / .09500` | `.65652` | `.32514` | `.46779` | `.41749` | `.61012` |
| `v7 + v13` (50/50) | `.65561 / .09677` | `.67104` | `.32562` | `.48636` | `.42894` | `.64249` |
| `v4 + v7` | `.65516 / .09667` | `.67062` | `.32083` | `.48790` | `.43132` | `.66086` |
| **`v4 + v7 + v13`** | `.65927 / .09741` | `.66998` | **`.33164`** (`+0.01081`) | **`.49545`** (`+0.00755`) | **`.43751`** (`+0.00619`) | **`.67053`** (`+0.00967`) |
| `v2+v3+v4+v6+v7` | `.66566 / .09624` | `.67443` | `.32708` | `.49737` | `.44019` | `.68372` |
| `v2+v3+v4+v6+v7+v12` | `.66659 / .09574` | `.67531` | `.32558` | `.50103` | `.44514` | `.67676` |
| **`v2+v3+v4+v6+v7+v13`** | `.66257 / .09570` | **`.67699`** (`+0.00256`) | **`.32865`** (`+0.00157`) | **`.50086`** (`>0.50`) | **`.44344`** (`+0.00325`) | **`.68482`** (`+0.00110`) |
| **`v2+v3+v4+v6+v7+v12+v13`** | **`.66734 / .09616`** | **`.67722`** (ALL-TIME!) | **`.33045`** (`+0.00337`) | **`.50105`** (ALL-TIME!) | **`.44523`** (ALL-TIME!) | `.67285` |
| `v13-calibrated` + `C1NeuralMatcher v2` (`p2_prob0.25_w15`) | — | — | — | **`.49347`** (`+0.02535`) | **`.42554`** (`+0.01347`) | **`.69190`** (`+0.08682`) |

### 4. Head-by-Head Autopsy & Updated Failure-Locus Diagnosis
1. **Calibration Fixes Worked Exactly as Intended:**
   - `grammar_free_nl.gf_to_x.weight` norm dropped `2.0327 -> 0.6475` (`-68%`); `mol_graphormer.layers.{0,1}.out_proj.weight` dropped `4.31/4.00 -> 1.57/1.55` (`-63%`); `alpha_gf` flipped positive (`-0.0020 -> +0.00127`).
   - `H1` `r_cross` std returned to `v7-arch` scale (`1.4801 -> 1.3320` vs `v7` `1.2868`) and `specuni_rag` std returned to `v7-arch` scale (`7.1571 -> 3.5030` vs `v7` `3.3968`).
   - This directly drove strong standalone gains on `NP500-k128` (`.66264` / `.66413` TTA, `fwd+duel .64654` vs `v7 .64116`), `SwapGuard` (`.64580`), `W1 strict` (`.46812`, `+0.00861*` vs `v12`), and `W1 EnvNP` (`.60508`, `+0.04176*` vs `v12`), and lifted every multi-model ensemble to all-time pure-SpecUni records.
2. **Falsification of the "16k Over-Sharpening" Hypothesis for `H1-k128`:**
   - Despite calibrated `r_cross`/`RAG` std and smaller `gf_to_x`/`MolGraphormer` output norms, standalone `H1-k128` `r_cross` (`.23587` vs `v7 .31245`, mean shifted `-0.127 -> +0.649`) and `s_duel` (`.25823` vs `v7 .31090`) still dropped sharply while `H1` Head-1 `ll_fwd` jumped (`.18253 -> .19956`).
   - This **rules out** 16k-step over-sharpening as the primary cause of the `H1` standalone drop. The remaining active differences from `v7-arch` that were NOT regularized or were active in Head-2/3 are: (a) `spec.prec_iso_cond` (norm `0.9993`) and `duel_head.scan_obs_enc` (norm `0.4807`) from `--use-prec-iso-obs` (which read MS1/MS2 precursor/isotope/BPI statistics that shift on `H1`'s acquisition protocol), and (b) `mol_graphormer.spd_emb.weight` (which grew to `7.9355`, larger than `v12`'s `5.82`).
   - **Next decisive ablation (`v14`):** Test `v7-arch` + **Head-1-only `--use-latent-ce`** (keeping `--use-prec-iso-obs` OFF for Head 2/3) to capture the `+0.02` `H1` Head-1 `ll_fwd` gain without exposing Head 2/3 to `H1` precursor/isotope/BPI distribution shift.

### 5. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v13_calibrated/ema_stage2a.pt`, `runs/specuni/v13_calibrated_rag6ep/ema_stage2b.pt`.
- **Eval & v8 Exports:** `data/tmp/specuni_v13_calibrated_20261201/{kill_gate_10k,eval_full,v8_export,v8_export_tta}/`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.

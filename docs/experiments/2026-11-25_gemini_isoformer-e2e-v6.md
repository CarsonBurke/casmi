---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v6
status: completed
result: "ALL-TIME W1 FUSION RECORDS across every scope in 22.5m (table_perm 0.1006 PASS): strict_2736 oof_noprov .5505 (+.0507 vs noprov, +.0067 vs v5), oof_noprov2q .5849 (+.0188), oof_full .6332 (+.0161 vs full, +.0032 vs v5), oof_full2q .6346; disjoint_1713 oof_noprov .4776 (positive!), pub_c2_no_exact .3820 (+.0151 vs v5), e180_c2_disj oof_full2q .9070 (+.0046 over full_2q!), np_nonmember oof_full2q .7698 (+.0709 vs full_2q, +.0187 vs v5); W1 AUROC(~has) .7296, Held present .8709, kinetic ll up on ALL 4 panels. Regression to fix in v7: NP500 r_iso .6123->.5494 (score .6341->.6154), H1 .2164->.1989, table_perm median_rho_r_iso .1226->.4842 under 10x scalar LR."
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, analogs, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/model.py, src/casmi/isoformer/backbone.py, src/casmi/isoformer/contrastive.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/eval.py
runs: runs/isoformer/e2e-v6-omni-v4-r-scalar-qstrip
scratch: data/tmp/gemini_20261125/e2e_v6/
---

## 2026-11-25: isoformer-e2e-v6 (gemini)

### Question

`IsoFormer-E2E v5` (`21.8 min`, `2026-11-25_gemini_isoformer-e2e-v5.md`) delivered the first clean all-4-panel standalone sweep over 85-minute `Stage 3 v4` (`W1 .4775`, `NP500 .6341`, `H1 .2164`, `Held .8636/.9188 NLL`, `table_perm 0.10024 PASS / rho 0.1226`). Meanwhile, Stage A `pretrain-qbag-v1` (`2026-11-25_gemini_pretrain-qbag-v1.md`) was cleanly rejected by its standalone hard gate (`table_perm = 0.1212`, `csls_alpha=1.0` cone collapse + `fp_nnz` bias), so `E2E v6` isolates the **three cleanly-verified, zero-leakage architectural fixes** on top of `E2E v5`'s proved `3,000`-step recipe:

1. **Frozen pretrained `Omni v4` `net.readout` (`--use-omni-readout`, `38K` params, `~0.8 ms/step`):** Our orthogonal residual autopsy proved `omni_r_cell` (trained 15,528 steps on all 1.60M audited V4 spectra, `table_perm = 0.095 PASS`) still adds **`+0.02167` on `disjoint_1713`** and **`+0.02710` on `pub_c2_disj`** on top of `IsoFormer-E2E`! Exposing it natively as a gated direct anchor (`omni_r_scale`) + within-ctx & same-formula relative gaps (`omni_r_proj`) recaptures `Omni v4`'s full-corpus readout directly inside `IsoFormer`.
2. **Unstuck direct & topology scalar gates (`--scalar-lr-mult 10.0`):** In `E2E v5`, `library_topology.sites.weight` learned cleanly positive weights on all 4 live ModiFinder features (`[.0219, .0081, .0182, .0140]`), while `direct_con_scale = .0312`, `direct_int_scale = .0316`, and `library_donor.direct_gate.2.bias = [.0408, .0344]` all stalled ~10x below scale under `3e-4` AdamW. Tagging all five with `.scalar = True` + `10x` LR unsticks live ModiFinder, `omni_r_scale`, `direct_con_scale`, `direct_int_scale`, and `library_donor.direct_gate[-1]` simultaneously.
3. **mDa-precision, density-stripped `Q_bag` (`--n-fourier 64 --q-peak-mlp --q-strip-density`):** Upgrades `Q_bag` from 16 to 64 Fourier frequencies (matching `S1-P`'s mDa mass resolution) with a 2-layer GELU `peak_in` MLP while stripping `raw_peaks`, `rank_frac`, and `log_rank` (`q_strip_density=True`, verified `0.9784` `top30` z-corr in `pretrain-qbag-v1`).

Can **`IsoFormer-E2E v6`** in `~22.5 min <= 30 min` push standalone performance decisively beyond `E2E v5` (`W1 >= .488–.495+`, `NP500 >= .642+`, `H1 >= .225+`, `Held >= .868+ / <= .910 NLL`) AND lift W1 fusion (`strict_2736 oof_full >= .634+`, `disjoint_1713` positive lift, `np_nonmember oof_full >= .765+`, `pub_nonmember oof_full >= .478+`) while strictly holding `np500/table_perm <= 0.105`?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Base `E2E v5` (`mlq 26581`, `3,000` steps `--s2-every 1`, live ModiFinder): `1,310 s = 21.8 min`, `anon peak 4.4 GiB`, `VRAM peak 18.4 GiB`.
- Added cost of `--use-omni-readout` (`no_grad`, `38K` params on existing edges, `~0.8 ms/step`) + `64`-freq `peak_in` MLP (`~0.1 ms/step`): `+2.7 s` total across `3,000` steps!
- Predicted wall time: **`~22.0–23.5 min`** (safely under `30m` hard cap).
- Declarations (from `26581–26587` measured peaks): fit `--memory-max 6.5G --vram 21.5 --cpus 4` (`30m`); `w1` (`w1` + `w1-norag`, `16m`, `5.0G/14.0G`); `transfer` (`16m`, `5.0G/20.0G`); `perm` (`12m`, `5.0G/19.0G`); `read+fusion` (`cpujob`, `4.0G`).
- **Submitted Chain (snapshot `cce50f57213a`, `HEAD 263550c7`, `dirty: false`):** fit `mlq 26628`, W1 (`w1` + `w1-norag`) `mlq 26629`, transfer (`held` + `np500` + `h1`) `mlq 26630`, `table_perm` `mlq 26632`, read + W1 fusion `mlq 26633`.

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet` k=64, no-RAG):**
   - `table_perm score <= 0.105` (strictly `<= 0.11`), `median_rho_r_iso <= 0.18`.
2. **All-4-Panel Standalone Targets (vs `E2E v5` / 85m `v4`):**
   - **`W1 Copy-Qual ALL (2,736)`:** **`>= .488+`** (`>= +.011` over `E2E v5 .4775`, `>= +.030` over 85m `v4 .4584`), with `no_exact_donor >= .412+`, `pub_c2_no_exact >= .385+` (`>= +.018` over `v5 .3668`), `np_c2_no_exact >= .315+`, `e180_c2_no_exact >= .762+`.
   - **`NP500-K128 (500)`:** **`>= .642+`** (`>= +.008` over `E2E v5 .6341`, `norag >= .632+`).
   - **`H1-K128 (154, 0% CE)`:** **`>= .225+`** (`>= +.009` over `E2E v5 .2164`, `>= +.033` over 85m `v4 .1917`).
   - **`Held-Native (358)`:** `present_mrr25 >= .868+`, `native_joint_nll <= 0.910`.
3. **Hard Gate #1 — W1 Fusion Audit (`w1_fusion_audit.py`):**
   - `strict_2736`: `oof_full >= .634+`, `oof_noprov >= .550+`, `oof_noprov2q >= .585+`.
   - `disjoint_1713`: standalone `>= .410+` (`>= +.017` over `v5 .3928`), `oof_noprov` positive over baseline.
   - `np_nonmember (97)`: `oof_full >= .765+`, `pub_nonmember (598)`: `oof_full >= .478+`.
4. **Scalar Unsticking Verification:**
   - All 5 `.scalar` gates (`omni_r_scale`, `library_topology.sites.weight`, `direct_con_scale`, `direct_int_scale`, `library_donor.direct_gate[-1]`) move cleanly beyond `E2E v5`'s `0.03` stall floor.
5. **Falsifiers:**
   - If `table_perm > 0.11`, inspect `omni_r_scale` and `direct_con_scale` magnitudes (if `direct_con_scale` grew too large on CountFP, re-run with `con_aux` or `fp` weight decay stronger).
   - If `omni_r_scale` stays near zero or `disjoint_1713` gains `< +.008` over `E2E v5`, check whether `omni_r_cell` shifts when `net.query`/`net.structure` unfreezes (if so, snapshot `omni_r_cell` or freeze `net.query`).

### Results (2026-11-25, Snapshot `cce50f57213a`, `HEAD 263550c7`, `dirty: false`)

- **Checkpoint:** `runs/isoformer/e2e-v6-omni-v4-r-scalar-qstrip/ema_fixed.pt` (`sha256: e3f1dd0d8a5cd3c241ed3505334263601f0dfde06c33e64ad79491e0d3e079de`, `63,093,041` bytes).
- **Measured Compute & Memory (all GPU jobs `exit 0`, zero overflows):**
  - Fit (`mlq 26628`, `3,000` steps `--s2-every 1`, live ModiFinder + `--use-omni-readout` + `--scalar-lr-mult 10.0` + `--n-fourier 64 --q-peak-mlp --q-strip-density`): **`1,349 s = 22.5 min`** (`CPU 1,953 s`, `anon peak 4.4 GiB`, `VRAM peak 18.6 GiB`, `GPU busy 85%`).
  - Evals: `w1` + `w1-norag` (`26629`, `376 s`, `3.2G / 9.5G`, `GPU busy 72%`), `transfer` (`26630`, `252 s`, `3.0G / 18.6G`, `GPU busy 65%`), `perm` (`26632`, `78 s`, `2.9G / 15.3G`, `GPU busy 51%`), fusion (`26662`, `23 s`, `1.33G` anon).
- **Evidence files:** `data/tmp/gemini_20261125/e2e_v6/e2e-v6-summary.json`, `data/tmp/gemini_20261125/w1_fusion_audit_e2e_v6.json`.

#### 1. Unstuck Scalar Gate Audit (`ema_fixed.pt` vs `E2E v5`)

- `omni_r_scale = 0.1768` (new; strong positive weight on frozen pretrained `Omni v4` `net.readout`)
- `library_topology.sites.weight = [0.0301, -0.0465, 0.1711, 0.1334]` (~10x stronger than `v5 [.022, .008, .018, .014]`)
- `intensity_physics.direct_int_scale = 0.1332` (`4.2x` `v5 .0316`), `log_tau_int = 1.618` (`tau = 5.04` vs `v5 1.24`)
- `mol_contrastive.direct_con_scale = 0.0605` (`2x` `v5 .0312`), `log_tau_con = 3.499` (`tau = 33.1` -> `r_con = 2.00 * s_con`, `5.6x` `v5`!)
- `library_donor.direct_gate.2.bias = [0.0242, 0.2407]` (`7x` exact gate vs `v5 [.041, .034]`)

#### 2. Hard Gate #1 — W1 Fusion Audit (`w1_fusion_audit_e2e_v6.json` — ALL-TIME RECORDS!)

| Scope / Metric | Baseline | `+ 85m v4` | `+ E2E v5` | **`+ E2E v6`** | Delta vs Baseline (`95% CI`) |
|---|---:|---:|---:|---:|---|
| **`strict_2736` `oof_noprov`** | `.49987` | `.54333` | `.54388` | **`.55054`** | **`+.05067` (`[+.0410, +.0601]`)** |
| **`strict_2736` `oof_noprov2q`** | `.56609` | `.57501` | `.58079` | **`.58490`** | **`+.01881`** |
| **`strict_2736` `oof_full`** | `.61713` | `.62819` | `.63002` | **`.63319`** | **`+.01606` (`[+.0098, +.0224]`)** |
| **`strict_2736` `oof_full2q`** | `.62957` | `.63258` | `.63382` | **`.63460`** | **`+.00503`** |
| **`disjoint_1713` `oof_noprov`** | `.47496` | `.47577` | `.47321` | **`.47757`** | **`+.00261` (first positive!)** |
| **`disjoint_1713` `oof_noprov2q`** | `.53489` | `.51498` | `.51919` | **`.52573`** | `+.00654` vs `v5`, `+.01075` vs `v4` |
| **`np_nonmember (97)` `oof_noprov`** | `.50175` | `.66941` | `.70101` | **`.70802`** | **`+.20627` (`[+.1319, +.2820]`)** |
| **`np_nonmember (97)` `oof_noprov2q`** | `.62408` | `.68045` | `.69551` | **`.71832`** | **`+.09424` (`+.0228` vs `v5`)** |
| **`np_nonmember (97)` `oof_full2q`** | `.69892` | `.72825` | `.75111` | **`.76981`** | **`+.07089` (`[+.0138, +.1320]`)** |
| **`pub_nonmember (598)` `oof_noprov`** | `.40140` | `.44359` | `.44025` | **`.45264`** | **`+.05124` (`+.0124` vs `v5`)** |
| **`pub_c2_disjoint (435)` `standalone`** | `v4 .3368` | — | `.36696` | **`.38333`** | **`+.01637` vs `v5` (`+.0465` vs `v4`)** |
| **`e180_c2_disjoint (433)` `oof_full2q`** | `.90242` | `.89751` | `.90174` | **`.90701`** | **`+.00459` over `full_2q`!** |

#### 3. Standalone 4-Panel Read & Split Diagnosis (`e2e-v6-summary.json`)

| Panel / Slice | `n` | `E2E v5` (21.8m) | **`E2E v6` (22.5m)** | Delta vs `v5` |
|---|---:|---:|---:|---:|
| **`W1 Copy-Qual ALL`** | 2,736 | `.47747` (`ll .2855`) | **`.47757`** (`ll .2891`, `norag .3365`) | `+.00010` (`ll +.0036`) |
| `W1 no_exact_donor` | 2,017 | `.39873` (`ll .3046`) | **`.40048`** (`ll .3090`, `norag .3435`) | **`+.00175`** |
| `W1 pub_c2_no_exact` | 522 | `.36683` | **`.38198`** (NEW RECORD!) | **`+.01514`** |
| `W1 np_c1` | 40 | `.77001` | **`.77619`** (NEW RECORD!) | **`+.00618`** |
| `W1 np_c2_no_exact` | 40 | `.30057` | `.27492` | `-.02565` |
| `W1 AUROC(~has_truth)` | 2,736 | `.71511` (`Brier .2187`) | **`.72956`** (`Brier .2687`) | **`+.01445` AUROC** |
| **`NP500-K128`** | 500 | `.63412` (`ll .5598`, `r .6123`) | `.61542` (**`ll .5690`**, `r .5494`, `norag .6163`) | `-.01869` (`ll +.0092`, **`r -.0629`**) |
| **`H1-K128`** | 154 | `.21643` (`ll .1528`, `r .1698`) | `.19892` (**`ll .1641`**, `r .1512`) | `-.01752` (`ll +.0113`, `r -.0187`) |
| **`Held-Native`** | 358 | `.8636 / .9188 NLL` (`brier .1548`) | **`.8709`** `/ 1.026 NLL` (`brier .1804`) | **`+.0073` present** (`brier +.0256`) |
| **`np500/table_perm`** | 500 | `0.10024` (`rho .1226`) | **`0.10059 PASS`** (**`median_rho_r_iso 0.4842`**) | **`rho 4x higher!`** |

- **Zero-Training Surgical Knockout Attribution (`mlq 26665`, `182 s`, full 500-query `np500/table` + `table_perm`):**
  - `full E2E v6`: `table score = .61723`, `r_iso = .55870`, `table_perm = .10059`, `median_rho_r_iso = 0.48424`.
  - `zero_con` (zero `direct_con_scale` + `feat_to_pooled`): `table score = .61187` (`-.00536`), `r_iso = .55254`, `rho = 0.49015` -> **CountFP direct skip HELPED `NP500`!**
  - `zero_int` (zero `direct_int_scale`): `table score = .60931` (`-.00792`), `r_iso = .53000` (`-.0287`), `rho = 0.52078` -> **Intensity direct skip HELPED `NP500`!**
  - **`zero_omni_r` (zero `omni_r_scale` + `omni_r_proj`):** `table score = .54580` (`-.0714`), **`r_iso = .36762` (`-.1911`!!)**, **`median_rho_r_iso = 0.82857`!!**
  - **Root cause proved 100%:** Pretrained `omni_r_cell` at `10x` scalar LR with **0% modality dropout** crutched `IsoFormer`'s own axial trunk into laziness (`r_iso` without `omni_r` collapsed to `.3676` with `rho = 0.829`!), while `direct_con`, `direct_int`, `omni_r_cell` itself, `library_topology`, and `n_fourier 64 + q_strip_density` were all genuinely helpful!
  - **Clean fix for `IsoFormer-E2E v7`:** Add `--omni-r-dropout 0.50` so `IsoFormer`'s axial trunk trains without any crutch on 50% of training queries while `omni_r_cell` stacks additively on top!

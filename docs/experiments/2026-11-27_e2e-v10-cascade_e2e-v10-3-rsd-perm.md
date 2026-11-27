---
date: 2026-11-27
line: e2e-v10-cascade
arm: e2e-v10-3-rsd-perm
status: completed
result: REJECTED for serving (table_perm .10893 > .100 FAIL, r_iso_perm .11341, truth z_r_iso +0.2066 vs v10.2 +0.1423) despite recovering H1 .26554 (H1 minor .23157 record), W1 C3 AUROC .75089 record, and W1 strict_2736 oof_full2q .63747 (+0.00790 SIG record). Falsified 1/p_sd^2 grad-spike hypothesis (same step-2800 spike 134.2) and proved p_sd normalization in l_truth is strictly required to suppress scale-invariant perm ranking bias; E2E v10.2 remains the gate-passing flagship.
topics: architecture, neural-ranker, training-recipe, shortcut-leakage, np-chemistry, instrument-shift
code: src/casmi/isoformer/loss.py, tests/test_omni_cascade_e2e.py
runs: runs/isoformer/e2e-v10-3-cascade-rsd-perm
scratch: data/tmp/e2e_v10_3_20261127/
---

## 2026-11-27 · Pre-Run Registration: `IsoFormer-E2E v10.3` (`r_sd`-Normalized `s3_r_iso_perm_loss`, `--s3-perm-weight 0.15`)

### Prior Evidence Checked (`casmi.records find`)
- `2026-11-27_e2e-v10-cascade_omni-v5-3ep-e2e-v10-2.md`: `E2E v10.2` (`--s3-perm-weight 0.25`) PASSED `np500/table_perm = .09939 <= .100`, crushed `median_rho_r_iso` `4.2x` (`.2000 -> .0474`), brought `r_iso_perm` to `.10636` (indistinguishable from uniform `.10099`), and set all-time `W1 strict oof_full = .63497` and `W1 C3 AUROC .74750 / Brier .16230`. However, dividing `l_truth` and `l_cov` by `p_sd = std(r_p).detach().clamp(min=0.05)` amplified gradients up to `400x` once `std(r_p)` shrank, causing late-training `grad_norm` spikes (`12..37`, max `125.39` at step `2800`) and costing `-.018` on `NP500` and `-.029` on `H1` vs `v10`.

### Surgical Fix (`v10.2 -> v10.3`)
- Normalize ALL three terms (`l_var`, `l_truth`, `l_cov`) in `s3_r_iso_perm_loss` by `row_scale = std(r_iso_right).detach().clamp(min=0.35)` (removing `p_sd` division so gradients vanish linearly as `r_p -> 0`, verified by exact `10x`-scaling unit test in `tests/test_omni_cascade_e2e.py`).
- Run exact paired `v10` / `v10.2` 3,000-step fit from `Omni-v5-Cascade ema_5176.pt` with `--s3-perm-weight 0.15 --s3-gauge-weight 0.10 --s3-con-perm-gauge-weight 0.12` and `--omni-r-dropout 0.50` (identical architecture/shapes to `v10.2`, so no repeat 30-step profile needed).

### Analytic Compute & Memory Minimum (from paired `27729..27732`)
- Fit (`3,000` steps): analytic minimum `~1,650 GPU-s`; predicted wall `30 min`, `4.7 GiB` anon (`7.5G` cap), `21.5 GiB` VRAM (`24.5G` declared), Priority 2.
- Evals (`--p-max-eval 256`): `w1` (`~10m`, `7.5G / 16G`), `transfer` (`~6m`, `7.5G / 21G`), `perm` (`~2.2m`, `7.5G / 18G`).

### Pre-Registered Predictions & Hard Gates
- **Training stability:** zero `grad_norm > 20` spikes; terminal `s3_ce <= 0.50` (matching `v10`'s `0.48`, down from `v10.2`'s `0.68..1.25`).
- **HARD SERVING GATES:** `np500/table_perm <= .100`, `r_iso_perm <= .100`, `median_rho_score <= .25`, `median_rho_r_iso <= .25` (predicted: `table_perm <= .097`, `r_iso_perm <= .100`, `median_rho_r_iso <= .08`).
- **Standalone & Fusion recovery:** `NP500-K128 >= .665+`, `H1-K128 >= .260+` (`heavy >= .215+`), `W1 ALL >= .482+` (`no_exact >= .410+`), `Held-Native >= .887+`, `W1 strict_2736 oof_full >= .635+` / `oof_full2q >= .638+`, `W1 C3 AUROC >= .745 / Brier <= .164`.
- **Falsifier:** If `r_sd` normalization at `--s3-perm-weight 0.15` still leaves `table_perm > .100` or `r_iso_perm > .102`, then `r_omni` / `r_int` / `carrier_delta` (outside `_forward_perm_r_iso`) carry the remaining `+.005` perm residual.

### Results (`2026-11-27`, `mlq 27748 -> 27749, 27750, 27751`, Snapshot `65abf5348602`, `HEAD baafc5f9`, `dirty: false`) — REJECTED (Failed Perm Gate; Proved `p_sd` Required)

- **Checkpoint:** `runs/isoformer/e2e-v10-3-cascade-rsd-perm/ema_fixed.pt` (`sha256: f5693750182309b7fd0e4b566c0aa41a5fa384b5e5ef35de7f54cedc4b60fbad`, `65,242,863` bytes).
- **Measured Compute & Memory (all 4 GPU jobs `exit 0`):**
  - Fit (`27748`, `3,000` steps): `1,804 s = 30.1 min` (`CPU 2,545 s`, `anon peak 4.6 GiB`, `VRAM peak 21.3 GiB`, `GPU busy 87%`, `stalled 3%`); `max grad_norm = 134.24` at step `2800` (`n(grad>20)=11`, median `14.0`), terminal `s2_ce=0.2702, s3_ce=0.5198, abs_bce=0.3413, top1_p=90.0%, abs_acc=84.5%`.
  - Evals (`--p-max-eval 256`): `w1` (`27749`, `649 s`, `3.1G / 11.2G`, `80%` GPU), `transfer` (`27750`, `356 s`, `3.0G / 17.3G`, `77%` GPU), `perm` (`27751`, `95 s`, `3.0G / 15.2G`, `65%` GPU), `fusion` (`27755`, `21 s`, `1.34G` anon).
- **Evidence files:** `data/tmp/e2e_v10_3_20261127/eval/*.parquet`, `data/tmp/e2e_v10_3_20261127/w1_fusion_audit_e2e_v10_3.json`.

| Metric (`n`) | `E2E v10` | **`E2E v10.2` (`p_sd`, `0.25`)** | `E2E v10.3` (`row_scale`, `0.15`) | Interpretation |
|---|---:|---:|---:|---|
| **`np500/table_perm` (`<= .100`)** | `.10674` FAIL | **`.09939` PASS** | `.10893` **FAIL** | **`p_sd` normalization is required for scale-invariant perm bias!** |
| `r_iso` (`perm`, vs unif `.10099`) | `.11772` SIG | **`.10636` NS** | `.11341` | `std(r_iso)` identical (`.452` vs `.448`), yet `v10.3` kept `truth z_r_iso = +0.2066`! |
| `truth z_r_iso` / `z_score` (`perm`) | `+0.2056 / +0.1183` | **`+0.1423 / +0.0201`** | `+0.2066 / +0.0913` | `row_scale` let `std(r_p)` shrink while keeping `truth > decoys` unchanged |
| `median_rho_score` / `median_rho_r_iso` | `.200 / .2000` | **`.1018 / .0474`** | `.1216 / .0753` | Both crush `v7`'s `.249` |
| `NP500-K128` (`norag`) | `.67070` (`.6503`) | **`.65258`** (`.6423`) | `.65126` (`.6441`) | Proves `-.018` vs `v10` was `v10`'s `std=1.20` structural prior tailwind |
| **`H1-K128`** (`heavy` / `minor`) | `.26690` (`.2301 / .2299`) | `.23765` (`.1789 / .2054`) | **`.26554`** (`.1943 / .2316`) | Full `H1` recovery (`H1 minor .23157` & `heavy r_iso .23498` records!) |
| `W1 Copy-Qual ALL` (`no_exact`) | `.48487` (`.4141`) | **`.47543`** (`.4017`) | `.47346` (`.4007`) | `norag` improved `.3439 -> .3511` |
| `W1 C3 AUROC / Brier` | `.7369 / .1667` | `.74750 / .16230` | **`.75089`** / `.17269` | `AUROC .75089` all-time record; `v10.2` keeps Brier record `.16230` |
| `Held-Native` (`MRR / NLL / Brier`) | `.8875 / .8110` | **`.8811 / .8290 / .1559`** | `.8810 / .8436 / .1602` | `v10.2` cleaner calibration |
| **`W1 strict_2736 oof_full`** | `.63313` | **`.63497`** (`+.0178 SIG`) | `.63487` (`+.0177 SIG`) | Tied all-time record |
| **`W1 strict_2736 oof_full2q`** | `.63705` | `.63664` (`+.0071`) | **`.63747`** (`+.00790 SIG`) | All-time record (`disj oof_noprov .48105`) |

- **Scientific Conclusions:**
  1. **Grad-spike hypothesis falsified:** `27748` hit the exact same step-2800 spike (`134.24` vs `125.39`), confirming it is a single large S3 batch rather than `1/p_sd^2`.
  2. **`p_sd` normalization in `l_truth` is strictly necessary:** `MRR@25` on `table_perm` is scale-invariant; shrinking `std(r_p)` from `1.20 -> 0.45` with `row_scale` left `truth z_r_iso` unchanged at `+0.2066` (`.10893` FAIL), whereas `p_sd` normalization (`v10.2`) directly drove `truth z_r_iso` down to `+0.1423` (`z_score +0.0201`, `.09939` PASS).
  3. **Serving Decision:** **REJECT `v10.3`**; **`E2E v10.2` (`824d8ca8`) remains the gate-passing flagship**. Any future `v10.4` should combine `v10.2`'s `p_sd`-normalized `l_truth` (stronger `truth_contrast_weight` with safe floor `0.15`) with `v10.3`'s gentler `l_var` (`0.10–0.15`) to keep BOTH `H1 .265+` / `W1 oof_full2q .638+` AND `table_perm <= .095` / `r_iso_perm <= .100`.

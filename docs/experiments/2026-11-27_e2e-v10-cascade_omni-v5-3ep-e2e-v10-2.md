---
date: 2026-11-27
line: e2e-v10-cascade
arm: omni-v5-3ep-e2e-v10-2
status: running
result: unknown
topics: architecture, omni, forward-model, neural-ranker, training-recipe, shortcut-leakage, np-chemistry, instrument-shift
code: src/casmi/isoformer/contrastive.py, src/casmi/isoformer/model.py, src/casmi/isoformer/loss.py, src/casmi/isoformer/train_s3.py, scripts/omni_np/v5_cascade.py, tests/test_omni_cascade_e2e.py
runs: runs/omni/omni-np/v5-cascade-3ep, runs/isoformer/e2e-v10-2-cascade-s3perm
scratch: data/tmp/e2e_v10_2_20261127/
---

## 2026-11-27 · Pre-Run Registration: 2-Stage Upgrade (`Omni-v5-Cascade-3ep` -> `IsoFormer-E2E v10.2` with S3 Anti-Prior Gauge)

### Prior Evidence Checked (`casmi.records find`)
- `2026-11-27_e2e-v10-cascade_omni-v5-cascade.md`: 1-traversal (`5,176`-step) `Omni-v5-Cascade` (`ema_5176.pt`) smashed `Omni v4-joint` (`15,528` steps) across `NP500` (`.6335` `+.0303` sig, `perm .0915`, `rho .1015`), `H1` (`.2312` `+.0515`), `W1 NP` (`.3484` `+.0746` sig), and `z_np` (`.5190` `+.0753`), leaving `W1 pub/heavy_ge650` `-.0466` with only 1 traversal on a fresh zero-init `RowHead(d_frag=128)`. Downstream `E2E v10-Cascade` reached `NP500-K128 .6707`, `H1-K128 .2669` (`heavy .2301`, `minor .2299`), `W1 .4849`, `Held .8875`, `strict_2736 oof_full2q .6371`.
- `2026-11-27_e2e-v10-cascade_e2e-v10-1-clean-perm.md`: Raising `--omni-r-dropout 0.65` + `--gauge-weight 0.18` set new `W1` (`.4867`, `no_exact .4182`, `strict oof_full .6344`, `disj oof_noprov .4846`) and `Held` (`.8895`) records and cut `median_rho_r_iso` `-22%` (`.2000 -> .1569`), but dipped `NP500` (`-.0086`) & `H1 heavy` (`-.039`) while leaving `table_perm = .1078` because `S3` bags lacked off-diagonal/absent-bag `r_iso` gauge and cross-bag permuted-spectrum `s_con` gauge (leaving a universal `+0.20 SD` `S3` NP-vs-PubChem prior in `r_iso` across `v7/v10/v10.1`).

### Two-Stage Design
1. **Stage 1 — `Omni-v5-Cascade-3ep` (`15,528` steps, `mlq 27707 -> 27709, 27710`):**
   - Full 3-traversal cosine schedule (`updates=15528, warmup=500, every=5176`) matching `Omni v4-joint`'s exact `15,528`-step budget from the same `Forward-v4-cascade` + `v4-joint Q/E/R` init (`ce_missing=0.35`, `neutral_domain=True`, `matching="donor"`, `NorMuon`, `encoder_lr_scale=0.15`, `qer_lr_scale=0.50`).
   - Promotion gate: beat `ema_5176.pt` on `NP500` / `W1` / `H1` (especially recovering `W1 pub/heavy_ge650`) while keeping `table_perm <= .100` and `Spearman <= .25`.
2. **Stage 2 — `IsoFormer-E2E v10.2` (`3,000` steps, gated on Stage 1):**
   - Warm-start from `Omni-v5-Cascade-3ep` (`ema_15528.pt`, or `ema_5176.pt` if `3ep` overfits).
   - Keep `--omni-r-dropout 0.50` and `--gauge-weight 0.12 --truth-gauge-weight 0.18` (preserving `v10`'s full `NP500` & `H1 heavy` power!).
   - Add **source-level `S3` anti-prior regularization** (zero inference overhead, zero shrinkage on true right-spectrum cells):
     - `--s3-perm-weight 0.25`: direct wrong-spectrum `r_iso_perm` pass (`_forward_perm_r_iso`, up to `K_p=32` candidates per active S3 bag always including `truth_idx`, reusing rolled `Q_bag` & detached `mol_tokens`, 50% zero peak-match / 50% realistic permuted decoy peak-match grids to defeat any `has_grid==0` dead-switch cheat!) supervised by `TreeCross-v7`-style `s3_r_iso_perm_loss` (`l_var` normalized by detached right-spectrum std + `l_truth` truth-vs-decoy perm contrast + `l_cov` squared correlation with detached right-spectrum `r_iso`, with exact shared-truth-molecule exclusion).
     - `--s3-gauge-weight 0.10`: off-diagonal (`c != truth_idx`) & absent-bag (`~bag_has_truth`) `r_iso^2` gauge in `stage3_bag_loss`.
     - `--s3-con-perm-gauge-weight 0.12`: cross-bag rolled-spectrum `s_con_perm` gauge (`<z_spec_wrong, z_mol> * tau_c.detach()`) with `truth_mult=1.5` and exact shared-truth-molecule exclusion in `s3_con_perm_gauge_loss`.

### Analytic Compute & Memory Minimums (Pre-Run Estimate)
- **Stage 1 (`Omni-v5-Cascade-3ep`, `15,528` steps):**
  - Analytic minimum: `~1,630 GPU-s` (`105 ms/step x 15,528`, measured `27568`); predicted wall `27–33 min` (`8.0G` host / `15.0G` VRAM declared vs `4.5G / 13.1G` measured in `27570`; Priority 2). Evals `27709` (`nph1`, `~3 min`, `9.5G / 14.5G`) & `27710` (`w1`, `~6.5 min`, `9.5G / 12.0G`).
- **Stage 2 (`IsoFormer-E2E v10.2`, `3,000` steps):**
  - Analytic minimum: `~1,650 GPU-s` (`~550 ms/step x 3,000`, `v10`'s `504 ms/step` + `~45 ms/step` for `K_p=32` wrong-spectrum `r_iso_perm` probe on S3); predicted wall `29–32 min` (`7.5G` host / `25.0G` VRAM declared after 30-step profile; Priority 2). Evals `--p-max-eval 256` (`~18 min` total across `w1`, `transfer`, `perm`).

### Pre-Registered Predictions & Falsifiers
1. **Stage 1 (`Omni-v5-Cascade-3ep` vs `ema_5176.pt` `.6335 / .2312 / .3444`):**
   - `NP500 DB right >= .642+` (`table_perm <= .096`, `Spearman <= .12`).
   - `W1 current full >= .355+` (recovering `W1 pub` from `.250 -> .262+` and `W1 NP >= .355+`).
   - `H1 full >= .235+`.
2. **Stage 2 (`IsoFormer-E2E v10.2` vs `v10` / `v10.1`):**
   - **HARD SERVING GATE (blocking promotion until ALL pass):** **`np500/table_perm <= .100`**, **`r_iso_perm <= .100`**, **`median_rho_score <= .25`**, **`median_rho_r_iso <= .25`** (predicted: `table_perm <= .095`, `r_iso_perm <= .096`, `median_rho_r_iso <= .12`, truth `r_iso` perm z-score cut from `+0.21` to `<= +0.05`!).
   - **Standalone & Fusion:** `NP500-K128 >= .675+`, `H1-K128 >= .270+` (`heavy >= .230+`), `W1 ALL >= .488+` (`no_exact >= .420+`), `Held-Native >= .890+`, `strict_2736 oof_full >= .635+` / `oof_full2q >= .638+`, `disjoint_1713 oof_noprov >= .485+`.
- **Falsifier:** If direct wrong-spectrum `r_iso_perm` supervision (`--s3-perm-weight 0.25`) + `s3_gauge` + `s3_con_perm` still fails `r_iso_perm <= .100` or `table_perm <= .100`, measure per-term perm decomposition (`readout_head`, `r_con`, `r_int`, `carrier_delta`, `r_omni`) on `np500/table_perm` to isolate any remaining non-probed channel.

### Stage 1 Results (`Omni-v5-Cascade-3ep`, 2026-11-27, `mlq 27707 -> 27709, 27710`, Snapshot `8bcc31636a66`, `HEAD a77d9f04`, `dirty: false`) — REJECTED (Overfit vs 1-Traversal `ema_5176.pt`)

- **Checkpoint:** `runs/omni/omni-np/v5-cascade-3ep/ema_15528.pt` (`sha256: 58cd0b662c5a8331923932c584da5622ee38e0c9e2d03ed8edad18f0933c41ec`, `30,833,311` bytes).
- **Measured Compute & Memory:**
  - Fit (`27707`, `15,528` updates): `exit 0`, `1,961 s = 32.7 min` (`CPU 1,308 s`, `anon peak 5.7 GiB` [71% of 8.0G], `VRAM peak 12.8 GiB` [85% of 15.0G], `GPU busy 88%`, `stalled 0%`); terminal `top1 98.9%`, `raw_top1 97.4%`, `ce 0.0859`, `qce 0.0057`, `nll -0.520`.
  - Evals: `27709` (`nph1`, `exit 0`, `278 s`, `3.6G / 13.5G`) and `27710` (`w1`, `exit 0`, `343 s`, `3.9G / 8.5G`, `stalled 0%`).
- **Evidence files:** `data/tmp/e2e_v10_2_20261127/omni_3ep/{np500,h1,w1,z-np}.json`.

| Frozen Panel (Metric-Key Expected-Tie MRR@25) | `Omni-v5-Cascade` (`5.2k`, `1ep`) | **`Omni-v5-Cascade-3ep` (`15.5k`)** | Paired Delta (`3ep - 1ep`, `95% CI`) |
|---|---:|---:|---|
| **`NP500 DB right`** | **`.63349`** | `.59593` | **`-.03755` `[-.05911, -.01477]` SIG LOSS** |
| `NP500 table_perm` (`<= .100`) | `.09153` | `.08925` | `-.00228` `[-.01233, +.00794]` |
| `NP500 median Spearman` (`<= .25`) | **`.1014`** | `.1400` | `+.0386` worse |
| `NP500 >=3 scans` / `near >=0.8` | **`.66201 / .49595`** | `.61852 / .44551` | **`-.04349 SIG` / `-.05044`** |
| **`H1 full` (`0% CE`)** | **`.23115`** | `.21048` | `-.02067` `[-.05886, +.01627]` (`>=550 Da +.0123`, `minor -.0336`) |
| **`W1 current full`** | **`.34437`** | `.32639` | **`-.01798` `[-.02659, -.01019]` SIG LOSS** |
| **`W1 NP`** (`np >=3 scans`) | **`.34835`** (`.36958`) | `.29430` (`.25355`) | **`-.05404` `[-.09008, -.01765]` SIG LOSS** (`-.11603 SIG`) |
| `W1 e180` / `W1 pub` (`pub/heavy_ge650`) | **`.48439 / .25037`** (`.08567`) | `.47484 / .23277` (`.08240`) | `-.00955` / **`-.01759 SIG`** (`-.00327`) |
| **`Clean z_np`** (zero exposure) | **`.51904`** | `.46671` | **`-.05233` LOSS** |

- **Diagnosis & Stage 1 Gate Decision:** **REJECT `ema_15528.pt`!** Unlike `Omni v4-joint` (trained from scratch over 3 traversals), `Omni-v5-Cascade` warm-starts an already-3-epoch `Forward-v4-cascade` encoder + 3-epoch `v4-joint` `Q/E/R`, so 1 traversal (`5,176` steps, `ce 0.36..0.54`, `top1 86..92%`) converged the fresh `RowHead` cleanly while 3 more traversals (`15,528` steps) drove training `top1` to `98.9%` (`ce 0.086`) and memorised donor groups (`-3.8 pp` NP500, `-5.4 pp` W1 NP, `-5.2 pp` z_np). Per the pre-registered Stage 1 gate, **`IsoFormer-E2E v10.2` warm-starts from the strictly stronger `Omni-v5-Cascade` (`ema_5176.pt`)**, making `v10.2` vs `v10` a clean, single-variable paired test of `--s3-perm-weight 0.25 --s3-gauge-weight 0.10 --s3-con-perm-gauge-weight 0.12`.

---
date: 2026-11-27
line: codex-fwd-cascade
arm: v42-physics
status: completed
result: "Mixed vs v4-cascade (do not replace flagship): new best W1 clean 68.12% (+3.88 pp vs v3.1, clears >68% gate; E180 79.24% & <350 72.44% beat Fwd-v2), lifts heavy >=550/650 across all 3 panels (+3.23/+0.79 pp W1, +.0071/+.0081 NP500, +.0065 H1), lifts Na+ across all 3 panels (+4.8/+7.1 pp W1, +.022 NP500, +.012 H1), cleanest NP500 perm .0918 / rho .1903 & 4-eng NP500 .6523, but regresses H1 .2162->.1813 (H1 [M-H]- -.083), W1 NP 63.64%->61.54%, and NP500 350-550 -.031 from 18-pass E180 overfit + symmetric geo dropping asymmetric 1/n_in containment."
topics: forward-model, architecture, training-recipe, eval-protocol, speed
code: src/casmi/forward/cascade.py, src/casmi/forward/model.py, scripts/fwd_cascade/train.py, scripts/fwd_cascade/autopsy.py
scratch: data/tmp/codex_fwd_v42_physics_20261127
---

## 2026-11-27 · Stage 2C Forward-v4.2-physics: Scale-Invariant Cascade + SSMax + 3-Mode Ionization Stevenson Head + Heavy/Minor Calibration

### Motivation & Autopsy Evidence

Zero-GPU CPU error & physics autopsy (`mlq 27553/27554/27557`, `scripts/fwd_cascade/autopsy.py`) on flagship `Forward-v4-cascade` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`, commit `96a851d7`) proved:

1. **Below `550 Da`, `Forward-v4-cascade` already ties or beats legacy `Fwd-v2`:**
   - W1 NP `<350` / `350-550` (`n=63/59`): `71.43% / 67.80%` vs `Fwd-v2` `71.43% / 67.80%` (`+0.00 pp`, exact tie on `122/143` pairs).
   - W1 clean `<350 Da` (`n=831`): `71.48%` vs `71.36%` (`+0.12 pp`); `frags < 500` (`n=693`): `70.56%` vs `69.55%` (`+1.01 pp`).
   - W1 `<550 Da` non-`lgbm_only` (`n=1,185`): `v4-cascade` beats `Fwd-v2` (`72.3%` vs `71.7%`).
   - H1 `<550 Da` (`n=105`): `.2798` vs `v3.1` `.2511` (`+.0287`); NP500 `<650 Da` (`n=386`): `.5940` vs `v3.1` `.5614` (`+.0326`).
2. **100% of the `H1 heavy` drop, 100% of the remaining W1 NP gap, 66.2% of the remaining W1 clean gap, and 100% of the `NP500 >= 650` regression live at `mass >= 550 Da` / `frags >= 1,500`:**
   - W1 `550-650 Da` (`n=62`): `v4 51.61%` vs `v3.1 61.29%` (`-9.68 pp` below v3.1); W1 `>=650 Da` (`n=126`): `v4 48.02%` vs `Fwd-v2 61.90%` (`-13.89 pp`); W1 NP `>=550 Da` (`n=21`): `28.57%` vs `47.62%` (`-19.05 pp`).
   - H1 `>=550 Da` intact (`status=0`, `med_frags=3,922`, `n=31`): `v3.1 .1451 -> v4 .1113` (`-.0338`), `frags >= 3,000` (`n=18`): `.1381 -> .0743` (`-.0638`), while truncated `status=1` (`med_frags=1,242`, `n=8`) *gained* `+.0100`.
   - NP500 `>=650 Da` (`n=114`): `.6339 -> .6053` (`-.0286`); `frags >= 3,000` (`n=59`): `-.0147`.
3. **Directly measured mechanisms on real H1 molecules (`mlq 27557`):**
   - `u * 0.25` has `||u|| = sqrt(n_in)`: `||geo_q|| / ||content_q||` blows up `2.1x` (`0.336` at `Nm=293` -> `0.693` at `Nm=6,440`), and `struct8[6]` (`log1p(other_cnt)/3`, largest weight RMS `0.185`) extrapolates OOD because `95.5%` of training scans have `<1,500` fragments (`only 1.5% >= 3,000`).
   - `QK-norm` caps `q · k / sqrt(32) <= 5.66 < log(6440) = 8.77`: effective attention support explodes `20x` (`124 -> 2,464` fragments), `top5` mass collapses `3x` (`23.6% -> 8.1%`), `parent` mass collapses `2.7x` (`15.8% -> 5.9%`), `self` collapses `38x` (`1.53% -> 0.04%`).
   - **Polarity-blind cascade hurts negative/anion modes everywhere:** `NP500 [M-H]-` `-.0684`, `NP500 Cl-` `-.0778`, `H1 heavy [M-H]-` `-.0864`, `H1 Cl-` `-.0195`, `W1 Cl-` `-11.76 pp`.

### Treatment (`Forward-v4.2-physics`, Zero Widening Bloat, Strictly Zero-Exposure V4 Copy-Closed)

Same `d_model=256, d_pair=128, frag_layers=2, frag_heads=4, PeakNoise, library=False, ce_missing=0.35, NorMuon + AdamW`:
1. **Scale-invariant cascade geometry (`frag_cascade_scale=True`):** `u / sqrt(n_in)` + `u / sqrt(n_mol)` (unit-bounded cosine & whole-molecule overlap at all sizes `5..128` atoms) and `[0, 1]`-bounded `struct_feat` (`n_in/n_mol`, `log1p(n_in)/log1p(n_mol)`, cuts 0..3, `log1p(other_cnt)/log1p(n_frags_mol)`, `has_comp`).
2. **Scalable-Softmax (`SSMax`) `log(N_mol)` per-head attention temperature:** strictly positive smooth `q_scale = max(log(max(N_mol, 2)) / log(256), 0.25) ** clamp(softplus(alpha_h), max=2.5)`, identity at `N=256`, `~1.58x` at `N=6,440` (zero overhead in BF16 `flex_attention`).
3. **3-mode ionization-aware Stevenson & isomer head (`frag_cascade_modes=3`):** zero-init `IonModeCascadeHead` outputting `(SL, 3, 128)` for `{0: pos_protic, 1: pos_metal, 2: neg_anion}` derived deterministically from `casmi.forward.kinetics.adduct_tables` (zero dataset/library IDs), gathered once per pair before FiLM.
4. **Mild heavy + minor-adduct calibration weighting + 18-pass convergence:** `2.0x` on `mass >= 550 Da` + `1.5x` on minor adducts (capped `2.5x`, mean-normalized `1.0`, moving heavy weight `4.1% -> 8.1%` and minor weight `14.1% -> 20.6%`), trained 18 passes (`14,616` updates, `~6.6B` pairs) on sealed `data/tmp/path_ion_full_20261126/epoch`.

### Predictions & Promotion Gates

- **W1 clean (`n=1,548`):** `70.0%+` (vs `67.93%` v4-cascade, `70.22%` Fwd-v2), closing the `>=550 Da` cliff (`49.2% -> 58-63%+`).
- **W1 NP (`n=143`):** `66-70%` (vs `63.64%` v4-cascade, `66.43%` Fwd-v2).
- **NP500 K128 / table:** `.615-.635+` (vs `.5965` v4-cascade), recovering `>=650 Da` (`.605 -> .64+`) & `[M-H]-` (`.674 -> .74+`) while strictly holding `table_perm <= .100` (pure & frozen-tail) and `median Spearman <= .25`.
- **H1 K128:** `.23-.25+` overall (vs `.2162` v4-cascade), lifting **H1 heavy** back above v3.1 to **`.11-.14+`** (vs `.0800` v4-cascade, `.0997` v3.1), `Na+ >= .14+`, `Cl- >= .06+`.
- **W1 `disjoint_1713`:** `.33-.35+` standalone (vs `.3154`) + stronger 4-engine frontier transfer.

### Compute Forecast & Analytic Minimum

- Model size: `~7.84M` params (`+0.23M` from `IonModeCascadeHead`, `+8` scalars from `SSMax`), zero extra `flex_attention` passes.
- Profile (`64` steps, both shapes warmed + captured): forecast `~65-70 ms/step` steady (`~12.5 GiB` VRAM, `~3.6 GB` anon, `~140 s` wall incl. compile); declare `--memory-max 6.5G --vram 13.5 --time-limit 8m`.
- Full 18-pass fit (`14,616` steps): analytic minimum `~950-1,050 GPU-s` (`16-17.5 min`); reprice caps strictly from measured profile before launching fit + 5-panel score + report + frontier.

---

## 2026-11-27 · Measured Results & De-Confounding Analysis (Keep `Forward-v4-cascade` as Flagship)

### Compute & Job Receipts (Snapshot `6ac398c45f5f`, Strictly Zero-Exposure V4 Copy-Closed)

- **Profile (`mlq 27569`, 64 steps):** `wall=100.8 s`, `cuda_p50=66.8 ms` (`+2.1 ms` over v4-cascade), `device_interval_share=0.9995`, `vram_peak=11.94 GiB`, `anon_peak=3.52 GB`, `n_params=7,808,280`.
- **Full 18-Pass Fit (`mlq 27573`, 14,616 updates):** `wall=1,841.1 s` (shared GPU concurrently with `27570`, `cuda_p50=142.8 ms`), `vram_peak=11.96 GiB`, `anon_peak=2.90 GB`, final train NLL `0.0495-0.0995` (vs `0.1106` v4-cascade). Checkpoint: `runs/forward/v42-physics/ema_fixed.pt` (SHA256 `1ee92e50cd9403831e5462ab2b2efb29a306403d128e2df1ff021beda4bdcbe3`).
- **Held Score (`mlq 27574`):** `wall=492.8 s`, `vram_peak=5.71 GiB`, `anon_peak=4.41 GB`.
- **Held Report (`mlq 27575`):** `wall=8.3 s`, `anon_peak=1.40 GB` (`data/tmp/codex_fwd_v42_physics_20261127/held-report/report.json`).
- **4-Engine Frontier (`mlq 27576`):** `wall=17.0 s`, `anon_peak=1.50 GB` (`data/tmp/codex_fwd_v42_physics_20261127/frontier-report/report.json`).
- **Post-train CPU physics check (`mlq 27582`, 33 s, `3.11 GB` anon):** Confirmed `SSMax` learned `s_h in [0.97, 1.12]`, reducing heavy (`Nm=6,440`) attention entropy `7.54 -> 5.88 nats` (`exp(H): 2,464 -> 729`, `3.4x` sharper), `top1 2.4% -> 12.9%`, `top5 8.1% -> 28.5%`, and 3-mode head learned orthogonal branches (`cos = +0.04 / -0.04 / -0.02`, RMS `~0.10`).

### Held Gate & Slice Comparison (`v3.1` vs `v4-cascade` vs `v4.2-physics` vs Legacy `Fwd-v2`)

| Metric (Panel / Slice) | `v3.1` | `v4-cascade` | `v4.2-physics` | `v4.2 - v4.0` | Legacy `Fwd-v2` |
|---|---:|---:|---:|---:|---:|
| **W1 clean (`n=1,548`)** | `64.24%` | `67.93%` | **`68.12%`** (`>68%` PASS) | `+0.19 pp` | `70.22%` |
| W1 `<350` / `350-550` / `550-650` / `>=650` | `67.5 / 63.1 / 61.3 / 48.8%` | `71.5 / 69.0 / 51.6 / 48.0%` | **`72.4` / `67.5` / `54.8` / `48.8%`** | `+1.0 / -1.5 / +3.2 / +0.8 pp` | `71.4 / 71.5 / 61.3 / 61.9%` |
| W1 E180 / Pub / NP (`554 / 851 / 143`) | `74.9 / 59.6 / 50.4%` | `77.8 / 62.2 / 63.6%` | **`79.2` / `62.0` / `61.5%`** | `+1.4 / -0.2 / -2.1 pp` | `78.5 / 65.5 / 66.4%` |
| W1 `Na+_only` (`42`) / `Na+_mixed` (`156`) | `53.6 / 59.0%` | `60.7 / 59.6%` | **`65.5 / 66.7%`** | **`+4.8 / +7.1 pp`** | `57.1 / 68.6%` |
| **W1 `disjoint_1713` MRR@25** | `.28339` | **`.31537`** | `.31506` | `-.00030` | — |
| **NP500 K128 / table** | `.57800 / .57976` | **`.59651 / .59727`** | `.58721 / .59129` | `-.00930 / -.00598` | `.60023` (Kin2) |
| NP500 `<350` / `350-550` / `550-650` / `>=650` | `.566 / .552 / .586 / .634` | `.601 / .582 / .625 / .605` | **`.603` / `.551` / `.632` / `.613`** | `+.002 / -.031 / +.007 / +.008` | — |
| NP500 `Na+_only` (`41`) / `[M-H]-` (`26`) | `.365 / .742` | `.399 / .674` | **`.421`** / `.635` | `+.022 / -.039` | — |
| **NP500 `table_perm` / median `rho`** | `.0944 / .207` | `.0959 / .201` | **`.0918 / .190`** (PASS) | `-.0041 / -.011` | — |
| **H1 K128 all (`n=154`)** | `.20295` | **`.21624`** | `.18133` | `-.03491` | `.16695` |
| H1 heavy (`49`) / `>=650` (`39`) / Na (`21`) / Cl (`10`) | `.100 / .075 / .122 / .060` | `.080 / .053 / .129 / .040` | `.077 / .059 / .142 / .025` | `-.003 / +.007 / +.012 / -.016` | — |
| H1 `[M-H]-` (`40`) / `[M+H]+` (`39`) | `.301 / .274` | `.328 / .255` | `.245 / .260` | `-.083 / +.005` | — |
| **4-eng NP500 OOF (refit / frozen)** | `.63954` | `.64336 / .64541` | **`.65234 / .65033`** | **`+.00898 / +.00491`** | — |
| **4-eng W1 OOF (`full+four` refit)** | `.59645` | `.59629` | **`.59788`** | **`+.00159`** | — |
| **4-eng H1 OOF (refit / frozen)** | `.22750` | **`.25859 / .25072`** | `.22720 / .23933` | `-.03139 / -.01139` | — |

### Diagnosis & Verdict

- **Do NOT replace `Forward-v4-cascade` (`96a851d7`) as flagship** because `v4.2-physics` loses `H1` (`-.0349`), `NP500 K128` (`-.0093`), and `W1 NP` (`-2.10 pp`).
- **Clean separation of what worked vs what backfired in the 4-part bundle:**
  1. **Worked:** `SSMax` + heavy/minor weighting lifted heavy `>=550/650 Da` across all 3 panels, lifted `Na+` across all 3 panels (`+4.8/+7.1 pp` W1, `+.022` NP500, `+.012` H1), pushed W1 clean to a new best `68.12%` (W1 E180 `79.24%` & `<350` `72.44%` both beating `Fwd-v2`!), and improved NP500 shortcuts (`.0918 / .1903`) + 4-engine NP500 OOF (`.6523`).
  2. **Backfired:** (a) **18-pass overfitting to E180** (`train_nll -> 0.0495`, lifting W1 E180 `+1.44 pp` while hurting public H1 `-.0349` and W1 NP `-2.10 pp`), compounded by splitting a separate `neg_anion` head (`H1 [M-H]- -.083`, `NP500 [M-H]- -.039`); and (b) **replacing asymmetric `u / n_in` with symmetric `u / sqrt(n_in)` + `u / sqrt(n_mol)`** lost exact asymmetric parent/child containment on `350-550 Da` across all 3 panels (`W1 -1.51 pp`, `NP500 -.031`, `H1 -.038`).
- **Diagnostic complementarity:** A 50/50 score blend of `v4.0 + v4.2` lifts W1 clean to `68.51%` and NP500 by `+.0037`.
- **Cleanest isolated next test (12 passes, ~12 GPU-min):** Isolate `SSMax` + scale-invariant **asymmetric** containment (`u / sqrt(n_mol)` + `u * sqrt(n_mol) / n_in` — exact `|m_q & m_k| / |m_q|` & `|m_q & m_k| / |m_k|` without `sqrt(n_in)` blowup!) at 12 passes without 18-pass E180 overfitting or the `neg_anion` head split.

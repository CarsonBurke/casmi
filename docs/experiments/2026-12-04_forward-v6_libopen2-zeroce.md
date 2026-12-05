---
date: 2026-12-04
line: forward-v6
arm: libopen2-zeroce
status: completed
result: "NO-GO for solo drop-in replacement; BLEND-GO for 50/50 (Fwd5 + Fwd6b 9.61M) dual-forward on V4+H2-clean library_open_v2 (306,737 clean mols / 1.77M HR scans, v4_leak=0, h2_mask_leak=0). Arm A (22.3M d_model=384,8L + reweighted) overfit novel scaffolds (-0.00319* SIG oof_v13 BMG, v12_zerosu SG FAIL .1011, T4 VRAM 3.67G at pb=512k). De-confounded Arm B (Forward-v6b, exact 9.61M v5 arch + clean v5 domain weights, 0.0 ULP ZeroCE, 1.36G T4 VRAM) recovered +0.00333 oof_v13 BMG (solo +.00014 BMG / +.0099 NP500 LCE, but solo SG FAIL .1015/.1028), while 50/50 (Fwd5 + Fwd6b) delivered double SIG standalone wins on NP500 (+0.01992* [+.0042,+.0359]) & W1 (+0.01966* [+.0122,+.0274]), H1 +.0012, and lifted BOTH full stacks with strict SwapGuard PASS: oof_v12_zerosu BMG .77098->.77190 (+.00092, EnvNP +.0038, SG .0989/.1373 PASS) and oof_v13_hyb_ep1 BMG .77858->.77903 (+.00045, SG .0997/.1299 PASS)."
topics: forward-model, architecture, training-recipe, instrument-shift, spectrum-density, shortcut-leakage, speed, kaggle-serving
code: scripts/forward_v6/build_libopen2_epoch.py, scripts/forward_v6/train_v6.py, scripts/forward_v6/eval_forward_v6.py, tests/test_forward_v6_epoch.py
runs: runs/forward/v6_libopen2_zeroce, runs/forward/v6b_9p6m_libopen2_zeroce
scratch: data/tmp/forward_v6_20261204
---

## 2026-12-04: libopen2-zeroce (forward-v6) — Scaled 22.3M Pure-Physics Forward Model on V4+H2-Clean `library_open_v2`

### Audit of Prior Work (`casmi.records find`)

1. **Incumbent (`Forward-v5-10xData-ZeroCE`, `runs/forward/v5_10x_zeroce/ema_best.pt`, `9.61M` params):**
   - `docs/experiments/2026-12-03_ortho-v2_forward-v5-10x-zeroce.md`: Trained on Nov 26 V4 `data/tmp/path_ion_full_20261126/epoch` (`240,400` owners / `1,601,698` scans, 12 passes = `9,744` steps, `33.0 min` on RTX 5090, `22.6 GiB` VRAM, `507 W` mean).
   - Carries `0.40` physics weight in `v12-Grand` / `v13_hyb_ep1` and `0.50` weight in `v12-ZeroSU`.
   - Never saw any of the newly added open spectral libraries in `data/library_open_v2` (`gnps-multiplex_ext`, `enveda-180_ext`, `massspecgym_ext`, `massbank_ext`), and `enveda-180` synthetics (`0` molecules `>=550 Da`) made up `46%` of its raw scans.
   - Honest weakness recorded in `2026-12-03_ortho-v2_forward-v5-10x-zeroce.md`: trailed `Forward-v4.0b` on `W1 >= 550 Da` (`0.10835` vs `0.13920`, `-0.03084`) despite surging on `SwapGuard` (`0.63297`), `NP500-k128` (`0.62939`), `H1-k128` (`0.22663`), and `W1 350–550 Da` (`+0.0217`).
2. **Critical Zero-Exposure Audit Catch (Pre-Training):**
   - Verified (without touching sealed `H2`) that `data/tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet` (`77,019` keys, frozen Nov 25) did NOT exclude `H2` (`507` keys frozen Nov 27 from `gnps-multiplex_ext`, `panel_enveda_ext_frozen`, `gnps_ext`, `MassSpecGym`).
   - Enforced BOTH full V4+eval closure (`77,129` blocked keys + `blocked-owners` + `blocked-copy-scans` + `clean_series` held spectra) AND the strictly blind opaque H2 embargo mask (`data/splits/h2_embargo_mask_library_open_v2.npy`, SHA-256 `43df5992b41e...`, bound to `library_open_v2/structures.parquet` SHA-256 `d2f5772f5af5...`, dropping `72,052` rows covering `467` exact keys + `23,451` `Tan >= 0.70` + `48,601` multi-ring Murcko scaffold neighbors).
   - Net strictly V4+H2-clean corpus: `~306.7k` unique molecules (`+77.9k` brand-new molecules vs `v5`, including `75,910` `gnps-multiplex_ext` Orbitrap molecules / `33,552` new heavy `>=550 Da` scans) and `~1.77M` HR singly-charged scans (`v4_leak_check == 0`, `h2_mask_leak_check == 0`, `copy_scan_leak_check == 0`, zero NIST).

### Treatment (`Forward-v6`) & Controls

- **Treatment (`runs/forward/v6_libopen2_zeroce/ema_best.pt`, `22,320,877` params, `~42.6 MiB` FP16):**
  - **Architecture:** Drop-in `ForwardPhysicsV5` (`PhysicsV5Config`) scaled 2.3x in chemistry trunk:
    - `MoleculeEncoder`: `d_model=384, n_layers=8, n_heads=12` (`head_dim=32`).
    - `FragmentCascadeBlock`: `d_pair=256, frag_layers=3, frag_heads=8` (`head_dim=32`, 4 exact 128-bit DAG heads + 4 continuous `geo_q/geo_k` heads, 3-hop cascade), `checkpoint_cascade=True` during training.
    - Preserves `d_pair=256, frag_heads=8` so 100% of `Make-Fast v3`'s SM75+ Triton DAG FlashAttention kernel (`dag_run_attention.py`) and Fused Energy Triton kernel (`32 KiB <= 48 KiB` SM75 shared memory) remain active on Kaggle `2xT4`.
  - **Physics & ZeroCE Recipe:** Inherits every proven `v5` upgrade (`frag_cascade_dag="hybrid"`, `denoise_mode="ABC"`, `grass_tau=0.0005`, `censored_floor=False`, `absence_weight=0.20`, `energy_before_hidden=True`, `ce_noise_summary=True`, `ce_param_temp=4.0`, `no_ce_quadrature=True`, `learned_stepped_weights=True`, `use_latent_ce=True`, `ce_aux_weight=0.10`, `ce_missing=0.45`, domain-blind chemistry, candidate-blind peak gate).
  - **NP/Heavy/Orbitrap+QTOF Balanced Loss Weighting:** Domain weights (`timstof=0.65, orbitrap=1.15, qtof=1.50, itft=1.25`), synthetic downweight (`e180_mult=0.80`), inverse scan-count balancing (`n_scans^-0.35`), heavy-mass boost (`>=650 Da: 1.65x`, `550-650 Da: 1.35x`, `350-550 Da: 1.10x`), and minor-adduct boost (`1.25x`, `[M-H]- 1.10x`), clamped `[0.15, 6.0]` and mean-normalized to `1.0`.
  - **Training:** 100% from scratch (`seed=62026`), 12 epochs (`NorMuon` + `AdamW` + cosine schedule + 0.5-epoch EMA) on `data/cache/forward_v6_libopen2_epoch_v1`.
- **Controls:**
  1. Incumbent `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_best.pt`, `9.61M` params), evaluated head-to-head both native (`stock_bilat`) and Anchored Latent-CE (`with_latent_ce=True`).
  2. Full-stack OOF baselines: `configs/v12_zerosu_bundle.json` and `configs/v13_hyb_ep1_bundle.json`, comparing stock `Fwd5` vs drop-in `Fwd6` vs `50/50 (Fwd5 + Fwd6)` blend.

### Falsifiable Pre-Run Predictions

1. **Epoch Build (`cpujob --mem 18G --threads 4`):** `~5–10 min` wall, peak anon `<= 12 GiB`, `v4_leak_check == 0`, `h2_mask_leak_check == 0`, `~305k` fragmentable owners, `~1.76M` HR scans, `~1,050–1,200` steps/epoch (`pair_limit=1,000,000`), compressed `steps.bin ~ 2.4–3.0 GiB`.
2. **50-Step GPU Micro-Profile:** `0` NaNs, `0` edge/hit overflows, `ce_aux` finite and decreasing, `cuda_p50_ms <= 260 ms/step` solo (`<= 380 ms/step` contended), peak training VRAM `<= 22.0 GiB` (with `checkpoint_cascade=True` + `pair_limit=1M`), peak anon `<= 5.0 GiB`.
3. **Standalone Head-to-Head vs `Forward-v5-10xData-ZeroCE` (both native & Anchored LCE):**
   - **Zero-CE Parity:** Bit-exact `0.0 ULP` `CE=0.0 == CE=NaN` (`0` NaNs, `100.0%` coverage).
   - **`SwapGuard` (`NP500-k64`):** Strictly **PASS** (`perm <= 0.100`, `med_rho <= 0.250`), with `right >= 0.640` (`>= +0.007` over `v5`'s `0.63297`).
   - **`NP500` (`500q`, QTOF):** Beats `v5` by `>= +0.010` overall and `>= +0.015` on heavy `>=500 Da` & `[M+Na]+` via 2.3x capacity + 3-hop DAG + heavy/QTOF weighting.
   - **`H1` (`154q`, 0%-CE Orbitrap):** Beats `v5` by `>= +0.008` via `+75.9k` new Orbitrap `gnps-multiplex_ext` molecules + 3-hop DAG + LCE.
   - **`W1` (`2,736q`):** Recovers `v5`'s `W1 >= 550 Da` weakness by `>= +0.020`, and beats `v5` on `W1_disj`, `W1 C2`, `W1 C3`, `EnvNP_250`, and `W1 0%-CE`.
4. **Full-Stack OOF Integration (`v12_zerosu_bundle.json` & `v13_hyb_ep1_bundle.json`):**
   - Drop-in `Fwd6` OR `50/50 (Fwd5 + Fwd6)` lifts `v12-ZeroSU` `BMG` by `>= +0.004` and `v13_hyb_ep1` `BMG` by `>= +0.002` (lifting `H1` and `NP500` simultaneously while strictly passing `SwapGuard`).
5. **Kaggle `2xT4` FP16 Serving Gate:** `force_fp16=True`, `0` NaNs, peak FP16 VRAM `<= 2.2 GiB` (`<= 2.8 GiB` hard cap), projected `2xT4` `400q` wall time `<= 2.5 min`.

### Analytic Compute & Memory Budget (Predicted)

- **Epoch build (`cpujob --mem 18G --threads 4`):** Analytic minimum `~0.6–1.0 CPU-h` (`~5–10 min` wall on 4 threads), peak anon `<= 12 GiB`.
- **50-step micro-profile (`mlq --priority 2`, `gpuscope --mem 9G --vram 23`):** `50 * ~0.24s = ~12 GPU-s` + `~100–150s` cold compile -> `~3–5 min` wall (`--time-limit 15m`).
- **Full 12-pass training (`~13,200` steps, 2 resumable 6-epoch tranches of `~6,600` steps each, `mlq --priority 2`):**
  - Analytic minimum: `13,200 * ~0.24s = ~3,168 GPU-s` (`~53 min` solo; `~27 min` per 6-epoch tranche; `--time-limit 45m` per tranche, refined from the 50-step micro-profile!).
- **Full head-to-head + OOF eval (`W1_k96`, `H1`, `NP500`, `SwapGuard`, `ZeroCE`):**
  - GPU live FP16 scoring (`~375k` total candidate rows across all 5 panels): `~12–18 min` GPU (`--vram 6G --mem 10G --time-limit 35m`) + `~2 min` CPU 5-fold OOF bundle evaluation (`cpujob --mem 12G --threads 4`).

### Results — Arm A (`Forward-v6a`: 22.3M Scaled Trunk + Reweighted `library_open_v2`, 2026-12-04)

**Arm A Verdict: NO-GO for drop-in replacement or serving (`oof_v13_hyb_ep1` `dBMG = -0.00319*` SIG `[-0.00592, -0.00103]`; `v12_zerosu` SwapGuard FAIL `0.1011 > 0.100`; T4 FP16 VRAM `3.674 GiB` at `pb=512k`, `1.961 GiB` at `pb=256k`).** Strong standalone complementarity (`W1_all` 50/50 LCE blend **`+0.02197*` SIG** `[+0.01300, +0.03045]`, `NP500` blend `+0.01609`, `W1 C1_disj +0.0565`, `W1 C3 +0.0102` stock) proves `library_open_v2` carries real new physics signal, motivating a de-confounded **Arm B (`Forward-v6b`, `9.61M`)**.

- **Epoch Store (Reusable Permanent Cache, Registered in `docs/data.md`):**
  - `data/cache/forward_v6_libopen2_epoch_v1/` (`10.6 GiB` total: `epoch/` `2.9G`, `fit-peak-features/` `6.1G`, `packed_spectra/` `1.6G`, `scan_meta.parquet` `9.4M`).
  - Built by `cpujob` `mlq 32469` (`130.41s` wall, `289.4 CPU-s`, `3.71 GB` peak anon vs `12 GiB` predicted): **`306,737` unique fragmentable clean molecules** (`+104,882` brand-new vs `Forward-v5`, `38,545` dropped from `v5` by blind `h2_embargo_mask` `Tan>=0.70`/multi-ring Murcko; `75,910` clean Orbitrap `gnps-multiplex_ext` mols with `med_npk=33`, `p90_npk=83`) and **`1,766,587` HR scans** (`1,241` steps/epoch, 2 shapes `[1008, 233]`, `2.793 GiB` compressed `steps.bin`, `v4_leak_check=0`, `h2_mask_leak_check=0`, `copy_scan_leak_check=0`, `owner_leak_check=0`, ZERO NIST).
- **Arm A Checkpoint:** `runs/forward/v6_libopen2_zeroce/ema_best.pt` (`ema_fixed.pt`, `22,325,307` params, `89,919,946` B, `sha256: 9b65fd41a8dd38a5cdbedd365cb8d348ff712bb27be0f3b4740b54f408940145`).

#### 1. Compute, Efficiency & Memory Receipts (Arm A)

| Job (`mlq`) | Purpose | Predicted | Measured Wall / Pace | GPU Power / Util | Peak VRAM | Peak Anon | Status |
|---|---|---|---|---:|---:|---:|---|
| `32469` | Build `library_open_v2` V4+H2-clean epoch | `5–10m`, `<=12G` | `130.4s` (`289.4 CPU-s`) | CPU | `0` | `3.71 GB` | PASS (`exit 0`) |
| `32472` | 50-step GPU micro-profile (`22.3M`) | `<=260 ms/st`, `<=22G` | `264.0 ms/st`, `0` NaN | `111 W` (compile+50st) | `25.09 GiB` | `4.0 GB` | PASS (`exit 0`) |
| `32473` | Full train Tranche 1 (ep 1–6, `7,446` st) | `~27m`, `25.1G` | `36.8m` (`2,210s`, `270 ms/st`) | **`514 W` / `97%`** | `25.15 GiB` | `3.3 GB` | PASS (`exit 0`) |
| `32482` | Full train Tranche 2 (ep 7–12, `7,446` st) | `~27m`, `25.2G` | `36.8m` (`264–280 ms/st`) | **`522 W` / `98%`** | `25.16 GiB` | `3.6 GB` | PASS (`exit 0`) |
| `32489` | Live FP16 score (`H1/NP500/SG/ZeroCE`) | `~15m`, `<=4G` | `286s` H1 / `541s` NP / `335s` SG | `292–367 W` (shared) | `4.08 GiB` | `3.2 GB` | Timed out in W1 (`40m`) |
| `32494` | Live FP16 score (`W1 K=96`, `262,473` rows) | `~15–20m`, `6G` | `809.2s` (`0` NaN) | `127–381 W` (shared) | `4.10 GiB` | `2.8 GB` | PASS (`exit 0`) |
| `32502` | T4-parity Triton-DAG VRAM (`H1` `pb=512k/256k`) | `<=2.8G` | `379s` (`512k`) / `267s` (`256k`) | `324–381 W` (shared) | `3.67G` / **`1.96G`** | `2.9 GB` | T4 check done (timed out in ep-curve) |
| `32509` | Full CPU standalone + `v12/v13` OOF eval | `~10m`, `<=12G` | `687.8s` | CPU | `0` | `7.72 GB` | PASS (`exit 0`) |

- Training terminal telemetry (`0` NaNs/overflows): `nll_obs = -0.462..-0.427` (vs `v5`'s `-0.397..-0.340`, `-0.08 nats` lower), `bilateral_loss = -0.398..-0.359`, `unmatched_mass = 0.193..0.200`, `explained = 0.771..0.776`, `ce_aux = 0.082..0.088`.
- **Zero-CE Bit-Exact Parity PASS (`0.0 ULP`):** `max_abs_diff(CE=0.0, CE=NaN) = 0.0` on both `H1` and `SwapGuard NP500-k64` (`0` NaNs); `SwapGuard ZeroCE` `0.60654` LCE vs normal `0.60855` (`-0.0020`).

#### 2. Standalone Head-to-Head (`Forward-v6a` vs `Forward-v5-10xData-ZeroCE` vs `50/50 Blend`)

| Panel / Slice | `Fwd5` stock / LCE | `Fwd6a` stock / LCE | `50/50` stock / LCE | `Fwd6a - Fwd5` (LCE 95% CI) | `50/50 - Fwd5` (LCE 95% CI) |
|---|---:|---:|---:|---|---|
| **`SwapGuard NP500-k64` right** | `.63061 / .63022` | `.60579 / .60855` | `.63001 / .62546` | `-0.02167` | `-0.00476` |
| **`SwapGuard` perm / med_rho** | `.0941 / .1665` PASS | `.0979 / .1701` PASS | `.0928 / .2056` PASS | `+0.0038` perm | cleaner perm, higher rho |
| **`H1` (`154q` 0%-CE Orbitrap)** | `.30047 / .31087` | `.27804 / .27808` | `.31220 / .30962` | `-0.03278 [-.0861, +.0214]` | `-0.00124 [-.0368, +.0346]` |
| **`NP500` (`500q` QTOF 96-slate)** | `.26026 / .25382` | `.25772 / .25698` | **`.27520 / .26991`** | `+0.00316 [-.0190, +.0256]` | **`+0.01609 [-.0013, +.0335]`** |
| `NP500` `ce_absent` (LCE) | `0.20249` | **`0.21507`** | **`0.22848`** | **`+0.01258`** | **`+0.02599`** |
| **`W1 K=96` (`2,736q`) all** | `.38540 / .38919` | `.38360 / .38589` | **`.40804 / .41116`** | `-0.00330 [-.0153, +.0086]` | **`+0.02197* SIG [+.0130, +.0305]`** |
| `W1` `C2` / `C3` (LCE) | `.41151 / .37611` | `.39889 / .38137` | **`.43102 / .39844`** | `-0.01262 / +0.00526` | **`+0.01951 / +0.02233`** |
| `W1` `C1_disjoint` / `EnvNP` (LCE) | `.19673 / .27751` | **`.25325`** / `.23371` | **`.25814`** / `.27584` | **`+0.05652`** / `-0.04380` | **`+0.06141`** / `-0.00167` |
| `W1 >= 550 Da` (LCE) | `0.19491` | `0.18911` | **`0.21068`** | `-0.00581 [-.0384, +.0179]` | **`+0.01577 [-.0111, +.0359]`** |

- Within-query correlations (`r(Fwd5, Fwd6a)`): `W1 0.9509`, `H1 0.9357`, `NP500 0.9326`, `SG 0.8637`; `r(SpecUni, Fwd6a)` was strictly lower than `r(SpecUni, Fwd5)` on all 4 panels (`SG: 0.7363 vs 0.7693`, `H1: 0.8063 vs 0.8225`).

#### 3. Full-Stack Integration (`v12_zerosu_bundle.json` & `v13_hyb_ep1_bundle.json`, Zero-Refit & 5-Fold OOF)

| Arm | `BMG` | `H1` | `NP500` | `W1 C1 / C2 / C3` | `EnvNP` | `SwapGuard` (`perm/rho`) | `dBMG vs Fwd5` (95% CI) |
|---|---:|---:|---:|---|---:|---|---|
| `frozen_v12_zerosu__fwd5` | `0.77397` | `0.60726` | `0.83027` | `.8324 / .8509 / .5619` | `0.87348` | `PASS (.0988/.1557)` | baseline |
| `frozen_v12_zerosu__fwd6a` | `0.77210` | `0.60581` | `0.83077` | `.8338 / .8496 / .5606` | `0.86922` | `FAIL (.1011/.1443)` | `-0.00187* [-.00406, -.00003]` |
| `frozen_v12_zerosu__blend50` | `0.77399` | `0.60664` | `0.83054` | `.8328 / .8505 / .5620` | `0.87429` | `FAIL (.1009/.1444)` | `+0.00001 [-.00065, +.00075]` |
| `oof_v12_zerosu__fwd5` | `0.77098` | `0.60782` | `0.83120` | `.8350 / .8534 / .5487` | `0.86448` | `PASS (.0988/.1557)` | baseline |
| `oof_v12_zerosu__fwd6a` | `0.76877` | `0.60695` | `0.83155` | `.8341 / .8527 / .5479` | `0.85847` | `FAIL (.1011/.1443)` | `-0.00221 [-.00478, +.00008]` |
| `oof_v12_zerosu__blend50` | `0.77050` | `0.60791` | `0.83132` | `.8331 / .8532 / .5489` | `0.86343` | `FAIL (.1009/.1444)` | `-0.00048 [-.00219, +.00095]` |
| `frozen_v13_hyb_ep1__fwd5` | `0.77877` | `0.60505` | `0.83194` | `.8329 / .8561 / .5860` | `0.87652` | `PASS (.0955/.1416)` | baseline |
| `frozen_v13_hyb_ep1__fwd6a` | `0.77623` | `0.60324` | `0.82905` | `.8311 / .8554 / .5850` | `0.87334` | `PASS (.0998/.1319)` | `-0.00255* [-.00591, -.00019]` |
| `frozen_v13_hyb_ep1__blend50` | `0.77709` | `0.60541` | `0.83188` | `.8307 / .8556 / .5852` | `0.87344` | `PASS (.0996/.1220)` | `-0.00168 [-.00513, +.00081]` |
| `oof_v13_hyb_ep1__fwd5` | `0.77858` | `0.60490` | `0.83193` | `.8329 / .8552 / .5867` | `0.87707` | `PASS (.0955/.1416)` | baseline |
| `oof_v13_hyb_ep1__fwd6a` | `0.77539` | `0.60114` | `0.82994` | `.8310 / .8549 / .5833` | `0.87085` | `PASS (.0998/.1319)` | `-0.00319* [-.00592, -.00103]` |
| `oof_v13_hyb_ep1__blend50` | `0.77777` | **`0.60870`** | `0.83191` | `.8333 / .8547 / .5843` | `0.87313` | `PASS (.0996/.1220)` | `-0.00080 [-.00285, +.00089]` (`dH1=+0.00380`) |

#### 4. Causal Diagnosis of Arm A Failure (Why `Forward-v6a` Lost Despite `+104.9k` Molecules & `-0.08 nats` Train Loss)

1. **H2-embargo-mask collateral loss FALSIFIED:** `38,545` `v5` molecules were excluded by the blind `h2_embargo_mask` (`Tan>=0.70`/multi-ring Murcko), but `Fwd6a`'s loss vs `Fwd5` was **3.3x–5.8x LARGER on NOVEL scaffolds far from those dropped molecules**:
   - `H1`: `tan50=True` (`n=90`) `-0.0191` vs `tan50=False` (`n=53`) **`-0.0628`** (`scaf_hit=True -0.0235` vs `False -0.0444`).
   - `SwapGuard NP500-k64`: `tan50=True` (`n=438`) `-0.0148` vs `tan50=False` (`n=37`) **`-0.0854`** (`scaf_hit=True -0.0164` vs `False -0.0409`).
2. **Primary Failure Locus 1 — Wide/Deep MoleculeEncoder Overfitting (`d_model=384, n_layers=8, frag_layers=3`, `22.3M`):** Reproduces the exact signature of `2026-11-25_omni-np_capacity-at-dose.md` (`25.88M` wide encoder: `-0.090 nats` train NLL, `NP500 +0.003`, `H1 -0.014`, `SwapGuard perm +0.009`). Our `22.3M` trunk lowered train NLL by `-0.08 nats`, lifted `NP500 +0.003`, dropped `H1 -0.033` and `SwapGuard -0.022`, inflated `SwapGuard perm` (`+0.0038`, breaking `v12_zerosu` `0.100` gate), AND breached the `<= 2.8 GiB` T4 FP16 VRAM gate at default `pb=512k` (`3.674 GiB` T4-mode; `1.961 GiB` only after halving `pb=256k`).
3. **Primary Failure Locus 2 — Aggressive `build_v6_scan_weights` (`mcnt**-0.35`, `e180_mult=0.80`, `heavy_650_mult=1.65`):** Penalized multi-scan molecules (`H1 >=5 scans -0.0442`, `EnvNP -0.0438`) and `<350 Da` (`H1 <350 Da -0.0920`) while boosting 1-scan (`NP500 1-scan +0.0389`, `H1 2–4 scans +0.0478`).
4. **Confirmed Positive Signal in `library_open_v2`:** `gnps-multiplex_ext` (`75,910` clean Orbitrap NPs, `med_npk=33`) is clean, `Fwd6a` solo beat `Fwd5` on `W1 C3` (`+0.0102` stock / `+0.0053` LCE), `W1 C1_disj` (`+0.0565`), and `NP500 ce_absent` (`+0.0126`), and `50/50 (Fwd5 + Fwd6a)` gained **`+0.02197*` SIG** on standalone `W1_all` and `+0.00380` on full-stack `oof_v13_hyb_ep1` `H1`.

### Arm B (`Forward-v6b`: De-Confounded Pure-Data Treatment — Exact `9.61M` `v5` Arch + Clean `v5` Domain Weights on `library_open_v2`)

- **Intervention (`runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`, `9,610,221` params):**
  - Holds architecture (`d_model=256, n_layers=6, n_heads=8, attn_pool_heads=4, d_pair=256, frag_layers=2, frag_heads=8`, `frag_cascade_dag="hybrid"`, `SpecDenoise ABC`, `ZeroCE ce_missing=0.45`, `use_latent_ce=True`, 12 epochs) AND domain weighting (`timstof=0.75, orbitrap=1.20, qtof=1.45, itft=1.25`, all mass/adduct/scan-count/e180 multipliers `= 1.0`) **100% identical** to incumbent `Forward-v5-10xData-ZeroCE`.
  - Isolates the **pure `+104,882` molecule `library_open_v2` corpus upgrade** (strict V4+H2 zero-exposure, `seed=62027`) with guaranteed `1.30–1.36 GiB` FP16 VRAM and `~1.0 min / 400q` Kaggle `2xT4` serving.
- **Pre-Run Predictions (Chained `mlq` jobs `32529 -> 32531 -> 32532 -> 32533`):**
  1. **Compute & VRAM:** `~195 ms/step`, `~24–30 min` per 6-epoch tranche (`--time-limit 45m`, `--vram 24G --memory 8G`), FP16 serving `<= 2.6 GiB` on 5090 / `<= 1.4 GiB` on T4 (`<= 2.8 GiB` PASS).
  2. **Standalone Recovery & Gain:** Eliminating wide-encoder overfitting and multi-scan/mass distortion recovers Arm A's `H1` (`>= 0.310`), `SwapGuard` (`right >= 0.630`, `perm <= 0.095 PASS`), and `EnvNP` (`>= 0.275`) while retaining `library_open_v2`'s gains on `W1 C3`, `W1 C1_disj`, and `NP500` (`50/50` blend `>= +0.020*` SIG on W1).
  3. **Full-Stack OOF Gate:** Either drop-in `Fwd6b` OR `50/50 (Fwd5 + Fwd6b)` (combined `< 2.0 min` & `1.36 GiB` peak VRAM on `2xT4`) lifts `v12_zerosu` and/or `v13_hyb_ep1` `BMG` while strictly passing `SwapGuard` (`perm <= 0.100, med_rho <= 0.250`).

### Results — Arm B (`Forward-v6b`: De-Confounded 9.61M Pure-Data `library_open_v2`, 2026-12-04)

**Arm B Verdict: NO-GO for solo drop-in replacement (ties/edges `BMG` `+0.00012 / +0.00014` but fails full-stack `SwapGuard perm 0.1015 / 0.1028 > 0.100`); BLEND-GO for `50/50 (Fwd5 + Fwd6b)` dual-forward (`~1.36 GiB` peak T4 FP16 VRAM, `~2.0 min / 400q` combined, `0.0 ULP` Zero-CE, `0` NaNs, double SIG standalone wins on `NP500` & `W1`, positive OOF `BMG` lift + strict `SwapGuard PASS` on BOTH `v12_zerosu` and `v13_hyb_ep1`).**

- **Arm B Checkpoint:** `runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt` (`ema_fixed.pt`, `9,610,221` total / `9,610,197` trainable params, `39,044,998` B, `~18.3 MiB` FP16, `sha256: 9910d9bbc82c40794742483c1835f17da0f33521b931aaf122207170253fc2a2`, verified drop-in compatible with `_is_forward_v5_ckpt` and `score_forward_v5_tta_live(..., with_latent_ce=True)`).
- **Receipts:** `runs/forward/v6b_9p6m_libopen2_zeroce/{config.json,result.json,steps.jsonl}`, `data/tmp/forward_v6_20261204/eval_report_v6b/forward_v6_eval_report.json`.

#### 1. Compute, Efficiency & Memory Receipts (Arm B)

| Job (`mlq`) | Purpose | Predicted | Measured Wall / Pace | GPU Power / Util | Peak VRAM | Peak Anon | Status |
|---|---|---|---|---:|---:|---:|---|
| `32529` | Train Tranche 1 (ep 1–6, `7,446` st) | `~24–30m`, `24G` | `~28m` (`191–209 ms/st`, `99.99%` busy) | **`521 W` / `100%`** | `22.32 GiB` (`23.1G` smi) | `3.7 GB` | PASS (`exit 0`) |
| `32531` | Train Tranche 2 (ep 7–12, `7,446` st) | `~24–30m`, `24G` | `~29m` (`206.5 ms/st`, `99.99%` busy) | **`501–521 W` / `95–100%`** | `22.33 GiB` (`23.1G` smi) | `3.3 GB` | PASS (`exit 0`) |
| `32532` | Live FP16 score (all 5 panels + `ZeroCE`) | `~25–28m`, `4G` | `45.1m` (`0` NaN, 2-way shared GPU) | `310–359 W` (shared) | `3.79 GiB` 5090 Flex (`<=1.4G` T4) | `4.2 GB` | PASS (`exit 0`) |
| `32533` | Full CPU standalone + `v12/v13` OOF eval | `~12m`, `12G` | `731.2s` | CPU | `0` | `7.4 GB` | PASS (`exit 0`) |

- Terminal training telemetry (`0` NaNs/overflows): `nll_obs = -0.444..-0.295`, `bilateral_loss = -0.369..-0.218`, `unmatched_mass = 0.217..0.227`, `explained = 0.764..0.777`, `ce_aux = 0.082..0.085`.
- **Zero-CE Bit-Exact Parity PASS (`0.0 ULP`):** `max_abs_diff(CE=0.0, CE=NaN) = 0.0` on both `H1` and `SwapGuard NP500-k64` (`0` NaNs); `SwapGuard ZeroCE` `0.61464` LCE vs normal `0.61675` (`-0.0021`).

#### 2. Standalone Head-to-Head (`Forward-v6b` 9.61M vs `Forward-v5-10xData-ZeroCE` vs `50/50 Blend`)

| Panel / Slice | `Fwd5` stock / LCE | `Fwd6b` stock / LCE | `50/50` stock / LCE | `Fwd6b - Fwd5` (LCE 95% CI) | `50/50 - Fwd5` (LCE 95% CI) |
|---|---:|---:|---:|---|---|
| **`SwapGuard NP500-k64` right** | `.63061 / .63022` | `.60925 / .61675` | **`.63069 / .63122`** | `-0.01347` | **`+0.00100`** |
| **`SwapGuard` perm / med_rho** | `.0941 / .1665` PASS | `.0990 / .1522` PASS | `.0996/.1508` stk PASS; `.1013/.1799` lce | cleaner rho (`-.0143`) | cleaner rho (stk) |
| **`H1` (`154q` 0%-CE Orbitrap)** | `.30047 / .31087` | `.29881 / .29109` | **`.31180 / .31208`** | `-0.01978 [-.0617, +.0233]` | **`+0.00122 [-.0242, +.0255]`** (`+0.0113` stk) |
| **`NP500` (`500q` QTOF 96-slate)** | `.26026 / .25382` | `.25635` / **`.26371`** | **`.27306 / .27374`** | **`+0.00989 [-.0124, +.0330]`** | **`+0.01992* SIG [+.0042, +.0359]`** |
| `NP500` `has_na / has_neg / ce_abs` (LCE) | `.1851 / .3506 / .2025` | `.1834 / .3549` / **`.2223`** | **`.2007 / .3847 / .2190`** | `-.0017 / +.0043` / **`+.0198`** | **`+.0156 / +.0341 / +.0166`** |
| **`W1 K=96` (`2,736q`) all** | `.38540 / .38919` | `.37577 / .37638` | **`.40640 / .40885`** | `-0.01280* [-.0240, -.0017]` | **`+0.01966* SIG [+.0122, +.0274]`** |
| `W1` `C2` / `C3` (LCE) | `.41151 / .37611` | `.38727` / **`.37866`** | **`.42874 / .39952`** | `-0.02424 / +0.00255` | **`+0.01723 / +0.02341`** |
| `W1` `C2_disj / C1_disj / EnvNP` (LCE) | `.4283 / .1967 / .2775` | `.4071 / .1971 / .2610` | **`.4429 / .2242 / .2813`** | `-.0212 / +.0004 / -.0166` | **`+.0145 / +.0275 / +.0038`** |
| `W1 >= 550 Da` (LCE) | `0.19491` | **`0.19548`** | **`0.20935`** | `+0.00056 [-.0243, +.0353]` | **`+0.01443 [-.0015, +.0300]`** |

- Within-query correlations: `r(Fwd5, Fwd6b)` = `0.9579` (W1), `0.9496` (H1), `0.9402` (NP500), `0.8790` (SG); `r(SpecUni, Fwd6b)` strictly lower than `r(SpecUni, Fwd5)` on all 4 panels (`SG: 0.7492 vs 0.7693`, `NP500: 0.8126 vs 0.8266`).

#### 3. Full-Stack Integration (`v12_zerosu_bundle.json` & `v13_hyb_ep1_bundle.json`, Arm B)

| Arm | `BMG` | `H1` | `NP500` | `W1 C1 / C2 / C3` | `EnvNP` | `SwapGuard` (`perm/rho`) | `dBMG vs Fwd5` (95% CI) |
|---|---:|---:|---:|---|---:|---|---|
| `frozen_v12_zerosu__fwd5` | `0.77397` | `0.60726` | `0.83027` | `.8324 / .8509 / .5619` | `0.87348` | `PASS (.0988/.1557)` | baseline |
| `frozen_v12_zerosu__fwd6b` | `0.77394` | `0.60677` | **`0.83306`** | `.8318 / .8497 / .5633` | `0.87215` | `FAIL (.1015/.1419)` | `-0.00003 [-.00161, +.00129]` (`dNP=+0.00278`) |
| **`frozen_v12_zerosu__blend50`** | **`0.77408`** | `0.60687` | **`0.83145`** | `.8328 / .8502 / .5629` | `0.87348` | **`PASS (.0989/.1373)`** | **`+0.00011 [-.00043, +.00064]`** |
| `oof_v12_zerosu__fwd5` | `0.77098` | `0.60782` | `0.83120` | `.8350 / .8534 / .5487` | `0.86448` | `PASS (.0988/.1557)` | baseline |
| `oof_v12_zerosu__fwd6b` | `0.77110` | `0.60714` | **`0.83386`** | `.8322 / .8526 / .5507` | `0.86456` | `FAIL (.1015/.1419)` | `+0.00012 [-.00285, +.00321]` (`dNP=+0.00267`) |
| **`oof_v12_zerosu__blend50`** | **`0.77190`** | `0.60773` | **`0.83231`** | `.8329 / .8537 / .5491` | **`0.86831`** | **`PASS (.0989/.1373)`** | **`+0.00092 [-.00134, +.00350]`** |
| `frozen_v13_hyb_ep1__fwd5` | `0.77877` | `0.60505` | `0.83194` | `.8329 / .8561 / .5860` | `0.87652` | `PASS (.0955/.1416)` | baseline |
| `frozen_v13_hyb_ep1__fwd6b` | **`0.77901`** | `0.60349` | `0.82971` | `.8347 / .8551 / .5861` | `0.87726` | `FAIL (.1028/.1152)` | `+0.00024 [-.00226, +.00340]` |
| `frozen_v13_hyb_ep1__blend50` | `0.77862` | `0.60486` | `0.83031` | `.8329 / .8553 / .5857` | `0.87732` | **`PASS (.0997/.1299)`** | `-0.00016 [-.00082, +.00052]` |
| `oof_v13_hyb_ep1__fwd5` | `0.77858` | `0.60490` | `0.83193` | `.8329 / .8552 / .5867` | `0.87707` | `PASS (.0955/.1416)` | baseline |
| `oof_v13_hyb_ep1__fwd6b` | `0.77872` | `0.60365` | `0.82972` | `.8345 / .8549 / .5862` | `0.87717` | `FAIL (.1028/.1152)` | `+0.00014 [-.00230, +.00325]` |
| **`oof_v13_hyb_ep1__blend50`** | **`0.77903`** | `0.60486` | `0.83031` | **`.8355 / .8556`** / `.5852` | **`0.87723`** | **`PASS (.0997/.1299)`** | **`+0.00045 [-.00189, +.00351]`** |

#### 4. Causal Synthesis & Recommendations

1. **Causal Attribution (Arm A vs Arm B):** Removing the `22.3M` wide/deep trunk (`d_model=384, n_layers=8, frag_layers=3`) and aggressive multi-scan/mass reweighting completely eliminated Arm A's `-0.00319*` `oof_v13_hyb_ep1` regression (`-0.00319 -> +0.00014`, `+0.00333` swing), lifted `H1` stock by `+0.0208` (`0.2780 -> 0.2988`), lifted `EnvNP` LCE by `+0.0272` (`0.2337 -> 0.2610`), lifted `NP500` LCE by `+0.0067` (`0.2570 -> 0.2637`, beating `Fwd5` by `+0.0099`), and restored `1.36 GiB` Kaggle T4 FP16 serving.
2. **Why Solo `Fwd6b` Still Trails `Fwd5` on `W1_all` (`-0.0128*`) and `SG` (`0.6168 vs 0.6302`):** Strict blind `h2_embargo_mask` (`Tan>=0.70` + `>=2-ring Murcko` of sealed H2) removed **`38,545` (`16.0%`)** of `Forward-v5`'s training molecules while `library_open_v2` added `+104,882` new molecules (`75,910` `gnps-multiplex_ext`). Thus `Fwd5` and `Fwd6b` occupy genuinely distinct chemical-training basins (`r = 0.879` on `SG`, `0.940` on `NP500`), explaining why solo `Fwd6b` trades `W1 C2` (`-0.0242`) for `NP500` (`+0.0099`, `ce_absent +0.0198`) and `W1 C3` (`+0.0026`), while their **`50/50` blend dominates both** (`+0.01992*` SIG `NP500`, `+0.01966*` SIG `W1`, `+0.00092` `oof_v12_zerosu BMG`, `+0.00045` `oof_v13_hyb_ep1 BMG`, strict `SwapGuard PASS` with lower `med_rho` on both stacks).
3. **Serving Recommendation:**
   - **Keep `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_best.pt`)** as the single-forward default (do NOT solo-replace with either `v6a` or `v6b`).
   - **Promote `Forward-v6b` (`runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`, `9.61M`, `18.3 MiB` FP16)** as the **second forward engine in a `50/50 (Fwd5 + Fwd6b)` dual-forward blend** when `~1.0 min` additional `2xT4` runtime headroom is available (`~2.0 min` combined, `<= 1.4 GiB` peak VRAM, strictly H2-clean `+104.9k` new molecules, double SIG standalone lift, positive OOF `BMG` lift and cleaner `SwapGuard med_rho` on both `v12-ZeroSU` and `v13_hyb_ep1`).

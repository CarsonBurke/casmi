---
date: 2026-12-04
line: isoformer
arm: e2e-v3-libopen2-zeroce
status: completed
result: NO-GO (keep E2E-v2-10xData-ZeroCE): both v3.0 (8k weighted, SG perm=0.10405 FAIL, rho=0.1815) and v3.1 (4.5k uniform + s3_perm=0.60, SG perm=0.10626 FAIL, right=0.62678 vs v2 0.64389, rho=0.1707; v31_1500/3000/soup50 all regress SG) fail hard SwapGuard and lose full-stack BMG (v12_zerosu OOF -0.00106 SG FAIL 0.1026; v13_hyb_ep1 OOF -0.00271; blend50 -0.00124); despite real standalone live-RAG gains on NP500 (+0.01702 to 0.29916), EnvNP_stepped (+0.02086 via ce_multi_fourier), C3_np (+0.02431), H1 (+0.00645), and 50/50 standalone SIG on H1 (+0.02768*), NP500 (+0.01727*), W1 (+0.00760*); T4 FP16 VRAM 3.402 GiB <= 3.8 GiB & 0.0 ULP CE<=0==NaN verified; root cause diagnosed (2.23x gnps-multiplex vs kmine2/pool FP complexity asymmetry + s3_perm=0.60 omni_r_scale collapse + H2-embargoed s3_rag halving c1_disjoint -0.05333)
topics: architecture, omni, forward-model, neural-ranker, training-recipe, shortcut-leakage, np-chemistry, instrument-shift, spectrum-density, kaggle-serving
code: src/casmi/isoformer/model.py, scripts/e2e_v3/chained_store.py, scripts/e2e_v3/build_libopen2_pack.py, scripts/e2e_v3/train_e2e_v3.py, scripts/e2e_v3/eval_e2e_v3.py, tests/test_e2e_v3.py
runs: runs/isoformer/e2e_v3_libopen2_zeroce
scratch: data/tmp/e2e_v3_20261204
---

## 2026-12-04 · Pre-Run Registration: `E2E-v3` (`library_open_v2` + `ce_multi_fourier` + Blind H2+V4 Zero-Exposure)

### Prior Evidence Audited (`casmi.records find`)
1. **`docs/experiments/2026-12-03_isoformer_e2e-v2-10x-zeroce.md` (Incumbent `E2E-v2-10xData-ZeroCE`, `runs/isoformer/e2e_v2_10x_zeroce/best.pt`, `63 MiB`, `0.25` weight in `v12-Grand`/`v13_hyb_ep1`, `0.35` in `v12-ZeroSU`):**
   - Trained only `4,000` steps (`14.4k` `10x_s3` bags + `4.8k` `10x_donor` queries = `<8%` of 1 epoch on Nov-26 `235k` owners, plus only `800` steps of `s3_rag`), never seeing the `+77.9k` brand-new clean real molecules (`gnps-multiplex_ext` heavy stepped-CE Orbitrap natural products, `enveda-180_ext`, `massspecgym_ext`, `massbank_ext`) in `data/library_open_v2`.
   - Passed SwapGuard solo (`perm=0.09554`, `rho=0.10306`, FP16 `3.18–3.52 GiB` at `K=64`) and beat `E2E v10.2` on live Zero-CE `H1` (`+0.01909`), `NP500` (`+0.00797`), `NP500-ZeroCE` (`+0.01496`, zero CE-drop), and `SEv2-5m-V25` 3-eng fusion (`+0.00525` to `0.76492`), while noting `s3_rag` (`20%` of 4k steps) under-trained `library.*` (`+0.0028` RAG lift vs `v10.2`'s `+0.0103`).
2. **`docs/experiments/2026-12-03_physics_top8-tautomer-and-stepped-ce.md` (`fast_v2_step_e3_nan`):**
   - Proved `IsoFormer._ce_features` collapsed stepped scans `[20, 40, 60]` to scalar `mean=40` Fourier features (`scalar_40 == stock` on `EnvNP` stepped `0.36958 vs 0.36926`), so `fast_v2_step_e3_nan` TTA recovered `+0.01405..+0.01979* SIG` on `EnvNP` stepped (`158q`) and `+0.01085* SIG` across pooled `349q` stepped NPs.
   - Pre-run audit of `library_open_v2` revealed **`100.0%` (`212,918 / 212,918`) of `gnps-multiplex_ext` scans and `31.92%` (`563,909 / 1,766,587`) of all clean `library_open_v2` scans are stepped-CE**!
3. **`docs/experiments/2026-12-04_speed_make-fast-v3-stageb.md` (`Make-Fast v3`):**
   - Accelerated live FP16 `E2E-v2` serving by `6.00x–6.77x` (`63.9s -> 9.2s` on 32q H1, `0/32` Top-25 flips) via SM75+ Triton Flash Run Attention + zero-collision deterministic `scatter_unique` + `E2E-TTA` zero-recompute.
4. **Pre-run zero-exposure audit catches:**
   - `lists-s3-strict` (`s3_rag`) contained `969` bags whose `truth_key` and `3,557` bags whose candidates overlapped the blind opaque H2 embargo mask (`data/splits/h2_embargo_mask_library_open_v2.npy`, `72,052` keys). Fixed by unioning all `72,052` blind H2-embargoed keys with all V4+eval blocked keys and filtering **every** positive owner, **every** `kmine2/universe` rival, **every** Tanimoto-hard rival, **every** donor group, AND **every** `s3_rag` batch (`2,360 / 5,070` 100% clean batches) -> `v4_leak_check == 0`, `h2_mask_leak_check == 0`, `copy_scan_leak_check == 0`, `owner_leak_check == 0`.
   - Zero-copy `ChainedPackedStore(switch-pack/packed, extra_packed)` + `_LazySpectra` (reusing read-only `data/cache/forward_v6_libopen2_epoch_v1/packed_spectra` and `mol_cache()`, 0 RDKit) avoids duplicating `94 GB` of `switch-pack/packed` and avoids duplicating `~1.8 GB × workers` of spectrum memmaps in DataLoader workers.

### Treatment (`E2E-v3`) vs Controls
- **Treatment (`runs/isoformer/e2e_v3_libopen2_zeroce/best.pt`, `63 MiB`, 100% drop-in compatible):**
  1. Warm-start from `E2E-v2-10xData-ZeroCE` (`runs/isoformer/e2e_v2_10x_zeroce/best.pt`), bound to base `runs/omni/omni-np/v5-cascade/ema_5176.pt` (`sha256: 12f3d221...`), preserving exact `d_model=256, n_heads=8, q_layers=3, ax_layers=3` so FP16 VRAM stays `<= 3.8 GiB` at `K=64` and `Make-Fast v3` + `fast_v2_step_e3_nan` run unmodified.
  2. Enable opt-in `ce_multi_fourier=True` in `IsoFormer._ce_features` (exact multi-energy Fourier superposition `(phi(e_0)+...+phi(e_{n-1}))/n` on stepped scans, `0.0 ULP` bit-identical on single-CE and `CE<=0 == NaN` scans, `0.0 ULP` default parity for legacy `ce_multi_fourier=False` checkpoints).
  3. Train for `10,000` steps (`2.5x` `E2E-v2`) with `NorMuon + AdamW` (`lr=1.5e-4, muon_lr=1.5e-3, backbone_lr_scale=0.20, backbone_emission_lr_scale=0.08, backbone_l2_sp_weight=0.001, ema_decay=0.997`), interleaving:
     - `55% 10x_s3`: Full blind H2+V4-clean `library_open_v2` (`~306.7k` owners, `~1.77M` scans), balanced NP/heavy/Orbitrap+QTOF sampling (`timstof=0.55, orbitrap=1.15, qtof=1.65, itft=1.25`, `enveda-180 *= 0.70`, `>=650 Da *= 1.55`, `550-650 Da *= 1.30`, `350-550 Da *= 1.10`, minor adduct `*= 1.15`), `100.0%` CountFP coverage, Top-24 Tanimoto same-formula hard rivals across ALL `306.7k` owners, `SpecDenoise ABC`, `ce_drop_prob=0.45`, proven SwapGuard `s3_r_iso_perm_loss (0.25, p_sd_floor=0.05, var_weight=1.0, truth_weight=1.25, z_clip=0.0)` + `s3_con_perm_gauge (0.20)`.
     - `20% 10x_donor`: Donor-centred same-formula units across `~27.4k` `k>=2` formula groups covering `~283k` structures (exact algebraic prior cancellation on old + new NP chemistry).
     - `25% s3_rag`: Strictly H2+V4-clean `lists-s3-strict` batches (`clean_s3_batches.npy`) with `LibrarySidecar v3` + `topology` + `route_events="live"` + `lib_aux=0.30` + `s3_r_iso_perm_loss=0.25` (`3.1x` more RAG updates than `E2E-v2`).
- **Controls:**
  1. Frozen incumbent `E2E-v2-10xData-ZeroCE` (`runs/isoformer/e2e_v2_10x_zeroce/best.pt`) under identical `fast_v2_step_e3_nan` (`force_fp16=True`, live `LibrarySidecar v3` on `H1`/`NP500`/`W1 K=96` & `NoRAG` on `SwapGuard`/`ZeroCE`).
  2. Full-stack OOF bundles `configs/v12_zerosu_bundle.json` (Zero-`SpecUni`) and `configs/v13_hyb_ep1_bundle.json`: stock `E2E-v2` vs drop-in `E2E-v3` vs `50/50 (E2E-v2 + E2E-v3)` blend (both zero-refit frozen drop-in AND strict 5-fold family-grouped OOF refit).

### Falsifiable Pre-Run Predictions & Hard Gates
1. **Hard SwapGuard Gate (MUST PASS):** `NP500-k64` (`fast_v2_step_e3_nan`, FP16) `perm <= 0.100` (predicted `<= 0.098`) and `median_rho <= 0.250` (predicted `<= 0.14`), with `right >= 0.652` (`>= +0.006` over `E2E-v2`'s `0.6458`).
2. **Bit-Exact Zero-CE & T4 Serving Gate:** `0.0 ULP` `CE<=0 == NaN`, `0` NaNs across all panels, peak FP16 VRAM `<= 3.8 GiB` at `K=64` (predicted `3.18–3.52 GiB`), identical wall time under `Make-Fast v3` (`~2.5–3.5 min / 400q` on 5090 / `~5–7 min` on 2xT4).
3. **Standalone Head-to-Head vs `E2E-v2-10xData-ZeroCE` (`fast_v2_step_e3_nan`, FP16):**
   - **`H1` (`154q`, 0%-CE Orbitrap):** `>= +0.010` MRR@25 (driven by `+75.9k` new Orbitrap `gnps-multiplex_ext` molecules + `2.5x` steps + `3.1x` RAG training).
   - **`NP500` (`500q`, QTOF) & `NP500-ZeroCE`:** `>= +0.008` overall, `>= +0.012` on heavy `>=500 Da` & `[M+Na]+`, and near-zero `ZeroCE` degradation.
   - **`W1 K=96` (`2,736q`):** Beats `E2E-v2` on `strict_2736` (`>= +0.008`), `disj_1713` (`>= +0.010`), `EnvNP_250` stepped & all (`>= +0.010` via `ce_multi_fourier` + stepped-CE corpus), `W1 C2`, and `W1 C3`.
4. **Full-Stack OOF Integration (`v12_zerosu_bundle.json` & `v13_hyb_ep1_bundle.json`):**
   - Drop-in `E2E-v3` OR `50/50 (E2E-v2 + E2E-v3)` lifts `v12-ZeroSU` `BMG` by `>= +0.003` and `v13_hyb_ep1` `BMG` by `>= +0.0015` while strictly passing `SwapGuard`.
- **Falsifier / NO-GO trigger:** If `E2E-v3` fails `SwapGuard` (`perm > 0.100` or `rho > 0.250`), exceeds `3.8 GiB` FP16 VRAM at `K=64`, has non-zero `CE<=0 == NaN` diff or NaNs, or fails to beat `E2E-v2` standalone AND inside `v12-ZeroSU` / `v13_hyb_ep1` (drop-in or 50/50), record honest NO-GO and diagnose.

### Analytic Compute & Memory Budget (Predicted)
- **Pack build (`cpujob --mem 18G --threads 4`, `mlq 32526`):** `~2–4 min` wall (`~0.2 CPU-h`), peak anon `<= 12 GiB`, `~2.1 GB` on disk (`extra_packed` + `row_to_cache.npy` + `libopen2_bag_source.npz`).
- **50-step GPU micro-profile (`mlq --priority 2`, `gpuscope --mem 12G --vram 23`):** `50 * ~0.35s = ~18 GPU-s` + `~60–90s` warm compile -> `~2–3 min` wall (`--time-limit 15m`), predicted peak anon `<= 6 GiB`, peak VRAM `<= 21 GiB`, `0` NaNs, `0` edge overflows.
- **Full `10,000`-step training (`mlq --priority 2`, refined from 50-step profile):** analytic minimum `10,000 * ~0.33s = ~3,300 GPU-s` (`~55 min` wall; run in 2 safe resumable `5,000`-step tranches of `~28 min` each with `--time-limit 50m` per tranche so intermediate `step_5000.pt` can be SwapGuard-checked early!).
- **Head-to-head live FP16 scoring (`SwapGuard` + `H1` + `NP500` + `ZeroCE` + `W1 K=96`, under `Make-Fast v3`):** `~15–22 min` GPU (`--vram 10 --mem 10G --time-limit 45m`) + `~3 min` CPU 5-fold OOF bundle evaluation (`cpujob --mem 12G --threads 4`).

---

## 2026-12-04 · Measured Results, Failure-Locus Diagnosis & Honest NO-GO Verdict

### 1. Compliance, Artefacts & Serving Gates Verified
- **Strict zero-exposure compliance (`mlq 32526`):** `v4_leak_check == 0`, `h2_mask_leak_check == 0`, `copy_scan_leak_check == 0`, `owner_leak_check == 0` across `306,737` clean `library_open_v2` owners (`228,826` base + `77,911` `extra_packed`), `1,766,587` HR singly-charged scans, `2,705,391` FP-covered `kmine2/universe` rivals, and `2,360 / 5,070` H2+V4-clean `s3_rag` batches. Zero NIST, zero external pretrained weights, zero `pc_sids`, sealed `H2` untouched.
- **T4 FP16 Serving & Bit-Exact Zero-CE Gates (ALL PASS):**
  - `NP500-k64` (`K=64`, `max_scans=16`, `fast_v2_step_e3_nan`, `force_fp16=True`): **`3.402–3.441 GiB` reserved (`2.769–3.020 GiB` alloc) `<= 3.8 GiB`**, `0` NaNs across all `384,831` scored rows (`SG`, `ZeroCE`, `H1`, `NP500`, `W1 K=96`).
  - Bit-exact `CE=0.0` vs `CE=NaN` parity on `NP500-k64`: **`max_abs_diff = 0.0` (`0.0 ULP`)**.
  - Uncontended `Make-Fast v3` wall time (`mlq 32619`): `sg_right 66.92 s` (`1.78 min` projected 2xT4 400q), `sg_perm 77.46 s` (`2.07 min`), `h1 78.01 s`, `np500 287.78 s`, `w1_k96 1033.96 s` (`5.04 min` projected 2xT4 400q).
  - Unit tests (`tests/test_e2e_v3.py`, `tests/test_e2e_stepped_ce_readout.py`, `tests/test_e2e_v2_10x_zeroce.py`): `18/18 PASS`, `ruff check` clean.
- **Cited reports kept (heavy scratch & NO-GO `.pt` weights deleted):**
  - `data/tmp/e2e_v3_20261204/eval_report_v31/e2e_v3_eval_report.json`
  - `data/tmp/e2e_v3_20261204/eval_scores_v31/score_telemetry.json`
  - `data/tmp/e2e_v3_20261204/ckpt_sweep/sweep_report.json`

### 2. Compute & Memory Receipts (Predicted vs Measured)
| Stage | `mlq` Job | Wall | Peak Resident / Anon | Peak VRAM | Notes |
|---|---|---:|---|---|---|
| Blind H2+V4-clean `library_open_v2` pack | `32526` (`cpujob`) | `74.4 s` | `11.89 / 4.29 GiB` | `0` | `306,737` owners (`77,911` extra, `0` RDKit), `100%` CountFP, Top-24 Tanimoto in `3.3 s` |
| Eval packs (`H1`, `NP500`, `W1 K=96`) | `32538` (`cpujob`) | `78.0 s` | `3.1 / 1.86 GiB` | `0` | `0` dropped unfeaturizable rows |
| `W1 K=96` live `LibrarySidecar v3` prebuild | `32614` (`cpujob`) | `191.0 s` | `10.02 / 9.97 GiB` | `0` | Offloaded off GPU lease (`32589` capwatch cancelled at `11.59G` of `12G` cap) |
| 50-step GPU micro-profile | `32530` | `~55 s` | `5.8 / 4.86 GiB` | `16.99 GiB` res (`15.62` alloc) | `median_step_ms=375.98 ms`, `wait=0.69 ms` (`99.82%` GPU-bound), `0` NaNs, `0` edge_ovf |
| `E2E-v3.0` train (`2k` + `6k` = `8,000` steps) | `32546` + `32563` | `~1,000 s + 3,036.4 s` | `7.1 / 5.15 GiB` | `20.40 GiB` res | Weighted NP sampling (`s3_perm=0.25, l2_sp=0.001, 55/20/25`); `0` NaNs |
| `E2E-v3.0` `2k/4k/6k/8k` SwapGuard sweep | `32606` | `~675 s` | `3.5 / 3.1 GiB` | `3.422 GiB` res (`3.020` alloc) | Production `max_scans=16`; all 4 steps FAILED `perm <= 0.100` |
| `E2E-v3.1` train (`4,500` steps, SwapGuard fix) | `32613` | `1,427.4 s` (`23.8 m`) | `6.8 / 5.10 GiB` | `20.15 GiB` res | Uniform owners, `mcn=14, thf=0.65, 60/25/15, s3_perm=0.60, s3_con_perm=0.45, l2_sp=0.003`; `0` NaNs |
| `E2E-v3.1` live FP16 score (all 6 panels) | `32619` | `1,707.9 s` (`28.5 m`) | `4.8 / 3.9 GiB` | `3.402 GiB` (`SG K=64`), `19.64 GiB` (`W1/NP500 K=96`) | `0` NaNs across all `384,831` rows; `0.0 ULP` `CE<=0==NaN` |
| `E2E-v3.1` full standalone + 5-fold OOF eval | `32620` | `691.5 s` | `7.7 / 7.7 GiB` | `0` | Standalone + frozen & OOF `v12_zerosu` / `v13_hyb_ep1` |
| `v2_ctrl` + `v31_1500/3000` + `soup50` sweep | `32629` | `1,320 s` (4/5 done) | `3.6 / 3.1 GiB` | `3.441 GiB` res (`3.020` alloc) | Apples-to-apples control `v2_ctrl` PASS vs all v3.1/soup arms |

### 3. Hard Gate: SwapGuard `NP500-k64` (`max_scans=16`, `fast_v2_step_e3_nan`, FP16) — FAIL
| Checkpoint / Variant | `right` | `perm` (`<=0.100`) | `med_rho` (`<=0.250`) | `z_perm_true` | FP16 VRAM (`res/alloc`) | Gate |
|---|---:|---:|---:|---:|---:|:---:|
| **`E2E-v2-10xData-ZeroCE` (`v2_ctrl`)** | **`0.64389`** | **`0.09561`** | **`0.1272`** | **`+0.0048`** | `3.441 / 3.020 GiB` | **PASS** |
| `E2E-v3.0` step `2k` (weighted, `s3_perm=0.25`) | `0.63079` | `0.10601` | `0.1847` | `+0.0516` | `3.402 / 3.020 GiB` | **FAIL** |
| `E2E-v3.0` step `4k` (weighted, `s3_perm=0.25`) | `0.63582` | `0.10368` | `0.1945` | — | `3.422 / 3.020 GiB` | **FAIL** |
| `E2E-v3.0` step `6k` (weighted, `s3_perm=0.25`) | `0.63750` | `0.10297` | `0.2000` | — | `3.422 / 3.020 GiB` | **FAIL** |
| `E2E-v3.0` step `8k` (`best.pt`) | `0.64349` | `0.10405` | `0.1815` | `+0.0831` | `3.422 / 3.020 GiB` | **FAIL** |
| `E2E-v3.1` step `1.5k` (uniform, `s3_perm=0.60`) | `0.63215` | `0.09971` | `0.1547` | — | `3.441 / 3.020 GiB` | PASS (`-0.0117` right) |
| `E2E-v3.1` step `3.0k` (uniform, `s3_perm=0.60`) | `0.62642` | `0.10179` | `0.1968` | — | `3.441 / 3.020 GiB` | **FAIL** |
| `E2E-v3.1` step `4.5k` (`best.pt`) | `0.62678` | `0.10626` | `0.1707` | `+0.0236` | `3.402 / 3.020 GiB` | **FAIL** |
| `soup50(v2, v3.1)` (weight-space 50/50) | `0.63782` | `0.10198` | `0.1399` | — | `3.441 / 3.020 GiB` | **FAIL** |
| `50/50` score blend (`v2 + v3.1`) | `0.64258` | `0.10129` | `0.1315` | — | — | **FAIL** |

- **`NP500-ZeroCE` (`100% CE=NaN`, `K=64`, `max_scans=16`, FP16):** `E2E-v2 = 0.64829` (`+0.00440` vs stock CE) vs `E2E-v3.1 = 0.62671` (`-0.00007` shift, `-0.02158` behind `E2E-v2`); `E2E-v3.0 (8k) = 0.64045` vs `E2E-v2 = 0.64984` (un-capped).

### 4. Standalone Live-RAG Head-to-Head (`E2E-v3.1` vs `E2E-v2`, `fast_v2_step_e3_nan`, FP16)
| Panel / Slice | `E2E-v2` | **`E2E-v3.1`** (`Delta` [95% CI]) | **`50/50 (v2+v3.1)`** (`Delta` [95% CI]) |
|---|---:|---|---|
| **`H1` (`154q`, 0%-CE Orbitrap)** | `0.30389` | **`0.31034`** (`+0.00644` `[-0.02715, +0.03829]`) | **`0.33158`** (**`+0.02768*` SIG** `[+0.00552, +0.05266]`) |
| **`NP500` (`500q`, QTOF NP)** | `0.28214` | **`0.29916`** (**`+0.01702`** `[-0.00046, +0.03594]`) | **`0.29941`** (**`+0.01727*` SIG** `[+0.00471, +0.03088]`) |
| `NP500` `[M+Na]+` / `[M-H]-` | `0.20438 / 0.34699` | **`0.22173 (+0.0174) / 0.38422 (+0.0372)`** | `0.21897 / 0.37908` |
| `NP500` `ce_absent / ce_present` | `0.25100 / 0.33749` | **`0.26544 (+0.0144) / 0.35910 (+0.0216)`** | `0.26705 / 0.35693` |
| **`W1 strict_2736` (all)** | `0.41005` | `0.40579` (`-0.00425` `[-0.01385, +0.00455]`) | **`0.41765`** (**`+0.00760*` SIG** `[+0.00103, +0.01410]`) |
| **`W1 EnvNP_250` (all / stepped-CE)** | `0.36535 / 0.40710` | **`0.37362 (+0.0083) / 0.42796 (+0.0209)`** | **`0.37815 / 0.42879 (+0.0217)`** |
| **`W1 C3_np` / `>=550 Da`** | `0.36777 / 0.19050` | **`0.39208 (+0.0243) / 0.19415 (+0.0037)`** | **`0.39490 / 0.19530`** |
| `W1 C2` / `C2_disjoint` | `0.42336 / 0.43385` | `0.42038 / 0.43553` | **`0.43145 / 0.44252`** |
| **`W1 C1_disjoint` (LibrarySidecar exact)** | **`0.30365`** | **`0.25032 (-0.05333!!)`** | `0.27798 (-0.02567)` |

- Within-query correlation `r(E2E-v2, E2E-v3.1)`: `W1 0.9442`, `H1 0.9604`, `NP500 0.9237`, `SG_right 0.9080`; `E2E-v3.1` is slightly more orthogonal to `SpecUni` on every panel (`W1 0.824 vs 0.830`, `H1 0.806 vs 0.813`, `NP500 0.790 vs 0.800`, `SG 0.742 vs 0.753`).

### 5. Full-Stack Integration (`v12_zerosu_bundle.json` & `v13_hyb_ep1_bundle.json`) — NO-GO
| Arm | `BMG` | `dBMG vs v2` [95% CI] | `H1` | `NP500` | `W1 C1` | `W1 C2` | `W1 C3` | `EnvNP` | `SwapGuard (perm / rho)` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `frozen v12_zerosu` (`E2E-v2`) | **`0.77388`** | BASE | `0.60726` | `0.83027` | `0.83236` | `0.85087` | `0.56168` | `0.87320` | **PASS** (`0.0989 / 0.1513`) |
| `frozen v12_zerosu` (`E2E-v3.1`) | `0.77285` | `-0.00103 [-0.00533, +0.00162]` | `0.60716` | `0.83121` | `0.82629` | `0.85374` | `0.56244` | `0.87018` | **FAIL** (`0.1026 / 0.2000`) |
| `frozen v12_zerosu` (`50/50`) | `0.77274` | `-0.00114 [-0.00438, +0.00083]` | `0.60684` | `0.83107` | `0.82669` | `0.85257` | `0.56183` | `0.87092` | **FAIL** (`0.1004 / 0.1875`) |
| `oof v12_zerosu` (`E2E-v2`) | **`0.77090`** | BASE | `0.60782` | `0.83120` | `0.83504` | `0.85344` | `0.54800` | `0.86443` | **PASS** (`0.0989 / 0.1513`) |
| `oof v12_zerosu` (`E2E-v3.1`) | `0.76984` | `-0.00106 [-0.00535, +0.00174]` | `0.60854` | `0.83196` | `0.82763` | `0.85610` | `0.55011` | `0.86152` | **FAIL** (`0.1026 / 0.2000`) |
| `oof v12_zerosu` (`50/50`) | `0.76962` | `-0.00127 [-0.00463, +0.00096]` | `0.60767` | `0.83199` | `0.82647` | `0.85482` | `0.54891` | `0.86288` | **FAIL** (`0.1004 / 0.1875`) |
| `frozen v13_hyb_ep1` (`E2E-v2`) | **`0.77889`** | BASE | `0.60505` | `0.83194` | `0.83284` | `0.85611` | `0.58632` | `0.87656` | **PASS** (`0.0955 / 0.1468`) |
| `frozen v13_hyb_ep1` (`E2E-v3.1`) | `0.77658` | `-0.00231 [-0.00598, +0.00041]` | `0.60274` | `0.83191` | `0.83070` | `0.85680` | `0.58671` | `0.87060` | PASS (`0.0980 / 0.1657`) |
| `oof v13_hyb_ep1` (`E2E-v2`) | **`0.77859`** | BASE | `0.60490` | `0.83194` | `0.83285` | `0.85555` | `0.58642` | `0.87704` | **PASS** (`0.0955 / 0.1468`) |
| `oof v13_hyb_ep1` (`E2E-v3.1`) | `0.77587` | `-0.00271 [-0.00633, +0.00009]` | `0.60268` | `0.82964` | `0.83128` | `0.85579` | `0.58506` | `0.87114` | PASS (`0.0980 / 0.1723`) |
| `oof v13_hyb_ep1` (`50/50`) | `0.77735` | `-0.00124 [-0.00455, +0.00093]` | `0.60274` | `0.83253` | `0.83037` | `0.85587` | `0.58641` | `0.87507` | PASS (`0.0966 / 0.1666`) |

### 6. Mechanism & Failure-Locus Post-Mortem (What Failed & How to Fix in Future `E2E-v4`)
This NO-GO is a fact about this specific training recipe/rival-pool pairing, NOT a verdict against `library_open_v2` or `ce_multi_fourier` (which delivered real `+0.017..+0.024` standalone wins on `NP500`, `EnvNP_stepped`, and `C3_np`, and statistically significant `50/50` standalone wins on `H1`, `NP500`, and `W1`). Three concrete mechanisms caused the SwapGuard & full-stack regressions:
1. **Truth-vs-Rival NP Complexity Asymmetry (`gnps-multiplex_ext` vs `kmine2/pool`):** The `77,911` brand-new `extra_packed` molecules (`75,910` `gnps-multiplex_ext` heavy natural products) have mean CountFP `nnz = 333.4` vs `kmine2/pool` universe rivals `149.2` (`2.23x`). Under weighted sampling (`E2E-v3.0`, `truth_extra=41.6%`, `mean_mass=436.8 Da` vs `E2E-v2` `343.0 Da`), SwapGuard `z_perm_true` jumped `17x` (`+0.0048 -> +0.0831`), failing `perm <= 0.100` immediately from step `2k` through `8k`. Switching to uniform owner weights + `mcn=14, thf=0.65` (`E2E-v3.1`) shrank the truth-vs-rival FP `nnz` gap `3x` (`+4.7 -> +1.6`) and cut `z_perm_true` `3.5x` (`+0.0831 -> +0.0236`) while recovering `H1` (`0.287 -> 0.310`), confirming the mechanism — but `extra` truths (`27.0%`) still out-complexified `kmine2/pool` rivals (`17.5%`).
2. **`s3_perm_weight = 0.60` Over-Suppressed `omni_r_scale` (`0.0816 -> 0.0148`, `5.5x` collapse):** `E2E-v2` passes SwapGuard (`0.0956`) via cancellation between `ll_weighted` (`perm=0.1030`) and `r_iso` (`perm=0.1053`). Over-penalizing `r_iso_perm` in `E2E-v3.1` collapsed `omni_r_scale`, costing `-0.0171` SwapGuard `right` and `-0.0216` `ZeroCE` without restoring `perm <= 0.100`.
3. **H2 Embargo Halved `lists-s3-strict` (`2,360 / 5,070` clean `s3_rag` batches):** Cutting unique `s3_rag` bags by `53.5%` (and reducing `s3_rag` share to `15%` in `v3.1`) degraded `IsoFormer`'s `LibrarySidecar` (`C1`) head (`c1_disjoint 0.30365 -> 0.25032`, `-0.05333` standalone -> `v12_zerosu C1 -0.00741`), directly driving the `-0.00106..-0.00271` full-stack BMG loss even where `C2` (`+0.0027`) and `NP500` (`+0.0008`) improved.

- **Actionable recipe for future `E2E-v4`:** (a) Expand `univ_rows` with H2+V4-clean COCONUT/LOTUS heavy natural products so `truth` and `rival` `FP nnz` / mass distributions are matched at the source (allowing mild `s3_perm_weight ~ 0.25–0.30` that preserves `omni_r_scale`), and (b) build a fresh `library_open_v2` `s3_rag` stream (or freeze `library_donor` / `library_topology` weights from `E2E-v2`) to preserve `C1_disjoint`. Retain `IsoFormerConfig.ce_multi_fourier` in `src/casmi/isoformer/model.py` (`0.0 ULP` default parity) and `E2E-v2-10xData-ZeroCE` as the production incumbent.

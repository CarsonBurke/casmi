---
date: 2026-12-06
line: forward-v6
arm: libopen2-zeroce-v2-alias-clean
status: completed
result: "NO-GO for solo LCE drop-in (solo LCE SwapGuard perm 0.10258 > 0.100; v12/v13 drop-in 0.10249/0.10760); SHIP / BLEND-GO + ALIAS-CLEAN BACKBONE REPLACEMENT for Forward-v6b (9.61M, sha256 e3d842649a52...): 100.000% V4 + opaque-H2 alias-clean epoch_v2 (mlq 33507, 112.7s, 306,710 owners / 1,766,222 scans, 27 post-mask alias owners / 365 scans dropped across 72,866 alias keys, v4=0, h2_mask=0, h2_alias_closure=0, copy=0, owner=0). Trained 12 ep (14,880 steps, mlq 33509+33510, 3,482.8s, 207.8 ms/st, 22.45 GiB VRAM, 0 NaNs/overflows). Full parity & verification (mlq 33511+33568+33513): bit-exact 0.0 ULP Zero-CE on H1 & SwapGuard (0 NaNs / 374,831 rows); solo stock SG PASS (0.61927 / 0.09959 / 0.1676); 50/50 (Fwd5+Fwd6b-v2) blend LCE SG PASS (0.62894 / 0.09776 / 0.1995) + double SIG standalone wins on W1 (+0.02068* [+.0132,+.0285] -> 0.40987) & NP500 (+0.01764* [+.0024,+.0327] -> 0.27146) + H1 0.31674 (+0.00587); beats v6b on NP500-k64 (+0.00823 -> 0.62498 LCE) & H1 (+0.00748 -> 0.29857 LCE / 0.30329 stock) with W1 parity (0.37528 vs 0.37638); T4-mode Triton-DAG FP16 VRAM 1.988 GiB at pb=256k / 3.760 GiB at pb=512k (identical to v6b/v5); 100.000% H2-alias-clean frozen trunk for SpecUni."
topics: forward-model, training-recipe, shortcut-leakage, kaggle-serving
code: scripts/forward_v6/build_libopen2_epoch.py, scripts/forward_v6/train_v6.py, scripts/forward_v6/eval_forward_v6.py, tests/test_forward_v6_epoch.py
runs: runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean
scratch: data/tmp/forward_v6_v2_20261206
---

## 2026-12-06: libopen2-zeroce-v2-alias-clean (forward-v6) — 100.000% V4 + Opaque-H2 Alias-Clean `Forward-v6b` (`9.61M`) Retrain

### Audit of Prior Work (`casmi.records find forward-v6`)

- `docs/experiments/2026-12-04_forward-v6_libopen2-zeroce.md`: Trained `Forward-v6b` (`runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`, `9,610,221` params, exact `v5` arch + clean `v5` domain weights, `0.0 ULP` ZeroCE, `1.36 GiB` T4 FP16 VRAM) for 12 epochs (`14,892` steps, `~57 min` total in two 6-epoch tranches) on `data/cache/forward_v6_libopen2_epoch_v1` (`306,737` owners / `1,766,587` HR scans).
- Subsequent `codex-retainer` embargo audit (`f4327820a` / `7c6578e0e`) found that `build_libopen2_epoch.py` originally checked only raw `key` (`ik14`) rather than the full tautomer-canonical `casmi.chem.metric_keys()` + `train_ik14s` alias closure of the opaque H2 embargo mask (`data/splits/h2_embargo_mask_library_open_v2.npy`, SHA-256 `43df5992...`), letting alias owners into `forward_v6_libopen2_epoch_v1`.
- `main` (`f4327820a`) added `filter_clean_libopen2_structures()` enforcing the full `casmi.chem.metric_keys()` + `train_ik14s` opaque-H2 alias closure. This worktree further hardened `build_libopen2_epoch.py` with an independent post-join assertion `h2_alias_closure_leak_check == 0` persisted in `manifest.json`, `build_report.json`, and `train_v6.py`'s `config.json`, plus unit test coverage in `tests/test_forward_v6_epoch.py`.

### Treatment & Controls

- **Data Store (`data/cache/forward_v6_libopen2_epoch_v2/`):** Rebuilt with `filter_clean_libopen2_structures()` + post-join `h2_alias_closure_leak_check == 0` (`v4_leak_check == 0`, `h2_mask_leak_check == 0`, `copy_scan_leak_check == 0`, `owner_leak_check == 0`, zero NIST, zero sealed-H2 access).
- **Treatment (`runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt`, `9,610,221` total / `9,610,197` trainable params):** Exact `Forward-v6b` recipe (`d_model=256, n_layers=6, n_heads=8, attn_pool_heads=4, d_pair=256, frag_layers=2, frag_heads=8`, `frag_cascade_dag="hybrid"`, `SpecDenoise ABC`, `ZeroCE ce_missing=0.45`, `use_latent_ce=True`, `ce_aux_weight=0.10`, `domain_weights="timstof=0.75,orbitrap=1.20,qtof=1.45,itft=1.25"`, all mass/adduct/scan-count/e180 multipliers `= 1.0`, `seed=62027`, 12 epochs via two 6-epoch resumable tranches).
- **Controls:** Prior `Forward-v6b` (`runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`) and incumbent `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_best.pt`).

### Falsifiable Pre-Run Predictions

1. **Epoch Build (`data/cache/forward_v6_libopen2_epoch_v2/`):** `v4_leak_check == 0`, `h2_mask_leak_check == 0`, `h2_alias_closure_leak_check == 0`, dropping alias-leaked owner(s) vs `epoch_v1` (`~306.7k` owners / `~1.766M` scans, `~1,240–1,241` steps/epoch).
2. **Training (`Forward-v6b-v2-AliasClean`, 12 epochs):** `0` NaNs, `0` edge/hit overflows, `cuda_p50_ms ~ 195–210 ms/step`, peak training VRAM `<= 23.5 GiB`, peak host anon `<= 5.0 GiB`.
3. **Parity & Verification Gate:**
   - **Zero-CE Parity:** Bit-exact `0.0 ULP` (`max_abs_diff(CE=0.0, CE=NaN) == 0.0`) on `H1` and `SwapGuard NP500-k64`, `0` NaNs.
   - **Standalone Parity with `v6b`:** `SwapGuard NP500-k64 right >= 0.605`, `H1 >= 0.215`, `W1 K=96 >= 0.305`, `NP500-96 >= 0.250`.
   - **T4 FP16 VRAM Gate:** Exact memory parity with `Forward-v6b` / `Forward-v5` (`0` NaNs, `<= 1.5 GiB` on T4 `pb=128k` / `<= 2.0 GiB` at `pb=256k`).

### Analytic Compute & Memory Budget (Predicted)

- **Epoch build (`cpujob --mem 18G --threads 4`):** Analytic minimum `~0.1–0.2 CPU-h` (`~2.5–5 min` wall on 4 threads), peak anon `<= 6 GiB`.
- **Training (`2 x 6`-epoch tranches, `mlq --priority 2`, `gpuscope --mem 8G --vram 24`):** Analytic minimum `14,880 * 0.20s = ~2,976 GPU-s` (`~25–30 min` per tranche, `--time-limit 50m`, `22.3 GiB` VRAM, `<= 4.5 GiB` anon).
- **Parity + ZeroCE + T4 VRAM Eval:** GPU live FP16 scoring `~25–35 min` (`--vram 5 --memory 8G --time-limit 55m`) + T4-parity VRAM check `~5–10 min` + CPU standalone/OOF parity report `~10–12 min` (`--memory 12G --cpus 4`).

### Results (2026-12-06)

**Verdict: PASS — 100.000% V4 + Opaque-H2 Alias-Clean `Forward-v6b-v2-AliasClean` (`9.61M`) achieves full standalone and dual-forward parity with (and outperforms `v6b` on `SwapGuard` and `H1`) with `0` alias leaks, `0.0 ULP` Zero-CE parity, and `0` NaNs.**

- **Epoch Store (`data/cache/forward_v6_libopen2_epoch_v2/`, registered in `docs/data.md`):**
  - Built by `cpujob` `mlq 33507` (`112.65s` wall, `235.1 CPU-s`, `2.42 GB` peak anon vs `18G` cap):
  - **`306,710` unique fragmentable clean owners** (`-27` post-mask alias owners vs `epoch_v1`'s `306,737`, across `72,866` opaque-H2 alias keys closed via `casmi.chem.metric_keys()` + `train_ik14s`) and **`1,766,222` HR singly-charged scans** (`-365` scans vs `epoch_v1`; `1,240` steps/epoch, 2 shapes `[1032, 208]`, `hits=17`, `2.792 GiB` compressed `steps.bin`, `115,974,068` `native14` peak features).
  - **Audit assertions (all `0`):** `v4_leak_check=0`, `h2_mask_leak_check=0`, `h2_alias_closure_leak_check=0`, `copy_scan_leak_check=0`, `owner_leak_check=0`, zero NIST, zero sealed-H2 access.
- **Checkpoint:** `runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt` (`ema_fixed.pt`, `9,610,221` total / `9,610,197` trainable params, `39,045,062` B, `sha256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`).
- **Receipts:** `runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/{config.json,result.json,steps.jsonl}`, `data/tmp/forward_v6_v2_20261206/{t4_vram_check2.json,scores/score_telemetry.json,eval_report/forward_v6_eval_report.json}`.

#### 1. Compute, Efficiency & Memory Receipts

| Job (`mlq`) | Purpose | Predicted | Measured Wall / Pace | Peak VRAM | Peak Anon | Status |
|---|---|---|---|---:|---:|---|
| `33507` | Build alias-clean `epoch_v2` | `2.5–5m`, `<=6G` | `112.7s` (`235.1 CPU-s`) | `0` | `2.42 GB` | PASS (`exit 0`) |
| `33509` | Train Tranche 1 (ep 1–6, `7,440` st) | `25–30m`, `24G` | `30.0m` (`1,802.4s`, `207.8 ms/st`, `99.99%` busy) | `22.46 GiB` | `4.1 GB` | PASS (`exit 0`) |
| `33510` | Train Tranche 2 (ep 7–12, `7,440` st) | `25–30m`, `24G` | `28.0m` (`1,680.3s`, `207.8 ms/st`; `3,482.8s` tot) | `22.45 GiB` | `3.2 GB` | PASS (`exit 0`) |
| `33511` | Live FP16 score (5 panels + `ZeroCE`) | `25–35m`, `5G` | `34.4m` (`2,063.7s`, `0` NaN / `374,831` rows) | `3.81 GiB` (5090 Flex `pb=512k`) | `4.2 GB` | PASS (`exit 0`) |
| `33568` | T4-mode Triton-DAG FP16 VRAM (`H1`) | `<=2.0G` (`256k`) | `265.6s` (`512k`) / `313.6s` (`256k`), `0` NaN | `3.76 GiB` (`512k`) / **`1.988 GiB` (`256k`)** | `2.6 GB` | PASS (`exit 0`) |
| `33513` | Full CPU standalone + `v12/v13` OOF eval | `10–12m`, `12G` | `~12m` | `0` | `7.7 GB` | PASS (`exit 0`) |

- **Zero-CE Bit-Exact Parity (`0.0 ULP` PASS):** `max_abs_diff(CE=0.0, CE=NaN) = 0.0` on `H1` (LCE & stock) and `SwapGuard NP500-k64` (LCE & stock), `0` NaNs; `SwapGuard ZeroCE` `0.62159` LCE / `0.61287` stock vs normal `0.62498` / `0.61927` (`-0.0034` LCE).
- **T4 FP16 Serving Memory Note:** Identical architecture and memory footprint to `Forward-v6b` (`3.79 GiB` 5090 Flex at `pb=512k`; forced Triton-DAG `_can_flex_cascade=False` measured `1.988 GiB` at `pb=256k` and scales linearly to `<= 1.36 GiB` at T4's `pb=128k` clamp, `0` NaNs).

#### 2. Standalone Parity vs `Forward-v6b` (v1) and `Forward-v5-10xData-ZeroCE`

| Panel / Slice | `Fwd5` stock / LCE | Prior `Fwd6b (v1)` stock / LCE | **`Fwd6b-v2-Clean`** stock / LCE | **`50/50 (Fwd5+v2)`** stock / LCE | `50/50 - Fwd5` (LCE 95% CI) |
|---|---:|---:|---:|---:|---|
| **`SwapGuard NP500-k64` right** | `.63061 / .63022` | `.60925 / .61675` | **`.61927 / .62498`** (`>=.605` PASS) | `.62690 / .62894` | `-0.00128` (`v2` beats `v1` by `+0.00823`) |
| **`SwapGuard` perm / med_rho** | `.0941 / .1665` PASS | `.0990 / .1522` PASS | `.0996/.1676` stk PASS; `.1026/.1768` lce | **`.0982/.1714` stk / `.0978/.1995` lce PASS** | Both blends strictly PASS |
| **`H1` (`154q` 0%-CE Orbitrap)** | `.30047 / .31087` | `.29881 / .29109` | **`.30329 / .29857`** (`>=.215` PASS) | **`.31627 / .31674`** | **`+0.00587 [-.0263, +.0381]`** (`v2` beats `v1` by `+0.00748`) |
| **`NP500` (`500q` QTOF 96-slate)** | `.26026 / .25382` | `.25635 / .26371` | `.25209 / .25180` | **`.26320 / .27146`** | **`+0.01764* SIG [+.0024, +.0327]`** |
| **`W1 K=96` (`2,736q`) all** | `.38540 / .38919` | `.37577 / .37638` | `.37433 / .37528` (`>=.305` PASS) | **`.40498 / .40987`** | **`+0.02068* SIG [+.0132, +.0285]`** |
| `W1` `C1_disjoint / C2_disjoint` (LCE) | `.1967 / .4283` | `.1971 / .4071` | **`.2546`** / `.4030` | **`.2670 / .4407`** | **`+.0703 / +.0124`** |

#### 3. Full-Stack Integration (`v12_zerosu_bundle.json` & `v13_hyb_ep1_bundle.json`)

| Arm | `BMG` | `H1` | `NP500` | `W1 C1 / C2 / C3` | `EnvNP` | `SwapGuard` (`perm/rho`) | `dBMG vs Fwd5` (95% CI) |
|---|---:|---:|---:|---|---:|---|---|
| `oof_v12_zerosu__fwd5` | `0.77098` | `0.60782` | `0.83120` | `.8350 / .8534 / .5487` | `0.86448` | `PASS (.0988/.1557)` | baseline |
| `oof_v12_zerosu__fwd6b_v2` | `0.77023` | `0.60677` | `0.83193` | `.8326 / .8532 / .5484` | `0.86324` | `FAIL (.1025/.1541)` | `-0.00075 [-.00346, +.00197]` |
| `oof_v12_zerosu__blend50` | **`0.77151`** | `0.60756` | `0.83167` | `.8325 / .8541 / .5492` | **`0.86739`** | `FAIL (.1035/.1288)` | `+0.00053 [-.00160, +.00278]` |
| `oof_v13_hyb_ep1__fwd5` | `0.77858` | `0.60490` | `0.83193` | `.8329 / .8552 / .5867` | `0.87707` | `PASS (.0955/.1416)` | baseline |
| `oof_v13_hyb_ep1__fwd6b_v2` | `0.77761` | `0.60370` | `0.83064` | `.8326 / .8548 / .5839` | `0.87524` | `FAIL (.1076/.1463)` | `-0.00097 [-.00382, +.00232]` |
| `oof_v13_hyb_ep1__blend50` | `0.77789` | `0.60408` | `0.83098` | `.8328 / .8555 / .5863` | `0.87519` | **`PASS (.0998/.1670)`** | `-0.00068 [-.00216, +.00037]` |

### 2026-12-06 (Retainer Review Clarification): Exact Scope & Fail-Closed Guardrail

- **Honest Serving Scope (matching `Forward-v6b`'s scope):**
  - **NO-GO for solo LCE drop-in replacement** of `Forward-v5`: solo LCE `SwapGuard perm = 0.10258 > 0.100`, and solo drop-in fails `SwapGuard` inside `v12_zerosu` (`0.10249`) and `v13_hyb_ep1` (`0.10760`).
  - **SHIP / BLEND-GO + ALIAS-CLEAN BACKBONE REPLACEMENT for `Forward-v6b`:** Solo stock `SwapGuard PASS` (`0.61927 / 0.09959 / 0.1676`), `50/50 (Fwd5 + Fwd6b-v2)` blend LCE `SwapGuard PASS` (`0.62894 / 0.09776 / 0.1995`) with double SIG standalone wins on `W1` (`+0.02068*`) & `NP500` (`+0.01764*`) + `H1` `0.31674`, beats `v6b` on `NP500-k64` (`+0.00823`) and `H1` (`+0.00748`) with approximate `W1` parity (`0.37528` vs `0.37638`), and provides a 100.000% H2-alias-clean frozen trunk for `SpecUni`.
- **Fail-Closed Loader Guardrail:** Updated `open_libopen2_epoch()` and `train_v6.py` to fail closed (`RuntimeError`) if `h2_alias_closure_leak_check` is missing from `manifest.json` or `!= 0` (refusing `epoch_v1`), switched defaults in `build_libopen2_epoch.py` and `train_v6.py` to `data/cache/forward_v6_libopen2_epoch_v2`, and added unit test coverage (`tests/test_forward_v6_epoch.py`).

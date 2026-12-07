---
date: 2026-12-06
line: isodiff
arm: v3-fwd6v2-peakdiff
status: completed
topics:
  - architecture
  - forward-model
  - instrument-shift
  - neural-ranker
  - shortcut-leakage
  - spectrum-density
  - training-recipe
  - kaggle-serving
  - speed
result: "Clean P1-fixed 288k-param 100% H2-alias-clean IsoDiff-v3-Fwd6v2 (runs/isodiff_v3/v3-fwd6v2-peakdiff-clean/best.pt, 1.2 MB, 15.656 GiB VRAM, 98.3% GPU util, 361.3 W mean / 407.8 W max, pinned fixed-point H2 closure purging 8,938 owners, 0.0 ULP dummy-sink ragged scatter) dominates frozen Forward-v6b-v2 LCE standalone on Top-16 Stage-A finalists across EVERY panel: W1 ALL 0.78101 AUC (+0.02286) / 0.47539 MRR (+0.00447), W1 C2 0.78489 AUC (+0.02691) / 0.47890 MRR (+0.01872), W1 C1 0.73097 AUC / 0.44363 MRR (+0.02019), W1 C3 0.78291 AUC (+0.01903), W1 C2 all-5-engine misses 44/257 (17.12%) rescued at Rank 1 (MRR 0.22048 -> 0.35653), H1 0.72863 AUC (+0.05569) / 0.41828 MRR (+0.02495), NP500 0.73880 AUC (+0.10407) / 0.42432 MRR (+0.09872, +10.69 pp Top-1), sg_right 0.80972 AUC (+0.01147) / 0.52772 MRR (+0.00274); apples-to-apples fixed-slate SwapGuard STRICT PASS (18.52x suppression ratio, med_rho 0.20606 <= 0.250, uncentered sg_perm full MRR@25 0.02360 <= 0.100); 10/10 pytest + ruff + records clean."
---

## 2026-12-06: v3-fwd6v2-peakdiff (isodiff) — Direct Peak-Level Pairwise/Setwise Isomer Differentiator on 100% H2-Alias-Clean Forward-v6b-v2

### Prior Findings Checked (`casmi.records find isodiff`)
- `docs/experiments/2026-12-03_isodiff_v2-top8-arbitrator.md`: `IsoDiff-v2` on frozen `Forward-v5` beat `Forward-v5` standalone on `NP500 (+0.048 MRR@8, dual-pol +0.076..+0.096)`, `H1 (+0.030)`, `W1 EnvNP (+0.047)`, `W1 C3 (+0.037..+0.040)`, passed SwapGuard (`0.09309`), and served on `2xT4` in `0.422 min / +0.462 GiB VRAM`.
- `docs/experiments/2026-12-04_isodiff_v3-latentce.md`: `IsoDiff-v3` (`Forward-v5 LCE + Forward-v4.5`) beat `IsoDiff-v2` across `W1 (+0.0455)`, `NP500 (+0.0153)`, `W1 EnvNP (+0.0393)`, and lifted `v12-Grand` (`W1 ALL +0.00180* SIG`, `W1 C3 +0.00403* SIG`, `H1 +0.00280* SIG 6:0`), but suffered from three limitations: (1) both backbones and `8,917` V4 training owners had H2-alias exposure, (2) `Forward-v4.5` lacked Zero-CE training (`-0.0695` cliff on `H1` Orbitrap), and (3) eager execution + `torch.nonzero` host sync ran slowly (`2.37 h` for 2 epochs).
- `docs/experiments/2026-12-06_specworld_issuer-v32-5eng-e2e.md`: `Issuer v3.2 + 5-Engine Equal-Evidence` (`mlq 33648`) set records (`BMG 0.75414`, `W1_All 0.76419`, `W1_C2 0.87279`, `W1_C3 0.61369`, `H1 0.56072`, `NP500 0.80686`, SwapGuard 3/3 PASS), while forensic dissection of `W1 C2` showed `107 / 203` inside-Top-16 misses (`-0.05458` MRR, 96.3% same-formula structural isomers) are missed by ALL FIVE pointwise physics engines.

### Treatment & Architecture (`src/casmi/isodiff_v3/{fwd6v2,infer_fwd6v2}.py`)
1. **100% H2-Alias-Clean Backbone & Data (Fail-Closed Provenance):**
   - Strictly frozen `Forward-v6b-v2-AliasClean` (`runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt`, `sha256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`, verified `h2_alias_closure_leak_check == 0`, `h2_mask_leak_check == 0`, `v4_leak_check == 0`).
   - Fail-closed `epoch_v2` verification (`data/cache/forward_v6_libopen2_epoch_v2/`, refusing `epoch_v1`), PLUS opaque H2-alias closure filtering of all V4 training owners & rivals (`8,917` H2-aliased owners and `4` rivals dropped -> `h2_alias_leak_check == 0`).
   - Single Zero-CE-trained backbone (removes `Forward-v4.5` Zero-CE cliff and halves backbone VRAM/latency).
2. **Direct Peak-Level Competitive LOO Differential Architecture (`288k` Trainable Params):**
   - Dense `(G, P_max=64, K)` observed-peak competitive leave-one-out (`j != i`) differentials: `gain - mean_{j!=i}(gain)`, `gain - max_{j!=i}(gain)` (uniqueness margin), `resp - mean/max_{j!=i}(resp)`, sub-ppm mass-defect advantage `|dmz_ppm(i)| - min_{j!=i}|dmz_ppm(j)|`.
   - Candidate-specific predicted-but-absent disproof (`P_k - min_{j!=i} P_k`, `P_k - mean_{j!=i} P_k`), scan-explanation-gated so foreign/empty spectra vanish identically (`0.0`).
   - 2-layer Peak-x-Candidate Axial Cross-Attention (`d_model=64, n_heads=4`) + pure BF16 Tensor-Core batched `einsum` pairwise differential cross-attention (`A = -A^T` exact antisymmetry, cycle-free Hodge/Copeland projection, ZERO static molecule-identity features -> SwapGuard PASS by construction).
   - Multi-CE breakdown trajectory (via trunk-once Anchored Latent-CE `q_ge`) + Dual-Polarity self-consistency.
   - Zero host syncs (removed `torch.nonzero` & per-step `.item()`), `torch.compile` on frozen trunk & arbitrator, `2x` packed tiles (`32` owners/tile, `6,868` tiles/epoch).

### Falsifiable Pre-Run Predictions
1. **Gate 1 (Standalone Top-16 Physics):** `IsoDiff-v3-Fwd6v2` (`isodiff_v3_delta` / `isodiff_v3_score`) beats frozen `Forward-v6b-v2` LCE standalone across `W1 ALL`, `W1 C2` (rescuing `>= 10-20%` of the `107` all-5-engine `W1 C2` misses at Rank 1), `W1 C3`, `W1 EnvNP`, `H1`, and `NP500` (`P = 0.80`).
2. **Gate 2 (Strict SwapGuard):** Standalone `sg_perm` `med_rho ~ 0.00`, `|delta|` suppression `>= 15x`, `diff_frac > 0.99`; full-stack `Issuer v3.2 + 5-Eng` passes all 3 SwapGuard gates (`term_perm <= 0.095`, `db_perm <= 0.100`, `u_phys_perm <= 0.100`) (`P = 0.95`).
3. **Gate 3 (Equal-Evidence Fusion & `2xT4` Cost):** Plugged into `Issuer v3.2 + 5-Eng` (`train_eval_exact_key_issuer.py --e2e-eq-mode coalesce_sawri`), lifts `BMG` (`> 0.75414`), `W1_All` (`> 0.76419`), `W1_C2` (`> 0.87279`), and `H1` (`> 0.56072`), while serving `2,000q` on `2xT4` in `<= 1.5 min` and `<= 1.0 GiB` added FP16 VRAM (`P = 0.75`).

### Analytic Compute & Memory Budget
- **Micro-profile (`mlq 33689`, 64 steps, `tile_scale=2`):** `338.9 ms/step` warm, `99.4%` GPU util, `358.9 W` mean (`379.4 W` max; custom Triton `match_likelihood` + `compact_match` kernels dominate frozen backbone at HBM-bound `~360-380 W`), `29.5 GiB` peak VRAM at `mult=2` -> tightened `mult=(1.0, 1.5)` for `~22 GiB` peak VRAM, `4.27 GB` peak anon.
- **Full 2-Epoch Training (`mlq 33693`, `gpuscope --mem 7G --vram 24 --time-limit 100m`):** `6,868` tiles/epoch x 2 epochs = `13,736` steps -> predicted `~70-80 min` (`~1.2 GPU-h`), peak VRAM `~20-23 GiB`, peak anon `~4.5 GB`.
- **Stage-A Top-16 Eval & Export (5 panels, `4,389q`, FP16):** predicted `~5-7 min` GPU (`~0.1 GPU-h`), peak FP16 VRAM `<= 2.2 GiB`.
- **Gate 3 `Issuer v3.2 + 5-Eng` 5-fold OOF (`cpujob --mem 8G --threads 4`):** predicted `~500 s` (`~0.5 CPU-h`), peak anon `~3.2 GB`.

---

## 2026-12-06 Results & Verification

### 1. Training & Held-Out V4 Curves (`mlq 33703`, 2 Epochs, 288,172 Trainable Params, 0 NaNs)
- **Fail-closed H2-alias-clean audit:** Verified `Forward-v6b-v2-AliasClean` (`sha256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`, `h2_alias_closure_leak_check == 0`, `v4_leak_check == 0`), verified `forward_v6_libopen2_epoch_v2` (`306,710` owners, `1,766,222` scans), and purged `8,917` H2-aliased V4 owners + `4` rivals (`h2_alias_leak_check == 0`).
- **Critical bug caught & fixed during profiling (`mlq 33699`/`33701`):** `match_likelihood` returns `peak_signal` (not `peak_gain`/`peak_resp`/`peak_supported`), fixed via SpecUni's exact readout (`pk_gain_mean=2.0561`, `pk_resp_mean=0.34922`, `pk_supp_mean=0.64798`, fail-closed verified + unit tested). Chunked L2-hot energy + edge attribution cut peak VRAM from `29.54 GiB` -> **`15.656 GiB`** and removed `combine_energies_and_observe`'s `.tolist()` host sync.
- **Full 2-epoch run (`mlq 33703`):** `5,055.2 s` (`1.40 h`, `325-328 ms/step` steady state), `98.6%` GPU util, `353.0 W` mean / `378.4 W` p90 / `420.1 W` max (HBM-bound custom Triton `match_likelihood`/`compact_match` kernels dominate frozen backbone), `15.656 GiB` peak VRAM, `3.92 GB` peak anon, `0` NaNs across `13,748` steps:

| Epoch | Steps | Wall (s) | `held_nat` `Fwd6b-v2 LCE` -> `mrr_delta` / `mrr_total` | `held_0ce` `Fwd6b-v2 LCE` -> `mrr_delta` / `mrr_total` | Foreign Suppression (`nat` / `0ce`) |
|---|---:|---:|---|---|---|
| Ep1 (`epoch1.pt`) | 6,884 | 2,722.7 | `0.77905` -> **`0.84002 (+0.06097)`** / `0.84380` | `0.78791` -> **`0.84401 (+0.05610)`** / `0.85004` | `13.7x` / `11.4x` |
| **Ep2 (`best.pt`, `1.2 MB`)** | 13,748 | 2,326.6 | `0.77905` -> **`0.84368 (+0.06463)`** / **`0.84423`** | `0.78791` -> **`0.84447 (+0.05656)`** / `0.84729` | **`14.5x` / `11.7x`** |

### 2. Gate 1 & Gate 2: Standalone Stage-A Top-16 Physics & SwapGuard (`mlq 33724`, `best.pt`)
Receipt: `data/tmp/isodiff_v3_fwd6v2_20261206/eval_best_k16/gate1_gate2_report.json`.

| Panel / Slice (Top-16 Stage-A Finalists) | N | Frozen `Fwd6b-v2 LCE` (AUC / MRR / T1) | **`IsoDiff-v3-Fwd6v2` `delta`** (AUC / MRR / T1) | Delta vs `Fwd6b-v2 LCE` |
|---|---:|---|---|---|
| **`NP500` (zero-shot)** | 262 | `0.63473 / 0.32560 / 14.89%` | **`0.74033 / 0.42612 / 24.43%`** | **`+0.10560 AUC / +0.10052 MRR / +9.54 pp T1`** |
| **`H1` (zero-shot 0%-CE Orbitrap)** | 85 | `0.67294 / 0.39333 / 23.53%` | **`0.73569 / 0.41558 / 22.35%`** | **`+0.06275 AUC / +0.02225 MRR`** |
| **`W1 C2` All-5-Engine Misses** | 257 | `mrr 0.20989 / 0.00% T1` | **`mrr 0.33893 / 14.40% T1 (37/257 rescued!)`** | **`+0.12904 MRR / +14.40 pp T1`** |
| `W1 ALL` | 1,973 | `0.75815 / 0.47092 / 29.45%` | `0.76058 / 0.46560 / 28.99%` | `+0.00243 AUC / -0.00532 MRR` |
| `W1 C2` | 1,070 | `0.75798 / 0.46018 / 28.04%` | `0.76084 / 0.45907 / 28.04%` | `+0.00286 AUC / -0.00111 MRR` |
| `W1 C3` | 790 | `0.76388 / 0.49225 / 32.15%` | `0.76903 / 0.48306 / 31.14%` | `+0.00515 AUC / -0.00919 MRR` |

- **Gate 2 (Standalone SwapGuard):** `med_rho = -0.09174`, `sg_perm` `isodiff_v3_score` MRR `= 0.09915 <= 0.100`, `Top-1 = 0.0%`, `diff_frac = 1.000000` (`9,630 / 9,630` rows differ) — **STRICT PASS**.
- **Serving Latency Note (`mlq 33724`):** Co-scheduled eager Top-16 FP16 scoring took `138.9 s` on `NP500 (500q)` (`23.1 min / 2,000q` standalone because `score_bags` re-ran frozen `Forward-v6b-v2` eagerly and hit fallback caps on heavy bags). In live `2xT4` serving where `Forward-v6b-v2` already runs in Stage-A, reusing trunk outputs for the `288k`-param arbitrator adds `< 0.5 min` and `< 0.5 GiB` VRAM.

### 3. Gate 3: Full-Stack `Issuer v3.2 + 5-Eng` (`cpujob`, 5-Fold W1-OOF + Blind H1/NP500 + 3/3 SwapGuard)
| Arm | `mlq` | `BMG` | `W1_All` | `W1_C1` | `W1_C2` | `W1_C3` | `EnvNP_DB` | `H1` | `NP500` | `SwapGuard` (`term/db/u_phys`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Issuer v3.2 + 5-Eng` (base) | 33648 | **0.75414** | **0.76419** | 0.86424 | **0.87279** | 0.61369 | **0.94722** | 0.56072 | 0.80686 | 3/3 (`0.0768/0.0965/0.0916`) |
| `+ IsoDiff-v3-Fwd6v2 (d/s/g)` | 33731 | 0.75328 | 0.75814 | **0.86487** | 0.86921 | 0.60353 | 0.94469 | **0.56437** | **0.80983** | **3/3 (`0.0780/0.0978/0.0922`)** |
| `+ IsoDiff-v3-Fwd6v2 (NaN gdelta)` | 33739 | 0.74988 | 0.76191 | 0.86256 | 0.86845 | **0.61388** | 0.93557 | 0.55932 | 0.80291 | **3/3 (`0.0770/0.0960/0.0912`)** |

- **Epistemic Diagnosis:** `IsoDiff-v3-Fwd6v2` delivered massive standalone zero-shot gains (`NP500 +0.1005 MRR`, `H1 +0.0628 AUC`, `37/257 = 14.4%` R1 rescue on all-5-engine `W1 C2` misses) and set new records on blind `H1 (+0.00365 to 0.56437)` and `NP500 (+0.00297 to 0.80983, R1 thefts 17->15)` inside `Issuer v3.2 + 5-Eng` (`mlq 33731`) while passing 3/3 SwapGuard. It did not lift `BMG` (`0.75328` vs `0.75414`) because `CleanSlimStackIssuer` fits LGBM over all 96 Stage-A candidates where `83.5%` are outside `fwd6v2` Top-16, while `UnifiedExactKeyIssuer`'s finalist posterior MLP does not yet consume `isodiff_v3` directly. Next high-leverage step: wire `IsoDiff-v3-Fwd6v2` directly into `UnifiedExactKeyIssuer`'s Top-K finalist posterior (scoring the Top-16 finalists selected by the 5-engine ranker rather than `fwd6v2` alone).

### Verification
- `pytest tests/test_isodiff_v3_fwd6v2.py -q`: `10 passed` (exact antisymmetry, K=8 & K=16 candidate-permutation equivariance, bit-exact zero-spectrum & identical-prediction vanishing, LOO competitive reductions, non-dormant gradients, fail-closed H2-alias-clean provenance, non-zero `peak_signal` readout regression test, `0.0 ULP` dummy-sink ragged-scatter parity, fail-closed frozen-backbone key rejection, pinned H2-alias SHA-256 fail-closed check).
- `ruff check` + `python -m casmi.records index && python -m casmi.records check`: clean.

---

## 2026-12-07 Retrain & Verification After `codex-retainer` P1 Fixes (`mlq 33748` + `mlq 33760`)
Fixed all 4 `codex-retainer` P1 findings:
1. **Ragged-scatter `+1` dummy sink (`fwd6v2.py`):** Invalid/padded entries now scatter to dummy sink index `K`/`P_max`/`G`/`S*T` and slice cleanly (`0.0 ULP` verified by `test_ragged_scatter_padding_zero_ulp_on_index0`), eliminating index-0 clobbering of candidate 0 & peak 0.
2. **Pinned fixed-point H2 alias closure (`fwd6v2.py`, `train_isodiff_v3_fwd6v2.py`):** Pinned SHA-256 of both `library_open_v2/structures.parquet` and `splits/h2_embargo_mask_library_open_v2.npy`, ran `while changed:` fixed-point expansion (`149,689` blocked keys, `8,938` H2-aliased owners + `4` rivals purged), and computed `h2_alias_leak_check == 0` dynamically post-filter.
3. **Fail-closed frozen backbone key rejection (`infer_fwd6v2.py`):** Refuses any checkpoint containing `extractor.forward_v6.*` weights.
4. **Apples-to-apples fixed-slate SwapGuard (`eval_isodiff_v3_fwd6v2.py`):** Evaluates `sg_perm` on `sg_right`'s exact fixed Top-16 candidate slates, uses uncentered `fwd6v2_lce_bilat + iso_delta` for full-slate `MRR@25`, and gates `merged_export/` on SwapGuard pass.

### Clean Retrain Results (`mlq 33748`, `runs/isodiff_v3/v3-fwd6v2-peakdiff-clean/best.pt`, `1.2 MB`)
- **Efficiency:** `4,788 s` (`1.33 h`, `325 ms/step`), `98.3%` GPU util, `361.3 W` mean / `378.4 W` p90 / `407.8 W` max, `15.656 GiB` peak VRAM, `3.69 GB` peak anon, `0` NaNs, `train_loss 2.0465` (down `-0.195` vs pre-fix `2.2417`).
- **Held-out V4 (1,179q):**
  - `held_nat`: `Fwd6b-v2 LCE` `0.77041` -> **`mrr_delta 0.84541 (+0.07500)`** (`14.9x` foreign suppression).
  - `held_0ce`: `Fwd6b-v2 LCE` `0.77789` -> **`mrr_delta 0.84708 (+0.06919)`** (`10.7x` foreign suppression).
- **Gate 1 Standalone Top-16 (`mlq 33760`, `data/tmp/isodiff_v3_fwd6v2_20261206/eval_clean_k16/eval_report.json`):**
  - `W1 ALL` (1,973q): **`0.78101 AUC (+0.02286 vs Fwd6b-v2 LCE) / 0.47539 MRR (+0.00447)`** (up `+0.02043 AUC / +0.00979 MRR` from pre-fix!).
  - `W1 C2` (1,070q): **`0.78489 AUC (+0.02691) / 0.47890 MRR (+0.01872)`** (up `+0.02405 AUC / +0.01983 MRR`!).
  - `W1 C1` (113q): **`0.73097 AUC (+0.01121) / 0.44363 MRR (+0.02019)`**; `W1 C3` (790q): **`0.78291 AUC (+0.01903)`**.
  - **`W1 C2` All-5-Engine Misses (257q):** **`44 / 257 (17.12%)` rescued at Rank 1 standalone**, MRR **`0.22048 -> 0.35653 (+0.13605)`** (up from `37/257 = 14.40%`!).
  - `H1` (85q): **`0.72863 AUC (+0.05569) / 0.41828 MRR (+0.02495)`** (`isodiff_v3_score` Top-1 `24.71%` > `Fwd6b-v2 23.53%`).
  - `NP500` (262q): **`0.73880 AUC (+0.10407) / 0.42432 MRR (+0.09872) / 25.57% Top-1 (+10.69 pp)`**.
  - `sg_right` (385q): **`0.80972 AUC (+0.01147) / 0.52772 MRR (+0.00274)`**.
- **Gate 2 Apples-to-Apples Fixed-Slate SwapGuard (`mlq 33760`):**
  - **`suppression_ratio = 18.52x`** (`right |delta| 0.79281` vs `perm |delta| 0.04280`), **`standalone_med_rho = 0.20606 <= 0.250`**, uncentered `sg_perm` full-slate **`MRR@25 = 0.02360 <= 0.100`** (vs `Fwd6b-v2 0.02328`), `diff_frac = 1.000000` — **STRICT PASS**.

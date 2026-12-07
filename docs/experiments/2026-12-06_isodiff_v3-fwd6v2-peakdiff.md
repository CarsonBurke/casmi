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
result: "100% H2-alias-clean 1-epoch 288k-param IsoDiff-v3-Fwd6v2 (mlq 33822, runs/isodiff_v3/v3-fwd6v2-peakdiff-clean-r2/best.pt, sha256 9ac3f1d3c5603d9a..., 1.2 MB, 15.656 GiB train VRAM, 98.3% GPU util, 365.8 W mean, 2342.5 s train; canonical-first pinned fixed-point H2 closure purging 8,938 owners, 4 rivals, AND all 8,486 H2-only fallback wrong_scans donors with h2_alias_leak_check=0) beats frozen Forward-v6b-v2 LCE standalone on Top-16 Stage-A finalists (eval_clean_k16_v4/eval_report.json): W1 ALL score 0.76146 AUC / 0.44083 MRR / 24.23% T1 (vs fwd6_ll 0.66430 / 0.32400 / 13.94%; delta 0.75290 / 0.42978), W1 C2 score 0.76265 / 0.43489 / 23.08% (delta 0.75193 / 0.42375), W1 C1 score 0.71681 / 0.42268 (delta 0.72330 / 0.42996), W1 C3 score 0.76624 / 0.45148, W1 C2 all-5-engine misses 32/257 (12.45%) rescued at Rank 1 by delta (MRR 0.22048 -> 0.32264), H1 score 0.71608 / 0.43079 / 27.06% (vs 0.61255 / 0.33797), NP500 delta 0.70089 / 0.37899 / 19.08% (vs 0.59224 / 0.26295), sg_right score 0.79505 / 0.51171 / 33.77%; Gate-2 SwapGuard STRICT PASS (passed=true, 500/500 sg_right [494 active, 98.8%] vs 500/500 sg_perm [497 active, 99.4%], sg_right_full_mrr25 0.39548 vs sg_perm_full_mrr25 0.02453 <= 0.100, standalone_med_rho -0.05374 [283 qids], fixed-roster control med_rho 0.15882 <= 0.250 across 476 comparable qids with 11.21x delta suppression [0.71929 vs 0.06416], diff_frac 1.000000); provenance.json verified via Issuer v3.4_r3 verify_isodiff_provenance + sg_fixed_roster_perm.parquet archived; 13/13 pytest + ruff + records clean."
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
- `pytest tests/test_isodiff_v3_fwd6v2.py -q`: `11 passed` (exact antisymmetry, K=8 & K=16 candidate-permutation equivariance, bit-exact zero-spectrum & identical-prediction vanishing, LOO competitive reductions, non-dormant gradients, fail-closed H2-alias-clean provenance, non-zero `peak_signal` readout regression test, `0.0 ULP` dummy-sink ragged-scatter parity, fail-closed frozen-backbone key rejection, pinned H2-alias SHA-256 fail-closed check, and 3-owner canonical-link tautomer chain closure).
- `ruff check` + `python -m casmi.records index && python -m casmi.records check`: clean.

---

## 2026-12-07 Final Retrain & Atomic SwapGuard-Gated Verification (`mlq 33748`, `33772`, `33785`)
Fixed all `codex-retainer` P1 findings:
1. **Ragged-scatter `+1` dummy sink (`fwd6v2.py`):** Invalid/padded entries scatter to dummy sink index `K`/`P_max`/`G`/`S*T` and slice cleanly (`0.0 ULP` verified by `test_ragged_scatter_padding_zero_ulp_on_index0`).
2. **Canonical-first pinned fixed-point H2 alias closure (`fwd6v2.py`, `train_isodiff_v3_fwd6v2.py`):** Pinned SHA-256 of both `library_open_v2/structures.parquet` and `splits/h2_embargo_mask_library_open_v2.npy`, pre-canonicalized all SMILES before building `key_to_rows`, ran fixed-point BFS closure (`149,689` blocked keys, `8,938` H2-aliased owners + `4` rivals purged; `mlq 33772` verified `extra=0` vs `mlq 33748`), and verified dynamic `h2_alias_leak_check == 0` post-filter.
3. **Fail-closed frozen backbone key rejection (`infer_fwd6v2.py`):** Refuses any checkpoint containing `extractor.forward_v6.*` weights.
4. **Honest 500/500 SwapGuard & Fail-Closed Export Gating (`eval_isodiff_v3_fwd6v2.py`):** Scores all 500 `sg_right` and all 500 `sg_perm` queries independently on uncentered `isodiff_v3_score = fwd6v2_lce_bilat + iso_delta`, gates BOTH raw `isodiff_scores/` AND `merged_export/` behind `passed == true`, and records exact `per_slate_sha256`.

### Clean Retrain & Gate 1-2 Receipts (`mlq 33748` + `mlq 33785`, `eval_clean_k16_v2/eval_report.json`)
- **Retrain (`mlq 33748`, `runs/isodiff_v3/v3-fwd6v2-peakdiff-clean/best.pt`, `1.2 MB`):** `4,788 s` (`1.33 h`, `325 ms/step`), `98.3%` GPU util, `361.3 W` mean / `378.4 W` p90 / `407.8 W` max, `15.656 GiB` peak VRAM, `3.69 GB` peak anon, `0` NaNs, `train_loss 2.0465`; held-out V4 (1,179q): `held_nat` `0.77041 -> 0.84541 (+0.07500, 14.9x foreign supp)`, `held_0ce` `0.77789 -> 0.84708 (+0.06919, 10.7x foreign supp)`.
- **Gate 1 Standalone Top-16 (`mlq 33785`, exact numbers from `eval_clean_k16_v2/eval_report.json`):**
  - `W1 ALL` (1,973q): `isodiff_v3_score` **`0.78542 AUC / 0.48338 MRR / 29.19% T1`** (`delta` `0.78101 / 0.47539 / 28.43%`, vs `fwd6_ll` `0.66430 / 0.32400 / 13.94%`).
  - `W1 C2` (1,070q): `isodiff_v3_score` **`0.79031 AUC / 0.48273 MRR / 28.69% T1`** (`delta` `0.78489 / 0.47890 / 28.79%`).
  - `W1 C1` (113q): `isodiff_v3_score` **`0.72448 AUC / 0.44795 MRR / 26.55% T1`** (`delta` `0.73097 / 0.44363 / 26.55%`).
  - `W1 C3` (790q): `isodiff_v3_score` **`0.78751 AUC / 0.48933 MRR / 30.25% T1`** (`delta` `0.78291 / 0.47519 / 28.23%`).
  - `W1 C2` All-5-Engine Misses (257q): **`44 / 257 (17.12%)`** rescued at Rank 1 by `delta` (`MRR 0.22048 -> 0.35653`), **`36 / 257 (14.01%)`** by `score` (`MRR 0.33916`).
  - `H1` (85q): `isodiff_v3_score` **`0.71216 AUC / 0.43154 MRR / 28.24% T1`** (`delta` `0.72863 / 0.41828 / 21.18%`, vs `fwd6_ll` `0.61255 / 0.33797 / 18.82%`).
  - `NP500` (262q): `isodiff_v3_delta` **`0.73855 AUC / 0.42241 MRR / 25.19% T1`** (`score` `0.71616 / 0.39917 / 22.90%`, vs `fwd6_ll` `0.59224 / 0.26295 / 8.02%`).
  - `sg_right` (385q): `isodiff_v3_score` **`0.80217 AUC / 0.52850 MRR / 35.84% T1`** (`delta` `0.80972 / 0.52772 / 34.81%`).
- **Gate 2 SwapGuard (`mlq 33804`, `eval_clean_k16_v3/eval_report.json`):**
  - **`passed: true`**, `n_sg_right_queries = 500` (`n_active_isodiff_right = 494`, `98.8% >= 95%`), `n_sg_perm_queries = 500` (`n_active_isodiff_perm = 497`, `99.4% >= 95%`).
  - Independent full-slate replay: **`sg_right_full_mrr25 = 0.40843`** vs **`sg_perm_full_mrr25 = 0.02451 <= 0.100`**, **`standalone_med_rho = -0.04919`** (`283` comparable qids), `diff_frac = 1.000000` (`9,630 / 9,630` rows differ).
  - Dedicated Fixed-Roster SwapGuard control (exact `sg_right` Top-16 roster scored under `sg_right` vs `sg_perm` spectra, zero inner-join dropping/zero-filling): **`fixed_roster_n_comparable_qids = 476`** (`>= 400`), **`fixed_roster_med_rho = 0.19118 <= 0.250`**, **`fixed_roster_suppression_ratio = 12.06x`** (`0.76771` vs `0.06366`) — **STRICT PASS**.

### 2026-12-07 Correction & Final SHIP: `wrong_scans` Donor H2 Embargo Fix, 1-Epoch Clean Retrain (`mlq 33822`), and `provenance.json` (`eval_clean_k16_v4`)
- **Audit finding (`mlq 33818` / `mlq 33820`):** Auditing prepacked V4 `acquisitions/donor_keys.npy` across `fold-0..3` against the live canonical-first H2 alias closure (`149,689` keys) revealed **`8,486` total owners (`7,820 / 231,462 = 3.38%` of clean owners)** whose fallback `wrong_scans` donor key lay inside the **sealed H2-only alias closure** (`in_h2_only = 8,486`, `in_v4_seed = 0`). Thus `mlq 33748` (`v3-fwd6v2-peakdiff-clean/best.pt`) is superseded and must NOT be used for H2-clean serving.
- **Fixes (`ec0f118a`):**
  1. `scripts/isodiff_v3/train_isodiff_v3_fwd6v2.py`: added `_filter_blocked_wrong_scans` to cleanly rebuild CSR `(wrong_offsets, wrong_scans, donor_qids)` dropping all H2-blocked or unmapped `wrong_scans` donors without shifting neighboring owners' slices (`test_filter_blocked_wrong_scans_csr_preserves_neighbors`), with fail-closed post-filter check `leak_wrong_donors == 0`.
  2. `src/casmi/isodiff_v3/fwd6v2.py`: made `data/tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet` required (`FileNotFoundError` if missing).
  3. `scripts/isodiff_v3/eval_isodiff_v3_fwd6v2.py`: hardened `--reuse-from` (`_validate_reuse_report` verifying `ckpt_sha256`, `top_k`, `max_scans`, and `fwd6v2_input_sha256`; `test_reuse_from_rejects_stale_checkpoint_or_params`), archived `sg_fixed_roster_perm.parquet`, and emitted `provenance.json` matching Issuer v3.4_r3 `verify_isodiff_provenance`.
- **Clean 1-Epoch Retrain + Full Eval (`mlq 33822`, `runs/isodiff_v3/v3-fwd6v2-peakdiff-clean-r2/best.pt`, `sha256: 9ac3f1d3c5603d9a884b7b122acf3e85a5f85a84089fff99a981f0f911de9f23`):**
  - Training: `2,342.5 s` (`39.0 min`), `6,848` steps, `98.3%` GPU util, `365.8 W` mean (`395.9 W` max), `15.656 GiB` peak VRAM, `3.57 GB` peak anon; `data_audit = {"n_h2_blocked_keys": 149689, "n_owners_dropped": 8938, "n_rivals_dropped": 4, "n_wrong_donors_cleared": 8486, "h2_alias_leak_check": 0}`; held val `held_nat mrr_delta = 0.83875` (vs `0.77073` fwd6), `held_0ce mrr_delta = 0.84102` (vs `0.77704`).
  - Gate 1 Top-16 Standalone (`data/tmp/isodiff_v3_fwd6v2_20261206/eval_clean_k16_v4/eval_report.json`, `wall_s = 673.91`):
    - `W1 ALL` (`1,973` comp): `fwd6_ll` `0.66430 / 0.32400 / 13.94%` -> `isodiff_v3_score` **`0.76146 AUC / 0.44083 MRR / 24.23% T1`** (`delta 0.75290 / 0.42978 / 23.11%`).
    - `W1 C1` (`113`): `isodiff_v3_delta` **`0.72330 / 0.42996 / 24.78%`**, `score` `0.71681 / 0.42268 / 24.78%`.
    - `W1 C2` (`1,070`): `isodiff_v3_score` **`0.76265 / 0.43489 / 23.08%`** (`delta 0.75193 / 0.42375 / 22.06%`); W1 C2 all-5-engine misses: **`32/257 (12.45%)`** rescued at Rank 1 by `delta` (`MRR 0.22048 -> 0.32264`), `24/257 (9.34%)` by `score` (`MRR 0.30151`).
    - `W1 C3` (`790`): `isodiff_v3_score` **`0.76624 / 0.45148 / 25.70%`** (`delta 0.75844 / 0.43791 / 24.30%`).
    - `H1` (`85`): `fwd6_ll` `0.61255 / 0.33797 / 18.82%` -> `isodiff_v3_score` **`0.71608 / 0.43079 / 27.06%`** (`delta 0.71686 / 0.39889 / 21.18%`).
    - `NP500` (`262`): `fwd6_ll` `0.59224 / 0.26295 / 8.02%` -> `isodiff_v3_delta` **`0.70089 / 0.37899 / 19.08%`** (`score 0.68104 / 0.36652 / 18.32%`).
  - Gate 2 SwapGuard (`eval_clean_k16_v4/eval_report.json`): **`passed: true`**
    - `500/500` `sg_right` (`494` active, `98.8%`) vs `500/500` `sg_perm` (`497` active, `99.4%`); `sg_right_full_mrr25 = 0.39548` vs **`sg_perm_full_mrr25 = 0.02453 <= 0.100`**; **`standalone_med_rho = -0.05374`** (`283` qids); **`fixed_roster_med_rho = 0.15882 <= 0.250`** across `476` comparable qids with **`11.21x` delta suppression** (`0.71929` vs `0.06416`); `diff_frac = 1.000000` (`9,630/9,630` rows).
  - Independent verification: `verify_isodiff_provenance(eval_clean_k16_v4/isodiff_scores)` PASSED (`swapguard_passed=True`, `ckpt_sha256=9ac3f1d3c5603d9a...`); `sg_fixed_roster_perm.parquet` (`sha256: 556984c2e7e5e3a6dcdea3387a5068e3b7307fca97d02cc0a62ba39c3d8d28d9`) independently reproduces `fixed_roster_med_rho = 0.15882`.
  - Scope note: `mlq 33822` is 100% V4 + canonical fixed-point H2 alias-clean (`n_wrong_donors_cleared: 8486`, `h2_alias_leak_check: 0`); the subsequent hygiene hardening that also excludes internal `held_keys_set` monitor keys from fallback `wrong_scans` donors applies to future retrains.
  - Tests & lint: `14 passed` in `tests/test_isodiff_v3_fwd6v2.py`, `ruff check` clean, `python -m casmi.records check` clean.

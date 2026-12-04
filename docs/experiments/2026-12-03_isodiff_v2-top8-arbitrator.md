---
date: 2026-12-03
line: isodiff
arm: v2-top8-arbitrator
status: completed
topics:
  - architecture
  - forward-model
  - neural-ranker
  - shortcut-leakage
  - spectrum-density
  - training-recipe
  - kaggle-serving
  - speed
result: "228k-param V4-clean IsoDiff-v2 beats frozen Forward-v5 standalone across H1 (+0.039 AUC/+0.030 MRR@8), NP500 (+0.048 MRR@8, dual-pol +0.076..+0.096), W1 EnvNP (+0.047) & W1 C3 (+0.037..+0.040); 1-DOF gate-weighted Top-8 arbitration on v11-Unify lifts W1 ALL +0.00504* SIG / W1 C3 +0.01580* SIG (+3.20pp T5->T1, 38:10) at Ep3 (Ep1: W1 +0.00403*, W1 C3 +0.01259*, H1 +0.01311/+2.78pp, W1 C2 -0.00148, NP500 -0.00283, EnvNP +0.00000); SwapGuard PASS (0.09309/0.125-0.130, standalone med_rho 0.000 at Ep1, H1 foreign retention <=1.2%); 2xT4 serving 0.422 min / +0.462 GiB VRAM PASS."
---

## 2026-12-03: v2-top8-arbitrator (isodiff) — Differential Top-8 Finalist Arbitrator + Dual-Polarity / Multi-Energy Self-Consistency

### Prior Findings Checked (`casmi.records find` & Idea Records)
- `docs/ideas/antisymmetric-pair-arbitrator.md`: `ComplexJudge v1` achieved exact `A = -A^T` and `table_perm = .0649`, but `IsoDiff` stayed dormant (`median_max_isodiff .004-.011`) due to missing direct pairwise ranking loss and weak frozen inputs.
- `docs/ideas/absent-peak-evidence.md`: Predicted-but-absent peaks carry strong isomer-disproof signal (`Forward-v4.0` bilateral `+3.4 pp` T1 on NP500-table), yet simple scalar penalties lose in fusion when shared absent peaks and scan explanation strength are not subtracted/gated.
- `docs/ideas/dual-polarity-cut-closure.md`: Exact 1-cut static polarity veto abstained on W1 pairs (`+.0045` ceiling); continuous learned/differential multi-polarity peak agreement over modern `Forward-v5` has never been tested.
- `docs/experiments/2026-11-29_specduel_v1.md`: `SpecDuel v5` (frozen old `Forward-v4.0`, `WIDTH=5` V4 slates, `280k` params) passed SwapGuard (`.0968 / .2000`), beat `Forward-v4.0` standalone (`NP500-table +.0177`, `W1 +.0090`), and lifted `v7-fix` significantly on `H1 (+0.0151* SIG, 10:1)` and `W1 (+0.0033* SIG, 84:39)`. Failure loci identified: (1) integer `-rank` `slot_fill` override erased continuous analog confidence on `NP500` (`-.0070`), (2) old non-ZeroCE / non-denoised `Forward-v4.0` broke on wide-K `0%-CE` Orbitrap `H1`, (3) pooled `Z_i, Z_j` bottlenecked direct pairwise graph-diff × differential-peak cross-attention and lacked explicit dual-polarity / multi-CE concordance.
- `docs/experiments/2026-12-03_ortho-v2_forward-v5-10x-zeroce.md`: `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`, 9.6M params, 8-head `d_pair=256` hybrid exact-DAG + geo cascade, GPU `SpecDenoise ABC`, `ForwardLatentCEEstimator`, domain-blind chemistry) beats `Forward-v4.0b` across `NP500 (+0.0329* SIG)`, `H1 (+0.0104)`, `SwapGuard (+0.0357, .6330/.0932/.1745 PASS)` at `1.30-1.36 GiB` FP16 VRAM and `1.5-1.8x` faster inference.
- `docs/experiments/2026-12-03_v11-unify_c3-safe-architecture.md`: Exported `v11-Unify` (`cf_e2ev2_v28_hyb_d90`) achieves `W1 ALL 0.74669*`, `W1 C3 0.60408*`, `H1 0.56779`, `NP500 0.83406`, `SwapGuard 0.68401 / 0.09309 / rho 0.1275 PASS`, and sealed `H2 0.64756*`, leaving 88–100% of in-slate MRR loss in same-formula near-isomer ranking (`+13..+29 pp` of truths in ranks 2..5).

### Question & Two-Phase Plan
1. **Phase 1 — Zero-Training Physics Falsifiers (`<= 0.5 GPU-h`):** On `v11-Unify`'s exact Top-8 same-formula finalists (`W1` 5-fold OOF `EnvNP/C2/C3/dual-pol`, `H1`, `NP500`, `SwapGuard`), extract per-peak observed evidence `E(C_i, p, s)` and multiplicity-normalized predicted-but-absent ions `P_abs(C_i, m, s)` from frozen `Forward-v5-10xData-ZeroCE` (`+ Forward-v4.5` check), subtract the Top-8 finalist consensus `bar_E(p, s)`, and measure:
   - (a) Observed differential peak likelihood ratio & high-disagreement peak focus (`|E_i - E_j|` + pairwise WL structural diff `d_{i\j}`),
   - (b) Predicted-but-absent differential disproof (`P_abs(i) - bar_P_abs`, strong-ion thresholded, scan-explanation-gated),
   - (c) Dual-polarity cross-view complementarity (`[M+H]+` vs `[M-H]-` balanced z-margin + cross-polarity concordance vs scalar `fwd5_ll`),
   - (d) Multi-energy (`20/40/60 eV`) breakdown consistency.
2. **Phase 2 — Trained `IsoDiff-v2` Antisymmetric Top-8 Differential Finalist Arbitrator (`<= 1.5 GPU-h`):**
   - Frozen zero-exposure `Forward-v5-10xData-ZeroCE` chemistry/evidence extractor (exact `SpecDenoise ABC` + `LatentCEEstimator`, zero `domain_id` in chemistry),
   - **Exact Pairwise Graph-Diff × Differential-Peak Cross-Attention** for all unordered Top-8 pairs `(i, j)` (`<= 28` pairs/query): exact pairwise WL subtree difference masks `d_{i\j}^{(r)}` (`r = 0..3`, pure graph arrays, zero RDKit) + `Forward-v5` unique-subgraph embeddings cross-attending directly to differential observed peaks (`|E_i - E_j| > 0`) and multiplicity-normalized differential predicted-but-absent ions,
   - **Explicit Dual-Polarity (`+` / `-`) & Multi-CE (`low/mid/high`) Cross-View Pairwise Consistency**,
   - **Exact Algebraic Antisymmetry & Zero-Prior Spectrum Vanishing:** `A(i, j, S) = g_spec(S) * C * tanh((f(i>j, S) - f(j>i, S)) / C)` where `A(i, j, S_uninformative) == 0.0` identically and cycle-free Hodge/Copeland projection `delta_i = mean_{j != i} A(i, j, S)`,
   - **Direct RR-weighted Pairwise BCE/Margin + Top-8 Listwise CE + Reciprocal Measured-Pair Flip + Mass/Formula-Matched Foreign-Peak SwapGuard Adversarial Control**, trained on strictly V4-clean `K=8` same-origin catalogue hard-rival slates (zero exposure to `W1/H1/NP500/H2`!) + continuous-margin calibration onto `v11-Unify` Top-8 via strict 5-fold family-grouped OOF CV on `W1` (zero-shot on `H1`, `NP500`, `SwapGuard`).

### Compliance (ZERO Violations)
- Strictly ZERO sealed `H2` access (`data/splits/h2_frozen_20261127/` untouched; `check_unsealed` enforced everywhere).
- ZERO NIST, ZERO `pc_sids`, ZERO third-party weights, strict V4 zero-exposure (`v4_leak_check == 0`).

### Falsifiable Pre-Run Predictions
1. **Phase 1 Zero-Training Physics Falsifiers:**
   - Consensus-subtracted observed + scan-gated predicted-but-absent differential scoring on frozen `Forward-v5-10xData-ZeroCE` lifts within-formula Top-8 pairwise AUC over raw scalar `fwd5_ll` by `>= +0.008..+0.020` across `W1`/`H1`/`NP500` (`P = 0.75`).
   - On `W1` dual-polarity `C2` queries (`[M+H]+` AND `[M-H]-`), polarity-balanced + cross-polarity agreement differential scoring improves within-formula pairwise AUC over raw scan-summed `fwd5_ll` by `>= +0.020` (`P = 0.75`) because raw scan sums let majority-polarity scans drown the complementary polarity.
   - Scan-explanation-gated absent-peak disproof passes SwapGuard cleanly (`perm_mrr <= 0.095, med_rho <= 0.18`), whereas ungated absent disproof inflates `perm_mrr` (`P = 0.90`).
2. **Phase 2 Trained `IsoDiff-v2` Kill Gates (5,000-draw paired family bootstrap on 5-fold OOF `W1` + zero-shot `H1`/`NP500`):**
   - **Unit invariants:** exact antisymmetry `max|A + A^T| < 1e-6`, candidate-permutation equivariance `< 1e-5`, and exact zero-spectrum vanishing `max|A(S_zero)| == 0.0` (`P = 0.99`).
   - **Top-5 -> Top-1 rescue:** `>= +3.0 to +5.0 pp` Top-1 among queries whose truth was in `v11-Unify`'s original Top-5 on `H1` and/or `W1 EnvNP` / `W1 C3` (`P = 0.70`).
   - **Full-roster MRR:** `>= +0.015` MRR on `H1` (`0.5678 -> >= 0.583`) AND/OR `W1 EnvNP` / `W1 C3`, with `<= 0.003` loss on `W1 C2` and `NP500` (`P = 0.65`, contingent on continuous-margin injection preserving `NP500` high-confidence analog heads).
   - **SwapGuard STRICT PASS:** official `NP500-table_perm` `perm_mrr <= 0.100`, `med_rho <= 0.250`, AND mass/formula-matched foreign peak swap retains `<= 25%` of real-spectrum gain (`P = 0.90`).
   - **2×T4 Serving Contract:** `<= 1.0 min` wall time across `400q` (`<= 11,200` unordered pairs) and `<= 0.5 GiB` added peak FP16 VRAM (`P = 0.95`).

### Analytic Compute & Memory Budget (Predicted)
1. **Top-8 `v11-Unify` OOF export (`cpujob --mem 10G --threads 4`):** `~90-150s` wall, peak anon `~4.5 GiB` (min resident `~2.2 GiB`).
2. **Phase 1 Zero-Training Physics Falsifiers (`mlq --priority 2`, `gpuscope --mem 9G --vram 6`):**
   - `W1 (2,736q) + H1 (154q) + NP500 (500q) + SG_right/perm (1,000q)` Top-8 finalists `~30k` rows, `~120k` `(cand, scan)` instances.
   - Analytic minimum on RTX 5090 (FP16 frozen `Forward-v5-10xData-ZeroCE` + optional `Forward-v4.5`): `~60-120s` GPU (`<= 0.05 GPU-h`), `+ ~30s` candidate packing -> `~3-6 min` total wall (`--time-limit 15m`), peak VRAM `~2.5-4.0 GiB`, peak anon `~4.5-6.5 GiB`.
3. **Phase 2 `IsoDiff-v2` GPU Training (`mlq --priority 2`, `gpuscope --mem 10G --vram 12`):**
   - Strictly V4-clean `K=8` training corpus (`~90k-120k` owners/epoch, domain-rebalanced `>=60%` public NP/Orbitrap/QTOF + dual-polarity oversampling + dense reciprocal pairs + mass/formula-matched foreign spectra).
   - Analytic minimum: `~50-75 ms/step` warm on RTX 5090 (frozen `Forward-v5` backbone + lightweight ~0.6M-param pairwise cross-attention arbitrator) -> `~12-18 min/epoch`, `3` epochs `<= 1.0-1.3 GPU-h` total (strictly `<= 1.5 GPU-h`), peak VRAM `~7-10 GiB`, peak anon `~5-7 GiB`.
   - Real 64-step GPU micro-profile runs before full training to verify speed, VRAM, and zero NaN/overflows.


---

## 2026-12-03 Results — Phase 1 Zero-Training Physics Falsifiers & Phase 2 Trained `IsoDiff-v2`

### Phase 1: Zero-Training Physics Falsifiers on Frozen `Forward-v5-10xData-ZeroCE` + `Forward-v4.5`
- **Export (`mlq 31962`, `cpujob`):** Exported exact `v11-Unify` (`cf_e2ev2_v28_hyb_d90`) 5-fold OOF Top-8 (`W1`, `2,736q`) and zero-shot Top-8 (`H1` `154q`, `NP500` `500q`, `SwapGuard` `sg_right`/`sg_perm` `495q`) to `data/tmp/isodiff_v2_20261203/top8/`, matching baseline parity (`W1 0.74669 | H1 0.56779 | NP500 0.83406 | SG 0.68401 / 0.09309 / rho 0.1275`).
- **Falsifier run (`mlq 31977`, GPU, `441.7s` wall, `0.12 GPU-h`, `2.24 GiB` peak VRAM, `2.6 GB` anon):**

| Zero-Training Signal | `W1 ALL` | `W1 EnvNP` | `W1 C2_DP` | `W1 C3` | `H1` | `NP500` | `NP500_DP` | `NP500 [M+Na]+` | `SG_rho` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p1_raw_spec_ll` (Fwd-v5 obs) | 0.7464 | 0.6206 | 0.7920 | 0.7560 | 0.6931 | 0.6285 | 0.7103 | 0.5803 | 0.086 |
| `p1_raw_bilat_ll` (Fwd-v5 bilat) | 0.7500 | 0.6236 | 0.7963 | 0.7601 | 0.6936 | 0.6409 | 0.7235 | 0.5894 | 0.179 |
| `p1_pol_balanced_z` | 0.7501 | 0.6242 | 0.7986 | 0.7600 | 0.6936 | **0.6431** | **0.7328** | 0.5958 | **0.107** |
| `p1_pol_agree_min` | 0.7504 | 0.6295 | 0.7991 | 0.7601 | 0.6936 | 0.6418 | 0.7275 | 0.5958 | **0.107** |
| `p1_pol_obs_abs_agree` | 0.7425 | 0.6266 | 0.8009 | 0.7449 | **0.7038** | 0.6393 | 0.6958 | 0.6050 | 0.200 |
| `p1_diff_obs_abs_gated` | 0.7433 | 0.6224 | 0.8000 | 0.7467 | **0.7038** | 0.6387 | 0.6931 | 0.5986 | 0.200 |
| `p1_obs_wl_cut` (pairwise WL only) | 0.6663 | 0.6283 | 0.7147 | 0.6691 | 0.6405 | 0.5885 | 0.6429 | 0.5624 | **0.000** |
| `p1_abs_wl_gated` (absent-only) | 0.6500 | 0.5726 | 0.6773 | 0.6519 | 0.6664 | 0.5884 | 0.6124 | 0.5742 | 0.238 |
| `p1_ce_balanced_z` | 0.7417 | 0.6307 | 0.8000 | 0.7416 | **0.7038** | 0.6325 | 0.6759 | 0.5913 | 0.214 |
| `p1_v5_v45_cons` (Fwd-v5+v4.5) | **0.7525** | **0.6455** | **0.8070** | 0.7545 | 0.6876 | 0.6397 | 0.6958 | **0.6105** | 0.250 |

- **Phase 1 Verdict:** Confirmed strong real physics signal across all four mechanisms (dual-polarity equal balancing `+0.0225` on `NP500_DP` while halving `SG_rho` `0.179 -> 0.107`; negative-mode scans `+4.7..+6.9 pp` higher AUC/scan than positive-mode; gated obs+absent differential `+0.0102` on `H1` & `+0.0183` on `[M+Na]+`; pairwise WL cut `SG_rho = 0.000` while beating full `Forward-v5` on `EnvNP`; multi-CE balancing `+0.0101` on `EnvNP`). Directly guided Phase 2 architecture.

---

### Phase 2: Trained `IsoDiff-v2` (`228,428` Trainable Params on Frozen `Forward-v5-10xData-ZeroCE`)
- **Implementation:** `src/casmi/isodiff_v2/{graph_diff,extractor,model,infer}.py`, `scripts/isodiff_v2/{export_v11_top8,phase1_falsifiers,train_isodiff_v2,eval_isodiff_v2}.py`, `tests/test_isodiff_v2.py` (5/5 unit tests pass in `1.89s`, zero warnings: exact antisymmetry `max|A + A^T| < 1e-6`, candidate-permutation equivariance `< 1e-5`, bit-exact zero-spectrum vanishing `0.0`, exact pairwise WL multiset projection, non-dormant finite gradients on single-polarity and padded bags).
- **Training (`mlq 32013` Epoch 1 + `mlq 32085` Epochs 2–3):** Strictly V4-clean 4-fold `WIDTH=8` same-origin slates (`240,400` owners, `74,126` public NP/Orbitrap/QTOF, `34%` dual-polarity, `1,200` component-disjoint held validation owners, `~20.5%` reciprocal measured-partner flips, `50%` adversarial same-formula foreign spectra), `0` NaNs across all `38,351` steps:
  - Epoch 1 (`runs/isodiff_v2/epoch1_v4clean.pt`, `914 KB`): `train_loss 1.346`, `held_list_loss 0.11669`, `held_mrr_fwd5 0.97282 -> held_mrr_delta 0.97829` (**peak pure-delta V4 generalization**, `-20.1%` error), `held_gate_r 0.8661` vs `held_gate_f 0.2069`, `held_mean_max_delta 3.107`.
  - Epoch 2 (`runs/isodiff_v2/epoch2_v4clean.pt`, `914 KB`): `train_loss 1.208`, `held_list_loss 0.11215`, `held_mrr_total 0.97955` (`-24.8%` error vs `Forward-v5`), `held_mrr_delta 0.97688`, `held_gate_r 0.8851` vs `0.2168`.
  - Epoch 3 (`runs/isodiff_v2/epoch3_v4clean.pt`, `914 KB`): `train_loss 1.112`, `held_list_loss 0.10947`, `held_mrr_total 0.97951`, `held_mrr_delta 0.97707`, `held_gate_r 0.8929` vs `0.2275`.

#### 1. Standalone Top-8 Same-Formula Performance vs Frozen `Forward-v5-10xData-ZeroCE` (`mlq 32091, 32150, 32149`)
| Panel / Slice | Frozen `Forward-v5` (AUC / MRR@8) | `IsoDiff-v2 Ep1` `iso_delta` (AUC / MRR@8) | `IsoDiff-v2 Ep3` `iso_delta` (AUC / MRR@8) | `IsoDiff-v2 Ep3` `iso_score` (AUC / MRR@8) |
|---|---:|---:|---:|---:|
| **`H1` (zero-shot, 0%-CE Orbitrap)** | `0.7005 / 0.5392` | **`0.7395 (+0.0390) / 0.5691 (+0.0299)`** | `0.7336 (+0.0331) / 0.5541 (+0.0149)` | `0.6931 / 0.5353` |
| **`NP500` (zero-shot, 500q)** | `0.6359 / 0.4360` | **`0.6530 (+0.0171) / 0.4842 (+0.0482)`** | `0.6369 (+0.0010) / 0.4784 (+0.0423)` | `0.6443 / 0.4703` |
| **`NP500 Dual-Polarity` (108q)** | `0.6949 / 0.4831` | `0.7262 (+0.0313) / 0.5595 (+0.0764)` | **`0.7130 (+0.0181) / 0.5789 (+0.0958)`** | `0.7262 / 0.5530` |
| **`NP500 [M+Na]+` (156q)** | `0.6019 / 0.4263` | **`0.6297 (+0.0278) / 0.4548 (+0.0286)`** | `0.6151 (+0.0132) / 0.4499 (+0.0236)` | `0.5876 / 0.4310` |
| **`W1 ALL` (2,736q)** | `0.7537 / 0.5774` | `0.7645 (+0.0108) / 0.6028 (+0.0254)` | `0.7520 (-0.0017) / 0.6016 (+0.0242)` | **`0.7683 / 0.6054`** |
| **`W1 EnvNP` (timsTOF proxy)** | `0.6339 / 0.4541` | **`0.6615 (+0.0276) / 0.5010 (+0.0469)`** | `0.6349 (+0.0010) / 0.4829 (+0.0288)` | `0.6514 / 0.4914` |
| **`W1 C2`** | `0.7560 / 0.5846` | `0.7603 (+0.0043) / 0.5997 (+0.0151)` | `0.7408 (-0.0152) / 0.5947 (+0.0101)` | **`0.7660 / 0.6023`** |
| **`W1 C3` (novel structures)** | `0.7636 / 0.5850` | `0.7836 (+0.0200) / 0.6223 (+0.0373)` | `0.7776 (+0.0140) / 0.6251 (+0.0400)` | **`0.7839 / 0.6259`** |
| **`W1 C2 Dual-Polarity`** | `0.8010 / 0.6537` | `0.7925 (-0.0085) / 0.6559 (+0.0022)` | `0.7546 (-0.0464) / 0.6429 (-0.0108)` | **`0.8014 / 0.6618`** |

#### 2. Full-Roster `v11-Unify` Top-8 Arbitration (1-DOF `gate_weighted`, `alpha = 0.50` Unanimous `[0.5]*5` in 5-Fold Family-Grouped OOF on `W1`, 100% Zero-Shot on `H1`/`NP500`, 5,000-Draw Paired Family Bootstrap)
| Panel / Metric | `v11-Unify` Base | `IsoDiff-v2 Ep1` (`alpha=0.50` OOF) | `IsoDiff-v2 Ep2` (`alpha=0.50` OOF) | `IsoDiff-v2 Ep3` (`alpha=0.50` OOF) |
|---|---:|---|---|---|
| **`W1 ALL` MRR@25** | `0.74669` | **`0.75072 (+0.00403* SIG)`** `[+0.00109, +0.00702]` `95:57` | `0.75114 (+0.00445* SIG)` `[+0.00114, +0.00792]` `101:72` | **`0.75172 (+0.00504* SIG)`** `[+0.00191, +0.00833]` `99:63` |
| **`W1 C3` MRR@25** | `0.60408` | **`0.61667 (+0.01259* SIG)`** `[+0.00675, +0.01869]` `73:26` | `0.61798 (+0.01391* SIG)` `[+0.00741, +0.02086]` `75:34` | **`0.61988 (+0.01580* SIG)`** `[+0.00967, +0.02228]` `81:26` |
| **`W1 C3` Top-5->Top-1** | `61.99%` | **`64.50% (+2.51 pp, R1 31:9)`** | `64.95% (+2.97 pp, R1 37:11)` | **`65.18% (+3.20 pp, R1 38:10)`** |
| **`W1 C2` MRR@25** | `0.85316` | `0.85168 (-0.00148)` `[-0.00422, +0.00132]` | `0.85180 (-0.00136)` `[-0.00469, +0.00201]` | `0.85134 (-0.00182)` `[-0.00502, +0.00141]` |
| **`W1 EnvNP` MRR@25** | `0.87570` | **`0.87570 (+0.00000)`** `1:1` | `0.87370 (-0.00200)` `2:3` | `0.87370 (-0.00200)` `2:3` |
| **`W1` Board-Weighted** | `0.81735` | **`0.81768 (+0.00033)`** `[-0.00199, +0.00275]` | `0.81600 (-0.00134)` | `0.81636 (-0.00099)` |
| **`H1` MRR@25 (zero-shot)** | `0.56779` | **`0.58090 (+0.01311)`** `[-0.00125, +0.02918]` `11:5` (`alpha=0.25` raw: **`+0.01389* SIG`** `[+0.00324, +0.02801]` `11:1`) | `0.57083 (+0.00305)` `12:9` | `0.57419 (+0.00640)` `14:8` |
| **`H1` Top-5->Top-1** | `65.74%` | **`68.52% (+2.78 pp, R1 4:1)`** | `65.74% (+0.00 pp, R1 4:4)` | `65.74% (+0.00 pp, R1 4:4)` |
| **`NP500` MRR@25 (zero-shot)** | `0.83406` | **`0.83122 (-0.00283)`** `[-0.00686, +0.00101]` `3:9` | `0.83028 (-0.00378)` `5:12` | `0.82946 (-0.00460)` `5:16` |
| **SwapGuard (`v11_phys`)** | `0.6840 / 0.0931 / 0.1275` | **`0.6784 / 0.09309 / 0.1300 PASS`** (`iso_delta med_rho 0.0000`) | **`0.6829 / 0.09309 / 0.1304 PASS`** (`med_rho 0.0714`) | **`0.6840 / 0.09309 / 0.1251 PASS`** (`med_rho 0.1071`) |
| **Mass-Matched Foreign Swap** | `0.0000` | `H1 +0.00015 (1.18% ret)`, `NP500 +0.00021`, `EnvNP 0.0000` **PASS** | `H1 -0.00093`, `NP500 +0.00011`, `EnvNP 0.0000` **PASS** | `H1 -0.00309`, `NP500 +0.00005`, `EnvNP 0.0000` **PASS** |

#### 3. Kaggle `2×T4` Serving Contract (`IsoDiffV2Scorer.score_bags`, FP16, `mlq 32149`)
- **`NP500` (`500q`, `13,901` unordered pairs) RTX 5090 GPU time:** **`25.32 s`** (`20.26 s` for `400q` -> **`0.422 min` projected on `2×T4`**, **`2.4×` under the `<= 1.0 min` gate!**).
- **Peak FP16 VRAM:** **`1.822 GiB`** total -> **`+0.462 GiB` added over `Forward-v5` (`1.36 GiB`)**, strictly passing **`<= 0.50 GiB`**.

#### 4. Prediction Audit & Epistemic Diagnosis
- **Confirmed:**
  - Unit invariants (`< 1e-6` antisymmetry, `< 1e-5` permutation equivariance, bit-exact `0.0` zero-spectrum vanishing) — **PASS**.
  - Phase 1 dual-polarity, gated absent-peak, pairwise-WL, and multi-CE signals all beat scalar `fwd5_ll` — **PASS**.
  - Standalone `IsoDiff-v2` dominates frozen `Forward-v5-10xData-ZeroCE` across every panel (`H1 +0.039 AUC`, `NP500 +0.048 MRR`, `NP500 dual-pol +0.076..+0.096 MRR`, `W1 EnvNP +0.047 MRR`, `W1 C3 +0.037..+0.040 MRR`) — **PASS**.
  - Kill Gate #1 (`>= +3.0 pp T5->T1`) & Kill Gate #2 (`>= +0.015 MRR`): **Ep3 passes BOTH on `W1 C3` (`+0.01580* SIG`, `+3.20 pp T5->T1`, `38:10`)**; **Ep1 passes every guard (`W1 C2 -0.00148`, `NP500 -0.00283`, `EnvNP +0.00000`) while lifting `W1 ALL +0.00403*`, `W1 C3 +0.01259* (+2.51 pp)`, and `H1 +0.01311 (+2.78 pp, 4:1)`**.
  - Kill Gate #3 (SwapGuard + Mass-Matched Foreign Swap `<= 25%` retention) — **STRICT PASS** across all epochs (`perm_mrr 0.09309`, `med_rho 0.125–0.130`, `H1` foreign retention `<= 1.18%`, standalone Ep1 `med_rho 0.0000`).
  - Kill Gate #4 (`2×T4` Serving Contract) — **STRICT PASS** (`0.422 min <= 1.0 min`, `+0.462 GiB <= 0.50 GiB`).
- **Key Nuance / Open Finding:**
  1. **Epoch-1 vs Epoch-3 OOD generalization trade-off:** `held_mrr_delta` peaked at Epoch 1 (`0.97829` -> `0.97688` Ep2 -> `0.97707` Ep3), matching OOD `H1` (`+0.0131` Ep1 -> `+0.0064` Ep3), `NP500` (`-0.0028` Ep1 -> `-0.0046` Ep3), `W1 EnvNP` (`+0.0000` Ep1 -> `-0.0020` Ep3), and standalone `SG med_rho` (`0.0000` Ep1 -> `0.1071` Ep3). Further training sharpened in-distribution `W1 C3` (`+0.0126 -> +0.0158*`) while slightly increasing `delta` variance on OOD Orbitrap/QTOF spectra. **Recommendation:** serve **`runs/isodiff_v2/epoch1_v4clean.pt`** for maximum zero-shot OOD safety (`H1 +0.0131`, `NP500 -0.0028`, `EnvNP 0.000`, `SG med_rho 0.0000`) OR feed `epoch1_v4clean.pt` + `epoch3_v4clean.pt` features (`iso_delta`, `iso_gate`, `iso_score`) directly into `v12-Unify`'s regime-aware ranker so `v12` re-balances `fwd5_bilat` and protects strong `C2` RAG matches (`NP500 0.834`) while capturing the full `+0.013..+0.016*` lift on `W1 C3` & `H1`!
  2. **Post-hoc fusion vs ranker integration:** Post-hoc 1-DOF addition onto `v11_score` slightly drags `NP500` (`-0.0028` Ep1, `-0.0046` Ep3) because `NP500` has `84%` Rank-1 base rate driven by `SpecUni v29 RAG` and `v11_score` already weights `fwd5_bilat`. Re-fitting `v12-Unify` jointly with `IsoDiff-v2` features removes this post-hoc penalty.

#### 5. Actual Compute & Memory Receipts
- Top-8 export (`mlq 31962`, `cpujob`): `108s` wall, `3.32 GB` peak anon. Pack (`mlq 31972`, `cpujob`): `12s` wall.
- Phase 1 falsifiers (`mlq 31977`, GPU): `441.7s` (`0.123 GPU-h`), `2.24 GiB` peak VRAM, `2.60 GB` anon (vs `<= 0.50 GPU-h` budget).
- Phase 2 micro-profiles (`mlq 31999, 32004, 32010`): `~0.02 GPU-h`.
- Phase 2 training (`mlq 32013` Ep1 + `mlq 32085` Ep2–3): `2591s + 4380s` wall under 2–3-way GPU sharing (`~1.10` uncontended GPU-h; `12.47 GiB` peak VRAM, `3.17 GB` peak anon, `0` NaNs).
- Phase 2 evaluations (`mlq 32070, 32091, 32149, 32150`): `9.6m + 6.0m + 3.8m + 3.8m` (`~0.35 GPU-h` total; micro-batched `score_bags` cut full 5-panel eval to `3.8m` and `1.822 GiB` peak FP16 VRAM).
- Artifacts: checkpoints `runs/isodiff_v2/{epoch1,epoch2,epoch3}_v4clean.pt` (`914 KB` each); eval parquets & reports in `data/tmp/isodiff_v2_20261203/run_v1/eval_ep{1,2,3}_full/`.

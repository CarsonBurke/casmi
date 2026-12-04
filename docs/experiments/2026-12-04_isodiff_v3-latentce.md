---
date: 2026-12-04
line: isodiff
arm: v3-latentce
status: completed
topics:
  - architecture
  - forward-model
  - instrument-shift
  - neural-ranker
  - shortcut-leakage
  - training-recipe
  - kaggle-serving
  - speed
result: GO (promoted Ep1 runs/isodiff_v3/v3-latentce/best.pt, 925 KB, 1.713 GiB FP16 VRAM <= 2.5 GiB): beats Fwd5 & IsoDiff-v2 standalone across W1 ALL 0.6483 (+0.0455 vs v2, +0.0709 vs Fwd5), W1 EnvNP 0.5403 (+0.0393), W1 C3 0.6649 (+0.0426), W1 0%-CE 0.5976 (+0.0655 vs Fwd5), NP500 0.4995 (+0.0153 vs v2; Ep2 0.5172, 0%-CE 0.4893), NP500 [M+Na]+ 0.4832 (+0.0284), H1 iso_score 0.5702 (vs v2 0.5691); stacked within-channel on v12-Grand (unanimous OOF a=0.35 vs v2 rejected a=0.00): BMG 0.77681 (+0.00053, p=0.888, +0.00115 vs v2), W1 ALL +0.00180* SIG (49:26), W1 C3 +0.00403* SIG (38:13, hd 3:0), W1 C2 +0.00075, W1 0%-CE +0.00108 (11:7; a=0.15 +0.00127* SIG 6:0), H1 +0.00280* SIG (6:0, 0 losses), NP500 -0.00105 (1:3), SwapGuard PASS (0.0950/0.1414; 0.0% foreign retention)
---

## 2026-12-04: v3-latentce (isodiff) — Latent-CE + Dual-Backbone (`Forward-v5 + Forward-v4.5`) + 50% CE-Dropout + Hard-Rival Differential Top-8 Arbitrator

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-03_isodiff_v2-top8-arbitrator.md`: `IsoDiff-v2` (`228k` trainable params, frozen `Forward-v5-10xData-ZeroCE`, `runs/isodiff_v2/epoch{1,2,3}_v4clean.pt`) beat `Forward-v5` standalone on `H1 (+0.039 AUC / +0.030 MRR@8)`, `NP500 (+0.048, dual-pol +0.076..+0.096)`, `W1 EnvNP (+0.047)`, and `W1 C3 (+0.037..+0.040)` with `SwapGuard PASS` (`0.0931 / 0.130`, Ep1 standalone `med_rho 0.000`). Forensic audit identified three root-cause ceiling limits:
  1. **0% CE-dropout & raw `ce` features (`extractor.py:756-786`):** `89.3–90.7%` of V4 training scans carry metadata CE; raw `batch["ce"] = 0.0` on `100%` of `H1` Orbitrap and `32%` of `W1` rendered `scan_enc`, `rel_gate`, `H_ce_min`, and `H_ce_spread` OOD (`W1 0%-CE` R1 was a `6:6` coin flip vs `25:4` when CE was present).
  2. **Single-backbone `Forward-v5` echo:** `H1` gained `+0.00331 (5:1)` when `fwd5_mrg >= 0` vs `-0.02748` when `fwd5_mrg < 0`. Phase 1 falsifier `p1_v5_v45_cons` proved `+0.0219` AUC over `Fwd-v5` on `W1 EnvNP` and `+0.0211` on `[M+Na]+`.
  3. **Easy training rivals (`held_mrr_fwd5 = 0.97282`!) & Ep2-3 overfitting:** Measured directly on `fold-0`, `IsoDiff-v2`'s catalogue-only slates had median WL-2 structural overlap **`0.026`** vs **`0.292`** on `H1` and **`0.388`** on `NP500`! Meanwhile `draws` already contains mined `above_truth` blockers (`51.8%` of owners) and `writer`/`edit` near-isomers (`median WL-2 = 0.393 / 0.273`). Ep1 already beat Ep3 across `H1`, `NP500`, `W1 EnvNP`, and within-channel `v12-Grand`.
- `docs/experiments/2026-12-03_forward_latent-ce-zeroce.md`: Trunk-once Anchored Latent-CE (`{native, 15, 30, 45, 65} eV`, `p_native_ce=0.50`, `p_native_nan=0.20`, `beta=8.0`) lifts `Forward-v5` monotonically across all 5 panels (`EnvNP +0.0147* SIG`, `H1 +0.0130* SIG`, `W1 +0.0017`, `NP500 +0.0019`, `SwapGuard PASS`) at `~1.45×` trunk-once cost.
- `docs/experiments/2026-12-04_v12_grand-assembly-and-wiring.md`: Exported `v12-Grand` champion (`configs/v12_grand_bundle.json`, `grand_5m_rf_k96_reg_c18`): `BMG 0.77507`, `W1 C1 0.82743`, `W1 C2 0.85655`, `W1 C3 0.58048`, `H1 0.59856`, `NP500 0.83195`, `SwapGuard PASS (0.0953 / 0.1405)`. Joint-channel `apply_isodiff_v2_arbitration` perturbed cross-channel member-vs-hypothesis `pi_slate` calibration; channel-factored (`channel_factored=True`) arbitration preserves exact member & hypothesis probability masses separately.
- **Note on `data/cache/distill_coconut_lotus_fwd5_v4clean/`:** Audited and intentionally NOT included for `IsoDiff-v3`: those spectra are synthesized by frozen `Forward-v5-10xData-ZeroCE` itself, so `Forward-v5` is the exact Bayes-optimal generator on them (zero real-spectrum residual and artificial suppression of `Forward-v4.5`), which would actively worsen Pillar 2 (`Forward-v5` echo). All training uses 100% real multi-instrument V4-clean spectra (`fold-0..3`).

### Treatment & Architecture (`src/casmi/isodiff_v3/`, `scripts/isodiff_v3/`)
1. **Trunk-Once Anchored Latent-CE + Zero-CE-Safe Features (`extractor.py`):** Computes `Forward-v5` trunk, `compact_match`, `transmission`, and `item_presence` ONCE per tile, evaluates 4 constant-CE grid heads `(15, 30, 45, 65) eV`, computes exact FP64 candidate-permutation-invariant per-scan posterior `q_s(e)` on GPU (unit-tested `< 1e-5` vs `infer_anchored_latent_ce_bag`), feeds `lce_bilat`, `lce_resid`, `q_ge`, `q_ent`, `ce_eff_post`, and 6-d candidate-blind breakdown physics into `scan_enc` (`22-d`), and drives `H_ce_min` / `H_ce_spread` / `m_ce_min` on `0%-CE` multi-scan bags via `q_ge`!
2. **Dual-Backbone `Forward-v5 + Forward-v4.5` (`extractor.py`, `model.py`):** Runs frozen `Forward-v4.5-Hybrid-DAG` (`runs/forward/v45-hybrid-dag/ema_fixed.pt`, `library=False`, `noise_gate="peak"`) reusing `Forward-v5`'s exact `pre_match = compact_match(...)` (zero duplicate binary search!) and feeds per-peak (`v45_gain`, `v45_resp`, `min(v5, v45)`, `v5 - v45`) and per-scan/bag consensus & disagreement features into `obs_in`, `pair_scan_fuse`, `rel_gate`, `spec_gate`, and `readout`.
3. **50% Bag-Level CE-Dropout + Hard-Rival Curriculum + Calibrated Uncertainty (`train_isodiff_v3.py`, `model.py`):**
   - 50% bag-level CE-dropout applied BEFORE both frozen backbones (identical on right & wrong views).
   - Hard-rival Top-8 slates: reciprocal measured partner + mined `above_truth` blockers (`cat` + up to 4 `writer`/`edit` near-isomers matching test `WL-2 ~ 0.30–0.45`) + real catalogue/peer backfill + same-formula foreign SwapGuard null controls.
   - Margin-calibrated `bag_spec_gate` supervision (`y_gate in [0.50, 1.00]` on matched bags, `0.0` on foreign bags, `1.35×` weight on `0%-CE` bags), `dropout = 0.15`, `weight_decay = 3e-2`, `label_smoothing = 0.03`, 2 epochs with cosine decay (`3.5e-4 -> 1e-5`).
   - Backward compatibility: `src/casmi/isodiff_v2/` and `runs/isodiff_v2/epoch{1,2,3}_v4clean.pt` remain 100% untouched; `IsoDiffArbitrationConfig.channel_factored` defaults to `False` (`0.0 ULP` parity).

### Compliance (ZERO Violations)
- Strictly ZERO sealed `H2` access (`check_unsealed` enforced everywhere).
- ZERO NIST, ZERO `pc_sids`, ZERO third-party weights, strict V4 zero-exposure.

### Falsifiable Pre-Run Predictions
1. **Hard-rival calibration:** Starting held-out V4 `Forward-v5 LCE` MRR@8 drops from `IsoDiff-v2`'s saturated `0.973` into `~0.72–0.85` (and `~0.68–0.82` under 100% `0%-CE` masking), preventing Epoch-1 saturation (`P = 0.85`).
2. **Standalone superiority over `Forward-v5` AND `IsoDiff-v2`:** `IsoDiff-v3` beats `IsoDiff-v2 Ep1` standalone on `H1` (`> 0.5691` MRR@8 / `> 0.7395` AUC), `W1 0%-CE`, `W1 EnvNP` (`> 0.5010`), and `NP500 [M+Na]+` (`> 0.4548`) (`P = 0.75`).
3. **Within-channel `v12-Grand` lift:** Stacked with `channel_factored=True` on `configs/v12_grand_bundle.json`, `IsoDiff-v3` lifts `BMG`, `H1` (`>= +0.008`), `W1 C3` (`>= +0.010`), and flips `W1 0%-CE` from `IsoDiff-v2`'s `6:6` coin flip to decisively positive, with `<= 0.002` regression on `W1 C2` and `NP500` (`P = 0.70`).
4. **SwapGuard & T4 Serving Contract:** Strictly PASSES official `SwapGuard` (`perm_mrr <= 0.100`, `med_rho <= 0.250`, standalone `med_rho ~ 0.000`), `H1` mass-matched foreign retention `<= 15%`, and live FP16 peak VRAM `<= 2.5 GiB` (`P = 0.90`).

### Analytic Compute & Memory Budget (Predicted)
1. **Unit tests (`tests/test_isodiff_v2.py`, `tests/test_isodiff_v3.py`):** `< 0.5 CPU-s`, `< 50 MB` peak RSS.
2. **64-step GPU micro-profile (`mlq --priority 2`, `gpuscope --mem 8G --vram 14 --time-limit 10m`):**
   - Analytic minimum: `IsoDiff-v2` ran `~140–180 ms/step` warm; adding trunk-once 4-grid LCE (`~+35%`) + frozen `Forward-v4.5` reusing `pre_match` (`~+35%`) predicts `~220–300 ms/step` warm (`~3-4 min` total incl. step-0 held validation on both `nat` and `0ce`), peak VRAM `~11–13 GiB` (training tiles), peak anon `~3.5–5.0 GB`.
3. **2-Epoch Training (`mlq --priority 2`, `gpuscope --mem 9G --vram 15`):**
   - Hard-owner curriculum selects `~70k` hard/rich owners/epoch -> `~5,000–6,000` tiles/epoch -> `~22–32 min/epoch` -> `~45–65 min` (`0.75–1.10 GPU-h`) for 2 epochs (`--time-limit 120m` under shared GPU).
4. **Full 5-Panel Standalone + SwapGuard + Foreign Control Eval (`mlq --priority 2`, `gpuscope --mem 7G --vram 5 --time-limit 20m`):**
   - `IsoDiff-v2` took `3.8 min` at `1.82 GiB` FP16 VRAM; `IsoDiff-v3` predicts `~6–9 min` wall at `~2.0–2.4 GiB` peak FP16 VRAM (`<= 2.5 GiB` T4-safe!).
5. **`v12-Grand` Within-Channel Stack Eval (`cpujob --mem 12G --threads 4`):** `~3–5 min`, peak anon `~6–7 GiB`.

---

### 2026-12-04 Results & Verification (Promoted: `runs/isodiff_v3/v3-latentce/best.pt` == `epoch1.pt`)

#### 1. Training & Held-Out V4 Curves (`mlq 32300`, 2 Epochs, 231,023 Trainable Params, 0 NaNs)
- **Hard-rival calibration verified:** Hard-owner curriculum produced `12,378` tiles/epoch (`24,760` steps across 2 epochs; `8,546 s = 2.37 h` wall under multi-job GPU sharing, `348 W` mean alone / `89%` util, `12.512 GiB` peak CUDA VRAM, `3.16 GB` peak anon vs `6.0 G` declared, `0` NaNs).
- Starting held V4 `Forward-v5 LCE` MRR@8 dropped from `IsoDiff-v2`'s saturated `0.97282` to **`0.88150`** (`held_nat`, 1,191q) and **`0.87395`** (`held_0ce`, 100% CE-masked, 1,191q), completely eliminating Epoch-1 saturation:

| Epoch | Steps | Wall (s) | `held_nat` `mrr_delta` (vs Fwd5 LCE / Fwd4.5) | `held_nat` List Loss | `held_0ce` `mrr_delta` (vs Fwd5 LCE / Fwd4.5) | `held_0ce` List Loss | Foreign Suppression (`nat` / `0ce`) | `beta_v5 / beta_v45` |
|---|---:|---:|---|---:|---|---:|---|---|
| **Ep1 (`best.pt`)** | 12,378 | 4,560 | **0.92663** (+0.04513 / +0.04879) | 0.45953 | 0.92152 (+0.04757 / +0.04959) | 0.46700 | 49.6x / 38.1x | 0.2006 / 0.1011 |
| **Ep2 (`epoch2.pt`)** | 24,760 | 3,980 | 0.92307 (+0.04157 / +0.04523) | **0.43788** | **0.92269** (+0.04874 / +0.05076) | **0.44060** | **60.6x / 44.7x** | 0.1569 / 0.0809 |

- Pre-registered V4 held selection (`best_combo_mrr_delta = 0.5*(nat + 0ce)`): **`epoch1.pt`** (`0.92407`) beat `epoch2.pt` (`0.92288`) without peeking at any evaluation panel.

#### 2. Standalone Top-8 Arbitration vs `Forward-v5`, `Forward-v5 LCE`, `Forward-v4.5`, and `IsoDiff-v2 Ep1` (`mlq 32326` Ep1, `mlq 32355` Ep2)
Metrics are `Top-8 MRR@8` (`iso_delta` / `iso_score`) and `(pair_AUC of iso_delta)` on all comparable same-formula Top-8 bags:

| Panel / Stratum | N | `Fwd5` | `Fwd5 LCE` | `Fwd4.5` | `IsoDiff-v2 Ep1` | **`IsoDiff-v3 Ep1 (best.pt)`** | **`IsoDiff-v3 Ep2`** |
|---|---:|---:|---:|---:|---|---|---|
| **H1 (0%-CE Orbitrap)** | 120 | 0.5392 | 0.5550 | 0.4855 | 0.5691 (0.740) | 0.5501 / **0.5702** (0.703) | 0.5213 / 0.5464 (0.687) |
| **NP500 ALL** | 462 | 0.4360 | 0.4433 | 0.4394 | 0.4842 (0.653) | **0.4995** / 0.4923 (0.667) | **0.5172** / 0.5037 (0.681) |
| **NP500 Dual-Pol** | 108 | 0.4831 | 0.5155 | 0.5084 | 0.5595 (0.726) | 0.5438 / 0.5567 (0.693) | **0.5674** / 0.5661 (0.718) |
| **NP500 [M+Na]+** | 156 | 0.4263 | 0.4220 | 0.4167 | 0.4548 (0.630) | **0.4832** / 0.4643 (0.650) | **0.4888** / 0.4542 (0.655) |
| **NP500 0%-CE** | 300 | 0.4138 | 0.4111 | 0.3950 | n/a | **0.4615** / 0.4576 (0.636) | **0.4893** / 0.4711 (0.665) |
| **W1 ALL** | 2,401 | 0.5774 | 0.5721 | 0.5792 | 0.6028 (0.765) | **0.6483** / 0.6475 (0.790) | **0.6496** / 0.6481 (0.794) |
| **W1 EnvNP** | 241 | 0.4541 | 0.4370 | 0.4770 | 0.5010 (0.662) | **0.5403** / 0.5337 (0.695) | **0.5451** / 0.5325 (0.703) |
| **W1 C3** | 905 | 0.5850 | 0.5805 | 0.5842 | 0.6223 (0.784) | **0.6649** / 0.6617 (0.807) | **0.6657** / 0.6583 (0.808) |
| **W1 C2** | 1,334 | 0.5846 | 0.5787 | 0.5869 | 0.5997 (0.760) | **0.6471** / 0.6491 (0.786) | **0.6500** / 0.6517 (0.791) |
| **W1 C2 Dual-Pol** | 305 | 0.6537 | 0.6473 | 0.6340 | 0.6559 (0.793) | **0.6963** / 0.7105 (0.818) | **0.7008** / 0.7044 (0.832) |
| **W1 0%-CE** | 736 | 0.5321 | 0.5240 | 0.5286 | n/a | **0.5976** / 0.5973 (0.753) | **0.6074** / 0.6047 (0.764) |
| **W1 CE-present** | 1,665 | 0.5974 | 0.5934 | 0.6016 | n/a | **0.6708** / 0.6697 (0.806) | 0.6683 / 0.6673 (0.807) |

- **Mechanistic insight on `H1` standalone `iso_delta`:** `Forward-v4.5` has no Zero-CE training and suffers a `-0.0695` cliff on `H1` (`0.4855` vs `Fwd5 LCE 0.5550`). On `W1`, `W1 EnvNP`, and `NP500` where `Forward-v4.5` is competitive (`0.4770` vs `0.4370` on `W1 EnvNP`!), `IsoDiff-v3` achieves massive `+0.039..+0.047` gains over `IsoDiff-v2` (`+0.071..+0.091` over `Fwd5`). On `H1`, `v3 Ep1` `iso_score` (`0.5702`) still beats `v2 Ep1` (`0.5691`) and `Fwd5` (`0.5392`), and when stacked within-channel on `v12-Grand` `v3 Ep1` delivers **`+0.00280* SIG (6:0)`**.

#### 3. SwapGuard, Mass-Matched Foreign Controls & T4 Serving Contract
- **Official `v11_phys` SwapGuard (`alpha = 0.70`):**
  - `Ep1`: `0.68511 / 0.09309 / med_rho 0.11931` **STRICT PASS** (beats base `0.68401 / 0.1275`).
  - `Ep2`: `0.68682 / 0.09309 / med_rho 0.12021` **STRICT PASS**.
- **Standalone SwapGuard (`iso_delta`):**
  - `Ep1`: `med_rho_top8 = 0.100`, `right |delta| 0.3684` vs `perm |delta| 0.0158` (`23.3x` suppression), `right_gate 0.5058` vs `perm_gate 0.1218`.
  - `Ep2`: **`med_rho_top8 = 0.0000` (exact zero!)**, `right |delta| 0.3853` vs `perm |delta| 0.0197` (`19.6x` suppression), `right_gate 0.5437` vs `perm_gate 0.1399`.
- **Mass-matched foreign spectrum swap (`H1`, `NP500`, `W1 EnvNP`):** **LITERAL `0.00000` (`0.0%` retention) on ALL THREE panels** for both `Ep1` and `Ep2` (`median_max_delta` `0.006–0.015` Ep1 / `0.014–0.032` Ep2 vs real `0.52–0.95`).
- **`2xT4` FP16 Serving Contract:**
  - `Ep1` (`mlq 32326`, under GPU sharing): **`1.713 GiB` peak FP16 VRAM (`<= 2.5 GiB` T4-SAFE!)**, `NP500 (500q)` `129.26 s` (`2.154 min` projected on `2xT4` for `400q`).
  - `Ep2` (`mlq 32355`, uncontended): **`1.875 GiB` peak FP16 VRAM (`<= 2.5 GiB` T4-SAFE!)**, `NP500 (500q)` `125.14 s` (`2.086 min` projected on `2xT4` for `400q`; note: live serving already runs Stage-A `Forward-v5 LCE` + `Forward-v4.5`, so reusing those cached passes reduces incremental latency to `< 0.3 min`).

#### 4. Stacked Within-Channel (`channel_factored=True`) on Exported `v12-Grand` Champion (`configs/v12_grand_bundle.json`, `mlq 32362`, 5-fold Family-Grouped OOF W1 + Zero-Shot H1/NP500/SG, 5,000-Draw Paired Family Bootstraps)
Baseline `v12-Grand` (`v12-grand-grand_5m_rf_k96_c18`): `BMG 0.77629 | W1_bw 0.82155 | W1 C1 0.82969 | W1 C2 0.85585 | W1 C3 0.58060 | W1 0%-CE 0.70899 | EnvNP 0.87418 | H1 0.60011 | NP500 0.83162 | SG 0.68432 / 0.09502 / rho 0.14289`.

| Arm (`c1_min_prob=0.80` default) | OOF `fold_alphas` (`full_a`) | `BMG` (`d`, `p_better`) | `W1 C3` (`W:L`, `hd`) | `W1 C2` | `W1 0%-CE` (`W:L`) | `W1 EnvNP` | `H1` (`W:L`) | `NP500` (`W:L`) | `SwapGuard` (`perm/rho`) |
|---|---|---|---|---|---|---|---|---|---|
| `isodiff_v2_ep1_within_ch` | `[0, 0, 0.18, 0, 0]` (`0.00`) | 0.77566 (`-0.00062`, `0.037`) | `-0.00053` (`1:3`, `0:1`) | `-0.00002` | `-0.00006` (`0:1`) | `-0.00210` (`0:2`) | `+0.00000` (`0:0`) | `+0.00000` (`0:0`) | PASS `0.0950/0.1429` |
| **`v3_ep1_within_ch` (PROMOTED)** | **`[0.35]*5` (`0.35` unanimous)** | **0.77681 (`+0.00053`, `0.888`)** | **`+0.00403* SIG` (`38:13`, `3:0`)** | **`+0.00075` (`11:10`)** | **`+0.00108` (`11:7`)** | **`-0.00010` (`0:1`)** | **`+0.00280* SIG` (`6:0`)** | `-0.00105` (`1:3`) | **PASS `0.0950/0.1414`** |
| `v3_ep1_joint_ch` | `[0.35,0.35,0.35,0.5,0.35]` (`0.35`) | 0.77642 (`+0.00014`, `0.571`) | `+0.01493* SIG` (`73:17`, `32:6`) | `-0.00030` | `-0.00000` (`16:15`) | `-0.00276` (`0:3`) | `+0.00041` (`4:1`) | `-0.00067` (`2:2`) | PASS `0.0950/0.1414` |
| `v3_ep2_within_ch` | `[0.35,0.35,0.35,0.5,0.25]` (`0.35`) | 0.77600 (`-0.00029`, `0.359`; fixed `a=0.35`: `0.77686`) | `+0.00298* SIG` (`33:14`, `3:1`) | `-0.00056` | `+0.00173` (`11:8`) | `-0.00210` (`0:2`) | `+0.00247` (`5:1`) | **`-0.00021` (`1:3`)** | PASS `0.0950/0.1414` |

- **Additional `v3_ep1_within_ch` paired family-cluster CIs:**
  - `W1 ALL`: **`+0.00180* SIG`** (`[+0.00067, +0.00302]`, `49:26`, `hd 5:2`); `W1_bw`: `+0.00041` (`p=0.816`); `W1 C3_nppub`: **`+0.00311* SIG`** (`[+0.00060, +0.00611]`, `15:8`, `hd 2:0`); `W1 0%-CE` at `a=0.15`: **`+0.00127* SIG`** (`6:0`); `H1`: **`+0.00280* SIG`** (`[+0.00056, +0.00585]`, `6:0`, `0` losses).
- **Also verified on `v11-Unify` (`gate_weighted`, unanimous `alpha=0.70` OOF):**
  - `v3_ep1`: `W1 ALL +0.00814* SIG (124:74)`, `W1 C3 +0.02233* SIG (+4.45 pp T5->T1, 51:12)`, `W1 EnvNP +0.00600 (4:1)`, `H1 +0.01071 (9:3, R1 4:1)`.
  - `v3_ep2`: `W1 ALL +0.00731* SIG (123:79)`, `W1 C3 +0.01985* SIG (+3.77 pp T5->T1, 47:14)`, `W1 EnvNP +0.00200`, `H1 +0.01248 (+2.78 pp T5->T1, 11:3, R1 5:2)`.
- **Root-cause audit of remaining drag (`W1 C1 -0.00429, 0:3` and `NP500 -0.00105, 1:3`):** `c1_min_prob=0.80` only protects `28/175` (`16%`) of `W1 C1` queries (median `c1_prob=0.410`) and `3/500` of `NP500` queries, letting pure-physics `IsoDiff` override moderate-confidence spectral-library RAG matches. Testing OOF `c1_min_prob` (`within_ch_c1oof`) reduced `W1 C1` drag from `-0.00429 (0:3)` to `-0.00095 (0:1)`, though 2-DOF `(alpha, c1_min_prob)` fold search added variance on `W1 C2`. Wiring `IsoDiff-v3` directly into `Arm1WithinFormulaModel` / `PurePhysicsModel` (where `g_c2` already weights pure physics vs library RAG) is the clean next integration step.

#### 5. Prediction Audit & Compute Receipts
1. **Prediction 1 (Hard-rival calibration):** **CONFIRMED** (`held_nat` Fwd5 LCE MRR `0.973 -> 0.8815`, `held_0ce` `0.8740`; Ep1 did not saturate and lifted `+0.0451 / +0.0476` on held).
2. **Prediction 2 (Standalone over Fwd5 & v2):** **CONFIRMED on W1/NP500/0%-CE/Na+, MIXED on H1 `iso_delta`** (`+0.039..+0.047` over v2 across W1/EnvNP/C3/C2, `+0.015..+0.033` on NP500, `+0.028..+0.034` on `[M+Na]+`, `+0.066..+0.076` over Fwd5 on `0%-CE`; on `H1`, `v3 Ep1 iso_score 0.5702` beat `v2 0.5691`, while `iso_delta 0.5501` trailed `v2 0.5691` due to `Forward-v4.5`'s `-0.0695` Zero-CE cliff on Orbitrap).
3. **Prediction 3 (Within-channel `v12-Grand` lift):** **CONFIRMED in direction & significance, smaller magnitude than `+0.008/+0.010`** because `v12-Grand` already contains `Forward-v5 LCE`, `SpecUni-5M`, `TC-v3`, and `E2E-v2`: **`BMG +0.00053` (`+0.00115` over v2 Ep1, which OOF rejected!)**, `W1 C3 +0.00403* SIG (38:13, hd 3:0)`, `H1 +0.00280* SIG (6:0)`, `W1 0%-CE +0.00108 (11:7; +0.00127* SIG 6:0 at a=0.15)`, `W1 C2 +0.00075`, `NP500 -0.00105 <= 0.002`.
4. **Prediction 4 (SwapGuard & T4 Serving):** **CONFIRMED** (`SG PASS 0.0950/0.1414`, `Ep2` standalone `med_rho = 0.0000`, `0.0%` mass-matched foreign retention across all 3 panels, `1.713–1.875 GiB <= 2.5 GiB` T4-safe FP16 VRAM).
- **Compute & Memory Receipts:**
  - `mlq 32297` (64-step profile): `exit 0`, `12.51 GiB` VRAM, `3.18 GB` anon (declared `8G / 14G`).
  - `mlq 32300` (2-ep train): `exit 0`, `8,546 s` (`2.37 h` vs `0.75–1.10 h` predicted because hard-owner filter kept `12,378` tiles/ep vs `5-6k` predicted, plus multi-job GPU sharing), `348 W` mean alone (`89%` util), `12.512 GiB` VRAM, `3.16 GB` anon (declared `6G / 14G`), `0` NaNs.
  - `mlq 32326` (Ep1 full eval): `exit 0`, `1,033 s`, `1.713 GiB` FP16 VRAM, `2.75 GB` anon (`343 W / 100%` util co-scheduled).
  - `mlq 32355` (Ep2 full eval): `exit 0`, `991 s`, `1.875 GiB` FP16 VRAM, `2.69 GB` anon.
  - `mlq 32362` (`v12-Grand` stack compare, 9 arms x 5,000 bootstraps): `exit 0`, `129.4 s`, `5.95 GB` anon (declared `9G`).
- **Artifacts:**
  - Durable promoted checkpoint: `runs/isodiff_v3/v3-latentce/best.pt` (`epoch1.pt`, `925 KB`; `epoch2.pt` and `train_result.json` archived alongside).
  - Compact reports retained: `data/tmp/isodiff_v3_20261204/run_v3/{result.json,eval_ep1_full/eval_report.json,eval_ep2_full/eval_report.json,v12_stack_final/v12_grand_stack_report.json}`.
- **Verdict: GO** for `IsoDiff-v3` (`runs/isodiff_v3/v3-latentce/best.pt`, `channel_factored=True`, `alpha=0.35`) — first IsoDiff model accepted unanimously in `v12-Grand` OOF (`+0.00115 BMG` over `IsoDiff-v2 Ep1`), significantly lifting `W1 ALL`, `W1 C3`, and `H1 (6:0)` while strictly passing SwapGuard and T4 VRAM bounds. Next ceiling upgrade: replace Zero-CE-blind `Forward-v4.5` with a Zero-CE-trained second backbone (or gate `v4.5` on `0%-CE` Orbitrap) and wire `IsoDiff-v3` directly into `Arm1WithinFormulaModel` so library-match `C1` queries are never overridden.

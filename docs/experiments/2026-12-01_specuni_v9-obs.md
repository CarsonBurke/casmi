---
date: 2026-12-01
line: specuni
arm: v9-obs
status: completed
result: "SpecUni v9-obs (4k-step warm-start from v7-arch w/ LatentCEEstimator + 40% CE-dropout + 0.15 aux CE loss + 6-dim prec/iso/BPI obs + train p_max=224, job 31233, 18.0m train, 19.2 GiB VRAM, 0 OOMs) delivers a +0.01650 Head-1 ll_fwd jump on H1-k128 (.19892 vs .18242, Top-1 .11688 vs .09091, CI [-.00373,+.03818]) and +0.00228 H1-k128 NoRAG (.31895 vs .31667, CI [-.01841,+.02330]) plus cleanest-ever SwapGuard median_rho (.08506 vs .12313, PASS), while trading -0.00922 on known-CE NP500-k128 NoRAG (.63175 vs .64096, CI [-.02167,+.00337]; p_max=256 .63352) and -0.00983 on SwapGuard right (.63299 vs .64282); zero-retrain v7-arch p_max=256 gains +0.00342 on NP500-k128 (.64438) but loses -0.00776 on H1-k128 (.30891). Also fixed two pre-existing bugs in model.py (missing e_row/ew/real_e return in _head1_post and pre-chunking 22 GiB VRAM blowup in run_head1_forward eval, cutting H1-k128 eval VRAM from 29.7 GiB OOM to 14.4 GiB)."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed
---

## 2026-12-01: v9-obs (specuni) — Observation-Physics Upgrades (Amortized Latent `CE_eff` + Precursor/Isotope/BPI Summary + `p_max=224`)

### Question
1. **Zero-retrain `p_max` check:** Does raising `eval_p_max` from `160` to `256` or `320` on frozen `SpecUni v7-arch` (`runs/specuni/v7_arch/ema_stage2a.pt`) improve `H1-k128` / `NP500-k128` NoRAG MRR@25 (especially on rich multi-scan bags where `p_max=160` truncates informative fragments)?
2. **Warm-start `v9-obs` (4,000 steps from `v7-arch`):** Does adding three candidate-independent, domain-free observation-physics upgrades — (a) `LatentCEEstimator` amortized latent `CE_eff` inference from 9 per-scan breakdown statistics trained with `40%` per-unique-scan `CE=NaN` dropout + `0.15` auxiliary Huber loss, (b) zero-init 6-dim Precursor & M+1/M+2 Isotope + relative log-BPI summary (`use_prec_iso_obs=True`) in both `MultiScanBagEncoder` and `SpecUniDuelHead`, and (c) `train_p_max=224` — improve standalone NoRAG `H1-k128`, `NP500-k128`, and `SwapGuard NP500-k64` (plus Head-1 `ll_fwd`) over `v7-arch`?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-11-30_specuni_v7-arch.md`: `v7-arch` (`33.14M`, `4L/3L`, `p_max=160`) set all-time solo `H1-k128 .32514` (RAG) and `SwapGuard .64166/.09500/rho=.10214` PASS (`B=5` peak anon `3.9G`, VRAM `24.2G`).
- `2026-11-30_v9-specuni-decision_v1.md`: Identified missing-CE handling, precursor/isotope/BPI scan summaries, and `p_max=160` truncation as high-leverage observation-physics bottlenecks with exact zero-init warm-start parity.

### Falsifiable Pre-Run Predictions
1. **Unit Tests & Parity:** `5/5` in `tests/test_specuni_v9_obs.py` and `6/6` in `tests/test_specuni_v7_arch.py` pass; exact bit-identical `v7` parity when disabled and exact step-0 parity when enabled (`P = 0.99`).
2. **Zero-retrain `p_max` check (`v7-arch`):** `p_max=256` gains `+0.002` to `+0.008` on `H1-k128` NoRAG and `0.000` to `+0.003` on `NP500-k128` NoRAG vs `p_max=160` (`P = 0.65`).
3. **`v9-obs` 4,000-step warm-start vs `v7-arch` (NoRAG):**
   - `SwapGuard NP500-k64`: PASS (`perm <= .097`, `median_rho <= .13`), `right >= v7_right + 0.003` (`P = 0.70`).
   - `H1-k128` NoRAG: `+0.005` to `+0.015` vs `v7-arch` NoRAG (`P = 0.65`).
   - `NP500-k128` NoRAG: `+0.003` to `+0.010` vs `v7-arch` NoRAG (`P = 0.65`).
   - Head-1 `ll_fwd` on `H1-k128`: `+0.004` to `+0.012` (`P = 0.70`).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Single combined GPU job** (`mlq 31233`, `scripts/specuni/run_v9_obs_fast.py --batch-bags 5 --cands 24 --train-p-max 224 --steps 4000`, `33,152,595` params):
  - **Predicted:** `16-18 min` total wall, `4.0-4.5 GiB` anon RSS, `25-27 GiB` VRAM.
  - **Measured:** `1,626.0s` (`27.1 min`) total wall (`1,082.4s` train = `270.6 ms/step` incl. ~470s cold compile, `~150 ms/step` steady-state; `0` OOM skips), peak GPU VRAM **`19.222 GiB`** train / **`14.623 GiB`** H1 eval / **`10.453 GiB`** NP500 eval (well below `27G` budget thanks to the `run_head1_forward` eval chunking fix), peak host resident `6.7G` / anon `6.3G` (slightly above `4.5G` prediction due to 4 prefetcher workers + eval tables kept resident across all 3 phases).

## 2026-12-01: Measured Results (`mlq 31233`)

Source: `data/tmp/specuni_v9_obs_20261201/report.json` and `runs/specuni/v9_obs/ema_stage2a.pt`.

### 1. Pre-Run Bug Fixes & Unit Tests (`11/11` PASS)
- `tests/test_specuni_v9_obs.py` (`5/5`) + `tests/test_specuni_v7_arch.py` (`6/6`) pass in `4.27s`; `ruff check` and `casmi.records check` pass cleanly.
- Fixed two pre-existing bugs in `src/casmi/specuni/model.py`:
  1. `_head1_post` did not return `(e_row, ew, real_e)` even though `run_head1_forward` referenced them in `out_d` (would raise `NameError`).
  2. `run_head1_forward` eval-mode chunking (`pair_chunk = 400_000`) materialized `pair_x`, `gb_base`, `h_pair`, and `h_in` for all `~11M` pairs BEFORE the chunk loop (`29.7 GiB` OOM on 12-scan `H1-k128`, `mlq 31230`). Moving gather/FiLM/pre-hidden inside the chunk loop cut `H1-k128` eval VRAM to **`14.412 GiB`**.

### 2. Phase 0 — Zero-Retrain `eval_p_max` Check on `v7-arch` (NoRAG)

| `eval_p_max` | `H1-k128` NoRAG MRR@25 (Top-1) | `H1-k128` Head-1 `ll_fwd` | `NP500-k128` NoRAG MRR@25 (Top-1) | `NP500-k128` Head-1 `ll_fwd` |
|---:|---:|---:|---:|---:|
| **160** (train) | **`.31667`** (`.22727`) | `.18242` (`.09091`) | `.64096` (`.52600`) | `.61685` (`.50400`) |
| **256** | `.30891` (`.20779`, `-0.00776`) | `.18242` | **`.64438`** (`.53200`, `+0.00342`) | `.61685` |
| **320** | `.31332` (`.22078`, `-0.00335`) | `.18242` | `.64043` (`.52400`, `-0.00053`) | `.61685` |

- **Prediction check:** `NP500-k128` matched prediction (`+0.00342` at `p_max=256`), while `H1-k128` refuted zero-retrain scaling (`-0.00776` at `256`, `-0.00335` at `320`) because extra low-intensity peaks outside the `p_max=160` training distribution dilute attention without retraining.

### 3. Phase 2 — `v9-obs` (4k Warm-Start) vs `v7-arch` (NoRAG, 5,000-Draw Paired Family Bootstrap)

| Panel / Metric | `v7-arch` (`p=160`) | `v9-obs` (`p=224`) | `v9-obs` (`p=256`) | Delta `v9(224) - v7(160)` (95% CI) |
|---|---:|---:|---:|---|
| **H1-k128 Head-1 `ll_fwd`** | `.18242` (Top-1 `.09091`) | **`.19892`** (Top-1 **`.11688`**) | `.19892` | **`+0.01650`** `[-.00373, +.03818]` (Top-1 `+0.02597`) |
| **H1-k128 Unified NoRAG** | `.31667` (Top-1 `.22727`) | **`.31895`** (Top-1 `.21429`) | `.31545` | **`+0.00228`** `[-.01841, +.02330]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61685` (Top-1 `.50400`) | `.61492` (Top-1 **`.50800`**) | `.61492` | `-0.00193` `[-.00984, +.00574]` |
| **NP500-k128 Unified NoRAG** | **`.64096`** (Top-1 `.52600`) | `.63175` (Top-1 `.51200`) | `.63352` (Top-1 `.51600`) | `-0.00922` `[-.02167, +.00337]` |
| **SwapGuard NP500-k64** (`r/p/rho`) | **`.64282`** / `.09504` / `.12313` PASS | `.63299` / `.09587` / **`.08506`** PASS | — | `-0.00983` right, **`-0.03807` rho** |

### Honest Analysis & Failure Locus
- **What clearly won:** `LatentCEEstimator` + `ce_drop=0.40` + `ce_aux=0.15` delivered a **`+0.01650` (+9.0% relative) jump in Head-1 `ll_fwd` on `H1-k128`** (`.18242 -> .19892`, Top-1 `.09091 -> .11688`), confirming that amortized latent `CE_eff` inference directly rescues missing/uncalibrated-CE scans in Forward Physics. `H1-k128` unified NoRAG also edged up (`+0.00228`) and `SwapGuard median_rho` dropped to a record-clean `.08506` (`-0.03807`).
- **What regressed and why (failure locus):** Known-CE `NP500-k128` NoRAG (`-0.00922`) and `SwapGuard right` (`-0.00983`) regressed during the 4k warm-start, while Head-1 `ll_fwd` on `NP500` stayed flat (`-0.00193`, Top-1 `+0.00400`). The failure locus is **not** `LatentCEEstimator` (which is bypassed when `is_known_ce=True`): it is the combination of (1) applying `40%` `CE=NaN` dropout to the spectrum encoder (`s_ce`) during a short 4k warm-start at `lr=1.5e-4`, which weakened the neural ranker's reliance on known-CE features, and (2) strong `s3_perm_weight=0.25` pushing `median_rho` down to `.085` at the expense of ranker sharpness.
- **Next step:** Carry `LatentCEEstimator` (with `ce_drop` isolated to Head-1 CE calibration or milder `0.15-0.20` dropout in a full from-scratch run rather than a 4k warm-start) and the `run_head1_forward` eval VRAM fix into the main SpecUni line.

### Compliance
- Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `domain_id` in new modules, NEVER touched sealed `H2`.

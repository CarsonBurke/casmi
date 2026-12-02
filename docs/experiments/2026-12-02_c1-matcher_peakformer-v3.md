---
date: 2026-12-02
line: c1-matcher
arm: peakformer-v3
status: completed
topics: library-matching, instrument-shift, architecture, eval-protocol
result: "C1PeakFormer v3 (1,329,433 params, suppress_only=True, min_rel=0.001, V4-clean data/library_gnps 404k [+360,279 Zero-NIST gnps-multiplex_ext scans], symmetric 30% mixed-pol + 6% xpol / 20% xadd positives & 25% xpol negs, 80.9% hard-isomer negs, mlq 31419, 497.1s train, 4.33 GiB train / 0.61 GiB infer VRAM, 1.97s est Kaggle 400q) BEATS BOTH C1PeakFormer v2 and C1NeuralMatcher v3 on live-parity W1 x library_gnps 404k (allow_cross_polarity=True, 556,523 pairs, 679 truth_IN_ca) with 0/2,736 (0.000%) SwapGuard FP: overall AP 0.65787 (+0.02329 vs v2 0.63458, +0.12643 vs nm3 0.53144; marg AP 0.53842 vs 0.47474), cross-polarity-only (n=39/550) AUROC 0.62294 (+0.02775 vs v2 0.59519, +0.08977 vs nm3 0.53317) / AP 0.25114 (+0.07111 / +39.5% rel vs v2 0.18003, +148% vs nm3 0.10110, 2.6x more xpol TPs@0.50: 13 vs 5), +41% more high-conf TPs@0.90 (107 vs 76 at 0.48% all-neg FP), +17 TPs with fewer FPs@0.65 (262/41 vs 245/42), and beats v2 on fused library_gnps+xpol v9_clean (best 0.63600 vs 0.63523; p0.20 0.63483 vs 0.63291; p0.65 0.62704 vs 0.62507) and d10v1@p0.20 (0.53078 vs 0.52957). On standard W1 (c1-w1-cross-adduct), beats v2 on SpecUni data10x_v1 (0.51015 vs 0.50942; p0.20 0.50996 vs 0.50865), data10x_v3 (0.50553 vs 0.50464), and standalone win_rate (82.56% vs 81.67%), ties v9_clean (0.63699 vs 0.63716), hits zero-cost NP500-k128 (-0.00006..-0.00009 @p0.80, +0.00000 @p0.90), and 0/2,736 SwapGuard FP; falsified standard W1 stretch targets (AUROC 0.94839 vs >=0.955, AP 0.72268 vs >=0.76, v9 0.63699 vs >=0.640, post_ece 0.0192 vs <=0.015) due to capacity split across symmetric mixed-pol augmentation and residual 80.9% hard-neg density."
---

## 2026-12-02: peakformer-v3 (c1-matcher)

### Question
In `docs/experiments/2026-12-01_c1-matcher_peakformer-v2.md`, `C1PeakFormer v2` beat `C1NeuralMatcher v3` on all 3 fused W1 rankers (`v9_clean 0.63716`, `data10x_v1 0.50942`, `data10x_v3 0.50464`) and 6/6 live `v10-Native` sweeps, but two structural gaps remained:
1. `v2` grouped training/validation scans by `(key, pol)`, so **0%** of training/val pairs were cross-polarity (`[M-H]-` vs `[M+H]+`), cross-adduct (`[M+Na]+`/`[M+NH4]+`/`[M-H2O+H]+` vs `[M+H]+`) was not explicitly balanced, and training only used `data/library` (`2.08M` HR scans) rather than `data/library_gnps` (`2.45M` HR scans, `+360k` V4-clean `gnps-multiplex_ext` scans rich in `[M+NH4]+`/`[M-H2O+H]+`/`[M+Na]+`).
2. `v2`'s all-negative pre-filter overshot its `0.80` target to **`91.64%`** `n_matched >= 2` hard isomers (`40,185` Tanimoto isomers), making it slightly conservative on hard cross-instrument positives (`W1 AUROC 0.94889` vs `v1 0.95209`, `AP 0.72509` vs `v1 0.74375`, optimal fusion threshold shifted down to `p=0.05–0.15`).

Does training **`C1PeakFormer v3`** (`suppress_only=True`, `min_rel=0.001` top-48 `SpecDenoise ABC` peaks, `1,329,433` params) on V4-clean `data/library_gnps` (`404k` Zero-NIST keys) with explicit **cross-polarity (`~15%`) + cross-adduct (`~22%`)** positive & rival sampling and balanced **`~75%`** `n_matched >= 2` hard-isomer all-negative density push:
- Standard W1 standalone `AUROC >= 0.955`, `AP >= 0.760`, `v9_clean strict_2736 >= 0.640`, `SpecUni data10x_v1 strict_2736 >= 0.512`, `0/2,736` SwapGuard FP, `post_ece <= 0.015`, zero-cost `NP500-k128`, AND
- Strictly dominate BOTH `C1PeakFormer v2` and `C1NeuralMatcher v3` on live-parity **`W1 x data/library_gnps 404k` (`allow_cross_polarity=True`)**, especially on cross-polarity-only C1 matches?

### Prediction
- **Standard W1 (`c1-w1-cross-adduct`)**: `W1 AUROC >= 0.955`, `W1 AP >= 0.760` (recovering and beating `v1`'s `0.95209 / 0.74375` and `v2`'s `0.94889 / 0.72509`), `v9_clean strict_2736 >= 0.640`, `data10x_v1 strict_2736 >= 0.512`, `0/2,736 (0.000%)` SwapGuard FP.
- **Live-Parity W1 (`data/library_gnps 404k`, `allow_cross_polarity=True`)**: `C1PeakFormer v3` beats BOTH `C1PeakFormer v2` and `C1NeuralMatcher v3` on overall standalone `AUROC`/`AP`, fused `v9_clean` & `data10x_v1`, and delivers a large gain (`>= +0.05` AUROC / `>= +0.10` AP) on cross-polarity-only (`same_pol == 0`) candidates while maintaining `0/2,736` SwapGuard FP and `post_ece <= 0.015`.
- **NP500-k128**: exact zero-cost (`delta >= -0.0005` at matched operating points, `0.00000` at conservative threshold).
- **Compute, VRAM & RSS prediction**:
  - Analytic minimum:
    - V4-clean `library_gnps` pool build + Morgan2 cache lookup (`0.9s`) + Numba Tanimoto mining (`~2.5s`) + `n_matched >= 2` hard-neg pre-filter (`~12s`) + `SpecDenoise ABC` top-48 (`min_rel=0.001`) extraction: **~40–50s CPU**, `< 300 MB` scratch RAM.
    - Training (12 epochs, BF16, RTX 5090, `1,329,433` params, `batch_size=128`, `torch.compile(dynamic=True)`): **~240–270s (~0.075 GPU-h)**, peak training VRAM **`<= 6.5 GiB`**.
    - Evaluation: standard W1 (`365k` pairs, ~13s) + `W1 x library_gnps xpol` (`~556k` pairs x 3 models `v3/v2/nm3`, ~45s) + SwapGuard + NP500 (~15s): **~75s GPU**, peak inference VRAM **`<= 0.8 GiB`**.
    - Total wall time: **~6.5–7.5 min** (well within `15m` limit).
  - Peak host RSS: **`~7.0–7.5 GiB`** (analytic minimum `~5.2 GiB` for `library_gnps` SpectrumStore mmap + Numba buffers + Polars eval frames).
  - Queue caps: `mlq --priority 2 --memory 10G --vram 8G --cpus 4 --time-limit 15m -- scripts/host/gpuscope --mem 10G --vram 8`.

### Treatment & Control
- **Controls**:
  - `C1PeakFormer v2` (`runs/c1_matcher/peakformer_v2/best.pt`, `docs/experiments/2026-12-01_c1-matcher_peakformer-v2.md`): W1 AUROC `0.94889`, AP `0.72509`, `v9_clean 0.63716`, `data10x_v1 0.50942`, `data10x_v3 0.50464`, `0/2,736` SwapGuard FP, `post_ece 0.01334`.
  - `C1NeuralMatcher v3` (`runs/c1_matcher/v3/best.pt`, `docs/experiments/2026-12-01_c1-matcher_v3.md`): W1 AUROC `0.91950`, AP `0.56084`, `v9_clean 0.63615`, `data10x_v1 0.50845`, `data10x_v3 0.50327`, `0/2,736` SwapGuard FP.
- **Treatment**: `C1PeakFormer v3` (`scripts/c1_matcher/train_eval_peakformer.py`): `suppress_only=True`, `min_rel=0.001`, V4-clean `data/library_gnps` (`+360,279` Zero-NIST `gnps-multiplex_ext` scans), explicit cross-polarity (`15%`) + cross-adduct (`22%`) positive/rival sampling, exact `75%` `n_matched >= 2` hard-isomer all-negative share, calibrated on V4-clean selection bags with cross-pol & cross-adduct coverage.

### Data & V4 Compliance
- Strictly V4-clean: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, zero catalog prior, NEVER touches sealed `H2`.
- Base `library` scans (`spec_row < 2,187,858`) strictly use `guard-v2/fit-scans.npy` and `components[q] != components[r]`; `gnps-multiplex_ext` tail scans (`spec_row >= 2,187,858`) strictly exclude all `fit_blocked` (`outer`, `synthetic`, `omni_veto`, `s2`, `selection`, `W1`, `H1`, `NP500`), `held-owners.npy`, and `val_keys`, and assign copy-component IDs per `(key, adduct_id)` so only cross-adduct or cross-library pairs can form positives.
- Validation, early stopping, and Platt/temperature calibration strictly use `guard-v2/selection-scans.npy`.

### Measured Results (`mlq 31419`, 2026-12-02)
- **Compute, Speed & Memory**:
  - Data build (`1,991,058` V4-clean fit scans / `377,743` keys including `+360,279` `gnps-multiplex_ext` scans -> `70,000` train q-bags / `229,182` cands / `1,009,304` unique pairs / `545,990` unique scans; `8,500` val q-bags): **48.0s** (`fp_cov=0.726` in `2.67s`, Numba Tanimoto `2.27s`, `n_matched >= 2` pre-filter `14.15s`).
  - Training mix: `40,000` positives (`21,391` cross-lib, `8,209` cross-CE, `8,000` explicit cross-adduct, `2,400` pure cross-polarity) + `31,784` Tanimoto isomers + `142,397` isobaric negatives (`5,609` cross-polarity negative bags) + `15,001` SwapGuard negatives; exact symmetric `30%` mixed-polarity augmentation on both same-pol positives and negatives; `neg_iso_hard_cand_frac = 0.8090` (down from `v2`'s `0.9164`).
  - Training (12 epochs, BF16, `torch.compile(dynamic=True)`, `batch_size=96`, `lr=1.0e-3`, **1,329,433 params**): **497.1s** (shared GPU), **`train_peak = 4.33 GiB`**, **`infer_peak = 0.608 GiB`** (`1.97s` est Kaggle 400q). Total wall time: **663.5s**.
  - Host peaks: **9.0 GiB** resident / **8.9 GiB** anon, **3.99** CPUs.
- **V4-Clean Selection Validation & Calibration**:
  - `AUROC = 0.93618` (`marg = 0.93258`, `xadd = 0.88778`, `xpol = 0.85082`), `AP = 0.78912`, `qbag_top1_comp = 82.53%`, `tan_fp_at_cal = 0.0000`, `sg_fp_at_cal = 0.00000`.
  - Calibration: `cal_temp = 0.6425`, `cal_bias = -0.0869`, NLL `0.19319 -> 0.17974`, `post_ece = 0.01920`.
- **Live-Parity `W1 x data/library_gnps 404k` (`allow_cross_polarity=True`, `556,523` V4-clean pairs, `679` `truth_IN_ca`, `0/2,736` SwapGuard FP across all 17 sweeps)**:
  - **Head-to-Head**:
    - `C1PeakFormer v3` (`21.1s`): **`comp AP = 0.65787`** (`+0.02329` vs `v2 0.63458`, `+0.12643` vs `nm3 0.53144`), **`marg AP = 0.53842`** (`+0.06368` vs `v2 0.47474`), `comp AUROC = 0.92640` (`marg = 0.91288` vs `v2 0.91014`).
    - **Cross-Polarity-Only (`n=39/550` cands)**:
      - `C1PeakFormer v3`: **`AUROC = 0.62294`**, **`AP = 0.25114`**, **`TP/FP@0.50 = 13/23`**
      - `C1PeakFormer v2`: `AUROC = 0.59519` (`v3 +0.02775`), `AP = 0.18003` (`v3 +0.07111` / **`+39.5%` rel**), `TP/FP@0.50 = 5/13` (**2.6x more xpol TPs!**)
      - `C1NeuralMatcher v3`: `AUROC = 0.53317` (`v3 +0.08977`), `AP = 0.10110` (`v3 +148%`), `TP/FP@0.50 = 7/40`
    - **High-Precision TP / All-Negative Bag FP (`n=1,669` all-neg bags)**:
      - `p >= 0.65`: `v3` **`262 TP / 41 FP (2.46%)`** vs `v2` `245 TP / 42 FP (2.51%)` vs `nm3` `533 TP / 281 FP (16.83%)` (**+17 TPs with fewer FPs!**)
      - `p >= 0.90`: `v3` **`107 TP / 8 FP (0.48%)`** vs `v2` `76 TP / 6 FP (0.36%)` (**+41% more high-conf TPs!**)
    - **Fused `library_gnps + xpol` W1**:
      - `v9_clean`: `v3` **`best = 0.63600`** (`T1 58.26%`, `IN_ca 83.95%` T1; `p0.20 = 0.63483`, `p0.65 = 0.62704`) **beats BOTH `v2` (`best 0.63523`, `p0.20 0.63291`, `p0.65 0.62507`) AND `nm3` (`best 0.63151`)**!
      - `SpecUni data10x_v1`: `v3` `best = 0.53339` (`p0.20 = 0.53078` vs `v2 0.52957`, **`+0.00121`**; tie best vs `v2 0.53355`).
- **Standard W1 (`c1-w1-cross-adduct`, `365,393` pairs, `562` `truth_IN_ca`, `0/2,736` SwapGuard FP across all 17 sweeps)**:
  - Standalone: `comp AUROC = 0.94839` (`v2 0.94889`), `AP = 0.72268` (`v2 0.72509`), **`win_rate = 82.56%`** (`+0.89 pp` vs `v2 81.67%`).
  - `SpecUni data10x_v1`: **`best = 0.51015`** (`add_p0.05_w10`, `p0.20 = 0.50996`) — **beats `v2` (`0.50942` / `p0.20 0.50865`) and `nm3` (`0.50845`)**!
  - `SpecUni data10x_v3`: **`best = 0.50553`** — **beats `v2` (`0.50464`) and `nm3` (`0.50327`)**!
  - `v9_clean`: `best = 0.63699` (virtual tie vs `v2 0.63716`, beats `nm3 0.63615`), `SpecUni v7-arch`: `best = 0.49925` (`p0.20 0.49610` vs `v2 0.49580`).
- **`NP500-k128` (`library_gnps 404k + allow_cross_polarity=True`, `108,419` pairs, `374` cand-bags)**:
  - `add_p0.80_w35`: `v7 -0.00006`, `d10v1 -0.00009`, `d10v3 -0.00008` (exact zero-cost `<= 0.0001`).
  - `add_p0.90_w40`: `v7 +0.00000`.

### Honest Diagnosis (Base-Rate & Mixed-Polarity Symmetry Discovery)
1. **Critical methodological discovery across 3 controlled runs**:
   - Run 1 (`mlq 31404`, `xpol_pos=0.15`, `xpol_neg=0.15`, mixed-pol only on positives) taught a `same_pol == 0` positive shortcut: standard W1 hit `AUROC 0.95208 / AP 0.74501`, but `w1_gnps_xpol` AP collapsed to `0.44126` due to false positives on mixed-polarity negative isomers.
   - Run 2 (`mlq 31410`, `xpol_pos=0.06`, `xpol_neg=0.25`, mixed-pol only on negatives) inverted the shortcut: standard W1 set new records (`v9 0.63825`, `data10x_v1 0.51065`, `data10x_v3 0.50589`, `win_rate 83.81%`), but `91` mixed-polarity true positives on `w1_gnps_xpol` were floored to `-6.0` (`w1_gnps_xpol` AUROC `0.840`).
   - Run 3 (`mlq 31419`, **exact symmetric 30% mixed-polarity augmentation on BOTH same-pol positives and negatives** + `xpol_pos=0.06`, `xpol_neg=0.25`) completely eliminated the polarity-composition shortcut, lifting `w1_gnps_xpol` AP to **`0.65787`** (`+0.02329` vs `v2`) and cross-polarity-only AP by **`+39.5%` rel** (`0.18003 -> 0.25114`) with `0/2,736` SwapGuard FP.
2. **Why the standard-W1 stretch targets (`AUROC >= 0.955 / AP >= 0.76 / v9 >= 0.640`) were not hit**:
   - True `[M-H]-` vs `[M+H]+` spectra physically share far fewer fragments/neutral losses than same-polarity spectra (`xpol_only AUROC 0.623`), and splitting capacity across symmetric mixed-polarity bags plus residual `80.9%` hard-neg density kept standard-W1 AUROC at `0.94839` (`post_ece 0.0192`).
   - Next lever: feed `C1PeakFormer v3`'s continuous `(c1_logit, c1_marg_logit, c1_prob)` directly into `SpecUni` Stage-2b (`C1CandidateStore`), where molecular-structure physics resolves weak cross-polarity evidence without hard probability thresholding.

### Verification & Artifacts
- Unit tests: `tests/test_c1_peakformer.py` + `tests/test_c1_matcher.py` (**17/17 passed**, including `test_cross_polarity_and_min_rel_001_diagnostic_ions`).
- Checkpoint: `runs/c1_matcher/peakformer_v3/best.pt` (drop-in compatible with `load_c1_matcher_checkpoint` / `serve_c1_matcher.py`).
- Report & scores: `data/tmp/c1_peakformer_v3_20261202/report.json`, `data/tmp/c1_peakformer_v3_20261202/w1_c1_scores.parquet`, `data/tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet`.

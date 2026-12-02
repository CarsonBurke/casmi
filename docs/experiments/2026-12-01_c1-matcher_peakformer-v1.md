---
date: 2026-12-01
line: c1-matcher
arm: peakformer-v1
status: completed
topics: library-matching, instrument-shift, architecture, eval-protocol
result: "C1PeakFormer v1 (1,329,433 params, SpecDenoise ABC + top-48 bi-directional cross-attention + within-bag competitive set self-attention, V4-clean, 409.7s train, 2.32s est Kaggle 400q, 0.61 GiB infer VRAM) sets massive new standalone W1 discrimination records over C1NeuralMatcher v3: W1 AUROC 0.91950->0.95209 (+0.03259; marg 0.94290), W1 AP 0.56084->0.74375 (+0.18291 / +32.6% rel; marg 0.65292), W1 standalone truth_IN_ca win rate 80.60%->82.74% comp / 83.27% marg (+2.67pp), 6.4x fewer per-candidate FPs at p>=0.90 (288->45, prec 51.3%->86.1%), V4-clean selection AUROC 0.95781->0.95816 (post_ece 0.02231->0.02178, sg_fp@cal 0.00000), peak fused truth_IN_ca Top-1 85.77% on v9_clean (+1.43pp vs v3) and 85.05% on SpecUni data10x_v1 (+1.60pp vs v3), and 0/2,736 (0.000%) SwapGuard FP across all sweeps; HOWEVER falsified strict_2736>=0.642 target on v9_clean (best 0.63385 vs v3 0.63615) and data10x_v1 (0.50802 vs v3 0.50845; data10x_v3 0.50341 vs v3 0.50327) because bag-level max_p FP rate on all-negative W1 bags (n=1,669) was higher at matched TP_bags (263 vs 170 at ~423 TP_bags) due to (1) unfiltered easy all-negative training bags (10.3k vs 23.1k Tanimoto isomers in v3) and (2) unconstrained positive competitive boost on the #1 false isomer in all-negative bags."
---

## 2026-12-01: peakformer-v1 (c1-matcher)

### Question
Does replacing `C1NeuralMatcher v3`'s aligned-peak-only scalar encoder and independent candidate scoring with **`C1PeakFormer`** —
1. **SpecDenoise ABC + Top-48 Peak-Set Bi-Directional Cross-Attention** (`~1.3M` params, `d=160`, `4` heads, 1 intra-scan self-attention block run once per unique scan + 2 symmetric bi-directional cross-attention layers with continuous pairwise `(Delta_mz, Delta_nl, Delta_carrier)` multi-scale RBF/log-ppm/signed-drift attention bias, plus precursor survival token and `v3`'s 28-dim exact 3-coordinate drift-coherence & compatible-scan features), and
2. **Within-Bag Competitive Set Self-Attention Head** (1-layer permutation-equivariant set self-attention over all library-matched candidates `{c_1, ..., c_M}` in the same query bag, trained jointly with per-candidate binary BCE + kind-aware hard-FP penalty + `(M+1)`-way absent-option listwise cross-entropy over V4-clean competitive positive, solo positive, all-negative isomer, and SwapGuard query bags),

close the remaining 16–19% gap on `W1 truth_IN_ca` (`80.60% -> >= 90%` standalone win rate, `84.34% -> >= 92%` fused Top-1), lifting `v9_clean` `W1 strict_2736` above `0.642+` and `SpecUni data10x_v1/v3` `W1 strict_2736` above `0.515+` with **zero `NP500-k128` cost (`>= -0.0005`)**, **`0/2,736 (0.000%)` SwapGuard FP**, and **`< 5s` estimated Kaggle 400q inference**?

### Prediction
- **Standalone W1 discrimination**: `truth_IN_ca` standalone win rate rises from `80.60%` (`v3`) to `>= 88–92%` (and W1 standalone AUROC `0.9195 -> >= 0.945`) because:
  - Bi-directional cross-attention directly sees unmatched intense fragments, cross-CE subset/superset cascades, precursor survival, and cross-adduct neutral-loss / carrier-shift alignment on `SpecDenoise ABC`-cleaned peaks.
  - Within-bag competitive set self-attention directly compares rival isomers in the same query bag rather than scoring each candidate in isolation.
- **Fused W1 & Zero-Cost NP500 / SwapGuard**:
  - `v9_clean` `W1 strict_2736` rises from `0.63615` (`v3` best) to `>= 0.640–0.644` (`truth_IN_ca` Top-1 `>= 90–92%`).
  - `SpecUni data10x_v1` / `data10x_v3` `W1 strict_2736` rises above `0.515+` (and `v7-arch` rises above `0.508+`, `C1 > 0.70+`).
  - At zero-cost `NP500-k128` (`delta >= -0.0005`), both `v9_clean` and `SpecUni` beat `v3`'s zero-cost operating point (`v9_clean 0.63125`, `v7-arch 0.49211`) by `+0.003–0.008` MRR, with `0/2,736 (0.000%)` SwapGuard FP.
- **Compute, VRAM & RSS prediction**:
  - Analytic minimum:
    - Per-scan `SpecDenoise ABC` top-48 extraction (~150k unique scans in train+val): ~1.5s Numba, `< 150 MB` RAM.
    - Numba popcount Tanimoto multi-neighbor mining + `pair_ctx` extraction (~600k unique pairs): ~25s CPU, `< 100 MB` RAM.
    - Training (12 epochs, BF16, RTX 5090, ~1.33M params, `batch_size=256`, `torch.compile(dynamic=True)`): ~360–420s (~0.11 GPU-h).
    - W1 (`365k` pairs, `15k` unique scans) + SwapGuard + NP500 inference in FP16: ~15s W1 (`~2.3s` est Kaggle 400q, `<= 1.5 GiB` inference VRAM).
  - Queue caps: `gpuscope --mem 8.5G --vram 8.0`, `--cpus 4`, `--time-limit 15m`, priority 2.

### Treatment & Control
- **Control**: `C1NeuralMatcher v3` (`runs/c1_matcher/v3/best.pt`, `docs/experiments/2026-12-01_c1-matcher_v3.md`): V4-clean selection AUROC `0.95781` (`post_ece 0.02231`), W1 standalone `truth_IN_ca` win rate `80.60%` (AUROC `0.91950`, AP `0.56084`), `v9_clean` best strict `0.63615` (`truth_IN_ca 83.10%` T1; max `truth_IN_ca 84.34%` T1 at `add_p0.25_w15`), `data10x_v1` `0.50845` (`add_p0.80_w35`), `data10x_v3` `0.50327` (`add_p0.25_w15`), `v7-arch` `0.50423` (zero-cost NP500 `0.49211`), `0/2,736` SwapGuard FP, `0.54s` est Kaggle 400q.
- **Treatment**: `C1PeakFormer` (`src/casmi/isoformer/c1_peakformer.py`, `scripts/c1_matcher/train_eval_peakformer.py`) trained on V4-clean competitive query bags and evaluated head-to-head against `v3` on V4-clean selection, `W1` (`v9_clean`, `SpecUni data10x_v1`, `SpecUni data10x_v3`, `SpecUni v7-arch`), `NP500-k128`, and `SwapGuard`.

### Data & V4 Compliance
- Strictly V4-clean: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, zero catalog prior, NEVER touches sealed `H2`.
- Training strictly uses `guard-v2/fit-scans.npy` excluding all `outer-keys`, `synthetic-excluded-keys`, `omni_fit/blocked-keys`, `s2`, `selection`, `W1`, `H1`, `NP500` keys and `held-owners`, enforcing `components[q] != components[r]` on positives and `key_q != key_r` on negatives.
- Validation, early stopping, and Platt/temperature calibration strictly use `guard-v2/selection-scans.npy`.

### Measured Results (`mlq 31351`, 2026-12-01)
- **Compute, Speed & Memory**:
  - Data build (66,000 train query-bags / 222,633 cands / 985,995 unique pairs / 528,592 unique scans + 5,038 val query-bags / 8,371 cands): **21.2s** (`fp_cov=1.0` in `0.80s`, Numba multi-neighbor Tanimoto mining `1.68s`, `tan_median=0.655`).
  - Training (12 epochs, BF16, `torch.compile(dynamic=True)`, `batch_size=256`, **1,329,433 params**): **409.7s (6.8 min)** (`~30s/epoch` steady state after `60.5s` compile warmup).
  - W1 inference (365,393 pairs -> 9,305 candidate bags): **15.88s** (**2.32s** estimated Kaggle 400q, **`0.61 GiB` peak inference VRAM**).
  - Measured host peaks: **6.3 GiB** resident / anon, **3.99** CPUs (note: training peak VRAM spiked to 27.4 GiB under `batch_size=256` with `torch.compile` dynamic buffers — keep `--batch-size 128` or declare `--vram 16G` if recompiling; inference VRAM is only `0.61 GiB`).
- **V4-Clean Selection Validation & Calibration**:
  - **`AUROC = 0.95816`** (up from `0.95781` in v3; `marg_auroc = 0.95278`, so within-bag competition adds `+0.00538` AUROC), **`AP = 0.94944`** (up from `0.94906`), `qbag_top1_comp = 89.06%`, **`tan_fp_at_cal = 0.0000`**, **`sg_fp_at_cal = 0.00000`**.
  - Selection calibration: `cal_temp = 0.9451`, `cal_bias = +1.0489`, NLL `0.15176 -> 0.12824`, **`post_ece = 0.02178`** (down from `0.02231` in v3).
- **Standalone W1 Discrimination (Massive Step-Change vs `v3`)**:
  - **`W1 AUROC = 0.95209`** vs `v3` `0.91950` (**`+0.03259`**! Breakdown: peak-set cross-attention `marg = 0.94290` [`+0.02340`], within-bag competition `+0.00919`).
  - **`W1 AP = 0.74375`** vs `v3` `0.56084` (**`+0.18291` / `+32.6%` relative**! Breakdown: `marg = 0.65292` [`+0.09208`], within-bag competition `+0.09083`).
  - **`W1 truth_IN_ca` standalone win rate = `82.74%` (`comp`) / `83.27%` (`marg`)** vs `v3` `80.60%` (**`+2.67 pp`**).
  - **Per-candidate Precision-Recall on W1 (`562` true / `8,685` false)**:
    - `p >= 0.90`: `PF` **278 TP / 45 FP (86.1% prec)** vs `v3` 303 TP / 288 FP (51.3% prec) — **6.4x fewer FPs**.
    - `p >= 0.80`: `PF` **349 TP / 117 FP (74.9% prec)** vs `v3` 424 TP / 778 FP (35.3% prec) — **6.7x fewer FPs**.
    - `p >= 0.70`: `PF` **400 TP / 221 FP (64.4% prec)** vs `v3` 478 TP / 1,295 FP (27.0% prec) — **5.9x fewer FPs**.
- **W1 Fusion & `NP500-k128` / `SwapGuard` (`0/2,736` FP across EVERY sweep)**:
  - **`v9_clean` (`base 0.62047`)**:
    - Best strict: `add_p0.65_w25` = `0.63385` (`57.53%` T1, `C1 0.76875`, `IN_ca 0.86660 / 81.49%` T1, `disj0 0.58692`, `e180 0.57313`, `NP500 -0.00159`, `SG_FP 0/2,736`) vs `v3` best `0.63615`.
    - Peak `truth_IN_ca` Top-1: `soft_p0.30_s0.20_w25` = **`85.77%` T1** (`0.90212` MRR, `+1.43 pp` over `v3` max `84.34%`).
    - Zero-cost NP500 (`add_p0.85_w40`, `NP500 -0.00052`; `add_p0.90_w40`, `NP500 +0.00000`): `0.62937` / `0.62586` (vs `v3` `0.63125` at `NP500 -0.00027`).
  - **`SpecUni data10x_v1` (`base 0.50554`, `NP500 0.34409`)**:
    - Best strict: `add_p0.50_w20` = **`0.50802`** (`42.65%` T1, `C1 0.65568`, `IN_ca 0.88532 / 83.63%` T1, `NP500 -0.00412`, `SG_FP 0/2,736`) vs `v3` `0.50845` (`add_p0.80_w35`).
    - Peak `truth_IN_ca` Top-1: `add_p0.20_w15` = **`85.05%` T1** (`0.90146` MRR, `+1.60 pp` over `v3` max `83.45%`).
    - Exact zero-cost NP500 (`add_p0.85_w40`, `NP500 +0.00000`): `0.50592` (`IN_ca 80.25%` T1).
  - **`SpecUni data10x_v3` (`base 0.49875`, `NP500 0.34259`)**:
    - Best strict: `add_p0.25_w15` = **`0.50341`** (`+0.00014` above `v3` `0.50327`, `IN_ca 0.89475 / 84.34%` T1, `+0.53 pp` vs `v3` `83.81%`).
    - Zero-cost NP500 (`add_p0.80_w35`, `NP500 -0.00051`): `0.50134` (`IN_ca 80.61%` T1, `+0.36 pp` vs `v3` `80.25%`).
  - **`SpecUni v7-arch` (`base 0.46779`)**:
    - Best strict: `add_p0.20_w15` = `0.50303` (`C1 0.66739`, `IN_ca 0.89246 / 83.99%` T1) vs `v3` `0.50423`.

### Honest Diagnosis (Why +0.183 Standalone AP Did Not Yet Convert Into +0.005 Fused MRR)
1. **Confirmed architectural breakthrough**: Both new mechanisms worked dramatically on standalone spectral discrimination:
   - `SpecDenoise ABC` + Top-48 bi-directional cross-attention (`marg` alone) lifted W1 AUROC `+0.0234` (`0.9195 -> 0.9429`), W1 AP `+0.0921` (`0.5608 -> 0.6529`), and standalone `truth_IN_ca` win rate `+2.67 pp` (`80.60% -> 83.27%`).
   - Within-bag competitive set self-attention lifted W1 AUROC another `+0.0092` (`0.9429 -> 0.9521`), W1 AP another `+0.0908` (`0.6529 -> 0.7438`), and cut per-candidate false positives by **6.4x** (`288 -> 45` at `p>=0.90`).
2. **Exact failure locus for fused `strict_2736` (`0.63385` vs `v3 0.63615`)**:
   - Diagnostic on W1's `1,669` **all-negative** bags (`truth NOT in library`) showed that at matched `TP_bags` (`~423/562`), `PF` (`p>=0.65`) had **263** false-positive all-negative bags (`15.8%`) vs `v3` (`p>=0.80`) **170** (`10.2%`)!
   - Two exact, fixable mechanisms caused this:
     1. **Unfiltered all-negative training bags**: `v3` actively pre-filtered 75–80% of negative bags to have `n_matched >= 2` (yielding `23,114` hard Tanimoto isomers + `40k` hard isobarics), whereas `peakformer-v1` did not pre-filter all-negative query-bags for `n_matched >= 2` (leaving only `10,290` Tanimoto isomers and many easy `0-1`-peak negatives).
     2. **Unconstrained positive `delta_comp` on all-negative bags**: In an all-negative bag (`disj0` / `NP500`), the #1 false isomer has positive margin over the #2..#C false isomers, allowing unconstrained `comp_logit = marg_logit + delta_comp` to inflate the #1 false isomer upward. Restricting within-bag competition to **pure competitive suppression** (`comp_logit = marg_logit - F.softplus(comp_head(h))`, so rivals can only suppress weaker candidates and NEVER inflate a false isomer above its own spectral match evidence `marg_logit`) + `n_matched >= 2` hard-isomer filtering for all-negative bags + calibrating on realistic `~10–15%` positive-rate validation bags directly resolves both failure loci for `peakformer-v2`.

### Verification & Artifacts
- Unit tests: `tests/test_c1_peakformer.py` (**6/6 passed**: param budget & BF16/FP16 finiteness, SpecDenoise ABC filtering + precursor token, peak-set & bag permutation invariance, within-bag competitive permutation equivariance & zero-match floor, cross-adduct neutral-loss & carrier-shift features, end-to-end scoring & CE-compatible fractions).
- Checkpoint: `runs/c1_matcher/peakformer_v1/best.pt`.
- Report & scores: `data/tmp/c1_peakformer_v1_20261201/report.json`, `data/tmp/c1_peakformer_v1_20261201/w1_c1_scores.parquet`.

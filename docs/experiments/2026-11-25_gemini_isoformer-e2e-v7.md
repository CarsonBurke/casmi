---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v7
status: running
result: "unknown"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, analogs, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/model.py, src/casmi/isoformer/backbone.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/eval.py
runs: runs/isoformer/e2e-v7-omni-v4-rdrop50-scalar-qstrip
scratch: data/tmp/gemini_20261125/e2e_v7/
---

## 2026-11-25: isoformer-e2e-v7 (gemini)

### Question

In `2026-11-25_gemini_isoformer-e2e-v6.md`, adding `--use-omni-readout + --scalar-lr-mult 10.0 + --n-fourier 64 --q-peak-mlp --q-strip-density` on top of `E2E v5` shattered EVERY W1 fusion record (`strict_2736 oof_noprov .5505 +.0507`, `oof_noprov2q .5849`, `oof_full .6332 +.0161`, `disjoint_1713 oof_noprov .4776` positive, `pub_c2_no_exact .3820 +.0151`, `np_nonmember oof_full2q .7698 +.0709`, `e180_c2_disj oof_full2q .9070`), boosted kinetic `ll_weighted` on ALL 4 panels (`W1 .2891`, `NP500 .5690`, `H1 .1641`), and pushed `W1 AUROC(~has)` to `.7296` and `Held present` to `.8709`.

Our 3-arm zero-training knockout ablation (`mlq 26665`) proved **100% cleanly** why `E2E v6`'s `NP500 r_iso` fell (`-.0629`) and `median_rho_r_iso` jumped (`0.123 -> 0.484`):
- Knocking out `direct_con` HURT (`-.0054`) and knocking out `direct_int` HURT (`-.0079` / `r_iso -.0287`), proving both unstuck direct skips were genuinely helpful.
- Knocking out `omni_r_cell` collapsed `r_iso` to **`.3676`** with **`median_rho_r_iso = 0.8286`** — proving that 15,528-step pretrained `omni_r_cell` with **0% modality dropout** under `10x` scalar LR crutched `IsoFormer`'s own axial trunk into laziness!

Can **`IsoFormer-E2E v7`** — adding **`--omni-r-dropout 0.50`** (forcing `IsoFormer`'s axial trunk to solve 50% of training queries cleanly with `omni_r_cell = 0` while stacking `omni_r_cell` additively on top of a fully-trained axial trunk, with `--scalar-lr-mult 8.0`) — **unify BOTH `E2E v5`'s full axial NP power AND `E2E v6`'s record-shattering W1 fusion into one single flagship model** (`W1 >= .488+`, `NP500 >= .642+`, `H1 >= .220+`, `Held >= .870+ / <= .910 NLL`, `table_perm <= 0.103 / median_rho_r_iso <= 0.22`, W1 fusion `strict_2736 oof_full >= .635+`, `oof_noprov >= .553+`, `np_nonmember oof_full2q >= .775+`) in `~22.5 min <= 30 min`?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Exact same architecture & compute as `E2E v6` (`mlq 26628`: `1,349 s = 22.5 min`, `anon peak 4.4 GiB`, `VRAM peak 18.6 GiB`, `GPU busy 85%`); `--omni-r-dropout 0.50` is a single `(B_q, 1)` Bernoulli multiply (`0.0 ms`).
- Declarations (from `26628–26632` measured peaks): fit `6.5G / 21.5G` (`30m`), `w1` (`w1` + `w1-norag`) `5.0G / 14.0G` (`14m`), `transfer` `5.0G / 20.0G` (`14m`), `perm` `5.0G / 19.0G` (`10m`), `read+fusion` `4.0G / 0G` (`8m`).
- Submitted chain (snapshot `6aa11be09c65`, `HEAD 7712dbb1`, `dirty: false`): fit `26666`, w1 `26667`, transfer `26668`, perm `26669`, read+fusion `26670`.

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet` k=64, no-RAG):**
   - `table_perm score <= 0.103` (strictly `<= 0.11`), and **`median_rho_r_iso <= 0.22`** (slashing `E2E v6`'s `0.484` crutch jump back toward `E2E v5`'s `0.123`!).
2. **All-4-Panel Standalone Sweep Over BOTH `E2E v5` & `E2E v6`:**
   - **`W1 Copy-Qual ALL (2,736)`:** **`>= .486+`** (`no_exact_donor >= .408+`, `pub_c2_no_exact >= .385+`, `np_c2_no_exact >= .305+`, `e180_c2_no_exact >= .758+`, `AUROC(~has) >= .725+`).
   - **`NP500-K128 (500)`:** **`>= .640+`** (`r_iso >= .615+`, `ll >= .565+`, `norag >= .630+`, beating BOTH `v5 .6341` and `v6 .6154`!).
   - **`H1-K128 (154, 0% CE)`:** **`>= .220+`** (`heavy >= .170+`, recovering `v5 .2164` and beating `v6 .1989` by `>= +.021`!).
   - **`Held-Native (358)`:** `present_mrr25 >= .870+`, `native_joint_nll <= 0.915`, `brier <= 0.160`.
3. **Hard Gate #1 — W1 Fusion Audit (`w1_fusion_audit.py`):**
   - `strict_2736`: `oof_noprov >= .552+`, `oof_noprov2q >= .586+`, `oof_full >= .634+`, `oof_full2q >= .636+`.
   - `disjoint_1713`: `oof_noprov >= .479+` (positive!), `oof_noprov2q >= .528+`.
   - `np_nonmember (97)`: `oof_full >= .760+`, `oof_full2q >= .775+`.
4. **Falsifiers:**
   - If `median_rho_r_iso` stays `> 0.30` even at `omni_r_dropout = 0.50`, then `omni_r_scale` needs `omni_r_dropout = 0.70` or `detach()` / zero-mean centering of `omni_r_cell` per bag.
   - If `NP500` recovers to `.640+` while `W1 fusion` drops below `v6 .6332`, compare `omni_r_scale` magnitude in `v7` vs `v6` (`0.177`).

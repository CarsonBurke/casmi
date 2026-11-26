---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v6
status: running
result: "unknown"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, analogs, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/model.py, src/casmi/isoformer/backbone.py, src/casmi/isoformer/contrastive.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/eval.py
runs: runs/isoformer/e2e-v6-omni-v4-r-scalar-qstrip
scratch: data/tmp/gemini_20261125/e2e_v6/
---

## 2026-11-25: isoformer-e2e-v6 (gemini)

### Question

`IsoFormer-E2E v5` (`21.8 min`, `2026-11-25_gemini_isoformer-e2e-v5.md`) delivered the first clean all-4-panel standalone sweep over 85-minute `Stage 3 v4` (`W1 .4775`, `NP500 .6341`, `H1 .2164`, `Held .8636/.9188 NLL`, `table_perm 0.10024 PASS / rho 0.1226`). Meanwhile, Stage A `pretrain-qbag-v1` (`2026-11-25_gemini_pretrain-qbag-v1.md`) was cleanly rejected by its standalone hard gate (`table_perm = 0.1212`, `csls_alpha=1.0` cone collapse + `fp_nnz` bias), so `E2E v6` isolates the **three cleanly-verified, zero-leakage architectural fixes** on top of `E2E v5`'s proved `3,000`-step recipe:

1. **Frozen pretrained `Omni v4` `net.readout` (`--use-omni-readout`, `38K` params, `~0.8 ms/step`):** Our orthogonal residual autopsy proved `omni_r_cell` (trained 15,528 steps on all 1.60M audited V4 spectra, `table_perm = 0.095 PASS`) still adds **`+0.02167` on `disjoint_1713`** and **`+0.02710` on `pub_c2_disj`** on top of `IsoFormer-E2E`! Exposing it natively as a gated direct anchor (`omni_r_scale`) + within-ctx & same-formula relative gaps (`omni_r_proj`) recaptures `Omni v4`'s full-corpus readout directly inside `IsoFormer`.
2. **Unstuck direct & topology scalar gates (`--scalar-lr-mult 10.0`):** In `E2E v5`, `library_topology.sites.weight` learned cleanly positive weights on all 4 live ModiFinder features (`[.0219, .0081, .0182, .0140]`), while `direct_con_scale = .0312`, `direct_int_scale = .0316`, and `library_donor.direct_gate.2.bias = [.0408, .0344]` all stalled ~10x below scale under `3e-4` AdamW. Tagging all five with `.scalar = True` + `10x` LR unsticks live ModiFinder, `omni_r_scale`, `direct_con_scale`, `direct_int_scale`, and `library_donor.direct_gate[-1]` simultaneously.
3. **mDa-precision, density-stripped `Q_bag` (`--n-fourier 64 --q-peak-mlp --q-strip-density`):** Upgrades `Q_bag` from 16 to 64 Fourier frequencies (matching `S1-P`'s mDa mass resolution) with a 2-layer GELU `peak_in` MLP while stripping `raw_peaks`, `rank_frac`, and `log_rank` (`q_strip_density=True`, verified `0.9784` `top30` z-corr in `pretrain-qbag-v1`).

Can **`IsoFormer-E2E v6`** in `~22.5 min <= 30 min` push standalone performance decisively beyond `E2E v5` (`W1 >= .488–.495+`, `NP500 >= .642+`, `H1 >= .225+`, `Held >= .868+ / <= .910 NLL`) AND lift W1 fusion (`strict_2736 oof_full >= .634+`, `disjoint_1713` positive lift, `np_nonmember oof_full >= .765+`, `pub_nonmember oof_full >= .478+`) while strictly holding `np500/table_perm <= 0.105`?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Base `E2E v5` (`mlq 26581`, `3,000` steps `--s2-every 1`, live ModiFinder): `1,310 s = 21.8 min`, `anon peak 4.4 GiB`, `VRAM peak 18.4 GiB`.
- Added cost of `--use-omni-readout` (`no_grad`, `38K` params on existing edges, `~0.8 ms/step`) + `64`-freq `peak_in` MLP (`~0.1 ms/step`): `+2.7 s` total across `3,000` steps!
- Predicted wall time: **`~22.0–23.5 min`** (safely under `30m` hard cap).
- Declarations (from `26581–26587` measured peaks): fit `--memory-max 6.5G --vram 21.5 --cpus 4` (`30m`); `w1` (`w1` + `w1-norag`, `16m`, `5.0G/14.0G`); `transfer` (`16m`, `5.0G/20.0G`); `perm` (`12m`, `5.0G/19.0G`); `read+fusion` (`cpujob`, `4.0G`).
- **Submitted Chain (snapshot `cce50f57213a`, `HEAD 263550c7`, `dirty: false`):** fit `mlq 26628`, W1 (`w1` + `w1-norag`) `mlq 26629`, transfer (`held` + `np500` + `h1`) `mlq 26630`, `table_perm` `mlq 26632`, read + W1 fusion `mlq 26633`.

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet` k=64, no-RAG):**
   - `table_perm score <= 0.105` (strictly `<= 0.11`), `median_rho_r_iso <= 0.18`.
2. **All-4-Panel Standalone Targets (vs `E2E v5` / 85m `v4`):**
   - **`W1 Copy-Qual ALL (2,736)`:** **`>= .488+`** (`>= +.011` over `E2E v5 .4775`, `>= +.030` over 85m `v4 .4584`), with `no_exact_donor >= .412+`, `pub_c2_no_exact >= .385+` (`>= +.018` over `v5 .3668`), `np_c2_no_exact >= .315+`, `e180_c2_no_exact >= .762+`.
   - **`NP500-K128 (500)`:** **`>= .642+`** (`>= +.008` over `E2E v5 .6341`, `norag >= .632+`).
   - **`H1-K128 (154, 0% CE)`:** **`>= .225+`** (`>= +.009` over `E2E v5 .2164`, `>= +.033` over 85m `v4 .1917`).
   - **`Held-Native (358)`:** `present_mrr25 >= .868+`, `native_joint_nll <= 0.910`.
3. **Hard Gate #1 — W1 Fusion Audit (`w1_fusion_audit.py`):**
   - `strict_2736`: `oof_full >= .634+`, `oof_noprov >= .550+`, `oof_noprov2q >= .585+`.
   - `disjoint_1713`: standalone `>= .410+` (`>= +.017` over `v5 .3928`), `oof_noprov` positive over baseline.
   - `np_nonmember (97)`: `oof_full >= .765+`, `pub_nonmember (598)`: `oof_full >= .478+`.
4. **Scalar Unsticking Verification:**
   - All 5 `.scalar` gates (`omni_r_scale`, `library_topology.sites.weight`, `direct_con_scale`, `direct_int_scale`, `library_donor.direct_gate[-1]`) move cleanly beyond `E2E v5`'s `0.03` stall floor.
5. **Falsifiers:**
   - If `table_perm > 0.11`, inspect `omni_r_scale` and `direct_con_scale` magnitudes (if `direct_con_scale` grew too large on CountFP, re-run with `con_aux` or `fp` weight decay stronger).
   - If `omni_r_scale` stays near zero or `disjoint_1713` gains `< +.008` over `E2E v5`, check whether `omni_r_cell` shifts when `net.query`/`net.structure` unfreezes (if so, snapshot `omni_r_cell` or freeze `net.query`).

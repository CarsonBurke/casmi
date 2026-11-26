---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v6
status: planned
result: "unknown"
topics: architecture, omni, inverse, neural-ranker, np-chemistry, training-recipe, library-matching, analogs, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/model.py, src/casmi/isoformer/backbone.py, src/casmi/isoformer/contrastive.py, src/casmi/isoformer/pretrain_qbag.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/eval.py
runs: runs/isoformer/e2e-v6-omni-v4-preqbag-r-scalar
scratch: data/tmp/gemini_20261125/e2e_v6/
---

## 2026-11-25: isoformer-e2e-v6 (gemini)

### Question

`IsoFormer-E2E v5` (`21.8 min`, `2026-11-25_gemini_isoformer-e2e-v5.md`) delivered the first clean all-4-panel standalone sweep over 85-minute `Stage 3 v4` (`W1 .4775`, `NP500 .6341`, `H1 .2164`, `Held .8636/.9188 NLL`, `table_perm 0.10024 PASS / rho 0.1226`, W1 fusion `strict_2736 full+25 .6312`, `np_nonmember oof_full .7543 / full2q+50 .7802`).

Yet our residual autopsy and checkpoint audit of `E2E v4` & `E2E v5` pinpointed **three exact, huge, unexploited orthogonal gaps** inside the single `IsoFormer` model:
1. **100x spectral pretraining deficit on `Q_bag + MolContrastiveHead`:** `S1-P`'s pure physics bi-encoder still adds `+.0338` on `pub_c2_disjoint` (`n=435`) and `+.0146` on `disjoint_1713` (`n=1,713`) on top of `E2E v5` because `IsoFormer`'s `Q_bag + MolContrastiveHead` started from random weights on only `~15K` S2+S3 molecules (`d_q=192`, `n_fourier=16`, `d_con=256`). Initializing from Stage A `pretrain-qbag-v1` (native wide density-stripped `Q_bag` `d_q=384, q_layers=6, n_fourier=64` + dense-GEMM `7168 -> 1536 -> 1536 -> 512` CountFP tower trained on all `1.60M` audited V4 spectra + `935K` audited rivals with CSLS + `offdiag_gauge`) injects full-corpus inverse physics directly into `IsoFormer` with zero external model at serve time (`--init-qbag`, `--qbag-lr-scale .20`, `--qbag-l2-sp-weight 1e-2`, `--con-zero-init-mol`, `--con-init-scale .25`).
2. **Discarded pretrained `Omni v4` `net.readout` (`omni_r_cell`, `38K` params, `~0.8 ms/step`):** `omni_r_cell` alone adds `+.0217` on `disjoint_1713` and `+.0271` on `pub_c2_disjoint` (and `fwd` adds `+.0356` on `pub_c2_disjoint` on top of `E2E v5`!). Exposing frozen pretrained `Omni v4` `net.readout` via `--use-omni-readout` (zero-init gated anchor `omni_r_scale` + ctx/same-formula gaps) recaptures `Omni v4`'s 15,528-step full-corpus readout directly inside `IsoFormer`.
3. **10x AdamW LR stall on all direct/topology scalar gates:** In `E2E v5`, `library_topology.sites.weight` learned cleanly positive weights on all 4 ModiFinder features (`[.0219, .0081, .0182, .0140]`), while `direct_con_scale = .0312`, `direct_int_scale = .0316`, and `library_donor.direct_gate.2.bias = [.0408, .0344]` all stalled ~10x below scale under `3e-4` AdamW. Tagging all direct/topology scalar gates with `.scalar = True` + `--scalar-lr-mult 10.0` unsticks all five simultaneously.

Can **`IsoFormer-E2E v6`** — combining all three upgrades cleanly on top of `E2E v5`'s proved `3,000`-step recipe in `<= 25 min` (`<= 30m` cap) — deliver a genuine step change across ALL 4 standalone panels (`W1 >= .495–.505+`, `NP500 >= .650+`, `H1 >= .230+`, `Held >= .872+ / <= .905 NLL`) AND push W1 fusion cleanly above `E2E v5` (`strict_2736 oof_full >= .635+`, `disjoint_1713` positive lift over `noprov`/`full`, `np_nonmember oof_full >= .770+`) while strictly holding `np500/table_perm <= 0.105`?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Base `E2E v5` (`mlq 26581`, `3,000` steps `--s2-every 1`, live ModiFinder): `1,310 s = 21.8 min`, `anon peak 4.4 GiB`, `VRAM peak 18.4 GiB`.
- Incremental compute of `E2E v6` per step (`B <= 8` bags, `P <= 160`, `M <= 512` mols):
  - Wide `Q_bag` (`6L d=384`): `~0.4 ms/step` (only `B <= 8` bags!).
  - Dense bf16 GEMM `fp_mlp` (`512 x 7168 -> 1536 -> 1536 -> 512`): `~0.4 ms/step`.
  - Frozen `Omni v4` `net.readout` (`no_grad`, `38K` params on already-computed edges): `~0.8 ms/step`.
  - Total added: `~1.6 ms/step` -> `+5 s` across `3,000` steps!
- Predicted wall time: **`~22.5–24.5 min`** (capped at `30m`).
- Predicted memory: `anon peak ~4.8 GiB` (declare `6.5G`), `VRAM peak ~19.5–20.5 GiB` (declare `22.5G`, `4` CPUs).

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet` k=64, no-RAG):**
   - `table_perm score <= 0.105` (strictly `<= 0.11`), `median_rho_r_iso <= 0.20`.
2. **Step-Change 4-Panel Standalone Targets (vs `E2E v5` / 85m `v4`):**
   - **`W1 Copy-Qual ALL (2,736)`:** **`>= .495+`** (`>= +.018` over `E2E v5 .4775`, `>= +.037` over 85m `v4 .4584`), with `no_exact_donor >= .420+`, `pub_c2_no_exact >= .395+` (`>= +.028` over `v5 .3668`!), `np_c2_no_exact >= .320+`, `e180_c2_no_exact >= .765+`.
   - **`NP500-K128 (500)`:** **`>= .650+`** (`>= +.016` over `E2E v5 .6341`, `norag >= .640+`).
   - **`H1-K128 (154, 0% CE)`:** **`>= .230+`** (`>= +.014` over `E2E v5 .2164`, `>= +.038` over 85m `v4 .1917`).
   - **`Held-Native (358)`:** `present_mrr25 >= .872+`, `native_joint_nll <= 0.905`.
3. **Hard Gate #1 — W1 Fusion Audit (`w1_fusion_audit.py`):**
   - `strict_2736`: `oof_full >= .635+` (`full+25 >= .636+`), `oof_noprov >= .555+`, `oof_noprov2q >= .588+`.
   - `disjoint_1713`: standalone `>= .420+` (`>= +.027` over `v5 .3928`!), positive `oof_noprov` and `oof_full` lift over baseline (`e2e_v5` was flat on `disjoint_1713` fusion due to missing `inv` + `omni_r`!).
   - `np_nonmember (97)`: `oof_full >= .765+`, `full2q+50 >= .785+`.
   - `pub_nonmember (598)`: `oof_full >= .480+`, `oof_full2q >= .496+`.
4. **Scalar Unsticking Verification:**
   - All 5 `.scalar` gates (`direct_con_scale`, `direct_int_scale`, `omni_r_scale`, `library_topology.sites.weight`, `library_donor.direct_gate[-1]`) move cleanly away from the `0.03` AdamW stall floor into `[0.10, 1.0+]`.
5. **Falsifiers:**
   - If `table_perm > 0.11`, check whether `omni_r_scale` or `direct_con_scale` over-weighted a non-zero candidate prior and re-check `r_iso` vs `s_con` vs `omni_r_cell` individually on `table_perm`.
   - If `pub_c2_disjoint` gains `< +.015` over `E2E v5` despite `pretrain-qbag-v1` passing its standalone gate, check whether `qbag_lr_scale = 0.20` drifted the pretrained `Q_bag` during S2+S3 co-training (if so, lower `qbag_lr_scale -> 0.05` or freeze `fp_mlp`).

---
date: 2026-11-26
line: gemini
arm: isoformer-e2e-v8
status: running
result: "unknown"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, analogs, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py
runs: runs/isoformer/e2e-v8-decoupled-s2full-5070
scratch: data/tmp/gemini_20261125/e2e_v8/
---

## 2026-11-26: isoformer-e2e-v8 (gemini)

### Question

Across `E2E v5` (`21.8m`), `E2E v6` (`22.5m`), and `E2E v7` (`23.0m`), single-slice `3,000`-step runs all plateaued around `W1 .473–.478`, `NP500 .634`, `H1 .211–.216`, `strict_2736 oof_full .6334`. Our code-level red-team audit uncovered **three concrete structural defects** capping ALL three runs simultaneously:

1. **15x–40x IsoFormer Gradient-Clip Starvation (`train.py:654`):** `clip_grad_norm_(parts.params, 1.0)` clipped IsoFormer and unfrozen `Omni v4` backbone jointly. In `E2E v7` `log.jsonl`, median `grad_norm = 15.52` (`p90 = 41.35`, `max = 100.60`) with `bb_norm / grad_norm = 0.809` (`v4/v5: 0.865–0.870`). On >90% of all steps, backbone spikes crushed `Q_bag`, `AxialLayer`, `MolContrastiveHead`, `IntensityPhysics`, and `LibraryDonorReadout` (`direct_gate.2.bias[0]` stuck at `0.015`!) gradients by `15x–40x`.
2. **Backbone Drift Out of Frozen `net.readout` & `v4_ll` Subspace (`backbone.py:148–155,309–323`):** At `backbone_lr_scale = 0.12` (4x `emission 0.03x`), `mol_gnn` drifted `2.31%` rel L2 while `net.readout` stayed frozen -> frozen `omni_r_cell` STILL added `+0.0351` on `e180_c2_disj` and `+0.0154` on `strict_2736` over `E2E v7`, and frozen `v4_ll` beat `v7_ll` on every W1 slice (`np_c2_disj .1899 -> .1196`, `-0.0704`).
3. **Silent 48.1% S2 Truncation & 3,000-Step Starvation (`train_s3.py:1126–1135`):** `donor-plan.pt` has `9,767` unshuffled S2 batches/epoch (`19,423` donor units, `76,241` truth owners), while `3,000` steps only saw `30.7%` of S2 (`5,969` units) and `59%` of S3 (`12,000 / 20,154` bags) — and `train_s3.py` permanently discarded S2 batches `5070..9766` every epoch.

Can **`IsoFormer-E2E v8`** — fixing all three cleanly with:
- `--backbone-max-grad-norm 0.50` (decoupled clipping: IsoFormer @ `1.0`, backbone @ `0.50`)
- `--backbone-lr-scale 0.05 --backbone-emission-lr-scale 0.03 --backbone-l2-sp-weight 0.025 --gen-loss-weight 0.16` (tightly aligned `mol_gnn`/`rows`/`emission`/`net.readout` with 2x stronger `L_gen` physics anchor)
- `--s2-accum 2 --shuffle-s2 --epochs 1 --fixed-steps 5070` (exact `1.000` full S3 epoch = zero S3 overfitting, AND `10,140` S2 batches = **100% of ALL `9,767` S2 batches / `19,423` donor units = `3.4x` E2E v7 S2 exposure**, zero `donor-plan.pt` rebuild, zero extra VRAM!)
- `--omni-r-dropout 0.35 --scalar-lr-mult 8.0 --lib-aux-weight 0.50 --library-direct-gate-scale 5.0`

break straight through the `.478 / .634 / .633` plateau to **`W1 >= .495+`**, **`NP500 >= .648+`**, **`H1 >= .225+`**, **`table_perm <= 0.100`**, and **`strict_2736 oof_full >= .638+`** across 2–3 resumable `<= 25m` GPU slices?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Each step runs 2 S2 micro-batches (`max_units=2`, ~`120 ms` each) + 1 S3 batch (`max_units=4`, ~`320 ms`) = `~560 ms/step` -> `5,070` steps = `~47 min` total GPU wall time across **2–3 chained `<= 25m` resumable slices** (`--stop-after-sec 1320`, Slice 3 idempotent safety finisher exits in `0.1 s` if already done).
- Peak VRAM unchanged from `E2E v7` (`18.5 GiB`, since `--s2-accum 2` frees S2 activations between micro-batches); anon peak `4.4 GiB`.
- Declarations: fit slices `6.5G / 21.5G` (`30m`, `4` CPUs), `w1` `5.0G / 14.0G` (`14m`), `transfer` `5.0G / 20.0G` (`14m`), `perm` `5.0G / 19.0G` (`10m`), `read+fusion` `4.0G / 0G` (`8m`).
- Submitted chain (snapshot `d055969986c2`, `HEAD 9d9a44e7`, `dirty: false`): `s1=26677` (`exit 0`, step `1,881`), `s2=26678` (`exit 0`, step `2,872`), `s3=26692`, `s4=26693`, `w1=26694`, `transfer=26695`, `perm=26696`, `read+fusion=26697`.

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet` k=64, no-RAG):**
   - `table_perm score <= 0.102` (strictly `<= 0.11`), `median_rho_r_iso <= 0.25`, `right score >= .635+` (vs `v7 .6254`).
2. **Step-Change Standalone Sweep Over `E2E v5 / v6 / v7`:**
   - **`W1 Copy-Qual ALL (2,736)`:** **`>= .492+`** (breaking `.478` by `>= +.014`!; `no_exact_donor >= .415+`, `pub_c2_no_exact >= .390+`, `np_c2_no_exact >= .315+`, `e180_c2_disj >= .775+`, `e2e_v8_ll` recovering `v4_ll` within `0.005` on W1!).
   - **`NP500-K128 (500)`:** **`>= .645+`** (`norag >= .635+`, `r_iso >= .620+`, `ll >= .568+`).
   - **`H1-K128 (154, 0% CE)`:** **`>= .222+`** (`heavy >= .175+`).
   - **`Held-Native (358)`:** `present_mrr25 >= .872+`, `native_joint_nll <= 0.915`, `brier <= 0.158`.
3. **Hard Gate #1 — W1 Fusion Audit (`w1_fusion_audit.py`):**
   - `strict_2736`: `oof_noprov >= .556+`, `oof_noprov2q >= .589+`, `oof_full >= .637+`, `full2q+25 >= .638+`.
   - `disjoint_1713`: `oof_noprov >= .482+` (solidly positive!), `oof_full >= .576+`.
   - `np_nonmember (97)`: `oof_noprov >= .730+`, `oof_full >= .765+`.
4. **Falsifiers:**
   - If `grad_norm/iso_model` drops smoothly and `library_donor.direct_gate.2.bias[0]` opens `> 0.05` yet `W1` stays `< .485`, then remaining W1 gap is purely `S1-P` / `fwd_v2` representation diversity -> immediately prioritize Stage A `pretrain-graph-v2`!
   - If `v8_ll` STILL lags frozen `v4_ll` on W1 `np_c2_disj` by `> 0.02`, test `mode="none"` (100% frozen `Omni v4` + `graph_adapter_layers=2`) directly against `mode="full"`.

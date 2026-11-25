---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v3
status: running
result: "queued (snap 0f557faef78a, HEAD 235c458c: fit 26453, w1 26454, transfer 26455, perm 26456, read+fusion 26457; prior 26417 exited 29s pre-step-1 on IsoLossOut.truth_gauge)"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/fp_sidecar.py, src/casmi/isoformer/contrastive.py, src/casmi/isoformer/intensity.py, src/casmi/isoformer/library.py, src/casmi/isoformer/model.py, src/casmi/isoformer/data.py, src/casmi/isoformer/stage3_data.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/eval.py, src/casmi/e2s/kpack.py, src/casmi/omni/data.py, tests/test_isoformer_e2e.py
runs: runs/isoformer/e2e-v3-omni-v4-fast1e
scratch: data/tmp/gemini_20261125/e2e_v3/
---

## 2026-11-25: isoformer-e2e-v3 (gemini)

### Question

Our W1 fusion & orthogonality audit (`w1_fusion_audit.py`, `mlq 26344, 26401`) and `E2E v1` vs `E2E v2` mechanistic decomposition (`2026-11-25_gemini_isoformer-e2e-v2.md`) proved BOTH that `IsoFormer-E2E` already clears Hard Gate #1 inside W1 fusion (`oof_noprov .5483`, `oof_full .6322`, **`np_nonmember .7568` [`+.094` over `full`, `+.044` sig over 85m v4]**) AND isolated the exact **four** remaining defects/gaps:
1. **Discriminative CE corruption of `V4 spec_ll` + `mol_gnn` starvation (`v4_ll + v1_r = .4759 W1 / .6277 NP500 / .2133 H1`):** Even at `lr_scale = 0.05` + `l2_sp = 5e-2`, S2/S3 CE backpropping through `ll_weighted` degraded `e2e_ll` on all 3 panels while choking `mol_gnn` `r_iso`. **Fix:** `--detach-ll-in-ce` (blocks discriminative CE gradients to `bb.spec_ll` while keeping `w_ll`/`rho_all` trainable and step-0 forward bit-exact) + differential backbone LR (`--backbone-lr-scale .20` on `structure.encoder.mol`, `--backbone-emission-lr-scale .03` on emission/kinetic/query, `--backbone-l2-sp-weight 5e-3`, balanced `--gauge-weight .20 --truth-gauge-weight .25`).
2. **`LibraryDonorReadout` gate & Flash-Entropy (`fl_w4`) starvation:** In both `E2E v1` (`0.037–0.071`) and `E2E v2` (`0.033–0.061`), `library_donor.direct_gate` stalled under AdamW `3e-4` over `2,400` steps while `direct_fl_agg` was zero-initialized. Adding `0.35 * z(fl_w4)` alone jumped `E2E v1` across every W1 slice (`strict_2736 +.01445`, `np_c2_disjoint +.05161`, `pub_c2_disjoint +.01916`). **Fix:** `--library-direct-gate-scale 5.0` gated by `max(s1_mc, s1_fl)` (exact `0` on novel NPs with no spectral analog!) + Kaiming init on `direct_fl_agg`.
3. **7,168-dim CountFP (`Morgan r<=3 4096 + AtomPair 2048 + TopologicalTorsion 1024`) substructure & long-range topology (`only_inverse` `+.0300` on `pub_c2_disjoint`, `+.0364` on `NP500`, rescues `>=650 Da` `status==1` fallback):** Built 100.0%-complete mmap CSR CountFP sidecars (`missing=0` across all 5 stores: `switch-pack` `1,210,355/1,210,355`, `w1` `341,525`, `np500` `303,162`, `h1-k128` `19,189`, `held-native` `42,223`) and wired a `7168 -> 256` sparse `EmbeddingBag` (`log1p(count)`, `1/sqrt(nnz)`, `fp_dropout=0.25`, AdamW `weight_decay=0.05`, removed `5.0*` `r_con` bug, detached `tau_c` in S2 gauge, `0.25x` S3 `con_aux`) directly into `MolContrastiveHead`.
4. **Exact isotope-item conserved projected peak mass & linear JSD (`casmi.forward.peak_mass.retained_peak_mass`):** Confined strictly to truth-only `L_gen` (`--conserved-peak-mass --gen-loss-weight .06`, with `truth_instance_mask` amax `scatter_reduce` fix & zero host syncs) with exact `batch["peak_mz"]`/`batch["spec_valid"]`, anchoring `mol_gnn -> RowHead -> spec_ll` to exact MS2 peak physics without distorting candidate ranking stats.
5. **Spectrum-Inferred Effective CE (`--spec-energy-physics --ce-dropout .50`) + Soft `PeakAtomCross` Head Bank (`--frag-atom-mask-soft`):** Bridges `91.7%`-CE training to `0%`-CE `H1` / `36%`-CE `NP500` via vectorized per-scan `(f_prec, mean_rel_mz, std_rel_mz, w_entropy)` in `Q_bag` peaks, breakdown-curve `scan_bias`, and `rho_head`, while keeping 4/8 `PeakAtomCross` heads free global (`0/0`) to protect heavy NPs.

*(Note: initial attempt `26417` exited at 29s before step 1 on an `IsoLossOut.truth_gauge` AttributeError; fixed via tested `contrastive_s2_loss` helper + `1fcd77da` truth-mask fix + `a9e1dde7` `SpecEnergyPhysics`.)*

Can **`IsoFormer-E2E v3`** — combining all four upgrades in the exact same `<= 15 min` (`2,400`-step) fast budget — sweep ALL 4 standalone panels (`W1`, `NP500-K128`, `H1-K128`, `Held-Native`) AND lift W1 fusion (`oof_noprov`, `oof_full`) while holding `table_perm <= 0.105`?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Added parameters: `fp_emb (7168, 256)` (`1.84M` AdamW params, `~7.3 MB` fp32) + `fp_proj (256->256->256)` (`0.13M`).
- Added compute: `@njit` CSR gather `< 0.05 ms/batch` CPU + `F.embedding_bag` `< 0.08 ms/step` GPU + `retained_peak_mass` `< 0.5 ms/step` GPU -> total `~14–15 min` for `2,400` steps (matched directly to `E2E v2` `mlq 26330`: `836.9 s = 13.95 min`, `anon peak 4.3 GiB`, `VRAM peak 18.5 GiB`).
- Declarations: fit `--memory-max 6.5G --vram 21.0 --cpus 4` (`22m`); evals `w1` `5.0G/14.0G` (`10m`), `transfer` `5.0G/20.0G` (`16m`), `perm` `5.0G/19.0G` (`12m`).

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet`):**
   - `table_perm score <= 0.105` (strictly `<= 0.11`; `fp_dropout=0.25` + AdamW `WD=0.05` + `0.25x` S3 `con_aux` + S2 donor-centred `gauge=0.20, truth_gauge=0.25` must prevent CountFP popularity drift).
2. **Standalone 4-Panel Targets (beating `E2E v1`, `E2E v2`, and 85-min Stage 3 v4 across ALL 4 panels):**
   - **`W1 Copy-Qualified ALL (2,736)`:** `>= .490+` (`>= +.026` over `E2E v1 .4638`, `>= +.032` over 85m v4 `.4584`), with `e2e_ll >= .292+`, `np/C2 sk=F >= .350+`, `pub/C2 sk=F >= .385+`, `e180/C2 sk=F >= .745+`.
   - **`NP500-K128 (500)`:** `>= .645+` (`>= +.013` over 85m v4 `.6325`), with `e2e_ll >= .570+` (zero V4 `ll` degradation!).
   - **`H1-K128 (154)`:** `>= .220+` (`>= +.028` over v4 `.1917`), with `e2e_ll >= .178+` and heavy `>=550 Da >= .165+`.
   - **`Held-Native selection`:** `present_mrr25 >= .865+`, `joint_NLL <= 0.90`.
3. **Hard Gate #1 (W1 Fusion Lift via `w1_fusion_audit.py`):**
   - `oof_noprov_e2e >= .555+`, `oof_noprov2q_e2e >= .590+`, `oof_full_e2e >= .638+`.
4. **Falsifiers:**
   - If `table_perm > 0.11`, test ablating `mol_contrastive_fp` or raising `fp_dropout` to `0.35` / `gauge` to `0.30/0.35` to isolate CountFP popularity drift.
   - If `e2e_ll` STILL drops `> .006` below frozen V4 despite `--detach-ll-in-ce`, then `mol_gnn` drift at `0.20` is shifting `RowHead` inputs faster than `L_gen` anchors them -> test `backbone_lr_scale = 0.10` or freezing `RowHead`/`FragmentEncoder`.

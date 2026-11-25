---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v3
status: planned
result: "unknown"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/fp_sidecar.py, src/casmi/isoformer/contrastive.py, src/casmi/isoformer/intensity.py, src/casmi/isoformer/library.py, src/casmi/isoformer/model.py, src/casmi/isoformer/data.py, src/casmi/isoformer/stage3_data.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/eval.py, src/casmi/e2s/kpack.py, src/casmi/omni/data.py, tests/test_isoformer_e2e.py
runs: runs/isoformer/e2e-v3-omni-v4-fast1e
scratch: data/tmp/gemini_20261125/e2e_v3/
---

## 2026-11-25: isoformer-e2e-v3 (gemini)

### Question

Our W1 fusion & orthogonality audit (`w1_fusion_audit.py`, `mlq 26344`) on `IsoFormer-E2E v1` (`18.7 min`) proved BOTH that `IsoFormer-E2E` already clears Hard Gate #1 inside W1 fusion (`oof_noprov_e2e = .54828` vs `noprov .49987` [`+.04841`] and `v4 .54333`; `oof_noprov2q_e2e = .58382` vs `v4 .57501`; `oof_full_e2e = .63220` vs `full .61713` [`+.01507`]; **`np_nonmember` `.75270` [`+.09018` over `full`, `+.0400` over `v4`]**) AND pinpointed the exact three remaining orthogonal gaps on top of `IsoFormer-E2E`:
1. **`LibraryDonorReadout` gate & Flash-Entropy (`fl_w4`) starvation:** In both `E2E v1` (`0.037–0.071`) and `E2E v2` (`0.033–0.061`), `library_donor.direct_gate` stalled under AdamW `3e-4` over `2,400` steps while `direct_fl_agg` was zero-initialized. Adding `0.35 * z(fl_w4)` from the already-computed `w1-r25` tensors alone jumped `E2E v1` across every single W1 slice (`strict_2736 +.01445`, `disjoint_1713 +.00980`, `np_nonmember +.01213`, **`np_c2_disjoint +.05161`**, **`pub_c2_disjoint +.01916`**).
2. **7,168-dim CountFP (`Morgan r<=3 4096 + AtomPair 2048 + TopologicalTorsion 1024`) substructure & long-range topology (`only_inverse` `+.0300` on `pub_c2_disjoint`, `+.0364` on `NP500`, rescues `>=650 Da` `status==1` fallback on `31%` NP500 / `38%` H1 pairs):** Built 100.0%-complete mmap CSR CountFP sidecars (`missing=0` across all 5 stores: `switch-pack` `548,852/548,852`, `w1` `341,525`, `np500` `303,162`, `h1-k128` `19,189`, `held-native` `42,223`) and wired a `7168 -> 256` sparse `EmbeddingBag` (`log1p(count)`, `1/sqrt(nnz)`, `fp_dropout=0.15`, AdamW-routed, donor-centred via S2 `isoformer_loss + truth_gauge`) directly into `MolContrastiveHead`.
3. **Exact isotope-item conserved projected peak mass & linear JSD (`casmi.forward.peak_mass.retained_peak_mass`):** Eliminates overlapping-peak double-counting in `L_gen` and feeds exact conserved `missing_mass` and `jsd_sim = 1 - divergence / ln(2)` into `IntensityPhysics` with zero extra forward pass.

Can **`IsoFormer-E2E v3`** — combining all three upgrades in the same `<= 15 min` (`2,400`-step) fast budget — push a true step change across all 4 standalone panels AND inside W1 fusion (`oof_noprov`, `oof_full`) while holding `table_perm <= 0.105`?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Added parameters: `fp_emb (7168, 256)` (`1.84M` AdamW params, `~7.3 MB` fp32) + `fp_proj (256->256->256)` (`0.13M`).
- Added compute: `@njit` CSR gather `< 0.05 ms/batch` CPU + `F.embedding_bag` `< 0.08 ms/step` GPU + `retained_peak_mass` `< 0.5 ms/step` GPU -> total `~14–15 min` for `2,400` steps (matched directly to `E2E v2` `mlq 26330`: `836.9 s = 13.95 min`, `anon peak 4.3 GiB`, `VRAM peak 18.5 GiB`).
- Declarations: fit `--memory-max 6.5G --vram 21.0 --cpus 4` (`22m`); evals `w1` `5.0G/14.0G` (`18m`), `transfer` `5.0G/20.0G` (`12m`), `perm` `5.0G/19.0G` (`12m`).

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet`):**
   - `table_perm score <= 0.105` (strictly `<= 0.11`; `fp_dropout=0.15` + L2-norm + S2 donor-centred `gauge=0.30, truth_gauge=0.40` must prevent CountFP popularity drift).
2. **Standalone 4-Panel Targets (beating `E2E v2` and 85-min Stage 3 v4 across ALL 4 panels):**
   - **`W1 Copy-Qualified ALL (2,736)`:** `>= .500+` (`>= +.015` over `E2E v2`, `>= +.042` over 85m v4 `.4584`), with `np/C2 sk=F >= .360+` and `pub/C2 sk=F >= .395+`.
   - **`NP500-K128 (500)`:** `>= .655+` (`>= +.022` over v4 `.6325`).
   - **`H1-K128 (154)`:** `>= .225+` (`>= +.033` over v4 `.1917`), heavy `>=550 Da >= .175+`.
   - **`Held-Native selection`:** `present_mrr25 >= .868+`, `joint_NLL <= 0.89`.
3. **Hard Gate #1 (W1 Fusion Lift via `w1_fusion_audit.py`):**
   - `oof_noprov_e2e >= .560+`, `oof_noprov2q_e2e >= .595+`, `oof_full_e2e >= .640+`.
4. **Falsifiers:**
   - If `table_perm > 0.11`, test ablating `mol_contrastive_fp` or raising `fp_dropout` to `0.30` / AdamW weight decay on `fp_emb` to `0.20` to isolate CountFP popularity drift.
   - If `NP500` or `H1` regresses `> .005` vs `E2E v2`, inspect `library_donor.direct_gate` activation on low-`s1_fl` bags (`NP500`/`H1`) vs high-`s1_fl` bags (`W1`).

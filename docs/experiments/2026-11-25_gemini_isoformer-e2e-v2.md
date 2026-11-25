---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v2
status: running
result: "queued (snap 0c26ef9d6686: fit 26330, w1 26332, transfer 26333, perm 26334, read 26335)"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/contrastive.py, src/casmi/isoformer/frag_mask.py, src/casmi/isoformer/intensity.py, src/casmi/isoformer/model.py, src/casmi/isoformer/train_s3.py, tests/test_isoformer_e2e.py
runs: runs/isoformer/e2e-v2-omni-v4-fast1e
scratch: data/tmp/gemini_20261125/e2e_v2/
---

## 2026-11-25: isoformer-e2e-v2 (gemini)

### Question

In `2026-11-25_gemini_isoformer-e2e-v1.md`, our very first end-to-end `IsoFormer-E2E v1` (`2,400` steps, `18.7 min`) passed the true permuted-proposal gate (`table_perm = 0.10348 <= 0.11`) with ALL 214 `Omni V4` backbone tensors unfrozen and beat 85-minute Flagship frozen-Omni Stage 3 v4 (`9,576` steps) on 3 of 4 panels:
- `W1 copy-qual (2,736)`: `.4638` vs v4 `.4584` (`+.0054`; `np/C2 sk=F .2987` vs v4 `.2128`, **`+.0859`**!),
- `H1-K128 (154)`: `.2104` vs v4 `.1917` (**`+.0187`**; heavy `>=550 Da`: `.1478` vs v4 `.1053`, **`+.0425`**!),
- `Held-Native`: `present_mrr25 .8614` vs v4 `.8558`, `joint_NLL 0.9186` vs v4 `1.0993` (`-0.1807`),
- `W1 ~bag_has_truth AUROC`: `.7233` (`+.0161` vs v3 `.7072`).

Our autopsy of `E2E v1` (`mlq 26310, 26314`) isolated **three concrete defects** holding back `NP500-K128` (`.6006` vs v4 `.6325`) and further W1/H1 headroom:
1. **`e2e_ll` over-drifted under `backbone_lr_scale = 0.25` + `gen_loss_weight = 0.15` (`grad_norm/backbone = 20–65`):** `ll_weighted` dropped from `.568 -> .543` on NP500 and `.297 -> .266` on W1 (while `std(ll_weighted)` ballooned to `14.74 = 12x` wider than `r_iso`). Simply evaluating `0.25*ll + r_iso` jumped NP500 to `.6085` and W1 to `.4670` even with degraded `e2e_ll`.
2. **Under-moved zero-init scalars under AdamW `3e-4` over `2,400` steps:** `peak_atom.frag_in_bias` / `frag_loss_bias` stalled at `±0.01` (effectively unmasked!), and `intensity_physics.direct_int_scale` stalled at `0.033`.
3. **No cleavage-free contrastive Spectrum <-> Graph dual-encoder channel:** Heavy NPs (`>=550–650 Da`) still suffer `MAX_K=3` / `MAX_FRAGMENTS` cliffs in `ll_weighted` (`0.064` vs `r_iso 0.205`).

Can **`IsoFormer-E2E v2`** — fixing all three defects simultaneously in the exact same `<= 16 min` (`2,400`-step) fast budget:
1. **Tight backbone anchoring:** `backbone_lr_scale = 0.05` (5x gentler), `backbone_l2_sp_weight = 5e-2` (50x stronger elastic anchor to 1.6M-scan `Omni V4`), `gen_loss_weight = 0.04` (gentle bilateral `I^1.0 + missing_mass` physics without 60-norm gradient spikes), plus tighter S2 gauge (`gauge_weight = 0.30, truth_gauge_weight = 0.40`).
2. **Step-1 active Fragment-Atom Physics Head Bank + 5x scaled `direct_int_scale`:** Initialize `PeakAtomCross.frag_in_bias/frag_loss_bias` as `[strict ion (+3/-3), soft ion (+1.5/-0.5), strict neutral-loss (-2/+3), free global (0/0)]` (`out_proj` zero-init!), and scale `r_int = 5.0 * direct_int_scale * s_int`.
3. **Native Donor-Centred Contrastive Spectrum <-> Graph Dual-Encoder (`MolContrastiveHead`, `--mol-contrastive --con-aux-weight 0.25`):** Multi-head pooled `Q_bag` `z_spec` <-> live `MoleculeEncoder` atom+glob `z_mol` (zero `MAX_K=3` cliff!) supervised by S2 donor-centred `isoformer_loss + truth_gauge` and S3 present-bag CE, feeding `pooled`, scaled direct skip `r_con`, and `absent_head`.

**sweep ALL FOUR PANELS over 85-minute Flagship Stage 3 v4 (`NP500 >= .645+`, `W1 >= .485+`, `H1 >= .220+`, `W1 AUROC >= .730+`) while tightening `table_perm <= 0.100` in a single `<= 16 min` GPU run?**

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Added parameters (`MolContrastiveHead`): `~460K` (`~2%` of `IsoFormer-E2E`).
- Added compute: `O(B*P + M*A)` attention pooling + `(B, K)` dot product `< 0.25 ms/step`, `< 15 MB` VRAM.
- Matched directly to `IsoFormer-E2E v1` (`mlq 26244`, `2,400` steps: `1,121 s` under contention / `~330 ms/step` steady = `~13.5 min` uncontended, `anon peak 4.4 GiB`, `VRAM peak 18.5 GiB`): declare **`--memory-max 6.0G --vram 21.0 --cpus 4`** (`22m` limit) — strictly honoring the measured `18.5 GiB` VRAM peak with zero co-resident OOM risk!

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet`):**
   - `table_perm score <= 0.100` (strictly `<= 0.11`, tightening v1's `0.1035`) AND `median_rho_r_iso <= 0.18` (cutting v1's `0.312` nearly in half via `gauge=0.30, truth_gauge=0.40`).
2. **Sweeping ALL 4 Panels Over 85-Min Flagship Stage 3 v4 (`2,400` steps / `~14-16m` vs `9,576` steps / `85m`):**
   - **`NP500-K128` (`500`, `0` exact donors):** **`>= .645+`** (`>= +.044` over v1 `.6006`, `>= +.012` over 85m v4 `.6325`), with `e2e_ll` preserved at **`>= .565+`** (vs v1's degraded `.543`!).
   - **`W1 Copy-Qualified ALL` (`2,736`):** **`>= .485+`** (`>= +.021` over v1 `.4638`, `>= +.027` over v4 `.4584`), with `no_exact_donor >= .405+`, `np/C2 sk=F >= .310+`, `pub/C2 sk=F >= .375+`, `e180/C2 sk=F >= .745+`, and `e2e_ll >= .295+`.
   - **`H1-K128` (`154`, `0` exact donors):** **`>= .220+`** (`>= +.010` over v1 `.2104`, `>= +.028` over v4 `.1917`), heavy `>=550 Da >= .165+`.
   - **`W1 ~bag_has_truth AUROC`:** **`>= .730+`** (extending v1's `.7233` record).
   - **`Held-Native selection`:** `present_mrr25 >= .865+`, `joint_NLL <= 0.90`.
3. **Falsifiers:**
   - If `e2e_ll` STILL drops `> .008` below frozen Omni V4 on NP500 (`.568`) or W1 (`.297`), inspect `grad_norm/backbone` and test freezing `Emission` + `Query` while unfreezing `Structure` (`MoleculeEncoder` + `FragmentEncoder` + `RowHead`) at `0.03`.
   - If `table_perm > 0.11`, inspect `s_con` on `table_perm` to verify S2 donor-centring fully neutralized molecule-only bias in `MolContrastiveHead`.

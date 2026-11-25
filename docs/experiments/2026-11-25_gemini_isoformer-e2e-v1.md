---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v1
status: running
result: "unknown"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/frag_mask.py, src/casmi/isoformer/intensity.py, src/casmi/isoformer/library.py, src/casmi/isoformer/loss.py, src/casmi/isoformer/model.py, src/casmi/isoformer/train_s3.py, tests/test_isoformer_e2e.py
runs: runs/isoformer/e2e-v1-omni-v4-fast1e
scratch: data/tmp/gemini_20261125/e2e_v1/
---

## 2026-11-25: isoformer-e2e-v1 (gemini)

### Question

Earlier frozen-Omni Stage 3 runs (`stage3-v3`, `stage3-v4`) hit two hard ceilings simultaneously:
1. **Frozen 7M backbone + redundant wrapper overhead:** Bolting a 2-layer `GraphAdapter` + a redundant second `FragAtomRowBinder` `fragment_pool` + 3-layer `AxialPeakAtomRefresh` on top of a *frozen* `Omni` checkpoint slowed Stage 3 v4 (`mlq 26137`) to `~520 ms/step` (`~85 min` for 2 epochs) while freezing the core physics encoder (`MoleculeEncoder` + `FragmentEncoder` + `RowHead` + `Emission` + `Query`).
2. **Why naive unfreezing (`iso-unfreeze`) failed earlier (`-.0222` NP500, `perm = .1172`):** Unfreezing the Graphormer under purely discriminative 20k-bag ranking *without* a generative MS2 spectrum anchor allowed the structure trunk to drift off physical fragmentation and memorize 20k-bag shortcuts, while 93.7% in-sample `ll_weighted` top-1 still starved the comparative & library heads.

Can **true end-to-end `IsoFormer-E2E`** — ONE single trainable trunk initialized from sealed `Omni V4` (`ema_15528.pt`, dropping `GraphAdapter`, `FragAtomRowBinder`, and `AxialPeakAtomRefresh`) co-trained end-to-end in a **single `<= 14 min` 1-epoch (`4,788`-step) GPU job** under THREE joint losses:
1. **`L_gen` (Generative Bilateral MS2 Peak-Intensity Anchor, ZERO extra forward pass):** On all truth `(c*, s)` instances already computed inside S2 & S3 batches: exact kinetic `-spec_ll` (`I^0.5` + mass accuracy + gate) + linear `I^1.0` base-peak cross-entropy (`w_lin = w_n^2 / sum w_n^2`, fixing `PEAK_POWER=0.5`'s 88% noise-peak weight dilution while simultaneously suppressing `-Z_s` unobserved fragments!) + explicit `missing_mass` false-positive veto — keeping end-to-end unfreezing strictly spectral (`perm <= 0.105`)!
2. **`L_comp` (Fragment-Membership-Masked `(Peak, Atom)` Attention + Dual-Scale `IntensityPhysics` + Soft `ll_weighted` Attenuation + S2 Donor-Centred `truth_gauge`):**
   - Exact fragment-ion vs neutral-loss atom membership posterior `P_in_frag(b, k, p, a)` (`src/casmi/isoformer/frag_mask.py`, deterministic `int32` Triton kernel) injected into Stream B `PeakAtomCross` (`_compiled_flex_atom_masked`, zero extra attention passes!) and exposed for `6e6d16ce`'s Differentiable ModiFinder.
   - Dual-scale `I^0.5 + I^1.0` `IntensityPhysics` (`PEAK_PHYS_DIM=12`, `CAND_DIST_DIM=33`, `ABSENT_DIST_DIM=20`, worst-scan `ll_veto`, pure-spectral direct logit `s_int` + decoupled `intensity_aux_loss` + S2 `truth_gauge`).
   - Soft `ll_weighted` attenuation (`CE(0.30 * ll_weighted.detach() + r_iso)`) boosting close-isomer trunk gradients `5x–11x` at zero extra compute while keeping wrong-formula rivals dead (`-12+` nats) and `z_absent` calibration exact.
3. **`L_lib` (`LibraryDonorReadout` v5):** Full `neighbor_analog` aggregates (`mc_w4`, `max_st`, `t1`, `tmax5`, query-wide leak-safe `s1_q`, `ctx_gap`, `ctx_fgap`) + direct zero-prior gated skip `r_lib` + decoupled post-dropout `library_aux_loss` + C1-vs-C3 `absent_lib_head`.

deliver a decisive step-change over Flagship frozen-Omni Stage 3 v4 (`runs/isoformer/stage3-v4-omni-v4-flash-r25`, `85 min`) in **~6x less GPU time (`<= 14 min`)** while holding `np500/table_perm <= 0.105`?

### Prior Evidence Checked

- `docs/history/redteam-clean-sheet-2026-11-25.md`: Root-caused the `.50–.62` plateau to frozen 7M trunk + `93.7%` gradient starvation + `PEAK_POWER=0.5` base-peak dilution + `spec_min` veto (`41.1%` vs `24.0%`) + missing fragment-atom grounding.
- `2026-11-25_gemini_isoformer-stage3-libv2.md`: Established Stage 3 v3 baseline (`W1 strict ALL .4136`, `NP500 .6160`, `H1 .1709`, `W1 C3 AUROC .7072`) and proved `truth_gauge` + `s3_r_only_weight=0` cures `true_perm` drift.
- `2026-11-25_omni-np_v5-readout-intensity.md`: Confirmed post-hoc frozen-backbone mark fitting (`omni/intensity.py`) carries held truth-vs-rival signal (`+.42` NP500 / `+.82` W1 median gain) but hurts H1 (`-.0222`) when added at a fixed unit coefficient without joint end-to-end calibration — directly motivating joint end-to-end `L_gen` + `IntensityPhysics` inside `IsoFormer-E2E`.
- `2026-11-25_iso-unfreeze_donor-centred-joint.md`: Earlier unfreezing without `L_gen` drifted `perm = .1172` and lost `-.0222` NP500.

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Removing `GraphAdapter` (`2L` Graphormer), `FragAtomRowBinder` (second `fragment_pool`), and `AxialPeakAtomRefresh` (`3x` FlexAttention) + `--s2-every 2` offsets full `Omni V4` (`7.0M` params, `54 ms/step` standalone) end-to-end backward!
- `frag_mask.py` deterministic `int32` Triton kernel + `segment_pool`: `< 0.25 ms/step`, `< 50 MB` temp.
- `L_gen` (`generative_bilateral_loss`): reuses `spec_ll`, `log_p_hat`, `p_hat_raw`, `p_expl` already in registers -> `< 0.15 ms/step`, zero extra forward pass.
- Predict `~170–210 ms/step` average (`--s2-every 2`, `--epochs 1 --fixed-steps 4788` -> **`~13.5–16.5 min`** total; if `> 15 min`, cap `fixed_steps` at `3,600–4,200` so every iteration completes in `<= 15 min`!).
- Predict peak anon `~5.5–7.0 GiB`, peak VRAM `~12–15 GiB` (verify `--backbone-grad-checkpoint` if VRAM > 16 GiB). Declare `--memory-max 8.5G --vram 16.5 --cpus 4` for the 15-step profile (`6m` limit), then tighten from measured peaks.

### Pre-Registered Predictions & Falsifiers

Compared head-to-head against Flagship frozen-Omni Stage 3 v4 (`runs/isoformer/stage3-v4-omni-v4-flash-r25`, `9,576` steps, `85 min`, same sealed `Omni V4` init + `v4-counted-donor-plan` + `fit-r25` Flash sidecar) AND Stage 3 v3 (`stage3-v3-v2clean-rag`):
1. **Hard Gauge / Perm Gate (`np500/table_perm`, true permuted `kin2.parquet`):**
   - `L_gen` + S2 donor-centred `truth_gauge=0.25` holds `perm_mrr25 <= 0.105` (strictly `<= 0.11`, reversing `iso-unfreeze`'s `.1172` and Stage 3 v3's `.1208`!) with `median_rho_r_iso <= 0.10`.
2. **Primary Ranking & C3 Calibration (1-epoch `<= 15 min` E2E vs 2-epoch `85 min` frozen-Omni v4):**
   - `NP500-K128` (`0` `same_key`, `N=500`): **`>= .650+`** (`>= +.020` over v4 and `>= +.034` over v3 `.6160`), with post-hoc 1-param `mc_w4` headroom `<= +.0025`.
   - `W1 donor-key-disjoint (n=1,713)`: **`>= +.045` over v3** and **`>= +.020` over v4**.
   - `W1 strict pure-analog (same_key=False)`: `np/C2 >= .280+`, `pub/C2 >= .375+`, `e180/C2 >= .665+`.
   - `W1 strict ALL (copy-qualified N=2,735)`: **`>= .475+`**.
   - `H1-K128` (`0` `same_key`): **`>= .195+`** (improving heavy/minor NPs instead of regressing `-0.022` like frozen-mark V5!).
   - `W1 C3 p_abs AUROC`: **`>= .740+`**.
3. **No-RAG Spectral-Only Gain:**
   - Even with library masked (`no-RAG`), `IsoFormer-E2E` beats frozen-Omni Stage 3 v4 `no-RAG` by **`>= +.018` on `NP500-K128`** and **`>= +.020` on `W1 donor-disjoint`**, proving end-to-end `L_gen` + `frag_atom_mask` + `IntensityPhysics` improves genuine spectrum->structure physics!
4. **Falsifiers:**
   - If `perm_mrr25 > 0.11` or `H1` regresses `> 0.005` vs v4, diagnose whether `backbone_lr_scale=0.25` was too aggressive vs `gen_loss_weight=0.15` (compare `ll_weighted`-only MRR & `perm` before/after E2E unfreezing!).
   - If 15-step profile shows `frag_atom_mask` FlexAttention backward adds `> 20 ms/step` atomic contention on `frag_in_bias`/`frag_loss_bias`, replace the 8 scalars with a fixed multi-head physics basis (`out_proj` learns head mixing with zero `score_mod` backward!).

### 2026-11-25 · Measured 15-Step Profile (`mlq 26236`, commit `6fd04524`) & Fast `<= 14 min` Run Registration

- **Measured Profile (`mlq 26236`, `exit 0`, 151 s wall including cold compile):**
  - **All end-to-end gradient groups live and healthy (`zero: 0`):** `backbone=6.63`, `mol_gnn=3.33`, `emission=0.32`, `kinetic=3.68`; finite `s2_ce` (`1.77 -> 1.14`), `s3_ce` (`2.40 -> 0.89`), `abs_bce` (`0.67`).
  - **Resource peaks (EVEN LEANER than frozen-Omni Stage 3 v4 `13.3 GiB`!):** **`peak_vram = 11.46 GiB alloc / 12.6 GiB total`**, **`anon peak = 4.4 GiB`** (`peak resident 4.7 GiB`), zero edge overflow!
  - **Step timing:** S3-only odd step `214.5 ms`, S2+S3 even step `466–510 ms` -> `~350 ms/step` warm mean under `--s2-every 2` (median `425.2 ms` across steps 5–14).
- **Fast `<= 14 min` Production Fit (`runs/isoformer/e2e-v1-omni-v4-fast1e`, `2,400` steps):**
  - Sized strictly to the `<= 15 min` iteration budget (`2,400 * 0.35s = ~14.0 min` warm wall in ONE GPU job, `--time-limit 18m`), declaring `--memory-max 6.0G --vram 13.5 --cpus 4` from measured peaks (`4.4 GiB` anon, `12.6 GiB` VRAM).
  - Chained immediately to full 4-panel + no-RAG + true `table_perm` evaluations (`score.sh` + `read.py`).

# Clean-Sheet Red-Team Audit: Breaking Out of the .50–.62 Basin Toward 0.85–0.95 MRR

Date: 2026-11-25 (independent read-only red-team audit `a69b7ae1`). Every claim is grounded in source code and signed experiment receipts on `main`.

---

## 1. Top 5 Local-Minimum Traps Holding Us in the .50–.62 Basin

### Trap 1: Frozen 7M-Param Backbone + Patchwork-Residual Trap (93% Gradient Starvation + 90% Data Thrown Away)
- **Tiny frozen physics trunk:** `IsoFormer` Stage 3 sits on top of a **frozen 7,019,756-parameter** `Omni` model (`d_model=256, 6L` Graphormer, `d=128, 2L` Query, `d=64` Readout; `docs/experiments/2026-11-25_omni-np_v4-two-stage.md`). Training Omni V4 MLE took only **14.5 minutes** at **4.57 GiB VRAM** — using **14% of a 32 GB RTX 5090** for our core physics engine.
- **92.6–93.7% in-sample gradient starvation (`src/casmi/isoformer/model.py`):** Because `score = ll_weighted + r_iso` adds a trainable residual onto a frozen backbone that already hits **92.6–93.7% Top-1 in-sample**, `dL/dr_iso = p - y ≈ 0` on >92% of training bags. Patching with un-centred single-query `s3_r_only` taught a sparse NP-likeness prior (`perm = .1208 > .11`); unfreezing top GNN layers without joint NLL crashed NP500 by `-.0222` (`perm = .1172`).
- **90% of clean labeled molecules thrown away:** Stage 3 trains for 2 epochs (`9,576` updates) on `19,054` bags (`lists-s3-strict`), while the copy-closed V4 corpus already has **`240,400` owners (`208,386` multi-formula keys, `186,414` at K64) and `1,601,698` acquisitions** (`docs/experiments/2026-11-25_foundations_stage3-bag-capacity.md`). Our flagship ranker sees **<10% of our molecules and ~1.5% of our spectra**.

### Trap 2: Broken MS2 Emission Physics (`PEAK_POWER=0.5`, Missing-Peak Blindness, Formula-Collapsed Linear Kinetics, `MAX_K=3` Cliff)
- **`PEAK_POWER = 0.5` (`src/casmi/omni/contracts.py:89`, `src/casmi/forward/likelihood.py:104`):** Compresses 100:1 base-peak-to-noise ratio to 10:1. A spectrum with 100 tiny 0.5% noise peaks allocates `100 * sqrt(0.005) = 7.07` weight vs `1.0` for the base peak — **88% of `spec_ll` is wasted on minor/noise peaks**, even though 98% of the near-isomer deficit is relative intensity of shared peaks (`docs/ideas.md`).
- **No explicit false-positive (missing-intense-peak) veto & flat noise floor (`src/casmi/forward/likelihood.py:98-105`):** `spec_ll` sums only over observed peaks `p`. Predicting a 30%-share labile cleavage that is absent from the measured spectrum barely perturbs the softmax denominator (`~0.35` nats), instead of firing a structural veto.
- **Formula-collapsed rank-2 Arrhenius kinetics (`src/casmi/omni/structure.py:60-115`):** `RowHead` pools all topological cleavage subgraphs of the same formula into ONE vector **before seeing the spectrum or CE**, preventing condition-dependent pathway switching across CEs/adducts.
- **Hard `MAX_K=3` / `MAX_FRAGMENTS=8192` cliff + narrow `ITEMS=42` (`molstore.py:49-50,205`):** Heavy NPs (`>=550–650 Da`) overflow 8,192 3-cut fragments and silently drop to 2 cuts; `ITEMS=42` models only `H in [-3..+3]` and `0..2 H2O` (zero CO, CO2, NH3, CH3OH, hexose/pentose, retro-Diels-Alder). Result: `omni_ll` collapses from `.3145` (300–450 Da) to `.1203` on `>=650 Da` (`docs/experiments/2026-11-24_gemini_scorer-failure-2-25-anatomy.md`).
- **Multi-scan linear averaging hides veto scans:** `IsoFormer` truncates bags to `P_max=160` / `S_max=12` and averages `ll_avg` linearly. On multi-scan NP500 misses, `spec_min` beats the blocker **41.1% vs 24.0%** for `spec_mean`.

### Trap 3: Why `fwd_readout` (2-Layer MLP) Beats Stage 3 v3 on Disjoint W1 (`+.0407` Standalone / `+.0440` Fused / `+.0854` Enveda C2)
Grounded in `docs/experiments/2026-11-25_w1-autopsy_forward-complement.md`:
1. **Per-fragment nonlinear FiLM BEFORE formula LSE (`src/casmi/forward/model.py:707-717`):** `ForwardModel` FiLM-modulates every individual fragment slot (`~638/mol`) with full spectrum condition `(gamma, beta)` and runs a 2-layer nonlinear MLP *before* `scatter_lse` across same-formula fragments.
2. **Untruncated full-shortlist peak competition (`src/casmi/forward/readout.py:47-55,174-185`):** Computes exact per-peak `best = max_{ALL c} density(c,p)` and `reach` across **100% of window candidates (400–1,000+)** and **100% of peaks across all scans**, whereas `IsoFormer` truncates to `P_max=160` and `K_ctx=32` chosen by frozen Omni LL (and `backbone.py` discards Omni's native `R`).
3. **Why Omni V4's `R` head lagged Kin2 by `-.087` on NP500:** `R` is detached (`readout_grad=False`), V4's stronger MLE parent crushed in-sample LL margins starving `blocker_readout` (`omni/objective.py:164`), `neutral_domain=True` blinded instrument physics, and heavy/minor donor dose dropped `17,712 -> 7,104`.

### Trap 4: Scalar-Tanimoto Analog Retrieval (`LibraryDonorReadout`) Blind to Edit Topology & Peak-Shift Localization (`+.112` W1 NP-Nonmember Gap)
Grounded in `docs/experiments/2026-11-25_w1-autopsy_slate-geometry.md` & `src/casmi/isoformer/library.py`:
- 9 retrieval/route features (`guided_routes, guided_sim, n_routes, ...`) add **`+.0708` overall and `+.1121` on W1 NP nonmembers** (standalone `.4828`), while neighbor analogs (`anb_mk`) add `+.0190` / `+.0731` (standalone `.4237`).
- `LibraryDonorReadout` reduces candidate–donor chemistry to **one scalar Morgan `tanimoto` + 16-dim `delta_elements`**:
  1. **Zero graph/MCS/edit-distance topology:** No exact 1-edit reachability (`n_routes` from open spectral analogs matching `precursor_delta`) or MCS core overlap.
  2. **Zero differentiable ModiFinder (peak-shift-to-atom binding):** Unshifted peaks must map to candidate fragments **inside `MCS_CORE(cand, donor)`**, while peaks shifted by `DeltaM` must map to candidate fragments **overlapping `MODIFIED(cand, donor)`**.
  3. **C1 exact-reference truncation (`R_peak=4`):** Leaves exact-library-only at `.6396` C1 vs V3 R4 `.5165`.

### Trap 5: Single-Formula + Static-Shortlist Decomposition & Orthogonal-Modality Silos
- **Shortlist oracle ceiling:** `.9460` NP500, `.7389` W1, `.6234` H1; ~30–43% of novel hidden truths are in no database.
- **Single-formula suicide on C3 (`docs/c3-formula-inference.md`):** 309/399 (77.4%) of blind `clean-z` misses come from the 10 ppm guarded formula index, while native 10 ppm covers `92.6% z_np / 92.7% z_other` (median 36 formulas) and bounded 30 ppm open decomposition covers `99.0% / 97.0%`.
- **Unabsorbed orthogonal inverse signal:** `S1-P xe_con` has only `.146` Spearman correlation with `Omni r_cell`, rescues `61.2%` of Kin2's 2–25 misses, and lifts NP500 by `+.0364` (`+.0603` on `tan>=0.8`).

---

## 2. Clean-Sheet 4-Engine Architecture (1× RTX 5090 32 GB, 1.60M Open Scans, ZERO Third-Party Weights)

1. **Engine A — Scaled 4-Fold OOF Bilateral MS/MS Physics Engine (`Forward-v3` / `Omni V5`, 35–50M params on ALL 1.60M Scans):**
   - `d=384–512`, 8–10L Graphormer with richer bond/charge/strain physics, trained in **4 molecule-disjoint folds** (~20–30 GPU-min/fold = ~1.5–2 GPU-h total) so ALL `~200k` training molecules get **100% OOF** predicted spectra, densities, and vetoes (permanently curing 93% gradient starvation!).
   - Fix all 4 physics defects: (i) multi-scale intensity loss (`I^0.5 + I^1.0` / Huber log-intensity + cosine/entropy) + **explicit missing-intense-peak FP veto** + cross-CE ratio consistency; (ii) **per-fragment nonlinear CE FiLM BEFORE formula LSE**; (iii) chemically prioritized heavy-NP cleavage + expanded neutral losses (`CO, CO2, NH3, CH3OH, CH2CO, C2H4, HCOOH, hexose, pentose, deoxyhexose, SO3`); (iv) physics-only instrument calibration with domain dropout.
2. **Engine B — Self-Trained 25M Open-Data Dense Spectral Retriever + `DiffSpecNet` (`N^2` Library Pairs):**
   - Train a 25M-param Multi-CE Mass-RoPE Peak-Transformer on ALL 1.60M open scans (~2 GPU-h) for continuous MCES/Tanimoto metric learning **+ multi-task 8,192-bit Substructure/FP log-odds** (absorbing `S1-P`'s `+.0364 / +.0603` signal natively, zero third-party weights).
   - Compute fast **MCS core vs modified atom masks**, exact open-analog **1-edit reachability (`n_routes`)**, and **Differentiable ModiFinder peak-shift-to-atom binding** (`unshifted <-> MCS_CORE`, `shifted <-> MODIFIED`) over `R=16–32` learned analogs + full multi-scan C1 exact comparator.
3. **Engine C — Full-Context "ComplexFormer" Verifier (`~200k` Multi-Formula Bags + Untruncated Full-Window Competition):**
   - Exact `O(C*P)` full-window competition pass (`best(p)`, `second_best(p)`, `reach(p)`, `missing_peak_veto(c)`, `spec_min`) across **100% of window candidates & peaks**, feeding into top-K (`K=64–128`) Pairformer/Axial verifier with **fragment-membership-seeded `(atom, peak)` attention** + OOF Engine A densities + Engine B `DiffSpecNet` + Substructure/FP log-odds, trained on all `~200k` clean multi-formula + ABSENT bags (`s3_r_only_weight=0`).
4. **Engine D — Multi-Formula Posterior + `DiffSpecNet` Site-Guided C3 Synthesis + Expected-MRR@25 Portfolio:**
   - Top-5–8 calibrated formula posterior (`docs/c3-formula-inference.md`, `>=88%` Recall@5 on `z_np`/`z_other`) + per-atom edit-site prediction on top-16 analogs (trained on millions of `N^2` library pairs!) driving exact-delta 1/2-edit beam search + expected-MRR@25 portfolio selection over a tiny calibrated Bayesian prior.

---

## 3. Ranked Next Leaps & Kill Criteria

| Rank | Leap | Expected MRR Upside | Gate / Kill Criterion |
|---:|---|---|---|
| **1** | 4-Fold OOF Scaled Physics Engine (35–50M) + 200k-Bag Training | **+.06 to +.12** (NP500, W1 disjoint, H1) | `perm <= .105` with `s3_r_only=0`; kill if `< +.04` NP500 or `< +.05` disjoint W1 vs Stage 3 v3. |
| **2** | `DiffSpecNet` (`N^2` MCS + ModiFinder Peak-Shift-to-Atom + 25M Open Retriever) | **+.08 to +.15** (W1 pure-analog / NP nonmember); **+.04 to +.07** (NP500) | Kill if `< +.04` disjoint W1 or `< +.06` NP nonmembers vs R25 Flash `LibraryDonorReadout`. |
| **3** | Bilateral Intensity + Missing-Peak Veto + Per-Fragment FiLM + Heavy-NP Cleavage + Full-Window Competition | **+.05 to +.10** (`tan>=0.8`, `>=550 Da`, Enveda C2) | Kill if `< +.03` NP500 `tan>=0.8` or `< +.05` on `>=650 Da`. |
| **4** | Multi-Formula Posterior + Site-Guided C3 Edit Synthesis | **+.08 to +.15** (C3 / `clean_z` / LB) | Formula Recall@5 `>= 88%` on `z_np`/`z_other`; kill if `< +.05` C3 MRR gain. |
| **5** | Unified 8,192-bit Substructure/FP Log-Odds + Fragment-Masked Atom-Peak ComplexFormer | **+.04 to +.07** (NP500, `tan>=0.8`, `<=22` & `>=650 Da`) | Must capture `>= 80%` of external `S1-P xe` gain; kill if external `S1-P` still adds `> +.015`. |

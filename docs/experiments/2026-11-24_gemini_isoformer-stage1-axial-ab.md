---
date: 2026-11-24
line: gemini
arm: isoformer-stage1-axial-ab
status: running
result: unknown
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, shortcut-leakage
code: src/casmi/isoformer/, tests/test_isoformer.py
runs: runs/isoformer/stage1-1a, runs/isoformer/stage1-1b
scratch: data/tmp/gemini_20261124/stage1/
---

## 2026-11-24: isoformer-stage1-axial-ab (gemini)

### Question

Can a unified multi-scan, dual-grounded (fragment-kinetics + full-graph Peak->Atom) Axial Comparative Cross-Encoder (`IsoFormer`) replacing `omni`'s `Q` and `R` over a frozen `series-guard-v2`-clean `omni-kin2` structure/emission backbone substantially beat `omni-kin2` (`.6002` MRR@25 on `np500`, `.4419` at `tan>=0.8`) standalone on held-out natural products with low structure-prior leakage (`rho(right, perm) < .25`), lift heavy NPs (`>=650 Da`), and improve W1 dev fusion (`e-m1:mk@300+2q` and `e-m1-noprov`)? Specifically, how much comes from (Arm 1A) multi-scan peak-RoPE + dual atom/fragment binding + post-binding peak self-attention vs (Arm 1B) adding candidate-axis comparative axial attention over the hard rival context (`K_ctx=32`)?

### Motivation & Prior Evidence

Built directly on `docs/experiments/2026-11-24_gemini_scorer-failure-2-25-anatomy.md`:
- `r2-25` is 77.5% of the listed dev gap (`e-m1:mk@300+2q`); 96.5% same-formula, median blocker Tanimoto 0.586.
- Not an information wall: on `np500` `kin2`'s 209 `r2-25` misses, zero-prior `s1p_xe_con` beats `kin2`'s rank-1 blocker on 61.2%, and >=1 of `{k2_ll, s1p_xe_con, w0_pmi}` wins on 86.6% (71.4% at `tan>=0.8`).
- Heavy-NP collapse (`>=650 Da`): `omni_ll` drops `.314 -> .120`, while atom-graph cross-attention (`s1p_xe`) doubles `omni_ll` at `.248`.
- Multi-scan veto dilution: on `kin2`'s multiscan `r2-25` misses, `spec_min` beats blocker 41.1% vs `spec_mean` 24.0%.
- Architectural gaps in `omni`: `Q` has no cross-scan peak-to-peak attention (no breakdown curves); `R` has no post-binding peak self-attention, no atom-graph view, no candidate-axis comparative attention (`r_list` off).

### Design (incorporating Stage 1 red-team fixes)

1. **Frozen clean backbone (`runs/omni/ladder/omni-kin2/ema_2822.pt`, `exclude=series-guard-v2`):**
   - Single-pass extraction (no double Graphormer call): `[glob, atom_h]` (`d=256`, dynamic `A_batch <= 112` so W1 `max=98` never truncates), `row_state` (`d=128`), exact `spec_ll` per `(candidate, scan)`, `EdgeTable`, `q.gate`.
2. **Trainable `O(M)` Graph Adapter (1 Transformer block, `d=256, H=8`, zero-init residual, reusing `pair_code` bias):**
   - Runs once per distinct batch molecule (`O(M)`), adapting frozen `<=3`-cut Graphormer states `[glob, atom_h]` for multi-cut / rearrangement Peak->Atom matching.
3. **Multi-Scan Peak Trunk `Q_bag` (3 layers, `d=192, H=6`, physics-only — NO library, NO domain token):**
   - Packs up to `P_max=256` peaks stratified across up to `S_max=12` diverse scans per query + explicit per-scan summary tokens.
   - Float64 phase-table Mass-Difference RoPE (`casmi.omni.query`) + `NaN`-safe pairwise scan-relation bias `(same_scan, same_adduct, same_polarity, delta_CE, |delta_CE|, both_known)` via `flex_attention` `score_mod`.
   - Candidate-independent outputs: `q_peak (B_q, P, d)`, per-scan weights `rho_scan = softmax_s(logit_s)` scaled by saturating `eff_n(S) = S / (1 + S / 8.0)` (so `np500`'s `S=19..106` scans do not drown `r_iso`), and bounded `w_ll(q) = 2.0 * sigmoid(raw)` (init 1.0).
4. **Dual-Grounded `(B_q, K, P, d)` Cell Binding:**
   - **Stream A:** Exact fragment-kinetics edge reduction (`responsibilities` + edge MLP + `segment_pool`) + peak scalars (`explained, L_p, log1p(n_edges), gate, logsigmoid(+-gate), log_w`). **No raw `spec_ll` inside `r_iso`** (preserves exact donor-centring gauge invariance).
   - **Stream B:** Peak->Atom cross-attention from `q_peak` to molecule `[glob, atom_h]` via `flex_attention(..., return_lse=True)` (zero `(B_q, K, H, P, A)` materialization) + size-normalized `atom_lse - log(n_atoms + 1)` as unnormalized full-graph match energy.
5. **Axial Comparative Stack (`L_ax=3`, `d=192, H=6`, `FFN=2d`, zero-init residual):**
   - **Arm 1A (Control):** Peak-axis self-attention (Mass-Diff RoPE + scan bias) + FFN only (`O(K)` candidate-independent).
   - **Arm 1B (Treatment):** Same + Candidate-axis comparative self-attention at every peak `p` attending over the **unit-shared hard context `K_ctx=32`** (top-32 by unit-max frozen `omni-kin2` per-scan `ll`, identical across all `m` members of unit `u` -> exact donor-centring cancellation, zero label leak, exact train/eval distribution match, and 100% immune to easy tail decoys!), plus `K_ctx`-relative peak competition scalars (`reach_ctx`, `L_p - max_ctx L_p`) and 1 post-pool candidate-axis self-attention block.
6. **Readout & Score (fp32):**
   - Multi-head peak attention pool + per-scan soft-min/mean/max summary over Stream A+B embeddings (veto-scan detector) -> zero-init `r_iso(q, k)`.
   - `score(q, k) = w_ll(q) * eff_n(S_q) * sum_s(rho_scan(q, s) * spec_ll(q, k, s)) + r_iso(q, k)`.
7. **Data, Splits & Loss (100% leak-safe):**
   - `data/e2s/kmine2` + `lists_r0.parquet` + `edges_m2.npz`, loaded via `ktrain.Groups.load(..., exclude=exclusion(("series-guard-v2",)))` (drops held mols, 622 non-held reference scans, 58 drawn copies, and S2). Zero overlap verified against `held_out_keys(data/splits)` and `np500` truths.
   - 500 disjoint formula groups held out from `kmine2` as internal validation (filtered out of `lists_r0` before `Lists.mined`). `solos=False`, `U <= 2` units/step with grad-accum 2 (effective `U=4` units/step).
   - Loss: `omni`'s donor-centred candidate CE (with `q_logw` and exact `Scores.w = w_ll * eff_n`) + double-difference query CE (`weight=1.0`) + column-variance-weighted `offdiag_gauge(r_iso)` (`n_off(c)/k` weight, `gauge_share=0.01 * L0` auto-sized at step 0).
   - Note on scope: `omni-kin2` + `kmine2` (`series-guard-v2`) is clean for `W1` dev and `np500` (`series-guard-v2`), NOT for `wfsr-tuebingen-v2` / Zenodo confirmation (Stage 3 retrain on `CLEAN_SERIES` required for confirmation). `lists_r0` was mined by `omni-m1` and contains 3,058 non-truth `np500` DB rivals; we explicitly audit `mean(r_iso)` on seen vs unseen `np500` DB rivals on `table` and `table_perm`.

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Per micro-batch (`U <= 2` units -> `B_q <= 12` queries, `K <= 64` cands, `P <= 256` peaks, `A <= 48` median/64 p99, `d=192`):
  - Frozen `omni-kin2` forward (`M <= 128` mols, ~2,000 instances): ~6–10 ms, ~0.8 GiB.
  - Graph Adapter (`O(M)`): ~1 ms.
  - Axial stack (`3` layers, `flex_attention` fused, `FFN=2d`): forward ~250 GFLOPs, fwd+bwd ~750 GFLOPs -> analytic minimum on RTX 5090 (~200 TFLOPs bf16) ~4 ms; with kernel launch/gather overhead target **<= 25–40 ms/micro-batch** (~50–80 ms/opt step).
  - Clean `kmine2` train units: ~18,119 units -> ~9,060 micro-batches (~4,530 opt steps) per epoch -> **~4–6 min/epoch**; 2 epochs = **~10–14 min/arm** (well under 30 min cap).
  - Analytic activation memory: `(12, 64, 256, 192)` bf16 = 75 MB; 3 layers + grad checkpointing if needed -> target **<= 6–9 GiB VRAM**, **<= 6 GiB host RAM** (profiled on real batches before submitting full runs).

### Pre-Registered Predictions & Falsifiers

1. **Primary standalone gate (`np500` DB, n=500, strict `metric_key`):**
   - Baseline `omni-kin2`: MRR@25 `.6002`, Top-1 `.4860`, `tan>=0.8` MRR `.4419` / Top-1 `.2292`, `rho(right, perm) ~ .25`.
   - **Arm 1A prediction:** beats `omni-kin2` by `+0.015 to +0.030` MRR@25 (`.615–.630`) overall and `+0.025 to +0.045` on heavy NPs (`heavy >= 40`) via dual Peak->Atom + post-binding peak self-attention + scan reweighting.
   - **Arm 1B prediction:** beats Arm 1A by `+0.015 to +0.030` MRR@25 on `np500` (reaching **`.630–.655`**, `>= +.030` over `omni-kin2`), with the largest gain on close isomers **`tan>=0.8` (`>= +.040`, `.482+`)**, and remains stable (`|delta MRR| < 0.005`) when switching Top-64 -> Top-128 or adding 64 random tail decoys.
2. **Zero-prior & zero-leak gates (`np500/table_perm`):**
   - `rho(right, perm) < 0.25`, `spectrum_info >= 3.2` nats, and `|mean(r_iso_seen) - mean(r_iso_unseen)| < 0.05 SD` on the 3,058 `lists_r0`-seen vs unseen `np500` DB rivals.
3. **W1 dev standalone & fusion gate (`data/e2s/omni/w1` + `lab.py`):**
   - Standalone `>=650 Da` MRR@25 lifts by `>= +.040` over `omni-kin2` (`.190 -> .230+`).
   - Added to W1 ranker (`e-m1:mk@300+2q` and `e-m1-noprov@300`): lifts `boardw` by `>= +.010` on `e-m1:mk@300+2q` and `>= +.030` on `e-m1-noprov@300`.
4. **Falsifiers / pivot rules:**
   - If Arm 1B does NOT beat Arm 1A by `>= +.008` on `np500` (or fails the Top-64+64-random decoy stability check), candidate-axis attention in this form is falsified -> diagnose why before Stage 2.
   - If Arm 1A does NOT lift `>=650 Da` over `omni-kin2` by `>= +.020`, frozen `omni-kin2` `atom_h` + 1L adapter is insufficient -> Stage 2 immediately unfreezes `S` and adds formula-shared subformula/neutral-loss peak annotations.

### 2026-11-24 Profiling & Baseline Calibration Updates (Pre-Run)

- **GPU profiling & optimization (`mlq 24707` -> `mlq 24738`):**
  - Initial profile (`24707`, comparative=1, `P_max=256`, `grad_checkpoint=True`, 3.54M params): `median_step_ms = 641.9 ms` (`bb=41.7 ms`, `iso=595.7 ms`), allocated VRAM `11.88 GiB` (nvidia-smi `15.4 GiB`), anon host RAM `4.5 GiB`.
  - Root causes fixed: (1) Stream A evaluated a `d=192` MLP on all 2.6M padded edges (~6 GiB VRAM waste) -> sliced to `E_real` at `d_edge=64`; (2) `AxialLayer`'s `flex_attention` backward performed 38,400-way atomic adds into `scan_bias` -> detached `scan_bias` inside `AxialLayer` (`scan_pair_mlp` trains via `Q_bag`).
  - Re-profile (`24738`): `median_step_ms = 274.2 ms` (`bb=43.4 ms`, `fwd=55.9 ms`, `bwd=174.2 ms`), allocated VRAM `7.21 GiB` (nvidia-smi `13.2 GiB`, ~6 GiB allocator fragmentation), anon host RAM `4.3 GiB`.
  - Further pre-run optimizations applied for Stage 1 A/B: (3) bit-exact active-query compaction (`~1.5x` fewer dead query slots), (4) `P_max=160` training cap (with `eval` supporting `192–256`), (5) `use_expandable_segments()` (slashes fragmentation), (6) `grad_checkpoint=False` (saves ~35 ms/step recompute), and (7) pre-packed 2-epoch plan cache (`data/tmp/gemini_20261124/stage1/plan_e2_u2.pt`, built via `cpujob 24718` in 23 s, 2.70 GB anon; `val=294`, `ep0=10,416`, `ep1=10,412` micro-batches) guaranteeing 100% identical batches between Arm 1A and Arm 1B.
  - Stage 1 A/B runs 1.0 unit epoch (`10,416` micro-batches = `5,208` opt steps, matching `omni`'s 1-unit-epoch horizon) with `--stop-after-sec 1500` (25 min clean cutoff under 28 min mlq limit), `--memory-max 6.5G --vram 11 --cpus 4`.
- **`omni-kin2` baseline calibration on `np500` (`mlq 24741`, `data/tmp/gemini_20261124/stage1/kin2_baseline_report.json`):**
  - Overall MRR@25 `.6002` (Top-1 `.4860`), `tan>=0.8` `.4419` (Top-1 `.2292`), `scans_2_4` `.6459` -> `scans_5p` `.5698` (`-.0761` drop).
  - Cross-list 2-fold OOF calibration: `oof_tau=1.038`, `top1_ece=.0500`, `top1_brier=.1512`, `top1_conf_auroc=.8602`, `cov@p>=0.5=.440 @ .794 acc`, `cov@p>=0.7=.323 @ .888 acc`, `cov@p>=0.9=.238 @ .949 acc`.
  - `perm_control`: `perm_mrr25=.0902`, `median_rho=.1278`, `mean_info_nats_tau1=4.250`. `seen_rival_audit`: `n_seen=3,058`, `diff_in_sd=+0.0509`.


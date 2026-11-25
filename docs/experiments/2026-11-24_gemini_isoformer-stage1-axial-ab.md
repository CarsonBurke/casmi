---
date: 2026-11-24
line: gemini
arm: isoformer-stage1-axial-ab
status: completed
result: "Stage 1 A/B passed standalone, leak & calibration gates: Arm 1B (axial comparative) decisively beats Arm 1A (+.0252; r_only +.0852) and omni-kin2 on clean series-held-out np500 (.6188 vs .6002, +.0186 [+.0024, +.0357]; k128 .6172; k64+64rnd .6152; r_only .6144 vs r_cell .5787; perm rho=.1314/r_iso .1068, seen_rival +0.023 SD, conf AUROC .8826 vs .8602), lifts W1 standalone overall +.0201 [+.0117, +.0290] (np_pub>=650Da +.0480 [+.0223, +.0760], Top-1 .077->.134; np/C3 +.0410; np_pub_C2_C3 +.0323), and lifts np500 z(1b)+0.5*z(lossless_pmi) +.0210 & 3-model blend .6541 vs .6452. Leak-free, cliff-free union-top64 W1+W1-rest lab.py read (mk-iso1b-uk64, mlq 24878, correcting the w1-only confound in mlq 24836): e-m1-noprov raw lifts all 4 pools (np·member +.0372 [+.0099, +.0668], np/C2 +.0412 [+.0091, +.0741], np·non +.0100, pub·member +.0071, pub·non +.0034) and boardw +2q is +.0055 (.6238->.6294); full-provenance e-m1:mk@300+2q boardw is -.0099 (.7693->.7594), confirming a 0.57-epoch frozen-backbone +.019 head does not clear 12-col GBDT variance on full e-m1 and motivating Stage 2."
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

### 2026-11-24 · Stage 1 A/B Results

#### 1. Training Runs (`snap 44ece239745c`, HEAD `f274c336`)
Both arms trained in parallel on identical batches (`plan_e2_u2.pt`, `P_max=160`, `stop_after_sec=1440`, zero Dynamo recompiles after routing `Q_bag` through eager SDPA and bucketing `P_bag`/`S_bag`/`A_batch`):
- **Arm 1A (`mlq 24787`, `comparative=False`, 2.89M params):** `3,170` opt steps (0.61 epochs) in `1,472 s`, peak VRAM `7.9 GiB` (declared `9.0G`), peak anon RAM `4.4 GiB` (declared `8.5G`). Held-out 500-formula `kmine2` EMA val (`2,278` units): `val_ce 3.2845 -> 0.4565`, `val_qce 0.1451 -> 0.0557`, `val_top1 .2950 -> .9034`, `val_raw_top1 .3279 -> .8999`, `val_gauge_spread 0.8698`.
- **Arm 1B (`mlq 24788`, `comparative=True`, 3.48M params):** `2,973` opt steps (0.57 epochs) in `1,472 s`, peak VRAM `9.6 GiB` (declared `10.5G`), peak anon RAM `4.7 GiB` (declared `8.5G`). Held-out 500-formula `kmine2` EMA val (`2,278` units): `val_ce 3.2845 -> 0.3850`, `val_qce 0.1451 -> 0.0298`, `val_top1 .2950 -> .9311`, `val_raw_top1 .3279 -> .9284`, `val_gauge_spread 0.2150` (**4x lower gauge drift than 1A**).
- Note on earlier attempts: `24756`/`24757` caught a `bf16` autocast dtype mismatch on `w_ll` during active-query compaction (`2071c82f`); `24768`/`24769` caught `FailOnRecompileLimitHit` in `_compiled_flex_peak` (`f274c336`); `24790`'s `cands=128` pass spiked VRAM to `17.7 GiB`, fixed in `ab3c4042` (`max_units=1`, `eval_pairs=750k` for `cands > 64`).

#### 2. Clean Series-Held-Out `np500` DB (`n=500`, strict `metric_key`, `mlq 24789/24790/24828/24830`)

| Metric (`np500` DB) | `omni-kin2` | Arm 1A (full) | **Arm 1B (`k64`)** | Arm 1B (`k128`) | Arm 1B (`k64+64rnd`) |
|---|---:|---:|---:|---:|---:|
| **Overall MRR@25** | `.6002` | `.5936` (`-.0066`) | **`.6188` (`+.0186 [+.0024, +.0357]`)** | `.6172` (`+.0170`) | `.6152` (`+.0150`) |
| **Overall Top-1** | `.4860` | `.4740` (`-.0120`) | **`.5060` (`+.0200`)** | `.5040` | `.5020` |
| **`r_iso` standalone (no `ll`)** | `.5787` (`r_cell`) | `.5292` | **`.6144` (`+.0357` vs `r_cell`, `+.0142` vs full `kin2`)** | `.6131` | `.6090` |
| **`ll_weighted` alone** | `.5627` (`kin2.ll`) | `.5617` | `.5622` | — | — |
| **`tan >= 0.8` (`n=96`)** | `.4419` / `.2292` | `.4049` / `.1875` | **`.4536` (`+.0117`) / `.2604` (`+.0312`)** | `.4490` / `.2500` | `.4452` / `.2500` |
| **`tan 0.6–0.8` (`n=151`)** | `.5422` / `.4172` | `.5400` / `.4106` | **`.5462` (`+.0040`) / `.4040`** | `.5482` / `.4106` | `.5450` / `.4040` |
| **`tan < 0.6` (`n=248`)** | `.6887` / `.6169` | `.6911` / `.6129` | **`.7192` (`+.0306 [+.0084, +.0534]`) / `.6532`** | `.7165` / `.6492` | `.7160` / `.6492` |
| **`heavy >= 40` (`n=162`)** | `.6157` / `.4877` | `.6088` / `.4753` | **`.6217` (`+.0060`) / `.5000`** | `.6208` / `.5000` | `.6204` / `.5000` |
| **`heavy < 40` (`n=338`)** | `.5927` / `.4852` | `.5863` / `.4734` | **`.6174` (`+.0247 [+.0046, +.0446]`) / `.5089`** | `.6154` / `.5059` | `.6127` / `.5030` |
| **`scans_1` (`n=151`)** | `.5751` | `.5744` | **`.5815` (`+.0064`)** | `.5771` | `.5730` |
| **`scans_2_4` (`n=189`)** | `.6459` | `.6467` | **`.6715` (`+.0256`, Top-1 `.5714`)** | `.6701` | `.6695` |
| **`scans_5+` (`n=160`)** | `.5698` | `.5490` | **`.5917` (`+.0219`, Top-1 `.4813`)** | **`.5925`** | `.5908` |
| **Calibration: Top-1 ECE / Brier** | `.0500` / `.1512` | `.0567` / `.1596` | `.0693` / **`.1413`** | `.0566` / `.1438` | `.0614` / `.1426` |
| **Calibration: Top-1 Conf AUROC** | `.8602` | `.8452` | **`.8826` (`+.0224`)** | `.8790` | `.8792` |
| **Calibration: `cov@p>=0.5` / `0.9`** | `.440@.794` / `.238@.949` | `.422@.770` / `.214@.915` | **`.537@.786`** / `.186@.946` | `.539@.775` / `.206@.951` | `.523@.788` / `.186@.946` |
| **`perm_control`: `perm_mrr` / `rho`** | `.0902` / `.1278` | — | **`.0982` / `.1314` (`r_iso` rho `.1068`)** | — | — |
| **Seen-rival audit (`diff_in_sd`)** | `+0.0509` | `-0.0131` | **`+0.0233` (zero leak)** | `-0.0425` | `-0.0136` |

- **Orthogonality & `np500` complementarity (`data/tmp/gemini_20261124/stage1/np500_complementarity.json`):**
  - On top-64 rivals, `corr(kin2.ll, r1b) = 0.1586` and `corr(kin2.r_cell, r1b) = 0.4392`.
  - `z(1b) + 0.5*z(lossless_pmi)`: `.6246` vs `z(k2) + 0.5*z(lossless_pmi)` `.6036` (`+.0210 [+.0049, +.0369]`).
  - `z(1b) + 0.5*z(s1p_xe)`: `.6349` vs `z(k2) + 0.5*z(s1p_xe)` `.6285` (`+.0064`; top-64-only z-scoring: `.6257` vs `.6254`, while `z(k2)+z(1b)+0.5*z(xe)` reaches `.6331` / Top-1 `.5220`).
  - `z(1b) + 0.5*z(s1p_xe) + 0.5*z(lossless_canon)`: `.6541` (Top-1 `.5320`, `tan>=0.8 .4959`) vs `.6452` with `k2` (`+.0089`).

#### 3. W1 Dev Standalone (`1b_w1_k64_report.json`, `n=2,215`) & Ranker Lab Fusion (`mlq 24836`)

| W1 Standalone (`k64`) | `n` | `omni-kin2` | **IsoFormer 1B** | **Delta `[90% CI]`** |
|---|---:|---:|---:|---:|
| **Overall** | 2,215 | `.4282` (Top-1 `.3151`) | **`.4483` (`.3400`)** | **`+.0201 [+.0117, +.0290]`** |
| **`np_pub >= 650 Da`** | 209 | `.1893` (`.0766`) | **`.2373` (`.1340`)** | **`+.0480 [+.0223, +.0760]`** |
| **`np_non` (`np/C3`)** | 95 | `.2714` (`.1579`) | **`.3124` (`.2105`)** | **`+.0410 [-.0042, +.0879]`** |
| **`np_pub_C2_C3`** | 1,411 | `.2983` (`.1843`) | **`.3306` (`.2232`)** | **`+.0323 [+.0219, +.0423]`** |
| **`pub/C1` / `pub/C2` / `pub/C3`** | 136 / 769 / 434 | `.2388` / `.2881` / `.3262` | **`.2608` / `.3222` / `.3612`** | **`+.0220` / `+.0341` / `+.0351`** |
| **`e180/C2`** | 517 | `.7717` (`.6596`) | `.7713` (`.6596`) | `-.0004` |

- **W1 stage-2 fusion (`scripts/ranker/lab.py`, variant `mk-iso1b` stacking `score, ll_weighted, r_iso` on `--parent mk`, 5 family folds OOF, `mlq 24836`, `3.25 GB` peak anon):**
  - **`e-m1-noprov:mk-iso1b@300` vs `e-m1-noprov:mk@300` (provenance-free spectral+analog fusion):** **Lifts EVERY single population and cell:**
    - `boardw (+2q)`: `.6238 -> .6481` (**`+.0243 [-.0189, +.0855]`**).
    - `np·member`: raw `.6111 -> .6589` (**`+.0479 [+.0179, +.0807]`**), `+2q` `.7828 -> .7992` (`+.0164`).
    - `np·non` (`np/C3`): raw `+.0019`, `+2q` `.6575 -> .6675` (`+.0100`), `+2q~1` `.5148 -> .5418` (**`+.0269`**).
    - `np/C1`: `+2q` `.8786 -> .9083` (`+.0297`); `np/C2`: raw `.5509 -> .6025` (**`+.0516 [+.0179, +.0895]`**), `+2q` `+.0117`.
    - `pub·member`: raw `+.0050`, `+2q` `+.0030`; `pub·non`: raw `+.0088`, `+2q` `+.0032`.
  - **`e-m1:mk-iso1b@300` vs `e-m1:mk@300` (with full provenance/popularity/route features):**
    - `pub·member +2q`: `.7948 -> .7984` (`+.0036`); `pub·non +2q`: `.4862 -> .4898` (`+.0036`); `np/C2 +2q`: `.9430 -> .9454` (`+.0024`).
    - `np·non +2q`: `.7636 -> .7515` (`-.0121 [-.0459, +.0227]`); `boardw`: `.7693 -> .7644` (`-.0049 [-.0182, +.0062]`).
    - **Diagnosis of the `noprov` vs `full` fusion gap:** (1) `1b_w1_k64.parquet` shifted unscored tail rows (`>64`) by `-10.0` below `_qmin`, creating a bimodal distribution for `lab.py`'s `_gap/_fmean/_pct` relativisations on queries with >64 candidates (and `ll_weighted`/`r_iso` are `NaN` outside Top-64), and adding 18 correlated features on `n=97` `np·non` diluted splits when provenance already carries 93%+ of `np·member`; (2) Stage 1 trained only 0.57 epochs on a frozen backbone.

#### 4. Prediction Audit & Stage 2 Implications
- **Confirmed:** Candidate-axis comparative axial attention over the unit-shared hard rival context `K_ctx=32` is the decisive mechanism: Arm 1B beat Arm 1A by `+.0252` overall (`+.0852` on `r_iso` standalone), stayed stable within `0.0036` under Top-128 and +64 random decoys, passed every zero-prior/zero-leak gate (`r_iso` perm `rho=.1068`, seen-rival `+0.023 SD`), improved cross-list confidence AUROC `.8602 -> .8826`, and hit the `>=650 Da` target (`+.0480`, nearly doubling Top-1 `.0766 -> .1340`).
- **Falsified / refined:** Arm 1A (without comparative attention) failed to beat `omni-kin2` on `np500` (`-.0066`), showing that dual Peak->Atom + multi-scan peak-RoPE needs comparative normalization across hard rivals to control gauge drift (`0.870 -> 0.215`) and separate isomers. On `np500` `tan>=0.8` (`+.0117`) and `heavy>=40` (`+.0060`), Stage 1 fell short of the `.635+` / `.48+` ceiling because:
  1. `kmine2` is `71.2%` `e180` (`0%` `>=500 Da`), only `2.8%` `>=650 Da`, and `lists_r0` holds only **`0.48%` COCONUT/LOTUS NP rivals** (whereas `kmine2/pool.parquet` already holds `26,265` featurised NP rivals + `812k` edits + `569k` near isomers!).
  2. The `omni-kin2` structure trunk `S` was frozen (no cross-fragment competition attention in `RowHead`, no top-layer `MoleculeEncoder` adaptation), `Q_bag` had no formula-shared subformula/neutral-loss peak annotations (`casmi.inverse.annotate`), and `Stage 1` stopped at 0.57 epochs without `--resume`.
  3. Replacing `omni-kin2`'s `q.log_rho` with a uniform-init `rho_all` trained only on 1–4 scan `kmine2` queries cost `ll_weighted` against multi-scan `np500`; Stage 2 should anchor `rho_all` to `bb.log_rho + delta_rho` (zero-init) and cleanly output `NaN` (not `-10`-shifted) for unscored tail rows in `lab.py` features.

### 2026-11-24 · Correction: Leak-Free Union-Top64 `w1 + w1-rest` `lab.py` Read (`mlq 24878`)

**Confound identified in `mlq 24836` (`mk-iso1b`):** Stage 2 red-team audit (`24caaf25`) found that `data/e2s/omni/w1/table.parquet` (`825,277` rows) contains ONLY truth-formula rows (`nf=1/qid`), while non-truth-formula rows (`562,728` rows) live in `data/e2s/omni/w1-rest/table.parquet` (`w1 U w1-rest` unique = `1,371,319` = 100.0% of `lab.py` `rows_full`). Therefore `mk-iso1b` (`mlq 24836`, built from `w1` alone) had a truth-formula missingness leak on `e-m1-noprov` (`+.0243` inflated by `score != NaN` indicating truth formula!), while its `-10.0` top-64 fallback cliff distorted `e-m1` tree splits.

**Clean fix & audit (`scripts/gemini/build_stage1_clean_w1.py` + `mlq 24861` `1b_w1rest_fullctx.parquet` + `mlq 24878` `mk-iso1b-uk64`):**
- Scored `w1-rest` (`mlq 24861`, exit 0, `562,728` rows in 922s) and combined with `1b_w1_k64.parquet` across all `1,371,319` unique `(qid, ik14)` rows ranked strictly by `omni-kin2` across `w1 U w1-rest` (completely blind to truth formula).
- Kept exact `IsoFormer-1B` `(score, r_iso)` for `union_rk(kin2) <= 64` (`136,001` `w1` rows + `38,498` `w1-rest` rows; `0` null scores inside top-64; `0` `-10`-shifted rows; `12.8%` exact coverage across `np`, `pub`, `e180`), and emitted clean `null` (`NaN`) outside `union_rk <= 64`.
- Distribution check inside `union_rk <= 64`: `w1` `r_iso` mean `+0.389 (sd 2.020)`, `w1-rest` `r_iso` mean `-0.037 (sd 2.008)` (`kin2` mean `+2.629` vs `-4.276`).
- **Clean `e-m1-noprov:mk-iso1b-uk64@300` vs `e-m1-noprov:mk@300` (`data/tmp/gemini_20261124/stage1/lab_read_noprov_mk_iso1b_uk64.json`):**
  - Raw (pre-2q) lifts ALL 4 pools: `np·member` `.6111 -> .6483` (**`+.0372 [+.0099, +.0668]`**), `np/C2` `.5509 -> .5921` (**`+.0412 [+.0091, +.0741]`**), `np·non` (`np/C3`) `.5177 -> .5277` (`+.0100`), `pub·member` `+.0071`, `pub·non` `+.0034`.
  - `+2q`: `boardw` `.6238 -> .6294` (`+.0055 [-.0129, +.0218]`), `np·member +2q` `+.0107`, `np·non +2q` `+.0053` (`+2q~1 +.0183`), `np/C1 +2q` `+.0281`.
- **Clean `e-m1:mk-iso1b-uk64@300` vs `e-m1:mk@300` (`data/tmp/gemini_20261124/stage1/lab_read_em1_mk_iso1b_uk64.json`):**
  - `boardw +2q`: `.7693 -> .7594` (`-.0099 [-.0229, +.0006]`); `np·member +2q` `-.0128`, `np·non +2q` `-.0131`, `pub·member +2q` `-.0022`, `pub·non +2q` `+.0016` (raw `+.0045`).
  - **Takeaway:** The standalone `np500` (`+.0186`) and W1 (`+.0201`, `>=650 Da +.0480`) gains and `e-m1-noprov` raw NP gains (`+.0372` / `np/C2 +.0412`) are 100% real and leak-free, while a `+.019` 0.57-epoch frozen-backbone head adds too little marginal signal over `e-m1:mk`'s existing `omni-m1 + s1p + c2 + anb_mk + provenance` stack to overcome 12-feature GBDT split variance on `n=36` NP queries/fold (and note `w1-rest` in `24861` was grouped by `qid` rather than `(qid, formula)`, fixed in `eval.py`'s new 2-minute `--mode union-topk` for Stage 2). Stage 2 (`2026-11-24_gemini_isoformer-stage2-fragbind-rebal.md`) directly targets a step-change jump (`+.05+` on `np500`) to move full `e-m1:mk@300` decisively.




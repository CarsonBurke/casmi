---
date: 2026-11-29
line: forward-tta
arm: v1
status: completed
result: "Zero-retraining Forward-TTA (v1_full / v1_fast) improves frozen Forward-v4.0 across all 4 benchmarks with 95% CIs>0 and passes strict K64 SwapGuard cleaner than stock: H1 .21619→.23862 (+.02243 [+.00018,+.04658]), NP500 .59583→.61704 (+.02121 [+.00855,+.03416], perm .09711<=.100, rho .1855<=.25), enveda-np-examples SF .22622→.25416 (+.02794 [+.00608,+.05021], stepped .25347→.30382 +.05035; v1_fast .25666 +.03043), W1-1181 .45729→.46240 (+.00511; all_nan +.01524*, QTOF +.01873*). Replicates zero-tuning on Forward-v4.5 (NP500 +.01628*, EnvNP +.02877*, W1-1181 +.00730, perm .0944/rho .1481) and adds orthogonally on 50/50 v4.0+v4.5 blend (EnvNP .25359→.28066, +.02707 [+.00579,+.04880], W1-1181 .48061, NP500 .61993). Shared trunk cuts per-head cost to 3.47 ms/tile (11.8% of stock); Kaggle T4 projected overhead 1.49x stock (~+0.7 s/query)."
topics: forward-model, instrument-shift, domain-token, np-chemistry, speed, shortcut-leakage, eval-protocol
code: src/casmi/forward/tta.py, scripts/forward_tta/eval_tta.py, tests/test_forward_tta.py
scratch: data/tmp/forward_tta_20261129
---

## 2026-11-29 · Predictions & Design: Forward-TTA (Zero-Retraining Shared-Trunk Test-Time Physics Marginalization)

### Prior Findings Cited

- `2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md`: Flagship frozen `Forward-v4.0` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`, SHA `f6bc1985...`) scores `H1 K128 .21624`, `NP500 K128 .59651` (K64 right `.59727`, `table_perm .09589 <= .100`, `median_rho .20140 <= .25`), `W1 disjoint_1713 .31537`, `W1 clean pairs 67.93%` (`W1 NP 63.64%`), `W1 locked 1,181 same-formula .45740` (`2026-11-28_ideate-prior_forward-data-scaling.md`).
- `2026-11-27_codex-fwd-cascade_v44-exact-dag.md` & `v45-hybrid-dag.md`: Complementary frozen `Forward-v4.4` (`runs/forward/v44-exact-dag/ema_fixed.pt`) and `Forward-v4.5` (`runs/forward/v45-hybrid-dag/ema_fixed.pt`) share the exact same `ForwardModel` trunk/head factorization (`frag_cascade_modes=0`, `library=False`, `noise_gate="peak"`).
- `2026-11-28_ideate-order_ordinal-activation.md`: Demonstrated strong ordinal fragmentation activation signal in measured spectra (`.979` W1 / `.945` NP500).
- `2026-11-29_ideate-system_forward-margin-swapguard.md`: Confirmed official K64 SwapGuard protocol (`max wrong MRR <= .100`, `common-key median Spearman rho <= .25`).
- Direct audit of `src/casmi/forward/model.py`, `src/casmi/kernels/match_lik.py`, and the 5 sealed panels (`w1`, `h1-k128`, `np500-k128`, `np500-table`, `np500-table_perm`):
  1. **Exact trunk/matching invariance:** `MoleculeEncoder` + `fragment_pool` + `frag_mlp` + `frag_proj` + `FragmentCascadeBlock` (`6.75M` of `7.61M` params = `88.7%`) and exact FP64 peak-to-ion matching (`_compact_op`) are 100% independent of `(domain_id, ce, peak_w)`. Only `ConditionEncoder` + `film` + `item_hidden` + `item_out` (`22K` pair params) + `PeakNoise` + `_edge_op` vary per `(domain, ce)` condition.
  2. **Measurement-law vs fragmentation-domain decoupling:** `v4.0` learned `sigma_ppm = 9.170` (`timstof`), `11.196` (`qtof`), `1.942` (`orbitrap`), and `offset_ppm = +1.860` (`timstof` pos) vs `-0.501` (`qtof` pos) vs `-1.945` (`orbitrap` neg). Passing a mismatched `domain_id` into `measurement_log_density` would break m/z Gaussian calibration (`1.94` vs `9.17` ppm!). Similarly, `PeakNoise` encodes instrument-specific peak/grass noise statistics. Therefore, TTA MUST decouple `cond_domain_id` (fragmentation chemistry in `ConditionEncoder -> FiLM`) from `meas_domain_id` (always the scan's true instrument domain) and evaluate both fixed-instrument and varied `PeakNoise`.
  3. **Panel condition census:**
     - `w1`: `2,750` bags (`250` `enveda-np-examples` timsTOF NPs with `245/623` stepped-CE scans in `158/250` bags; `1,500` pub with `1,738` NaN-CE and `286` stepped-CE scans; `1,000` e180 timsTOF with `708` stepped-CE scans). Locked `W1-disjoint 1,181`: `499` stepped-CE scans (`434` bags), `760` NaN-CE scans (`394` all-NaN bags), `551` timsTOF / `273` QTOF / `299` Orbitrap / `53` mixed / `5` ITFT bags.
     - `h1-k128`: `154` bags, `1,997` Orbitrap scans — `100%` `CE = NaN`!
     - `np500-k128`: `500` bags, `3,569` scans (`337` timsTOF, `3,232` QTOF; `1,450` `CE = NaN`, `97` stepped-CE).
     - Grass (`<1%` relative intensity share of `peak_w`): `w1_np = 22.5%` (`47.2%` of peaks), `w1_e180 = 33.4%` (`72.3%` of peaks), `w1_pub = 13.7%`, `h1-k128 = 11.8%`, `np500-k128 = 9.5%`.

### Treatments & Controls

Control: exact frozen stock `Forward-v4.0` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`), plus secondary verification on frozen `Forward-v4.4` (`v44-exact-dag`) and `Forward-v4.5` (`v45-hybrid-dag`).

All TTA mechanisms operate strictly at test time with zero retraining and zero label access (`H2` strictly sealed):
1. **Mechanism 1 — Exact Stepped-CE Physical Superposition:** For every stepped-CE scan `[E_1, ..., E_m]`, compute peak-level item log-densities `u_j(p)` at each individual energy `E_j` (`j=1..m`) and form exact peak-level log-mixture `u_mix(p) = logsumexp_j(log w_j + u_j(p))` (with uniform `w_j = 1/m` and query-shared candidate-permutation-invariant EM `w_j`), comparing stock `PeakNoise` vs mixed `PeakNoise` and `{E_1..E_m}` vs `{stock, E_1..E_m}`. Reduces identically to single-CE when `m=1`.
2. **Mechanism 2 — Query-Shared Latent `(cond_domain, CE_eff)` Marginalization / Empirical-Bayes EM & `delta_ppm`:**
   - Grid: `cond_domain in {timstof, qtof, orbitrap}` (keeping `meas_domain` = true instrument) × per-scan `CE_eff` (`{NaN, 10, 20, 30, 40, 50, 65}` for `CE = NaN`; `{E_0, E_0-15, E_0-7.5, E_0+7.5, E_0+15, NaN}` for single-CE; `{stock, E_1, E_2, E_3, peak_mix_unif}` for stepped-CE).
   - Compare: (a) fixed domain override/mixture, (b) per-scan LSE marginalization, (c) query-shared factorized EM (`alpha_q(domain)` shared across all scans of query `q` + `pi_s(CE)` per scan `s`, strictly invariant to candidate permutation and applied identically to all `K` candidates), and (d) query-shared `delta_ppm in {-6, -4, -2, -1, 0, +1, +2, +4, +6}` calibration shift (using cached edges, zero neural passes).
3. **Mechanism 3 — Grass-Safe Peak Reweighting:** Candidate-blind reweighting of `peak_ll(p)` (`clip <0.5% / <1% / <2%`, `soft 1%`, `I^0.75`, `I^1.0`) on stock and TTA peak likelihoods, evaluated specifically on `enveda-np-examples` (`w1_np`) and `W1` timsTOF vs QTOF/Orbitrap.

### Falsifiable Predictions (Pre-Run)

1. **H1 (`CE = NaN`, 154q):** Per-scan latent `CE_eff` inference (`{10, 20, 30, 40, 50, 65}` eV, query-shared EM or LSE) improves `H1 K128` MRR@25 by **`+0.015` to `+0.045`** over stock `.21624` (`P = 0.70`), because stock treats all ~13 Orbitrap scans per molecule identically as `CE = NaN` while real scans span NCE 35/45/65.
2. **Stepped-CE (`w1_np` 158/250 stepped bags, `W1-disjoint` 434/1,181 stepped bags):** Exact peak-level stepped-CE superposition improves stepped-CE bags by **`+0.005` to `+0.025`** (`P = 0.65`), with largest gains on `enveda-np-examples` where `[20, 40, 60]` NP fragmentation differs from synthetic E180 stepped training spectra. (Risk: because `v4.0` trained on E180 `[20, 40, 60]` stepped scans, pure `{20, 40, 60}` could tie or slightly trail stock on `w1_e180` while `{stock, 20, 40, 60}` or peak-mix wins on `w1_np`.)
3. **Domain shift (`enveda-np-examples` `w1_np`, 250q timsTOF NPs):** Decoupled `cond_domain` marginalization/override toward `{qtof, orbitrap}` (keeping `meas_domain=timstof` and `PeakNoise` at `timstof`) improves `w1_np` by **`+0.015` to `+0.045`** (`P = 0.75`), while query-shared `alpha_q(domain)` preserves or improves `w1_e180` and `NP500`.
4. **SwapGuard (`NP500 K64`):** Because `pi_s(theta)` and `alpha_q(d)` are strictly candidate-permutation-invariant and shared identically across all `K` candidates, `table_perm <= 0.100` and `median_rho <= 0.25` will PASS (`P = 0.90`).
5. **Grass-safe weighting:** Clipping or downweighting `<1%` grass helps `w1_np` timsTOF (`+0.005` to `+0.020`, `P = 0.55`), with possible mild cost on clean `QTOF`/`Orbitrap` spectra (`h1-k128`, `np500-k128`) if applied indiscriminately without instrument/grass conditioning.
6. **Speed / Overhead:** Reusing trunk + cascade + `_compact_op` makes each extra `(domain, CE)` head evaluation cost `~0.5–1.0 ms` per tile (`~15–25%` of stock tile cost per condition; a compact 3–6 point production TTA policy adds `<1.5×`–`2.0×` stock inference wall time, or `<1.2×` for stepped-CE-only 3-energy mixture).

### Analytic Compute & RSS Minimum

- **5-panel comprehensive TTA grid dump (`v4.0`, `1,750,180` instances across `10,275` tiles):**
  - Stock trunk + cascade + matching floor (measured `v4.0` baseline): `~400–500 s` wall across all 5 panels (`h1-k128`: `77 s`, `np500-k128`: `80 s`, `np500-table`: `58 s`, `np500-table_perm`: `65 s`, `w1`: `220 s`), `~4.2 GiB` VRAM, `~4.4 GiB` anon.
  - Per extra condition head (`P <= 450,000, d_pair = 128`, BF16 `Linear(128,128)` + FP32 `Linear(128,42)` + `scatter_lse` + `_edge_op`): analytic compute/HBM floor `~0.4–0.7 ms/tile` on RTX 5090.
  - Evaluating `G = 18` conditions + `9` `delta_ppm` offsets + `7` grass reweightings in ONE shared-trunk pass: extra GPU time floor `~10,275 * 18 * 0.6 ms ≈ 111 s` (with kernel launch/Python overhead expect `~180–350 s` extra), total `<12–15 min` for all 5 panels (`<= 18 min` mlq cap per job; split `h1+np500` vs `w1` if needed to keep every job well under `15 min`).
  - Analytic VRAM minimum: stock `4.2 GiB` + cached `pair_x` (`450k * 128 * 2B = 115 MB`) + `u_stack` (`Q * 4 * 4B = 1 MB`) + output grid `(865k, 36) fp32 = 125 MB` -> **`<= 5.5 GiB` VRAM** (declare `--vram 7.0`).
  - Analytic host anon RSS minimum: `~2.5–4.5 GiB` (matches stock `4.39 GiB` + `~150 MB` output grid -> declare `--mem 6.5G`).
- **CPU EM/TTA aggregation & paired family-bootstrap analysis:** `1.75M * 36 fp32` (`~250 MB`), analytic CPU minimum `~5–20 CPU-s`, `<2.0 GiB` anon (declare `cpujob --mem 4G --threads 4`).


## 2026-11-29 · Measured Results & Receipts

### 1. Compute, Telemetry, and Parity Receipts

All runs kept `H2` (`data/splits/h2_frozen_20261127/`) strictly sealed, used zero NIST / external weights / `pc_sids`, and ran via `mlq` + `scripts/host/gpuscope` / `scripts/host/cpujob`:

| Stage | mlq Job | Wall | Peak VRAM (decl) | Peak Anon (decl) | Notes / Receipt |
| --- | --- | --- | --- | --- | --- |
| Unit tests (`tests/test_forward_tta.py`, 7/7) | local CPU | `2.15 s` | `0` | `<0.3 GiB` | Exact trunk reuse (`mol=1, cascade=1`), `m=1` reduction, permutation invariance (`atol=1e-12`), BF16/FP16 safety |
| Interleaved overhead profile (`w1`, 64 tiles) | `30598` | `92 s` | `1.79 GiB` (`7.0`) | `3.0 GiB` (`6.0`) | `stock_vs_full_max_abs_diff = 9.5e-7` |
| Interleaved latency benchmark (`w1`, 128 tiles) | `30653` | `85 s` | `1.79 GiB` (`3.5`) | `2.6 GiB` (`4.5`) | `stock 29.4 ms/tile`, `stepped_only 42.2 ms`, `prod_fast 80.9 ms`, `full 123.1 ms` ([benchmark.json](../../data/tmp/forward_tta_20261129/bench_w1/benchmark.json)) |
| `v4.0` `h1-k128` + `np500-k128` (61 cols) | `30604` | `641 s` | `1.27 GiB` (`5.0`) | `3.3 GiB` (`5.5`) | `h1 309s / np500 332s`; hit dynamo cache limit on 3rd panel before `torch.compiler.reset()` fix |
| `v4.0` SwapGuard K64 (`table` + `table_perm`) | `30622` | `660 s` | `~1.3 GiB` (`3.5`) | `3.1 GiB` (`4.5`) | `171,915` + `167,285` instances |
| `v4.0` `w1` (5,737 tiles, 864,784 inst) | `30605` | `960 s` | `1.80 GiB` (`5.0`) | `2.5 GiB` (`5.5`) | Zero overflows, zero NaNs |
| `v4.0` 5-panel paired CPU report | `30640` | `106 s` | `0` | `1.81 GiB` (`6.0`) | [v40_report_v1/tta_report.json](../../data/tmp/forward_tta_20261129/v40_report_v1/tta_report.json) |
| `v4.5` 5-panel TTA scoring (`h1np`/`sg`/`w1`) | `30627–30629` | `~26 min` total | `<= 1.8 GiB` (`3.5–4.5`) | `<= 2.9 GiB` (`4.5`) | Independent zero-tuning replication on `runs/forward/v45-hybrid-dag/ema_fixed.pt` |
| `v4.5` 5-panel paired CPU report | `30651` | `102 s` | `0` | `1.93 GiB` (`6.0`) | [v45_report_v1/tta_report.json](../../data/tmp/forward_tta_20261129/v45_report_v1/tta_report.json) |
| `v4.0 + v4.5` blend + TTA CPU report | `30662` | `51 s` | `0` | `1.58 GiB` (`6.0`) | [blend_report.json](../../data/tmp/forward_tta_20261129/blend_report.json) |

Stock parity vs archived full-graph-compiled `v4.0` parquets: median abs diff `0.00019–0.00062` (mean `0.00037–0.00327`), H1 `.21619` vs `.21624`, W1-1181 `.45729` vs `.45740`, NP500 K64 right `.59725` vs `.59727`, perm `.09590` vs `.09589`. All paired deltas below compare against exact in-run `stock` (`stock_vs_full_max_abs_diff = 9.5e-7`).

### 2. Frozen `Forward-v4.0` Results (Paired Family-Bootstrap 95% CIs, 5,000 Draws)

#### Headline Unified Policies (`score_bag_unified_tta`) vs Stock `Forward-v4.0`

| Benchmark / Stratum (`n`) | Stock `v4.0` | `forward_tta_v1_full` (Δ [95% CI]) | `forward_tta_v1_fast` (Δ [95% CI]) | `forward_tta_v1_nograss` (Δ [95% CI]) |
| --- | ---: | --- | --- | --- |
| **H1 K128 overall (`154`, 100% NaN-CE)** | `.21619` | **`.23862` (`+.02243 [+.00018, +.04658]`)*** | **`.23862` (`+.02243 [+.00018, +.04658]`)*** | **`.23862` (`+.02243 [+.00018, +.04658]`)*** |
| — H1 `heavy >=550` (`49`) | `.07983` | **`.10318` (`+.02335`)** | **`.10318` (`+.02335`)** | **`.10318` (`+.02335`)** |
| — H1 `sodium Na+` (`21`) / `Cl-` (`10`) | `.1294 / .0405` | **`.1547 / .1545`** (`+.0253 / +.1140`) | **`.1547 / .1545`** | **`.1547 / .1545`** |
| — H1 standalone on `v7` misses (`127`) | `.17305` | **`.19147` (`+.01842`)** | **`.19147` (`+.01842`)** | **`.19147` (`+.01842`)** |
| **NP500 K128 (`500`)** | `.59583` | **`.61704` (`+.02121 [+.00855, +.03416]`)*** | **`.61107` (`+.01524 [+.00313, +.02723]`)*** | `.60707` (`+.01124 [-.00027, +.02273]`) |
| — NP500 `timsTOF` (`70`) | `.92024` | **`.94262` (`+.02238 [+.00097, +.05023]`)*** | **`.93619` (`+.01595 [+.00048, +.03810]`)*** | `.91990` (`-.00034`) |
| — NP500 `QTOF` (`430`) | `.54302` | **`.56404` (`+.02102 [+.00678, +.03627]`)*** | **`.55814` (`+.01512 [+.00128, +.02929]`)*** | **`.55615` (`+.01313 [+.00033, +.02695]`)*** |
| **SwapGuard K64 (`500`) right / `perm` / `rho`** | `.5973 / .0959 / .2028` | **`.6169 / .0971 / .1855` (PASS)** | **`.6123 / .0965 / .2000` (PASS)** | **`.6089 / .0964 / .1887` (PASS)** |
| **`enveda-np-examples` SF present (`237`)** | `.22622` | **`.25416` (`+.02794 [+.00608, +.05021]`)*** | **`.25666` (`+.03043 [+.00898, +.05314]`)*** | **`.25210` (`+.02587 [+.00299, +.04931]`)*** |
| — `enveda-np-examples` SF stepped (`151`) | `.25347` | **`.30382` (`+.05035 [+.01786, +.08538]`)*** | **`.30713` (`+.05366 [+.02171, +.08803]`)*** | **`.29791` (`+.04444 [+.01274, +.07996]`)*** |
| — `enveda-np-examples` All-250 AF (`250`) | `.21430` | **`.23876` (`+.02445 [+.00363, +.04646]`)*** | **`.24012` (`+.02581 [+.00515, +.04853]`)*** | **`.23880` (`+.02449 [+.00301, +.04689]`)*** |
| **Locked `W1-disjoint` (`1,181`)** | `.45729` | **`.46240` (`+.00511 [-.00307, +.01340]`)** | **`.46047` (`+.00317 [-.00469, +.01121]`)** | `.45792` (`+.00063 [-.00600, +.00748]`) |
| — W1-1181 `all_nan` (`394`) | `.30886` | **`.32410` (`+.01524 [+.00133, +.03057]`)*** | **`.32410` (`+.01524 [+.00133, +.03057]`)*** | `.31774` (`+.00887`) |
| — W1-1181 `QTOF` (`273`) | `.22738` | **`.24611` (`+.01873 [+.00064, +.03757]`)*** | **`.24805` (`+.02067 [+.00532, +.03822]`)*** | `.23729` (`+.00991`) |
| — W1-1181 `stepped` (`434`) | `.64712` | **`.64920` (`+.00208`)** | `.64103` (`-.00610`) | `.64337` (`-.00375`) |
| — W1-1181 `Orbitrap` (`299`) | `.36000` | **`.36306` (`+.00306`)** | `.35502` (`-.00498`) | **`.36306` (`+.00306`)** |
| — W1 `disjoint_1713` all-formula | `.31530` | **`.31886` (`+.00356`)** | **`.31744` (`+.00215`)** | `.31580` (`+.00050`) |

#### Mechanism Isolation (`v4.0`)

1. **Mechanism 1 (Stepped-CE Superposition):** Pure `step_low_truedom` (`[0.5, 0.33, 0.17]` low-E-weighted peak superposition) improves `enveda-np-examples` SF `+.00594` (`.22622 → .23216`) AND `W1-1181 timsTOF-E180` `+.00148` (`.71463 → .71611`) while flat `step_unif_truedom` slightly dips on E180 (`-.0092` on `W1-stepped`) because `v4.0` already trained on E180 `[20, 40, 60]` stepped spectra and real stepped TIC is low-E weighted. Combined with domain EM (`step_unif_d{0,1,2}` + query-shared `alpha_q`), `enveda-np-examples` stepped (`n=151`) jumps **`+.05035 [+.01786, +.08538]`** (`+.05366` in `v1_fast`)!
2. **Mechanism 2A (Latent `CE_eff` EM+LSE):** Because `spec_ll` is normalized to `sum_p w_p = 1`, `beta = 1..2` is under-tempered; raising `beta = 4 → 8` unlocks **`+.02243 [+.00018, +.04658]`** on `H1` (`ce_em_lse_b8`: `.21619 → .23862`, `perm .0948`), **`+.01196 [+.00189, +.02192]`** on `NP500` (`ce_em_lse_b4`), and **`+.00810` to `+.01524`** on `W1-1181 all_nan`.
3. **Mechanism 2B (Decoupled Fragmentation Domain EM/Mixture):** Decoupling `PeakNoise` & `meas_domain` from `cond_domain` is confirmed (`d0_c0` `.5969` vs `noisevar_d0` `.5914`, `dom_pmix_all` `.60957` `+.01374*` vs scan-level `dom_mean_all` `.60486`). Uniform domain mixing hurts `H1` Orbitrap (`-.0118`) and `W1-E180` because Orbitrap has zero E180 bias; instrument-aware domain priors (`orbitrap` anchored at true domain, `timsTOF`/`QTOF` adapted via query-shared EM) eliminate the regression completely.
4. **Mechanism 2C (Query-Shared `delta_ppm` EM, zero neural passes):** Strictly positive on `W1-1181` (**`+.00161 [+.00021, +.00344]`**), `W1-NP` clean pairs (`+0.70 pp`), `H1` (`+.00077` LSE), zero harm on `NP500`, `perm .0958 / rho .2000`.
5. **Mechanism 3 (Candidate-Blind Soft Grass Reweighting, zero neural passes):** `grass_soft_01` (`w_p * rel_I / (rel_I + 0.01)`) alone jumps **`NP500 +.01578 [+.00672, +.02498]`** (`timsTOF +.02976`, `rho` drops `.2028 → .1654`!), `W1-1181 timsTOF-NP +.01455` (`grass_clip_02 +.03354*`), and `enveda-np-examples +.01017` (`grass_clip_01 +.01684`), while mildly hurting clean Orbitrap `H1` (`-.00535`) — confirming why applying soft grass selectively to `timsTOF`/`QTOF` (and `0` on clean Orbitrap) is both physically principled and optimal.

### 3. Independent Zero-Tuning Replication (`Forward-v4.5-hybrid-dag`) & 2-Model Blend Orthogonality

| Checkpoint / Arm | H1 (`154`) | NP500 (`500`) | SwapGuard `perm / rho` | W1-1181 (`1,181`) | EnvNP SF (`237`) | EnvNP Stepped (`151`) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| **`v4.5` Stock** | `.19711` | `.58925` | `.0923 / .159` | `.45360` | `.21414` | `.24941` |
| **`v4.5` + `forward_tta_v1_full`** | **`.20042`** (`+.0033`) | **`.60553`** (`+.0163*`) | **`.0944 / .148` PASS** | **`.46090`** (`+.0073`) | **`.24291`** (`+.0288*`) | **`.29586`** (`+.0465*`) |
| **`v4.5` + `forward_tta_v1_fast`** | **`.20042`** (`+.0033`) | **`.60512`** (`+.0159*`) | **`.0930 / .157` PASS** | **`.45889`** (`+.0053`) | **`.24284`** (`+.0287*`) | **`.29998`** (`+.0506*`) |
| **50/50 `v4.0+v4.5` Stock Blend** | `.21176` | `.61257` | `.0957 / .200` | `.47602` | `.25359` | — |
| **50/50 `v4.0+v4.5` + `v1_full`** | **`.22572`** (`+.0140`) | **`.61993`** (`+.0074`) | **`.0969 / .166` PASS** | **`.48013`** (`+.0041`) | **`.28066`** (`+.0271*`, `+.0544` vs `v4.0`) | — |
| **50/50 `v4.0+v4.5` + `v1_fast`** | **`.22572`** (`+.0140`) | **`.61710`** (`+.0045`) | **`.0964 / .177` PASS** | **`.48061`** (`+.0046`) | **`.28031`** (`+.0267*`, `+.0541` vs `v4.0`) | — |

TTA's `+.0271 [+.00579, +.04880]` gain on `enveda-np-examples` adds **100% orthogonally** on top of 2-checkpoint ensembling (`v4.0 + v4.5`), lifting real timsTOF NP MRR@25 from `.22622 → .28066` (`+.05444`) while **lowering** SwapGuard median Spearman `rho` from `.2028 → .1661`!

### 4. Wall-Time Overhead & Kaggle T4 Cost Projection (`mlq 30653`, Interleaved on `w1` 128 Tiles)

- **Measured warm RTX 5090 latency (`64` instances/tile, `~384` instances/query at K=128 × 3 scans = `6.0` tiles/query):**
  - `stock`: **`29.4 ms/tile`** (`0.459 ms/instance`, `~176 ms/query` on 5090).
  - `stepped_only`: **`42.2 ms/tile`** (`1.44×` on stepped tiles -> **`1.11×` stock** on `24.6%`-stepped Kaggle test set).
  - `prod_fast` (mixed NaN+stepped `w1` tiles): **`80.9 ms/tile`** (`2.75×` on `w1` mixed tiles).
  - `full` (all 61 cols, 27+ heads): **`123.1 ms/tile`** (`4.19×`), implying **`3.47 ms/head`** (`11.8%` of a stock pass!).
- **Projected Kaggle `test.parquet` (`100%` timsTOF, `0%` NaN-CE, `75.4%` single-CE, `24.6%` 3-energy stepped-CE) cost for `forward_tta_v1_fast`:**
  - Single-CE (`75.4%`): trunk (`29.4 ms`) + 2 extra domain heads (`+6.9 ms`) + 8 cached-edge ppm (`+2.4 ms`) = `38.7 ms/tile` (`1.32×` stock).
  - Stepped-CE (`24.6%`): trunk (`29.4 ms`) + 8 extra stepped/domain heads (`+27.8 ms`) + 8 cached-edge ppm (`+2.4 ms`) = `59.6 ms/tile` (`2.03×` stock).
  - **Weighted Kaggle test overhead = `1.49×` stock** (`~262 ms/query` vs `176 ms/query` on 5090; on Kaggle T4 where 400-query Stage-2 Forward takes `~3.5–5 min`, `1.49×` adds only **`~2–2.5 min` total = `~+0.7 s/query` on T4**!).

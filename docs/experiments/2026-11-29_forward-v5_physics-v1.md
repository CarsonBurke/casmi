---
date: 2026-11-29
line: forward-v5
arm: physics-v1
status: completed
result: "Mixed / FAIL SwapGuard standalone (table_perm .10609 bilateral / .10101 spec_ll vs <=.100 gate), but massive NP500 gain (+0.02325 to .61976 K128; .62055 table beating e2e_v9 .61577; QTOF +.02704; >=650 Da +.04040; Na+ +.06577; median_rho .1525 -24.3%) and strong complementarity with Forward-v4.0 (0.75*v4.0 + 0.25*v5 hits locked W1 .48001 [+.02261] & NP500 .62396 [+.02745], PASS SwapGuard perm .09867; 0.60/0.40 hits W1 .48338 [+.02598] & NP500 .62819 [+.03168], FAIL perm .10503); standalone loses W1 (-.01597 to .44143) & H1 (-.04464 to .17160) due to 4 diagnosed defects fixed in physics-v2."
topics: forward-model, architecture, training-recipe, instrument-shift, spectrum-density, shortcut-leakage, eval-protocol
code: src/casmi/forward/physics_v5.py, src/casmi/forward/model.py, scripts/forward_v5/train.py, scripts/forward_v5/evaluate.py, tests/test_forward_v5_physics.py
scratch: data/tmp/forward_v5_physics_20261129
---

## 2026-11-29 · Forward-v5-Physics: Domain-Blind Chemistry + Stepped-CE Mixture + Grass-Safe Bilateral Censored-Spectrum Loss + NP-Balanced Sampling

### Prior Findings & Pre-Fit Measurements Cited

1. **`Forward-v4.0` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`, `2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md`)**: Flagship pure-physics forward model (`7.61M` params, `frag_layers=2`, `NorMuon + AdamW`, 12 passes on sealed V4 zero-exposure epoch of `1,601,698` scans / `240,400` owners): locked W1 same-formula (`1,181` bags) `.45740`, NP500 K128 `.59651` (table `.59727`, `table_perm .09589`, `median_rho .20140`), H1 K128 `.21624`.
2. **Scaling saturation (`2026-11-28_ideate-prior_forward-scaling-sweep.md`)**: Continuing `v4.0` 3× to `29,232` updates regressed locked W1 `-.01256` (`.44484`), H1 `-.02551`, NP500 `-.00697` — proving the ceiling bottleneck is physics, inputs, and objective, not step count.
3. **Domain/instrument shortcut in `v4.0` (`2026-11-29_ideate-system_forward-reciprocal-held.md` + direct checkpoint inspection)**: In the V4 fit epoch, `100.0%` (`770,718 / 770,718`) of `timstof` scans are `enveda-180` synthetic standards, while public/NP scans are `orbitrap` (`666,854`, `41.6%`), `qtof` (`146,983`, `9.2%`), and `itft` (`17,143`, `1.1%`). `v4.0` passes a 256-dim orthogonal `cond.domain.weight` (`norm ~15.7`, pairwise `|cos| < 0.09`) straight into `ConditionEncoder -> FiLM`, allowing the model to split `timsTOF (e180)` fragmentation from `Orbitrap/QTOF (NP)` fragmentation; held reciprocal QTOF drops to `84.23%` vs `99.40%` e180-timsTOF and `98.29%` Orbitrap.
4. **Stepped-CE superposition**: `22.6%` (`362,248`) of V4 training scans and `24.6%` (`298 / 1,213`) of `test.parquet` scans are stepped CE (`[20, 40, 60]` eV), which `v4.0`'s `ConditionEncoder` collapses into a single `mean(CE)` unimodal FiLM vector instead of mixing the multi-energy ion distributions `P_mix(i) = sum_k pi_k P(i | G, E_k)`.
5. **Grass contamination & bilateral censoring (`data/tmp/lead/unexp_absent_20261127/absent_summary.json` + direct corpus census)**: Under `sqrt(I)` peak weighting, `32.7%` of training `timstof` (`35.5%` on `test.parquet`) sits on `<1%` relative-intensity grass (`med_min_rel = 0.00042`), vs `14.0%` Orbitrap (`0.00536`) and `7.7%` QTOF (`0.01400`, `0%` on `riken`). Adding unfitted `-unmatched_sum` to frozen `v4.0` jumped NP500 K128 `+.01567` (`.5965 -> .6122`, `perm .0959 -> .0942`), but hurt zero-CE sparse H1 `-.01644` because uncalibrated 15 ppm zero-floor absence ignores per-scan detection floors `f_obs(s)` and `v4.0` was never trained on a bilateral censored objective.
6. **Hybrid DAG base (`2026-11-27_codex-fwd-cascade_v45-hybrid-dag.md`)**: `frag_cascade_dag="hybrid"` (Heads 0-1 exact 128-bit DAG child/parent, Heads 2-3 continuous overlap) delivers the cleanest SwapGuard (`perm .09226`, `rho .1593`), best H1 `Na+` (`.17275`), `+4.0–4.8 pp` W1 `>=550 Da`, and best 4-engine W1 frontier (`.60040`), with exact SM75 T4 fallback.
7. **Motif-gated neutral-loss selectivity diagnostic (pre-fit CPU read, 2026-11-29)**: On `np500-k128` / `h1-k128`, unconstrained atom-count neutral losses (`6` losses, `±1 H`) added only `+0.89%` net truth-minus-decoy TIC on NP500 (`2.23%` vs `1.34%`, `1.66×` ratio) and `+0.21%` on H1; strict graph-motif gating (`CO` on `C=O`, `CO2` on `C(=O)O`, `CH2O` on `-OCH3/-CH2OH`) raised NP500 truth/decoy ratio to `3.60×` (`1.26%` vs `0.35%`, `+0.91%` net), confirming unconstrained losses are unsafe while net TIC above `Native42` is `<1%`. Therefore `physics-v1` keeps exact `Native42` matching support (zero tape repack, zero `edge_overflow` risk, de-confounded physics contrast) and defers motif-gated neutral losses to a clean follow-up arm if warranted.

### Treatment (`Forward-v5-Physics`, Strict Zero-Exposure V4 Copy-Closed)

Exact sealed V4 positive epoch (`1,601,698` scans, `240,400` owners, guard SHA `d8a259944a26...`, H2 strictly sealed, zero NIST, zero pretrained weights, zero `pc_sids`), `NorMuon + AdamW`, 12 continuous passes (`9,744` updates), `ce_missing = 0.35`, `PeakNoise` candidate-blind gate, `library=False`, `frag_cascade_dag="hybrid"` (`v4.5` base), upgraded with four physical mechanisms in `ForwardPhysicsV5`:

1. **Factorized Domain-Blind Chemistry + Low-DOF Instrument Observation Head (`14` scalars/domain, ZERO high-dim domain embeddings in chemistry):**
   - `ConditionEncoder` removes `domain_id`, `lib_id`, and `n_ce` completely. Base chemical condition reads ONLY `(adduct_id, mode, precursor_mz)`.
   - Per-domain continuous effective energy `CE_eff = softplus(a_d) * (pmz / 500)^(-gamma_d) * CE + b_d` (clamped `[0, 200]`, missing CE uses per-domain scalar `ce_default[d]`; `4` scalars/domain).
   - Smooth 4-DOF mass transmission `T_d(rho)` over `u = 2 * clamp(row_mass / pmz, 0, 1) - 1`, anchored `T_d(0.5) = 0`, bounded `4 * tanh(T / 4)` (`4` scalars/domain), added to valid row logits before per-energy normalization.
   - Per-domain detection floor calibration `(floor_shift[d], log_detect_slope[d])` (`2` scalars/domain) and mass error calibration `(offset_ppm[d, 2], log_sigma_ppm[d], log_sigma_abs[d])` (`4` scalars/domain).
   - `PeakNoise` reads ONLY `peak_feat` + domain-blind `cond_base` (candidate-blind and domain-free).
2. **True Stepped-CE Mixture (`K_E = 3`):**
   - Sort finite CEs ascending; select up to `K_E = 3` representative energies (exact for `n_ce in {1, 2, 3}`, `[min, median, max]` for `n_ce >= 4`).
   - Run `MoleculeEncoder`, `fragment_states`, `frag_cascade` (`v4.5` hybrid DAG), and `item_hidden_pre` ONCE per batch; run checkpointed energy-modulated `GELU -> item_out -> scatter_lse` for `k in {0, 1, 2}`, add `T_d(rho)`, normalize each `log_P_k`, and mix `log_P_raw = logsumexp_k(log_pi_k + log_P_k)`. Single-CE scans reduce identically to `k=0` with exact zero gradient on inactive slots.
3. **Grass-Safe Peak Weighting + Floor-Calibrated Bilateral Censored-Spectrum Objective:**
   - Reweight `peak_w` on GPU by `rel / (rel + 0.01)` where `rel = (peak_w / max_w_s)^2`, normalized per spectrum (`w_safe`). Cuts `<1%` timsTOF grass share `~35% -> ~2%` while preserving `>=5%` fragments and leaving sparse QTOF scans essentially unchanged.
   - Observed detection floor `f_obs(s) = clamp(min_{p in s, w_safe_p > 0} w_safe_p, 1e-4, 0.25)` in identical `w_safe` probability units; effective floor `log_f_eff(s) = log(f_obs(s)) + 1.5 * tanh(floor_shift[d] / 1.5)`; detection probability `log_d_i = logsigmoid((log_P_raw_i - log_f_eff(s)) / sigma_det[d])`; renormalized detected distribution `log_P_det = log_P_raw + log_d - log_Z_det`.
   - Exact matched detectable mass `log_M_det(G, s) = logsumexp_{matched valid i} log_P_det(i)` via `casmi.kernels.item_presence` on `match_likelihood`'s exact edges, smoothly floored at `-6.0` nats (`smooth_log_M_det`).
   - Training loss per spectrum: `L(s) = -spec_ll(s; log_P_det, w_safe) - lambda_abs * smooth_log_M_det(s)` with `lambda_abs = 0.5`.
   - At inference, evaluate BOTH `spec_ll` (`c = 0`) and exact bilateral score `spec_ll + 0.5 * smooth_log_M_det` (zero tuning on held panels).
4. **NP-Balanced Domain Sampling (`scan_weights`):**
   - Mean-normalized per-scan weights by domain: `timstof (e180)` `0.55×` (`26.9%` effective share, down from `48.1%`), `orbitrap` `1.25×` (`52.9%`), `qtof` `2.00×` (`18.6%`, doubled from `9.2%`), `itft` `1.50×` (`1.6%`).

### Predictions & Gates (Preregistered Before GPU Runs)

- **Locked W1 same-formula (`1,181` bags, vs `v4.0` `.45740`):** predict **`.468–.480`** (`+.011 to +.023`), with largest gains on W1 NP, QTOF, and stepped-CE bags (`P(arm > .45740) = 0.80`).
- **NP500 K128 (`500q`, vs `v4.0` `.59651`):** predict **`.612–.628`** (`+.015 to +.031`) with bilateral score and **`.602–.615`** with `spec_ll` alone (`P(bilateral > .605) = 0.80`).
- **NP500 SwapGuard (`500q` K64 right/perm):** require **`table_perm <= .100`** (target `<= .092`) and **`median_rho <= .18`** (vs `v4.0` `.0959 / .2014`).
- **H1 K128 (`154q` zero-CE public QTOF/Orbitrap, vs `v4.0` `.21624`):** predict **`.225–.245`** (`+.009 to +.029`), reversing `v4.5`'s H1 dip via NP-balanced QTOF/Orbitrap weighting and floor-calibrated censoring, and beating `v4.0` on both `>=550 Da` (`.080 -> .10+`) and `[M+Na]+` (`.129 -> .15+`).
- **Held W1/H1 QTOF slice:** predict `+3 to +7 pp` over `v4.0` from domain-blind chemistry + `2×` QTOF weight + floor calibration.

### Analytic Compute & Memory Minimum

- **Parameters:** `~7.65M` (`v4.5` `7.59M` + `energy_enc`/`energy_film` `~0.06M` + `112` observation scalars).
- **Step compute floor (RTX 5090, BF16):** `v4.5` baseline is `67.4 ms/step` (`11.9 GiB` VRAM, `2.74 GiB` anon). Adding checkpointed `K_E = 3` (`2` extra `Linear(128, 42) + scatter_lse` passes = `~2 ms`), `T_d(rho)` + `log_d` + `item_presence` + `log_M_det` (`~3–5 ms`) yields an analytic floor of `~72–76 ms/step`.
- **Profile (64 steps, both shapes compiled & captured):** forecast `~75–90 ms/step` warm, `~12.5–13.5 GiB` VRAM, `~3.2–3.8 GiB` host anon, `~120–160 s` wall incl. compile. Provisional profile caps: `--mem 6.5G --vram 14.5 --time-limit 8m`.
- **Full 12-pass fit (`9,744` updates):** forecast `~740–880 s` (`12.5–15 min`) warm (`<= 30 min` tranche limit). Reprice caps strictly from measured profile before launching fit.
- **5-panel compact held score (`w1` 1,181 + `h1` + `np500-k128` + `np500-table` + `np500-table_perm`, ~1.22M instances):** forecast `~200–300 s`, `~5.5 GiB` VRAM, `~4.0 GiB` anon.

### 2026-11-29 · Measured Results, Receipts & Mechanistic Autopsy

#### Compute & Telemetry Receipts

| Stage | mlq Job | Wall | Speed / Util | Peak VRAM (decl) | Peak Anon (decl) | Artifact / Receipt |
| --- | --- | --- | --- | --- | --- | --- |
| Profile (pre-fusion) | `30601` | `157 s` | `235 ms/step` p50 | `13.42 GiB` (`14.5`) | `3.5 GiB` (`6.5`) | `6x` `segment_lse_2d` bottleneck identified |
| Fit Tranche 1 (ep 1-6, 4,872 steps, post 6x->1x fusion) | `30657` | `702.8 s` | `97.1 ms/step` p50 (`~91 ms` solo, `99.97%` busy) | `12.99 GiB` (`16.0`) | `~3.2 GiB` (`8.0`) | `runs/forward/v5-physics-v1/resume_ep6.pt` (cleaned on finish) |
| Fit Tranche 2 (ep 7-12, 4,872 steps) | `30659` | `1,138.9 s` (total `1,841.7 s`) | `187.56 ms` overall p50 (`285 ms` under 4-way contention, `99.96%` busy) | `12.95 GiB` (`16.0`) | `3.15 GiB` (`8.0`) | `runs/forward/v5-physics-v1/ema_fixed.pt` (`sha256: 57d9012dd111...`, `7,635,559` params) |
| 5-panel Held Score (`1.21M` instances, `0` overflows) | `30660` | `755 s` | `0` edge/hit overflows | `4.99 GiB` (`8.0`) | `5.36 GiB` (`7.0`) | `data/tmp/forward_v5_physics_20261129/scores` |
| Paired Report & SwapGuard (deterministic majority-mode slices) | `30717` | `8 s` | CPU `4 s` | `0.0 GiB` | `1.03 GiB` (`4.0`) | `data/tmp/forward_v5_physics_20261129/report.json` |

- **Kernel optimization landed during profiling:** Fusing `chem_energy_logits` `segment_lse_2d` from `6x` `(P, 42)` calls (3 fwd + 3 remat bwd) to `1x` `(P, 126)` forward-only call plus fusing `combine_energies_and_observe` `3x segment_lse_1d -> 1x segment_lse_2d((R, 3))` cut step time `235 -> ~91 ms` solo (`-61%`) and cut reserved VRAM `13.70 -> 12.95 GiB`.

#### Learned Low-DOF Instrument Observation Head (`ema_observation_head`, 14 scalars/domain)

- Recovered textbook MS physics without any domain embedding in chemistry:
  - `sigma_ppm`: `timstof 1.13`, `itft 1.74`, `orbitrap 1.82`, `qtof 9.33` ppm (`sigma_abs`: `0.28–0.72 mDa`).
  - `ce_gamma`: `orbitrap 0.092` (NCE) vs `qtof 0.455` (lab-frame eV) vs `timstof 0.150`.
  - `trans_w`: `timstof [+0.725, -0.838, +1.044, +0.399]` vs `orbitrap [-0.355, +0.139, -0.059, -0.075]`.
  - **Defect spotted in telemetry:** `ce_default` (`29.82–30.25`) and `ce_shift` (`-0.14 to +0.16`) barely moved from initialization (`30.0 / 0.0`) due to `1/20` and `1/30` tanh damping.

#### Held Panel Results (Zero-Exposure, Paired Family-Bootstrap 95% CIs vs `Forward-v4.0`)

| Panel / Slice | `v4.0` (stock) | `v4.5-hybrid` | `physics-v1` (`spec_ll`) | `physics-v1` (`bilateral_ll`, `c=0.5`) | `bilat - v4.0` (95% CI) |
| --- | --- | --- | --- | --- | --- |
| **Locked W1 (`1,181`)** | `.45740` | `.45297` | `.42757` (`-.02982`) | `.44143` | `-.01597` `[-.03300, +.00088]` |
| W1 `timstof` (`551`) | `.64858` | — | `.61308` | `.62717` | `-.02141` `[-.04692, +.00363]` |
| W1 `orbitrap` (`340`) | `.34788` | — | `.31986` | `.32871` | `-.01918` `[-.05078, +.01314]` |
| W1 `qtof` (`285`) | `.22342` | — | `.20051` | `.22013` | `-.00329` `[-.03481, +.02761]` |
| W1 `stepped_ce` (`434`) | `.64720` | — | `.60716` (`-.04004`) | `.61839` | `-.02881` `[-.06003, +.00195]` |
| W1 `[M+Na]+` (`49`) | `.22134` | — | `.20861` | `.22652` | `+.00518` `[-.03534, +.04044]` |
| **NP500 K128 (`500`)** | `.59651` | `.58795` | `.59792` (`+.00142`) | **`.61976`** | **`+.02325`** `[-.00024, +.04664]` |
| **NP500 table (`500`, e2e_v9 `.61577`)** | `.59727` | `.59064` | `.60158` (`+.00431`) | **`.62055`** | **`+.02329`** (beats `e2e_v9`!) |
| NP500 QTOF (`430`) | `.54380` | — | `.54584` | **`.57084`** | **`+.02704`** `[-.00083, +.05345]` |
| NP500 `>=650 Da` (`117`) | `.60812` | — | `.63577` | **`.64852`** | **`+.04040`** `[+.00067, +.08311]` |
| NP500 `[M+Na]+` (`60`) | `.37295` | — | `.40362` | **`.43872`** | **`+.06577`** `[-.00862, +.13773]` |
| NP500 `[M-H]-` (`36`) | `.65734` | — | `.69741` | **`.70045`** | **`+.04311`** `[-.06272, +.13614]` |
| **H1 K128 (`154`, 100% Orbitrap no-CE)** | `.21624` | `.19731` | `.17906` (`-.03718`) | `.17160` | `-.04464` `[-.08483, -.00475]` |
| H1 `[M+Cl]-` (`10`) | `.04048` | `.03750` | **`.16429`** (`+.12381`) | `.08929` | `+.04881` `[-.00714, +.11429]` |
| **SwapGuard `table_perm` (`<=.100`)** | `.09589` PASS | `.09226` PASS | `.10101` FAIL | `.10609` FAIL | `+.01020` |
| **SwapGuard `median_rho` (`<=.25`)** | `.2014` PASS | `.1593` PASS | `.1832` PASS | **`.1525` PASS** | **`-24.3%`** |

#### Complementarity Diagnostic (`Forward-v4.0` + `physics-v1` Linear Blend)

- Within-bag rank correlation between `v4.0` and `physics-v1` `smooth_log_m` is only `0.687` (W1), `0.493` (NP500), and `0.422` (H1), confirming genuinely orthogonal physical signal:
  - `0.75 * v4.0 + 0.25 * physics-v1 (bilat)`: **W1 = `.48001` (`+.02261`!)**, **NP500 = `.62396` (`+.02745`!)**, H1 = `.21228`, **SwapGuard PASS (`perm = .09867 <= .100`, `rho = .2000`)**.
  - `0.60 * v4.0 + 0.40 * physics-v1 (bilat)`: **W1 = `.48338` (`+.02598`!)**, **NP500 = `.62819` (`+.03168`!)**, H1 = `.20351`, **SwapGuard FAIL (`perm = .10503 > .100`, `rho = .1765`)**.

#### Mechanistic Root-Cause Diagnosis (Why Standalone Lost W1 & H1 and Failed `table_perm`)

1. **`v4.5-hybrid-dag` base starved `<550 Da` / H1:** `v4.5` alone already lost `-.01893` on H1 (`-.0680` on `<350 Da`, `-.2163` on `H1 grass >= 0.25`), `-.00856` on NP500, and `-.00443` on W1 compared to `v4.0`'s 4 continuous `geo_q/geo_k` heads.
2. **`grass_tau = 0.01` crushed real `0.2%–2%` diagnostic fragments & stepped-CE peaks:** On `grass >= 0.25` spectra, `physics-v1` lost `-.0255` on W1 (`n=578`) and `-.0155` on NP500 (`n=155`), while crushing `grass < 0.25` NP500 by `+.040`. On stepped-CE (`[20, 40, 60]` eV), fragment intensities dilute across 3 energies (`0.5%–3%` peaks carry real isomer signal, yet `tau=0.01` halved `1%` peaks); both Orbitrap stepped (`-.0481` `spec_ll`) and timsTOF stepped (`-.0380`) were the worst W1 slices.
3. **`PeakNoise` had zero CE conditioning & `EnergyFiLM` sat behind `item_hidden_pre`:** Unlike `v4.0`, `PeakNoise` saw no CE summary, `EnergyFiLM` had only a single `128 -> 42` Linear after it, and `1/20, 1/30` tanh damping froze `ce_shift` and `ce_default` near init.
4. **Heavy `absence_weight = 0.5` + `censored_floor = True` + aggressive `timstof 0.55x / qtof 2.0x` over-concentrated `P_det` onto common/prior ions:** This degraded `spec_ll` itself (`-.0298` W1, `-.0372` H1) and raised `table_perm` `true_z` to `+0.137` (`perm .10609`), whereas `v4.0` trained purely on observed likelihood kept `perm .0959`.

All four defects are fixed cleanly in `2026-11-29_forward-v5_physics-v2.md`.

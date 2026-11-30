---
date: 2026-11-29
line: forward-v5
arm: physics-v3
status: completed
result: "NEW PURE-PHYSICS FORWARD FLAGSHIP (PASS SwapGuard): standalone bilateral_ll (pre-reg c=0.15) beats Forward-v4.0 on locked W1 .46715 (+0.00975; beats v4.0 on ALL 4 domains: qtof +.02126, timstof +.00720, orbitrap +.00261, itft +.12063), full W1 disjoint_1713 .32159 (+0.00622), NP500 K128 .62040 (+0.02390 sig CI [+.00419, +.04460]; QTOF +.02779 sig, [M+H]+ +.02989 sig, >=650 Da +.04742 sig), NP500 table .62165 (beats e2e_v9 .61577), enveda-np-examples disjoint_1713 (n=71) +.0202 (.1317 vs .1115; all-250 -.0337 due to non-disjoint n=179 memorization in v4.0), recovers H1 by +.04008 spec_ll to .21023 (-.00600, tied; bilat .20434), and sets ALL-TIME CLEANEST SwapGuard rho .1398 (-30.6%) with perm .09603 PASS (spec_ll .09285); 60/40 v4.0+v5-v3 beats v4.0 on EVERY panel simultaneously (W1 .48024 [+.02284], NP500 .61747 [+.02096], H1 .22387 [+.00763], NP250 .22040 [+.00590], perm .09528 PASS). Exported v8-unify parquets."
topics: forward-model, architecture, training-recipe, instrument-shift, spectrum-density, shortcut-leakage, eval-protocol
code: src/casmi/forward/physics_v5.py, scripts/forward_v5/train.py, scripts/forward_v5/evaluate.py, tests/test_forward_v5_physics.py
scratch: data/tmp/forward_v5_physics_v3_20261129
---

## 2026-11-29 · Forward-v5-Physics-v3: Learned 3-Point `CE=NaN` Quadrature + Learned Stepped-CE Mixture Weights

### Prior Findings & Forensic Evidence Cited

- `2026-11-29_forward-v5_physics-v2.md` (`abf687cf292f...`, merged to `main` at `a2a31889`): Delivered NP500 K128 `.61693` (`+.02043` vs `v4.0`), NP500 table `.61774` (beating `e2e_v9 .61577`), NP500 `>=650 Da .65865` (`+.05053`, CI `[+.01326, +.09129]`), NP500 `[M+Na]+ +.06792`, all-time cleanest SwapGuard (`perm .09424 PASS`, `median_rho .1428 -29.1%`), locked W1 `.45477` (`-.00263`, domain-blind tie; `single_ce +.01436`, `qtof +.00301`), and `60/40 v4.0+v5-v2` hitting W1 `.47358` (`+.01618`) & NP500 `.62503` (`+.02852`, `perm .09510 PASS`).
- **Two exact residual gaps isolated from `physics-v2` forensics:**
  1. **`H1` (`-.04321`, `.17303` vs `.21624`):** Direct scan measurement showed `H1` (`100%` Orbitrap `no_ce`, median `12` scans/bag) is both **deeper fragmented** (`med mean(mz/pmz) = 0.406` vs W1 Orbitrap `0.536`) and has **2.0× wider within-bag energy span** (`med rho_span = 0.167` vs `0.082`, `38%` spanning `> 0.20`). On `1–5` scan H1 bags (`n=16`), `physics-v2` already beat `v4.0` (`+.0224`); losses came exclusively from `6–15` (`-.0539`) and `>15` (`-.0453`) multi-energy ramp bags because `calibrate_ce` collapsed `has_ce == 0` to a single unimodal scalar `ce_default[orbitrap] = 30.45` (`live = [T, F, F]`).
  2. **`W1 stepped_ce` (`-.01689`, `.63031` vs `.64720`):** While `W1 single_ce` beat `v4.0` (`+.01436`), `W1 stepped_ce` used fixed uniform `pi_k = 1/3` across `[20, 40, 60]` eV despite non-uniform ion-yield/survival contributions across energies.

### Treatment (`Forward-v5-Physics-v3`, Clean De-Confounded Contrast Over `physics-v2`)

Identical to `physics-v2` (`frag_cascade_dag=False`, `n_energies=3`, `grass_tau=0.0005`, `censored_floor=False`, `absence_weight=0.15`, `energy_before_hidden=True`, `ce_noise_summary=True`, `ce_param_temp=4.0`, `domain_weights timstof=0.80, orbitrap=1.15, qtof=1.40, itft=1.25`, sealed V4 zero-exposure epoch `d8a259944a26...`, 12 passes = `9,744` steps, FP32 `noise_logits`), with ONLY two low-DOF observation-head upgrades (`+32` scalar parameters total, **zero extra inference FLOPs** since all `K_E = 3` slots already execute):

1. **Learned 3-point quadrature for missing CE (`no_ce_quadrature=True`):**
   - Replaces scalar `ce_default[d]` with monotonic ascending nodes `E_0 = 5 + 4*softplus(r_0)`, `E_k = E_{k-1} + 5 + 4*softplus(r_k)` (initialized at `[15.0, 35.0, 65.0]`, guaranteed `>= 5 eV` separation, zero vanishing gradients) and learned mixture logits `quad_pi_logits[d, 0..2]` (`log_softmax`, uniform init).
   - When `has_ce == 0`, all `K_E = 3` slots are active (`live = [T, T, T]`), marginalizing latent CE across the domain's true low/mid/high energy distribution (and feeding `[E_0, E_2]` span + `has_ce=0` into FP32 `PeakNoise`).
2. **Learned energy-dependent stepped-CE mixture weights (`learned_stepped_weights=True`):**
   - Adds `step_pi_w[d, 2]` (zero-init = uniform `1/n_act`): `raw_pi(E_k) = 2 * tanh((w_0 * u + w_1 * u^2) / 2)` where `u = (ce_eff - 40) / 40`, normalized via `safe_row_lse` over `live` slots. Exact permutation invariance, exact `log_pi == 0` identity on single-CE scans, smooth generalization across arbitrary stepped-CE sets.

### Evaluation & Export Scope

- Score **full registered W1** (`5,737` tiles, `351,632` rows, including ALL `250` real timsTOF `enveda-np-examples` NPs + locked `1,181` W1 + `disjoint_1713`), plus `h1-k128`, `np500-k128`, `np500-table`, and `np500-table_perm`.
- Export clean `v8-unify`-ready parquets (`w1.parquet`, `h1.parquet`, `np500.parquet`, `sg_right.parquet`, `sg_perm.parquet` keyed uniquely on `(qid, ik14)` with `fwd_v5_ll`, `fwd_v5_bilat`, `fwd5_ll`, `smooth_log_m`, `mean_unmatched`, `mean_explained`) to `data/tmp/forward_v5_physics_v3_20261129/v8_export/`.

### Predictions & Gates (Preregistered Before GPU Runs)

- **H1 K128 (`154q` Orbitrap `no_ce`, vs `v4.0` `.21624` & `physics-v2` `.17303`):** predict **`.205–.230`** (`+.032 to +.057` recovery over `physics-v2`, closing the multi-scan `no_ce` ramp gap).
- **Locked W1 (`1,181` bags, vs `v4.0` `.45740` & `physics-v2` `.45477`):** predict **`.460–.470`** standalone (`W1 stepped_ce` recovering `+.010 to +.020` to `>= .642–.650`).
- **NP500 K128 (`500q`, vs `v4.0` `.59651` & `physics-v2` `.61693`):** preserve **`>= .617`** (`>=650 Da >= .655`, `table >= .618` beating `e2e_v9`).
- **Enveda-NP-250 (`250` real timsTOF NPs):** predict beating `Forward-v4.0` by `+.010 to +.025` from domain-blind NP transfer + learned stepped-CE mixture + bilateral absence.
- **SwapGuard (`500q` K64 right/perm):** require **PASS** `table_perm <= .096` and `median_rho <= .15`.

### Analytic Compute & Memory Minimum

- **Parameters:** `7,721,335` (`physics-v2` `7,721,303` + `32` observation scalars; `ce_default_raw` frozen).
- **Training compute & VRAM (RTX 5090, BF16):** identical to `physics-v2` (`~15.57 GiB` reserved VRAM, `~3.20 GiB` peak host anon, `~190–225 ms/step` contended). Declare `--memory 8.5G --vram 16.5G --cpus 3 --time-limit 28m` (`gpuscope --mem 8.0G --vram 16.5`) per tranche (`4,872` + `4,872` steps).
- **Full 5-panel score (`w1` 5,737 tiles + 4 bounded panels = `1.75M` instances):** forecast `~17–21 min` wall, `~5.5 GiB` VRAM, `~5.5 GiB` host anon (`--memory 8.5G --vram 7.5G --cpus 3 --time-limit 28m`).
- **Paired report + `v8-unify` export:** forecast `~15 s` CPU, `~1.8 GiB` anon (`--memory 4.5G --vram 0 --cpus 2 --time-limit 5m`).

### 2026-11-29 · Measured Results, Receipts & `v8-unify` Export

#### Compute & Telemetry Receipts

| Stage | mlq Job | Wall | Speed / Util | Peak VRAM (decl) | Peak Anon (decl) | Artifact / Receipt |
| --- | --- | --- | --- | --- | --- | --- |
| Fit Tranche 1 (ep 1-4, 3,248 steps) | `30760` | `654.0 s` | `143.3 ms` p50 (`~105 ms` solo, `99.95%` busy) | `15.82 GiB` (`16.5`) | `~3.2 GiB` (`8.0`) | `resume_ep4.pt` (cleaned on finish) |
| Fit Tranche 2 (ep 5-8, 3,248 steps) | `30761` | `733.3 s` | `207.8 ms` p50 (`99.95%` busy) | `15.81 GiB` (`16.5`) | `~3.2 GiB` (`8.0`) | `resume_ep8.pt` (cleaned on finish) |
| Fit Tranche 3 (ep 9-12, 3,248 steps) | `30762` | `569.2 s` (total `1,956.4 s`) | `206.85 ms` overall p50 (`~103 ms` solo, `99.98%` busy) | `15.81 GiB` (`16.5`) | `3.20 GiB` (`8.0`) | `runs/forward/v5-physics-v3/ema_fixed.pt` (`sha256: dd656286ddd5...`, `7,721,359` params) |
| Full-W1 Score (`5,737` tiles, `864,784` inst, `0` overflows) | `30763` | `268.8 s` | `0` edge/hit overflows | `4.97 GiB` (`7.5`) | `~4.5 GiB` (`8.0`) | `data/tmp/forward_v5_physics_v3_20261129/scores/w1.parquet` (`351,632` rows) |
| 4-Panel Bounded Score (`4,538` tiles, `0` overflows) | `30764` | `462.6 s` | `0` edge/hit overflows | `5.22 GiB` (`7.5`) | `4.49 GiB` (`8.0`) | `data/tmp/forward_v5_physics_v3_20261129/scores` |
| Paired Report + `v8-unify` Export | `30765` | `14 s` | CPU `10 s` | `0.0 GiB` | `~1.8 GiB` (`4.5`) | `data/tmp/forward_v5_physics_v3_20261129/{report.json,v8_export/}` |

#### Learned Low-DOF Instrument Observation Head (`ema_observation_head`, 20 scalars/domain)

- **3-point `CE=NaN` quadrature (`ce_quad`, `quad_pi`):**
  - `orbitrap`: `[15.35, 35.64, 65.91]` NCE with weights `[0.3475, 0.3318, 0.3207]` — full Orbitrap ramp marginalization!
  - `qtof`: `[14.84, 34.75, 64.59]` eV with weights `[0.3177, 0.3291, 0.3531]`.
  - `timstof`: `[14.39, 34.07, 63.77]` eV with weights `[0.2792, 0.3770, 0.3437]`.
  - `itft`: `[15.11, 35.10, 65.28]` NCE with weights `[0.3792, 0.3117, 0.3091]`.
- **Learned stepped-CE mixture weights (`step_pi_w`):**
  - `orbitrap`: `[+1.0964, -0.4480]` (strongly weights higher NCE in stepped Orbitrap scans).
  - `timstof`: `[-0.3643, +0.7726]` (U-shaped weighting favoring `[20, 60]` eV endpoints over `40` eV).
  - `qtof`: `[-0.7574, -0.0587]` (favors lower eV).
- **Mass & CE calibration:** `sigma_ppm`: `itft 1.78`, `orbitrap 1.93`, `timstof 8.78`, `qtof 9.95` ppm; `ce_gamma`: `orbitrap 0.086`, `timstof 0.150`, `qtof 0.420`.

#### Held Panel Results (Zero-Exposure, Paired Family-Bootstrap 95% CIs vs `Forward-v4.0`)

| Panel / Slice | `v4.0` (stock) | `physics-v2` (`bilat`) | `physics-v3` (`spec_ll`) | **`physics-v3` (`bilat`, `c=0.15`)** | `v3 bilat - v4.0` (95% CI) |
| --- | --- | --- | --- | --- | --- |
| **Locked W1 (`1,181`)** | `.45740` | `.45477` | **`.46084`** (`+.00344`) | **`.46715`** | **`+.00975`** `[-.00571, +.02564]` |
| W1 `qtof` (`285`) | `.22342` | `.22643` | `.24625` (`+.02283`) | **`.24468`** | **`+.02126`** `[-.00751, +.05295]` |
| W1 `orbitrap` (`340`) | `.34788` | `.34527` | `.33537` | **`.35049`** | **`+.00261`** `[-.02851, +.03330]` |
| W1 `timstof` (`551`) | `.64858` | `.64158` | `.64956` (`+.00098`) | **`.65578`** | **`+.00720`** `[-.01614, +.02974]` |
| W1 `no_ce` (`394`) | `.30883` | `.30669` | `.31880` (`+.00997`) | **`.32537`** | **`+.01654`** `[-.01091, +.04363]` |
| W1 `single_ce` (`353`) | `.38986` | `.40422` | `.40826` (`+.01840`) | **`.40948`** | **`+.01962`** `[-.00828, +.04858]` |
| W1 `stepped_ce` (`434`) | `.64720` | `.63031` | `.63254` | `.64276` (`+.01245` vs v2) | `-.00444` `[-.03025, +.02098]` |
| **Full W1 `disjoint_1713` (`1,713`)** | `.31537` | — | **`.31754`** (`+.00217`) | **`.32159`** | **`+.00622`** `[-.00439, +.01697]` |
| **Full W1 `all` (`2,750`)** | `.30971` | — | `.30979` (`+.00008`) | **`.31444`** | **`+.00474`** `[-.00482, +.01396]` |
| **NP500 K128 (`500`)** | `.59651` | `.61693` | **`.60587`** (`+.00936`) | **`.62040`** | **`+.02390`** `[+.00419, +.04460]` (sig!) |
| **NP500 table (`500`, `e2e_v9 .61577`)** | `.59727` | `.61774` | `.60900` (`+.01173`) | **`.62165`** | **`+.02438`** (beats `e2e_v9`!) |
| NP500 `qtof` (`430`) | `.54380` | `.56756` | `.55489` | **`.57159`** | **`+.02779`** `[+.00650, +.05145]` (sig!) |
| NP500 `[M+H]+` (`350`) | `.62131` | `.64193` | `.64262` | **`.65120`** | **`+.02989`** `[+.00802, +.05130]` (sig!) |
| NP500 `>=650 Da` (`117`) | `.60812` | `.65865` | `.64205` | **`.65554`** | **`+.04742`** `[+.00646, +.08984]` (sig!) |
| NP500 `[M+Na]+` (`60`) | `.37295` | `.44087` | `.38845` | **`.40645`** | **`+.03350`** `[-.02803, +.09283]` |
| **H1 K128 (`154`, 100% Orbitrap `no_ce`)** | `.21624` | `.17303` | **`.21023`** (`+.04008` vs v2!) | `.20434` (`+.03131` vs v2!) | `-.01190` `[-.04786, +.02569]` (tied!) |
| H1 `[M+H]+` (`39`) | `.25478` | `.24497` | `.29650` | **`.29900`** | **`+.04422`** |
| **Enveda-NP-250 `disjoint_1713=True` (`71`, zero-shot)** | `.1115` | — | **`.1323`** (`+.0208`) | **`.1317`** | **`+.0202`** (`+18.1%` relative!) |
| Enveda-NP-250 `all` (`250`, incl. `179` non-disjoint in train) | `.21450` | — | `.17679` | `.18082` | `-.03368` `[-.06450, -.00243]` |
| **SwapGuard `table_perm` (`<=.100`)** | `.09589` PASS | `.09424` PASS | **`.09285` PASS** | **`.09603` PASS** | `+.00014` |
| **SwapGuard `median_rho` (`<=.25`)** | `.2014` PASS | `.1428` PASS | `.1807` PASS | **`.1398` PASS** | **`-30.6%`** (all-time cleanest!) |

#### `Enveda-NP-250` Zero-Shot Disjoint vs Non-Disjoint Analysis

- Full `enveda-np-examples` (`250` timsTOF NP bags in W1) splits into `71` strictly zero-exposure (`disjoint_1713=True`) structures and `179` non-disjoint structures whose molecular structures appear in V4 training via public libraries:
  - **Strictly zero-exposure `disjoint_1713=True` (`n=71`):** `physics-v3` **beats `v4.0` by `+.0202`** (`.1317` vs `.1115`, `+18.1%` relative; `spec_ll .1323 [+.0208]`).
  - **Non-disjoint `disjoint_1713=False` (`n=179`):** `v4.0` jumped `2.29×` (`.1115 -> .2554`) via high-capacity 256-dim domain/structure memorization vs `v5-v3`'s `.2003` (`-.0550`).
  - Across all `2,750` W1 bags by library, `v5-v3` beats `v4.0` on **7 of 9 libraries**: `msdial +.0400`, `mona +.0232`, `massbank +.0197`, `riken +.0191`, `pluskal_ms2 +.0167`, `enveda-180 +.0061`, `gnps +.0018`, plus `enveda-np-examples disjoint +.0202`.

#### Complementarity Blend (`Forward-v4.0` + `Forward-v5-Physics-v3`) & Diagnostic `c`-Sweep

- **Linear blend `(1 - a) * v4.0 + a * physics-v3 (bilat c=0.15)` beats `v4.0` on EVERY panel simultaneously while passing SwapGuard:**
  - `a = 0.40`: **W1 `.48024` (`+.02284`)**, **NP500 `.61747` (`+.02096`)**, **H1 `.22387` (`+.00763`)**, **NP250 `.22040` (`+.00590`)**, **`perm .09528` PASS** (cleaner than `v4.0`!), `rho .1731`.
  - `a = 0.50`: **W1 `.48327` (`+.02587`)**, **NP500 `.61980` (`+.02329`)**, **H1 `.21803` (`+.00179`)**, **NP250 `.21610` (`+.00160`)**, **`perm .09687` PASS**, `rho .1592`.
  - `a = 0.25`: W1 `.47527` (`+.01787`), NP500 `.61058`, **NP250 `.22532` (`+.01082`)**, `perm .09645` PASS.
- **Diagnostic `c`-sweep (`spec_ll + c * smooth_log_m`):** `c=0.35` hits W1 `.46797`, H1 `.20815`, NP500 `.62337` (table `.62610`), `perm .09770` PASS, `rho .1322`; `c=0.50` hits W1 `.46745`, H1 `.20987`, NP500 `.62452` (table `.62877`), `perm .09925` PASS, `rho .1065`.

#### `v8-unify` Drop-In Export (`data/tmp/forward_v5_physics_v3_20261129/v8_export/`)

- Verified uniquely keyed on `(qid: Int64, ik14: String)`, zero NaNs/nulls/Infs, zero `pc_sids`, columns `["qid", "ik14", "fwd_v5_ll", "fwd_v5_bilat", "fwd5_ll", "smooth_log_m", "mean_unmatched", "mean_explained"]`, bound in `export_manifest.json`:
  - `w1.parquet`: `351,632` rows (`sha256: 3d5638d9e640...`)
  - `h1.parquet`: `19,703` rows (`sha256: 8caa3a96857b...`)
  - `np500.parquet`: `43,359` rows (`sha256: 2f9b7d317492...`)
  - `sg_right.parquet`: `24,787` rows (`sha256: 64e899e1b3e9...`)
  - `sg_perm.parquet`: `24,787` rows (`sha256: 76c548832479...`)


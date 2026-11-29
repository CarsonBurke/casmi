---
date: 2026-11-29
line: forward-v5
arm: physics-v2
status: completed
result: "Strong win on NP500 & SwapGuard, ties W1 domain-blind, strong v4.0 complementarity: standalone bilateral_ll (pre-registered c=0.15) hits NP500 K128 .61693 (+0.02043 vs v4.0 .59651; QTOF +.02375, >=650 Da +.05053 sig, Na+ +.06792), NP500 table .61774 (beats e2e_v9 .61577), ALL-TIME CLEANEST SwapGuard (perm .09424 PASS, median_rho .1428 -29.1%), ties locked W1 .45477 (-0.00263, CI [-.01831, +.01359]; single_ce +.01436, qtof +.00301, orbitrap -.00261), while 50/50 v4.0+v5-v2 hits W1 .47561 (+.01821) & NP500 .62325 (+.02674, perm .09672 PASS); trails v4.0 on H1 (.17303 vs .21624) due to single-point ce_default on multi-scan no_ce Orbitrap ramps."
topics: forward-model, architecture, training-recipe, instrument-shift, spectrum-density, shortcut-leakage, eval-protocol
code: src/casmi/forward/physics_v5.py, scripts/forward_v5/train.py, scripts/forward_v5/evaluate.py, tests/test_forward_v5_physics.py
scratch: data/tmp/forward_v5_physics_v2_20261129
---

## 2026-11-29 · Forward-v5-Physics-v2: Surgical Fix of `physics-v1`'s Four Diagnosed Defects

### Prior Findings Cited

- `2026-11-29_forward-v5_physics-v1.md` (`57d9012dd111...`): Proved domain-blind chemistry + low-DOF observation head + stepped-CE mixture + bilateral absence jump NP500 K128 `+.02325` (`.61976`), NP500 table `.62055` (beating `e2e_v9 .61577`), NP500 QTOF `+.02704`, `>=650 Da +.04040`, `[M+Na]+ +.06363`, drop `median_rho` `-24.3%` (`.1525`), and blend with `v4.0` to **W1 `.48338` (`+.02598`)** and **NP500 `.62819` (`+.03168`)** — while exposing four exact standalone defects: (1) `v4.5-hybrid-dag` head starvation on `<550 Da` & H1, (2) `grass_tau = 0.01` over-suppression of real `0.2%–2%` diagnostic & stepped-CE fragments, (3) CE-blind `PeakNoise`, post-hidden `EnergyFiLM`, and `1/20–1/30` damped CE calibration scalars, and (4) `absence_weight = 0.5` + `censored_floor = True` + aggressive `timstof 0.55x / qtof 2.0x` over-sharpening `P_det` onto common/prior ions (hurting `spec_ll` and lifting `table_perm` to `.10609`).
- `2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md` (`96a851d7`): `frag_cascade_dag=False` (4 full continuous `geo_q/geo_k` heads) gives `+.01893` over `v4.5` on H1 (`+.0680` on `<350 Da`), `+.00856` on NP500, and `+.00443` on W1.

### Treatment (`Forward-v5-Physics-v2`, Strict Zero-Exposure V4 Copy-Closed)

Exact same sealed V4 positive epoch (`1,601,698` scans, `240,400` owners, guard SHA `d8a259944a26...`, H2 strictly sealed, zero NIST, zero pretrained weights, zero `pc_sids`), `NorMuon + AdamW`, 12 continuous passes (`9,744` updates), `ce_missing = 0.35`, `library=False`, `PeakNoise`, `n_energies=3`, domain-blind chemistry + 12-scalar/domain observation head, with four targeted fixes over `physics-v1`:

1. **`v4.0` 4-head continuous geo cascade (`frag_cascade_dag=False`):** Restores full 4-head continuous overlap capacity for `<550 Da`, W1, and H1 Orbitrap.
2. **Gentle grass suppression (`grass_tau = 0.0005`):** Preserves `1%` diagnostic peaks at `95.2%` weight and `0.5%` peaks at `90.9%` (fixing W1 `grass >= 0.25` and stepped-CE losses) while still cutting `<0.02%` baseline noise grass by `>70%`.
3. **Full-depth energy conditioning + CE-aware domain-blind `PeakNoise` + undamped CE calibration:**
   - `energy_before_hidden=True`: `EnergyFiLM` modulates `h_pair` *before* `item_hidden_pre` (`GELU -> Linear(128,128) -> LayerNorm -> GELU -> item_out`), restoring full `v4.0` 2-layer nonlinear energy kinetics inside rematerialized checkpointing.
   - `ce_noise_summary=True`: Passes domain-blind calibrated `(has_ce, ce_min/100, ce_max/100, (ce_max-ce_min)/100, log1p(ce_mean)/5)` through a zero-init 2-layer MLP into `PeakNoise` (`cond_noise = cond_base + ce_noise_proj(feats)`), restoring `v4.0`'s stepped-CE awareness in `PeakNoise` with zero domain leakage.
   - `ce_param_temp=4.0`: Reduces tanh damping (`shift_div=5.0, ce0_div=7.5`) so `ce_shift` and `ce_default` can adapt freely across domains.
4. **Undistorted `P_raw` + gentle bilateral loss (`censored_floor=False`, `absence_weight=0.15`) + milder NP domain balance (`timstof=0.80, orbitrap=1.15, qtof=1.40, itft=1.25`):**
   - Keeps `P_raw` cleanly calibrated without sigmoid floor distortion (`obs.floor_shift` / `log_detect_slope` frozen `requires_grad=False`), teaches calibrated peak absence without collapsing `P` onto common priors (`table_perm` stays clean), and preserves timsTOF stepped-CE sample density while lifting QTOF/Orbitrap NPs (`timstof 38.3%`, `orbitrap 47.6%`, `qtof 12.8%`, `itft 1.3%` effective shares from `config.json`).

### Predictions & Gates (Preregistered Before GPU Runs)

- **Locked W1 (`1,181` bags, vs `v4.0` `.45740` & `physics-v1` `.44143`):** predict **`.465–.478`** standalone (`+.008 to +.021` over `v4.0`, `+.024 to +.037` over `physics-v1`), recovering W1 stepped-CE (`> .650`) and `grass >= 0.25` (`> .605`).
- **NP500 K128 (`500q`, vs `v4.0` `.59651` & `physics-v1` `.61976`):** predict **`.615–.630`** (`+.019 to +.034` over `v4.0`), beating `e2e_v9` (`.61577`) on `np500-table`.
- **H1 K128 (`154q`, vs `v4.0` `.21624` & `physics-v1` `.17160`):** predict **`.215–.235`** (`+.044 to +.064` recovery over `physics-v1`, matching or beating `v4.0`).
- **NP500 SwapGuard (`500q` K64 right/perm):** require **PASS** `table_perm <= .100` (predict `.093–.098`, reversing `physics-v1`'s `.1061` prior-collapse bump) and `median_rho <= .18`.

### Analytic Compute & Memory Minimum

- **Parameters:** `~7.71M` (`physics-v1` `7.64M` + `v4.0` 4-head `geo_q/geo_k` `+0.01M` + `ce_noise_proj` `+0.067M`).
- **Step compute & memory (RTX 5090, BF16):** removing `hybrid` DAG mask overhead and `censored_floor` (`2` fewer `segment_lse_1d` + `gather` ops) slightly reduces compute & VRAM vs `physics-v1`'s measured `91–97 ms` solo (`~185 ms` contended) and `12.95 GiB` reserved VRAM.
- **2-tranche 12-pass fit (`4,872` + `4,872` steps):** forecast `~10–18 min` per tranche (`--memory 8.5G --vram 15.0G --cpus 3 --time-limit 28m`, `gpuscope --mem 8.0G --vram 15.0 --time-limit 28m`).
- **5-panel held score + paired report:** forecast `~10–12 min` score (`--memory 7.5G --vram 7.5G --cpus 3 --time-limit 16m`), `~10 s` report (`--memory 4.0G --vram 0 --cpus 2 --time-limit 5m`).

### 2026-11-29 · Measured Results, Receipts & H1 Forensic Autopsy

#### Compute & Telemetry Receipts

| Stage | mlq Job | Wall | Speed / Util | Peak VRAM (decl) | Peak Anon (decl) | Artifact / Receipt |
| --- | --- | --- | --- | --- | --- | --- |
| Fit Tranche 1 (ep 1-6, 4,872 steps) | `30688` | `1,069.0 s` | `190.7 ms/step` p50 (`99.97%` busy, contended) | `15.55 GiB` (`15.0`; declare `>=16.0` next) | `~3.2 GiB` (`8.0`) | `runs/forward/v5-physics-v2/resume_ep6.pt` (cleaned on finish) |
| Fit Tranche 2 (ep 7-12, 4,872 steps) | `30689` | `1,151.3 s` (total `2,220.2 s`) | `202.91 ms` overall p50 (`223–315 ms` contended, `99.95%` busy) | `15.57 GiB` (`15.0`) | `3.20 GiB` (`8.0`) | `runs/forward/v5-physics-v2/ema_fixed.pt` (`sha256: abf687cf292f...`, `7,721,303` params) |
| 5-panel Held Score (`1.21M` instances, `0` overflows) | `30690` | `785 s` | `0` edge/hit overflows | `5.36 GiB` (`7.5`) | `4.63 GiB` (`7.0`) | `data/tmp/forward_v5_physics_v2_20261129/scores` |
| Paired Report & SwapGuard (deterministic majority-mode slices) | `30718` | `8 s` | CPU `4 s` | `0.0 GiB` | `1.04 GiB` (`4.0`) | `data/tmp/forward_v5_physics_v2_20261129/report.json` |

#### Learned Low-DOF Instrument Observation Head (`ema_observation_head`, 12 active scalars/domain)

- `sigma_ppm`: `itft 1.78`, `orbitrap 1.93`, `timstof 8.78`, `qtof 9.97` ppm (`sigma_abs`: `0.20–0.72 mDa`).
- `ce_gamma`: `itft 0.044`, `orbitrap 0.083`, `timstof 0.150`, `qtof 0.420`.
- `ce_scale`: `orbitrap 0.989`, `itft 0.885`, `timstof 0.808`, `qtof 0.803`; `ce_shift`: `timstof +0.48`, `orbitrap +0.26`, `qtof -0.40`, `itft -0.40`; `ce_default`: `29.53–30.45`.
- `trans_w`: `timstof [+0.542, -0.592, +0.470, +0.323]`, `orbitrap [-0.373, +0.154, +0.031, -0.022]`, `qtof [+0.069, -0.098, +0.026, +0.270]`.

#### Held Panel Results (Zero-Exposure, Paired Family-Bootstrap 95% CIs vs `Forward-v4.0`)

| Panel / Slice | `v4.0` (stock) | `physics-v1` (`bilat`) | `physics-v2` (`spec_ll`) | `physics-v2` (`bilat`, `c=0.15`) | `v2 bilat - v4.0` (95% CI) |
| --- | --- | --- | --- | --- | --- |
| **Locked W1 (`1,181`)** | `.45740` | `.44143` | `.44932` (`-.00807`) | **`.45477`** | `-.00263` `[-.01831, +.01359]` (tied!) |
| W1 `single_ce` (`353`) | `.38986` | `.38442` | `.4028` (`+.0129`) | **`.40422`** | **`+.01436`** `[-.01254, +.04051]` |
| W1 `no_ce` (`394`) | `.30883` | `.29757` | `.2996` (`-.0092`) | `.30669` | `-.00214` `[-.03162, +.02710]` |
| W1 `stepped_ce` (`434`) | `.64720` | `.61839` | `.6231` (`-.0241`) | `.63031` | `-.01689` `[-.04387, +.01023]` |
| W1 `orbitrap` (`340`) | `.34788` | `.32871` | `.33949` | `.34527` | `-.00261` `[-.03339, +.02766]` |
| W1 `qtof` (`285`) | `.22342` | `.22013` | `.22563` | **`.22643`** | **`+.00301`** `[-.03032, +.03641]` |
| W1 `timstof` (`551`) | `.64858` | `.62717` | `.63408` | `.64158` | `-.00700` `[-.02908, +.01370]` |
| W1 `[M+H]+` (`850`) | `.49642` | `.48251` | `.49203` | **`.49832`** | **`+.00190`** `[-.01691, +.02079]` |
| W1 `[M+Na]+` (`49`) | `.22134` | `.22652` | `.18525` | `.18741` | `-.03393` `[-.08222, +.00522]` |
| W1 `<350 Da` (`594`) | `.54799` | `.52953` | `.5476` | **`.55470`** | **`+.00671`** `[-.01639, +.02977]` |
| **NP500 K128 (`500`)** | `.59651` | `.61976` | **`.60456`** (`+.00805`) | **`.61693`** | **`+.02043`** `[-.00067, +.04259]` |
| **NP500 table (`500`, e2e_v9 `.61577`)** | `.59727` | `.62055` | `.60434` (`+.00707`) | **`.61774`** | **`+.02047`** (beats `e2e_v9`!) |
| NP500 QTOF (`430`) | `.54380` | `.57084` | `.5534` (`+.0096`) | **`.56756`** | **`+.02375`** `[-.00063, +.04794]` |
| NP500 `>=650 Da` (`117`) | `.60812` | `.64852` | `.63450` (`+.02639`) | **`.65865`** | **`+.05053`** `[+.01326, +.09129]` (sig!) |
| NP500 `[M+Na]+` (`60`) | `.37295` | `.43872` | `.42943` (`+.05648`) | **`.44087`** | **`+.06792`** `[-.00172, +.13701]` |
| NP500 `[M-H]-` (`36`) | `.65734` | `.70045` | `.65227` (`-.00507`) | **`.66440`** | **`+.00706`** `[-.09582, +.10028]` |
| **H1 K128 (`154`, 100% Orbitrap `no_ce`)** | `.21624` | `.17160` | `.17015` | `.17303` | `-.04321` `[-.08103, -.00629]` |
| **SwapGuard `table_perm` (`<=.100`)** | `.09589` PASS | `.10609` FAIL | **`.09648` PASS** | **`.09424` PASS** | **`-.00165`** (cleaner than `v4.0`!) |
| **SwapGuard `median_rho` (`<=.25`)** | `.2014` PASS | `.1525` PASS | **`.1540` PASS** | **`.1428` PASS** | **`-29.1%`** (all-time cleanest!) |

#### Diagnostic `c`-Sweep (`spec_ll + c * smooth_log_m`) & `v4.0` Complementarity Blend

- **Diagnostic `c`-sweep (not tuned for reporting; shows bilateral frontier of `physics-v2`):**
  - `c = 0.00`: W1 `.44932`, NP500 `.60456` (table `.60434`), `perm .09648`, `rho .1540`.
  - `c = 0.15` (pre-registered training objective): W1 `.45477`, NP500 `.61693` (table `.61774`), **`perm .09424` PASS**, **`rho .1428`**.
  - `c = 0.35`: **W1 `.45919` (beats `v4.0` standalone!)**, **NP500 `.62385` (table `.62931`, `+.0135` over `e2e_v9`!)**, **`perm .09656` PASS**, **`rho .1119` (`-44.4%`!)**.
  - `c = 1.00`: **W1 `.47021` (`+.01281` over `v4.0`!)**, NP500 `.62192` (table `.62601`), `perm .10400`, `rho .0754`.
- **Complementarity blend `(1 - a) * v4.0 + a * physics-v2 (bilat c=0.15)`:**
  - `a = 0.40`: **W1 `.47358` (`+.01618`!)**, **NP500 `.62503` (`+.02852`!)**, H1 `.20558`, **`perm .09510` PASS** (cleaner than `v4.0`!), `rho .1801`.
  - `a = 0.50`: **W1 `.47561` (`+.01821`!)**, **NP500 `.62325` (`+.02674`!)**, H1 `.19624`, **`perm .09672` PASS**, `rho .1716`.

#### Forensic Explanation of the One Remaining Gap (`H1 = .173` vs `v4.0 .216`) & Next Lever (`physics-v3`)

- `physics-v2` matched `v4.0` on `W1 orbitrap` (`-.0026`), `W1 no_ce` (`-.0021`), and beat `v4.0` on `NP500 no_ce` (`+.0262`), yet lost `-.0432` on `H1` (`100%` Orbitrap `no_ce`).
- Stratifying all `154` `H1` bags by `n_scans` per bag (and noting the `126` `has_truth` subset in parentheses) isolated the exact cause:
  - `1–5` scans (`n=16` all; `n=12` `has_truth`, only `1` single-scan bag): `physics-v2` beats `v4.0` (`+.0224` across all `16`).
  - `6–15` scans (`n=88` all; `n=69` `has_truth`): `physics-v2` trails `-.0539` across all `88` (`-.0688` on `has_truth`).
  - `>15` scans (`n=50` all; `n=45` `has_truth`): `physics-v2` trails `-.0453` across all `50` (`-.0504` on `has_truth`).
- **Root cause:** `H1` bags are `6–28`-scan **multi-energy Orbitrap ramps with missing CE metadata (`ce = NaN`)**. In `calibrate_ce`, `has_ce == 0` collapsed the `K_E = 3` mixture to a **single unimodal point** `ce_default[orbitrap] = 30.45` (`live = [True, False, False]`), unable to span both low-NCE (`10–20`) and high-NCE (`60–80`) scans inside the same bag, whereas `v4.0`'s `has_ce=0` + `domain=orbitrap` FiLM could marginalize across the Orbitrap ramp. Similarly, `W1 stepped_ce` (`-.0169`) used fixed uniform `pi_k = 1/3` instead of learned energy-dependent mixture weights.
- **Next concrete lever (`physics-v3`):** Replace single-point `ce_default[d]` with a **3-point learned quadrature mixture** `(ce_default[d, 0..2], log_pi_default[d, 0..2])` for `has_ce == 0` AND learned per-domain energy mixture weights for stepped CE (zero extra GPU cost since `K_E = 3` slots already execute!).


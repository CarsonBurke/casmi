---
date: 2026-11-27
line: codex-fwd-cascade
arm: casreadout-v1
status: completed
result: "CasReadout-v1 COMPLETE (Stage 1B+1C PASS, Stage 2 dual CLOSED): linear Stage 1B v40_rich_posonly (W1d .34105 +.0255 SIG+, NP500 .62726, perm .09764) + selfperm_hi (H1 .22137, hvy .11140, perm .09904, rho .1640) win standalone (50/50 perm .09650, H1 .22428); Stage 2 dual v4.0+v4.5 closed (all 4 dual arms fail perm .1006-.1025 & hurt H1 .200-.207; independent v4.5 passes perm .09807 but averaging v40+v45 fails perm .103-.105 via shared bias); Stage 1C minor-peak reweighting loses standalone (-.013 to -.027 W1d) due to frozen major-peak SNR dilution YET ro_v40_minor_log_posonly (perm .09987, rho .1639 PASS) is #1 orthogonal to E2E (E2E+minor_log: NP500 .63363 +.0092, H1 .24586 +.0058 over lin_blend; E2E+add_pos_log25 W1d .40799 +.0136), validating DiffFrag end-to-end minor-peak training."
topics: forward-model, neural-ranker, shortcut-leakage, ranker-gbdt, eval-protocol
code: scripts/fwd_cascade/export_v4_peaks.py, scripts/fwd_cascade/casreadout.py, tests/test_casreadout.py
scratch: data/tmp/casreadout_v1_20261127
---

# 2026-11-27: `CasReadout-v1` — V4 Zero-Exposure Per-Peak Cross-Candidate Neural Readout over Frozen `Forward-v4`

## Prior Findings Cited

- `2026-10-05_legacy_forward-per-peak-readout-trained-out-of-fold-on-the-stage-2.md`: Legacy `readout.pt` (`8 -> 32 -> 32 -> 1`, 1,409 params, trained listwise on leaked `fwd-v2` peak densities `dens.npy`) gained `+0.067` on W1 NP, `+0.026` on unseen E180, and `+0.0115` stage-2 headline (`43.6%` of legacy `ranker_s2` gain).
- `2026-11-27_lead_h1-autopsy-and-h2-freeze.md`: Sealed zero-shot `H2` read (`407` Q) showed `Stage2-v5.3` (`capped_prior_k128_s1 = .65002`) edging legacy `stage2_score` (`.64278`) overall, yet trailing slightly on `H2-EnvedaExt` (`.8515 vs .8561`) despite stronger standalone physics (`E2E .828 vs omni .810`, `Fwd-v4 .757 = Fwd-v2 .757`) because `Stage2-v5.3` lacks a per-peak neural readout; also showed `100%` of `Forward-v4.0`'s `-.0064` gap to `Fwd-v2` on `H2` was `[M+Na]+` (`-.0493`), where `Forward-v4.5-hybrid-dag` (`2026-11-27_codex-fwd-cascade_v45-hybrid-dag.md`) achieved `2.25x` `Fwd-v2` on `H1 Na+`.

## Stage 1 Design (Strictly Zero-Exposure, ZERO Touch of `H2`)

1. **Zero-FLOP-overhead per-peak export (`scripts/fwd_cascade/export_v4_peaks.py`):** Extracts exact gate-free per-peak log-densities `u + log_range` (`dens.npy`, `fp16`) and learned `PeakNoise` logits (`noise.npy`, `fp16`) directly from `_edge_op` (`match_likelihood(..., peak_signal=True)`) over all 5 pre-staged native panels (`w1` `351k` rows, `h1-k128`, `np500-k128`, `np500-table`, `np500-table_perm`; `< 180 MB` disk total) for frozen `Forward-v4-cascade` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`).
2. **3-Arm 5-Fold Scaffold-Family OOF Readout Ablation on W1 K128 (`scripts/fwd_cascade/casreadout.py`, `< 30 s` GPU):**
   - **Arm A (`v40_classic8`):** Exact legacy 8-feature architecture (`8 -> 32 -> 32 -> 1`, 1,409 params) on V4-clean `v4.0`.
   - **Arm B (`v40_rich`):** Permutation-equivariant cross-candidate peak physics (`best`, unique-explainer `second_best` runner-up margin, finite-explainer `z_peak`, within-formula `fbest` & `f_reach`, continuous `log_idf`, `PeakNoise` logit + sigmoid, + 8 peak/adduct/mass descriptors `[mz/pmz, nl/100, rel_int, iso13C, is_neg, is_na, is_cl, log_pmz]`; `19 -> 48 -> 48 -> 1`, ~3.4k params).
   - **Arm B2 (`v40_rich_contrast`):** Strictly contrast-centered / complexity-invariant variant (drops uncentered `sigmoid(d)` and `tanh(d/8)` AND mean-centers per-peak corrections across valid candidates at every peak `p` so `n_frags` cannot leak on `NP500/table_perm`).
3. **Stage 2 Gate:** Only if Stage 1 wins cleanly on W1 disjoint OOF and passes `NP500/table_perm <= 0.100`, `Spearman rho <= 0.25`, export `Forward-v4.5-hybrid-dag` peaks (`~8.5 min` GPU) and train **Arm C (`dual_v40_v45_rich` / `dual_v40_v45_contrast`)** for peak-by-peak continuous-geo + exact-DAG arbitration.

## Analytic Cost & Falsifiable Predictions (Pre-Run)

- **Compute & Memory Estimate (anchored to `mlq 27494`):**
  - Peak export across all 5 pre-staged panels: `~8.3 min` (`500 s`) GPU, analytic minimum `~450 s` (same pre-staged CUDA-graphed tiles as `27494`), peak VRAM `4.2 GiB`, peak anon `4.5 GB` -> declare `--memory-max 7G --vram 7` (`18m` limit, Priority 2).
  - 3-arm × 5-fold readout fit + eval on GPU-resident `fp16` tables (`< 0.6 GiB` VRAM): `~25 s` GPU.
  - **Total Stage 1:** **`~8.8 GPU-min`**.
- **Predictions:**
  1. `v40_classic8` lifts standalone `Forward-v4.0` by **`+0.025 to +0.045`** on W1 disjoint / NP and **`+0.015 to +0.030`** on `NP500/table` (`.5973` -> `~.615–.625`).
  2. `v40_rich` beats `v40_classic8` by **`+0.008 to +0.018`** standalone via within-formula contrast + `PeakNoise` + runner-up margin + adduct gating.
  3. If `v40_classic8` or `v40_rich` creeps toward `table_perm = 0.100` via `n_frags` complexity leakage, `v40_rich_contrast` will hold **`table_perm <= 0.095`** and **`Spearman rho <= 0.18`** while retaining `>= 90%` of the right-spectrum gain.

## 2026-11-27 Stage 1 & Stage 1B Results (`mlq 27785`, `mlq 27795`)

### Measured Compute vs Analytic Estimate

- **Stage 1 (`mlq 27785`, commit `39acd667`, exit 0):** `550 s` total (`378 s = 6.3 min` across all 5 `Forward-v4.0` peak exports — `w1` `139.5 s` / `124.7 MB`, `h1-k128` `58.3 s` / `18.0 MB`, `np500-k128` `68.4 s` / `30.9 MB`, `np500-table` `55.8 s` / `17.4 MB`, `np500-table_perm` `56.2 s` / `16.7 MB` — beating the `500 s` estimate; plus `149 s` across 3 × 5-fold arms), peak anon `3.6 GiB`, peak VRAM `8.6 GiB` (above the `7 GiB` declaration during training; raised to `--vram 10` for Stage 1B). Cached at `data/tmp/casreadout_v1_20261127/peaks_v40/`.
- **Stage 1B (`mlq 27795`, commit `7f369d34`, exit 0):** Reused cached `peaks_v40/` (zero re-export!), `271 s` (`4.5 min`) across 5 × 5-fold arms (`37–84 s` / arm), peak anon `2.4 GiB` (48% of `5 GiB`), peak VRAM `8.0 GiB` (80% of `10 GiB`), GPU busy `84%`. Each 5-fold checkpoint is `81 KB` (`3,363` params / fold).

### Root-Cause Diagnosis of Stage 1 `table_perm = 0.1077–0.1096` Failure

- **Why ALL 3 unregularized Stage 1 arms (`v40_classic8`, `v40_rich`, `v40_rich_contrast`) failed `table_perm <= 0.100`:**
  - Prediction #3 (`v40_rich_contrast` holding `table_perm <= 0.095`) was **falsified** (`0.10859`), exposing a deeper physics mechanism: because `sum_i p_i = 1` over each candidate's predicted fragments, a sparse fragmenter (`N_frags ~ 200`, low `hit_rate`) has `+2.3` nats higher per-hit density `d_cp` on any random peak collision than a dense fragmenter (`N_frags ~ 2000`, high `hit_rate`).
  - On `NP500/table_perm`, true NP molecules have lower `hit_rate` than synthetic PubChem decoys (`hit_rate` alone gives `perm_MRR = 0.0839`). Scalar `fwd_ll` balances hit count (`mean corr(fwd_ll, hr) = +0.491` on `table_perm`) against `-log N_frags` density-per-hit, staying clean (`table_perm = 0.09589`).
  - Unregularized 20-epoch `CasReadout` penalized weak hits while rewarding sharp `d - best_p`, flipping `mean corr(score, hr)` on `NP500/table_perm` from **`+0.491` to `-0.023` (`classic8`), `-0.219` (`rich`), `-0.233` (`rich_contrast`)** (`mean corr(res, hr) = -0.35 to -0.46`, `82–88%` of queries negative!), creating a sparse-fragmenter (`1/N_frags`) shortcut. Even simple residual damping `fwd_ll + 0.25 * (ro_rich - fwd_ll)` restored `table_perm = 0.09830 PASS` at `NP500/table = 0.62246` (`+0.0252`).

### Stage 1 & Stage 1B Full Scorecard (Zero `H2` Touch, 5-Fold W1 Scaffold-Family OOF)

| Arm (`3,363` params / fold unless noted) | `W1 disj` (delta vs `fwd_ll`) | `W1 NP` | `NP500/table` | `NP500/k128` | `table_perm` (`<=.100`) | `rho` (`<=.25`) | `H1 all` | `H1 heavy` | `H1 Na+` | `H1 neg` |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline `Forward-v4.0` (`fwd_ll`) | `.31556` | `.21384` | `.59728` | `.59651` | `.09589` PASS | `.1957` PASS | `.21624` | `.07999` | `.12942` | — |
| `v40_classic8` (1,379 p, 20 ep) | `.34349` (`+.02792` SIG+) | `.28347` | `.62982` | `.62709` | `.10956` FAIL | `.2104` | `.21774` | `.08727` | `.12904` | `.20233` |
| `v40_rich` (20 ep) | `.34775` (`+.03219` SIG+) | `.30053` | `.63092` | `.63141` | `.10773` FAIL | `.2233` | `.22401` | `.09426` | `.13315` | `.21552` |
| `v40_rich_contrast` (20 ep) | `.34689` (`+.03133` SIG+) | `.30584` | `.62367` | `.62270` | `.10859` FAIL | `.2464` | `.22537` | `.10100` | `.13347` | `.22150` |
| `v40_rich_reg` (12 ep, `a1=1`, `0.005*l2`) | `.34662` (`+.03106` SIG+) | `.28763` | `.63342` | `.63394` | `.10164` FAIL | `.2038` | `.21415` | `.09045` | `.14649` | `.19521` |
| `v40_rich_hitorth` (`+1.5*neg_hr_pen`) | `.34324` (`+.02768` SIG+) | `.26295` | **`.63794`** | **`.63533`** | `.10155` FAIL | `.1905` | `.21310` | `.07903` | `.13414` | `.19255` |
| `v40_rich_selfperm` (`lambda=0.15`) | `.34314` (`+.02758` SIG+) | `.26501` | `.63094` | `.62939` | `.10237` FAIL | **`.1593`** | `.22121` | `.10478` | `.13563` | `.20973` |
| **`v40_rich_posonly`** (`softplus*sup_any`) | **`.34105`** (`+.02549` SIG+ `[+.0165,+.0349]`) | **`.27068`** | **`.62726`** | **`.62388`** | **`.09764` PASS** | **`.1703` PASS** | `.21441` | `.09796` | `.13868` | `.19328` |
| **`v40_rich_selfperm_hi`** (`lambda=0.50`) | **`.34174`** (`+.02618` SIG+ `[+.0167,+.0357]`) | `.26396` | `.62365` | `.61815` | **`.09904` PASS** | **`.1640` PASS** | **`.22137`** | **`.11140`** | **`.13911`** | **`.21390`** |
| **50/50 Blend (`posonly + selfperm_hi`)** | **`.34229`** (`+.02673`) | `.26608` | `.62362` | `.61939` | **`.09650` PASS** | **`.1893` PASS** | **`.22428`** | **`.11148`** | — | — |

### Complementarity with `E2E` (Unfitted `z(e2e) + 0.5 * z(fwd)` Check)

- **`W1 disjoint`:** `e2e` `.39087` -> `+ fwd_ll` `.39402` (`+.00315`) -> **`+ ro_v40_rich_posonly` `.40049` (`+.00962`, 3.1x scalar `fwd_ll` lift!)** / **`+ ro_blend` `.40022` (`+.00620` over `e2e + fwd_ll`)**.
- **`NP500/table`:** `e2e` `.62536` -> `+ fwd_ll` `.62154` (`-.00382`, scalar `fwd_ll` hurt!) -> **`+ ro_blend` `.62797` (`+.00643` over `e2e + fwd_ll`, `+.00261` over `e2e`)** / `+ ro_posonly` `.62791`.
- **`H1-k128`:** `e2e` `.21063` -> `+ fwd_ll` `.23187` -> **`+ ro_selfperm_hi` `.23629` (`+.00442` over `e2e + fwd_ll`)** / `+ ro_blend` `.23422`.

### Ready-to-Use Stage 1B Outputs for `Stage2-v5.4` (`7e6aa6a2`)

- Directory: `data/tmp/casreadout_v1_20261127/stage1b/`
  - Parquets (`bag_id, qid, ik14, fwd_ll, ro_v40_rich_posonly, ro_v40_rich_selfperm_hi, ...`): `w1_oof_readout.parquet`, `np500-table_readout.parquet`, `np500-table_perm_readout.parquet`, `np500-k128_readout.parquet`, `h1-k128_readout.parquet`.
  - 5-fold checkpoints (`81 KB` each): `casreadout_v40_rich_posonly.pt`, `casreadout_v40_rich_selfperm_hi.pt`.
- **Stage 2 Gate PASSED:** Ready on parent green light to export `Forward-v4.5-hybrid-dag` peaks (`~6.3 min` GPU) and train dual-physics `dual_v40_v45_posonly` + `dual_v40_v45_selfperm_hi` (`~2 min` GPU) targeting `[M+Na]+` and `>=550 Da`.

## 2026-11-27 Stage 2 Dual Falsification (`mlq 27805/27807/27810/27812`) & Stage 1C Minor-Peak Discovery (`mlq 27814`)

### Stage 2 Dual `v4.0 + v4.5-hybrid-dag` — CLOSED (Clean Falsification)

- **Compute:** `v4.5-hybrid-dag` peak export (`mlq 27805`, `444 s`, `3.4 GiB` anon, `4.7 GiB` VRAM, cached at `peaks_v45/`); dual readout fit (`mlq 27807`, `544 s`, `2.3 GiB` anon, `10.1 GiB` VRAM, commit `503fb5df`); stronger L2 control (`mlq 27810`, `136 s`, `2.2 GiB` anon, `10.1 GiB` VRAM, commit `d0b4cff4`); independent `v4.5` causal test (`mlq 27812`, `170 s`).
- **Results & Mechanism:**
  - Every joint `dual_v40_v45_*` arm jumped standalone on W1/NP500 (`dual_v40_v45_posonly`: `W1 disj = .35834` `+.0428 SIG+`, `W1 NP = .29864`, `NP500/table = .63976`, `rho = .1589`), **but ALL 4 joint dual arms failed `table_perm <= 0.100` (`.10056`, `.10254`, `.10158`, `.10252`) AND regressed `H1` (`.2000–.2069` vs `v40` `.2162` and `v40_blend` `.2243`)**, because `v4.5` itself has lower `H1` (`.1973`) and exposing cross-model disagreement `(d1, d2, d2-d1)` creates a molecular-topology fingerprint on permuted spectra.
  - Independent `v4.5` causal test (`mlq 27812`, `stage2_v45indep/`) passed SwapGuard standalone (`v45_posonly`: `W1 disj .34314`, `NP500 .61973`, `perm .09807 PASS`, `H1 .2099`, `H1 Na+ .1643`), yet averaging `0.5 * ro(v4.0) + 0.5 * ro(v4.5)` STILL jumped to `table_perm = .1033–.1049 FAIL` (averaging cancels zero-mean noise while boosting shared NP-vs-synthetic bias by `sqrt(2)`!).
  - **Decision:** Close Stage 2 dual without promotion; Stage 1B single-model `v4.0` (`dc04ab4c`, ZERO extra Kaggle forward pass!) remains the clean standalone winner.

### Stage 1C Minor-Peak Un-Burying Falsifier (`mlq 27814`, commit `316ce4a6`, `574 s`, `2.4 GiB` anon, `8.0 GiB` VRAM)

- **Hypothesis:** Raw-peak miss autopsy showed near-isomers are separated by `0.1–0.9%` minor peaks (`w_p = 0.001–0.009`) buried `50x–150x` under shared major peaks. Tested replacing linear `w_p` in `CasReadout-v1` with `w**0.35` (`minor_sqrt`), `log1p(w/0.002)` (`minor_log`), and `log1p(w/0.002) / sqrt(reach + 0.05)` (`minor_idf`) + `log(w + 1e-5)` feature on cached `peaks_v40/`.

| Arm (`3,411` params/fold, `peaks_v40/`) | `W1 disj` | `NP500/table` | `table_perm` | `rho` | `H1 all` | `H1 hvy` | `H1 Na+` | `E2E+arm` W1d (`alpha=1`) | `E2E+arm` NP500 | `E2E+arm` H1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline `fwd_ll` | `.31556` | `.59728` | `.09589` PASS | `.1957` | `.21624` | `.0800` | `.1294` | `.39436` | `.62443` | `.24552` |
| Stage 1B `lin_blend` (`posonly+selfperm_hi`) | **`.34229`** | `.62362` | **`.09650` PASS** | `.1893` | **`.22428`** | **`.1115`** | `.1392` | `.40706` | `.63202` | `.24011` |
| `v40_minor_sqrt_posonly` (`w**0.35`) | `.32413` | `.61695` | `.09970` PASS | `.1789` | `.20330` | `.0961` | **`.1462`** | — | — | — |
| `v40_minor_sqrt_selfperm_hi` | `.31443` | `.61623` | `.10277` FAIL | `.1818` | `.20370` | `.0967` | `.1384` | — | — | — |
| **`v40_minor_log_posonly`** (`log1p(w/.002)`) | `.32756` | `.62102` | **`.09987` PASS** | **`.1639`** | `.19846` | `.0950` | **`.1460`** | `.40471` | **`.63363`** | **`.24586`** |
| `v40_minor_log_selfperm_hi` | `.32077` | `.61860` | `.10208` FAIL | `.1762` | `.20280` | `.0960` | `.1383` | — | — | — |
| `v40_minor_idf_posonly` | `.32481` | `.61638` | `.10066` FAIL | `.1708` | `.21044` | `.0944` | `.1334` | `.40352` | `.62983` | `.24128` |
| `v40_minor_idf_selfperm_hi` | `.32209` | `.61134` | `.10514` FAIL | `.2088` | `.21150` | `.0925` | `.1327` | — | — | — |
| `add_pos_log25` (`0.75*pos + 0.25*minor_log`) | `.34218` | `.62684` | **`.09761` PASS** | `.1802` | `.21460` | `.0960` | `.1390` | **`.40799`** | `.62970` | `.23814` |
| **`add_bl_idf25`** (`0.75*lin_bl + 0.25*idf`) | `.34154` | `.62479` | **`.09587` PASS** | `.1822` | `.21983` | `.1095` | `.1389` | `.40760` | `.63327` | `.24294` |

- **Key Scientific Finding (Standalone vs `E2E` Orthogonality Paradox):**
  1. **Standalone**, replacing linear `w_p` with `w**0.35` / `log1p` / `idf` drops `-.013 to -.027` W1 disjoint because `w_p` is already `intensity**0.5` and frozen `Forward-v4.0` was trained under linear `w_p` NLL (starving `0.1–0.9%` peaks of gradients while major peaks carry highest SNR).
  2. **Fused with `E2E` (`alpha = 1.0`, zero fitting)** — where `E2E` ALREADY resolves major backbone peaks — **`ro_v40_minor_log_posonly` (`table_perm = .09987 PASS`, `rho = .1639 PASS`) is the #1 MOST ORTHOGONAL forward feature across ALL arms**, jumping `E2E + minor_log` to **`.63363` NP500/table (`+.00920` over `E2E + fwd_ll`, `+.00161` over `lin_blend`)** AND **`.24586` H1 (`+.00575` over `lin_blend`, the ONLY readout beating `E2E + fwd_ll = .24552` on H1!)**, while additive `0.75*lin + 0.25*minor_log` hits **`.40799` W1 disjoint (`+.01363` over `E2E + fwd_ll`!)**.
  3. **Actionable Implication:**
     - **Immediate `Stage2-v5.4` serving asset (ZERO extra forward pass, `243 KB` total):** Give `Stage2-v5.4` BOTH linear (`stage1b/ro_v40_rich_{posonly,selfperm_hi}`) AND minor-peak (`stage1c_minor/ro_v40_minor_log_posonly`) features!
     - **High-ceiling next architecture (`DiffFrag`):** Directly confirms why frozen `Forward-v4` minor peaks help `E2E` yet suffer `-.015` standalone noise — motivating end-to-end contrastive / minor-peak gradient flow into `Forward-v4` (`DiffFrag`)!

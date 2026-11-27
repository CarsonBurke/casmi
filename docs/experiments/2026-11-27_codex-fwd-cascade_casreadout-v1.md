---
date: 2026-11-27
line: codex-fwd-cascade
arm: casreadout-v1
status: completed
result: "CasReadout-v1 Stage 1+1B PASS SwapGuard: v40_rich_posonly W1 disj .34105 (+.02549 SIG+), NP500/table .62726 (+.0300), perm .09764 / rho .1703 PASS; v40_rich_selfperm_hi W1 disj .34174 (+.02618 SIG+), NP500 .62365, perm .09904 / rho .1640 PASS, H1 .22137 (heavy .11140 +.0314); 50/50 blend W1 disj .34229, NP500 .62362, perm .09650 / rho .1893 PASS, H1 .22428, and beats scalar fwd_ll by +.0062–.0065 when z-fused with E2E on W1 disj & NP500."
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

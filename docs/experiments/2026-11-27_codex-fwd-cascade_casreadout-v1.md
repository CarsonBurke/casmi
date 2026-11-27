---
date: 2026-11-27
line: codex-fwd-cascade
arm: casreadout-v1
status: running
result: unknown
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

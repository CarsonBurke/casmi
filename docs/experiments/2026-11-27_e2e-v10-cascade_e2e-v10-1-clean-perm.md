---
date: 2026-11-27
line: e2e-v10-cascade
arm: e2e-v10-1-clean-perm
status: running
result: unknown
topics: architecture, omni, neural-ranker, training-recipe, shortcut-leakage, np-chemistry, instrument-shift, eval-protocol
code: src/casmi/isoformer/serve.py, src/casmi/isoformer/kaggle_serve.py, src/casmi/forward/cascade.py, tests/test_omni_cascade_e2e.py
runs: runs/isoformer/e2e-v10-1-cascade-clean-perm
scratch: data/tmp/e2e_v10_1_clean_perm_20261127/
---

## 2026-11-27 · Pre-Run Registration: `IsoFormer-E2E v10.1-clean-perm` + Kaggle Serving Wiring

### Prior Evidence Checked (`casmi.records find`)
- `2026-11-27_e2e-v10-cascade_omni-v5-cascade.md`: `E2E v10-Cascade` (`Omni-v5-Cascade` + coupled `--ce-dropout 0.50` + `--p-max-eval 256`) shattered every standalone & W1 fusion ceiling (`NP500-K128 .67070`, `H1-K128 .26690` / heavy `.23007` / minor `.22990`, `W1 ALL .48487` / `no_exact .41406` / `disjoint_1713 .41059` / `C3 Brier .16665`, `Held-Native .88749 / NLL .81096`, `strict_2736 oof_full2q .63705`, `disjoint_1713 oof_noprov .48143`), with one watch item: `np500/table_perm = .10674` (`95% CI [.0868, .1294]` vs uniform `.10103`; `ll_perm = .09405 PASS`, `median_rho_r_iso = .2000 PASS`).
- Autopsy on `27651` parquets vs `E2E v7`: because `Omni-v5-Cascade`'s `omni_r_cell` is much stronger (`NP500 .6335`), `v10` raised `omni_r_scale` `+58%` (`0.126 -> 0.199`) and lowered `med(w_ll)` `-27%` (`1.306 -> 0.954`), pushing `std(r_iso)/std(ll_weighted)` on `table_perm` from `0.999 -> 1.312`. Scaling `r_iso` by `0.35x` in zero-retrain counterfactual BOTH raised `right` (`+.0025` to `.65181`) AND cut `perm` to `.10101` (exact uniform random floor).

### Intervention (Exact 2-Hyperparameter Clean-Perm Upgrade + Kaggle Wiring)
1. **Training recipe (`v10.1` vs `v10`):**
   - Raise `--omni-r-dropout 0.50 -> 0.65` (curbing `omni_r_scale` crutch toward `~0.12` and preserving `w_ll ~ 1.2–1.3`).
   - Raise `--gauge-weight 0.12 -> 0.18` (stronger candidate-prior zero-gauge pinning on `r_iso`).
   - All other hyperparameters, sealed donor plan (`3f270ddd`), backbone (`Omni-v5-Cascade ema_5176.pt`), `3,000` steps, coupled `--ce-dropout 0.50`, static buckets, and `--p-max-eval 256` held 100% identical to `v10`.
2. **Kaggle serving wiring (`serve.py`, `kaggle_serve.py`):**
   - Forward `allow_tuned_backbone` and optional `p_max_eval` from `omni.json` through `kaggle_serve.run` -> `serve.score_packed` -> `precompute_peak_bag_cpu` & `iso_head` (100% backward-compatible when omitted; validated by unit tests).

### Analytic Compute & Memory Minimums (Pre-Run Estimate from `27648..27651`)
- Exact same model & static bucket geometry as `v10` (`27648`: `1,697 s = 28.3 min`, `anon peak 4.7 GiB`, `VRAM peak 22.4 GiB`, `90%` GPU busy).
- Declarations (Priority 2):
  - Fit (`3,000` steps): `--memory-max 7.5G --vram 24.5 --cpus 4 --compile-threads 2`, `45m` (analytic min `~1,510 GPU-s`, predicted wall `26–32m`).
  - Evals (`--p-max-eval 256`): `w1` (`7.5G / 16.0G / 22m`, measured `758 s / 13.0G`), `transfer` (`7.5G / 22.0G / 22m`, measured `374 s / 18.2G`), `perm` (`7.5G / 18.0G / 14m`, measured `106 s / 15.2G`), `read+fusion` (`cpujob`, `5G / 2 CPUs`, `~30 s`).

### Pre-Registered Predictions & Falsifiers
- **Hard Perm Gate:** **`np500/table_perm <= 0.098` (strict `<= 0.100` PASS!)**, **`median_rho_r_iso <= 0.15` PASS**, `omni_r_scale <= 0.14`, `med(w_ll) >= 1.15`.
- **Standalone & Fusion Targets:**
  - `NP500-K128 >= .672+` (`norag >= .652+`, `table right k=64 >= .652+`).
  - `H1-K128 (0% CE) >= .268+` (`heavy >= .230+`, `minor >= .230+`).
  - `W1 ALL >= .485+` (`no_exact_donor >= .414+`, `disjoint_1713 >= .411+`, `Brier <= .170`).
  - `Held-Native >= .885+ / NLL <= .820`.
  - `W1 fusion strict_2736 oof_full2q >= .638+`, `oof_noprov >= .554+`, `disjoint_1713 oof_noprov >= .482+`.
- **Falsifier:** If `table_perm` remains `> .100` even with `omni_r_dropout=0.65` and `gauge_weight=0.18`, inspect whether `direct_con_scale` (CountFP contrastive channel, `0.122` in `v10`) or `omni_r_cell` uncentered mean is driving the residual perm correlation.

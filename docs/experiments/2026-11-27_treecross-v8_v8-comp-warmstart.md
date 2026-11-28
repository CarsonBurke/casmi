---
date: 2026-11-27
line: treecross-v8
arm: v8-comp-warmstart
status: planned
result: unknown
---

## 2026-11-27: v8-comp-warmstart (treecross-v8)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## Pre-Run Prediction & Analytic Cost

- **Hypothesis:** `TreeCross-v7` (`runs/treecross/v7-ssmax/ema_fixed.pt`, `#1` on zero-shot `H2 >=550 Da .5305`) scores every candidate independently (`use_comparative=False`). Adding 6 same-formula-grouped peak-competition features (`PeakCompHead`: `hit_reach`, `smoking_gun_hit`, `smoking_gun_miss`, tie-safe leave-one-out `yield_margin`, `cuts_margin`, `unambig_margin`) + zero-init same-formula `FormulaCandComparativeBlock` (strictly cross-formula decoy immune, guarded by `S_perm` anti-prior + `L2-SP=0.005`) warm-started bit-exact from `v7-ssmax` should lift standalone `NP500` `.5278 -> .540+`, `W1 disjoint_1713` `.2791 -> .290+`, and `H1-154` `.1411 -> .155+` while holding `np500/table_perm <= 0.100` (`median_rho <= 0.10`).
- **Analytic Cost:** `6,000` steps (`B_q=48, C=16, P=96, A=80`), `~85 ms/step` (`v7` `71 ms` + `~14 ms` comparative overhead) -> `~9–10 min` GPU (`~18 GiB` VRAM, `~5 GiB` anon), plus `~3 min` GPU eval (`--sort-scans --eval-s-max 8 --eval-p-max 128`). `H2` strictly sealed.

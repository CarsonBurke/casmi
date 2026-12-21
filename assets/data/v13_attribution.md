# Provenance: v13 held-out attribution and ablations

Data: `v13_attribution.json`. Renderer: `scripts/docs/attribution_figure.py`, writing `assets/feature_importance.png` through headless Chromium in the same Catppuccin Mocha design system as `scripts/docs/model_figures.py`.

## Why this figure separates four evaluations

Earlier versions of `assets/feature_importance.png` placed Stage A TreeSHAP coalitions, leak-free refitted leave-one-group-out (LOO), and Stage B single-engine knockouts on one canvas without clearly separating their systems, displayed an ambiguous `SwapGuard FAIL` badge beside `E2E-v2` (which actually *passed* SwapGuard solo at `0.0955` and prevents the remaining 6-model stack from failing at `0.1002`), and plotted an archived `+0.0017` `-Forward-v5` knockout bar that was inflated by two archive bugs (misnamed TreeCross TTA columns and missing-engine normalization) before live Kaggle submission `59734098` scored `-0.003 Pub / -0.001 Priv`.

This replacement keeps all four evidence sources strictly separated:

1. **Panel 1 — Regime inversion under distribution shift (`2026-12-05_audit_stack-knockout-s2-dissection.md`, Deliverable 2.3, `mlq 33062`):** Leak-free 5-fold `W1` OOF LightGBM refits (`7_ALL_CLEAN`, zero `s2`, zero `in_library`, zero `pc_sids`) transferred zero-shot to `NP500` (`500` novel natural-product bags) and `H1` (`154` 0%-CE Orbitrap CASMI-2022 standards). Base MRR@25: `W1 C2 = 0.87240`, `NP500 = 0.85045`, `H1 = 0.60362`.
2. **Panel 2 — Stage A `ranker_s2` in-catalogue vs. novel C3 split (`92ed3a7da:ABLATIONS.md`, `diag/family_shapley.py`):** Exact `2^8 = 256` TreeSHAP coalitions (without refitting) over Stage A `e-m1@300 + 2q` on `W1`, contrasting `np/C2` (`0.940`, in-database) against `np/C3` (`0.729`, deleted from database).
3. **Panel 3 — Live `v13` end-to-end & Stage B knockouts:**
   - Top block: frozen `v13` evaluation parquets in `runs/crossfit/frozen/` (`w1_2750__v13_{shipped,c2off,c2off_nowrites}.json`, `n=2,736`; `panel_1012__v13_{shipped,nowrites}_oracle_mass.json`, `n=1,012`).
   - Bottom block: Stage B knockouts on exact `v13` live slate parity (`2026-12-05_audit_stack-knockout-s2-dissection.md`, Deliverable 1, `mlq 33060`; base `BMG = 0.77262`, SwapGuard `0.67161 / 0.09691 / 0.12816 PASS`). Individual Forward siblings (`Fwd4.5`, `Fwd5`, `Fwd6b`, pairwise `r = 0.94–0.96`) are intentionally omitted as single knockouts and documented in the panel note alongside the repaired archive audit (`2026-12-11_discovery_v13-ko-rank.md`, `mlq 37975/38013`) and live Kaggle check (`2026-12-11_kaggle_v13-no-fwd5.md`, submission `59734098`).
4. **Panel 4 — Kaggle Leaderboard progression & probes:** Verified Public and post-close Private LB milestones from `README.md`, `v12-grand:README.md`, `2026-12-05_audit_stack-knockout-s2-dissection.md`, and `2026-11-24_lead_board-member-advantage-from-nopop.md`, including the unselected `v12-Grand` Public-to-Private reversal (`0.515 Pub / 0.520 Priv` vs `v13` `0.529 Pub / 0.509 Priv`).

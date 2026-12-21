# Attribution, Ablations, and Leaderboard Progression — Data & Provenance

`scripts/docs/attribution_figure.py` renders `assets/feature_importance.png` and `assets/lb_progression.png` directly from `assets/data/v13_attribution.json`.

## `assets/feature_importance.png` (Component Gains · Exact Additive Decomposition)

Official Kaggle Private and Public `MRR@25` from `kaggle competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra --csv --page-size 200`. Every row is an exact sequential step from `0` to `0.509` Private (`0.529` Public), sorted descending by Private contribution (zero double-counting):

- **Stage-1 retrieval + ranker (base, `56781016`):** `0.318` Private / `0.320` Public (exact spectral library matching, spectral analogs, neural inverse retrieval over the 91M-compound index, and base Stage-1 ranker; the standalone zero-spectra popularity prior `56762350` scores `0.128` Private / `0.121` Public, but removing all 28 popularity features from full Stage A in `58801268` costs only `−0.013` Private / `−0.016` Public, so splitting popularity out as an additive baseline would overstate its contribution).
- **Forward-v2 + `v3_frag` inverse (`56816780 − 56789049`):** `+0.066` Private (`0.355 → 0.421`) / `+0.084` Public (`0.381 → 0.465`).
- **Stage-1 graph tower + hard negatives (`56789049 − 56781016`):** `+0.037` Private (`0.318 → 0.355`) / `+0.061` Public (`0.320 → 0.381`).
- **Omni `kin2` + `s2` ranker + `A′/F0` `slot_fill` (`58811858 − 58583159`):** `+0.037` Private (`0.457 → 0.494`) / `+0.008` Public (`0.510 → 0.518`).
- **Writer `c2` shortlist rerank (`58492694 − 56972319`):** `+0.033` Private (`0.402 → 0.435`) / `+0.014` Public (`0.484 → 0.498`).
- **512 de novo SMILES writes (`58583159 − 58492694`):** `+0.022` Private (`0.435 → 0.457`) / `+0.012` Public (`0.498 → 0.510`).
- **Stage B ensemble + 29-param layer (`59145729 − 58811858`):** `+0.011` Private (`0.494 → 0.505`) / `+0.008` Public (`0.518 → 0.526`).
- **Per-peak forward readout (`56848339 − 56816780`):** `+0.005` Private (`0.421 → 0.426`) / `−0.007` Public (`0.465 → 0.458`).
- **`Fwd-v5/v6b · E2E-v2 · TC-v3` (`59392985 − 59145729`):** `+0.004` Private (`0.505 → 0.509`) / `+0.003` Public (`0.526 → 0.529`).
- **Guided 1-step graph edits (`56972319 − 56848339`):** `−0.024` Private (`0.426 → 0.402`) / `+0.026` Public (`0.458 → 0.484`).
- *(Exact sum across all 10 rows: `0.509` Private / `0.529` Public.)*

## `assets/lb_progression.png` (Kaggle Competition Progression)

- Sources: `README.md`, `v12-grand:README.md`, `2026-12-05_audit_stack-knockout-s2-dissection.md`, and `2026-11-24_lead_board-member-advantage-from-nopop.md`.
- Milestones trace Public and Private `MRR@25` from Stage-1 inverse (`joint_x2_hn`, `0.381` Pub / `0.355` Priv) through Forward-v2 (`0.465` Pub / `0.421` Priv), guided edits + Omni (`0.484` Pub / `0.402` Priv), de novo Writer c2 + 512 writes (`0.510` Pub / `0.457` Priv), full Stage A (`0.518` Pub / `0.494` Priv), selected `#1` `v13` (`0.529` Pub / `0.509` Priv, `+0.023` over `#2` at `0.486`), and unselected `v12-Grand` (`0.515` Pub / `0.520` Priv).
- Post-close Kaggle probes: dropping all 28 popularity features (`nopop` `58801268` vs. Stage A `58811858`) cost `−0.016` Pub / `−0.013` Priv (roughly one-third of the `−0.051` dev prediction); non-PubChem predictions on Stage A (`59109045`, de novo writes + guided edits combined) contributed `0.074` Pub / `0.084` Priv gross credit (not isolated net of catalogue displacement).

## Additional Shipped `v13` Ablations (Not Plotted Above)

- **Frozen full-stack de novo ablations** (`runs/crossfit/frozen/*.json`):
  - `W1` (`n=2,736`): `v13_shipped` `0.74067` → `v13_c2off` `0.73576` (`−0.00491`) → `v13_c2off_nowrites` `0.65992` (`−0.07584` vs. `c2off`, `−0.08075` vs. shipped).
  - `panel_1012` (`n=1,012`, oracle mass): `0.75914` → `0.70192` (`−0.05722`).
- **Stage B 7-engine knockouts & SwapGuard** (`2026-12-05_audit_stack-knockout-s2-dissection.md`, `mlq 33060`, BMG base `0.7726`, SG `0.0969`):
  - Dropping all E2E + TreeCross (Forward triad only): `−0.00745` BMG, remaining 3-model stack fails SwapGuard (`0.1016 > 0.100`).
  - Dropping `E2E-v10.2`: `−0.00654` BMG (`W1 C1 −0.015`).
  - Dropping `E2E-v2` (solo SG `0.0955` PASS): `−0.00147` BMG, remaining 6-model stack fails SwapGuard (`0.1002 > 0.100`).
  - Dropping `TreeCross-v7b` (RAG): `−0.00116` BMG; dropping `TreeCross-v3` (RAG-free): `−0.00097` BMG.
  - Individual Forward siblings (`Fwd4.5` / `Fwd5` / `Fwd6b`, `r = 0.94–0.96`) are collinear; an earlier archived `+0.0017` `-Forward-v5` delta was mostly two archive-script bugs (TreeCross TTA column names + missing-engine renormalization) and shrank to `+0.00047` on NP500 after repair (`2026-12-11_kaggle_v13-no-fwd5.md`, `mlq 37975/38013`), while removing `Fwd5` on live Kaggle (`59734098`) scored `−0.001` Priv / `−0.003` Pub.

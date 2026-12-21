# Attribution, Ablations, and Leaderboard Progression — Data & Provenance

`scripts/docs/attribution_figure.py` renders `assets/feature_importance.png` and `assets/lb_progression.png` directly from `assets/data/v13_attribution.json`.

## `assets/feature_importance.png` (Component Gains · Pre-Registered Offline Predictions vs. Kaggle LB)

One unified `Δ MRR@25` chart comparing pre-registered calibrated offline LB predictions against Kaggle Private and Public LB across 11 specific model components (`v13` total `0.509` Private / `0.529` Public; Stage A alone `0.494` Private / `0.518` Public):

- **Stage-1 inverse retriever (`joint_x2_hn − k_np22`):** `+0.025` calibrated prediction (`0.345 → 0.370`) vs. `+0.030` Public LB (`0.351 → 0.381`, post-rescore Kaggle CLI table in `c62611d0b:docs/model.md` §0.1; `92ed3a7da:ABLATIONS.md` L98–101).
- **Forward-v2 rerank + `v3_frag` (`v3frag_s2 − joint_x2_hn`):** `+0.050` calibrated prediction (`0.370 → 0.420`) vs. `+0.084` Public LB (`0.381 → 0.465`, `docs/model.md` §0.1).
- **Guided 1-step graph edits (`W1 − v3frag_s2`, `56972319`):** `+0.009` pre-registered prediction (`0.467` vs. `0.458` unguided, `92ed3a7da:ABLATIONS.md` L866) vs. `+0.019` Public LB (`0.465 → 0.484`).
- **Writer c2 rerank + 512 writes (`58583159 − W1`):** `+0.031` transport prediction (`0.515 [0.501, 0.548]` over `0.484`, `docs/model.md` §0.1) vs. `+0.026` Public LB (`0.484 → 0.510`).
  - **512 de novo writes alone (`58583159 − 58492694`):** `+0.017 [+0.003, +0.050]` pre-registered prediction (`47d4ad0a6:docs/lead.md`) vs. `+0.012` Public LB (`0.498 → 0.510`).
- **Omni kin2 + `s2` ranker + `slot_fill` (`v7-fix 58811858 − 58583159`):** `+0.006` pre-registered prediction (`0.516 [0.49, 0.55]` in `92977ee0c`; `v7-fix` `0.515 [0.500, 0.532]` in `76f3b2f9a`) vs. `+0.008` Public LB (`0.510 → 0.518`; reaches `0.494` Private).
- **Catalogue metadata (`28` popularity features, zero `pc_sids`, `v7-fix − nopop-safe 58801268`):** `+0.040 [−0.01, +0.10]` pre-registered prediction (`76f3b2f9a`; dev composition `+0.051` in `2026-11-24_lead_board-member-advantage-from-nopop.md`) vs. `+0.013` Private LB / `+0.016` Public LB (`0.518 − 0.502`).
- **Non-PubChem rows (gross, `59109045`):** `0.075 [0.025, 0.145]` pre-registered prediction (`2026-11-29_board-anatomy_channel-split.md`) vs. `0.084` Private LB / `0.074` Public LB (`0.063` on `.510`).
- **Stage B physics ensemble (`7` models + 29-param decision layer, `v13 − Stage A`):** `+0.017` pre-registered prediction (`v8-release` `0.535 [0.524, 0.546]` over `0.518`, `2026-11-29_v8-release_v1.md`) vs. `+0.015` Private LB (`0.494 → 0.509`) / `+0.011` Public LB (`0.518 → 0.529`).
  - **`v13` engine upgrades over `v8` (`Fwd-v5/v6b · E2E-v2 · TreeCross-v3`):** `+0.0051` offline `BMG` (`0.7675 → 0.7726`, `2026-12-04_v13_v8contract-cleanlib.md`) vs. `+0.003` Public LB (`0.526 → 0.529`).
  - **`Forward-v5` alone (`v13 − 59734098`):** `−0.0001 [−0.0009, +0.0005]` held-out `W1` (`2026-12-05_audit_stack-knockout-s2-dissection.md` Deliverable 1; revised forecast `−0.0005` in `2026-12-11_kaggle_v13-no-fwd5.md`) vs. `+0.001` Private LB (`0.509 − 0.508`) / `+0.003` Public LB (`0.529 − 0.526`).

## `assets/lb_progression.png` (Kaggle Competition Progression)

- Sources: `README.md`, `v12-grand:README.md`, `2026-12-05_audit_stack-knockout-s2-dissection.md`, and `2026-11-24_lead_board-member-advantage-from-nopop.md`.
- Milestones trace Public and Private `MRR@25` from Stage-1 inverse (`joint_x2_hn`, `0.380`) through Forward-v2 (`0.466`), guided edits + Omni (`0.484`), de novo Writer c2 + 512 writes (`0.510`), full Stage A (`0.518` Pub / `0.494` Priv), selected `#1` `v13` (`0.529` Pub / `0.509` Priv, `+0.023` over `#2` at `0.486`), and unselected `v12-Grand` (`0.515` Pub / `0.520` Priv).
- Post-close Kaggle probes: dropping all 28 popularity features (`nopop` vs. Stage A) cost `−0.016` Pub / `−0.013` Priv (roughly one-third of the `−0.051` dev prediction); non-PubChem predictions (de novo writes + guided edits combined) contributed `0.063` Pub / `0.084` Priv gross credit (not isolated net of catalogue displacement).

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

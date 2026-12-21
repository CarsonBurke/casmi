# Attribution, Ablations, and Leaderboard Progression — Data & Provenance

`scripts/docs/attribution_figure.py` renders `assets/feature_importance.png` and `assets/lb_progression.png` directly from `assets/data/v13_attribution.json`.

## `assets/feature_importance.png` (Offline Predicted vs. Actual LB & Stage B Knockouts)

Both cards share the same directional convention (`right = helps ranking`, `left = hurts ranking`) and reflect clean non-`pc_sids` catalogue metadata (`0` `pc_sids` features):

1. **Offline / predicted vs. actual Kaggle LB (Top — paired `Δ MRR@25` where both offline and Kaggle LB exist):**
   - **Non-PubChem rows (writes + edits):** frozen `v13` dev write removal `+0.0758` (`w1_2750__v13_c2off` `0.7358` − `nowrites` `0.6600`, `n=2,736`) vs. gross Kaggle credit `0.084` Priv / `0.063` Pub (not isolated net of DB displacement).
   - **Stage B physics (7 models, `v13 − Stage A`):** offline `BMG` `+0.0238` (`0.7726 − 0.7488`) vs. Kaggle `+0.015` Priv (`0.509 − 0.494`) / `+0.011` Pub (`0.529 − 0.518`).
   - **Clean catalogue metadata (`28` popularity features, `Stage A − nopop`):** dev-composition LB prediction `+0.051` (`2026-11-24_lead_board-member-advantage-from-nopop.md`) vs. Kaggle `+0.013` Priv / `+0.016` Pub — 4× smaller on Private LB because clean catalogue metadata flips negative on novel (`−0.082` in Stage A `s2` TreeSHAP `np/C3`, `92ed3a7da:ABLATIONS.md`) and zero-shot 0%-CE (`−0.051` in Deliverable 2.3 refitted LOO, `mlq 33062`) queries.
   - **Unselected `v12-Grand` vs. `v13`:** offline `BMG` `+0.0025` (`0.7751 − 0.7726`) vs. Kaggle `+0.011` Priv (`0.520 − 0.509`) and `−0.014` Pub (`0.515 − 0.529`).
   - **Forward-v5 checkpoint (`v13 − no_fwd5`, Kaggle `59734098`):** offline `W1` `−0.00014 [−0.0009, +0.0005]` vs. Kaggle `+0.001` Priv (`0.509 − 0.508`) / `+0.003` Pub (`0.529 − 0.526`).
   - **Stage-2 Forward fragmentation (`v3frag_s2 − joint_x2_hn`, pre-close Public only):** calibrated offline prediction `+0.052` (`0.368 → 0.420`, `92ed3a7da:ABLATIONS.md`) vs. Kaggle `+0.086` Pub (`0.380 → 0.466`).

2. **Stage B physics knockouts · shipped `v13` (Bottom — `W1` held-out, `n=2,736`, 95% paired family-cluster CI):**
   - Source: `2026-12-05_audit_stack-knockout-s2-dissection.md` (Deliverable 1, `mlq 33060`, 5,000-draw paired family-cluster bootstrap; `W1` uses the verified production TreeCross TTA column mapping).
   - Plotted as kept contribution (`v13 − without`, baseline `W1 = 0.74076`, SwapGuard `0.09691` PASS).
   - Note on `Forward-v5`: the archived `NP500` `+0.00257` `-Fwd5` delta suffered from two archive-script bugs (misnamed TreeCross TTA columns on `NP500` + missing-engine renormalization) and shrank to `+0.00047` after repair (`2026-12-11_kaggle_v13-no-fwd5.md`, `mlq 37975/38013`), while removing `Fwd5` on live Kaggle (`59734098`) scored `−0.001` Priv / `−0.003` Pub.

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

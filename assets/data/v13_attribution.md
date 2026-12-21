# Attribution, Ablations, and Leaderboard Progression — Data & Provenance

`scripts/docs/attribution_figure.py` renders `assets/feature_importance.png` and `assets/lb_progression.png` directly from `assets/data/v13_attribution.json`.

## `assets/feature_importance.png` (Actual LB Lifts, Predicted-LB Attribution & Stage B Knockouts)

All three cards share the same directional convention (`right = helps ranking`, `left = hurts ranking`) and reflect clean non-`pc_sids` catalogue metadata (`0` `pc_sids` features):

1. **Actual Kaggle LB lifts (Top-left — competition test set):**
   - Controlled Private LB probes: Stage B 7-model physics (`+0.015` Priv / `+0.011` Pub, `v13 0.509 − Stage A 0.494`), clean catalogue metadata (`+0.013` Priv / `+0.016` Pub, `Stage A − nopop`, vs. `+0.051` offline dev prediction), Forward-v5 checkpoint (`+0.001` Priv / `+0.003` Pub, `v13 − 59734098`), and gross non-PubChem credit (`0.084` Priv / `0.063` Pub, writes + edits combined, not isolated net of DB displacement).
   - Stage A Public LB cumulative build-up (before Private closed): `+0.086` Forward-v2 (`0.380 → 0.466`), `+0.018` guided edits & Omni (`0.466 → 0.484`), `+0.026` de novo Writer (`0.484 → 0.510`), `+0.008` full Stage A (`0.510 → 0.518`, `0.494` Priv).

2. **Offline predicted LB vs. novel (Top-right — Shipped Stage A `s2`, 256 TreeSHAP coalitions, point estimates):**
   - Source: `92ed3a7da:ABLATIONS.md` (`diag/family_shapley.py`, 2026-11-21; no CIs archived).
   - Setup: exact coalition Shapley values (no refitting) of the shipped Stage A `s2` ranker (`ranker_s2o_nbl_mk_em1_r300`, 184 features: 22 clean catalogue metadata features = `12.22%` tree gain, `0` `pc_sids` features) plus `c2` fusion comparing obscurity-weighted predicted-LB mix `boardw` (`0.764`) against held-out novel natural products `np/C3` (`0.729`).
   - Explains why offline overestimated catalogue metadata (`+0.184` `boardw` Shapley; `+0.051` dev refit vs. `+0.013` actual Private LB) and why `v13` introduced Arm 2's channel split (`−0.082` on `np/C3`, `+0.097` lift when zeroed). In a separate zero-shot 0%-CE refitted 5-fold LOO audit (`2026-12-05_audit_stack-knockout-s2-dissection.md`, Deliverable 2.3, `mlq 33062`), physics rises `+0.045 → +0.205` while clean catalogue metadata flips `+0.037 → −0.051`.

3. **Stage B physics knockouts · shipped `v13` (Bottom — `W1` held-out, `n=2,736`, 95% paired family-cluster CI):**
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

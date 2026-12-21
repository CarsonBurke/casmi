# Attribution, Ablations, and Leaderboard Progression — Data & Provenance

`scripts/docs/attribution_figure.py` renders `assets/feature_importance.png` and `assets/lb_progression.png` directly from `assets/data/v13_attribution.json`.

## `assets/feature_importance.png` (Component Gains · Stage A & Stage B)

One unified `Δ MRR@25` figure comparing offline evaluation against Kaggle Private and Public LB across every major Stage A component and Stage B as a single entry (with unselected `v12-Grand` for contrast):

- **Stage A (reaches `0.494` Private / `0.518` Public alone; `#2` is `0.486` Private):**
  - **Forward fragmentation (`v3frag_s2 − joint_x2_hn`):** `+0.052` calibrated offline prediction (`0.368 → 0.420`, `92ed3a7da:ABLATIONS.md`) vs. `+0.086` Public LB (`0.380 → 0.466`, starting from `0.380` Stage-1 inverse; popularity prior alone `0.119`, library search `0.151`).
  - **Guided edits & kinetics (`W1 − v3frag_s2`):** `+0.018` Public LB (`0.466 → 0.484`).
  - **Writer candidate rerank (`W1+c2 − W1`):** `+0.014` Public LB (`0.484 → 0.498`); within shipped `v13`, removing `c2` within-formula reranking drops held-out MRR by `−0.0049` (`w1_2750__v13_shipped` `0.7407` vs. `v13_c2off` `0.7358`, `n=2,736`).
  - **De novo writes (`512` SMILES):** `+0.012` Public LB on initial insertion (`0.498 → 0.510`); within shipped `v13`, removing de novo writes drops held-out MRR by `−0.0758` (`W1`, `n=2,736`) and `−0.0572` (`panel_1012`, `n=1,012`).
  - **Stage A ranker & slot-fill (`v7-fix − rel510`):** `+0.023` offline paired delta (`92977ee0c`) vs. `+0.008` Public LB (`0.510 → 0.518`, reaching `0.494` Private).
  - **Catalogue metadata (`28` popularity features, zero `pc_sids`, `Stage A − nopop`):** `+0.051` dev-composition LB prediction (`2026-11-24_lead_board-member-advantage-from-nopop.md`) vs. `+0.013` Private LB / `+0.016` Public LB (`0.518 − 0.502`). Offline over-predicted because clean catalogue metadata flips negative on novel (`−0.082` in Stage A `s2` TreeSHAP `np/C3`, `92ed3a7da:ABLATIONS.md`) and zero-shot 0%-CE (`−0.051` in Deliverable 2.3 refitted LOO, `mlq 33062`) queries.
  - **All non-PubChem rows (writes + edits combined, gross credit):** `0.084` Private / `0.063` Public (gross MRR from non-PubChem rows, not isolated net of catalogue displacement).

- **Stage B (one entry for all 7 physics models + 29-parameter decision layer):**
  - **Stage B ensemble (`v13 − Stage A`):** `+0.0238` offline `BMG` (`0.7726 − 0.7488`) vs. `+0.015` Private LB (`0.494 → 0.509`) / `+0.011` Public LB (`0.518 → 0.529`).
  - **Unselected `v12-Grand` over `v13`:** `+0.0025` offline `BMG` (`0.7751 − 0.7726`) vs. `+0.011` Private LB (`0.520 − 0.509`) and `−0.014` Public LB (`0.515 − 0.529`).
  - **Single-model Stage B knockouts (`W1`, `n=2,736`, 5,000-draw paired family-cluster 95% CI, `mlq 33060`):** largest single engine is `E2E-v10.2` (`+0.0041 [+0.0017, +0.0065]`); dropping all `E2E + TreeCross` costs `−0.0038 [−0.0068, −0.0009]` and fails SwapGuard (`0.1016 > 0.100`); dropping `E2E-v2` alone fails SwapGuard (`0.1002 > 0.100`). Individual Forward siblings (`Fwd4.5` / `Fwd5` / `Fwd6b`, `r = 0.94–0.96`) sit inside `±0.001` CI, and removing `Fwd5` on live Kaggle (`59734098`) scored `−0.001` Private / `−0.003` Public.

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

# CASMI 2026 — 1st Place Solution

My 1st-place solution for [Enveda CASMI 2026 — Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (**0.509** preliminary Private LB / **0.529** Public LB, `+0.023` ahead of 2nd place at `0.486`). Predictions are top-25 ranked SMILES scored by MRR@25 on stereo-stripped, tautomer-canonicalized connectivity.

![CASMI 2026 1st Place Architecture](assets/architecture.png)

## Navigating This Repo

- **[`v13`](https://github.com/CarsonBurke/casmi/tree/v13):** The exact source of my selected `#1` submission (`0.509` Private / `0.529` Public). Every staged file matches the code that ran on Kaggle byte-for-byte.
- **[`v12-grand`](https://github.com/CarsonBurke/casmi/tree/v12-grand):** The exact source of `v12-Grand`, an unselected submission that scored highest on Private (`0.520` Private / `0.515` Public).
- **[`submission-assets` release](https://github.com/CarsonBurke/casmi/releases/tag/submission-assets):** Model weights, configs and staged code for both. Each branch's `release/fetch.py` downloads them, verifies them against per-file sha256 manifests and lays them out as the Kaggle kernel expects.
- **`v13-winning-submission` tag:** A later snapshot (2026-12-12) that includes the v13 launcher. Its `src/` was refactored after v13 and v12-Grand ran, so use the branches above to reproduce them.
- **`main`:** A late-stage clean-slate PyTorch rewrite (`src/casmi/pipeline/crossfit/`, `src/casmi/models/{inverse/bag,isophys,s2v6,writer}`, `kaggle/submit.py`).

## Key Ideas

- **Anti-shortcut validation (`SwapGuard`).** Standard MS/MS rankers cheat on PubChem popularity (`pc_sids` alone gets `0.248` within-formula MRR on CASMI-2022, yet dropping all 28 popularity features cost only `-0.013` Private). Every model was evaluated on strictly disjoint splits and had to pass `SwapGuard`: shuffling spectra across queries must drop MRR to chance (`<= 0.100`).
- **Three orthogonal physics families.** Shortlisted isomers (96.5% of top-25 errors share the exact same formula) are rescored by generative fragmentation-DAG forward models (with bilateral absent-peak disproof and Anchored Latent-CE for unknown/stepped collision energies), axial comparative transformers (`IsoFormer` with stepped/zero-CE TTA and a calibrated `p_absent` head), and paired RAG / RAG-free fragmentation-tree cross-attention (`TreeCross`).
- **De novo SMILES Writer + post-hoc PMI.** For molecules absent from PubChem, COCONUT, and LOTUS, a Transformer samples 512 unguided SMILES per query and ranks them post-hoc by `log p(mol | spec) - log p(mol)` (`0.084` Private gross MRR on Stage A from non-PubChem predictions — writes and edits combined).
- **29-parameter two-arm decision layer.** Flexible meta-rankers repeatedly re-learned popularity shortcuts under shift. Constraining the final layer to 29 parameters — Arm 1 reordering only *within* each molecular formula, Arm 2 interleaving catalogue vs. de novo hypotheses via a 6-feature absence gate — prevented collapse.

![Leaderboard Progression](assets/lb_progression.png)

![v13 Component Gains](assets/feature_importance.png)

Data and provenance are in [`assets/data/v13_attribution.md`](assets/data/v13_attribution.md), and `scripts/docs/attribution_figure.py` re-renders both figures.

## Model Size and Training Compute

![v13 Parameter Counts](assets/params.png)

![v13 Training Compute](assets/training_time.png)

Counts come from the sha256-verified release checkpoints, and times from the job-queue records of each training run. The data and method are in [`assets/data/`](assets/data/v13_models.md), and `scripts/docs/model_figures.py` re-renders both figures.

## Data Provenance

All neural weights in the winning submissions were trained from scratch — no external pretrained MS/MS weights, no NIST17/20/23, and no commercial vendor libraries. The inference database is strictly PubChem + COCONUT + LOTUS (zero `pc_sids`). Two Stage-2 models additionally trained on an audited open-license spectral library (`library_open_v2`, not shipped at inference).

## Setup

Python 3.12 and CUDA 13.0 via [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
CASMI_ALLOW_LOCAL_GPU=1 uv run pytest -m gpu
```

To reproduce a submission, see the README on the [`v13`](https://github.com/CarsonBurke/casmi/tree/v13) or [`v12-grand`](https://github.com/CarsonBurke/casmi/tree/v12-grand) branch.

## License

MIT — see [LICENSE](LICENSE).

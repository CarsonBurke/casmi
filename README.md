# CASMI 2026 — 1st Place Solution

My 1st-place solution for [Enveda CASMI 2026 — Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (**0.509** preliminary Private LB / **0.529** Public LB, ahead of 2nd place at `0.486`). Predictions are top-25 ranked SMILES scored by MRR@25 on stereo-stripped, tautomer-canonicalized connectivity.

## Navigating This Repo

- **Winning submission (`v13-winning-submission` tag, commit `4f4a5b34e`):** Contains the exact code for my selected `#1` submission (`0.509` Private / `0.529` Public), backup (`0.508` Private / `0.526` Public), and an unselected milestone (`v12-Grand`) that scored `0.520` Private.
  ```bash
  git checkout v13-winning-submission
  ```
- **`main`:** A late-stage clean-slate PyTorch rewrite (`src/casmi/pipeline/crossfit/`, `src/casmi/models/{inverse/bag,isophys,s2v6,writer}`, `kaggle/submit.py`).

## Approach

Within a ±10 ppm mass window over 91M molecules, 96.5% of top-25 ranking errors share the exact same molecular formula as the truth, and a meaningful fraction of test molecules aren't in PubChem, COCONUT, or LOTUS at all. Standard retrieval pipelines also overfit famous commercial standards via popularity priors.

```mermaid
flowchart TB
    Q["Multi-scan MS/MS query"]
    CAT[("91M structure store<br/>PubChem · COCONUT · LOTUS")]
    S1["<b>1. Candidate generation</b><br/>Mass lookup · analog search · inverse models · LightGBM<br/>+ de novo SMILES Writer (512 samples, post-hoc PMI)"]
    S2["<b>2. Five orthogonal physics models</b> (FP16, 2×T4)<br/>Forward fragmentation DAGs (0.40) · Latent-CE<br/>Axial comparative transformers (0.40) · p_absent<br/>Graph-spectrum cross-attention (0.20) · RAG + NoRAG"]
    S3["<b>3. 29-parameter two-arm decision layer</b><br/>Arm 1: within-formula reorder only<br/>Arm 2: catalogue vs. de novo interleave"]
    OUT["Canonical deduplication → Top-25 SMILES"]

    Q --> S1
    CAT --> S1
    S1 --> S2 --> S3 --> OUT

    classDef step fill:#ffffff,stroke:#2d3142,color:#2d3142
    classDef focal fill:#fde7dc,stroke:#eb6c36,stroke-width:2px,color:#2d3142
    classDef store fill:#eef1f6,stroke:#2d3142,color:#2d3142
    class Q,S1,S3,OUT step
    class S2 focal
    class CAT store
```

- **Candidate generation and de novo Writer.** Mass-window lookup over PubChem, COCONUT, and LOTUS (streamed by ±20 ppm mass spans on Kaggle) feeds spectrum-to-fingerprint transformers, withheld-self spectral analog search over the 2.18M-spectrum training corpus, and a LightGBM ranker stripped of PubChem SID counts. For molecules absent from the catalogue, a 6-encoder / 8-decoder SMILES Transformer samples 512 novel structures per query and ranks them post-hoc by PMI (`log p(mol | spectrum) - log p(mol)`).
- **Five orthogonal fragmentation-physics models.** The shortlist is rescored in FP16 on 2×T4 by three distinct families: three generative fragmentation-DAG forward models (9.6M params, custom Triton DAG attention, bilateral absent-peak disproof penalty, and Anchored Latent-CE to marginalize unknown/stepped collision energies), two axial comparative transformers (comparing rival isomers side-by-side against shared peaks, with stepped/zero-CE TTA and a calibrated `p_absent` head), and two graph-spectrum cross-attention models (one with library RAG, one strictly RAG-free).
- **29-parameter two-arm decision layer.** Learned meta-rankers repeatedly overfit dev mixtures and re-learned popularity shortcuts. Splitting the final layer into two low-DOF arms fixed this: Arm 1 only reorders candidates *within* each molecular formula (preserving cross-formula ordering), and Arm 2 interleaves database members against de novo hypotheses via a 6-feature absence gate. Outputs are deduplicated on canonical tautomer connectivity keys.
- **Anti-shortcut validation (`SwapGuard`).** Every model was evaluated on strictly disjoint panels (family-grouped OOF, held-out natural products, 0%-CE CASMI-2022 Orbitrap standards, and a one-shot sealed 407-query holdout) and had to pass **SwapGuard**: shuffling spectra across queries must drop MRR to chance (`<= 0.100`).

## Data Provenance

All neural weights in the winning submissions were trained from scratch — no external pretrained MS/MS weights, no NIST17/20/23, and no commercial vendor libraries. The inference database is strictly PubChem + COCONUT + LOTUS. Two Stage-B models additionally trained on an audited open-license spectral library (`library_open_v2`, not shipped at inference) that filters out NIST, vendor, untraced, and non-open records.

## Setup

Requires Python 3.12 and CUDA 13.0 via [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
CASMI_ALLOW_LOCAL_GPU=1 uv run pytest -m gpu
```

To inspect the exact winning submission bundle and Kaggle kernel (`59392985`):

```bash
git checkout v13-winning-submission
# Config: configs/v13_v8contract_cleanlib_bundle.json
# Kernel: kaggle/v13_v8contract/casmi_arm_v13_v8contract.py
```

## License

MIT — see [LICENSE](LICENSE).

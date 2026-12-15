# CASMI 2026 — 1st Place Solution

**Enveda CASMI 2026: Molecule ID From Mass Spectra** (`enveda-CASMI26-molecule-id-mass-spectra`)  
**Team:** MarvinTMB — **1st Place (Preliminary Private LB: `0.509`, Public LB: `0.529`)**

Structure elucidation of small molecules from multi-scan MS/MS mass spectra in complex biological extracts, evaluated by Mean Reciprocal Rank @ 25 (MRR@25) on stereo-stripped, tautomer-canonicalized connectivity keys.

| Rank | Team | Private Score | Delta vs #1 |
| ---: | :--- | ---: | ---: |
| **1** | **MarvinTMB** | **0.509** | — |
| 2 | Ignis in Specu | 0.486 | −0.023 |
| 3 | Camaro | 0.473 | −0.036 |
| 4 | Jensen's mole(cule)s | 0.465 | −0.044 |
| 5 | Shehab Alshehabi | 0.463 | −0.046 |

---

## Finding the Winning Code

This repository contains two generations of the system:

1. **Winning `#1` Submission — `v13-v8contract-cleanlib` (tag [`v13-winning-submission`](../../tree/v13-winning-submission), commit `4f4a5b34e`)**  
   Produced the selected `#1` private LB submission **`59392985`** (`0.509` private / `0.529` public), the `#2` backup submission **`59734098`** (`0.508` private / `0.526` public), and earlier milestone **`59362947`** (`v12-Grand`, `0.520` private). To inspect or reproduce the exact winning submission:
   ```bash
   git checkout v13-winning-submission
   ```
2. **Next-Generation Unified Stack — `s2-unified` / `crossfit` (`main`)**  
   A clean-slate PyTorch rewrite built in the final days (`src/casmi/pipeline/crossfit/`, `src/casmi/models/{inverse/bag,isophys,s2v6,writer}`) replacing the legacy multi-stage stack with a single manifest-driven serving and release pipeline (`scripts/kaggle/stage_release.py`, `kaggle/submit.py`).

---

## Winning Solution Overview (`v13-v8contract-cleanlib`)

`v13` separates broad candidate recall from high-precision physical reranking and calibrated cross-channel arbitration between retrieved catalogue structures and de novo generated hypotheses:

```mermaid
flowchart LR
    Q["Multi-scan MS/MS Query"] --> A["Stage A: Retrieval & Base Ranker (fsi-fix)"]
    DB["91.05M Structure Store (PubChem + COCONUT + LOTUS)"] --> A
    CORP["Competition Corpus (274k mols / 2.18M spectra)"] --> A
    A --> W["De Novo Writer (c2-slotfill)"]
    A --> B["Stage B: 5-Engine Physics Ensemble (FP16, 2xT4)"]
    W --> B
    B --> ARM1["Arm 1: Within-Formula Gated Fusion"]
    ARM1 --> ARM2["Arm 2: Cross-Channel Arbitration (Catalogue vs Writer)"]
    ARM2 --> OUT["Canonical Deduplication & Top-25 SMILES"]
```

### Key Components (`v13-winning-submission`)

- **Structure Catalogue (`91.05M` molecules)**: Mass-indexed `structures.parquet` + precomputed Morgan-2 fingerprints built exclusively from **PubChem, COCONUT, and LOTUS** (zero `pc_sids` features, zero HMDB/NPAtlas at inference).
- **Stage A — Retrieval, Inverse Predictors & Base Ranking (`fsi-fix`)**: Precursor-mass candidate generation, spectral library/analog matching against the competition training corpus (`274,194` molecules / `2,184,776` spectra), inverse fingerprint/fragment models (`v3_mined8x`, `v3_frag`, `omni-kin2`), and `nosid` LightGBM rankers producing the `s2` base anchor.
- **De Novo Candidate Generation (`c2-slotfill`)**: Autoregressive neural structure writer proposing candidates when the true molecule is absent from the structure catalogue.
- **Stage B — Five-Engine Neural Physics Ensemble (`full5_22_18_12_8_40_v8arm2`, ZeroSU)**:
  - **Forward fragmentation family (`0.40`)**: `fwd4.5`, `fwd5`, and `fwd6b` physics-informed forward spectrum predictors.
  - **End-to-end spectrum-structure matchers (`0.40`)**: `E2E-v10.2` (`0.22`) + `E2E-v2` (`0.18`).
  - **Graph-spectrum cross-attention (`0.20`)**: `TreeCross-v7b` RAG (`0.12`) + `TreeCross-v3` NoRAG (`0.08`).
- **Two-Arm Decision Layer (`src/casmi/v8_unify/decision.py`, `configs/v13_v8contract_cleanlib_bundle.json`)**:
  - **Arm 1 (Within-Formula)**: Confidence-gated additive fusion combining the `s2` anchor, aligned multi-engine physics scores (`w_phys`, `w_c2_hi`/`w_c2_lo`), and top-candidate margin z-scores (`w_s2_gap_z`).
  - **Arm 2 (Cross-Channel)**: Calibrated log-odds channel gate (`pi` over rank advantage, formula/channel gaps, `E2E` absence probability, and top-1 margin) arbitrating between retrieved catalogue candidates and de novo Writer proposals.
- **Kaggle 2×T4 Runtime (`kaggle/v13_v8contract/casmi_arm_v13_v8contract.py`)**: Runs a `<60s` fail-closed preflight stub on the visible placeholder `test.parquet` (verifying manifests, SHA-256 digests, checkpoints, and CLI parsing) and executes full fail-closed 2-GPU FP16 inference on hidden competition reruns (`KAGGLE_IS_COMPETITION_RERUN=1`), publishing `submission.csv` atomically only after verifying zero NaNs and zero duplicate canonical connectivity keys.

### Selected & Milestone Submissions

| Submission | Architecture | Public LB | Private LB | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `59392985` | `v13-v8contract-cleanlib` (`ZeroSU`) | **0.529** | **0.509** | **Selected `#1` winning submission** (`v13-winning-submission`) |
| `59734098` | `v13` dual Forward (`fwd6b` + `fwd4.5`, KO-v5 refit) | 0.526 | 0.508 | Selected backup (drops `fwd5`) |
| `59362947` | `v12-Grand` (`5m_rf_k96`) | 0.515 | 0.520 | Earlier milestone (unselected) |
| `59574894` | `v15.9` (5-engine clean stack) | 0.495 | 0.513 | Earlier milestone (unselected) |

---

## Unified Architecture on `main` (`s2-unified` / `crossfit`)

The current `main` branch holds the streamlined, end-to-end PyTorch pipeline developed for post-`v13` iteration:

- **`BagModel`** (`src/casmi/models/inverse/bag/`): Multi-scan inverse fingerprint & cross-attention Stage-1 scorer over 91M+ structures with Student-t mass error modeling and online instrument drift calibration (`serve_physics.py`).
- **`IsoPhys`** (`src/casmi/models/isophys/`): Fragmentation-DAG forward physics and bilateral analog-alignment reranker with custom Triton kernels (`dag_run_attention`, `frag_pool`, `energy_head`).
- **`C1Gate` & `AnalogIndex`** (`src/casmi/pipeline/crossfit/{c1_gate,analog_engine,analog_neural}.py`): Calibrated Bayesian log-odds exact-library fusion with same-collision-energy physical agreement LLR, dual-polarity + neutral-loss CSR analog search, and a neural analog embedding bank.
- **`SpecMolFormer-S2`** (`src/casmi/models/s2v6/`): Set-attention listwise ranker with monotonic biological-prior calibration and top-M regioisomer pairwise refinement.
- **Online `AnalogWriter`** (`src/casmi/models/writer/`, `src/casmi/pipeline/crossfit/c3_online.py`): Gated de novo candidate generation with physical comparative verification and Bayesian interleaving.
- **Manifest-Verified Release Packaging**: `scripts/kaggle/stage_release.py` packs exact git-HEAD source, stripped checkpoints, wheels, and SHA-256 manifests (`casmi-release.json`), executed by `kaggle/submit.py` and verified offline with `scripts/kaggle/rehearse_release.py`.

---

## Data Provenance & Rules Compliance

The winning submission (`59392985`) and backup (`59734098`) strictly obey all competition rules:

- **All neural weights trained from scratch** — zero external pretrained MS/MS checkpoints (e.g., no GLACIER, ICEBERG, DreaMS, or NIST-pretrained weights).
- **Zero proprietary or commercial spectral libraries** — zero NIST17/20/23, METLIN, Wiley, Bruker MetaboBASE, or SCIEX spectra.
- **Inference structure database**: PubChem + COCONUT + LOTUS only (`91.05M` structures, zero `pc_sids`).
- **Training spectra**: Competition `train.parquet` (`274,194` molecules / `2,184,776` spectra). `fwd6b` and `tc_v3` additionally trained with our provenance-audited open library (`library_open_v2`, `394,937` open-licensed spectra, not shipped at inference), whose builder explicitly rejects NIST-origin, commercial vendor, untraced, and unlicensed records (retaining only verified open records: CC0/CC-BY/CC-BY-SA/CC-BY-NC-SA GNPS/MassBank/MoNA, MIT `MassSpecGym 1.5`, 172 open-traced HMDB records, and 3 CC0 community `GNPS-NIST14-MATCHES` records, all permitted under the host's external-data rules).

---

## Setup & Usage

Requires **Python 3.12** and **CUDA 13.0** (managed with [`uv`](https://docs.astral.sh/uv/)):

```bash
uv sync
```

Run the CPU test suite:

```bash
uv run pytest
```

GPU tests are skipped by default unless explicitly opted in (see `tests/conftest.py`):

```bash
CASMI_ALLOW_LOCAL_GPU=1 uv run pytest -m gpu
```

### Reproducing the Winning `v13` Submission

```bash
git checkout v13-winning-submission
# Bundle config: configs/v13_v8contract_cleanlib_bundle.json
# Kaggle kernel: kaggle/v13_v8contract/casmi_arm_v13_v8contract.py
```

### Staging & Rehearsing Releases on `main`

```bash
uv run scripts/kaggle/stage_release.py --out data/kaggle/release --name my-release --pipeline-config ... --include-wheels
uv run scripts/kaggle/rehearse_release.py --input-root <mounted_inputs> --bundle data/kaggle/release --work data/tmp/rehearse
```

---

## Repository Layout (`main`)

```text
src/casmi/
  core/        # Chemistry, adducts, data ingestors, structure store, evaluation
  nn/          # Shared transformer/attention blocks
  models/      # BagModel, IsoPhys (Triton kernels), SpecMolFormer-S2 (s2v6), Writer, Forward
  pipeline/    # crossfit/ unified inference, C1Gate, AnalogIndex, online C3, calibration
scripts/
  crossfit/    # Training, evaluation, calibration, catalogue builders
  kaggle/      # stage_release.py, rehearse_release.py
kaggle/        # Generic manifest-verified Kaggle submission runner (submit.py)
tests/         # Unit, pipeline, model, and Kaggle packaging tests
results/       # Weekly experiment logs (2026-W40 .. 2026-W50)
```

---

## License

Released under the [MIT License](LICENSE).

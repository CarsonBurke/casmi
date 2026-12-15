# CASMI 2026 — 1st Place Solution

1st place solution by team `MarvinTMB` for **Enveda CASMI 2026 - Molecule ID From Mass Spectra** (`enveda-CASMI26-molecule-id-mass-spectra`). Predictions are scored by MRR@25 on stereo-stripped, tautomer-canonicalized connectivity keys (`metric_key`).

Preliminary private LB finished at `0.509` (public LB `0.529`), ahead of #2 Ignis in Specu (`0.486`) and #3 Camaro (`0.473`).

| Submission | Variant | Public LB | Private LB | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `59392985` | `v13-v8contract-cleanlib` (`ZeroSU`) | `0.529` | `0.509` | Selected #1 |
| `59734098` | `v13` backup | `0.526` | `0.508` | Selected backup |
| `59362947` | `v12-Grand` | `0.515` | `0.520` | Earlier unselected milestone |

## Two Code Generations

The winning `#1` submission (`59392985`), backup (`59734098`), and earlier `v12-Grand` milestone (`59362947`) live intact at git tag `v13-winning-submission` (commit `4f4a5b34e`, directly before the Dec 12 rewrite). Entry points on that tag are `configs/v13_v8contract_cleanlib_bundle.json` and `kaggle/v13_v8contract/casmi_arm_v13_v8contract.py`:

```bash
git checkout v13-winning-submission
```

`main` holds the clean-slate `s2-unified` / `crossfit` PyTorch rewrite from the last few days:

- `src/casmi/pipeline/crossfit/`
- `src/casmi/models/{inverse/bag,isophys,s2v6,writer}`
- `scripts/kaggle/stage_release.py`
- `kaggle/submit.py`

## Winning Architecture (`v13-v8contract-cleanlib`)

```mermaid
flowchart TD
    Q["Query MS/MS Spectra"] --> SA["Stage A: fsi-fix (retrieval, analog, InverseModel, omni-kin2, S2o-nbL -> s2)"]
    CAT["91.05M Structure Catalogue (PubChem + COCONUT + LOTUS)"] --> SA
    CORP["Competition Corpus (274,194 mols / 2,184,776 spectra)"] --> SA

    SA --> WR["De Novo Writer: c2-slotfill (6-enc / 8-dec d=512, 512 SMILES/query -> slot_fill.parquet)"]
    SA --> U["Candidate Pool: Union(Top-64 release, Top-64 s2)"]
    WR --> U

    subgraph SB["Stage B: 5-Engine Physics Ensemble (FP16 on 2xT4, ZeroSU)"]
        direction LR
        E1["E2E-v10.2 (0.22)"]
        E2["E2E-v2 (0.18)"]
        T1["TreeCross-v7b RAG (0.12)"]
        T2["TreeCross-v3 NoRAG (0.08)"]
        FW["Forward: fwd4.5 + fwd5 + fwd6b (0.40)"]
    end

    U --> SB
    SB --> A1["Arm 1: Within-Formula Reorder (w_c2 gate, w_phys=0.518, s2 margin=0.472)"]
    A1 --> A2["Arm 2: Catalogue vs Hypothesis Interleave (monotone-decay log-softmax + pi(q))"]
    A2 --> OUT["Atomic Top-25 submission.csv (0 NaNs, 0 duplicate metric_key)"]

    classDef store fill:#1e293b,stroke:#475569,color:#f8fafc
    classDef stage fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef engine fill:#172554,stroke:#60a5fa,color:#eff6ff
    classDef decision fill:#1e1b4b,stroke:#818cf8,color:#eef2ff
    classDef out fill:#052e16,stroke:#34d399,color:#ecfdf5

    class CAT,CORP store
    class Q,SA,WR,U stage
    class E1,E2,T1,T2,FW engine
    class A1,A2 decision
    class OUT out
```

### Catalogue and Stage A (`fsi-fix`)

Candidate lookup runs over a 91.05M-molecule structure catalogue built strictly from PubChem, COCONUT, and LOTUS (105.8 GB inverse catalogue plus a 2.05M-isomer Morgan-2 store; zero `pc_sids`, zero HMDB/NPAtlas at inference). Spectral retrieval indexes the competition corpus of 274,194 molecules and 2,184,776 spectra.

Stage A runs ±20 ppm precursor-mass retrieval, withheld-self spectral analog search, a 6-layer `InverseModel` (`v3_mined8x`, `v3_frag`), `omni-kin2`, and a `nosid` LambdaRank LightGBM (`S2o-nbL`) to produce the base anchor ranking `s2`.

### De Novo Writer (`c2-slotfill`)

A 6-encoder / 8-decoder `d=512` Transformer decodes 512 novel SMILES per query (~1.2 GPU-s on a T4). Candidates are scored with `pmi = q - prior` and formula consistency, producing `slot_fill.parquet` containing catalogue members alongside 1-edit and written hypotheses.

### Stage B Physics Ensemble (`full5_22_18_12_8_40_v8arm2`, `ZeroSU`)

Five neural physics engines score `Union(Top-64 release, Top-64 s2)` in FP16 across 2×T4. Per-engine scores are z-normalized with partial-coverage alignment and combined with fixed simplex weights:

| Engine | Weight | Specification |
| :--- | ---: | :--- |
| `E2E-v10.2` | `0.22` | `IsoFormer` with `MassRoPE`, `Omni-v5-Cascade` graph/fragment backbone, axial peak-candidate comparative blocks, RAG donor readout, and `p_absent` head |
| `E2E-v2` | `0.18` | 10×-data `IsoFormer` with zero-CE dropout, stepped-CE `[20, 40, 60]` eV, and NaN-CE TTA |
| `TreeCross-v7b` RAG | `0.12` | 6L spectrum / 6L graph / 3L cross-attention with fragmentation-tree bias, cleaved-bond features, and donor RAG |
| `TreeCross-v3` NoRAG | `0.08` | 10×-data zero-CE `TreeCross` evaluated strictly without RAG |
| `Forward` family | `0.40` | `fwd4.5` (`0.14`) + `fwd5` (`0.13`) + `fwd6b` (`0.13`): 9.61M-param fragmentation-DAG `ForwardPhysicsV5` (hybrid parent/child DAG attention via custom Triton kernel, `library=False`, bilateral absent-peak penalty) + Trunk-Once Anchored Latent-CE over `{native, 15, 30, 45, 65 eV}`; `fwd6b` trained from scratch on provenance-audited `library_open_v2` |

### Two-Arm Decision Layer (`src/casmi/pipeline/v8_unify/decision.py`)

Final ranking uses ~29 degrees of freedom across two arms.

Arm 1 reorders candidates only within each `(qid, formula)` group, keeping Stage A's cross-formula ordering intact. It fuses physics and writer scores with a 4-feature sigmoid writer-reliability gate `w_c2(q) ∈ [0.73, 2.38]`, `w_phys = 0.518`, and top-1 `s2` margin protection (`0.472`).

Arm 2 interleaves catalogue members against hypotheses via per-channel monotone-decay log-softmax (`tau_m = 1.39, gamma_m = 0.82` for catalogue members vs `tau_h = 1.89, gamma_h = 1.13` for hypotheses) and a 6-feature query-level absence gate `pi(q)` that includes `E2E-v10.2` `p_absent` and a `-0.186` weight on the top-1 catalogue margin.

### Anti-Shortcut Guards and Kaggle 2×T4 Runtime

`pc_sids` features are banned in code. SwapGuard on NP500 requires permuted-spectrum MRR `<= 0.100` and median Spearman `<= 0.250`; `v13` passes at `0.0969` / `0.128`.

On Kaggle 2×T4, `casmi_arm_v13_v8contract.py` executes a `<60s` preflight commit-stub on the visible placeholder `test.parquet`. On the hidden rerun, it mirrors ±20 ppm mass spans streamed from the 105.8 GB store with `posix_fadvise(DONTNEED)`, keeps FP16 peak VRAM between `1.36` and `3.52 GiB` per engine, and writes `submission.csv` atomically only after asserting 0 NaNs and 0 duplicate canonical `metric_key`s.

## Data Provenance

All neural weights in `59392985` and `59734098` were trained from scratch: 0 external pretrained MS/MS weights, 0 NIST17/20/23 spectra, and 0 commercial vendor libraries. The inference store is PubChem + COCONUT + LOTUS only.

`fwd6b` and `tc_v3` training also used `library_open_v2` (394,937 verified open spectra, not shipped at inference). Its ingestion filter refused 42k HMDB and 1.27M MoNA NIST/vendor/unlicensed records, retaining open CC0/CC-BY/MIT GNPS/MassBank/MoNA records, `MassSpecGym 1.5` (7,845 MIT), 172 open-traced HMDB records, and 3 CC0 `GNPS-NIST14-MATCHES` records.

## Setup

Python 3.12 and CUDA 13.0 via `uv`:

```bash
uv sync
uv run pytest
CASMI_ALLOW_LOCAL_GPU=1 uv run pytest -m gpu
```

## License

MIT — see [LICENSE](LICENSE).

> Historical document preserved on 2026-10-09 before the documentation reorganization.
> Claims, estimates and plans describe its original scope; they are not current conclusions.
> Relative links have been adjusted for this archive directory.

# Diagrams

For the current observation types, candidate schemas and implemented model interfaces, see
[Observations, candidate space, and models](../data_model.md). The implementation-status descriptions
below predate the submission path and newer inverse cross head.

Two views of the project: the competition problem we are solving, and the system we have built (and
are building) to solve it. Components drawn with dashed borders and marked *planned* do not exist in
the code yet; everything else corresponds to a module under `src/casmi/`.

## 1. The problem space

The Kaggle competition "Enveda CASMI 2026 – Molecule ID From Mass Spectra" gives, for each of 400
hidden test molecules, a small set of timsTOF MS/MS spectra (1,213 in total). Each spectrum carries
its precursor m/z, the adduct and the collision energies. For each molecule we return up to 25 ranked
SMILES. A guess counts as correct when its tautomer-canonical InChIKey first block (connectivity only)
equals the answer's, and the score is MRR@25. Every test molecule falls into one of three hidden
classes, distinguished by where its structure can be found. A different strategy reaches each class:
library search, database retrieval, or generation of novel structures.

```mermaid
flowchart LR
    subgraph IN["Input: 400 test molecules"]
        direction TB
        SPEC["1,213 timsTOF MS/MS spectra<br/>(1 to several per molecule)"]
        META["Per spectrum:<br/>precursor m/z<br/>adduct: mostly [M+H]+, also [M-H]-,<br/>[M+CH2O2-H]-, [M+Na]+, ...<br/>collision energies"]
        SPEC --- META
    end

    subgraph CLS["Hidden test classes"]
        direction TB
        C1["C1: structure has<br/>public library spectra"]
        C2["C2: structure is in a structure DB<br/>(e.g. PubChem, COCONUT)<br/>but has no spectra"]
        C3["C3: novel structure in no DB;<br/>must be generated, typically a close<br/>analog of known natural products"]
    end

    subgraph HARD["Why it is hard"]
        direction TB
        H1["Isomers share formula and mass"]
        H2["Fragmentation is only<br/>partly informative"]
        H3["Spectra vary with instrument<br/>and collision energy"]
        H4["Huge candidate space<br/>(PubChem ~91M structures)"]
        H5["Novel structures exist (C3)"]
    end

    subgraph RULES["Data and runtime constraints"]
        direction TB
        OK["Allowed: PubChem, COCONUT, LOTUS,<br/>public spectral libraries"]
        NO["Disallowed: NIST, NPAtlas,<br/>NPASS, HMDB"]
        RUN["Submission: offline Kaggle<br/>notebook, 9 h limit"]
    end

    subgraph OUT["Output per molecule"]
        direction TB
        RANK["Up to 25 ranked SMILES"]
        METRIC["Scored by MRR@25 on the<br/>tautomer-canonical InChIKey<br/>first block"]
        RANK --> METRIC
    end

    IN --> CLS
    CLS -->|"C1: library search"| OUT
    CLS -->|"C2: DB retrieval + scoring"| OUT
    CLS -->|"C3: generation + scoring"| OUT
    HARD -.->|"limits"| CLS
    RULES -.->|"constrains"| CLS
```

## 2. Our working architecture

The pipeline turns the training corpus and public structure databases into memory-mapped stores, and
then, for each query, does four things: retrieve candidates by mass, generate class-3 analogs, score
every candidate with several independent scorers, and rank the candidates. The forward model scores a
candidate by the likelihood of the observed spectrum given the structure. The inverse model embeds
spectra and molecules in a shared space. Library similarity and database priors provide further
evidence. A LightGBM lambdarank ranker (`rank.py`) combines them in two stages: stage 1 ranks every
candidate on cheap evidence (priors, formula-level aggregates, inverse scores) and keeps a top-K
shortlist; stage 2 adds the expensive forward-likelihood and library features on that shortlist.
Discriminative fine-tuning of the forward model, the submission writer and Kaggle packaging are not
built yet. The eval harness simulates
classes C1, C2 and C3 on held-out pools and reports a class-mix-weighted MRR@25. Training runs are
queued with mlq, monitored in TensorBoard via tensorwatch, and stopped early by autocull.

```mermaid
flowchart TB
    subgraph DATA["Data pipeline (casmi.data, spectra, molstore, fragments)"]
        direction TB
        RAW["Competition train file +<br/>public spectral libraries"]
        CORPUS["Corpus: 274k structures,<br/>2.18M spectra<br/>(data/corpus.py)"]
        SSTORE["Spectrum store<br/>(spectra.py)"]
        MSTORE["Fragment molstore:<br/>graph + bond-cleavage fragments<br/>(molstore.py, fragments.py)"]
        FPSTORE["Fingerprint store<br/>(inverse/data.py)"]
        SDB["Structure DB: 91M rows<br/>PubChem + COCONUT + LOTUS,<br/>with priors (data/structure_db.py)"]
        DECOYS["Same-formula decoys<br/>(data/decoys.py)"]
        SPLITS["Eval splits: pools np / pub / e180,<br/>classes C1 / C2 / C3<br/>(data/splits.py)"]
        TEST["Test-set store<br/>(data/test_set.py)"]
        RAW --> CORPUS
        CORPUS --> SSTORE
        CORPUS --> MSTORE
        CORPUS --> FPSTORE
        CORPUS --> SPLITS
        SDB --> DECOYS
        CORPUS --> DECOYS
    end

    subgraph CAND["Candidates"]
        direction TB
        RETR["Mass-window retrieval<br/>DB + training library, dedup by metric key<br/>(eval/candidates.py)"]
        GEN["Class-3 analog generation:<br/>RDKit edits on COCONUT/LOTUS seeds<br/>(add/remove group, redox, positional)<br/>(generate/)"]
        POOL["Candidate list per query"]
        RETR --> POOL
        GEN -->|"merge by metric key<br/>(rank.merge_generated)"| POOL
    end

    subgraph SCORE["Scorers"]
        direction TB
        FWD["Forward model (forward/):<br/>Graphormer over fragments;<br/>likelihood over ion items =<br/>fragment formula x H-shift x<br/>water loss x carrier;<br/>Gaussian + noise measurement model"]
        INV["Inverse contrastive model (inverse/):<br/>peak-set transformer vs.<br/>count-fingerprint MLP;<br/>InfoNCE + same-formula hard negatives"]
        LIB["Library entropy-similarity<br/>features (eval/library.py)"]
        PRI["Database priors: literature, patents,<br/>organisms, NP-likeness<br/>(carried from the structure DB)"]
        DISC["Discriminative fine-tuning<br/>of the forward model<br/>(planned)"]
        DISC -.-> FWD
    end

    subgraph RANKING["Ranking and submission"]
        direction TB
        LGBM1["Stage 1 ranker: priors, formula aggregates,<br/>inverse scores; keeps top-K (rank.py)"]
        LGBM["Stage 2 LightGBM lambdarank:<br/>+ forward and library features (rank.py)"]
        LGBM1 --> LGBM
        SUB["Top-25 SMILES submission writer<br/>(planned)"]
        KAG["Kaggle offline-notebook packaging<br/>(planned)"]
        LGBM -.-> SUB
        SUB -.-> KAG
    end

    subgraph LOOP["Training and eval loop"]
        direction TB
        MLQ["mlq job queue"]
        TB["TensorBoard via tensorwatch"]
        CULL["autocull early stopping<br/>(autocull.py)"]
        REP["eval/report.py headline:<br/>class-mix-weighted MRR@25<br/>over np and pub pools"]
        MLQ --> TB
        TB --> CULL
    end

    SDB -->|"structures + priors"| CAND
    SPLITS -->|"eval queries"| CAND
    TEST -->|"test queries"| CAND

    MSTORE -->|"train"| FWD
    FPSTORE -->|"train"| INV
    DECOYS -->|"hard negatives"| INV
    DECOYS -.->|"planned"| DISC
    SSTORE -->|"train spectra + reference library"| SCORE

    POOL ==>|"every candidate"| LGBM1
    INV -->|"inverse scores"| LGBM1
    PRI --> LGBM1
    LGBM1 ==>|"top-K shortlist"| FWD
    LGBM1 ==>|"top-K shortlist"| LIB
    SCORE -->|"feature columns"| LGBM
    SCORE -->|"single-score MRR"| REP
    LGBM -->|"out-of-fold scores"| REP
    MLQ -.->|"runs training jobs"| SCORE

    classDef planned stroke-dasharray: 6 4,stroke:#888,color:#666,fill:#f6f6f6;
    class SUB,KAG,DISC planned;
```

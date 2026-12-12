# Architectures

Three graphs:
1. The omni network: one model, the target.
2. The whole solution around it: data, stores, candidates, training, inference, submission.
3. W1: the served baseline it has to beat.

Snapshot 2026-11-16. Code: `.worktrees/omni`, branch `omni-one`, package `src/casmi/models/omni/`.
- What is computed: [target design](history/e2s-target-design-2026-11-15.md).
- How it is built: [omni design](history/omni-model-2026-11-15.md).
- Measurements: [ABLATIONS.md](../ABLATIONS.md), "One-model toy tests".

Legend: solid = built in `casmi.omni`. Dashed = designed, not built, or only added if a measurement asks for it.
Labels C1-C5 refer to the omni design's binding constraints.

## 1. Omni network

Every part sits behind a switch in `model.OmniConfig`. With every switch off, the network is rung 1, which is fwd-v2's
network without the library embedding (`tests/models/test_omni.py` checks this).

```mermaid
flowchart TD
    subgraph IN["Inputs"]
        X["Query spectra x, 1-9 per query:<br/>every peak (no top-128 cut), CE, adduct, instrument"]
        C["Candidate c: drawn graph, formula"]
        META["c's source class, literature count"]
        OWN["c's own library spectra (C1 cells only)"]
    end

    subgraph Q["Q: query trunk, once per query (query.py)"]
        QT["One token per spectrum + peak tokens"]
        QS["Per spectrum: latent z, offsets to u1 and u2, r(x),<br/>detection-floor shift, reliability rho_x"]
        QP["Per peak: noise gate g_p, state q_p"]
        QT --> QS
        QT --> QP
    end

    subgraph S["S: structure trunk, once per candidate, query-free (structure.py, lattice*.py)"]
        GT["Graph transformer: atom states"]
        FR["Fragment rows: up to 3 cuts, ±3 H, water losses,<br/>pooled to formula rows (~262 per molecule)"]
        LR["Lattice rows: every other subformula, psi(c) × e(u, a);<br/>unseen rows normalised exactly on the device"]
        KN["Per row × adduct class:<br/>alpha, E, kappa, eta, w"]
        GT --> FR --> KN
        GT --> LR --> KN
    end

    subgraph E["E: emission, per candidate × spectrum (emission.py)"]
        EK["Kinetics logit:<br/>alpha − (E − kappa)·u1 − eta·u2 + ⟨w, r⟩ + transmission spline"]
        EO["Observation model: exact isotope sub-items,<br/>detection limit, per-peak noise, ppm terms"]
        LL["log p(x ∣ c, z)"]
        EK --> EO --> LL
    end

    subgraph R["R: readout, per candidate (readout.py)"]
        RE["(row, peak) edges: row state (detached, C1), q_p,<br/>predicted share, ppm error"]
        RL["One logit R(c), attention-pooled over peaks"]
        RE --> RL
    end

    G["G: edit head (seed, cut, Δ)<br/>interface only: H1 failed (edit.py)"]
    PR["Prior: beta_class + gamma·min(log1p(lit), cap)<br/>six scalars, fitted with the rest frozen (prior.py)"]
    OR["Own-reference term: F2 calibrated<br/>log-likelihood ratio, inference only"]
    DEC["score(c) = lambda·log prior + tau·Σ_x rho_x·log p(x ∣ c, z) + R(c) + own ref<br/>softmax over metric keys"]

    X --> QT
    C --> GT
    KN --> EK
    QS --> EK
    QS --> EO
    QP --> EO
    EO --> RE
    KN --> RE
    QP --> RE
    QS -- "rho_x" --> DEC
    LL --> DEC
    RL --> DEC
    META --> PR --> DEC
    OWN --> OR --> DEC
    QP -.-> G
    KN -.-> G

    classDef planned stroke-dasharray: 5 5
    class G planned
```

Notes:
- **Q is candidate-independent.** A candidate cannot buy z, and no library attention lives in Q (C3). Library memory
  reaches the model only as seeds and as the own-reference term.
- **Domain and instrument** reach calibration outputs only (C5). No arm embeds which library a spectrum came from.
- **Inputs.** Types, batch field names and a worked example are in [inputs.md](inputs.md).
- **R's inputs are detached** from S and E by default (C1). Training R with their gradient is a separate arm.

## 2. Overall solution

```mermaid
flowchart TD
    subgraph DATA["Allowed data (AGENTS.md; no NIST, no vendor libraries)"]
        DB["Structure DB: PubChem, COCONUT, LOTUS and other open sets<br/>90.8M rows (isomer store)"]
        LIB["Spectra: MassSpecGym, Enveda-180, GNPS-NIST14-MATCHES,<br/>competition training data"]
        TEST["Hidden test: ~400 queries, timsTOF, 20/40/60 eV,<br/>[M+H]+ 79 %"]
    end

    subgraph STORE["Computed once per structure or spectrum (docs/data.md)"]
        GD["graph_drawn + DigestStore:<br/>drawn graphs, skeleton certificate-v1, identity"]
        ISO["Isomer store: formula and skeleton masks,<br/>metric keys, fingerprints"]
        FS["Fragment store (molstore_k3)"]
        SS["SpectrumStore: corpus, library"]
        SG["Reach seed graphs + cuts"]
    end

    subgraph CAND["Candidates per query"]
        WIN["Whole database window:<br/>every formula within tolerance, ~11k rows"]
        GEN["Reach generator: one exchange from seeds,<br/>exact enumerator (casmi.generate.exchange)"]
        CAS["s0-class cascade, K ≥ 1024<br/>only if profiling forces it"]
    end

    subgraph TRAIN["Training: one run, one optimiser, shared trunks (train.py)"]
        KG["kgroups units: same-formula members + list rows;<br/>certificate leak masks, one dataset class per unit (C5), truth deletion for C3"]
        SA["A: NLL on every library spectrum"]
        SB["B: matching. Query direction +<br/>donor-centred candidate direction (C1), mined negatives (C4)"]
        SC["C: edit pairs (only if G is built)"]
        GATE["Gates: NLL guard, swap control under 1/3 of the gain, e180 rule;<br/>every arm also read against W1 on evaluation cells (evaluate.py, .5415)"]
        PF["Prior fit on S2, network frozen"]
        REL["Release: retrain with evaluation molecules in"]
        KG --> SA & SB & SC
        SA & SB & SC --> GATE --> PF --> REL
    end

    NET["Omni network (graph 1)"]

    subgraph INF["Inference: a search under the model"]
        I1["1. Q once"]
        I2["2. S + E over the whole window: lambda·prior + tau·L"]
        I3["3. R + own-reference term on the top 256"]
        I4["4. Seeds = top database rows ∪ library structures;<br/>enumerator makes products"]
        I5["5. S + E + R on the products"]
        I6["6. Second exchange from top products<br/>(only if offline M4 beam recall passes)"]
        I7["7. Listwise posterior over the union,<br/>dedup by metric key, top 25"]
        I1 --> I2 --> I3 --> I4 --> I5 --> I6 --> I7
        I5 --> I7
    end

    SUB["Kaggle kernel on two T4s:<br/>≤ 25 SMILES per query, scored by MRR@25"]
    W1["W1 baseline: public .484 (graph 3)"]

    DB --> GD & ISO & FS
    LIB --> SS
    DB --> SG
    LIB --> SG
    ISO --> WIN
    SG --> GEN
    WIN -.-> CAS
    GD & FS & SS & ISO --> KG
    GEN --> KG
    REL --> NET
    NET --> I1
    TEST --> I1
    WIN --> I2
    CAS -.-> I2
    GEN --> I4
    I7 --> SUB
    W1 -. "baseline to beat" .-> GATE

    classDef planned stroke-dasharray: 5 5
    class CAS,SC,I6 planned
```

Notes:
- **Where hidden weight is lost.** Leaderboard probes P-A (.417) and P-B (.012) on W1 read as: the loss is
  mostly truths W1 does not list (reach), not their order (lead notes, 2026-11-12). Under that reading the
  whole-window scorer (step 2) and generation (steps 4-6) carry most of the remaining gain.
- **Open question: the zero stratum** (~.22 of hidden weight). It is either non-database truths or unlisted PubChem
  rows. The answer decides how much goes into G and generation (omni design, "Open").
- **Training ladder.** Control; + E; + matching; + Q; + R; + prior; + G. Each step also has a removal arm on the full
  model.

## 3. W1, the served baseline

The cascade served at public .484. Dashed boxes are W1's extensions. [Interfaces and artefacts](data_model.md).
In the omni table "What it replaces":
- fwd-v2 becomes E.
- The inverse first stage becomes the whole-window E.
- Analogs become seeds plus the own-reference term.
- The ranker and stage 2 become R plus the prior.

```mermaid
flowchart TD
    Q["Spectrum set + acquisitions"] --> POOL["Mass retrieval + NP edits"]
    POOL --> E["Inverse + library + analogs + priors"]
    Q --> E
    E --> R1["Stage 1"]
    R1 -.-> G["W1: guided edits + score new products"]
    G -.-> R1G["Guided stage 1"]
    R1 --> K["Top-K"]
    R1G -.-> K
    K --> F["Separate forward density"]
    Q --> F
    F -.-> READ["W1: per-peak readout"]
    F --> R2["Stage 2 fusion"]
    READ -.-> R2
    E --> R2
    R2 --> OUT["Metric dedup → ≤25 SMILES"]
```

The earlier "proposed shared actions" graph ([plan](shared-actions-plan.md)) is superseded by graph 1. It is kept in
git history.

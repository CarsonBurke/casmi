# Architectures

## Implemented

Main cascade; dashed W1 extensions. [Interfaces/artifacts](data_model.md).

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

## Proposed shared actions

[Design](shared-actions-plan.md). Parameter sharing is a controlled choice.

```mermaid
flowchart TD
    Q["Spectrum set"] --> P["Retrieval / structure proposal"]
    P --> M["Candidate graphs"]
    M --> F["Acquisition-conditioned process decoder"]
    M --> I["Inverse paths / assignments"]
    Q --> I
    F --> E["Evidence integration + decision"]
    I --> E
    Q --> E
    I --> C["Mapped construction / repair"]
    E --> C
    C --> M
```

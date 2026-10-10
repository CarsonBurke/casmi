# <Short name>: <full title>

| | |
|---|---|
| Authors, venue, year | |
| Links | arXiv / DOI / code |
| Full text | [full/<slug>.md](full/<slug>.md) |
| Task | de novo generation / forward prediction / inverse retrieval / pretraining / benchmark |
| Input → output | e.g. MS/MS spectrum (+ formula) → ranked SMILES |

## Claim in one paragraph

What the method does and its headline result, in plain words.

## Method

Architecture, conditioning (formula? scaffold? fingerprint?), training objective, decoding/search, and the
pieces that matter for reproducing it. Equations as plain text, no LaTeX.

## Data

Training and evaluation datasets, sizes, splits (random / scaffold / MCES), instruments. Flag any use of
NIST, NPAtlas, NPASS or HMDB (forbidden for us; AGENTS.md).

## Results

Tables copied with their exact numbers and the source table/section. Include baselines from the same
table. State the candidate-set or decoding setting each number assumes (e.g. formula given, ≤256
candidates, top-k of n samples).

## Limitations and caveats

What the authors concede, and what a careful reader should doubt (leakage, oracle inputs, small tests).

## Relevance to CASMI

How it maps onto our problem (formula is known; the top candidates often share the truth's scaffold;
natural products; MRR@25; T4 inference budget), what we could adopt, and what it predicts for us.

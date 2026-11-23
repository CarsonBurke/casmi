---
date: 2026-11-19
line: legacy
arm: toy-two-unknowns
status: completed
result: two linked unknown spectra: up-to-eight top-1 .603 at scale, true-minus-swapped RR@25 +.001; W1 .919 vs joint .725 on 239 endpoints; matched-peak readout not incorporated
topics: toy, library-matching
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11250 at b2b89c7b
---
### toy-two-unknowns (2026-11-19, completed)

Can two unidentified spectra identify each other through the fragment peaks that stay fixed or shift with precursor mass? The split groups query keys at Morgan similarity ≥.90, binds detected mirrors, and holds out all 250 NP examples and a hash-selected third of other components. A modified-cosine link pairs two different true formulas in the same acquisition pool. Each endpoint receives its true key and up to seven hash-selected measured isomers. Both identities remain latent. The conditional logit integrates all assignments. It trained to convergence at 38, 76, 152 and 304 disjoint training pairs. Predictions, precisions, manifests and per-endpoint reads are in `data/tmp/toys_20261119/astra/{RELATION_NOTES.md,RELATION.md,relation_*.parquet,relation_results.json}`. Implementation is in `scripts/toys/relational.py`.

The forecast was .88–.97 top-1 on binary links with cosine ≥.8 and six matches. On 21 such held-out pairs, the joint model achieved .810, unary fragment coverage .762, and unary plus graph resemblance .810. With up to eight options, their top-1s were .571, .425 and .571. Independent reference spectra uniquely distinguished 16/16 strong-link binary endpoints with a different-library reference for every option. Across all 164 held-out pairs, up-to-eight joint top-1 followed .597/.603/.611/.606 with scale. Replacing the neighbour and its options gave true-minus-swapped RR@25 +.001 (edge-paired SE .009, 152 pairs). On the 239 endpoints completely scored by W1, W1 achieved .919 RR@25 and joint .725. All-query opportunity was limited to the 328/1,028 held-out queries reaching a pair, including 114/250 NP examples. The experiment does not support incorporating this matched-peak readout. Job 21482 consumed 7.50 scope CPU-s, 1.83 GiB process peak RSS, zero GPU.


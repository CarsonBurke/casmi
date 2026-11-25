---
date: 2026-11-24
line: lead
arm: gems-spectra-per-molecule-gate
status: completed
result: "library-copy GeMS propagation gate closed (null): on clean series-held-out novel NPs (np500, pure public-NP subset n=401 excluding timsTOF queries and e180-only nearest relatives, controlling for nn Tanimoto, log(N), neighbourhood count, heavy atoms, and query scan count), accuracy does not rise with nearest training relative's spectra count (kin2 RR coef -.014 +- .014 p=.30; kin2 info +.031 +- .052 p=.54; S1-P xe contrast rank-1 -.023 +- .015 p=.13; S1-P xe contrast +.035 +- .051 p=.50; f844 RR -.015 +- .013 p=.26). Corpus NP structures (23,932 COCONUT/LOTUS molecules) already have median 8 / mean 30.2 spectra each (63.6% >= 5, 47.0% >= 10), and S1-P samples 1 spectrum per molecule per epoch. Do not build library-copy GeMS propagation or download the remaining ~85 GB of GeMS shards; unlabelled-structure pseudo-labelling onto unmeasured COCONUT/LOTUS structures remains open once a provenance-free reader passes its gate."
topics: np-chemistry, inverse, omni, training-recipe, eval-protocol
code: data/tmp/lead/gems_gate_controlled.py
scratch: data/tmp/lead/gems_gate_controlled.json
---

## 2026-11-24: GeMS library-copy propagation gate (lead)

### Question

Does held-out natural-product ranking accuracy (`omni kin2`, `S1-P xe`, `f844`) rise with the number of training spectra per molecule of nearby training structures? This is the registered gate (`docs/lead.md`) for whether to build GeMS cosine-matching label propagation (which copies labels from already-labelled library spectra onto matching unlabelled GeMS spectra, adding replicate Orbitrap scans of existing training molecules rather than new structures) and whether to download the remaining ~85 GB of GeMS shards.

Prior records checked (`python -m casmi.records find gems`):
- `docs/lead.md`: GeMS shard C.0 covers 42.8% of the 250 NP eval molecules at cosine >= .8, but library-copy propagation adds replicates of already-labelled molecules; downgraded to build only if NP reader accuracy rises with training spectra per molecule.
- `src/casmi/inverse/train.py`: S1-P samples one spectrum uniformly per eligible training molecule each epoch.

### Measurement

1. **Corpus spectra-per-molecule baseline (`data/corpus/structures.parquet` joined to `data/db/structures.parquet`):**
   - Non-NP molecules (`n = 250,262`): median 4.0, mean 5.84, 5.2% with 1 spectrum, 43.1% with >= 5, 10.3% with >= 10.
   - NP-database molecules (`in_coconut | in_lotus`, `n = 23,932`): median **8.0**, mean **30.19**, 15.6% with 1 spectrum, 24.4% with <= 2, **63.6% with >= 5**, **47.0% with >= 10**.

2. **Confound check on `np500` (`data/tmp/lead/gems_gate.py`, mlq 24724, 33 s, 0.85 GB anon):**
   - Uncontrolled across all 500 `np500` queries, accuracy peaked sharply in the `nn_nspec in 3-7` bin and dropped at `8+` (`kin2` RR `.588 -> .753 -> .544` in Tanimoto `0.5-0.7`).
   - Cause: **enveda-180 confound**. In the `3-7` bin, 43.3% of nearest training relatives are `enveda-180`-only molecules (and 30.6% of queries are timsTOF), against 3.6% in `1-2` and 2.8% in `8+`.

3. **Controlled read on pure public-NP `np500` (`data/tmp/lead/gems_gate_controlled.py`, mlq 24727, 32 s, 0.72 GB anon):**
   - Restricted to non-timsTOF queries whose nearest `series-guard-v2` training relative is not `enveda-180`-only (`n = 401`).
   - OLS controlling for `log1p(pub_nspec)`, `pub_tan`, `log1p(N)` (pool size), `log1p(n_ge50)` (training relatives at Tanimoto >= 0.5), `heavy`, and `log1p(q_nspec)`:

| metric (pure pub-NP, n=401) | coef on `log1p(pub_nspec)` | SE | p | bin `1-2` (n=101) | bin `3-7` (n=67) | bin `8-25` (n=97) | bin `26+` (n=136) |
|---|---|---|---|---|---|---|---|
| `kin2` RR (db) | -0.0140 | 0.0135 | 0.30 | .5846 | .5895 | .5091 | .5169 |
| `kin2` info (nats) | +0.0314 | 0.0516 | 0.54 | 3.403 | 3.523 | 3.146 | 3.639 |
| `S1-P xe` contrast rank-1 | -0.0225 | 0.0150 | 0.13 | .3465 | .3433 | .2474 | .2647 |
| `S1-P xe` contrast (nats) | +0.0348 | 0.0514 | 0.50 | 3.030 | 3.191 | 2.732 | 3.310 |
| `f844` RR (db) | -0.0149 | 0.0131 | 0.26 | .5108 | .4897 | .4649 | .4404 |

### Decision & Scope

- **Gate closed (null):** no positive relationship between nearest-relative training spectra count and held-out NP ranking accuracy across `omni kin2`, `S1-P xe`, or `f844`. Combined with corpus NPs already carrying median 8 / mean 30 spectra per molecule and S1-P sampling 1 spectrum/molecule/epoch, library-copy GeMS propagation is not built and the remaining ~85 GB of GeMS shards are not downloaded.
- **Caveat / what stays open:** this is an observational cross-sectional check (residual chemistry confounding across spectra-count bins cannot be excluded, though pool size, Tanimoto, neighbourhood density, and heavy-atom count are controlled). It closes *library-copy replicate propagation*; it does **not** close *transductive pseudo-labelling of unlabelled GeMS spectra onto the ~440k unmeasured COCONUT/LOTUS structures* (which adds new molecules, not replicates) once a provenance-free reader passes its gate.

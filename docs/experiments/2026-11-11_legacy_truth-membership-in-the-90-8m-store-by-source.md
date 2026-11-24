---
date: 2026-11-11
line: legacy
arm: truth-membership-in-the-90-8m-store-by-source
status: legacy
result: 96% of e180 truths are PubChem-only rows in the 90.8M store (517/536 C2, 444/464 C3), nearly all without literature link; only 7 of 2,750 truths lack a formula group; "non-database share .3" not supported
topics: c3-absent-truth, data-sources
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10562 at b2b89c7b
---
### Truth membership in the 90.8M store by source (2026-11-11; agent e2s-serve; scripts `data/tmp/e2s_serve_20261111/truth_sources.py`, `formula_absent.py`)

Store = `data/db/structures.parquet` (PubChem dumps, COCONUT 10-2026, LOTUS) only; no spectral corpus or evaluation
table is read when it is built; 0 of 90,821,723 rows lack a source bit. Membership by stored key in the truth's
formula group. n; in store; PubChem; COCONUT; LOTUS; PubChem-only; PubChem without literature/patent link:
  e180 C2 536; 517; 517; 0; 0; 517; 497        e180 C3 464; 444; 444; 0; 0; 444; 430
  np C1 40; 40; 40; 40; 29; 0; 0               np C2 113; 110; 110; 110; 92; 0; 0      np C3 97; 97; 97; 96; 81; 1; 0
  pub C1 136; 128; 128; 128; 75; 0; 0          pub C2 779; 740; 739; 738; 312; 0; 0    pub C3 585; 562; 561; 559; 245; 0; 0
Rows within 10 ppm of an in-store truth's mass (median / p90; formulas in the window, median): e180 10,481 /
17,755 / 29; np 5,214 / 12,908 / 28; pub 4,822 / 12,190 / 32. e180: depositor records median 3, 263 of 1,000 with
at most 1, literature count 0 for 990. Truth's formula has no store group: 7 of 2,750 (all pub); of the 112 truths
outside the store, 7 (e180 0/39, np 0/3, pub 7/70).
Reading. e180 C3's ".761 truth in no list" (design doc, finding 1) is about W1's shortlists, not database
membership: 96 % of e180 truths are PubChem rows, nearly all with no literature or patent link, so on e180 a
whole-slice scorer has the truth in its candidate set and the task is rank 1 among about 10k rows. np/pub
membership is by construction of those pools (COCONUT). Whether hidden truths share e180's membership is not
shown by these tables; the hidden zero stratum (about .22 under the fitted mixture) could be PubChem-only rows
that W1 never lists as well as non-database truths. The earlier reading "non-database share about .3" was drawn
from list absence and is not supported as stated. Probes P-A/P-B do not separate these two either.


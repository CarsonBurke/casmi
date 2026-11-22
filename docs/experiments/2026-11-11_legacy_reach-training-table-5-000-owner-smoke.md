---
date: 2026-11-11
line: legacy
arm: reach-training-table-5-000-owner-smoke
status: legacy
result: reach training-table smoke (5,000 owners): 0.67/0.43 worker-s per owner, full build est 5.5-7 h; truth made .54/.62 for training vs .72/.78 held-out owners (population difference); decoy formulas median 8 generated rows
topics: generation, speed
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10636 at b2b89c7b
---
### Reach training table: 5,000-owner smoke (2026-11-11; agent e2s-reach; `data/decoys/reach/splits/parts_5000/`, `data/tmp/reach_20261111/predictions.md`)

reach.py VERSION 3 (held-out owners built without skeleton blocking, column `unblocked`), 300 rows/owner, job 19695.
Cost at 6 workers on a loaded machine: part 0 (3,630 held-out + 466 training owners) 0.67 worker-s/owner; part 1
(904 training) 0.43 (predicted .30-.45). Full build of 273,179 owners about 5.5-7 h wall; idle figure was 0.338
CPU-s/owner. Parent peak 6.7 GiB, workers 0.5 GiB each.
Share of generated rows that are database structures: held-out unblocked .034 (.008 when masked; predicted
.05-.15), training .021. Truth made for .54 (novel) / .62 (known) of training owners against .72 / .78 of
held-out owners; held-out owners' top seed is an NP-database row .58 of the time against .10-.18 for training
owners, mean top-seed Tanimoto .69-.74 against .63-.70 (read as population difference, not tested further).
Decoy-formula rows (448 training owners, 894 formula lists): median 8 rows per wrong formula, mean 40, .27 of
formulas none, .025 full (predicted near-full). Serving will see the same asymmetry, so the count of generated
rows in a formula is itself formula evidence at serving; lists are not padded.


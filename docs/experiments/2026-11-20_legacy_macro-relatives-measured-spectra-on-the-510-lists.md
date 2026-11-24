---
date: 2026-11-20
line: legacy
arm: macro-relatives-measured-spectra-on-the-510-lists
status: legacy
result: nearest measured relatives' spectra do not separate truth from blockers: P(truth>blocker) .50-.56 vs placebo .45-.48; cross-fitted LambdaRank judge .713 incumbent, .696 with relatives, .695 placebo; no gain over placebo when fused
topics: analogs, library-matching, neural-ranker
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 15952 at b2b89c7b
---
### Macro · Relatives' measured spectra on the .510 lists (2026-11-20, CPU; no gain over placebo when fused)

The question was whether a candidate's nearest measured structural relatives, with their spectra, separate the truth
from the rivals W1 ranks above it. This is the zero-order test of "predict a rival's reference by transforming a
relative's spectrum". Population: eval_lists v1 key representatives at weight-2 rank ≤ 30 plus the truth. Readouts
use the 2,138 queries whose truth is in that set (incumbent .712 judge there). Library: the eval-protocol usable
library minus query-spectrum copies and low-resolution spectra (1,978,716 spectra). Relatives: 11 nearest by exact
Morgan r2/2048 Tanimoto, with the candidate's own key kept (with an own-key flag) or removed. Placebo: the same with
the spectra of the nearest-mass query of another key.

- Truths and blockers share relatives. Median nearest-relative Tanimoto, own key removed: pub .742 vs .730, np .775
  vs .691, e180 .647 vs .653.
- Within a query, close relatives do not separate truth from blocker. Paired P(truth > blocker) on best relative
  similarity (np and pub): ≥ .85 .507, .7-.85 .502, .5-.7 .537, < .5 .561. The placebo gives .45-.48.
- Over all 2,840 W1-lost pairs: .543 against .494 for the placebo.
- Cross-fitted LambdaRank (formula folds), judge: incumbent .713; adding relative Tanimoto and spectra .696;
  adding placebo spectra instead .695. On W1's weight-2 score: .714, .693 and .696. Real equals placebo within .01
  in every class. Relative evidence alone scores .241 against .210 for the placebo.
- Protocol artefact: an own-measured-reference flag with deploy spectra costs C1 .875 → .67-.74. C2/C3 truths never
  have their own reference, while 20-27% of blockers do. Any rival-reference channel must withhold or balance it.
- Reading: the zero-order transfer signal is real but weak, and the fitted rankers cannot use it. Together with
  rethink T1 (c2 matches a cross-library reference on held-out measured pairs), this moves the design away from a
  reference-simulator centre (`docs/macro-2026-11-20.md`). The doc's largest measured ranking gap is c2's structure
  offset. It also corrects the stale-C3 reading: static C3 is a simulated deletion. The hidden absent share is not
  identified by the board: about .35 if hidden ranking of present truths matches eval, lower if harder, with no
  hard upper bound, because known-first (.474) measures net interchange, not absent-truth credit.
- A first run had four defects, found by an independent red team: a leaky population for the band table, a
  Tanimoto ≥ .999 test standing in for own key (13% of pub truths have a different-key Tanimoto-1 relative), a
  placebo loop that skipped some nearest-mass neighbours, and fitted-arm losses read as noise. The numbers above
  are from the corrected rerun.

Cost: two builds, 1,195 and 1,125 CPU-s, 1.76-2.07 GB anon peak, zero GPU; reads a few CPU-min.
[Scripts](scripts/macro/) · [Per-candidate scores](data/tmp/macro_20261120/relatives/cands.parquet) ·
[Readout](data/tmp/macro_20261120/relatives/read.json) · [Receipt](data/tmp/macro_20261120/relatives/build.json)


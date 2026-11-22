---
date: 2026-11-20
line: legacy
arm: physics-candidate-axis-channel-preparation
status: legacy
result: pre-registration only: candidate-axis vs pooled fragment channel on the writer-free judge, only cell counts priced; read in legacy_physics-pooled-versus-candidate-axis-judge-on-independent
topics: neural-ranker, forward-model
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16109 at b2b89c7b
---
### Physics · Candidate-axis channel preparation

The fragment channel exposes per-drawing, per-observed-peak states and
an explicit match mask. The axial arm adds peer attention within exact
query/scan/peak columns and smoothed within-pool support weighting before
candidate pooling. The matched pooled control uses the same fragment
inputs, cell projections and parameter count. Missing views have no
cells, and columns with no explained cells contribute zero. Both arms
use the existing writer-free listwise Judge and the same whole-list
budgets.

Offset-only pricing found 115,035 synthetic cells across 512 lists and
666,489 measured cells across 122 fit lists. The largest lists have 256
and 17,250 cells respectively. The forecast was low because query
peaks repeat across candidate views. The lookup took .0124 CPU-s and
.032 GiB anonymous peak. Both arms are selectable through
`fragment_mode=axial_compare`. No fit or ranking result yet.
[Protocol](docs/history/physics-2026-11-19.md#peak-by-candidate-comparison) ·
[Cell price](data/tmp/physics_20261119/axial_price.json).


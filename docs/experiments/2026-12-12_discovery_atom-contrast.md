---
date: 2026-12-12
line: discovery
arm: atom-contrast
status: planned
result: unknown
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_contrast.py
scratch: data/tmp/discovery_atom_contrast_20261212/
---

## 2026-12-12: atom-contrast (discovery)

Search counterfactual prior found [41278](2026-12-12_discovery_retrieval-null.md) simple retrieval mean removal. [41565](2026-12-12_discovery_atom-events.md), [41589](2026-12-12_discovery_atom-triad.md) model event weights with no requirement to supervise weak ion yields. [41581](2026-12-12_discovery_atom-reciprocal.md) measured-only blocks fail native NP500. Apply [41597](2026-12-12_discovery_atom-origin.md) isolated point supervision on the exact native training choices of 41589. Hold all other peaks away from each vote. Jointly learn graph prior on top of frozen external price with its own loss, then detach that prior for point training. Contrastive signal per ion expressed relative to this baseline. Additional auxiliary fine spectrum reconstruction. No supervision between slots from the same source category. Build a score aggregator over detached point outputs, train conditional NLL on the entire slate. No additional data. Same exposed top15 tests.

Compare aggregation vs arithmetic mean scaled 8, omit K3, count-only K3, graph prior alone, remove competitive cues. Predict .829 joint internal, .66 graph, W1 +.002, H1 +.003, NP500 −.002, prospective +.005, history −.001. Improvement across native slates essential. Same cost as 41588 less recurrence. Profile 96+ steps 7G host 16 GiB device 2 CPUs 50s, ~13 GPU-s .005 CPU-h 3.1 GiB RSS vs 6s setup and 2.24 GiB anon.

### 2026-12-12 · 41603

98 updates including all high lengths 2.34s, warm 7.95ms at 32. 10.44 CPU-s scope, 2.78 GiB RSS 2.12 anon 11.58 reserved. Score loss is 4× single-ion CE given stopped offset + .4× graph CE + .25× global CE + aggregate CE + .5× pair + fine reconstruction. Graph prior also sees direct aggregate/global supervision. 20,376 updates plus validation predict 190 GPU-s .054 CPU-h vs 6s upload 145s warm, ~2.9 GiB RSS vs 2.12 anon. 5G 14 GiB device 2 CPUs 246s. Issue via atom_contrast FIT_SHA, verified recipe and K3 top15 as 41591. 5G 9 GiB device 2 CPUs 51s predict 15 GPU-s .005 CPU-h 3 GiB RSS vs 6s setup 2.1 GiB anon. Grader atom_challenge_grade contrast, 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs .98 anon 8.57s.

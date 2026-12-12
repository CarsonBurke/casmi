---
date: 2026-12-12
line: discovery
arm: atom-contrast
status: completed
result: 41609 held .81823. .25 updates W1 −.00386 [−.00854,+.00025], NP500 −.00361 and prospective +.00121. All five intervals include zero.
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_contrast.py
scratch: data/tmp/discovery_atom_contrast_20261212/
---

## 2026-12-12: atom-contrast (discovery)

Search counterfactual prior found [41278](2026-12-12_discovery_retrieval-null.md) simple retrieval mean removal. [41565](2026-12-12_discovery_atom-events.md), [41589](2026-12-12_discovery_atom-triad.md) model event weights with no requirement to supervise weak ion yields. [41581](2026-12-12_discovery_atom-reciprocal.md) measured-only blocks fail native NP500. Apply [41597](2026-12-12_discovery_atom-origin.md) isolated point supervision on the exact native training choices of 41589. Hold all other peaks away from each vote. Jointly learn graph prior on top of frozen external price with its own loss, then detach that prior for point training. Contrastive signal per ion expressed relative to this baseline. Additional auxiliary fine spectrum reconstruction. No supervision between slots from the same source category. Build a score aggregator over detached point outputs, train conditional NLL on the entire slate. No additional data. Same exposed top15 tests.

Compare aggregation vs arithmetic mean scaled 8, omit K3, count-only K3, graph prior alone, remove competitive cues. Predict .829 joint internal, .66 graph, W1 +.002, H1 +.003, NP500 −.002, prospective +.005, history −.001. Improvement across native slates essential. Same cost as 41588 less recurrence. Profile 96+ steps 7G host 16 GiB device 2 CPUs 50s, ~13 GPU-s .005 CPU-h 3.1 GiB RSS vs 6s setup and 2.24 GiB anon.

### 2026-12-12 · 41603

98 updates including all high lengths 2.34s, warm 7.95ms at 32. 10.44 CPU-s scope, 2.78 GiB RSS 2.12 anon 11.58 reserved. Score loss is 4× single-ion CE given stopped offset + .4× graph CE + .25× global CE + aggregate CE + .5× pair + fine reconstruction. Graph prior also sees direct aggregate/global supervision. 20,376 updates plus validation predict 190 GPU-s .054 CPU-h vs 6s upload 145s warm, ~2.9 GiB RSS vs 2.12 anon. 5G 14 GiB device 2 CPUs 246s. Issue via atom_contrast FIT_SHA, verified recipe and K3 top15 as 41591. 5G 9 GiB device 2 CPUs 51s predict 15 GPU-s .005 CPU-h 3 GiB RSS vs 6s setup 2.1 GiB anon. Grader atom_challenge_grade contrast, 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs .98 anon 8.57s.

### 2026-12-12 · 41609/16/19

Selected epoch 15 graph .647055, global .728305 and joint .818234 with NLL .833257. Fit 243b1ca8c9ddb900b0a2be7bbde4badcae5ba794b8b06a67ae13b65f1deabf1b. Issue 9ee4d62d2f24b92080be3395bdb41a7e93ce6e022a99cee179e13e2d109ec000. Grade 532f938bb30f6ae2238d7ffb313a2b6b713600e764243c88085b6d600d832ca7.

| panel | .25 all delta [95%] | lost/restored heads | vs mean | vs removing K3 |
|---|---:|---:|---:|---:|
| history |−.00266 [−.00965,+.00350]|13/7|+.00511|+.00136|
| prospective |+.00121 [−.00315,+.00542]|15/17|+.00573|+.00226|
| W1 |−.00386 [−.00854,+.00025]|8/4|+.01006|−.00003|
| H1 |−.00569 [−.01749,+.00571]|2/1|+.02061|+.00112|
| NP500 |−.00361 [−.00895,+.00097]|4/1|+.02146|+.00216|

The aggregator rescales many common peak votes. It gains vs crude averaging even where it loses to leaving the prior intact. Suppressing competitive context gains .00138 W1, .00484 H1, .00357 NP500. The prior has been optimized with separate and end-to-end gradients and still does worse than the actual external prior on validation. Joint supervision and donor pricing do not isolate all deployment biases. No submission. Fit 188.39s 189.37 CPU-s 2.93 RSS 2.20 anon 11.58 reserved. Issue 8.58 CPU-s 2.92 RSS 2.16 anon 1.96 reserved, grade 10.87 CPU-s 2.53 RSS 1.02 anon.

---
date: 2026-12-12
line: discovery
arm: atom-horizon
status: planned
result: unknown
topics: neural-ranker, training-recipe, inverse, instrument-shift
code: scripts/discovery/atom_horizon.py
scratch: data/tmp/discovery_atom_horizon_20261212/
---

## 2026-12-12: atom-horizon (discovery)

[Nested](2026-12-12_discovery_atom-nested.md) tests a masked-measurement likelihood ratio on the selected 23-way competitions. [39308](2026-12-12_discovery_nitrogen-coverage.md) only 175 FIT N-free O4, [39714/83](2026-12-12_discovery_deployment-measurements.md) 2614 supplemental. [41724](2026-12-12_discovery_reaction-supply.md) acquisition-linked branch detection NLL .888→.647 internally, predominantly long hydrocarbons. [41779](2026-12-12_discovery_atom-response.md) training positive ion intensities with these compounds did not establish ranking improvement. [41400](2026-12-12_discovery_atom-grounded.md) K1 +.00939 prospective −.00613 W1.
Ask whether **general chemical training across diverse same-composition alternatives**, including expanded chemical coverage and complete weak ion supervision, teaches an update for this portion of measurement space. Fit to both nested fields. Use uncensored 65,960 retained FIT plus all 70,662 B4 from 41356, 7,394 of them forced (no source exposure). Half of crops preserve all scans, a quarter one, remainder up to two. No external prices into either branch and no producer feature. Use 8-of-129 exponential race with exact post-selection conditional loss under target exchange (uniform eligible negatives when forced), preserving exposure to all training alternatives and refreshing rivals on every pass. At issue compare blind increment, conditional increment, hidden-only assignment intervention, and new full prediction against same incumbent prefix. No joint identification of effects of different training data and different alternative sampling from Nested. Predict −.06 training NLL from restored observations, +.005 prospective +.003 historical +.001 W1 in conditional .25, +.003 W1 N-free O4. Scope production only, no held evidence, no evaluation on reserved, new rosters, H1 or NP500. Use only exposed benchmarks 845 history, W1 decisions and 1,438 prospective. Neither training nor comparisons here justify release. Precommit full 24 passes because exposure per rival is lower than full prefix training.
CPU gradient/offset fixtures 3G 2 CPUs 38s .003 CPU-h ~1 GiB RSS vs .55 imports. Profile 64 steps plus extremes on real path. 7G host 2 CPUs 24 GiB device 85s ~29 GPU-s .009 CPU-h ~3.9 GiB RSS vs ≥8s transfer and preprocessing plus ~1s minimum dense work. Expect extra activation for doubled paths at large L restricted by splitting B128 into chunks with BL ≤4096. 41356 and 41775 each stage the aligned tapes, the combined setting must retain the graph and both kinds of event. Full budget after profiling.

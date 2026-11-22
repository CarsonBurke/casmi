---
date: 2026-11-10
line: legacy
arm: e2s-stage-2-design-recorded-and-decoder-study-pre-registered
status: legacy
result: pre-registration only: E2S stage-2 decoder study (predicts median 60 valid completions, enumeration reach .40 of targets); no read in this record
topics: generation, architecture
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9905 at b2b89c7b
---
### E2S stage 2: design recorded and decoder study pre-registered (2026-11-10, before stage 1 has trained)

Design: `docs/history/e2s-design-2026-11-09.md`, "Stage 2 design". Localisation head on seeds, exact
valence/formula-constrained top-N decoding of masked regions in place of rollouts, recycling.

Model-free decoder study (uniform logits, temporal y2017 targets and their 20 seeds, CPU). Lead predictions:
- Valid completions of the true difference region, regions of 8 to 12 entries: median 60 (20 to 600), p90 2,000.
- True regions that are connected in the seed graph and fit in a radius-2 ball: .6 (.4 to .8) of pairs within
  12 entries.
- Reach by enumerating every compact region up to 12 entries over 20 seeds: .40 (.30 to .50) of targets, at a
  median above 10^5 distinct products per query, so unusable without localisation and logits.
Reading: if the true region has a median above 5,000 valid completions, exact decoding does not prune enough
and the stage needs a sequential (autoregressive within region) model instead of factorised logits.


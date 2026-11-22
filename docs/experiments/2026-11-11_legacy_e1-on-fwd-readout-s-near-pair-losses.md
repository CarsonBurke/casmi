---
date: 2026-11-11
line: legacy
arm: e1-on-fwd-readout-s-near-pair-losses
status: legacy
result: E1 complementary-pair signal fails on fwd_readout near-pair losses: W/decided .478 vs bar .60 (np .494, pub .471), decided only .098; pair/genealogy channels dropped
topics: forward-model, neural-ranker
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10819 at b2b89c7b
---
### E1 on fwd_readout's near-pair losses (2026-11-11; agent architect-wild; CPU; `data/tmp/kinetics_20261111/e1_fwd.py`, `e1_fwd/`)

A3 rows (`a3_short.parquet`); truth = best true row by fwd_readout; same-formula rivals with Tanimoto >= .5;
lost = rival above the truth (at most 10 per query); E1 variant B. Complementary pairs, np/pub lost (6,220
pairs, 1,036 queries): W 289 / L 316, W/decided .478 (pre-registered bar .60: FAIL), decided .098, W/all .047;
queries whose every capped lost near pair is won .012. np .494 (decided .163), pub .471 (.084). Controls:
np/pub won .540, e180 won .752, e180 lost 1/4 (decided .010). Energy-ordered nesting decided .002. Prediction
(.58-.70) missed low. Reading: the s0-pair signal (.746) is already in fwd-v2 (which pools complement states
per cut; mechanism not tested directly) and is at chance where its readout fails. Complementary-pair and
genealogy channels dropped from the fragment-kinetics design.


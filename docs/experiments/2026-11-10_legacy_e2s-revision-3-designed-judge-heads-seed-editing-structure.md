---
date: 2026-11-10
line: legacy
arm: e2s-revision-3-designed-judge-heads-seed-editing-structure
status: legacy
result: pre-registration only: E2S revision 3 judge heads (design, no run; t1 half-way rival gain 2.8 nats, pairwise accuracy .73, chain-rule RR among 8 flat .42); read in 2026-11-10_legacy_e2s-judge-arm-j-result.md
topics: architecture
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10013 at b2b89c7b
---
### E2S revision 3 designed: judge heads, seed editing, structure-only copies (2026-11-10, no run yet)

`docs/history/e2s-design-2026-11-09.md`, "Revision 3". Motive: `t1` at half way has rival gain rising (2.8 nats)
and pairwise accuracy .73 while chain-rule RR among 8 is flat at .42; the model is never shown a wrong
structure nor asked to rank. Model heads are in (`judge`, `atom_err`, `pair_err`, self-conditioning input,
default off). Data, losses and the warm-started run are to do; predictions get registered before that run.


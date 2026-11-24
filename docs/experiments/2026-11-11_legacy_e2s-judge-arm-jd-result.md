---
date: 2026-11-11
line: legacy
arm: e2s-judge-arm-jd-result
status: legacy
result: judge arm JD same-formula RR@25 .174 (.168 all), equal to J .174, below joint_mean .242 and gf_ll_80 .286; judge arms not continued as standalone scores
topics: neural-ranker, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10222 at b2b89c7b
---
### E2S judge arm JD: result (2026-11-11)

`data/tmp/e2s_20261109/jd1/score/measure.json`, A3 frozen shortlist, same-formula RR@25, np/pub C2/C3 macro:
JD .174 on scored queries, .168 on all; arm J was .174. The dense-supervision arm does not differ from J.
Both are below `joint_mean` .242 and `gf_ll_80` .286. The judge arms are not continued as standalone scores;
the judge stays in the design only as the top-rows stage of the slice scorer
(`docs/history/e2s-design-2026-11-11.md`).


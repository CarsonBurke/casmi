---
date: 2026-11-19
line: legacy
arm: challenge-observe-repeat-scan-dependence-and-measured
status: legacy
result: repeat scans: independent scan per exact rival cost MRR@25 .0100 (e180) and .0155 (Pluskal); same rival wins another scan .42/.43 vs .18/.22; np-ex bags entropy .882, c2 .870, F .853
topics: toy, likelihood-q
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11908 at b2b89c7b
---
### challenge-observe — Repeat-scan dependence and measured intersections with model errors

**toy-observe challenge, job 21559.** On measured repeats, independently drawing a scan for each exact rival reduced MRR@25 by .0100 on 310 difficult e180 acquisition cells and .0155 on 874 Pluskal cells. After one loss, the same rival won on a different scan .420/.434 of the time, versus .180/.219 for another same-band rival under the identical acquisition and truth. Dependence on the particular identity persists within those measured cells. On 159 actual np-ex bags and 755 cross-source measured rival entries, entropy scored .882, c2 .870 and F .853. Keeping every correct model comparison by oracle raised this to .959/.953. Measured comparisons cover only 62/738 c2 blockers and 79/21,936 F blockers. For all 250 DB windows, fixed transferred marginals admit .609 and .866 MRR@25 by two explicit dependence constructions. The .61–.79 cap and .30/.54 recoverable deficits cannot guide allocation as empirical limits. Read the paired outcomes and acquisition scope in [observe_findings.md](data/tmp/toys_20261119/astra/challenge/observe_findings.md).


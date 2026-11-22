---
date: 2026-11-20
line: legacy
arm: de-novo-ranking-adaptation-and-two-edit-reach-completed-cpu
status: completed
result: perfect ordering of written identities at existing ranks +.00235 native RR@25, true writes at rank one +.02131; two A/B edits reach at most 138/564 misses, upper bound +.03962 RR; no adaptation throughput measured
topics: editsearch-guided, c3-absent-truth, generation
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20824 at b2b89c7b
---
### 2026-11-20 · De novo ranking, adaptation and two-edit reach · completed CPU audits

On the frozen .510 rosters, perfect ordering among written identities at existing write ranks gained .00235 native-weighted RR@25. Giving those same true writes rank one gained .02131. The within-write oracle ranged from zero on 250 NP examples to .05243 on 1,000 Enveda examples. A capped historical reweighting with all 24 public score constraints and fixed class shares admitted gains of zero to .08021 for this oracle. Adding an independent verifier requires testing both reorderings and promotions across catalogue candidates, including the cost of wrong promotions. [Exact replay and transport](data/tmp/toys_20261119/astra/challenge_blockers/lit_section5/RESULT.md)

For SOUR-style pooled adaptation, the 400-molecule visible kernel input yields 29.42M distinct structure/acquisition evaluations in the narrow search windows. The .510 rehearsal left 5.68 h. Full online Phase 1 and synthesis exceed that margin in a serial extrapolation at the paper's rates. Reusing the scored shortlist and fitting only a spectrum-side head remains feasible to test. No adaptation throughput or score was measured on T4. [Window and runtime census](data/tmp/toys_20261119/astra/challenge_blockers/lit_section5/kernel/RESULT.md)

On 564 series-held-out, supplied-formula writer misses, one Type-A edit from ten fixed starts reaches 11–41 targets. A relaxed intermediate graph test bounds up to two A/B edits at 138/564, including 59/157 NP-like misses. Giving every surviving target its archived truth drawing and no new false candidates yields at most +.03962 RR with F+.1q across all 688 catalogue absences, or +.03770 across all 171 NP-like absences. No blind two-step products were ranked. [Predictions, graph witnesses and placement receipts](data/tmp/toys_20261119/astra/challenge_blockers/lit_section5/edits/RESULT.md)


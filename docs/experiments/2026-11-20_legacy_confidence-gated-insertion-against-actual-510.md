---
date: 2026-11-20
line: legacy
arm: confidence-gated-insertion-against-actual-510
status: completed
result: conditional gate net -.000213 [-.003246,+.003173] weighted RR vs .510 on 2,750 bags (NP 0 gains, 11 harms); uniform +.003308; keep .510, fresh-decode test unopened
topics: decision-layer-2q, shortlist
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12756 at b2b89c7b
---
### Confidence-gated insertion against actual .510 (2026-11-20, primary complete)

One promotion or abstention per query, using natural emitted candidates and every rank displaced by the promotion. Nested source/formula-held-out training and threshold selection. On 2,750 native bags (1,750 judged), the conditional gate gained .002970 and lost .003183 weighted RR, net −.000213 [−.003246,+.003173] versus .510. The immutable-head comparator gained .000015 [−.002441,+.003002]. Uniform net was +.003308 [.001756,.005153]. NP had zero gains and 11 harms, −.005452 [−.010751,−.001639]. Public gained .002491 and e180 .006725 (C3 .01344). The existing .510 coefficients had previously been trained using these historical eval structures; this experiment evaluates a change to the issued comparator. A central 24-anchor public weighting gives +.00540. Other weights fitting the same scores under a fourfold cap yield −.00547 to +.01871. Keep .510; the failed primary leaves the conditional fresh-decode test unopened. Primary fitting used 4.22 dedicated CPU-s, .531 GiB peak anonymous memory. [Frozen protocol and service contract](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/CONTRACT.md) · [All-query outcomes](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/emitter/summary.tsv) · [Public sensitivity](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/public_transport/result.json)

The prospective evaluation panel was frozen before fitting. It contains 156 CASMI 2022 keys, 145 formulas and 2,022 original raw-verified scans. The 2,750 historical targets share no exact key or formula. All 156 are outside the eligible c2 training pools; the current full catalogue contains 154. Historical paired SD .081–.120 implies an approximate .018–.027 MDE at 80% power. This panel chiefly tests damage to new-to-writer catalogue standards. Its labels and joined data are for internal retrospective evaluation. [Receipt and exclusions](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/RESULT.md) · [Source provenance](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/external_sources/PROVENANCE.md) · [Organizer FAQ correction](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/external_sources/PROVENANCE_ADDENDUM.md)


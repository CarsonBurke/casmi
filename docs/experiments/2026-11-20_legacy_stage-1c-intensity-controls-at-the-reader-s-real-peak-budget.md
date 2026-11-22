---
date: 2026-11-20
line: legacy
arm: stage-1c-intensity-controls-at-the-reader-s-real-peak-budget
status: legacy
result: real minus shuffled intensity vs higher W1 rivals RR@25 +.035 NP/-.006 public; with lower-ranked controls +.179 [.075,.293]/+.056 [.026,.086]; Enveda real-minus-flat +.147 confounded by changed m/z support (23/31 NP, 78/262 public)
topics: spectrum-density, shortcut-leakage, eval-protocol
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20818 at b2b89c7b
---
### 2026-11-20 · Stage 1c intensity controls at the reader's real peak budget · completed audit

Run 21593 shuffled or flattened the real top 64 peaks per scan. The writer subsequently reapplied its 118-peak budget across scans. That changed the m/z inputs on 23/31 NP, 78/262 public and 82/105 Enveda queries with higher W1 rivals. The Enveda real-minus-flat +.147 is confounded. Among unchanged-support Enveda queries the real-minus-shuffled pair credit was −.033 [−.220,.141] on 23 queries, versus +.099 [.013,.187] on the 82 where support changed. Across 405 query bags and 904 scans, the source correction preserves the actual reader's 28,992 real peaks bit-for-bit and holds m/z and the shuffled weight multiset fixed per scan. Corrected clipped cases have input verification only. [Wire reconstruction](data/tmp/toys_20261119/astra/challenge_blockers/allocation/wire/RESULT.md) · [Repair verification](data/tmp/toys_20261119/astra/challenge_blockers/allocation/fix_check.json)

Fwd-v2's support remained fixed. On identical NP/public failure queries, real minus shuffled RR@25 against only higher W1 rivals was +.035/−.006. Adding the archived lower-ranked controls gave +.179 [.075,.293] / +.056 [.026,.086]. Against 171 public .510 wrong heads with both literal issued spellings represented, the real-intensity writer and F preferred truth on .275 and .327 respectively. With measured truth and rival standards from a different collection to the query, public W1 blockers gave .807 [.650,.927] on shared-ion order agreement versus the exact .500 permutation expectation (11 targets, 17 directed pairs). Exact instrument and energy plus a cosine <.99 filter gave .844 [.694,.947] on ten targets. No strict NP or Enveda W1 blocker triples were available. This agreement measures reference information, with unstated laboratory and preparation dependencies still possible. [Decision endpoints](data/tmp/toys_20261119/astra/challenge_blockers/allocation/RESULT.md) · [Independent acquisition assay](data/tmp/toys_20261119/astra/challenge_blockers/allocation/reference/RESULT.md)


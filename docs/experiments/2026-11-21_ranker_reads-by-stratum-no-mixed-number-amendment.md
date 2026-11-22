---
date: 2026-11-21
line: ranker
arm: reads-by-stratum-no-mixed-number-amendment
status: legacy
result: amendment: mixed board numbers retired as deciding reads; per-population reads (np/pub member and non, e180 non) with best-of-spellings primary, candidate rule over four np/pub populations, e180 read for candidates only
topics: eval-protocol, ranker-gbdt, dev-panels
moved_from: ABLATIONS.md line 28721 at b2b89c7b
---
### 2026-11-21 · ranker: reads by stratum, no mixed number · amendment (before any tier-2 read)

This supersedes the boardw selection rule above, under common.md d119b47 ("No board proxy").
- **No mix.** Board, board14 and the obscurity-weighted reads are retired as deciding numbers, because no mix is a board
  proxy. Every read is per population: np·member (np C1/C2, 153 queries), np·non (np C3, 95), pub·member (897),
  pub·non (443, all C3 but 8), e180·non (628). Membership means the truth is in COCONUT/LOTUS, and on dev it nearly
  coincides with class. Each population is also read per class.
- **Bound.** Best-of-spellings + 2q is primary. The one-representative + 2q read (truth at its canonical drawing,
  bench np_gap's `canonical_rr`) is the bound beside it.
- **Selection.** Selection reads are the four np/pub populations on the family folds.
  - An arm (at a round count) is a candidate only if no np/pub population's interval lies wholly below `inc`@600 and
    one lies wholly above.
  - Among candidates, a choice that wins one population and loses another (point estimates beyond ±.005) goes to the
    lead with both numbers. I won't net them.
  - e180 is read for the candidates only, and a loss there goes to the lead the same way.
- **Selection count.** It stays with every reported pick: about 190 (arm, rounds) cells.
- **Phase A in these terms.** `read_strata_A.json` has phase A and λ 100 re-read per population. It is the record the
  tier-2 reads compare against.


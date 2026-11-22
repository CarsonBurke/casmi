---
date: 2026-11-21
line: ranker
arm: the-concrete-guard-amendment
status: legacy
result: unknown
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28865 at b2b89c7b
---
### 2026-11-21 · ranker: the concrete guard · amendment

The lead's guard, committed before any tier-2, guided or seed read. It applies to the per-population read
(d119b47 stands; no mixed number decides). Against `inc`@600, + 2q, best-of, a candidate fails if:
- e180 C2 is worse than −.010, or
- any population (np·member, np·non, pub·member, pub·non, e180·non, and each pool × class) is worse than −.015.

Both are on point estimates, with the interval and the seed SD reported beside them. Status before tier 2:
- `fam-m1`@200 fails (e180 C2 −.014).
- `fam-m1`@1000 fails (e180 C2 −.030).
- `m1-l2_100`@600 fails narrowly (e180 C2 −.012).
- `m1-e180`@200-1500 passes on e180 C2 (+.006 to +.011). On np·non it reads .725-.750 against `inc` .574, so it passes
  there too.

On the lead's arm "weights matched to the board's obscurity, membership- and popularity-neutral":
- Popularity-matching already exists: training weights are `query_weights` at OBSCURITY 1. C2 queries are
  importance-weighted to the no-spectra (coverage × popularity) cells, and `fam-m1` is that at λ 1.
- `m1-a0` and `m1-a.5` vary the matching strength (pool balance kept).
- Membership-matching can't be done within np/pub C1/C2 on dev: 8 of 1,068 truths there are non-members. The only
  non-member C2 population is e180, which is what `m1-e180` adds.


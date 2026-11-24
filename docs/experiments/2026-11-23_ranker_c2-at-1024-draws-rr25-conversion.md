---
date: 2026-11-23
line: ranker
arm: c2-at-1024-draws-rr25-conversion
status: completed
result: c2 at 1,024 draws instead of 512 converts to RR@25 +.0004 [-.0001, +.0011] through the reach gain (13 of gen's 91 gained queries are unlisted same-formula truths, where a write can enter the list), and the insert rule's ln(distinct) term then costs -.0024 [-.0038, -.0011] (19 up, 58 down, 2 lost from the top 25): net about -.002; not shipped at +600 s of T4
topics: writer, release, kaggle-serving, decision-layer-2q
---

## 2026-11-23: c2-at-1024-draws-rr25-conversion (ranker)

**Question (old lead, b7278aa6; ship rule: ship if ranker's measured RR@25 conversion is positive and the time
fits).** gen's paired arms (data/tmp/gen_20261122/c2gumbel/paired/rows.parquet: s512 is the first 512 of s1024's
draws) give +3.4 pp reach at 1,024 draws on 2,691 served-formula-is-truth queries (91 gained, 0 lost), mostly below
rank 10. kaggle priced it at +600 s [+520, +720] per T4 run.

**Code and data.** data/tmp/ranker_20261121/diag/c2draws/: price.py -> price.json (the served S2o-nbL + 2q + c2
inserts + slot_fill A_ship on bench v3 dev; RR as a function of the truth's write rank, read off the served system
as E[rr_A_ship | release w_rank bin], paired by query, bootstrap over queries); ln_n.py -> ln_n.json (the same
release rebuilt by the writer's rebuild.py with every query's `distinct` scaled by gen's s1024/s512 structure ratio,
median 1.76, writes otherwise identical; checked to reproduce the stored release exactly first). ln_n's first run
(mlq 23746) failed on 0/0 ratios (no structures in either arm); fixed to leave those unscaled; cpujob 23791, 81 s,
peak 4.45 GB.

**Results.**
- 2,750 queries; 2,691 with the served formula the truth's; 494 of them with the truth not on the shortlist, the
  only place a write can change the list. Of gen's 91 reach gains, 13 land there (0 lost).
- Reach conversion: RR@25 +.00044 per query [-.00014, +.00106]; top-25 entries +6.6 [+.5, +13.3] queries.
- The INSERT rule reads ln(distinct) (weight -.26): with ~1.76x the structures every write scores lower. Effect:
  RR@25 -.00238 [-.00375, -.00112]; 19 queries up, 58 down, 2 leave the top 25, none enter.
- Net: about -.002 RR@25, against +600 s of T4.

**Reading.** Not shipped. Even with the insert rule refit to the new draw count (taking the ln(distinct) penalty
out), the ceiling is the reach conversion, +.0004 (CI to +.0011), because most of the gained truths are already listed
by the catalogue. The +600 s of T4 is worth more elsewhere. The finding that holds beyond this decision: c2's
written-truth gains matter only on unlisted same-formula truths, so reach measured over all queries overstates the
served value by about 7x here (13 of 91).

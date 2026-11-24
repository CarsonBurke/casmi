---
date: 2026-11-11
line: legacy
arm: zero-stratum-what-scores-zero-offline-and-what-the-judge-s-z
status: legacy
result: W1 zero stratum: e180 C3 RR .165 with .763 zero (.761 absent from list), pub C3 .317 (.366 zero), np C3 .449; leaderboard Z not a stratum; hidden zero weight ~.30 mostly non-database truths (reasoned, conf ~.65)
topics: c3-absent-truth, dev-panels
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10338 at b2b89c7b
---
### Zero stratum: what scores zero offline, and what the judge's Z is (2026-11-11, agent e2s-reach, CPU)

Scripts and tables `data/tmp/reach_20261111/` (`scripts/zero_table.py`, `zero_read.py`, `z_alias.py`,
`taut_key.py`, `probe_pred.py`; predictions written before each read in `predictions.md`). Scope: W1 ranking
of `data/eval_v2g/pool.parquet`; the mass-window claim on np and e180 (timsTOF) only.

Predictions: timsTOF truths outside the served 10 ppm window under .01; C2 zeros .02-.05; Z aliased with a
scale on RR or with e180-C3 weight (rmse within .005); metric-key non-convergence .02-.06 on np/pub.
Outcomes: window 0 of 1,250 queries; C2 zeros .018-.049; alias held; key 1 of 850 (prediction too high).

| cell | n | RR | zero | absent | rank>25 | rank 26-50 |
| --- | --- | --- | --- | --- | --- | --- |
| e180 C2 | 536 | .840 | .049 | .028 | .021 | .006 |
| e180 C3 | 464 | .165 | .763 | .761 | .002 | 0 |
| np C1 | 40 | .920 | 0 | 0 | 0 | 0 |
| np C2 | 113 | .822 | .018 | 0 | .018 | .009 |
| np C3 | 97 | .449 | .165 | .010 | .155 | .031 |
| pub C1 | 136 | .767 | .044 | 0 | .044 | .037 |
| pub C2 | 779 | .746 | .047 | .012 | .036 | .015 |
| pub C3 | 585 | .317 | .366 | .234 | .132 | .050 |

- Formula/adduct: no truth outside the window on timsTOF pools; 1 of 3,384 spectra over 10 ppm off. pub has
  50 permanently charged cations labelled [M+H]+ that the database excludes (6 of 9 "pub C2 absent").
- Queries with no [M+H]+ / [M-H]- spectrum: 13 % of np queries (28 % of np spectra), 15 % pub, 2 % e180. W1 RR
  on them against the rest: np C2 .806 / .825, np C3 .271 / .477 (n 13), e180 C2 .354 / .851 (n 12).
- e180 "C2 absent" (15 of 536): truths missing from `structures.parquet`; 4 of 4 checked are non-live PubChem
  CIDs absent from the dump.
- 3 pool rows (qids 773, 1711, 2295) carry the truth's ik14 with is_true false on generated rows; unexplained.
- Z in the leaderboard fit: free .22 (chi2 3.39); forced 0 puts .43 on e180-C3-like (chi2 6.89); a scale s on
  all non-probe systems' stratum means absorbs it (s .85 -> Z .12, s .70 -> Z 0, rmse .0266 against .0227).
  Differences are below the fit's per-system error. Z is not a stratum; it is "ranked systems score 20-30 %
  below what the probe-pinned composition earns at eval RR".

Reading (reasoned, the agent's confidence about .65): the zero weight is mostly non-database truths the
one-edit generator does not reach, about .30 of the hidden set (known-first .474 at database-truth RR .70-.75
gives a database share .63-.68). Alternative fitting the same points: hidden ranking 20-30 % worse in every
stratum with a smaller non-database share. Not separable offline.

Probes designed, not submitted (one molecule at rank 1 is .0075 of the public score; under about .04 is
noise): P-A W1 top-1 plus 24 junk rows (compositional readings predict .39-.41; uniformly worse ranking
under .33); P-B W1 ranks 26-50 (predict .004-.009; over .02 means truths sit in the list beyond 25);
P-C W1 top 25 reversed (bounds hit@25 to about +-.03; predict .56-.62).


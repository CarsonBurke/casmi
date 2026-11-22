---
date: 2026-11-09
line: legacy
arm: part-coupling-reachability-of-no-db-truths
status: completed
result: part-coupling probe (recall upper bounds, CPU): both parts in DB for .707 of e180 C3 unreached truths (n 464), .325 pub; part ion seen in own spectra for .683 e180 / .364 pub / .375 np (control .041-.156); premise "e180 C3 in no DB" later shown wrong
topics: c3-absent-truth, generation, e180
moved_from: ABLATIONS.md line 9306 at b2b89c7b
---
## 2026-11-09: part-coupling reachability of no-DB truths (completed probe, CPU only)

**Question.** Are no-DB (C3) truths one hydrolytic coupling (ester, amide, acetal) of two parts that are
themselves available: in the structure DB, or carried by other enveda-180 molecules?

**Method.** `data/tmp/parts_probe/{cuts,probe,bb}.py`. Stereo stripped; each matching bond is hydrolysed into two
parts keyed by InChIKey14; ring-opening cuts are dropped. Truths from `data/splits/queries.parquet`; "reached"
means the truth is a row of `data/eval/pool.parquet` (qid = row index; formulas agree on all 2,428 truth rows).
Parts under 90 Da count as available, since the DB starts at 90 Da. Recall upper bounds only: no candidate
sets were built or ranked.

| pool, C3 | n | any such bond | both parts in DB | both in DB, large part in COCONUT/LOTUS |
|---|---|---|---|---|
| e180, unreached | 464 | .808 | .707 | .037 |
| pub, unreached | 191 | .497 | .325 | .183 |
| pub, reached | 394 | .566 | .442 | .386 |
| np, unreached | 10 | .5 | .3 | .1 |
| np, reached | 87 | .494 | .333 | .276 |

- `data/eval/pool.parquet` holds 0 of the 464 e180 C3 truths (e180 C2 .968). 464 of the 1,000 sampled e180
  eval molecules are in no DB.
- Enveda-180 as a combinatorial collection: both parts of some cut occur in at least one *other* enveda-180
  molecule for .690 of e180 C3 truths and .685 of e180 C2 truths (179,758 molecules; 98,035 distinct parts,
  29,767 in two or more molecules).
- Candidate volume, mass only: with the 9,654 shared parts from a 30k-molecule sample, pairs with
  m(A) + m(B) - H2O within 10 ppm of the query number 7.8k (median), 19k (p90) per e180 query. No reaction-role
  typing, exact-formula or peak filter was applied; the full vocabulary is about 3x larger.

**Scope.** Whether the hidden set holds e180-like no-DB truths is not established: forensics puts the obscure
non-member plus unreachable block at .3 to .6, the probe-consistent mixes put e180 near .06 with unreachable
near .37. Not measured: ranking among coupled candidates, the cost to C2 rows, other disconnections
(sulfonamide, N-alkylation, urea, C-C couplings).

**Follow-up: part ions in the truth's own spectra** (`data/tmp/parts_probe/peaks.py`). C3 truths, [M+H]+ spectra
pooled per molecule, peaks >= 1 % of base, 10 ppm; a cut counts when either part (>= 4 heavy atoms) appears
protonated or as its dehydrated cation. Control: the cuts of another, randomly paired truth.

| pool | n | has a cut | part ion seen | seen, given a cut | control | median peaks |
|---|---|---|---|---|---|---|
| e180 | 435 | .816 | .683 | .837 | .041 | 76 |
| pub | 494 | .516 | .364 | .706 | .045 | 123 |
| np | 96 | .500 | .375 | .750 | .156 | 2,416 |

Scope: one-cut, two-part case only. It does not test deeper block trees, and a peak match fixes the part's
formula, not its structure.


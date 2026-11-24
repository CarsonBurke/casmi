---
date: 2026-11-21
line: omni-full
arm: anatomy-of-present-truth-failures-np-vs-enveda-2
status: completed
result: S2o-lm bench v3 dev: NP present-truth failures (23) are a measured library rival vs an unmeasured truth: failure rate .34 with a library-ref rival vs .10 without; ana_max prefers the rival in 95%; not isomer count
topics: analogs, library-matching, np-chemistry, shortcut-leakage
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25693 at b2b89c7b
---
### 2026-11-21 · omni-full: anatomy of present-truth failures, NP vs Enveda, under S2o-lm · results

Regime: strict HELD_EXCLUDE, bench v3 dev, S2o-lm (+2q) out of fold. Script: `data/tmp/omnifull_20261120/anatomy.py`. Per-query table: `data/tmp/omnifull_20261120/anatomy/queries.parquet`; rivals and channel orientation sit beside it. Medians and means carry bootstrap 95% intervals.

- Failure: RR < 1 with the truth among the rows.
- Top rival: the highest row above the truth. For solved queries, the reference is the runner-up (the best non-truth row in both cases).
- Every channel orients as "higher favours the row" (sign of the mean truth-minus-query-mean).
- Isomer counts: every identity `data/e2s/isomers` holds of the truth's formula (`cands_bucket`: all NP queries, a random 148 of 517 e180 C2). The shortlist's same-formula count saturates at its 500-row cap (NP 476-485).

| | np C2 failed (20) | np C2 solved (93) | e180 C2 failed (68) | e180 C2 solved (449) |
|---|---|---|---|---|
| isomers of the truth's formula, median | 1,095 [590, 2,286] | 1,212 [921, 1,612] | 2,920 [1,707, 7,902] (n 26) | 3,714 [2,677, 5,688] (n 122) |
| truth's rank, median | 2 | 1 | 3 [2, 4] | 1 |
| best non-truth Tanimoto to truth | .58 [.35, .64] | .67 [.63, .71] | .59 [.51, .67] | .64 [.63, .65] |
| best non-truth shares the formula | .95 | .99 | .97 | .98 |
| best non-truth has a library reference | .60 [.40, .80] | .25 [.17, .33] | .25 [.15, .35] | .11 [.08, .14] |
| best non-truth is generated | .05 | .17 | .31 | .65 |
| NP-likeness, truth / rival (median) | 2.15 / 1.79 | 1.43 / 1.62 | n/a (outside COCONUT) | n/a |
| peaks per spectrum, median | 95 [57, 210] | 142 [108, 213] | 191 [110, 244] | 232 [206, 259] |
| precursor share, median | .042 [0, .127] | .010 [.003, .040] | .0007 [0, .006] | .0105 [.006, .016] |
| share of channels preferring the rival, median | .59 [.50, .73] | .36 | .64 [.55, .64] | .27 |

np C1 has 3 failures of 40, too few to read.

**Library reference and failure.**
- Failure rate when the best non-truth row has a library reference: NP C2 .34 [.17, .49] (n 35), against .10 [.04, .18] (n 78) without one.
- e180 C2: .26 [.15, .36] against .11 [.08, .14].

**Which channels side with the rival** (NP C2 failed vs solved):
- ana_max .95 [.85, 1.00] vs .30;
- fwd_readout .75 vs .30;
- omni_total .75 vs .38;
- c2_pmi .74 vs .52;
- c2_prior .11 vs .15: the structure prior sides with the NP truth.

**Familiarity test** (all C2 queries, unconditioned on failure). How often each channel prefers the best non-truth row when it has a library reference vs when it does not:
- ana_max: NP .74 vs .27, e180 .82 vs .35;
- c2_pmi: NP .71 vs .48, e180 .42 vs .29;
- fwd_readout, fwd_ll, omni_total, omni_ll and inv_max: within .10, overlapping intervals, on both pools.
- The rival's Tanimoto to the truth is the same whether or not it has a library reference (.60 vs .61).

**Against the registration.**
1. Counts: NP 23 present-truth failures (3 C1 + 20 C2), e180 68. Hit.
2. More isomers: miss. NP truth formulas have a third of e180's isomers, and failures have no more isomers than solved queries in either pool.
3. Rivals: Tanimoto .58 / .59 is inside .45-.75, but it is not higher on NP and lower than solved queries' runner-ups (.67 / .64). Miss on the reading. Same formula above 70%: hit (95-97%).
4. Spectra:
   - NP spectra carry about 40% fewer peaks than e180's (solved 142 vs 232), outside the registered 25%: miss.
   - Precursor share is equal on solved queries: hit.
   - Within NP, failures have fewer peaks (95 vs 142) and a higher precursor share (.042 vs .010), as registered.
   - On e180, failures have fewer peaks but a *lower* precursor share: partial.
5. Channel share on failures .59 / .64, inside .5-.7. Not higher on NP: miss.
6. Answer: miss. It is not close analogues the channels cannot separate, and not more isomers.

**Reading.**
- NP's present-truth failures (and a large part of Enveda's) are a measured rival against an unmeasured truth.
  - The best non-truth row has a library reference in 60% of NP C2 failures, against 25% of solved queries' runner-ups. A library rival triples NP's failure rate (.34 vs .10).
  - The channel that turns this into a ranking is the analogue match. It prefers a library row by .4-.5 more often whatever the outcome, because the rival's own reference is in the index and a C2 truth by definition has none.
  - c2_pmi leans the same way on NP. The forward models do not: they show no familiarity bias toward measured rows.
- NP failure spectra are also sparser (95 peaks, precursor share .04). The truth's own spectral fit has little to push back with, while the prior sides with it.
- This is the C1/C2 identifiability problem of the regime line, seen per row. The readout takes a reference match of a library candidate as evidence of the truth when the query is C2.
- Caveats:
  - Under the full stack NP present-truth is not harder than Enveda (RR .89-.96 vs .88). The board-like .51 is the clean inverse alone.
  - NP's failure n is 20, so the NP-vs-e180 contrasts have wide intervals. The library-rival contrast within NP (.34 vs .10) and the analogue channel's preference are the robust parts.

**Lever.** The analogue channel's evidence for a library candidate should be read against what its reference match would look like if the truth were an unmeasured catalogue neighbour: a self-match calibration conditioned on the candidate having a reference. That is a C2-aware analogue read, not a new gate.

**Host cost.** CPU, 0 GPU, 4 GB cap. Peak memory 2.95 GB, 2.02 GB read; the last 3-s sample showed 9.1 CPU-s.


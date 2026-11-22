---
date: 2026-11-21
line: omni-full
arm: own-keys-reads-the-metric-key-store-first-speed
status: completed
result: own_keys reads the metric-key store first: 190.9 CPU-s warm (about 415 cold) -> 6.3 CPU-s and 1.9 GiB on bench v3 dev shortlist; withholding unchanged on all 1,371,319 rows
topics: speed, metric-key
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27458 at b2b89c7b
---
### 2026-11-21 · omni-full: own_keys reads the metric-key store first · speed

Speed directive (lead 8d7667e5). My heaviest owned path: own-structure keying for the withheld analog features, which sits on every analog-table build (`casmi.analogs.own_keys`).
- **Profile.** The stage-2 fits cost more (about 1,040 CPU-s each), but about 87% of that is LightGBM training inside `rank.fit_boosters` (900 of 1,039 CPU-s), which is in ranker's make-fast pass.
  - own_keys on bench v3 dev's shortlist, after merging main's indexed key store (d290177): 190.9 CPU-s.
  - Nearly all of that is the composition and skeleton filters over all 1.25M unique structures. The store already holds every one of them, and reading them costs about 3 CPU-s.
- **Minimum.** One store lookup over the unique structures, plus keying whatever it misses.
- **Change** (060445e): own_keys reads every key the store holds first, and runs the filter only on the misses.
  - Locally the store holds all 1.25M, so there is nothing left to filter.
  - On an empty store (a serve-time host) it reduces to the filtered path above.
- **Cost.** 6.3 CPU-s and 1.9 GiB, against 190.9 CPU-s warm and about 415 cold (`data/tmp/omnifull_20261120/ownkeys_fast/bench.py`). The analytic minimum is about 3.
- **Parity.** Withholding is unchanged on all 1,371,319 rows. Every key the old path gives, the new one gives too. Rows matching one of their query's analog keys (1,540) get the same key from both paths. The new path also keys rows the filter left None (1,370,803 keyed against 22,827), and those can't match an analog.


---
date: 2026-11-09
line: legacy
arm: fix-1-levers-corrected-factorization-its-no-e180-control
status: completed
result: fix 1 levers, no arm passes: factorization effect on e180xC2 (fx - fx_noe) +.234, NP members -.022, np C2 -.036; spectral x membership interactions cost C3 .072; query shape moves no cell >.004; vs W1 fx e180xC2 +.038, np C2 -.043
topics: training-recipe, popularity, e180
moved_from: ABLATIONS.md line 9470 at b2b89c7b
---
## 2026-11-09: fix 1 levers, corrected factorization, its no-e180 control, membership sharing, query-shape placement (completed, no arm passes)

Pre-registered and committed before fitting (docs/history/lb-forensics-2026-11-09.md §5b, §5c). Rules unchanged from §5, 20 threads, serial fits.

| cell (n), vs W1 | fx | fx_noe | fxm | fx_shs | fx_sh0 | fxm_sh0 | fxdb |
|---|---|---|---|---|---|---|---|
| e180 x C2 (536) | +.038 | -.196 | +.039 | +.041 | +.038 | +.041 | +.038 |
| NP members (999) | -.013 | +.008 | -.005 | -.010 | -.011 | -.005 | -.005 |
| np C2 (113) | -.043 | -.008 | -.024 | -.042 | -.043 | -.019 | -.020 |
| C3 np+pub (682) | +.021 | +.033 | -.051 | +.021 | +.020 | -.053 | -.051 |

- **The e180 effect with factorization (fx - fx_noe):** e180 x C2 +.234; NP members -.022, np C2 -.036. The prior learns that PubChem-only rows can be true, which costs NP members.
- **Spectral x membership interactions** (fxm - fx) cost C3 .072 and help np C2 .019.
  - Keeping `generated` out of the shared set (fxdb) changes nothing: `generated` and database membership agree on 37.5M of 41.5M rows. The pre-registered prediction was falsified.
- **Query shape** (fx_shs, fx_sh0 vs fx) moves no cell by more than .004. The e180 gain does not come through query-shape conditioning.
- The trade between np C2 and C3 sits in one interaction family. None of the 14 arms passes. Fix 1 is not released.


---
date: 2026-11-19
line: legacy
arm: f-s-np-ex-deficit-inputs-swap-read-acquisition-detector-lb
status: legacy
result: F's np-ex deficit is chemistry not inputs: F .40 np-ex vs .83 e180 on shared support; swap to public spectra lifts at most +.101 (pluskal) of .48 gap; F adds at most +.006 on e180 in W1 lists
topics: forward-model, instrument-shift, np-chemistry
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11119 at b2b89c7b
---
### F's np-ex deficit: inputs, swap read, acquisition detector, LB probe (2026-11-19, agent basin; job 21462, CPU otherwise; `data/tmp/aligned_20261116/predictions.md`, the "basin" entries 2026-11-19; `data/tmp/basin_20261119/{npin,swap,detector,probe}/`)
F is f0 step 4737, scored by RR@25 over the truth's formula bucket.

Inputs:
- The arrays F receives on np-ex match e180's in instrument, CE units, adducts, precursor, normalisation, tolerance, mass error and coverage. This is not an input-path defect.
- On shared coverage-gap support (n = 94): F .40 on np-ex against .83 on e180; c2 .70 against .74.
- An earlier "difficulty explains ~.69" reweighting was withdrawn: it rested on thin bins, SD ±.063.

Swap read (21462), the np-ex queries re-asked with public spectra of the same truth:

| library | own | swapped | Δ [95 %] |
|---|---|---|---|
| gnps | .346 | .337 | −.009 [−.062, +.043] |
| riken | .346 | .323 | −.023 [−.082, +.033] |
| pluskal | .348 | .449 | +.101 [+.048, +.154] |

- This is chemistry: acquisition accounts for at most about .10 of the .48 gap to e180.
- The pluskal lift is not explained by spectrum count.

Acquisition detector, scored on 11 libraries:
- Only the m/z decimal count separates the proxies (AUC .986), and it marks np-ex's unrounded export: every other library and test.parquet print 3-4 decimals.
- Peak count and lowest m/z do not separate on whole raw libraries (AUC about .5). The 512-peak cap is the spectrum store's.
- No hidden-acquisition detector exists among these features.

LB probe (W1 + b·F):
- In W1's lists F adds at most +.006 on e180; c2 adds +.023.
- No b separates "hidden ~ np-ex" from "hidden ~ e180" by 3 × .013 under both transfer models, and every arm costs LB. Not run.


---
date: 2026-11-08
line: legacy
arm: weight-space-reading-of-inverse-forward-readouts-and-poe
status: completed
result: weight-space probes: inverse timstof row is an e180 identity (qtof swap on npx W1 +.077 [.046,.107], A3 +.069 [.035,.103] within-formula MRR); forward domain swap -.027 [-.052,-.006]; PoE wh buys DB intercept; LB-mix refit OOF +.013 [+.003,+.024]
topics: domain-token, instrument-shift, shortcut-leakage
moved_from: ABLATIONS.md line 8995 at b2b89c7b
---
## 2026-11-08: weight-space reading of inverse, forward, readouts and PoE (completed analysis; one check pending)

Frozen-weight readings and probes; no training. Full record [weight-space-2026-11-08.md](docs/history/weight-space-2026-11-08.md),
report `reports/weight-space-2026-11-08.html`, outputs `data/tmp/weight_space_20261108/`, scripts `scripts/weight_space/`.

* **PoE class prior.** `wh` (C3 .39) buys a global DB intercept (in_pubchem -3.36, guided -2.16). LB-mix refit:
  in_pubchem -1.81, LB-mix OOF +.013 [+.003, +.024], e180/C2 .762 -> .841 (not independent: C2 upweighted). Code
  drift ruled out (current code reproduces poe_v2 and the refit exactly). Routes read truth regeneration density
  (median 3-7 vs 1); route-free is +.02 on e180/C2. abs_ppm scaled by a 136 ppm SD (unused in 0-10 ppm). NP
  clearing leaks a truth marker through asymmetric provenance fields.
* **Inverse domain shortcut.** All training timstof spectra are enveda-180; lib_dropout drops only the library, so
  test conditioning (timstof + unknown) is an enveda-180 identity. Replacing the timstof row on held-out
  enveda-np-examples (npx): W1 +.077 [.046, .107], A3 +.069 [.035, .103] within-formula sum MRR (not LB MRR@25).
  Pending: e180 under test conditioning (mlq 18722/18723) and Stage-2 interaction; not a serving change yet.
* **Forward domain row is the opposite**: replacing timstof on np costs -.027 [-.052, -.006] (qtof) to -.051
  (never-trained); keep it. Forward library row for test spectra (enveda-np-examples) is at init (lib_dropout 0);
  no alternative row is better; retrain with library dropout (pub analogue -.02 to -.03).
* **Readouts** g and mined8x_g are the same function (swap -.001); all readout gain is within-formula.


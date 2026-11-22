---
date: 2026-11-12
line: legacy
arm: november-6-p7-spectrum-consistent-edit-admission-null-its
status: legacy
result: P7 neutral-loss edit admission null: -.00003 [-.0004,+.0004] best rule; oracle bound on the whole target slice only +.0016 [+.0009,+.0025]
topics: generation, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6937 at b2b89c7b
---
### November 6: P7 spectrum-consistent edit admission: null; its whole target slice is worth +.0016

`src/casmi/studies/p7.py`, `data/tmp/p7_20261106/` (CPU, seconds). Applied to A3's frozen shortlist and OOF scores,
with no refit. A generated-only row (not in PubChem/COCONUT/LOTUS) whose every route attaches a group that is lost in
MS/MS (acetyl, malonyl, prenyl, hexose, deoxyhexose, pentose, glucuronide, sulfate, galloyl, coumaroyl, caffeoyl)
is rejected unless that group's neutral loss appears in one of the query's spectra. Rejected rows rank last. A
query whose truths are all rejected scores 0. The scoping review put the repair round's −.0133 displacement on
formula-preserving moves, which a delta rule cannot see. This experiment tests attaches only.

| rule | rows rejected (of 907k generated/guided) | truth rows lost | loss seen: rival / truth rows | Δ vs A3 [90% CI] |
|---|---|---|---|---|
| precursor or any peak pair, 10 mDa | 8,759 | 5 | .68 / .78 | −.00003 [−.0004, +.0004] |
| precursor only, 5 mDa | 23,580 | 13 | .17 / .37 | −.0018 [−.0055, +.0005] |
| precursor only, 3 mDa | 23,978 | 14 | .17 / .34 | −.0018 [−.0055, +.0005] |
| oracle: drop every lossy-attach-only rival, keep truths | 33,525 | 0 | | +.0016 [+.0009, +.0025] |

- The rule discriminates (a likelihood ratio of about 2 with precursor losses), but only 90 truth rows have
  lossy-attach-only support. Two thirds of them never show the loss from the precursor.
- Peak-pair losses are seen in most queries by chance (the acetyl loss in 2,272 of 2,749).
- The oracle bounds any soft or learned use of this signal on this shortlist at about +.0016. No P6 arm was run;
  its bootstrap CI is ±.004.

Reading (revisable): edit admission by neutral loss targets too little of the shortlist to matter. Generated
rivals that displace truths are mostly not lossy attaches, and the moves that caused the repair displacement
keep the formula. A subformula-annotation rule could test those moves; the cached peak descriptors don't carry
subformulas.


---
date: 2026-11-10
line: legacy
arm: result-e2s-seed-coupling-deeper-and-cross-formula-seeds
status: completed
result: deeper seed search no help (20->200 seeds: within 6 .140 -> .142, within 12 .385 -> .403); seeds one group away in formula closer than isomers (within 6 .446 vs .352); 169 no-same-formula targets not rescued (.053 within 6)
topics: generation, catalogue-prior
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9926 at b2b89c7b
---
### Result: E2S seed coupling, deeper and cross-formula seeds (2026-11-10)

Source: `data/tmp/e2s_20261109/coupling/REPORT.md`, tables `deep.md` and `across.md`. Temporal y2017.
- Deeper search does not help: 20 to 200 nearest seeds moves unreached targets from .140 to .142 within 6 and
  .385 to .403 within 12 (agent predicted .20 / .47). The n_diff-nearest seed is in the Tanimoto top 20 for .869
  of targets; the near isomers are not in the pre-2017 world.
- Seeds one group away in formula (O, CH2, H2 shifts) are closer than isomers: on 520 sampled targets best seed
  within 6 for .446 and within 12 for .762, against .352 / .596 for same-formula seeds; better of the two .550
  within 6 (agent predicted .40). C2H2O and hexose seeds are never within 6.
- The 169 targets with no same-formula seed are not rescued: .053 within 6, .101 within 12 (median 55 heavy
  atoms, nearest Tanimoto .30).
- Cross-formula counts are upper bounds: solver exact only to 8 atoms; n_diff(a,b) differs from n_diff(b,a) in
  36 of 170 unrelated pairs (max gap 4). The lower bound proves 59 % of pairs at 6 or less.
Consequence for stage 2 (changes the design recorded above, which excluded other formulas): seeds differing by
O, CH2 or H2 must be admitted, so the flow needs atom insertion and deletion for one small group, not only
same-formula infill. Top-20 retrieval depth is enough.


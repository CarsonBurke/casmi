---
date: 2026-11-20
line: legacy
arm: physical-f0-reference-spectra-on-the-first-64-complete-510
status: legacy
result: standalone physical f0 expected-spectrum cosine on first 64 .510 lists: RR@25 .17692 vs .510 .66288, paired -.48596 [-.60145,-.36690]; wrong candidates with Tanimoto >=.7 removed gives .26993
topics: forward-model, library-matching
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18342 at b2b89c7b
---
### Physical f0 reference spectra on the first 64 complete .510 lists (2026-11-20, complete)

All 33,595 issued candidate slots and 91,832 candidate/scan comparisons were read on the unchanged rosters. The standalone f0 expected-spectrum cosine scored .17692 uniform grouped RR@25 against .57441 W1 and .66288 .510. F0 improved four queries, lowered 46 and tied 14. The paired change versus .510 was −.48596 [−.60145,−.36690] by formula-block bootstrap. Per-source standalone RR was .000 NP (6 queries), .10647 public (35), and .33027 E180 (23). The subset carries .03114 of native judge weight and effective sample size 7.13. Authentic-reference panels had about 2.1, 7.1 and 35.5 rivals per target by regime. Here the 58 represented truths faced 522 rivals on average. Removing all wrong candidates with Tanimoto at least .7 raised f0 to .26993. The change in performance spans candidate composition, source exposure and acquisition as well as list size. The lead stopped the remaining f0 standalone read. The maintained-trunk emitter passed exact same-logit CPU/GPU physical-reference checks on 18 scan comparisons. Production wall time was 36.62 s after an earlier blocked loader was stopped. [First64 similarities, intervals and rival controls](data/tmp/toys_20261119/astra/challenge_native_sim/binding/f0-64/) · [Kernel parity](data/tmp/toys_20261119/astra/challenge_native_sim/kernel/RESULT.md)


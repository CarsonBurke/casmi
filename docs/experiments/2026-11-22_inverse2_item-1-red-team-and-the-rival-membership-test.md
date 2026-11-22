---
date: 2026-11-22
line: inverse2
arm: item-1-red-team-and-the-rival-membership-test
status: completed
result: red-team: no bug; training timsTOF is 100% Enveda-180 (776,699 spectra); the token is a spectrum-independent chemistry prior: qtof moves np113 NP-member rivals +.206 SD, e180-train rivals -.746, bulk -.004 (e180 NP rivals +.408)
topics: domain-token, shortcut-leakage, np-chemistry, inverse
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Item 1, red-team (two independent reviews; data/tmp/inverse2_20261121/redteam/ scripts a-j, redteam1/) and the rival-membership test

No bug. Every figure reproduces: block and output digests match bench's packs, the token reaches every scan and the
cross head (same encode), all arms share one grouped_rr path, and "own" is timstof for every np and e180 scan. Two
corrections to the result above:
- Training timsTOF is 100% Enveda-180: at most 776,699 spectra on 169,799 molecules (not 781,255). No np-examples
  spectrum reached training (all 103 on non-held molecules are in train_excluded_spectra). No non-Enveda timsTOF
  spectrum exists in any allowed store (corpus, library, library_gnps: 0), so the instrument and the library cannot
  be separated by data.
- "Enveda-180 identity selector" overstates memorisation. Each token encodes its training libraries' chemistry:
  NP-database share of training molecules timstof .025% (42), orbitrap 17.6%, qtof 38.1% (10,143 of 26,643);
  <=25 heavy atoms 82% / 65% / 35%. np113 rises in that order (timstof .259 < unknown .359 ~ orbitrap .365 < qtof
  .420). The token shift per candidate is spectrum-independent (it correlates across the timsTOF and QTOF spectra of
  the same 76 truths), so it is a prior, not a calibration.

Rival-membership test (`data/tmp/inverse2_20261121/s1design/rival_np.py`, CPU, within-query z-shift
z(alt token) - z(own), rivals only; NP-database = COCONUT or LOTUS by ik14; e180-train = Enveda-180 training key):

| scope, channel | non-NP, not e180 (bulk) | NP-member rivals | e180-train rivals | corr(shift, np_likeness) |
|---|---|---|---|---|
| np113 qtof, joint | -.004 (264,776) | +.206 (6,122) | -.746 (376) | +.27 |
| np113 qtof, inv / xe | -.004 / -.004 | +.194 / +.219 | -.626 / -.884 | +.30 / +.22 |
| np113 unknown, joint | -.004 | +.173 | -.516 | +.35 |
| e180 qtof, joint | +.004 (2.88M) | +.408 (6,922) | -.544 (26,601) | +.51 |

So the token moves rivals by chemistry class in both directions: it promotes NP-like rivals and demotes
Enveda-180-like ones, on np and e180 alike. On e180 the truths fall by -.146 SD under qtof while NP rivals rise by
+.41: that is the e180 cost. The rest of the candidates barely move. The qtof token's NP gain is an imported NP-rich
library prior, not instrument physics, and it overlaps stage 2's NP-first prior.


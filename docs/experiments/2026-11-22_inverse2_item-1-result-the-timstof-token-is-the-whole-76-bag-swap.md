---
date: 2026-11-22
line: inverse2
arm: item-1-result-the-timstof-token-is-the-whole-76-bag-swap
status: completed
result: the 76-bag QTOF swap gain is the token: timsTOF spectra qtof - timstof token +.161 [+.088,+.238] (pred +.05), spectra under a fixed token +.006 [-.040,+.053]; np113 qtof - own +.161 [+.101,+.226]; e180 517 qtof - own -.127 [-.153,-.101]
topics: domain-token, inverse, instrument-shift, shortcut-leakage
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Item 1, result: the timsTOF token is the whole 76-bag swap gain, and it is an Enveda-180 selector (red-team pending)

Reads: mlq 22634 (np qtof; first attempt timed out at 4 min, retried), 22635 (np + QTOF-pack unknown), 22636 (QTOF
pack timstof), 22637 (np orbitrap), 22645/22646 (e180 qtof/unknown). 1,737 leased GPU-s in all (29 GPU-min),
including 241 s lost to the timeout and 42 s to 22591/22592, which failed on bench's retired packs. That is far over
the 12 min registered because the read cost per pack was underestimated. Summary
`scripts/inverse2/domain_summary.py` -> `data/tmp/inverse2_20261121/domain/result.json` (51 CPU-s, 5.9 GB). Baselines
reproduce bench: np113 catalogue issued .259, canonical .216, reps .214, all keys .089; 76 reps .218 -> .333; e180 .794.
Strata: all 113 np queries are NP-database members (np_db share 1.0), so that stratum equals "all" here. e180 has no
membership column in this read.

joint_mean, paired bootstrap 95% (np clustered by scaffold, e180 by query), result beside prediction:

| read | as issued (primary) | one representative (bound) | registered |
|---|---|---|---|
| 76, timsTOF spectra, qtof - timstof token | +.161 [+.088, +.238] | +.144 [+.083, +.211] | +.05 [-.01, +.11] (miss, above) |
| 76, QTOF spectra, timstof - qtof token | -.127 [-.202, -.053] | -.103 [-.166, -.040] | -.05 [-.11, +.01] (direction right, larger) |
| 76, spectra effect under timstof token (QTOF - timsTOF spectra) | +.006 [-.040, +.053] | +.012 [-.025, +.054] | (implied ~+.065) |
| 76, placebo unknown - timstof (timsTOF spectra) | +.088 [+.041, +.138] | +.079 [+.042, +.119] | -.02 [-.08, +.04] (miss) |
| 76, orbitrap - timstof (timsTOF spectra) | +.101 [+.045, +.158] | +.083 [+.039, +.131] | +.02 [-.03, +.07] (miss) |
| np113 catalogue, qtof - own | +.161 [+.101, +.226] (canonical +.164) | +.150 [+.100, +.205] | +.04 [.00, +.08] (miss) |
| np113 catalogue, unknown / orbitrap - own | +.100 / +.106 | +.094 / +.097 | - |
| np113 all keys, qtof - own | +.145 [+.092, +.202] (canonical +.140) | - | +.02 [-.01, +.05] (miss) |
| e180 517, qtof - own | -.127 [-.153, -.101] | -.127 [-.155, -.101] | -.03 [-.06, .00] (miss, larger) |
| e180 517, unknown - own | -.039 [-.058, -.020] | -.038 | - |

By heavy-atom band (np113 catalogue as issued, qtof - own): <16 (n 14) +.274 [+.100, +.466]; 16-25 (n 39) +.228
[+.098, +.379]; >25 (n 60) +.092 [+.034, +.152]. On the 76, the token effect is also concentrated at <=25 heavy atoms.
At >25 heavy atoms the QTOF spectra are slightly worse under the timstof token (-.058 [-.120, -.004] as issued),
which is the only place spectra show any effect. e180 qtof cost: 16-25 -.135, >25 -.091.

What this supports:
- The 76-bag "QTOF gain" is the token, not the spectra. Under a fixed token, swapping timsTOF for QTOF spectra moves
  nothing (+.012 [-.025, +.054]).
- Any token other than timstof lifts np timsTOF spectra by about .10, and qtof lifts them by .06 more. The timstof
  token behaves as an Enveda-180 identity selector: it is worth +.127 on e180 against qtof and +.039 against an
  untrained token, and costs np timsTOF spectra .10-.16.
- The decision rule does not fire as written. Recovery is about 125% of +.115, but the e180 cost is .039 (unknown)
  to .127 (qtof), above the .02 bound. No single serving token is right for both panels, so the recipe question
  is real.

What it doesn't support yet:
- The cause of the timstof token's e180 benefit: series memorisation through the token versus a genuine instrument
  prior. np-examples are timsTOF too, which argues for memorisation.
- Whether a trained no-domain condition (domain_dropout) keeps e180. The untrained-unknown row is only a placebo.

Next steps:
(a) Score the S2o-nbL shortlist under the own, qtof and unknown tokens and hand all three channel sets to the fused
    ranker. This is an integration read and lets the ranker pick per query (~3 x 4 GPU-min).
(b) Add a domain_dropout .1 arm (serve unknown and own) to the S1 retrains on invfast's path (~23 GPU-min).


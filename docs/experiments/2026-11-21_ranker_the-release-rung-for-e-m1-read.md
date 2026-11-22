---
date: 2026-11-21
line: ranker
arm: the-release-rung-for-e-m1-read
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 31242 at b2b89c7b
---
### 2026-11-21 · ranker: the release rung for e-m1 (omni-full's bundle, 75976049) · read

`read_release_rung.json`: e-m1 at 200, 300, 800 and 1000 rounds against e-inc@600, +2q, e180 shown for the guard (logged
in e180_looks). `lab.py curve e-m1` gives the full ladder.

| | @200 | @300 | @800 | @1000 |
|---|---|---|---|---|
| guard | PASS | PASS | FAIL (pub/C1 −.0154) | FAIL (pub/C1 −.018) |
| boardw Δ | +.0317 | +.0317 [+.018, +.048] | +.0289 | +.0304 |
| np/C3 | +.185 | +.190 | +.222 | +.224 |
| pub/C3 | +.093 | +.111 | +.121 | +.123 |
| pub/C1 | +.027 | +.004 | −.015 | −.018 |
| e180/C2 | −.000 | +.004 | +.001 | −.001 |

- boardw is flat from 150 rounds on: .760–.764 on the curve, a spread smaller than one seed SD.
- pub/C1 falls steadily after 200 rounds, while np/C3 and pub/C3 rise to about 1000. Every rung from 400 up fails the
  guard on pub/C1, by a hair at 800.
- Under the committed rule (boardw among guard passers, 10abf0c0) the release rung is 300. I sent it to omni-full in
  place of 1500, with the trade spelled out: about .03 of np/C3 and .012 of pub/C3 against .02 of pub/C1. pub/C1 is
  m1's least stable cell.
- My board estimate for the stack without mk is .518, about .503–.535. It is a chain: .510's stage 2 to S2o-nbL
  +.008 offline, then e-inc to e-m1@300 +.032 shrunk by a third for the winner's curse, then k .23–.5.


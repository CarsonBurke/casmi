---
date: 2026-11-22
line: inverse2
arm: serve-time-acquisition-render-result
status: completed
result: serve-time acquisition render loses everywhere (22829, RR@25, 90% CI): np render+qtof - qtof -.027 [-.045,-.010], render+own - own -.018 [-.028,-.010] (pred +.05); e180 -.066 / -.079; pub -.013 / -.008; serving keeps plain qtof
topics: domain-token, spectrum-density, instrument-shift, kaggle-serving
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Serve-time acquisition render, result (22829; `render_read.py`, data/tmp/inverse2_20261121/render/read.json)

The render cut 6,758 query spectra from 1,113,445 peaks to 109,272 (5,829 spectra lost at least one peak).

RR@25 (90% family-bootstrap CI), paired:

| pool | render+qtof - qtof | render+own - own | render+unknown - unknown |
|---|---|---|---|
| np (250) | -.027 [-.045, -.010] (pred .00 [-.04, +.04]) | -.018 [-.028, -.010] (pred +.05) | -.019 |
| e180 (1000) | -.066 [-.077, -.056] (pred -.03) | -.079 [-.094, -.064] (pred -.04) | -.064 |
| pub (1500) | -.013 [-.019, -.006] (pred +-.01) | -.008 [-.015, -.001] | -.020 |

Levels: np qtof .203 -> .175, own .065 -> .047. e180 own .249 -> .170. NP members: qtof .239 -> .196.

Read:
- The render loses everywhere. The decision rule (render+qtof >= qtof + .02 on np) fails, so no rendered column goes
  to the ranker, and serving keeps the plain qtof column.
- My render+own prediction (+.05) was wrong in sign. Stripping the density and CE cues doesn't release the np
  spectra from the e180 prior: under its own token, np falls further. That's consistent with the frozen-probe
  result (AUC .68 under the render, not .5) and with the token being the main route. The peaks the render removes
  are evidence the model reads; it isn't removing an identity shortcut.
- Consequences:
  - The physics route is not a serve-time lever for this model.
  - The S1 training arms (S1-P, S1-PF, S1-APF) remain the test of whether a model trained without the token prior
    reads np better.
  - The planned top30-floor and ce-30 S1 reads should be read as evidence-loss controls, not de-identification.

Cost: 300 s wall (the prediction was about 150 s; the card was shared with omni2's GPU tests). Running beside
22817/22853 the card drew 114-313 W, 20.8-29.8 GiB peak for the set. The read took 8 s CPU-side and 0.6 GB.


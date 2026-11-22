---
date: 2026-11-21
line: omni-scale
arm: the-board-is-np-pub-like-so-the-augmentation
status: legacy
result: pre-registration only: m1-aug retargeted to W1-pub (phi .417 pub, .073 np, .024 e180), predicting pub +.004, np -.002 RR@25 vs m1
topics: omni, spectrum-density, training-recipe
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22774 at b2b89c7b
---
### 2026-11-21 · omni-scale: the board is NP/pub-like, so the augmentation target moves to W1-pub · CPU measurement, prediction

**Why.** The board's np_head read .390 (lead), which puts the hidden
board's Enveda-like (e180) share at about .03. Enveda-S1 is no longer
the acquisition target.

**The floor probe's statistic on the visible sets**
(`data/tmp/omniscale_20261120/phi_ref.json`). phi is the share of
queries whose every scan has r_min >= .5%, on store peaks.

| set | queries | phi | scans >= .5% | median r_min | median peaks |
|---|---|---|---|---|---|
| W1 pub | 1,291 | .417 | .522 | 10^-2.25 | 30 |
| W1 np | 248 | .073 | .187 | 10^-3.23 | 137 |
| W1 e180 | 628 | .024 | .075 | 10^-4.09 | 224 |
| W1 all | 2,167 | .263 | .331 | 10^-2.89 | 70 |
| training (scans) | | | .348 | 10^-2.78 | 53 |

So pub's scans are more floored than training's, at about half the
peaks. For a pub/np board, the probe's phi roughly gives the pub share:
phi is about .417 times pub's share plus .073 times np's.

**The matched prior against W1-pub** (32,768 training spectra):

| target | broad | no floor drawn | floor quantiles (log10) | keep peak set | mean peaks | median raw |
|---|---|---|---|---|---|---|
| W1-pub | 0 | .148 | -3.3 / -2.8 / -1.75 | .404 | 67 to 42 | 26 (pub: 30) |
| W1-pub | .25 | | | .360 | 67 to 38 | 24 |
| W1-np | 0 | .668 | | .932 | 67 to 66.6 | 54 |

Matching to a pub-like target is a substantial augmentation, not the
identity.

**Plan.** m1 runs unaugmented as the scale receipt. m1-aug becomes a
real arm, with its target the mix of W1-pub and W1-np scans in the
proportion the probe implies (W1-pub until then) and broad .25.

**Prediction.** m1-aug minus m1, W1 same-formula RR@25, strict regime
(exclude 51):
- pub queries: +.004, expected within [-.004, +.012].
- np queries: -.002, expected within [-.012, +.008].
- At the 1% floor: +.010, expected within [+.003, +.017].

The gain on pub is expected to be modest because training already
holds many floored public spectra.


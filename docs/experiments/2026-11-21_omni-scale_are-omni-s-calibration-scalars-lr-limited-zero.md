---
date: 2026-11-21
line: omni-scale
arm: are-omni-s-calibration-scalars-lr-limited-zero
status: legacy
result: zero-GPU audit: acquisition.log_t_domain is LR-limited (ratio .84-.97), floor/log_detect near full rate late, sigma/kinetics settled; built --fast-params at 10x LR, effect on ranking unknown
topics: omni, training-recipe, instrument-shift
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 23271 at b2b89c7b
---
### 2026-11-21 · omni-scale: are omni's calibration scalars LR-limited? · zero-GPU audit (lead's nanogpt-comparison note)

**Method.** `data/tmp/omniscale_20261121/scalars/scalars.py`, output `scalars.json`. For omni-m1 and omni-kin2, both
warm from kin2 ema_16400, the emission scalars ride the warm schedule (`warm_lr`: 2e-5 up to 8e-5, cosine back,
integral .144 over the run). For each scalar element, the displacement between consecutive EMA checkpoints (every
~708 steps) is divided by the integral of warm_lr over that interval. That ratio is the most an Adam update could
move it there under a gradient of constant sign. A ratio near 1 means it moved at full rate, the same way, every
step: LR-limited. Two caveats. These are EMA weights, so the ratio understates the raw weights' rate. Only the
domains in use moved (4 of 8).

| scalar | ratio, whole run, max (m1 / kin2-recipe) | last interval, max | monotone share |
|---|---|---|---|
| acquisition.log_t_domain (precursor transmission) | .84 / .86 | .94 / .97 | .75 |
| acquisition.floor (detection floor shift) | .40 / .62 | .73 / .89 | .62 / .38 |
| acquisition.log_detect | .26 / .52 | .58 / .83 | .25 / .50 |
| acquisition.tau, tau_slope | .35-.51 | .57-.62 | about .2 |
| offset_ppm | .18 / .19 | .25 | .62-.75 |
| log_sigma_ppm, log_sigma_abs | .05-.13 | .04-.12 | |
| t0, beta2, gamma, scale, scale2, precursor | at most .12 | at most .13 | |

**Reading.**
- log_t_domain is LR-limited: it moves at full rate and monotonically to the end.
- floor and log_detect are still moving at most of the allowed rate in the last interval, at the run's lowest LR.
  That is the detection model, which decides whether an unseen predicted ion is censored or missing, so it
  is candidate-dependent.
- log_sigma_* and the kinetics t0/beta/gamma are not LR-limited. They settled or oscillate.

**Proposal.** This is an arm for the next omni training, not a separate run: an AdamW group for the acquisition
scalars at about 10x the shared rate, with no weight decay. Its effect on ranking is unknown. Register it with the
next trunk run (AttnRes control). The grad clip at 1.0 that fires every window (pre-clip 1.8-7.2 on omni-kin2) is a
separate question: m1 logs grad_norm 3.6-11 pre-clip.
**Built** (5278432e): `--fast-params emission.acquisition.log_t_domain,emission.acquisition.floor,emission.acquisition.log_detect`
`--fast-lr-mult 10` gives the named parameters AdamW groups of their own at 10x the rate they would have had (a
loaded one's warm rate). They are already undecayed: none is a Linear weight. Only the three LR-limited scalars,
not the whole acquisition: log_sigma_*, t0, beta2 and gamma were not LR-limited.


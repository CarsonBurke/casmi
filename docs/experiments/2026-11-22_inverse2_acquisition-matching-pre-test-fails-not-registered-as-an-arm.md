---
date: 2026-11-22
line: inverse2
arm: acquisition-matching-pre-test-fails-not-registered-as-an-arm
status: completed
result: acquisition matching fails its pre-test: Enveda-180 re-rendered as public (peaks + every CE) is still identified at refit AUC .985 (as recorded .9999, precursor only .793); a frozen detector falls to .683; not registered as an arm
topics: domain-token, instrument-shift, spectrum-density
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Acquisition matching (lead's idea, 11-21): pre-test fails, not registered as an arm

Question: can the inputs be re-rendered so that a physics-only classifier can no longer identify Enveda-180? Pass
condition: AUC within .03 of the precursor-only AUC, since precursor m/z is chemistry and shouldn't be removed.
Script: data/tmp/inverse2_20261121/s1design/am_probe.py and am_diag.py. Sample: 83,533 high-res corpus spectra,
33,072 of them Enveda-180. The classifier is a GBM on redteam_s1/probe.py's set C (precursor, CE has/mean/spread/n,
adduct, peak count, floor, median intensity, share above precursor, lowest m/z), molecule-held. "Refit" means
trained on the re-rendered data, which is the case that matters for a model trained under augmentation. "Frozen"
means trained as recorded, then applied to the re-rendered data.
- Direction. Enveda-180 is the denser, lower-floor set: median 210 peaks at relative floor 1e-4, against 20 at
  7e-3 for the rest. Removal-only rendering (omni's acquire.py) can't make public spectra look Enveda-recorded:
  the cut binds on 24% of them, and AUC is unchanged at .9999. Only Enveda-180 -> public is feasible.
- Enveda-180 rendered as public: each spectrum draws a public (floor, count) pair, plus a public CE set.

| re-render | refit C AUC (250-432 band) | frozen C AUC | frozen calls e180 spectra e180 |
|---|---|---|---|
| as recorded | .9999 (.9998) | .9999 | .995 |
| peaks | .9989 (.9981) | .977 | .716 |
| peaks + CE of multi-CE spectra | .9952 (.9921) | .902 | .509 |
| peaks + every CE (bound) | .9846 (.9744) | .683 | .069 |
| precursor only (floor) | .7932 (.6310) | | |

- Reading: the re-render fools a fixed detector (frozen .68), but a classifier refit on the re-rendered data still
  separates the sets at .985. That is the circularity registered above. Matching marginals leaves the joints
  (floor and count against precursor and CE, intensity shape, low-m/z content), and a 14-feature GBM finds them
  anyway. The encoder reads 128 peaks with intensities and will find them more easily. In the as-recorded C set, no
  single feature carries identification (dropping any one leaves >= .988); floor .91, median intensity .89, peak
  count .88 and lowest m/z .85 are each strong alone.
- Verdict: AM moves identification rather than removing it, so it doesn't stand in for PF. PF removes the
  incentive to use the identification and doesn't need the inputs to be unidentifiable. The frozen result does
  bear on serving: a test-time re-render (the top30-floor and ce-30 reads already planned) can partly strip a prior
  an S1 checkpoint has learned, and those reads measure how much.


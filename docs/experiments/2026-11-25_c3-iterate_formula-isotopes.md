---
date: 2026-11-25
line: c3-iterate
arm: formula-isotopes
status: completed
result: "Isotope abundance reaches 175/204 z_np and 453/534 z_other at five (+2/−3). At ten it reaches 181/204 and 479/534 (+4/+5)."
topics: formula-adduct, spectrum-density, shortlist, eval-protocol
code: scripts/editsearch/c3_formula_isotope.py, scripts/editsearch/c3_formula_fit_read.py
scratch: data/tmp/c3_formula_fit_20261125/isotopes
---

## 2026-11-25 · Read retained isotope mass spacing as formula evidence

The [20 ppm fitted posterior](2026-11-25_c3-iterate_formula-posterior.md) reaches 173/204 z_np and 456/534 z_other at five. The [full-window comparison](2026-11-25_c3-iterate_formula-full-window-competition.md) adds useful first-rank contrasts. The registered five-formula gate remains 180 and 470. An exploratory post-fit census found precursor M+1 spacing in four of 31 missed z_np bags and 11 of 78 missed z_other bags. Fragment M+1 spacing was available in nine and 27. Offsets around the same nominal spacings occur less often, with some sideband coincidences. Treat the centroid spacings as proxies until candidate-conditioned natural abundances improve rank against the matched spectrum control.

Augment the base fitted 20 ppm tape with isotope features and preserve the signed key, series and copy exclusions and all formula menus. Inspect raw MS2 centroids from the same physical store and validate their bytes against the base tape. Compare observed precursor envelope ratios with formula-conditioned first and second nominal isotope probabilities. Use resolved light and heavy M+2 clusters where observed, and a weak positive fragment envelope constraint against molecular isotope capacity. Use recorded precursor anchors with donor context in the matched foreign view. Allow missing evidence without negative votes because acquisition settings can remove or attenuate isotope centroids. Fit the same supervised full and no-direct-residual heads, reusing the mass/chemistry-only control. Evaluate full held-panel Recall@1/5/10 and the previously sealed matched right/foreign contrast. Selection and calibration use the frozen independent selection data. The prevalence census motivated the arm on the repeatedly inspected clean-z panel.

Predict 1–4 extra z_np and 3–10 extra z_other truths at five, with the largest gain on observed precursor envelopes. Require both full panels at or above the unchanged 88% gate and no loss in the matched foreign contrast. Pair against the first 20 ppm fitted posterior so the comparison isolates the isotope inputs.

The minimum is one raw peak store projection over the guarded fit, selection and held scans, one linear candidate/observation join, and two model fits. Predict 35–120 CPU-s to augment the tape (floor 25), 35–95 CPU-s to fit and read (floor 25), 1.0–1.8 GiB anonymous peak. Use four CPUs, 3.5 GiB and zero VRAM through cpujob. Cap the complete arm at five minutes of per-attempt wall.

## 2026-11-25 · Retained centroid census

`scripts/editsearch/c3_isotope_census.py` projects the exact 2,282 clean-z scans bound by the signed diagnosis onto the original corpus centroid store, then opens the sealed fitted ranks. It finds 355 z_np and 1,927 z_other scans on 737 scored bags. The [signed census](../../data/tmp/c3_formula_isotopes_20261125/census.json) cost 1.25 CPU-s with .19 GiB process peak. The anchor must reach 5% of the base peak and the weaker satellite must have .005–.80 of the anchor intensity. Use ±3 mDa around M+1 1.00335 Da and M+2 1.997/2.00671 Da, with controls at offsets ±.027 and ±.039 Da. An anchor within max(5 mDa, 20 ppm) of the recorded precursor contributes to the precursor channel. A fragment anchor lies more than 3 Da below that precursor.

| M+1 spacing, percentage of scans | z_np | z_np sidebands | z_other | z_other sidebands |
| --- | ---: | ---: | ---: | ---: |
| Precursor, all | 12.7% | 0.28% | 20.5% | 0.14% |
| Fragment, all | 42.5% | 9.7% | 58.2% | 9.7% |
| Precursor, fitted K5 misses | 16.1% | 0.81% | 13.0% | 0.43% |
| Fragment, fitted K5 misses | 32.3% | 7.26% | 47.8% | 3.70% |

The z_np miss set contains one bag without readable scans. Precursor M+1 spacing is present in four of 31 z_np and 11 of 78 z_other misses. Fragment M+1 spacing is present in nine and 27. These are observed mass-spacing excesses. Co-isolated ions and acquisition-dependent isotope retention can still make an individual assignment ambiguous.

## 2026-11-25 · Dispatch correction

Job 26232 exited during collection because its launch command used the wrong basename for the isotope unit fixture. No feature stage or model ran. Retry the same registered arm with `tests/test_c3_formula_isotope.py`, preserving the output, resource cap, data and controls.

## 2026-11-25 · Abundance fit read

Job 26233 completed the signed tape, refit and late read. The feature augmentation used 4.46 CPU-s and .81 GiB scoped anonymous peak. The full wrapper used 123.55 CPU-s and 162.58 wall-s at 1.23 GiB peak anonymous and zero VRAM, including 24 focused tests and their cold compiler warmup. The frozen selection cohort chose the full model at 236 rounds and .9967 Recall@5. The signed feature generation recovered 176,400 candidate rows with precursor M+1, 45,947 with precursor M+2, and 281,796 with fragment M+1, from 588,369 right-spectrum candidates. No row contained two qualifying resolved M+2 centroids.

| Full-panel fitted rank | z_np Recall@1 | z_np Recall@5 | z_np Recall@10 | z_other Recall@1 | z_other Recall@5 | z_other Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First fitted MS2 | 144 | 173 | 177 | 356 | 456 | 474 |
| First fit augmented with isotope features | 143 | 175 | 181 | 372 | 453 | 479 |

At five, z_np gains three and loses one for +0.98 percentage points (95% family CI −1.07 to +3.63). z_other gains four and loses seven for −0.56 points (−1.65 to +0.36). Right and foreign matched acquisitions give 127/149 vs 119/149 at five in z_np (+5.37 points, CI +2.13 to +8.97) and 432/504 vs 423/504 in z_other (+1.79 points, CI 0.00 to +3.63). The latter gap is smaller than the first fit's +2.18 points. At ten, net gains are four and five. Both full panels miss the registered top-five gate.

The abundance feature is more selective than a spacing census. A candidate group has complete finite precursor M+2 observations for four z_np and 52 z_other bags, including two and nine misses of the first fit. Both such z_np misses become top-five hits. One z_other miss becomes a hit and two previously correct z_other bags with observed M+2 fall out. Refit effects also move ranks on bags without M+2. These slice counts do not establish that M+2 itself caused the rank changes.

Receipts are under `data/tmp/c3_formula_fit_20261125/isotopes/{features,fit}/manifest.json` and `isotopes/read/{read.json,per-query.parquet}`. The initial fit and its held comparison are in the [posterior record](2026-11-25_c3-iterate_formula-posterior.md). These follow-ups reuse the previously inspected clean-z panels.

## 2026-11-25 · Match the model and measurement windows

Review found a nominal M+2 partition at +2.001 Da while the measured split excludes the +2.000 to +2.002 Da centroid gap. Predictions now likewise omit the gap and normalize over both resolved bands. A carbon-13 plus nitrogen-15 pair tests that case. The emitted resolved feature was missing for every input row in job 26233, so changing this computation leaves its isotope result intact.

CPU regression job 26234 passed all six updated isotope and competition fixtures at .55 GiB anonymous peak.

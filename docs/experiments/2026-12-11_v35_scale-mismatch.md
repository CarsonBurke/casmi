---
date: 2026-12-11
line: v35
arm: scale-mismatch
status: completed
result: "37306 reproduced 35,753 packs exactly and 10.98M denoised weights within 1.49e-7. On 903 matched Direct scans median range 5.441 vs fit 5.420, top gap .02568 vs 2.53446 nat. Removing absence preserved the gap contrast."
topics: forward-model, instrument-shift, eval-protocol
code: scripts/v35/scale_mismatch.py
scratch: data/tmp/v35_scale_mismatch_20261211/
---

## 2026-12-11: scale-mismatch (v35)

### 2026-12-11 · Before the comparison

[37221](2026-12-11_v35_difficulty.md) found a large raw FoldA top-gap difference between development Direct and measured multiway cells. A [v33 clean-query mismatch](2026-12-11_v34_acquisition-geometry.md) and the [development instrument correction](2026-12-11_v34_slate-physics.md) motivate an independent scale check. Records search for score compression and denoising found other Forward studies, no signed input-to-logit parity check across these grids. Use [uniform FoldA](2026-12-11_v35_provenance.md) fit and component-zero and [corrected Direct](2026-12-11_v35_slates.md) on all 27,292, 6,408 and 2,053 scans. Read no ranks, grades, answers, assignment, graph identity, protected or competition rows. The analysis is descriptive and permits no selection or promotion.

Replay both transformations from measured intensities. Compare strongest 128 ordered peaks and normalized square-root weights with the signed pack. Verify adduct vocabulary, signed charge, carrier, domain, energy and precursor. Reproduce FoldA ABC denoising, grass suppression, floor and renormalization, then identify the exact 48 selected centroids below precursor minus 1.5 and compare every candidate's archived weight. Check channel ranges, global likelihood against observed plus .2 times smooth log mass at floor -6, and scorer/config identity. Trace where temperature and priors could enter. Report how much observed weight the selected ions retain, precursor and truncation fractions, noise floor saturation, energy and mass ranges. Predict no large scale error, packed maximum weight error under 1e-6, FoldA under 1e-4 and raw likelihood residual under 1e-5. Check any exceptions back to source.

For width at least four, measure unrounded top gap, score range and top gap divided by range, using zero for constant rows. Estimate the role of acquisition shift by nearest fit scan, exact instrument, adduct and signed charge, maximum scaled distance ≤1 over log precursor (factor 1.10), mean positive CE (5), then additionally selected mass (.10), precursor weight (.10), effective peaks (factor 1.5), selected count (8) and weakest positive weight floor (factor 3). Report coverage, reuse and both populations' median gaps in each match. Predict sub-.2 nat Direct and >.5 nat fit gaps in matched scans. Remaining shift can include retrieval, slate width, answer coverage, unknown acquisition effects and molecules. [Controls](2026-12-11_v35_difficulty.md) and [likelihood terms](2026-12-11_v35_likelihood-scale.md) treat other axes separately.

Use cpujob, no GPU. Tiny fixtures one CPU/2G/27s, minimum .2 GiB and .5 CPU-s, predict .5 GiB RSS and 2–6 CPU-s. Main read two CPUs/4G/65s, minimum ~2 CPU-s for signed inputs, one pass through 11M ion rows, ragged source and packed reads. Expect 6–24 CPU-s (<.007 CPU-h) and ~1.9 GiB peak RSS (~.5 GiB active including imports), versus ~.35 GiB minimum for signed mappings, compressed source and reductions. Keep only aggregate report. No new persistent spectrum values.

### 2026-12-11 · Additional input control before reading

The deployment packer clips at precursor plus 2 and filters nonpositive intensities before its strongest-128 selection. The historical packed scorer selects directly from the source. Count any different inputs under the serving filter and the resulting change in normalized denoised weight by original centroid. This is a prospective packing sensitivity check. It does not rerun the network or change the signed projections.

### 2026-12-11 · Missing energy handling

37275 passed six tiny fixtures, .44 GB anonymous. 37296 stopped after replay because a guard wrongly required observed CE for all Direct rows (8s wall, .27 GB anonymous, no report). The [37221 summary](../../data/tmp/v35_difficulty_20261211/report.json) counts 401 Direct acquisitions without finite positive CE. Include them in overall gap and packing summaries, separate missing from measured in the gap breakdown, exclude missing observations from matches on measured energy. Add fixture. CPU budgets as above.

### 2026-12-11 · Raw input and score replay

37306 [read](../../scripts/v35/scale_mismatch_read.py) all 35,753 scans, 253,363 candidate scores and 10,982,279 candidate-ion rows. [Aggregate report](../../data/tmp/v35_scale_mismatch_20261211/report.json) SHA-256 `9131bc0ff038daf4005c1a13a4991642354edc5193f0aa95f95db899bc7865c7`. 4.94 process CPU-s, .982 GiB RSS, .320 GiB sampled anonymous, 2.699 GiB scope with page cache. Compact sorted reads of source centroids and releasing sparse mappings kept RSS below estimate. 37307 passed all seven [fixtures](../../tests/test_v35_scale_mismatch.py), .45 GB anonymous.

All 35,753 sets of centroids and normalized square-root weights reproduced exactly. The serving filter would change zero. Signed adduct ID, charge, carrier, domain, energy and precursor agreed with the respective sources. Maximum absolute error against all exported denoised weights was 1.49e-7. The checkpoint uses ABC filtering and grass tau .0005. Weights sum to one before fragment selection within 2.13e-7. The 48-ion cap applies only to the exported observations. [FoldA scoring](../../src/casmi/v33/joint_forward_pairformer.py) uses the full denoised pack at up to 128 peaks, then [exports globals](../../scripts/v33/response_physics.py) without a temperature, retrieval prior or candidate normalization. The same signed FoldA EMA, channel order, kernel, extractor and loader were used, with library conditioning disabled. Across all roles the raw score equalled observed likelihood plus .2 times smooth log mass within 4.77e-7 nat. Back-solving smooth log mass from rounded float32 unmatched mass agreed within 1.24e-5 nat, consistent with a rounding error up to 2^-25 on unmatched mass amplified by up to exp(6) at the floor, plus log rounding.

Widths ≥4, medians per acquisition. Gap is first minus second. Range is first minus last. The last column takes each scan's ratio before the population median.

| Role | Scans | Selected weight | Precursor weight | Effective peaks | Floor | Gap | Range | Gap / range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit | 13,730 | .8163 | .00057 | 25.40 | .00107 | 2.37283 | 5.32279 | .47361 |
| Local zero | 2,998 | .8221 | .00000 | 23.94 | .00109 | 2.35306 | 5.19097 | .48121 |
| Direct | 2,053 | .8175 | .01034 | 22.38 | .00297 | .03166 | 5.05014 | .00681 |

Effective peaks are one over sum of squared denoised weights. Floor here is the weakest positive denoised weight clamped to [.0001, .25]. The 128 cap discarded peaks on 18,962/27,292 fit, 4,384/6,408 local and 995/2,053 Direct scans. The 48-ion export had no fragment on five fit, zero local and 18 Direct. Only six binary fit scans exceeded the four FoldA energy slots. Direct median gap was .02664 for the 401 missing CE and .03257 for the other 1,652. At widths ≥4, Direct m/z p90 was 762 vs fit 354. Direct negative charge 499/2,053 vs fit 234/13,730. Direct positive mean energy varied from 1.8 to 152.8 vs 6.2 to 60.

Matching acquisition alone covered 974 Direct scans from 607 fit scans, maximum reuse 29. Median gap .02674 Direct vs 2.91197 fit. Adding peak and weight restrictions covered 903 from 814, maximum reuse four, effective fit count 730. Median selected weight .81467 vs .81328, precursor weight .00618 vs .00672, effective peaks 25.32 vs 25.08. Median ranges 5.44093 vs 5.41987, gaps .02568 vs 2.53446, gap/range .00500 vs .51461. The same tight comparison for 2,968 local scans from 2,580 fit scans (maximum reuse five) gave gaps 2.34596 vs 2.36168, gap/range .47964 vs .47884. These ratios are invariant to positive temperature rescaling.

### 2026-12-11 · Additional floor control before reading

2,150 of 84,107 Direct scores hit smooth log mass ≤−6 vs 104 of 139,808 fit. Check whether the explicit absence term can cause the gap difference. Recompute all anonymous widths ≥4 using the observed term alone, preserving competitors. Count whether any of the raw top two, including ties at second, touch the floor and compare scans with no candidate at floor. Measure the range and within-scan gap/range. Predict median Direct gap remains below .2 and measured above .5. This ablation cannot remove any influence of the observation floor on predicted intensities. Read only the signed global values and scan boundaries, no predictions from other systems. CPU-only 1 thread/2G/22s, minimum ~.4 CPU-s/.12 GiB for imports and 4 MB arrays, estimate 1–4 CPU-s/.25 GiB. Additional fixtures same budget as 37307.

### 2026-12-11 · Absence ablation and decision

37344 passed all eight fixtures, .45 GB anonymous. 37349 [recomputed](../../scripts/v35/scale_mismatch_floor.py) the gaps from signed observed scores alone. [Report](../../data/tmp/v35_scale_mismatch_20261211/floor.json) SHA-256 `6592021357b76509385c13a00c02fd542302dd8b41ada34ffd1d40c4c87209f3`, .38 CPU-s, .173 GiB RSS, .069 GiB sampled anonymous. Observed-only median gap 2.21774 fit, 2.21223 local and .02980 Direct. Of 2,053 Direct acquisitions, 82 had any candidate at or below −6 and only 36 had one in the raw top two including ties. With all 82 scans removed the median remained .03166. Removing explicit absence does not explain the compression.

Keep the Forward score units. These projections show a loss of separation specifically among top candidates. A uniform change in scale cannot create the change in gap/range. Missing CE and observed acquisition differences also fail to explain it on the matched subset, which covers only 903/2,053 Direct scans. [Leader removal](2026-12-11_v35_difficulty.md) and [chemical comparison](2026-12-11_v35_rival-geometry.md) test the actual rivals. This replay cannot separate answer coverage from proposal selection, discriminate molecular explanations or establish any accuracy claim. Use actual retrieval slates to test a decision rule before relying on its behavior on the complete measured cells.

Run `python -m scripts.v35.scale_mismatch_read` with the CPU limits above. `python -m scripts.v35.scale_mismatch_floor` binds the original report including measured usage. An independent replay requires a fresh output path and a new digest for its report. Both scripts protect existing results.

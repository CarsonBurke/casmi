---
date: 2026-12-11
line: v35
arm: scale-mismatch
status: running
result: unknown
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

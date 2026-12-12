---
date: 2026-12-11
line: discovery
arm: continuous-spectra
status: running
result: unknown
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/continuous_spectra.py, scripts/discovery/continuous_spectra_issue.py
scratch: data/tmp/discovery_continuous_spectra_20261211/
---

## 2026-12-11 · Before issuing spectra

[38165](2026-12-11_discovery_stem-scale.md) observed that the split across 99.08 and 99.10 explained half of one matched pair's positive assignment gap. Both independent calls remained identical. The records searches for continuous mass, adjacent bins and refit-spectra found [cross-peak mass error](../ideas/cross-peak-mass-error.md), [legacy spectrum part smoothing](2026-11-09_legacy_casmi-generate-partspec-the-part-spectrum-generator-and.md) and the [reference pooled release](2026-12-11_board_refit-spectra.md). There is no reason to expect every neighboring signal to be unrelated chemistry or every small mass shift to be noise.

Retain all 530,024 signed TRAIN scans and 88,940 owners, including repeated observations. In just the fine fragment and neutral-loss channels, deposit each root-intensity coefficient on the two nearest enclosing grid centers by physical distance. Widths change from .02 to .1 to 1 at the existing breakpoints. Clip only beyond the last center as before. Preserve the existing per-channel limit of 128, order, tie rule, precursor attenuation and charge scaling. Restore each of these two channels' L2 power from the original row, retaining all six remaining channels bitwise. This isolates mass placement. The old two scalar powers still depend on the old hard boundaries. The retained coordinates can also change discontinuously around the strongest 128. Measure lost pre-rescale power under that truncation. Publish disjoint fit-only and receiver releases bound to the same [role pairs](2026-12-11_board_panel-nested.md). Use the original observation store only in the trusted projection process. Consumers load one role. No training, grade, protected label, H2 or reserve in this record.

Prediction. Fewer than 57 million active positions. Expect over 70% of owners to retain exactly 128 fine fragment bins, mean retained power over .9 per channel, zero changes to unaffected channels and within 2e−6 of old channel powers. On 99.0892 versus 99.0904 the mass spacing is .0012. Expect a cosine above .99 for solitary normalized fine vectors, versus zero before. My prediction for a subsequent catalogue test is .5300 versus .52845, with substantial uncertainty because the treatment forces a tighter peak budget and may blur useful distinctions.

Costs from 37896 (16.37 CPU-s) and 38126. Synthetic cpujob 1 CPU 3 GiB 30s, estimate 3–10 CPU-s/.70 GiB RSS vs 2 CPU-s/.3 GiB load and JIT. Real path CPU profile on initial approved blocks followed by full issue in one command, 2 CPUs 5 GiB 51s, forecast 11–28 CPU-s (.008 CPU-h), 3.9 GiB RSS, 1.05 GiB anonymous vs 3 CPU-s, 3.2 GiB mapped, .55 GiB anonymous for reading and hashing the signed original projections, 87M peak assignments and 400 MB new payload. Independent consumer verification 1 CPU 3 GiB 22s, forecast 1–5 CPU-s, 1.5 GiB RSS vs .8 CPU-s/.8 GiB for loading and hashing. Zero GPU.

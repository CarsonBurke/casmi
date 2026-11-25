---
date: 2026-11-24
line: spec2fp
arm: internal-calibration-inputs
status: completed
topics: eval-protocol, shortcut-leakage, metric-key
result: "Added 11,355 scans with .770 annotated sqrt-intensity, completing all 13,895 internal calibration scans across 766 exact identities with zero fit overlap."
code: scripts/spec2fp/selection.py
scratch: data/tmp/spec2fp_20261124/internal-selection
---

## 2026-11-24 · Complete the signed internal calibration population

The [guarded input audit](2026-11-24_spec2fp_guarded-inputs.md) bound only 2,540 archived selection scans. Annotate the missing portion of the signed 13,895-scan internal selection once, using `casmi.aligned.annotate` with the physical acquisitions, exact precursor formulas and the archive's isotope-aware 128-peak recipe. Run the full joint embargo again, verify its receipt against the population and exclude all previously annotated rows. The outside H1, np500, clean_z and W1 rosters remain reserved for frozen evaluation.

**Prediction.** Expect more than 11,000 extra scans, zero exact outer-key overlaps, and less than 1% unsupported adducts or formulas. Measured annotation support should cover 70–95% of summed sqrt-intensity. This set can calibrate bit log-likelihoods, fit family weights and select one frozen checkpoint without reading outside labels.

**Compute.** CPU only and zero GPU-s. Forecast .012 CPU-h and 1.55 GiB peak anonymous with two CPUs and a 3 GiB cap. Minimum .005 CPU-h to rebind the copy map and annotate at most 1.46M peaks once, with .56 GiB peak payload above the mapped source arrays. Use a three-minute limit to allow a cold Numba compile.

### 2026-11-24 · Result and exact-key verification

Job 25024 added 11,355 previously unannotated scans and 514,635 peaks. All signed selection rows now have an annotation source. No additional scan was blocked and no scan had an unsupported precursor hypothesis. Annotations reach 76.99% of summed sqrt-intensity among newly stored peaks. Scoped CPU was 10.99 s and peak anonymous memory .862 GiB. The fit and supplemental selection were also checked for metric-equivalent aliases from differently labelled owners using an independent key join. This verification only projects owner IDs from the signed files and should find zero overlap. [Selection receipt](../../data/tmp/spec2fp_20261124/internal-selection/selection.json)

The signed union is exactly 13,895 physical scans from 766 exact identities. The independent key join found zero fit overlap.

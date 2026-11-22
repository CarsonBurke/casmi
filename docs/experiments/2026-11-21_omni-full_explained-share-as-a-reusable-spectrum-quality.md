---
date: 2026-11-21
line: omni-full
arm: explained-share-as-a-reusable-spectrum-quality
status: completed
result: tool: casmi.quality.explained_share spectrum-quality table over 2,184,776 corpus spectra (28,330 NaN); median explained share by library .80-.99, RIKEN .381 and MSDIAL .376 below .6; predicts S1 unrelated losses; reproduces uaudit exactly
topics: training-recipe, data-sources, omni
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27340 at b2b89c7b
---
### 2026-11-21 · omni-full: explained share as a reusable spectrum-quality measure · tool

For omni-scale and inverse2, as a training quality weight (lead, a72fa6c1).
- **Measure.** `casmi.quality.explained_share`. The share of square-root intensity, over fragment peaks below precursor − 1.6 Da, that some subformula of the precursor's formula explains under the record's adduct (`casmi.inverse.annotate`, 20 ppm / .002 Da).
  - It is uaudit's measure, and on S1 it predicts unrelated-structure losses (a63aecf).
  - It reproduces uaudit's values exactly: 1,193 S1 spectra, max difference 0, NaN pattern identical.
- **Table.** `data/corpus/explained_share.parquet`, one row per corpus spectrum: spec_id, row (the `SpectrumStore` row), explained. A receipt sits beside it in `explained_share.json`.
  - Rebuild with `python -m casmi.quality`: 134 s wall at 4 workers, about 540 CPU-s, 0.7 GiB.
  - NaN where the measure is undefined: an adduct that is not a singly charged single molecule, a formula element outside `casmi.chem.ELEMENTS`, or no fragment peak. That covers 28,330 of 2,184,776 spectra.
- **By library** (median; share below .6):

| library | spectra | median | below .6 |
|---|---|---|---|
| enveda-180 | 822,361 | .852 | .073 |
| pluskal_ms2 | 527,576 | .952 | .040 |
| riken | 334,033 | .807 | .381 |
| gnps | 214,232 | .859 | .222 |
| massbank | 101,462 | .993 | .176 |
| spectraverse | 50,933 | .843 | .169 |
| msdial | 38,188 | .798 | .376 |

- **Correction (review).** The first table scored `[M]+`, `[M]-` and `[M-H2O]+` without their carrier: an empty carrier was read as none, so only the protonated delta was tried.
  - The rebuilt table changes 704 spectra: 518 `[M]+`, 101 `[M]-` and 85 `[M-H2O]+`, median .74 → .78, .79 → 1.0 and .66 → .68.
  - The per-library table above is unchanged at three decimals.
  - Every adduct's deltas now equal `SpectrumStore.adducts`'.
  - uaudit's S1 values are unaffected.
- **Use as a weight.** a63aecf found NP-like and synthetic S1 queries had low-share spectra equally often, so a weight on it should not tilt training by chemistry.
  - That was measured on queries, not on training spectra. A user should check the weight's correlation with NP-likeness on their own training rows before relying on it.


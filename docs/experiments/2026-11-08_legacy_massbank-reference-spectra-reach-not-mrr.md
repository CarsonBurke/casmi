---
date: 2026-11-08
line: legacy
arm: massbank-reference-spectra-reach-not-mrr
status: legacy
result: MassBank reference spectra add 3,082 spectra (146 new structures) but offline eval barely sees them: no C1 query gains, 0 of 2,574 C2/C3 truths get a closer neighbour; test proxy 127 of 440,744 COCONUT/LOTUS gain spectra; reach only, not MRR
topics: data-sources, library-matching
moved_from: ABLATIONS.md line 313 at b2b89c7b
---
### MassBank reference spectra: reach, not MRR (2026-11-08)

The reference library (`casmi.data.library`) adds 3,082 MassBank 2026.03 spectra (2,190 of 146 new structures;
892 new spectra of 119 corpus structures). This is a CPU reach count. It is not an MRR change, which belongs to
the held-out judge (`data/tmp/massbank_ext_20261108/scratch/reach.py`).
- Eval: no C1 query structure gains spectra. Two C2 truths gain spectra, which the leave-one-out withholds by mol
  id. For none of the 2,574 C2/C3 truths is a new structure a closer Morgan neighbour than the nearest corpus
  structure (`nn_lib`), so the offline eval can barely see the addition.
- Test-side proxy: of 440,744 COCONUT/LOTUS structures without corpus spectra (`casmi.studies.c2_reference`), 127
  now have library spectra. In a sample of 5,000, 7 gain a closer neighbour, 3 of them crossing Tanimoto 0.7.
- Cost: base assets grow 0.86 MB (+0.03 %). The runtime analog index covers 0.14 % more spectra, about a second of
  the 15-minute Kaggle analog stage (an extrapolation, not a measurement).


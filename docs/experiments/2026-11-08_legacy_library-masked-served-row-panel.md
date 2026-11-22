---
date: 2026-11-08
line: legacy
arm: library-masked-served-row-panel
status: completed
result: library-masked served-row panel (n 399): visible MRR A3 LightGBM .931, rf_lme_dppm_ext2 .928, full_lme_dppm .923, P6 .757; paired A3-rf +.0026 +/-.0100, A3-P6 +.174 +/-.015; the unmasked A3 lead (+.14) was the exact-library-match regime
topics: dev-panels, library-matching, kaggle-serving
moved_from: ABLATIONS.md line 8927 at b2b89c7b
---
## 2026-11-08: library-masked served-row panel (completed)

The served-row panel above, with each visible truth's own spectra withheld from Stage 2
(`scripts/lb_diag/stage2_panel.py mask`): truth rows lose library similarity/membership, and the analog search
excludes the truth's structure (the eval's leave-one-out). Stage 1 and the shortlist are unchanged (still saw the
library), and visible truths are training molecules, so absolute values stay optimistic; only comparisons count.
Visible MRR / top-1 / guided-only-new top-1 (n 399): A3 LightGBM .931 / .887 / 2.8%; rf_lme_dppm_ext2
.928 / .877 / 0.5%; full_lme_dppm .923 / .870 / 0.5%; ext2 identical to full; P6 .757 / .629 / 23.8%. Paired:
A3 - rf +.0026 ± .0100, rf - full +.0051 ± .0032, A3 - P6 +.174 ± .015. The unmasked A3 lead (+.14) was the
exact-library-match regime; with it removed, the repaired PoE is level with A3, and P6 still promotes guided-only
structures. Outputs `data/tmp/lb_diag_20261108/panel_masked/`.


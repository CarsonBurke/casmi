---
date: 2026-11-25
line: c3-iterate
arm: formula-error-balance
status: completed
result: "Fit error-band balancing lowers top-five full-model recall from 173 to 170 z_np and 456 to 446 z_other on the same 20 ppm tape."
topics: formula-adduct, instrument-shift, training-recipe, eval-protocol
code: scripts/editsearch/c3_formula_fit_read.py
scratch: data/tmp/c3_formula_fit_20261125/balanced
---

## 2026-11-25 · Balance the precursor error distribution in the fit loss

The [first calibrated read](2026-11-25_c3-iterate_formula-posterior.md) falls seven and 14 true formulas short of 88% Recall@5 after the wider candidate window. Most of its in-menu misses have large recorded precursor residuals. In the independent fit data, only 170 near-complete owner bags and 37 selection bags have residual greater than 5 ppm. Test how preference for cleaner precursors affects the learned rank.

Keep the exact signed 20 ppm candidates, physics features, matched foreign controls and fit/selection roles. Define four absolute error bands with cuts at .25, 2 and 5 ppm on the known fit or selection formula. Assign half the objective's mass using the empirical owner distribution, and half equally over the four bands. All candidates in one fit bag get the same weight. Use that same selection objective for early stopping and model choice. Calibrate conditional probability on the ordinary unweighted independent selection data to preserve its stated scope. Held labels are used only after issuance. This is a diagnostic motivated by failures already observed on clean-z. Use the original unweighted arm for a paired comparator. Predict at least five z_np and ten z_other net gains, with a positive right-spectrum top-five gap in both panels. The 88% gate remains the decision, and independent confirmation is still needed before deployment.

No new spectra or formula features are computed. Minimum is the existing 84 MiB tape scan, three listwise fits and one signed held read, about 18 CPU-s and .60 GiB resident. Forecast 50–100 CPU-s, 1.1–1.5 GiB peak anonymous, and use four CPUs, 2.5 GiB and zero VRAM through cpujob.

The 26210 test fixture used Int64 input ranks while the reservation rebuilt UInt32 ranks. Preserve the input rank dtype as well as the column projection. The fixed real score tape uses UInt32. No fit started in 26210. Reuse the same registered weighted experiment and budget.

### 2026-11-25 · Result

CPU 26212 selected the full arm after 55 fit rounds. Its error-balanced selection Recall@5 is 96.66% and the ordinary selection value is 98.47%. The weighted loss yields 170/204 z_np and 446/534 z_other at five, down from 173 and 456, respectively. Reserving the incumbent gives 173/204 and 437/534. The right-minus-foreign top-five gaps are +2.68 and +1.19 percentage points in matched bags, with family-bootstrap intervals that include zero. Error-band reweighting alone does not improve the wider formula read. The fit and read wrapper used 40.97 CPU-s, 20.19 wall s and 1.06 GiB whole-job anonymous peak. [Weighted fit](../../data/tmp/c3_formula_fit_20261125/balanced/fit/manifest.json) · [Held read](../../data/tmp/c3_formula_fit_20261125/balanced/read/read.json)

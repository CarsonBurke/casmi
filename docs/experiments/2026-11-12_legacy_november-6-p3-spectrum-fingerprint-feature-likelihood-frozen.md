---
date: 2026-11-12
line: legacy
arm: november-6-p3-spectrum-fingerprint-feature-likelihood-frozen
status: legacy
result: P3 spectrum-to-fingerprint likelihood: fine-tuned same-formula RR .196 (frozen .095) vs inv_mean .244, fwd_ll .398; no increment inside P6 (-.0007 [-.0049,+.0034])
topics: inverse, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6911 at b2b89c7b
---
### November 6: P3 spectrum → fingerprint-feature likelihood, frozen and fine-tuned: no increment inside P6

`src/casmi/studies/p3.py`, `data/tmp/p3_20261106/` (mlq 18095, 18099). The targets are the inverse model's
own fingerprint features (count Morgan r3 / atom pairs / torsions, present or absent; 6,645 of 7,168 kept,
training-molecule frequency in [.002, .998]). Training spectra are the inverse eligibility filter minus
`train_excluded_*`: C2/C3 truths are never seen, and C1 truths are training molecules, as for the inverse
model. The validation split is 5 % of molecules. A candidate's score is the log likelihood of its feature
set, averaged over the query's spectra.

| readout | training | val BCE (prior .1085) | same-formula RR (unweighted, 2,210 q) | in P6, Δ vs base [90% CI] |
|---|---|---|---|---|
| frozen v3_mined8x 512-d embedding → MLP probe | 69 s, 2 spectra/mol | .0858 | .095 | −.0026 [−.0073, +.0020] |
| spectrum tower fine-tuned end to end, from v3_mined8x | 3 epochs × 876k spectra, 12.5 min | .0743 (still falling) | .196 | −.0007 [−.0049, +.0034] |
| reference: `inv_mean` / `xe_mean` / `fwd_ll` | | | .244 / .382 / .398 | |

- Within-formula Spearman of the fine-tuned score with `inv_mean` / `xe_mean` / `fwd_ll` is .22 / .16 / .07:
  nearly independent orderings, yet no increment. pub/C3 is the only cell positive in both arms (+.007, +.008).
- The frozen contrastive embedding keeps little substructure information (21 % of the feature entropy;
  fine-tuning reaches 31 %).
- Compute note: a candidate-free model (fixed fingerprint "molecule encoder", spectrum tower only) reaches
  80 % of `inv_mean`'s same-formula RR after 12.5 min of fine-tuning.

Reading (revisable): the independent part of this readout is mostly noise as far as ranking goes. What it
knows that ranks the truth, `inv`/`xe`/`fwd` and the priors already carry. A longer fine-tune would raise
the standalone figure, but nothing here suggests the increment would leave zero.


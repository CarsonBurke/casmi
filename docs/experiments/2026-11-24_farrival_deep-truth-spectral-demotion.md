---
date: 2026-11-24
line: farrival
arm: deep-truth-spectral-demotion
status: stopped
result: "redirected before any read: the shared (c) stratum (lowlit_np, D1 mask, at served fused rank 26-500; genrank data/tmp/lowlit_20261123/stratum.parquet) is empty on dev np (2 np truths are lowlit_np, both at rank 1); the 7 np truths at 26-500 are 6 catalogue-absent C3 and one well-cited C2; on dev the stratum exists only in pub (21 queries); the lead redirected to building a held-out lowlit-NP panel (2026-11-24_farrival_lowlit-np-panel)"
topics: ranker-gbdt, forward-model, np-chemistry, dev-panels, training-recipe
scratch: data/tmp/farrival_20261123/spectral/
---

## 2026-11-24: deep-truth-spectral-demotion (farrival)

**Question (lead).** Hypothesis (c) is now the leading account of the board deficit. In genrank's board fit,
catalogued but obscure truths rank 26–500. For the deep-ranked np truths on dev that the spectral term itself
demotes, which is it:
- (L) the truth's own spectral score is low;
- (I) the rivals' spectral scores are inflated?

If (L), does it track distance from training (nearest-train Tanimoto, a scaffold or NP class unseen in training)?
The lever follows from the answer: training data or augmentation for (L) when it tracks distance, calibration for
(I) or for (L) when it does not. genrank owns the prior-against-spectral split on the same stratum; this record
uses genrank's stratum definition and reads only the spectral side.

**Prior records.**
- `2026-11-23_farrival_far-rival-loss-anatomy`: W1's per-rival outrank rate on dev np is flat (.017 far, .016
  near). Rivals win by count (409 far against 19 near per shortlist). Of np far-rival loss, .32 is prior-led and .21
  is the combiner inverting the raw readers. .38 is the readers favouring the rival when fragments are explained
  equally, and .03 is the truth's fragments explaining better. Measured rivals outrank 4–14x more often.
- `2026-11-23_farrival_formula-adduct-misassignment`: dev np formula assignment is exact. A deep truth is not a
  formula artefact.
- `2026-11-23_gen_zero-stratum-b-c-d`: (c) the board fit puts part of z at catalogued but obscure truths at
  26–500. H1's RR loss share at 26–500 is .361.
- `2026-11-24_kaggle_d1-rows-lowlit-np-board-probe`: `rows_lowlit_np` mask (in PubChem, `pc_literature` <= 10,
  COCONUT or LOTUS). Dev credit np .008, pub .227.
- `casmi.eval.coverage`: `nn_lib` is the truth's Morgan Tanimoto to its nearest training-library structure. Dev np
  median .80, while a COCONUT/LOTUS structure without spectra is .52, so dev np is closer to training than a
  hidden NP truth probably is.

**Definitions (fixed before reads).**
- *Spectral score* of a row: the sum of W1's TreeSHAP contributions over the spectral families (inverse, forward,
  analogs, library; the map in `read.py`), in the member world. The same is done with the raw reader features
  (`inv_mean`, `joint_mean`, `fwd_explained`, `fwd_ll`, `ana_wmean`, `lib_sim_max`) as the combiner-free reading.
- *Spectrally demoted*: the truth's spectral score is below the median spectral score of the rivals ranked above
  it. genrank's split decides which deep truths count as prior-led; this read keeps the spectral side.
- *Low truth (L)*: the truth's spectral score against the reference of spectral scores of np truths that W1 ranks
  1–5. Inflated rivals (I): the above-truth rivals' spectral scores against the reference of rank 2–25 rivals in
  those same well-ranked queries. A query's spectral margin splits as
  margin = (rival median - reference rival median) - (truth - reference truth median), into its I and L parts.
- *Training distance*: `nn_lib` for the truth. The same `library_coverage` is computed for the rivals above it.
  Murcko generic scaffold is seen or unseen among training-library structures. An NP class (if an annotation is
  available locally) is seen or unseen.

**Predictions (before any stratum read).**
1. Stratum: dev np truths at W1 rank 26–500 are 15–35 of 250 queries (.06–.14) and carry .15–.30 of np RR loss.
   With the member world alone, the count is at the low end.
2. Of those, the spectral term demotes .4–.6 (prior the rest), consistent with the far-rival prior-led .32 share.
3. L carries .5–.7 of the spectral margin on the demoted truths, I .3–.5. The truth reads worse than truths that
   rank well (a "hard spectrum" effect). Rivals above it are ordinary rivals that win by count.
4. Within L, the truth's spectral score against `nn_lib`: Spearman .2–.35 across all np truths. Deep-demoted
   truths have lower `nn_lib` (median gap .05–.10). An unseen generic scaffold raises the low-score rate 1.3–2x.
   Distance explains under half of L. The rest is spectrum quality (few peaks, low CE coverage).
5. Rivals above the truth have higher training coverage than the truth: median `library_coverage` gap +.05 or more.
   This is the mechanism through which I appears, since readers are kinder to structures near training.
6. Lever: mixed. The larger share is calibration (a novelty-aware adjustment that discounts reader confidence on
   near-training rivals, or reader scores standardised by coverage). Training-data change is the smaller part.
   Expected dev np gain from either is under .01 RR because the stratum is small on dev. The case rests on the
   hidden NP truths' lower coverage (.52 against .80).

**Cost.** CPU only. W1 SHAP for the stratum's queries (about 30 queries x 500 rows) plus the reference queries
(about 150 x 25 rows) is about 25k rows x 142 features. `pred_contrib` over 5 folds is predicted at under 1.5 GB,
declared 2 GB, 4 threads. Library coverage for about 15k rival structures against the training library: the
fingerprint matrix is about 1M x 2048 bits (256 MB), predicted under 1.5 GB, declared 2 GB.

**Outcome (before any spectral read).** The stratum agreed with genrank is empty on dev np:

| pool | lowlit_np truths | of them at 26-500 | all truths at 26-500 |
|---|---|---|---|
| np | 2 (both rank 1) | 0 | 7 (6 C3 catalogue-absent, 1 C2 with pc_literature 509) |
| pub | 458 (RR .744 at .510) | 21 | 62 |

My W1 member-world rank puts 16 np and 96 pub truths past 25. The served weight-2 rank puts 7 and 62 there, with all 7
np and 53 pub shared. The lead judged that 21 pub queries cannot settle the spectral question and redirected to a
held-out lowlit-NP panel. No spectral SHAP was computed: the build jobs were cancelled when the host's queue was
unreachable and then on the redirect. The scripts stay in the scratch dir (`build_np.py`, `cover.py`, `analyse.py`,
`qids.json`) for a rerun on the panel.

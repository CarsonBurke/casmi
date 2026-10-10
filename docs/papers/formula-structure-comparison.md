# Formula vs structure prediction comparison: Comparative Analysis of Formula and Structure Prediction from Tandem Mass Spectra

| | |
|---|---|
| Authors, venue, year | Xujun Che, Xiuxia Du, Depeng Xu (UNC Charlotte); arXiv preprint v1 2026-01-02 (q-bio.QM), no venue stated |
| Links | arXiv https://arxiv.org/abs/2601.00941 ; no code link |
| Full text | [full/formula-structure-comparison.md](full/formula-structure-comparison.md) |
| Task | benchmark / comparative evaluation (formula prediction: SIRIUS, MIST-CF; structure generation: MSNovelist, DiffMS) |
| Input → output | MS/MS spectrum (+ adduct) → ranked formulas → ranked de novo structures |

## Claim in one paragraph

The paper evaluates a two-stage pipeline: formula prediction with SIRIUS or MIST-CF, then structure generation with DiffMS or MSNovelist. It uses NIST23 and MoNA (positive mode, 6 adducts, elements CHNOPSF), with a random spectrum-level split and results stratified by adduct. Its main claims are as follows. In-domain retraining is decisive: the DiffMS released NPLIB1 checkpoint gets about 8% top-5 accuracy, and retrained DiffMS gets about 66% (Table 5). Feeding DiffMS MIST-CF's top-5 predicted formulas instead of the true formula costs only 0.2-0.4 points (Table 5). Rare adducts ([M+H-2H2O]+, [M-H+2Na]+) are where things break.

## Method

- Formula prediction (Sec. 2.2):
  - SIRIUS, MS/MS-only scoring with no MS1 isotope pattern and no training.
  - MIST-CF, either "pretrained" (an NPLIB1-trained model "with adjustments to focus on our six adduct types") or retrained from scratch on the NIST or MoNA train split.
- Structure generation:
  - MSNovelist from SIRIUS: fingerprint plus LSTM. Its RNN was trained on 1,232,184 structures from HMDB, COCONUT and DSSTox. Not retrained.
  - DiffMS "pretrained" (the authors' released NPLIB1 model).
  - DiffMS "retrained": decoder initialised from the pretrained decoder weights and trained on NIST or MoNA. The paper does not say whether the encoder was retrained.
- DiffMS settings:
  - Oracle: true formula, 100 samples per spectrum.
  - Pipeline (MIST-CF): the top-5 MIST-CF formulas, 20 samples each (up to 100 total), with the final candidates ranked by generation frequency. The paper does not state how Oracle candidates are ranked; presumably also frequency.
  - Which MIST-CF model (pretrained or retrained) feeds the pipeline is not stated explicitly. Sec. 3.2 compares against "MIST-CF retrained Top-5 accuracy on NIST is 0.503", which implies the retrained one.
- Metrics (Sec. 2.3): top-K accuracy by InChIKey-14 match (stereo ignored, like ours) and maximum Tanimoto within the top-K. The Tanimoto fingerprint type is not stated. All structure results are top-5.

## Data

- **NIST23 MS/MS (forbidden for us)**, after filtering: positive, HCD, charge 1, elements HCNOPSF, 6 adducts, and at most 3 spectra per molecule-adduct pair (median CEs). This gives 86,435 spectra, 19,511 molecules and 9,630 formulas (Table 1).
- MoNA LC-MS/MS positive, same element and adduct filters: 76,196 spectra, 11,894 molecules, 6,244 formulas (Table 1).
- Split: **random**, apparently at spectrum level with no molecule grouping stated. The test sets are capped per adduct (100, or fewer for rare adducts): NIST test 521 spectra, MoNA test 317 spectra (Table 2). For MoNA the rare adducts have 11, 3 and 3 test spectra.
- MSNovelist's generator was trained on data including **HMDB (forbidden)**. The MIST-CF and DiffMS "pretrained" models are NPLIB1-trained (allowed in principle).
- Augmentation experiment (Sec. 3.3): NIST spectra of rare adducts were added to MoNA training. Text only; no table of numbers.

## Results

All numbers are top-K "accuracy" fractions on the random-split test sets above. No error bars are given.

Table 3, formula prediction (overall):

| Method | NIST top-1 | NIST top-5 | NIST top-10 | MoNA top-1 | MoNA top-5 | MoNA top-10 |
|---|---|---|---|---|---|---|
| SIRIUS (MS/MS only) | 0.284 | 0.758 | 0.825 | 0.193 | 0.435 | 0.500 |
| MIST-CF (pretrained, NPLIB1) | 0.296 | 0.685 | 0.727 | 0.402 | 0.655 | 0.744 |
| MIST-CF (retrained) | 0.378 | 0.503 | 0.622 | 0.744 | 0.892 | 0.915 |

Table 4, top-5 formula accuracy by adduct:

| Adduct | NIST SIRIUS | NIST MIST-CF pre | NIST MIST-CF re | MoNA SIRIUS | MoNA MIST-CF pre | MoNA MIST-CF re |
|---|---|---|---|---|---|---|
| [M+H]+ | 0.940 | 0.970 | 0.990 | 0.730 | 0.869 | 0.869 |
| [M+Na]+ | 0.750 | 0.840 | 0.950 | 0.520 | 0.780 | 0.930 |
| [M+K]+ | 0.667 | 0.233 | 0.800 | 0.160 | 0.310 | 0.990 |
| [M+H-H2O]+ | 0.950 | 0.850 | 0.160 | 0.727 | 0.909 | 0.364 |
| [M+H-2H2O]+ | 0.950 | 0.840 | 0.150 | 1.000 | 0.667 | 0.000 |
| [M-H+2Na]+ | 0.176 | 0.000 | 0.143 | 0.000 | 0.000 | 0.000 |

Table 5, structure prediction, top-5 metrics. Oracle means the true formula with 100 samples; MIST-CF means MIST-CF top-5 formulas with 20 samples each, ranked by frequency:

| Method | NIST acc | NIST Tanimoto | MoNA acc | MoNA Tanimoto |
|---|---|---|---|---|
| MSNovelist (SIRIUS, pretrained) | 0.447 | 0.619 | 0.249 | 0.405 |
| DiffMS (pretrained, Oracle) | 0.077 | 0.310 | 0.088 | 0.298 |
| DiffMS (pretrained, MIST-CF) | 0.052 | 0.282 | 0.066 | 0.272 |
| DiffMS (retrained, Oracle) | 0.664 | 0.818 | 0.634 | 0.812 |
| DiffMS (retrained, MIST-CF) | 0.662 | 0.817 | 0.630 | 0.818 |

Table 6, top-5 structure accuracy by adduct. Oracle = true formula; Pipeline = MIST-CF formulas. The column definitions come from the PDF footnotes:

| Dataset | Adduct | MSNovelist | DiffMS pre Oracle | DiffMS pre Pipeline | DiffMS re Oracle | DiffMS re Pipeline |
|---|---|---|---|---|---|---|
| NIST | [M+H]+ | 0.800 | 0.170 | 0.170 | 0.730 | 0.760 |
| NIST | [M+Na]+ | 0.410 | 0.050 | 0.040 | 0.530 | 0.540 |
| NIST | [M+K]+ | 0.300 | 0.067 | 0.033 | 0.667 | 0.667 |
| NIST | [M+H-H2O]+ | 0.550 | 0.040 | 0.010 | 0.750 | 0.720 |
| NIST | [M+H-2H2O]+ | 0.320 | 0.010 | 0.000 | 0.560 | 0.570 |
| NIST | [M-H+2Na]+ | 0.176 | 0.132 | 0.055 | 0.758 | 0.725 |
| MoNA | [M+H]+ | 0.470 | 0.270 | 0.202 | 0.680 | 0.677 |
| MoNA | [M+Na]+ | 0.150 | 0.010 | 0.020 | 0.620 | 0.620 |
| MoNA | [M+K]+ | 0.090 | 0.000 | 0.000 | 0.610 | 0.600 |
| MoNA | [M+H-H2O]+ | 0.455 | 0.000 | 0.000 | 0.818 | 0.818 |
| MoNA | [M+H-2H2O]+ | 1.000 | 0.000 | 0.000 | 0.333 | 0.333 |
| MoNA | [M-H+2Na]+ | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Figure 1 (figure-only) shows Tanimoto robustness to wrong formulas and a failure decomposition. One quoted value: 66.7% isomer-discrimination accuracy for C20H32O3.

## Limitations and caveats

- **The random spectrum-level split almost certainly leaks.** Up to 3 spectra per molecule-adduct pair, and the same molecule under different adducts, can fall into both train and test, so retrained DiffMS's 0.66 top-5 largely measures recall of training molecules. DiffMS's own structure-disjoint results with the true formula are far lower (see diffms.md). Do not read 0.66 as a de novo rate for unseen molecules. The pretrained-vs-retrained gap (0.077 vs 0.664) is more consistent with memorisation than with "domain adaptation".
- **Internal inconsistency in the oracle-vs-pipeline story.** DiffMS's decoder generates exactly the input formula, so pipeline accuracy should not exceed the rate at which the true formula is in MIST-CF's top-5. Yet NIST pipeline structure accuracy is 0.662 against retrained MIST-CF top-5 formula accuracy of 0.503 (Tables 3, 5). For [M+H-H2O]+ on NIST it is 0.720 against 0.160 (Tables 4, 6), and pipeline sometimes beats oracle (NIST [M+H]+ 0.760 vs 0.730). Possible explanations:
  - The formula being scored for adducts like [M+H-H2O]+ differs (precursor-ion vs neutral formula).
  - A different MIST-CF model feeds the pipeline.
  - Bookkeeping errors.
  The headline "formula errors propagate modestly" is therefore not established by these numbers.
- The test sets are tiny (521 and 317 spectra; 3-11 spectra for rare MoNA adducts), and there are no confidence intervals. MSNovelist is used off the shelf with HMDB-containing training and SIRIUS's own fingerprint model; its training overlap with the NIST/MoNA test molecules is unknown.
- SIRIUS was run without MS1 isotope information, which understates it relative to normal use.

## Relevance to CASMI

- Formula: our formula inference is already 98-100% top-1, better than every formula number here, so the paper's formula findings mainly confirm that formula is not our bottleneck. For DiffMS-style generators, the oracle-formula condition is the relevant one for us.
- Adduct effect: per-adduct differences matter if CASMI queries include non-[M+H]+ adducts. The paper's evidence that rare and water-loss adducts are hard for learned formula and structure models is weak because of the tiny test sets and the inconsistency above.
- Usable predictions:
  - Released NPLIB1-trained DiffMS gets very low exact-match even with oracle formula on out-of-domain library data: 0.077 top-5 on NIST and 0.088 on MoNA (Table 5). Expect the same order of magnitude for us from off-the-shelf DiffMS.
  - Retraining "in domain" helps a lot when test molecules are near or identical to training molecules. That is the analog/scaffold situation our retrieval already exploits, so retrieval or seeded analog generation should capture most of that value.
- Data: nothing here is adoptable. The NIST23-trained models and the HMDB-trained MSNovelist are forbidden for us, and no code or checkpoints are released.
- Frequency ranking over 100 DiffMS samples is the ranking used here. Our reranker (forward/inverse spectrum scoring) should beat frequency.

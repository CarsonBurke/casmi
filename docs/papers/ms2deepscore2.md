# MS2DeepScore 2.0: Cross ionization mode chemical similarity prediction between tandem mass spectra in metabolomics

| | |
|---|---|
| Authors, venue, year | Niek F. de Jonge, Elena Chekmeneva, Robin Schmid, David Joas, Lem-Joe Truong, Justin J. J. van der Hooft, Florian Huber (Wageningen; Imperial; IOCB Prague / mzio; HS Düsseldorf). Nature Communications 17, 2483 (2026); received 2025-02-14, accepted 2026-01-26. Preprint bioRxiv 10.1101/2024.03.25.586580 (first posted Mar 2024) |
| Links | [DOI 10.1038/s41467-026-69083-y](https://doi.org/10.1038/s41467-026-69083-y) (open access, CC BY 4.0); PMC12992594; code https://github.com/matchms/MS2DeepScore (v2.5.3, Zenodo 18255344); model Zenodo 14290920; train/val/test spectra Zenodo 13934470; in mzmine ≥ 4.3.0 |
| Full text | [full/ms2deepscore2.md](full/ms2deepscore2.md) (main text plus Supplementary Information text) |
| Task | learned spectral similarity: spectrum pair → predicted structural (Tanimoto) similarity; used for molecular networking and analog search |
| Input → output | binned MS/MS spectrum + precursor m/z + ionisation mode → 500-D embedding; cosine of two embeddings ≈ Tanimoto of the two molecules |

## Claim in one paragraph

MS2DeepScore 2.0 retrains the Siamese MS2DeepScore network (Huber et al. 2021) on about 665 k public library
spectra in both polarities at once. One model then predicts Tanimoto similarity within positive mode, within
negative mode and across polarities. Spectra of the same or similar molecules acquired in positive and negative
mode, which share almost no fragments, can therefore be linked in one molecular network or UMAP.

Other changes from version 1:
- precursor m/z and ionisation mode as extra inputs
- a pair sampler balanced jointly over Tanimoto bins and molecules
- a wider single hidden layer (10,000 units) with a 500-D tanh embedding
- an "Embedding Evaluator" CNN that predicts per-spectrum error and flags unreliable spectra
- mzmine integration

The main quantitative evidence is per-Tanimoto-bin MSE on an InChIKey-held-out test set of 32,052 spectra. It is
shown mostly as violin plots and curves, without tabulated numbers. A naive top-1 cross-polarity analog search
gives "no added benefit" (Discussion; Supplementary Note 10).

## Method

**Input encoding** (Methods "Binning spectra", "Metadata as input").
- Fragments are binned at 0.1 Da over 10 ≤ m/z < 1000, giving 9,900 bins (Supp. Fig. 2 says "10000 bins").
  All bins are used, including bins empty in training.
- Intensity: square root of the peak intensity. Fig. 1 says input after "applying square root transformation".
- There is no peak cap; the input is the full binned vector. Smaller bins than 0.1 Da did not help (Supp. Fig. 6).
- Metadata are concatenated to the input vector:
  - numeric values (precursor m/z, collision energy) are rescaled to be near 1
  - categorical values (ionisation mode, instrument type, adduct) are one-hot encoded
  - the released model uses precursor m/z and ionisation mode only

**Network** (Methods "Model settings", Fig. 1).
- A Siamese MLP. Its input is the binned vector plus metadata, followed by one dense layer of 10,000 units, then
  the 500-D embedding.
- Final activation is tanh (was ReLU). Dropout and batch norm are removed.
- Selected by hyperparameter search on validation MSE (Supp. Note 1, Figs. 2–4): 1–3 layers of various widths;
  embedding size 50–2000 makes little difference above about 100.
- MS2DeepScore 1.0 used two layers of 500 units and a 200-D embedding.
- Data augmentation (exact values): peak removal max 0.2 (was 0.3), intensity augmentation 0.2 (was 0.4), noise
  intensity 0.02 (was 0.01).
- PyTorch; trained in 11.2 h on one A40.

**Target and loss.**
- Target is Tanimoto on RDKit Daylight-like 4,096-bit fingerprints of the 2D structure (v1 used 2,048 bits; Supp.
  Fig. 7 shows the bit count changes the MSE, so v1 figures are not comparable).
- Prediction: s_hat(a, b) = cos(e_a, e_b), where e = f(spectrum, metadata).
- Loss: MSE(s_hat, Tanimoto(mol_a, mol_b)) on sampled pairs. There is no margin or temperature.
- Two spectra are the same molecule iff their 14-character InChIKey prefix matches.

**Pair sampling** (Methods; Supp. Note 2).
- Molecule pairs are pre-selected per Tanimoto bin (10 equal bins on [0, 1]) so every bin contributes the same
  number of pairs.
- Within a bin, the least-sampled molecule is taken first, then its least-sampled partner.
- Pairs may be resampled. A per-molecule cap (for example 110 against a mean of 100) keeps molecule frequency
  within 15 %.
- Each loop draws fresh random spectra for each molecule pair.
- More than 100 samples per molecule did not help (Supp. Fig. 13b).
- Polarity pairs were not balanced: there are 519,580 positive vs 145,594 negative spectra. Few high-Tanimoto
  cross-polarity pairs are seen in training, which the authors offer as the reason for almost no cross-polarity
  predictions above 0.9.

**Embedding Evaluator** (Methods; Fig. 4).
- An InceptionTime 1-D CNN reads a spectrum's embedding and predicts that spectrum's MSE.
- The target MSE is computed over predictions against 999 random other training spectra.
- It replaces Monte-Carlo dropout from v1. The authors note that low-quality and out-of-distribution spectra
  received near-identical embeddings and therefore spurious high similarities.

## Data

- **Training/validation/test:** GNPS library, MassBank EU, MoNA, and MSnLib MS2 spectra (pre-release, MSn and
  merged spectra filtered), cleaned with the matchms pipeline.
  - Positive mode: 519,580 spectra, 36,638 unique 2D InChIKeys.
  - Negative mode: 145,594 spectra, 18,480 InChIKeys.
- **Split:** per polarity, 1/20 of unique InChIKeys go to validation and 1/20 to test, with all their spectra
  removed from training. The pos and neg held-out InChIKey sets are drawn independently.
  - So a test molecule in one polarity may be a training molecule in the other polarity. This matters for
    cross-polarity claims; the authors chose it to avoid biasing validation.
  - It is an InChIKey-disjoint split, not scaffold or MCES; near analogs of test molecules are in training.
  - Test set: 32,052 spectra (24,911 pos + 7,142 neg per Supp. Note 5).
- **NIST:** none stated. GNPS, MassBank, MoNA and MSnLib are allowed for us. Whether the "GNPS library" export
  includes the GNPS-NIST14-MATCHES subset is not stated; that subset is allowed for us anyway.
- **Instruments:** public-library mix: Orbitrap, QTOF, ion trap and others. No per-instrument breakdown.
  - Case studies: urine on Waters Xevo G2(-S) Q-TOF; SRM 1950 lipids on a Xevo G3 QTof; Rumex sanguineus on
    a Q-Exactive Focus Orbitrap.

## Results

Most results are figures. Numbers below are tabulated in the paper or read off plots and marked "approx".

**Metadata ablation** (Supp. Fig. 5; validation MSE averaged over 10 Tanimoto bins vs epoch). This run uses a
single 2,000-unit layer and a 500-D embedding, not the final 10,000-unit model. Approximate end-of-training values
read from the plot:

| Metadata input | approx. validation MSE |
|---|---|
| none | 0.041 |
| ionmode | 0.040 |
| precursor_mz | 0.039 |
| ionmode + precursor_mz | 0.037 |
| ionmode + precursor_mz + source_instrument (one-hot) | 0.037 (overlaps the line without instrument) |
| adduct + ionmode + precursor_mz | 0.035 |

- Text: "adding precursor m/z, ionization mode, and adduct type as input for the model notably improved the
  performance, while one-hot encoding of the instrument type did not."
- Adduct was left out of the released model because adduct annotations are unreliable in practice.
- Each configuration is one run, with no intervals; the differences are a few thousandths of MSE.

**Comparison to MS2DeepScore 0.2.0** (v1 architecture retrained on the same data, one model per polarity;
Supp. Note 3, Fig. 15, approx MSE per Tanimoto bin):

| Comparison | Bin | v2 MSE | v1 MSE |
|---|---|---|---|
| pos-pos | lowest (0–0.1) | ~0.041 | ~0.068 |
| pos-pos | 0.4–0.6 | ~0.022 | ~0.022 |
| pos-pos | 0.9–1.0 | ~0.077 | ~0.107 |
| neg-neg | 0.9–1.0 | ~0.056 | ~0.087 |

- In neg-neg, v2 is worse in the 0.1–0.3 bins.
- In both versions the error is largest in the 0.9–1.0 bin, i.e. at near-identical structures.

**Single vs dual polarity** (Supp. Note 4, Figs. 16–18):
- Within-positive performance is comparable.
- A negative-only model has lower loss in low Tanimoto bins but higher loss in the 0.9–1.0 bin than the dual
  model.
- Single-polarity models predict cross-polarity similarity better than random (Supp. Fig. 19–20 captions).

**Calibration of predictions** (Fig. 2; violin plots of predicted vs true Tanimoto per bin, test set, averaged per
molecule pair):
- The medians track the diagonal but are compressed. In the 0.9–1.0 bin the pos-pos median is about 0.8.
- The spread is wide (1st–99th percentile covers most of [0, 1] in the middle bins).
- Cross-polarity predictions rarely exceed 0.9.

**Analog search** (Supp. Note 10, Supplementary Table 2).
- Protocol: for each test query, the "best possible analogue" is the test-set spectrum with the highest true
  Tanimoto, excluding exact matches (same InChIKey), searched across both polarities.
- MS2DeepScore ranks all test spectra; the metric is the percentage of queries whose best analogue is ranked
  top-k, weighted so each InChIKey counts equally.

| Query mode | Library mode | Best analogue top-1 | top-3 | top-10 |
|---|---|---|---|---|
| Negative | Negative | 1.1 % | 4.0 % | 8.4 % |
| Negative | Neg + pos | 1.1 % | 3.9 % | 9.6 % |
| Negative | Positive | 2.0 % | 3.4 % | 6.0 % |
| Positive | Positive | 3.9 % | 8.0 % | 12.9 % |
| Positive | Pos + neg | 3.9 % | 8.3 % | 13.4 % |
| Positive | Negative | 1.2 % | 1.8 % | 3.2 % |

- Supp. Figs. 28–31 show the error (predicted − true Tanimoto) of top-1 and top-10 hits, with and without a
  0.85 threshold. Without a threshold there are many false positives.
- The authors recommend MS2Query-style reranking for real analog search.
- This is a hard, strict metric (the single best analogue among the whole test set). The low numbers say that
  MS2DeepScore's ranking among close analogs is weak, not that it fails to find good analogs.

**Comparison to modified cosine** (Supp. Note 5, Figs. 19–20): one spectrum per molecule (1,830 pos, 924 neg),
top-100 peaks. Violin plots only. Modified cosine is often 0 for highly similar molecules; in percentile terms
MS2DeepScore correlates better with Tanimoto.

**Embedding Evaluator** (Fig. 4): predicted MSE correlates with true MSE. Removing the spectra with the highest
predicted MSE (keeping 80/60/40/20 %) lowers per-bin MSE. Higher predicted error goes with few fragments and
small precursors (Supp. Fig. 21). Adducts [M+Na]+ and [M+K]+ have higher error (Supp. Fig. 23).

**Answers to the brief:**
- (a) No pretraining: purely supervised on about 665 k labelled public library spectra. No NIST stated.
- (b) No tokenisation: a fixed 0.1-Da bin vector, sqrt intensity, no peak cap, precursor m/z as a scalar input.
- (c) Metadata enter as concatenated input features. Measured: instrument-type one-hot gives no gain;
  ionisation mode and precursor m/z help; adduct helps. There is no cross-instrument transfer experiment.
- (d) No comparison to DreaMS, MIST, spectral entropy or other learned similarities. Baselines are v1 retrained
  and modified cosine. Analog search is measured as best-possible-analogue rank in the held-out set
  (Supplementary Table 2).
- (e) No scaling study beyond layer width / embedding size sweeps: wider single layers help up to 10,000 units;
  embedding size does not matter above about 100 (Supp. Figs. 2–4).

## Limitations and caveats

- **Evaluation proxy.** Per-bin MSE against Daylight Tanimoto is the main metric. It rewards calibration over the
  whole similarity range, most of which is irrelevant to identification. The bin where identification lives
  (0.9–1.0) has the highest error.
- **Hyperparameters on validation.** Hyperparameters and metadata choices were picked on the validation set; the
  test set was used only for final benchmarks (stated). There are no seeds or intervals, and the ablations are
  single training curves.
- **Instrument one-hot null is weak evidence.**
  - The variable is the library's free-text instrument field, which is noisy and heterogeneous.
  - The network is a single dense layer over a bin vector, which can hardly express instrument-specific
    intensity rescaling.
  - The target (Tanimoto between molecules) is by construction instrument-invariant, so the network is not asked
    to model instrument effects.
  - This is evidence that instrument conditioning does not help a structure-similarity embedding. It is not
    evidence that it would not help a forward intensity model.
- **Split leakage across polarities.** Pos and neg splits are drawn independently, so cross-polarity test pairs
  can involve molecules seen in training in the other polarity.
- **No external benchmark.** No MassSpecGym, no DreaMS comparison, and the case studies are qualitative.

## Relevance to CASMI

- **Our analog channel resembles MS2DeepScore.** If our "spectral analogs" scorer uses a learned spectrum
  similarity, MS2DeepScore 2 is the open baseline for it. It is trained on allowed data with code and weights
  available. Its own numbers say it ranks the best analogue top-1 only 3.9 % of the time (positive mode;
  Supplementary Table 2). Its Tanimoto regression is least accurate at 0.9–1.0, exactly where our candidates
  live (75 % of rivals are generated near-isomers).
- **Inference for us (extrapolation):** a spectrum-spectrum Tanimoto regressor is the wrong objective for
  separating near-isomers. A ranking loss over hard same-formula rivals is the right one; our measured fact is
  that no scorer is trained against serving rivals.
- **Adoptable pieces.**
  - **Balanced pair sampling** over target-similarity bins with per-molecule caps. If we train a pairwise or
    listwise scorer whose rivals come from DB windows and generated near-isomers, sample rivals stratified by
    Tanimoto to the truth, with per-molecule caps. Otherwise easy far rivals dominate and the hard near rivals
    the server meets are under-weighted.
  - **Per-spectrum reliability head.** Predicting a spectrum's own expected error from its embedding is a cheap
    confidence feature. For a ranker it could gate how much the spectrum-driven scores are trusted vs the
    structural prior, given that near-isomers are often spectrally inseparable.
- **Metadata finding.** Precursor m/z and polarity help; the instrument one-hot does not. This matches what one
  expects when the target is instrument-invariant. For our forward model, whose target is intensity, the
  question of instrument conditioning (timsTOF vs Orbitrap training data) stays open, and this paper does not
  answer it.
- **What we could do better.** Our inverse/joint models already condition on formula and score candidate
  structures directly, a strictly more informative setup than spectrum-to-spectrum Tanimoto. MS2DeepScore is a
  baseline to beat, not a component to adopt, except as an analog-retrieval prefilter.

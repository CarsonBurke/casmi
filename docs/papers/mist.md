# MIST: Annotating metabolite mass spectra with domain-inspired chemical formula transformers

| | |
|---|---|
| Authors, venue, year | Goldman, Wohlwend, Stražar, Haroush, Xavier, Coley; Nature Machine Intelligence 5, 965–979 (2023); preprint bioRxiv 2022.12.30.522318 (v1, 2022-12-31) |
| Links | DOI [10.1038/s42256-023-00708-3](https://doi.org/10.1038/s42256-023-00708-3) / [bioRxiv](https://www.biorxiv.org/content/10.1101/2022.12.30.522318v1) / code [samgoldman97/mist](https://github.com/samgoldman97/mist) / [NMI SI PDF](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs42256-023-00708-3/MediaObjects/42256_2023_708_MOESM1_ESM.pdf) |
| Full text | [full/mist.md](full/mist.md) (bioRxiv v1 main text and methods, plus published NMI abstract, Data availability and Supplementary Information) |
| Task | inverse retrieval (fingerprint prediction, then contrastive retrieval) |
| Input → output | MS/MS spectrum + known precursor formula (from SIRIUS) → fingerprint (5,496-bit CSI or 4,096-bit Morgan), spectrum embedding, ranked formula-matched PubChem isomers |

Source caveat: the NMI article is paywalled. Main-text numbers here come from bioRxiv v1. Table numbers
come from the published NMI SI, whose numbering differs from bioRxiv's (bioRxiv "Tab. S2" is NMI Table
S4, and "Tab. S4" is NMI S8). Where both report a number they agree (e.g. 37.39% top-1, 30.7% / 75.7%
top-1/top-20). Text that exists only in the published version may be missing.

## Claim in one paragraph

MIST does not bin the spectrum. It first assigns each peak a subformula of the known precursor formula
using SIRIUS. Each spectrum becomes a set of formula vectors with intensities, and a set transformer
encodes it. Attention is biased by embeddings of the pairwise formula differences, which are neutral
losses. The precursor token becomes the spectrum representation. From it, MIST predicts a fingerprint
through progressive "unfolding" layers, with three extras: a MAGMa-labelled substructure-fingerprint
auxiliary loss, forward-model-simulated spectra for augmentation, and peak-dropout and intensity noise.
A contrastive fine-tune then embeds spectra and candidate fingerprints into a shared space. It trains
against Tanimoto-similar PubChem isomer decoys. In proprietary NIST20-containing data with CSI:FingerID
fingerprints, a 5-model MIST ensemble predicts fingerprints better than CSI:FingerID: cosine 0.8892 vs
0.8759, and higher cosine on 11,994 of 18,700 test spectra. Retrieval against PubChem formula isomers is
37.39% top-1 vs 43.00% for CSI:FingerID with Bayes scoring. MIST is ahead at top-20 and beyond (88.20%
vs 87.23%). On the public CANOPUS/NPLIB1 subset, combining contrastive and fingerprint distances gives
30.7% top-1 and 75.7% top-20.

## Method

- **Peak formula labels** (Methods "Chemical formula inputs"). The precursor formula must already be
  known and the adduct removed (SIRIUS/ZODIAC). SIRIUS assigns each fragment a subformula of the
  precursor formula. Peaks that cannot be assigned are dropped. Only the top 60 most intense peaks are
  kept for labelling.
- **Formula embedder.** Each formula is a vector of element counts over C, N, P, O, S, Si, I, H, Cl, F,
  Br, B, Se, Fe, Co and As. Each count is normalized by that element's dataset maximum. A shallow MLP is
  shared across all peaks and the precursor "root". The relative intensity (max 1) is concatenated.
- **Set transformer.** There are no positional encodings, so the encoder is permutation-equivariant.
  "Pairwise attention" computes an all-by-all formula difference between peaks. A difference is kept
  only when one formula is a superset of the other, i.e. a neutral loss. It is embedded with the same
  FormulaEmbedder and added into the attention scores (featurized attention, with learned biases b1 and
  b2). The equations are images in the bioRxiv source and were not transcribed.
- **Pooling.** The output is read from the precursor-formula token. The authors "empirically find that
  using the hidden representation at the precursor mass formula, rather than mean pooling over all
  peaks, greatly improves performance" (Methods "Pooling").
- **Fingerprint head ("unfolding").** The model predicts folded, lower-resolution fingerprints first.
  The targets are made by halving with OR of bit k and bit k+K. Each step is then expanded and gated up
  to full resolution, with a loss at every level (weight λ_unfold). The main loss is cosine similarity
  to the true fingerprint, not BCE.
- **MAGMa auxiliary loss.** MAGMa assigns substructures to peaks, with ±H tolerance per removed atom.
  Each labelled peak's final state predicts a 512-bit Morgan fingerprint of its substructure, trained
  with a clipped cosine loss (weight λ_magma = 8 for CSI fingerprints and 4 for Morgan; Tables S11/S12).
- **Forward augmentation.** A separate model maps a fingerprint to a binned spectrum: 15,000 bins of 0.1
  over m/z 0–1500. It has forward-peak and neutral-loss ("reverse") heads joined by a gate, uses
  unfolding, and is trained with intensity-weighted BCE. Each predicted spectrum is relabelled to at
  most 50 subformulae, with a peak threshold of 0.2. The model simulates spectra for 300,000 sampled
  "biomolecules", with test and validation molecules excluded. The authors note that including those
  molecules "had a surprisingly strong effect in biasing our model toward the true predictions at test
  time". Real spectra make up a fraction f_real of each epoch: 0.6 (CSI) or 0.1 (Morgan) in fingerprint
  training, and 0.2 in contrastive training.
- **Noising** (SI S1.7, Alg. S1). With p = 0.5 a spectrum is noised. The number of removed peaks is
  drawn as Binomial(peaks, 0.5) and the number of rescaled peaks as Binomial(peaks, 0.1). Rescaling
  multiplies by s ~ N(1, 1), clipped at 0. Peaks are sampled with weight ∝ exp(I_j).
- **Contrastive fine-tune** (Methods). This starts from the fingerprint-pretrained encoder, with h_out
  as the latent. A single-layer projection maps candidate fingerprints into the same space. The loss is
  an NCE-style softmax over cosine similarity with temperature τ. The decoys are the 256 PubChem (April
  2022) isomers closest to the true molecule by Tanimoto (Morgan r2, 4,096 bits), sampled ∝ exp of
  their Tanimoto similarity with τ_s = 4. Simulated spectra take decoys from the simulated-molecule
  set. The loss is the MIST loss plus λ_c × contrastive (λ_c = 0.2).
- **Retrieval scoring.** Candidates are all PubChem isomers of the spectrum's formula, ranked by cosine
  in fingerprint space or contrastive space. The final ranking blends the two distances with λ_r = 0.3,
  "manually tuned on a single data fold". Ties take the optimistic (minimum) rank.
- **Size and compute.** On the Morgan/public benchmark MIST has 3 layers, hidden 512 and 25.6M
  parameters. The contrastive model has 27.7M (Table S12). The CSI model has 2 layers, hidden 256 and
  15.2M parameters (Table S11). Hyperparameter search used Optuna TPE with 100 trials on 3 RTX 3090s.
  Final predictions ensemble 5 models.

## Data

- **"CSI2022"** (Methods "CSI:FingerID NIST comparison") contains **NIST20**: [M+H]+ spectra from
  GNPS, MoNA and NIST20. It has 31,145 spectra and 27,797 compounds, split into 3 structure-disjoint
  folds with a 20% holdout each. The test pool across folds is 18,700 spectra. The targets are the
  CSI:FingerID 5,496-bit fingerprints. The authors note the data "are unavailable due to strict
  licensing rules around the NIST20 dataset". All head-to-head numbers against CSI:FingerID (Tables
  S3, S4, S6, Fig. S9) use this set.
- **Public "CANOPUS GNPS subset"**, later called NPLIB1: [M+H]+ spectra from GNPS and MoNA, 8,030
  spectra and 7,131 compounds. It has structure-disjoint splits, with training fractions of 0.2, 0.4,
  0.6 and 0.8 for the scaling plots. Targets are 4,096-bit Morgan fingerprints. All ablations (Tables
  S2, S5, S7, S8, S10) use this set.
- **Split leakage** (SI S1.3). Splits are by InChIKey. Test molecules' mean maximum Tanimoto similarity
  to the training set is 0.63 (private) and 0.66 (public). MassSpecGym later argued that InChIKey
  splits on this dataset leak, because near-duplicates remain below the MCES threshold of 10.
- **Augmentation molecules** (Methods "Biomolecules"): "biomolecules extracted from KEGG, KNAPSAcK,
  **HMDB**, and others", prepared by Dührkop et al. (CANOPUS). That gives 997,554 structures after a
  PubChem lookup, of which 300,000 are sampled. HMDB was forbidden when this note was written; it is allowed since
  the Oct 17 host clarification, so the set is usable if its other sources are open.
- **Retrieval libraries.** All benchmarks use PubChem (April 2022) formula isomers. The IBD case study
  retrieves from **HMDB** first and falls back to PubChem. The NMI Data availability names "HMDB 5.0"
  as a retrieval library.
- **Our usage.** Of the sources once flagged, only the CSI2022 results (NIST20, still forbidden) and the IBD case
  study and augmentation set (HMDB, allowed since Oct 17) touch them. The public NPLIB1 numbers involve no NIST, NPAtlas, NPASS or HMDB
  in training labels. They do involve the HMDB-containing biomolecule set as augmentation input.

## Results

**Fingerprint prediction on CSI2022 (NIST20-containing). NMI Table S3**, 3 structure-disjoint splits,
5,496-bit CSI fingerprint. Log likelihoods are clamped at −5. Their minus signs were lost in PDF
extraction and are restored here.

| | Tanimoto | Cosine | Log lik. (spectra) | Log lik. (bits) |
|---|---|---|---|---|
| CSI:FingerID | 0.7382 ± 0.0011 | 0.8759 ± 0.0006 | −0.0352 ± 0.0002 | −0.0352 ± 0.0008 |
| FFN (binned, MetFID-like) | 0.5108 ± 0.0012 | 0.7418 ± 0.0009 | −0.0710 ± 0.0003 | −0.0710 ± 0.0016 |
| MIST | 0.7475 ± 0.0012 | 0.8774 ± 0.0007 | −0.0345 ± 0.0002 | −0.0345 ± 0.0007 |
| MIST (5x) | 0.7629 ± 0.0012 | 0.8892 ± 0.0006 | −0.0309 ± 0.0002 | −0.0309 ± 0.0007 |

Main text (bioRxiv §"Formula transformers…"): MIST has higher cosine than CSI:FingerID on 11,994 of
18,700 test spectra. It has higher log likelihood on 64.12% of spectra and on 67.10% of fingerprint
bits. A single non-ensembled model is better on over 55% of spectra by cosine.

**Retrieval on CSI2022. NMI Table S4.** Top-k accuracy (%) when ranking all PubChem (April 2022)
isomers of the true formula, averaged over 3 splits. The CSI:FingerID rankings were supplied by its
authors on a matching PubChem snapshot.

| | Top 1 | Top 5 | Top 10 | Top 20 | Top 50 | Top 100 | Top 200 |
|---|---|---|---|---|---|---|---|
| CSI:FingerID + Cosine | 38.24 | 68.88 | 77.07 | 83.20 | 89.12 | 92.23 | 94.76 |
| CSI:FingerID + Bayes | 43.00 | 74.77 | 82.15 | 87.23 | 91.70 | 94.13 | 96.00 |
| MIST + Cosine | 29.72 | 59.56 | 69.26 | 73.60 | 84.10 | 88.13 | 91.84 |
| MIST + Contrastive | 34.45 | 69.28 | 79.04 | 85.75 | 91.63 | 94.56 | 96.49 |
| MIST (5x) + Cosine | 31.70 | 62.85 | 72.33 | 79.05 | 85.92 | 89.76 | 93.00 |
| MIST (5x) + Contrastive | 37.39 | 72.90 | 82.03 | 88.20 | 93.32 | 95.75 | 97.40 |

Main text: MIST ranks the true compound equal to or better than CSI:FingerID on 66% of examples, and
strictly better on 29%.

**Public CANOPUS/NPLIB1 fingerprint ablations. NMI Table S5**, Morgan 4,096 bits, merged over 3
structure-disjoint splits.

| Model | Cosine | Log lik. |
|---|---|---|
| FFN | 0.5368 ± 0.0042 | −0.0344 ± 0.0004 |
| Transformer (re-implementation of Voronov et al. sinusoidal m/z) | 0.5267 ± 0.0039 | −0.0333 ± 0.0003 |
| MIST − unfolding | 0.6796 ± 0.0035 | −0.0244 ± 0.0003 |
| MIST − simulated | 0.6880 ± 0.0038 | −0.0248 ± 0.0003 |
| MIST − MAGMa | 0.6907 ± 0.0038 | −0.0228 ± 0.0003 |
| MIST − pairwise | 0.6963 ± 0.0037 | −0.0232 ± 0.0003 |
| MIST | 0.6953 ± 0.0037 | −0.0236 ± 0.0003 |

**Public CANOPUS/NPLIB1 retrieval ablations. NMI Table S8**, top-k (%) over PubChem formula isomers.

| | Top 1 | Top 5 | Top 10 | Top 20 | Top 50 | Top 100 | Top 200 |
|---|---|---|---|---|---|---|---|
| FFN fingerprint | 17.309 | 37.121 | 45.611 | 54.634 | 63.946 | 71.329 | 77.359 |
| FFN contrastive | 20.632 | 44.996 | 54.389 | 63.536 | 75.062 | 80.558 | 86.095 |
| MIST contrastive − pretrain | 24.774 | 50.656 | 60.624 | 68.827 | 78.384 | 83.593 | 88.146 |
| MIST contrastive | 28.384 | 55.373 | 65.217 | 72.970 | 81.255 | 85.480 | 89.377 |
| MIST fingerprint | 29.368 | 55.332 | 63.536 | 72.231 | 80.476 | 85.726 | 89.418 |
| MIST contrastive + fingerprint | 30.703 | 58.120 | 68.927 | 75.709 | 84.094 | 87.916 | 92.355 |

**Other ablations (NMI SI):**

- **Pairwise neutral-loss attention.** No measurable gain on the public set (Table S5) or on CSI2022.
  Table S6 gives MIST + pairwise 0.8693 ± 0.0007 vs − pairwise 0.8688 ± 0.0008 cosine, without
  simulated data or MAGMa.
- **Unfolding vs plain heads** (Table S2, single public split, no MAGMa or simulation). Unfolding gives
  cosine 0.6818. A linear head gives 0.6701. A 3-layer FFN head gives 0.6617, despite having 15.1M
  parameters vs 3.1M.
- **Intensity encoding** (Table S7, single split). Float 0.6818, float + intensity pooling 0.6775, log
  0.6743, categorical 0.6743, zero intensity 0.6726 cosine. Intensity matters only slightly.
- **Forward simulator** (Table S10, public). Full FFN gives cosine 0.3839 and coverage 0.5815. Without
  unfolding: 0.3502 / 0.5555. Without the reverse (neutral-loss) head: 0.2583 / 0.5160.
- **Spectrum-similarity quality** (Table S9). For the top 0.1% most similar spectrum pairs, the mean
  Tanimoto of their structures is 0.324 for MIST, 0.219 for MS2DeepScore, 0.186 for Spec2Vec and 0.133
  for modified cosine. The upper bound is 0.451 and random is 0.076.
- **Data scaling.** Figs. 6c,f and S9 show fingerprint cosine and top-1% retrieval rising with
  training fraction (20–100%). These values are figure-only and not transcribed.

**Pointer, MassSpecGym** (Bushuiev et al., arXiv 2410.23326, Table 5; read from
arXiv HTML). MIST is used as a baseline that ranks by fingerprint cosine with an MCES-split test set.
With ≤256 candidates of the same mass it gets hit@1 / 5 / 20 = 14.64 / 34.87 / 59.15. In the "bonus"
setting of ≤256 candidates of the same formula it gets 9.57 / 22.11 / 41.12. Both are well above
DeepSets + Fourier features (5.24 / 12.58 / 28.21 and 6.56 / 16.46 / 33.46).

**Pointer, Reusability report** (*Nature Machine Intelligence* 6, 1296–1302, 2024; ChemRxiv
65edbbba66c1381729ae3ed3). It re-trains MIST and evaluates it on CASMI 2022. This is known only from
search-result abstracts. The full text could not be fetched (ChemRxiv 403, NMI paywall), so its
numbers are not recorded here.

## Limitations and caveats

- **Formula and annotation dependency.** MIST needs the precursor formula and SIRIUS subformula labels.
  The authors call this "highly dependent on proper chemical formula assignments". In the IBD
  re-analysis, SIRIUS re-ranked formulas at retrieval time: only 625 of 1,355 kept their formula (SI
  S1.2). Downstream conclusions changed with the library and formula source.
- **Headline numbers need a NIST20 licence.** The head-to-head results are on NIST20-containing data
  and cannot be reproduced without one. CSI:FingerID still wins top-1 retrieval (43.00 vs 37.39). The
  authors argue CSI kernels may be overfit to this retrospective data, which is untestable here.
- **Leakage.** Splits are by InChIKey, not by scaffold or MCES. Test-to-train mean max Tanimoto is about
  0.63–0.66. The authors themselves show that augmentation molecules overlapping the test set inflate
  results.
- **Tuning.** λ_r = 0.3 was hand-tuned on one fold. Several ablations use a single split with standard
  errors of about 0.006, so small differences are noise. Examples are Table S5's pairwise row (0.6963)
  vs full MIST (0.6953), and Table S7.
- **No MRR.** Retrieval is reported only as top-k over complete PubChem isomer lists, which are larger
  than CASMI candidate pools.
- **Narrow ion scope.** All benchmarks use [M+H]+ only.

## Relevance to CASMI

- **Shared design with v3_frag.** Formula-annotated peaks are MIST's core input. Our cross head's
  formula and fragment annotations implement the same idea, with per-peak subformulae within max(20
  ppm, 0.002 Da) of the known formula. MIST encodes **only** subformula vectors. Our spectrum tower uses
  raw Fourier m/z and neutral losses over 128 peaks, and annotations enter only in the cross head.
  MIST's ablations suggest the formula representation is the main gain over m/z-only encoders. On
  their 8k-spectrum set, FFN and sinusoidal-m/z transformers both sit at about 0.53 cosine vs about
  0.69 for MIST (Table S5). The authors attribute part of that gap to small data, and our 2.18M spectra
  may close much of it. Prediction: adding a subformula-vector token stream to the spectrum tower helps
  less for us than in MIST, but should not hurt. It is a cheap ablation.
- **Pairwise neutral-loss attention did not help** even at 31k spectra (Table S6). Our neutral-loss
  Fourier features are a weaker version of the same idea. This lowers the prior that richer pairwise
  loss machinery will move MRR.
- **Same-formula hard decoys.** MIST's contrastive decoys are formula isomers weighted by high Tanimoto
  (256 per spectrum, τ_s = 4). That matches CASMI's failure mode, where candidates often share the
  truth's scaffold, and is close to our 15 same-formula decoys in the cross head. Two things we could
  adopt:
  1. Sample decoys **proportional to Tanimoto similarity** to the truth rather than uniformly.
  2. Use more of them, since MIST draws from a pool of 256.
- **Fingerprint pretraining before contrastive.** Table S8 shows MIST contrastive at 28.4% top-1 with
  fingerprint pretraining vs 24.8% without. The fingerprint-cosine score also stays useful alongside
  the contrastive score (30.7% top-1 when combined). Our tower trains contrastively from scratch with
  a fingerprint *input* on the molecule side. A fingerprint-*prediction* auxiliary head on the spectrum
  tower is the analogue, and its predicted-vs-candidate cosine could be a third score combined into
  `joint`. MIST's +1.3 to 2.3 points top-1 from the blend is small but consistent across k.
- **Ensembling.** 5x ensembling added about 3 points top-1 (34.45 → 37.39, Table S4). Under the T4
  inference budget, an ensemble of 2–3 inverse checkpoints is a plausible cheap MRR gain if candidate
  scoring is not the bottleneck.
- **Augmentation.** Forward-simulated spectra help a little: 0.6880 → 0.6953 cosine (Table S5) at 8k
  spectra. At our scale the expected benefit is smaller. MIST's biomolecule set includes HMDB (allowed since
  Oct 17), so an equivalent can draw on HMDB as well as COCONUT, LOTUS and PubChem. Their leakage warning applies to us:
  simulated molecules overlapping evaluation molecules inflate scores.
- **Pooling.** MIST pools at the precursor token and finds that much better than mean pooling. Our
  spectrum tower already uses an acquisition token. Worth confirming that the embedding is read from a
  precursor/global token rather than mean-pooled.
- **What the numbers predict.** Top-1 over full PubChem isomer lists is 30–37%, and top-20 is 75–88%.
  CASMI pools are smaller but enriched for scaffold-sharing natural products. That should make top-1
  harder per candidate but leave less room at k=25. MassSpecGym's formula-bonus MIST (hit@1 9.57 on
  MCES-split data) is a better proxy for truly novel natural-product queries than the InChIKey-split
  CANOPUS numbers.

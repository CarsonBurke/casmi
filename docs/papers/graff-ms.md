# Graff-MS: Efficiently predicting high resolution mass spectra with graph neural networks

| | |
|---|---|
| Authors, venue, year | Michael Murphy, Stefanie Jegelka, Ernest Fraenkel, Tobias Kind, David Healey, Thomas Butler; ICML 2023 (arXiv 2301.11419v1, January 2023) |
| Links | arXiv 2301.11419 / code: none public (MassFormer Sec. 8.2 states GrAFF lacks a public implementation) |
| Full text | [full/graff-ms.md](full/graff-ms.md) (arXiv v1) |
| Task | forward prediction (molecule → high-resolution spectrum as a distribution over formulas) |
| Input → output | 2D molecular graph + NCE, precursor type, instrument, isotope flag → probabilities over a fixed vocabulary of 10^4 product-ion and neutral-loss formulas (x3 fragment adduct states) |

## Claim in one paragraph

GrAFF-MS treats a spectrum as a probability distribution over subformulas of the precursor and approximates
that space with a *fixed* vocabulary. The vocabulary is the top-K frequent product-ion formulas P_hat plus
precursor-specific formulas P - L_hat, built from the top frequent neutral losses L_hat. Prediction then
becomes graph classification: a GINE GNN outputs one softmax over the vocabulary. K = 10^4 (about 2% of the
formulas observed) explains 98% of ion counts in the NIST-20 training split (Sec. 6.1). It reports higher
matched cosine than CFM-ID and a 0.1-Da NEIMS on a NIST-20 test split and on CASMI-16 (CASMI-16 E[C] 0.79 vs
CFM-ID 0.75, NEIMS 0.63; Table 1), and runs far faster than CFM-ID (Sec. 6.3). **No retrieval or
candidate-ranking results are reported** in v1.

## Method

- Vocabulary (Sec. 4.2, App. A): mass-decompose all training peaks. Peaks with ambiguous formulas split their
  height uniformly. Product-ion and neutral-loss formulas are ranked by the summed peak height they explain,
  and the top K = 10 000 of either type are kept. Using both types explains more signal at a given K than
  either alone (Fig. 2).
- Loss: the peak-marginal cross entropy (Eq. 5) is
  -sum_n sum_i y_i * log sum_{f in F_hat_i} y_hat_f, where F_hat_i is the set of vocabulary formulas within
  mass tolerance of peak i. App. B derives it from a Poisson model of ion counts. This is a peak-weighted
  log-likelihood with the formula ambiguity marginalized, conceptually close to our spec_ll. It uses linear
  intensities, not sqrt, and has no noise component.
- Architecture (Sec. 4.4, App. C): GINEConv message passing with edge updates, GraphNorm, a virtual node, and
  SignNet Laplacian positional encodings (8 eigenvectors). Attention pooling plus covariate embedding feed an
  MLP decoder. L = 6 encoder layers, 2 decoder layers, d_enc 512, d_dec 1024, 44.6M parameters, 100 epochs,
  checkpoint chosen on validation loss.
- Domain corrections (Sec. 4.5, Eq. 17): each vocabulary formula gets 3 fragment-adduct states (f, f+H2O,
  f+N2). A shared isotope offset is applied for states 0/1/2. Formulas that appear as both a product ion and
  P minus a loss get a log 2 correction. The logit is
  z_k^(alpha,beta) = w_k^alpha x + w^beta x + b_k^alpha - 1[k in D(P)] log 2, followed by a softmax over
  (k, alpha, beta).
- Edge labels include bond chirality (Sec. 2.1 definition); whether the DGL-LifeSci featurizer used actually
  encodes stereo is not stated.
- No explicit hydrogen-shift states: H shifts are only covered implicitly, when the shifted formula is itself
  frequent enough to be in the vocabulary.

## Data

- Training: **NIST-20** HCD, [M+H]+ and [M-H]- only, no glycans or peptides, under 1000 Da, elements
  CHNOPSFClBrI (forbidden for us). Split 85/5/10 by InChIKey connectivity block: 306,135 training spectra
  (19,871 structures), 17,987 validation (1,167), and 4,548 test (1,637). The test set is restricted to NCE
  {20,35,50} spectra with no isotope-annotated peaks (Sec. 5.1.1).
- CASMI-16: [M+H]+ and [M-H]- spectra from Categories 2+3 (training and challenge). Structures with an
  InChIKey-connectivity match in NIST-20 are removed, leaving 156 spectra of 141 structures. Collision-energy
  stepping is simulated by averaging predictions at NCE 20/35/50 (Sec. 5.1.2).
- No NPAtlas, NPASS or HMDB use.

## Results

Table 1: mean matched cosine E[C] (matchms CosineHungarian, tolerance 0.05) and P(C > 0.7), with 95%
bootstrap CIs. This is spectrum similarity, not retrieval.

| Method | NIST-20 test E[C] | NIST-20 P(C>0.7) | CASMI-16 E[C] | CASMI-16 P(C>0.7) |
|---|---|---|---|---|
| CFM-ID (METLIN-trained weights) | .52 ± .01 | .35 ± .02 | .75 ± .05 | .70 ± .07 |
| NEIMS (retrained, 0.1-Da bins) | .60 ± .01 | .50 ± .01 | .63 ± .05 | .54 ± .08 |
| GrAFF-MS | **.70 ± .01** | **.62 ± .02** | **.79 ± .05** | **.76 ± .07** |

Other numbers:
- The vocabulary of K = 10^4 explains 98% of ion counts in the NIST-20 training split, which has 193,577
  unique product-ion formulas and 348,692 unique neutral-loss formulas (Sec. 6.1). The text says the
  vocabulary generalizes to CASMI-16; that curve is in Fig. 2 only, not transcribed.
- CFM-ID fails to assign a formula within 10 ppm to 42% of monoisotopic NIST-20 peaks (Sec. 3, footnote 1).
  This is the authors' rearrangement argument against bond-breaking.
- Runtime (Sec. 6.3): CFM-ID 4.9 s per structure vs GrAFF-MS 1.3 CPU core-seconds per spectrum; 16x faster
  above 500 Da; 2.8 ms per spectrum on one GPU at batch 512.
- Qualitative (Sec. 6.4, Fig. 4): two CASMI-16 compounds differing only in the order of one C-C bond get
  distinct, accurate predictions (C = 0.98 and 0.95). A phthalate fails (C = 0.03).

## Limitations and caveats

- No retrieval experiment, so the paper does not show that the higher cosine translates into better
  isomer ranking. The CIs on CASMI-16 (± .05) overlap between GrAFF-MS and CFM-ID.
- The CFM-ID comparison is not like-for-like: different training libraries, and CFM-ID was not retrained.
- The vocabulary is heuristic and set by training data. Rare large fragments that are neither a frequent ion
  nor P minus a frequent loss get zero probability. MassFormer (Sec. 8.2) also flags generalization risk.
- NIST-only training; the test set is filtered to NCE 20/35/50 and isotope-free spectra.
- Results are from arXiv v1; the ICML camera-ready may differ (not checked).

## Relevance to CASMI

- **Closest published analogue to our ion vocabulary.** Both models put mass on formulas, not bins, and both
  train with a peak-weighted log-likelihood that marginalizes formula ambiguity. The difference is how
  support is generated. GrAFF uses a global frequency vocabulary with *no structure-specific reachability*:
  any frequent formula or precursor-minus-loss gets a logit, whether or not the candidate can produce it.
  Ours enumerates connected substructures (≤3 cuts) and adds H shifts and water losses. This works against
  our discrimination problem in an informative way. Our ablations show truth and rival share about 70-76% of
  explained formulas, and widening reach lowers the truth-vs-isomer reach ratio. GrAFF's vocabulary removes
  structural reach altogether, so isomers differ *only* through predicted intensities. That is exactly where
  our losses concentrate (shared-peak density 38%).
- What it predicts for us: a reachability-free formula head would likely match or beat our likelihood (it
  explains rearrangements, the "42% of peaks CFM cannot annotate"). It would likely be *worse* at same-formula
  discrimination, because it discards the one structural prior that separates candidates. This is
  extrapolation; they report no ranking.
- Ideas worth taking:
  1. A **neutral-loss vocabulary term**: P minus frequent losses, as a supplement and not a replacement. It
     could be a small set of global logits added to our per-fragment ion logits, to absorb rearrangement peaks
     currently pushed into the noise gate (13% of losses). Test: same-formula top-1 and MRR@25. The risk
     follows from our own reach-ratio evidence: if the term raises likelihood equally for truth and rivals,
     ranking will not move.
  2. The fragment-adduct states (f+H2O, f+N2) and the isotope offset are cheap item slots we lack (we model H
     shifts and water *loss*, not water *addition*). Measure their weighted-mass coverage on our libraries
     before adding them.
  3. The speed results confirm that a formula-classification head is cheap on GPU (2.8 ms per spectrum).
     Our enumeration (cap 8192) is the expensive part, not the head.

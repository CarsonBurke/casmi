# Spec2Mol: An end-to-end deep learning framework for translating mass spectra to de-novo molecules

| | |
|---|---|
| Authors, venue, year | Eleni E. Litsa, Vijil Chenthamarakshan, Payel Das, Lydia E. Kavraki (Rice University; IBM Research); Communications Chemistry 6:132, 2023 (published 23 June 2023); open access CC BY 4.0. Earlier preprint: ChemRxiv 10.26434/chemrxiv-2021-6rdh6 (2021) |
| Links | DOI 10.1038/s42004-023-00932-3; PMC10290119; code https://github.com/KavrakiLab/Spec2Mol (BSD-3-Clause) |
| Full text | [full/spec2mol.md](full/spec2mol.md) (main text; Supplementary Methods and Tables S1-S4 not fetched) |
| Task | de novo generation (spectrum embedding → pretrained SMILES decoder) plus embedding-space retrieval |
| Input → output | Up to four MS/MS spectra ([M+H]+ and [M-H]-, each at 35% and 130% NCE) + molecular weight assumed known → top-20 SMILES ranked by closeness to that molecular weight |

## Claim in one paragraph

Spec2Mol pretrains a GRU SMILES autoencoder (randomized SMILES to canonical SMILES) on about 135M PubChem/ZINC-12 molecules. A 1-D CNN spectrum encoder is then trained to regress, by RMSE, onto the frozen autoencoder embedding of the true molecule. At inference the spectrum embedding is (a) sampled through the decoder ("direct") and (b) used to fetch the nearest pretraining-set embeddings, which are decoded ("indirect"). The pooled candidates are ranked by molecular-weight difference and the top 20 returned. On a 1,000-molecule NIST20 hold-out the top-20 list contains the exact structure for 7.0% of molecules and the exact formula for 39.3% (Table 1). Nearly all exact hits come from the indirect, retrieval-like branch (6.9% vs 0.8% direct; Table 2). On the 307 cases where SIRIUS/CSI:FingerID (on PubChem) misses the truth, Spec2Mol's candidates are about as similar to the truth as SIRIUS's (Table 5).

## Method

- SMILES autoencoder (Methodology "Pre-training the AE"): GRU encoder and decoder, trained to translate a randomized SMILES into its canonical form (Winter et al. style). There is no stereochemistry. The architecture details are in the supplement, which was not fetched.
- Spectrum encoder (Methodology "Training the spectra encoder"): each spectrum is a binned intensity vector normalized to max = 1; bin width is in Supplementary Methods S1.3, not fetched. The four spectra are four input channels, and a missing spectrum is an all-zero channel. Two 1-D conv layers and two fully connected layers output the latent vector. The loss is RMSE to the pretrained SMILES-encoder embedding, with the decoder frozen.
- Augmentation: a second training instance replaces each spectrum with the nearest-collision-energy spectrum of the same precursor and instrument (Data augmentation).
- Inference (Methodology "Recommending molecular structures"):
  - Direct: "pure sampling" from the decoder given the spectrum embedding, keeping valid SMILES. The number of samples is not stated in the main text.
  - Indirect: nearest neighbours of the spectrum embedding among the pretraining molecules' embeddings, decoded to SMILES. This is effectively retrieval from a 135M library.
  - Both pools are merged and ranked by |MW(candidate) - MW(reference)|. The reference molecular weight "is considered as known". The top 20 are returned.
- There is no formula conditioning and no spectrum-based reranking. Ranking uses MW only.
- Metrics (Spec2Mol performance evaluation): exact structure (canonical SMILES match) within the top 20; exact formula; relative MW and formula distances (min and avg over the 20); Morgan r=2, 1024-bit fingerprint *cosine* similarity (max and avg); MCS ratio, MCS Tanimoto and MCS overlap coefficient (max and avg).

## Data

- **Forbidden-data flag: NIST.** The spectrum encoder is trained and evaluated on the NIST Tandem Mass Spectral Library 2020 (Methodology "Spectral dataset"; README). The data are not released (commercial). The trained encoder is unusable for us, and its numbers come from a NIST-only distribution.
- Autoencoder pretraining: about 135M molecules from PubChem and ZINC-12 (allowed sources). The released code includes the autoencoder, but the paper does not say whether its weights were trained purely on these sources.
- NIST filtering: only [M+H]+ and [M-H]- precursors at 35% and 130% NCE were kept. That gives 23K molecules with up to four spectra each. Train, validation and test split, with about 1K molecules each for validation and test. Test molecules are made disjoint from train and validation by fingerprint/Tanimoto checking. This is a molecule-level split, not scaffold or MCES (Methodology "Data partition").
- Test set composition: 1,000 molecules (413 with all 4 spectra, 65 with 3, 483 with 2, 39 with 1). Average MW 275.3 (Table 1).
- Fig. 1 illustrates spectra "based on data obtained from the Human Metabolome Database" (illustration only, not training).

## Results

Conditioning for all numbers: NIST20 molecule-disjoint test set of 1,000 molecules. Inputs are up to 4 spectra (2 precursors x 2 energies). The **reference molecular weight is given** and used for ranking. **No formula is given.** Output is the top 20 by MW difference from a pooled set of direct samples plus nearest-neighbour decodes. "Correct molecules" = exact match anywhere in the top 20 (a top-20 hit rate, not top-1). "Max" = best of the 20 (oracle selection) and "Avg" = mean over the 20. Fingerprint similarity is Morgan cosine, not Tanimoto.

Table 1 (effect of number of available spectra):

| metric | | full dataset | 4 spectra | 3 spectra | 2 spectra | 1 spectrum |
|---|---|---|---|---|---|---|
| # test cases | | 1000 | 413 | 65 | 483 | 39 |
| Avg. MW | | 275.3 | 287.5 | 242.6 | 267.4 | 300.3 |
| correct molecules (%) | | 7.0 | 9.2 | 15.2 | 4.1 | 5.1 |
| correct formulas (%) | | 39.3 | 45.1 | 46.9 | 34.8 | 20.5 |
| DMW_% | Min | 2.3 | 1.6 | 0.5 | 2.4 | 9.5 |
| DMW_% | Avg | 6.3 | 5.5 | 3.9 | 6.6 | 14.6 |
| DMF_% | Min | 9.2 | 6.5 | 8.1 | 10.8 | 21.1 |
| DMF_% | Avg | 21.7 | 17.8 | 24.5 | 24.0 | 32.9 |
| Fngp_cosine | Max | 0.53 | 0.56 | 0.57 | 0.50 | 0.45 |
| Fngp_cosine | Avg | 0.36 | 0.39 | 0.38 | 0.34 | 0.31 |
| MCS_ratio | Max | 0.68 | 0.70 | 0.72 | 0.66 | 0.57 |
| MCS_ratio | Avg | 0.51 | 0.53 | 0.55 | 0.50 | 0.43 |
| MCS_tan | Max | 0.55 | 0.58 | 0.60 | 0.53 | 0.44 |
| MCS_tan | Avg | 0.38 | 0.39 | 0.41 | 0.36 | 0.30 |
| MCS_coef | Max | 0.71 | 0.73 | 0.74 | 0.69 | 0.63 |
| MCS_coef | Avg | 0.54 | 0.55 | 0.58 | 0.53 | 0.48 |

Table 2 (generation strategy, top 20 each):

| Metric | | Direct | Indirect | Combined |
|---|---|---|---|---|
| Correct molecules (%) | | 0.8 | 6.9 | 7.0 |
| Correct formulas (%) | | 26.1 | 28.0 | 39.3 |
| DMW_% | min | 3.1 | 4.4 | 2.3 |
| DMW_% | avg | 11.6 | 9.3 | 6.3 |
| DMF_% | min | 10.4 | 11.9 | 9.2 |
| DMF_% | avg | 24.2 | 22.4 | 21.7 |
| Fngp_cosine | max | 0.46 | 0.53 | 0.53 |
| Fngp_cosine | avg | 0.33 | 0.36 | 0.36 |
| MCS_ratio | max | 0.65 | 0.66 | 0.68 |
| MCS_ratio | avg | 0.50 | 0.51 | 0.51 |
| MCS_tan | max | 0.50 | 0.55 | 0.55 |
| MCS_tan | avg | 0.34 | 0.38 | 0.38 |
| MCS_coef | max | 0.68 | 0.71 | 0.71 |
| MCS_coef | avg | 0.53 | 0.56 | 0.54 |

The text ("Spec2Mol performance evaluation") says the model "identified the exact molecular formula for ... (26%)". That matches the Direct column, while Table 1 and the Combined column say 39.3%.

Table 3 (element presence in the top-20, entire test set; frequency in the training spectra set):

| | O | N | S | Cl | F | Br | P | I |
|---|---|---|---|---|---|---|---|---|
| Sensitivity | 0.94 | 0.86 | 0.50 | 0.68 | 0.48 | 0.79 | 0.53 | 0.51 |
| Specificity | 0.50 | 0.76 | 0.96 | 0.91 | 0.92 | 0.98 | 0.99 | 0.99 |
| Frequency (%) | 85.4 | 71.5 | 18.4 | 15.2 | 11.5 | 7.5 | 2.5 | 1.4 |

Table 4 (by MW and heteroatoms):

| | MW < 300 | MW ≥ 300 | Only C and O | N present | S present | Halogen present |
|---|---|---|---|---|---|---|
| Number of cases | 668 | 332 | 184 | 769 | 199 | 318 |
| Exact structure (%) | 8.5 | 3.9 | 9.8 | 6.1 | 5.5 | 5.7 |
| Exact formula (%) | 45.4 | 27.1 | 63.6 | 34.1 | 23.6 | 25.8 |

Comparison with SIRIUS 4 / CSI:FingerID (Sec. "Comparative evaluation"). Settings: 947 test cases with positive-mode spectra, [M+H]+ low and high energy only, top-10 formulas explored, PubChem as database, elements CHONSClFBrPI. SIRIUS found the correct formula for about 98% and the correct structure for about 67%. It returned nothing for 6 cases. The authors note that CSI:FingerID was trained on NIST v17, so test molecules may be in its training data. Table 5 compares only the 307 cases where SIRIUS missed the exact structure:

| Method | | Fngp_cosine | MCS_ratio | MCS_tan | MCS_coef |
|---|---|---|---|---|---|
| SIRIUS | Max | 0.49 | 0.65 | 0.54 | 0.66 |
| SIRIUS | Avg | 0.33 | 0.49 | 0.35 | 0.49 |
| Spec2Mol | Max | 0.49 | 0.66 | 0.53 | 0.69 |
| Spec2Mol | Avg | 0.34 | 0.50 | 0.36 | 0.53 |

The full-test-set comparison is in Supplementary Table S4 (not fetched). Spec2Mol's exact-match rate on this 307-case subset is not reported.

Reported by other papers in this library (labelled): DiffMS re-implemented Spec2Mol trained on NPLIB1 and MassSpecGym with a true formula and reports 0.00% top-1 and top-10 on both, with top-1 Tanimoto 0.12 (see [diffms.md](diffms.md)). MS2Mol (Introduction) notes that Spec2Mol's SIRIUS comparison is restricted to SIRIUS failures, which disadvantages CSI:FingerID.

## Limitations and caveats

- Exact-structure success is 7% *within a top-20 list*. Almost all of it comes from nearest-neighbour retrieval in the 135M pretraining library, not from generation (direct strategy 0.8%). The "de novo" claim rests mostly on similarity metrics.
- The reference MW is assumed known and is the only ranking signal. No spectrum-candidate scoring is done, so the top-20 order says nothing about which candidate is right. "Max" metrics are oracle best-of-20.
- Morgan *cosine* similarity and MCS metrics are not comparable with the Tanimoto, MCES or InChIKey metrics used elsewhere.
- Requires a specific acquisition design: [M+H]+ and [M-H]- at 35% and 130% NCE (NIST HCD conventions). Performance drops sharply with fewer spectra. Real single-spectrum queries look like the "1 spectrum" column (5.1% exact in top 20).
- Trained and tested only on NIST20, a single curated library. The SIRIUS comparison is biased: CSI:FingerID was trained on NIST v17, and the comparison is restricted to SIRIUS failures, as MS2Mol also points out.
- The split is molecule-disjoint, not scaffold or MCES, and analogs of test molecules remain in training. The text's 26% vs the table's 39.3% formula rate is an internal inconsistency.
- Large rings and macrocycles fail (Fig. 3), which matters for natural products.

## Relevance to CASMI

- Mapping: weak. Our queries are not four-spectrum NIST-style acquisitions, the trained spectrum encoder is NIST-trained (forbidden), and the ranking signal (MW closeness) is something our pipeline already enforces exactly through the formula.
- What it predicts for us: essentially nothing additive. With a known formula, our retrieval already exceeds the 39% formula hit rate and 7% top-20 exact rate. Independent re-implementations (DiffMS) report 0% exact on NPLIB1 and MassSpecGym.
- Adoptable idea: one, in principle. Align a spectrum encoder to a frozen, pretrained molecular embedding space, then (a) decode samples or (b) do nearest-neighbour search in that space over a huge allowed library (PubChem, COCONUT). Option (b) is just embedding retrieval, which we already do in better forms. Decoding perturbations around retrieved candidates' embeddings could serve as an analog generator, but MSNovelist- or DiffMS-style formula-constrained decoders are better starting points.
- Code: BSD-3-Clause (PyTorch 1.6). The spectrum-encoder weights are NIST-trained and must not be used. Retraining the encoder on allowed data would be needed, and the payoff is doubtful. No T4 timing is reported.

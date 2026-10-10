<!-- Partial: main text unavailable (paywalled). This file holds the openly downloadable parts only: abstract, data/code availability, Supplementary Information (PDF, transcribed), and the Source Data spreadsheets for Fig. 2 and Fig. 3 (transcribed). Fetched/checked 2026-10-09. -->

# Pseudodata-based molecular structure generator to reveal unknown chemicals (MSGo)

*Authors:* Nanyang Yu, Zheng Ma, Qi Shao (equal contribution), Laihui Li, Xuebing Wang, Bingcai Pan, Hongxia Yu, Si Wei (corresponding). Nature Machine Intelligence 7(11):1879-1887, published online 2025-11-14. DOI https://doi.org/10.1038/s42256-025-01140-5. Code: https://github.com/aaronma2020/MSGO (MIT license), Zenodo https://doi.org/10.5281/zenodo.17182996.

## Full-text status: main text unavailable

What was tried (2026-10-09):

- nature.com article page: subscription article ("Access through your institution"); only abstract, data/code availability and supplementary/source-data links are public. The PDF URL (https://www.nature.com/articles/s42256-025-01140-5.pdf) redirects to the paywall (HTTP 303).
- OpenAlex: `is_oa: false, oa_status: closed`, no repository copy. Semantic Scholar: no open-access PDF. Europe PMC: no record / no PMC copy.
- Web searches for an arXiv, bioRxiv, ChemRxiv or Research Square preprint (title, "MSGo", author names): none found.
- Open parts that were downloaded (to ~/.cache/casmi-papers/raw/msgo/): Supplementary Information PDF (MOESM1, 19 pages of content: Supplementary Text 1, Supplementary Figs. 1-16 captions, Supplementary Table 1), Reporting Summary (MOESM2), Supplementary Data 1-3 (MOESM3, xlsx), Source Data Fig. 2 (MOESM4, xlsx) and Source Data Fig. 3 (MOESM5, xlsx). The GitHub repository was cloned to describe the implementation (labelled as code-derived in docs/papers/msgo.md).

Main-text figure captions, Methods text and the main-text discussion were NOT available. The figure titles below come from the Source Data sheet headers, not from the captions.

## Abstract (from nature.com)

Translating mass spectra into chemical structures is a central challenge in exposomics, making it difficult to quickly track the millions of chemicals found in humans and the environment. Unlike metabolomics, key problems in developing models for chemicals with a larger molecular space include data scarcity, model complexity and proper query strategy. Here we present a molecular structure generator (MSGo) that can generate structures directly from mass spectra and discover unknown polyfluorinated chemicals in the exposome. Trained with only virtual spectra using a transformer neural network, MSGo correctly identified 48% of structures in a validation set and was better at discovering new polyfluorinated chemicals in wastewater samples reported in the literature than experts. Applying probability-oriented masking to the virtual spectra is key to MSGo's performance. Rapid discovery of chemicals with limited experimental mass spectral data using automated tools such as MSGo is key to tackling the current unknown polyfluorinated chemical crisis.

## Data availability (from nature.com)

All data needed to evaluate the conclusions in the paper are present in the paper or the Supplementary Information, and are available via GitHub at http://github.com/aaronma2020/MSGO and via Zenodo at https://doi.org/10.5281/zenodo.17182996. Source data are provided with this paper.

## Code availability (from nature.com)

MSGo was developed using Python and is available for scientific research purposes via GitHub at http://github.com/aaronma2020/MSGO and Zenodo at https://doi.org/10.5281/zenodo.17182996.

## Supplementary data files (descriptions from nature.com)

Supplementary Data 1. The molecular database for polyfluorinated chemicals. Supplementary Data 2. The experimental mass spectra dataset for polyfluorinated chemicals. Supplementary Data 3. The 90 reported structures in wastewater samples from the literature.

(Contents as downloaded: Supplementary Data 1 has 33,942 rows with columns Formula, Molecular Weight, SMILES. Supplementary Data 2 has 300 rows with columns Formula, Precursor_mz, Level (confidence level 1 / 2 / 2a / 2b / 3), Fragment_mz (space-separated fragment m/z list, no intensities), Reference (literature DOI, "Sciex", "Massbank of North American", or "in-house library based on commercial standards"). Supplementary Data 3 has 90 rows: SMILES, Formula, Class Number.)

---

# Supplementary Information (transcribed from MOESM1 PDF)

## Supplementary Text 1

### The model parameters for Spec2Mol

The spectra are represented as a vector in which each bit corresponds to a specific m/z value, representing the m/z value of the recorded fragments, while the value of each bit corresponds to the relative intensity of the fragments that have been recorded with that specific m/z value. The minimum mass is set to 50 Da while the maximum mass is set to 500 Da. The resolution for the mass values is 0.01 Da. This representation results in a vector of length 50,000. The molecular structures are represent using canonical SMILES without indicating stereochemistry information. The SMILES encoder and decoder are selected Bidirectional GRU, and the number of SMILES encoder and decoder layers is set to 3. The dimensionality of encoder, decoder and the embedding space is set to 512. The function of nonlinearity is set to tanh. During training, the batch size is set to 256 and learning rate is set to 0.0001. The spectra encoder is built using two 1-D convolution layers with kernel dimension for 200, padding for 100, stride for 1. The number of channels for the first layer is set to 4 for both input and output channels, and the number of channels for the second layer is set to 4 and 8 for input and output channels, respectively. 1-D batch normalization is applied between two layers, and the kernel dimension of max pooling for both convolutional layers is set to 50. After applying pooling, two layers of fully connected neural networks are used. The dimensionality of the embedding space is set to 512. During training, the batch size is set to 512, the weigh decay is set to 0.0001, and the learning rate is set to exponential decay with initial value 0.004 and the exponential decay parameter gamma = 0.98. The number of epochs is set to 200.

### The model parameters for MassGenie

The input spectra filtered peaks with an upper bound of m/z 500 and are encoded using a binning procedure with a fixed precision of 0.01 Da. The length of input spectra is set to 100. For the output data, the SMILES is split into individual atom types and other characters. Meanwhile, 4 special tokens, including start of sequence, end of sequence, unknown token, and padding token, were used to keep the length of output data as 100. The model is composed of 12 transformer encoder layers plus 12 transformer decoder layers. The output dimensionality of all sub-layers, as well as the embedding layers in both encoder and decoder, is set to 1024. The number of attention heads is set to 16, and the dropout is set to 20%. The dimensionality of the feed-forward layer is set to 4096. During training, the batch size is set to 896 and the optimizer is set to the Adam optimizer with beta1 = 0.9, beta2 = 0.98 and epsilon = 10^-9.

### The model parameters for MS2Mol

The number of encoder layers and decoder layers are set to 6 and 3, respectively. The number of attention heads for encoder layers and decoder layers are set to 12 and 6, respectively. The dimensionality of feed-forward network for encoder and decoder are both set to 3072, and the dimensionality of model is set to 768. The dropout is set to 0.2. The input spectra are encoded as pairs of integer and fractional part tokens corresponding to masses and ranked in descending order by intensity with the precursor mass in first position. The length of input spectra is set to 256, and the precursor mass is randomly masked with 50% probability during training. The output structure consists of molecular formula followed by molecular SMILES. The SMILES is encoded as substructure tokens, and the length of output structure is set to 256. During training, the batch size is set to 1024, and the learning rate is set to 2.82x10^-4. The number of epochs is set to 200. At inference time, MS2Mol use a beam search strategy with 25 beams.

## Supplementary Figure captions (figures themselves are images; no values in text)

**Supplementary Figure 1:** The distributions of the structure characteristics in the polyfluorinated chemicals database (n=33942 molecules), including the number of carbon atoms (A), the number of fluorine atoms (B), the exact mass (C), and the mass defect (D).

**Supplementary Figure 2:** The frequency histogram of mass spectral similarity between virtual and experimental data using dot production (DP) algorithm. The panel A shows the distribution of DP score of 100 virtual-experimental pairing data before masking. The panel B shows the distribution of the maximum DP score of 100 virtual-experimental pairing dat after masking in ten epochs.

**Supplementary Figure 3:** Comparison the performance of model trained by the virtual mass spectra from different collision energy (10V, 20V, 40V, or the mixture of three collision energy) using the rate of correctly identified PFASs (A), Tanimoto coefficient based on extended-connectivity fingerprint (ECFP) (B) and functional-class fingerprint (FCFP) (C), and the distribution of the number of fragment ions in the virtual mass spectra (D). All data in testing set was selected from the virtual mass spectra database. Through comparison, we determined to train MSGo by virtual mass spectra from 40V, which contains more fragment ions, allowing the model to fully understand the relationship between fragment and substructure. IQR stands for the interquartile range.

**Supplementary Figure 4:** Comparison the performance of models trained by the virtual mass spectra under different mass accuracy (1Da, 0.1Da, and 0.01Da) using the rate of correctly identified PFASs (A), Tanimoto coefficient based on ECFP (B) and FCFP (C). All data in testing set was selected from the virtual mass spectra database. Models trained by the virtual mass spectra under 1Da and 0.01Da mass accuracy were further compared the rate of correctly identified PFASs using the experimental mass spectra (D).

**Supplementary Figure 5:** Comparison the performance of models using substructure-based generation strategy and character by character generation strategy using the rate of correctly identified PFASs (A), Tanimoto coefficient based on ECFP (B) and FCFP (C). All data in testing set was selected from the virtual mass spectra database.

**Supplementary Figure 6:** The histogram of the number of generated valid SMILES when MSGo with a beam search width of 10 was validated by 300 experimental mass spectra.

**Supplementary Figure 7:** Number of correctly identified polyfluorinated chemicals found in the top K output of MSGo, MSGo-w, CFM-ID and Sirius using 100 randomly selected experimental mass spectra (A). Percentage of correctly identified polyfluorinated chemicals found in the top K output of MSGo, CFM-ID and Sirius only using 74 experimental mass spectra of the target structure identified with level 1 and 2 (B). Here, MSGo-w was trained without any molecules for 100 selected experimental mass spectra.

**Supplementary Figure 8:** Number of correctly identified polyfluorinated chemicals found in the top K output of MSGo and CFM-ID 3.0 using 100 randomly selected experimental mass spectra, in which CFM-ID were manually provided candidate list from PubChem.

**Supplementary Figure 9:** Number of correctly identified polyfluorinated chemicals found in the top K output of MSGo, MassGenie, Spec2Mol, MS2Mol, and the pipeline combined Sirius and MSNovelist using 100 randomly selected experimental mass spectra, and Spec2Mol and MS2Mol did not give any corrected structure in top 10 candidate structures(A). The Tanimoto coefficient of molecular fingerprints between the target structure and the generated structure (the top 1 candidate) from MSGo, MassGenie, Spec2Mol, MS2Mol, and the pipeline combined Sirius and MSNovelist (B). We selected three kinds of fingerprints, extended-connectivity fingerprint (ECFP), functional-class fingerprint (FCFP), and custom fingerprint in Sirius (FP in Sirius). Because CSI-FingerID only predicted FP in Sirius, we only give the Tanimoto coefficient of molecular fingerprints for CSI-FingerID under FP in Sirius.

**Supplementary Figure 10:** The histogram of the number of generated valid structure in Top 10 candidates, when MSGo was validated by 300 experimental mass spectra.

**Supplementary Figure 11:** The generated structure for six classes of novel PFASs discovered by MSGo in environmental samples. Their potential dissociation pathway and MS2 spectra, which contain potential fragments from matrix molecules (red) (A). The isopotic distribution of Cl2-PFCA and H,Cl-PFOS in MS1 spectra (B). Three synthesis routes desighed for Cl2-PFCAs, while the products of all synthesis routes remained in monochlorinated products (C). Cl2-PFCAs, dichlorine-substituted perfluoroalkyl carboxylates; H-PFSAs, hydrosubstituted perfluoroalkyl sulfonates; PoFSs, polyfluoroalkyl sulfate; H,Cl-PFOS, chlorine-substituted and hydrosubstituted perfluorooctane sulfonate; 8:2-U-PFECAs, 8:2 unsaturated perfluoroalkyl ether carboxylates; 1:3:3-PFdiECAs, 1:3:3-perfluoroalkyl diether carboxylates.

**Supplementary Figure 12:** Percentage of correctly identified lipids found in the top K output using experimental mass spectra of 310 lipid molecules from Massbank of North America, and the model for lipid were trained by 32742 virtual spectra of lipids with (Virtual Spectra + Masking) or without (Virtual Spectra) the masking strategy, and MassGenie, Spec2Mol, MS2Mol and the pipeline combined Sirius and MSNovelist (Sirius + MSNovelist) were also evaluated for lipid (A). The Tanimoto coefficient between the generated structure (the top 1 candidate) and the target structure for the model for lipids (Virtual Spectra + Masking and Virtual Spectra), MassGenie, Spec2Mol, MS2Mol, and Sirius + MSNovelist, and the Tanimoto coefficient of MSGo for polyfluorinated chemicals (B). The structure of models for lipids is the same as the structure of MSGo.

**Supplementary Figure 13:** The loss curve of training set (A) and the curve of evaluation metrics for MSGo in training (blue) and validation (purple) set, including accuracy (B) and Tanimoto coefficient based on ECFP (C) and FCFP (D).

**Supplementary Figure 14:** Assessing the diversity of PFAS in our testing set by comparing with a reference dataset (n=680 molecules) from Liu et al. (https://zenodo.org/records/3653161) and the OECD PFAS dataset (n=3701 molecules) (https://zenodo.org/records/6349061). We visualized the chemical space of the three datasets by MDS dimensionality reduction using ECFP (A). We calculated the Tanimoto coefficient of ECFP among the three datasets (B). The comparison indicated that 89% of the structures from the PFASs dataset reviewed by Liu et al and 81% of the structures from the OECD dataset exhibited a highest Tanimoto coefficient > 0.4 with our testing set (with an average of 0.64 and 0.56 resepectively for two PFAS datasets).

**Supplementary Figure 15:** The loss curves of training and validation during the retraining processes of MassGenie (A), Spec2Mol (B), and MS2Mol (C) using the PFAS training set.

**Supplementary Figure 16:** The loss curves of training and validation during the retraining processes of MassGenie (A), Spec2Mol (B), and MS2Mol (C) using the lipid training set.

## Supplementary Table 1

The ranking of four valid structure generated by MSGo using CFM-ID. Four linear and branched isomers of perfluorooctanoic acid sulfonamide propionic acid were generated based on the mass spectra of the linear isomer of perfluorooctane sulfonamide propionic acid. CFM-ID give a very close similarity score for four isomers using Jaccard and DP algorithm, and the one with the greatest similarity score is not the linear isomer.

| SMILES | CFM-ID Jaccard rank (score) | CFM-ID DP rank (score) |
|---|---|---|
| O=C(O)CCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F | 3 (0.816) | 3 (0.126) |
| O=C(O)CCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(C(F)(F)F)C(F)(F)F | 2 (0.843) | 1 (0.147) |
| CC(NS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)C(=O)O | 4 (0.670) | 4 (0.067) |
| O=C(O)CCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(C(F)(F)F)C(F)(F)C(F)(F)F | 1 (0.859) | 2 (0.145) |

---

# Source Data (transcribed from MOESM4 / MOESM5 xlsx; sheet headers quoted, values rounded to 2 decimals where the sheet stores 1/300 fractions)

## Source Data Fig. 2A: "Percentage of correctly identified PFASs/%" (ablation)

| Top-K | MSGo without formula, masking and precursor ions | MSGo without formula and masking | MSGo without masking | MSGo without formula | MSGo |
|---|---|---|---|---|---|
| Top1 | 8.33 | 11.67 | 13.33 | 42.33 | 48 |
| Top2 | 10.67 | 14.00 | 18 | 57.00 | 61 |
| Top3 | 11.67 | 16 | 21 | 62.67 | 69.67 |
| Top4 | 12.33 | 16.33 | 22.67 | 66 | 72.33 |
| Top5 | 12.33 | 16.33 | 23 | 70.33 | 75.67 |
| Top6 | 12.33 | 16.67 | 24.67 | 72.67 | 76.67 |
| Top7 | 12.67 | 17 | 25.67 | 73.33 | 78 |
| Top8 | 12.67 | 17 | 25.67 | 74.33 | 79 |
| Top9 | 12.67 | 17 | 26 | 75 | 79.33 |
| Top10 | 12.67 | 17 | 26 | 75.67 | 80.67 |

(Raw cell values are multiples of 1/3, consistent with a 300-spectrum test set, e.g. MSGo Top10 = 80.666666666666657.)

## Source Data Fig. 2B: "Percentage of correctly identified PFASs/%" (beam width)

| Top-K | Beam Search =1 | Beam Search =10 | Beam Search =50 | Beam Search =100 | Beam Search =500 (MSGO) |
|---|---|---|---|---|---|
| Top1 | 10 | 36.33 | 43.33 | 46.33 | 48 |
| Top2 | 10 | 45.33 | 55.00 | 58.33 | 61 |
| Top3 | 10 | 50.33 | 61.67 | 66.33 | 69.67 |
| Top4 | 10 | 52 | 63.67 | 68.67 | 72.33 |
| Top5 | 10 | 53.33 | 66.67 | 72 | 75.67 |
| Top6 | 10 | 53.67 | 67 | 72.33 | 76.67 |
| Top7 | 10 | 54.67 | 68.33 | 73.67 | 78 |
| Top8 | 10 | 55.00 | 69 | 74.33 | 79 |
| Top9 | 10 | 55.00 | 69.67 | 75 | 79.33 |
| Top10 | 10 | 55.00 | 70.33 | 75.67 | 80.67 |

## Source Data Fig. 2C: "Number of correctly identified PFASs"

| Top-K | MSGo | CFM-ID | Sirius |
|---|---|---|---|
| Top1 | 49 | 22 | 12 |
| Top3 | 69 | 22 | 23 |
| Top5 | 74 | 22 | 27 |
| Top10 | 82 | 22 | 29 |

(The sheet does not state the denominator. Supplementary Fig. 7A describes a comparison of MSGo, MSGo-w, CFM-ID and Sirius "using 100 randomly selected experimental mass spectra", which fits counts out of 100, but the main-text caption was not available to confirm.)

## Source Data Fig. 2D: "Experimental mass spectra of perfluorooctane sulfonamide propionic acid"

| m/z | relative abundance/% |
|---|---|
| 63.9608 | 0.5 |
| 77.9639 | 100 |
| 82.9594 | 1 |
| 107.9745 | 2 |
| 149.9854 | 5 |
| 218.9854 | 2 |
| 417.9483 | 0.3 |
| 497.9445 | 93 |
| 535.7876 | 0.1 |
| 569.9661 | 20 |

## Source Data Fig. 3B: "The venn diagram for the classes and structures of polyfluorinated chemicals (PFASs) among MSGo, MZcloud, and manual identification."

Lists of class IDs and structure IDs per method (not transcribed in full). Class IDs listed: MSGo 16 classes (C2, C3, C5, C7, C8, C9, C10, C11, C13, C14, C16, C17, C18, C19, C20, C21); mzCloud 7 classes (C1, C2, C3, C4, C10, C11, C22); manual identification 15 classes (C1-C15).

## Source Data Fig. 3C-3F

| Sheet | Header | Row | Number |
|---|---|---|---|
| Fig3C | Number of correctly identified PFASs | MSGo Top1 | 31 |
| Fig3C | | MSGo Top10 | 43 |
| Fig3C | | Manual Identification | 90 |
| Fig3D | Number of correctly identified PFAS Classes | MSGo Top1 | 11 |
| Fig3D | | MSGo Top10 | 12 |
| Fig3D | | Manual Identification | 15 |
| Fig3E | Number of correctly identified PFASs | MSGo Top1 | 4 |
| Fig3E | | MSGo Top10 | 10 |
| Fig3E | | Mzcloud | 19 |
| Fig3F | Number of correctly identified PFAS Classes | MSGo Top1 | 5 |
| Fig3F | | MSGo Top10 | 6 |
| Fig3F | | Mzcloud | 6 |

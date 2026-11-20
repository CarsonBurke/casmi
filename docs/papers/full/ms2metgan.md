<!-- Source: arXiv 2603.13342v1 (submitted 7 Mar 2026), exact-version HTML https://arxiv.org/html/2603.13342v1 (main text plus Supplementary Information, which the HTML includes). Fetched 2026-11-19. Conversion: reading-list tools/convert_papers.py (HTML edition, verified against source HTML), then HTML tables converted to pipe tables, anchors and figure images stripped, main and supplementary references removed. Figure 1 is an architecture diagram described in the note. -->

# MS2MetGAN: Latent-space adversarial training for metabolite–spectrum matching in MS/MS database search

Meng Tsai

Email: wmf223@mocs.utc.edu

Affiliation: Department of Computer Science and Engineering, University of Tennessee at Chattanooga, 615 McCallie Ave, Chattanooga, 37403, Tennessee, United States

  
Alexzander Dwyer

Email: wpx739@mocs.utc.edu

Affiliation: Department of Computer Science and Engineering, University of Tennessee at Chattanooga, 615 McCallie Ave, Chattanooga, 37403, Tennessee, United States

  
Estelle Nuckels

Email: estelle.nuckels@mga.edu

Affiliation: Department of Natural Sciences, Middle Georgia State University, 100 University Pkwy, Macon, 31206, Georgia, United States

  
Yingfeng Wang

Email: yingfeng-wang@utc.edu

Affiliation: Department of Computer Science and Engineering, University of Tennessee at Chattanooga, 615 McCallie Ave, Chattanooga, 37403, Tennessee, United States

###### Abstract

Database search is a widely used approach for identifying metabolites from tandem mass spectra (MS/MS). In this strategy, an experimental spectrum is matched against a user-specified database of candidate metabolites, and candidates are ranked such that true metabolite–spectrum matches receive the highest scores. Machine-learning methods have been widely incorporated into database-search–based identification tools and have substantially improved performance. To further improve identification accuracy, we propose a new framework for generating negative training samples. The framework first uses autoencoders to learn latent representations of metabolite structures and MS/MS spectra, thereby recasting metabolite–spectrum matching as matching between latent vectors. It then uses a GAN to generate latent vectors of decoy metabolites and constructs decoy metabolite–spectrum matches as negative samples for training. Experimental results show that our tool, MS2MetGAN, achieves better overall performance than existing metabolite identification methods.

###### keywords

Metabolite, Tandem mass spectrum, Autoencoder, Generative adversarial network

## 1 Introduction

Metabolites (molecules associated with metabolic function, with molecular masses typically ranging from 50 to 1500 Da) are of significant biological and chemical importance. Whether they are amino acids, sugars, lipids, or drug byproducts, the potential of rapid metabolite identification to transform biochemistry Giera et al. (2022); Manickam et al. (2023); Elshafie et al. (2023), drug discovery Baker and Rutter (2023); Qiu et al. (2023); Castelli et al. (2022) and the practice of medicine Qiu et al. (2023); Castelli et al. (2022); Nwakoby et al. (2025) has been recognized for decades Clarke et al. (2001). However, the sheer number and diversity of metabolites make comprehensive identification both vitally important and extremely daunting. In untargeted metabolite identification, where metabolites are not pre-selected, liquid chromatography–electrospray ionization–tandem mass spectrometry (LC–ESI–MS/MS) is a preferred technique as it separates metabolites by LC, ionizes them by ESI, and measures them by MS/MS, offering high sensitivity, straightforward sample preparation, and highly informative measurements Verdegem et al. (2016).

An MS/MS spectrum comprises the mass-to-charge (m/z) ratios and corresponding intensities of a metabolite and its fragment ions. However, computational identification of metabolites from MS/MS data remains challenging. Most existing tools adopt a database-search strategy: given an experimental MS/MS spectrum, they query a user-specified database of metabolite structures and rank candidate metabolites by how well they match the spectrum. Many database-search methods incorporate machine-learning models to improve candidate ranking Verdegem et al. (2016); Ruttkies et al. (2019); Dührkop et al. (2015); Li et al. (2020); Wang et al. (2021); Cao et al. (2021); Chen et al. (2024); Xie et al. (2025). Most of these models require negative samples during training, which are commonly constructed using mismatched compounds Verdegem et al. (2016); Ruttkies et al. (2019); Dührkop et al. (2015) or spectra Li et al. (2020); Chen et al. (2024); Xie et al. (2025).

When machine learning is used to distinguish true metabolite–spectrum matches (MSMs) from decoy MSMs, the quality of negative training samples is crucial. Unfortunately, training is often constrained by the available decoy metabolites, whose structures are not sufficiently similar to those of the true metabolites. In this study, we propose a new method to address this limitation in MS2MetGAN, a database-search tool for identifying metabolites from MS/MS data. Our method uses autoencoders to embed metabolite structures and MS/MS spectra into latent numerical vectors, enabling MSMs to be represented as pairs of latent vectors (hereafter, latent MSMs). This method further introduces a generative adversarial network (GAN) with two components: a generator and a discriminator. The generator learns to produce synthetic latent structure vectors conditioned on spectrum latent vectors, while the discriminator learns to distinguish true latent MSMs from synthetic latent MSMs formed by pairing generated structure codes with true spectrum codes. The resulting optimized discriminator serves as the classifier for metabolite identification from MS/MS data. This design reframes decoy generation from synthesizing decoy compound structures to producing decoy latent vectors that represent compound structures, substantially reducing the difficulty of generating decoys.

## 2 Results

### 2.1 Overview

MS2MetGAN combines autoencoders and a GAN to train a classifier that distinguishes true latent MSMs from false latent MSMs. An overview of the method is shown in Fig. 1. This method uses a graph-transformer neural network to encode molecular structures into latent vectors. Similarly, it uses an MLP autoencoder to encode MS/MS spectra into latent vectors. MS2MetGAN then concatenates the two latent vectors to form a latent MSM representation, which is fed into an MLP classifier to predict whether the match is true. To further strengthen the classifier, this method introduces a GAN. The GAN generator is an MLP that maps a spectrum latent code to a molecular-structure latent code, and the MSM classifier serves as the discriminator. Conditioned on true spectrum latent codes, the generator produces structure latent codes. Pairing these generated structure codes with the corresponding true spectrum codes yields challenging decoy MSMs that are used to train and improve the discriminator (that is, the classifier). The trained discriminator scores latent MSMs to be used within a database-search framework for metabolite identification via MS/MS data.

Figure 1: Overview of the method. MS/MS spectra and metabolite structures are encoded into latent spectrum vectors and latent metabolite vectors by a spectrum autoencoder and a structure autoencoder, respectively. The generative adversarial network (GAN) comprises a generator and a discriminator. The generator produces synthetic latent metabolite vectors conditioned on latent spectrum vectors, whereas the discriminator assigns a true-likeness score to each latent metabolite–spectrum match (MSM), distinguishing true MSMs from decoy MSMs formed by pairing synthetic metabolite latents with the corresponding spectrum latents. These scores are then used to rank metabolite candidates.

### 2.2 Identifying metabolites from MS/MS spectra

#### 2.2.1 Experimental setting

This study constructs a training dataset for MS2MetGAN (see the “Training dataset” section in Supplementary Information for more details). Positive training samples consist of standard MS/MS spectra acquired in positive ion mode ([M+H]^+) and their associated compounds, obtained from the MassBank of North America (MoNA). The dataset also includes negative training samples for the initial training of the proposed discriminator: the spectra are identical to those in the positive samples, while the compounds are structural isomers of the corresponding positive-sample compounds retrieved from PubChem Kim et al. (2025).

This study also constructs test datasets to compare MS2MetGAN with competing metabolite identification tools (see the “Test datasets” section in Supplementary Information for more details). We evaluate performance on nine benchmark sets of standard MS/MS spectra acquired in positive ion mode ([M+H]^+). Five benchmarks are derived from the Critical Assessment of Small Molecule Identification (CASMI) contests: CASMI2016FP, CASMI2017FP, CASMI2016SP, CASMI2017SP, and CASMI2022P. CASMI2016FP and CASMI2017FP include all [M+H]^+ standard spectra from CASMI 2016 and CASMI 2017, respectively, whereas CASMI2016SP and CASMI2017SP correspond to the subsets used by SF-Matching Li et al. (2020). CASMI2022P is used in CSU-MS2 Xie et al. (2025). For this benchmark, we remove spectra whose associated compounds appear in the training dataset. We also evaluate on two positive-ion datasets from GNPS Wang et al. (2016), GNPS-S and GNPS-M, which are used by SF-Matching Li et al. (2020) and MolDiscovery Cao et al. (2021), respectively. Finally, we include the EMBL-MCF and MoNA benchmarks, which are also employed by SF-Matching Li et al. (2020) and MolDiscovery Cao et al. (2021), respectively. For each benchmark set, the precursor information and MS/MS peak list of each test spectrum are searched against two compound databases. The first database comprises all compounds in MetaCyc (v29.0) together with the true compounds in the benchmark set. The second database consists of the true compounds and their isomer decoys. For each spectrum, PubChem is queried to retrieve isomeric compounds with the same chemical formula as the corresponding true compound. For either database, candidate molecules are defined as those with masses within 0.02 Da of the spectrum’s precursor mass.

This study compares performances of MS2MetGAN to that of eight competing metabolite identification tools with their default parameter settings on benchmark sets: MIDAS Wang et al. (2014), MAGMa+ Verdegem et al. (2016), MetFrag Ruttkies et al. (2019), CSI:FingerID Dührkop et al. (2015), SF-Matching Li et al. (2020), CFM-ID Wang et al. (2021), CMSSP Chen et al. (2024), and CSU-MS2 Xie et al. (2025) (see the “Baseline tools” section in Supplementary Information for more details). It is worth noting that we do not include MolDiscovery Cao et al. (2021) in the evaluation because it does not currently provide an implementation that supports batch processing.

#### 2.2.2 Metabolite Identification Performance

The metabolite identification performance of the baseline tools and MS2MetGAN against the MetaCyc database is reported in Supplementary Tables S1–S9 and summarized in Table 1. MS2MetGAN achieves an average accuracy more than seven percentage points higher than the second-best tool, MIDAS, and attains the highest accuracy on four benchmark sets. Supplementary Tables S10–S18 report performance against isomer decoys, with results summarized in Table 2. Under this setting, MS2MetGAN achieves an average accuracy more than ten percentage points higher than the second-best tool, SF-Matching, and attains the highest accuracy on five benchmark sets. Table 3 reports pairwise comparisons between MS2MetGAN and the nine baseline tools. MS2MetGAN outperforms every baseline tool on a larger fraction of test datasets when searching against MetaCyc, and likewise when searching against isomer decoys.

The discriminator is also evaluated at each GAN training round (see the “GAN architecture and training” section for details). GAN-0 denotes the discriminator from the initial round, whereas GAN-9 denotes the discriminator from the ninth round, which corresponds to MS2MetGAN. Supplementary Tables S19–S27 report the performance of all discriminators except GAN-9 (reported in Supplementary Table S9) when searching against MetaCyc. Table 4 summarizes these results. GAN-9 (MS2MetGAN) achieves the highest average accuracy. Moreover, the standard deviations of accuracies for GAN-1 through GAN-9 are consistently much lower than that of GAN-0, suggesting that the GAN training procedure improves the stability of performance across test datasets. Similarly, Supplementary Tables S28–S36 report the performance of all discriminators except GAN-9, which is reported in Supplementary Table S18, when searching against isomer decoys. Table 5 summarizes these results. GAN-9 (MS2MetGAN) again achieves the highest average accuracy, and the standard deviations of accuracies for GAN-1 through GAN-9 remain consistently much lower than that of GAN-0.

Table 1: Identification accuracies of baseline tools and MS2MetGAN for database searching against MetaCyc (bold indicates the highest accuracy)

|  | MIDAS | SF-Matching | MAGMa+ | CSI:FingerID | CFM-ID |
|---|---|---|---|---|---|
| CASMI2016SP | 90.98% | **99.18%** | 54.92% | 59.84% | 69.67% |
| CASMI2017SP | 88.10% | 83.33% | 59.52% | 64.29% | 61.90% |
| CASMI2016FP | 85.04% | **98.16%** | 57.22% | 86.88% | 66.40% |
| CASMI2017FP | 67.12% | 61.64% | 51.37% | 30.82% | 42.47% |
| CASMI2022P | 68.94% | 58.39% | 54.04% | **77.64%** | 65.84% |
| GNPS-S | 54.92% | 44.04% | 30.57% | 34.72% | 8.29% |
| GNPS-M | 73.20% | **92.27%** | 53.61% | 22.68% | 29.90% |
| EMBL-MCF | 53.38% | 20.90% | 20.90% | 50.16% | 8.36% |
| MoNA | 41.23% | 34.21% | 32.46% | 19.88% | 6.73% |
| Mean | 69.21% | 65.79% | 46.07% | 49.66% | 39.95% |
|  | MetFrag | CMSSP | CSU-MS2 | MS2MetGAN |  |
| CASMI2016SP | 42.62% | 88.52% | 26.23% | 81.97% |  |
| CASMI2017SP | 26.19% | **92.86%** | 54.76% | 88.10% |  |
| CASMI2016FP | 33.86% | 85.04% | 24.41% | 85.56% |  |
| CASMI2017FP | 17.81% | 75.34% | 30.14% | **82.19%** |  |
| CASMI2022P | 65.22% | 44.72% | 41.61% | 37.89% |  |
| GNPS-S | 6.74% | 18.65% | 43.01% | **73.06%** |  |
| GNPS-M | 17.01% | 85.57% | 44.33% | 72.16% |  |
| EMBL-MCF | 2.57% | 11.25% | 22.19% | **93.25%** |  |
| MoNA | 3.80% | 6.73% | 57.02% | **72.81%** |  |
| Mean | 23.98% | 56.52% | 38.19% | **76.33%** |  |

Table 2: Identification accuracies of baseline tools and MS2MetGAN for database searching against isomer decoys (bold indicates the highest accuracy)

|  | MIDAS | SF-Matching | MAGMa+ | CSI:FingerID | CFM-ID |
|---|---|---|---|---|---|
| CASMI2016SP | 54.92% | **98.36%** | 32.79% | 58.20% | 61.48% |
| CASMI2017SP | 57.14% | 80.95% | 30.95% | 69.05% | 45.24% |
| CASMI2016FP | 54.59% | **95.28%** | 33.07% | 83.99% | 57.48% |
| CASMI2017FP | 39.73% | 60.27% | 27.40% | 31.51% | 42.47% |
| CASMI2022P | **42.86%** | 34.16% | 29.81% | 29.19% | 34.78% |
| GNPS-S | 40.42% | 64.77% | 16.58% | 34.72% | 72.02% |
| GNPS-M | 47.94% | **93.81%** | 30.41% | 21.65% | 38.14% |
| EMBL-MCF | 43.41% | 40.84% | 13.18% | 65.60% | 54.02% |
| MoNA | 26.02% | 50.00% | 22.22% | 18.13% | 62.57% |
| Mean | 45.23% | 68.72% | 26.27% | 45.78% | 52.02% |
|  | MetFrag | CMSSP | CSU-MS2 | MS2MetGAN |  |
| CASMI2016SP | 51.64% | 89.34% | 7.38% | 86.07% |  |
| CASMI2017SP | 30.95% | 59.52% | 16.67% | **90.48%** |  |
| CASMI2016FP | 50.92% | 89.76% | 7.61% | 87.40% |  |
| CASMI2017FP | 48.63% | 80.14% | 20.55% | **86.30%** |  |
| CASMI2022P | 38.51% | 24.22% | 11.80% | 37.89% |  |
| GNPS-S | 21.24% | 23.83% | 29.02% | **75.65%** |  |
| GNPS-M | 44.85% | 79.38% | 28.87% | 79.90% |  |
| EMBL-MCF | 21.54% | 25.08% | 22.19% | **93.25%** |  |
| MoNA | 26.02% | 8.48% | 57.31% | **77.19%** |  |
| Mean | 37.14% | 53.31% | 22.38% | **79.35%** |  |

Table 3: Percentage of test datasets on which MS2MetGAN outperforms baseline tools in pairwise comparisons

|  | MIDAS | SF-Matching | MAGMa+ | CSI:FingerID |
|---|---|---|---|---|
| MetaCyc Database | 66.67% | 55.56% | 88.89% | 77.78% |
| Isomer Decoys | 88.89% | 66.67% | 100.00% | 100.00% |
|  | CFM-ID | MetFrag | CMSSP | CSU-MS2 |
| MetaCyc Database | 88.89% | 88.89% | 55.56% | 88.89% |
| Isomer Decoys | 100.00% | 88.89% | 77.78% | 100.00% |

Table 4: Identification accuracies of discriminators during training for database searching against MetaCyc (GAN-0 is trained using structural isomers from PubChem as negative samples, and GAN-9 corresponds to MS2MetGAN)

|  | GAN-0 | GAN-1 | GAN-2 | GAN-3 | GAN-4 |
|---|---|---|---|---|---|
| CASMI2016SP | 80.33% | 49.18% | 65.57% | 61.48% | 67.21% |
| CASMI2017SP | 52.38% | 33.33% | 61.90% | 61.90% | 57.14% |
| CASMI2016FP | 91.08% | 43.04% | 72.97% | 65.35% | 72.44% |
| CASMI2017FP | 100.00% | 52.74% | 72.60% | 69.18% | 67.12% |
| CASMI2022P | 33.54% | 47.83% | 33.54% | 35.40% | 34.78% |
| GNPS-S | 98.96% | 43.01% | 67.36% | 55.44% | 62.18% |
| GNPS-M | 96.91% | 62.37% | 74.23% | 34.54% | 69.59% |
| EMBL-MCF | 7.07% | 4.82% | 35.37% | 35.37% | 64.63% |
| MoNA | 64.91% | 39.47% | 48.25% | 18.42% | 57.89% |
| Mean | 69.46% | 41.75% | 59.09% | 48.56% | 61.44% |
| SD (standard deviation) | 0.3286 | 0.1613 | 0.1603 | 0.1786 | 0.1121 |
|  | GAN-5 | GAN-6 | GAN-7 | GAN-8 | GAN-9 |
| CASMI2016SP | 74.59% | 74.59% | 81.15% | 74.59% | 81.97% |
| CASMI2017SP | 83.33% | 69.05% | 88.10% | 80.95% | 88.10% |
| CASMI2016FP | 80.84% | 82.15% | 85.83% | 81.89% | 85.56% |
| CASMI2017FP | 73.29% | 76.03% | 81.51% | 80.14% | 82.19% |
| CASMI2022P | 42.24% | 34.78% | 37.27% | 36.02% | 37.89% |
| GNPS-S | 61.66% | 63.73% | 72.02% | 65.80% | 73.06% |
| GNPS-M | 65.98% | 75.26% | 74.74% | 75.26% | 72.16% |
| EMBL-MCF | 86.17% | 89.39% | 89.39% | 88.42% | 93.25% |
| MoNA | 68.42% | 71.05% | 74.56% | 66.67% | 72.81% |
| Mean | 70.72% | 70.67% | 76.06% | 72.19% | 76.33% |
| SD (standard deviation) | 0.1343 | 0.1536 | 0.1581 | 0.1538 | 0.1618 |

Table 5: Identification accuracies of discriminators during training for database searching against isomer decoys (GAN-0 is trained using structural isomers from PubChem as negative samples, and GAN-9 corresponds to MS2MetGAN)

|  | GAN-0 | GAN-1 | GAN-2 | GAN-3 | GAN-4 |
|---|---|---|---|---|---|
| CASMI2016SP | 89.34% | 55.74% | 57.38% | 68.85% | 77.05% |
| CASMI2017SP | 76.19% | 16.67% | 19.05% | 64.29% | 59.52% |
| CASMI2016FP | 92.91% | 60.10% | 62.99% | 67.19% | 78.74% |
| CASMI2017FP | 100.00% | 45.21% | 45.89% | 72.60% | 76.71% |
| CASMI2022P | 19.88% | 34.16% | 22.36% | 27.33% | 32.30% |
| GNPS-S | 82.90% | 37.82% | 39.90% | 52.85% | 63.73% |
| GNPS-M | 91.75% | 65.46% | 64.43% | 73.71% | 82.47% |
| EMBL-MCF | 17.04% | 7.40% | 9.00% | 17.36% | 47.27% |
| MoNA | 66.67% | 45.61% | 42.98% | 50.88% | 64.04% |
| Mean | 70.74% | 40.91% | 40.44% | 55.01% | 64.65% |
| SD (standard deviation) | 0.3122 | 0.1936 | 0.1994 | 0.2028 | 0.1655 |
|  | GAN-5 | GAN-6 | GAN-7 | GAN-8 | GAN-9 |
| CASMI2016SP | 78.69% | 93.44% | 86.07% | 84.43% | 86.07% |
| CASMI2017SP | 83.33% | 95.24% | 92.86% | 85.71% | 90.48% |
| CASMI2016FP | 81.89% | 82.15% | 88.19% | 87.40% | 87.40% |
| CASMI2017FP | 78.08% | 92.47% | 85.62% | 88.36% | 86.30% |
| CASMI2022P | 31.06% | 36.02% | 39.13% | 37.27% | 37.89% |
| GNPS-S | 61.14% | 74.09% | 73.58% | 77.20% | 75.65% |
| GNPS-M | 75.77% | 89.18% | 83.51% | 85.57% | 79.90% |
| EMBL-MCF | 58.52% | 55.31% | 86.50% | 90.03% | 93.25% |
| MoNA | 71.05% | 71.05% | 78.07% | 75.44% | 77.19% |
| Mean | 68.84% | 76.55% | 79.28% | 79.05% | 79.35% |
| SD (standard deviation) | 0.1662 | 0.2003 | 0.1607 | 0.1641 | 0.1663 |

## 3 Discussion

We present a new method to improve metabolite identification and, based on this method, develop MS2MetGAN, a database-search tool for identifying metabolites from MS/MS spectra. The method represents compound structures and MS/MS spectra as latent numerical vectors learned by autoencoders. It then employs a GAN in which the generator produces latent structure vectors conditioned on spectrum latent vectors. The discriminator learns to distinguish true latent metabolite–spectrum matches (MSMs), which are pairs of latent vectors from experimentally verified metabolites and their corresponding experimental spectra, from decoy latent MSMs formed by pairing latent vectors of synthetic metabolites with the same experimental spectra. The trained discriminator is then used to rank candidate metabolites from a user-specified database and identify the most likely true metabolite.

This method comprises two key steps: (i) encoding compound structures and MS/MS spectra as latent numerical vectors using autoencoders, and (ii) improving metabolite–spectrum match (MSM) identification using a GAN. Representing spectra and structures as vectors simplifies decoy generation, because the GAN generator can produce latent vectors corresponding to synthetic metabolites directly in the learned latent space. Moreover, the discriminator trained with structural isomers from PubChem as negative samples (GAN-0) achieves higher average performance than all baseline tools. In pairwise comparisons, GAN-0 outperforms all baselines except SF-Matching. This strong performance suggests that the learned latent representations preserve key information from both compound structures and MS/MS spectra.

A major limitation of MS2MetGAN is the computational cost of pre-encoding experimental spectra and metabolite candidates with the autoencoders. All user-provided MS/MS spectra must be processed by the spectrum autoencoder in decoder-frozen mode (see the “Autoencoder architectures and training” section for more details). Similarly, each metabolite candidate must be processed by the structure autoencoder in decoder-frozen mode. These requirements impose additional computational overhead on users. One practical solution is to pre-encode all compounds in a user-specified database when the database will be reused across multiple analyses. In this study, we pre-encoded all compounds in MetaCyc (v29.0) and release their latent vectors. Another solution is to leverage parallel computing for large-scale pre-encoding of spectra and compounds, since each spectrum or compound can be processed independently.

MS2MetGAN achieves the best overall performance compared with the baseline tools. Moreover, its identification accuracy is more balanced across benchmarks. For example, although GAN-0 attains 100.00% accuracy on CASMI2017FP with both isomeric and MetaCyc decoys, its accuracy on EMBL-MCF is only 17.04% (isomeric decoys) and 7.07% (MetaCyc decoys). After nine rounds of GAN-based refinement, MS2MetGAN increases the EMBL-MCF accuracy to 93.25% under both decoy settings, while reducing performance on CASMI2017FP to 86.30% (isomeric decoys) and 82.19% (MetaCyc decoys). The main exception is CASMI2022P, where MS2MetGAN achieves 37.89% accuracy with both isomeric and MetaCyc decoys. This result may indicate that metabolites in CASMI2022P exhibit fragmentation patterns that differ from those represented in the training dataset. Notably, MIDAS outperforms the other baseline tools on CASMI2022P under the isomeric-decoy setting and achieves the highest average identification accuracy among baseline methods under the MetaCyc-decoy setting. As the only method in our comparison that does not use machine learning, MIDAS assumes uniform fragmentation behavior across chemical bonds, suggesting that this simplifying assumption can remain effective in challenging identification scenarios. Together, these findings support the rationale for exploring integration of MIDAS to complement machine-learning-based metabolite identification approaches in future work.

## 4 Methods

### 4.1 Autoencoder architectures and training

This study trains two autoencoders separately, one for compound structures and one for MS/MS spectra. Each autoencoder consists of an encoder and a decoder. The compound-structure autoencoder adopts the MassFormer architecture Young et al. (2024). The encoder extracts node, edge, and spatial features and feeds them into a transformer-based network. Its output is mapped to a 1,280-dimensional latent vector via a normalization layer followed by a 10 x 10 fully connected layer. The latent vector is then passed to a decoder comprised of a 12-layer transformer, a normalization layer, and a 10 x 3 linear layer to reconstruct the node features. The MS/MS spectrum autoencoder is designed to preserve key spectral characteristics through linear projection. Each binned spectrum is a 15,000-dimensional vector (see the “Training dataset” section in Supplementary Information for more details). We first reduce it to 7,500 dimensions by summing adjacent elements, and then pass the resulting vector to an encoder with three shared fully connected layers to obtain a 1,500-dimensional latent vector. The use of multiple fully connected layers facilitates the application of dropout during training. The decoder comprises seven linear layers to reconstruct an approximation of the 7,500-dimensional spectrum vector. Hyperbolic tangent (Tanh) activations are used in the first six layers, and a Rectified Linear Unit (ReLU) activation is used in the final layer.

We train both autoencoders using AdamW Loshchilov and Hutter (2019) with a two-stage strategy. In the first stage, we train the full autoencoder (encoder and decoder) on the entire training dataset until performance no longer improves. The resulting structure and spectrum autoencoders are denoted CA1 and MA1, respectively. In the second stage, we further optimize CA1 and MA1 on a per-sample basis with the decoder parameters fixed. Specifically, each training sample is used to fine-tune its own encoder while sharing a common decoder (the decoder learned in stage 1). During preprocessing of the test data, each test compound candidate or MS/MS spectrum similarly fine-tunes its own encoder initialized from CA1 or MA1, respectively, with the decoder frozen. Because the decoders remain fixed in stage 2, the resulting latent codes are comparable and can be used jointly. Finally, all layers in the spectrum autoencoder apply dropout with probability 1e-4 during training.

### 4.2 GAN architecture and training

A GAN consists of a generator and a discriminator. In this study, the generator takes a spectrum latent code as input and outputs a latent code representing a compound structure. The generator comprises three linear layers with ReLU activations. The discriminator takes as input the concatenation of a paired spectrum latent code and compound latent code. For a true metabolite–spectrum match (MSM), the target output is 1. For a decoy MSM, the target output is 0. The discriminator comprises a 16-layer transformer followed by a normalization layer, a shared fully connected layer, and a final linear layer with a ReLU activation.

Both the generator and discriminator are trained using AdamW Loshchilov and Hutter (2019). In the initial round (round 0), we train only the discriminator to distinguish true MSMs from decoy MSMs, where decoy compound latent codes are derived from PubChem isomers (see the “Training dataset” section in Supplementary Information for more details). Training stops when discriminator accuracy reaches 99%. The resulting discriminator is denoted GAN-0. Starting from round 1, we alternately train the generator and discriminator. The generator is trained to produce a synthetic compound latent vector conditioned on each input spectrum latent vector.
For all rounds except the final round, generator training stops when 99% of generated input–output pairs fool the discriminator from the previous round. In the final round, the generator achieves a fooling rate of 98.75%. In the same round, the discriminator is trained to distinguish true MSMs from decoy MSMs, where decoy compound latent codes are generated by the current-round generator. Discriminator training stops when accuracy reaches 99%. We repeat this procedure through round 9. The discriminator trained in round k(k=1,2,...,9) is denoted GAN-k, and GAN-9 corresponds to MS2MetGAN.

## 5 Conclusion

In this study, we present a new database-search approach for identifying metabolites from MS/MS spectra. Our method encodes metabolite structures and MS/MS spectra into latent vectors using separate autoencoders, enabling scoring to be performed directly in the latent domain. We then use adversarial training to generate informative decoy metabolite latents and to strengthen the discriminator used for metabolite–spectrum matching. Building on this framework, we develop MS2MetGAN, our database-search tool for metabolite identification. By improving the quality of negative examples and refining the matching score, MS2MetGAN improves overall ranking performance and outperforms existing metabolite identification methods on average across all benchmarks.

#### Supplementary information

Supplementary Information is provided as a separate PDF.

#### Acknowledgements

This work was performed with partial support from the National Science Foundation under Grant No. 2053286 and from the National Artificial Intelligence Research Resource (NAIRR) Pilot under Grant No. NAIRR240213.

#### Web Server

http://bioinfo3.research.utc.edu/MS2MetGan/

## References

[References removed]

## Supplementary Information for: 
MS2MetGAN: Latent-space adversarial training for metabolite–spectrum matching in MS/MS database search

## 1 Supplementary Text

### 1.1 Datasets and data preprocessing

#### 1.1.1 Training dataset

To train MS2MetGAN, we extract 51,934 [M+H]^+ MS/MS spectra and their associated metabolite information from the MassBank of North America (MoNA). Spectra corresponding to the same metabolite are combined by concatenating their peak lists (i.e., appending peaks without merging or summing intensities). After this consolidation, the dataset contains 10,566 spectra. To convert spectra into bin-based embeddings, we partition each spectrum into m/z bins of width 0.1 over the range m/z ≤ 1500. Peaks with m/z>1500 are ignored. For each bin, the intensity is set to 0 if no peak falls within the bin. Otherwise, the intensities of all peaks in that bin are summed to obtain the bin intensity. The resulting bin-intensity vector is then normalized to the range [0,1]. To construct negative samples for initial discriminator training, we retrieved one structural isomer decoy per spectrum from PubChem. For each spectrum’s associated metabolite, PubChem was queried for a compound with the same chemical formula and a MACCS key fingerprint similarity no more than 0.75. Each decoy was paired with the corresponding true standard spectrum for initial training of the discriminator.

#### 1.1.2 Test datasets

This study uses widely adopted public test datasets of MS/MS spectra acquired in positive ion mode ([M+H]^+) and their associated compounds to evaluate existing metabolite identification tools and our approach. CASMI contests provide public standard MS/MS spectra with associated compound annotations. We use the positive-ion datasets from CASMI 2016, CASMI 2017, and CASMI 2022, referred to as CASMI2016FP, CASMI2017FP, and CASMI2022P, respectively. Notably, we remove 16 spectra from CASMI2022 because their associated compounds appear in the training dataset. SF-Matching Li et al. (2020) evaluates on subsets of CASMI2016FP and CASMI2017FP, denoted CASMI2016SP and CASMI2017SP. Therefore, we also include these two benchmark sets. SF-Matching Li et al. (2020) and MolDiscovery Cao et al. (2021) additionally evaluate on positive-ion datasets from GNPS Wang et al. (2016), referred to as GNPS-S and GNPS-M, respectively. We include both in our evaluation. Finally, we use the EMBL-MCF and MoNA benchmarks, which are also employed by SF-Matching Li et al. (2020) and MolDiscovery Cao et al. (2021), respectively. There is no spectra and associated compounds overlap between the training and test datasets. This study does not merge test MS/MS spectra. All test spectra are binned using the same procedure as for the training spectra.

As for each test benchmark, this study uses two compound databases. The first database includes all compounds in MetaCyc (v29.0) together with the true compounds in the benchmark set. The second database contains the true compounds and their isomer decoys. For each spectrum, we query PubChem for isomeric compounds with the same chemical formula as the corresponding true compound, filter out candidates with a MACCS key fingerprint similarity greater than 0.75, and then retain up to ten remaining isomers per true compound. This similarity threshold is consistent with the criterion used to construct decoys in the training dataset.

#### 1.1.3 Baseline tools

Our evaluation focuses on tools that use a database-search strategy. Most recent database-search–based methods incorporate machine-learning models to improve candidate ranking. MAGMa Ridder et al. (2012) scores metabolite–spectrum matches using a fragmentation-based scoring scheme with predefined penalty parameters. MAGMa+ Verdegem et al. (2016) optimizes selected penalty parameters and employs random forest classifiers to further improve identification performance. MetFrag Ruttkies et al. (2019) scores metabolite–spectrum matches by enumerating plausible fragments of each candidate compound and matching them to peaks in the spectrum. It then refines these scores using probabilities of fragment and neutral-loss fingerprints conditioned on mass-to-charge ratios, learned from reference metabolite–spectrum pairs. CSI:FingerID Dührkop et al. (2015) uses a set of support vector machines to predict a molecular fingerprint from an MS/MS spectrum and its inferred fragmentation tree. Candidate metabolites are then scored by comparing their structural fingerprints to the predicted fingerprint, and this similarity defines the metabolite–spectrum match score. CSI:FingerID is implemented and deployed within SIRIUS Dührkop et al. (2019). SF-Matching Li et al. (2020) trains random forest models that, from the chemical fingerprint of a candidate metabolite, estimate the probabilities of observing specific fragment peaks. Metabolite–spectrum matches are then scored by summing the experimental peak intensities weighted by these predicted peak probabilities. CFM-ID Wang et al. (2021) enumerates plausible fragments of a given metabolite and encodes each fragment using atom-level, bond-level, and topological features. These feature representations are fed into a neural network that learns a mapping from molecular fragment characteristics to the likelihood that each fragment will appear in an MS/MS spectrum. The trained model is then used to score metabolite–spectrum matches based on the agreement between predicted and observed fragment ions. MolDiscovery Cao et al. (2021) learns a probabilistic fragmentation model from known small-molecule–spectrum pairs and then applies this model to compute likelihood-based scores for metabolite–spectrum matches. However, MolDiscovery is currently not available with public source code or batch-processing support needed for large-scale evaluation. Therefore, this study excludes MolDiscovery from the performance comparison. CMSSP Chen et al. (2024) encodes molecular structures and MS/MS spectra as numerical vectors using a graph neural network–based structure encoder (augmented with molecular fingerprints) and a Transformer-based spectrum encoder, respectively. The resulting embeddings are passed through small projection networks, and dot products between the projected spectrum and structure embeddings form a similarity matrix on which a contrastive loss is applied during training. At inference, these similarities are then used to score metabolite–spectrum pairs. More recent representation-learning methods embed molecular structures and spectra into a shared space. CSU-MS2 Xie et al. (2025) employs dedicated spectral and molecular encoders to represent MS/MS spectra and molecular structures, respectively, with both encoders incorporating External Space Attention Aggregation modules to better align the two modalities. The model uses contrastive learning to train numerical embeddings for spectra and candidate metabolites. At inference time, metabolite–spectrum matches are scored by computing the cosine similarity between their embeddings, and the final score is obtained by aggregating similarities from models trained for different collision-energy settings. One notable exception is MIDAS Wang et al. (2014), whose scoring model does not use machine learning. MIDAS constructs a three-level fragmentation tree by systematically disconnecting each linear bond and cleaving open each ring (excluding bonds involving hydrogen). For each fragment, all possible fragment–peak matches are scored, and the metabolite–spectrum match score is obtained by summing, over all peaks, the highest-scoring fragment–peak match.

## 2 Supplementary Tables

Table S1: Distribution of the true-compound rank in MIDAS database searches against MetaCyc across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 111 | 37 | 324 | 98 | 111 |
| rank 2 | 5 | 1 | 27 | 7 | 24 |
| rank 3 | 3 | 0 | 12 | 9 | 9 |
| rank 4 | 0 | 1 | 3 | 9 | 6 |
| rank 5 | 0 | 1 | 3 | 6 | 1 |
| ranks ≥ 6 | 3 | 2 | 12 | 17 | 10 |
| top 1 | 90.98% | 88.10% | 85.04% | 67.12% | 68.94% |
| top 2 | 95.08% | 90.48% | 92.13% | 71.92% | 83.85% |
| top 5 | 97.54% | 95.24% | 96.85% | 88.36% | 93.79% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 106 | 142 | 166 | 141 |  |
| rank 2 | 30 | 25 | 39 | 29 |  |
| rank 3 | 11 | 5 | 19 | 11 |  |
| rank 4 | 11 | 1 | 14 | 0 |  |
| rank 5 | 3 | 3 | 7 | 5 |  |
| ranks ≥ 6 | 32 | 18 | 66 | 156 |  |
| top 1 | 54.92% | 73.20% | 53.38% | 41.23% |  |
| top 2 | 70.47% | 86.08% | 65.92% | 49.71% |  |
| top 5 | 83.42% | 90.72% | 78.78% | 54.39% |  |

Table S2: Distribution of the true-compound rank in SF-Matching database searches against MetaCyc across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 121 | 35 | 374 | 90 | 94 |
| rank 2 | 0 | 4 | 1 | 20 | 30 |
| rank 3 | 0 | 0 | 3 | 8 | 18 |
| rank 4 | 0 | 1 | 0 | 5 | 5 |
| rank 5 | 0 | 2 | 1 | 6 | 4 |
| ranks ≥ 6 | 1 | 0 | 2 | 17 | 10 |
| top 1 | 99.18% | 83.33% | 98.16% | 61.64% | 58.39% |
| top 2 | 99.18% | 92.86% | 98.43% | 75.34% | 77.02% |
| top 5 | 99.18% | 100.00% | 99.48% | 88.36% | 93.79% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 85 | 179 | 65 | 117 |  |
| rank 2 | 8 | 3 | 2 | 12 |  |
| rank 3 | 9 | 1 | 3 | 12 |  |
| rank 4 | 2 | 3 | 5 | 7 |  |
| rank 5 | 7 | 1 | 0 | 9 |  |
| ranks ≥ 6 | 82 | 7 | 236 | 185 |  |
| top 1 | 44.04% | 92.27% | 20.90% | 34.21% |  |
| top 2 | 48.19% | 93.81% | 21.54% | 37.72% |  |
| top 5 | 57.51% | 96.39% | 24.12% | 45.91% |  |

Table S3: Distribution of the true-compound rank in MAGMA+ database searches against MetaCyc across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 67 | 25 | 218 | 75 | 87 |
| rank 2 | 10 | 5 | 40 | 17 | 25 |
| rank 3 | 2 | 2 | 12 | 7 | 14 |
| rank 4 | 1 | 0 | 2 | 4 | 8 |
| rank 5 | 1 | 0 | 13 | 3 | 3 |
| ranks ≥ 6 | 41 | 10 | 96 | 40 | 24 |
| top 1 | 54.92% | 59.52% | 57.22% | 51.37% | 54.04% |
| top 2 | 63.11% | 71.43% | 67.72% | 63.01% | 69.57% |
| top 5 | 66.39% | 76.19% | 74.80% | 72.60% | 85.09% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 59 | 104 | 65 | 111 |  |
| rank 2 | 25 | 37 | 31 | 27 |  |
| rank 3 | 9 | 15 | 24 | 14 |  |
| rank 4 | 6 | 9 | 10 | 11 |  |
| rank 5 | 8 | 9 | 16 | 10 |  |
| ranks ≥ 6 | 86 | 20 | 165 | 169 |  |
| top 1 | 30.57% | 53.61% | 20.90% | 32.46% |  |
| top 2 | 43.52% | 72.68% | 30.87% | 40.35% |  |
| top 5 | 55.44% | 89.69% | 46.95% | 50.58% |  |

Table S4: Distribution of the true-compound rank in CSI:FingerID database searches against MetaCyc across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 73 | 27 | 331 | 45 | 125 |
| rank 2 | 0 | 2 | 32 | 14 | 11 |
| rank 3 | 0 | 2 | 3 | 17 | 4 |
| rank 4 | 0 | 0 | 3 | 4 | 3 |
| rank 5 | 0 | 1 | 1 | 5 | 1 |
| ranks ≥ 6 | 49 | 10 | 11 | 61 | 17 |
| top 1 | 59.84% | 64.29% | 86.88% | 30.82% | 77.64% |
| top 2 | 59.84% | 69.05% | 95.28% | 40.41% | 84.47% |
| top 5 | 59.84% | 76.19% | 97.11% | 58.22% | 89.44% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 67 | 44 | 156 | 68 |  |
| rank 2 | 9 | 22 | 14 | 85 |  |
| rank 3 | 2 | 4 | 6 | 32 |  |
| rank 4 | 3 | 3 | 3 | 7 |  |
| rank 5 | 1 | 0 | 2 | 5 |  |
| ranks ≥ 6 | 111 | 121 | 130 | 145 |  |
| top 1 | 34.72% | 22.68% | 50.16% | 19.88% |  |
| top 2 | 39.38% | 34.02% | 54.66% | 44.74% |  |
| top 5 | 42.49% | 37.63% | 58.20% | 57.60% |  |

Table S5: Distribution of the true-compound rank in CFM-ID database searches against MetaCyc across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 85 | 26 | 253 | 62 | 106 |
| rank 2 | 14 | 5 | 53 | 28 | 28 |
| rank 3 | 6 | 3 | 27 | 12 | 6 |
| rank 4 | 6 | 2 | 17 | 10 | 6 |
| rank 5 | 4 | 1 | 8 | 9 | 5 |
| ranks ≥ 6 | 7 | 5 | 23 | 25 | 10 |
| top 1 | 69.67% | 61.90% | 66.40% | 42.47% | 65.84% |
| top 2 | 81.15% | 73.81% | 80.31% | 61.64% | 83.23% |
| top 5 | 94.26% | 88.10% | 93.96% | 82.88% | 93.79% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 16 | 58 | 26 | 23 |  |
| rank 2 | 19 | 17 | 18 | 6 |  |
| rank 3 | 8 | 9 | 13 | 8 |  |
| rank 4 | 5 | 8 | 7 | 6 |  |
| rank 5 | 3 | 3 | 8 | 4 |  |
| ranks ≥ 6 | 142 | 99 | 239 | 295 |  |
| top 1 | 8.29% | 29.90% | 8.36% | 6.73% |  |
| top 2 | 18.13% | 38.66% | 14.15% | 8.48% |  |
| top 5 | 26.42% | 48.97% | 23.15% | 13.74% |  |

Table S6: Distribution of the true-compound rank in MetFrag database searches against MetaCyc across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 52 | 11 | 129 | 26 | 105 |
| rank 2 | 14 | 2 | 44 | 7 | 25 |
| rank 3 | 4 | 5 | 18 | 10 | 12 |
| rank 4 | 4 | 4 | 12 | 8 | 6 |
| rank 5 | 5 | 2 | 11 | 4 | 2 |
| ranks ≥ 6 | 43 | 18 | 167 | 91 | 11 |
| top 1 | 42.62% | 26.19% | 33.86% | 17.81% | 65.22% |
| top 2 | 54.10% | 30.95% | 45.41% | 22.60% | 80.75% |
| top 5 | 64.75% | 57.14% | 56.17% | 37.67% | 93.17% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 13 | 33 | 8 | 13 |  |
| rank 2 | 1 | 14 | 12 | 7 |  |
| rank 3 | 3 | 11 | 9 | 3 |  |
| rank 4 | 3 | 9 | 1 | 2 |  |
| rank 5 | 2 | 6 | 4 | 4 |  |
| ranks ≥ 6 | 171 | 121 | 277 | 313 |  |
| top 1 | 6.74% | 17.01% | 2.57% | 3.80% |  |
| top 2 | 7.25% | 24.23% | 6.43% | 5.85% |  |
| top 5 | 11.40% | 37.63% | 10.93% | 8.48% |  |

Table S7: Distribution of the true-compound rank in CMSSP database searches against MetaCyc across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 108 | 39 | 324 | 110 | 72 |
| rank 2 | 10 | 0 | 29 | 10 | 25 |
| rank 3 | 0 | 1 | 5 | 6 | 8 |
| rank 4 | 0 | 1 | 7 | 0 | 9 |
| rank 5 | 1 | 0 | 5 | 1 | 4 |
| ranks ≥ 6 | 3 | 1 | 11 | 19 | 43 |
| top 1 | 88.52% | 92.86% | 85.04% | 75.34% | 44.72% |
| top 2 | 96.72% | 92.86% | 92.65% | 82.19% | 60.25% |
| top 5 | 97.54% | 97.62% | 97.11% | 86.99% | 73.29% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 36 | 166 | 35 | 23 |  |
| rank 2 | 8 | 9 | 33 | 6 |  |
| rank 3 | 6 | 2 | 10 | 2 |  |
| rank 4 | 3 | 0 | 19 | 3 |  |
| rank 5 | 0 | 0 | 8 | 2 |  |
| ranks ≥ 6 | 140 | 17 | 206 | 306 |  |
| top 1 | 18.65% | 85.57% | 11.25% | 6.73% |  |
| top 2 | 22.80% | 90.21% | 21.86% | 8.48% |  |
| top 5 | 27.46% | 91.24% | 33.76% | 10.53% |  |

Table S8: Distribution of the true-compound rank in CSU-MS2 database searches against MetaCyc across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 32 | 23 | 93 | 44 | 67 |
| rank 2 | 20 | 7 | 56 | 31 | 27 |
| rank 3 | 10 | 4 | 43 | 12 | 15 |
| rank 4 | 11 | 3 | 32 | 10 | 11 |
| rank 5 | 4 | 0 | 27 | 15 | 11 |
| ranks ≥ 6 | 45 | 5 | 130 | 34 | 30 |
| top 1 | 26.23% | 54.76% | 24.41% | 30.14% | 41.61% |
| top 2 | 42.62% | 71.43% | 39.11% | 51.37% | 58.39% |
| top 5 | 63.11% | 88.10% | 65.88% | 76.71% | 81.37% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 83 | 86 | 69 | 195 |  |
| rank 2 | 27 | 36 | 28 | 41 |  |
| rank 3 | 17 | 17 | 26 | 21 |  |
| rank 4 | 12 | 17 | 27 | 20 |  |
| rank 5 | 8 | 7 | 23 | 6 |  |
| ranks ≥ 6 | 46 | 31 | 138 | 59 |  |
| top 1 | 43.01% | 44.33% | 22.19% | 57.02% |  |
| top 2 | 56.99% | 62.89% | 31.19% | 69.01% |  |
| top 5 | 76.17% | 84.02% | 55.63% | 82.75% |  |

Table S9: Distribution of the true-compound rank in MS2MetGAN database searches against MetaCyc across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 100 | 37 | 326 | 120 | 61 |
| rank 2 | 0 | 0 | 0 | 1 | 21 |
| rank 3 | 0 | 0 | 0 | 0 | 24 |
| rank 4 | 0 | 0 | 0 | 0 | 8 |
| rank 5 | 0 | 0 | 0 | 0 | 13 |
| ranks ≥ 6 | 22 | 5 | 55 | 25 | 34 |
| top 1 | 81.97% | 88.10% | 85.56% | 82.19% | 37.89% |
| top 2 | 81.97% | 88.10% | 85.56% | 82.88% | 50.93% |
| top 5 | 81.97% | 88.10% | 85.56% | 82.88% | 78.88% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 141 | 140 | 290 | 249 |  |
| rank 2 | 0 | 1 | 0 | 3 |  |
| rank 3 | 0 | 2 | 0 | 3 |  |
| rank 4 | 0 | 0 | 0 | 3 |  |
| rank 5 | 0 | 1 | 0 | 9 |  |
| ranks ≥ 6 | 52 | 50 | 21 | 75 |  |
| top 1 | 73.06% | 72.16% | 93.25% | 72.81% |  |
| top 2 | 73.06% | 72.68% | 93.25% | 73.68% |  |
| top 5 | 73.06% | 74.23% | 93.25% | 78.07% |  |

Table S10: Distribution of the true-compound rank in MIDAS database searches against isomer decoys across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 67 | 24 | 208 | 58 | 69 |
| rank 2 | 16 | 4 | 39 | 17 | 12 |
| rank 3 | 8 | 5 | 28 | 12 | 8 |
| rank 4 | 3 | 1 | 13 | 10 | 10 |
| rank 5 | 6 | 0 | 23 | 6 | 9 |
| ranks ≥ 6 | 22 | 8 | 70 | 43 | 53 |
| top 1 | 54.92% | 57.14% | 54.59% | 39.73% | 42.86% |
| top 2 | 68.03% | 66.67% | 64.83% | 51.37% | 50.31% |
| top 5 | 81.97% | 80.95% | 81.63% | 70.55% | 67.08% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 78 | 93 | 135 | 89 |  |
| rank 2 | 25 | 21 | 61 | 24 |  |
| rank 3 | 21 | 14 | 28 | 13 |  |
| rank 4 | 13 | 5 | 30 | 5 |  |
| rank 5 | 9 | 6 | 10 | 3 |  |
| ranks ≥ 6 | 47 | 55 | 47 | 208 |  |
| top 1 | 40.41% | 47.94% | 43.41% | 26.02% |  |
| top 2 | 53.37% | 58.76% | 63.02% | 33.04% |  |
| top 5 | 75.65% | 71.65% | 84.89% | 39.18% |  |

Table S11: Distribution of the true-compound rank in SF-Matching database searches against isomer decoys across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 120 | 34 | 363 | 88 | 55 |
| rank 2 | 0 | 4 | 9 | 12 | 15 |
| rank 3 | 0 | 1 | 3 | 7 | 12 |
| rank 4 | 1 | 1 | 2 | 4 | 6 |
| rank 5 | 0 | 1 | 1 | 4 | 6 |
| ranks ≥ 6 | 1 | 1 | 3 | 31 | 67 |
| top 1 | 98.36% | 80.95% | 95.28% | 60.27% | 34.16% |
| top 2 | 98.36% | 90.48% | 97.64% | 68.49% | 43.48% |
| top 5 | 99.18% | 97.62% | 99.21% | 78.77% | 58.39% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 125 | 182 | 127 | 171 |  |
| rank 2 | 3 | 3 | 3 | 11 |  |
| rank 3 | 3 | 2 | 2 | 10 |  |
| rank 4 | 4 | 0 | 3 | 5 |  |
| rank 5 | 2 | 0 | 3 | 8 |  |
| ranks ≥ 6 | 56 | 7 | 173 | 137 |  |
| top 1 | 64.77% | 93.81% | 40.84% | 50.00% |  |
| top 2 | 66.32% | 95.36% | 41.80% | 53.22% |  |
| top 5 | 70.98% | 96.39% | 44.37% | 59.94% |  |

Table S12: Distribution of the true-compound rank in MAGMA+ database searches against isomer decoys across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 40 | 13 | 126 | 40 | 48 |
| rank 2 | 14 | 4 | 46 | 12 | 12 |
| rank 3 | 6 | 5 | 25 | 15 | 10 |
| rank 4 | 6 | 0 | 18 | 7 | 9 |
| rank 5 | 1 | 1 | 18 | 6 | 7 |
| ranks ≥ 6 | 55 | 19 | 148 | 66 | 75 |
| top 1 | 32.79% | 30.95% | 33.07% | 27.40% | 29.81% |
| top 2 | 44.26% | 40.48% | 45.14% | 35.62% | 37.27% |
| top 5 | 54.92% | 54.76% | 61.15% | 54.79% | 53.42% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 32 | 59 | 41 | 76 |  |
| rank 2 | 11 | 22 | 24 | 15 |  |
| rank 3 | 7 | 10 | 15 | 5 |  |
| rank 4 | 12 | 3 | 19 | 6 |  |
| rank 5 | 5 | 11 | 13 | 8 |  |
| ranks ≥ 6 | 126 | 89 | 199 | 232 |  |
| top 1 | 16.58% | 30.41% | 13.18% | 22.22% |  |
| top 2 | 22.28% | 41.75% | 20.90% | 26.61% |  |
| top 5 | 34.72% | 54.12% | 36.01% | 32.16% |  |

Table S13: Distribution of the true-compound rank in CSI:FingerID database searches against isomer decoys across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 71 | 29 | 320 | 46 | 47 |
| rank 2 | 1 | 0 | 13 | 4 | 12 |
| rank 3 | 0 | 0 | 3 | 1 | 5 |
| rank 4 | 0 | 0 | 3 | 1 | 5 |
| rank 5 | 0 | 0 | 0 | 2 | 4 |
| ranks ≥ 6 | 50 | 13 | 42 | 92 | 88 |
| top 1 | 58.20% | 69.05% | 83.99% | 31.51% | 29.19% |
| top 2 | 59.02% | 69.05% | 87.40% | 34.25% | 36.65% |
| top 5 | 59.02% | 69.05% | 88.98% | 36.99% | 45.34% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 67 | 42 | 204 | 62 |  |
| rank 2 | 2 | 2 | 12 | 47 |  |
| rank 3 | 3 | 2 | 3 | 22 |  |
| rank 4 | 3 | 0 | 3 | 2 |  |
| rank 5 | 1 | 0 | 3 | 2 |  |
| ranks ≥ 6 | 117 | 148 | 86 | 207 |  |
| top 1 | 34.72% | 21.65% | 65.59% | 18.13% |  |
| top 2 | 35.75% | 22.68% | 69.45% | 31.87% |  |
| top 5 | 39.38% | 23.71% | 72.35% | 39.47% |  |

Table S14: Distribution of the true-compound rank in CFM-ID database searches against isomer decoys across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 75 | 19 | 219 | 62 | 56 |
| rank 2 | 10 | 7 | 33 | 20 | 14 |
| rank 3 | 8 | 2 | 25 | 6 | 6 |
| rank 4 | 4 | 0 | 17 | 3 | 6 |
| rank 5 | 7 | 1 | 11 | 6 | 5 |
| ranks ≥ 6 | 18 | 13 | 76 | 49 | 74 |
| top 1 | 61.48% | 45.24% | 57.48% | 42.47% | 34.78% |
| top 2 | 69.67% | 61.90% | 66.14% | 56.16% | 43.48% |
| top 5 | 85.25% | 69.05% | 80.05% | 66.44% | 54.04% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 139 | 74 | 168 | 214 |  |
| rank 2 | 25 | 20 | 55 | 20 |  |
| rank 3 | 13 | 22 | 32 | 24 |  |
| rank 4 | 5 | 11 | 19 | 9 |  |
| rank 5 | 2 | 7 | 12 | 8 |  |
| ranks ≥ 6 | 9 | 60 | 25 | 67 |  |
| top 1 | 72.02% | 38.14% | 54.02% | 62.57% |  |
| top 2 | 84.97% | 48.45% | 71.70% | 68.42% |  |
| top 5 | 95.34% | 69.07% | 91.96% | 80.41% |  |

Table S15: Distribution of the true-compound rank in MetFrag database searches against isomer decoys across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 63 | 13 | 194 | 71 | 62 |
| rank 2 | 13 | 0 | 49 | 16 | 21 |
| rank 3 | 11 | 2 | 32 | 12 | 13 |
| rank 4 | 1 | 2 | 16 | 10 | 11 |
| rank 5 | 2 | 1 | 17 | 7 | 5 |
| ranks ≥ 6 | 32 | 24 | 73 | 30 | 49 |
| top 1 | 51.64% | 30.95% | 50.92% | 48.63% | 38.51% |
| top 2 | 62.30% | 30.95% | 63.78% | 59.59% | 51.55% |
| top 5 | 73.77% | 42.86% | 80.84% | 79.45% | 69.57% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 41 | 87 | 67 | 89 |  |
| rank 2 | 6 | 23 | 11 | 25 |  |
| rank 3 | 3 | 18 | 12 | 18 |  |
| rank 4 | 1 | 9 | 13 | 9 |  |
| rank 5 | 1 | 11 | 3 | 5 |  |
| ranks ≥ 6 | 141 | 46 | 205 | 196 |  |
| top 1 | 21.24% | 44.85% | 21.54% | 26.02% |  |
| top 2 | 24.35% | 56.70% | 25.08% | 33.33% |  |
| top 5 | 26.94% | 76.29% | 34.08% | 42.69% |  |

Table S16: Distribution of the true-compound rank in CMSSP database searches against isomer decoys across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 109 | 25 | 342 | 117 | 39 |
| rank 2 | 7 | 15 | 18 | 6 | 27 |
| rank 3 | 0 | 2 | 7 | 7 | 11 |
| rank 4 | 1 | 0 | 2 | 2 | 8 |
| rank 5 | 1 | 0 | 2 | 3 | 3 |
| ranks ≥ 6 | 4 | 0 | 10 | 11 | 73 |
| top 1 | 89.34% | 59.52% | 89.76% | 80.14% | 24.22% |
| top 2 | 95.08% | 95.24% | 94.49% | 84.25% | 40.99% |
| top 5 | 96.72% | 100.00% | 97.38% | 92.47% | 54.66% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 46 | 154 | 78 | 29 |  |
| rank 2 | 26 | 10 | 39 | 9 |  |
| rank 3 | 12 | 0 | 37 | 5 |  |
| rank 4 | 8 | 2 | 26 | 0 |  |
| rank 5 | 16 | 0 | 20 | 1 |  |
| ranks ≥ 6 | 85 | 28 | 111 | 298 |  |
| top 1 | 23.83% | 79.38% | 25.08% | 8.48% |  |
| top 2 | 37.31% | 84.54% | 37.62% | 11.11% |  |
| top 5 | 55.96% | 85.57% | 64.31% | 12.87% |  |

Table S17: Distribution of the true-compound rank in CSU-MS2 database searches against isomer decoys across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 9 | 7 | 29 | 30 | 19 |
| rank 2 | 13 | 2 | 21 | 7 | 7 |
| rank 3 | 7 | 4 | 21 | 7 | 14 |
| rank 4 | 7 | 5 | 21 | 12 | 6 |
| rank 5 | 3 | 3 | 19 | 8 | 12 |
| ranks ≥ 6 | 83 | 21 | 270 | 82 | 103 |
| top 1 | 7.38% | 16.67% | 7.61% | 20.55% | 11.80% |
| top 2 | 18.03% | 21.43% | 13.12% | 25.34% | 16.15% |
| top 5 | 31.97% | 50.00% | 29.13% | 43.84% | 36.02% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 56 | 56 | 69 | 196 |  |
| rank 2 | 35 | 16 | 52 | 38 |  |
| rank 3 | 32 | 14 | 27 | 12 |  |
| rank 4 | 13 | 9 | 35 | 12 |  |
| rank 5 | 15 | 9 | 25 | 12 |  |
| ranks ≥ 6 | 42 | 90 | 103 | 72 |  |
| top 1 | 29.02% | 28.87% | 22.19% | 57.31% |  |
| top 2 | 47.15% | 37.11% | 38.91% | 68.42% |  |
| top 5 | 78.24% | 53.61% | 66.88% | 78.95% |  |

Table S18: Distribution of the true-compound rank in MS2MetGAN database searches against isomer decoys across benchmark spectra datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 105 | 38 | 333 | 126 | 61 |
| rank 2 | 1 | 1 | 1 | 2 | 13 |
| rank 3 | 2 | 0 | 2 | 0 | 9 |
| rank 4 | 0 | 0 | 1 | 0 | 8 |
| rank 5 | 2 | 0 | 5 | 0 | 4 |
| ranks ≥ 6 | 12 | 3 | 39 | 18 | 66 |
| top 1 | 86.07% | 90.48% | 87.40% | 86.30% | 37.89% |
| top 2 | 86.89% | 92.86% | 87.66% | 87.67% | 45.96% |
| top 5 | 90.16% | 92.86% | 89.76% | 87.67% | 59.01% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 146 | 155 | 290 | 264 |  |
| rank 2 | 8 | 2 | 3 | 9 |  |
| rank 3 | 4 | 4 | 2 | 9 |  |
| rank 4 | 5 | 4 | 0 | 0 |  |
| rank 5 | 1 | 4 | 0 | 15 |  |
| ranks ≥ 6 | 29 | 25 | 16 | 45 |  |
| top 1 | 75.65% | 79.90% | 93.25% | 77.19% |  |
| top 2 | 79.79% | 80.93% | 94.21% | 79.82% |  |
| top 5 | 84.97% | 87.11% | 94.86% | 86.84% |  |

Table S19: Distribution of the true-compound rank in GAN-0 database searches against MetaCyc across benchmark spectral datasets (GAN-0 is trained using structural isomers from PubChem as negative samples)

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 98 | 22 | 347 | 146 | 54 |
| rank 2 | 0 | 0 | 0 | 0 | 30 |
| rank 3 | 0 | 0 | 1 | 0 | 18 |
| rank 4 | 0 | 0 | 3 | 0 | 10 |
| rank 5 | 1 | 0 | 1 | 0 | 15 |
| ranks ≥ 6 | 23 | 20 | 29 | 0 | 34 |
| top 1 | 80.33% | 52.38% | 91.08% | 100.00% | 33.54% |
| top 2 | 80.33% | 52.38% | 91.08% | 100.00% | 52.17% |
| top 5 | 81.15% | 52.38% | 92.39% | 100.00% | 78.88% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 191 | 188 | 22 | 222 |  |
| rank 2 | 0 | 0 | 7 | 12 |  |
| rank 3 | 0 | 0 | 6 | 0 |  |
| rank 4 | 0 | 0 | 6 | 0 |  |
| rank 5 | 0 | 0 | 4 | 0 |  |
| ranks ≥ 6 | 2 | 6 | 266 | 108 |  |
| top 1 | 98.96% | 96.91% | 7.07% | 64.91% |  |
| top 2 | 98.96% | 96.91% | 9.32% | 68.42% |  |
| top 5 | 98.96% | 96.91% | 14.47% | 68.42% |  |

Table S20: Distribution of the true-compound rank in GAN-1 database searches against MetaCyc across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 60 | 14 | 164 | 77 | 77 |
| rank 2 | 2 | 0 | 11 | 2 | 22 |
| rank 3 | 0 | 0 | 2 | 1 | 21 |
| rank 4 | 2 | 0 | 2 | 0 | 5 |
| rank 5 | 0 | 0 | 0 | 1 | 7 |
| ranks ≥ 6 | 58 | 28 | 202 | 65 | 29 |
| top 1 | 49.18% | 33.33% | 43.04% | 52.74% | 47.83% |
| top 2 | 50.82% | 33.33% | 45.93% | 54.11% | 61.49% |
| top 5 | 52.46% | 33.33% | 46.98% | 55.48% | 81.99% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 83 | 121 | 15 | 135 |  |
| rank 2 | 3 | 3 | 2 | 9 |  |
| rank 3 | 1 | 1 | 2 | 9 |  |
| rank 4 | 1 | 2 | 1 | 0 |  |
| rank 5 | 2 | 1 | 1 | 0 |  |
| ranks ≥ 6 | 103 | 66 | 290 | 189 |  |
| top 1 | 43.01% | 62.37% | 4.82% | 39.47% |  |
| top 2 | 44.56% | 63.92% | 5.47% | 42.11% |  |
| top 5 | 46.63% | 65.98% | 6.75% | 44.74% |  |

Table S21: Distribution of the true-compound rank in GAN-2 database searches against MetaCyc across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 80 | 26 | 278 | 106 | 54 |
| rank 2 | 0 | 0 | 3 | 0 | 29 |
| rank 3 | 0 | 0 | 1 | 0 | 18 |
| rank 4 | 0 | 1 | 1 | 1 | 10 |
| rank 5 | 0 | 0 | 1 | 0 | 19 |
| ranks ≥ 6 | 42 | 15 | 97 | 39 | 31 |
| top 1 | 65.57% | 61.90% | 72.97% | 72.60% | 33.54% |
| top 2 | 65.57% | 61.90% | 73.75% | 72.60% | 51.55% |
| top 5 | 65.57% | 64.29% | 74.54% | 73.29% | 80.75% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 130 | 144 | 110 | 165 |  |
| rank 2 | 3 | 2 | 1 | 9 |  |
| rank 3 | 0 | 0 | 0 | 0 |  |
| rank 4 | 0 | 1 | 2 | 6 |  |
| rank 5 | 0 | 3 | 2 | 3 |  |
| ranks ≥ 6 | 60 | 44 | 196 | 159 |  |
| top 1 | 67.36% | 74.23% | 35.37% | 48.25% |  |
| top 2 | 68.91% | 75.26% | 35.69% | 50.88% |  |
| top 5 | 68.91% | 77.32% | 36.98% | 53.51% |  |

Table S22: Distribution of the true-compound rank in GAN-3 database searches against MetaCyc across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 75 | 26 | 249 | 101 | 57 |
| rank 2 | 1 | 0 | 1 | 0 | 28 |
| rank 3 | 0 | 0 | 1 | 0 | 21 |
| rank 4 | 0 | 0 | 1 | 1 | 17 |
| rank 5 | 0 | 0 | 1 | 0 | 6 |
| ranks ≥ 6 | 46 | 16 | 128 | 44 | 32 |
| top 1 | 61.48% | 61.90% | 65.35% | 69.18% | 35.40% |
| top 2 | 62.30% | 61.90% | 65.62% | 69.18% | 52.80% |
| top 5 | 62.30% | 61.90% | 66.40% | 69.86% | 80.12% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 107 | 67 | 110 | 63 |  |
| rank 2 | 1 | 2 | 0 | 0 |  |
| rank 3 | 0 | 0 | 0 | 0 |  |
| rank 4 | 1 | 1 | 1 | 0 |  |
| rank 5 | 1 | 0 | 0 | 3 |  |
| ranks ≥ 6 | 83 | 124 | 200 | 276 |  |
| top 1 | 55.44% | 34.54% | 35.37% | 18.42% |  |
| top 2 | 55.96% | 35.57% | 35.37% | 18.42% |  |
| top 5 | 56.99% | 36.08% | 35.69% | 19.30% |  |

Table S23: Distribution of the true-compound rank in GAN-4 database searches against MetaCyc across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 82 | 24 | 276 | 98 | 56 |
| rank 2 | 1 | 0 | 1 | 0 | 28 |
| rank 3 | 0 | 0 | 0 | 0 | 21 |
| rank 4 | 0 | 0 | 1 | 1 | 18 |
| rank 5 | 0 | 0 | 2 | 0 | 7 |
| ranks ≥ 6 | 39 | 18 | 101 | 47 | 31 |
| top 1 | 67.21% | 57.14% | 72.44% | 67.12% | 34.78% |
| top 2 | 68.03% | 57.14% | 72.70% | 67.12% | 52.17% |
| top 5 | 68.03% | 57.14% | 73.49% | 67.81% | 80.75% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 120 | 135 | 201 | 198 |  |
| rank 2 | 1 | 4 | 1 | 6 |  |
| rank 3 | 0 | 4 | 0 | 9 |  |
| rank 4 | 2 | 3 | 0 | 3 |  |
| rank 5 | 0 | 2 | 0 | 0 |  |
| ranks ≥ 6 | 70 | 46 | 109 | 126 |  |
| top 1 | 62.18% | 69.59% | 64.63% | 57.89% |  |
| top 2 | 62.69% | 71.65% | 64.95% | 59.65% |  |
| top 5 | 63.73% | 76.29% | 64.95% | 63.16% |  |

Table S24: Distribution of the true-compound rank in GAN-5 database searches against MetaCyc across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 91 | 35 | 308 | 107 | 68 |
| rank 2 | 0 | 0 | 1 | 0 | 28 |
| rank 3 | 0 | 0 | 0 | 1 | 25 |
| rank 4 | 0 | 0 | 0 | 0 | 5 |
| rank 5 | 0 | 0 | 0 | 1 | 7 |
| ranks ≥ 6 | 31 | 7 | 72 | 37 | 28 |
| top 1 | 74.59% | 83.33% | 80.84% | 73.29% | 42.24% |
| top 2 | 74.59% | 83.33% | 81.10% | 73.29% | 59.63% |
| top 5 | 74.59% | 83.33% | 81.10% | 74.66% | 82.61% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 119 | 128 | 268 | 234 |  |
| rank 2 | 0 | 0 | 1 | 3 |  |
| rank 3 | 1 | 0 | 0 | 3 |  |
| rank 4 | 0 | 3 | 0 | 6 |  |
| rank 5 | 1 | 0 | 0 | 0 |  |
| ranks ≥ 6 | 72 | 63 | 42 | 96 |  |
| top 1 | 61.66% | 65.98% | 86.17% | 68.42% |  |
| top 2 | 61.66% | 65.98% | 86.50% | 69.30% |  |
| top 5 | 62.69% | 67.53% | 86.50% | 71.93% |  |

Table S25: Distribution of the true-compound rank in GAN-6 database searches against MetaCyc across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 91 | 29 | 313 | 111 | 56 |
| rank 2 | 0 | 0 | 3 | 1 | 27 |
| rank 3 | 1 | 0 | 2 | 0 | 22 |
| rank 4 | 1 | 0 | 1 | 0 | 13 |
| rank 5 | 1 | 0 | 2 | 1 | 12 |
| ranks ≥ 6 | 28 | 13 | 60 | 33 | 31 |
| top 1 | 74.59% | 69.05% | 82.15% | 76.03% | 34.78% |
| top 2 | 74.59% | 69.05% | 82.94% | 76.71% | 51.55% |
| top 5 | 77.05% | 69.05% | 84.25% | 77.40% | 80.75% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 123 | 146 | 278 | 243 |  |
| rank 2 | 6 | 1 | 0 | 0 |  |
| rank 3 | 0 | 3 | 0 | 9 |  |
| rank 4 | 0 | 0 | 0 | 3 |  |
| rank 5 | 1 | 1 | 0 | 0 |  |
| ranks ≥ 6 | 63 | 43 | 33 | 87 |  |
| top 1 | 63.73% | 75.26% | 89.39% | 71.05% |  |
| top 2 | 66.84% | 75.77% | 89.39% | 71.05% |  |
| top 5 | 67.36% | 77.84% | 89.39% | 74.56% |  |

Table S26: Distribution of the true-compound rank in GAN-7 database searches against MetaCyc across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 99 | 37 | 327 | 119 | 60 |
| rank 2 | 0 | 0 | 0 | 0 | 24 |
| rank 3 | 0 | 0 | 0 | 0 | 25 |
| rank 4 | 0 | 0 | 0 | 0 | 6 |
| rank 5 | 0 | 0 | 0 | 0 | 12 |
| ranks ≥ 6 | 23 | 5 | 54 | 27 | 34 |
| top 1 | 81.15% | 88.10% | 85.83% | 81.51% | 37.27% |
| top 2 | 81.15% | 88.10% | 85.83% | 81.51% | 52.17% |
| top 5 | 81.15% | 88.10% | 85.83% | 81.51% | 78.88% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 139 | 145 | 278 | 255 |  |
| rank 2 | 0 | 0 | 0 | 0 |  |
| rank 3 | 0 | 1 | 0 | 3 |  |
| rank 4 | 1 | 0 | 0 | 3 |  |
| rank 5 | 0 | 0 | 0 | 6 |  |
| ranks ≥ 6 | 53 | 48 | 33 | 75 |  |
| top 1 | 72.02% | 74.74% | 89.39% | 74.56% |  |
| top 2 | 72.02% | 74.74% | 89.39% | 74.56% |  |
| top 5 | 72.54% | 75.26% | 89.39% | 78.07% |  |

Table S27: Distribution of the true-compound rank in GAN-8 database searches against MetaCyc across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 91 | 34 | 312 | 117 | 58 |
| rank 2 | 0 | 0 | 0 | 2 | 24 |
| rank 3 | 2 | 0 | 6 | 0 | 23 |
| rank 4 | 1 | 0 | 0 | 0 | 9 |
| rank 5 | 2 | 0 | 2 | 0 | 1 |
| ranks ≥ 6 | 26 | 8 | 61 | 27 | 46 |
| top 1 | 74.59% | 80.95% | 81.89% | 80.14% | 36.02% |
| top 2 | 74.59% | 80.95% | 81.89% | 81.51% | 50.93% |
| top 5 | 78.69% | 80.95% | 83.99% | 81.51% | 71.43% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 127 | 146 | 275 | 228 |  |
| rank 2 | 2 | 1 | 0 | 3 |  |
| rank 3 | 0 | 2 | 0 | 9 |  |
| rank 4 | 1 | 1 | 1 | 6 |  |
| rank 5 | 2 | 2 | 0 | 0 |  |
| ranks ≥ 6 | 61 | 42 | 35 | 96 |  |
| top 1 | 65.80% | 75.26% | 88.42% | 66.67% |  |
| top 2 | 66.84% | 75.77% | 88.42% | 67.54% |  |
| top 5 | 68.39% | 78.35% | 88.75% | 71.93% |  |

Table S28: Distribution of the true-compound rank in GAN-0 database searches against isomer decoys across benchmark spectral datasets (GAN-0 is trained using structural isomers from PubChem as negative samples)

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 109 | 32 | 354 | 146 | 32 |
| rank 2 | 1 | 1 | 5 | 0 | 11 |
| rank 3 | 1 | 1 | 3 | 0 | 8 |
| rank 4 | 0 | 1 | 2 | 0 | 6 |
| rank 5 | 2 | 1 | 2 | 0 | 5 |
| ranks ≥ 6 | 9 | 6 | 15 | 0 | 99 |
| top 1 | 89.34% | 76.19% | 92.91% | 100.00% | 19.88% |
| top 2 | 90.16% | 78.57% | 94.23% | 100.00% | 26.71% |
| top 5 | 92.62% | 85.71% | 96.06% | 100.00% | 38.51% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 160 | 178 | 53 | 228 |  |
| rank 2 | 0 | 0 | 53 | 9 |  |
| rank 3 | 1 | 0 | 25 | 15 |  |
| rank 4 | 0 | 0 | 33 | 24 |  |
| rank 5 | 0 | 0 | 21 | 9 |  |
| ranks ≥ 6 | 32 | 16 | 126 | 57 |  |
| top 1 | 82.90% | 91.75% | 17.04% | 66.67% |  |
| top 2 | 82.90% | 91.75% | 34.08% | 69.30% |  |
| top 5 | 83.42% | 91.75% | 59.49% | 83.33% |  |

Table S29: Distribution of the true-compound rank in GAN-1 database searches against isomer decoys across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 68 | 7 | 229 | 66 | 55 |
| rank 2 | 4 | 1 | 14 | 7 | 4 |
| rank 3 | 3 | 4 | 1 | 6 | 5 |
| rank 4 | 3 | 2 | 1 | 5 | 5 |
| rank 5 | 3 | 0 | 6 | 1 | 3 |
| ranks ≥ 6 | 41 | 28 | 130 | 61 | 89 |
| top 1 | 55.74% | 16.67% | 60.10% | 45.21% | 34.16% |
| top 2 | 59.02% | 19.05% | 63.78% | 50.00% | 36.65% |
| top 5 | 66.39% | 33.33% | 65.88% | 58.22% | 44.72% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 73 | 127 | 23 | 156 |  |
| rank 2 | 35 | 44 | 31 | 15 |  |
| rank 3 | 13 | 4 | 20 | 3 |  |
| rank 4 | 15 | 3 | 21 | 9 |  |
| rank 5 | 13 | 3 | 28 | 0 |  |
| ranks ≥ 6 | 44 | 13 | 188 | 159 |  |
| top 1 | 37.82% | 65.46% | 7.40% | 45.61% |  |
| top 2 | 55.96% | 88.14% | 17.36% | 50.00% |  |
| top 5 | 77.20% | 93.30% | 39.55% | 53.51% |  |

Table S30: Distribution of the true-compound rank in GAN-2 database searches against isomer decoys across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 70 | 8 | 240 | 67 | 36 |
| rank 2 | 3 | 1 | 6 | 7 | 1 |
| rank 3 | 2 | 1 | 6 | 1 | 10 |
| rank 4 | 1 | 1 | 5 | 3 | 6 |
| rank 5 | 0 | 0 | 6 | 0 | 4 |
| ranks ≥ 6 | 46 | 31 | 118 | 68 | 104 |
| top 1 | 57.38% | 19.05% | 62.99% | 45.89% | 22.36% |
| top 2 | 59.84% | 21.43% | 64.57% | 50.68% | 22.98% |
| top 5 | 62.30% | 26.19% | 69.03% | 53.42% | 35.40% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 77 | 125 | 28 | 147 |  |
| rank 2 | 26 | 3 | 32 | 24 |  |
| rank 3 | 19 | 7 | 18 | 6 |  |
| rank 4 | 15 | 2 | 21 | 0 |  |
| rank 5 | 9 | 2 | 27 | 3 |  |
| ranks ≥ 6 | 47 | 55 | 185 | 162 |  |
| top 1 | 39.90% | 64.43% | 9.00% | 42.98% |  |
| top 2 | 53.37% | 65.98% | 19.29% | 50.00% |  |
| top 5 | 75.65% | 71.65% | 40.51% | 52.63% |  |

Table S31: Distribution of the true-compound rank in GAN-3 database searches against isomer decoys across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 84 | 27 | 256 | 106 | 44 |
| rank 2 | 1 | 0 | 7 | 6 | 11 |
| rank 3 | 1 | 1 | 3 | 2 | 5 |
| rank 4 | 1 | 0 | 4 | 1 | 7 |
| rank 5 | 2 | 0 | 7 | 0 | 6 |
| ranks ≥ 6 | 33 | 14 | 104 | 31 | 88 |
| top 1 | 68.85% | 64.29% | 67.19% | 72.60% | 27.33% |
| top 2 | 69.67% | 64.29% | 69.03% | 76.71% | 34.16% |
| top 5 | 72.95% | 66.67% | 72.70% | 78.77% | 45.34% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 102 | 143 | 54 | 174 |  |
| rank 2 | 13 | 3 | 29 | 21 |  |
| rank 3 | 9 | 4 | 12 | 0 |  |
| rank 4 | 7 | 7 | 19 | 0 |  |
| rank 5 | 9 | 3 | 18 | 3 |  |
| ranks ≥ 6 | 53 | 34 | 179 | 144 |  |
| top 1 | 52.85% | 73.71% | 17.36% | 50.88% |  |
| top 2 | 59.59% | 75.26% | 26.69% | 57.02% |  |
| top 5 | 72.54% | 82.47% | 42.44% | 57.89% |  |

Table S32: Distribution of the true-compound rank in GAN-4 database searches against isomer decoys across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 94 | 25 | 300 | 112 | 52 |
| rank 2 | 3 | 2 | 9 | 2 | 16 |
| rank 3 | 2 | 0 | 4 | 1 | 10 |
| rank 4 | 1 | 0 | 6 | 3 | 5 |
| rank 5 | 2 | 1 | 8 | 1 | 6 |
| ranks ≥ 6 | 20 | 14 | 54 | 27 | 72 |
| top 1 | 77.05% | 59.52% | 78.74% | 76.71% | 32.30% |
| top 2 | 79.51% | 64.29% | 81.10% | 78.08% | 42.24% |
| top 5 | 83.61% | 66.67% | 85.83% | 81.51% | 55.28% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 123 | 160 | 147 | 219 |  |
| rank 2 | 11 | 3 | 4 | 21 |  |
| rank 3 | 8 | 7 | 7 | 6 |  |
| rank 4 | 5 | 3 | 10 | 3 |  |
| rank 5 | 3 | 0 | 4 | 0 |  |
| ranks ≥ 6 | 43 | 21 | 139 | 93 |  |
| top 1 | 63.73% | 82.47% | 47.27% | 64.04% |  |
| top 2 | 69.43% | 84.02% | 48.55% | 70.18% |  |
| top 5 | 77.72% | 89.18% | 55.31% | 72.81% |  |

Table S33: Distribution of the true-compound rank in GAN-5 database searches against isomer decoys across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 96 | 35 | 312 | 114 | 50 |
| rank 2 | 3 | 2 | 3 | 3 | 8 |
| rank 3 | 0 | 0 | 1 | 3 | 5 |
| rank 4 | 1 | 0 | 3 | 0 | 10 |
| rank 5 | 1 | 0 | 2 | 2 | 4 |
| ranks ≥ 6 | 21 | 5 | 60 | 24 | 84 |
| top 1 | 78.69% | 83.33% | 81.89% | 78.08% | 31.06% |
| top 2 | 81.15% | 88.10% | 82.68% | 80.14% | 36.02% |
| top 5 | 82.79% | 88.10% | 84.25% | 83.56% | 47.83% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 118 | 147 | 182 | 243 |  |
| rank 2 | 11 | 2 | 3 | 21 |  |
| rank 3 | 4 | 5 | 3 | 9 |  |
| rank 4 | 4 | 4 | 7 | 3 |  |
| rank 5 | 8 | 1 | 8 | 0 |  |
| ranks ≥ 6 | 48 | 35 | 108 | 66 |  |
| top 1 | 61.14% | 75.77% | 58.52% | 71.05% |  |
| top 2 | 66.84% | 76.80% | 59.49% | 77.19% |  |
| top 5 | 75.13% | 81.96% | 65.27% | 80.70% |  |

Table S34: Distribution of the true-compound rank in GAN-6 database searches against isomer decoys across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 114 | 40 | 313 | 135 | 58 |
| rank 2 | 0 | 0 | 2 | 2 | 16 |
| rank 3 | 0 | 0 | 2 | 1 | 4 |
| rank 4 | 0 | 0 | 2 | 0 | 6 |
| rank 5 | 1 | 0 | 4 | 0 | 8 |
| ranks ≥ 6 | 7 | 2 | 58 | 8 | 69 |
| top 1 | 93.44% | 95.24% | 82.15% | 92.47% | 36.02% |
| top 2 | 93.44% | 95.24% | 82.68% | 93.84% | 45.96% |
| top 5 | 94.26% | 95.24% | 84.78% | 94.52% | 57.14% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 143 | 173 | 172 | 243 |  |
| rank 2 | 2 | 4 | 7 | 18 |  |
| rank 3 | 6 | 3 | 7 | 12 |  |
| rank 4 | 3 | 4 | 6 | 6 |  |
| rank 5 | 2 | 0 | 5 | 0 |  |
| ranks ≥ 6 | 37 | 10 | 114 | 63 |  |
| top 1 | 74.09% | 89.18% | 55.31% | 71.05% |  |
| top 2 | 75.13% | 91.24% | 57.56% | 76.32% |  |
| top 5 | 80.83% | 94.85% | 63.34% | 81.58% |  |

Table S35: Distribution of the true-compound rank in GAN-7 database searches against isomer decoys across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 105 | 39 | 336 | 125 | 63 |
| rank 2 | 0 | 0 | 0 | 1 | 15 |
| rank 3 | 0 | 0 | 0 | 2 | 12 |
| rank 4 | 0 | 0 | 0 | 0 | 7 |
| rank 5 | 0 | 0 | 0 | 0 | 2 |
| ranks ≥ 6 | 17 | 3 | 45 | 18 | 62 |
| top 1 | 86.07% | 92.86% | 88.19% | 85.62% | 39.13% |
| top 2 | 86.07% | 92.86% | 88.19% | 86.30% | 48.45% |
| top 5 | 86.07% | 92.86% | 88.19% | 87.67% | 61.49% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 142 | 162 | 269 | 267 |  |
| rank 2 | 9 | 1 | 4 | 9 |  |
| rank 3 | 4 | 2 | 4 | 6 |  |
| rank 4 | 3 | 4 | 1 | 3 |  |
| rank 5 | 1 | 4 | 3 | 3 |  |
| ranks ≥ 6 | 34 | 21 | 30 | 54 |  |
| top 1 | 73.58% | 83.51% | 86.50% | 78.07% |  |
| top 2 | 78.24% | 84.02% | 87.78% | 80.70% |  |
| top 5 | 82.38% | 89.18% | 90.35% | 84.21% |  |

Table S36: Distribution of the true-compound rank in GAN-8 database searches against isomer decoys across benchmark spectral datasets

|  | CASMI2016SP | CASMI2017SP | CASMI2016FP | CASMI2017FP | CASMI2022P |
|---|---|---|---|---|---|
| total | 122 | 42 | 381 | 146 | 161 |
| rank 1 | 103 | 36 | 333 | 129 | 60 |
| rank 2 | 2 | 1 | 4 | 4 | 17 |
| rank 3 | 1 | 0 | 2 | 1 | 8 |
| rank 4 | 0 | 0 | 0 | 0 | 5 |
| rank 5 | 1 | 0 | 4 | 0 | 4 |
| ranks ≥ 6 | 15 | 5 | 38 | 12 | 67 |
| top 1 | 84.43% | 85.71% | 87.40% | 88.36% | 37.27% |
| top 2 | 86.07% | 88.10% | 88.45% | 91.10% | 47.83% |
| top 5 | 87.70% | 88.10% | 90.03% | 91.78% | 58.39% |
|  | GNPS-S | GNPS-M | EMBL-MCF | MoNA |  |
| total | 193 | 194 | 311 | 342 |  |
| rank 1 | 149 | 166 | 280 | 258 |  |
| rank 2 | 12 | 4 | 5 | 15 |  |
| rank 3 | 8 | 5 | 6 | 12 |  |
| rank 4 | 3 | 3 | 3 | 6 |  |
| rank 5 | 2 | 4 | 1 | 0 |  |
| ranks ≥ 6 | 19 | 12 | 16 | 51 |  |
| top 1 | 77.20% | 85.57% | 90.03% | 75.44% |  |
| top 2 | 83.42% | 87.63% | 91.64% | 79.82% |  |
| top 5 | 90.16% | 93.81% | 94.86% | 85.09% |  |

## References

[Supplementary references removed]

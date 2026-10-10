# MSNovelist: de novo structure generation from mass spectra

> Source: Europe PMC JATS full text of PMC9262714 (Nature Methods 19(7):865-870 (2022), DOI 10.1038/s41592-022-01486-3, open access CC BY 4.0), fetched 2026-10-09; converted with tools/jats2md.py; references removed; figures are captions only. Supplementary Tables 1-4 (results tables, from 41592_2022_1486_MOESM4_ESM.xlsx) are appended at the end. Notation glitches such as 'x^MMx^M' and 'beta_100' are present in the publisher's own text.

Authors: Michael A Stravs, Kai Dührkop, Sebastian Böcker, Nicola Zamboni

## Abstract

Current methods for structure elucidation of small molecules rely on finding similarity with spectra of known compounds, but do not predict structures de novo for unknown compound classes. We present MSNovelist, which combines fingerprint prediction with an encoder–decoder neural network to generate structures de novo solely from tandem mass spectrometry (MS^2) spectra. In an evaluation with 3,863 MS^2 spectra from the Global Natural Product Social Molecular Networking site, MSNovelist predicted 25% of structures correctly on first rank, retrieved 45% of structures overall and reproduced 61% of correct database annotations, without having ever seen the structure in the training phase. Similarly, for the CASMI 2016 challenge, MSNovelist correctly predicted 26% and retrieved 57% of structures, recovering 64% of correct database annotations. Finally, we illustrate the application of MSNovelist in a bryophyte MS^2 dataset, in which de novo structure prediction substantially outscored the best database candidate for seven spectra. MSNovelist is ideally suited to complement library-based annotation in the case of poorly represented analyte classes and novel compounds.

**Subject terms:** Computational biology and bioinformatics, Metabolomics, Mass spectrometry

## Abstract

MSNovelist combines fingerprint prediction with an encoder–decoder neural network for de novo structure generation of small molecules from mass spectra.

## Main

A key challenge in mass spectrometry, particularly in metabolomics and non-targeted analysis, is feature annotation, or the assignment of chemical identity to unknown signals from their exact mass and fragment (tandem mass spectrometry (MS^2)) spectra. Compounds may be identified by either searching against mass spectral libraries from synthetic standards or searching against data inferred from structures (so-called ‘in silico methods’). Both approaches have limitations. Matching against experimental libraries^[1],[2] is limited by the actual availability of standards and curated spectral data that poorly represents the diversity and complexity of the chemical space. Searching against structural databases (for example, PubChem^[3] or KEGG^[4]) includes nontrivial simulation of spectra^[5] or fragmentation patterns^[6] for candidate compounds, or the prediction of high-dimensional molecular descriptors for spectra^[7]–[9]. Importantly, none of these methods is able to identify truly novel and unexpected compounds like unknown natural products, drug metabolites or environmental transformation products.

In principle, the simplest and entirely database-independent approach to assigning a structural identity to truly unknown compounds is to first determine the molecular formula, then enumerate all possible candidates, and finally score against experimental data^[10]–[12]. This approach fails in practice because of the combinatorial explosion in the number of structures that can exist even for simple formulas^[13]. Recent strategies for identification of true unknowns have instead relied on expanding compound databases using chemical reaction rules^[14],[15], identifying partial structures using spectral networking^[16] and ‘hybrid search’ (MS^2 library search including mass shifts)^[17] or, recently, assigning chemical classes in silico using machine learning^[18].

In the context of computational drug design, deep learning algorithms for targeted de novo molecule generation have recently emerged. These methods allow querying a large chemical space of novel compounds without enumerating candidates. In analogy to the methods used for text generation, Gómez-Bombarelli et al.^[19] used a variational autoencoder (VAE) with a recurrent neural network (RNN) to generate textual representations of molecules, that is, SMILES^[20]. Similarly, Segler et al.^[21] used an RNN sequence model to generate molecules. Numerous variations of these models generate molecules in the form of SMILES, SMILES-related representations, or directly as graphs, achieving specific chemical properties by fine-tuning, optimization in latent space, or reinforcement learning (see, for example, refs. ^[22]–[24]).

For mass spectrometry, two recent approaches have used molecule generation to generate candidate libraries based on a target collision cross-section (CCS) and mass^[25], or for a specific compound class^[26]. However, these methods do not take the structural information from MS^2 spectra into account, and therefore only provide a list of candidates that needs further filtering. If information from MS^2 spectra could be used directly for targeted structure generation, this would bypass the combinatorial bottleneck for de novo structure elucidation. Unfortunately, using MS^2 spectra to directly train molecule generation models is currently not feasible because of the limited amount of training data. In fact, we estimate that, even by merging the largest MS^2 repositories (that is, NIST2020, MoNA, MassBank.EU, Global Natural Product Social Molecular Networking (GNPS)), experimental MS^2 data would be available for circa 60,000 molecules, which is an order of magnitude below standard requirements for generative models, typically trained with >500,000 structures^[19],[21],[22]. Many repositories include simulated MS^2 data, but these are based on class-specific fragmentation rules, for example, for peptides and lipids, and therefore of little use to train generative models for more heterogeneous classes.

We tackle the MS^2-to-structure challenge in two consecutive tasks. We first use CSI:FingerID^[8],[9] to tackle the MS^2-to-fingerprint problem. CSI:FingerID predicts a high-dimensional molecular fingerprint, which is normally used to query a molecular structure database searching for candidates that have a matching fingerprint. Here, we substitute the database search with an RNN generative model that was trained to address the fingerprint-to-structure task. Combining the two components in a unique workflow resulted in MSNovelist, a method that generates a ranked list of candidate structures directly from MS^2 spectra. As MSNovelist doesn’t use any structural or spectral database to retrieve candidates, it is particularly suited to identify poorly represented analyte classes or novel compounds. We evaluate the method’s performance in the context of the current state-of-the-art database search on a reference dataset from the GNPS spectral library with >3,800 MS^2 spectra^[27] and on the CASMI 2016 structure identification challenge^[28]. As an exemplary application of de novo spectral annotation, we apply our method to a bryophyte liquid chromatography–mass spectrometry dataset and putatively annotate seven novel chemical structures.

## Overview of the method

MSNovelist performs de novo structure elucidation from MS^2 spectra in two steps (Fig. 1). First, it relies on SIRIUS and CSI:FingerID to predict a molecular formula **x**^*M* and a structural fingerprint **x**^*F*, respectively, from the MS^2 spectrum^[9]. The fingerprint **x**^F consists of a vector with 3,609 values ranging from 0 to 1 to express the likelihood that the molecule of interest has given structural characteristics. If known, the molecular formula **x**^*MM**x*^*M* can be specified by the user to bypass the SIRIUS prediction. Second, we trained an encoder–decoder RNN model to predict structures in the form of a SMILES sequence from the fingerprint **x**^*F* under the constraints imposed by the formula **x**^*M*. Conceptually, the model learns how to represent the structural fingerprint features in a SMILES string. For every query tuple (**x**^*F*, **x**^*M*), the model returns a set of *k* structures ranked by the raw RNN model score, that is, the probability of the sequence under the model. As the RNN model can generate invalid SMILES, or also generate different SMILES strings that encode for the same structure, the *k* structures are validated and dereplicated. Finally, the candidate structures are re-ranked by calculating the match to the query fingerprint **x**^*F* using the modified Platt score^[8].

> **Fig. 1** Conceptual overview of MSNovelist. Using the existing SIRIUS and CSI:FingerID approach, a molecular fingerprint and a molecular formula were predicted. These data were used as input to an encoder–decoder RNN model with LSTM architecture to predict a SMILES sequence. Finally, candidate structures were ranked by modified Platt score, that is, according to the match to the predicted molecular fingerprint.

A key advantage of our approach is that the training of the RNN model for the second step is independent of spectral libraries. As fingerprints can be computed for any molecular structure and independently from spectral libraries, we can obtain virtually unlimited training points^[18] without the constraints imposed by limited MS^2 data availability. Specifically, the RNN model was trained on a dataset of 1,232,184 chemical structures compiled from the databases HMDB (4.0)^[29], COCONUT^[30] and DSSTox^[31], and 14,047 predicted fingerprints to parametrize fingerprint simulation (that is, to add error to the input). All structures used for fingerprint simulation or present in evaluation datasets were removed from the training set to effectively evaluate the ability to identify structures that have not been observed before, that is, two disjoint sets were used: a test set and a training set (Methods).

## Method validation

We benchmarked MSNovelist with two large, diverse and frequently used MS^2 datasets for which the correct structure is known. The full structural prediction model was first validated using 3,863 MS^2 spectra from GNPS^[27] closely matching the evaluation setup by Dührkop et al.^[8],[9]. These spectra cover heterogeneous types of compounds, samples, instrumentation, spectral quality, and so on. No additional quality control or cleanup was performed before subjecting these spectra to MSNovelist. For each spectrum, we retrieved the 128 highest-scoring SMILES sequences (top-128). In 99.5% of the instances, MSNovelist generated valid structures with the correct molecular formula. The correct structure was retrieved for 45% and ranked first for 25% of the instances (Fig. 2a). In comparison, a database search with CSI:FingerID was able to rank the correct structure on top for 39% of the spectra. This represents the maximum that MSNovelist can reach, because it uses the same fingerprint for structure generation as CSI:FingerID uses for database search. In this subset (GNPS-OK, 1,507 spectra; Supplementary Table 2), MSNovelist correctly retrieved 68% of the true structures. In 61% of the instances, the true structure matched with the top-ranked candidate (Fig. 2b). In the cases where the true structure was not ranked first by MSNovelist, the generated structures were typically very similar to the target molecule. This is shown by ten examples randomly picked from all incorrect predictions of the GNPS dataset (Fig. 2e and Supplementary Fig. 2). In this sample, seven mispredictions were close isomers of the correct structure, one instance showed a partial mismatch in the skeleton, and only two predictions were completely wrong. Further cases are available in the provided supplementary dataset; a quantitative evaluation of similarity on the entire dataset is provided below.

> **Fig. 2** Validation of MSNovelist with GNPS dataset. **a**, Rank of correct structure in results for MSNovelist (blue), and naïve generation (orange), with ranking by modified Platt score (solid line) or by RNN score (dashed line), and comparison to database search (CSI:FingerID on PubChem; green) for the GNPS dataset (*n* = 3,863). **b**, Rank of correct structure in results for MSNovelist and naïve generation, with ranking by modified Platt score or ordered by model probability, and comparison to database search for GNPS-OK dataset (*n* = 1,507). **c**, Tanimoto similarity of best incorrect candidate to correct structure for MSNovelist, naïve generation, database search, best candidate from training set and random candidate from training set. **d**, Modified Platt score of top candidates, for MSNovelist, naïve generation, database search, best candidate from training set (light blue) and random candidate from training set (red) **e**, Three randomly chosen examples of incorrect predictions (top candidate) from GNPS dataset. Structures 1a, 2a and 3a represent de novo prediction; structures 1b, 2b and 3b represent a correct result. Red marks sites predicted incorrectly by the model (or the entire molecule if the prediction was completely wrong), and blue marks the corresponding correct alternative.

The importance of structural information was tested with a model that lacked the fingerprint input to the encoder. This naïve generator creates structures with a specific molecular formula, but cannot make use of structural information. Importantly, the results of the naïve generator were ranked by the modified Platt score as in the full workflow. In the GNPS dataset, naïve generation retrieved only 31% of all correct structures, and 17% were ranked first. While this is clearly lower than guided de novo generation, it also shows that deceptively high performance can be achieved purely by sampling large numbers of molecules and a posteriori ranking using the modified Platt score. A similar trend was observed for the GNPS-OK subset, with 37% of structures retrieved, and 35% were first in the ranking. In both datasets, inclusion of structural information from fingerprints in de novo generation increased the recovery of true structures by 13 to 31 percentage points.

As a second benchmark, we generated structures for the 127 positive-mode MS^2 spectra from the CASMI 2016 competition^[28], which is a common benchmark for structure elucidation (Supplementary Fig. 3 and Supplementary Tables 3 and 4). MSNovelist retrieved 57% of structures (26% ranked first). The naïve model achieved 52% retrieval, and 24% top-1 hits. The marginal improvement of MSNovelist over the naïve model indicates that the structures are likely very similar to training set data. However, from the 47 instances that were correctly identified by database search (CASMI-OK), MSNovelist retrieved 74% and identified 64% at the first rank, while naïve generation only retrieved 56% and identified 51% at the first rank. This demonstrates that the model effectively uses structural information when present in the spectra. Overall, these evaluation tests with two large, diverse and representative datasets demonstrate that de novo structural annotation is in principle possible and in 50–70% of the cases generates candidates that are consistent with the true structure.

## Extrapolation, chemical similarity and model score

We conducted further evaluations to demonstrate model performance and to verify that de novo structures outscore training set structures in terms of similarity to the query fingerprint and molecule. To provide a numerical measure of how close to truth typical predictions are, we compared the chemical similarity of the best incorrect prediction (compare also Cooper et al.^[32]) to the correct structure. This allows a direct comparison of de novo predictions with the training set data, which contains only incorrect results (as all true structures are removed from RNN training). Figure 2c shows the histogram of similarity scores over all instances (median and 25–75% quantile; Supplementary Table 1). The best incorrect de novo predictions (median 0.80) scored higher than the best-in-training set (0.76) and nearly as high as the best incorrect database structure (0.84). This demonstrates that the model systematically generates combinations of chemical features not seen in the training set. In contrast, naïve generation slightly underperformed the best training set candidate, as expected from generation without structural guidance.

The modified Platt score quantifies the match of the generated structure to the input fingerprint. Therefore, it directly measures the performance of the fingerprint-to-structure step of MSNovelist, independent of errors in the fingerprint prediction. For the best MSNovelist candidates, the modified Platt scores (median −5,886) were essentially identical to the best database compounds (−5,883) and higher than best compounds in the training set (−5,928; Fig. 2d). Again, the naïve model performed slightly worse than the best training set candidate.

We also evaluated the relevance of posterior re-ranking with the modified Platt score. The RNN model without re-ranking by modified Platt score reached notable 19% and 39% correct (top-ranked) identifications in the GNPS and GNPS-OK datasets, respectively (Fig. 2a,b). The best compounds identified by the RNN model alone had a higher modified Platt score (median −5,910) than the best training set compounds, and reached nearly the same chemical similarity (0.74; Supplementary Fig. 6). This indicates that the raw RNN score is already informative about the structure–spectrum match, but the additional re-ranking by modified Platt score yields more correct identifications and higher scores in the auxiliary benchmarks.

Similarly, we examined the necessity of element counting and hydrogen estimation for the generation of valid results and their effect on model performance (Supplementary Fig. 4 and 5 and Supplementary Tables 1–4). In summary, the model was still able to produce high-scoring results without the additional components; they increased the number of valid results with the correct molecular formula, and consequently, slightly improved overall retrieval.

Finally, we examined the impact of the number of generated candidates. Generation of only 16 candidates by MSNovelist was sufficient to outcompete the top-128 naïve candidates in all metrics for all four datasets and sub-datasets, except overall retrieval in CASMI (see Supplementary Fig. 3 and 6 and Supplementary Tables 1–4). This provides further evidence that MSNovelist directly generates structures with a high spectrum–structure match without requiring extensive sampling.

## De novo annotation of bryophyte metabolites

An objective of de novo annotation in discovery metabolomics is to identify novel biological small molecules. We demonstrate the use of MSNovelist for this application for a dataset of nine bryophyte species (Peters et al.^[33]). Bryophytes are known to produce diverse secondary metabolites, but are not extensively studied, presenting a likely opportunity for natural product discovery. From the data repository ([MTBLS709](https://www.ebi.ac.uk/metabolights/MTBLS709)), we extracted 576 consolidated MS^2 spectra and analyzed them with SIRIUS to infer formula. For 224 spectra, we obtained a molecular formula with high confidence (≥80% explained peaks, ≥90% explained intensity, ≥0.9% ZODIAC score). These were further analyzed by MSNovelist to predict the molecular structure. First, we compared the modified Platt scores for the best de novo and database candidates. (Fig. 3a). In 27 cases the same structure was identified with both approaches. For 169 cases (75%), the MSNovelist structure scored higher than the database, indicating that the de novo structure was a better fit to the spectrum than any database entry.

> **Fig. 3** De novo annotation of bryophyte metabolites. **a**, Scores of best MSNovelist candidates versus best database scores for 232 spectra; the solid line represents a 1:1, and the dashed line represents `ModPlatt_MSNovelist = ModPlatt_DB + 50`; labels indicate spectrum ID. **b**, MS^2 spectrum of feature 377. **c**, Proposed spectrum interpretation for structure 377a (MSNovelist) and 377b (database).

We inspected in depth the seven cases that had the largest difference between the de novo and database-based modified Platt scores. A detailed discussion of the results is provided in Supplementary Tables 5–13. For the example of feature 377 (mass-to-charge rati (*m/z*) 381.1020, C_21H_16O_7), the de novo-predicted structure 377a is a polyphenolic compound with a flavonoid core (Fig. 3c) and all observed fragments (Fig. 3b) are consistent with the proposed structure (Supplementary Fig. 7). Fragment 153 and neutral loss 126 (fragment 255) are shared with the flavonoid hesperetin. Seven peaks are shared with the structurally similar chrysin-7-O-glucuronide and all matching peaks relate to the aglycon. In contrast, the best database candidate fails to explain peaks 153 and 179. The structure predicted de novo is similar to known natural products formosumone A and struthiolanone. The biosynthetic origin of a C_21 polyphenol remains unclear, but we hypothesize that it could arise from a condensation as in the case of struthiolanone^[34]. We noted that multiple alternative de novo structures also strongly outscored the best database suggestion and are compatible with the observed spectrum. In any case, there is solid evidence that feature 377 is a novel natural product with a flavonoid core and an interesting candidate for further structure and biosynthetic pathway elucidation.

Summarizing the in-depth analysis of the seven spectra, in four cases the MSNovelist was better at explaining the MS^2 spectrum, and one is equally good as the top database candidate. This witnesses the complementarity of the two approaches. We initially limited the analysis to *m/z* < 500, but could find five additional instances above threshold analyzing the entire dataset (Supplementary Fig. 8 and Supplementary Table 5). Regardless of the origin, all proposed top structures should be seen as starting points for further investigation. These could entail further analyses with more fine-grained MS^n data, alternative dissociation techniques, or preparative isolation and characterization by nuclear magnetic resonance. Eventually, pure standards would have to be synthesized and analyzed by identical means to validate predictions.

## Discussion

MSNovelist demonstrates that de novo generation of molecular structure from MS^2 spectra without dependency on a structural database is possible. This result challenges the paradigm that the complexity of small-molecule chemical space precludes these approaches. MSNovelist constitutes the first direct application of a chemical generative model to mass spectrometry data. While deep learning models have previously been used to generate candidate libraries to use with independent methods for structure identification by MS^2 (refs. ^[25],[26]), MSNovelist is capable of integrating the structural information encoded in probabilistic fingerprints. Given that certain isomers fragment (almost) indistinguishably, structural elucidation from this data is clearly not possible in all cases; yet, MSNovelist suggested reasonable molecular structures for more than half of the MS^2 spectra.

Three aspects made this achievement possible. First, structural fingerprint predictions from MS^2 spectra (by CSI:FingerID) directly encode structural information and may act as a blueprint for a molecule. Second, we decoupled MS^2 interpretation from structure generation, allowing us to train the generative model with millions of structures^[18] and independently from experimental MS^2 data. Third, we exploited the analogy between writing a SMILES code based on a chemical fingerprint and image captioning, that is, writing a descriptive sentence based on a feature vector. In this context, de novo structure elucidation is interpreted as a translation-like task from fingerprint to structure. Trained in this manner, the model works independently of preexisting scores for spectrum-to-structure matching; although we acknowledge that final re-ranking with the modified Platt score is important for best results.

De novo annotation could alternatively be treated directly as an optimization task with a preexisting scoring function; that is, candidate structures can be obtained by traversing the latent space in a generative model or with reinforcement learning on the score. This would not require input directly informative about structure (such as fingerprints), and would therefore work with any spectrum–structure score, such as match to simulated MS^2 spectra using CFM-ID^[5] or any other score used by database search approaches. It would also allow the integration of orthogonal information, most trivially, retention time prediction.

From the point of view of chemical generative models, the task to generate structures compatible with a fingerprint resembles Tanimoto and Rediscovery benchmarks (for example, ref. ^[24]), for which strong results have been achieved with existing models. It was, however, unclear whether the probabilistic predicted fingerprint input would provide constraints narrow enough to enable structure elucidation. We showed that our model retrieves a large proportion of correct hits, as well as additional incorrect structures that score highly in the database search. Further, incorrect high-scoring structures were highly similar to the correct answers, both anecdotally and by objective metric. Given how vast we usually perceive small-molecule chemical space to be^[35], our results appear better than naïvely expected. Further, a notable part of results could be rediscovered even by isomer sampling, without structural fingerprint input. This indicates that the chemical space described with the present model and training set is comparably well confined. This might limit the model’s ability to discover chemistry extremely different from known molecules. Even with this ‘conservative’ model of chemical space, we were able to predict plausible novel molecules in biological datasets. Finally, generative models using robust SMILES alternatives^[36],[37] and non-SMILES representations^[38]–[41] could provide avenues for further exploration and development, although even the simple SMILES model achieved convincing performance in our setting.

The MSNovelist method specifically addresses the task of structure generation, and relies on existing methods (or external knowledge) for molecular formula determination. For small compounds with *m/z* < 300, error rates of formula determination by SIRIUS are <10%; however, they increase to >50% for compounds with *m/z* up to 800 when considering individual spectra. However, when considering all spectra in a biological sample jointly, error rates of <10% up to *m/z* 800 can be achieved^[42]; this is recommended to achieve best results with biological datasets. Alternatively, if the molecular formula is known through orthogonal information, the SIRIUS formula prediction may be bypassed and the formula provided directly. Finally, to address practical limitations, MSNovelist is currently only trained for positive-mode data. CSI:FingerID performance is slightly lower on negative-mode MS^2 spectra; this will be likely reflected in MSNovelist performance in the future. Also, CSI:FingerID and correspondingly MSNovelist processes MS2 spectra with a minimum of three fragment ions; richer spectra are desirable for best performance.

In conclusion, this work contributes a further building block to the growing set of methods for untargeted computational mass spectrometry. It complements recent methods by Dührkop et al.: CANOPUS^[18] predicts compound classes for unknown spectra, which can provide biological insight at substance-class level without requiring complete structures, whereas COSMIC^[43] aims to increase confidence when annotating compounds in compound databases but not spectral libraries. In contrast, MSNovelist focuses on proposing structures for compounds not in compound databases. Complementary application of MSNovelist and CANOPUS may provide even more information as a starting point for elucidation of specific unknowns.

## Methods

### RNN model architecture

The encoder consists of three hidden layers and yields a real-valued vector **z**, which we consider the latent representation of the molecule (Supplementary Fig. 1). Vector **z** is further transformed via a single layer to starting state vectors **s**^Dec for the decoder. The decoder is a three-layer long short-term memory (LSTM) RNN^[44], which for any position *i* in a SMILES sequence, predicts probabilities for SMILES character `y_i^S` and state `s_i^Dec` from an input of the previous character `y_{i − 1}^S`, the preceding state `s_{i − 1}^Dec`, and the context vector **z**. This basic decoder model can be extended with additional information from an augmented feature vector *v*_*i* to increase performance. Vector *v*_*i* contains the running count of remaining atoms per chemical element, that is, the atom count in **x**^*M* minus the sum of atoms of this element in the partial sequence up to *y*_*i*, and the number of open brackets, that is, the count of open minus closing brackets in the partial sequence. This auxiliary vector aids the generation of syntactically correct SMILES, and molecules of a particular formula, because sequence termination is contingent on |*v*_*i*| = 0 in the training set. Vector **v**_*i* is directly given from the SMILES sequence for heavy atoms, whereas the number of hydrogen atoms is not directly evident in a partial SMILES. To this end, an auxiliary two-layer LSTM predicts a sequence of hydrogen atom counts per SMILES character, trained such that their sum matches the total hydrogen count in the molecule. For sequence prediction, **x**^*F* and **x**^*M* are encoded into **z** and `s_0^Dec`, and the top-*k* sequences are decoded via beam search. For every query tuple (**x**^*F*, **x**^*M*), the model returns *k*′ ≤ *k* valid structures `S^{(1 . . k^{′})}`, with the corresponding probability under the model (RNN score). To find the structure with the best match to the query fingerprint, the structures are re-ranked by the modified Platt score^[8], which measures the match between the input fingerprint (predicted by SIRIUS) and the deterministic fingerprint of each *k*′ candidate structure.

### Definitions

We refer to deterministically calculated structural fingerprints for a molecule as structural fingerprints (struct-FP), and to fingerprints predicted from an MS^2 spectrum with CSI:FingerID as spectrum fingerprints (spec-FP). Fingerprints that were predicted with CSI:FingerID in a tenfold structure–disjoint cross-validation setup are called cross-validated spectrum fingerprints (CV-spec-FP). Fingerprints generated by perturbation from struct-FP to simulate spec-FP are called simulated fingerprints (sim-FP).

We denote ‘Dense^<*n*>’ a dense, fully connected layer with *n* units and linear activation. We denote `Dense_ReLU^{< n >}` a corresponding layer with the activation function `ReLU (x) = max (0 , x)`. We denote LSTM^<*n,m*> an LSTM RNN with *n* layers and *m* units per layer as described by Hochreiter and Schmidhuber^[44] and implemented in Keras/Tensorflow, with *tanh* activation, sigmoid recurrent activation and no dropout.

We denote ‘Counter_*M*’ the (recurrent) countdown function

`Counter_M (x_i , v_{i − 1}) = v_{i − 1} − M × x_i`

with a starting state `v_0 ∈ R^n` and a (constant, non-trainable) matrix `M ∈ R^{n , dim (x)}`. Typically `M ∈ {1 , 0 , − 1}^{n , dim (x)}`.

We denote ‘BatchNorm_*θ*’ as the batch normalization function as implemented in Keras/Tensorflow:

`BatchNorm_θ (x_i) = (γ_{i , θ} (x_i − x __i) / sqrt(var ( x_i ) + ϵ)) + β_{i , θ}`

for an input vector **x** with elements `x_1 . . x_n`. During training, `x __i` is the batch mean and var(*x*_*i*) is the batch variance, and, during inference, `x __i` and var(*x*_*i*) are the moving mean and variance obtained during training, respectively. *γ*_*θ* and *β*_*θ* are learned during training, and `ϵ` is set to 0.001. In summary, BatchNorm_*θ* normalizes each batch to mean and variance of 0 and 1 per channel during training, and each sample to an approximate overall mean/variance during inference.

### Dataset and data preprocessing

A training set for the LSTM RNN was composed from the databases HMDB (4.0)^[29], COCONUT^[30] and DSSTox^[31]. The training set was filtered to remove molecules that couldn’t be parsed with RDKit, SMILES codes longer than 127 characters, disconnected SMILES codes (containing a dot), molecular weight larger than 1,000 Da, a formal charge, more than seven rings (as specified in SMILES) or elements other than C, H, N, O, P, S, Br, Cl, I and F. All structures contained in the CV-spec-FP dataset (see below) were removed from the training set. Finally, the training set contained 1,232,184 molecules with 1,048,512 distinct structures (by InChIKey2D), and was split into ten structure–disjoint folds.

For the generation of sim-FP (see below) and model evaluation, a dataset of 14,047 CV-spec-FP was obtained, corresponding to the openly available part of the CANOPUS^[18] evaluation data, the GNPS dataset and the CASMI dataset. The CV-spec-FP dataset was split into ten structure–disjoint folds, and (arbitrarily) matched to onefold in the training set. All structures present in the CASMI dataset were assigned to the same fold, such that the dataset is completely unknown to the corresponding model.

All molecules in input data were initially retrieved as SMILES code or InChI code. For every molecule, a SMILES string standardized with the PubChem standardization service was retrieved. Using RDKit, the structure was parsed, the InChIKey was generated, and the first 14 characters (a hash describing atom connectivity ignoring stereochemistry and charge, ‘InChIKey2D’) was extracted. For every unique InChIKey2D, a PubChem-standardized SMILES string^[45] was retrieved, from which stereochemical information was removed using regular expressions. The resulting stereochemistry-free SMILES code was processed in Java using the CDK toolkit (version 2.3) and SIRIUS libraries (version 1.4.3-SNAPSHOT at the time of writing) to obtain an aromatic canonical SMILES code and a >8,000-bit struct-FP as described elsewhere containing CDK substructure fingerprints, PubChem fingerprints, Klekota–Roth fingerprints^[46], FP3 fingerprints, MACCS fingerprints, ECFP6 topological fingerprints^[47] and custom rules for larger substructures^[18]. The aromatic canonical SMILES code was parsed with the toolkit RDKit, and the molecular formula extracted. The struct-FP, SMILES code and molecular formula were stored in a database, or in a CSV-formatted text file. For the CV-spec-FP dataset, the CV-spec-FP was additionally stored. The multiple-kernel SVM method used by SIRIUS predicts (at the time of writing) 3,609 bits from the >8,000-bit struct-FP; in the following, the struct-FP shall denote only these 3,609 bits, and FP(*S*) shall denote the function that calculates the 3,609-bit struct-FP for a chemical structure *S*.

### Input processing and encoding

While deterministic struct-FP by definition perfectly represent the chemical features of their corresponding molecules, spec-FP are statistical predictions and contain error. To train the model for use with such error-affected data, error-affected sim-FP were generated from struct-FP. For training, sim-FP were generated on the fly (during training) from struct-FP by random sampling from the CV-spec-FP dataset (minus the current training fold), using a procedure similar to the description in Dührkop et al.^[18] (‘first method’; Supplementary Algorithm 1).

More precisely, `x_spec_i^{*} + jitter` is pseudocode for adding a random number from `((uniform (0 , 1) − 0.5)) × noisefactor` to `x_spec_i^{*}` and subsequently clipping the results batchwise to the original range of the bit.

The sim-FP were either used verbatim (probabilistic input) or rounded to 0 or 1 (discrete input). In the final model, discrete input was used for both training and prediction because it led to superior results in correct structure retrieval. For evaluation and in inference mode, spec-FP were also correspondingly rounded.

Additionally, a method based on correlated sampling (similar to ‘second method’; Dührkop et al.^[18]) was implemented, which takes into account correlations between fingerprint bits. However, the method led to identical results in correct structure retrieval; therefore, the simpler method was further used.

The molecular formula was encoded as a vector `x^M ∈ N^m` for the *m* = 10 elements `E ∈ C,F,I,Cl,N,O,P,Br,S,H` (with `x_i^M` denoting the sum of atoms of element *E*_*i* in the molecule). We denote MF(*S*) the function returning the molecular formula for a structure *S*.

The aromatic canonical SMILES codes were split into tokens consisting of a single character (for example, C,c, =, N,3), the two-letter elements Br and Cl substituted as R and L, or a sequence of characters delimited by square brackets (for example, [nH], [N+]), denoting special environments. *t* = 36 tokens occurring >100 times in the training set were retained, the remaining tokens (20 tokens with a total of <2,000 occurrences) were discarded and ignored. All token sequences were prefixed with a start token ($), postfixed with a final token (*) and padded to a fixed length of *l* = 128 with a pad token (&). The sequences **s** were then transformed to a one-hot encoded matrix `Y^S ∈ {0 , 1}^{(l , t)}` (such that `Y_{i , j}^S = 1 ⇔ s_i = j`) with column vectors `y_i^S`.

### Data augmentation: element count and grammar balance

For promoting the formation of correct SMILES and the correct chemical formula, the input vector was augmented with a counter **v**_*i*. This vector counted the remaining atoms for each element, and open parentheses in the current sequence, starting from the molecular formula **x**^*M* (and zero open brackets) as the initial state. Formally,

`v_i = Hint (y_i^S , y_i^H , v_{i − 1} , x^M) = {Counter_M (Concatenate (y_i^S , y_i^H) , v_{i − 1}) , i > 0 Concatenate (x^M , 0) , i = 0)`

The counter matrix *M* consisted of an upper part mapping input tokens, a row mapping the predicted implicit hydrogen count to the hydrogen element, and a row mapping tokens (,) to 1,−1, respectively:

|  |  | (tokens) |  |  |  |  |  |  |  |  |  |  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  |  | C | c | [C−] | N | n | [nH] | ... | ( | ) | ‘H’ |  |
| *M* = | C | 1 | 1 | 1 | 0 | 0 | 0 |  | 0 | 0 | 0 | (elements) |
|  | N | 0 | 0 | 0 | 1 | 1 | 1 |  | 0 | 0 | 0 |  |
|  | … |  |  |  |  |  |  |  |  |  |  |  |
|  | H | 0 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 1 | (implicit H) |
|  | () | 0 | 0 | 0 | 0 | 0 | 0 |  | −1 | 1 | 0 | (parentheses) |

### Data augmentation: hydrogen count estimation

As opposed to heavy atom counts, which are directly specified by tokens in the SMILES sequence, hydrogens are implicitly described, and assigned after constructing the molecular graph. For use in data augmentation (see above), we estimated implicit hydrogens for every token in a partial SMILES sequence from the sequence context. We trained an LSTM network with parameters *ϕ*

`y ^_i^H , s_{i + 1}^Hcount = Hcount_ϕ (y_i^S , s_i^Hcount ; ϕ) : = Dense_ϕ^{< 1 >} ∘ LSTM_ϕ^{< 32 , 2 >} (…)`

where the output `y_i^H` is the estimated hydrogen count for token *i*. Instead of deriving the hydrogen count per sequence element from actual molecular graphs for training, we summed `y_tot^H = ∑_i y_i^H` and minimized the loss `L_ϕ = (y ^_tot^H − y_tot^H)^2`, such that the sum of hydrogens assigned to each sequence element (ignoring termination and padding tokens) matches the total count in the molecule given by *x*^*M*. Hcount is trained concomitantly, but separately from the remaining network (no gradients propagate through *y*^*H*). We note that because only left-hand context is available, ‘hydrogen equivalents’ can be positive or negative numbers (for example, a branch opening may contribute a negative hydrogen).

### Fingerprint encoder and sequence decoder

The encoder block `Enc (x^F , x^M ; θ)` consists of a batch normalization layer and two dense layers (512 and 256 units, respectively; ReLU activation) to compute a latent code **z** from the concatenation of inputs **x**^*F* and **x**^*M*, and a dense layer (2*3*256 units, linear activation) to compute 2*3 initial states `s_0^Dec` for three LSTM layers of 256 units each from the latent code **z**.

Similar to related work, the decoder was implemented as an LSTM with three layers of 256 units per layer and a final dense layer with the number of output tokens. The input to the LSTM consists of the context vector **z** (constant over the sequence), the preceding sequence token `y_i^S`, the molecule target vector **v**_*i* and the LSTM state `s_i^Dec`:

`v^{i n} = BatchNorm_θ ∘ Concatenate (y_i^S , v_i , z) P ^ (y_{i + 1}^S) , s_{i + 1}^Dec : = Dec (v^{i n} , s_i^Dec ; θ) = Softmax ∘ Dense_θ^{⟨ t ⟩} ∘ LSTM_θ^{⟨ 256 , 3 ⟩} ( … )`

Parameters *θ* (for Enc,Dec) and *ϕ* (for Hcount) were found (in parallel, but independently) through training in teacher-forcing manner^[48] to minimize the categorical cross entropy loss.

As in common image captioning models^[49], the latent space is not explicitly regularized; the translation task (from fingerprint features to SMILES representation) is expected to be a bona fide regularizer, given a small enough latent space. In variational inference, (over)regularized models with complex decoders (particularly when trained with teacher forcing) tend to ignore latent code^[50],[51]. This may be acceptable in tasks where a higher diversity of results is desired. However, the present task requires decoding to be as precise as possible. Multiple regularized models were additionally examined: for example, a VAE-like model regularized with Kullback–Leibler divergence (KL-VAE) or with the more information-preserving maximum mean divergence (MMD-VAE); and a model regularized by imposing the additional objective of reconstructing the true structural fingerprint of a compound from a spectrum-predicted fingerprint. All models with additional regularization performed worse than the base model.

### Implementation and training details

The model, evaluation code and Docker container was implemented in Keras/Tensorflow, version 2.4.1 on Python 3.7.10, with associated packages (Reporting summary): matplotlib 3.3.4, pyteomics 4.4.1, rdkit 2020.09.1.0 and 2021.03.1, scipy 1.6.1, sqlite3 3.35.2, tqdm 4.59.0, dill 0.3.3, h5py 2.10.0, jpype1 1.2.1, numpy 1.19.2, pandas 1.2.3, requests 2.25.1, selfies 1.0.3, spectrum_utils 0.3.4, tensorflow 2.4.1, bitstring 3.1.7, chempy 0.8.0, pywebio 1.3.3, molmass 2020.6.10, pyyaml 5.4.1; based on Miniconda 4.10.3, with additional Java libraries BitToBoolean (edu.rutgers.sakai.java.util.BitToBoolean, no version) and ProgressBar (me.tongfei.progressbar 0.8.1), and the shell utility yq (4.9.6) Java code was compiled with Maven 3.7.0 for OpenJDK 11. The network was trained with stochastic gradient descent using the Adam optimizer^[52] with a learning rate of 0.001, *β*_100 = 0.9, *β*_2 = 0.999 and `ϵ = 1 0^{− 7}` over 30 epochs. Although the evaluation loss on sim-FP continued to minimally improve up to epoch 30, the evaluation performance of models did not improve or decrease meaningfully anymore after approximately 15 epochs. For evaluation, the weights after 20 epochs were used for all models. Because weights were only stored if the loss had improved over the last epoch, not all folds have a weight at epoch 20; in this case, the last preceding weight was used. The model was trained on an HPC cluster on a GPU node, using one dedicated Nvidia GTX 1080 or Nvidia GTX 1080 Ti GPU, five cores of a Xeon E5-2630v4 processor, and 80 GB RAM. Training time was approximately 45 min per epoch.

### Prediction

For sequence prediction from spec-FP, the latent code **z** and starting states `s_0^Dec` were predicted with the encoder. For hydrogen prediction, `s_0^Hcount` was initialized with zeros; for formula/grammar hinting, `v_0 = Concatenate (x^M , 0)` as stated above. Given **z** and the combined initial state `s_0 = (s^Dec , s^Hcount , v)_0`, a beam search with beam width typically *k* = 128 was performed with the decoder as described in Supplementary Algorithm 2, with argtop_*k*(**x**) the positions of the top-*k* elements in vector **x**. In the implementation, the decoding is performed in parallel for multiple queries.

For evaluation, structure–disjoint cross-validation was used; that is, the model used for structure prediction for any CV-spec-FP was trained without any fingerprints for this structure in the CV-spec-FP dataset used for fingerprint simulation.

For ablation studies, stochastic decoding was additionally used. Here, *k* sequences are sampled independently. Starting with the initial token, and the given (deterministic) starting state, a token *y*_*i*+1 = *t* is sampled according to its probability distribution `P ^ (y_{i + 1}^S = t)`, until the termination token is sampled.

### Recurrent neural network score and modified Platt score

The RNN score is the (log) probability of a SMILES sequence under the RNN model, given the input. It is calculated by adding the log probabilities for each predicted token over the sequence:

`RNNscore = ∑_i log P ^ (y_i^S) ∣ y_{1 . . i − 1}^S`

The modified Platt score^[8],[53] measures the match between a spec-FP `x^F ∈ R^n` and a struct-FP **y**^*F* for a structure *S*; `y^F = FP (S) ∈ {0 , 1}^n`, taking into account the predicted Platt probability (after additive smoothing) and the CSI:FingerID prediction statistics for each bit. The sensitivity `a_i = TP_i / (TP_i + FN_i)` and specificity `b_i = TN_i / (TN_i + FP_i)` (with TN indicating the true negatives, TP the true positives, FP the false positives and FN the false negatives for bit *i*, respectively) are obtained from CSI:FingerID output. The ModPlatt score is then calculated as follows:

`ModPlatt (x^F , y^F) = ∑ i ∈ (1 . . 3609) {0.75 log x_i^F + 0.25 log (1 − a_i) , x_i^F ≥ 0.5 , y_i^F = 1 0.75 log (1 − x_i^F) , x_i^F ≥ 0.5 , y_i^F = 0 0.75 log x_i^F , x_i^F < 0.5 , y_i^F = 1 0.75 log (1 − x_i^F) + 0.25 log (1 − b_i) , x_i^F < 0.5 , y_i^F = 0)`

### Evaluation metrics

The model and the corresponding baselines were compared with multiple metrics. The following scores were calculated for every instance of a dataset, and their median and first and third quartiles, and/or their histograms, were reported.

- ‘% valid SMILES’: for every instance of a dataset, the percentage of predicted sequences that could be successfully parsed to a molecule using RDKit without any modifications.
- ‘% correct MF’: for every instance of a dataset, the percentage of predicted sequences that could be successfully parsed to a molecule using RDKit without any modifications, and that additionally matched the molecular formula of the correct structure.
- ‘Modified Platt score’: for every instance of a dataset, the modified Platt score of the highest-ranked candidate versus the query fingerprint. This score is a direct measure of how closely the generated candidate approaches the target fingerprint.This metric was calculated both for modified Platt-ranked and RNN score-ranked results.The top score by modified Platt ranking is (trivially) the highest modified Platt score overall (the score of the candidate with the highest score).The top score by RNN ranking is the modified Platt score of the candidate that ranks highest by RNN score.
- ‘Similarity’: for every instance of a dataset, the Tanimoto similarity of the highest-ranked candidate to the correct structure, based on the full (8,925-bit) fingerprint of the molecule parsed from SMILES and the correct structure. For this analysis, SMILES that parse to the correct structure are removed from the result set. This permits to compare chemical accuracy of the model with, for example, the training set, without biasing the analysis based on the presence or absence of the correct structure in the dataset.This metric was calculated both for modified Platt-ranked and RNN score-ranked results.The score was calculated by selecting the candidate with the highest modified Platt score or highest RNN score, respectively, and calculating Tanimoto similarity to the correct structure.We note that this is not necessarily the highest Tanimoto similarity overall, as there is no way to find the candidate with the highest Tanimoto similarity without knowing the correct structure.

The following scores were calculated for an entire dataset:

- retrieval (‘% found’): the fraction of instances for which the correct structure was present in the set of predicted structures
- rank (top-*n* retrieval): the fraction of instances for which the correct structure was at rank *n* or better in the ordered set of predicted structuresThis metric was calculated both for modified Platt-ranked and RNN score-ranked results.

Results were post-processed, analyzed and plotted with R 4.0.4 and 4.1.1 with packages colorblindr ([https://github.com/clauswilke/colorblindr/](https://github.com/clauswilke/colorblindr)) 0.1.0@e6730be, directlabels 2021.1.13, ggthemes 4.2.4, glue 1.4.2, gridExtra 2.3, khroma 1.7.0, RColorBrewer 1.1-2, scales 1.1.1 and tidyverse 1.3.1.

### De novo annotation of bryophyte metabolites

The dataset [MTBLS709](https://www.ebi.ac.uk/metabolights/MTBLS709) was downloaded from the MetaboLights repository ([ftp://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS709](https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS709)). Using an R script, the 10,436 MS^2 spectra were consolidated by precursor (within 0.002 *m/z*) and similarity (>0.9), and uninformative spectra were removed to yield a dataset of 4,628 spectra. The dataset was submitted to GNPS for further clustering, molecular networking, initial annotation and visualization ([https://gnps.ucsd.edu/ProteoSAFe/status.jsp?task=b8b481147b844ebda2481bf9656baec8](https://gnps.ucsd.edu/ProteoSAFe/status.jsp?task)). From the resulting clustered spectra set, the 576 spectra with *m/z* < 500 were selected. For completeness, the entire dataset (667 spectra up to *m/z* 750) was also processed. Spectra were processed with SIRIUS 4.4.29 for formula prediction (SIRIUS with profile Q-TOF and 20 ppm maximal MS^2 deviation, standard settings; ZODIAC with standard settings), fingerprint prediction and structure annotation (CSI:FingerID, search in ‘all databases except in silico’). The resulting dataset was filtered to retain only instances with high-confidence formula annotation of ≥80% explained peaks, ≥90% explained intensity and ≥0.9 ZODIAC score; 224 spectra) and used as input for de novo structure prediction.

The structure candidates from database search and de novo prediction were both ranked by modified Platt score and the top candidate selected. Instances where the top candidate from de novo prediction was a markedly better spectrum fit (`ModPlatt_MSNovelist − ModPlatt_database > 50`) were selected for further analysis (seven instances). The corresponding MS^2 spectra were analyzed by hand, by library search (NIST MS version 2.4, in MS/MS Hybrid mode; product ion tolerance 0.02 *m/z*) with the NIST 20 library and the MassBank library, and using the NIST MS Interpreter (version 3.4.4; using protonated mass and 20 ppm).

We note that the implementation and parameters of the modified Platt score are minimally different from the score implemented in SIRIUS 4.4.29, and in rare exceptions the top candidate found by the modified Platt score might differ from the SIRIUS top candidate; however, rescoring was necessary to achieve a comparison based on the same metric.

### Reporting summary

Further information on research design is available in the Nature Research Reporting Summary linked to this article.

## Online content

Any methods, additional references, Nature Research reporting summaries, source data, extended data, supplementary information, acknowledgements, peer review information; details of author contributions and competing interests; and statements of data and code availability are available at 10.1038/s41592-022-01486-3.

## Acknowledgements

The authors thank M. Fleischauer for support with the CSI:FingerID web service and SIRIUS, and the HPC team of the ETH Zurich Scientific IT service for providing cluster support. This project was supported by grants from the Strategic Focal Area on Personalized Health and Related Technologies (PHRT) of the ETH Domain (to N.Z.). The funders had no role in study design, data collection and analysis, decision to publish or preparation of the manuscript.

## Author contributions

M.A.S. conceived the idea, implemented, trained and evaluated the model. K.D. and S.B. developed the fingerprint simulation, processed the training data and contributed to the evaluation method. N.Z. supervised the study. All authors contributed to writing the manuscript.

## Peer review

### Peer review information

*Nature Methods* thanks Corey Broeckling and the other, anonymous, reviewer(s) for their contribution to the peer review of this work. Primary Handling Editor: Arunima Singh, in collaboration with the *Nature Methods* team. Peer reviewer reports are available.

## Data availability

The dataset and scripts required to reproduce the validation, bryophyte analysis and figures are provided on Zenodo at 10.5281/zenodo.5705830. The dataset [MTBLS709](https://www.ebi.ac.uk/metabolights/MTBLS709) analyzed during the current study is available in the MetaboLights repository at https://www.ebi.ac.uk/metabolights/MTBLS709. Processed data are available on the GNPS repository at https://gnps.ucsd.edu/ProteoSAFe/status.jsp?task=b8b481147b844ebda2481bf9656baec8. The HMDB and COCONUT databases are available on Zenodo at https://zenodo.org/record/3375500 and https://zenodo.org/record/3778405. The DSSTox database is available at [ftp://newftp.epa.gov/COMPTOX/Sustainable_Chemistry_Data/Chemistry_Dashboard/MetFrag_metadata_files/CompTox_17March2019_SelectMetaData.csv](https://newftp.epa.gov/COMPTOX/Sustainable_Chemistry_Data/Chemistry_Dashboard/MetFrag_metadata_files/CompTox_17March2019_SelectMetaData.csv). All further data are available from the authors on reasonable request.

## Code availability

MSNovelist is available on GitHub (https://github.com/meowcat/MSNovelist) or as a Docker image on Dockerhub (stravsm/msnovelist). The software requires a Docker installation, and can be run as a pure command line tool or with a simple web interface. It was tested on Windows and Linux (Ubuntu 18.04, 20.04) computers with 16 or 32 GB RAM. Processing of a single spectrum takes <5 min. Processing of the entire bryophyte dataset (550 spectra) requires 1 h on a workstation with ten cores, and 2.5 h on a laptop with four cores. Note that high-*m/z* molecules may require a long time for spectral fragmentation tree computation.

## Competing interests

S.B. and K.D. are cofounders of Bright Giant. The remaining authors declare no competing interests.

## Supplementary Tables 1-4 (transcribed from SupplementaryTables.xlsx, MOESM4)

Columns: valid SMILES (mean % of generated sequences per instance; # instances with >0), correct MF (mean %; # >0), retrieval (% found anywhere in output; top 1 / top 5 / top 10), modified Platt score of the top-ranked candidate (median, q25, q75), Tanimoto similarity of the top-ranked *incorrect* candidate to the truth (median, q25, q75; 8,925-bit fingerprint). The second header row gives n for each metric group. Fractions are as in the spreadsheet (0.2485 = 24.85%). 'stochastic' = naive model without MF/Hcount, stochastic decoding. In the baseline rows the spreadsheet puts values under 'correct MF # >0' (e.g. 1 for database search, 0.9086 for training-set baselines) whose meaning is not defined in the caption; they are reproduced as-is. 'database search' = CSI:FingerID/SIRIUS on PubChem.

### Supplementary Table 1: Evaluation results for dataset GNPS. "# > 0": number of instances with at least one valid/MF-matching structure; q25: 25th percentile; q75: 75th percentile. Evaluation metrics are described in Online Methods. Where ranking does not apply, results are only shown once. Note that "% valid SMILES" and "% correct MF"for top-16 results are calculated relative to a maximum of 16 candidates.

| method | valid SMILES mean | valid SMILES # >0 | correct MF mean | correct MF # >0 | % found | top 1 | top 5 | top 10 | ModPlatt median | ModPlatt q25 | ModPlatt q75 | similarity median | similarity q25 | similarity q75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n | 3863 |  | 3863 |  | 3863 |  |  |  | 3545 |  |  | 3545 |  |  |
| **baselines** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| database search |  |  |  | 1 | 1 | 0.3906 | 0.6692 | 0.7385 | -5883 | -5932 | -5830 | 0.8369 | 0.6408 | 0.9144 |
| best from training set |  |  |  | 0.9086 | 0 |  |  |  | -5931 | -5989 | -5877 | 0.7397 | 0.5316 | 0.8813 |
| random from training set |  |  |  | 0.9086 | 0 |  |  |  | -6081 | -6178 | -6005 | 0.4548 | 0.3786 | 0.5741 |
| **ranked by ModPlatt** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MSNovelist, top-128 |  |  |  |  |  | 0.2485 | 0.3818 | 0.4082 | -5886 | -5932 | -5832 | 0.7965 | 0.6101 | 0.9074 |
| MSNovelist, no Hcount |  |  |  |  |  | 0.2539 | 0.3867 | 0.4113 | -5886 | -5933 | -5832 | 0.7996 | 0.6095 | 0.9076 |
| MSNovelist, no MF/Hcount |  |  |  |  |  | 0.2542 | 0.3857 | 0.4087 | -5889 | -5937 | -5832 | 0.7913 | 0.597 | 0.906 |
| MSNovelist, top-16 |  |  |  |  |  | 0.2312 | 0.3241 | 0.3332 | -5893 | -5943 | -5837 | 0.7776 | 0.5907 | 0.8931 |
| naïve gen, top-128 |  |  |  |  |  | 0.1709 | 0.256 | 0.2791 | -5923 | -5978 | -5865 | 0.6958 | 0.5373 | 0.8551 |
| naïve, no Hcount |  |  |  |  |  | 0.1809 | 0.2583 | 0.2772 | -5928 | -5985 | -5866 | 0.6866 | 0.5272 | 0.8496 |
| naïve gen, top-16 |  |  |  |  |  | 0.09966 | 0.1331 | 0.138 | -5978 | -6045 | -5901 | 0.5732 | 0.4683 | 0.7694 |
| **ranked by raw score** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MSNovelist, top-128 | 0.752 | 0.9997 | 0.5723 | 0.9943 | 0.4473 | 0.1874 | 0.3031 | 0.3458 | -5909 | -5966 | -5848 | 0.7368 | 0.5719 | 0.8676 |
| MSNovelist, no Hcount | 0.7822 | 1 | 0.395 | 0.9909 | 0.4408 | 0.1874 | 0.3153 | 0.3645 | -5906 | -5965 | -5847 | 0.7391 | 0.5706 | 0.8734 |
| MSNovelist, no MF/Hcount | 0.8533 | 1 | 0.1999 | 0.9687 | 0.4269 | 0.2125 | 0.3451 | 0.3829 | -5905 | -5963 | -5844 | 0.7447 | 0.571 | 0.879 |
| MSNovelist, top-16 | 0.8043 | 0.999 | 0.6377 | 0.9842 | 0.3342 | 0.1872 | 0.298 | 0.328 | -5910 | -5967 | -5848 | 0.7339 | 0.5698 | 0.8669 |
| naïve gen, top-128 | 0.885 | 1 | 0.7878 | 0.9956 | 0.3135 | 0.05126 | 0.1191 | 0.1613 | -6066 | -6155 | -5978 | 0.464 | 0.3946 | 0.5901 |
| naïve, no Hcount | 0.9198 | 1 | 0.5446 | 0.9964 | 0.306 | 0.0541 | 0.1248 | 0.1677 | -6069 | -6158 | -5981 | 0.4642 | 0.3894 | 0.5825 |
| naïve, no MF/Hcount | 0.9984 | 1 | 2.022e-06 | 0.0002589 | 0.0002589 |  |  |  |  |  |  |  |  |  |
| naïve, no MF/Hcount, stochastic | 0.8379 | 1 | 3.843e-05 | 0.004918 | 0 |  |  |  |  |  |  |  |  |  |
| naïve gen, top-16 | 0.9037 | 1 | 0.8062 | 0.9938 | 0.1398 | 0.04918 | 0.1072 | 0.131 | -6068 | -6156 | -5980 | 0.4661 | 0.3951 | 0.5904 |

### Supplementary Table 2: Evaluation results for dataset GNPS-OK. "# > 0": number of instances with at least one valid/MF-matching structure; q25: 25th percentile; q75: 75th percentile. Evaluation metrics are described in Online Methods. Where ranking does not apply, results are only shown once. For instances correctly identified in database search, coverage (omitted here) is identical to retrieval.

| method | valid SMILES mean | valid SMILES # >0 | correct MF mean | correct MF # >0 | % found | top 1 | top 5 | top 10 | ModPlatt median | ModPlatt q25 | ModPlatt q75 | similarity median | similarity q25 | similarity q75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n | 1507 |  | 1507 |  | 1507 |  |  |  | 1507 |  |  | 1507 |  |  |
| **baselines** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| database search |  |  |  | 1 | 1 | 1 | 1 | 1 | -5851 | -5889 | -5813 | 0.89 | 0.8094 | 0.9365 |
| best from training set |  |  |  | 0.8893 | 0 |  |  |  | -5921 | -5995 | -5866 | 0.7846 | 0.5844 | 0.8964 |
| random from training set |  |  |  | 0.8893 | 0 |  |  |  | -6108 | -6215 | -6013 | 0.4528 | 0.3813 | 0.5615 |
| **ranked by ModPlatt** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MSNovelist, top-128 |  |  |  |  |  | 0.611 | 0.6693 | 0.6766 | -5855 | -5893 | -5814 | 0.8962 | 0.8016 | 0.944 |
| MSNovelist, no Hcount |  |  |  |  |  | 0.6183 | 0.6693 | 0.6766 | -5854 | -5893 | -5813 | 0.8967 | 0.8029 | 0.9424 |
| MSNovelist, no MF/Hcount |  |  |  |  |  | 0.6103 | 0.6627 | 0.6673 | -5855 | -5896 | -5813 | 0.8921 | 0.7894 | 0.9418 |
| MSNovelist, top-16 |  |  |  |  |  | 0.5394 | 0.5732 | 0.5752 | -5860 | -5902 | -5816 | 0.8669 | 0.7566 | 0.9274 |
| naïve gen, top-128 |  |  |  |  |  | 0.3539 | 0.3724 | 0.3738 | -5898 | -5962 | -5843 | 0.7837 | 0.612 | 0.8873 |
| naïve, no Hcount |  |  |  |  |  | 0.3711 | 0.385 | 0.3857 | -5899 | -5970 | -5843 | 0.7624 | 0.5994 | 0.8793 |
| naïve gen, top-16 |  |  |  |  |  | 0.1849 | 0.1875 | 0.1875 | -5976 | -6057 | -5880 | 0.6133 | 0.495 | 0.8071 |
| **ranked by raw score** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MSNovelist, top-128 | 0.7221 | 1 | 0.526 | 0.998 | 0.6846 | 0.3917 | 0.5434 | 0.5918 | -5875 | -5926 | -5823 | 0.8185 | 0.7033 | 0.8971 |
| MSNovelist, no Hcount | 0.7525 | 1 | 0.3721 | 0.9927 | 0.6799 | 0.3956 | 0.5533 | 0.611 | -5872 | -5921 | -5821 | 0.8221 | 0.7133 | 0.8996 |
| MSNovelist, no MF/Hcount | 0.8315 | 1 | 0.1729 | 0.9735 | 0.6693 | 0.4447 | 0.6004 | 0.6382 | -5868 | -5922 | -5819 | 0.8358 | 0.7106 | 0.9066 |
| MSNovelist, top-16 | 0.7816 | 0.9993 | 0.6013 | 0.9914 | 0.5752 | 0.3917 | 0.5374 | 0.5693 | -5875 | -5927 | -5823 | 0.8168 | 0.7006 | 0.8969 |
| naïve gen, top-128 | 0.877 | 1 | 0.7717 | 0.998 | 0.3738 | 0.0782 | 0.165 | 0.2273 | -6075 | -6169 | -5962 | 0.4779 | 0.402 | 0.6154 |
| naïve, no Hcount | 0.9159 | 1 | 0.5257 | 0.998 | 0.3863 | 0.08151 | 0.175 | 0.2326 | -6084 | -6177 | -5974 | 0.4713 | 0.3959 | 0.5877 |
| naïve, no MF/Hcount | 0.9984 | 1 | 0 | 0 | 0 |  |  |  |  |  |  |  |  |  |
| naïve, no MF/Hcount, stochastic | 0.8399 | 1 | 2.589e-05 | 0.003313 | 0 |  |  |  |  |  |  |  |  |  |
| naïve gen, top-16 | 0.8957 | 1 | 0.7884 | 0.9954 | 0.1875 | 0.07621 | 0.1504 | 0.1783 | -6079 | -6168 | -5966 | 0.4809 | 0.4023 | 0.6191 |

### Supplementary Table 3: Evaluation results for dataset CASMI. "# > 0": number of instances with at least one valid/MF-matching structure; q25: 25th percentile; q75: 75th percentile. Evaluation metrics are describe in Online Methods. Where ranking does not apply, results are only shown once.

| method | valid SMILES mean | valid SMILES # >0 | correct MF mean | correct MF # >0 | % found | top 1 | top 5 | top 10 | ModPlatt median | ModPlatt q25 | ModPlatt q75 | similarity median | similarity q25 | similarity q75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n | 127 |  | 127 |  | 127 |  |  |  | 118 |  |  | 118 |  |  |
| **baselines** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| database search |  |  |  | 1 | 1 | 0.3701 | 0.6535 | 0.7795 | -5896 | -5926 | -5872 | 0.8132 | 0.6229 | 0.9079 |
| best from training set |  |  |  | 0.9055 | 0 |  |  |  | -5923 | -5960 | -5895 | 0.7404 | 0.558 | 0.8709 |
| random from training set |  |  |  | 0.9055 | 0 |  |  |  | -6022 | -6094 | -5972 | 0.4595 | 0.3892 | 0.584 |
| **ranked by ModPlatt** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MSNovelist, top-128 |  |  |  |  |  | 0.2598 | 0.4488 | 0.5039 | -5897 | -5921 | -5875 | 0.7681 | 0.6101 | 0.8829 |
| MSNovelist, no Hcount |  |  |  |  |  | 0.2677 | 0.4567 | 0.4803 | -5897 | -5921 | -5873 | 0.7609 | 0.5964 | 0.8904 |
| MSNovelist, no MF/Hcount |  |  |  |  |  | 0.2598 | 0.4567 | 0.4882 | -5901 | -5926 | -5877 | 0.7783 | 0.5849 | 0.8841 |
| MSNovelist, top-16 |  |  |  |  |  | 0.2598 | 0.4094 | 0.4252 | -5902 | -5926 | -5878 | 0.726 | 0.5724 | 0.8738 |
| naïve gen, top-128 |  |  |  |  |  | 0.2441 | 0.4016 | 0.4173 | -5910 | -5944 | -5880 | 0.6884 | 0.5643 | 0.8379 |
| naïve, no Hcount |  |  |  |  |  | 0.2677 | 0.4252 | 0.4646 | -5909 | -5954 | -5879 | 0.6794 | 0.5519 | 0.842 |
| naïve gen, top-16 |  |  |  |  |  | 0.2126 | 0.315 | 0.3307 | -5923 | -5985 | -5896 | 0.6278 | 0.5041 | 0.7839 |
| **ranked by raw score** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MSNovelist, top-128 | 0.732 | 1 | 0.5194 | 0.9921 | 0.5748 | 0.2205 | 0.3858 | 0.4567 | -5914 | -5948 | -5886 | 0.6944 | 0.5577 | 0.8232 |
| MSNovelist, no Hcount | 0.7726 | 1 | 0.3847 | 0.9921 | 0.5354 | 0.2362 | 0.4016 | 0.4567 | -5915 | -5951 | -5885 | 0.6879 | 0.563 | 0.8232 |
| MSNovelist, no MF/Hcount | 0.8386 | 1 | 0.194 | 0.9843 | 0.5276 | 0.2362 | 0.4331 | 0.4882 | -5910 | -5945 | -5888 | 0.7021 | 0.5696 | 0.8354 |
| MSNovelist, top-16 | 0.7854 | 1 | 0.6216 | 0.9843 | 0.4331 | 0.2205 | 0.3937 | 0.4331 | -5914 | -5948 | -5886 | 0.6944 | 0.5577 | 0.8232 |
| naïve gen, top-128 | 0.8565 | 1 | 0.768 | 1 | 0.4961 | 0.1181 | 0.252 | 0.3228 | -5998 | -6093 | -5933 | 0.4863 | 0.3931 | 0.6308 |
| naïve, no Hcount | 0.8928 | 1 | 0.5843 | 0.9921 | 0.5197 | 0.1024 | 0.2283 | 0.3071 | -6015 | -6105 | -5943 | 0.4591 | 0.3918 | 0.5712 |
| naïve, no MF/Hcount | 0.9922 | 1 | 0 | 0 |  |  |  |  |  |  |  |  |  |  |
| naïve, no MF/Hcount, stochastic | 0.8275 | 1 | 0 | 0 |  |  |  |  |  |  |  |  |  |  |
| naïve gen, top-16 | 0.8937 | 1 | 0.8002 | 0.9921 | 0.3307 | 0.126 | 0.2598 | 0.2913 | -5998 | -6087 | -5934 | 0.4875 | 0.3984 | 0.6121 |

### Supplementary Table 4: Evaluation results for dataset CASMI-OK. "# > 0": number of instances with at least one valid/MF-matching structure; q25: 25th percentile; q75: 75th percentile. Evaluation metrics are described in Online Methods. Where ranking does not apply, results are only shown once. For instances correctly identified in database search, coverage (omitted here) is identical to retrieval.

| method | valid SMILES mean | valid SMILES # >0 | correct MF mean | correct MF # >0 | % found | top 1 | top 5 | top 10 | ModPlatt median | ModPlatt q25 | ModPlatt q75 | similarity median | similarity q25 | similarity q75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n | 47 |  | 47 |  | 47 |  |  |  | 47 |  |  | 47 |  |  |
| **baselines** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| database search |  |  |  | 1 | 1 | 1 | 1 | 1 | -5887 | -5909 | -5856 | 0.8865 | 0.8008 | 0.9257 |
| best from training set |  |  |  | 0.8936 | 0 |  |  |  | -5920 | -5955 | -5893 | 0.743 | 0.6241 | 0.8619 |
| random from training set |  |  |  | 0.8936 | 0 |  |  |  | -6022 | -6096 | -5966 | 0.4482 | 0.3725 | 0.5814 |
| **ranked by ModPlatt** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MSNovelist, top-128 |  |  |  |  |  | 0.6383 | 0.7234 | 0.7447 | -5884 | -5909 | -5862 | 0.8427 | 0.7625 | 0.904 |
| MSNovelist, no Hcount |  |  |  |  |  | 0.7021 | 0.8085 | 0.8298 | -5887 | -5907 | -5856 | 0.8443 | 0.7412 | 0.9106 |
| MSNovelist, no MF/Hcount |  |  |  |  |  | 0.6596 | 0.7447 | 0.7447 | -5888 | -5911 | -5862 | 0.8631 | 0.7653 | 0.9192 |
| MSNovelist, top-16 |  |  |  |  |  | 0.5745 | 0.617 | 0.617 | -5889 | -5912 | -5863 | 0.7939 | 0.6985 | 0.904 |
| naïve gen, top-128 |  |  |  |  |  | 0.5106 | 0.5532 | 0.5532 | -5902 | -5932 | -5875 | 0.7664 | 0.6055 | 0.846 |
| naïve, no Hcount |  |  |  |  |  | 0.5532 | 0.5532 | 0.5532 | -5897 | -5937 | -5869 | 0.7575 | 0.5999 | 0.8511 |
| naïve gen, top-16 |  |  |  |  |  | 0.4043 | 0.4043 | 0.4043 | -5917 | -5980 | -5890 | 0.6516 | 0.5641 | 0.8217 |
| **ranked by raw score** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MSNovelist, top-128 | 0.7192 | 1 | 0.491 | 1 | 0.7447 | 0.4255 | 0.5532 | 0.6383 | -5905 | -5925 | -5869 | 0.7266 | 0.6692 | 0.8459 |
| MSNovelist, no Hcount | 0.7525 | 1 | 0.3504 | 1 | 0.8298 | 0.4681 | 0.6809 | 0.7447 | -5892 | -5924 | -5867 | 0.7782 | 0.666 | 0.8448 |
| MSNovelist, no MF/Hcount | 0.8461 | 1 | 0.1651 | 0.9787 | 0.7447 | 0.4043 | 0.6809 | 0.7234 | -5897 | -5936 | -5874 | 0.7732 | 0.6701 | 0.8477 |
| MSNovelist, top-16 | 0.7779 | 1 | 0.5997 | 0.9787 | 0.617 | 0.4255 | 0.5532 | 0.617 | -5905 | -5925 | -5869 | 0.7266 | 0.6692 | 0.8459 |
| naïve gen, top-128 | 0.8349 | 1 | 0.7395 | 1 | 0.5532 | 0.1702 | 0.3191 | 0.383 | -5993 | -6114 | -5924 | 0.4974 | 0.3865 | 0.6794 |
| naïve, no Hcount | 0.8803 | 1 | 0.5442 | 1 | 0.5532 | 0.1915 | 0.3617 | 0.383 | -6018 | -6099 | -5909 | 0.4889 | 0.4112 | 0.632 |
| naïve, no MF/Hcount | 0.9922 | 1 | 0 | 0 |  |  |  |  |  |  |  |  |  |  |
| naïve, no MF/Hcount, stochastic | 0.8336 | 1 | 0 | 0 |  |  |  |  |  |  |  |  |  |  |
| naïve gen, top-16 | 0.871 | 1 | 0.7673 | 1 | 0.4043 | 0.1702 | 0.3191 | 0.383 | -5991 | -6107 | -5924 | 0.5207 | 0.4101 | 0.6794 |


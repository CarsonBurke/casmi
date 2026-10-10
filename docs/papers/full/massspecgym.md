<!-- Main text converted from https://arxiv.org/html/2410.23326 (v3); tables, equations and the Supplementary information taken from the v3 PDF https://arxiv.org/pdf/2410.23326 (pdftotext -layout) and rebuilt by hand. Table/figure numbers follow the PDF. References, acknowledgements, competing-interest statement and NeurIPS checklist removed. Inline citations are kept as [n] but the reference list is not included. -->

# MassSpecGym: A benchmark for the discovery and identification of molecules

*Authors:* Roman Bushuiev, Anton Bushuiev, Niek F. de Jonge, Adamo Young, Fleming Kretschmer, Raman Samusevich, Janne Heirman, Fei Wang, Luke Zhang, Kai Dührkop, Marcus Ludwig, Nils A. Haupt, Apurva Kalia, Corinna Brungs, Robin Schmid, Russell Greiner, Bo Wang, David S. Wishart, Li-Ping Liu, Juho Rousu, Wout Bittremieux, Hannes Rost, Tytus D. Mak, Soha Hassoun, Florian Huber, Justin J.J. van der Hooft, Michael A. Stravs, Sebastian Böcker, Josef Sivic, Tomáš Pluskal

*Venue:* 38th Conference on Neural Information Processing Systems (NeurIPS 2024) Track on Datasets and Benchmarks. arXiv:2410.23326v3 [q-bio.QM], 14 Feb 2025. Source: https://arxiv.org/abs/2410.23326


## Abstract

The discovery and identification of molecules in biological and environmental samples is crucial for advancing biomedical and chemical sciences. Tandem mass spectrometry (MS/MS) is the leading technique for high-throughput elucidation of molecular structures. However, decoding a molecular structure from its mass spectrum is exceptionally challenging, even when performed by human experts. As a result, the vast majority of acquired MS/MS spectra remain uninterpreted, thereby limiting our understanding of the underlying (bio)chemical processes. Despite decades of progress in machine learning applications for predicting molecular structures from MS/MS spectra, the development of new methods is severely hindered by the lack of standard datasets and evaluation protocols. To address this problem, we propose MassSpecGym – the first comprehensive benchmark for the discovery and identification of molecules from MS/MS data. Our benchmark comprises the largest publicly available collection of high-quality labeled MS/MS spectra and defines three MS/MS annotation challenges: de novo molecular structure generation, molecule retrieval, and spectrum simulation. It includes new evaluation metrics and a generalization-demanding data split, therefore standardizing the MS/MS annotation tasks and rendering the problem accessible to the broad machine learning community. MassSpecGym is publicly available at https://github.com/pluskal-lab/MassSpecGym .

## 1 Introduction

*[Figure 1: MassSpecGym provides three challenges for benchmarking the discovery and identification of new molecules from MS/MS spectra . The provided challenges abstract the process of scientific discovery from biological and environmental samples into well-defined machine learning problems.]*

The discovery and identification of small molecules profoundly influence numerous scientific fields, including organic chemistry [ 1 ] , molecular biology [ 2 ] , drug development [ 3 ] , disease diagnosis [ 4 ] , environmental analysis [ 5 ] , and space exploration [ 6 ] . Despite significant progress, it is estimated that only a small fraction of molecules across the kingdoms of life have been discovered [ 7 ] . Tandem mass spectrometry (MS/MS) is the most widely used technique for elucidating molecular structures from biological and environmental samples, supporting a wide range of applications in biotechnology and medicine [ 8 ] . In drug development, MS/MS is crucial for identifying novel bioactive compounds [ 9 ] , such as those targeting cancer and infectious diseases [ 7 ] . MS/MS also plays a key role in clinical settings for determining appropriate drug dosages and assessing potential side effects [ 10 ] . In environmental analysis, it enables the detection of pollutants at trace levels, which is vital for monitoring and preserving environmental health [ 11 ] . Moreover, MS/MS addresses various challenges in structural biology, including the discovery of ligands that bind to target proteins [ 12 ] and the elucidation of metabolic pathways [ 13 ] .

When analyzing a sample, a mass spectrometer typically generates thousands of tandem mass spectra, each characterizing a specific molecule present in the sample. While the annotation of mass spectra with molecular structures is inherent to mass spectrometry, it remains a significant challenge. From typical samples of interest, typically less than 10% of MS/MS spectra are annotated using state-of-the-art methods [ 14 , 15 ] . As a result, the natural chemical space remains largely unexplored, thereby hindering scientific advancements.

To generate an MS/MS spectrum, a mass spectrometer follows an intricate multi-step procedure. First, the instrument ionizes the molecule using methods such as electrospray ionization (ESI). During this process, the molecule gains additional atoms, known as the ionization adduct. Subsequently, the ionized molecule (often referred to as precursor ion) is fragmented using collision-induced dissociation (CID), higher energy collisional dissociation (HCD), or other fragmentation method [ 16 ] . Finally, for each individual fragment ion, the instrument records its (i) mass-to-charge ratio (m/z value; the charge is typically equal to one for small molecules) and (ii) its corresponding abundance (signal intensity). The collection of these two-dimensional data points, characterizing the molecule as a distribution of fragment masses, is referred to as a tandem mass spectrum, MS/MS spectrum, or MS2 spectrum.

The most notable progress in MS/MS annotation has been achieved by machine learning methods augmented with combinatorial optimization and domain expertise [ 17 , 18 ] . However, these methods have not seen significant improvements in recent years due to their lack of scalability and small return of increased human knowledge. In contrast, recent years have witnessed numerous purely data-driven deep learning models performing competitively or even surpassing the classic approaches [ 19 , 20 , 21 , 22 , 23 , 24 , 25 , 26 , 27 ] . Nevertheless, the development of this new generation of modern machine learning methods for MS/MS spectrum annotation is currently hindered by multiple factors. These factors include the heterogeneity of data acquired under different mass spectrometry settings, the scarcity of high-quality annotated spectra, variations in data pre-processing techniques, inconsistencies in data splitting methods resulting in data leakage, differences in approaches to MS/MS annotation, varying evaluation metrics, and the proprietary nature of many datasets. As a result, developing a machine learning algorithm for mass spectrum annotation currently necessitates mass spectrometry domain expertise, rigorous data preparation, and the reevaluation of existing methods for benchmarking purposes.

At the same time, dataset collection and benchmarking efforts have been one of the key drivers responsible for breakthrough progress in machine-learning-driven fields, for example: ImageNet [ 28 ] , SQuAD [ 29 ] , Gym [ 30 ] , ProteinGym [ 31 , 32 ] , and OGB [ 33 ] . Inspired by these efforts, we propose MassSpecGym – a new public dataset of MS/MS spectra and a unified benchmarking protocol for MS/MS spectrum annotation ( Figure 1 ). Our dataset provides a standardized collection of 231 thousand high-quality mass spectra representing 29 thousand unique molecular structures, making it the largest publicly available dataset. 10 thousand molecules (33%) present in the dataset are derived from our newly measured in-house data (i.e., MSnLib library presented in [ 34 ] ). Additionally, we provide a curated selection of large unlabeled datasets of mass spectra and molecules allowing for the combination of supervised and unsupervised methods [ 20 , 35 ] . Importantly, we develop a new splitting procedure based on the edit distance of molecular structures and divide our dataset into non-leaking train-validation-test folds. The MassSpecGym benchmark defines three MS/MS annotation challenges: de novo molecular structure generation, molecule retrieval, and spectrum simulation. We make each of the challenges easily accessible to the broad machine learning community by providing MassSpecGym through a user-friendly interface leveraging PyTorch Lightning and Hugging Face platforms [Footnote 1: https://github.com/pluskal-lab/MassSpecGym]. Users can build new models on top of the prepared components and submit their results to the Papers With Code leaderboard. We anticipate that our unified benchmark will have a significant impact on the community by enabling reproducible research and accelerating the development of new MS/MS spectrum annotation methods.

## 2 Related work

**Table 1: MassSpecGym is the largest publicly available dataset of high-quality labeled MS/MS spectra. Our quality assessment workflow eliminates noisy or corrupted spectra and ensures reliable molecular labels and metadata (Section 3.3). The "Split" column highlights that, unlike other large-scale datasets, MassSpecGym provides a pre-defined data split.**

| Dataset | Spectra | High-quality spectra | Molecules | Split |
|---|---|---|---|---|
| GNPS [36] | 322K | 104K | 16K | ✗ |
| MoNA [37] | 98K | 62K | 10K | ✗ |
| MassBank [38] | 62K | 58K | 4K | ✗ |
| MIST CANOPUS [19] | 11K | ≤ 11K | ≤ 9K | ✓ |
| MassSpecGym (ours) | 231K | 231K | 29K | ✓ |

(Split-column check marks for MIST CANOPUS and MassSpecGym as extracted from the PDF layout; the PDF places two ✓ marks in the last column.)

#### Labeled MS/MS data.

The creation of spectral libraries is driven by the desire to facilitate the annotation of a measured query spectrum [ 39 , 40 ] . A spectral library catalogues a molecule and one or more of its spectra that are measured under different mass spectrometry instrument conditions. There are in-house private spectral libraries, commercial libraries, and openly accessible crowd-sourced libraries. MassBank [ 38 ] , MassBank of North America (MoNA) [ 37 ] and GNPS [ 36 ] are the three largest crowd-sourced libraries comprising tens of thousands of molecules in total. The National Institute of Standards and Technology (NIST) provides a variety of for-purchase spectral libraries comprising up to 52 thousand compounds. However, NIST libraries are not available for machine learning due to licensing restrictions. A similar situation exists with mzCloud [ 41 ] , which provides MS/MS spectra for 32 thousand compounds but cannot be downloaded and used outside its native web interface.

The availability of spectral libraries has provided labeled datasets for supervised machine learning, but there are many challenges. These libraries are relatively small, covering only thousands to tens of thousands of molecules. Consequently, many annotation tools combine data from various libraries, including proprietary sources, limiting reproducibility and introducing biases. Public crowd-sourced datasets often contain low-quality, noisy mass spectra or invalid metadata, necessitating custom pre-processing and filtering techniques. While these techniques aim to improve dataset quality, they often limit the applicability and reproducibility of the corresponding machine learning methods. Additionally, the heterogeneity and non-standardization of mass spectrometry instruments and parameters challenge effective learning from spectral libraries. Our MassSpecGym dataset offers the first carefully curated and standardized collection of MS/MS spectra, maintaining high quality and surpassing existing datasets in size ( Table 1 ).

#### Train-validation-test splitting of MS/MS data.

Most of the previous studies split labeled MS/MS data such that molecules with identical planar structures do not appear in different training, validation, and test sets [ 17 , 35 , 24 , 19 , 21 ] . This is achieved by using distinct 2D InChiKey hash descriptions of molecules for each data fold. However, this method can be compromised by minor structural modifications often found in spectral libraries as a result of, for example, click chemistry [ 42 ] . Our MassSpecGym benchmark has undergone extensive vetting in terms of data splitting. In this work, to prevent data leakage and to accurately assess model generalization to novel molecules, we develop a data splitting strategy that guarantees that there are no leaks with the chemical bond edit distance (i.e., MCES distance [ 43 ] ) less than 10 ( Figure 2 ).

#### Benchmarking MS/MS annotation.

*[Figure 2: Our MCES-based data split resolves the data-leakage issue abundant in prior work. The standard approach separates molecules with identical planar structures (2D InChIKeys) into different folds, disregarding minor molecular modifications. This leads to near-duplicate test molecules (with Tanimoto similarity > 0.85) being leaked from the training data (red), as shown in the example below. In contrast, our approach maximizes molecular edit distance (MCES) between training and test sets, ensuring distinct data folds (green).]*

Currently, there are no comprehensive and standardized datasets available for the development and evaluation of models predicting spectra or molecular structures. One recently utilized dataset for benchmarking is MIST CANOPUS [ 19 , 35 ] , which was curated to ensure an even distribution of chemical classes [ 44 ] . However, this dataset is relatively small, comprising only 9 thousand molecules and 11 thousand spectra, and employs a data split based on 2D InChIKey, a method resulting in data leakage ( Figure 2 ).

The Critical Assessment of Small Molecule Identification (CASMI) series [ 45 ] is another example of a recent benchmarking initiative. However, the CASMI challenge is held only once every two years at best, limiting opportunities for continuous evaluation and benchmarking. Additionally, the CASMI datasets are relatively small, comprising several hundred spectra representing challenging test cases. Participation in the challenge also demands significant mass spectrometry domain expertise for preprocessing the data into the format suitable for machine learning. In contrast, our proposed MassSpecGym is based on the new largest publicly available dataset ( Table 1 ) and is designed to be machine learning-ready, thereby addressing the limitations inherent in the MIST CANOPUS and CASMI benchmarks.

## 3 MassSpecGym benchmark

This section describes the construction of the MassSpecGym benchmark. First, we define three challenges of mass spectrum annotation along with the corresponding evaluation metrics ( Section 3.2 ). Then, we describe the collection and processing of the underlying dataset of mass spectra and analyze its composition ( Section 3.3 ). Finally, we outline our procedure for splitting the dataset into train-validation-test folds and demonstrate its generalization-demanding nature ( Section 3.4 ). Please see the details on the construction of MassSpecGym in Supplementary Information.

### 3.1 Motivation for the challenges

#### De novo molecule generation.

The first challenge is the de novo prediction of a molecular graph from an MS/MS mass spectrum. This challenge can be compared to the goal of AlphaFold [ 46 ] but instead of predicting protein structures from their sequences, the task here is to predict small molecule structures from their MS/MS spectra. As such, this task represents a grand challenge in computational mass spectrometry, given its potential to drive the discovery of novel natural products, drug metabolites, environmental transformation products, and other crucial molecules [ 14 ] . A model that can accurately predict molecular structures from MS/MS spectra could significantly advance our understanding of biology by enabling the annotation of metabolomes of uncharacterized organisms [ 7 ] .

#### Molecule retrieval.

The second challenge focuses on retrieving a molecular graph from a molecular database given a mass spectrum, rather than generating a completely new molecule. This scenario is common in practice when determining if a sample contains specific compounds, such as pesticides, environmental pollutants, or other known substances [ 11 ] . This approach is also relevant in drug design, particularly in affinity selection–mass spectrometry, where protein binders are identified from combinatorial libraries of ligands [ 12 ] .

#### Spectrum simulation.

The third challenge, called spectrum simulation, is the inverse problem of predicting a mass spectrum from a molecular graph. This task has two main motivations. First, it enhances the understanding of MS/MS fragmentation mechanisms in organic chemistry, leading to more precise predictions of how molecules will behave under various conditions. This insight can aid in the design of novel compounds and the optimization of synthetic pathways [ 47 ] . Second, it allows for pseudolabeling, expanding training datasets for machine learning models by generating synthetic spectra, which can improve model performance when experimental data is limited [ 48 ] .

### 3.2 Definition of the challenges

#### De novo molecule generation.

The task of de novo molecular generation is to generate a molecular structure from a mass spectrum. Formally, the input is a mass spectrum X ⊂ ℝ+×(0,1] , consisting of a set of two-dimensional points (referred to as signals or peaks) representing m/z (mass-to-charge) values and their corresponding intensities, which are normalized by dividing each by the maximum intensity. Intuitively, these points describe the abundance of molecular fragments with different masses. The goal is to generate a molecular graph Ĝ=(V,E) , where vertices V ∈ 𝕍^N , |𝕍|=118 is a set of N atoms from the vocabulary of 118 chemical elements (or, for example, 10 most common ones [ 24 ] ) characterized by the periodic table, and E ∈ 𝔼^M , |𝔼|=4 is a set of M edges from the vocabulary of 4 chemical bonds between atoms: single, double, triple, and aromatic [ 33 ] . Note that we do not model the 3D coordinates of chemical graphs, as the information in MS/MS spectra is typically insufficient for predicting exact molecular conformations [ 49 ] .

Given the complexity of de novo generation, we propose an additional, simpler, challenge where chemical formulae are provided as input, meaning the set of vertices V is known. In practice, chemical formulae can be derived with high accuracy by utilizing MS1 mass spectra, an orthogonal data source to MS/MS [ 50 , 51 ] . Since working with MS1 data is typically based on combinatorial optimization rather than machine learning [ 52 ] , our benchmark directly provides chemical formulae instead of MS1 spectra, imitating the output of the MS1 spectra processing pipelines. However, we present this scenario as a bonus challenge because chemical formula prediction remains a partially unsolved problem. For example, elements such as fluorine, which have only one stable isotope, cannot be derived from MS1 data alone and still pose challenges with MS/MS data [ 20 ] .

While each mass spectrum is a measurement on a specific compound, the spectrum may not contain all the necessary information to fully reconstruct the molecular structure as the spectrum is a partial view of the measured compound. Therefore, our approach acknowledges this complexity and permits multiple plausible molecular structures corresponding to a given spectrum. To this end, we formulate the problem as predicting a set of k graphs 𝒢̂_k={Ĝ_1,…,Ĝ_k} rather than a single solution Ĝ . These graphs can be sampled randomly from a model or selected as the top- k predictions from a larger set, if a scoring function is available. This approach reflects the inherent uncertainty and challenges of accurately predicting the correct molecular graph from spectral data.

We evaluate the correspondence between the generated molecular graphs 𝒢̂_k and the ground-truth graph G using three metrics. Ideally, the set of predictions includes the ground-truth graph, which we assess by measuring

`Top-k accuracy: 1{G ∈ 𝒢̂_k},` (1)

averaged across all test examples. In the equation, 1 is the indicator function returning 1 if the condition is true and 0 otherwise. The top- k accuracy varies between 0 and 1, where 0 corresponds to none of the test samples having the ground truth graph among the top- k prediction and 1 corresponds to all test samples having the ground truth graph among the top- k predictions. Given the difficulty of predicting the exact graph, we also assess the similarity between predicted molecules and the true molecule using two molecular similarity measures. First, we use the maximum common edge subgraph (MCES) metric [ 43 ] , which is an edit distance on molecular graphs. Specifically, we evaluate how close the most similar prediction is to the true molecule in terms of the MCES distance across top- k predictions (we evaluate k ∈ {1,10} ):

`Top-k MCES: min over Ĝ ∈ 𝒢̂_k of MCES(Ĝ, G),` (2)

averaged across test examples. The MCES distance is 0 when two graphs are identical, and increasing values correspond to decreasing similarity. We also use the Tanimoto similarity (or Jaccard coefficient) on the Morgan fingerprints of molecules [ 53 ] , which measures how well a generative model recognizes true molecular fragments:

`Top-k Tanimoto: max over Ĝ ∈ 𝒢̂_k of Tanimoto(Ĝ, G).` (3)

The Tanimoto similarity between two molecules ranges from 0 to 1, where a value of 1 indicates identical molecules.

#### Molecule retrieval.

In practice, de novo molecule generation is often infeasible due to the combinatorial complexity of the solution space. An alternative and practically relevant problem is molecule retrieval, which is to rank candidate molecular graphs (from a chemical database) for a given input spectrum. Formally, given a mass spectrum X ⊂ ℝ+×(0,1] , the task is to order a set of candidate graphs C={G_1,…,G_n} such that the correct molecular graph G ∈ C has the lowest index.

Chemical databases may contain millions of molecules, e.g., the PubChem database has over 118 million molecules [ 54 ] , making it impractical to sort the entire set. However, since the mass of the true molecule can be derived from an MS/MS spectrum, the candidate set C can be constructed to include only molecules with same masses as the true one (within an acceptable experimental error range). To standardize the task across examples, we limit |C|≤ 256 candidates per spectrum, sampled randomly if more molecules with the same mass are available. Additionally, similar to the de novo generation task, we define a bonus challenge where the set V is known via the molecular formula, allowing further pruning of C to include only graphs with the given nodes V .

We evaluate molecule retrieval using standard information retrieval metrics, as well as the molecular similarity of the top hit with the true molecule. Specifically, we measure:

`Hit rate @ k: 1{G ∈ C_k},` (4)

averaged across all test examples, where C_k ⊂ C is the set of top- k hits sorted by the model and 1 is the indicator function. The hit rate @ k ranges from 0 to 1, with 1 indicating perfect performance, meaning all true molecules were correctly retrieved among the top k candidates. Additionally, we evaluate the average similarity of the top-1 hit G_1 ∈ C with the ground truth molecule G by measuring the maximum common edge subgraph (MCES) distance [ 43 ] :

`MCES @ 1: MCES(G_1, G).` (5)

The MCES @ 1 value is 0 if the top-1 retrieved candidate is exactly the true molecule, with higher positive values indicating lower similarity between the molecules.

#### Spectrum simulation.

In contrast to the above spectrum-to-molecule tasks, spectrum simulation is the inverse problem of predicting an MS/MS spectrum. The input is a molecular graph G=(V,E) and the measurement parameters I ∈ {I_1,I_2,...,I_n},A ∈ {A_1,A_2,...,A_m}, and C ∈ ℝ+ , where I represents the type of instrument used, A represents the adduct associated with the precursor ion, and C is the amount of energy used during fragmentation (the collision energy, measured in electronvolts or eV). The output is a predicted mass spectrum X̂ ⊂ ℝ+×(0,1] . To limit complexity from extra parameters tangential to the issue, we restrict the task to spectra with the most abundant adduct ( A= [M+H] + ) and simplify the instrument types to the two principal technologies ( I ∈ {QTOF, Orbitrap}).

Typically, X̂ and the true spectrum X have binned representations x,x̂ ∈ ℝ^d , where d is the number of bins. Instead of listing exact locations of m/z peaks and their intensities, they discretize the space into a series of m/z bins to store peaks in their approximate positions [ 55 , 56 , 57 ] . The selection of bin size, and by extension d , requires consideration: in this benchmark, we choose a bin size of 0.01 Da and a maximum m/z of 1005 Da, resulting in d=100500 . These values are precise enough to retain important information about peak accuracy without becoming overly sensitive to measurement error. Additionally, we exclude potential precursor signals from both ground truths and predictions in the benchmark since there is a tendency for strong precursor signals to inflate model performance.

An evaluation metric for the quality of the prediction is the cosine similarity between the predicted binned spectrum x̂ and the ground truth x (Equation 6 ), averaged across all graph-spectra pairs:

`Cosine similarity: (x̂ᵀ x) / (‖x̂‖ ‖x‖).` (6)

Cosine similarity between two spectra ranges from 0 to 1, where 1 corresponds to a perfect prediction. Jensen-Shannon similarity is reported as an additional metric (see Supplementary Information).

A key application of accurately predicting spectra from molecules is in molecular retrieval [ 55 , 21 , 23 ] . Accurate and scalable models enable the automatic annotation of molecular databases, bolstering the coverage of existing spectral libraries. Therefore, we can additionally use an analagous setup as a downstream task to evaluate spectrum predictions. Similarly to the molecule retrieval task defined previously, for a molecule-spectrum pair (G,X) , the set of candidates C comprises of G and the set of molecules from a chemical database most similar to G . For each molecule G_i ∈ C , we predict a spectrum x̂_i and rank all candidates by decreasing cosine similarity between x̂_i and x . We evaluate the model by the rate at which G is ranked in the top- k hits in the sorted C , using the same hit rate @ k metrics as defined in the previous section.

### 3.3 Dataset collection

*[Figure 3: MassSpecGym provides a diverse and highly-standardized dataset of MS/MS spectra. The histogram of precursor m/z values ( a ) and a TMAP [ 58 ] projection of precursor molecules ( e ) demonstrate a rich coverage of molecular masses and chemical classes [ 44 ] in MassSpecGym. Unlike other spectral libraries, our dataset is highly standardized in terms of mass spectrometry metadata. Each spectrum has an associated ionization adduct, either [M+H]+ or [M+Na]+, and nearly all spectra (98%) are linked to MS instruments, either Orbitrap or QTOF ( b, c ). Approximately half of the dataset entries (53%) contain normalized collision energies ( b, d ).]*

To construct the MassSpecGym dataset, we first exhaustively collected MS/MS spectra from the largest publicly available spectral libraries: MoNA [ 37 ] , MassBank [ 38 ] , and GNPS [ 36 ] (downloaded from the official websites on May 27, 2024), as well as from our in-house data [ 34 ] . We then deduplicated and cleaned the spectra by applying a series of matchms filtering criteria [ 59 ] . These criteria are mainly based on the protocol described in [ 60 ] and involve additional filters to better standardize the dataset, such as keeping only spectra of molecules with m/z < 1000 or spectra with fewer than 1000 signals. To ensure the high quality of the dataset, we applied additional criteria, such as removing all spectra where more than 50% of the total intensity cannot be explained by combinatorially decomposing molecular mass into plausible chemical subformulae [ 61 ] . We preprocessed the mass spectra by removing signals estimated to be instrument noise. Finally, we standardized both molecular structures and mass spectra, and harmonized metadata entries, inferring missing or incorrect values where possible [ 62 , 60 ] . Figure 3 shows that our resultant dataset is rich in terms of molecular structures and highly standardized in terms of mass spectrometry metadata.

Additionally, we provide curated unlabeled datasets of mass spectra and molecules. For the mass spectra, we provide the GeMS-A10 dataset, a deduplicated collection of 24 million high-quality mass spectra mined from the MassIVE repository [ 20 ] . For the molecules, we provide (i) 1 million molecules of biological and environmental origin, including collections of natural products, pesticides, industrial chemicals, food additives, and other compounds [ 43 ] , (ii) 4 million molecules spanning a diverse range of chemical classes [ 35 ] , and (iii) all 118 million molecules from PubChem [ 63 ] (downloaded from the official website on May 31, 2024).

First, we utilize these three molecular datasets to construct retrieval candidates C for the molecule retrieval and spectrum simulation tasks ( Section 3.2 ). For each spectrum-molecule pair, we iteratively sample molecules with the same mass as the query molecule from (i), followed by (ii) and (iii) until the maximum number of candidates |C|=256 is reached. The sequence of the datasets used for sampling reflects the relevance of their composition for mass spectrometry applications. A similar procedure is applied for the bonus challenge, where candidates are selected based on identical molecular formulae.

Second, when developing new methods that leverage unlabeled data, we anticipate that users will rely solely on the following two datasets: the GeMS-A10 dataset of unlabeled MS/MS spectra and a refined subset of the unlabeled 4 million-molecule dataset. The molecular dataset has been refined by excluding any molecules with an MCES distance of less than two from any molecule in the test fold of MassSpecGym. This refinement is intended to reduce the potential for data leakage, particularly when used in the context of the de novo generation challenge.

### 3.4 Dataset splitting

We split our dataset using MCES distances between molecular graphs corresponding to mass spectra. Specifically, we group all 29 thousand unique molecules into training, validation, and test folds using agglomerative clustering with MCES as the metric and the minimum distance as the linkage criterion. By setting the linkage distance threshold to 10, our approach ensures that no molecules have an edge edit distance of less than 10 between different data folds. Figure 2 shows that our method significantly surpasses the commonly applied 2D InChIKey disjoint approach, used in nearly all related works, in terms of preventing data leakage. Additionally, we stratify the spectra by instrument types, collision energies, ionization adducts, and the frequency of the molecules in the entire dataset, resulting in balanced folds with respect to metadata. A more detailed description of the splitting and additional analysis is available in the Supplementary Information.

## 4 Experiments

### 4.1 Baseline models

To establish reference performance across the tasks, we evaluate an initial set of representative baseline methods summarized in this section. Please see Supplementary Information for details.

#### De novo molecule generation.

For the de novo molecule generation challenge, we begin by implementing a baseline model based on prior chemical knowledge, referred to as Random chemical generation , which produces random chemically valid molecules given specific molecular masses or formulae. This baseline uses combinatorial and graph theory algorithms, drawing from statistics derived from the training data. To complement this domain-knowledge baseline, we also implement two Transformer models [ 64 ] . These models encode two-dimensional continuous tokens, representing m/z–intensity value pairs of MS/MS spectra, and decode string representations of molecular graphs. The first model, SMILES Transformer , decodes molecules as byte-pair-encoded [ 65 ] SMILES strings [ 66 ] . The second model, SELFIES Transformer , decodes molecules as SELFIES strings [ 67 ] , offering the advantage of always producing valid chemical structures. We do not include any published state-of-the-art baselines because, to the best of our knowledge, all are either not publicly available or leverage proprietary data for training [ 24 , 68 , 69 , 70 ] .

#### Molecule retrieval.

The simplest baseline method for molecule retrieval, Random , sorts the candidate molecules C randomly. The second method, Fingerprint FFN , employs a feedforward neural network to predict the Morgan fingerprint of the target molecule. The candidates are then sorted based on their cosine similarity to the predicted fingerprint. Next, we evaluate MIST , a state-of-the-art deep learning approach, also based on fingerprint prediction. MIST assigns chemical subformulae to spectral peaks via energy-based modeling [ 22 ] , then predicts a molecular fingerprint via a chemical formula-based transformer, and finally ranks the candidates by cosine similarity between the fingerprints [ 19 ] . Finally, we evaluate DeepSets [ 71 ] . The model processes spectra as sets of raw 2D peak representations, providing a complementary approach to FingerprintFFN and the state-of-the-art MIST which are based on alternative representations of spectra. DeepSets + Fourier features enhances DeepSets by using Fourier features enabling more accurate modeling of m/z values [ 20 ] .

#### Spectrum simulation.

We include three deep learning baseline models for the spectrum simulation task. The molecular fingerprint (FFN Fingerprint) model consists of a simple feedforward network on top of a fingerprint representation of the input molecule, inspired by [ 55 ] . The graph neural network (GNN) model, inspired by [ 56 , 72 ] , uses a variant of Graph Isomorphism Network augmented with edge features [ 73 , 74 ] to process a 2D graph representation of the input molecule. Finally, state-of-the-art FraGNNet [ 23 ] uses combinatorial fragmentation and GNNs to parametrize a probability distribution over fragments of the input molecule and their associated chemical formulae. The precise formula masses are used to map the distribution over formulae to a high resolution mass spectrum, without requiring binning. In addition, we include a trivial baseline Precursor m/z that simply predicts a single-peak spectrum by calculating the precursor m/z from the masses of the input molecule and the ionization adduct.

### 4.2 Baseline performance

We train and validate the performance of baseline methods on MassSpecGym. For the challenge of de novo generation ( Table 2 ), we find that none of the baselines achieve an accuracy above zero, emphasizing the need for new method development. Additionally, our SMILES Transformer baseline does not outperform random generation of chemically valid graphs, highlighting the insufficiency of simplistic learning approaches in our generalization-demanding setup. For molecule retrieval ( Table 3 ), the advanced MIST model significantly outperforms the simpler Fingerprint FFN and DeepSets baselines, suggesting strong gains from algorithmic development, which we posit as a driving force for MS/MS annotation with our benchmark. The same holds true for the spectrum simulation challenge ( Table 4 ), where the advanced FraGNNet model demonstrates superior performance over simpler baselines. Nevertheless, the absolute metric scores still leave a substantial gap for future improvements.

**Table 2: Baseline results for the de novo molecule generation challenge. The values in brackets indicate 99.9% confidence intervals upon bootstrapping (20,000 resamples).**

| Method | Top-1 Accuracy ↑ | Top-1 MCES ↓ | Top-1 Tanimoto ↑ | Top-10 Accuracy ↑ | Top-10 MCES ↓ | Top-10 Tanimoto ↑ |
|---|---|---|---|---|---|---|
| Random chemical generation | 0.00 | 28.59 (28.33-28.84) | 0.07 (0.07 - 0.07) | 0.00 | 25.72 (25.49-25.95) | 0.10 (0.10 - 0.10) |
| SMILES Transformer | 0.00 | 53.80 (52.95-54.61) | 0.07 (0.07 - 0.08) | 0.00 | 21.97 (21.79-22.16) | 0.17 (0.17 - 0.17) |
| SELFIES Transformer | 0.00 | 33.28 (33.00-33.57) | 0.10 (0.10 - 0.10) | 0.00 | 21.84 (21.67-22.00) | 0.15 (0.15 - 0.15) |
| *Bonus chemical formulae challenge* | | | | | | |
| SMILES Transformer | 0.00 | 79.39 (78.64-80.08) | 0.03 (0.03 - 0.04) | 0.00 | 52.13 (51.45-52.81) | 0.10 (0.09 - 0.10) |
| SELFIES Transformer | 0.00 | 38.88 (38.57-39.20) | 0.08 (0.08 - 0.08) | 0.00 | 26.87 (26.66-27.11) | 0.13 (0.13 - 0.13) |
| Random chemical generation | 0.00 | 21.11 (20.97-21.26) | 0.08 (0.08 - 0.08) | 0.00 | 18.25 (18.14-18.35) | 0.11 (0.11 - 0.11) |

**Table 3: Baseline results for the molecule retrieval challenge. The values in brackets indicate 99.9% confidence intervals upon bootstrapping (20,000 resamples).**

| Method | Hit rate @ 1 ↑ | Hit rate @ 5 ↑ | Hit rate @ 20 ↑ | MCES @ 1 ↓ |
|---|---|---|---|---|
| Random | 0.37 (0.24-0.54) | 2.01 (1.68-2.39) | 8.22 (7.53-8.89) | 30.81 (30.40-31.21) |
| DeepSets | 1.47 (1.18-1.77) | 6.21 (5.64-6.82) | 19.23 (18.24-20.26) | 25.11 (24.84-25.39) |
| Fingerprint FFN | 2.54 (2.17-2.99) | 7.59 (6.96-8.28) | 20.00 (19.01-20.98) | 24.66 (24.38-24.94) |
| DeepSets + Fourier features | 5.24 (4.71-5.83) | 12.58 (11.80-13.42) | 28.21 (27.10-29.36) | 22.13 (21.85-22.43) |
| MIST | 14.64 (13.82-15.54) | 34.87 (33.69-36.10) | 59.15 (57.89-60.39) | 15.37 (15.12-15.62) |
| *Bonus chemical formulae challenge* | | | | |
| Random | 3.06 (2.64-3.52) | 11.35 (10.60-12.12) | 27.74 (26.52-28.84) | 13.87 (13.70-14.03) |
| DeepSets | 4.42 (3.92-4.97) | 14.46 (13.58-15.36) | 30.76 (29.67-31.93) | 15.04 (14.89-15.19) |
| Fingerprint FFN | 5.09 (4.57-5.66) | 14.69 (13.83-15.56) | 31.97 (30.86-33.10) | 14.94 (14.79-15.09) |
| DeepSets + Fourier features | 6.56 (5.95-7.16) | 16.46 (15.58-17.35) | 33.46 (32.39-34.59) | 14.14 (13.98-14.31) |
| MIST | 9.57 (8.88-10.30) | 22.11 (21.10-23.13) | 41.12 (39.98-42.34) | 12.75 (12.59-12.91) |

**Table 4: Baseline results for the spectrum simulation challenge. The values in brackets indicate 99.9% confidence intervals upon bootstrapping (20,000 resamples).**

| Method | Cosine Similarity ↑ | Jensen-Shannon Similarity ↑ | Hit Rate @ 1 ↑ | Hit Rate @ 5 ↑ | Hit Rate @ 20 ↑ |
|---|---|---|---|---|---|
| Precursor m/z | 0.15 (0.14-0.17) | 0.15 (0.14-0.16) | 0.38 (0.21-0.62) | 1.72 (1.32-2.18) | 7.17 (6.32-8.04) |
| FFN Fingerprint | 0.25 (0.24-0.26) | 0.24 (0.23-0.25) | 8.44 (7.56-9.34) | 21.43 (20.10-22.79) | 38.57 (36.99-40.23) |
| GNN | 0.19 (0.18-0.20) | 0.20 (0.19-0.20) | 3.95 (3.37-4.62) | 11.92 (10.87-13.00) | 26.27 (24.83-27.82) |
| FraGNNet | 0.52 (0.51-0.53) | 0.47 (0.46-0.48) | 46.64 (44.98-48.26) | 72.56 (71.18-74.00) | 83.58 (82.34-84.75) |
| *Bonus chemical formulae challenge* | | | | | |
| Precursor m/z | - | - | 2.09 (1.66-2.59) | 8.52 (7.65-9.53) | 22.65 (21.26-24.01) |
| FFN Fingerprint | - | - | 7.62 (6.77-8.54) | 22.70 (21.32-24.12) | 44.12 (42.51-45.75) |
| GNN | - | - | 3.63 (3.05-4.29) | 13.55 (12.46-14.68) | 33.77 (32.26-35.37) |
| FraGNNet | - | - | 31.93 (30.40-33.50) | 63.20 (61.64-64.76) | 82.70 (81.45-83.93) |

## 5 Conclusions

In this work, we developed MassSpecGym, the first comprehensive and standardized benchmark for the discovery and identification of molecules from MS/MS spectra. MassSpecGym is based on our newly created largest open-source dataset of labeled tandem mass spectra and a standardization pipeline ensuring high data quality. We split the dataset using our novel generalization-demanding splitting technique, enabling robust evaluation of molecular identification and discovery. We evaluated a series of baseline methods and demonstrated that the annotation of MS/MS spectra remains a highly unsolved problem. To address this, we provide MassSpecGym as a public resource with a user-friendly interface requiring minimal domain expertise for the submission and evaluation of new machine learning models.

Our future work has two main directions. First, we plan to continuously update MassSpecGym with new public and in-house MS/MS data, potentially incorporating simulated spectra or additional data modalities, such as EI spectra. We also aim to expand the scope of challenges to include tasks such as molecular networking, a prominent technique in the field that focuses on clustering spectra of structurally related molecules rather than predicting individual molecules. Second, by progressively enhancing the MassSpecGym ecosystem with more advanced methods, we intend to transform it into a hub for state-of-the-art models in MS/MS spectra annotation. This will empower machine learning researchers to make rapid progress in developing innovative models, a particularly crucial focus given the historically limited collaboration between mass spectrometry experts and AI specialists. As a consequence, many well-established machine learning paradigms, such as generating molecular graphs via diffusion models or applying domain adaptation techniques across different mass spectrometry systems, remain largely unexplored. Furthermore, by providing a user-friendly interface to run these models, we aim to make cutting-edge algorithms readily accessible to life scientists interested in annotating their mass spectra. We believe that MassSpecGym will play a pivotal role in fostering the development of next-generation machine learning methods, ultimately driving significant progress across the biomedical and chemical sciences.

---

# MassSpecGym: Supplementary information

(Supplementary information is appended to arXiv:2410.23326v3 and was extracted from the PDF with `pdftotext -layout`; tables were rebuilt by hand from the extracted layout. Section 4, "Background on mass spectrometry" (a tutorial on small molecules and tandem MS for ML readers), and the references are omitted. In the hyperparameter tables the paper marks optimal values in bold; that formatting is lost in text extraction, so optimal values are only known where the table has an explicit "Optimal Value" column.)

## 1 Dataset and code access

### 1.1 Availability

Following the NeurIPS Dataset and Benchmark Track guidelines, we have made our dataset publicly available under the MIT license. The dataset and its Croissant metadata record can be accessed through the Hugging Face Hub. Furthermore, we have made the code for dataset construction, analysis, reproduction of all our experiments, and evaluation of new models available on GitHub under the MIT license. Figure 1 provides an overview of the MassSpecGym infrastructure. We bear all responsibility in case of any violation of rights.

- MassSpecGym dataset: https://huggingface.co/datasets/roman-bushuiev/MassSpecGym.
- MassSpecGym code: https://github.com/pluskal-lab/MassSpecGym.

### 1.2 Variable list

Table 1 outlines the structure of our MassSpecGym dataset and provides the list of all variables along with their descriptions. Figure 2 explains the key relationship between the main variables of individual samples: multiple spectra with different metadata, measured under varying experimental setups, may be annotated with the same molecule.

*[Figure 1: MassSpecGym enables a standardized and user-friendly evaluation of machine learning methods for MS/MS annotation via an easily extendable modular interface. The dataset can be loaded, preprocessed, split, and utilized for training, evaluation, and metric logging through the prepared codebase. To develop and evaluate a new model, a user only needs to implement a forward pass with custom prediction logic. Colored blocks represent classes in our codebase (https://github.com/pluskal-lab/MassSpecGym). Arrows with empty heads represent subclass inheritance, while arrows with bold heads conceptually show the flow from the dataset to the evaluation metrics. (Diagram labels: 24M unlabeled spectra, 231K labeled pairs, 4M unlabeled molecules; MassSpecDataset, MassSpecDataModule, MassSpecGymModel with DeNovo / Retrieval / Simulation subclasses; Metric callbacks; validation results; test results and leaderboard.)]*

**Table S1 (Supplementary Table 1): Overview of all variables present in the MassSpecGym dataset. n denotes the number of signals in a spectrum. Floating point variables were rounded to four decimal places for computing the number of unique entries. The key variables in the MassSpecGym dataset are mzs and intensities representing an input spectrum, and smiles, representing the target molecule.**

| Variable | Description | Data type | Num. unique values | Example |
|---|---|---|---|---|
| identifier | Unique entry identifier | string | 231,104 | MassSpecGymID0088683 |
| mzs | Array of spectrum m/z values | n × float | 231,104 | [55.0542, 57.0699, . . . , 238.0995] |
| intensities | Array of spectrum intensities | n × float | 231,104 | [0.0240, 1.0, . . . , 0.5356] |
| smiles | SMILES string of molecule | string | 31,602 | CCCCOCN(C1=C(C=C. . . CCl |
| inchikey | 2D InChI key | string | 28,929 | HKPHPIREJKHECO |
| formula | Chemical formula of molecule | string | 17,634 | C17H26ClNO2 |
| precursor_formula | Chemical formula of precursor ion | string | 21,653 | C17H27ClNO2 |
| parent mass | Mass of molecule | float | 32,228 | 311.1652 |
| precursor_mz | M/z of precursor ion | float | 32,275 | 312.1725 |
| adduct | Ionization adduct | string | 2 | [M+H]+ |
| instrument_type | Type of MS instrument | string | 2 | Orbitrap |
| collision_energy | Energy of CID fragmentation | float | 9,737 | 30.0 |
| fold | Split fold which entry belongs to | string | 3 | train |
| simulation_challenge | Entry is used for simulation challenge | boolean | 2 | True |

### 1.3 Dataset Applications

The primary goal of MassSpecGym is to identify the most effective machine learning models for the annotation of MS/MS spectra with molecular structures. Our benchmark, which defines a generalization-demanding data split and practically-motivated evaluation metrics, ensures that models performing well on MassSpecGym can be effectively applied to real-world, unannotated data. Ultimately, MassSpecGym paves the way for new biological and chemical discoveries by stimulating advances in the annotation of MS/MS spectra. On the other hand, de novo molecule generation serves as a benchmark for evaluating novel generative modeling algorithms. With the rapid advancements in the field of deep generative modeling, our benchmark provides a rigorous case study to assess their capabilities. Similarly, the molecule retrieval challenge acts as a benchmark for evaluating information retrieval algorithms. The spectrum simulation benchmark has the potential to provide insights into the mechanisms of MS/MS fragmentation, thereby deepening our understanding of the underlying processes in analytical chemistry.

### 1.4 Target Audiences

MassSpecGym aims to democratize and popularize the challenge of annotating molecular structures from MS/MS spectra. Our platform targets two primary audiences:

- Machine learning community: Researchers and developers specializing in creating new machine learning algorithms, who may not necessarily have a background in mass spectrometry or other fields of chemistry.
- Metabolomics community: Scientists and professionals specializing in mass spectrometry-related fields, such as natural product chemists, who can utilize models trained on MassSpecGym and apply insights from the MassSpecGym results to their research problems.

*[Figure 2: Same measured molecule may result in different MS/MS spectra under different mass spectrometry measurement conditions. a, The distribution of the number of spectra corresponding to the same molecule in the MassSpecGym dataset. b, Example of a molecule annotating 321 spectra in the dataset. c, Examples of six spectra annotated with the molecule shown in figure b: different instrument types and collision energies lead to different spectra. Higher collision energies typically lead to richer fragmentation of a molecule, resulting in a higher number of peaks in the spectrum. (Panel c examples: MassSpecGymID0024497 QTOF 6.0; MassSpecGymID0024474 QTOF 30.0; MassSpecGymID0024494 QTOF 60.0; MassSpecGymID0024495 Orbitrap 8.13; MassSpecGymID0024480 Orbitrap 30.0; MassSpecGymID0024483 Orbitrap 60.0.)]*

MassSpecGym streamlines the cleaning and pre-processing of data, removing the necessity for specialized mass spectrometry expertise. This makes the platform accessible to a wider audience, including those who may not have access to extensive computational resources for collecting and cleaning large-scale data (e.g., large unlabeled datasets provided in our benchmark).

## 2 MassSpecGym benchmark construction

This section provides details on the construction of the MassSpecGym benchmark that are not covered in the main text.

### 2.1 Definition of challenges

**Morgan fingerprint.** A Morgan fingerprint [1] is a set of structural features of a molecule. For machine learning purposes, it is typically represented as a bit vector, where each bit indicates the presence of a specific fragment in the molecule. The dimensionality of a Morgan fingerprint refers to the number of bits in the vector, usually set to a fixed size such as 2048 or 4096 bits. An additional parameter of the Morgan fingerprint is its radius. The radius specifies the number of steps (or bonds) to consider from each atom when generating the fingerprint, with a common choice being a radius of 2, which considers all the neighbors up to two bonds away for each atom. This helps capture the local structural environment around each atom within the molecule. Further, we denote a Morgan fingerprint of a molecular graph G, representing a sets of it structural features, as fingerprint(G).

**Tanimoto Similarity** Tanimoto similarity measures the similarity between two molecular graphs G1, G2 using their Morgan fingerprints. It is defined as the intersection over union of the two corresponding fingerprints:

`Tanimoto(G1, G2) = |fingerprint(G1) ∩ fingerprint(G2)| / |fingerprint(G1) ∪ fingerprint(G2)|.`  (1)

The Tanimoto similarity score ranges from 0 to 1, with 1 indicating identical structures. However, in rare cases, non-identical structures can also produce a similarity score of 1 due to fingerprint collisions. A similarity value above 0.85 has been previously used in several studies as a threshold for identifying compounds with similar activity [2].

**MCES distance.** To measure similarity between two molecular structures, additional to the Tanimoto similarity, the Maximum Common Edge Subgraph (MCES) distance is used on the molecular graphs [3]. MCES distance can be understood as an edit distance on graphs, representing the minimum number of edges that have to be removed for both graphs to be isomorphic, ignoring singleton nodes. This measure of molecular similarity provides better interpretability than the Tanimoto similarity and more accurately reflects the biochemical modifications of molecules. Formally, given two graphs G1 = (V1, E1) and G2 = (V2, E2), where V1, V2 are the sets of vertices and E1, E2 are the sets of edges, the maximum common edge subgraph Gc = (Vc, Ec), Vc ⊆ Vi, Ec ⊆ Ei for both i ∈ {1, 2} is a graph that maximizes |Ec|. The MCES distance is then defined as

`MCES(G1, G2) = |E1| + |E2| − 2|Ec|,`  (2)

which is minimized by the maximum common edge subgraph. We use the myopicMCES implementation (https://github.com/AlBi-HHU/myopic-mces), which computes the exact distance below a specified threshold and a guaranteed lower bound above; the distance is weighted by bond order. Unless otherwise stated, we use a threshold of 15 and enable the always_stronger_bound option (default) which always computes a stronger lower bound first despite higher computational demand.

### 2.2 Data collection

**Public repositories.** The mass spectral data is composed of various LC-MS/MS databases and datasets, which were downloaded on May 27th, 2024, from:

- MoNA [4] downloaded from https://mona.fiehnlab.ucdavis.edu/downloads
- Massbank [5] downloaded from https://github.com/MassBank/MassBank-data/releases
- GNPS [6] The following libraries were downloaded from https://gnps-external.ucsd.edu/gnpslibrary
  - BERKELEY-LAB.mgf
  - BILELIB19.mgf
  - BIRMINGHAM-UHPLC-MS-NEG.mgf
  - BIRMINGHAM-UHPLC-MS-POS.mgf
  - BMDMS-NP.mgf
  - CASMI.mgf
  - DRUGS-OF-ABUSE-LIBRARY.mgf
  - ECG-ACYL-AMIDES-C4-C24-LIBRARY.mgf
  - ECG-ACYL-ESTERS-C4-C24-LIBRARY.mgf
  - GNPS-COLLECTIONS-MISC.mgf
  - GNPS-COLLECTIONS-PESTICIDES-NEGATIVE.mgf
  - GNPS-COLLECTIONS-PESTICIDES-POSITIVE.mgf
  - GNPS-D2-AMINO-LIPID-LIBRARY.mgf
  - GNPS-EMBL-MCF.mgf
  - GNPS-FAULKNERLEGACY.mgf
  - GNPS-IOBA-NHC.mgf
  - GNPS-LIBRARY.mgf
  - GNPS-MSMLS.mgf
  - GNPS-NIH-CLINICALCOLLECTION1.mgf
  - GNPS-NIH-CLINICALCOLLECTION2.mgf
  - GNPS-NIH-NATURALPRODUCTSLIBRARY.mgf
  - GNPS-NIH-NATURALPRODUCTSLIBRARY_ROUND2_NEGATIVE.mgf
  - GNPS-NIH-NATURALPRODUCTSLIBRARY_ROUND2_POSITIVE.mgf
  - GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE.mgf
  - GNPS-NIST14-MATCHES.mgf
  - GNPS-NUTRI-METAB-FEM-NEG.mgf
  - GNPS-NUTRI-METAB-FEM-POS.mgf
  - GNPS-PRESTWICKPHYTOCHEM.mgf
  - GNPS-SAM-SIK-KANG-LEGACY-LIBRARY.mgf
  - GNPS-SCIEX-LIBRARY.mgf
  - GNPS-SELLECKCHEM-FDA-PART1.mgf
  - GNPS-SELLECKCHEM-FDA-PART2.mgf
  - HCE-CELL-LYSATE-LIPIDS.mgf
  - HMDB.mgf
  - IQAMDB.mgf
  - LDB_NEGATIVE.mgf
  - LDB_POSITIVE.mgf
  - MIADB.mgf
  - MMV_NEGATIVE.mgf
  - MMV_POSITIVE.mgf
  - PNNL-LIPIDS-NEGATIVE.mgf
  - PNNL-LIPIDS-POSITIVE.mgf
  - PSU-MSMLS.mgf
  - RESPECT.mgf
  - SUMNER.mgf
  - UM-NPDC.mgf

**In-house data.** In-house spectral libraries were acquired for four different compound libraries, including the Bioactive Compound Library and the 5k Scaffold Library from MedChemExpress, the NIH NPAC ACONN collection of Natural Products from NIH/NCATS, and the Alpha-helix Peptidomimetic Library from OTAVAchemicals, resulting in almost 20,000 unique compounds. Up to 10 compounds were pooled in one well of 96 or 384 well plates and diluted to reach a concentration between 5-20 µM. A flow injection method was performed by a Vanquish Duo UHPLC system coupled to an Orbitrap ID-X instrument. 2 µL injection volume was used. The m/z range for MS1 was set to 115 to 2000 with a resolution of 30,000. The three most intense ions were picked by data-dependent acquisition for MS2 experiments with a resolution of 15,000. Detailed information about the data acquisition can be found in [7]. We used the following files downloaded from https://zenodo.org/records/11163381.

- 20231031_nihnp_library_neg_all_lib_MSn.mgf
- 20231130_mcescaf_library_neg_all_lib_MSn.mgf
- 20231130_otavapep_library_neg_all_lib_MSn.mgf
- 20240411_mcebio_library_neg_all_lib_MSn.mgf
- 20231031_nihnp_library_pos_all_lib_MSn.mgf
- 20231130_mcescaf_library_pos_all_lib_MSn.mgf
- 20231130_otavapep_library_pos_all_lib_MSn.mgf
- 20240411_mcebio_library_pos_all_lib_MSn.mgf

### 2.3 Data cleaning

To clean the collected dataset, we applied spectrum-based filtering and metadata-based filtering using the matchms package [8], as well as spectral quality-based filtering utilizing SIRIUS software [9] and the NIST20 spectral library [10]. The following subsections describe the individual steps. The reduction in the number of mass spectra after each filtering step is summarized in Table 2, following the matchms cleaning report format.

**Spectrum-based filtering.** Noise was detected and removed by first searching for multiple identical intensity values and then using the associated intensity value multiplied by 2 as a minimum intensity threshold. Spectra that contained more than 300 or less than 1 fragment after noise removal were discarded. Spectra with patterns that suggested that they were stored as profile spectra were also removed. It is not uncommon to depose data in multiple databases; therefore, duplicates, i.e. spectra with identical annotation and a cosine score of 1.0, were removed. We removed all entries with precursor m/z values above 1,000 Da. Additionally, we dropped all spectra containing at least one signal with an m/z value above the precursor m/z value + 3 and an intensity value above 20% of the highest intensity within the spectrum.

**Metadata-based filtering.** The spectra from public libraries have a high diversity of metadata formats and often have missing or incorrect metadata. The metadata was largely processed using default settings as described in [11] with the full workflow being provided on https://github.com/pluskal-lab/MassSpecGym/blob/main/notebooks/dataset_construction.

First all merged spectra in the MS/MS library from Brungs et al. [7] were removed.

Metadata fields were harmonized to have the same field names. Metadata in the wrong field was corrected. Annotations were completed, to have a SMILES, InChI and InChIKey. Missing parent masses were derived from the SMILES mass and missing adducts were derived from the precursor m/z and parent mass. Only spectra where the parent mass calculated from the adduct and precursor m/z matched the given parent mass and SMILES mass were stored.

Annotations were derived from the compound name by searching on PubChem. Spectra were removed if the mono-isomeric mass of the SMILES did not match the parent mass given in the metadata. Annotations which corresponded to a charged molecule were removed. The formula and precursor formula were derived from the SMILES. Additionally, entries with molecules containing rare chemical elements Sn and Al were removed.

For spectra to be technically comparable we limited the data to LC-MS/MS spectra measured in positive electrospray ionization (ESI) mode, attributable to Orbitrap-type (Orbitrap, ITFT, QFT) or QTOF-type instruments (see below). We further only retained spectra of two adducts, [M+H]+ or [M+Na]+, to reduce additional biases.

Next, we removed all structures that are disconnected (i.e. containing a '.' within the SMILES string). These structures usually belong to salts or metal-containing compounds which are not measured in this form in mass spectrometry. We ended up with 414,049 spectra with proper metadata annotation.

**Quality assessment and filtering.** When collecting data from a large number of publicly accessible repositories, it is important to consider that some, or even many, of the data might be incorrectly annotated. This issue arises because not all spectra originate from reference measurements; many spectra are annotated via spectral library searches or computational tools before being uploaded to public repositories. In the following analysis, we aim to remove compounds from the training data if there is uncertainty about their correct labeling.

One straightforward check is to count how many peaks, or how much intensity, can be explained by fragment ions whose molecular formulas are subsets of the parent molecule's formula. We use SIRIUS [9] to decompose all peaks in the spectra and remove any spectra from the dataset that explain less than 50% of the total intensity. To prevent a single large, intense peak from dominating the statistics, we apply a square root transformation to all peak intensities (here and in all subsequent filtering steps). We removed 135,190 spectra using this method. Although this number seems high, it only accounts for 926 unique molecular structures. Additionally, we found that the majority of the removed spectra did not contain a single peak that could be explained with a molecular formula subset of the parent molecule.

Next, we compared the spectra against the NIST20 [10] library – a commercially available, high-quality, manually curated spectral library. We found that one third of the structures are contained in both spectral libraries. For 14,600 spectra (38 unique structures), there was not a single peak (beyond the parent peak) shared with the NIST spectra of the same molecular structure. For an additional 9,290 spectra, the maximum cosine similarity with any NIST spectrum of the same structure was below 0.2, or there were fewer than 5 shared peaks. We removed these spectra; again, the number of removed structures was much lower, with only 126 structures removed.

Finally, we compared all spectra of the same structure within our dataset pairwise to identify outliers. We only considered structures with at least 4 spectra and removed 11,740 spectra for which the maximum cosine similarity to any other spectra of the same structure was lower than 0.2. We used such a conservative threshold to avoid removing spectra solely because they were measured at a very different collision energy than the other spectra.

In total, we are left with 231,104 spectra. A manual examination of a small random subset of the removed spectra found all of them at least "suspicious," with many clearly being wrongly annotated. For each of these remaining spectra, we additionally provide fragment peak-molecular formula annotations in the form of fragmentation trees [12, 13, 14]. Each fragmentation tree annotates the fragment peaks of the corresponding MS/MS spectrum with sub-formulas of the parent's molecular formula. These fragmentation trees were computed using SIRIUS (version 6.0.4) with default parameter settings.

**Table S2 (Supplementary Table 2): Summary of our data cleaning pipeline. The rows in the table provide a report on the number of removed spectra, the number of spectra with modified metadata, and the number of spectra that were removed after each filtering step. The filtering steps were applied sequentially from top to bottom, as listed in the table. A horizontal rule separates the matchms filters from the additional filters that were applied beyond matchms.**

| Filter | Removed spectra | Changed metadata | Changed mass spectrum |
|---|---|---|---|
| add_parent_mass | 0 | 699,187 | 0 |
| add_precursor_formula | 0 | 464,082 | 0 |
| add_retention_index | 0 | 706,484 | 0 |
| add_retention_time | 0 | 552,948 | 0 |
| clean_adduct | 0 | 8,102 | 0 |
| clean_compound_name | 0 | 104,201 | 0 |
| correct_charge | 0 | 322,993 | 0 |
| derive_adduct_from_name | 0 | 376,859 | 0 |
| derive_annotation_from_compound_name | 0 | 53,716 | 0 |
| derive_formula_from_name | 0 | 47,156 | 0 |
| derive_formula_from_smiles | 0 | 293,157 | 0 |
| derive_inchi_from_smiles | 0 | 42,470 | 0 |
| derive_inchikey_from_inchi | 0 | 413,405 | 0 |
| derive_ionmode | 0 | 137,815 | 0 |
| derive_smiles_from_inchi | 0 | 38,547 | 0 |
| harmonize_instrument_types | 0 | 294,479 | 0 |
| harmonize_undefined_inchi | 0 | 117,746 | 0 |
| harmonize_undefined_inchikey | 0 | 467,179 | 0 |
| harmonize_undefined_smiles | 0 | 114,075 | 0 |
| normalize_intensities | 0 | 0 | 513,299 |
| remove_charged_molecules | 4,776 | 0 | 0 |
| remove_instrument_types | 13,481 | 0 | 0 |
| remove_noise_below_frequent_intensities | 0 | 0 | 64,805 |
| remove_not_ms2_spectra | 628,478 | 0 | 0 |
| repair_adduct_based_on_smiles | 0 | 305,728 | 0 |
| repair_inchi_inchikey_smiles | 0 | 33,319 | 0 |
| repair_not_matching_annotation | 0 | 1,695 | 0 |
| repair_smiles_of_salts | 0 | 6,596 | 0 |
| require_adduct_in_list | 41,049 | 0 | 0 |
| require_correct_ionmode | 153,321 | 0 | 0 |
| require_formula_match_parent_mass | 152 | 0 | 0 |
| require_matching_adduct_precursor_mz_parent_mass | 3,726 | 0 | 0 |
| require_minimum_number_of_peaks | 1,357 | 0 | 0 |
| require_number_of_peaks_below_maximum | 880 | 0 | 0 |
| require_parent_mass_match_smiles | 8,694 | 0 | 0 |
| require_precursor_mz | 7,291 | 0 | 0 |
| require_valid_annotation | 22,036 | 0 | 0 |
| store_relevant_metadata_only | 0 | 449,721 | 0 |
| make_charge_int | 0 | 0 | 0 |
| add_compound_name | 0 | 0 | 0 |
| interpret_pepmass | 0 | 0 | 0 |
| add_precursor_mz | 0 | 0 | 0 |
| require_matching_adduct_and_ionmode | 0 | 0 | 0 |
| *(beyond matchms)* | | | |
| Remove salts | 3,819 | 0 | 0 |
| < 50% explained intensity by molecular formula decomposition | 135,190 | 0 | 0 |
| No peaks shared with NIST spectrum | 14,699 | 0 | 0 |
| Cosine similarity against NIST < 0.2 | 9,290 | 0 | 0 |

(Note: the table lists 14,699 spectra for "No peaks shared with NIST spectrum" while the text says 14,600; both numbers are as printed.)

**Subsetting spectra for the spectrum simulation challenge.** Since instrument type and collision energy are required inputs for the spectrum simulation challenge, we consider only a subset of the MassSpecGym dataset for this challenge. We note that in this dataset, 98% percent of entries contain the [M+H]+ adduct. Therefore, we additionally removed the other 2% of entries with the [M+Na]+ ionization adduct for the simulation challenge. The boolean mask for this subset is stored in the dataset under the variable named simulation_challenge.

### 2.4 Data standardization

**Spectrum standardization.** We standardize all MS/MS spectra to have relative intensity values. Specifically, for each MS/MS spectrum, we divide each intensity value by the maximum intensity within that spectrum. This normalization process ensures that the spectra are comparable regardless of their absolute intensity values, which can vary due to differing MS experimental conditions.

**Instrument standardization.** Instrument type descriptions were standardized based on the fixed vocabulary for instrument types of the MassBank record format (https://github.com/MassBank/MassBank-web/blob/dev/Documentation/MassBankRecordFormat.md#2.4.2) as a basis. For records originating from MassBank or having an instrument type description matching a MassBank notation (e.g., LC-ESI-ITFT), the instrument type was retained. For all other records, a mapping was manually generated from the unique values for instrument types in GNPS records. Explicitly specified instrument names were assigned to the code for their instrument types. Clearly nonsensical entries (e.g., ESI-LC-ESI-IT, which has two ionization mechanism tags) were mapped to the most plausible explanation (here, LC-ESI-IT). Some entries are imprecise and therefore ambiguous. In particular, Orbitrap may either correspond to ITFT or QFT. Finally, for the purpose of the final dataset, only the analyzer type is relevant to the type of spectrum observed, and details related to sample introduction (e.g. LC) are irrelevant to the measured data. Therefore, in the dataset, only the analyzer type is reported, where QTOF represents all instruments based on a quadrupole-time of flight analyzer and Orbitrap represents all instruments with an Orbitrap-type analyzer.

**Collision energy standardization.** The provided collision energies were standardized to appropriately handle normalization. Collision energy normalization is way of representing the fragmentation energy that accounts for the mass of the precursor ion. Assuming the precursor p is singly charged (which was the case for the spectra in our dataset, since we removed all spectra whose adducts were not [M+H]+ or [M+Na]+), the non-normalized collision energy CE(p) can be calculated from the normalized collision energy NCE(p) and the associated precursor m/z m(p) using Equation 3.

`CE(p) = m(p) × NCE(p) / 500`  (3)

This transformation was applied to all collision energies that were identified as normalized. In cases of ambiguity, we assumed that the provided collision energy was not normalized.

**Molecular structure standardization.** Finally, the molecular structures of all data sets were standardized with respect to their corresponding SMILES strings in order to have a unified and unique representation of compound structures. SMILES were standardized using the PubChem standardization service accessed through the standardizeUtils python package (https://github.com/boecker-lab/standardizeUtils), which utilizes the PubChem Power User Gateway (PUG) [15]. To facilitate standardization of newly generated compounds, this is also directly possible from MassSpecGym. Compounds whose SMILES representation failed standardization were discarded.

### 2.5 Data splitting

To obtain the training-validation-test split, we apply an MCES-based clustering technique. First, we compute the matrix of pairwise MCES distances between all molecules in the dataset with unique PubChem-standardized SMILES strings. Here, MCES distances are computed using the threshold of 10 with the always_stronger_bound option disabled. Then, we use this matrix to perform agglomerative clustering with the minimum distance as the cluster linkage criterion. Clusters are linked together only if the minimum distance is lower than 10. Specifically, we use the following initialization of the agglomerative clustering from the scikit-learn Python package [17]: AgglomerativeClustering(metric="precomputed", linkage="single", distance_threshold=10, n_clusters=None). Figure 3a shows an example of a cluster. We leverage the computed clusters as groups for the StratifiedGroupKFold splitting algorithm, assigning each molecule to one of the three folds. We use the concatenated string representations of ionization adducts, collision energies, instrument types, and the numbers of spectra per molecule as the stratification labels.

**Table S2b (printed as a second "Table 2" in the supplementary PDF): Composition of the dataset split with respect to the number of distinct spectra, molecules, and MCES-based clusters. The subtable below "All metadata available" describes the simulation challenge subset.**

| | Num. spectra | Num. molecules | Num. clusters |
|---|---|---|---|
| Training | 194,119 (84%) | 25,046 (79%) | 3,061 (41%) |
| Validation | 19,429 (8%) | 3,386 (11%) | 2,221 (30%) |
| Testing | 17,556 (8%) | 3,170 (10%) | 2,202 (29%) |
| *All metadata available* | | | |
| Training | 101,573 (84%) | 13,543 (74%) | 2,628 (41%) |
| Validation | 9,975 (8%) | 2,445 (13%) | 1,917 (30%) |
| Testing | 10,159 (8%) | 2,417 (13%) | 1,907 (30%) |

*[Figure 3: MCES-based metadata-stratified data split results in a balanced composition of metadata across data folds. a, Example of an MCES cluster of size six. b, Number of spectra in each fold in the dataset with respect to different metadata properties. c, Same as b, but for the subset of the dataset with no missing metadata. This subset is used for the spectrum simulation challenge.]*

Since the majority (65%) of molecules formed a single cluster, the initial splitting resulted in a 74%-13%-13% composition of training-validation-test folds in terms of the number of dataset entries (i.e., spectra) and a 65%-18%-17% composition in terms of molecular structures. Such proportions are generally acceptable for the training-validation-test split. However, we found that the resultant split underrepresents molecules in the training dataset when considering a subset with all metadata available (55%-22%-22%), as required for the simulation challenge. To address this issue, we reassigned randomly sampled validation and testing clusters to the training fold to obtain a more balanced composition of the split with respect to molecular structures (74%-13%-13%). Table 2 shows the final proportions after the reassignment. Figure 3b and Figure 3c show the balanced proportions of metadata values across folds for the full dataset and the metadata-complete subset respectively. Figure 4 shows the balanced distribution of chemical classes across the entire dataset.

### 2.6 Auxiliary unlabeled datasets

Additionally, as a part of our MassSpecGym dataset, we provide curated unlabeled datasets of mass spectra and molecules. For the mass spectra, we provide the GeMS-A10 dataset, a deduplicated collection of 24 million high-quality mass spectra mined from the MassIVE GNPS repository [18]. As detailed in the main text, for the molecules, we provide three datasets of increasing size and decreasing relevance for mass spectrometry applications: a 1-million set [3] and a 4-million set [19] of biologically significant molecules, and all 118 million molecules (as of May 31, 2024) from PubChem [20].

(Supplementary reference [3] is Kretschmer et al., "Small molecule machine learning: All models are wrong, some may not even be useful", bioRxiv 2023; [19] is Dührkop et al., "Systematic classification of unknown metabolites using high-resolution fragmentation mass spectra" (CANOPUS), Nature Biotechnology 2021; [18] is Bushuiev et al., DreaMS, ChemRxiv 2024.)

We use the sets of molecules to construct retrieval candidates for the challenges of molecule retrieval and spectrum simulation. The procedure is outlined in Algorithm 1. The algorithm iteratively samples candidates from given molecular databases that are similar to the query molecule until the maximum number of candidates is reached. The similarity is measured either by similar mass (up to experimental error) for the standard challenges, or identical formula for the bonus challenges. In practice, we use the three chemical databases mentioned above as D and the maximum number of candidates |C| = 256. The statistics and examples of retrieval candidates are visualized in Figure 5.

When developing new methods that leverage unlabeled data, we anticipate that users will rely solely on the following two datasets: the GeMS-A10 dataset of unlabeled MS/MS spectra and a refined subset of the unlabeled 4 million-molecule dataset. The molecular dataset has been refined by excluding any molecules with an MCES distance of less than two from any molecule in the test fold of MassSpecGym. This refinement is intended to reduce the potential for data leakage, particularly when used in the context of the de novo generation challenge.

*[Figure 4: MCES-based metadata-stratified data splitting results in a balanced distribution of chemical classes across data folds. The figure presents a histogram of the 50 most common chemical classes according to ClassyFire [16], found in MassSpecGym, with a separate bar for all less common classes, labeled as "Other (254 classes)". The box with an arrow pointing to this bar shows the number of classes uniquely present in individual folds, along with the number of underlying molecules. (Box text: Only in Training fold: 124 chemical classes (1112 molecules); Only in Validation fold: 9 chemical classes (10 molecules); Only in Testing fold: 10 chemical classes (12 molecules).)]*

*[Figure 5: Overview of molecule retrieval candidates. a, The distributions of the number of retrieval candidates per molecule in the MassSpecGym dataset. The left histogram corresponds to candidates for the main molecule retrieval challenge, where the candidates are selected to have a mass similar to the query molecule, and the right histogram corresponds to the chemical formula bonus challenge, where candidates are restricted to having the same formula as the query molecule. Most of the molecules (87% and 66% respectively) have the predefined maximum number of 256 candidates. b, Example of a molecule having 256 both mass-based and formula-based candidates. c, Ten randomly sampled mass-based candidates for the molecule shown in figure b. d, Ten randomly sampled formula-based candidates for the molecule shown in figure b. The numbers below the molecules show their mass (in Daltons).]*

**Algorithm 1 Construction of retrieval candidates**

```
Require: Query molecule q, kind of candidates kind ∈ {mass, formula}, list of chemical
         databases with increasing significance D to sample candidates from,
         maximum number of candidates N
Ensure:  Candidate set C
  C ← {q}
  if |C| = N then
      return C
  end if
  for D ∈ D do
      if kind = mass then
          ε ← mass(q) × 10 × 10^−6                                  ▷ 10 parts per million (ppm)
          C ← C ∪ {c ∈ D | |mass(c) − mass(q)| < ε ∧ inchi2d(c) ≠ inchi2d(q)}
      else if kind = formula then
          C ← C ∪ {c ∈ D | formula(c) = formula(q) ∧ inchi2d(c) ≠ inchi2d(q)}
      end if
  end for
  C ← C[: N]                                                        ▷ Get first N elements added to C
  return C
```

### 2.7 Dataset limitations

MassSpecGym aims to make machine learning applied to MS/MS spectra accessible to the machine learning community and rigorously standardized. To achieve this, we had to make certain simplifications that inherently limit MassSpecGym. For example, we focused exclusively on MS/MS spectra acquired in positive ionization mode, retained only spectra with the most common ionization adducts and with singly-charged ions, and sought to eliminate noisy spectra. However, this approach does not fully reflect real-world scenarios where a significant portion of spectra may be instrument noise or acquired in different settings. Additionally, we were unable to adequately address certain types of noise, such as isotope signals in MS/MS spectra or chimeric spectra representing multiple molecules, due to the lack of appropriate metadata in public spectral libraries. Our dataset is also combined from highly heterogeneous and imbalanced spectral libraries, which may pose challenges when training machine learning models. Finally, our work is solely focused on MS/MS spectra, not considering other types of spectra, such as electron ionization (EI) or nuclear magnetic resonance (NMR) spectra.

## 3 Evaluation of baselines

In this section, we present a detailed description of the architectures, loss functions, and hyperparameter configurations for each model. Unless stated otherwise, we train the models using all possible combinations of hyperparameters and select the best model for testing based on the minimum validation loss. To prevent overfitting, training is stopped if there is no improvement in validation loss over the last three validation epochs. Unless specified, we train the models on four AMD MI250X GPUs (8 PyTorch devices) using the distributed data parallel (DDP) mode.

### 3.1 De novo molecule generation

**Random chemical generation.** The goal of the challenge is to assess the capabilities of predictive models to extract information about molecules from their mass spectra. A potential failure mode for these models is to ignore the input mass spectra and generate molecules solely from prior chemical knowledge. To address this risk, we implement a baseline that generates molecular structures using only prior chemical knowledge.

In detail, the baseline consists of combinatorial and graph algorithms. It begins by identifying a chemical formula from the training data with the closest molecular weight. Then, the procedure iterates over plausible combinations of atom valence assignments that satisfy the selected chemical formula and can form a feasible combination of covalent and coordinate bonds in a molecule. Finally, through random graph traversal, we generate a connected molecular structure that respects the assigned atomic properties (valence and charge). Additionally, the baseline samples the edges in molecules based on the edge distribution observed in the training data structures.

**SMILES Transformer.** The SMILES Transformer model uses a standard encoder-decoder architecture [21] with post-norm and is trained using standard teacher forcing method. The input is given by 2D continuous tokens capturing m/z and intensity values of the spectrum peaks. Additionally, we add a token representing precursor m/z with a dummy intensity equal to 1.1. We linearly project the tokens to have dimensions corresponding to the hidden dimension of the model. The output SMILES is postprocessed using a byte-pair encoder [22] to increase the chance of generating valid molecules. The byte-pair encoder is trained on the 4M set of molecules discussed in Section 2.6. We use greedy decoding by sampling each token from the predicted distribution over the softmax vocabulary with a given temperature to predict k samples for each input. For early stopping, we monitor the validation loss once per epoch. The training of the best model took 24 epochs (1 hour) in total. Hyperparameters used in the model are listed in Table 3.

**Table S3: Hyperparameter grid explored for SMILES Transformer and SELFIES Transformer on the de novo generation challenge. The optimal values, leading to the minimum validation loss, are highlighted in bold. For the bonus chemical formulae challenge, we use the same hyperparameters.** (Bold not recoverable from text extraction.)

| Hyperparameter | Values (SMILES Transformer) | Values (SELFIES Transformer) |
|---|---|---|
| Learning rate | 3 · 10−4, 1 · 10−4, 5 · 10−5 | 3 · 10−4, 1 · 10−4, 5 · 10−5 |
| Batch size (per GPU) | 64, 128 | 64, 128 |
| k predictions | 10 | 10 |
| Transformer hidden dimensionality | 256, 512 | 256, 512 |
| Number of attention heads | 4, 8 | 4, 8 |
| Number of encoder layers | 3, 6 | 3, 6 |
| Sampling temperature | 0.8, 1.0, 1.2 | 1.0 |

For the bonus chemical formulae challenge, we slightly modify the model to condition it on the chemical formula of a target molecule. Specifically, we feed the formula into the encoder alongside the MS/MS spectrum using an additional feed-forward network. This network maps the vectorized chemical formula (where each element represents the count of a specific chemical element) to the transformer's hidden dimensionality. The output from this network is then added to the embedding of each token before it enters the transformer layers. We use a single hidden layer with a dimensionality matching the number of considered chemical elements, which is 118.

**SELFIES Transformer.** The SELFIES Transformer model follows the same implementation as the SMILES Transformer, with the exception of using SELFIES molecular string representations [23] instead of SMILES. Additionally, we do not use byte-pair encoding for this model, as the SELFIES grammar is specifically designed for generating molecular graphs that are both syntactically and semantically valid. The optimal hyperparameters for SELFIES Transformer are provided in Table 3, and the training of the best model took 25 epochs (1 hour) in total.

### 3.2 Molecule retrieval

**Fingerprint FFN.** The Fingerprint FFN baseline employs a simple feedforward neural network to predict Morgan fingerprints of molecules from binned MS/MS spectra. Specifically, we convert an input spectrum using binning with a maximum m/z value of 1005 and a bin width of 1 m/z. The network outputs a 4096-dimensional vector, trained to approximate the true Morgan fingerprint (with a radius of 2) of the underlying molecule, using cosine similarity as the loss function. Once the fingerprint is predicted for a spectrum, we sort the corresponding candidate list by cosine similarity to obtain the final top-k predictions. For the chemical formulae bonus challenge, we use a different set of candidates for each spectrum, pruned to include only molecules with the same formula. We experiment with various standard feedforward neural network hyperparameters. The grid of values explored in this work is provided in Table 4. We monitor the validation loss twice per epoch. The training of the best model took 4 epochs (6.5 hours) for the standard challenge and 5 epochs (7 hours) for the bonus challenge.

**Table S4: Hyperparameter grid explored for Fingerprint FFN on the molecule retrieval challenge. The optimal values, leading to the minimum validation loss, are highlighted in bold. For the bonus chemical formulae challenge, the optimal hyperparameters remain the same, except for an increased batch size of 64.** (Bold not recoverable.)

| Hyperparameter | Values |
|---|---|
| Learning rate | 3 · 10−4, 1 · 10−3 |
| Batch size (per GPU) | 16, 64, 128 |
| Hidden dimensionality | 128, 1024 |
| Number of layers | 3, 7 |
| Dropout | 0.0, 0.1 |

**Table S5: Hyperparameter grid explored for DeepSets on the molecule retrieval challenge. The optimal values, leading to the minimum validation loss, are highlighted in bold. For the bonus chemical formulae challenge, the optimal hyperparameters for the architecture remain the same while the training parameters are a learning of 1 · 10−3 and a batch size of 128.** (Bold not recoverable.)

| Hyperparameter | Values |
|---|---|
| Learning rate | 3 · 10−4, 1 · 10−3 |
| Batch size (per GPU) | 16, 64, 128 |
| Hidden dimensionality | 128, 1024 |
| Number of layers (per MLP) | 2, 4 |
| Dropout | 0.0, 0.1 |

**DeepSets.** Since the binning of spectra has the drawback of producing sparse input vectors and ambiguously rounding signals at the edges of m/z bins, we implement a DeepSets baseline [24] that treats MS/MS spectra as sets of two-dimensional elements: m/z and intensity values of individual signals. The output of DeepSets is a 4096-dimensional Morgan fingerprint, similar to Fingerprint FFN. The entire model is represented as:

`ŷ = ρ( Σ_{i=1..n} ϕ(m_i ∥ i_i) ),`  (4)

where ŷ is the predicted fingerprint, ϕ : R^2 → R^d and ρ : R^d → R^4096 are feed-forward neural networks, d is the hidden dimensionality, n is the number of signals in the input MS/MS spectrum, m_i and i_i are m/z and intensity values of the i-th signal respectively. ∥ denotes concatenation. Similar to the Fingerprint FFN baseline, we experiment with different hyperparameter setups (Table 5), monitoring validation performance twice per epoch for early stopping. The training of the best model took 3 epochs (10.5 hours) for the standard challenge and 1 epoch (5 hours) for the bonus challenge.

**DeepSets + Fourier features.** To enhance the representation of m/z values in the DeepSets architecture, we process them using the Fourier features technique [25]. Specifically, we pre-process each m/z value with a set of sine and cosine functions with 6,000 pre-defined wavelengths, following [18]. These wavelengths decompose each m/z value into 6,000 input features, capturing its both integer and decimal components with greater sensitivity than the single value. This allows the model to be, for example, more sensitive to small differences in m/z values, which are particularly relevant when working with high-accuracy mass spectrometers. The overall DeepSets architecture is then modified as follows:

`ŷ = ρ( Σ_{i=1..n} ϕ( W1 FOURIER(m_i) + b1 ∥ W2 i_i + b2 ) ),`  (5)

where FOURIER : R → R^6000 represents the Fourier features, and W1 ∈ R^(d1×6000), W2 ∈ R^(d2×1), b1 ∈ R^d1, and b2 ∈ R^d2 are learnable parameters. Here, d1 = ⌈0.8d⌉, d2 = d − d1, and ϕ takes d inputs instead of 2. For the DeepSets + Fourier features model, we use the final hyperparameters from the DeepSets model.

**Table S6: Hyperparameter values explored for MIST for the molecule retrieval challenge. No grid search was performed due to the computational cost of training MIST. Instead, 5 combinations of hyperparameter values were selected for training. The optimal values, leading to the minimum validation loss, are highlighted in bold.** (Bold not recoverable.)

| Hyperparameter | Values |
|---|---|
| Learning rate | 0.0001, 0.0003 |
| Scheduler | True, False |
| Weight decay | 1e-6, 1e-7 |
| Learning rate decay | 0.9, 0.995 |
| Dropout | 0, 0.3 |
| Hidden size | 512 |
| Number of layers | 3, 5 |
| Number of unfolding layers | 5 |
| Unfolding loss weight | 0.1 |
| Magma loss weight | 2, 4 |
| Probability noised spectrum | 0.5 |
| Probability remove peak | 0.5 |
| Probability scale peak | 0.1 |
| Batch size | 128 |

**MIST.** The Metabolite Inference with Spectrum Transformers (MIST) [26] tool is employed as the state-of-the-art baseline for the molecule retrieval challenge. MIST utilizes a deep learning approach to annotate mass spectra with chemical structures. This tool integrates domain knowledge into its architecture by representing peaks with their associated chemical formulae, which are then processed by the specialized "chemical formula transformer". Furthermore, MIST predicts low-resolution fingerprints, which are subsequently refined to achieve full resolution. By predicting these fingerprints and matching them against a database of candidate structures, MIST effectively annotates MS/MS spectra.

Before training, the dataset is processed to meet the requirements of MIST, including converting spectra to .ms files, subformula labeling, and MAGMa [27] substructure annotation. MIST v2.0.0 is trained using the hyperparameters specified in Table 6. No simulated spectra are used during training. All relevant code can be found on https://github.com/Janne98/mist/tree/mass-spec-gym.

We train MIST on a node equipped with two AMD Epyc 7452 Zen2 CPUs (totaling 64 cores) and a single NVIDIA Ampere A100 GPU. The training process utilizes early stopping with a patience of 20 epochs. The validation loss is computed after each epoch. Convergence is achieved after 32 epochs, which takes approximately 5 hours. The final model weights and the processed dataset can be found on https://zenodo.org/records/11580401

### 3.3 Spectrum simulation

**FFN Fingerprint.** The FFN Fingerprint model is based on an implementation of the NEIMS model [28] from [29]. Let G be the input molecule, and p_FP(G) ∈ R^n be its molecular fingerprint featurization. In practice we use a combination of three molecular fingerprints: the ECFP4 (Morgan) fingerprint [1], the rdkit fingerprint [30], and the MACCS fingerprint [31]. Let z ∈ R^m be a vector representation of metadata for the spectrum prediction (collision energy, instrument type, and precursor adduct). Let f_FP : R^n × R^m → R^d be a neural network that maps from the fingerprint to the binned spectrum, where d is the number of bins. The architecture of f_FP is an MLP with skip-connections. To predict the output spectrum, our model uses gated bidirectional spectrum prediction (refer to [28] for full details). The loss function is cosine distance, although the intensities of the binned target spectrum are subjected to a square-root transform before distance calculation.

Key hyperparameters for the FP model were optimized using a random sweep with a budget of 50 samples. The results of the sweep are summarized in Table 7. Performance was measured on the simulation split validation set (roughly 10% of all simulation spectra), and the configuration with the highest score was selected for testing. All models were trained for 100 epochs. The learning rate followed a linear decay schedule following a warmup of 1000 steps. The "Precursor m/z offset" parameter refers to the offset used for bidirectional prediction, corresponding to the τ parameter in Equations 4 and 5 of [28].

**Table S7: FFN Fingerprint model hyperparameter sweep configuration and optimal values for the spectrum simulation challenge.**

| Hyperparameter | Possible Values | Optimal Value |
|---|---|---|
| Learning rate | [1e-4, 1e-3] | 1.563e-4 |
| Weight decay | {0, 1e-7, 1e-6} | 1e-7 |
| Learning rate decay | [0.7, 1.0] | 0.9866 |
| Batch size | {32, 64, 128, 256} | 256 |
| MLP Dropout | {0, 0.1, 0.2, 0.3, 0.4, 0.5} | 0 |
| MLP Hidden size | {256, 512, 1024} | 1024 |
| MLP Number of layers | {1, 2, 3, 4, 5} | 5 |
| Precursor m/z offset | {5, 50, 500} | 5 |

**Table S8: Molecular graph node and edge features for the GNN model and the FraGNNet model.**

| Feature | Possible Values |
|---|---|
| Atom Type (Element) | {C, O, N, P, S, F, Cl, Br, I, Se, Si} |
| Atom Degree | {0, . . . , 10} |
| Atom Orbital Hybridization | {SP, SP2, SP3, SP3D, SP3D2} |
| Atom Formal Charge | {−2, . . . , +2} |
| Atom Radical State | {0, . . . , 4} |
| Atom Ring Membership | {True, False} |
| Atom Aromatic | {True, False} |
| Atom Mass | R+ |
| Atom Chirality | {Unspecified, Tetrahedral CW, Tetrahedral CCW} |
| Bond Degree | {Single, Double, Triple, Aromatic} |

**GNN Model.** The GNN model is based on an implementation from [29]. Given the molecular graph G = (V, E), a set of node and edge features are X_V = {X_v}v∈V and X_E = {X_e}e∈E are extracted (see Table 8). These features are passed to a GNN g_GNN(G, X_V, X_E) which outputs a set of node embeddings H_V = {h_v ∈ R^l}v∈V. The GNN architecture is Graph Isomorphism Network with Edge Features [32], as implemented in the Pytorch Geometric library [33]. Average pooling is used to produce a graph-level embedding h_G ∈ R^l from the individual atom-level embeddings H_V. The molecule embedding is then concatenated with the metadata vector z ∈ R^m and passed to another neural network f_GNN(h_G, z) that makes a spectrum prediction. The architecture of f_GNN is identical to that of f_FP, albeit with different hyperparameter configurations and input dimensions. The loss function and intensity transformations are consistent with the FFN Fingerprint model.

As was the case with the FFN Fingerprint model, a hyperparameter sweep with a budget of 50 samples was used to select hyperparameters for the GNN model. The results of this sweep are summarized in Table 9.

**FraGNNet Model.** The FraGNNet model [29] simulates a spectrum by modelling a distribution over fragments of the input molecule G and then mapping this distribution to a mass spectrum; for full details, refer to [29]. A recursive fragmentation algorithm p_FRAG(G) is used to pre-process G into a fragmentation DAG G_D = (V_D, E_D) that represents a hierarchy of plausible molecular fragments. Each node s of V_D represents a fragment (connected subgraph) of the original molecular graph G. A GNN g^1_FRAG(G, X_V, X_E), with identical architecture to g_GNN (excluding hyperparameter choices), is used to generate atom embeddings H_V. The information from the DAG G_D and the atom embeddings H_V is jointly processed by a second GNN g^2_FRAG(G_D, H_V), which produces embeddings H_S = {h_s ∈ R^k}s∈G_V. An MLP f_FRAG : R^k → R is applied to each fragment embedding to predict a distribution over fragments. The mass spectrum (which is a distribution over masses) can be inferred from the fragment distribution by aggregating probabilities for fragments that share the same chemical formula and using the masses of these formulae (which are known) to map the probabilities to a mass distribution. The model is trained by minimizing the cross-entropy between the predicted distribution and the ground-truth spectrum. Although FraGNNet can model peak locations with extremely high precision, during evaluation we bin the predicted spectrum at 0.01 Da to allow for fair comparison with the other baseline models.

The hyperparameters for the FraGNNet model were not optimized using a sweep, since the initial values significantly outperformed the other two simulation models. The key hyperparameter selections are summarized in Table 10. Unlike the other baselines, a learning rate schedule was not applied during training.

**Table S9: GNN hyperparameter sweep configuration and optimal values for the spectrum simulation challenge.**

| Hyperparameter | Possible Values | Optimal Value |
|---|---|---|
| Learning rate | [1e-4, 1e-3] | 3.755e-4 |
| Weight decay | {0, 1e-7, 1e-6} | 1e-6 |
| Learning rate decay | [0.7, 1.0] | 0.8523 |
| Batch size | {32, 64, 128, 256} | 128 |
| MLP Dropout | {0, 0.1, 0.2, 0.3} | 0 |
| MLP Hidden size | {256, 512, 1024} | 512 |
| MLP Number of layers | {2, 3, 4, 5} | 4 |
| Precursor m/z offset | {5, 50, 500} | 5 |
| GNN Normalization | {none, batch, layer, graph} | batch |
| GNN Dropout | {0, 0.1, 0.2, 0.3} | 0.2 |
| GNN Hidden size | {64, 128, 256, 512} | 256 |
| GNN Number of layers | {2, 3, 4, 5, 6} | 4 |

**Table S10: FraGNNet hyperparameter values for the spectrum simulation challenge.**

| Hyperparameter | Value |
|---|---|
| Learning rate | 3.033e-4 |
| Weight decay | 0.01 |
| Batch size | 128 |
| MLP Dropout | 0.2 |
| MLP Hidden size | 64 |
| MLP Number of layers | 2 |
| Mol GNN Normalization | batch |
| Mol GNN Dropout | 0.2 |
| Mol GNN Hidden size | 256 |
| Mol GNN Number of layers | 4 |
| Frag GNN Normalization | graph |
| Frag GNN Dropout | 0.1 |
| Frag GNN Hidden size | 256 |
| Frag GNN Number of layers | 4 |

#### 3.3.1 Jensen-Shannon Similarity Metric

The Jensen-Shannon similarity metric is an alternate way of representing Jensen-Shannon divergence between the true mass spectrum x and the predicted mass spectrum x̂, both of which can be interpreted as discrete probability distributions. It is defined using the following equation:

`JSS(x, x̂) = 1 − JSD(x, x̂) / log(2)`  (6)

Note that JSD denotes the Jensen-Shannon divergence calculated with the natural logarithm log. JSD ranges from log(2) (when x and x̂ share no support) to 0 (when x = x̂); JSS ranges from 0 to 1.

### 3.4 Extended results

*[Figure 6: Test performance of the MIST model on the molecule retrieval challenge, stratified by various metadata. a, Performance stratified by instrument types. b, Performance stratified by collision energies. c, Performance stratified by the top 5 most common chemical classes. Error bars represent 99.9% confidence intervals, calculated through bootstrapping with 20,000 resamples. (The panels plot MCES @ 1 for Random, DeepSets, Fingerprint FFN, DeepSets + Fourier features and MIST; no numeric values are given in text.)]*

In addition to the overall metrics averaged across the entire test set, as presented in the main text, we evaluate the MCES @ 1 metric on the molecule retrieval challenge across different metadata subsets. Specifically, we stratify the results of all baselines by instrument types, collision energies, and chemical classes (Figure 6). Overall, all methods perform better on MS/MS spectra from Orbitrap instruments, which generally produce higher-quality spectra. Regarding collision energies and chemical classes, machine learning methods perform relatively consistently across various subsets, with the exception of DeepSets + Fourier features, which excels on carbohydrates and carbohydrate conjugates. Interestingly, this chemical class exhibits the highest variability in performance across methods, while classes such as organosulfur compounds result in more limited variability.

## 4 Background on mass spectrometry

(Omitted: a tutorial on small molecules, molecular representations, isotopes, ionization and tandem mass spectrometry for machine-learning readers. No dataset, split or result content.)

## 5 Datasheet (selected items)

(Only the answers bearing on composition, provenance, processing and distribution are reproduced.)

**5.2 Composition, item 2. How many instances are there in total?** The dataset contains 231 thousand instances (tandem mass spectra) annotated with 29 thousand unique molecules in total.

**5.2 Composition, item 3. Does the dataset contain all possible instances or is it a sample?** Our MassSpecGym dataset is the largest available of its kind. It is sourced from both publicly available data and our in-house measurements. The dataset provides a diverse sample of theoretically possible tandem mass spectra and molecules, richly covering molecular masses and chemical classes.

**5.2 Composition, item 4. What data does each instance consist of?** Each instance primarily consists of a tandem mass spectrum and the underlying molecule. Intuitively, a tandem mass spectrum is a set of 2D points (peaks), where each point represents the abundance (intensity) of molecular fragments with specific masses (m/z values). A molecule is represented as a canonical, PubChem-standardized SMILES string. Additionally, each instance contains experimental metadata and auxiliary features derived from mass spectra and molecules. Please see the supplemental materials for the complete list.

**5.2 Composition, item 6. Is any information missing from individual instances?** Only the instrument type and collision energy metadata features are missing for some of the instances. In these cases, the information was not deposited in the public repositories used as a source for our dataset.

**5.2 Composition, item 8. Are there recommended data splits?** Our MassSpecGym benchmark provides a data split to standardize the training and evaluation process for different models, making it easily accessible to the broad machine learning community. The data split minimizes the similarity between training and test instances by using molecule edit distance as the measure of similarity.

**5.2 Composition, item 10. Is the dataset self-contained?** The dataset is self-contained.

**5.3 Collection Process, item 2. What mechanisms or procedures were used to collect the data?** The data was collected using mass spectrometry instrumentation, pre-processed by software provided by the instrument vendors, and post-processed using open-source software (mainly matchms). The molecular labels were primarily assigned through manual human curation. These mechanisms were validated by our cleaning and quality assessment workflows.

**5.3 Collection Process, item 5. Over what timeframe was the data collected?** The spectral libraries used to compile our dataset were downloaded from the official websites on May 27th, 2024.

**5.4 Preprocessing/cleaning/labeling, item 3. Is the software that was used to preprocess/clean/label the data available?** The preprocessing and cleaning were largely done using the matchms library (https://github.com/matchms/matchms). The data processing code is publicly available on our GitHub (https://github.com/pluskal-lab/MassSpecGym). The only non-publicly available processing step we performed was the comparison of our mass spectra with the spectra of the commercially available NIST 23 library. This step helped us to partially clean the dataset but NIST 23 spectra were never disclosed or used in any further analyses.

(Note: Section 2.3 names the NIST20 library for this comparison; the datasheet names NIST 23. Both as printed.)

**5.5 Uses, item 2. Is there a repository that links to any or all papers or systems that use the dataset?** The links to papers using the MassSpecGym dataset will be available through the Papers with Code resource (https://paperswithcode.com/).

**5.6 Distribution, item 2. How will the dataset be distributed?** The training and validation data are available through the Hugging Face Datasets service. The code for training and validation is available via GitHub. An API will be available for evaluation on the test data.

**5.6 Distribution, item 4. License?** The data and code are distributed with an MIT license.

**5.7 Maintenance, item 4. Will the dataset be updated?** Yes, if necessary to ensure high quality, the dataset will be updated with new versions on GitHub and Hugging Face Datasets.

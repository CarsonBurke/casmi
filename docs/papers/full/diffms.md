<!-- Source: https://arxiv.org/abs/2502.09571v2 (v2, 27 May 2025; v1 13 Feb 2025), converted from https://arxiv.org/html/2502.09571 with arxiv2md.py; fetched 2026-10-09; venue: ICML 2025 (arXiv comment); references removed. Tables checked against the v2 PDF; the multirow headers of Tables 5, 6 and 7 were repaired by hand (numbers unchanged). -->

# DiffMS: Diffusion Generation of Molecules Conditioned on Mass Spectra

*Authors:* Montgomery Bohde (MIT; Texas A&M University), Mrunali Manjrekar (MIT), Runzhong Wang (MIT), Shuiwang Ji (Texas A&M University), Connor W. Coley (MIT). Correspondence: ccoley@mit.edu

## Abstract

Mass spectrometry plays a fundamental role in elucidating the structures of unknown molecules and subsequent scientific discoveries. One formulation of the structure elucidation task is the conditional de novo generation of molecular structure given a mass spectrum. Toward a more accurate and efficient scientific discovery pipeline for small molecules, we present DiffMS, a formula-restricted encoder-decoder generative network that achieves state-of-the-art performance on this task. The encoder utilizes a transformer architecture and models mass spectra domain knowledge such as peak formulae and neutral losses, and the decoder is a discrete graph diffusion model restricted by the heavy-atom composition of a known chemical formula. To develop a robust decoder that bridges latent embeddings and molecular structures, we pretrain the diffusion decoder with fingerprint-structure pairs, which are available in virtually infinite quantities, compared to structure-spectrum pairs that number in the tens of thousands. Extensive experiments on established benchmarks show that DiffMS outperforms existing models on de novo molecule generation. We provide several ablations to demonstrate the effectiveness of our diffusion and pretraining approaches and show consistent performance scaling with increasing pretraining dataset size. DiffMS code is publicly available at https://github.com/coleygroup/DiffMS.

*[Figure 1: De novo structure generation from LC-MS/MS faces ambiguity when isobaric or isomeric compounds yield similar fragmentation spectra. In this case, the experimental spectra for leucine and isoleucine from NIST (2023) are essentially indistinguishable. It is one of many examples demonstrating that the identification of the exact structure is desirable but challenging.]*

*[Figure 2: DiffMS tackles de novo molecular generation from mass spectra. We embed mass spectrum features with a transformer encoder, and assume the chemical formula is determined by off-the-shelf tools (Goldman et al., 2023c; Böcker & Dührkop, 2016) so that the numbers and types of heavy atoms (i.e. nodes in the molecular graph) is constrained. The molecular structure is represented as an adjacency matrix with one-hot encoded bond types, which in this example are single (blue), double (yellow), aromatic bonds (red) and no bond (white). The target molecular structure is generated starting from a randomly initialized adjacency matrix, which is denoised through a discrete diffusion process (Vignac et al., 2023). The trajectory used for training is created by randomly disturbing the true structure `t` times.]*

## 1 Introduction

Mass spectrometry (MS) is a fundamental part of the analytical chemistry toolkit that can assist in the identification of unknown compounds of interest collected from experiments. Tandem mass spectrometry (MS/MS) in combination with liquid chromatography (LC) enables information-rich, high-throughput profiling of compounds, wherein complex experimental mixtures are separated in two dimensions, first by retention time (from chromatography) and then by molecule m/z (mass-to-charge ratio) in the first MS (MS1) stage. Each “precursor” molecule is then individually passed through the second MS stage (MS2) where it undergoes collision-induced dissociation and is split into a set of charged molecular fragments, each with a corresponding m/z and an intensity. Modern LC-MS/MS has enabled the discovery of many new compounds of interest, such as identifying novel bile acids in microbiome study (Quinn et al., 2020), uncovering a tire rubber-derived chemical that is toxic to coho salmon (Tian et al., 2021). There is also a growing interest in increased throughput with MS technologies, such as a high-throughput analysis of chemical reactions (Hu et al., 2024) and a systematic discovery pipeline for human metabolites (Gentry et al., 2024).

From MS1 and MS2 data alone, elucidation of the chemical structure(s) present in the original experimental sample remains challenging. Many yet-to-be-discovered metabolites have structures that do not exist in standard virtual chemical libraries (PubChem, Human Metabolome Database, etc.). The majority of observed spectra in MS-based metabolomics campaigns remain unidentified and are characterized as “metabolite dark matter” (Bittremieux et al., 2022). The difficulty of the elucidation task comes from both computation and chemistry. In terms of computation, there is a large set of possible substructures to explain each measurement, creating an exponential number of structure candidates for the overall mass spectrum, i.e., an NP-hard combinatorial optimization. From the chemistry perspective, a standalone mass spectrum may be insufficient to determine a unique structure because of the ionization and fragmentation mechanisms of the instrument; as shown in Fig. 1, the spectra of two isomeric amino acids are nearly identical. While we would like to be able to determine the exact structure, from an application perspective, generating similar but not exactly matching structures is still useful to domain experts to narrow down the chemical space.

Machine learning methods have recently taken root in this space to address two key challenges in particular: 1) to learn how to fragment a given molecule, and predict the resultant mass spectrum, known as “forward” MS simulation (Murphy et al., 2023; Goldman et al., 2023a; Goldman et al., 2024; Young et al., 2024b; Young et al., 2024a; Nowatzky et al., 2024) and 2) to take an experimental spectrum and predict the corresponding structure or a description thereof, typically as a fingerprint, SMILES, or graph representation, known as “inverse” methods (Dührkop et al., 2015; Stravs et al., 2022; Butler et al., 2023; Litsa et al., 2023; Goldman et al., 2023b).

In this paper, we focus on the “inverse” MS problem and develop a novel machine learning framework for chemical structure generation given a mass spectrum, sometimes also described as de novo generation. A recent study of de novo generation from MS shows that all of the methods tested suffer from near-zero structural accuracy (Bushuiev et al., 2024). Among prior approaches to this task are language models that are trained to convert tokenized m/z values and intensities as inputs to SMILES strings as outputs (Butler et al., 2023; Litsa et al., 2023); however, these autoregressive language models do not capture the permutation-invariant nature of mass spectra and molecules, nor do they incorporate chemical formula constraints as helpful prior knowledge. Another family of approaches utilizes intermediate representations such as scaffolds (Wang et al., 2025) or fingerprints (Stravs et al., 2022) before generating chemical structures, which are arguably more chemically interpretable and leverage additional amounts of structure-only data available, but have not necessarily led to significant performance improvement on benchmarks. Compared to the complete structural elucidation challenge of the “inverse” MS problem, the chemical formula of the unknown molecule is usually easier to determine by off-the-shelf tools from MS1 and MS2 data, utilizing tools such as SIRIUS (Böcker & Dührkop, 2016), BUDDY (Xing et al., 2023), or MIST-CF (Goldman et al., 2023c). One insight of our work is to use those available tools by taking the chemical formula as given and developing a formula-constrained (i.e., heavy atom-constrained) generation pipeline. We also find it beneficial to exploit intermediate chemical representations to enable a scaled-up pretraining stage with theoretically unlimited fingerprint-structure pairs.

To this end, we present DiffMS, a permutation-invariant diffusion model trained end-to-end for molecule generation conditioned on mass spectra (Fig. 2). DiffMS has an encoder-decoder architecture that builds upon modern transformers (Vaswani et al., 2017) and discrete graph diffusion (Vignac et al., 2023). For the encoder, we adopt the formula transformer from MIST (Goldman et al., 2023b) with pairwise modeling of neutral losses as a domain-informed inductive bias. For the decoder, we build upon the DiGress graph diffusion model (Vignac et al., 2023) using chemical formula constraints and embeddings extracted from the formula transformer as the condition to generate target molecules. We provide empirical validation of our end-to-end model on established mass spectra de novo generation benchmarks (Dührkop et al., 2021b; Bushuiev et al., 2024). Additional ablation studies demonstrate the effectiveness of our pretraining-finetuning framework.

Our contributions are summarized as follows:

1. We present DiffMS, the first conditional molecular generator with formula constraints for structural elucidation from mass spectra. We demonstrate discrete diffusion as a natural methodology for conditional molecular generation that natively handles predefined heavy-atom composition and accounts for the underspecification of conditioning (i.e., the one-to-many mapping from spectrum to structure illustrated by Fig. 1).

2. We propose a pretraining-finetuning framework for training DiffMS that makes use of virtual chemical libraries with self-labeled structural conditions. Specifically, the diffusion decoder is trained on a large-scale dataset with 2.8M fingerprint-structure pairs. Our ablation studies show that downstream performance scales well with increasing fingerprint-structure pretraining dataset size, providing a promising avenue to scale the performance. We also pretrain the spectrum encoder to predict fingerprints from spectra embeddings to further boost performance of the end-to-end finetuned model.

3. On established benchmarks for de novo structure elucidation, DiffMS demonstrates superior performance compared to all existing baselines, achieving improved annotation accuracy and better structural similarity to the true molecule. While de novo generation of the exact molecular structure remains challenging, structurally close matches can offer valuable insights for domain experts (Butler et al., 2023). The broad applicability of MS underscores the potential impact of DiffMS in advancing research in chemical and biological discovery.

## 2 Background and Related Work

### 2.1 Conditional generative molecular design

Unconditional molecular generation has been well-explored in the context of AI for chemistry (Zhang et al., 2023), with methods such as Gómez-Bombarelli et al. (2018); Segler et al. (2018) leveraging autoregressive sampling with language decoders to generate SMILES representations of molecules as well as GNN architectures that generate molecular graphs atom-by-atom for either 2-dimensional (Liu et al., 2018; Li et al., 2018; Simonovsky & Komodakis, 2018) or 3-dimensional (Flam-Shepherd et al., 2022; Adams & Coley, 2022; Luo & Ji, 2022; Liu et al., 2022) graphs. Recently, Vignac et al. (2023) developed DiGress, a non-autoregressive generative model based on discrete graph diffusion. The target spaces of these generative models are generally unconditioned or loosely conditioned, for example, to generate drug-like molecules (Luo et al., 2021) or molecules with certain conformations (Roney et al., 2022).

In the context of de novo structural generation, however, molecular generation must be strongly conditioned on the spectral information, i.e., the fragmentation pattern itself and an inferred chemical formula. There are some efforts that try to generate structures from molecular fingerprints, which is another form of strong structural condition, including Neuraldecipher (Le et al., 2020) that learns how to decode SMILES strings from molecular fingerprints, as well as MSNovelist (Stravs et al., 2022), which proposes a fingerprint-to-SMILES long short-term memory (LSTM) network.

Both of these methods use autoregressive models that cannot strictly enforce formula constraints, while in MS, the chemical formula of the target molecule is an important inductive bias that limits the target space. In this paper, we identify discrete graph diffusion as a natural choice to incorporate formula constraints and improve Vignac et al. (2023), expanding the suite of methods in conditional molecular generation.

### 2.2 Inverse models for structure elucidation from spectra

Inverse models take an experimental spectrum as input and predict a relevant representation of the structure: typically, the molecular graph itself, a SMILES string, or a molecular fingerprint. DENDRAL, arguably the first expert system that applied AI to science, focuses on structural elucidation from mass spectrometry data (Lindsay et al., 1980). Recent years have seen the adoption of machine learning for a new class of inverse MS models, such as for spectrum-to-fingerprint predictions, involving either support vector machines, as in CSI:FingerID (Dührkop et al., 2015); or deep learning with transformers, as in MIST (Goldman et al., 2023b). The fingerprint, which is a binary encoding of the structure, can be further used to rank candidate structures from a chemical library. Similar elucidation goals have been pursued with other types of analytical spectra such as nuclear magnetic resonance (NMR) (Alberts et al., 2023).

However, the elucidation of structures that do not necessarily exist in any virtual chemical library requires generative techniques rather than retrieval-based techniques. MSNovelist (Stravs et al., 2022) builds an autoregressive fingerprint-to-molecule model that takes fingerprint predictions returned by CSI-FingerID and generates SMILES strings, with a decoding process that utilizes the molecular formula of the candidate compound as inferred from tools such as SIRIUS(Böcker & Dührkop, 2016) or MIST-CF (Goldman et al., 2023c). Spec2Mol (Litsa et al., 2023) develops a SMILES autoencoder and trains a spectrum CNN encoder model, with up to four spectral channels to accept spectra collected in low or high energy and positive or negative mode, that tries to predict the corresponding SMILES embedding from the spectrum. MassGenie (Shrivastava et al., 2021) is an orthogonal effort that uses forward MS models (Allen et al., 2015; Goldman et al., 2024) to augment training datasets with in silico reference spectra. Toward an end-to-end pipeline for molecular generation from mass spectra, which is the most relevant to our work, Butler et al. (2023) build MS2Mol, an end-to-end language model that encodes m/z values and intensities as tokenized text input and outputs an inferred chemical formula and SMILES string in an autoregressive manner. However, their implementation is not currently available at the time of writing, preventing direct comparison. Most recently, MADGEN (Wang et al., 2025) presents a diffusion generator of chemical structures from scaffolds as a two-stage generative process, seemingly bottlenecked in terms of accuracy by scaffold prediction. In this paper, we improve upon this thread of end-to-end approaches by encoding inductive biases via spectral transformers and utilizing a pretraining-finetuning framework for an MS-conditioned diffusion generator. DiffMS has two stages like MADGEN, but is trained end-to-end during its final training step, and is heavy-atom constrained.

*[Figure 3: Model architecture of DiffMS. **A)** The spectrum encoder first assigns chemical formulae to peaks in an experimental spectrum and then learns an embedding vector through a formula transformer. The encoder is pretrained to predict Morgan fingerprints (Morgan, 1965) from spectra. **B)** The graph decoder generates the target adjacency matrix by discrete diffusion conditioned on the spectrum embedding and node (atom) features. The graph decoder is pretrained with pairs of structures and fingerprints from virtual chemical libraries. We scale up the decoder pretraining to exploit the virtually-infinite number of available fingerprint-structure pairs relative to the small number of available spectrum-structure pairs, mitigating the challenge of fingerprint-to-molecule generation found non-trivial by Le et al. (2020). **C)** DiffMS integrates the spectrum encoder and graph decoder to generate the structure annotation as a denoising process applied to a graph with randomly generated edges. It is finetuned end-to-end on labeled molecule-spectrum data.]*

### 2.3 Diffusion generative models

Denoising diffusion (Sohl-Dickstein et al., 2015; Ho et al., 2020) has been shown to be widely effective across many tasks such as image (Song et al., 2021; Saharia et al., 2022; Karras et al., 2022) and text (Li et al., 2022; Austin et al., 2023) generation. More recently, diffusion has been applied to solve (bio)molecular generative tasks (Corso et al., 2023; Watson et al., 2023; Zeni et al., 2024).

Broadly speaking, diffusion models are generative models defined by a forward process that progressively adds noise to a sample `\bm{z}` from data distribution `q(\bm{z}^{0})` such that `q(\bm{z}^{T}|\bm{z}^{0})` converges to a known prior distribution `p(\bm{z}^{T})` as `T\to\infty`. We additionally require that the noising process be Markovian such that `q(\bm{z}^{1},\dots,\bm{z}^{T}|\bm{z}^{0})=\prod_{t=1}^{T}q(\bm{z}^{t}|\bm{z}^{t-1})`. Finally, we select the forward process such that we can efficiently sample from `q(\bm{z}^{t}|\bm{z}^{0})`.

A neural network is then trained to reverse this noising process. However, instead of predicting `p_{\theta}(\bm{z}^{t-1}|\bm{z}^{t})`, as long as `p_{\theta}(\bm{z}^{t-1}|\bm{z}^{t})=\int q(\bm{z}^{t-1}|\bm{z}^{t},\bm{z}^{0})dp_{\theta}(\bm{z}^{0})` is tractable, we can train the model to directly predict the denoised sample `p_{\theta}(\bm{z}^{0}|\bm{z}^{t})`. To generate new samples from the model, we sample random noise from the prior distribution `p(\bm{z}^{T})`, and iteratively sample from `p_{\theta}(\bm{z}^{t-1}|\bm{z}^{t})` until reaching `\bm{z}^{0}`.

Many works have also studied conditional generation with diffusion. Conditional diffusion models typically fall into two categories: classifier guidance (Dhariwal & Nichol, 2021) and classifier-free guidance (Ho & Salimans, 2022). Classifier guidance uses the gradients of the log likelihood of a classifier function `p_{\phi}(y|\bm{z}^{t})` to guide the diffusion towards samples with class `y`. On the other hand, classifier-free guidance trains the denoising network directly to generate samples conditioned on class `y` and does not require any external classifier function. DiffMS falls under classifier-free guidance.

While diffusion models were originally designed to operate in continuous spaces, recent works have adapted denoising diffusion for discrete data modalities (Austin et al., 2023; Lou et al., 2024) and graph structured data (Vignac et al., 2023; Chen et al., 2023), both of which are relevant for molecule generation. Here, we follow the discrete diffusion settings of Austin et al. (2023) and Vignac et al. (2023).

## 3 Methodology

### 3.1 Formula-constrained molecular generation

We represent structure-spectrum pairs as `\left(\mathcal{M},\mathcal{S}\right)`, where `\mathcal{M}` is the graph representation of the molecule with corresponding spectrum `\mathcal{S}`. The goal of de novo generation is to reconstruct the molecular graph `\widehat{\mathcal{M}}` from `\mathcal{S}`. Because the molecular structure is typically underspecified given the spectrum, it is more natural to formulate de novo generation as predicting a ranked list of `k` molecules `\widehat{\bm{\mathcal{M}}_{k}}=(\widehat{\mathcal{M}}_{1},\dots,\widehat{\mathcal{M}}_{k})` that most closely match the given spectra.

One insight in this work is that chemical formulae represent an important physical prior that can significantly reduce the molecular search space. Formulae can be inferred from high-resolution MS1 data and isotopic traces with sufficient accuracy using tools like SIRIUS (Böcker & Dührkop, 2016) or MIST-CF (Goldman et al., 2023c), though the latter does not consider isotope distributions. To that end, we develop a formula-restricted generation using graph diffusion. In practice, we find it sufficient to model only the heavy-atoms in the graph and infer hydrogen atom placement implicitly; thus DiffMS generated molecules may differ in formula from the true molecule in hydrogen atom count.

### 3.2 DiffMS discrete diffusion

Let a molecular graph `\mathcal{M}=\left(\mathbf{A},\mathbf{X},\mathbf{y}\right)` with one-hot encoded adjacency matrix `\mathbf{A}\in\{0,1\}^{n\times n\times k}` , node features `\mathbf{X}\in\mathbb{R}^{n\times d}` such as atom types, and graph-level structural features `\mathbf{y}\in\mathbb{R}^{c}` to condition the molecule generation such as molecular fingerprint or mass spectra. Here, `n` is the number of heavy atoms in the molecule; `k=5`, the number of bond types (no bond, single, double, triple, and aromatic bonds); `d`, the dimension of atom features; and `c`, the dimension of the conditional features. Because we obtain atom types from the formula, we can fix `\mathbf{X}` and generate the adjacency matrix `\mathbf{A}` conditioned on `\mathbf{X}` and `\mathbf{y}`.

We define a discrete diffusion process on `\mathbf{A}`. Let `\mathbf{A}^{t}` denote the value of `\mathbf{A}` at time `t`. Let `\mathbf{A}^{0}=\mathbf{A}`, the true molecular adjacency matrix. At each time step, `t=1,\dots,T`, we apply noise to each edge independently of others. Specifically, we define forward transition matrices `\left(\mathbf{Q}^{1},\dots\mathbf{Q}^{T}\right)` such that `\mathbf{Q}^{t}_{mn}=q\left(a^{t}=n|a^{t-1}=m\right)`. Thus:

`q(\mathbf{A}^{t}|\mathbf{A}^{t-1})=\mathbf{A}^{t-1}\mathbf{Q}^{t}` (1)

Because the noise is described by a Markov transition process, we can directly sample `\mathbf{A}^{t}` given `\mathbf{A}` as:

`q(\mathbf{A}^{t}|\mathbf{A})=\mathbf{A}\mathbf{\bar{Q}}^{t}` (2)

Where `\mathbf{\bar{Q}}^{t}=\mathbf{Q}^{1}\mathbf{Q}^{2}\dots\mathbf{Q}^{t}`. Because molecular graphs are undirected, we apply noise only to the upper triangle of `\mathbf{A}` and symmetrize the matrix. We follow the noise schedule of Vignac et al. (2023) and select

`\mathbf{\bar{Q}}^{t}=\bar{\alpha}^{t}\bm{I}+\bar{\beta}^{t}\bm{1}_{k}\bm{m}^{\top}` (3)

where `\bm{m}` is the marginal distribution of edge types in the training dataset and `\bm{m}^{\top}` is the transpose of `\bm{m}`. This choice of `\mathbf{Q}^{t}` converges to a prior distribution that is closer to the data than a uniform distribution over bond types, enabling easier training. We further select the cosine noise schedule proposed by Nichol & Dhariwal (2021):

`\bar{\alpha}^{t}=\cos\left(\frac{\pi(t/T+\epsilon)}{2(1+\epsilon)}\right)^{2}` (4)

with `\bar{\beta}^{t}=1-\bar{\alpha}^{t}`. We then define a neural network `\phi_{\theta}` that learns to predict the denoised adjacency matrix `\mathbf{A}^{0}`. Let `\mathcal{M}^{t}=\left(\mathbf{A}^{t},\mathbf{X},\mathbf{y}\right)` be the noised molecule at time `t`. `\phi_{\theta}` takes `\mathcal{M}^{t}` as input and predicts probabilities `p_{\theta}(\mathbf{A}^{0}|\mathcal{M}^{t})=\phi_{\theta}(\mathcal{M}^{t})\in\mathbb{R}^{n\times n\times k}`. i.e., it learns to denoise `\mathbf{A}^{t}` conditioned on `\mathbf{X}`, `\mathbf{y}`. We optimize this network using cross-entropy loss `L` between the true adjacency matrix `\mathbf{A}` and the predicted probabilities `\hat{\mathbf{A}}=\phi_{\theta}(\mathcal{M}^{t})`:

`L(\mathbf{A},\hat{\mathbf{A}})=\sum_{1\leq i<j\leq n}\text{CE}\left(a_{ij},\hat{a}_{ij}\right)` (5)

To sample new graphs, we need to compute `p_{\theta}\left(\mathbf{A}^{t-1}|\mathcal{M}^{t}\right)`. We do so by marginalizing over the network predictions:

`p_{\theta}\left(a_{ij}^{t-1}|\mathcal{M}^{t}\right)=\sum_{a_{k}}p_{\theta}\left(a_{ij}^{t-1}|a_{ij}=a_{k},\mathcal{M}^{t}\right)p_{\theta}(a_{k})` (6)

using `p_{\theta}\left(a_{ij}^{t-1}|a_{ij}=a_{k},\mathcal{M}^{t}\right)=q\left(a_{ij}^{t-1}|a_{ij}=a_{k},a_{ij}^{t}\right)` if `q\left(a_{ij}^{t}|a_{ij}=a_{k}\right)>0`, otherwise `0`. We can then generate new graphs by sampling an initial `\mathbf{A}^{T}\sim\bm{m}` and iteratively sampling from `p_{\theta}\left(\mathbf{A}^{t-1}|\mathcal{M}^{t}\right)` until we obtain `\mathbf{A}^{0}`.

### 3.3 Model parametrization and pretraining

We use an encoder-decoder architecture to enable separate pretraining for the encoder and decoder before finetuning the end-to-end generative model. Specifically, a spectrum encoder infers structural information from `\mathcal{S}` and the encoder embeddings are used as the structural condition `\mathbf{y}` for the graph diffusion decoder (Fig. 3).

For the encoder module, we use the MIST formula transformer of Goldman et al. (2023b). The encoder treats a spectrum as a set of (m/z, intensity) peaks. It embeds each peak using a predicted chemical formula assignment from SIRIUS and applies a set transformer that implicitly models pairwise neutral losses between fragments. We extract the final embedding corresponding to the precursor peak as the structural condition `\mathbf{y}` for the diffusion decoder.

We pretrain our encoder on the same datasets used for finetuning (i.e., NPLIB1 (CANOPUS) or MassSpecGym) but now train the encoder to predict molecular fingerprints. We find that this pretraining enables the encoder to extract implicit structural information from the spectra and ensures that the encoder learns physically meaningful representations. We provide an ablation of the encoder pretraining in Sec. 4.4.

For the decoder network `\phi_{\theta}` that predicts the denoised adjacency matrix, we use a Graph Transformer (Dwivedi & Bresson, 2021). Specifically, we use separate MLPs to encode edge features `\mathbf{A}^{t}`, node features `\mathbf{X}`, and structural condition `\mathbf{y}`. We then apply several Graph Transformer layers before using an MLP to predict the denoised adjacency matrix `\hat{\mathbf{A}}`.

We pretrain our diffusion decoder on a dataset of fingerprint-molecule pairs. Instead of using the spectrum encoder embeddings as the structural condition `\mathbf{y}`, we directly use the molecular fingerprint to condition the molecule generation. This is closely aligned with the mass spectra de novo generation task, as the decoder learns to generate molecules subject to strong structural constraints. Fingerprint-molecule datasets are essentially infinite in size, providing a promising path forward to further improve model performance by increasing the pretraining dataset size. To this end, we build a pretraining dataset consisting of 2.8M fingerprint-molecule pairs sampled from DSSTox (CCTE, 2019), HMDB (Wishart et al., 2021), COCONUT (Sorokina et al., 2021), and MOSES (Polykovskiy et al., 2020) datasets. Critically, we remove all NPLIB1 and MassSpecGym test and validation molecules from our decoder pretraining dataset so that our evaluation on the end-to-end generation task represents a setting where the model is generating truly novel structures. Bushuiev et al. (2024) provide their own dataset of 4M molecules, but use a different exclusion criteria to prevent data leakage. We provide an ablation and analysis of performance scaling with respect to pretraining dataset size in Sec. 4.4.

Table 1: De novo structural elucidation performance on NPLIB1 (Dührkop et al., 2021b) and MassSpecGym (Bushuiev et al., 2024) datasets. The best performing model for each metric is **bold** and the second best is underlined. `{\ddagger}` indicates results reproduced from MassSpecGym. `*` indicates our implementations of baseline approaches. Methods are approximately ordered by performance.

|  | Top-1 |  |  | Top-10 |  |  |
|---|---|---|---|---|---|---|
| Model | Accuracy `\uparrow` | MCES `\downarrow` | Tanimoto `\uparrow` | Accuracy `\uparrow` | MCES `\downarrow` | Tanimoto `\uparrow` |
|  | NPLIB1 |  |  |  |  |  |
| Spec2Mol^∗ | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.64 | 0.27 |
| MIST + Neuraldecipher^∗ | 2.32% | 12.11 | **0.35** | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist^∗ | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| DiffMS | **8.34%** | **11.95** | **0.35** | **15.44%** | **9.23** | **0.47** |
|  | MassSpecGym |  |  |  |  |  |
| SMILES Transformer^‡ | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| MIST + MSNovelist^∗ | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| SELFIES Transformer^‡ | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| Spec2Mol^∗ | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MIST + Neuraldecipher^∗ | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| Random Generation^‡ | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| DiffMS | **2.30%** | **18.45** | **0.28** | **4.25%** | **14.73** | **0.39** |

## 4 Experiments

### 4.1 Evaluation metrics

We adopt the de novo generation metrics from Bushuiev et al. (2024):

- Top-`k` accuracy: measures whether the true molecule is in the top-`k` model predictions.

- Top-`k` maximum Tanimoto similarity: the structural similarity of the closest molecule to the true molecule in the top-`k` predictions

- Top-`k` minimum MCES (maximum common edge subgraph): the graph edit distance of the closest molecule to the true molecule in the top-`k` predictions using the distance metric proposed by Kretschmer et al. (2023).

We report metrics for `k=1,10` with additional results in Appendix C. To obtain a ranked list of DiffMS predictions, we sample 100 molecules for each spectrum, remove invalid or disconnected molecules, and identify the top-`k` molecules based on frequency. This post-processing is also applied to baseline methods for fairest comparison.

### 4.2 Datasets and baselines

We evaluate DiffMS on two common open-source de novo generation benchmark datasets, NPLIB1 (Dührkop et al., 2021a) and MassSpecGym (Bushuiev et al., 2024). The NPLIB1 dataset is the subset of GNPS data used to train the CANOPUS tool; this term is used to disambiguate the data from the method. In order to have a fair evaluation of all methods considered, we re-implement several baseline methods to be trained only on these datasets, with modifications to the codebase if they did not have a working open-source implementation. While some papers have historically also benchmarked on the NIST20 or NIST23 datasets (NIST, 2023), this dataset is not publicly available without purchase of a license.

MSNovelist (Stravs et al., 2022) builds a fingerprint-to-SMILES LSTM decoder to predict SMILES strings from the SIRIUS-generated CSI-FingerID fingerprint. The original implementation of MSNovelist is not readily retrainable, and furthermore relies on the closed-source CSI-FingerID fingerprint. The recently developed MIST model offers an open-source replacement with reported comparative performance to CSI-FingerID (Goldman et al., 2023b). Accordingly, we re-implement a baseline model that retains the main contributions of MSNovelist, adopting the code from Zhao et al. (2024), with a 4096-bit Morgan fingerprint spectral encoder using MIST alongside a formula-guided fingerprint-to-SMILES LSTM. This fingerprint-to-SMILES decoder is trained on the same 2.8M dataset used to pretrain our diffusion decoder; therefore, unlike the original MSNovelist implementation, both the spectral encoder and LSTM decoder never see any test structures. We use the ranking methodology from MSNovelist, wherein beam search (with a width of 100) and subsequently computed log-likelihoods are used for ranking. Similarly, Spec2Mol (Litsa et al., 2023) was also retrained on the NPLIB1 and MassSpecGym datasets for fair evaluation, with only one spectral channel instead of four used for training, to alleviate restrictions on collision energy or adduct. The same ranking for candidate molecules as used for DiffMS is applied.

We also introduce a new baseline method, MIST + Neuraldecipher, that replaces the diffusion decoder in DiffMS with Neuraldecipher. Neuraldecipher encodes a molecule into a CDDD representation (Winter et al., 2019), and uses a pretrained LSTM decoder to reconstruct the SMILES string. Similar to DiffMS, we pretrain the MIST encoder on spectrum-to-fingerprint predictions, and we pretrain Neuraldecipher on fingerprint-to-molecule generation. Since MIST + Neuraldecipher uses the same pretraining-finetuning approach as DiffMS, this new baseline additionally serves as an empirical justification for our graph diffusion decoder over an LSTM-based approach.

Finally, we include a comparison to MADGEN (Wang et al., 2025). The MADGEN`{}_{\text{Oracle}}` entry in Wang et al. (2025) feeds in the ground-truth scaffold which does not fall within the setting of complete de novo generation, and is thus not included in our evaluation. Because MADGEN uses RDKFingerprints for evaluation, as opposed to the traditional Morgan fingerprint, we exclude their Tanimoto similarities.

### 4.3 Results

As seen in Table 1, DiffMS outperforms baseline methods on both datasets, including more than doubling the accuracy on MassSpecGym compared to the next best method, MADGEN. While there are several baseline methods that achieve non-zero prediction accuracy on NPLIB1, only MADGEN and DiffMS generate any correct structures on MassSpecGym. NPLIB1 is inherently a less challenging dataset than MassSpecGym; given the lack of a scaffold-based split, the CANOPUS test set contains many molecules that are nearly identical (Tanimoto similarity `>` 0.85) to molecules in the train set (Bushuiev et al., 2024). This also explains the competitive performance of MIST + Neuraldecipher and MIST + MSNovelist, which both benefit from their ability to pretrain on these highly similar structures and learn to generate realistic structures as SMILES strings; the MSNovelist generation even more so given its formula-aware decoder. In contrast, MassSpecGym ensures that no molecules in the test set have an MCES `<` 10 compared to any training molecule. As such, MassSpecGym evaluation represents a more challenging and more realistic out of distribution de novo generation setting, which illustrates the robust performance of DiffMS across all evaluation metrics. Examples of DiffMS-generated sampled are shown in Figure 4 and Appendix E. In Appendix B, we show that even in cases where DiffMS does not recover the correct structure, it is consistently able to generate “close match“ structures that are still useful to domain experts.

*[Figure 4: Ground truth molecules (left column) and DiffMS predictions (right columns) on test samples from the MassSpecGym dataset (Bushuiev et al., 2024). Tanimoto similarity and MCES metrics listed for each top-`k` prediction. From top to bottom, the spectra IDs are MassSpecGymID0205184, MassSpecGymID0052933, MassSpecGymID0382596, and MassSpecGymID0152454. The top two rows show cases where DiffMS successfully reconstructs the true molecule in the top-1 prediction. In the bottom two rows, DiffMS does not reconstruct the correct molecule. Additional examples can be found in Appendix E.]*

### 4.4 Pretraining Ablations

To highlight the performance gains from pretraining the DiffMS encoder and decoder, we provide several ablations. Note that comparisons in Table 1 to MIST + Neuraldecipher and MIST + MSNovelist already serve as empirical justification for DiffMS’ discrete graph decoder.

Table 2: DiffMS performance on NPLIB1 with and without pretraining the MIST encoder on the spectrum-to-fingerprint task. The best performing model for each metric is **bold**.

| Pretrain? | Accuracy `\uparrow` | MCES `\downarrow` | Tanimoto `\uparrow` |
|---|---|---|---|
| Top-1 |  |  |  |
| ✗ | 4.36% | 12.34 | 0.31 |
| ✓ | **8.34%** | **11.95** | **0.35** |
| Top-10 |  |  |  |
| ✗ | 11.46% | 9.31 | 0.44 |
| ✓ | **15.44%** | **9.23** | **0.47** |

Table 3: DiffMS de novo structural elucidation performance on NPLIB1 (Dührkop et al., 2021b) and MassSpecGym (Bushuiev et al., 2024) datasets using MIST-CF annotated formulae and ground truth formulae. The best performing model for each metric is **bold**.

|  | Top-1 |  |  | Top-10 |  |  |
|---|---|---|---|---|---|---|
| Formulae | Accuracy `\uparrow` | MCES `\downarrow` | Tanimoto `\uparrow` | Accuracy `\uparrow` | MCES `\downarrow` | Tanimoto `\uparrow` |
|  | NPLIB1 |  |  |  |  |  |
| MIST-CF Formulae | 7.03% | **11.81** | **0.36** | 14.98% | 9.39 | **0.48** |
| True Formulae | **8.34%** | 11.95 | 0.35 | **15.44%** | **9.23** | 0.47 |
|  | MassSpecGym |  |  |  |  |  |
| MIST-CF Formulae | 1.86% | **17.83** | 0.27 | 4.10% | **13.71** | **0.40** |
| True Formulae | **2.30%** | 18.45 | **0.28** | **4.25%** | 14.73 | 0.39 |

**Encoder Pretraining Ablation.** We train DiffMS without pretraining the MIST encoder on the spectra-to-fingerprint task. As demonstrated in Table 2, encoder pretraining provides significant performance gains on the NPLIB1 dataset, nearly doubling the top-1 accuracy. Additionally, we see that even without pretraining the encoder, DiffMS generates realistic, plausible structures as indicated by the MCES and Tanimoto metrics. Nonetheless, the encoder pretraining improves the ability of the decoder to condition the diffusion on the spectra and obtain an exact match.

*[Figure 5: NPLIB1 top-`k` accuracy for DiffMS pretrained on increasingly large fingerprint-to-molecule datasets. Additional metrics available in Table 5 in the Appendix.]*

**Decoder Pretraining Ablation.** We train DiffMS with increasing decoder pretraining dataset size, starting from 0 molecules (i.e., no pretraining) up to the full pretraining dataset of 2.8M molecules. As shown in Fig. 5, any amount of decoder pretraining offers a significant increase in performance. Additionally, we observe good performance scaling with increasing pretraining dataset size. Since fingerprint-to-molecule datasets are essentially infinite in size, this provides an avenue to continue scaling DiffMS’ performance by building even larger and more chemically comprehensive pretraining datasets.

Additional results and figures for encoder and decoder pretraining ablations can be found in Appendix C.

### 4.5 Formula Inference Ablation

In many real-world elucidation settings, chemists may know the true chemical formula of the target compound a priori or be able to determine the true formula using auxiliary methods. However, chemical formulae can also be predicted from the spectrum with high accuracy by out-of-the-box formula annotation tools (Goldman et al., 2023c; Xing et al., 2023; Böcker & Dührkop, 2016). In this section, we broaden the structural elucidation challenge and investigate the ability of DiffMS to rely on MIST-CF (Goldman et al., 2023c) formula predictions to test its performance in settings where the true chemical formula is unknown.

For each spectrum, we predict the top 5 most likely formulae using MIST-CF. We then generate candidate structures for each of the predicted formulae. To have a fair comparison, we still generate 100 total molecules, split across the 5 predicted formulae. As shown in Table 3, DiffMS still has strong performance even when relying on formula annotation tools to supply the formula. While the elucidation accuracy is slightly lower, the MCES and Tanimoto metrics are actually better in some cases using the MIST-CF predicted formulae. Intuitively, sampling molecules with different formulae gives us higher diversity and thus a better chance of getting a “close” structure.

## 5 Conclusion

In this work, we propose DiffMS, a conditional molecule generative model with formula constraints for structural elucidation from mass spectra. We develop a pretraining-finetuning framework for separate spectra encoder and graph diffusion decoders that makes use of extensive fingerprint-molecule datasets and ensures the spectrum encoder learns to extract physically meaningful representations from mass spectra. We show that DiffMS achieves state-of-the-art results across common de novo generation benchmarks, and provide several ablations to demonstrate the effectiveness of our contributions and the potential to further improve performance by scaling pretraining.

## Acknowledgments

This work was partly sponsored by DSO National Laboratories in Singapore (to C.W.C.), the MIT Summer Research Program (MSRP), National Science Foundation under grant IIS-2243850 (to S.J.), and ARPA-H under grant 1AY1AX000053 (to S.J.).

## Impact Statement

The advancement of computational tools for structure elucidation will aid in the identification of unknown molecules, including metabolites as biomarkers for diagnostic applications or improving understanding of biology. There are many potential beneficial societal consequences of our work and very few potential negative ones, none of which warrant elaboration here.

Table 4: Additional evaluation of molecule validity, and percentage above domain-expert-defined Tanimoto thresholds on NPLIB1 (Dührkop et al., 2021b) and MassSpecGym (Bushuiev et al., 2024) de novo generation datasets. The best performing model for each metric is **bold** and the second best is underlined. Definitions of meaningful match (Tanimoto similarity `\geq 0.4`) and close match (Tanimoto similarity `\geq 0.675`) are taken from Butler et al. (2023).

|  | Overall | Top-1 |  | Top-10 |  |
|---|---|---|---|---|---|
| Model | % Valid `\uparrow` | % Meaningful match `\uparrow` | % Close match `\uparrow` | % Meaningful match `\uparrow` | % Close match `\uparrow` |
|  |  | NPLIB1 |  |  |  |
| Spec2Mol | 66.5% | 0.00% | 0.00% | 0.00% | 0.00% |
| MIST + Neuraldecipher | 91.11% | 29.30% | 7.33% | 41.39% | 12.82% |
| MIST + MSNovelist | 98.60% | **32.90%** | 11.78% | 44.79% | 19.02% |
| DiffMS | **100.0%** | 27.40% | **12.83%** | **46.45%** | **22.04%** |
|  |  | MassSpecGym |  |  |  |
| Spec2Mol | 68.5% | 0.0% | 0.0% | 0.0% | 0.0% |
| MIST + Neuraldecipher | 81.78% | 0.29% | 0.01% | 0.39% | 0.09% |
| MIST + MSNovelist | 98.58% | 0.66% | 0.00% | 1.92% | 0.00% |
| DiffMS | **100.0%** | **12.41%** | **3.78%** | **32.47%** | **6.73%** |

## Appendix A Experimental Details

For node features `\mathbf{X}`, we use a one-hot encoding of atom types, `\mathbf{X}\in\mathbb{R}^{n\times d}`, where `d` is the number of different atom types in the dataset.

For pretraining the decoder, we use 2048-bit Morgan fingerprints with radius 2 for the structural conditioning `\mathbf{y}\in\mathbb{R}^{2048}`. We use the same training objective as the end-to-end finetuning, i.e., minimizing the cross-entropy loss between the denoised adjacency matrix `\mathbf{\hat{A}}` and the true adjacency matrix, `\mathbf{\hat{A}}`. We build a decoder pretraining datset consisting of 2.8M fingerprint-molecule pairs sampled from DSSTox (CCTE, 2019), HMDB (Wishart et al., 2021), COCONUT (Sorokina et al., 2021), and MOSES (Polykovskiy et al., 2020) datasets. We pretrain the decoder for 100 epochs using the AdamW optimizer (Loshchilov & Hutter, 2017) and a cosine annealing learning rate scheduler (Loshchilov & Hutter, 2019).

We pretrain the encoder on the same dataset used for finetuning (i.e. NPLIB1, MassSpecGym), which are orders of magnitude smaller than the decoder pretraining dataset. For encoder pretraining, we use the multi-objective loss settings of Goldman et al. (2023b). We pretrain the encoder for 100 epochs using the RAdam optimizer (Liu et al., 2020).

We finetune the end-to-end model using cross-entropy loss and no auxiliary training objectives, i.e. only the denoising diffusion objective. We use the AdamW optimizer with cosine annealing learning rate schedule for finetuning. We finetune DiffMS for 50 epochs on NPLIB1 and 15 epochs on MassSpecGym.

DiffMS is a relatively lightweight model, and all experiments were run on NVIDIA 2080ti GPUs with 12 GB of memory. On these GPUs, finetuning DiffMS takes 1.45 minutes per epoch on CANOPUS and 46 minutes per epoch on MassSpecGym. It takes 4 minutes on average to generate 100 samples from DiffMS.

## Appendix B Additional Results

As an addendum to the evaluations in Table 1, we provide some additional metrics to further contextualize DiffMS performance. Firstly, we evaluate the percentage of model samples that correspond to valid molecules. Additionally, we adopt the domain-expert thresholds put forth by MS2Mol (Butler et al., 2023), where we evaluate whether candidate molecules were a “meaningful” match in structural similarity, having a Tanimoto similarity of 0.4 or greater; or a “close match” in structural similarity, having a Tanimoto similarity of 0.675 or greater. We omit MADGEN and the baseline methods from Bushuiev et al. (2024) as they do not report these metrics.

As shown in Table 4, 100% of DiffMS samples are valid molecules. This is directly enforced because of our graph-based representation. In contrast, SMILES strings generated by baseline methods may not correspond to a valid structure. We find that DiffMS consistently achieves higher meaningful and close match rates than baseline methods. Impressively, DiffMS achieves over 32 times more meaningful matches in the top-10 predictions than the next best baseline on MassSpecGym. These results show that while generating exact matches continues to be a challenging task for de novo structural elucidation, DiffMS is able to generate meaningful structural matches at a high rate.

*[Figure 6: Annotation accuracy (left) and Tanimoto similarity (right) on the NPLIB1 dataset for DiffMS pretrained on increasingly large pretraining datasets.]*

Table 5: DiffMS performance on NPLIB1 for DiffMS pretrained on increasingly large fingerprint-to-molecule datasets. The best performing model for each metric is **bold** and second best is underlined.

| # Pretraining Structures | Top-1 Accuracy `\uparrow` | Top-1 MCES `\downarrow` | Top-1 Tanimoto `\uparrow` | Top-10 Accuracy `\uparrow` | Top-10 MCES `\downarrow` | Top-10 Tanimoto `\uparrow` |
|---|---|---|---|---|---|---|
| 0 | 2.22% | 15.37 | 0.22 | 4.86% | 12.06 | 0.34 |
| 0.2M | 3.61% | 13.22 | 0.28 | 10.71% | 9.85 | 0.41 |
| 0.8M | 5.60% | 13.02 | 0.30 | 12.70% | 9.86 | 0.44 |
| 1.2M | 7.22% | **11.63** | 0.33 | 14.69% | **9.23** | 0.43 |
| 2.8M | **8.34%** | 11.95 | **0.35** | **15.44%** | **9.23** | **0.47** |

## Appendix C Ablations

### C.1 Additional Pretraining Ablation Results

In this section, we provide additional results for the ablation studies in Sec. 4.4. Table 5 and Fig. 7 demonstrate DiffMS’ performance scaling with respect to increasingly large decoder pretraining datasets, and Fig 6 shows the impact of pretraining the spectra encoder.

*[Figure 7: Annotation accuracy (left) and Tanimoto similarity (right) on the NPLIB1 dataset for DiffMS with and without encoder pretraining.]*

### C.2 Prior Distribution Ablations

In this section we provide an additional ablation study to justify the choice of the marginal prior distribution. Specifically, we compare with two alternative prior distributions: the “empty” distribution, consisting of no bonds, and the “fully connected” distribution, consisting of all single bonds. As shown in Table 6, the marginal distribution performs best, though the empty distribution is not far behind. Intuitively, the empty distribution is close to the marginal distribution as molecular graphs are typically very sparse. These results support our intuitions that having a prior distribution that is closer to the data distribution results in better performance.

Table 6: DiffMS performance on NPLIB1 with different prior distributions. The best performing model for each metric is **bold** and second best is underlined.

| Prior Distribution | Top-1 Accuracy `\uparrow` | Top-1 MCES `\downarrow` | Top-1 Tanimoto `\uparrow` | Top-10 Accuracy `\uparrow` | Top-10 MCES `\downarrow` | Top-10 Tanimoto `\uparrow` |
|---|---|---|---|---|---|---|
| Fully Connected | 3.36% | 12.67 | 0.28 | 7.60% | 9.56 | 0.4 |
| Empty | 6.60% | **11.55** | 0.34 | 14.94% | **9.07** | **0.47** |
| Marginal | **8.34%** | 11.95 | **0.35** | **15.44%** | 9.23 | **0.47** |

## Appendix D Formulae Annotation Study

In this section, we provide additional experiments using MIST-CF (Goldman et al., 2023b) and BUDDY (Xing et al., 2023) for formula annotation on the NPLIB1 and MassSpecGym datasets. Specifically, we use BUDDY and MIST-CF to predict the top-5 most likely formulae for each spectra in the test sets and measure the accuracy of these formula annotations.

As shown in Table 7, MIST-CF and BUDDY both achieve good performance on NPLIB1, where MIST-CF achieves over 90% top-5 accuracy. However, both methods struggle on MassSpecGym, underscoring the difficulty of this dataset. It is important to note that neither NPLIB1 nor MassSpecGym include MS1 data, such as precursor m/z, which can aid in deriving accurate formula annotations. As such, these formula annotation accuracies are likely lower than what could be achieved in end-to-end elucidation workflows.

Table 7: Formula annotation accuracy for MIST-CF (Goldman et al., 2023c) and BUDDY(Xing et al., 2023) on the NPLIB1 (Böcker & Dührkop, 2016) and MassSpecGym (Bushuiev et al., 2024) datasets. The best performing method for each metric is **bold**.

| Model | NPLIB1 Top-1 Acc. | NPLIB1 Top-5 Acc. | MassSpecGym Top-1 Acc. | MassSpecGym Top-5 Acc. |
|---|---|---|---|---|
| BUDDY | 78% | 83% | **59%** | **71%** |
| MIST-CF | **84%** | **92%** | 48% | 69% |

## Appendix E DiffMS Generated Molecules

### E.1 NPLIB1 Molecules

*[Figure 8: Positive (correct) test samples from the NPLIB1 dataset (Dührkop et al., 2021b). Ground truth molecules (left column) and DiffMS predictions (right columns).]*

*[Figure 9: Negative (failure) test samples from the NPLIB1 dataset (Dührkop et al., 2021b). Ground truth molecules (left column) and DiffMS predictions (right columns).]*

### E.2 MassSpecGym Molecules

*[Figure 10: Positive (correct) test samples from the MassSpecGym dataset (Bushuiev et al., 2024). Ground truth molecules (left column) and DiffMS predictions (right columns).]*

*[Figure 11: Negative (failure) test samples from the MassSpecGym dataset (Bushuiev et al., 2024). Ground truth molecules (left column) and DiffMS predictions (right columns).]*

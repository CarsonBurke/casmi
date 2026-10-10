# GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem

Source: https://arxiv.org/html/2606.29161v2 (fetched 2026-10-09; converted from HTML, references and boilerplate dropped; math kept as source TeX or linearized MathML)

###### Abstract

Predicting tandem mass spectra (MS/MS) from molecular structures represents a central task in analytical chemistry with direct relevance to clinical metabolomics, systems biology, and adjacent disciplines. In this work, we revisit the problem through the lens of object detection on molecular graphs. Molecular fragmentation, a central step in MS/MS prediction, can be approximated as detecting a set of subgraphs (i.e., fragments) and their associated spectral contributions. Existing fragment-based models follow a two-stage paradigm—first generating candidate fragments and then scoring them—analogous to two-stage R-CNNs in computer vision. Towards higher accuracy and faster inference, we introduce GLACIER, a single-stage transformer-based fragment detection neural network for molecular graphs. This unified formulation eliminates the need for candidate enumeration, enabling scalable and globally consistent modeling of molecular fragmentation. GLACIER is faster and more accurate than existing state-of-the-art by a significant margin, achieving 70.0% and 69.7% Top-1 retrieval accuracy with and without contrastive finetuning on the MassSpecGym dataset (from the previous SOTA of 64.0%) and 52.5% and 38.5% respectively on the NIST’20 dataset (from 33.2%). Furthermore, GLACIER provides nearly 8-fold inference speedup over our prior two-stage model. Code is available at https://github.com/coleygroup/ms-pred.

## 1 Introduction

Tandem mass spectra (MS/MS) are measured at scale in chemistry and biology campaigns to help elucidate the structures of unknown molecules. MS/MS prediction aims to model the fragmentation of molecules, where a given molecular graph yields a set of fragment ions with associated intensities. An accurate MS/MS predictor can generate pseudo-standard spectra for candidate molecules, accelerating chemical and biomedical discoveries as demonstrated in case studies including [Qiang et al. [19] and [Wang et al. [29]. Existing approaches typically formulate this task as formula or fragment enumeration, relying on domain-specific heuristics [1, 22] or multi-stage model architectures [9, 10, 16, 36]. While effective, these formulations obscure a vital design perspective: MS/MS prediction can be viewed as an object detection problem by drawing analogy between visual objects and molecular graphs.

Specifically, MS/MS prediction can be formulated as taking a molecular graph as input, proposing a set of subgraphs (i.e., fragments) and predicting their properties (i.e., intensities). Since we can calculate the mass of each fragment and we have the predicted intensities, such a framework predicts mass spectrum as a set of $(\texttt{mass},\texttt{intensity})$ pairs. This framework closely parallels object detection in computer vision—subgraph detection is the graph-based version of bounding-box detection, and the intensity regressor is analogous to the classifier head in computer vision. We also want to note that chemical rearrangement may occur in reality, and that a set of subgraphs does not fully reflect the physics of collision-induced dissociation [26], but it can be viewed as a reasonable approximation, empirically, in the context of spectral prediction.

Such a perspective suggests that the methodological evolution of object detection offers a useful lens for rethinking MS/MS prediction. Early object detection approaches were dominated by two-stage pipelines, such as R-CNNs [7, 8, 21, 11], which first predict region proposals and then classify and refine them by a separate neural network. Analogously, current state-of-the-art MS/MS predictors [28, 29, 36, 9] first propose candidate fragments using fragmentation simulators, and then use a separate model to score these candidates by predicting intensities. While effective, such approaches inherit key limitations of two-stage designs, including low inference throughput, complex training pipelines, and, specifically for MS/MS prediction, heuristic-based fragmentation.

In computer vision, these limitations motivated a shift towards one-stage architectures. One-stage detectors improved efficiency by predicting both bounding boxes and classification labels in a single pass, with further benefits brought by stabilized training [20, 14]. More recently, transformer-based models such as DETR [4] reformulated detection as a set prediction problem, eliminating the need for heuristic components like anchor boxes and non-maximum suppression. These models enable unified one-stage training while capturing global dependencies through attention mechanisms.

> Figure 1: Overview of GLACIER as a one-stage MS/MS predicton neural network.

Inspired by this progression, we envision that MS/MS prediction should undergo a similar paradigm shift. Instead of decomposing the problem into separate stages of candidate generation and scoring, we propose to directly model molecular fragmentation as a set prediction problem. As shown in Figure 1, we present Graph Learning of Atomic Component Instances via End-to-end Recognition (GLACIER), a transformer-based architecture that jointly proposes plausible subgraphs and predicts their intensities in the mass spectrum without relying on hand-crafted intermediate steps.

Developing such an one-stage graph detection model also presents unique challenges, including predicting multiple breakpoints to generate complex fragments, enabling efficient subgraph feature pooling to maximize parameter efficiency, and mitigating the limitation of heuristic-based fragmentation. To address these challenges, we propose a principled one-stage formulation of MS/MS prediction that unifies fragment generation and intensity prediction with a transformer. This design generates fragments with various depths in a single forward pass, improves computational efficiency, and enables globally consistent modeling of molecular fragmentation.

**Our contributions are summarized as follows:**

**1)** We incorporate a differentiable breakpoint predictor into GLACIER that supports multiple breakings. In contrast, existing single-stage MS/MS predictors only allow single-atom/bond fragmentation [18], resulting in limited coverage. Our approach matches the flexibility of two-stage models such as ICEBERG [29] while retaining a one-stage formulation. This is achieved with multi-head predictors coupled with a differentiable constraint projection layer [31] that enables control over the number of broken atoms, and a separate branch to predict the cardinality. Inspired by DETR [4], we utilize a query-based transformer to handle parallel prediction of multiple fragmentations; in training, the predicted breaking sites are mapped to the closest labeled patterns using the Hungarian algorithm.

**2)** In GLACIER, we utilize a shared Graphormer backbone [34] and introduce an efficient subgraph pooling strategy that aggregates features of selected atoms directly from the global representation. This approach, referred to as dynamic embedding in prior work [30], avoids redundant message passing over individual fragments, leading to improved inference speed and parameter efficiency. More broadly, while single-stage MS/MS prediction can benefit from a shared feature backbone, extracting subgraph-level features remains non-trivial. Naively applying message passing to each fragment in a one-stage model would undermine its theoretical efficiency, motivating our design.

**3)** In GLACIER, we propose a training strategy that uses fragment supervision with heuristic labels while progressively transitioning to an end-to-end objective. Specifically, we initialize the model with fragmentation labels generated by the MAGMa heuristic [22] and apply teacher forcing to learn spectral intensities, then gradually replace this signal with an end-to-end intensity objective. This design is motivated by a key challenge in MS/MS prediction: unlike visual object detection ground-truth fragment annotations are virtually always unavailable [26]. As a result, naive end-to-end training from scratch can be unstable. Our approach balances training stability with the goal of learning an accurate intensity predictor that remains robust to imperfect fragment assignments.

**4)** Extensive experiments on standard benchmarks demonstrate GLACIER’s significant improvement in speed and accuracy. On the NIST’20 [17] dataset, compared to existing state-of-the-art, GLACIER improves top-1 retrieval accuracy from 33.5% to 52.5% on a random split and from 31.6% to 46.0% on a scaffold split. On the MassSpecGym dataset [3], GLACIER improves top-1 retrieval accuracy from 64.0% to 70.0% (mass challenge) and from 44.4% to 49.9% (formula challenge). The single-stage design also benefits efficiency, achieving a $\approx$ 8-fold speedup over a two-stage baseline [29].

## 2 Related Work

**Tandem Mass Spectra Prediction**. Machine learning-based MS/MS prediction has enabled *in silico* spectra generation directly from molecular structure. Several methods rely on kernel models and probabilistic fragmentation trees [1, 27, 23], while others leverage deep learning to capture complex fragmentation patterns [33, 35]. Current best-performing approaches are dominated by two-stage, fragment-centric methods, such as ICEBERG [10, 29], FraGNNet [36], and MARASON [28], as well as a flow-based model, MolSpecFlow [32], aiming to better capture the generative nature of spectra. However, key limitations remain: the dominant two-stage pipeline introduces substantial computational overhead. While FIORA [18] can perform one-step prediction with explicit fragmentation, it only supports single-step breakage and hence results in limited spectral peak coverage. These challenges motivate us to develop more efficient, single-stage models that better integrate fragmentation structure with downstream objectives.

**Object Detection in Computer Vision**. Object detection aims at predicting bounding boxes and classes for visual objects. Early object detection models were two-stage, such as R-CNNs [7, 8, 21, 11], which rely on region proposal networks followed by per-region classification and refinement, introducing architectural complexity and hand-designed components. One-stage detectors like YOLO [20] and SSD [14] improve efficiency, but still depend on heuristics such as anchor boxes and post-processing. More recently, DETR [4] reformulates detection as a set prediction problem using transformers, eliminating these components via bipartite matching and object queries. DETR-style models have been primarily developed for images and point clouds [15], while their extension to discrete graph-structured data remains underexplored. Unlike images, graphs lack a canonical spatial structure and exhibit irregular connectivity, making object definition ambiguous. In this work, we extend the DETR paradigm to molecular graphs by treating subgraph partitions as detection targets, enabling single-stage prediction of overlapping molecular fragments without predefined rules.

## 3 The GLACIER Model

This section discusses three building blocks of GLACIER, as shown in Figure 2, and the training loss.

> Figure 2: GLACIER architecture. Given a molecule as input, we first encode its structure using Graphormer to obtain contextualized graph and atom embeddings (Section 3.1). These embeddings are then used by the fragment subgraph detector to predict breakpoints and generate candidate fragment substructures (Section 3.2). Finally, the spectral intensity predictor extracts subgraphs using Graphormer embeddings and predicts peak intensities for each predicted fragment (Section 3.3).

### 3.1 Graphormer Feature Backbone

We adapt Graphormer [34] to encode molecules. Given a molecular graph, we represent each atom and bond as a feature fingerprint vector (see Appendix A for details). We then project these features, along with instrumental parameters such as adduct type (one-hot encoded) and collision energy (positional encoded), into node embeddings and edge-level attention biases via linear layers.

We process the resulting representations through multiple Graphormer layers together with a learned graph-level token. This produces node-level embeddings $\mathbf{N}\in\mathbb{R}^{n_{\mathrm{atom}}\times D}$ for $n_{\mathrm{atom}}$ nodes and a graph-level embedding $\mathbf{G}\in\mathbb{R}^{1\times D}$ , where $D$ is the feature dimension. We subsequently use these embeddings with downstream modules for fragment generation and intensity prediction.

### 3.2 Fragment Subgraph Detector

**Graph Detection**. The largest technical challenge of GLACIER is how to design a single-pass fragment detector with minimal additional enumerations to avoid significant inference burden on CPU. We formulate fragment prediction as an object detection problem on graphs, where each “object” corresponds to a fragment subgraph of the molecular graph. To achieve this, we adapt the transformer-based object detection framework, DETR [4], to the graph domain. Following [Carion et al. [4], we initialize a set of learnable query tokens $\mathbf{T}\in\mathbb{R}^{n_{\mathrm{query}}\times D}$ . “Object queries” were proposed in DETR to provide a fixed number of anchors for predicted objects. In GLACIER, queries are used to predict atom-breaking patterns. $n_{\mathrm{query}}$ is the number of queries. $\mathbf{T}$ is initialized using the orthogonal initialization scheme [24]. These query tokens cross-attend the concatenated node embeddings $\mathbf{N}$ and the graph-level embedding $\mathbf{G}$ , and $[\cdot\;\|\;\cdot]$ means tensor concatenation along the feature dimension:

$\displaystyle\bar{\mathbf{T}}=\mathrm{TransformerDecoder}(\mathbf{T},[\mathbf{G}\;\|\;\mathbf{N}]).$ (1)

$\bar{\mathbf{T}}$ is then used to compute a query-node affinity matrix $\mathbf{S}\in\mathbb{R}^{n_{\mathrm{query}}\times n_{\mathrm{atom}}}$ , where $n_{\mathrm{atom}}$ is the number of heavy atoms and ${S}_{ij}=\bar{\mathbf{T}}_{i}\cdot\mathbf{N}_{j}$ measures the relevance between query $i$ and node $j$ .

**Breakpoint Prediction**. We convert the affinity matrix $\mathbf{S}$ into binary masks representing fragment subgraphs. However, directly predicting node-level masks is challenging in the mass spectrum setting, because even a single-atom difference in the mask will result in completely different mass values, and existing mass spectrum similarity metrics [12] will treat that as unmatched. Instead, GLACIER predicts fragments by predicting the boundaries of the subgraphs, i.e., the breaking sites that induce the subgraphs.

Given an adjacency matrix $\mathbf{A}\in\{0,1\}^{n_{\mathrm{atom}}\times n_{\mathrm{atom}}}$ and a binary subgraph mask $\mathbf{m}\in\{0,1\}^{n_{\mathrm{atom}}}$ , we define the ground-truth boundary (breakpoint) mask $\mathbf{b}^{gt}\in\{0,1\}^{n_{\mathrm{atom}}}$ as:

$\displaystyle\mathbf{b}^{gt}=(\mathbf{A}\mathbf{m})\odot(\mathbf{1}-\mathbf{m}),$ (2)

where $\odot$ denotes element-wise multiplication. This formulation identifies nodes that are adjacent to the subgraph but not contained within it, analogous to the bounding box of an object in images.

With the observation that fragmentation events involve only a small number of bond breaks and to constrain the model dimension, we assume that the number of breakpoints is bounded by a hyperparameter $k$ (set to $k=3$ in our experiments). Given fragment subgraphs generated from the MAGMa heuristic [22], we use Eq. (2) to derive corresponding breakpoint patterns for supervision.

To predict breakpoint patterns, we project each affinity vector $\mathbf{S}_{i}\in\mathbb{R}^{n_{\mathrm{atom}}}$ into a set of cardinality-constrained vectors using the LinSATNet layer [31]:

$\displaystyle\mathbf{C}_{i}=\big[\mathrm{LinSATNet}(\mathbf{S}_{i},0,\tau),\mathrm{LinSATNet}(\mathbf{S}_{i},1,\tau),\dots,\mathrm{LinSATNet}(\mathbf{S}_{i},k,\tau)\big]\in\mathbb{R}^{(k+1)\times n_{\mathrm{atom}}},$

where $\mathbf{C}_{i,k^{\prime}}=\mathrm{LinSATNet}(\mathbf{S}_{i},k^{\prime},\tau)$ is a differentiable top- $k^{\prime}$ projection layer that enforces the cardinality by optimal transport, so that $\mathbf{C}_{i,k^{\prime}}$ satisfies $\mathbf{1}\cdot\mathbf{C}_{i,k^{\prime}}=k^{\prime}$ , and $\mathbf{C}_{i,k^{\prime}}\in[0,1]^{n_{\mathrm{atom}}}$ . Its closeness to binary $\{0,1\}$ is controlled by the temperature $\tau$ . Therefore, each row of $\mathbf{C}_{i}$ is a soft top- $k^{\prime}$ activation of $\mathbf{S}_{i}$ . The first row denotes the entire molecule and is always all 0s, corresponding to a cardinality of zero.

At the same time, for each $i$ , we predict which cardinality to use, i.e., which row of $\mathbf{C}_{i}$ to select:

$\displaystyle\mathbf{\Gamma}=\mathrm{Softmax}(\mathrm{MLP}(\bar{\mathbf{T}}))\in\mathbb{R}^{n_{\mathrm{query}}\times(k+1)},$ (3)

where each entry in $\mathbf{\Gamma}$ represents the probability that a particular query corresponds to a breakpoint pattern with a particular cardinality between $0$ and $k$ .

**Set Prediction Loss for Breakpoint Detection**. Following the DETR framework [4], our model produces a fixed-size set of $n_{\mathrm{query}}$ predictions, where $n_{\mathrm{query}}$ is chosen to be larger than the typical number of breakpoint patterns in a molecular graph. In training, it is treated as a permutation-invariant set prediction problem via bipartite matching.

We define the pairwise loss $\hat{\mathcal{L}}_{\text{breakpoint}}^{ij}$ between query $i$ and ground-truth breakpoint pattern $j$ as:

$\displaystyle\hat{\mathcal{L}}_{\text{breakpoint}}^{ij}=\mathrm{CrossEntropy}\!\left(\frac{\mathbf{C}_{i,k_{j}^{gt}}}{\sum\mathbf{C}_{i,k_{j}^{gt}}},\;\frac{\mathbf{b}_{j}^{gt}}{k_{j}^{gt}}\right)+\mathrm{CrossEntropy}\!\left(\mathbf{\Gamma}_{i},\;\mathrm{OHE}(k_{j}^{gt})\right),$ (4)

where $k_{j}^{gt}$ denotes the ground-truth cardinality of pattern $j$ , $\mathrm{OHE}(k_{j}^{gt})$ is the one-hot encoding of $k_{j}^{gt}$ , and $\mathbf{C}_{i,k_{j}^{gt}}\in\mathbb{R}^{n_{\mathrm{atom}}}$ is the predicted node distribution conditioned on cardinality $k_{j}^{gt}$ . The first term measures the alignment between predicted and ground-truth breakpoints, while the second term supervises the predicted cardinality.

The remaining question is how to map each query $i$ to the ground-truth pattern $j$ while keeping the permutation invariance. We compute an optimal bipartite matching between the predicted and ground-truth patterns using the Hungarian algorithm, and optimize the model based on the resulting matched pairs. Specifically, we find permutation $\pi(\cdot)$ that minimizes the per-layer auxiliary loss,

$\displaystyle\hat{\mathcal{L}}_{\mathrm{fragment}}=\min_{\pi}\sum_{i=1}^{n_{\mathrm{query}}}\hat{\mathcal{L}}_{\text{breakpoint}}^{i\pi(i)},$ (5)

where $\hat{\mathcal{L}}_{\text{breakpoint}}^{i\pi(i)}$ is the pairwise matching cost between query $i$ and ground-truth pattern with index $\pi(i)$ . Following DETR [4], we further incorporate auxiliary decoding losses at the output of each transformer decoder layer to promote faster convergence and improved prediction accuracy. The final loss objective, $\mathcal{L}_{\mathrm{fragment}}$ , is defined as a weighted sum of these auxiliary losses across all decoder layers, with decaying weights by a factor of $0.9$ with decreasing depth.

**Breakpoint Inference**. At inference time, each query produces a breakpoint pattern by first selecting its predicted cardinality, $\hat{k}_{i}=\arg\max\mathbf{\Gamma}_{i}.$ Conditioned on this cardinality, we extract the corresponding node scores $\mathbf{C}_{i,\hat{k}_{i}}\in\mathbb{R}^{n_{\mathrm{atom}}}$ and construct the predicted breakpoint mask $\hat{\mathbf{b}}_{i}\in\{0,1\}^{n_{\mathrm{atom}}}$ by selecting the top- $\hat{k}_{i}$ nodes:

$\displaystyle\hat{\mathbf{b}}_{i}=\mathrm{LinSATNet}(\mathbf{C}_{i,\hat{k}_{i}},\hat{k}_{i},0).$ (6)

Given breakpoints, fragments are further constructed as connected components after removing all predicted breakpoints. The details of GPU-friendly fragment construction during inference can be found in Appendix B.

### 3.3 Spectral Intensity Predictor

Existing two-stage models [29, 36] compute embeddings for each fragment subgraph independently, leading to significant computational overhead due to redundant message passing over overlapping regions of the molecular graph. To address this inefficiency and fully leverage the expressive power of the Graphormer encoder, we propose an intensity predictor with an efficient strategy for subgraph pooling. Prior work in graph edit distance learning [30] shows that one can simply pool node embeddings to build subgraph features instead of rerunning message passing on every subgraph. This strategy, known as dynamic embedding, inspire the design of the intensity model.

Given a set of fragment masks $\mathcal{F}$ (where $|\mathcal{F}|=n_{\mathrm{frag}}$ ) a molecular graph, and the learned graph-level token $\mathbf{G}$ , we construct fragment-level embeddings $\mathbf{H}$ using chemically relevant features (see Appendix C for details), where each $\mathbf{H}_{i}$ corresponds to a fragment ${F}_{i}\in\mathcal{F}$ .

We then refine these embeddings using a transformer decoder that performs masked attention over the full set of node embeddings $\mathbf{N}$ :

$\displaystyle\bar{\mathbf{H}}=\mathrm{TransformerDecoder}(\mathbf{H},\mathbf{N},\mathcal{F}),$ (7)

where $\mathbf{N}$ serves as the memory and $\mathcal{F}$ defines binary attention masks that restrict each fragment to attend only to its corresponding nodes. To further capture interactions between fragments, we apply a transformer encoder over the fragments:

$\displaystyle\hat{\mathbf{H}}=\mathrm{TransformerEncoder}(\bar{\mathbf{H}}).$ (8)

Finally, fragment intensities are predicted by passing the refined embeddings $\hat{\mathbf{H}}$ through an MLP that maps each fragment embedding to a 26 dimensional vector that represents 13 hydrogen shift states (losing or obtaining up to 6 hydrogen atoms) and both charge retention fragmentation (CRF) and charge migration fragmentation (CMF). This setup is modified from [29] with details in Appendix D.

### 3.4 Training Objective

The overall training objective consists of three components: the breakpoint prediction loss (discussed in Section 3.2), a spectral distance loss, and an auxiliary ground-truth fragment spectral loss. We define the spectral distance loss as

$\displaystyle\mathcal{L}_{\mathrm{inten}}=\mathcal{D}(s^{gt},\hat{s}),$ (9)

where $\mathcal{D}$ denotes the spectral cosine distance, $s^{gt}$ is the ground-truth spectrum, and $\hat{s}$ is the predicted spectrum. All spectral vectors are discretized into m/z bins with a width of 0.1 Dalton or 0.01 Dalton depending on the dataset specification.

To further stabilize training, we introduce an auxiliary loss $\hat{\mathcal{L}}_{\mathrm{inten}}$ with the same formulation as $\mathcal{L}_{\mathrm{inten}}$ , but computed by feeding heuristically-labeled fragment patterns into the Intensity Predictor, similar to teacher forcing. This auxiliary objective helps stabilize the learning of the Intensity Predictor, particularly during the early stages of training. We validate its importance in Table 5.

The full training objective is defined as

$\displaystyle\mathcal{L}_{\mathrm{train}}=w_{\mathrm{magma}}\cdot\left(w_{\mathrm{inten}}\cdot\hat{\mathcal{L}}_{\mathrm{inten}}+w_{\mathrm{frag}}\cdot\mathcal{L}_{\mathrm{fragment}}\right)+(1-w_{\mathrm{magma}})\cdot w_{\mathrm{inten}}\cdot\mathcal{L}_{\mathrm{inten}},$ (10)

where $w_{\mathrm{inten}}$ and $w_{\mathrm{frag}}$ are fixed weighting hyperparameters, and $w_{\mathrm{magma}}$ starts from 1 for $n_{\mathrm{magma}}$ steps and and exponentially decays by a fixed rate $\lambda_{\mathrm{magma}}$ after each $n_{\mathrm{decay}}$ steps, where $n_{\mathrm{magma}}$ , $n_{\mathrm{decay}}$ , and $\lambda_{\mathrm{decay}}$ are the hyperparameters that control the number of warmup steps, the number of decay steps, and the decay rate, respectively. This design initializes fragment prediction using MAGMa heuristic [22] and stabilizes training in the early phase, while gradually shifting focus toward the real spectral prediction objective as training progresses.

Finally, we adopt a separate contrastive finetuning step following ICEBERG [29] to further distinguish isomers, improving the downstream retrieval accuracy. We provide the details of contrastive finetuning in Appendix E.

## 4 Experiments

We evaluate GLACIER on established benchmarks for computational mass spectrometry, including NIST’20 [17] and MassSpecGym [3]. We focus on two tasks: molecular retrieval and spectrum prediction (forward prediction). The experiments are designed to answer the following research questions: (1) *Does GLACIER improve the performance of mass spectrum prediction compared to two-stage fragment-prediction models and other state-of-the-art models?* (2) *How accurate is GLACIER on an authentic assessment of identifying unknown compounds to support its application in real-world chemical and biological campaigns?* (3) *Does GLACIER generate reasonable fragmentation patterns that align with the chemical intuition?* (4) *Does GLACIER accelerate the inference pipeline with its single-stage integration?* All experiments are conducted on a workstation with AMD 3995WX CPU, 4 $\times$ NVIDIA A5000 GPU, and 512GB RAM. We conduct experiments and answer these research questions quantitatively and qualitatively.

### 4.1 Datasets and Evaluation Metrics

**NIST’20**. We train our models on the NIST’20 [17] dataset with 530,640 high-energy collision-induced dissociation (HCD) spectra and 25,541 unique molecular structures. We evaluate on two different splits: (1) a random split that partitions data by InChI key and (2) a Murcko scaffold [2] split that clusters different molecular scaffolds and requires more generalization to out-of-distribution scaffolds. We include all peer methods reported in [Wang et al. [29] for benchmarking purposes.

**MassSpecGym**. We adopt the official MassSpecGym data split, which contains 231,104 tandem mass spectra (MS/MS) spanning 31,602 unique molecules. Importantly, this benchmark uses a Maximum Common Edge Subgraph (MCES)-based splitting strategy. The MCES protocol enforces substantial structural dissimilarity between training and testing molecules (edit distance $\geq 10$ ). As a result, it provides a more stringent evaluation of a model’s ability to generalize to previously unseen chemical space, rather than relying on memorization of known structural patterns.

**Evaluation Metrics**. We evaluate GLACIER’s capability in spectral simulation using top- $k$ retrieval accuracy, cosine similarity, and Jensen-Shannon similarity (interchangeable with spectral entropy similarity [12]). Binned spectral vectors are used with 0.1 resolution on the NIST’20 dataset and 0.01 resolution on the MassSpecGym dataset to align with prior work on both benchmarks.

### 4.2 Results and Discussions

#### 4.2.1 Spectral Prediction Similarity and Visualization

We evaluate the prediction power of GLACIER by comparing the spectral similarity between the predicted spectrum and the experimental spectrum on the MassSpecGym and the NIST’20 datasets. As shown in Figure 3 (left), on MassSpecGym, GLACIER demonstrates better spectral similarity to ICEBERG. In Figure 3 (right), GLACIER outperforms all baselines on the NIST’20 dataset. Error bars are reported on three random seeds. Comparison with more baselines that only supports positive adduct types and the [M+H]^+ adduct type along with the peak coverage statistics is reported in Appendix G, where GLACIER still outperforms all prior methods. To evaluate MS/MS predictions qualitatively, we report a visualization of predicted spectra in Figure 4 in the Appendix.

> Figure 3: **Left**: Cosine and entropy similarity between experimental spectra and predictions on the MassSpecGym [3] dataset. **Right**: Cosine similarity between experimental spectra and predictions on the NIST’20 [17] dataset with all adduct types. This plot does not include MolSpecFlow because it uses a different bin width. CF: contrastive finetuning.

#### 4.2.2 Molecular Retrieval

We evaluate the real-world applicability of MS/MS simulators and summarize the evaluation results in Table 1 and Table 2. GLACIER outperforms all baselines on MassSpecGym retrieval tasks, including the mass challenge and the formula bonus challenge, and the NIST’20 retrieval benchmark on both scaffold split and random split. We want to note that on MassSpecGym, the mass challenge is practically easier compared to the formula challenge, despite the name suggesting the opposite, because the number of candidates is always capped at 256 and the mass challenge introduces more easily distinguishable candidates that have different formulae. Results of retrieval accuracy of positive adduct types and [M+H]^+ adducts on NIST’20 are included in Appendix H to compare with baselines that support fewer adducts, where GLACIER still outperforms prior methods.

> Table 1: Retrieval accuracy (mean with 99.9% confidence intervals upon bootstrapping, 20,000 resamples) on the MassSpecGym dataset [3]. GLACIER surpasses all baselines in retrieval accuracy. Note that MolSpecFlow [32] does not have an open-source implementation and only reports on the mass challenge. It also uses a different bin width (0.1 Dalton) instead of the bin width adopted by MassSpecGym (0.01 Dalton); the comparison has to be made with extra care.

| Model | Recall @ 1 | Recall @ 5 | Recall @ 20 |
|---|---|---|---|
| Mass Challenge: Sample up to 256 candidates with the same mass | | | |
| NEIMS (FFN) [33] | 8.44 (7.56-9.34) | 21.43 (20.10-22.79) | 38.57 (36.99-40.23) |
| NEIMS (GNN) [37] | 3.95 (3.37-4.62) | 11.92 (10.87-13.00) | 26.27 (24.83-27.82) |
| FraGNNet [36] | 46.64 (44.98-48.26) | 72.56 (71.18-74.00) | 83.58 (82.34-84.75) |
| MolSpecFlow [32] | 55.32 (52.97-56.87) | 79.98 (79.01-81.32) | 89.54 (88.32-90.76) |
| ICEBERG 2.0 [29] | 63.95 (62.39-65.58) | 83.83 (82.56-84.99) | 92.56 (91.61-93.41) |
| **GLACIER (ours, w/o CF)** | 69.69 (68.16-71.21) | 86.58 (85.41-87.69) | 93.34 (92.42-94.14) |
| **GLACIER (ours, w/ CF)** | **69.95 (68.36-71.50)** | **86.47 (85.30-87.56)** | **93.52 (92.62-94.31)** |
| Formula Challenge: Sample up to 256 candidates with the same chemical formula | | | |
| NEIMS (FFN) [33] | 7.62 (6.77-8.54) | 22.70 (21.32-24.12) | 44.12 (42.51-45.75) |
| NEIMS (GNN) [37] | 3.63 (3.05-4.29) | 13.55 (12.46-14.68) | 33.77 (32.26-35.37) |
| FraGNNet [36] | 31.93 (30.40-33.50) | 63.20 (61.64-64.76) | 82.70 (81.45-83.93) |
| MARASON [28] | 34.03 (32.86-35.20) | 64.04 (62.77-65.19) | 85.39 (84.48-86.24) |
| ICEBERG 2.0 [29] | 44.35 (42.75-46.02) | 73.57 (72.06-75.02) | 89.45 (88.44-90.43) |
| **GLACIER (ours, w/o CF)** | 48.49 (46.88-50.15) | 76.56 (75.19-78.01) | 90.60 (89.62-91.57) |
| **GLACIER (ours, w/ CF)** | **49.88 (48.25-51.49)** | **78.13 (76.78-79.47)** | **90.75 (89.75-91.70)** |

> Table 2: Retrieval accuracy (mean $\pm$ 95% confidence interval on 3 random restarts) on NIST’20 [17] dataset on all adduct types. GLACIER surpasses all baselines in terms of retrieval accuracy. Results of all baselines are taken from [Wang et al. [29].

| Accuracy @ Top- $k$ | 1 | 2 | 3 | 4 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| Random (InChI Key) Split | | | | | | | |
| GrAFF-MS [16] | 0.165_$\pm$ 0.003 | 0.305_$\pm$ 0.003 | 0.406_$\pm$ 0.004 | 0.479_$\pm$ 0.005 | 0.535_$\pm$ 0.001 | 0.653_$\pm$ 0.004 | 0.708_$\pm$ 0.007 |
| MassFormer [35] | 0.212_$\pm$ 0.004 | 0.360_$\pm$ 0.005 | 0.465_$\pm$ 0.005 | 0.538_$\pm$ 0.004 | 0.595_$\pm$ 0.006 | 0.715_$\pm$ 0.003 | 0.765_$\pm$ 0.003 |
| ICEBERG 2.0 [29] | 0.335_$\pm$ 0.000 | 0.549_$\pm$ 0.009 | 0.662_$\pm$ 0.004 | 0.733_$\pm$ 0.005 | 0.777_$\pm$ 0.004 | 0.858_$\pm$ 0.008 | 0.889_$\pm$ 0.005 |
| **GLACIER (ours, w/o CF)** | 0.390_$\pm$ 0.007 | 0.573_$\pm$ 0.003 | 0.680_$\pm$ 0.007 | 0.741_$\pm$ 0.007 | 0.785_$\pm$ 0.003 | 0.861_$\pm$ 0.003 | 0.892_$\pm$ 0.004 |
| **GLACIER (ours, w/ CF)** | **0.525_$\pm$ 0.008** | **0.686_$\pm$ 0.006** | **0.774_$\pm$ 0.002** | **0.822_$\pm$ 0.002** | **0.857_$\pm$ 0.003** | **0.909_$\pm$ 0.005** | **0.925_$\pm$ 0.004** |
| Murcko Scaffold Split | | | | | | | |
| GrAFF-MS [16] | 0.140_$\pm$ 0.004 | 0.268_$\pm$ 0.005 | 0.364_$\pm$ 0.007 | 0.442_$\pm$ 0.005 | 0.506_$\pm$ 0.003 | 0.634_$\pm$ 0.003 | 0.698_$\pm$ 0.001 |
| MassFormer [35] | 0.179_$\pm$ 0.007 | 0.319_$\pm$ 0.004 | 0.420_$\pm$ 0.003 | 0.497_$\pm$ 0.002 | 0.559_$\pm$ 0.003 | 0.694_$\pm$ 0.005 | 0.757_$\pm$ 0.006 |
| ICEBERG 2.0 [29] | 0.316_$\pm$ 0.007 | 0.524_$\pm$ 0.003 | 0.648_$\pm$ 0.005 | 0.720_$\pm$ 0.004 | 0.775_$\pm$ 0.005 | 0.866_$\pm$ 0.004 | 0.899_$\pm$ 0.008 |
| **GLACIER (ours, w/o CF)** | 0.384_$\pm$ 0.002 | 0.576_$\pm$ 0.007 | 0.692_$\pm$ 0.007 | 0.761_$\pm$ 0.003 | 0.809_$\pm$ 0.007 | **0.885_$\pm$ 0.003** | **0.912_$\pm$ 0.003** |
| **GLACIER (ours, w/ CF)** | **0.460_$\pm$ 0.004** | **0.636_$\pm$ 0.004** | **0.731_$\pm$ 0.009** | **0.788_$\pm$ 0.010** | **0.826_$\pm$ 0.009** | **0.885_$\pm$ 0.007** | 0.907_$\pm$ 0.007 |

#### 4.2.3 Analysis of Breakpoint Prediction

One open question is whether a single-stage model can predict reasonable fragments as well as two-stage models. We visualize a predicted breakpoint pattern in Figure 5 in the Appendix. The model captures several chemically plausible breakpoint patterns, although some predicted breakpoints are not chemically reasonable. Importantly, these implausible fragments are subsequently suppressed by the spectral prediction module during intensity prediction. Table 18 also demonstrates a comprehensive coverage of peaks quantitatively. These results suggest that our architecture effectively mirrors the object detection paradigm, in which an initial set of coarse predictions is generated and then refined by downstream modules to produce the final output.

#### 4.2.4 Inference Speed

We evaluate the inference speed of GLACIER against the state-of-the-art two-stage model,

> Table 3: Inference speed comparison.

| Model | ms/spec | spec/s/GPU |
|---|---|---|
| ICEBERG 2.0 [29] | 10.8 | 46.4 |
| **GLACIER** | **1.3** | **368.7** |
| Speedup | 7.95 $\times$ | |

ICEBERG 2.0 [29]. Specifically, we measure the average time required to complete spectral prediction for the molecular retrieval task on the scaffold split of the NIST’20 dataset (requiring prediction of 2,707,082 spectra in total, including all decoy structures), averaged over three random seeds for both models. We use 2 $\times$ NVIDIA A5000 GPUs and the results are summarized in Table 3. GLACIER achieves a nearly 8-fold speedup compared to ICEBERG, highlighting its efficiency. This improvement is primarily attributed to our one-step, fully GPU-based fragment inference, which eliminates the need for CPU-intensive multi-step fragment enumeration. Speed comparison to MolSpecFlow [32] is not possible because it is not open-sourced, and its paper does not report any speed statistics.

> Table 4: Ablation study of contrastive finetuning (CF) and its impact on Top-1 retrieval accuracy and spectral similarity. All metrics are reported in the same way with CI as in Table 1 and Table 2.

| | MassSpecGym (99.9% CI) | | | | NIST’20 ( $\pm$ 95% CI) | | | |
|---|---|---|---|---|---|---|---|---|
| Model | Mass Top-1 | Formula Top-1 | Cos. Sim. | J-S Sim. | Rand. Top-1 | Scaff. Top-1 | Rand. Cos. | Scaff. Cos. |
| ICEBERG 2.0 (w/ CF) | 63.95_(62.39–65.58) | 44.35_(42.75–46.02) | 0.47_(0.46–0.48) | 0.41_(0.41–0.42) | 0.335_$\pm$ 0.000 | 0.316_$\pm$ 0.007 | 0.773_$\pm$ 0.002 | 0.733_$\pm$ 0.000 |
| GLACIER (w/o CF) | 69.69_(68.16–71.21) | 48.49_(46.88–50.15) | **0.58_(0.57–0.59)** | **0.50_(0.49–0.51)** | 0.390_$\pm$ 0.007 | 0.384_$\pm$ 0.002 | **0.821_$\pm$ 0.001** | **0.785_$\pm$ 0.002** |
| GLACIER (w/ CF) | **69.95_(68.36–71.50)** | **49.88_(48.25–51.49)** | **0.58_(0.57–0.59)** | 0.48_(0.48–0.49) | **0.525_$\pm$ 0.008** | **0.460_$\pm$ 0.004** | 0.802_$\pm$ 0.002 | 0.756_$\pm$ 0.010 |

#### 4.2.5 Ablation Studies

**MAGMa supervision weight decaying**. We study the impact of MAGMa heuristic and weight decaying in the loss function Eq. (10). Table 5 reports experiment results on the NIST’20 dataset

> Table 5: MAGMa supervision ablation.

| $\lambda_{\mathrm{decay}}$ | $w_{\mathrm{magma}}$ | Test Loss |
|---|---|---|
| 0 | always $=0$ | Not Converged |
| **0.9** | decays from 1 | **0.177** |
| 1 | always $=1$ | 0.243 |

under a random split with seed=1. If we rely on the intensity objective alone (first row), the model does not converge at all. If we always utilize MAGMa supervision and enforce teacher forcing (last row), the model converges but performs worse compared to the balanced weight-decaying strategy (second row). We let the model initialize for 2,500 steps before starting to decay $w_{\mathrm{magma}}$ . Our explanation is that MAGMa-derived signals are particularly important during the early stages of training. As training progresses, the intensity decoder becomes capable of predicting low intensities for false positive fragments, allowing the model to rely more heavily on the full spectral prediction objective, the second term of Eq. (10).

**Alternative breakpoint prediction and end-to-end training objective**. We test an alternative fragment prediction strategy that directly predicts the atom-level subgraph mask, $\mathbf{m}$ by adapting GraphDETR [6] instead of predicting breakpoints as described in Section 3.2. We discover that the performance is suboptimal compared with our breakpoint prediction approach, suggesting that direct fragment prediction is not a trivial task. We also implemented an end-to-end model with spectral similarity loss as the only objective and the model fails to converge. We summarize the results in Table 6. Our boundary-based prediction approach enforces subgraph connectivity and relaxes the precision needed to generate meaningful fragment candidates, ultimately leading to more stable training and improved downstream performance.

> Table 6: Fragment Prediction ablation.

| Prediction strategy | Test Loss |
|---|---|
| end-to-end | not converge |
| GraphDETR | 0.477 |
| Breakpoint | 0.418 |

**Contrastive finetuning**. Contrastive finetuning of spectral prediction to improve retrieval performance was introduced by ICEBERG 2.0 [29], which samples negative structures from PubChem and by random mutation, and separates them from the positive structure. The technical details are discussed in Appendix E. As shown in Table 4, we find contrastive finetuning is still an important technique for GLACIER, where it introduces a slight negative impact on spectral accuracy but significant improvement to retrieval accuracy. The base version of GLACIER without contrastive finetuning already outperforms ICEBERG. This technique seems to benefit more for in-distribution data, as the improvement observed is the most significant on NIST’20 random split and the least significant on MassSpecGym. There are several hyperparameters for contrastive finetuning. We further show that GLACIER works better with “harsher” contrastive conditions compared to that used by ICEBERG, as shown in Table 11, 12, 13, and 14 in the Appendix. However, the harsher the contrastive condition, the lower the spectral similarity and peak coverage are, as summarized in Table 16. This can be reasoned as the tradeoff between spectral similarity and distinguishability. As the CF condition gets harsher, the model will mitigate the impact of non-essential noise peaks from the spectra, resulting in lower spectral similarity and higher distinguishability. We acknowledge that depending on the method of sampling decoys, CF could present a risk of pathological shortcut-learning [13], though that is not empirically the case in this work (Table 15; Appendix E).

**Bin width**. We study the effect of bin width resolution during training and evaluation on the MassSpecGym dataset. As shown in Appendix F, we find that having higher bin-width resolution improves retrieval performance of GLACIER on both the formula challenge and the mass challenge. This demonstrates the effectiveness of the fragment-based prediction approach in high-resolution spectral prediction task due to its capability of predicting exact m/z ratios using fragment mass.

**Alternative graph encoder** We study the influence of different graph encoder backbones on the prediction power of GLACIER on the MassSpecGym dataset. We tested 3 graph encoder variants: Graphormer, NeuralWalker [5] (which is used in GraphDETR), and vanilla GNN.

> Table 7: Graph encoder ablation.

| Graph Encoder | Test Loss |
|---|---|
| GNN | 0.433 |
| NeuralWalker | 0.423 |
| Graphormer | 0.418 |

As shown in Table 8, choosing Graphormer as the graph encoder backbone results in the best test loss, supporting our choice of adopting it as the default graph encoder backbone used in GLACIER. **Alternative fragment encoding initialization.** In order to make sure that GLACIER does not heavily rely on predefined heuristic and learn useful representation, we added ablations using two alternatives: (1) Transformer-decoder pooling without descriptors and (2) Transformer-decoder pooling without graph tokens, with results summarized in Table 8. The results show that removing external descriptors does not negatively affect performance. This demonstrates GLACIER ’s ability to learn effective atom-level and graph-level representation without relying on external descriptors.

> Table 8: Fragment token ablation.

| Initialization method | Test Loss |
|---|---|
| graph token | 0.411 |
| graph token+descriptor | 0.418 |
| descriptor | 0.421 |

## 5 Discussion and Outlook

In this paper, we establish the conceptual connection between MS/MS prediction in molecular machine learning and object detection in computer vision. We design GLACIER, a transformer-based single-stage MS/MS prediction model that supports multiple bond-breaking events and accurate intensity prediction. GLACIER establishes new state-of-the-art performance with better retrieval accuracy in downstream applications and a significant boost in inference throughput. We envision that the development of GLACIER will open up a new space of model design for single-stage MS/MS prediction networks and raise attention from the broader machine learning community, whereby faster and more accurate models will shed light on the long-lasting challenge of structural elucidation, enabling critical science areas including clinical metabolomics, precise medicine, and drug discovery.

**Limitations and future work**. As the first model for one-stage multi-breakpoint MS/MS predictions, GLACIER poses several limitations to be addressed in future work. First, though being one-stage, GLACIER is not a fully end-to-end model. The fragment generation step truncates the gradient, and we use MAGMa heuristic to supervise fragment generation. An end-to-end trainable one-stage model in future work might further improve the performance. Second, GLACIER does not handle complex rearrangements that involve changes in the heavy atom connectivity. Future work could focus on bond forming and breaking as the fragment generation step.

**Broader impact**. Tools developed in this paper for structural elucidation have broad potential for positive societal impact across chemical and biomedical sciences, with minimal foreseeable risk.

## Technical Appendices and Supplementary Materials

## Appendix A Graphormer Node and Edge Features

To construct more expressive node and edge representations for the molecular graph, we incorporate chemically informative features derived from RDKit and use heavy atom scaffold as the graph. Because our model shares embeddings across multiple subgraph fragments from the same molecule, we can compute these features once at the molecule level and reuse them across fragments. In contrast, prior work [29] generates separate embeddings for each fragment, which prevents efficient integration of such global, RDKit-derived features. We summarize the resulting atom and edge features in Table 9 and Table 10.

> Table 9: Node feature construction for each atom. Here $C=\texttt{MAX\_ABS\_FORMAL\_CHARGE}$ .

| **Feature Name** | **Description** | **Dimension** |
|---|---|---|
| Atom Type (One-hot) | One-hot over VALID_ATOM_NUM | $\|\texttt{VALID\_ATOM\_NUM}\|$ |
| Atom Type (Other) | Indicator for atoms not in valid set | $1$ |
| Degree (One-hot) | One-hot over $0\ldots\texttt{MAX\_COMMON\_DEGREE}$ (excl. H) | $\texttt{MAX\_COMMON\_DEGREE}+1$ |
| Degree (Overflow) | Indicator for degree $>$ max | $1$ |
| Formal Charge (One-hot) | One-hot over $[-C,\ldots,C]$ | $2C+1$ |
| Formal Charge (Overflow) | Indicator for $\|q\|>C$ | $1$ |
| Hybridization (One-hot) | One-hot over COMMON_HYBRIDIZATION | $\|\texttt{COMMON\_HYBRIDIZATION}\|$ |
| Hybridization (Other) | Indicator for unseen hybridization | $1$ |
| Aromaticity | Atom is aromatic | $1$ |
| Hydrogen Count (One-hot) | One-hot over $0\ldots\texttt{COMMON\_MAX\_HYDROGEN\_COUNTS}$ | $\texttt{COMMON\_MAX\_HYDROGEN\_COUNTS}+1$ |
| Hydrogen Count (Overflow) | Indicator for count $>$ max | $1$ |
| Ring Membership | $[\text{not in ring},\text{in ring}]$ | $2$ |
| Ring Size (Multi-hot) | For each size in COMMON_RING_SIZES: $[\text{in},\text{not in}]$ | $2\times\|\texttt{COMMON\_RING\_SIZES}\|$ |
| Fused Ring | $[\text{not fused},\text{fused}]$ | $2$ |
| Chirality (One-hot) | One-hot over COMMON_CHIRALITY | $\|\texttt{COMMON\_CHIRALITY}\|$ |
| Element Group Embedding | Element group representation (optional) | ELEMENT_GROUP_DIM |
| Gasteiger Charge | Continuous partial charge | $1$ |

> Table 10: Edge (bond) feature construction. Fused rings are defined as bonds belonging to $\geq 2$ rings.

| **Feature Name** | **Description** | **Dimension** |
|---|---|---|
| Bond Type (One-hot) | One-hot over COMMON_BOND_TYPES | $\|\texttt{COMMON\_BOND\_TYPES}\|$ |
| Bond Type (Other) | Indicator for unseen bond types | $1$ |
| Conjugation | $[\text{not conjugated},\text{conjugated}]$ | $2$ |
| Ring Membership | $[\text{not in ring},\text{in ring}]$ | $2$ |
| Ring Size (Multi-hot) | For each size in COMMON_RING_SIZES: $[\text{in},\text{not in}]$ | $2\times\|\texttt{COMMON\_RING\_SIZES}\|$ |
| Fused Ring | $[\text{not fused},\text{fused}]$ | $2$ |
| Stereo (One-hot) | One-hot over VALID_BOND_STEREO | $\|\texttt{VALID\_BOND\_STEREO}\|$ |
| Stereo (Other) | Indicator for unseen stereo types | $1$ |

## Appendix B Fragment Pattern Construction in Inference

Once the breakpoints are predicted, the next step is to generate the fragments. Let $\mathbf{A}\in\{0,1\}^{n_{\mathrm{atom}}\times n_{\mathrm{atom}}}$ denote the adjacency matrix of a graph and let $\mathbf{m}^{(l)}\in\{0,1\}^{n_{\mathrm{atom}}}$ denote the $l$ -th breakpoint mask for a given molecular graph.

**Reachability.** For each mask $\mathbf{m}^{(l)}$ , we construct a masked adjacency matrix:

$\displaystyle\mathbf{A}^{(l)}=\mathbf{A}\odot\big(\mathbf{m}^{(l)}(\mathbf{m}^{(l)})^{\top}\big),$ (11)

which restricts edges to those entirely within the subgraph.

We compute the reachability matrix $\mathbf{R}^{(l)}\in\{0,1\}^{n_{\mathrm{atom}}\times n_{\mathrm{atom}}}$ as the transitive closure of $\mathbf{A}^{(l)}$ :

$\displaystyle\mathbf{R}^{(l)}_{ij}=\mathbb{I}\big(\text{there exists a path from }i\text{ to }j\text{ within }\mathbf{A}^{(l)}\big).$ (12)

**Component extraction.** Each row $\mathbf{R}^{(l)}_{i}$ encodes the set of nodes reachable from node $i$ , corresponding to a connected component within the masked subgraph. We treat each row as a candidate fragment pattern: $\mathbf{p}^{(l,i)}=\mathbf{R}^{(l)}_{i}\in\{0,1\}^{n_{\mathrm{atom}}}.$ Since multiple nodes within the same connected component yield identical rows, we remove duplicate patterns to get the fragment set $\mathcal{F}$ :

$\displaystyle\mathcal{F}=\mathrm{Unique}\big(\{\mathbf{p}^{(l,i)}\}_{l,i}\big).$ (13)

We discard trivial patterns with no active nodes, and $\mathbf{p}$ is kept only if $\sum_{j}p_{j}>0$ . In the degenerate case where $|\mathcal{F}|=0$ , we insert a dummy pattern corresponding to valid nodes.

## Appendix C Fragment Embedding for Intensity Prediction

We construct fragment-level embeddings by incorporating chemically meaningful structural signals. We first generate fragment formula vectors, encoding chemical formula as a multi-hot vector for each fragment. In parallel, we compute fragment-specific statistics, including the number of hydrogens within each fragment, the maximum allowable hydrogen addition and removal (i.e., hydrogen shift, bounded by the number of broken bonds), and the number of broken bonds, which we define as edges crossing the fragment boundary. We derive these quantities using adjacency matrices and fragment membership masks. We then compare each fragment form vector with the corresponding root (molecule-level) form vector to obtain difference features. We pass both the fragment representations and their differences through a shared embedding network. Additionally, we discretize the number of broken bonds using a clamped one-hot encoding. Finally, we concatenate the expanded root token embeddings, encoded fragment features, difference encodings, and broken-bond features, and map the result through a learned projection layer to produce the final token representations. In particular, we can define the fragment embedding token $\mathbf{t}_{k}$ as follows of fragment $k$ :

$\displaystyle\mathbf{t}_{k}=\mathrm{MLP}\Big(\big[\mathbf{G}\;\|\;\psi(\mathbf{f}_{k})\;\|\;\psi(\mathbf{r}^{\text{form}}-\mathbf{f}_{k})\;\|\;\mathrm{OHE}\big(n^{\text{broken}}_{k}\big)\big]\Big),$ (14)

where $\mathbf{G}$ is the embedding of the root molecule, $\psi$ is the absolute-sine embedder for formula embedding, $\mathbf{r}^{\text{form}}$ is the formula vector of the root molecule, $\mathbf{f}_{k}$ is the formula vector of fragment $k$ , and $n^{\text{broken}}_{k}$ is the number of broken bonds required when generating fragment $k$ .

## Appendix D Intensity Prediction Head

ICEBERG predicts unnormalized intensity weights at each possible hydrogen shift alongside an attention weight to determine how heavily to weight each prediction for its specified hydrogen shift for all fragment embeddings. The attention weight is calculated by taking a softmax over all prediction indices that fall into the same intensity bin. The final binned intensity is calculated as the weighted sum over all predictions that fall within this mass bin followed by a sigmoid activation function. The final intensity is calculated as the weighted sum over all predictions that fall within this mass bin followed by a sigmoid activation function. The unbinned intensity of is reassigned back to each fragment with the predicted attention score that and the total intensity falls into a given bin.

This setting is problematic because it mixes up the assignment score before and after activation and will lead to inaccurate results if we want to adapt the predicted fragment intensity into different bin-width setting. To address this, we remove the attention weight component and predict the fragment intensity as follows:

$\displaystyle y^{(i)}_{\delta}=\sigma\left(\mathrm{MLP}_{\mathrm{inten}}(\hat{\mathbf{H}}_{i})_{\delta}\right),$ (15)

where $\sigma$ is the Sigmoid activation function, $\delta$ is the hydrogen shift count, and $y^{(i)}_{\delta}$ is the predicted unbinned intensity of the fragment with hydrogen shift $\delta$ . The binned intensity $\hat{y}_{m}$ at m/z value $m$ is calculated as the sum of all unbinned intensity predictions that fall within a given mass bin:

$\hat{y}_{m}=\sum_{i}\sum_{\delta}y^{(i)}_{\delta}\,\mathbb{I}[M(i,\delta)=m],$ (16)

where $M(i,\delta)$ is the m/z value of fragment $i$ with hydrogen shift $\delta$ . This formulation enables the model to adapt to different mass bin widths at inference time, even when trained using a fixed binning resolution.

## Appendix E Contrastive Finetuning Details

We adapt the formulation of the contrastive finetuning objective from [Wang et al. [29].Of our sampled negative structures, 50% share the same chemical formula (from PubChem) and the remaining 50% are generated by single-step graph mutations [25]. During training, GLACIER predict spectra for one positive and $k$ negative structures simultaneously, yielding the following pairwise distance matrix:

$\displaystyle\mathbf{D}\in\mathbb{R}^{(k+1)\times(k+1)},\quad\mathbf{D}_{ij}=d_{i}-d_{j},\quad i,j\in\{1,\dots,k+1\},$ (17)

where $d_{i}$ is the entropy distance between the predicted spectrum for structure $i$ and the ground-truth spectrum, and $d_{1}$ is the positive sample. We compute $\bar{\mathbf{D}}=\mathrm{Sinkhorn}(-\mathbf{D},\tau)$ and $\bar{d_{1}}\in[0,1]$ is the top-left entry of $\bar{\mathbf{D}}$ . The temperature hyperparameter $\tau$ is set to $0.5$ . We define our contrastive loss term $\mathcal{L}_{\mathrm{contr}}$ as follows:

$\displaystyle\mathcal{L}_{\mathrm{contr}}=\mathrm{ReLU}(-\log(\bar{d_{1}}+\delta)),$ (18)

where the offset hyperparameter $\delta$ prevents overfitting by discouraging further maximization when $\bar{d_{1}}$ is already large. The overall contrastive finetuning objective is defined as follows:

$\displaystyle\mathcal{L}^{\mathrm{train}}_{\mathrm{contr}}=w_{\mathrm{magma}}\cdot w_{\mathrm{frag}}\cdot\mathcal{L}_{\mathrm{fragment}}+w_{\mathrm{inten}}\cdot\mathcal{L}_{\mathrm{inten}}+w_{\mathrm{contr}}\cdot\mathcal{L}_{\mathrm{contr}},$ (19)

where $w_{\mathrm{magma}},w_{\mathrm{frag}},\mathcal{L}_{\mathrm{fragment}},w_{\mathrm{inten}},$ and $\mathcal{L}_{\mathrm{inten}}$ are described in Section 3.4. Note that we remove the magma inten loss $\hat{\mathcal{L}}_{\mathrm{inten}}$ since the intensity predictor is pretrained. Similar to the pretraining stage, we also remove the fragmentation prediction objective $\mathcal{L}_{\mathrm{fragment}}$ and the overall contrastive finetuning objective becomes

$\displaystyle\mathcal{L}^{\mathrm{val}}_{\mathrm{contr}}=w_{\mathrm{inten}}\cdot\mathcal{L}_{\mathrm{inten}}+w_{\mathrm{contr}}\cdot\mathcal{L}_{\mathrm{contr}}.$ (20)

We study the impact of the performance of contrastive finetuning hyperparameters on NIST’20 random split and scaffold split and on the MassSpecGym dataset. Results are summarized in Table 11, Table 12, Table 13, and Table 14. We find out that using a “harsher” contrastive finetuning condition (lower $\delta$ and higher $d$ ) results in significant performance boost on random split while its impact on scaffold split is relatively limited. Our explanation is that contrastive finetuning is more effective for learning on in-distribution data where the model can learn to differentiate between similar molecular structures, while having distinct structures across training and validation sets makes it difficult for the model to separate structures it has not seen before.

> Table 11: Top- $k$ accuracy comparison between three contrastive finetuning (CF) conditions on NIST’20 random split.

| | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 | Top-8 | Top-10 |
|---|---|---|---|---|---|---|---|
| GLACIER ( $\delta=0.4,d=5$ ) | **0.525_$\pm$ 0.008** | **0.686_$\pm$ 0.006** | **0.774_$\pm$ 0.002** | **0.822_$\pm$ 0.002** | **0.857_$\pm$ 0.003** | **0.909_$\pm$ 0.005** | 0.925_$\pm$ 0.004 |
| GLACIER ( $\delta=0.5,d=3$ ) | 0.498_$\pm$ 0.008 | 0.667_$\pm$ 0.010 | 0.754_$\pm$ 0.009 | 0.808_$\pm$ 0.006 | 0.845_$\pm$ 0.005 | 0.907_$\pm$ 0.008 | **0.929_$\pm$ 0.007** |
| GLACIER ( $\delta=0.6,d=3$ ) | 0.486_$\pm$ 0.007 | 0.657_$\pm$ 0.004 | 0.748_$\pm$ 0.004 | 0.802_$\pm$ 0.003 | 0.840_$\pm$ 0.004 | 0.906_$\pm$ 0.003 | **0.929_$\pm$ 0.005** |

> Table 12: Top- $k$ accuracy comparison between three contrastive finetuning (CF) conditions on NIST’20 scaffold split.

| | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 | Top-8 | Top-10 |
|---|---|---|---|---|---|---|---|
| GLACIER ( $\delta=0.4,d=5$ ) | **0.460_$\pm$ 0.004** | **0.636_$\pm$ 0.004** | 0.731_$\pm$ 0.009 | 0.788_$\pm$ 0.010 | 0.826_$\pm$ 0.009 | 0.885_$\pm$ 0.007 | 0.907_$\pm$ 0.007 |
| GLACIER ( $\delta=0.5,d=3$ ) | 0.448_$\pm$ 0.004 | 0.633_$\pm$ 0.010 | **0.736_$\pm$ 0.008** | **0.798_$\pm$ 0.010** | **0.836_$\pm$ 0.006** | 0.899_$\pm$ 0.004 | 0.923_$\pm$ 0.001 |
| GLACIER ( $\delta=0.6,d=3$ ) | 0.441_$\pm$ 0.006 | 0.625_$\pm$ 0.011 | 0.729_$\pm$ 0.012 | 0.793_$\pm$ 0.006 | 0.834_$\pm$ 0.007 | **0.901_$\pm$ 0.003** | **0.926_$\pm$ 0.004** |

> Table 13: Top- $k$ accuracy comparison between three contrastive finetuning (CF) conditions on the MassSpecGym (mass challenge).

| | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 | Top-8 | Top-10 |
|---|---|---|---|---|---|---|---|
| GLACIER ( $\delta=0.4,d=5$ ) | 0.681 | 0.784 | 0.823 | 0.847 | 0.862 | 0.890 | 0.901 |
| GLACIER ( $\delta=0.5,d=3$ ) | 0.698 | **0.792** | 0.828 | 0.850 | 0.864 | **0.895** | **0.905** |
| GLACIER ( $\delta=0.6,d=3$ ) | **0.699** | **0.792** | **0.832** | **0.853** | **0.865** | **0.895** | **0.905** |

> Table 14: Top- $k$ accuracy comparison between three contrastive finetuning (CF) conditions on the MassSpecGym (formula challenge).

| | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 | Top-8 | Top-10 |
|---|---|---|---|---|---|---|---|
| GLACIER ( $\delta=0.4,d=5$ ) | 0.490 | 0.624 | 0.692 | 0.738 | 0.770 | 0.827 | 0.849 |
| GLACIER ( $\delta=0.5,d=3$ ) | 0.490 | 0.627 | **0.700** | 0.745 | 0.775 | 0.835 | **0.855** |
| GLACIER ( $\delta=0.6,d=3$ ) | **0.499** | **0.633** | 0.699 | **0.749** | **0.781** | **0.836** | 0.853 |

Further, we do not currently believe that contrastive finetuning is a source of “data leakage”— the information provided by contrastive finetuning is that PubChem structure A should not have a spectrum that looks similar to structure B, which is in the training set. It might or might not be true in reality. As a standard approach, it does not seem to leak any information because all synthetic structures are used as negative samples in contrastive finetuning. To verify this idea, we conduct another ablation study testing whether filtering out all retrieval candidate structures in retrieval during contrastive finetuning training affects the overall performance, with results summarized in Table 15. GLACIER performs similarly with or without candidate structure filtering, suggesting that the resulting performance boost is not due to data leakage but the enhancement of model’s ability to differentiate structures. Nevertheless, we emphasize that even in the absence of any contrastive fine-tuning, GLACIER achieves state of the art retrieval accuracy for both MassSpecGym and NIST’20.

> Table 15: Top- $k$ accuracy comparison between models on random split with the same CF condition ( $\delta=0.5,d=3$ ) and random seed ( $1$ ) on the NIST’20 dataset. GLACIER performs similarly across the two conditions, suggesting that the performance boost of contrastive finetuning is not the results of data leakage arising from inclusion of exactly matching decoys.

| | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 | Top-8 | Top-10 |
|---|---|---|---|---|---|---|---|
| GLACIER (w/o decoy filtering) | **0.510** | **0.677** | **0.761** | 0.814 | **0.849** | 0.905 | 0.928 |
| GLACIER (with decoy filtering) | 0.505 | 0.674 | 0.759 | **0.815** | 0.848 | **0.912** | **0.934** |

> Table 16: Ablation studies on the effect of different CF condition on spectral similarities and coverage on the NIST’20 dataset.

| Method | **Positive+negative mode, Random split** | | |
|---|---|---|---|
| | Cosine sim. ( $\uparrow$ ) | Entropy sim. ( $\uparrow$ ) | Coverage ( $\uparrow$ ) |
| GLACIER ( $\delta=0.4,d=5$ ) | 0.802 $\pm$ 0.002 | 0.736 $\pm$ 0.004 | 0.843 $\pm$ 0.003 |
| GLACIER ( $\delta=0.5,d=3$ ) | 0.820 $\pm$ 0.002 | 0.760 $\pm$ 0.002 | 0.862 $\pm$ 0.002 |
| GLACIER ( $\delta=0.6,d=3$ ) | **0.824 $\pm$ 0.000** | **0.767 $\pm$ 0.001** | **0.868 $\pm$ 0.000** |
| Method | **Positive+negative mode, Scaffold split** | | |
| | Cosine sim. ( $\uparrow$ ) | Entropy sim. ( $\uparrow$ ) | Coverage ( $\uparrow$ ) |
| GLACIER ( $\delta=0.4,d=5$ ) | 0.756 $\pm$ 0.010 | 0.687 $\pm$ 0.009 | 0.826 $\pm$ 0.008 |
| GLACIER ( $\delta=0.5,d=3$ ) | 0.778 $\pm$ 0.002 | 0.717 $\pm$ 0.002 | 0.852 $\pm$ 0.003 |
| GLACIER ( $\delta=0.6,d=3$ ) | **0.787 $\pm$ 0.000** | **0.730 $\pm$ 0.001** | **0.862 $\pm$ 0.001** |

## Appendix F Ablation Studies on Bin Width Resolution

We conduct ablation studies on the effect of retrieval accuracy on models trained on bin width of 0.1 Dalton or 0.01 Dalton and evaluate using 0.1 Dalton and 0.01 Dalton on the MassSpecGym formula and mass challenges, and summarize the result in Table 17. GLACIER performs better when tested on bin width set to 0.01 Dalton, demonstrating the power of fragment-based approach on high-resolution spectral prediction.

> Table 17: Top 1 accuracy of GLACIER trained/tested on the MassSpecGym dataset with bin width set to 0.1 Dalton or 0.01 Dalton. Rows correspond to the training bin width and columns correspond to the testing bin width. GLACIER performs better using 0.01 Dalton as the testing bin widths.

| | Mass Challenge | | Formula Challenge | |
|---|---|---|---|---|
| Train Bin Width (Dalton) | Test Bin Width (Dalton) | | Test Bin Width (Dalton) | |
| | 0.1 | 0.01 | 0.1 | 0.01 |
| 0.1 | 0.664 | 0.685 | 0.479 | **0.490** |
| 0.01 | 0.652 | **0.697** | 0.471 | 0.485 |

## Appendix G Additional Experimental Results on NIST’20 Spectra Prediction

We provide cosine similarity, entropy similarity, and coverage of predicted spectra on NIST’20 clustered by all adduct types, positive adduct types, and [M+H]^+ adduct type in Table 18, Table 19, and Table 20. GLACIER outperforms all baseline methods, demonstrating its power on predicting accurate spectra across diverse datasets and instrumental parameters.

> Table 18: Detailed evaluation results on spectral prediction accuracy for [M+H]^+ adduct on NIST’20 dataset. $\pm$ : 95% CI. Baseline results are adapted from [Wang et al. [29].footnotetext: As reported in this work, GLACIER-predicted mass spectra are more similar to the experimental spectra than peer methods. As a general trend, entropy similarities tend to score worse compared to cosine similarities, while switching to the other metric does not affect the relative ranking of methods considered. GLACIER-predicted peaks also provide higher coverage (i.e., recall) of experiment peaks. “Coverage” denotes the recall in terms of the number of peaks annotated by the model divided by the number of experimental peaks. Results are reported with 95% CI on 3 random seeds.

| Method | **[M+H]^+, Random split** | | |
|---|---|---|---|
| | Cosine sim. ( $\uparrow$ ) | Entropy sim. ( $\uparrow$ ) | Coverage ( $\uparrow$ ) |
| CFM-ID [27] | 0.470 $\pm$ 0.000 | 0.427 $\pm$ 0.000 | 0.261 $\pm$ 0.000 |
| GrAFF-MS [16] | 0.565 $\pm$ 0.001 | 0.529 $\pm$ 0.001 | 0.740 $\pm$ 0.001 |
| MassFormer [35] | 0.632 $\pm$ 0.001 | 0.605 $\pm$ 0.000 | 0.787 $\pm$ 0.001 |
| FraGNNet [36] | 0.717 $\pm$ 0.001 | - | - |
| ICEBERG 1.0 [10] | 0.754 $\pm$ 0.002 | 0.700 $\pm$ 0.001 | 0.809 $\pm$ 0.001 |
| ICEBERG 2.0 [29] | 0.794 $\pm$ 0.002 | 0.763 $\pm$ 0.001 | 0.856 $\pm$ 0.000 |
| **GLACIER, w/o CF** | **0.838 $\pm$ 0.001** | **0.781 $\pm$ 0.001** | **0.887 $\pm$ 0.001** |
| **GLACIER, w/ CF** | 0.815 $\pm$ 0.003 | 0.752 $\pm$ 0.003 | 0.858 $\pm$ 0.004 |
| Method | **[M+H]^+, Scaffold split** | | |
| | Cosine sim. ( $\uparrow$ ) | Entropy sim. ( $\uparrow$ ) | Coverage ( $\uparrow$ ) |
| CFM-ID [27] | 0.450 $\pm$ 0.000 | 0.401 $\pm$ 0.000 | 0.228 $\pm$ 0.000 |
| GrAFF-MS [16] | 0.470 $\pm$ 0.001 | 0.448 $\pm$ 0.001 | 0.706 $\pm$ 0.001 |
| MassFormer [35] | 0.526 $\pm$ 0.002 | 0.512 $\pm$ 0.002 | 0.742 $\pm$ 0.002 |
| FraGNNet [36] | 0.654 $\pm$ 0.003 | - | - |
| ICEBERG [10] | 0.701 $\pm$ 0.001 | 0.641 $\pm$ 0.004 | 0.790 $\pm$ 0.001 |
| ICEBERG 2.0 [29] | 0.735 $\pm$ 0.000 | 0.708 $\pm$ 0.000 | 0.847 $\pm$ 0.000 |
| **GLACIER, w/o CF** | **0.788 $\pm$ 0.002** | **0.733 $\pm$ 0.001** | **0.876 $\pm$ 0.001** |
| **GLACIER, w/ CF** | 0.763 $\pm$ 0.020 | 0.697 $\pm$ 0.025 | 0.840 $\pm$ 0.022 |

> Table 19: Detailed evaluation results on spectral prediction accuracy for positive mode adducts on NIST’20 dataset. $\pm$ : 95% CI from three random seeds. Baseline results are adapted from [Wang et al. [29].

| Method | **Positive mode, Random split** | | |
|---|---|---|---|
| | Cosine sim. ( $\uparrow$ ) | Entropy sim. ( $\uparrow$ ) | Coverage ( $\uparrow$ ) |
| GrAFF-MS [16] | 0.578 $\pm$ 0.001 | 0.533 $\pm$ 0.001 | 0.724 $\pm$ 0.000 |
| MassFormer [35] | 0.640 $\pm$ 0.001 | 0.605 $\pm$ 0.000 | 0.776 $\pm$ 0.001 |
| ICEBERG 1.0 [10] | 0.727 $\pm$ 0.002 | 0.664 $\pm$ 0.000 | 0.754 $\pm$ 0.002 |
| ICEBERG 2.0 [29] | 0.782 $\pm$ 0.002 | 0.749 $\pm$ 0.001 | 0.837 $\pm$ 0.000 |
| **GLACIER, w/o CF** | **0.829 $\pm$ 0.001** | **0.769 $\pm$ 0.001** | **0.873 $\pm$ 0.001** |
| **GLACIER, w/ CF** | 0.809 $\pm$ 0.002 | 0.743 $\pm$ 0.003 | 0.847 $\pm$ 0.004 |
| Method | **Positive mode, Scaffold split** | | |
| | Cosine sim. ( $\uparrow$ ) | Entropy sim. ( $\uparrow$ ) | Coverage ( $\uparrow$ ) |
| GrAFF-MS [16] | 0.477 $\pm$ 0.001 | 0.452 $\pm$ 0.001 | 0.701 $\pm$ 0.001 |
| MassFormer [35] | 0.532 $\pm$ 0.002 | 0.515 $\pm$ 0.002 | 0.740 $\pm$ 0.001 |
| ICEBERG 1.0 [10] | 0.698 $\pm$ 0.001 | 0.633 $\pm$ 0.004 | 0.770 $\pm$ 0.001 |
| ICEBERG 2.0 [29] | 0.734 $\pm$ 0.000 | 0.707 $\pm$ 0.000 | 0.842 $\pm$ 0.000 |
| **GLACIER, w/o CF** | **0.787 $\pm$ 0.002** | **0.731 $\pm$ 0.001** | **0.872 $\pm$ 0.001** |
| **GLACIER, w/ CF** | 0.758 $\pm$ 0.010 | 0.689 $\pm$ 0.009 | 0.832 $\pm$ 0.008 |

> Table 20: Detailed evaluation results on spectral prediction accuracy for both positive and negative mode adducts on NIST’20 dataset. $\pm$ : 95% CI from three random seeds. Baseline results are adapted from [Wang et al. [29].

| Method | **Positive+negative mode, Random split** | | |
|---|---|---|---|
| | Cosine sim. ( $\uparrow$ ) | Entropy sim. ( $\uparrow$ ) | Coverage ( $\uparrow$ ) |
| GrAFF-MS [16] | 0.556 $\pm$ 0.001 | 0.512 $\pm$ 0.001 | 0.710 $\pm$ 0.000 |
| MassFormer [35] | 0.656 $\pm$ 0.001 | 0.610 $\pm$ 0.000 | 0.782 $\pm$ 0.001 |
| ICEBERG 2.0 [29] | 0.773 $\pm$ 0.002 | 0.740 $\pm$ 0.002 | 0.834 $\pm$ 0.001 |
| **GLACIER, w/o CF** | **0.821 $\pm$ 0.001** | **0.761 $\pm$ 0.001** | **0.869 $\pm$ 0.000** |
| **GLACIER, w/ CF** | 0.802 $\pm$ 0.002 | 0.736 $\pm$ 0.004 | 0.843 $\pm$ 0.003 |
| Method | **Positive+negative mode, Scaffold split** | | |
| | Cosine sim. ( $\uparrow$ ) | Entropy sim. ( $\uparrow$ ) | Coverage ( $\uparrow$ ) |
| GrAFF-MS [16] | 0.474 $\pm$ 0.001 | 0.448 $\pm$ 0.001 | 0.692 $\pm$ 0.001 |
| MassFormer [35] | 0.536 $\pm$ 0.001 | 0.516 $\pm$ 0.002 | 0.738 $\pm$ 0.002 |
| ICEBERG 2.0 [29] | 0.733 $\pm$ 0.000 | 0.706 $\pm$ 0.000 | 0.837 $\pm$ 0.000 |
| **GLACIER, w/o CF** | **0.785 $\pm$ 0.002** | **0.729 $\pm$ 0.001** | **0.867 $\pm$ 0.001** |
| **GLACIER, w/ CF** | 0.756 $\pm$ 0.010 | 0.687 $\pm$ 0.009 | 0.826 $\pm$ 0.008 |

## Appendix H Additional Experimental Results on NIST’20 Retrieval

We provide the retrieval results on the NIST’20 with candidates of the [M+H]^+ adduct type in Table 21 and of positive adduct types in Table 22. GLACIER outperforms all baseline methods, improving top-1 retrieval accuracy on the [M+H]^+ adduct type from 40.0% to 53.3% and 34.0% to 52.0% on all positive adduct types. Results of all baseline methods are adapted from [Wang et al. [29].

> Table 21: Detailed retrieval accuracy for [M+H]^+ adduct on NIST’20 dataset. $\pm$ : 95% CI. Baseline results are adapted from [Wang et al. [29].

| | **[M+H]^+, Random split** | | | | |
|---|---|---|---|---|---|
| Top- $k$ accuracy | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 |
| MetFrag [23] | 0.107 $\pm$ 0.000 | 0.193 $\pm$ 0.000 | 0.267 $\pm$ 0.000 | 0.317 $\pm$ 0.000 | 0.375 $\pm$ 0.000 |
| GrAFF-MS [16] | 0.211 $\pm$ 0.004 | 0.365 $\pm$ 0.009 | 0.472 $\pm$ 0.015 | 0.551 $\pm$ 0.013 | 0.608 $\pm$ 0.005 |
| MassFormer [35] | 0.252 $\pm$ 0.001 | 0.422 $\pm$ 0.002 | 0.539 $\pm$ 0.005 | 0.617 $\pm$ 0.007 | 0.675 $\pm$ 0.004 |
| FraGNNet [36] | 0.238 | - | 0.504 | - | 0.652 |
| ICEBERG 1.0 [10] | 0.251 $\pm$ 0.016 | 0.454 $\pm$ 0.004 | 0.576 $\pm$ 0.006 | 0.654 $\pm$ 0.004 | 0.711 $\pm$ 0.007 |
| ICEBERG 2.0 [29] | 0.400 $\pm$ 0.008 | 0.611 $\pm$ 0.013 | 0.721 $\pm$ 0.010 | 0.790 $\pm$ 0.007 | 0.829 $\pm$ 0.006 |
| **GLACIER (ours, w/ CF)** | **0.533 $\pm$ 0.009** | **0.713 $\pm$ 0.001** | **0.802 $\pm$ 0.001** | **0.846 $\pm$ 0.002** | **0.874 $\pm$ 0.005** |
| Top- $k$ accuracy | Top-6 | Top-7 | Top-8 | Top-9 | Top-10 |
| MetFrag [23] | 0.414 $\pm$ 0.000 | 0.457 $\pm$ 0.000 | 0.497 $\pm$ 0.000 | 0.537 $\pm$ 0.000 | 0.567 $\pm$ 0.000 |
| GrAFF-MS [16] | 0.655 $\pm$ 0.006 | 0.690 $\pm$ 0.004 | 0.724 $\pm$ 0.008 | 0.754 $\pm$ 0.010 | 0.776 $\pm$ 0.009 |
| MassFormer [35] | 0.724 $\pm$ 0.005 | 0.761 $\pm$ 0.008 | 0.794 $\pm$ 0.010 | 0.822 $\pm$ 0.005 | 0.843 $\pm$ 0.006 |
| FraGNNet [36] | - | - | - | - | 0.831 |
| ICEBERG 1.0 [10] | 0.753 $\pm$ 0.007 | 0.783 $\pm$ 0.005 | 0.810 $\pm$ 0.001 | 0.833 $\pm$ 0.007 | 0.850 $\pm$ 0.009 |
| ICEBERG 2.0 [29] | 0.859 $\pm$ 0.005 | 0.881 $\pm$ 0.006 | 0.900 $\pm$ 0.009 | 0.913 $\pm$ 0.008 | 0.923 $\pm$ 0.007 |
| **GLACIER (ours w/ CF)** | **0.892 $\pm$ 0.006** | **0.907 $\pm$ 0.005** | **0.917 $\pm$ 0.004** | **0.924 $\pm$ 0.005** | **0.930 $\pm$ 0.004** |
| | **[M+H]^+, Scaffold split** | | | | |
| Top- $k$ accuracy | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 |
| MetFrag [23] | 0.127 $\pm$ 0.000 | 0.225 $\pm$ 0.000 | 0.302 $\pm$ 0.000 | 0.363 $\pm$ 0.000 | 0.420 $\pm$ 0.000 |
| GrAFF-MS [16] | 0.143 $\pm$ 0.004 | 0.270 $\pm$ 0.002 | 0.368 $\pm$ 0.008 | 0.450 $\pm$ 0.006 | 0.518 $\pm$ 0.002 |
| MassFormer [35] | 0.184 $\pm$ 0.008 | 0.328 $\pm$ 0.005 | 0.431 $\pm$ 0.001 | 0.512 $\pm$ 0.005 | 0.575 $\pm$ 0.004 |
| ICEBERG 1.0 [10] | 0.229 $\pm$ 0.004 | 0.415 $\pm$ 0.006 | 0.535 $\pm$ 0.008 | 0.617 $\pm$ 0.009 | 0.675 $\pm$ 0.004 |
| ICEBERG 2.0 [29] | 0.335 $\pm$ 0.005 | 0.543 $\pm$ 0.004 | 0.669 $\pm$ 0.006 | 0.745 $\pm$ 0.002 | 0.799 $\pm$ 0.004 |
| **GLACIER (ours, w/ CF)** | **0.452 $\pm$ 0.005** | **0.637 $\pm$ 0.005** | **0.735 $\pm$ 0.010** | **0.794 $\pm$ 0.011** | **0.833 $\pm$ 0.010** |
| Top- $k$ accuracy | Top-6 | Top-7 | Top-8 | Top-9 | Top-10 |
| MetFrag [23] | 0.471 $\pm$ 0.000 | 0.510 $\pm$ 0.000 | 0.548 $\pm$ 0.000 | 0.582 $\pm$ 0.000 | 0.612 $\pm$ 0.000 |
| GrAFF-MS [16] | 0.569 $\pm$ 0.002 | 0.614 $\pm$ 0.003 | 0.650 $\pm$ 0.000 | 0.687 $\pm$ 0.002 | 0.716 $\pm$ 0.002 |
| MassFormer [35] | 0.629 $\pm$ 0.004 | 0.674 $\pm$ 0.006 | 0.712 $\pm$ 0.004 | 0.749 $\pm$ 0.004 | 0.775 $\pm$ 0.004 |
| ICEBERG 1.0 [10] | 0.721 $\pm$ 0.001 | 0.756 $\pm$ 0.003 | 0.787 $\pm$ 0.001 | 0.812 $\pm$ 0.002 | 0.834 $\pm$ 0.002 |
| ICEBERG 2.0 [29] | 0.838 $\pm$ 0.006 | 0.867 $\pm$ 0.005 | **0.890 $\pm$ 0.006** | **0.907 $\pm$ 0.009** | **0.920 $\pm$ 0.009** |
| **GLACIER (ours, w/ CF)** | **0.859 $\pm$ 0.011** | **0.875 $\pm$ 0.009** | 0.889 $\pm$ 0.008 | 0.900 $\pm$ 0.008 | 0.909 $\pm$ 0.010 |

> Table 22: Detailed retrieval accuracy for positive mode adducts on NIST’20 dataset. $\pm$ : 95% CI from three random seeds. Baseline results are adapted from [Wang et al. [29].

| | **Positive mode, Random split** | | | | |
|---|---|---|---|---|---|
| Top- $k$ accuracy | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 |
| GrAFF-MS [16] | 0.173 $\pm$ 0.004 | 0.316 $\pm$ 0.003 | 0.417 $\pm$ 0.007 | 0.490 $\pm$ 0.006 | 0.545 $\pm$ 0.000 |
| MassFormer [35] | 0.219 $\pm$ 0.002 | 0.369 $\pm$ 0.004 | 0.476 $\pm$ 0.005 | 0.551 $\pm$ 0.006 | 0.607 $\pm$ 0.005 |
| ICEBERG 1.0 [10] | 0.189 $\pm$ 0.012 | 0.375 $\pm$ 0.005 | 0.489 $\pm$ 0.007 | 0.567 $\pm$ 0.005 | 0.623 $\pm$ 0.004 |
| ICEBERG 2.0 [29] | 0.340 $\pm$ 0.004 | 0.550 $\pm$ 0.011 | 0.661 $\pm$ 0.005 | 0.735 $\pm$ 0.006 | 0.777 $\pm$ 0.006 |
| **GLACIER (ours, w/ CF)** | **0.520 $\pm$ 0.011** | **0.684 $\pm$ 0.002** | **0.774 $\pm$ 0.002** | **0.821 $\pm$ 0.002** | **0.854 $\pm$ 0.005** |
| | **Positive mode, Random split** | | | | |
| Top- $k$ accuracy | Top-6 | Top-7 | Top-8 | Top-9 | Top-10 |
| GrAFF-MS [16] | 0.591 $\pm$ 0.003 | 0.625 $\pm$ 0.002 | 0.660 $\pm$ 0.004 | 0.690 $\pm$ 0.005 | 0.714 $\pm$ 0.006 |
| MassFormer [35] | 0.654 $\pm$ 0.004 | 0.693 $\pm$ 0.004 | 0.725 $\pm$ 0.004 | 0.755 $\pm$ 0.001 | 0.775 $\pm$ 0.004 |
| ICEBERG 1.0 [10] | 0.666 $\pm$ 0.002 | 0.698 $\pm$ 0.002 | 0.725 $\pm$ 0.003 | 0.749 $\pm$ 0.003 | 0.770 $\pm$ 0.002 |
| ICEBERG 2.0 [29] | 0.810 $\pm$ 0.006 | 0.834 $\pm$ 0.008 | 0.855 $\pm$ 0.011 | 0.871 $\pm$ 0.008 | 0.885 $\pm$ 0.008 |
| **GLACIER (ours, w/ CF)** | **0.876 $\pm$ 0.005** | **0.893 $\pm$ 0.004** | **0.905 $\pm$ 0.005** | **0.915 $\pm$ 0.005** | **0.922 $\pm$ 0.005** |
| | **Positive mode, Scaffold split** | | | | |
| Top- $k$ accuracy | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 |
| GrAFF-MS [16] | 0.138 $\pm$ 0.003 | 0.262 $\pm$ 0.005 | 0.358 $\pm$ 0.008 | 0.437 $\pm$ 0.006 | 0.502 $\pm$ 0.003 |
| MassFormer [35] | 0.179 $\pm$ 0.007 | 0.319 $\pm$ 0.004 | 0.421 $\pm$ 0.003 | 0.499 $\pm$ 0.003 | 0.562 $\pm$ 0.003 |
| ICEBERG 1.0 [10] | 0.210 $\pm$ 0.004 | 0.397 $\pm$ 0.006 | 0.518 $\pm$ 0.006 | 0.599 $\pm$ 0.007 | 0.657 $\pm$ 0.002 |
| ICEBERG 2.0 [29] | 0.321 $\pm$ 0.006 | 0.525 $\pm$ 0.003 | 0.650 $\pm$ 0.007 | 0.724 $\pm$ 0.005 | 0.778 $\pm$ 0.005 |
| **GLACIER (ours, w/ CF)** | **0.451 $\pm$ 0.004** | **0.631 $\pm$ 0.004** | **0.729 $\pm$ 0.009** | **0.787 $\pm$ 0.010** | **0.825 $\pm$ 0.009** |
| Top- $k$ accuracy | Top-6 | Top-7 | Top-8 | Top-9 | Top-10 |
| GrAFF-MS [16] | 0.553 $\pm$ 0.002 | 0.598 $\pm$ 0.003 | 0.633 $\pm$ 0.001 | 0.670 $\pm$ 0.002 | 0.699 $\pm$ 0.001 |
| MassFormer [35] | 0.615 $\pm$ 0.004 | 0.660 $\pm$ 0.007 | 0.698 $\pm$ 0.006 | 0.734 $\pm$ 0.005 | 0.761 $\pm$ 0.006 |
| ICEBERG 1.0 [10] | 0.703 $\pm$ 0.001 | 0.738 $\pm$ 0.003 | 0.769 $\pm$ 0.001 | 0.794 $\pm$ 0.003 | 0.817 $\pm$ 0.003 |
| ICEBERG 2.0 [29] | 0.818 $\pm$ 0.005 | 0.848 $\pm$ 0.005 | 0.871 $\pm$ 0.004 | 0.889 $\pm$ 0.008 | 0.903 $\pm$ 0.008 |
| **GLACIER (ours, w/ CF)** | **0.852 $\pm$ 0.010** | **0.869 $\pm$ 0.008** | **0.885 $\pm$ 0.007** | **0.896 $\pm$ 0.008** | **0.907 $\pm$ 0.008** |

## Appendix I Visualization of Predicted Spectra

We sample three different molecules from the NIST’20 dataset and plot the predicted spectra with the highest and lowest collision energy in Figure 4 with model trained on the NIST’20 random split with seed set to 1, $d$ set to 3, and $\delta$ set to 0.5.

> Figure 4: Visualization of predicted spectra from three different molecules with the highest and the lowest collision energy.

## Appendix J Visualization of Predicted Break Points

We sample a molecule from the NIST’20 dataset and plot the predicted breakpoints with in Figure 4 with model trained on the NIST’20 random split with seed set to 1, $d$ set to 3, and $\delta$ set to 0.5. Predicted breakpoints are labeled in red.

> Figure 5: Visualization of predicted breakpoints.

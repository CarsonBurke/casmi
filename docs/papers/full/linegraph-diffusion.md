<!-- Source: https://arxiv.org/abs/2605.07048v1 (v1, 7 May 2026; latest version as of fetch), converted from https://arxiv.org/html/2605.07048v1 with arxiv2md.py; fetched 2026-10-09; no venue stated on arXiv; references removed. Method short name: DualLGD. Multirow table headers repaired by hand; numbers unchanged. -->

# Unlocking High-Fidelity Molecular Generation from Mass Spectra via Dual-Stream Line Graph Diffusion

*Authors:* Xujun Che (xche@charlotte.edu), Xiuxia Du (xdu4@charlotte.edu), Depeng Xu (dxu7@charlotte.edu). Department of Software and Information Systems / Department of Bioinformatics and Genomics / Center for Environmental Monitoring and Informatics Technologies for Public Health, University of North Carolina at Charlotte, Charlotte, NC 28223.

## Abstract

De novo molecular generation from tandem mass spectra is a challenging inverse problem whose core difficulty lies in the circular dependency between atom-level and bond-level reasoning: determining a bond’s type requires knowing its endpoint atoms’ chemical environment, yet an atom’s environment is in turn defined by its incident bonds. Existing graph diffusion methods process atoms and bonds within a single computation stream, where atom-bond information synchronization can only occur implicitly across layers. We argue that this single-stream paradigm, rather than the choice of any particular aggregation kernel, is a key architectural bottleneck. We propose DualLGD (Dual-stream Line Graph Diffusion), which reformulates molecular graph denoising as the alternating solution of two coupled subproblems: atom-level reasoning and bond-level reasoning, each operating in its own dedicated representation space. The line graph provides a natural mathematical construction for the bond space, in which bond angles, dihedrals, conjugation chains, and rings correspond to local topological motifs between bonds. Incidence-constrained bidirectional cross-attention synchronizes the two streams at every layer, ensuring that each atom attends only to its incident bonds and vice versa, respecting the fundamental chemical principle that an atom’s environment is determined by its bonding context. On the NPLIB1 and MassSpecGym benchmarks, DualLGD achieves top-1 accuracy of 34.37% and 23.89%, approximately `3\times` the previous state of the art. Ablation studies confirm the architecture as the primary source of improvement: DualLGD without any pre-training already surpasses the previous best fully pretrained model. Code and pretrained models are publicly available at https://github.com/du-lab-data-science/DualLGD.

## 1 Introduction

Tandem mass spectrometry (MS/MS) is a cornerstone analytical technique in metabolomics, drug discovery, and environmental chemistry, providing characteristic fragmentation patterns that encode structural information about unknown molecules [39]. However, the vast majority of experimentally acquired spectra remain unidentified, as spectral library search is fundamentally limited to previously characterized compounds [22, 11, 1, 14, 32, 38]. De novo molecular structure generation from mass spectra, the task of inferring a complete molecular graph given only a spectrum and molecular formula [7, 19, 12], offers a principled route to identifying novel molecules, yet remains an extremely challenging inverse problem [33]: a single spectrum is consistent with a combinatorially large space of candidate structures.

Recent years have witnessed rapid progress on this problem. Early approaches generate molecular structures as SMILES strings [41, 27, 20], but the sequential nature of SMILES imposes an arbitrary atom ordering that fails to reflect the permutation-invariant structure of molecular graphs. Scaffold-based methods [40, 31] decompose the problem into substructure retrieval and completion, but their coverage is bounded by the scaffold vocabulary. Graph diffusion methods have emerged as a more principled alternative: DiffMS [4] first introduced discrete graph diffusion for spectrum-conditioned molecular generation and established a fingerprint-conditioned pretraining paradigm, and MBGen [36] subsequently improved performance by incorporating many-body attention to model bond-bond interactions. However, both remain single-stream architectures in which bonds are maintained as edge attributes rather than first-class representation objects.

A fundamental challenge in molecular graph denoising is the circular dependency between atom-level reasoning and bond-level reasoning. Determining a bond’s type (single, double, triple, or aromatic) requires knowledge of its endpoint atoms’ chemical environment (hybridization, electronegativity, steric context), yet an atom’s chemical environment is in turn defined by the collection of bonds it participates in. Resolving this circular dependency demands that atom-level and bond-level inference be tightly coupled and iteratively refined. Existing graph diffusion methods, despite differing in the strength of their edge aggregation kernels, share a common structural limitation: they process atoms and bonds within a single computation stream. In DiffMS [4], bond information resides in edge attributes whose dimensionality, update rules, and computation paths are subordinate to the node-level computation. MBGen [36] enriches edge updates through many-body attention [23], yet the bonds still lack an independent representation space: each bond `(i,j)` can only interact with bonds sharing an endpoint atom, and atom-bond synchronization occurs only implicitly across layers. This is not a limitation of any specific method, but a bottleneck of the single-stream architectural paradigm itself: after the atom representations are updated at layer `l`, the bond representations still see the stale atom states from layer `l-1`, and vice versa.

In this work, we propose **DualLGD** (**Dual**-stream **L**ine **G**raph **D**iffusion), which reformulates molecular graph denoising as the alternating solution of two coupled subproblems: atom-level reasoning and bond-level reasoning, each operating in a dedicated representation space. The core idea is to promote bonds from secondary edge attributes to first-class nodes in a line graph, granting each bond its own representation vector and an independent computation path. In this bond representation space, chemically meaningful substructures such as bond angles, dihedral angles, conjugation chains, and ring systems correspond to simple topological patterns between bond nodes (edges, short paths, and cycles), and global self-attention further allows any two bonds to interact directly within a single layer regardless of whether they share an endpoint atom. At every layer, the two streams are explicitly synchronized through bidirectional cross-attention constrained by the molecular incidence matrix, ensuring that each atom attends only to its incident bonds and each bond attends only to its endpoint atoms, respecting the chemical principle that an atom’s environment is determined solely by its bonding context. We evaluate DualLGD on two established benchmarks for de novo molecular generation from mass spectra: NPLIB1 [13] and MassSpecGym [5]. DualLGD achieves top-1 accuracy of 34.37% and 23.89%, respectively, representing approximately `3\times` improvement over the previous state of the art on both benchmarks. Ablation studies reveal that DualLGD without any pre-training (25.53%) already surpasses the previous best fully pretrained result (12.20%), demonstrating that the performance leap originates from the dual-stream architectural paradigm rather than the training recipe. While developed for molecular generation, the dual-stream line graph paradigm is applicable to any graph diffusion setting where edge semantics play a decisive role.

Our contributions are as follows:

- We propose DualLGD, which reformulates molecular graph denoising as the alternating solution of atom-level and bond-level subproblems. By promoting bonds to first-class nodes in a line graph, each bond gains a dedicated representation vector and an independent computation path. Chemically meaningful substructures (bond angles, dihedrals, conjugation chains, ring systems) correspond to local topological patterns between bond nodes, and global self-attention over this bond space lets any two bonds interact directly within a single layer, providing a strong inductive bias for bond-level reasoning.

- We introduce incidence-constrained bidirectional cross-attention that synchronizes the atom and bond streams at every layer, where each atom attends only to its incident bonds and each bond attends only to its endpoint atoms. This per-layer, topology-aware synchronization overcomes the implicit, cross-layer synchronization bottleneck of single-stream architectures, directly addressing the circular dependency between atom-level and bond-level inference.

- We achieve approximately `3\times` improvement in top-1 accuracy over the previous state of the art on both NPLIB1 and MassSpecGym. Ablation studies confirm that the dual-stream architecture is the primary source of improvement, with DualLGD surpassing the previous state of the art even without any pre-training.

## 2 Related Work

#### De novo molecular generation from mass spectra.

Sequence-based methods cast spectrum-to-structure prediction as a translation task. MSNovelist [35] chains fingerprint prediction via CSI:FingerID [14] with LSTM-based SMILES [41] decoding. Spec2Mol [27] couples a CNN spectrum encoder with a pretrained SMILES decoder, while MS-BART [20] unifies spectra and SELFIES [24] in a shared tokenized space. A recurring drawback of these approaches is that string representations serialize an inherently unordered graph, making it difficult to enforce hard chemical constraints such as a fixed molecular formula. Scaffold-based methods sidestep full graph generation by first retrieving molecular substructures and then completing them: MADGEN [40] retrieves Murcko [3] scaffolds conditioned on spectral features and completes the remaining structure through a conditional diffusion process, while MSAnchor [31] grows anchor fragments guided by spectral attention. Their accuracy, however, is bounded by the coverage and quality of the scaffold vocabulary.

More recently, graph diffusion methods have gained traction. DiffMS [4] introduced discrete graph diffusion [37] for this task and proposed large-scale fingerprint-conditioned pretraining of the decoder. MBGen [36] built on this framework by incorporating many-body attention [23] to capture higher-order bond-bond interactions. A structural limitation shared by both approaches is that bonds are represented as edge attributes that lack an independent representation space: edge states are updated through edge-modulated node attention layers, and consistency between atom and bond representations is established only indirectly through successive layers. This observation motivates the dual-stream design of DualLGD.

#### Discrete graph diffusion.

Denoising diffusion probabilistic models [21], originally developed for continuous data, have been extended to discrete state-spaces through structured categorical transition matrices [2]. DiGress [37] adapts this framework to graph generation by defining a discrete diffusion process that jointly corrupts and denoises categorical node and edge attributes, using a graph transformer as the denoising network with marginal-preserving noise schedules. DiffMS [4] and MBGen [36] build upon DiGress for spectrum-conditioned molecular generation, inheriting its cosine noise schedule, marginal transition matrices, and cross-entropy training objective. DualLGD likewise inherits this diffusion framework; our contribution is orthogonal and concerns the denoising network architecture: we decouple atom-level and bond-level reasoning into two synchronized streams, rather than modifying the diffusion process itself.

#### Line graphs in molecular representation learning.

Promoting bonds to first-class objects in graph neural networks has proven valuable for molecular property prediction. DimeNet [17] pioneered directional message passing, where messages are associated with directed edges and modulated by bond angles, an operation conceptually equivalent to convolution on the line graph. GemNet [16] extended this idea to two-hop edge interactions that incorporate dihedral angles, corresponding to length-two paths in the line graph. ALIGNN [10] makes the line graph explicit, alternating edge-gated convolution on the bond graph and its line graph so that pair and angular interactions are captured in separate passes. GEM [15] follows a similar strategy, constructing a bond-angle graph (the line graph of the molecular graph) alongside the atom-bond graph for concurrent message passing. These architectures are, however, limited to discriminative settings where the molecular topology is known and fixed. In graph denoising for molecular generation, the topology itself is uncertain and must be recovered jointly with atom and bond types, giving rise to mutual dependence between the two inference subproblems that demands explicit synchronization at every denoising layer. DualLGD brings the line graph into the generative diffusion setting and addresses this coupling through incidence-constrained bidirectional cross-attention, providing layer-wise, structurally grounded communication between the atom and bond streams.

## 3 Methodology

*[Figure 1:  Overview of the DualLGD denoising network. The primal graph stream and line graph stream perform atom- and bond-level reasoning, respectively, and exchange information through incidence-constrained bidirectional cross-attention at each layer.]*

We present DualLGD, a dual-stream diffusion framework that reformulates molecular graph denoising as the alternating solution of two coupled subproblems: atom-level reasoning in a primal stream and bond-level reasoning in a dedicated line graph stream. The key idea is to promote bonds from secondary edge attributes to first-class nodes in a line graph, granting each bond its own representation vector and an independent computation path. At every layer, the two streams independently update their respective representations, then explicitly synchronize through bidirectional cross-attention constrained by the molecular incidence matrix. This per-layer, topology-aware synchronization directly addresses the circular dependency between atom-level and bond-level inference that single-stream architectures can only resolve implicitly across layers.

### 3.1 Problem Formulation

Given a tandem mass spectrum and a molecular formula, the task is to generate a molecular graph `G=(\mathbf{X},\mathbf{E})` that is consistent with them. Here `\mathbf{X}\in\{1,\dots,a\}^{N}` assigns one of `a` atom types to each of `N` heavy atoms, and `\mathbf{E}\in\{0,1,\dots,b\}^{N\times N}` is a symmetric matrix of discrete bond-type indices, where `0` denotes the absence of a bond and `1,\dots,b` correspond to single, double, triple, and aromatic bonds. In the denoising network, each discrete entry `\mathbf{E}_{ij}` is embedded from its one-hot encoding in `\{0,1\}^{b+1}`, and the model outputs logits over the same `b+1` bond categories. A global conditioning vector `\mathbf{y}\in\mathbb{R}^{d_{y}}` is produced by the spectrum encoder. Following DiffMS [4] and DiGress [37], we adopt the discrete denoising diffusion framework. A forward process gradually corrupts the molecular graph `G_{0}` over `T` timesteps via a Markov chain with categorical transition matrices under a cosine noise schedule. A denoising network `\phi_{\theta}` is trained to predict the clean graph from the noisy graph `G_{t}` and the conditioning `\mathbf{y}`. Since the atom types are determined by the known molecular formula, noise is applied only to the bond types `\mathbf{E}`, while `\mathbf{X}` remains fixed throughout diffusion. During inference, the posterior `p_{\theta}(G_{t-1}\mid G_{t})` is computed analytically to sample a discrete `G_{t-1}` from the predicted distribution.

### 3.2 DualLGD Architecture Overview

The overall framework consists of a spectrum encoder that maps the spectrum to the conditioning vector `\mathbf{y}`, the DualLGD denoising network `\phi_{\theta}`, and the diffusion sampling loop. The spectrum encoder and sampling loop follow DiffMS; our contribution is the denoising network, illustrated in Figure 1.

The core design principle is to decompose molecular graph denoising into atom-level and bond-level reasoning that alternate within each layer. DualLGD operates two coupled representation streams. The primal stream, inherited from DiffMS, maintains atom states `\mathbf{h}^{(l)}\in\mathbb{R}^{N\times d_{x}}`, edge states `\mathbf{e}^{(l)}\in\mathbb{R}^{N\times N\times d_{e}}`, and a global state `\mathbf{y}^{(l)}\in\mathbb{R}^{d_{y}}`, updated at each layer `l` via edge-modulated multi-head self-attention with `n_{h}` heads. The line graph stream, introduced in this work, promotes every potential bond to a first-class node and maintains bond states `\mathbf{z}^{(l)}\in\mathbb{R}^{M\times d_{e}}` in a dedicated representation space, where `M=\binom{N}{2}` indexes all atom pairs `(i,j)` with `i<j`. At each layer `l`, the two streams first independently update their respective representations (atom-level and bond-level reasoning), then explicitly synchronize through bidirectional cross-attention constrained by the molecular incidence structure, ensuring that atoms attend only to their incident bonds and vice versa. A global fusion step aggregates information from both streams into `\mathbf{y}^{(l)}`, which in turn modulates both streams at the next layer via FiLM conditioning. After the final layer `K`, the bond states `\mathbf{z}^{(K)}` are decoded into bond type predictions.

*[Figure 2: Line graph construction, illustrated on trans-propenylbenzene. (only heavy atoms are shown, as the molecular graph operates over heavy atoms). Left: the molecular graph `G` with aromatic (purple), double (orange), and single (blue) bonds. Center: the corresponding line graph `L(G)`, where each bond becomes an independent node and two nodes are adjacent if they share an endpoint atom. Right: four chemical relationships naturally encoded in the line graph topology: (a) an edge corresponds to a bond angle, (b) a length-2 path corresponds to a dihedral (torsion) angle, (c) a chain captures `\pi`-electron delocalization in conjugated systems, and (d) a cycle reflects ring strain.]*

### 3.3 Line Graph Stream: Bonds as First-Class Nodes

#### Line graph construction.

We construct a line graph `L(G)` in which every potential bond becomes an independent node in a dedicated representation space (Figure 2). Formally, we enumerate all `M=\binom{N}{2}` atom pairs `(i,j)` with `i<j`, each corresponding to a line graph node `u_{ij}`. Two line graph nodes `u_{ij}` and `u_{kl}` are adjacent if and only if they share an atom endpoint `\mathbf{L}_{u_{ij},u_{kl}}=\mathbf{1}\!\left[\{i,j\}\cap\{k,l\}\neq\emptyset\right]`, where `\mathbf{L}\in\{0,1\}^{M\times M}` is the line graph adjacency matrix. This construction yields topological motifs in the line graph that correspond to chemically meaningful bond-level substructures:

- **Bond-angle motif.** An edge in the line graph corresponds to a bond angle at the shared atom, whose value reflects the atom’s hybridization (e.g., `{\sim}109.5^{\circ}` for sp^3, `{\sim}120^{\circ}` for sp^2, `{\sim}180^{\circ}` for sp).

- **Dihedral motif.** A length-2 path in the line graph corresponds to a dihedral (torsion) angle, which governs molecular conformation and rotational energy barriers.

- **Conjugation motif.** A chain of adjacent line graph nodes provides the substrate on which alternating single/double bond-type patterns indicative of `\pi`-electron delocalization in conjugated and aromatic systems emerge.

- **Ring motif.** A cycle in the line graph corresponds to a ring in the molecule; short cycles in particular indicate small-ring systems whose constrained geometry influences bond-type assignment.

By promoting bonds to first-class nodes with their own representation vectors and computation path, DualLGD provides a dedicated substrate on which these motifs can be reasoned about directly, rather than being mediated through edge attributes subordinated to atom-level computation as in single-stream architectures.

#### Node initialization.

Each line graph node `u_{ij}` is initialized by fusing the corresponding edge representation with both endpoint atom representations:

`\mathbf{z}^{(0)}_{u_{ij}}=f_{\mathrm{init}}\!\left(\left[\mathbf{e}^{(0)}_{ij}\,\|\,\mathbf{h}^{(0)}_{i}\,\|\,\mathbf{h}^{(0)}_{j}\right]\right)\in\mathbb{R}^{d_{e}},` (1)

where `[\cdot\|\cdot]` denotes concatenation and `f_{\mathrm{init}}:\mathbb{R}^{d_{e}+2d_{x}}\to\mathbb{R}^{d_{e}}` is a two-layer network with GELU activation. This provides each bond with an initial representation that captures both its current (noisy) type and the chemical context of its endpoint atoms.

#### Bond-level reasoning via global self-attention.

In the line graph stream, every bond attends to every other bond via global self-attention, giving each bond a full receptive field over all other bonds in a single layer. At each layer `l`, the bond states `\mathbf{z}^{(l)}` are updated via pre-norm self-attention followed by a feedforward network, both with residual connections:

`\displaystyle\hat{\mathbf{z}}^{(l)} ; \displaystyle=\mathbf{z}^{(l)}+\mathrm{SelfAttn}\!\left(\mathrm{LN}(\mathbf{z}^{(l)})\right), ; \displaystyle\mathbf{z}^{(l+1)} ; \displaystyle=\hat{\mathbf{z}}^{(l)}+\mathrm{FFN}\!\left(\mathrm{LN}(\hat{\mathbf{z}}^{(l)})\right),` (2)

where `\mathrm{LN}` denotes layer normalization and `\mathrm{FFN}` is a two-layer feedforward network.

Since `M=\binom{N}{2}` grows quadratically with the number of atoms, the `O(M^{2})` cost of standard softmax self-attention would become prohibitive for larger molecules. We address this by replacing the softmax kernel with a FAVOR+ random-feature approximation [9], reducing the per-layer attention cost to `O(MR)` where `R\ll M` is the number of random features. A detailed empirical analysis of memory and wall-clock time savings is provided in Appendix C.

### 3.4 Incidence-Constrained Cross-Attention

Decoupling atom-level and bond-level reasoning into independent streams is only useful if the two streams can communicate: without synchronization, each stream would reason in isolation, unaware of the other’s conclusions. The cross-attention mechanism synchronizes the two streams at every layer, enabling the atom stream to query the latest bond-level conclusions and the bond stream to query the latest atom-level chemical environments. Crucially, this communication must respect the molecular topology. An atom’s chemical environment is determined solely by the bonds it participates in, and a bond’s character is determined solely by its two endpoint atoms. We formalize this constraint through the incidence matrix `\mathbf{I}\in\{0,1\}^{N\times M}`: `\mathbf{I}_{i,u_{kl}}=\mathbf{1}[i\in\{k,l\}]`. At each layer `l`, bidirectional cross-attention is performed with `\mathbf{I}` as an attention mask.

#### Atom update from bonds.

Each atom aggregates information from its incident bonds. For atom `i`, let `\mathcal{N}_{\mathbf{I}}(i)=\{u:\mathbf{I}_{i,u}=1\}` denote its incident line graph nodes. The update is:

`\mathbf{h}^{(l)}_{i}\leftarrow\mathbf{h}^{(l)}_{i}+\mathbf{W}_{O}^{\mathrm{P\!L}}\sum_{u\in\mathcal{N}_{\mathbf{I}}(i)}\alpha^{\mathrm{P\!L}}_{i,u}\,\mathbf{W}_{V}^{\mathrm{P\!L}}\,\mathbf{z}^{(l)}_{u},` (4)

`\alpha^{\mathrm{P\!L}}_{i,u}=\frac{\exp\!\left((\mathbf{W}_{Q}^{\mathrm{P\!L}}\mathbf{h}^{(l)}_{i})^{\top}(\mathbf{W}_{K}^{\mathrm{P\!L}}\mathbf{z}^{(l)}_{u})\,/\sqrt{d_{x}/n_{h}}\right)}{\sum_{u^{\prime}\in\mathcal{N}_{\mathbf{I}}(i)}\exp\!\left((\mathbf{W}_{Q}^{\mathrm{P\!L}}\mathbf{h}^{(l)}_{i})^{\top}(\mathbf{W}_{K}^{\mathrm{P\!L}}\mathbf{z}^{(l)}_{u^{\prime}})\,/\sqrt{d_{x}/n_{h}}\right)},` (5)

where `\mathbf{W}_{Q}^{\mathrm{P\!L}},\mathbf{W}_{K}^{\mathrm{P\!L}},\mathbf{W}_{V}^{\mathrm{P\!L}},\mathbf{W}_{O}^{\mathrm{P\!L}}` are learnable parameters. Chemically, this allows each atom to gather information about the types and interaction patterns of all bonds it participates in, reflecting how an atom’s chemical environment (hybridization, oxidation state, partial charge) is governed by its bonding context.

#### Bond update from atoms.

Each bond aggregates information from its two endpoint atoms:

`\mathbf{z}^{(l)}_{u_{ij}}\leftarrow\mathbf{z}^{(l)}_{u_{ij}}+\mathbf{W}_{O}^{\mathrm{L\!P}}\sum_{v\in\{i,j\}}\alpha^{\mathrm{L\!P}}_{u_{ij},v}\,\mathbf{W}_{V}^{\mathrm{L\!P}}\,\mathbf{h}^{(l)}_{v},` (6)

where the attention weights `\alpha^{\mathrm{L\!P}}_{u_{ij},v}` are computed analogously over the two-element set `\{i,j\}`. This reflects the chemical principle that a bond’s properties (order, length, polarity, and reactivity) are determined by the electronegativity, hybridization, and steric environment of its endpoint atoms.

### 3.5 Global Fusion and Output

#### Global fusion.

At the end of each layer `l`, the global state integrates information from both streams:

`\mathbf{y}^{(l+1)}=\mathrm{LN}\!\left(\mathbf{y}^{(l)}+\mathbf{W}_{g}\!\left[\mathbf{y}^{(l)}_{\mathrm{P}}\,\|\,\mathbf{y}^{(l)}_{\mathrm{L}}\,\|\,\overline{\mathbf{h}}^{(l)}\,\|\,\overline{\mathbf{z}}^{(l)}\right]\right),` (7)

where `\mathbf{y}^{(l)}_{\mathrm{P}}` and `\mathbf{y}^{(l)}_{\mathrm{L}}` are the global outputs from the primal and line graph layers, `\overline{\mathbf{h}}^{(l)}` and `\overline{\mathbf{z}}^{(l)}` denote mean-pooled node and bond representations, and `\mathbf{W}_{g}` is a learnable projection. This fusion ensures that the global conditioning, which encodes the spectral information, is continuously enriched with structural knowledge from both atom-level and bond-level representations.

#### FiLM conditioning.

At the beginning of each layer, the global state modulates both primal and line graph representations via Feature-wise Linear Modulation (FiLM) [29, 36]:

`\mathbf{h}^{(l)}\leftarrow\bigl(\mathbf{1}+\boldsymbol{\gamma}_{\mathrm{P}}(\mathbf{y}^{(l)})\bigr)\odot\mathbf{h}^{(l)}+\boldsymbol{\beta}_{\mathrm{P}}(\mathbf{y}^{(l)}),\hskip 10.00002pt\mathbf{z}^{(l)}\leftarrow\bigl(\mathbf{1}+\boldsymbol{\gamma}_{\mathrm{L}}(\mathbf{y}^{(l)})\bigr)\odot\mathbf{z}^{(l)}+\boldsymbol{\beta}_{\mathrm{L}}(\mathbf{y}^{(l)}),` (8)

where `\boldsymbol{\gamma}(\cdot)` and `\boldsymbol{\beta}(\cdot)` are learned linear functions, and `\odot` denotes element-wise multiplication. This allows the spectral conditioning to influence the denoising process at every layer and in both streams.

#### Edge output.

After the final layer `K`, the line graph node states are decoded back into bond type predictions. Each `\mathbf{z}^{(K)}_{u_{ij}}` is mapped to bond type logits via an output network `f_{\mathrm{out}}:\mathbb{R}^{d_{e}}\to\mathbb{R}^{b+1}`, placed into the symmetric `N\times N` matrix, and combined with the initial (noisy) edge features via a residual connection:

`\hat{\mathbf{E}}_{ij}=\hat{\mathbf{E}}_{ji}=f_{\mathrm{out}}(\mathbf{z}^{(K)}_{u_{ij}})+\mathbf{E}^{(0)}_{ij}.` (9)

## 4 Experiments

### 4.1 Experimental Setup

#### Datasets.

We evaluate on two benchmarks adopted by prior work [4, 36]. **NPLIB1** [13] is a natural product tandem mass spectrometry dataset derived from GNPS, where training and test sets share structurally similar molecules (Tanimoto `>0.85`). **MassSpecGym** [5] is a large-scale benchmark with a strict scaffold-based split (no test molecule has MCES `<10` to any training molecule), representing a more challenging out-of-distribution setting. The two benchmarks differ substantially in scale and chemical diversity, providing a comprehensive evaluation of generalization ability.

#### Metrics.

Following prior work [4, 36], 100 candidate molecules are generated per query spectrum. We report three complementary metrics evaluated at top-`K` for `K\in\{1,10\}`: **Accuracy**, the fraction of samples for which the ground-truth molecule appears among the top-`K` candidates (matched by InChI); **MCES distance** (Maximum Common Edge Subgraph; lower is better), the minimum subgraph-level structural distance between the top-`K` candidates and the ground truth [25]; and **Tanimoto similarity**, the maximum Tanimoto coefficient (Morgan fingerprints [28], radius 2, 2048 bits) between the top-`K` candidates and the ground truth.

#### Baselines.

We compare against Spec2Mol [27], MIST + Neuraldecipher [26], MIST + MSNovelist [35, 43], MADGEN [40], DiffMS [4], MS-BART [20], MSAnchor [31], and MBGen [36]. MassSpecGym additionally includes SMILES Transformer, SELFIES Transformer, and Random Chemical Generation [5].

#### Implementation details.

Following DiffMS [4], we adopt a two-stage training paradigm. The denoising network is first pretrained on fingerprint-conditioned molecular generation using a combined corpus drawn from HMDB [42], COCONUT [34], DSSTox [6], and MOSES [30]. The spectrum encoder adopts the MIST architecture [18] as in DiffMS, and is initialized from the pretrained weights released by DiffMS [4]. Both encoder and decoder are then fine-tuned end-to-end on spectrum-conditioned generation. Full hyperparameters are given in Appendix A.

### 4.2 Main Results

Table 1: De novo molecular generation from mass spectra on the NPLIB1 [13] and MassSpecGym [5] datasets. Best results are in **bold**. ^†Results reproduced from DiffMS. ^‡Results reproduced from MassSpecGym.

| Model | Top-1 Accuracy ↑ | Top-1 MCES ↓ | Top-1 Tanimoto ↑ | Top-10 Accuracy ↑ | Top-10 MCES ↓ | Top-10 Tanimoto ↑ |
|---|---|---|---|---|---|---|
| **NPLIB1** |  |  |  |  |  |  |
| Spec2Mol^† | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MIST + Neuraldecipher^† | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist^† | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| MSAnchor | 8.51% | 11.12 | 0.38 | 16.90% | 8.95 | 0.49 |
| MBGen | 12.20% | 7.72 | 0.41 | 22.29% | 6.71 | 0.50 |
| **DualLGD** | **34.37%** | **5.44** | **0.60** | **44.96%** | **4.12** | **0.68** |
| **MassSpecGym** |  |  |  |  |  |  |
| SMILES Transformer^‡ | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| MIST + MSNovelist^† | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| SELFIES Transformer^‡ | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| Spec2Mol^† | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MIST + Neuraldecipher^† | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| Random Chemical Generation^‡ | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |
| MS-BART | 1.07% | 16.47 | 0.23 | 1.11% | 15.12 | 0.28 |
| MSAnchor | 2.68% | 16.57 | 0.32 | 4.67% | 14.12 | 0.41 |
| MBGen | 7.58% | 13.25 | 0.38 | 12.54% | 10.16 | 0.47 |
| **DualLGD** | **23.89%** | **10.11** | **0.52** | **33.08%** | **7.69** | **0.61** |

Table 1 compares DualLGD against all baselines on both benchmarks. DualLGD achieves a top-1 accuracy of **34.37%** on NPLIB1 and **23.89%** on MassSpecGym, surpassing the previous state of the art (12.20% and 7.58%) by approximately **3`\boldsymbol{\times}`** on both benchmarks. The improvement is consistent across all metrics: on NPLIB1, MCES decreases from 7.72 to 5.44 (a 29.5% reduction in structural distance) and Tanimoto improves from 0.41 to 0.60; on MassSpecGym, MCES decreases from 13.25 to 10.11 and Tanimoto improves from 0.38 to 0.52. At top-10, DualLGD achieves 44.96% accuracy on NPLIB1 and 33.08% on MassSpecGym, more than doubling the previous best (22.29% and 12.54%). The scale of improvement is striking given that the best prior method already represented a substantial advance over earlier approaches: on NPLIB1, the gap between the previous two best methods was 3.69 percentage points (8.51% `\to` 12.20%), whereas DualLGD widens this margin to 22.17 percentage points. This suggests that the dual-stream paradigm, which decouples atom-level and bond-level reasoning into independent representation spaces with per-layer topology-aware synchronization, addresses a key architectural bottleneck in existing single-stream architectures used by all prior methods, enabling qualitatively better bond-level reasoning that translates to dramatically more accurate molecular generation.

To understand how DualLGD’s performance varies with structural descriptors, we stratify the NPLIB1 test set along four dimensions: (a) heavy-atom count, (b) ring count, (c) aromatic ring count, and (d) heteroatom count (Appendix D). To provide further insight into DualLGD’s generation quality, we present qualitative results in Appendix E.

### 4.3 Ablation Studies

#### Pre-training strategy.

Table 2: Ablation study on pre-training strategies (NPLIB1). All variants are fine-tuned end-to-end on spectrum-conditioned generation. **Enc. PT**: encoder pre-training; **Dec. PT**: decoder pre-training.

| Enc. PT | Dec. PT | Top-1 Accuracy ↑ | Top-1 MCES ↓ | Top-1 Tanimoto ↑ | Top-10 Accuracy ↑ | Top-10 MCES ↓ | Top-10 Tanimoto ↑ |
|---|---|---|---|---|---|---|---|
| - | - | 25.53% | 7.21 | 0.50 | 33.75% | 5.70 | 0.58 |
| ✓ | - | 28.89% | 6.69 | 0.53 | 37.26% | 5.28 | 0.60 |
| - | ✓ | 33.13% | 5.91 | 0.57 | **45.58%** | 4.23 | 0.67 |
| ✓ | ✓ | **34.37%** | **5.44** | **0.60** | 44.96% | **4.12** | **0.68** |

Table 2 isolates the contributions of encoder and decoder pre-training on NPLIB1. Decoder pre-training provides the largest individual gain, raising top-1 accuracy from 25.53% to 33.13% (+7.60 percentage points) and reducing MCES from 7.21 to 5.91. This is expected: fingerprint-conditioned pre-training directly teaches the denoising network to reconstruct molecular graphs from conditioning vectors, providing a strong initialization for the spectrum-conditioned task. Encoder pre-training alone yields a meaningful improvement (+3.36 pp), and when combined with decoder pre-training further improves accuracy to 34.37% and MCES to 5.44, suggesting that a better-aligned spectrum encoder complements the pretrained decoder. Critically, **DualLGD without any pre-training already achieves 25.53% top-1 accuracy, more than doubling the previous best fully pretrained model (12.20%)** (cf. Table 1). This demonstrates that the performance leap originates primarily from the DualLGD architecture itself, not the training recipe. Pre-training amplifies this architectural advantage but is not its source. As a further reference, when trained from scratch without any pre-training, DiffMS achieves only 0.50% and MBGen achieves 0.00% top-1 accuracy, compared to DualLGD’s 25.53%. The gap exceeds an order of magnitude, underscoring that the dual-stream architecture fundamentally changes the model’s ability to learn effective bond-level representations, independent of the training recipe.

#### Dual-stream architecture and cross-attention.

Table 3: Ablation study on the dual-stream architecture and cross-attention (NPLIB1). All models are trained from scratch without pre-training. **A`\to`B**: atom representations update bond representations only; **B`\to`A**: bond representations update atom representations only.

| Variant | Top-1 Accuracy ↑ | Top-1 MCES ↓ | Top-1 Tanimoto ↑ | Top-10 Accuracy ↑ | Top-10 MCES ↓ | Top-10 Tanimoto ↑ |
|---|---|---|---|---|---|---|
| w/o Line Graph Stream | 2.24% | 14.71 | 0.24 | 6.23% | 10.72 | 0.35 |
| w/o Cross-Attention | 0.62% | 20.18 | 0.15 | 1.37% | 16.52 | 0.22 |
| A`\to`B only | 2.37% | 19.07 | 0.20 | 3.99% | 13.89 | 0.29 |
| B`\to`A only | 0.00% | 27.39 | 0.13 | 1.00% | 23.01 | 0.19 |
| w/o Incidence Mask | 0.25% | 20.74 | 0.14 | 1.00% | 16.88 | 0.20 |
| **DualLGD (Full)** | **25.53%** | **7.21** | **0.50** | **33.75%** | **5.70** | **0.58** |

Table 3 ablates the core architectural components, with all variants trained from scratch. Strikingly, operating the line graph stream without cross-attention (w/o Cross-Attention, 0.62%) performs worse than removing the line graph stream entirely (2.24%): an unsynchronized bond stream not only fails to help but actively interferes with atom-level learning. This confirms that a dedicated bond representation space creates value only when coupled with a synchronization mechanism; the two components are mutually enabling rather than independently additive. Among the directional ablations, B`\to`A only achieves 0.00% accuracy, because bond representations that have never been grounded in atom-level context carry no useful signal back to atoms; A`\to`B only fares better (2.37%) but leaves the loop open, yielding performance comparable to the no-bond-stream baseline. Full bidirectional cross-attention closes this loop, enabling both streams to co-refine their representations at every layer and yielding a 10`\times` improvement over the best unidirectional variant. Removing the incidence mask collapses performance to near zero, demonstrating that the topology constraint is not a computational convenience but an essential structural prior encoding the chemical principle that an atom’s environment is determined solely by its incident bonds. Together, these results confirm that DualLGD’s architectural gains arise from all three design choices working in concert: a dedicated bond representation space, full bidirectional cross-attention, and the incidence mask as a topology-aware structural prior.

### 4.4 Efficient Long-Range Reverse Sampling

*[Figure 3:  Speed–quality trade-off of efficient long-range reverse sampling on NPLIB1. **(a)** Wall-clock speedup over standard 500-step sampling versus the number of inference steps. **(b)** Top-1/10 accuracy and Tanimoto similarity versus inference steps, with the 500-step baseline shown for reference. **(c)** Quality–speed Pareto frontier, plotting Tanimoto@1 against wall-clock speedup.]*

Standard discrete diffusion inference requires `T` denoising network evaluations, one per timestep. We reduce this cost without any retraining by combining two properties of the DiGress marginal categorical noise process.

**Closure of marginal transition matrices.** The marginal categorical transition matrices used in D3PM [2] and DiGress [37] are closed under composition. In our setting, atom types `\mathbf{X}` are fixed by the molecular formula and diffusion is applied only to bond variables `\mathbf{E}`, i.e., `G_{t}=(\mathbf{X},\mathbf{E}_{t})`. Thus, for any `0\leq s<t\leq T`, the multi-step transition `q(\mathbf{E}_{t}\mid\mathbf{E}_{s})` is available in closed form. Under the factorized categorical corruption process, the skipped posterior factorizes over unordered atom pairs:

`q(\mathbf{E}_{s,ij}\mid\mathbf{E}_{t,ij},\mathbf{E}_{0,ij})=\frac{q(\mathbf{E}_{t,ij}\mid\mathbf{E}_{s,ij})q(\mathbf{E}_{s,ij}\mid\mathbf{E}_{0,ij})}{q(\mathbf{E}_{t,ij}\mid\mathbf{E}_{0,ij})},` (10)

with normalization over `\mathbf{E}_{s,ij}`. At inference time, the network predicts `\hat{p}_{\theta}(\mathbf{E}_{0}\mid\mathbf{E}_{t},\mathbf{X},\mathbf{y})`. For each pair `i<j`, we marginalize over all clean bond types `\tilde{e}_{0}\in\{0,1,\ldots,b\}` to obtain

`p_{\theta}(\mathbf{E}_{s,ij}\mid\mathbf{E}_{t},\mathbf{X},\mathbf{y})=\sum_{\tilde{e}_{0}\in\{0,1,\ldots,b\}}q(\mathbf{E}_{s,ij}\mid\mathbf{E}_{t,ij},\tilde{e}_{0})\hat{p}_{\theta}(\mathbf{E}_{0,ij}=\tilde{e}_{0}\mid\mathbf{E}_{t},\mathbf{X},\mathbf{y}).` (11)

The skipped posterior is exact under the forward process; the approximation comes only from the learned clean-bond prediction.

**Long-range jump sampling.** Inspired by DNDM [8], we use a training-free skipped sampler for the DiGress marginal categorical process. Instead of assigning variable-specific transition times, we choose a global decreasing subsequence `T=\tau_{0}>\tau_{1}>\cdots>\tau_{J}=0`, where `J` is the number of denoising network evaluations. For each `j=0,\ldots,J-1`, we evaluate the network at `\tau_{j}`, construct `p_{\theta}(\mathbf{E}_{\tau_{j+1}}\mid\mathbf{E}_{\tau_{j}},\mathbf{X},\mathbf{y})` using the skipped posterior above, and sample `\mathbf{E}_{\tau_{j+1}}`. This generalizes unit-step sampling from `s=t-1` to arbitrary `s<t` without retraining. Larger jumps reduce inference cost but increase the denoising burden per evaluation; we quantify this trade-off in Figure 3.

Figure 3 reports the speed-quality trade-off on NPLIB1. With only 10 inference steps, DualLGD achieves a `49\times` wall-clock speedup while retaining 98.1% of the standard 500-step Tanimoto similarity. Performance degrades sharply only below 2 steps and saturates above roughly 50 steps, identifying 10–100 steps as a practical sweet spot that delivers substantial inference acceleration at negligible quality cost. For applications where maximum throughput is required, 2 steps still retains 88.8% of the standard Tanimoto similarity while achieving a `237\times` wall-clock speedup.

### 4.5 What Does Cross-Attention Learn?

*[Figure 4: Cross-attention learns electronegativity-aware endpoint preference without explicit supervision. (a) In a representative molecule with 21 heavy atoms, color encodes the log attention asymmetry ratio, and dots mark the more-attended endpoint. Heterogeneous bonds such as C–O and C–N tend to attend to the more electronegative atom, while C–C bonds remain nearly symmetric. (b) Test-set-wide statistics grouped by bond chemistry; negative values indicate stronger attention to the more electronegative endpoint, while homonuclear bonds are centered near zero.]*

We analyze the atom`\to`bond direction of cross-attention (Eq. (6)), in which each bond distributes attention weights over its two endpoint atoms. For a bond `(i,j)`, let `\alpha^{\mathrm{LP}}_{u_{ij},v}` denote the attention weight assigned to endpoint `v\in\{i,j\}`, and let `i_{\mathrm{high}}`, `i_{\mathrm{low}}` denote the more and less electronegative endpoint, respectively. We define the asymmetry ratio `r_{ij}=\frac{\alpha^{\mathrm{LP}}_{u_{ij},\,i_{\mathrm{low}}}}{\alpha^{\mathrm{LP}}_{u_{ij},\,i_{\mathrm{high}}}},` so that `\log_{2}r_{ij}<0` indicates a preference for the more electronegative endpoint. For heterogeneous bonds (e.g., C–O, C–N, C–F, C–Cl), we orient the ratio toward the more electronegative endpoint; for homonuclear bonds (C–C, N–N), orientation is randomized.

Figure 4 summarizes the results across the NPLIB1 test set. Two patterns emerge. First, all heterogeneous bond types exhibit a systematic negative bias in `\log_{2}r_{ij}`: bonds consistently allocate more attention to the more electronegative endpoint, while homonuclear bonds are centered near zero, as expected under random orientation. Second, the bias generally favors the more electronegative endpoint, but its magnitude varies across bond types and is not strictly monotonic with electronegativity difference. C–F and C–Cl show large shifts, while other heterogeneous bonds such as C–O, C–N, and C–S exhibit smaller but still systematic biases. These differences suggest that attention routing reflects electronegativity together with bond-specific chemical and topological context. Critically, no supervision relating to electronegativity was provided during training. The more electronegative atom exerts a larger influence on a bond’s polarity, reactivity, and cleavage tendency; attending preferentially to that endpoint therefore provides a richer chemical context for updating the bond representation. The cross-attention mechanism spontaneously learns this electronegativity-aware information routing from molecular graph structure alone.

## 5 Conclusion

We have presented DualLGD, a dual-stream diffusion framework that reformulates molecular graph denoising as the alternating solution of atom-level and bond-level subproblems. DualLGD promotes bonds to first-class nodes in a line graph and synchronizes the two streams at every layer through incidence-constrained bidirectional cross-attention that respects molecular topology. On NPLIB1 and MassSpecGym, DualLGD achieves approximately `3\times` improvement in top-1 accuracy over the previous state of the art, with ablation studies confirming that the dual-stream architecture, rather than the training recipe, is the primary source of this gain. More broadly, DualLGD suggests that topology-synchronized atom and bond streams are an effective design principle for molecular generation. This design improves bond-level reasoning but adds computational cost for large or complex molecules, motivating future work on more efficient bond-space modeling, adaptive synchronization, and stereochemical or 3D extensions.

## Acknowledgments and Disclosure of Funding

This work was supported in part by U.S. National Science Foundation (2348391, PI Xu) and UNC Charlotte internal funding (Du).

## Appendix A Hyperparameters

Table 4 summarizes the architectural hyperparameters of the DualLGD denoising network. Table 5 reports the training configurations for each stage.

Table 4: Architectural hyperparameters of the DualLGD denoising network.

| Hyperparameter | Value |
|---|---|
| Dual-stream transformer |  |
| Number of layers `K` | 5 |
| Node hidden dim `d_{x}` | 256 |
| Edge hidden dim `d_{e}` | 64 |
| Global hidden dim `d_{y}` | 1024 |
| Attention heads (primal / dual / cross) | 8 / 8 / 8 |
| FFN hidden dims (node / edge / global) | 256 / 128 / 2048 |
| Dropout / attention dropout / drop path | 0.1 / 0.1 / 0.1 |
| Diffusion process |  |
| Number of diffusion steps `T` | 500 |
| Noise schedule | Cosine |
| Transition type | Marginal |

Table 5: Training hyperparameters for each stage.

|  | Decoder pretraining | End-to-end fine-tuning (NPLIB1) | End-to-end fine-tuning (MassSpecGym) |
|---|---|---|---|
| Batch size | 16 | 16 | 16 |
| Learning rate | `1.5\times 10^{-3}` | `2\times 10^{-4}` | `2\times 10^{-4}` |
| Epochs | 75 | 50 | 15 |
| Optimizer | AdamW | AdamW | AdamW |
| Scheduler | OneCycleLR (pct_start=0.3) | OneCycleLR (pct_start=0.3) | OneCycleLR (pct_start=0.3) |
| Weight decay | `10^{-12}` | `10^{-12}` | `10^{-12}` |
| Gradient clipping | — | 1.0 | 1.0 |

#### Training compute.

Decoder pre-training takes approximately 140 minutes per epoch on 4 NVIDIA H200 GPUs. End-to-end fine-tuning on a single H200 takes approximately 46 seconds per epoch on NPLIB1 and 22 minutes per epoch on MassSpecGym.

## Appendix B Parameter Comparison

Table 6: Parameter counts of the denoising networks. All models share the same spectrum encoder and diffusion framework; only the denoising network architecture differs.

| Model | Parameters (M) | Relative to DiffMS |
|---|---|---|
| DiffMS | 53.18 | — |
| MBGen | 62.38 | +17.3% |
| DualLGD | 67.56 | +27.0% |

Table 6 compares the parameter counts of the three denoising networks. DualLGD adds 14.38M parameters (+27.0%) over DiffMS. The dominant source is the global fusion module (12.13M), which aggregates information from both streams at each layer. The core architectural innovations, the line graph stream (0.58M) and the bidirectional cross-attention modules (1.03M), together account for less than 1.6M parameters, under 2.4% of the total model. MBGen adds 9.20M parameters (+17.3%) over DiffMS through its many-body attention layers.

Despite this modest difference in model size, DualLGD achieves approximately `3\times` improvement in top-1 accuracy over the previous state of the art on both benchmarks (cf. Table 1), indicating that the performance gain stems from the architectural design rather than additional model capacity.

## Appendix C Scalability Analysis

*[Figure 5: Scalability of the line graph stream self-attention on a single NVIDIA H200 GPU. **(a–b)** Isolated line graph attention layers: peak GPU memory and per-step inference time as a function of atom count `N`. **(c–d)** Full 500-step denoising inference loop: end-to-end memory and wall-clock time. The top axis shows the number of line graph nodes `M=N(N{-}1)/2`; shaded regions highlight the gap between implementations. Ratios are annotated at `N=60`, `80`, and `100`.]*

Since the number of line graph nodes `M=\binom{N}{2}` grows quadratically with the number of atoms, the choice of self-attention implementation in the line graph stream has significant implications for scalability. We compare two model variants that differ only in this implementation: standard softmax attention (`\mathcal{O}(M^{2})`) and an efficient linear approximation via FAVOR+ [9] (`\mathcal{O}(MR)`, `R=128` orthogonal random features), benchmarked on a single NVIDIA H200 GPU across `N=10`–`100` atoms (`M=45`–`4{,}950` line graph nodes).

#### Attention-only comparison (Figure 5a–b).

Benchmarking the line graph attention layers in isolation, the softmax variant exhibits the expected `\mathcal{O}(M^{2})` scaling: at `N=100` (`M=4{,}950`), peak memory reaches 2.3 GiB and per-step inference time grows to 24.5 ms. The linear approximation scales near-linearly, consuming only 125 MiB of memory and 3.0 ms per step at the same size, yielding a **18.5`\boldsymbol{\times}`** memory reduction and **8.1`\boldsymbol{\times}`** speedup. This gap widens steadily with molecular size: at `N=60` the ratios are already `5.0\times` and `1.9\times`, growing to `10.7\times` and `4.9\times` at `N=80`.

#### Full inference loop (Figure 5c–d).

Under realistic deployment conditions (a 500-step denoising loop with edge resampling at each step), the softmax variant at `N=100` requires 2.6 GiB of GPU memory and 18.2 s of wall-clock time, while the linear approximation completes inference in 7.5 s using only 375 MiB (**6.8`\boldsymbol{\times}`** memory reduction, **2.4`\boldsymbol{\times}`** end-to-end speedup). The time speedup is smaller than in the attention-only case (2.4`\times` vs. 8.1`\times`) because the full model includes components shared by both variants that are independent of the attention implementation: the primal stream (`\mathcal{O}(N^{2})`), the incidence-constrained cross-attention, FiLM conditioning, global fusion, and per-step edge resampling. These components constitute a fixed time budget that the linear approximation does not reduce. As `N` grows and the `\mathcal{O}(M^{2})` attention cost becomes dominant, the end-to-end speedup increases steadily (from `1.1\times` at `N=60` to `1.6\times` at `N=80` and `2.4\times` at `N=100`), and will continue to grow for larger molecules. The memory ratio (6.8`\times`) more closely tracks the attention-only ratio because peak GPU memory is primarily consumed by the `M\times M` attention score matrix that softmax attention must materialize; the linear approximation replaces this with an `M\times R` matrix (`R\ll M`), and the shared components contribute comparatively little to peak memory.

#### Accuracy comparison.

Table 7: Generation accuracy of the two line graph attention implementations on NPLIB1, both trained from scratch without pre-training under otherwise identical settings.

| Line graph attention | Top-1 Accuracy ↑ | Top-1 MCES ↓ | Top-1 Tanimoto ↑ | Top-10 Accuracy ↑ | Top-10 MCES ↓ | Top-10 Tanimoto ↑ |
|---|---|---|---|---|---|---|
| Softmax (exact, `\mathcal{O}(M^{2})`) | 26.03% | 7.12 | 0.50 | 35.37% | 5.58 | 0.59 |
| FAVOR+ (linear, `\mathcal{O}(MR)`) | 25.53% | 7.21 | 0.50 | 33.75% | 5.70 | 0.58 |

The scalability gains above are only meaningful if the linear approximation does not compromise generation quality. We therefore train both variants from scratch under identical settings and report their accuracy in Table 7. The FAVOR+ approximation matches exact softmax attention to within 0.50 percentage points in top-1 accuracy (25.53% vs. 26.03%) and 1.62 percentage points in top-10 accuracy (33.75% vs. 35.37%), with essentially identical Tanimoto similarity and a marginal MCES gap (`\Delta\leq 0.12`). This negligible accuracy cost is far outweighed by the order-of-magnitude memory and runtime savings reported above, justifying FAVOR+ as the default attention kernel for the line graph stream.

These results confirm that an efficient attention implementation is necessary for the practical viability of the line graph stream at typical molecular sizes. At `N=100` (`M\approx 4{,}950`), standard softmax attention would be prohibitively expensive in both memory and time.

## Appendix D Stratified Analysis by Structural Descriptors

*[Figure 6: Performance of DualLGD on NPLIB1 stratified by structural descriptors: (a) heavy-atom count, (b) ring count, (c) aromatic ring count, and (d) heteroatom count. Left axes show accuracy (%), right axes show Tanimoto similarity. Gray bars indicate the number of samples in each bin.]*

To understand how DualLGD’s performance varies with structural descriptors, we stratify the NPLIB1 test set along four dimensions (Figure 6).

#### Molecular size (a).

Small molecules (`\leq`15 heavy atoms) are the easiest, with top-1 accuracy exceeding 50%. Performance decreases for medium-sized molecules (16–30 atoms), yet remains well above 25% across all bins, still far surpassing the previous state-of-the-art overall accuracy of 12.20%. Notably, the 31–35 atom bin exhibits a secondary peak (top-1 accuracy `{\sim}`48%), likely reflecting the prevalence of structurally regular terpenoid and steroidal scaffolds in natural products, whose rigid ring systems and constrained bond angles are well suited to the line graph representation. For the largest molecules (`\geq`46 atoms), accuracy decreases gracefully to `{\sim}`20%, while Tanimoto similarity remains above 0.6, indicating that even when the exact structure is not recovered, the generated molecules preserve the core scaffold.

#### Ring count (b).

Acyclic molecules achieve the highest top-10 accuracy (`{\sim}`63%) and Tanimoto (`{\sim}`0.88), consistent with their smaller combinatorial space of valid bond configurations. Molecules with 3–4 rings, which constitute nearly half of the NPLIB1 test set, maintain top-1 accuracy around 40%, demonstrating strong performance on the most representative natural product scaffolds. Accuracy decreases for molecules with 5 or more rings (`{\sim}`24%), reflecting the inherent difficulty of resolving complex fused ring systems.

#### Aromatic rings (c).

A notable trend emerges: accuracy increases with the number of aromatic rings, rising from `{\sim}`32% (no aromatic rings) to `{\sim}`44% (3 or more). This aligns directly with the design motivation of the line graph stream: aromatic systems involve extended patterns of alternating single and double bonds, and the direct bond-bond interactions captured by the line graph enable effective learning of `\pi`-electron delocalization and conjugation patterns.

#### Heteroatoms (d).

Performance is relatively stable across heteroatom counts, with a peak around 6–7 heteroatoms (top-1 accuracy `{\sim}`40%), corresponding to the oxygen- and nitrogen-rich scaffolds common in natural products. Molecules with 10 or more heteroatoms show lower accuracy but maintain Tanimoto similarity above 0.65, confirming that DualLGD captures the correct heteroatom distribution even when exact reconstruction is not achieved.

#### Summary.

Across all four dimensions, Tanimoto similarity remains robust (0.55–0.72 at top-1), indicating that DualLGD consistently generates structurally faithful molecules regardless of the property regime. The positive correlation between aromatic complexity and accuracy provides empirical support for the effectiveness of the line graph stream in capturing bond-level interaction patterns.

## Appendix E Qualitative Analysis

*[Figure 7: Representative generation results of DualLGD on NPLIB1. Each row shows the ground-truth molecule (left) alongside the top-4 candidates ranked by model likelihood. Tanimoto similarity and MCES distance to the ground truth are reported below each candidate. In examples (a)–(c), the top-1 candidate exactly matches the ground truth (Tanimoto = 1.0, MCES = 0.0). Example (d) illustrates a case where the exact structure is not recovered, yet the top-1 candidate achieves high similarity (Tanimoto = 0.730, MCES = 2.0).]*

*[Figure 8: Visualization of the reverse diffusion process for three molecules from NPLIB1. From left to right, the molecular graph evolves from the fully noised state (`t=500`) to the final output (`t=0`), with the ground truth shown on the far right. The Tanimoto similarity to the ground truth is annotated at each timestep. During the early stages (`t=500\to 70`), the model rapidly eliminates spurious bonds, establishing the overall molecular scaffold. In the later stages (`t<70`), the model refines local bond types and resolves remaining structural ambiguities to converge on the final prediction.]*

To provide further insight into DualLGD’s generation quality, we present qualitative results in Figures 7 and 8.

#### Generation examples.

Figure 7 shows four representative examples from NPLIB1 with their top-4 candidates. In examples (a)–(c), DualLGD recovers the exact ground-truth molecular graph as the top-1 prediction, despite the structural complexity of these molecules: (a) is a macrocyclic lactone with a nitrogen-containing ring, (b) contains halogenated aromatic groups with a trifluoromethoxy substituent, and (c) is a large glycosylated natural product with multiple fused rings and extensive heteroatom substitution. These cases demonstrate DualLGD’s ability to correctly resolve diverse chemical motifs, including ring systems, heteroatom substitution patterns, and complex bond-type assignments. Even when the exact structure is not recovered, as in example (d), the top-ranked candidates remain structurally close to the ground truth (Tanimoto `\geq 0.649` for the top-3), indicating that the model captures the core molecular scaffold and errs only in local substituent placement. Moreover, the candidate set exhibits meaningful structural diversity while maintaining high similarity, suggesting that the diffusion process explores chemically plausible alternatives rather than collapsing to trivial perturbations.

#### Reverse diffusion trajectory.

Figure 8 visualizes the denoising process at selected timesteps for three molecules. A consistent two-phase pattern emerges across all examples. In the early phase (`t=500\to 70`), the heavily corrupted graph, in which nearly all atom pairs carry noisy bond assignments, is rapidly pruned to establish the global molecular skeleton. This phase removes the majority of spurious bonds, reducing the dense noise pattern to a recognizable scaffold and reflecting the model’s ability to identify which atom pairs should be bonded based on spectral conditioning. In the refinement phase (`t<70`), the model resolves finer structural details: distinguishing single from double bonds, assigning aromatic ring patterns, and correcting local connectivity. Tanimoto similarity correspondingly rises sharply in this stage: examples (a) and (c) reach 1.00 at the final output, while example (b) reaches 1.00 earlier at t = 48 and remains exact thereafter. This coarse-to-fine behavior is consistent with the diffusion noise schedule, which introduces increasingly subtle perturbations at lower noise levels, and suggests that the dual-stream architecture effectively leverages atom-level structural reasoning (through the primal stream) and bond-level interaction reasoning (through the line graph stream) at the appropriate stages of generation.

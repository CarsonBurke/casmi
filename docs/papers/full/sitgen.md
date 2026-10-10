# SiTGen: Large-scale in silico spectral library supplies scalable structural priors for de novo molecular generation

Source: Research Square preprint, DOI 10.21203/rs.3.rs-10484307/v1 (version 1, posted 2026-08-13), PDF https://www.researchsquare.com/article/rs-10484307/latest.pdf, licence CC BY 4.0. Fetched 2026-10-09; converted with pdftotext -layout and lightly cleaned. References list removed (in-text reference numbers kept). Equations lost their glyphs in PDF text extraction; they are given below as plain-text reconstructions from the variable definitions in the surrounding text and marked as such. Table 1 transcribed from the PDF text layer (layout reconstructed by hand). Table 2 consists only of structure images (not reproducible). Figures are raster images with no extractable values. The Supplementary Information (Research Square asset 84e87be83735d23d6c98728e.docx) was also fetched and its text/tables are appended at the end; equation objects inside it were dropped by extraction, so some cells are empty.

Authors: Yingbin Xiang (1), Jie Hong (2), Ting Jiang (1, corresponding), Wei Xu (1). (1) School of Medical Science and Engineering, Beijing Institute of Technology, Beijing, China; (2) Kunshan Nier Precision Instrumentation Inc., Kunshan, China.

## Abstract

Tandem mass spectrometry (MS/MS) is widely used for small-molecule structural annotation, but translating sparse fragment-ion patterns into molecular structures remains challenging because experimental spectral libraries cover only a limited portion of chemical space. Computationally predicted spectra can broaden this coverage, but searches against large-scale in silico spectral libraries can yield noisy or weakly related matches. Here we introduce SiTGen, a retrieval-augmented framework that treats predicted spectra as a searchable library of reference structures. SiTGen searches an in silico library containing 862,963 structures, reranks the retrieved candidates using spectrum- and formula-derived features, and conditions a Transformer on the query spectrum, molecular formula and prioritized references to generate candidate structures. On the MassSpecGym benchmark, SiTGen achieved exact-structure accuracies of 9.48% at top-1 and 18.74% at top-10, exceeding the reported baselines evaluated on the same split. External validation on a PFAS dataset with minimal training-set overlap and on experimentally acquired Orbitrap PRM spectra further demonstrated generalization beyond the benchmark. Together, these results indicate that combining retrieval-augmented generation with large-scale in silico spectral libraries can expand the available reference space and support more reliable use of predicted spectral information.

## 1. Introduction


Tandem mass spectrometry (MS/MS) combines high sensitivity and throughput, making it central to small-molecule characterization in complex biological samples1. Yet assigning molecular structures from MS/MS spectra remains an underdetermined inverse problem: small-molecule chemical space is vast, fragmentation pathways are heterogeneous, and experimental spectra are often sparse or noisy2. Computational methods therefore need to infer chemically specific structures from incomplete evidence. Spectral-library matching addresses this problem by comparing a query spectrum against spectra from molecules with known structures1, 3, 4. Classical approaches use similarity functions such as the dot product5, 6 , whereas spectral-entropy methods improve both discrimination and search efficiency7, 8. Furthermore, learned representations capture spectral relationships not expressed by direct peak matching, as demonstrated by tools such as Spec2Vec9 , DreaMS10, CMSSP11 and MS2DeepScore12. Despite these advances, library matching is generally restricted to identifying compounds already present in the library or to their close analogues, making reference coverage a major limiting factor.

In silico spectrum prediction provides one route to expanding this coverage. Frameworks such as CFM-ID13, 14, 15 , FIORA16 , and NEIMS17 model fragmentation to generate predicted spectra, enabling searches across vastly larger chemical collections; FastEI18 further demonstrates the utility of such predicted spectra for extending searchable chemical space. Similarly, candidate-ranking tools such as MetFrag19 and SIRIUS20 combine predicted fragmentation or molecular-formula information with structure databases. However, predicted spectra are subject to prediction error, and the number of plausible but incorrect matches can grow with library size. Consequently, an expanded search space is most useful when candidate quality is appropriately controlled.

De novo molecular generation, by contrast, seeks to infer structures without requiring the target to exist in a candidate library. MSNovelist21, when paired with fingerprints predicted by CSI:FingerID22, established a practical route from MS/MS data to generated structures. Subsequent neural generative models include Spec2Mol23, an end-to-end Transformer-based24 spectrum-to-structure translation framework; the formula-constrained MS2SMILES25; the pseudodata-trained MSGo26; and diffusion- based approaches such as DiffNovo27 and DiffMS28. Although these models successfully broaden the accessible chemical space, limited supervision or structural constraints may contribute to chemically implausible or weakly supported predictions.

Retrieval and generation are complementary paradigms. Even when the exact analyte is absent, a retrieved analogue may preserve substructures, functional groups or fragmentation patterns that provide useful constrain for generation process. Retrieval- augmented approaches have applied this principle in peptide sequencing29 and, more recently, in small-molecule methods including MetGenX30, GLMR31 , and MADGEN32. Their performance, however, depends on the quality of the retrieved reference structures. Because experimental libraries cover only a limited fraction of chemical space, poorly matched references may introduce uninformative or misleading priors into the generator30. This dependency may partly explain the variable gains of reference-guided generation on structurally disjoint benchmarks such as MassSpecGym.

Here we introduce SiTGen, a retrieval-augmented framework that combines experimental and in silico spectral-library searching with reference-guided molecular generation. Rather than pretraining the generator directly on predicted spectra, which may propagate simulation-specific errors and distributional biases into the generative model, SiTGen uses in silico spectra strictly as a searchable source of structural priors. When experimental retrieval does not yield a sufficiently similar reference structures, Flash Entropy Search8 rapidly narrows an in silico library of 862,963 structures down to several thousand candidate references based on spectral similarity. A LightGBM reranker then integrates molecular-formula compatibility, precursor-ion mass error, peak matching and neutral-loss matching to prioritize the candidates that may provide informative structural guidance. The generator conditions on the experimental query spectrum, molecular formula and multiple reranked reference structures through cross- attention. This coarse-to-fine strategy separates the expansion of chemical-space coverage from generative-model training, allowing the reference library to be extended or specialized without retraining the generator on predicted spectra. Evaluated on MassSpecGym, SiTGen achieves exact-structure accuracies of 9.48% (top-1) and 18.74% (top-10), while external evaluations on PFAS compounds and independently acquired Orbitrap PRM spectra support robust transferability beyond the benchmark.

## 2. Method

### 2.1 Data preparation

SiTGen was developed and evaluated using MassSpecGym, which partitions molecules according to graph-edit distance derived from the maximum common edge subgraph (MCES), thereby reducing structural similarity between the training and test sets33 (Supplementary Fig. 1B). This split reflects the setting targeted here: in which the query structure and close analogues may be absent from the experimental spectral library. Before model training and evaluation, MS/MS spectra were preprocessed by removing peaks within 1.5 Da of the precursor ion, filtering out peaks with relative intensities below 0.01, and retaining a maximum of 100 peaks. When more than 100 peaks remained after intensity filtering, the 100 most intense peaks were selected and then ordered by increasing m/z. Peak intensities were normalized to the maximum intensity within each spectrum.

For structure-only pretraining, we used 4 million molecular structures supplied with MassSpecGym after excluding structures with an MCES distance of less than 2 from any test-set molecule33. To construct the in silico spectral database, we selected 1 million molecules of biologically and environmental origin from the molecular structure collection provided with MassSpecGym, including natural products, pesticides, industrial chemicals and food additives34. Structures were standardized with RDKit35. Stereochemical annotations were removed, and molecules were excluded if they could not be parsed, had a molecular weight above 1,000 Da or contained elements outside the predefined set (C, H, O, N, P, S, F, Cl, Br, I, Si). Exact overlaps with the test set were then removed, yielding 862,963 unique structures. CFM-ID 4.014 was deployed locally to predict protonated ([M+H]+) MS/MS spectra for these structures.

Predictions generated at three collision energies (10, 20 and 40 eV) energies were merged into a single representative spectrum per molecule, producing the in silico spectral database used for retrieval. Chemical space coverage was visualized using a UMAP projection (n_neighbors = 30, min_dist = 0.1). All 22,755 molecules in the fine- tuning spectral dataset were jointly projected with 100,000 molecules randomly sampled from the pretraining structure dataset to compare their distributions and coverage in chemical space (Supplementary Fig. 1A).

To further assess the generalization ability of SiTGen beyond the MassSpecGym benchmark, we used two independent external datasets were employed for evaluation. The first was the fluorinated-contaminant benchmark used to evaluate MSGo, comprising 300 structurally diverse per- and polyfluoroalkyl substances (PFAS)26. Only one test structure was present in the SiTGen training data; the remaining compounds were unseen during training, providing an out-of-domain evaluation in a chemically distinct class (Supplementary Fig. 4). The second dataset comprised 100 MS/MS spectra acquired from 25 psychoactive-compound standards on a Thermo Orbitrap instrument operated in parallel reaction monitoring (PRM) mode (Supplementary Data). Molecular formulas were assigned using SIRIUS (6.3.3.0). For each compound, spectra acquired within ±0.05 min were retained at HCD collision energies of 20, 25, 30 and 35 eV. Five structures were present in the training data, whereas the remaining 20 were unseen during training. Both datasets were reserved for external evaluation and were excluded from generative-model training, reranker construction and hyperparameter selection.

### 2.2 SiTGen framework

The SiTGen workflow comprises three main steps (Fig. 1 A): reference retrieval from an experimental or in silico spectral database, reranking of the candidates, and molecular structure generation guided by the query spectrum, molecular formula and retrieved reference structures.

> Figure 1. The SiTGen framework. (A) The workflow of SiTGen comprises three main steps: reference retrieval from an experimental or in silico spectral database, candidate reranking, and structure generation using the query spectrum, molecular formula and retrieved references. (B) The generative architecture comprises an MS/MS spectrum encoder (E) and a retrieval-guided decoder (D). The encoder transforms fragment peaks and precursor mass into contextual spectral representations, whereas the decoder conditions autoregressive SMILES generation on the spectral context, molecular formula and retrieved reference structures. Candidate structures are generated using beam-search decoding.

#### 2.2.1 Reference retrieval

Each query MS/MS spectrum was first searched against the experimental spectral library using Flash Entropy Search. Peak intensities were normalized before entropy-similarity calculation, and the m/z tolerance was set to 0.01 Da. The molecular structure associated with the highest-scoring spectrum was retained as the initial reference for downstream generation. To avoid relying on low-similarity experimental matches, SiTGen used in silico spectral database retrieval when the highest experimental-library similarity score was below 0.75. This threshold was determined using self-retrieval on the MassSpecGym training set by evaluating the trade-off between retaining experimental references and retrieved-reference similarity across different thresholds (Supplementary Fig. 1C). For queries below this threshold, Flash Entropy Search was used to search the in silico spectral database and retrieve an initial set of candidate reference structures. These candidates were subsequently passed to the reranking model to reduce false matches arising from prediction errors or coincidental peak overlap.

#### 2.2.2 Reranking of in silico spectral database retrieval results

Searches against the large-scale in silico spectral database can broaden structural coverage but may also return noisy matches. Prediction errors in in silico spectra and coincidental peak overlap can assign high similarity to structurally unrelated molecules, and the likelihood of such matches may increases with library size (Supplementary Fig. 1D). These references may bias the downstream generator towards incorrect scaffolds. To reduce this noise, we trained a LightGBM reranker that rescored the initial candidates using peak-matching, neutral-loss-matching, precursor-ion mass-error and molecular-formula-difference features. The resulting score was used to rank the suitability of each candidate as a structural reference. Reranker training and hyperparameter selection used only the MassSpecGym training and validation sets; the test set was reserved for final evaluation of the full framework. One representative spectrum per structure yielded 22,755 training queries and 3,184 validation queries. Initial in silico retrieval generated positive and negative reference pairs (Fig. 2A). Candidates with a Tanimoto similarity above 0.6 were treated as positives, with at most 10 retained per query together with their predicted spectra. Up to 25 negatives per query were sampled from three groups: high-scoring candidates with a Tanimoto similarity below 0.3 (hard negatives), randomly selected low-similarity candidates, and formula- similar candidates with different structures. Details of sampling, dataset construction and features are provided in Supplementary Tables 4–7. Because reranking time increases with candidate-set size, we evaluated the trade-off between retrieval quality and runtime across truncation thresholds on the validation set. We also quantified feature contributions using SHAP values36, 37(Supplementary Fig. 2A, B).

#### 2.2.3 Spectrum- and reference-conditioned structure generation

The generative module uses an Encoder–Decoder architecture38, with the MS/MS spectrum, molecular formula, and reference structures as conditional inputs. The encoder integrates these inputs, while the decoder progressively generates the target structure (Fig. 1B). Formally, SiTGen models structure generation as a conditional sequence-generation problem:

    [reconstructed] P(Y | S, m_prec, F, R) = prod_{t=1..T} P(y_t | y_<t, S, m_prec, F, R)

where Y denotes the target SMILES token sequence of length T, S is the input MS/MS spectrum, m_prec is the precursor mass, F is the molecular formula, R represents the retrieved reference structures, and y_<t denotes the previously generated tokens. [Symbol names reconstructed; the PDF text layer lost the math glyphs.]

**Spectrum encoding.** An MS/MS spectrum S contains N peaks, each described by an m/z value and normalized intensity. Each peak is embedded into a d-dimensional vector (d = 512) as the sum of an m/z positional encoding and an intensity representation:

    [reconstructed] e_i = PE(m/z_i) + MLP(I_i)

The m/z positional encoding uses sinusoidal encoding24, to map continuous m/z values into a high-dimensional space that captures relative mass shifts between peaks39:

    [reconstructed] PE_2k(m/z) = sin(omega_k * m/z * scale),  PE_2k+1(m/z) = cos(omega_k * m/z * scale)

where omega_k = 10000^(-2k/d) and [a scale constant] = 1000 [the PDF shows "= 1000" for a constant whose symbol was lost]. Intensity is projected to the same dimensionality using a small MLP. The precursor embedding is prepended to all peak embeddings to form the encoder input sequence X in R^((N+1) x d):

    [reconstructed] X = [e_prec; e_1; ...; e_N]

**Reference and molecular formula embeddings.** To provide additional context, the model incorporates an 11-dimensional molecular-formula feature vector. The reference SMILES sequence r = (r_1, ..., r_L) is converted into a sequence representation in R^(L x d) via a learnable token embedding layer plus sinusoidal positional encoding:

    [reconstructed] H_r = Embedding(r) * sqrt(d) + PosEncoding(r)

Here sqrt(d) rescales the embedding so that its magnitude is comparable with that of the positional encoding.

When multiple reference molecules are used, their features are processed through a dedicated reference self-attention layer (RefLayer) and then flattened and concatenated along the sequence dimension. The reference representation is therefore derived from the chemical information encoded in the reference SMILES sequences themselves (Fig. 1B). The 41-token vocabulary includes atom types (C, N, O, etc.), bond symbols (=, #, -), and special tokens ([, ], (, ), SOS, EOS, PAD) (Supplementary Table 1). Each sequence starts with SOS, ends with EOS, and is padded to a fixed length of 150.

**Decoder and Dynamic Feature Fusion.** The decoder was implemented as an autoregressive Transformer. At each decoder layer, the partially generated SMILES sequence attends to both the retrieved reference representations and the encoded spectral context (Fig. 1B). Let h_t^(l) denote the decoder hidden state at layer l and time step t, C the encoder's spectral context vector, and R the reference representation. The decoder proceeds as follows. Masked self-attention first models intra-sequence dependencies:

    [reconstructed] a^(l) = LayerNorm(h^(l) + MHA(h^(l), h^(l), h^(l)))   [causally masked]

Reference cross-attention is then applied, using a^(l) as the query to extract relevant information from R:

    [reconstructed] b^(l) = LayerNorm(a^(l) + MHA(a^(l), R, R))

This reference-enhanced representation is then aligned with the spectral context:

    [reconstructed] c^(l) = LayerNorm(b^(l) + MHA(b^(l), C, C))

Finally, a feed-forward network applies nonlinear transformation:

    [reconstructed] h^(l+1) = LayerNorm(c^(l) + FFN(c^(l)))

where MHA(.) denotes multi-head attention and FFN(.) the feed-forward network. Through this design, reference information is incorporated into every decoder layer and jointly informs next-token generation alongside the spectral context.

### 2.3 Model training


SiTGen was trained on an Intel(R) Xeon(R) Platinum 8470Q CPU and an NVIDIA GeForce RTX 5090 GPU (CUDA 12.6). Training proceeded in two stages, structure-only pretraining and fine-tuning on the MassSpecGym training set. During structure-only pretraining, each of the 4 million target structures was paired with reference structures from the background structure database (Fig. 2). References were selected using 2,048-bit Morgan fingerprints computed with RDKit and a Tanimoto threshold of 0.6. Up to 20 references were retained for each target, from which a fixed number was sampled at each iteration. Pretraining used a peak learning rate of 2 × 10−4 , a batch size of 128 and 30 epochs. Fine-tuning used the MassSpecGym MS/MS training and validation sets. For each query spectrum, candidates were retrieved from the in silico spectral database, which was constructed by predicting MS/MS spectra of the background molecular structure database collection using CFM-ID 4.0. Retrieved candidates were subsequently reranked and truncated to the top five reference structures (Fig. 2). Any reference structure identical to the target was excluded. Fine-tuning used a peak learning rate of 1 × 10−6 , a batch size of 64 and early stopping after five epochs without improvement in validation loss; training stopped at epoch 17. Throughout training, we used the OneCycleLR schedule40. Detailed training configurations are provided in Supplementary Table 3. The decoder was trained under the teacher-forcing paradigm41, outputting a probability distribution over the SMILES vocabulary at each decoding step. The training objective minimizes the negative log-likelihood (cross- entropy loss):

    [reconstructed] L = -(1/T) * sum_{t=1..T} log P(y_t | y_<t, S, m_prec, F, R; Theta)

where Theta denotes all model parameters. During inference, beam search generates candidate SMILES sequences: given beam width [symbol lost in extraction], the top [same symbol] candidates are retained at each decoding step until the EOS token is produced or the maximum length of 100 is reached.

To assess the contribution of each key component, we designed a series of ablation experiments using the fully fine-tuned model as the baseline. First, we quantified reference quality before and after reranking to evaluate the reranking mechanism. Second, for queries lacking high-quality matches, we compared the conditional use of in silico retrieval with retaining the best available experimental-library result. Finally, we systematically examined how the number and quality of reference structures affected generation performance.

### 2.4 Evaluation Metrics

Performance was assessed using exact-structure accuracy and two measures of structural similarity. Top-k accuracy was defined as the proportion of query spectra for which the target structure appears among the k highest-ranked generated candidates. Morgan-fingerprint Tanimoto similarity was computed from 2,048-bit fingerprints generated with RDKit; higher values indicate greater substructural similarity. We also reported the MCES distance implemented in MassSpecGym, a graph-edit-based measure for which lower values indicate closer structures33. Together, these metrics distinguish exact recovery from partial structural agreement.

> Figure 2. Training and generation with SiTGen. Structure-only pretraining pairs target molecules with structurally related reference structures. During fine-tuning, query spectra from MassSpecGym are searched against the in silico spectral database, and a LightGBM model is trained to rerank positive and negative reference pairs.

## 3. Results

### 3.1 Model performance

Large-scale in silico retrieval substantially expands the accessible reference space, but the resulting matches are not uniformly reliable. Prediction errors in in silico spectra and coincidental fragment-ion overlap can cause structurally unrelated molecules to receive elevated entropy-similarity scores. We therefore use entropy-based retrieval as an initial screening step rather than as a direct means of structure identification. Despite the variable structural relevance of individual matches, retrieval enriches the candidate pool for structurally related structures, as reflected by the increased mean Tanimoto similarity among the top 100 retrieved candidates (Supplementary Fig. 2C).

To further prioritize informative references within this enriched candidate pool, we applied a LightGBM-based reranker using complementary spectral and chemical features. Across 17,759 MassSpecGym test spectra, the reranker consistently improved the structural relevance of the retrieved references (Fig. 3A). Before reranking, the mean top-1 Tanimoto similarity was 0.121, and the mean best-of-five similarity was 0.188. Reranking a pool of 5,000 initial candidates increased these values to 0.280 and 0.367, respectively, while increasing the total retrieval time from 1.3 to 53 min. Because performance gains plateaued beyond 3,000 candidates, indicating diminishing returns relative to computational cost, we selected a 5,000-candidate pool for all subsequent experiments to prioritize reference coverage. Compared with baseline retrieval from the MassSpecGym experimental training set, the reranked in silico spectral database shifted the references-similarity distribution towards higher valuess: it reduced the prevalence of low-similarity matches and significantly increased the frequency of high-similarity reference structures (Fig. 3B).

We next evaluated whether improved reference quality translated into enhanced molecular generation. On the MassSpecGym test set, SiTGen achieved top-1 and top- 10 exact-structure accuracies of 9.48% and 18.74%, respectively (Table 1). The model also yielded corresponding top-1 and top-10 Tanimoto similarities of 0.35 and 0.45, alongside MCES distances of 14.27 and 10.47. These results exceeded the reported baselines inclouded in Table 1, including both purely de novo approaches and the template-enhanced MetGenX framework. The difference from MetGenX is consistent with a benefit from extending reference coverage beyond experimentally observed spectra. Although reference-enhanced methods can use retrieved experimental analogues, their performance may remain limited by the chemical diversity represented in existing spectral libraries, particularly under the MCES-based split, in which close structural neighbours are reduced. By constructing and refining a large-scale in silico spectral reference space, SiTGen partially addresses this coverage limitation and provides structural priors even when close experimental analogues are unavailable. Because exact test structures were removed from the training and retrieval resources, non-zero exact recovery under this split supports the ability of the framework to generate structures beyond direct target retrieval or memorization.

To compare the relative roles of in silico spectra, we evaluated direct model pretraining with the in silico spectral library and retrieval-based use of the same resource. Pretraining with predicted spectra did not adversely affect generation performance, but it was less effective than retrieval-based integration of the same information source (Supplementary Fig. 3). This difference may reflect the need for direct pretraining to learn from the global distribution of predicted spectra, in which accumulated simulation errors and deviations from experimental fragmentation patterns can introduce uncertainty. By contrast, retrieval-based use allows the model to access references selected for each query spectrum while preserving the spectrum-to-structure mapping learned from experimental data.

> Figure 3. (A) Comparison of reference quality before and after reranking for in silico retrieval on the MassSpecGym test set. (B) Density distribution of reference similarity on the MassSpecGym test set for reranked in silico-library retrieval and experimental training-library retrieval. (C) Effect of the number of references on model generation accuracy. (D) Comparison of generation accuracy across different reference sources. (E) Generation accuracy across different levels of maximum reference Tanimoto similarity. [Raster figure; no values in the text layer.]

**Table 1. Comparison of molecular generation results for different models on the MassSpecGym test set** (transcribed from the PDF text layer; the 'Reference' column gives the source of each baseline's numbers as printed, with row grouping inferred from the layout)

| Model | Top-1 Accuracy ↑ | Top-1 MCES ↓ | Top-1 Tanimoto ↑ | Top-10 Accuracy ↑ | Top-10 MCES ↓ | Top-10 Tanimoto ↑ | Reference |
|---|---|---|---|---|---|---|---|
| SMILES Transformer | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 | Bushuiev et al., 2024 (ref 33) |
| MIST + MSNovelist | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 | Bushuiev et al., 2024 (ref 33) |
| SELFIES Transformer | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 | Bushuiev et al., 2024 (ref 33) |
| Spec2Mol | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 | Bohde M et al., 2025 (ref 28) |
| MIST + Neuraldecipher | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 | Bohde M et al., 2025 (ref 28) |
| Random Generation | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 | Bohde M et al., 2025 (ref 28) |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 | Bohde M et al., 2025 (ref 28) |
| DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 | Bohde M et al., 2025 (ref 28) |
| MetGenX | 2.50% | 20.92 | 0.22 | 4.62% | 17.33 | 0.28 | Wang et al. 2026 (ref 30) |
| SiTGen | 9.48% | 14.24 | 0.35 | 18.74% | 10.48 | 0.45 | This work |

Note: the Reference-column cells are printed vertically spanning rows in the PDF ("Bushuiev et al., 2024" spans approximately the first three rows, "Bohde MM et al., 2025" the next rows, "Wang et al. 2026" the MetGenX row); the exact row spans are inferred. The prose of Sec. 3.1 gives SiTGen MCES as 14.27 (top-1) and 10.47 (top-10), which differs slightly from the table (14.24 / 10.48).

### 3.2 Effects of reference number, and quality

To understand the factors driving this performance, we evaluated how the quality and quantity of reference structures specifically influence generation accuracy. Reference structures from the reranked in silico spectral database spectral library yielded higher generation accuracy than references restricted to the experimental training library (Fig. 3D). This result indicates that expanding the accessible structural neighborhood improves generation, provided noisy in silico matches are filtered before decoding. Accuracy was higher when the maximum Tanimoto similarity among retrieved reference structures exceeded 0.6 (Fig. 3E), consistent with structurally closer references providing stronger constraints on the relevant chemical space. Reranking increased the proportion of queries with at least one high-similarity (≥ 0.6) reference structure from 4.4% to 34.3% (Supplementary Fig. 2D). Together, these findings indicate that the reranker can prioritize structurally informative reference structures for molecular generation. Reference quantity displayed a non-monotonic effect (Fig. 3C). Increasing the set from one to five reference structures was associated with higher accuracy, suggesting greater robustness to individual low-quality matches. Using more than five reference structures yielded little further benefit and increased inference costs.

Three representative examples illustrate how reference source can influence the generated structure (Table 2). For Query 10611, the training-set reference preserves isolated sulfur- and nitrogen-containing motifs but differs in its global scaffold, and the resulting prediction adopts an incorrect fused-aromatic topology. By contrast, the best reference retrieved from the in silico spectral library retains the target’s central aryl group, two sulfur-containing heteroaromatic rings and nitrogen-containing side chain; with this reference context, the model recovers the target structure exactly. Query 7324 is a more structurally complex example, combining multiple ring systems with thioether and amide linkages. Here, the training-set reference captures only localized functional groups, whereas the best in silico-library reference preserves more of the target’s global connectivity, particularly the linkages among the sulfur heterocycle, the triazole- or oxadiazole-like rings, and the terminal aromatic amide. Using this reference context, the generated candidate matches the target structure.

**Table 2. Representative generation examples from the test set.** Columns: No; Target; MassSpecGym training set (Best Retrieved Reference, Best Generated Structure); In silico (Best Retrieved Reference, Best Generated Structure). Rows: queries 10611, 2061, 7324. [Structure images only; not reproducible as text.]

### 3.3 Generalization on external PFAS dataset

To evaluate whether SiTGen generalizes beyond the metabolite-oriented chemical space of MassSpecGym, we tested the framework on a 300-compound PFAS benchmark previously adopted for MSGo26. The model received no PFAS-specific training or fine-tuning, and only one benchmark structure was present in the SiTGen training data. Retrieval against the MassSpecGym training library yielded low- similarity matches for most PFAS spectra: only 11.34% achieved a maximum spectral- similarity score above 0.7, whereas 63.33% scored below 0.5 (Supplementary Fig. 4).

Following the MSGo evaluation protocol, candidates were filtered using a ±5 mDa precursor-ion mass constraint. Evaluated independently, SiTGen achieved top-1 and top-10 exact-structure accuracies of 39.33% and 65.67%, respectively (Fig. 4A), compared with the 48.00% and 80.07% reported for MSGo. Although SiTGen showed lower accuracy than MSGo on this PFAS benchmark, it recovered a considerable proportion of the target structures despite minimal training-set overlap and the absence of PFAS-specific optimization. These results indicate that reference-guided generation using an in silico spectral library can be applied to highly fluorinated compounds without domain-specific training, while models trained specifically for PFAS retain an advantage on this benchmark.

### 3.4 Validation using Orbitrap PRM spectra

To further evaluate SiTGen using experimental data, we used 100 high-resolution Orbitrap PRM spectra acquired from psychoactive compound standards (detailed structural information is provided in Supplementary Fig. 4). After reranking, direct retrieval from the in silico spectral database provided limited exact-structure identification performance: after reranking, the retrieved reference structures achieved top-1 and top-10 exact-structure accuracies of 4% and 22%, respectively (Fig. 4B). In comparison, SiTGen achieved top-1, top-3, top-5, and top-10 accuracies of 43%, 62%, 71%, and 80%, respectively (Fig. 4C). These results indicate that reference-guided generation can combine information from the retrieved structures, query spectrum and molecular formula, yielding higher exact-structure accuracy than direct retrieval. Performance also varied with collision energy. The highest accuracies were observed at 30 eV, reaching 48% at top-1 and 88% at top-10, whereas lower performance was observed at 35 eV (36% at top-1; 64% at top-10). This pattern may reflect a balance between precursor- and fragment-ion information at moderate collision energy.

Ohmefentanyl provides an illustrative example of the reference-guided generation process (Fig. 4D–F). None of the top five retrieved reference structures exactly matched the target, with Tanimoto similarities ranging from 0.166 to 0.561. Nevertheless, SiTGen generated the correct structure at rank 1, and the corresponding PRM spectrum showed visual agreement with the reference spectrum retrieved from mzCloud. This example indicates that complementary structural information from multiple partially similar references can support correct structure generation.

> Figure 4. External evaluation on PFAS and Orbitrap PRM spectra. (A) Exact-structure accuracy on the 300-compound PFAS benchmark. SiTGen was evaluated with a ±5 mDa precursor-ion mass filter; MSGo, CFM-ID and SIRIUS values are from Yu et al26. (B) Top-k exact-match accuracy of reference structures retrieved and reranked from the in silico spectral database for 100 Orbitrap PRM spectra. Boxes summarize the four collision energies (20, 25, 30 and 35 eV). (C) Top-k exact-structure generation accuracy for the same spectra. (D) Five reference structures retrieved for a representative Ohmefentanyl spectrum; red labels show Morgan-fingerprint Tanimoto similarity to the target. (E) Correct Ohmefentanyl structure generated as the Top-1 prediction by SiTGen. (F) Mirror comparison between the selected Ohmefentanyl PRM spectrum and the reference spectrum retrieved from mzCloud.

## 4. Discussion and Conclusion

Reference-guided de novo molecular generation is an emerging direction in computational mass spectrometry. Drawing on the retrieval-augmented generation (RAG) paradigm42, this approach can reduce unsupported generation by introducing external structural priors. However, existing retrieval-enhanced methods are limited by the scale and coverage of high-quality experimental spectral libraries, which restrict their applicability across the diverse chemical space encountered in real-world data. SiTGen partially addresses this coverage limitation by using an in silico spectral database as an expanded source of structural priors.

Rather than training the generator directly on predicted spectra, which may transfer simulation-specific errors into the spectrum-to-structure mapping, SiTGen restricts their use strictly to retrieval and reranking. Flash Entropy Search rapidly narrows the large-scale in silico spectral database to a tractable candidate set enriched with potentially informative reference structures, after which molecular-formula compatibility, precursor-ion mass error, peak matching, and neutral-loss evidence are integrated to prioritize the most informative references. On MassSpecGym, reranking increased the proportion of queries containing at least one highly similar reference structure (Tanimoto similarity ≥ 0.6) from 4.4% to 34.3%, and higher reference similarity was associated with improved generation accuracy. External evaluations on chemically distinct PFAS compounds and experimentally acquired Orbitrap PRM spectra further support the applicability of SiTGen across chemical spaces that are weakly represented in the training data. Because the in silico spectral library is maintained as an external retrieval resource, its reference space can be expanded computationally or specialized for particular chemical domains without requiring the acquisition of additional experimental reference spectra or retraining of the generative model.

Despite these advances, several limitations remain. The quality of the retrieved references depends on the coverage and fidelity of the in silico spectral library, and prediction errors may persist after reranking. The current framework is limited to protonated spectra, does not account for stereochemistry, requires a known molecular formula, and introduces additional computational cost during large-scale reranking. Nevertheless, SiTGen demonstrates a practical strategy for incorporating large-scale in silico spectral libraries into retrieval-augmented molecular generation. By using predicted spectra as a searchable reference library and prioritizing retrieved candidates before generation, the framework expands the available reference space while accommodating prediction errors inherent to in silico spectral libraries. These findings suggest that retrieval-augmented generation can provide a useful route for extending MS/MS structure elucidation beyond the coverage of experimental spectral libraries and for making more reliable use of predicted spectral information.

## Supporting information

Supplementary Information is available for this paper. It includes additional methods, dataset descriptions, implementation details, supplementary analyses, ablation studies, and additional validation results supporting the conclusions of this work.

## Data availability

The MassSpecGym training, validation, and test sets used in this study follow the original official split assignment without reassignment of samples: https://huggingface.co/datasets/roman-bushuiev/MassSpecGym. The datasets generated and used in this study, including the in silico spectral library, reference- augmented datasets, and pretrained model checkpoint, are available at the SiTGen dataset repository: https://huggingface.co/datasets/ybxiang/SiTGen.

## Code availability

The source code for SiTGen, including model training, inference, retrieval, reranking, and evaluation pipelines, is publicly available at: https://github.com/Bitsinb/SiTGen.

Additional notes from the repository (https://github.com/Bitsinb/SiTGen, README fetched 2026-10-09; not part of the paper): the generator uses six Transformer layers, hidden size 512, eight heads, feed-forward width 2048, 41-token vocabulary; assets are a generator checkpoint (examples/best_model.pt) and the in silico library (examples/library.json), distributed separately; the LightGBM reranker (model/lgbm_reranker.pkl) is in the repo; reranker is a LightGBM LambdaRank model. configs/inference.json sets beam_width 10, max_references 5, max_spectrum_peaks 100. README section "License and data availability" says "No source-code license is currently included", while the GitHub API reported an MIT licence for the repository on 2026-10-09 (conflicting; check before reuse).

---

# Supplementary Information (converted from the .docx; equation objects lost)


## Supplementary Figures

### 1.1 Supplementary Figures 1 | Statistical comparison of pretraining data, training data, test data, and generated in silico spectra database

Supplementary Figures 1: (A) UMAP visualization of molecular representations from the pretraining and fine-tuning datasets. (B) Distribution of maximum Tanimoto similarities between MassSpecGym training set and test set. (C) Optimization of the entropy similarity threshold for spectral retrieval. Self-retrieval on the MassSpecGym training set. The retention rate and proportion of positive matches are shown as functions of the entropy threshold. A threshold of 0.75 (green line) was selected to balance retrieval coverage and reference reliability. (D) Density distribution of cosine similarities between in silico and experimental MS/MS spectra for the same structures. A random subset of 1,000 compounds with both experimental and predicted spectra available was selected for comparison. The mean cosine similarity between paired spectra was 0.3413.

### 1.2 Supplementary Figures 2 | Feature importance analysis and performance evaluation of the in silico spectral database search result reranking model.

Supplementary Figures 2: (A) SHAP analysis showing the contribution of individual features to the LightGBM reranker prediction. (B) Feature importance ranking based on split counts in the LightGBM model. (C) Comparison of candidate prioritization strategies based on retrieved structural similarity. LightGBM reranking preferentially promotes structurally relevant candidates compared with direct in silico retrieval and random ranking. (D) Enrichment of correct candidates after reranking. The proportion of candidates containing the correct molecular structure increases substantially after reranking across different top-k retrieval settings.

### 1.3 Supplementary Figure 3 | Effect of different utilization strategies of in silico spectra database on model performance.

Supplementary Figure 3: (A) Validation loss curves under different utilization strategies. Models were trained using experimental training-set references without in silico spectral libraries(Training set), in silico spectral libraries used only for pretraining (In silico pretrain), and in silico spectral libraries combined with spectral retrieval and reranking for reference selection (in silico search). Direct training with experimental references, in silico spectra database pretraining, and retrieval-based reference selection represent progressively enhanced utilization of in silico spectral information. (B) Top-k generation accuracy under different in silico spectra database utilization strategies. While in silico spectral pretraining expands the accessible chemical space, retrieval and reranking of informative references are required to achieve optimal molecular generation performance.

### 1.4 Supplementary Figure 4 | Chemical and spectral similarity between the external PFAS dataset and the training space.

Supplementary Figure 4: (A)Distribution of the maximum molecular Tanimoto similarity between PFAS molecules and molecules in the training dataset. The low structural similarity indicates that the PFAS dataset represents a largely unexplored chemical space relative to the training molecules.  (B)Distribution of the maximum spectral entropy similarity between PFAS spectra and the reference spectra in the training space. Despite limited structural overlap, spectral retrieval identifies related molecular patterns, enabling reference-guided generation for external compounds.

## Supplementary tables

### 2.1 Supplementary Tables 1 | Parameter settings for SiTGen

Global Transformer configuration

| Parameter | Value |
|---|---|
| Model dimension (d_model) | 512 |
| Feed-forward dimension (d_ff) | 2048 |
| Query/key dimension(d_k) | 64 |
| Value dimension (d_v) | 64 |
| Number of encoder layers | 6 |
| Number of decoder layers | 6 |
| Number of attention heads | 8 |
| SMILES vocabulary size | 41 |
| Dropout rate | 0.1 |
| MS/MS fragment peaks(N) | 100 |
| Activation function | GELU |
| Normalization | Pre-LayerNorm |
| Parameter initialization | Kaiming initialization |
| SMILES vocabulary | <PAD>, <SOS>, <EOS>, 0,1,2,3,4,5,6,7,8,9, H, C, N, O, F, P, S, Cl ,Br ,I ,Si , '[',']','(',')',',','%','+','=','-','#','.',h, c ,n ,o ,p ,s |

### 2.2 Supplementary tables 2 | Parameter breakdown

Architecture and parameter breakdown of SiTGen

| Component | Layer | Parameters | Percentage |
|---|---|---|---|
| Spectrum embeddings |  |
| Spectrum intensity embedding () | 1 | 132096 | 0.220% |
| Sinusoidal m/z encoding () | - | 0 | 0.000% |
| Precursor-ion token construction () | - | 0 | 0.000% |
| Spectrum embeddings subtotal | - | 132096 | 0.220% |
| Spectrum Transformer encoder |  |
| Encoder self-attention () | 6 | 6291456 | 10.464% |
| Encoder FFN  (512) | 6 | 12582912 | 20.928% |
| Encoder LayerNorms | 6*2 | 12288 | 0.020% |
| Spectrum Transformer encoder subtotal | - | 18886656 | 31.412% |
| SMILES embedding |  |
| SMILES token embedding  () | - | 20992 | 0.035% |
| Molecular-formula projection  () | - | 134656 | 0.224% |
| SMILES embedding subtotal | - | 155648 | 0.259% |
| Reference Transformer encoder |  |
| Reference self-attention  (101) | 3 | 3145728 | 5.232% |
| Reference FFN  (512) | 3 | 6291456 | 10.464% |
| Reference LayerNorms | 2*3 | 6144 | 0.01% |
| Reference Transformer encoder subtotal | - | 9443328 | 15.706% |
| Main Transformer decoder |  |
| Decoder masked self-attention  (152) | 6 | 6291456 | 10.464% |
| Reference cross-attention | 6 | 6291456 | 10.464% |
| Spectrum cross-attention | 6 | 6291456 | 10.464% |
| Decoder FFN  (512) | 6 | 12582912 | 20.928% |
| Decoder LayerNorms | 6 | 24576 | 0.041% |
| Main Transformer decoder | - | 31481856 | 52.361% |
| Entire model | - | 60124713 | 100.000% |

### 2.3 Supplementary tables 3 | Training hyperparameters

Training hyperparameters

| Parameter | Pre-training | Fine-tuning |
|---|---|---|
| Trainable modules | Decoder and reference encoder | Full model |
| Batch size | 64 | 32 |
| Maximum epochs | 20 | 40 |
| Optimizer | AdamW | AdamW |
| Maximum learning rate |  |  |
| Initial learning rate |  |  |
| Weight decay |  |  |
| Adam | 0.9 | 0.9 |
| Adam | 0.98 | 0.98 |
| Adam epsilon |  |  |
| LR scheduler | OneCycleLR | OneCycleLR |
| LR annealing | Cosine | Cosine |
| Warm-up proportion | 5% | 5% |
| Final learning rate |  |  |
| Loss function | Cross-entropy | Cross-entropy |
| Mixed precision | bfloat16 | bfloat16 |
| Early stopping | - | Patience 10 |
| Random seed | 42 | 42 |

### 2.4 Supplementary tables 4 | Retrieval and reference sampling parameters (LightGBM)

Retrieval and reference sampling parameters

| Parameter | Value | Description |
|---|---|---|
| Search algorithm | FlashEntropySearch hybrid search | - |
| MS2 tolerance | 0.01 Da | - |
| Entropy score threshold | 0.1 | - |
| Positive reference number | 10 | - |
| High-negative reference number | 5 | High entropy similarity but low Tanimoto similarity |
| Random-negative reference number | 5 | Random negative |
| m/z-negative reference number | 5 | Precursor-close negatives |
| Positive reference threshold | Tanimoto ≥0.6 | - |
| Negative reference threshold | Tanimoto <0.3 | - |
| Molecular fingerprint | Morgan fingerprint | - |
| Fingerprint size | 2048 | - |

### 2.5 Supplementary tables 5 | LightGBM reranking dataset construction

dataset construction

| Parameter | Value |
|---|---|
| Ranking algorithm | LightGBM Ranker |
| Label type | graded relevance |
| Label number | 3 levels |
| Label 2 | Tanimoto ≥0.8 |
| Label 1 | 0.6≤Tanimoto<0.8 |
| Label 0 | Tanimoto<0.6 |
| Peak tolerance | 0.01Da |
| Neutral loss tolerance | 0.01Da |

### 2.6 Supplementary tables 6 | Feature engineering details

Feature engineering details

| Feature | Description | Feature num |
|---|---|---|
| Peak matched count | - | 1 |
| Peak matched low, mid, high | Low:, Mid:, High: | 3 |
| Peak mean, mean abs error scaled | - | 2 |
| Peak query, ref peak count | - | 2 |
| Peak matched ratio query, ref | - | 2 |
| Neutral-loss matched count | - | 1 |
| Neutral-loss matched low, mid, high | Low:, Mid:, High: | 3 |
| Neutral-loss mean, mean abs error scaled | - | 2 |
| Neutral-loss query, ref peak count | - | 2 |
| Neutral-loss matched ratio query, ref | - | 2 |
| Elemental difference features | Diff and abs diff | 22 |
| Double bond equivalent (DBE) features(query DBE, ref DBE ,DBE , abs DBE) | Where | 4 |
| Precursor signed, abs, abs scaled error | - | 3 |
| Total | 49 |

### 2.7 Supplementary tables 7 | LightGBM reranker training hyperparameters

LightGBM hyperparameters

| Hyperparameter | Value |
|---|---|
| Framework | LightGBM |
| Boosting type | GBDT |
| Learning rate | 0.03 |
| Number of boosting rounds | 3000 |
| Early stopping rounds | 150 |
| Number of leaves | 31 |
| Minimum child samples | 30 |
| Row subsampling ratio | 0.8 |
| Feature subsampling ratio | 0.8 |
| Label gain | [0,1,2] |
| Random seed | 42 |

### 2.8 Supplementary tables 8 | FlashEntropy reranking search parameters

reranking search parameters

| Parameter | Value |
|---|---|
| Search algorithm | FlashEntropySearch hybrid search |
| Pre-reranking candidates | 5000 |
| Final candidates | 10 |
| Entropy similarity threshold | 0.1 |
| MS/MS mass tolerance | 0.01Da |

<!-- Source: https://arxiv.org/abs/2510.26715v1 (v1, 30 Oct 2025; only version as of fetch), exact-version HTML https://arxiv.org/html/2510.26715v1 via reading-list convert_papers.py (HTML edition verified against the PDF); fetched 2026-11-19. No venue stated (preprint, Matterworks Inc.). References removed; figure image tags removed (captions kept; figures are in reading-list markdown/2025-asher-lsm-ms2-spectrum-foundation-model/assets). -->
# LSM-MS2: A Foundation Model Bridging Spectral Identification and Biological Interpretation

Gabriel Asher
<a id="id1"></a><sup>†</sup><sup>†</sup>thanks: Equal contribution.
  
Devesh Shah<a id="footnotex1"></a><sup>1</sup><sup>1</sup>footnotemark: 
1

Affiliation: <span data-e style="font-weight:bold">Amy A. Caudy</span>

  
Luke Ferro

  
Léa Amar

  
Ana S. H. Costa

  
Thomas Patton

Affiliation: <span data-e style="font-weight:bold">Niall O’Connor</span>

  
Jennifer M. Campbell

  
Jack Geremia

Affiliation: Matterworks, Inc.

Affiliation: {gabriel, devesh}@matterworks.ai

<a id="abstract1"></a>

###### Abstract

A vast majority of mass spectrometry data remains uncharacterized, leaving much of its biological and chemical information untapped. Recent advances in machine learning have begun to address this gap, particularly for tasks such as spectral identification in tandem mass spectrometry data. Here, we present the latest generation of LSM-MS2, a large-scale deep learning foundation model trained on millions of spectra to learn a semantic chemical space. LSM-MS2 achieves state-of-the-art performance in spectral identification, improving on existing methods by 30% in accuracy of identifying challenging isomeric compounds, yielding 42% more correct identifications in complex biological samples, and maintaining robustness under low-concentration conditions. Furthermore, LSM-MS2 produces rich spectral embeddings that enable direct biological interpretation from minimal downstream data, successfully differentiating disease states and predicting clinical outcomes across diverse translational applications.

<a id="S1"></a>

## 1 Introduction

Mass spectrometry coupled with liquid chromatography (LC–MS) offers a dense view of the molecular state of biological systems. This state captures metabolomic shifts invisible to other tools like sequencing or immunoassays &#91;<a href="#bib.bib1">1</a>, <a href="#bib.bib2">2</a>, <a href="#bib.bib3">3</a>&#93;. Yet, the sparse, heterogeneous, and unstructured nature of LC–MS data limits its broader utility in scientific discovery &#91;<a href="#bib.bib4">4</a>, <a href="#bib.bib5">5</a>, <a href="#bib.bib6">6</a>&#93;.

Machine learning (ML) on tandem mass spectrometry (MS/MS or MS2) provides a framework to analyze this high-dimensional and unstructured data&#91;<a href="#bib.bib7">7</a>, <a href="#bib.bib8">8</a>&#93;. Over the past decade, ML work has focused on improving chemical structure identification from MS/MS spectra (spectral identification) and demonstrating its effectiveness in annotating complex spectra &#91;<a href="#bib.bib9">9</a>, <a href="#bib.bib10">10</a>, <a href="#bib.bib11">11</a>, <a href="#bib.bib12">12</a>&#93;. However, the broader potential of ML-driven MS2 models for biological applications—such as disease detection, metabolomic profiling, and mechanistic analysis—remains largely underexplored, especially when only limited task-specific data are available.

Foundation models offer a solution through learning rich, generalizable representations from large datasets, enabling multiple downstream tasks with minimal fine-tuning &#91;<a href="#bib.bib13">13</a>, <a href="#bib.bib14">14</a>&#93;. Analogous to natural language models that learn linguistic semantics &#91;<a href="#bib.bib15">15</a>&#93;, foundation models for MS2 data aim to learn the chemical semantics encoded in spectral patterns. Through training on large spectral datasets, these models can learn to generalize across instruments, molecules, and analytical tasks, often outperforming task-specific approaches. Previous foundation models for MS/MS &#91;<a href="#bib.bib16">16</a>, <a href="#bib.bib17">17</a>, <a href="#bib.bib18">18</a>&#93; have laid important groundwork; here, we present the latest generation of our patented Large Spectral Model for MS2 (LSM-MS2)&#91;<a href="#bib.bib19">19</a>, <a href="#bib.bib20">20</a>&#93; and advance this line of work with two key contributions:

<ol>
<li>1.

Establish a new state of the art in spectral identification, emphasizing improved differentiation of key biologically relevant isomers from standard MS/MS spectra.

</li>

<li>2.

Demonstrate that embeddings from the foundation model enable biologically meaningful interpretation, by-passing conventional MS workflows like feature detection and manual spectral annotation.

</li>

</ol>

<a id="S2"></a>

## 2 Background and Related Work

Tandem mass spectrometry is a core analytical technique that provides molecular-level insights into a wide range of applications from drug discovery and clinical diagnostics to agriculture and environmental science &#91;<a href="#bib.bib21">21</a>&#93;. Each MS2 spectrum captures how a molecule fragments under controlled conditions, with precursor and fragment ions measured at single–part-per-million (ppm) mass accuracy &#91;<a href="#bib.bib22">22</a>&#93;.

Historically, MS2 data have been valuable in MS-based omics workflows which match experimental spectra to reference libraries of known compounds &#91;<a href="#bib.bib23">23</a>&#93;. This process underlies most conventional analysis pipelines such as those used in Compound Discover &#91;<a href="#bib.bib24">24</a>&#93;, Global Natural Products Social Molecular Networking (GNPS) &#91;<a href="#bib.bib25">25</a>&#93;, and MZmine &#91;<a href="#bib.bib26">26</a>&#93;. However, despite decades of progress, traditional library-based approaches have reached a practical ceiling. Recent estimates suggest that over 87% of spectra in the GNPS repository remain unidentified despite rapid expansion of public spectral libraries &#91;<a href="#bib.bib27">27</a>, <a href="#bib.bib5">5</a>, <a href="#bib.bib28">28</a>&#93;. This identification gap arises from many key factors including: library incompleteness and limited coverage of chemical space; experimental variability (e.g. collision energy and instrument type); fragmentation diversity from similar molecules; spectral leakage; and noisy peaks that obscure informative signals &#91;<a href="#bib.bib29">29</a>, <a href="#bib.bib30">30</a>, <a href="#bib.bib21">21</a>&#93;.

To address these limitations, hybrid computational tools (e.g. SIRIUS &#91;<a href="#bib.bib31">31</a>&#93;, MIST &#91;<a href="#bib.bib9">9</a>&#93;, MIST-CF &#91;<a href="#bib.bib10">10</a>&#93;) combine rule-based fragmentation methods with machine learning to improve identification performance. These approaches often leverage probabilistic fragmentation trees alongside supervised graph neural networks or ensemble classifiers to predict molecular formulas or substructures. The rapid growth of these computational tools has also motivated the development of public benchmarks for systematic comparison, such as MassSpecGym &#91;<a href="#bib.bib32">32</a>&#93; and CASMI &#91;<a href="#bib.bib33">33</a>&#93;.

For many scientists, analyte identification is only a single step toward answering broader biological questions. Researchers often acquire MS/MS data from small sample sets (fewer than a thousand) across diverse biological and experimental conditions (e.g., disease cohorts, time points, or clinical variables). This data is then used to uncover the molecular differences underlying these conditions. Running MS/MS on each sample can generate hundreds of thousands of spectra — only a small fraction of which can be confidently annotated &#91;<a href="#bib.bib5">5</a>&#93;. Researchers then aim to draw biological conclusions from this sparse subset of labeled spectra to detect patterns or differences between experimental groups.

In recent years, several foundation models have been created to address the challenges of analyzing large-scale MS/MS datasets. Models such as Casanova &#91;<a href="#bib.bib16">16</a>&#93;, DreaMS &#91;<a href="#bib.bib17">17</a>&#93;, and ICEBERG &#91;<a href="#bib.bib18">18</a>&#93; have set state-of-the-art performance on spectral identification and generative benchmarks, employing varied training approaches including self-supervised pretraining, autoregressive learning, and geometric deep learning. These methods combine large-scale learning techniques with domain knowledge to capture fragmentation patterns that generalize across chemical classes, instruments, and MS acquisition conditions.

Among these, Casanova and DreaMS represent the closest precedents to our work. Casanova has been analyzed in the context of biological applications &#91;<a href="#bib.bib34">34</a>&#93;, however, its scope is limited to proteomics, which constrains its broader applicability to molecular omics. DreaMS, in contrast, focuses on small molecules and was trained on a chemical space similar to ours; yet it falls short of LSM-MS2 in spectral retrieval performance and does not demonstrate downstream biological interpretation. A follow-up study on ICEBERG &#91;<a href="#bib.bib35">35</a>&#93; explored the value of generative identification for biological problems, yet its explanatory power is restricted to a subset of predefined analytes of interest. While valuable for the final stages of biological discovery, these limitations motivate the development of models like LSM-MS2, which aim to provide versatile embeddings that can independently support both identification and direct biological interpretation without spectral annotation across diverse domains.

<a id="S3"></a>

## 3 Methods

LSM-MS2 is a transformer-based foundation model trained on millions of MS/MS spectra. The training objective is designed to maximize separation in spectral space, producing a chemically meaningful embedding representation that generalizes across analytes, experimental conditions, and subproblems. In this paper we focus on evaluating only two primary domains of performance: spectral identification and biological interpretation.

<a id="S3.SS1"></a>

### 3.1 Spectral Identification

Spectral identification measures how well a model matches an experimental ("test") spectrum to those from known reference compounds. We compute a similarity score between each test spectrum and all reference embeddings in a curated library, rank the top matches, and quantify performance using standard retrieval metrics. To ensure a fair comparison and isolate LSM-MS2’s algorithm and training effects, all methods are evaluated using the same reference library and retrieval pipeline.

<a id="S3.SS1.SSS1"></a>

#### 3.1.1 Comparative Methods

We benchmark LSM-MS2 against the following methods:

<span data-e style="font-style:italic">Cosine Similarity:</span> The conventional approach in MS/MS identification, where the raw test spectrum is directly compared to each reference spectrum using cosine similarity. This approach forms the computational backbone of most non–machine-learning spectral matching tools. We use the MatchMS modified cosine implementation &#91;<a href="#bib.bib36">36</a>&#93;.

<span data-e style="font-style:italic">DreaMS &#91;<a href="#bib.bib17">17</a>&#93;:</span> The current state-of-the-art deep learning model for spectral identification. We evaluate the DreaMS fine-tuned checkpoint <span data-e style="font-style:italic">embedding&#95;model.ckpt</span> &#91;<a href="#bib.bib37">37</a>&#93; in an embedding-based retrieval setting, using cosine similarity between embedded spectra from the reference library.

<a id="S3.SS1.SSS2"></a>

#### 3.1.2 Reference Library

Our reference library comprises 1.8 million high-quality spectra corresponding to 99 thousand unique analytes. All entries were curated, quality-controlled, and merged across multiple public and internal sources. Full details of the library can be found in Appendix <a href="#A1">A</a>.

<a id="S3.SS1.SSS3"></a>

#### 3.1.3 Benchmarking Datasets

We evaluate spectral identification across three complementary datasets (full dataset and acquisition details are provided in Appendix <a href="#A1">A</a>):

<span data-e style="font-style:italic">MassSpecGym &#91;<a href="#bib.bib32">32</a>&#93;:</span> The most comprehensive public benchmark for MS/MS data, containing 231 thousand high-quality spectra spanning 29 thousand analytes. Minor data curation steps are detailed in Section <a href="#S4.SS1">4.1</a>.

<span data-e style="font-style:italic">MWX-Isomers (Internal Benchmark):</span> A targeted dataset of 61 biologically relevant isomers across 22 isomer groups, collected to assess isomeric discrimination for analytes underrepresented in MassSpecGym. Only constitutional isomers were included, since stereoisomers cannot be reliably distinguished using MS data.

<span data-e style="font-style:italic">NIST Dilution Series:</span> A NIST SRM 1950 human plasma dilution series used to evaluate performance in a biologically complex medium, encompassing a wide dynamic concentration range and realistic signal-to-noise conditions. We collected 84 samples with RP and HILIC methods in positive and negative modes at 7 dilutions (1:10, 1:20, 1:30, 1:40, 1:80, 1:120, and 1:160). Additionally, Thermo Acquire-X was collected for each method and mode at a 1:10 dilution.

<a id="S3.SS1.SSS4"></a>

#### 3.1.4 Retrieval Metrics

We quantify performance using two complementary retrieval metrics:

<span data-e style="font-style:italic">Top-K Accuracy (Acc.):</span> Measures the fraction of test spectra correctly identified within the top K library matches. Consistent with the definition of <span data-e style="font-style:italic">Hit Rate @ K</span> in MassSpecGym &#91;<a href="#bib.bib32">32</a>&#93;. Scores range from 0 to 1, with 1 indicating perfect retrieval.

<span data-e style="font-style:italic">Top-K Maximum Common Edge Subgraph (MCES) Distance:</span> Measures structural similarity between predicted and ground-truth molecular graphs as an edit distance—the minimum number of edges to remove from both graphs to achieve isomorphism. Scores of 0 indicate identical structures, with higher values reflecting greater dissimilarity. Computed using myopicMCES (threshold=15).

<a id="S3.SS2"></a>

### 3.2 Biological Interpretation

To evaluate the utility of LSM-MS2 embeddings for biological applications, we focused on publicly available studies that provide both MS/MS data and accompanying metadata. For modeling, each spectrum within a file is first encoded using LSM-MS2. We then apply an aggregation strategy to combine these individual spectrum embeddings into a single sample-level embedding that represents the corresponding file, and thus, biological sample. These sample-level embeddings serve as input features for conventional machine learning models to answer the specific biological question associated with each dataset.

The composition of the datasets, the nature of the downstream tasks, the evaluation metrics, and success criteria are defined by the independent studies themselves. We provide detailed descriptions of these characteristics for each biological study in the corresponding sections below.

<a id="S4"></a>

## 4 Evaluating Spectral Identification

Tandem mass spectrometry datasets are most commonly used for spectral identification. In this section, we evaluate this task across multiple benchmarks, comparing LSM-MS2 to current state-of-the-art methods. To highlight the algorithmic and training advantages of LSM-MS2, all methods are evaluated using the same reference library and retrieval pipeline (see Section <a href="#S3">3</a>).

<a id="S4.SS1"></a>

### 4.1 MassSpecGym

We first evaluated our model on MassSpecGym. During pre-processing, we removed 5,272 spectral duplicates, leaving 225,832 spectra for evaluation. We also identified 272 spectra where the provided InChIKeys did not match those generated from the associated isomeric SMILES; these were recalculated to ensure consistency. Following MassSpecGym’s precedent, evaluation was performed on the resulting 28,923 analytes defined by unique 2D InChIKeys.

<a id="S4.T1"></a>

Table 1: Retrieval results on the MassSpecGym benchmark. “Per Spectrum” metrics are calculated across all spectra in the test set, whereas “Per Analyte” metrics are obtained by averaging results across spectra of each analyte prior to aggregation. The maximum achievable accuracies, constrained by reference library coverage, are 0.785 (per spectrum) and 0.823 (per analyte)

<a id="S4.T1.5"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td colspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

Per Spectrum

(<code data-m>N</code> = 225,832 spectra)
</td>
<td colspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

Per Analyte

(<code data-m>N</code> = 28,923 analytes)
</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Top-1 Acc. <code data-m>\uparrow</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Top-5 Acc. <code data-m>\uparrow</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Top-1 MCES <code data-m>\downarrow</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Top-1 Acc. <code data-m>\uparrow</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Top-5 Acc. <code data-m>\uparrow</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Top-1 MCES <code data-m>\downarrow</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Cosine Similarity</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.725</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.768</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">3.47</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.795</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.815</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">2.69</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">DreaMS</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.726</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.770</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3.52</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.794</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.817</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2.67</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">LSM-MS2 (Ours)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.739</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.774</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">3.31</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.804</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.820</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">2.47</span></td></tr>
</table>

Performance is reported on both a per-spectrum and per-analyte basis (Table <a href="#S4.T1">1</a>). A key consideration is that retrieval-based spectral identification is constrained by the content of the reference library. This truism limits the maximum achievable accuracy to 0.785 per spectrum and 0.823 per analyte. We define this gap between previous best-performing method and the library-constrained maximum accuracy as the "remaining possible annotations". In this analysis, LSM-MS2 achieves a Top-1 Spectral Accuracy of 0.739—corresponding to 94% of the maximum achievable accuracy and representing a 2% improvement over prior methods—establishing it as the new state of the art. This performance gain accounts for 22% of the remaining possible annotations. Furthermore, LSM-MS2 achieves a lower Top-1 MCES Distance than prior methods, indicating that when false positives occur, it retrieves analytes that are more chemically similar to the ground truth — reflecting a better-learned chemical space.

A second critical factor in assessing the performance of spectral identification is the proper handling of false positives. In scoring-based methods, the goal is to select a threshold that distinguishes true positives from false positives, but this threshold can vary significantly between the score distributions in different retrieval methods. We thus evaluate the separation between the distributions of true and false positives on MassSpecGym using ROC curves, which plot the true positive rate (TPR) against the false positive rate (FPR) across all scoring thresholds. The resulting area under the curve (AUC) is 0.950, 0.965, and 0.972 for Cosine Similarity, DreaMS, and LSM-MS2, respectively, indicating that LSM-MS2 achieves the best separation between TPR and FPR. The full analysis and ROC curves are provided in Appendix <a href="#A2">B</a>.

<a id="S4.SS2"></a>

### 4.2 MWX-Isomers

One of the major challenges in spectral identification is the differentiation of isomeric compounds. Although these compounds are chemically similar and share identical formulae, they can have distinct functional roles and participate in different biological pathways. Isomers share an identical precursor mass and often produce highly similar fragmentation patterns. In conventional approaches, this large number of shared peaks among related compounds tends to saturate heuristic scoring methods, making it difficult to distinguish among isomers. A comparable limitation arises in machine learning models for MS2, where subtle intensity differences or fragment shifts between isomers often fall below the model’s discriminative threshold, leading to overlapping clusters in the learned embedding space.

Balanced performance across isomer groups is critical. It is a common misconception that achieving a top-1 accuracy of 1.0 on a single analyte is meaningful if its corresponding isomer has a much lower accuracy. Genuine isomeric discrimination requires that all unique members of an isomer group are correctly identified; otherwise, the model has not truly learned to separate the isomers.

<a id="S4.F1"></a>

<a id="S4.F1.sf1"></a>


(a) 

<a id="S4.F1.sf2"></a>


(b) 

Figure 1: Comparison of model performance on the MWX-Isomers dataset. LSM-MS2 significantly outperforms previous methods on this dataset, in both a cumulative per-analyte stance, as well as per isomer groups.
(a) Overall per-analyte identification accuracy across all 61 biological isomers. In cases of tied top-1 accuracy for an analyte, each model achieving the tie receives one point, resulting in a cumulative total exceeding 61.
(b) Per-group distribution of top-1 accuracies across all 22 isomeric groups in the dataset.

We evaluate LSM-MS2 on a curated set of 61 biologically relevant isomers. Despite using no explicit isomer-focused contrastive supervision during training, LSM-MS2 outperforms previous state-of-the-art methods (Figure <a href="#S4.F1.sf1">1(a)</a>), correctly predicting nearly 30% more analytes with higher top-1 accuracy than both Cosine Similarity and DreaMS. This analysis was conducted on the MWX-Isomers dataset, as unique exemplars of single isomers within the isomer groups of interest were either absent or represented by very few spectra in MassSpecGym. For completeness, detailed per-analyte results are provided in Appendix <a href="#A3">C</a>, including performance on available MassSpecGym data.

In Figure <a href="#S4.F1.sf2">1(b)</a>, we evaluate group-level isomeric performance by averaging top-1 accuracy across all analytes within each group. Among our 61 selected isomers, there are 22 isomer groups. LSM-MS2 outperforms other methods on these grouped metrics by 10%, demonstrating consistent and balanced differentiation.

<a id="S4.F2"></a>


Figure 2: Top-1 identification accuracy across three biologically important isomer groups in the MWX-Isomers dataset. Balanced performance across all isomer pairs is critical for true isomeric discrimination, a task in which LSM-MS2 outperforms previous methods.

Figure <a href="#S4.F2">2</a> highlights top-1 accuracy across three biologically important isomeric groups that are widely recognized as challenging. Across all three groups, LSM-MS2 exceeds the performance of previous state-of-the-art models. A particularly illustrative example is the isoleucine–leucine pair, a classic test of isomeric separation. While Cosine Similarity and DreaMS achieve higher accuracy on isoleucine, their performance on leucine is substantially lower, indicating asymmetric or biased classification. In contrast, LSM-MS2 achieves both higher and more balanced accuracy across the pair, yielding a mean top-1 accuracy of 0.48, reflecting improved discrimination.

<a id="S4.SS3"></a>

### 4.3 NIST Dilution Series

We benchmarked identification performance on the NIST SRM 1950 human plasma reference material across a dilution series using LSM-MS2 and Cosine Similarity as implemented by <span data-e style="font-style:italic">MZmine</span> &#91;<a href="#bib.bib26">26</a>&#93;, with configuration details provided in Appendix <a href="#A4">D</a>. MZmine hyperparameters were selected to maximize algorithmic comparability between methods rather than to individually optimize either approach. An ablation study examining the impact of key MZmine hyperparameters is shown in Appendix <a href="#A4">D</a>.

<a id="S4.T2"></a>

Table 2: Global identification performance of Cosine Similarity vs LSM-MS2 at each method’s optimal score threshold (Cosine = 0.90, LSM-MS2 = 0.89). "True Hit Rate" represents the fraction of correctly identified analytes relative to the maximum achievable hits based on the reference library. Precision and F1 Score are calculated using true positives (TP), spurious hits (FP), and false negatives (FN), where FN represents theoretically detectable analytes that were not identified.

<span class="ltx_transformed_inner" style="transform:translate(-54.1pt,7.4pt) scale(0.761261542445919,0.761261542445919)">
<a id="S4.T2.5.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td colspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

Counts
</td>
<td colspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

Performance Metrics (%)
</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">True Positives <code data-m>\uparrow</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Spurious Hits <code data-m>\downarrow</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Precision <code data-m>\uparrow</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">True Hit Rate <code data-m>\uparrow</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">F1 Score <code data-m>\uparrow</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Cosine Similarity</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">125</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">390</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">24.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">28.2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">26.1</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">LSM-MS2 (Ours)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">178</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">372</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">32.4</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">40.2</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">35.9</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">Relative <code data-m>\Delta</code> (%)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">+42.4</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">–4.6</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">+33.3</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">+42.4</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">+37.5</span></td></tr>
</table>

</span>

In this dataset, ground-truth identification labels were defined as the subset of 443 analytes from &#91;<a href="#bib.bib38">38</a>&#93; present in our reference library. Any analyte identified by either method but absent from this subset was designated a <span data-e style="font-style:italic">spurious hit</span> and treated as a false positive for F1 score calculations. While treating spurious hits as false positives in F1 calculation is imperfect, since absence from the reference subset does not guarantee absence in the samples, it provides a consistent and comparable framework for evaluation. Retrieval performance was evaluated at three levels: globally across all samples, by dilution factor (aggregating data from all modes and LC methods within each dilution), and on a per-file basis.

<a id="S4.F3"></a>


Figure 3: Global identification performance of true positives (left) and spurious hits (right) comparing Cosine Similarity and LSM-MS2 across different score thresholds on the NIST Dilution Series.

Figure <a href="#S4.F3">3</a> summarizes global performance across all scoring thresholds. LSM-MS2 consistently identifies more true positives and achieves higher precision than Cosine Similarity, a trend that persists even as Cosine Similarity is tuned to require more matched peaks (Appendix <a href="#A4">D</a>).To further quantify performance independently of score threshold, we evaluated each method at its optimal threshold—the score that maximizes F1. Table <a href="#S4.T2">2</a> reports true positive counts, spurious hits, and derived performance metrics. At these thresholds, LSM-MS2 outperforms Cosine Similarity, retrieving 42.4% more true positives and achieving 33.3% higher precision, with no corresponding increase in spurious hits.

<a id="S4.F4"></a>


Figure 4: True positive identifications (left) and precision (right) for both models at varying dilution factors. Metrics are evaluated at the score threshold that maximizes F1 for each scoring method-dilution pair.

Performance in low-concentration regimes remains a persistent challenge for MS/MS-based identification - limiting both the number of analytes that can be identified from small sample amounts and the accuracy of detecting analytes present at endogenously low levels. To evaluate performance for analytes at low concentrations, we measured Cosine Similarity and LSM-MS2 performance at each dilution factor, using the score threshold that maximizes F1 for each scoring method and dilution pair. AcquireX data were excluded for this analysis. Figure <a href="#S4.F4">4</a> compares the number of true positive identifications and precision across each dilution factor. While the number of true positives naturally decreases at higher dilutions, LSM-MS2 maintains consistent precision. Furthermore, the advantage of LSM-MS2 over Cosine Similarity holds as dilutions increase, indicating LSM-MS2’s robustness and effectiveness even under low-concentration conditions (<code data-m>p&lt;0.001</code>, Appendix <a href="#A4">D</a>). Finally, on a per-sample basis, LSM-MS2 achieves higher F1 scores and identifies more true positives across all 84 samples, with higher precision in 90% of cases. Complete results are provided in Appendix <a href="#A4">D</a>.

<a id="S5"></a>

## 5 Biological Interpretation

Biological interpretation of mass spectrometry data is a complex and time-intensive process that often requires analytical method development to build reliable workflows that detect differential metabolic signals and interpret their underlying mechanisms. Accelerating this process remains a major challenge. Here, we demonstrate how LSM-MS2 enables rapid clustering and modeling of phenotypic endpoints, providing hypothesis testing in minutes rather than days or weeks.

<a id="S5.SS1"></a>

### 5.1 Antipsychotic Overdose Classification

Fatal intoxication by antipsychotic agents remains a major challenge in forensic toxicology today. Using a dataset of 80 mouse plasma samples, <span data-e style="font-style:italic">Bai et al.&#91;<a href="#bib.bib39">39</a>, <a href="#bib.bib40">40</a>&#93;</span> performed LC–MS–based metabolomic profiling to investigate causes of death. The dataset comprised eight groups: four drug-induced fatalities (chlorpromazine (CPZ), perphenazine (PER), olanzapine (OLA), and clozapine (CLO)) and four non–drug-related controls (drowning, hemorrhagic shock, mechanical asphyxia, and cervical dislocation). The original study, which relied solely on identified analytes to separate cohorts, achieved clear separation between (1) overdose and control groups and (2) fatalities from CPZ versus OLA. However, it failed to differentiate CPZ from PER and OLA from CLO, attributed to their respectively shared pharmacodynamic receptor profiles &#91;<a href="#bib.bib40">40</a>&#93;.

To assess whether spectral representations can recover this missing structure, we construct a simple MS1 only (precursor) baseline embedding for comparison with LSM-MS2. Each sample is represented by a 0–1000 m/z binned vector, where the bin corresponding to each spectrum’s precursor m/z is incremented by 1, producing a coarse precursor–mass density profile matching LSM-MS2’s dynamic range. As shown in Figure <a href="#S5.F5">5</a>, this baseline reproduces the same lack of separation reported by <span data-e style="font-style:italic">Bai et al.</span>

<a id="S5.F5"></a>


Figure 5: Unsupervised UMAP projections of study samples colored by mortality cause. Precursor baseline embeddings (left) show limited separation between CPZ/PER and OLA/CLO, whereas LSM-MS2 embeddings (right) reveal clear distinction across all fatality types.

In contrast, clustering based on LSM-MS2 embeddings yields markedly improved resolution across all drug groups, successfully distinguishing CPZ/PER and OLA/CLO. Notably, samples corresponding to drowning, asphyxia, and hemorrhagic shock—conditions sharing hypoxic mechanisms—cluster closely together. These findings suggest that LSM-MS2 captures a more structured and biologically informative representation of metabolic variation than heuristic baselines.

<a id="S5.SS2"></a>

### 5.2 Septic Shock

Sepsis is the life-threatening multiorgan dysfunction caused by a dysregulated response to infection, and can progress to septic shock, a state requiring intensive care. Septic shock has a mortality rate of 40 percent or higher as compared to a mortality rate of 10 percent for sepsis. Early recognition of septic shock is therefore critical for timely intervention and improved patient outcomes, particularly in the emergency department (ED). However, accurate diagnosis is challenging due to biological heterogeneity among pathogens, different infection sites, varied organ failure patterns, overlapping metabolic signatures from patient comorbidities, and most fundamentally the reality that septic shock is the extreme end of a continuum of septic states.

A recent study by <span data-e style="font-style:italic">Hong et al.&#91;<a href="#bib.bib41">41</a>, <a href="#bib.bib42">42</a>&#93;</span> performed metabolomic profiling of serum collected at the time of admission from ED patients. Patients were selected for four cohorts to address the diagnostic challenges: uncomplicated sepsis without shock, patients who progressed to shock, patients with other types of shock, and patients admitted for other causes. The authors used the serum metabolomic profiling data to train a machine learning model on a curated panel of identified metabolites to predict early onset of septic shock with specificity and accuracy that exceeded existing clinical methods. Using the same dataset, we evaluate LSM-MS2 on this task to assess its translational relevance. We follow the original study’s 70/30 randomly stratified train–test split, average results over five seeds for reproducibility, and use the macro F1 score to account for class imbalance. Without completing any processes related to spectral identification, LSM-MS2 achieves a macro F1 of 0.80, closely matching the 0.84 reported in the original study seen in Figure  <a href="#S5.F6">6</a> with total analysis time under one hour as compared to the time required for data processing and modelling.

<a id="S5.F6"></a>


Figure 6: Confusion matrices for septic shock prediction. Results for LSM-MS2 are averaged over five random train/test splits.

<a id="S5.SS3"></a>

### 5.3 Cystic Fibrosis

<a id="S5.F7"></a>


Figure 7: Unsupervised UMAP embeddings from LSM-MS2 of plasma samples across chromatography modes and ionization methods, colored by condition.

Cystic fibrosis (CF) is a multisystem genetic disorder characterized by chronic inflammation, oxidative stress, and metabolic dysregulation. In addition to the high risk of respiratory infections in CF patients, disruption in chloride ion channels impacts the function of other organ systems including pancreatic secretions that compromise nutrient uptake. A recent study &#91;<a href="#bib.bib43">43</a>&#93; analyzed plasma from 24 CF patients and 26 age- and sex-matched healthy controls to investigate metabolomic alterations associated with CF. Samples were profiled using both reversed-phase (RP) and hydrophilic interaction (HILIC) liquid chromatography in positive and negative ionization modes. The combined metabolomic and lipidomic analysis revealed widespread metabolic disruptions underlying key aspects of CF pathophysiology.

We apply LSM-MS2 to assess which LC–MS configuration provides the strongest biological discrimination. As shown in Figure <a href="#S5.F7">7</a>, unsupervised UMAP projections of LSM-MS2 sample embeddings reveal clear separation between CF and control cohorts across all chromatographic and ionization modes. Notably, the reversed-phase method in positive ionization mode yields the most pronounced distinction, indicating that it best captures disease-specific metabolic signatures or contains a key discriminating biomarker. This result illustrates how learned spectral representations can guide elements of experimental design and streamline method selection to enable the development of prognostic and diagnostic assays for CF.

<a id="S6"></a>

## 6 Conclusion &amp; Future Work

In this work, we present the latest generation of LSM-MS2, a foundation model for MS/MS spectra that establishes a new standard for learned spectral embeddings. We outperform public benchmarks against previously published state-of-the-art models and demonstrate superior performance on additional metrics of key importance in the use of MS data in biological interpretation, including differentiation of isomers and identification of low-abundance compounds. Beyond spectral identification, we demonstrated that a well-learned embedding space can enable biologically meaningful insights across diverse studies and domains, even when only small datasets (or number of samples) are available.

Building on the promise demonstrated in this paper, two key directions remain to extend LSM-MS2 toward full molecular understanding from MS/MS data. First, to advance spectral identification, we aim to develop generative frameworks that infer molecular structures directly from spectra, reducing reliance on external libraries and enabling the discovery of truly novel compounds. Second, to enhance biological interpretation, we aim to improve the interpretability of LSM-MS2 embeddings to reveal how specific spectral features contribute to differences between sample groups, therein helping to translate patterns from small datasets into broader actionable biological insights. Together, these efforts will move LSM-MS2 beyond latent space separation to mechanistic insights linking spectral features to molecular and biological function.

<a id="S7"></a>

## 7 Acknowledgments and Disclosure of Funding

We thank all members of Matterworks, Inc. for their advice and help on completing this work. All authors of this work are employees and shareholders of Matterworks, Inc.

<a id="bib"></a>

## Appendix A Dataset Details

In this section, we provide detailed descriptions of the datasets introduced in this work. To generate the internal datasets, we employed two primary liquid chromatography (LC) methods—Hydrophilic Interaction Liquid Chromatography (HILIC) and Reverse Phase (RP)—in both positive and negative ionization modes. Full details of the LC/MS methods are described here below.

<a id="A1.SS1"></a>

### A.1 LC/MS Methods - HILIC Separation:

A Transcend LX-2 multichannel system was used to inject 4 µL of sample into an Atlantis Premier BEH Z-HILIC VanGuard FIT Column (2.1 mm x 50 mm, 2.5 µm). Mobile phase A was composed of 20 mM ammonium carbonate in water with 0.25% (v/v) ammonium hydroxide (pH 9.55). Mobile phase B was acetonitrile. All reagents were LC-MS grade.
The elution gradient was as follows: 0-1 min, 95% B; 1-8.5 min, ramp from 95% to 20% B; 8.5-9.5 min, 20% B; 9.5-10 min, ramp from 20% to 95% B. The flow rate was 0.5 mL/min for the first 9.5 minutes and 0.8 mL/min thereafter. The autosampler was kept at 4 °C, and the analytical columns were held at 25°C. On the Orbitrap Exploris 120 and 240 mass spectrometers, MS1 data for each polarity was collected from 0 to 6.7 minutes at 60,000 resolution, and a scan range of 70 to 800 m/z. The RF lens was set to 55%, the Automatic Gain Control (AGC) target was 1E6 ions with a maximum injection time of 60 ms. The spray voltage was 3500 V and -2500 V in positive and negative ionization mode, respectively. The ionization source gas settings were the following: sheath gas 50, auxiliary gas 10, sweep gas 1 (arbitrary units). The ion transfer tube was kept at 315°C and the vaporizer temperature set to 350°C. Mild trapping and Run Start EASY-IC mode were enabled. Default charge state was 1 and the expected peak width was 5 s.

For Data Dependent Acquisition of MS/MS data an intensity threshold of 5E4 ions, an isolation window of 1.2 m/z, and apex detection of 30% were selected. Four (Orbitrap Exploris 120) or twenty (Orbitrap Exploris 240) precursor per cycle were isolated within a 1.2 m/z window. Normalized stepped collision energies of 20, 50, and 100% were applied. Fragment ions were scanned at 15,000 resolution.

On the Orbitrap Astral mass spectrometer the RF lens was set to 50%, the Automatic Gain Control (AGC) target was 1E6 ions with a maximum injection time of 50 ms. The spray voltage was 5500 V and -3500 V in positive and negative ionization mode, respectively. The ionization source gas settings were the following: sheath gas 40, auxiliary gas 8, sweep gas 1 (arbitrary units). Mild trapping was disabled. Advanced Peak Determination and Scan-to-Scan Start EASY-IC mode were enabled. Default charge state was 1 and the expected peak width was 6 s.

For Data Dependent Acquisition of MS/MS data on the Orbitrap Astral, an isolation window of 1.1 m/z was selected. The AGC target was 1000 ions and normalized stepped collision energies of 20%, 50%, and 100% were applied. Fragment ions were scanned at 15,000 resolution.

<a id="A1.SS2"></a>

### A.2 LC/MS Methods - RP Separation:

Each sample (4 µL) was injected into an ACQUITY UPLC HSS T3 column (2.1 mm x 50 mm, 1.8 µm) fitted with an ACQUITY UPLC HSS T3 VanGuard Pre-column (2.1 mm X 5 mm, 1.8 µm) using a Transcend LX-2 multichannel system. Mobile phase A was composed of 0.2% formic acid in water (pH 2.5). Mobile phase B was 0.1% formic acid in methanol. All reagents were LC-MS grade.
Metabolites were eluted as follows: 0-0.8 min, 3% B; 0.8-1 min, ramp to 40% B; 1.8–2.3 min hold at 40% B; 2.3–3.3 min, ramp to 70% B; 3.30–4.30 min ramp from 70 to 90% B; 4.3–4.8 min ramp from 90 to 95% B; hold 95% B for 2 minutes; return to 3% B over the course of 0.6 minutes and hold from 7.6 to 10.8 min at 3% B. The flow rate was 0.45 mL/min for the first 4.8 min, 0.5 mL/min from 4.8 to 6.8 minutes, 0.6 mL/min between 6.8 and 7.6 minutes, and finally 0.65 mL/min for the last 3.2 minutes. The autosampler was kept at 4 °C, and the column compartment was kept at 45°C. On the Orbitrap Exploris 120 and Exploris 240, the spray voltage was set to 3800 V and -2800 V in positive and negative ionization mode, respectively. The ionization source gases were set as follows for the first 4.8 minutes: sheath 50, auxiliary 10, sweep gas 1 (arbitrary units). From 4.8 to 10.8 minutes the gas settings were: sheath 55, auxiliary 12, sweep gas 1 (arbitrary units). The ion transfer tube was kept at 335°C and vaporizer temperature 420°C. The MS1 data were collected from 0 to 7 minutes in each polarity, resolution 60,000, and a scan range of 75 to 950 m/z. The RF lens was set to 70%, the maximum injection time to 60 ms and AGC target to 5E5 ions. Mild trapping and Run Start EASY-IC mode were enabled. Default charge state was 1 and the expected peak width was 4 s.

For Data Dependent Acquisition of MS/MS data an intensity threshold of 5E3 ions, an isolation window of 1.2 m/z, and apex detection of 30% were selected. Four (Orbitrap Exploris 120) or twenty (Orbitrap Exploris 240) precursor per cycle were isolated within a 1.2 m/z wimdow. Normalized stepped collision energies of 20%, 50%, and 100% were applied. Fragment ions were scanned at 15,000 resolution.

<a id="A1.SS3"></a>

### A.3 AcquireX Data Acquisition:

For selected samples, AcquireX Deep Scan was used to create a background ion exclusion list from the extraction blank and ion inclusion list from the biological sample. The MS1 scans were acquired as described above. Seven injections of a representative sample were performed to generate MS2 spectra (ID files). For the ID files, monoisotopic precursor selection was enabled, the minimum intensity was 5000, charge states were filtered to 1, dynamic exclusion was set at auto, and target mass and targeted mass exclusions had a 5 ppm mass window. Twenty precursor ions per cycle were selected within a 1.0 Da isolation window and were fragmented by high energy collision-induced dissociation (30%, 50%, 150% normalized stepped collision energy). MS2 fragment ions were scanned at 30,000 resolution with standard AGC target, maximum injection time of 54 ms, and 1 microscan.

<a id="A1.SS4"></a>

### A.4 MWX-Isomers

Spectra were acquired on ThermoFisher Scientific Orbitrap Exploris 240 and Astral instruments and for MS/MS spectra ramped collision energies &#91;20, 50, 100&#93; were used. Samples include both single-well injections and multi-analyte mixtures to capture varying spectral complexity.

<a id="A1.SS5"></a>

### A.5 NIST SRM 1950 Human Plasma Dilution Series

Metabolites in the NIST Standard Reference Material (SRM) 1950 (Metabolites in Frozen Human Plasma) were extracted fby precipitating proteins with an organic solution composed of 50% methanol, 30% acetonitrile, and 20% water. For each sample type, multiple different sample to solvent ratios were used to create a dilution series.

Data were acquired on a Thermo Fisher Orbitrap Exploris 240 using HILIC and RP chromatographic methods, in both positive and negative ionization modes, a described above. The series comprised seven dilution levels (1:10, 1:20, 1:30, 1:40, 1:80, 1:120, and 1:160), with two technical replicates collected for each combination of dilution, liquid chromatography method, and mode. Additionally, we ran AcquireX Deep Scan on a single 1:10 dilution sample for each chromatography and mode.

<a id="A1.SS6"></a>

### A.6 Reference Library

Our reference library consists of approximately 1.8 million high-quality MS/MS spectra corresponding to over 99,000 unique analytes, aggregated from both public and internal sources. All spectra underwent rigorous quality control to ensure that only high-fidelity measurements were retained.

Public datasets incorporated into the reference library include: NIST23 &#91;<a href="#bib.bib44">44</a>&#93;, MS<sup>n</sup>Lib &#91;<a href="#bib.bib45">45</a>&#93;, GNPS &#91;<a href="#bib.bib46">46</a>&#93;, MoNA &#91;<a href="#bib.bib47">47</a>&#93;, and MassBank &#91;<a href="#bib.bib48">48</a>&#93;.

Internal datasets include spectra from a curated collection of metabolomic analytes with biological and pharmacological relevance, acquired using the same LC/MS parameters described above.

Because MS/MS spectra alone cannot distinguish stereoisomers, all analytes in our reference library are defined by their 2D molecular structure (first 14 characters of the InChIKey). Stereoisomers sharing the same 2D structure were merged into a single entry, corresponding to the analyte with the lowest PubChem CID.

<a id="A2"></a>

## Appendix B Score Distribution in MassSpecGym

In MS2 based retrieval tasks, it is critical not only to quantify the number of true positive hits but also to understand how frequently false positives occur and how reliably they can be distinguished from correct matches. Ideally, a scoring method should provide a confidence measure such that low-confidence predictions can be filtered, reducing the risk of reporting incorrect identifications.

<a id="A2.F8"></a>

<a id="A2.F8.sf1"></a>


(a) 

<a id="A2.F8.sf2"></a>


(b) 

Figure 8: Score distributions on the MassSpecGym dataset. Only spectra with a potential precursor match in the reference library (not necessarily the correct analyte) are included, so all have an associated retrieval score. (a) ROC curves showing TPR vs FPR across all score thresholds. (b) Boxplots of false positive scores illustrate that LSM-MS2 better separates correct from incorrect matches compared to prior state-of-the-art methods.

Here, we provide a detailed analysis of score distributions in MassSpecGym. For scoring-based methods, the key challenge is selecting a threshold that effectively separates true positives from false positives, which can vary across methods. To evaluate this separation, we employ ROC curves that plot the true positive rate (TPR) against the false positive rate (FPR) across all score thresholds. This approach enables a global comparison of methods independent of a single threshold choice.

Figure <a href="#A2.F8.sf1">8(a)</a> shows that the area under the ROC curve (AUC) is 0.950 for Cosine Similarity, 0.965 for DreaMS, and 0.972 for LSM-MS2, indicating that LSM-MS2 achieves the best global separation between true and false positives.

<a id="A2.F9"></a>


Figure 9: Histogram of true positive vs. false positive scores across all MassSpecGym samples, showing the differentiation between correct and incorrect matches for each method.

We also examine the score distributions of false positives for each method (Figure <a href="#A2.F8.sf2">8(b)</a>). While Cosine Similarity shows a lower median score for false positives, the distribution is broad, with over 25% of false positives scoring above 0.9. Both DreaMS and LSM-MS2 have more concentrated distributions of false positive scores, allowing more reliable filtering. Note that showing only false positive scores provides limited insight; the critical measure is the separation between true positive and false positive score distributions. In this dataset, more than 95% of true positives have scores above 0.95 for all three methods, making a direct overlay less informative. As a result, Figure <a href="#A2.F8.sf2">8(b)</a> only highlights false positive distributions.

Figure <a href="#A2.F9">9</a> illustrates the differentiation between true and false positive score distributions. Cosine Similarity exhibits a bimodal false positive distribution, with scores clustering near 0 or 1, reflecting its tendency to either strongly reject or strongly accept a match regardless of correctness. In contrast, DreaMS and LSM-MS2 display smoother false positive distributions that are more concentrated at intermediate score values, providing a more graded measure of confidence and a clearer separation from true positive scores.

<a id="A2.F10"></a>


Figure 10: Comparison of false positive score distributions between DreaMS and LSM-MS2. True positive distributions are omitted as both methods show similar high-confidence scores (<code data-m>&gt;0.90</code> for 95% of true positives).

To further compare DreaMS and LSM-MS2, Figure <a href="#A2.F10">10</a> focuses on false positive score distributions. Both methods produce false positive distributions that are relatively similar to each other, and in comparison to the true positive distributions, show a clear shift toward lower scores.

<a id="A3"></a>

## Appendix C Detailed Isomeric Spectral Identification Task

Below, in Table <a href="#A3.T3">3</a>, we present the complete results for all 61 biologically selected isomeric compounds examined in Section <a href="#S4.SS2">4.2</a>. Results are reported on two datasets: MWX-Isomers and MassSpecGym. The MWX-Isomers dataset was internally developed (and acquired) to enable systematic evaluation on these analytes, as MassSpecGym contains limited or no data for many of them, as shown below. Overall, LSM-MS2 consistently outperforms both Cosine Similarity and DreaMS in spectral identification across these challenging yet biologically meaningful cases. Note that all results use the same reference library for performance measurement, emphasizing that the improvements stem purely from algorithmic advances in LSM-MS2 that enable finer isomeric discrimination.

<a id="A3.T3"></a>

Table 3: Full isomer discrimination performance across different methods

<a id="A3.T3.5"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td colspan="4" style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">MWX-Isomers</td>
<td colspan="4" style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">MassSpecGym</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Analyte</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">mono</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">mass</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt"><code data-m>n</code></span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">samples</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">Cosine</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">Similarity</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">DreaMS</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">LSM-MS2</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt"><code data-m>n</code></span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">samples</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">Cosine</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">Similarity</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">DreaMS</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">LSM-MS2</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">beta-Alanine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">89.048</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">204</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.12</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.12</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">0.53</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">16</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">0.81</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">0.81</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">0.81</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Alanine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">89.048</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">204</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.33</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.48</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.25</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">25</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.72</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.92</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.76</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Sarcosine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">89.048</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">200</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.56</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.38</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.18</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.95</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.85</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.90</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2-Aminoisobutyric acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">103.063</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">16</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.12</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.50</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.62</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">40</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.88</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.85</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.90</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">3-Aminoisobutyric acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">103.063</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.40</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.70</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.30</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">11</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.82</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.82</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">gamma-Aminobutyric acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">103.063</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">214</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.47</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.50</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.51</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">46</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.91</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.91</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.91</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2-Hydroxybutyric acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">104.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">54</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.93</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.78</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.93</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">3-Hydroxybutyric acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">104.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">22</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">6</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Methylmalonic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">118.027</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">56</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">Succinic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">118.027</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">208</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.40</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.30</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">-</td></tr>
</table>

<a id="A3.T4"></a>

Table 4: Isomer discrimination performance across different methods (continued)

<a id="A3.T4.5"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td colspan="4" style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">MWX-Isomers</td>
<td colspan="4" style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">MassSpecGym</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Analyte</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">mono</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">mass</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt"><code data-m>n</code></span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">samples</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">Cosine</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">Similarity</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">DreaMS</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">LSM-MS2</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt"><code data-m>n</code></span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">samples</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">Cosine</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:3.0pt;padding-right:3.0pt">Similarity</span>
</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">DreaMS</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">LSM-MS2</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Threonine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">119.058</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">212</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.61</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.65</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">72</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">0.94</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">0.94</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">0.94</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">L-homoserine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">119.058</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">8</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">36</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.94</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.86</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.94</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Nicotinic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">123.032</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">38</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.47</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.79</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">74</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.99</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.97</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.99</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Picolinic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">123.032</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">18</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.89</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">31</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Ketoisoleucine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">130.063</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">204</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.37</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.61</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.99</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">4-Methyl-2-oxopentanoic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">130.063</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">14</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.86</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.71</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.14</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Isoleucine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">131.095</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">212</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.40</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.67</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.36</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">118</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.78</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.81</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.84</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Leucine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">131.095</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">216</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.02</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.19</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.59</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">102</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.88</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.80</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.80</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">L-Norleucine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">131.095</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">24</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.00</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.00</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.08</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">65</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.82</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.82</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.78</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Dimethylmalonic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">132.042</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Ethylmalonic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">132.042</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">42</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Glutaric acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">132.042</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">4</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.50</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">1</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Methylsuccinic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">132.042</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">36</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Glycylglycine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">132.053</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">6</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">24</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Asparagine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">132.053</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">218</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.93</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.99</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">55</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2,4-Dihydroxybenzaldehyde</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">138.032</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">34</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.94</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.94</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">3-Hydroxybenzoic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">138.032</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.67</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.67</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.67</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">4-Hydroxybenzoic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">138.032</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">34</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.94</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.88</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.94</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">22</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2-Methylglutaric acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">146.058</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">16</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.88</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.75</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.50</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.50</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.50</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">3-Methylglutaric acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">146.058</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">18</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.89</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.78</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.78</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Adipic Acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">146.058</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">12</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.83</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.50</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.33</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">5</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.80</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.80</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Glutamic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">147.053</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">210</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.96</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.93</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">117</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.97</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.97</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.97</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">N-Acetylserine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">147.053</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">18</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.78</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.33</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.44</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">17</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.94</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.94</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.94</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">O-acetyl-L-serine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">147.053</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">18</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">34</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.97</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.97</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.97</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2-Hydroxyglutaric acid (open)</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">148.037</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">12</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">3-Hydroxyglutaric acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">148.037</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">10</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">1</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2-Hydroxymethyl benzoic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">152.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.00</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.30</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2-Hydroxyphenylacetic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">152.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">14</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.71</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.14</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">19</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.95</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.84</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2-Methoxybenzoic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">152.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">6</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.67</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.33</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.33</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">9</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.89</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.78</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">3’,5’-Dihydroxyacetophenone</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">152.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">26</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.92</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.62</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">3-Methylsalicylic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">152.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">34</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.88</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.29</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.59</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">5</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">4-Hydroxyphenylacetic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">152.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">6</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.67</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">11</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Phenoxyacetic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">152.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Vanillin</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">152.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.40</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.50</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.10</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">366</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.06</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.06</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.07</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">p-Anisic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">152.047</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">18</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.56</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.56</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.67</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.67</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Glycyl-L-proline</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">172.085</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">28</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">12</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">L-Prolylglycine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">172.085</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Dehydroascorbic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">174.016</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">44</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.73</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">trans-Aconitic acid</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">174.016</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">208</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.68</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.80</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Asymmetric dimethylarginine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">202.143</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">222</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.99</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.78</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Symmetric dimethylarginine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">202.143</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">26</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.00</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.92</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.92</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">9</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Pseudouridine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">244.07</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">24</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">16</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Uridine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">244.07</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">218</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.99</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.98</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">78</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.55</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.55</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.56</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Glucose 6-phosphate</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">260.03</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">10</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">-</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Fructose 6-phosphate</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">260.03</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">212</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.19</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.52</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.94</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">8</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.62</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.62</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.62</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Galactose 1-phosphate</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">260.03</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">18</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">32</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.97</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">1-Methylguanosine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">297.107</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">28</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.79</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.79</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">11</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.91</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.91</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2-Methylguanosine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">297.107</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">34</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.35</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.59</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.35</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">17</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.94</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.82</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.76</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">3’-O-Methylguanosine</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">297.107</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">14</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.14</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">1</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.00</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.00</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">1.00</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Adenosine monophosphate</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">347.063</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">228</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.96</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.93</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.99</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">62</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.92</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.89</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">0.90</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">Adenosine-2’-monophosphate</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">347.063</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">18</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.67</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">1.00</span></td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">-</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">-</td></tr>
</table>

<a id="A4"></a>

## Appendix D NIST: Supplemental Analysis

<a id="A4.SS1"></a>

### D.1 Statistical Testing of Precision at Low Concentration

We report statistical testing on our claim that LSM-MS2 achieves higher precision than cosine similarity in low-concentration samples. To this end, we performed a one-tailed Welch’s t-test comparing cosine similarity and LSM-MS2 results using the top 20 F1 score thresholds between 0–1 for each dilution and model Figure <a href="#A4.F11">11</a> presents Ċalculated <span data-e style="font-style:italic">p</span>-values are 2.1<code data-m>\times</code>10<sup>–8</sup>, 2.0<code data-m>\times</code>10<sup>–8</sup>, and 1.1<code data-m>\times</code>10<sup>–9</sup> for the 1:80, 1:120, and 1:160 dilutions, respectively. These results demonstrate that LSM-MS2 achieves statistically significantly higher precision than cosine similarity at low concentrations.

<a id="A4.F11"></a>


Figure 11: Statistical testing on low-concentration samples. A one-sided Welch’s t-test was applied to the top 20 F1 thresholds for each method and dilution to evaluate the claim that LSM-MS2 exhibits higher precision than cosine similarity at low-concentration. <sup><span data-e style="font-style:italic">∗∗∗</span></sup> denotes <code data-m>p&lt;0.001</code>.

<a id="A4.SS2"></a>

### D.2 Per-File Comparison of Identification Performance

We next evaluated LSM-MS2 and cosine similarity on a per-file basis to assess performance consistency across samples. Each value in Table <a href="#A4.T5">5</a> represents the number of files where a given method achieved superior performance for the specified metric. For each sample and method, we determine the score threshold that maximizes the F1 score. Across all n=84 samples, LSM-MS2 achieves higher F1 scores and a greater number of true positives than Cosine Similarity. This improvement comes with minimal cost to precision: LSM-MS2 exhibits higher precision in 90% of samples.

<a id="A4.T5"></a>

Table 5: Head-to-head comparison of per-file performance between cosine similarity and LSM-MS2. Each value represents the number of files in which the given method achieved superior performance for the specified metric.

<span class="ltx_transformed_inner" style="transform:translate(-32.2pt,2.9pt) scale(0.842889909539438,0.842889909539438)">
<a id="A4.T5.5.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">True Positives</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Spurious Hits</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Precision</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">True Hit Rate</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">F1 Score</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Cosine Similarity</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">30</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">LSM-MS2 (Ours)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">84</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">54</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">76</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">84</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">84</td></tr>
</table>

</span>

<a id="A4.F12"></a>


Figure 12: Boxplots of per-file performance comparing LSM-MS2 and cosine similarity. Values represent mean differences per file across metrics.

We compare Cosine Similarity and LSM-MS2 on a per-sample basis using quantitative performance metrics in Figure <a href="#A4.F12">12</a>.LSM-MS2 exhibits 52.6% and 55.8% average improvements in true positives and precision relative to Cosine Similarity. However, these gains are accompanied by a slight increase in the mean number of spurious hits. While LSM-MS2 produces fewer spurious hits in 64% of samples and a lower median count per sample, its mean spurious hit rate is 4.2% higher than that of Cosine Similarity. We attribute this effect to a small subset of samples where the optimal LSM-MS2 score threshold occurs near zero, resulting in a few cases with substantially more spurious hits than Cosine Similarity.

<a id="A4.SS3"></a>

### D.3 Robustness Analysis

<a id="A4.F13"></a>


Figure 13: Venn diagram of true positive hits at the optimal F1 threshold between LSM-MS2 and MZmine.

To confirm that LSM-MS2 is building on the identifications of Cosine Similarity instead of identifying an orthogonal set of true positives, we plot a Venn diagram of global true positive hits between Cosine Similarity and LSM-MS2 at the optimal F1 threshold in Figure <a href="#A4.F13">13</a>. We observe that the majority of Cosine Similarity true positive identifications are also made by LSM-MS2, validate LSM-MS2’s robustness with relation to a baseline ID workflow.

<a id="A4.F14"></a>


Figure 14: 
Consistency of true positive identifications across the NIST SRM1950 dilution series.
For each dilution factor, we compare the set of true positive analytes identified at that dilution to those detected at the highest concentration (1:10).
Shaded regions represent analytes consistently identified in both the 1:10 samples and the corresponding dilution, whereas lighter regions indicate analytes unique to that dilution.

To further assess the robustness of true positive identifications in the NIST dilution series, we compare the consistency of identified analytes across the dilution series. In theory, the analytes detected in each successive dilution should a subset of those acquired at high dilutions. While in practice the stochastic nature of MS/MS acquisition means that this ideal is not always achieved, this assumption can be used to provide a reasonable 2nd comparison of successful identification. Figure <a href="#A4.F14">14</a> shows the fraction of analytes identified both in the 1:10 (highest concentration) dilution and in each successively lower-concentration sample set. Most analytes detected by either Cosine Similarity or LSM-MS2 at any dilution were also present in the 1:10 sample. Within this consistently identified set, LSM-MS2 detected substantially more true positives than Cosine Similarity across all dilution levels. These results demonstrate that LSM-MS2 provides concentration-consistent identifications and maintains robustness to noise introduced at low-concentration regimes.

<a id="A4.SS4"></a>

### D.4 Cosine Similarity Configuration and Ablation

<a id="A4.F15"></a>


Figure 15: True positives and the number of spurious hits across score thresholds. Cosine Similarity is run five times with a minimum of 1–5 matched signals. Shaded areas represent variation across configurations, and the solid line represents median performance (n=3 matched signals).

<a id="A4.F16"></a>


Figure 16: Number of true positives and precision stratified by dilution factor. Cosine similarity is run five times with a minimum of 1–5 matched signals, with the solid line representing the median value across configurations.

Finally, for our NIST dilution series, we calculated Cosine Similarity identifications using <span data-e style="font-style:italic">MZmine</span> &#91;<a href="#bib.bib26">26</a>&#93;, a widely used analytical chemistry platform representing traditional expert-curated pipelines. To ensure a fair and algorithmically comparable baseline, we selected the Cosine Similarity configuration in MZmine that most closely matches our workflow. Unless otherwise noted, all figures use this configuration, with hyperparameters aligned to LSM-MS2: all scans were used for identification, a 10 ppm precursor tolerance, no precursor removal, a minimum of one matched signal, and weighted cosine similarity with square-root weighting as the similarity metric.

We acknowledge that these parameter choices, particularly the minimum number of matched peaks, can substantially influence the number and quality of identifications. To assess this effect, we conducted an ablation study comparing LSM-MS2 against Cosine Similarity configurations using 1–5 minimum matched signals, as recommended by MZmine. Figure <a href="#A4.F15">15</a> shows the global number of true positives and spurious hits across score thresholds for each configuration. As expected, increasing the minimum matched signals reduces both true positives and spurious hits. Extending this analysis across dilution factors, we observe trends consistent with Figure <a href="#S4.F4">4</a>: LSM-MS2 consistently yields more true positive identifications with higher precision, with the precision gap larf at higher dilution levels.

While we recognize that alternative MZmine parameterizations may shift absolute results, we chose to evaluate using the configuration most directly comparable to our workflow to isolate differences attributable to the identification approach rather than parameter tuning.

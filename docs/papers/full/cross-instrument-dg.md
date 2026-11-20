<!-- Source: arXiv 2602.00547v1 (https://arxiv.org/abs/2602.00547; HTML https://arxiv.org/html/2602.00547v1), submitted 2026-01-31, only version. Fetched 2026-11-19. Conversion: reading-list tools/convert_papers.py, HTML edition source-audited and verified (--verify --deep) against the exact-version arXiv HTML; reading-list file 2026-yoo-contrastive-domain-generalization-cross-instrument-ms.pdf. References section removed; embedded figure images stripped (captions kept); all other text, equations (source notation) and tables kept. -->

[Original PDF](../../2026-yoo-contrastive-domain-generalization-cross-instrument-ms.pdf) · [Complete PDF page edition](visual.md) · [Exact-version HTML](https://arxiv.org/html/2602.00547v1)

Complete article text, equations, tables, captions, references and appendices are verified against the exact-version HTML. Figures are local assets. The independent PDF page edition preserves every page for cross-checking HTML/PDF discrepancies. Read figures as well as their captions.

---

# Contrastive Domain Generalization for Cross-Instrument Molecular Identification in Mass Spectrometry

Seunghyun Yoo
<a id="id1"></a><sup>†</sup><sup>†</sup>thanks: These first co-authors contributed equally to this work.
Affiliation: School of Electrical Engineering, Korea University, Seoul 02841, Korea

Email: <a href="mailto:%7Bseunghyunyoo">{seunghyunyoo</a>

  
Sanghong Kim<a id="footnotex1"></a><sup>1</sup><sup>1</sup>footnotemark: 
1

Affiliation: School of Electrical Engineering, Korea University, Seoul 02841, Korea

Email: <a href="mailto:sanghongkim">sanghongkim</a>

  
Namkyung Yoon<a id="footnotex2"></a><sup>1</sup><sup>1</sup>footnotemark: 
1

Affiliation: School of Electrical Engineering, Korea University, Seoul 02841, Korea

Email: <a href="mailto:nkyoon93">nkyoon93</a>

  
Hwangnam Kim
<a id="id2"></a><sup>†</sup><sup>†</sup>thanks: Corresponding author.
Affiliation: School of Electrical Engineering, Korea University, Seoul 02841, Korea

Email: <a href="mailto:hnkim%7D@korea.ac.kr">hnkim}@korea.ac.kr</a>

<a id="abstract1"></a>

###### Abstract

Identifying molecules from mass spectrometry (MS) data remains a fundamental challenge due to the semantic gap between physical spectral peaks and underlying chemical structures. Existing deep learning approaches often treat spectral matching as a closed-set recognition task, limiting their ability to generalize to unseen molecular scaffolds. To overcome this limitation, we propose a cross-modal alignment framework that directly maps mass spectra into the chemically meaningful molecular structure embedding space of a pretrained chemical language model.
On a strict scaffold-disjoint benchmark, our model achieves a Top-1 accuracy of 42.2% in fixed 256-way zero-shot retrieval and demonstrates strong generalization under a global retrieval setting.
Moreover, the learned embedding space demonstrates strong chemical coherence, reaching 95.4% accuracy in 5-way 5-shot molecular re-identification. These results suggest that explicitly integrating physical spectral resolution with molecular structure embedding is key to solving the generalization bottleneck in molecular identification from MS data.

<a id="S1"></a>

## 1 Introduction

Mass spectrometry (MS) is one of the most widely used analytical techniques for chemical identification in scientific, industrial, and forensic fields <a href="#bib.bib1">Wood et al. (2006)</a>.

However, the spectrum measured in heterogeneous equipment can often show significant variations in the proficiency of the measurer, peak resolution, noise characteristics, and fragmentation patterns.
These equipment-dependent discrepancies lead to severe distribution shifts, which adversely affect the identification and detection performance of existing deep learning models when measuring devices or molecular scaffolds differ from the training distribution, limiting their immediate use on unseen molecules or new equipment settings.

While recent advances in cross-modal learning and chemical language models have improved the semantic understanding of molecular structures, aligning MS spectra with chemically meaningful molecular structure embeddings remains a major challenge.
The MS spectral peaks depend strongly on the collision energy of the chemicals and the detector configuration. Molecular structure embeddings capture structural semantics, but they do not directly model the physicochemical behavior manifested in mass spectrometry signals.
Moreover, publicly available MS datasets, such as MassBank, contain very heterogeneous measurement domains, creating a significant semantic gap between the physical spectrum and molecular representations <a href="#bib.bib11">Horai et al. (2010)</a>.

To address these limitations, we propose a contrastive cross-modal transfer learning framework that aligns mass spectra from heterogeneous instruments in a molecular structure embedding space to learn domain-invariant molecular representations. This approach is based on two observations.

First, cross-modal constrastive alignment allows molecular structure embeddings to inherit chemically meaningful structures from pre-trained molecular language models, thereby enhancing generalization to unseen chemical compounds.
Additionally, the proposed alignment framework naturally extends to few-shot scenarios, as chemically consistent embeddings facilitate reliable similarity-based classification even with limited support samples.

The contributions of this work are summarized as follows:

<ul>
<li>•

We reformulate molecular identification from mass spectrometry as a cross-modal semantic alignment problem and introduce a contrastive dual-encoder framework that learns to align spectral representations with molecular structure embeddings, thereby achieving zero-shot generalization to unseen chemical scaffolds.

</li>

<li>•

Instead of combining heterogeneous modalities, we employ a chemical language model whose embeddings capture molecular structural semantics, allowing spectral signal patterns to align directly with molecular structure embeddings and narrowing the semantic gap between the two modalities.

</li>

<li>•

We introduce an MS spectral encoder incorporating mass-to-charge transformation, intensity normalization, and Gaussian Fourier projections, and demonstrate their effectiveness through extensive zero-shot and few-shot evaluations in rigorous scaffold-separation settings, achieving improved accuracy and reduced episode variance among heterogeneous devices.

</li>

</ul>

The rest of this paper is organized as follows. Section 2 provides a related study on MS-based molecular data of chemistry and transfer learning. Section 3 describes the proposed framework. Section 4 presents the experiments and evaluations. Section 5 discusses the conclusions.

<a id="S2"></a>

## 2 Related Work

In this section, we review previous studies related to MS-based molecular identification, transfer learning, and few shot learning.
We focus on existing approaches dealing with spectral representation learning and cross-domain generalization, and discuss their limitations in heterogeneous instrumental conditions.
With this review, we clarify the problem we are trying to solve as a cross-modal semantic alignment problem rather than a simple pattern recognition task.

<a id="S2.SS1"></a>

### 2.1 Mass spectrometry molecular identification

MS is one of the most widely used analytical techniques for molecular identification, as it captures characteristic fragmentation patterns that reflect underlying chemical structures.
Recent studies have applied deep learning models to MS data for molecular identification, spectral matching, and hazardous substance detection
<a href="#bib.bib2">Yoon et al. (2024)</a>; <a href="#bib.bib3">Yoon and Kim (2024)</a>; <a href="#bib.bib16">Schymanski et al. (2014)</a>; <a href="#bib.bib17">Chen et al. (2024)</a>.

Most existing approaches treat MS-based identification as a closed-set classification or retrieval problem, relying on supervised learning under homogeneous measurement conditions <a href="#bib.bib25">Scott (1988)</a>; <a href="#bib.bib26">Xu et al. (2025)</a>.
Although convolutional and recurrent neural networks have been widely adopted for spectral representation learning, existing methods remain fundamentally constrained in cross-instrument generalization due to device-specific peak distortions, collision-energy–dependent fragmentation, and resolution variability.

In contrast, our work aims to address molecular identification under device-induced distribution shifts in MS data, reframing the task as cross-modal semantic alignment rather than device-specific spectral pattern learning.

By explicitly modeling fine-grained mass resolution and aligning spectral representations with molecular structure embeddings, the proposed framework addresses domain shifts that arise from both molecular diversity and instrumental variability.

<a id="S2.SS2"></a>

### 2.2 Transfer learning

Transfer learning is being studied as a key strategy for improving generalization in tasks where the learning domain and the target domain are different.
Traditional domain adaptation methods have been done by aligning the feature space between source and target data to reduce distribution mismatch. Recent approaches use metric learning, contrast objective, or cross-modal alignment to learn transfer-friendly embeddings. These methods have been applied in various fields, including image recognition, speech processing, and molecular representation learning <a href="#bib.bib27">Wei et al. (2020)</a>; <a href="#bib.bib28">Kim et al. (2022)</a>.

In chemical analysis, transfer learning has been applied to tasks such as molecular property prediction and cross-domain spectral matching. However, most existing approaches assume uniform measurement conditions or rely on closed supervised settings with labeled target-domain samples.

Unlike previous studies, our work specifically focuses on detecting substances measured across heterogeneous instruments in chemical analysis. To address this challenge, we propose a cross-modal alignment framework that bridges MS spectra and molecular structure embeddings while jointly learning domain-specific spectral representations. This aims at generalization to unseen molecules and previously unobserved measuring instruments, addressing important limitations in existing MS-based identification systems.

<a id="S2.F1"></a>


Figure 1: Overall structure of the proposed framework.

<a id="S2.SS3"></a>

### 2.3 Few-shot learning

Few-shot learning is an artificial intelligence technique that aims to recognize new classes using only a small number of labeled examples.

The general approach relies on episode learning, where the model learns to compare support samples with query samples using metric-based or embedding-based strategies <a href="#bib.bib29">Laenen and Bertinetto (2021)</a>; <a href="#bib.bib24">Qiao et al. (2019)</a>.
These methods have been studied to be effective in areas where annotated data are limited or new classes frequently appear.
However, existing learning methods implicitly assume homogeneous feature spaces between tasks, which is problematic when measuring spectra on heterogeneous instruments.

In the proposed work, we use few-shot learning to evaluate whether the learned spectral representation is generalized to new chemical classes and previously unseen instruments. By incorporating cross-modal alignment and domain-specific encoding, the proposed framework enables more stable similarity estimation under heterogeneous sensing conditions, improving performance in both zero-shot and few-shot molecular identification.

<a id="S3"></a>

## 3 System Design

This section describes the overall design of the proposed framework.
Our framework is built on a dual encoder architecture that jointly models MS signals and molecular structure embedding space.
As shown in Fig. <a href="#S2.F1">1</a>, the main design objective is to learn domain-invariant and molecular structure embeddings that generalize across heterogeneous instruments and previously unseen molecular scaffoldings, such as instrument-specific spectral distortions, acquisition condition variability, and molecular structural diversity.
To this end, the framework is designed to explicitly address both instrument-induced variability and molecular structural diversity.

<a id="S3.SS1"></a>

### 3.1 Dataset Curation and Partitioning

The MS data utilized for training is from MassBank <a href="#bib.bib11">Horai et al. (2010)</a>. To ensure rigorous evaluation, we sanitize the raw data by parsing all SMILES strings with RDKit <a href="#bib.bib10">Landrum and others (2006)</a>, discarding entries with invalid syntax or ambiguous connectivity.

We perform a <span data-e style="font-weight:bold">strict scaffold-disjoint split</span> based on the InChIKey. The InChIKey consists of three blocks, where the first block uniquely encodes the molecular skeleton, and the rest of the blocks represent stereochemistry and ionization-related variations that do not alter the core scaffold <a href="#bib.bib12">Heller et al. (2015)</a>. By splitting the dataset based on this first block, we ensure that stereoisomers, which typically exhibit almost identical mass spectra, are not distributed across training and test sets. This scaffold-disjoint protocol enforces a realistic evaluation setting in which the model must infer chemical identity from molecular structure embedding principles rather than memorizing spectral fingerprints.

<a id="S3.SS2"></a>

### 3.2 Mass Spectra Encoder

Raw mass spectra consist of sparse peaks defined by mass-to-charge ratios <code data-m>m/z</code> and intensities <code data-m>I</code>. We apply a two-stage transformation pipeline to make this physical signal amenable to deep learning.

The effectiveness of this preprocessing is further analyzed in ablation studies, demonstrating that it contributes to both accuracy and stability.

<a id="S3.SS2.SSS1"></a>

#### 3.2.1 Mass Domain Transformation

Raw mass spectra exhibit non-uniform measurement precision, where the peak width scales linearly with the mass-to-charge ratio (<code data-m>m/z</code>) <a href="#bib.bib13">Gross (2017)</a>.

From a machine learning perspective, this introduces heteroscedasticity in the input features. The significance of a numerical difference <code data-m>\Delta m</code> is not constant; high-mass regions exhibit broader spectral features compared to low-mass regions. This hinders ability of the model to learn scale-invariant representations, as the embedding space must otherwise account for varying feature density across the mass range.

To stabilize this variance and compress the dynamic range, we apply a logarithmic transformation:

<a id="S3.EGx1"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle x_{mz}=\ln(m/z+1).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(1)</td></tr></tbody>
</table>

This transformation converts the instrument’s constant relative peak width into a constant absolute peak width in the transformed space <code data-m>x_{mz}</code>, ensuring that the input resolution remains consistent for the network’s spectral encoder.

<a id="S3.SS2.SSS2"></a>

#### 3.2.2 Intensity Transformation

Spectral intensities follow a heavy-tailed power-law distribution, where a single base peak often dominates hundreds of low-abundance diagnostic ions <a href="#bib.bib14">Stein and Scott (1994)</a>. Raw intensity values often span several orders of magnitude, causing numerical instability in neural networks. The loss function becomes exclusively driven by the base peak, causing the model to ignore trace signals, while large absolute values lead to exploding gradients and NaN loss values during backpropagation. To compress this dynamic range while preserving relative peak ordering, we apply Root Mean Normalization:

<a id="S3.EGx2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle I^{\prime}=\frac{\sqrt{I}}{\max(\sqrt{I})}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(2)</td></tr></tbody>
</table>

Unlike logarithmic scaling, the square root transformation provides a balanced gradient flow. It enhances the visibility of low-intensity isotopic satellites without completely flattening the prominence of major fragments. The division by <code data-m>\max(\sqrt{I})</code> ensures all inputs lie within <code data-m>[0,1]</code>, guaranteeing numerical stability. Finally, each spectrum is represented as a sequence <code data-m>S=\{(x_{mz}^{(i)},I^{\prime(i)})\}_{i=1}^{N}</code>, sorted by transformed mass.

<a id="S3.SS2.SSS3"></a>

#### 3.2.3 Gaussian Fourier Projection

We project the scalar mass <code data-m>x_{mz}</code> into a high-dimensional Fourier space using a fixed Gaussian matrix <code data-m>\mathbf{B}\sim\mathcal{N}(0,\sigma^{2})</code> <a href="#bib.bib4">Tancik et al. (2020)</a>:

<a id="S3.EGx3"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\gamma(x_{mz})=[\cos(2\pi\mathbf{B}x_{mz}),\sin(2\pi\mathbf{B}x_{mz})].</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(3)</td></tr></tbody>
</table>

We set <code data-m>\sigma=30</code> as a fixed hyperparameter to provide sufficiently rich high-frequency mass features in the Fourier space, which helps preserve fine-grained peak variations that can be damped by spectral bias in deep networks <a href="#bib.bib6">Rahaman et al. (2019)</a>.
Compared to standard positional encodings or learned embeddings, Gaussian Fourier projection explicitly preserves high-frequency mass variations that are otherwise suppressed by spectral bias.

By explicitly encoding fine-grained mass defects, the proposed projection allows the model to distinguish chemically meaningful high-frequency variations from incidental instrument-induced noise, resulting in a more stable embedding space.

<a id="S3.SS2.SSS4"></a>

#### 3.2.4 Orthogonal Channel Fusion

To prevent the entanglement of chemical identity (m/z) and abundance (intensity), we treat the m/z–intensity pair as a single MS observation and encode them through orthogonal channels before linear fusion:

<a id="S3.EGx4"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathbf{e}_{i}=\text{Linear}(\gamma(x_{mz})\mathbin{\|}\text{MLP}(I^{\prime})).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(4)</td></tr></tbody>
</table>

This ensures that the attention mechanism can independently attend to where a peak is and how strong it is. The sequence is processed by a Transformer Encoder <a href="#bib.bib5">Vaswani et al. (2017)</a> which consists of 6 layers, 8 heads with a learnable CLS token to aggregate the global context of the entire fragmentation pattern into a single vector representation.

<a id="S3.SS3"></a>

### 3.3 Molecular Structure Encoder

We utilize ChemBERTa <a href="#bib.bib7">Chithrananda et al. (2020)</a> to extract semantic embeddings from SMILES strings, leveraging its pre-trained knowledge of chemical grammar <a href="#bib.bib15">Weininger (1988)</a>.

<a id="S3.SS3.SSS1"></a>

#### 3.3.1 Low-Rank Adaptation (LoRA)

To align the chemical space with the spectral domain, we apply LoRA <a href="#bib.bib8">Hu et al. (2022)</a> to the query <code data-m>\mathbf{W}_{q}</code>, key <code data-m>\mathbf{W}_{k}</code>, and value <code data-m>\mathbf{W}_{v}</code> projections:

<a id="S3.EGx5"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathbf{W}=\mathbf{W}_{0}+\mathbf{B}\mathbf{A}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(5)</td></tr></tbody>
</table>

Unlike standard implementations, extending adaptation to the key projection introduces the expressivity required to bridge the significant modality gap using less than 1% of trainable parameters.

<a id="S3.SS4"></a>

### 3.4 Cross-Modal Contrastive Alignment

We align the spectral embedding <code data-m>\mathbf{z}_{s}</code>, derived from MS spectra represented as unordered m/z-intensity pairs, and the molecular structure embedding <code data-m>\mathbf{z}_{m}</code> using the InfoNCE loss <a href="#bib.bib9">Oord et al. (2018)</a>:

<a id="S3.EGx6"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}\log\frac{\exp(\text{sim}(\mathbf{z}_{s,i},\mathbf{z}_{m,i})/\tau)}{\sum_{j=1}^{N}\exp(\text{sim}(\mathbf{z}_{s,i},\mathbf{z}_{m,j})/\tau)},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(6)</td></tr></tbody>
</table>

where <code data-m>N</code> denotes the batch size.

We use cosine similarity with <code data-m>\ell_{2}</code>-normalized embeddings and set the temperature <code data-m>\tau=0.07</code> following common dual-encoder retrieval practice.
This asymmetric spectrum-molecular formulation reflects the work of downstream molecular search.

This contrastive objective encourages a chemically meaningful and globally consistent molecular structure embedding space, reducing embedding drift and sensitivity to episodic sampling during few-shot evaluation.

<a id="S3.SS5"></a>

### 3.5 Overall Framework Summary

The proposed framework operates as a unified end-to-end dual-encoder pipeline. By integrating preprocessing, high-resolution spectral encoding, and cross-modal alignment, the system achieves robustness against acquisition variability and generalizes effectively to novel molecular scaffolds.

<a id="alg1"></a>

<span data-e style="font-weight:bold">Algorithm 1</span>  Heterogeneous modality Contrastive Training

0:

             Dataset <code data-m>\mathcal{D}=\{(S_{i},M_{i})\}_{i=1}^{N}</code> (Spectra, SMILES)

0:

             Parameters <code data-m>\sigma=30,\tau=0.07</code>

0:

             Encoders <code data-m>f_{\theta},g_{\phi}</code> <span data-e style="font-weight:bold">Preparation:</span>

1:

             <code data-m>\mathcal{D}_{\text{train}},\mathcal{D}_{\text{test}}\leftarrow</code> <span data-e style="font-variant:small-caps">ScaffoldSplit</span>(<code data-m>\mathcal{D}</code>) <span data-e style="font-weight:bold">Preprocessing:</span>

2:

             <span data-e style="font-weight:bold">for all</span> <code data-m>S\in\mathcal{D}_{\text{train}}</code> <span data-e style="font-weight:bold">do</span>

3:

              Sample <code data-m>m,I</code> from <code data-m>S</code>

4:

              <code data-m>x_{mz}\leftarrow\ln(m+1)</code>

5:

              <code data-m>I^{\prime}\leftarrow\sqrt{I}\,/\,\max(\sqrt{I})</code>

6:

             <span data-e style="font-weight:bold">end</span> <span data-e style="font-weight:bold">forInitialization:</span>

7:

             <code data-m>\mathbf{B}\sim\mathcal{N}(0,\sigma^{2})</code>, <code data-m>g_{\phi}\leftarrow</code> ChemBERTa+LoRA <span data-e style="font-weight:bold">Training Loop:</span>

8:

             <span data-e style="font-weight:bold">while</span> not converged <span data-e style="font-weight:bold">do</span>

9:

              <span data-e style="font-weight:bold">for</span> each batch <code data-m>(S,M)</code> in <code data-m>\mathcal{D}_{\text{train}}</code> <span data-e style="font-weight:bold">do</span>

10:

               <code data-m>S\leftarrow\text{Sort}(S,\text{ascending})</code>

11:

               <code data-m>\gamma(x_{mz})\leftarrow[\cos(2\pi\mathbf{B}x_{mz}),\sin(2\pi\mathbf{B}x_{mz})]</code>

12:

               <code data-m>\mathbf{h}_{emb}\leftarrow\text{Linear}(\gamma\mathbin{\|}I^{\prime})</code>

13:

               <code data-m>\mathbf{z}_{s}\leftarrow f_{\theta}([\texttt{CLS}]\oplus\mathbf{h}_{emb})</code>

14:

               <code data-m>\mathbf{z}_{m}\leftarrow g_{\phi}(M)</code>

15:

               <code data-m>\mathbf{z}_{s},\mathbf{z}_{m}\leftarrow\text{Normalize}(\mathbf{z}_{s}),\text{Normalize}(\mathbf{z}_{m})</code>

16:

               <code data-m>\mathcal{L}\leftarrow\text{InfoNCE}(\mathbf{z}_{s},\mathbf{z}_{m};\tau)</code>

17:

               Update <code data-m>\theta,\phi</code> to minimize <code data-m>\mathcal{L}</code>

18:

              <span data-e style="font-weight:bold">end</span> <span data-e style="font-weight:bold">for</span>

19:

             <span data-e style="font-weight:bold">end</span> <span data-e style="font-weight:bold">while</span>

<a id="S4"></a>

## 4 Experiments

In this section, we evaluate the proposed framework in a challenging and realistic setting designed to evaluate its generalization capabilities.
The proposed framework is implemented as Algorithm <a href="#alg1">1</a> to analyze episode variance in addition to average accuracy to evaluate robustness and stability in different evaluation episodes.

<a id="S4.SS1"></a>

### 4.1 Experimental Setup

<a id="S4.SS1.SSS1"></a>

#### 4.1.1 Dataset

We utilized the MassBank dataset, processed via the <span data-e style="font-weight:bold">strict scaffold-disjoint splitting protocol</span> detailed in Section <a href="#S3">3</a>. The resulting splits are as follows:

<ul>
<li>•

<span data-e style="font-weight:bold">Training Set:</span> Consists of 106,189 spectra corresponding to 14,093 unique scaffolds.

</li>

<li>•

<span data-e style="font-weight:bold">Test Set:</span> Consists of 26,159 spectra corresponding to 3,524 novel scaffolds that are structurally disjoint from the training data.

</li>

</ul>

<a id="S4.T1"></a>

<span class="ltx_transformed_inner" style="transform:translate(-170.5pt,32.4pt) scale(0.470924715225769,0.470924715225769)">
<a id="S4.T1.3.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Evaluation Setting</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Candidate Pool</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Pool Size</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Method</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Hit@1 (%)</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="7" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Fixed 256-way Zero-shot</td>
<td rowspan="5" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">

MassBank + custom dataset
(Benchmark <a href="#bib.bib18">Bushuiev et al. (2024)</a>)
</td>
<td rowspan="5" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">256</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Random</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.37</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">DeepSets</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">1.47</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Fingerprint FFN</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2.54</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">DeepSets + Fourier</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">5.24</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">MIST</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">14.64</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">MassBank only</td>
<td rowspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">256</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Random</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.39</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="font-weight:bold">Our method</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">42.16</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">Fixed Global Zero-shot</td>
<td rowspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">MassBank only</td>
<td rowspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">26k</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Random</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>&lt;0.01</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">Our method</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">3.56</span></td></tr>
</table>

</span>

Table 1:  Zero-shot molecular retrieval performance measured by Hit@1 (Top-1 accuracy). Benchmark results are reported from MassSpecGym, while our evaluations are conducted on MassBank-only candidate pools with strict scaffold disjointness. 

<a id="S4.SS1.SSS2"></a>

#### 4.1.2 Evaluation Protocols

We assess the model under two distinct settings:

<ul>
<li>•

<span data-e style="font-weight:bold">Zero-Shot Retrieval:</span> Ranking the true molecule from a large candidate pool under a global setting with all test-set molecules and a 256-candidate benchmark setting for comparison with prior work <a href="#bib.bib18">Bushuiev et al. (2024)</a>.

</li>

<li>•

<span data-e style="font-weight:bold">Few-Shot Classification:</span> 1-way, 5-way classification to evaluate robustness against instrument variability compared to meta-learning baselines <a href="#bib.bib19">Cao and Zhang (2022)</a>.

</li>

</ul>

We use 600 episodes to obtain statistically stable estimates of both mean accuracy and variance, which is essential for evaluating robustness under episodic settings.
Zero-shot retrieval evaluates whether the aligned embedding space can identify unseen molecules without any task-specific adaptation. Few-shot classification further tests whether the same embedding space remains stable under instrument-induced variability when only a few labeled examples are provided per class.

<a id="S4.SS2"></a>

### 4.2 Zero-Shot Molecular Retrieval Results

We assess the ability of the proposed model to identify correct molecular structures without task-specific fine-tuning.
To contextualize our evaluation, we compare our results with MassSpecGym, a recent benchmark for evaluating zero-shot molecular identification under controlled search protocols.

In Table <a href="#S4.T1">1</a>, we report zero-shot molecular retrieval performance under fixed candidate settings using Hit@1 as Top-1 accuracy.
The benchmark results are taken from MassSpecGym <a href="#bib.bib18">Bushuiev et al. (2024)</a>, which evaluates zero-shot retrieval under a fixed 256-way candidate pool constructed from MassBank together with additional custom datasets.
In this fixed 256-way protocol, each query spectrum is evaluated against a predefined candidate set of 256 molecules, where exactly one molecule is correct.
No precursor-mass information or auxiliary filtering is provided, and the model must identify the correct molecule solely based on the MS spectrum.
Random corresponds to uniform selection within the fixed candidate pool. DeepSets and Fingerprint FFN represent supervised spectrum-to-structure retrieval baselines using set-based aggregation and fingerprint regression, respectively, while DeepSets+Fourier augments DeepSets with Fourier features for improved peak resolution modeling. MIST is a recent strong MS representation model under the same protocol <a href="#bib.bib18">Bushuiev et al. (2024)</a>.

<a id="S4.SS2.SSS1"></a>

#### 4.2.1 Comparison with Benchmark

While MassSpecGym evaluates zero-shot performance using a candidate pool constructed from MassBank together with additional custom datasets, our evaluation is conducted using MassBank only <a href="#bib.bib18">Bushuiev et al. (2024)</a>.
Although the exact composition of the additional custom datasets differs from our setting, the Random baseline achieves Hit@1 scores of 0.37 and 0.39 under the two candidate constructions, indicating that dataset composition alone does not substantially affect evaluation difficulty.
Therefore, we can make meaningful comparisons of our methods with benchmark references under evaluation protocols as shown in Table <a href="#S4.T1">1</a>.

In these evaluations, our model achieves 42.16% Hit@1, significantly outperforming all reported benchmark baselines.
The results show that effective semantic alignment between MS spectra and molecular representations enables robust zero-shot generalization without relying on hints about mass or task-specific fine-tuning.

<a id="S4.SS2.SSS2"></a>

#### 4.2.2 Global Retrieval Performance.

In addition to the fixed 256-way setting used for comparison with state-of-the-art benchmarks, we further evaluate our method under a substantially more challenging fixed global candidate pool consisting of approximately 26,000 molecules from MassBank.
While the input condition remains identical, this setting increases the candidate space by over two orders of magnitude, requiring the model to select the correct molecule from a much larger set in a zero-shot manner.
Such a large-scale evaluation demands high discriminative precision, as successful retrieval relies on globally well-aligned chemical representations across the entire embedding space.
To the best of our knowledge, zero-shot molecular retrieval under a fixed candidate pool of this scale has not been previously reported.

Even under this extreme condition, our model achieves a Hit@1 of 3.56% and a Hit@10 of 17.58%, as shown in Table <a href="#S4.T1">1</a>.
These results indicate non-trivial large-scale retrieval capability and highlight the potential of the proposed framework for hint-free molecular identification beyond conventional benchmark settings.

<a id="S4.T2"></a>

<span class="ltx_transformed_inner" style="transform:translate(-70.6pt,19.3pt) scale(0.549983269357315,0.549983269357315)">
<a id="S4.T2.3.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Model</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">1-shot Accuracy (%)</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">5-shot Accuracy (%)</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Baseline++ (CNN)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">63.47</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">79.09</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">ProtoNet (CNN)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">62.61</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">78.01</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">TSL&#95;MFL (CNN)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">64.37</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">73.25</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">RelationNet (CNN)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">52.75</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">69.40</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">MatchingNet (FC)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">59.72</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">67.89</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Our Work</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">88.01</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">95.40</span></td></tr>
</table>

</span>

Table 2: 
Average accuracy under 5-way 5-query episodic evaluation over 600 episodes.

<a id="S4.F2"></a>

<a id="S4.F2.sf1"></a>


(a) 1-shot accuracy (5-way, 5-query, 600 episodes).

<a id="S4.F2.sf2"></a>


(b) 5-shot accuracy (5-way, 5-query, 600 episodes).

Figure 2: 
Few-shot identification performance with episodic variance.
Error bars indicate standard deviation across evaluation episodes.

<a id="S4.SS3"></a>

### 4.3 Few-Shot Classification and Comparison

To validate the effectiveness of our proposed framework under heterogeneous instrument conditions, we conducted 5-way <code data-m>K</code>-shot classification experiments.
We compare our method with standard metric-based meta-learning baselines, including TSL-MFL, MatchingNet, RelationNet, and Baseline <a href="#bib.bib20">Sun et al. (2025)</a>; <a href="#bib.bib21">Wei et al. (2022)</a>; <a href="#bib.bib22">Zhuang et al. (2018)</a>; <a href="#bib.bib23">Chen et al. (2021)</a>.

<a id="S4.SS3.SSS1"></a>

#### 4.3.1 Evaluation with Comparative Models.

As summarized in Table <a href="#S4.T2">2</a>, our framework consistently outperforms all baseline methods in both 1-shot and 5-shot scenarios.
While traditional meta-learning approaches struggle to cope with the domain shift induced by unseen chemical scaffolds and heterogeneous acquisition conditions, our method demonstrates markedly superior generalization.
Specifically, our approach achieves <span data-e style="font-weight:bold">88.01%</span> accuracy in the 1-shot setting and <span data-e style="font-weight:bold">95.40%</span> accuracy in the 5-shot setting, suggesting that aligning spectral representations with chemically meaningful semantics yields a more robust molecular structure embedding space than learning purely from spectral statistics.

<a id="S4.SS3.SSS2"></a>

#### 4.3.2 Evaluation of Noise Robustness.

The substantial performance improvement from 1-shot to 5-shot with <code data-m>\Delta+7.39\%</code> suggests that the learned metric space supports effective prototype averaging, which helps suppress spectral variability and measurement noise under previously unseen conditions.
As shown in Fig. <a href="#S4.F2">2</a>, the proposed method achieves both higher mean accuracy and substantially lower episodic variance than metric-based baselines, demonstrating improved stability under heterogeneous instrument conditions.

<a id="S4.T3"></a>

<span class="ltx_transformed_inner" style="transform:translate(-140.9pt,19.1pt) scale(0.37490686957619,0.37490686957619)">
<a id="S4.T3.3.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Ablation Setting</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Zero-Shot (R@1, 256-way)</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">5-way 5-shot Acc. (%)</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Full Model (Ours)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">42.16</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">95.40</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Without Gaussian Fourier Projection</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">32.95</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">89.44</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Without Contrastive Loss (MSE)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">38.54</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">91.59</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">Frozen ChemBERTa Encoder</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">40.55</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">95.32</td></tr>
</table>

</span>

Table 3: 
Ablation study on components of the proposed framework.

<a id="S4.SS4"></a>

### 4.4 Ablation Study

Table <a href="#S4.T3">3</a> summarizes the ablation results of the proposed framework.
Removing the Gaussian Fourier projection consistently degrades performance in both zero-shot retrieval and few-shot classification, demonstrating that preserving fine-grained mass-to-charge variations is critical for robust generalization under heterogeneous instrument conditions.

Replacing the contrastive InfoNCE objective with a mean squared error loss results in a noticeable performance drop, indicating that contrastive alignment is essential for effective cross-modal generalization between MS spectra and molecular embeddings.
Freezing the pretrained ChemBERTa encoder results in only a marginal performance change, indicating that the proposed cross-modal alignment effectively leverages the semantic structure already encoded in the chemical language model, rather than relying on task-specific fine-tuning.

Overall, these results show that the performance gains of the proposed framework do not stem from isolated architectural choices, but from a principled integration of physical spectral modeling and molecular structure embeddings, enabling stable and transferable molecular identification across heterogeneous MS instruments.

<a id="S5"></a>

## 5 Conclusion

We proposed a contrastive cross-modal transfer learning framework for molecular identification across heterogeneous MS instruments.
Through explicit alignment between MS spectra and molecular structure embeddings, the proposed framework acquires domain-invariant representations that generalize effectively across unseen molecular scaffolds and novel instruments.
This alignment enables the model to bridge spectral signal patterns with chemically meaningful molecular structure embeddings, rather than relying on instrument-specific spectral statistics.
Experimental results demonstrate consistent performance gains in both zero-shot and few-shot settings, outperforming existing metric-based and cross-domain learning approaches while exhibiting substantially improved stability under instrument-level domain shifts.

Future work will explore extending the proposed framework to additional sensing modalities and further strengthening cross-domain generalization in heterogeneous sensing environments.

<a id="Ax1"></a>

## Acknowledgments

This work was supported by Korea Research Institute of defense Technology planning and advancement (KRIT) grant funded by Defense Acquisition Program Administration (DAPA) (KRIT-CT-21-034).

<a id="bib"></a>


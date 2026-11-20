<!-- Source: arXiv https://arxiv.org/abs/2603.10950v2 (v2, 10 Aug 2026; exact-version HTML https://arxiv.org/html/2603.10950v2). Fetched 2026-11-19. Conversion: reading-list tools/convert_papers.py (source-audited HTML edition; equations kept as LaTeX source from the HTML, figures omitted), page images and wrappers stripped, references removed. -->

---

# When should we trust the annotation? Selective prediction
for molecular structure retrieval from mass spectra

Mira Jürgens

Email: <a href="mailto:mira.juergens@ugent.be">mira.juergens@ugent.be</a>

Affiliation: Department of Data Analysis and Mathematical Modeling, Ghent University, Coupure Links 653, Ghent, 9000, Belgium

  
Gaetan De Waele

Email: <a href="mailto:gaetan.dewaele@uantwerpen.be">gaetan.dewaele@uantwerpen.be</a>

Affiliation: Department of Computer Science, University of Antwerp, Middelheimlaan 1, Antwerp, 2020, Belgium

  
Morteza Rakhshaninejad

Email: <a href="mailto:morteza.rakhshaninejad@ugent.be">morteza.rakhshaninejad@ugent.be</a>

Affiliation: Department of Data Analysis and Mathematical Modeling, Ghent University, Coupure Links 653, Ghent, 9000, Belgium

  
Willem Waegeman

Email: <a href="mailto:willem.waegeman@ugent.be">willem.waegeman@ugent.be</a>

Affiliation: Department of Data Analysis and Mathematical Modeling, Ghent University, Coupure Links 653, Ghent, 9000, Belgium

<a id="abstract1"></a>

###### Abstract

Machine learning methods for identifying molecular structures from tandem mass spectra (MS/MS) have advanced rapidly,
yet current approaches still exhibit significant error rates. In high-stakes applications such as clinical metabolomics and environmental
screening, incorrect annotations can have serious consequences, making it essential to determine when a prediction can be trusted.
In this work, we introduce a selective prediction framework for molecular structure retrieval from MS/MS spectra,
separating low-risk predictions automatically from lower-confidence predictions.
We formulate the problem within the risk-coverage tradeoff framework and systematically
evaluate uncertainty quantification strategies at three levels:
input-level distance in the learned representation, fingerprint-level uncertainty over predicted molecular fingerprint bits,
and retrieval-level uncertainty over candidate rankings. We compare scoring functions including first-order confidence measures, aleatoric and
epistemic uncertainty estimates from second-order distributions, as well as distance-based measures in the latent space.
All experiments are conducted on the MassSpecGym benchmark.
Our analysis reveals that while fingerprint-level uncertainty scores are poor proxies for retrieval success,
retrieval-level total uncertainty provides the overall strongest rejection criterion, and first-order
confidence measures are computationally inexpensive, strong baselines.
We demonstrate that by applying distribution-free risk control via generalisation bounds,
practitioners can specify a tolerable error rate and obtain a subset of annotations satisfying that constraint with high probability.

<span data-e style="font-weight:bold">Scientific contribution</span>: This work provides a systematic evaluation of selective
prediction for molecular structure retrieval from mass spectra, quantifying uncertainty at
three levels of the retrieval pipeline: the predicted molecular fingerprint, the input embedding, and
the retrieval-level candidate ranking. Our central finding is that the most informative uncertainty is
the one whose level matches the target loss: retrieval-level scores are most effective when the target
is retrieval accuracy, whereas fingerprint-level uncertainty is most effective when the
target is fingerprint similarity. We show how
distribution-free risk control can be applied to obtain provable finite-sample guarantees on annotation quality,
turning molecular identification into an uncertainty-aware decision process.

###### keywords

metabolomics, molecular retrieval, uncertainty quantification, selective prediction, risk control

<a id="S1"></a>

### 1 Introduction

<a id="S1.F1"></a>

<img src="assets/3081a04b7a-figure_1_metabolomics.png" alt="Refer to caption" />

Figure 1: Overview of the selective prediction framework for molecular structure retrieval from tandem mass spectra.
<span data-e style="font-weight:bold">(a)</span> Fingerprint-based molecular retrieval. A tandem mass spectrum <code data-m>\boldsymbol{x}</code> is mapped by a model <code data-m>f</code>
to a vector of bitwise probabilities <code data-m>\boldsymbol{\theta}\in[0,1]^{4096}</code>. Each candidate fingerprint
<code data-m>\boldsymbol{c}_{j}</code> in the instance-specific candidate set <code data-m>\mathcal{C}_{i}</code> is scored by cosine similarity
<code data-m>s_{j}=\mathrm{sim}(\boldsymbol{\theta},\mathbf{c}_{j})</code>, and candidates are ranked by descending score.
<span data-e style="font-weight:bold">(b)</span> Sources of uncertainty in the learned representation space. Aleatoric uncertainty is due to
inherent noise and ambiguity in the data, and can arise for structurally similar molecules.
Epistemic uncertainty reflects a general lack of knowledge, and arises in regions of the representation space that are far from training data.
<span data-e style="font-weight:bold">(c)</span> Selective prediction. Left: test spectra are sorted by confidence in descending order.
A threshold <code data-m>\tau</code> partitions spectra into accepted and rejected predictions. Right: sweeping the threshold <code data-m>\tau</code>
over its full range traces the risk-coverage curve, where different points on the curve correspond to different risk-coverage trade-offs.

Untargeted metabolomics generates vast numbers of tandem mass spectra (MS/MS), yet only approximately <code data-m>10\%</code> of detected features
can be annotated with molecular structures <a href="#bib.bib11">Böcker and Dührkop (2016)</a>; <a href="#bib.bib12">Hähnke et al. (2018)</a>, a deficit also known as
<span data-e style="font-style:italic">dark matter</span> of metabolomics <a href="#bib.bib9">da Silva et al. (2015)</a>; <a href="#bib.bib10">Bittremieux et al. (2022)</a>.
This difficulty stems from different sources, including a fundamental mismatch between the vast chemical space and
the limited coverage of spectral reference libraries,
the inherent complexity of molecular fragmentation, and the variability of spectra across instrument settings and ionization conditions.
The correct identification
of the molecular structure from a mass spectrum is hence considered a very challenging task,
while being of fundamental importance with applications in drug discovery <a href="#bib.bib26">Aebersold and Mann (2003)</a>; <a href="#bib.bib27">Meissner et al. (2022)</a>; <a href="#bib.bib28">Skinnider et al. (2021)</a>,
environmental biochemistry <a href="#bib.bib29">Picó and Barceló (2020)</a>; <a href="#bib.bib25">Hollender et al. (2017)</a> and clinical diagnostics <a href="#bib.bib24">Miller et al. (2015)</a>.
A growing body of literature uses machine learning methods to tackle this problem, where two main paradigms are formed by
<span data-e style="font-style:italic">molecular retrieval</span> <a href="#bib.bib16">Dührkop et al. (2015)</a>; <a href="#bib.bib6">Wei et al. (2019)</a>; <a href="#bib.bib1">Goldman et al. (2023)</a>; <a href="#bib.bib2">Kalia et al. (2025)</a> and
<span data-e style="font-style:italic">de novo structure elucidation</span> <a href="#bib.bib20">Stravs et al. (2022)</a>; <a href="#bib.bib21">Butler et al. (2023)</a>; <a href="#bib.bib22">Bohde et al. ()</a>; <a href="#bib.bib23">Han et al. ()</a>.
The retrieval paradigm, which is the focus of this work, predicts a molecular representation
from the query spectrum and ranks candidate structures from a molecular database via a similarity function.
The classical approach within this paradigm is molecular fingerprint prediction <a href="#bib.bib16">Dührkop et al. (2015)</a>; <a href="#bib.bib6">Wei et al. (2019)</a>; <a href="#bib.bib1">Goldman et al. (2023)</a>,
where a model learns to map spectra to binary fingerprint vectors encoding the presence or absence of molecular substructures <a href="#bib.bib14">Rogers and Hahn (2010)</a>; <a href="#bib.bib15">Bajusz et al. (2015)</a>.
More recently, joint embedding approaches avoid explicit fingerprint prediction
and instead learn a shared latent space in which spectra and molecules can be compared directly via cosine similarity <a href="#bib.bib2">Kalia et al. (2025)</a>; <a href="#bib.bib5">Xie et al. (2025)</a>.

The pace of progress in retrieval-based identification has been substantial.
CSI:FingerID <a href="#bib.bib16">Dührkop et al. (2015)</a> trains an array of support vector machines, one per molecular property, using
multiple kernel learning over fragmentation tree similarities to predict molecular fingerprints from MS/MS spectra.
It was the first method to substantially outperform in silico fragmentation tools such as MetFrag <a href="#bib.bib18">Ruttkies et al. (2016)</a>
and CFM-ID <a href="#bib.bib19">Allen et al. (2014)</a>, and became the core of the widely adopted SIRIUS framework <a href="#bib.bib17">Dührkop et al. (2019)</a>.
Building on this pipeline, COSMIC <a href="#bib.bib56">Hoffmann et al. (2022)</a> introduced supervised confidence scoring
for the top-ranked CSI:FingerID annotation of each spectrum, combining calibrated CSI:FingerID scores
with candidate-list, fragmentation-tree and fingerprint features to prioritize high-confidence hits.
MIST <a href="#bib.bib1">Goldman et al. (2023)</a> subsequently introduced a transformer architecture that encodes
MS/MS peaks as chemical formula vectors rather than binned <code data-m>m/z</code> values, thereby implicitly featurizing
pairwise neutral losses between fragments. The introduction of the MassSpecGym benchmark <a href="#bib.bib13">Bushuiev et al. (2024)</a>,
comprising 231,104 labeled spectra with structure-disjoint evaluation splits based on molecular similarity,
provided a standardized basis for comparing retrieval methods. Joint embedding approaches, which embed molecules
and spectra in a shared latent space and rank candidates by cosine similarity
rather than by comparing explicit fingerprint reconstructions, have since demonstrated substantial improvements.
JESTR <a href="#bib.bib2">Kalia et al. (2025)</a> treats molecules and their spectra as two views of the same underlying object
and trains molecular and spectral encoders jointly using contrastive multiview coding <a href="#bib.bib3">Tian et al. (2020)</a>.
GMLR <a href="#bib.bib4">Zhang et al. (2025)</a> initializes the molecular encoder from ChemFormer <a href="#bib.bib51">Irwin et al. (2022)</a>
and jointly finetunes it during contrastive training.

Despite this rapid progress, a significant error rate at the current state of the art remains consequential for downstream applications.
In clinical metabolomics, incorrect identifications can delay or misdirect diagnosis of inborn errors of the metabolism <a href="#bib.bib24">Miller et al. (2015)</a>.
In environmental nontarget screening, annotations directly inform regulatory decisions on chemical contamination <a href="#bib.bib25">Hollender et al. (2017)</a>.
These examples illustrate that predictive accuracy alone, without a mechanism to express the reliability of individual predictions,
is insufficient for trustworthy metabolomics.
To avoid making unreliable predictions, correct uncertainty quantification can help to build
a trustworthy deployment of machine learning pipelines. <span data-e style="font-style:italic">Selective prediction</span> <a href="#bib.bib35">Pudil et al. (1992)</a>; <a href="#bib.bib34">Chow (2009)</a>; <a href="#bib.bib36">El-Yaniv and others (2010)</a>
provides a powerful tool to reduce the error rate by abstaining from making a prediction when the uncertainty
is too high. A selective classifier augments a prediction function with a selection function that determines,
for each input, whether to predict or to abstain, thereby trading off <span data-e style="font-style:italic">coverage</span>, i.e. the fraction of
inputs on which the model commits, for lower <span data-e style="font-style:italic">risk</span> on accepted predictions <a href="#bib.bib36">El-Yaniv and others (2010)</a>; <a href="#bib.bib37">Geifman and El-Yaniv (2017)</a>.

The effectiveness of selective prediction depends on the scoring function
that decides which predictions to trust.
A natural source of such scores is predictive uncertainty, which can be
decomposed into <span data-e style="font-style:italic">aleatoric</span> uncertainty, arising from irreducible
noise or ambiguity in the data, and <span data-e style="font-style:italic">epistemic</span> uncertainty,
reflecting the model’s lack of knowledge due to limited
training data <a href="#bib.bib30">Hüllermeier and Waegeman (2021)</a>; <a href="#bib.bib31">Kendall and Gal (2017)</a>.
In mass spectrometry, aleatoric uncertainty is inherent to the
measurement process: structural isomers can produce nearly
indistinguishable fragmentation
patterns <a href="#bib.bib49">Xu et al. (2015)</a>, and spectra of the
same compound vary with collision energy, instrument type, and
acquisition conditions.
Epistemic uncertainty on the other hand reflects limitations of the learned model,
arising from finite training data, model misspecification,
and distributional shift between train and test data.
Until now, no empirical consensus exists for which of these uncertainty types is most informative for selective prediction.
We therefore analyse both components separately throughout this work.

In this work, we introduce a systematic selective prediction framework for molecular structure retrieval from MS/MS spectra (Figure <a href="#S1.F1">1</a>).
We formulate the retrieval problem within the risk-coverage tradeoff framework and evaluate
uncertainty quantification strategies at three levels:
<span data-e style="font-style:italic">input-level</span> distance in the learned representation, <span data-e style="font-style:italic">bitwise</span> uncertainty over predicted
molecular fingerprint bits, and <span data-e style="font-style:italic">retrieval-level</span> uncertainty over candidate rankings. We compare
first-order confidence measures, epistemic uncertainty estimates from posterior approximations, and
distance-based measures in the learned representation space.
To provide finite-sample guarantees, we apply distribution-free risk control
via the SGR algorithm <a href="#bib.bib37">Geifman and El-Yaniv (2017)</a>,
yielding provable bounds on the risk among accepted annotations under exchangeability.
Our analysis reveals that while standard epistemic uncertainty estimates fail to improve selective prediction performance
in this setting,
computationally inexpensive first-order confidence measures based on retrieval
provide effective selection functions.
We demonstrate that selective prediction enables practitioners to specify a tolerable error rate
and obtain a subset of annotations satisfying that constraint with high probability,
transforming molecular identification into an uncertainty-aware decision process.
Section <a href="#S2">2</a> introduces the main framework, uncertainty estimation and evaluation methods,
Section <a href="#S3.F2">2</a> presents the experimental evaluation and discussion,
and Section <a href="#S4">4</a> concludes with implications and limitations.

<a id="S2"></a>

### 2 Methods

<a id="S2.SS1"></a>

#### 2.1 Problem setting: fingerprint-based molecular retrieval

Let <code data-m>\mathcal{X}</code> denote the input space of tandem mass spectra and let
<code data-m>\mathcal{Y}\subseteq\{0,1\}^{D}</code> denote the output space of molecular fingerprints,
where <code data-m>D\in\mathbb{N}</code> is the fingerprint dimensionality.
Each fingerprint is a binary vector encoding the presence or absence of
predefined molecular substructures.
We assume access to a dataset
<code data-m>\mathcal{D}=\{(\mathbf{x}_{i},\mathbf{y}_{i},\mathcal{C}_{i})\}_{i=1}^{N}</code>
of <code data-m>N</code> labeled instances, where <code data-m>\mathbf{x}_{i}\in\mathcal{X}</code> is a tandem mass
spectrum, <code data-m>\mathbf{y}_{i}\in\mathcal{Y}</code> the molecular fingerprint of the true molecule, and
<code data-m>\mathcal{C}_{i}=\{\mathbf{c}_{i,1},\ldots,\mathbf{c}_{i,M_{i}}\}\subset\mathcal{Y}</code>
an instance-specific candidate set of <code data-m>M_{i}</code> molecular fingerprints retrieved from
a chemical database.
By construction, the true fingerprint satisfies
<code data-m>\mathbf{y}_{i}\in\mathcal{C}_{i}</code>.

Molecular identification proceeds in two stages.
First, a model <code data-m>f:\mathcal{X}\to\Theta\subseteq[0,1]^{D}</code> predicts a vector of bitwise
probabilities <code data-m>\boldsymbol{\theta}=(\theta_{1},\dots,\theta_{D})^{T}</code>, where each component
<code data-m>\theta_{d}</code> estimates the probability of the <code data-m>d</code>-th substructure being
present.
Second, a similarity function <code data-m>\mathrm{sim}:[0,1]^{D}\times\{0,1\}^{D}\to\mathbb{R}</code>
is used to score each candidate <code data-m>\mathbf{c}\in\mathcal{C}_{i}</code> against the
prediction.
In this work we use the cosine similarity,

<a id="S2.E1"></a>
<table>
<tbody>
<a id="S2.E1X"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle s_{j}(\mathbf{x})</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\mathrm{sim}(\boldsymbol{\theta},\mathbf{c}_{j})</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="2" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(1)</td></tr>
<a id="S2.E1Xa"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_eqn_cell&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\frac{\boldsymbol{\theta}^{\top}\mathbf{c}_{j}}{\|\boldsymbol{\theta}\|_{2}\,\|\mathbf{c}_{j}\|_{2}}\,,\qquad j=1,\ldots,M_{i}\,.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

Candidates are ranked by descending score, and the top-<code data-m>K</code> set
<code data-m>\mathcal{S}_{K}(\mathbf{x})\subset\mathcal{C}_{i}</code> consists of the <code data-m>K</code> highest-scoring
candidates.
Retrieval performance is measured by the <em><span data-e style="font-style:italic">hit rate at <code data-m>K</code></span></em>,

<a id="S2.E2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{Hit@}K(\mathbf{x},\mathbf{y})=\mathbb{I}\!\left[\mathbf{y}\in\mathcal{S}_{K}(\mathbf{x})\right],</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(2)</td></tr></tbody>
</table>

where <code data-m>\mathbb{I}[\cdot]</code> denotes the indicator function, which equals one if the condition is satisfied and zero otherwise.
This metric captures the practical utility of the retrieval pipeline, as it directly reflects the probability
of the true molecule being among the top-<code data-m>K</code> candidates.
We evaluate <code data-m>K\in\{1,5,20\}</code> throughout this work.

Two properties of this setting are particularly relevant for uncertainty
quantification.
First, the candidate set size <code data-m>M_{i}</code> varies across instances, since it is
determined by external database queries based on precursor mass or molecular
formula.
Second, the task exhibits a two-stage structure in which
retrieval quality directly depends on the quality of the predicted fingerprint. Whether uncertainty
at the bit level transfers to the retrieval level is analysed in Section <a href="#S3.F2">2</a>.

<a id="S2.SS2"></a>

#### 2.2 Selective prediction

In many applications, making no prediction is preferable to making an
incorrect one <a href="#bib.bib34">Chow (2009)</a>; <a href="#bib.bib36">El-Yaniv and others (2010)</a>.
Selective prediction formalizes this idea by augmenting a predictor <code data-m>f</code> with a
<em><span data-e style="font-style:italic">selection function</span></em> <code data-m>g:\mathcal{X}\to\{0,1\}</code> that decides, for each
input, whether to commit to the prediction or to
abstain.
The resulting selective classifier <code data-m>(f,g)</code> operates as

<a id="S2.E3"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>(f,g)(\mathbf{x})=\begin{cases}f(\mathbf{x}),&amp;\text{if }g(\mathbf{x})=1,\\
\text{abstain},&amp;\text{if }g(\mathbf{x})=0.\end{cases}</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(3)</td></tr></tbody>
</table>

In practice, the selection function is defined via a <em><span data-e style="font-style:italic">scoring function</span></em>
<code data-m>\kappa:\mathcal{X}\to\mathbb{R}</code> that quantifies the model’s confidence in
its prediction, together with a threshold <code data-m>\tau\in\mathbb{R}</code>:

<a id="S2.E4"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>g_{\tau}(\mathbf{x})=\mathbb{I}\!\left[\kappa(\mathbf{x})\geq\tau\right].</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(4)</td></tr></tbody>
</table>

Instances for which the confidence falls below <code data-m>\tau</code> are rejected.
Here, rejecting an instance means that it is not accepted for automated annotation. The
prediction is not deleted, but can be kept as a lower-confidence candidate that can be handled
separately, for instance by an expert.
Different choices of <code data-m>\kappa</code> are compared in Section <a href="#S2.SS3">2.3</a>.
The quality of a selective classifier is characterized by two quantities.
The <em><span data-e style="font-style:italic">coverage</span></em> measures the fraction of instances on which the model
commits to a prediction,

<a id="S2.E5"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\varphi(f,g)=\mathbb{E}[g(\mathbf{x})],</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(5)</td></tr></tbody>
</table>

and the <em><span data-e style="font-style:italic">selective risk</span></em> measures the expected loss restricted to accepted
instances,

<a id="S2.E6"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>R(f,g)=\frac{\mathbb{E}[\ell(f(\mathbf{x}),\mathbf{y})\cdot g(\mathbf{x})]}{\varphi(f,g)},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(6)</td></tr></tbody>
</table>

where <code data-m>\ell:\Theta\times\mathcal{Y}\rightarrow\mathbb{R}</code> denotes a task-specific loss function.
For the retrieval task, we define
<code data-m>\ell_{K}(f(\mathbf{x}),\mathbf{y})=1-\mathrm{Hit@}K(\mathbf{x},\mathbf{y})</code>,
so that <code data-m>R(f,g)</code> represents the miss rate among accepted predictions.
The central trade-off in selective prediction is between risk and coverage:
a more stringent threshold <code data-m>\tau</code> reduces the risk among selected instances
but also lowers coverage. This trade-off is visualized through
<em><span data-e style="font-style:italic">risk-coverage curves</span></em>, which show the selective risk as a function of coverage
for varying <code data-m>\tau</code>.

<a id="S2.SS3"></a>

#### 2.3 Scoring functions

The effectiveness of selective prediction depends critically on the
scoring function <code data-m>\kappa:\mathcal{X}\rightarrow\mathbb{R}</code> that drives the selection function in
Eqn. (<a href="#S2.E4">4</a>).
A well-chosen <code data-m>\kappa</code> assigns high values to inputs where the expected
risk is low, enabling a favorable risk-coverage trade-off.
Since the fingerprint-based retrieval pipeline operates in two stages,
uncertainty can arise at different levels, and it is a priori
unclear which characterization yields the most informative selection
criterion.
We therefore investigate scoring functions from three complementary
families (summarised in Table <a href="#S2.T1">1</a>), distinguished by the level on which uncertainty is measured:
<span data-e style="font-style:italic">fingerprint-level</span> scores derived from the predicted bit
probabilities,
<span data-e style="font-style:italic">retrieval-level</span> scores operating on the induced candidate
ranking, and <span data-e style="font-style:italic">distance-based</span> scores that measure proximity
to the training distribution in representation space.
Within the first two families, we further distinguish between
<span data-e style="font-style:italic">first-order</span> scores that can be computed from a single
model prediction, and <span data-e style="font-style:italic">second-order</span> scores that require
an approximate posterior distribution over model parameters.
All <code data-m>\kappa</code> are oriented so that higher values indicate greater
confidence.
Formal definitions of all scoring functions are given in
Appendix <a href="#S5">5</a>.

<a id="S2.SS3.SSSx1"></a>

##### Candidate probabilities

Several scoring functions operate not on the raw similarity
scores <code data-m>s_{j}(\mathbf{x})</code> but on a probability distribution over
candidates.
We obtain this by applying a temperature-scaled softmax,

<a id="S2.E7"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>p_{j}(\mathbf{x})=\frac{\exp\!\bigl[s_{j}(\mathbf{x})/T\bigr]}{\sum_{k=1}^{M_{i}}\exp\!\bigl[s_{k}(\mathbf{x})/T\bigr]}\,,\qquad j=1,\ldots,M_{i}\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(7)</td></tr></tbody>
</table>

with temperature <code data-m>T&gt;0</code>.
The resulting distribution converts raw
similarity scores into a categorical distribution over candidates,
which serves as the basis for both the first-order and the
uncertainty-decomposition-based scoring functions below.

<a id="S2.SS3.SSSx2"></a>

##### First-order uncertainty scores

The simplest scoring functions require only a single predicted
candidate distribution and no access to an ensemble or posterior
approximation.
The <em><span data-e style="font-style:italic">confidence</span></em> <code data-m>\kappa_{\mathrm{conf}}=\max_{j}\,p_{j}(\mathbf{x})</code>
equals the probability assigned to the top-ranked candidate,
following the maximum softmax probability
baseline <a href="#bib.bib55">Hendrycks and Gimpel (2017)</a> widely used for
misclassification detection.
The <em><span data-e style="font-style:italic">score gap</span></em>
<code data-m>\kappa_{\mathrm{gap}}=s_{(1)}(\mathbf{x})-s_{(2)}(\mathbf{x})</code>
measures the difference between the two highest pre-softmax similarity
scores, indicating how separated the top candidate is
from its nearest competitor.
Both scores capture how peaked the candidate distribution is.
Because they require no repeated inference, they are
computationally inexpensive and applicable to any retrieval model.

<a id="S2.T1"></a>

Table 1: Overview of different scoring functions <code data-m>\kappa</code> investigated in this
work. All scores are oriented so that higher values indicate
greater confidence. “Order” indicates whether the score requires
a single prediction (1st) or multiple
samples from a posterior distribution (2nd). Formal definitions are given in
Appendix <a href="#S5">5</a>.

<a id="S2.T1.5"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">Score</th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">Level</th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">Order</th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Description
</span></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\kappa_{\mathrm{conf}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Retrieval</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">1st</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_border_t&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Max. candidate probability
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{gap}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Retrieval</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">1st</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Difference between top-two similarity scores
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{tot}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Fingerprint</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2nd</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Total predictive entropy (fingerprint)
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{al}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Fingerprint</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2nd</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Aleatoric uncertainty (fingerprint)
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{ep}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Fingerprint</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2nd</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Epistemic uncertainty (fingerprint)
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Retrieval</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2nd</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Total predictive entropy (candidate ranking)
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{al}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Retrieval</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2nd</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Aleatoric uncertainty (candidate ranking)
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{ep}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Retrieval</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2nd</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Epistemic uncertainty (candidate ranking)
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Retrieval</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">2nd</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Rank variance of top-<code data-m>K</code> set across samples
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{knn}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Input</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">1st</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Deep <code data-m>k</code>-nearest-neighbor distance
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\kappa_{\mathrm{mah}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">Input</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">1st</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_border_bb&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:148.3pt">
Mahalanobis distance
</span></td></tr>
</tbody>
</table>

<a id="S2.SS3.SSSx3"></a>

##### Second-order uncertainty scores

A richer family of scoring functions decomposes predictive uncertainty
into aleatoric and epistemic components.
This decomposition requires not a single prediction, but a distribution
over predictions, obtained by placing a <em><span data-e style="font-style:italic">second-order distribution</span></em>
<code data-m>q(\boldsymbol{\theta}\mid\mathbf{x})</code> over the model’s predicted
fingerprint probabilities <a href="#bib.bib32">Bengs et al. (2022)</a>.
In practice, this distribution is intractable and is approximated by
drawing <code data-m>S</code> samples, e.g. from independently trained ensemble
members or stochastic forward passes.
We index these samples by parenthesized superscripts,
<code data-m>\boldsymbol{\theta}^{(r)}</code>, <code data-m>r=1,\ldots,S</code>. The sample-specific candidate
score is
<code data-m>s_{j}^{(r)}(\mathbf{x})=\mathrm{sim}(\boldsymbol{\theta}^{(r)},\mathbf{c}_{j})</code>, and
<code data-m>p_{j}^{(r)}(\mathbf{x})</code> denotes the corresponding candidate probability
obtained through Eqn. (<a href="#S2.E7">7</a>).
Given these samples, the information-theoretic
decomposition <a href="#bib.bib47">Depeweg et al. (2018)</a> then decomposes the
entropy of the averaged prediction (total uncertainty) into the mean entropy of
individual sample predictions (aleatoric uncertainty) and their mutual
information with the model parameters (epistemic uncertainty).

<a id="S2.SS3.SSSx4"></a>

##### Uncertainty levels

The decomposition can be applied at two levels.
At the <em><span data-e style="font-style:italic">fingerprint level</span></em>, each predicted bit probability
<code data-m>\theta_{d}</code> is treated as a Bernoulli parameter, and the decomposition
is applied independently to each of the <code data-m>D</code> bits and then
aggregated <a href="#bib.bib38">Sale et al. (2024)</a>,
yielding scores
<code data-m>\kappa_{\mathrm{bit}}^{\mathrm{tot}}</code>,
<code data-m>\kappa_{\mathrm{bit}}^{\mathrm{al}}</code>, and
<code data-m>\kappa_{\mathrm{bit}}^{\mathrm{ep}}</code>.
At the <em><span data-e style="font-style:italic">retrieval level</span></em>, the decomposition is instead applied
to the candidate probability distributions induced by each posterior
sample, yielding retrieval-level scores
<code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code>,
<code data-m>\kappa_{\mathrm{ret}}^{\mathrm{al}}</code>, and
<code data-m>\kappa_{\mathrm{ret}}^{\mathrm{ep}}</code>.
These scores capture uncertainty about which candidate is
correct rather than about individual fingerprint bits.
Which level provides the more informative selection criterion is an
empirical question addressed in Section <a href="#S3.F2">2</a>.
As an additional second-order measure, we consider the <em><span data-e style="font-style:italic">rank variance</span></em>
<code data-m>\kappa_{\mathrm{rank}}</code>, which quantifies the stability of the top-<code data-m>K</code>
candidate set across posterior samples.
For each input, the top-<code data-m>K</code> candidates are identified under the mean
prediction and re-ranked under every posterior sample, and the rank variance
is the average variance of these ranks across samples.
The motivation is structural: for <code data-m>K=1</code>, retrieval success reduces
to identifying the top candidate, which confidence directly captures.
For <code data-m>K&gt;1</code>, it becomes a set-membership question, and
the relevant uncertainty concerns the stability of the predicted set’s composition.
Because it captures both closely spaced similarity scores and model disagreement,
rank variance acts as an implicit measure of total predictive uncertainty at
the ranking level <a href="#bib.bib54">Adomavicius and Zhang (2016)</a>.

<a id="S2.SS3.SSSx5"></a>

##### Distance-based scores

The measures above quantify uncertainty via the model’s predictions.
An orthogonal approach assesses whether the input itself lies in a
region of the learned representation space that is well covered by the
training data <a href="#bib.bib33">Yang et al. (2024)</a>.
We consider the <em><span data-e style="font-style:italic">deep <code data-m>k</code>-nearest-neighbor distance</span></em>
<code data-m>\kappa_{\mathrm{knn}}</code> <a href="#bib.bib46">Sun et al. (2022)</a>, which measures the average
Euclidean distance of the input’s penultimate-layer representation
to its <code data-m>k</code> nearest training neighbors,
and the <em><span data-e style="font-style:italic">Mahalanobis distance</span></em>
<code data-m>\kappa_{\mathrm{mah}}</code> <a href="#bib.bib45">Lee et al. (2018)</a>, which accounts for the
covariance structure of the training representations.
The rationale is that spectra far from the training distribution
are more likely to be poorly predicted.

<a id="S2.SS4"></a>

#### 2.4 Risk control with statistical guarantees

The scoring functions of Section <a href="#S2.SS3">2.3</a> rank inputs by
confidence, but do not prescribe a specific threshold <code data-m>\tau</code>.
In practice, a practitioner requires a concrete decision rule:
Given a tolerable target risk rate <code data-m>r^{*}</code>, which predictions should be accepted?
Setting the threshold on a held-out set to match the target risk empirically does
not account for finite-sample variability and can lead to violations of the
target risk on new data <a href="#bib.bib48">Vapnik (1999)</a>.
We therefore adopt the <em><span data-e style="font-style:italic">selection with guaranteed risk</span></em> (SGR)
algorithm <a href="#bib.bib37">Geifman and El-Yaniv (2017)</a>, a procedure that chooses <code data-m>\tau</code> with provable guarantees
on the selective risk.
SGR finds a threshold <code data-m>\tau^{*}</code> such that

<a id="S2.E8"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathbb{P}\bigl(R(f,g_{\tau^{*}})&gt;r^{*}\bigr)&lt;\delta\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(8)</td></tr></tbody>
</table>

for user-specified target risk <code data-m>r^{*}&gt;0</code> and confidence
level <code data-m>0&lt;\delta&lt;1</code>.
Using a held-out calibration set, the algorithm computes finite-sample
binomial tail bounds on the true selective risk at each candidate
threshold and applies a union bound to preserve the overall
confidence level <code data-m>\delta</code>.
Among all thresholds satisfying the bound, SGR selects the one that
maximizes coverage.
Full algorithmic details are given in
Appendix <a href="#S6">6</a>.
For our experiments, we split
the test dataset into equally sized calibration and evaluation halves and set
<code data-m>\delta=0.001</code>.
The threshold <code data-m>\tau^{*}</code> is selected on the calibration half,
while the reported coverages and empirical risks are measured on the evaluation half.
Conditional on the data being exchangeable, SGR calibrates the threshold on held-out data with
a distribution-free finite-sample bound on the chosen risk, requiring neither a decoy model nor calibrated
posteriors.

<a id="S2.SS5"></a>

#### 2.5 Evaluation

We evaluate the quality of different scoring functions for selective prediction twofold: by evaluating the area under
the risk-coverage curve, and assessing the coverage of
the risk-controlled selective classifier.

<a id="S2.SS5.SSSx1"></a>

##### Risk-coverage curves

For a given scoring function <code data-m>\kappa</code> which defines the selector <code data-m>g_{\tau}</code>, the
<em><span data-e style="font-style:italic">risk-coverage curve</span></em> is the parametric curve
<code data-m>\tau\mapsto\bigl(\varphi(f,g_{\tau}),\;R(f,g_{\tau})\bigr)</code>
obtained by varying the threshold <code data-m>\tau</code> over its full range.
As <code data-m>\tau</code> increases, coverage decreases and, for a well-chosen
<code data-m>\kappa</code>, the selective risk decreases with it.
The curve thus visualizes the trade-off between committing to
more predictions and controlling the error rate among them.
Its quality is summarized by the
<em><span data-e style="font-style:italic">area under the risk-coverage curve</span></em>,

<a id="S2.E9"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{AURC}(\kappa)=\int_{0}^{1}R(\varphi)\,\mathrm{d}\varphi\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(9)</td></tr></tbody>
</table>

where <code data-m>R(\varphi)</code> denotes the selective risk at coverage
level <code data-m>\varphi</code>, i.e. the value of
<code data-m>R(f,g_{\tau})</code> at the unique threshold <code data-m>\tau</code> satisfying
<code data-m>\varphi(f,g_{\tau})=\varphi</code>.
Lower values indicate a more favourable risk-coverage
trade-off.

The AURC of a scoring function is determined by two
factors: the base error rate of the model and the ranking
quality of the scoring function <code data-m>\kappa</code>.
A model with high overall error will have high AURC even if
<code data-m>\kappa</code> perfectly separates correct from incorrect
predictions.
Since this paper is concerned with the quality of the scoring
function rather than the absolute performance of the
underlying model, we need a metric that isolates the
contribution of it from the base error rate.
To this end, we compare against two reference
values.
The <em><span data-e style="font-style:italic">oracle</span></em>
<code data-m>\mathrm{AURC}_{\mathrm{oracle}}</code> is obtained by
sorting instances by decreasing loss, thereby rejecting all
incorrect predictions first.
It represents the lowest achievable AURC for the given model
and loss.
The <em><span data-e style="font-style:italic">random</span></em> baseline
<code data-m>\mathrm{AURC}_{\mathrm{random}}</code> rejects instances in
arbitrary order, yielding a constant risk equal to the
overall error rate at every coverage level.
We report the <em><span data-e style="font-style:italic">relative AURC</span></em>,

<a id="S2.E10"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{relAURC}(\kappa)=\frac{\mathrm{AURC}(\kappa)-\mathrm{AURC}_{\mathrm{oracle}}}{\mathrm{AURC}_{\mathrm{random}}-\mathrm{AURC}_{\mathrm{oracle}}}\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(10)</td></tr></tbody>
</table>

which normalizes the excess over the oracle by the
achievable range of improvement, giving
<code data-m>\mathrm{relAURC}=0</code> for a perfect scoring function and
<code data-m>\mathrm{relAURC}=1</code> for random rejection.

<a id="S2.SS5.SSSx2"></a>

##### Coverage at target risk

For the risk-controlled setting, we report the <em><span data-e style="font-style:italic">coverage at
target risk</span></em>: given a target risk rate <code data-m>r^{*}</code> and a confidence
parameter <code data-m>\delta&gt;0</code>, the SGR algorithm
returns an optimal threshold <code data-m>\tau^{*}</code> used for deciding
whether to accept or reject each prediction.
We report the empirical selective risk at this threshold on the held-out evaluation data,
and the
corresponding coverage

<a id="S2.Ex1"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\varphi(f,g_{\tau^{*}})=\mathbb{E}\!\left[g_{\tau^{*}}(\mathbf{x})\right]=\mathbb{P}\!\left[\kappa(\mathbf{x})\geq\tau^{*}\right],</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

whose empirical estimate is the fraction of instances for which the model commits to a
prediction while satisfying the risk constraint.
Higher coverage at the same target risk indicates a more informative
scoring function.
We evaluate this metric over a range of target risks
<code data-m>r^{*}</code>, while also verifying that the empirical
risk on the evaluation data respects the desired bound.

<a id="S2.SS6"></a>

#### 2.6 Experimental setup

<a id="S2.SS6.SSSx1"></a>

##### Dataset

We use the MassSpecGym benchmark <a href="#bib.bib13">Bushuiev et al. (2024)</a>,
which consists of <code data-m>231\,104</code> spectra-molecule pairs covering <code data-m>28\,929</code>
unique molecules.
The benchmark provides a predefined split into into training, validation and test sets by
clustering on maximum common edge subgraph (MCES)
distance <a href="#bib.bib8">Raymond and Willett (2002)</a>,
ensuring that no molecular structure appears in more than one split.
A minimum MCES distance of <code data-m>10</code> is enforced between molecules assigned to different
folds, the split is structure-disjoint at the level of molecular structures rather than of individual
spectra.
This yields <code data-m>194\,119</code>, <code data-m>19\,429</code>, and <code data-m>17\,556</code> spectra
covering <code data-m>22\,746</code>, <code data-m>3\,185</code>, and <code data-m>2\,998</code>
molecules, respectively.
Each molecule is represented by a <code data-m>4096</code>-dimensional Morgan
fingerprint <a href="#bib.bib14">Rogers and Hahn (2010)</a> computed with radius <code data-m>2</code>.
For each spectrum, a candidate set <code data-m>\mathcal{C}_{i}</code> is constructed
by iteratively filtering molecules with matching molecular formula from
three chemical databases of increasing size, until the cap of
<code data-m>|\mathcal{C}_{i}|\leq 256</code> is reached <a href="#bib.bib13">Bushuiev et al. (2024)</a>.
The resulting candidate set sizes vary considerably across
instances and directly affect task difficulty. This variation is analyzed
further in Section <a href="#S3.SS3">3.3</a> and Appendix <a href="#S7.SS1">7.1</a>.
In untargeted metabolomics, formula-based candidate sets can substantially exceed this cap and
the molecular formula may itself be uncertain. Appendix <a href="#S8.SS6">8.6</a> therefore analyses two different scenarios:
an uncapped candidate set with candidates filtered by molecular formula, and a precursor-mass-filtered candidate set.

<a id="S2.SS6.SSSx2"></a>

##### Model and training procedure

As base model we adopt the fingerprint predictor and training procedure of <a href="#bib.bib52">De Waele et al. (2026)</a>.<a id="footnote1"></a><sup>1</sup><sup>1</sup>
1

              Our implementation is available at <a href="https://github.com/mkjuergens/Selective-MSMS">https://github.com/mkjuergens/Selective-MSMS</a>.
The input spectrum is binned and mapped by a three-layer fully-connected neural network
to fingerprint probabilities
<code data-m>\boldsymbol{\theta}=\sigma(f(\mathbf{x}))\in[0,1]^{4096}</code>.
Architectural details are given in Appendix <a href="#S7.SS2">7.2</a>.
While more expressive architectures exist <a href="#bib.bib1">Goldman et al. (2023)</a>,
the multi-layer perceptron (MLP) achieves competitive retrieval performance on
MassSpecGym <a href="#bib.bib52">De Waele et al. (2026)</a>, and its standard feedforward
structure permits clean application of established posterior
approximation methods
without architectural modifications.
To verify that our findings are not specific to this architecture, we additionally evaluate a
transformer spectrum encoder trained with the same ranking loss. Its architecture and main results are
given in Appendix <a href="#S8.SS3">8.3</a>.
The model is trained with a contrastive ranking loss
that directly optimizes retrieval performance.
For each training instance <code data-m>(\mathbf{x}_{i},\mathbf{y}_{i},\mathcal{C}_{i})</code>,
the loss is the negative log-likelihood of the true candidate
<code data-m>\mathbf{y}_{i}</code> under the temperature-scaled softmax over the
candidate set,

<a id="S2.E11"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\ell_{\mathrm{rank}}(\mathbf{x}_{i},\mathbf{y}_{i})=-\log\frac{\exp\!\bigl[s_{\boldsymbol{y}_{i}}(\mathbf{x}_{i})/T\bigr]}{\sum_{j=1}^{M_{i}}\exp\!\bigl[s_{j}(\mathbf{x}_{i})/T\bigr]}\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(11)</td></tr></tbody>
</table>

where <code data-m>s_{j}(\mathbf{x})</code> denotes the cosine similarity between the predicted probability vector
as defined in
Eqn. (<a href="#S2.E1">1</a>), and <code data-m>T</code> is a temperature hyperparameter.
The temperature is selected according to De Waele et al. <a href="#bib.bib52">De Waele et al. (2026)</a> as
<code data-m>T=0.003</code> for the ranking loss.
We additionally train models with focal loss <a href="#bib.bib7">Lin et al. (2017)</a>
on individual bits for the analysis of fingerprint-level
uncertainty. In this setting, the predicted fingerprint retains its
interpretation as a vector of per-bit probabilities rather than
serving primarily as a retrieval embedding.

<a id="S2.SS6.SSSx3"></a>

##### Uncertainty estimation

The fingerprint- and retrieval-level scoring functions
described in Section <a href="#S2.SS3">2.3</a> require a second-order
distribution <code data-m>q(\boldsymbol{\theta}\mid\mathbf{x})</code>,
which allows for the disentanglement of uncertainty estimates into aleatoric and epistemic components.
Our primary second-order method, whose results are shown throughout the main text, is a
Deep Ensemble <a href="#bib.bib43">Lakshminarayanan et al. (2017)</a> consisting of
<code data-m>S=5</code> copies of the full model, trained independently with
different random initializations and data-loader shuffles.
We additionally evaluate MC Dropout <a href="#bib.bib42">Gal and Ghahramani (2016)</a> using <code data-m>S=50</code> stochastic
forward passes, and the last-layer Laplace
approximation <a href="#bib.bib44">Daxberger et al. (2021)</a> with <code data-m>S=50</code> weight samples.
For the distance-based scores <code data-m>\kappa_{\mathrm{knn}}</code> and
<code data-m>\kappa_{\mathrm{mah}}</code>, we extract the <code data-m>1024</code>-dimensional
penultimate-layer representations from a single ensemble member
for all training and test spectra.
Representations are <code data-m>\ell_{2}</code>-normalized before distance computation.
For <code data-m>\kappa_{\mathrm{knn}}</code>, we use <code data-m>k=100</code> neighbors.

<a id="S2.SS6.SSSx4"></a>

##### Supervised score combination

Instead of using one single score for selection, one could also use a combination of multiple scores.
To test this idea, we fit a separate logistic
regression model on different uncertainty scores to predict hit rate, where the model is fit on the MassSpecGym validation fold.
This experiment follows COSMIC’s supervised-combination principle but
is not an implementation of it, since CSI:FingerID and fragmentation-tree features are unavailable
in our pipeline. Full details and results are given in Appendix <a href="#S8.SS4">8.4</a>.

<a id="S2.SS6.SSSx5"></a>

##### Evaluation losses

All primary analyses use the retrieval loss
<code data-m>\ell_{K}=1-\mathrm{Hit@}K</code> for <code data-m>K\in\{1,5,20\}</code>.
To test whether the alignment between scoring function
and task loss extends bidirectionally, we additionally
evaluate with fingerprint-level similarity losses
<code data-m>\ell_{\mathrm{sim}}=1-\mathrm{sim}(\hat{\mathbf{y}},\mathbf{y})</code> using Tanimoto, cosine, and Hamming loss as similarity measures. The results are given in
Appendix <a href="#S8.SS1">8.1</a>.

<a id="S2.SS6.SSSx6"></a>

##### Prediction aggregation

For each input, the <code data-m>S</code> posterior samples must be aggregated into a single
candidate ranking. We consider three aggregation levels:

<ol>
<li>1.

<em><span data-e style="font-style:italic">Fingerprint-level aggregation:</span></em> average the predicted
fingerprints,
<code data-m>\overline{\boldsymbol{\theta}}=\frac{1}{S}\sum_{r=1}^{S}\boldsymbol{\theta}^{(r)}</code>,
and rank candidates by
<code data-m>\mathrm{sim}(\overline{\boldsymbol{\theta}},\mathbf{c}_{j})</code>.

</li>

<li>2.

<em><span data-e style="font-style:italic">Score-level aggregation:</span></em> rank candidates by the mean score
<code data-m>\overline{s}_{j}(\mathbf{x})=\frac{1}{S}\sum_{r=1}^{S}s_{j}^{(r)}(\mathbf{x})</code>.

</li>

<li>3.

<em><span data-e style="font-style:italic">Probability-level aggregation:</span></em> rank candidates by the mean
candidate probability
<code data-m>\overline{p}_{j}(\mathbf{x})=\frac{1}{S}\sum_{r=1}^{S}p_{j}^{(r)}(\mathbf{x})</code>.

</li>

</ol>

The three aggregation strategies yield overall comparable retrieval performance. In the following, we adopt
score-level aggregation when analyzing retrieval performance, and fingerprint-level aggregation
when analyzing fingerprint similarity.

<a id="S3"></a>

### 3 Results and discussion

<a id="S3.F2"></a>

<img src="assets/5a81d03493-member_vs_aggregate.svg" alt="Figure asset" />

Figure 2: Average <code data-m>\mathrm{Hit}@K</code> rate for <code data-m>K\in\{1,5,20\}</code> for samples from the second-order distribution (grey)
and their aggregate (blue, green, purple). Results are shown for a Deep Ensemble of <code data-m>S=5</code> members and the experimental setup
as described in Section <a href="#S2.SS6">2.6</a>, evaluated on the test set of MassSpecGym with candidates filtered by molecular formula.
The aggregate is computed using
the different aggregation strategies described in Section <a href="#S2.SS6">2.6</a>.

Unless stated otherwise, experiments use formula-filtered MassSpecGym test
candidate sets and the
evaluation metrics and experimental setup as defined in Section <a href="#S2.SS5">2.5</a>.
We first briefly analyze the baseline retrieval performance of the different
uncertainty estimation methods and the effect of prediction
aggregation.
We then compare the effect of different scoring functions via a risk-coverage analysis,
and subsequently examine how the candidate set size influences selective prediction
quality.
Finally, we assess the coverage attainable under risk guarantees for different target risks.

<a id="S3.SS1"></a>

#### 3.1 Baseline retrieval performance

Table <a href="#S3.T2">2</a> reports the retrieval performance of the aggregate of the three
different uncertainty estimation methods on the MassSpecGym test set.
For both training objectives, aggregating over multiple posterior
samples consistently improves hit rates over the average individual prediction (Avg. sample),
with the Deep Ensemble leading to the biggest improvement.
Across the three second-order methods,
the aggregate of the Deep Ensemble trained with ranking loss leads to the highest hit rates.
Figure <a href="#S3.F2">2</a> illustrates the per-member variability
and the effect of aggregation. Individual members exhibit considerable variance in hit rate, and
their predictions disagree on a substantial fraction of test
instances.

<a id="S3.T2"></a>

Table 2: Retrieval performance on the MassSpecGym test set for the two different model architectures discussed in Section <a href="#S2.SS6">2.6</a>, under different second-order uncertainty estimation methods.
<code data-m>\mathrm{Hit@}K</code> (%) denotes the fraction of test spectra for which the
correct molecule appears among the top-<code data-m>K</code> retrieved candidates.
<code data-m>S</code> denotes the number of posterior samples (ensemble members or
stochastic forward passes).
Aggregate: prediction obtained by averaging the <code data-m>S</code> predicted
scores before ranking.
Avg. sample: mean <code data-m>\mathrm{Hit@}K</code> across the <code data-m>S</code>
individual predictions.

<a id="S3.T2.5"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_l&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<td colspan="3" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Aggregate</td>
<td colspan="3" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Avg. sample</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Training loss</th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Method</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Hit@1</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Hit@5</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Hit@20</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Hit@1</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Hit@5</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Hit@20</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="8" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-style:italic">MLP</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="3" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Focal</th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="font-weight:bold">Deep Ensemble (<code data-m>S\!=\!5</code>)</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">11.43</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">23.80</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">42.36</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.71</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.67</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">40.70</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MC Dropout (<code data-m>S\!=\!50</code>)</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.13</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.78</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">40.75</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.33</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.10</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">40.15</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Laplace (<code data-m>S\!=\!50</code>)</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.22</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.62</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">41.39</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.01</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.65</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">41.38</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="3" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Ranking</th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Deep Ensemble (<code data-m>S\!=\!5</code>)</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">13.12</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">27.29</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">47.57</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">11.83</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.66</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">45.83</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MC Dropout (<code data-m>S\!=\!50</code>)</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.67</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.86</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">45.41</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.49</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.32</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">44.67</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Laplace (<code data-m>S\!=\!50</code>)</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">12.22</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.83</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47.25</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">12.11</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.35</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">46.81</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="8" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-style:italic">Transformer</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">Ranking</th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">Deep Ensemble (<code data-m>S\!=\!5</code>)</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">17.44</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">35.64</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">57.02</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">14.77</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">31.28</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">52.69</td></tr>
</tbody>
</table>

<a id="S3.SS2"></a>

#### 3.2 Risk-coverage curves

<a id="S3.F3"></a>

<img src="assets/9ccf40f5d4-rc_aurc_paired_retrrieval_score_t-0.003.svg" alt="Figure asset" />

Figure 3: Risk-coverage analysis for different scoring functions <code data-m>\kappa</code> based on different uncertainty estimates
as described in Section <a href="#S2.SS3">2.3</a>.
The selective risk is calculated using <code data-m>\ell_{K}=1-\mathrm{Hit@}K</code> for <code data-m>K\in\{1,5,20\}</code>.
Results are shown for a Deep Ensemble of <code data-m>S=5</code> members and the MLP model trained with ranking loss,
as described in Section <a href="#S2.SS6">2.6</a>, evaluated on the test set of MassSpecGym
with candidates filtered by molecular formula.
Colors encode the uncertainty component:
blue tones indicate total uncertainty,
purple indicates aleatoric uncertainty,
and red tones indicate epistemic uncertainty.
Darker shades correspond to retrieval-level scores,
lighter shades to fingerprint-level scores.
<span data-e style="font-weight:bold">(a)</span> Risk-coverage curves. <span data-e style="font-weight:bold">(b)</span> AURC values.

To evaluate how effectively each scoring function reduces the selective risk, we use the metrics
described in
Section <a href="#S2.SS5">2.5</a>,
with the retrieval loss <code data-m>\ell_{K}=1-\mathrm{Hit@}K</code>, for <code data-m>K\in\{1,5,20\}</code>.
Unless stated otherwise, all softmax-derived scores use the fixed evaluation
temperature <code data-m>T_{\mathrm{eval}}=0.003</code>, equal to the temperature used for
training. The sensitivity to this choice is examined in
Appendix <a href="#S8.SS5">8.5</a>.
Figure <a href="#S3.F3">3</a> shows the obtained risk-coverage curves and the corresponding AURC values
for the MLP Deep Ensemble model trained with ranking loss. Table <a href="#S3.T3">3</a>
reports the corresponding relative AURC values across all three second-order methods.

<a id="S3.T3"></a>

Table 3: Selective prediction quality for different scoring functions,
evaluated by relAURC. Lower is better.
Results are shown for different second-order uncertainty estimation methods and the MLP model trained with ranking loss, evaluated on the test set of MassSpecGym with candidates filtered by molecular formula.
The selective risk is evaluated using hit rate, <code data-m>\ell_{K}=1-\mathrm{Hit}@K</code>, <code data-m>K=1,5,20</code>.
relAURC <code data-m>=0</code> corresponds to perfect (oracle) rejection,
relAURC <code data-m>=1</code> corresponds to random rejection.

<a id="S3.T3.5"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_l&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<td colspan="3" style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Deep Ensemble</span></td>
<td colspan="3" style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">MC Dropout</span></td>
<td colspan="3" style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Laplace</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{1}</code></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{5}</code></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{20}</code></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{1}</code></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{5}</code></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{20}</code></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{1}</code></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{5}</code></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{20}</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="10" style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000;font-style:italic">Retrieval-level</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{conf}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.366</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.406</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.498</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.397</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.440</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.527</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.419</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.521</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.614</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{gap}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.439</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.576</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.696</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.461</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.591</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.702</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.465</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.627</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.733</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.347</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.323</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.359</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.369</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.358</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.388</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.392</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.442</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.500</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{al}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.364</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.351</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.407</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.373</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.366</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.407</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.394</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.446</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.508</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{ep}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.438</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.455</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.485</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.464</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.505</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.516</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.461</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.511</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.522</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000">  <code data-m>K\!=\!1</code></span></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.473</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.448</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.469</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.505</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.469</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.516</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.713</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.686</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.729</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000">  <code data-m>K\!=\!5</code></span></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.498</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.373</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.322</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.495</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.379</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.329</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.533</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.418</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.428</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000">  <code data-m>K\!=\!20</code></span></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.524</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.410</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.324</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.496</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.397</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.327</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.528</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.404</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.345</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="10" style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000;font-style:italic">Fingerprint-level</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{tot}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.917</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.927</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.911</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.895</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.903</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.901</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.944</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.935</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.928</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{al}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.916</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.924</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.905</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.895</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.903</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.900</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.944</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.934</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.927</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{ep}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.939</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.957</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.971</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.920</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.900</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.904</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.960</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.970</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.962</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="10" style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000;font-style:italic">Input-level<sup>†</sup></span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{knn}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.985</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.915</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.929</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{mah}}</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.977</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.928</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.893</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">—</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="10" style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000;font-style:italic">Other</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>|\mathcal{C}|</code></th>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.548</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.453</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.390</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.509</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.421</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.370</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.531</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.432</span></td>
<td style="padding:0.2pt 2.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.373</span></td></tr>
</tbody>
</table>

<sup><span data-e style="color:#000000">†</span></sup><span data-e style="color:#000000">Distance-based scores depend only on the
encoder representation, not the posterior approximation method.
Values shown are for one Deep Ensemble member. See Appendix <a href="#S5.SS3">5.3</a>.</span>

Interestingly, the best scoring function depends on the size of the selected set <code data-m>\mathcal{S}_{K}</code> for which the hit rate
is evaluated.
For <code data-m>K\!=\!1</code> and <code data-m>K\!=\!5</code>, retrieval-level total uncertainty achieves the lowest
relAURC for the Deep Ensemble.
For <code data-m>K\!=\!20</code>, however, the rank variance becomes the strongest criterion,
although total and aleatoric retrieval-level uncertainty remain competitive.
This change
is consistent with the structure of the retrieval loss. Hit rate for <code data-m>K&gt;1</code>
is no longer a question about the candidate with highest probability alone, but about
set membership, i.e. whether the correct candidate
falls within the top-<code data-m>K</code> set. The candidate-set-size criterion shows a
similar improvement at broader cutoffs, and its correlation with the
cutoff-matched rank variance increases from <code data-m>\rho=0.32</code> for <code data-m>K=1</code> to
<code data-m>\rho=0.78</code> for <code data-m>K=20</code> (Appendix <a href="#S8.SS2">8.2</a>). Rank
variance nevertheless remains the stronger criterion.

The same broad pattern is observed for the other posterior approximations.
Total retrieval uncertainty is strongest for <code data-m>K\!=\!1</code> with MC Dropout and
Laplace, and for <code data-m>K\!=\!5</code> with MC Dropout. Rank variance is strongest for
<code data-m>K\!=\!20</code> with both methods and also for <code data-m>K\!=\!5</code> with Laplace. Rank variance
therefore provides a useful cutoff-specific measure of ranking instability,
particularly for broader MLP retrieval cutoffs, but is not uniformly the
strongest criterion.

The first-order scores provide computationally inexpensive alternatives
because they do not require posterior sampling. Confidence is the stronger
of these baselines and remains close to total uncertainty for <code data-m>K\!=\!1</code> across
the three posterior-approximation methods. The score gap also improves
substantially over random rejection, particularly for <code data-m>K\!=\!1</code>, but becomes
less informative as the retrieval cutoff increases. Thus, confidence and
score gap provide practical alternatives when second-order uncertainty
estimation is unavailable, with confidence giving the more consistent
performance.

Across all three posterior approximations and retrieval cutoffs, total
retrieval uncertainty outperforms both its aleatoric and epistemic
components. Aleatoric uncertainty is generally close to total uncertainty,
whereas epistemic uncertainty alone is consistently weaker than both.
This suggests that disagreement between posterior samples captures only
part of the uncertainty relevant to retrieval failure. The result is
qualitatively consistent with the task-alignment principle of
<a href="#bib.bib39">Hofman et al. (2025)</a>, stating that the optimal rejection criterion for selective prediction is
total predictive uncertainty, rather than the epistemic uncertainty component
alone.

In contrast, the fingerprint-level scores achieve relAURC values of
approximately <code data-m>0.9</code> or higher and are therefore close to random rejection.
We see that retrieval success depends not only on the absolute quality of the predicted
fingerprint, but on its similarity to the correct candidate <span data-e style="font-style:italic">relative</span> to
the competing candidates. A confidently predicted fingerprint may still
lead to incorrect retrieval when several candidates have similar
structures, whereas a less certain fingerprint can be sufficient when the
correct candidate is well separated. Fingerprint-level uncertainty is
therefore poorly aligned with the retrieval loss. Conversely, it becomes
informative when the target loss measures fingerprint similarity, as shown
in Appendix <a href="#S8.SS1">8.1</a>.

The input-level distance scores show similarly weak selective-prediction
performance. These scores measure whether a spectrum lies in a well-covered
region of the learned representation space, but this representation is
optimized for fingerprint prediction or retrieval and need not be organized
according to retrieval difficulty <a href="#bib.bib53">Li et al. (2025)</a>. Overall, the results
show that the level at which uncertainty is quantified is more important
than whether the score is conventionally interpreted as epistemic or
aleatoric.

To assess whether this ordering is specific to the MLP architecture,
Table <a href="#S3.T4">4</a> compares the MLP and transformer
Deep Ensembles. Both models use the same ranking objective and evaluation
setting. Full transformer results across all scoring functions are reported
in Appendix <a href="#S8.SS3">8.3</a>.

<a id="S3.T4"></a>

Table 4: Robustness of the relAURC (Eqn. <a href="#S2.E10">10</a>, lower is better) ordering across architectures.
Values are given for the strongest retrieval-level scoring functions
for the MLP and transformer Deep Ensembles (<code data-m>S=5</code>), on the MassSpecGym test set with candidates
filtered by molecular formula. Full transformer results across all scoring functions are given in Appendix <a href="#S8.SS3">8.3</a>.

<a id="S3.T4.5"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_l&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th colspan="3" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">MLP</span></th>
<th colspan="3" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Transformer</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa</code></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{1}</code></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{5}</code></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{20}</code></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{1}</code></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{5}</code></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\ell_{20}</code></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\kappa_{\mathrm{conf}}</code><span data-e style="color:#000000">  confidence</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.366</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.406</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.498</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.356</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.367</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.420</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{gap}}</code><span data-e style="color:#000000">  score gap</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.439</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.576</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.696</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.384</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.513</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.606</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code><span data-e style="color:#000000">  total</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.347</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.323</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.359</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.365</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.317</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.320</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{al}}</code><span data-e style="color:#000000">  aleatoric</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.364</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.351</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.407</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.377</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.342</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.369</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000">  <code data-m>K\!=\!1</code></span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.473</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.448</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.469</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.446</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.404</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.401</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000">  <code data-m>K\!=\!5</code></span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.498</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.373</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.322</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.579</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.429</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.347</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000">  <code data-m>K\!=\!20</code></span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.524</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.410</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.324</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.609</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.500</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.409</span></td></tr>
</tbody>
</table>

The architecture comparison reinforces the main result while qualifying
the role of rank variance. For the MLP, total uncertainty is strongest for
<code data-m>K\,=\,1</code> and <code data-m>K\,=\,5</code>, while rank variance is strongest for <code data-m>K\,=\,20</code>. For the
transformer, confidence is strongest for <code data-m>K\,=\,1</code> and total uncertainty is
strongest for <code data-m>K\,=\,5</code> and <code data-m>K\,=\,20</code>. Rank variance remains informative for the
broader transformer cutoff, but does not outperform total uncertainty.
Thus, retrieval-level total uncertainty is the strongest criterion overall,
whereas the precise ordering of confidence and rank-stability scores
depends on the architecture and retrieval cutoff.

<a id="S3.SS3"></a>

#### 3.3 Candidate set size analysis

<a id="S3.F4"></a>

<img src="assets/f9cb9a3889-candidate_vs_performance_t-0.003.svg" alt="Figure asset" />

Figure 4: Effect of the candidate set size on the retrieval performance and selective
prediction quality. Results are shown for a Deep Ensemble of <code data-m>S=5</code> members and the experimental setup
as described in Section <a href="#S2.SS6">2.6</a>, evaluated on the test set of MassSpecGym with candidates
filtered by molecular formula.
<span data-e style="font-weight:bold">Left</span>: Average hit rate on subsets with binned candidate set size <code data-m>|\mathcal{C}|</code>.
<span data-e style="font-weight:bold">Middle</span>, <span data-e style="font-weight:bold">Right</span>: AURC values for <code data-m>\ell_{1}=1-\mathrm{Hit@}1</code> and different scoring functions, on subsets of data
with <code data-m>|\mathcal{C}|&lt;256</code> vs. <code data-m>|\mathcal{C}|=256</code>.

A distinguishing feature of the retrieval setting is that the task difficulty varies across instances
through the candidate
set size <code data-m>|\mathcal{C}|</code>, which ranges from one to the
benchmark cap of <code data-m>256</code> and is determined by external
database queries.
Figure <a href="#S3.F4">4</a>(a) confirms
the expected effect: hit rates decrease almost monotonically
with <code data-m>|\mathcal{C}|</code>.
To analyze the effect of candidate set size as a selection criterion,
we stratify the test set into instances with varying number of candidates
(<code data-m>|\mathcal{C}|&lt;256</code>)
and instances with maximum number of candidates (<code data-m>|\mathcal{C}|=256</code>).
When candidate sets vary in size,
the gap between oracle and random rejection is wide and the scoring functions recover
a substantial fraction of the achievable improvement, as can be seen in Figure <a href="#S3.F4">4</a> (b).
At the cap,
this gap shrinks and all scoring functions compress toward
the random baseline, reflecting the increased difficulty, see Figure <a href="#S3.F4">4</a> (c).
The candidate set size itself, which is an effective
rejection criterion when it varies, becomes uninformative
once it is constant.
This illustration shows the role of the rank variance
<code data-m>\kappa_{\mathrm{rank}}</code> as a selection criterion.
Its association with candidate-set size increases with the retrieval
cutoff and is strongest for <code data-m>K=20</code>. Its good performance at broader cutoffs
is therefore partly explained by this sensitivity: larger sets produce
more candidates with similar scores near the decision boundary,
thereby inflating the rank variance.
However, the stratified view reveals that rank variance is
not merely a proxy for the number of candidates:
for the subset of instances with maximum number of candidates, rank variance still achieves
AURC values comparable to confidence and clearly below the random
baseline. This suggests that it captures both the task difficulty given by the number of candidates,
and ranking instability in general.

<a id="S3.SS4"></a>

#### 3.4 Coverage under risk control

<a id="S3.F5"></a>

<img src="assets/ac54792f94-sgr_coverage_mlp_formula_seed42_t-0.003.svg" alt="Figure asset" />

Figure 5: Risk-controlled annotation with the SGR algorithm with <code data-m>\delta=0.001</code> and different target risks <code data-m>r^{*}</code>.
Results are shown for the MLP Deep Ensemble of <code data-m>S=5</code> members and the experimental setup
as described in Section <a href="#S2.SS6">2.6</a>, with candidates filtered by molecular formula.
The threshold <code data-m>\tau^{*}</code> is calibrated on one half of the test set,
coverage and empirical risk are evaluated on the held-out other half.
<span data-e style="font-weight:bold">Top</span>: coverage attained at each target risk level <code data-m>r^{*}</code>
for <code data-m>K\in\{1,5,20\}</code>. Note the independent vertical scales.
<span data-e style="font-weight:bold">Bottom</span>: empirical risk versus target risk. 

The previous sections evaluated scoring functions by their
ability to <em><span data-e style="font-style:italic">rank</span></em> predictions, asking which ones
correlate best with retrieval success.
We now turn to the question that matters most in practice:
given a tolerable error rate, how many molecule-level queries can be
annotated under the given risk guarantee?

Figure <a href="#S3.F5">5</a> (top row) shows the coverage
obtained by applying the SGR algorithm across a range of
target risk levels.
We see that
the practical utility of risk-controlled selection depends
strongly on the task difficulty and the chosen risk level.
For controlling the hit rate at <code data-m>K=20</code>, where the base error rate is moderate,
SGR retains up to 87% of test spectra at a target risk
of <code data-m>r^{*}=0.5</code>.
For <code data-m>K=1</code>, however, the base error rate is high
and the algorithm can only guarantee risk control on a small subset of
the data.
This is not a limitation of the scoring functions but of
the task itself: when the majority of predictions are
incorrect, any procedure with valid risk guarantees must
abstain from making predictions for most instances.
In practice, this means that exact-match identification requires either stronger base models or an
acceptance of lower coverage, whereas candidate-list
settings already offer a practical operating
regime for automated annotation.
Total retrieval uncertainty and rank variance achieve the highest coverage
across the evaluated settings, consistent with the results in
Section <a href="#S3.SS2">3.2</a>. The corresponding transformer analysis is
reported in Appendix <a href="#S8.SS3">8.3</a> and shows that a stronger baseline model also allows for higher coverage.
Figure <a href="#S3.F5">5</a> shows that the empirical risk on the held-out
evaluation half remains below the target at all evaluated points, thereby numerically confirming the risk control.

<a id="S4"></a>

### 4 Conclusion

We introduced a selective prediction framework for molecular structure
retrieval from tandem mass spectra and conducted a systematic evaluation of
uncertainty quantification strategies on the MassSpecGym benchmark.
By formulating retrieval as a selective classification problem with
task-specific losses, we evaluated scoring
functions from three complementary families, acting on the level of the molecular fingerprints,
the retrieval candidates, and the model’s internal representation space.
We assessed their performance in terms of risk-coverage trade-offs,
and showed how generalization bounds can be used to obtain selected subsets with risk guarantees.

Our analysis shows that the effectiveness of a scoring function depends
on how closely it reflects the target task. Retrieval-level scores provide
the most effective selection criteria for retrieval accuracy, with total
retrieval uncertainty performing best across most settings. Rank variance
remains competitive at larger retrieval cutoffs,
but its performance depends on the architecture and cutoff value. Confidence is
the strongest inexpensive baseline, while the score gap provides a useful
alternative for exact top-<code data-m>1</code> retrieval.

This loss dependence extends to the granularity of
uncertainty estimation itself.
Fingerprint-level uncertainty, which quantifies how well the
model predicts individual molecular substructures, is
naturally aligned with fingerprint reconstruction quality but
proves a poor proxy for retrieval success, where what
matters is the <em><span data-e style="font-style:italic">relative</span></em> similarity between the
predicted fingerprint and the correct candidate versus its
competitors.
A spectrum whose fingerprint is confidently predicted may
still fail at retrieval when structurally similar candidates are
present, and conversely, a noisier prediction can succeed when
the correct candidate is well separated.
Epistemic uncertainty, whether at the fingerprint or retrieval
level, s consistently less effective than total or aleatoric uncertainty.
Distance-based scores likewise provide limited selective-prediction value.
Finally, we demonstrated that practitioners can specify a tolerable risk
and, under exchangeability, obtain a selected subset of annotations that
satisfies this constraint with high probability.

Several limitations suggest directions for future research.
Our experiments focus on analyzing uncertainty estimates for selective
prediction rather than maximizing retrieval performance.
Our evaluation is confined to two architectures
on one benchmark, and these empirical conclusions should be revalidated as further standardized
retrieval benchmarks and model families become available.
On the methodological side, uncertainty estimation methods
that account for the extreme sparsity of molecular fingerprints,
or that assess epistemic uncertainty directly in the input
space of spectra rather than in learned representations shaped
by the training objective, may yield more informative
estimates than the standard decompositions evaluated here.
False discovery rate control, for example via conformalized Benjamini–Hochberg
<a href="#bib.bib41">Jin and Candes (2023)</a>, targets the expected false-discovery proportion in a selected
finite batch.
Conformal prediction methods that output calibrated prediction
sets <a href="#bib.bib50">Shafer and Vovk (2008)</a> provide an alternative
paradigm entirely.
A further limitation is that the evaluated MassSpecGym candidate sets include the reference
structure by construction. Selective prediction when the true molecule is absent from the candidate
pool remains an important open-world setting.

<a id="S4.SS0.SSSx1"></a>

##### List of abbreviations

<dl>
<dt><span data-e style="font-weight:bold">AURC</span></dt>

<dd>

Area Under the Risk–Coverage curve

</dd>

<dt><code data-m>D_{\mathrm{KL}}</code></dt>

<dd>

Kullback–Leibler divergence

</dd>

<dt><span data-e style="font-weight:bold">FDR</span></dt>

<dd>

False Discovery Rate

</dd>

<dt><span data-e style="font-weight:bold">GeLU</span></dt>

<dd>

Gaussian Error Linear Unit

</dd>

<dt><span data-e style="font-weight:bold">Hit@<code data-m>K</code></span></dt>

<dd>

Hit rate at rank cutoff <code data-m>K</code>

</dd>

<dt><span data-e style="font-weight:bold">i.i.d.</span></dt>

<dd>

independent and identically distributed

</dd>

<dt><span data-e style="font-weight:bold">KNN</span></dt>

<dd>

<code data-m>k</code>-Nearest Neighbors

</dd>

<dt><span data-e style="font-weight:bold">MC Dropout</span></dt>

<dd>

Monte Carlo Dropout

</dd>

<dt><span data-e style="font-weight:bold">MCES</span></dt>

<dd>

Maximum Common Edge Subgraph

</dd>

<dt><span data-e style="font-weight:bold">MLP</span></dt>

<dd>

Multi-Layer Perceptron

</dd>

<dt><span data-e style="font-weight:bold">MS/MS</span></dt>

<dd>

tandem Mass Spectrometry

</dd>

<dt><code data-m>m/z</code></dt>

<dd>

mass-to-charge ratio

</dd>

<dt><span data-e style="font-weight:bold">relAURC</span></dt>

<dd>

relative Area Under the Risk–Coverage curve

</dd>

<dt><span data-e style="font-weight:bold">SGR</span></dt>

<dd>

Selection with Guaranteed Risk

</dd>

</dl>

<a id="Sx1"></a>

### Declarations

<a id="Sx1.SSx1"></a>

#### Availability of data and materials

The MassSpecGym benchmark dataset is publicly available
at <a href="https://github.com/pluskal-lab/MassSpecGym">https://github.com/pluskal-lab/MassSpecGym</a> <a href="#bib.bib13">Bushuiev et al. (2024)</a>.
All code for model training, uncertainty estimation, evaluation,
and figure generation is available at
<a href="https://github.com/mkjuergens/Selective-MSMS">https://github.com/mkjuergens/Selective-MSMS</a>. Model checkpoints, predictions, and
evaluation results are archived at <a href="https://doi.org/10.5281/zenodo.19108280">https://doi.org/10.5281/zenodo.19108280</a>.

<a id="Sx1.SSx2"></a>

#### Competing interests

The authors declare that they have no competing interests.

<a id="Sx1.SSx3"></a>

#### Funding

M.J. and W.W. received funding from the Flemish Government under the “Onderzoeksprogramma Artificiële Intelligentie (AI) Vlaanderen” programme.

<a id="Sx1.SSx4"></a>

#### Authors’ contributions

M.J. conceived and designed the study, conducted all experiments and analyses, and wrote the manuscript.
G.D.W. provided the base model implementations and training code, contributed to methodological discussions,
provided domain expertise and reviewed the manuscript.
M.R. contributed to methodological discussions and reviewed the manuscript.
W.W. supervised the project, acquired funding, contributed to methodological discussions
and reviewed the manuscript.

<a id="Sx1.SSx4.1"></a>

<a id="S5"></a>

### 5 Uncertainty metrics

This appendix provides the formal definitions of the second-order and
distance-based scoring functions summarized in
Section <a href="#S2.SS3">2.3</a>.
Throughout, we assume access to <code data-m>S</code> samples
<code data-m>\boldsymbol{\theta}^{(1)},\ldots,\boldsymbol{\theta}^{(S)}\sim q(\boldsymbol{\theta}\mid\mathbf{x})</code>,
obtained via a Bayesian approximation of <code data-m>q(\boldsymbol{\theta}\mid\mathbf{x})</code>.
All expectations and variances with respect to <code data-m>q(\boldsymbol{\theta}\mid\mathbf{x})</code> are approximated by their
sample counterparts.

<a id="S5.SS1"></a>

#### 5.1 Bitwise uncertainty decomposition

<span data-e style="font-weight:bold">Information-theoretic decomposition.</span> Assuming independence between fingerprint bits, we model each bit probability via the
marginal distribution <code data-m>\theta_{d}\sim q_{d}(\theta_{d}\mid\mathbf{x})</code>,
hence for the fingerprint bits <code data-m>y_{d}\mid\theta_{d}\sim\mathrm{Ber}(\theta_{d})</code>.
Let <code data-m>\overline{\theta}_{d}=\mathbb{E}_{q}[\theta_{d}]</code> denote the posterior
mean for bit <code data-m>d</code>. Applying the information-theoretic
decomposition <a href="#bib.bib47">Depeweg et al. (2018)</a> to the mean predicted bit probability,
we can derive expressions for total, aleatoric and epistemic uncertainty:

<a id="S5.Ex2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\underbrace{\mathbb{H}(\overline{\theta}_{d})}_{u_{\mathrm{tot}}^{(d)}}=\underbrace{\mathbb{E}_{q}\!\bigl[\mathbb{H}(y_{d}\mid\theta_{d})\bigr]}_{u_{\mathrm{al}}^{(d)}}+\underbrace{\mathbb{E}_{q}\!\bigl[D_{\mathrm{KL}}(\theta_{d}\,\|\,\overline{\theta}_{d})\bigr]}_{u_{\mathrm{ep}}^{(d)}}\,,\qquad d=1,\ldots,D\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

where <code data-m>\mathbb{H}(p)=-p\log p-(1-p)\log(1-p)</code> is the binary entropy.
Following <a href="#bib.bib38">Sale et al. (2024)</a>, we aggregate the bitwise uncertainties
to fingerprint-level uncertainties by summing over all bits:

<a id="S5.Ex3"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{(\cdot)}(\mathbf{x})=-\sum_{d=1}^{D}u_{(\cdot)}^{(d)}\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

where <code data-m>(\cdot)\in\{\mathrm{tot},\mathrm{al},\mathrm{ep}\}</code> and the
negation ensures the convention that higher values indicate greater
confidence.
<br />

<a id="S5.SS2"></a>

#### 5.2 Retrieval-level uncertainty decomposition

<a id="S5.SS2.SSSx1"></a>

##### Information-theoretic decomposition

For the uncertainty on the candidate level, we
look at the distribution over candidate probabilities.
Each sample <code data-m>\boldsymbol{\theta}^{(r)}</code> induces a candidate distribution
<code data-m>p_{j}^{(r)}(\mathbf{x})</code> via
Eq. (<a href="#S2.E7">7</a>).
Let
<code data-m>\overline{p}_{j}(\mathbf{x})=\frac{1}{S}\sum_{r=1}^{S}p_{j}^{(r)}(\mathbf{x})</code>
denote the expected candidate probability. Following the same information-theoretic decomposition as
for the fingerprint-level uncertainty, but applied to the candidate probabilities,
the empirical decomposition for the retrieval-level uncertainty is given as

<a id="S5.EGx1"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\kappa_{\mathrm{ret}}^{\mathrm{tot}}(\mathbf{x})</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\sum_{j=1}^{M_{i}}\overline{p}_{j}(\mathbf{x})\,\log\overline{p}_{j}(\mathbf{x})\,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\kappa_{\mathrm{ret}}^{\mathrm{al}}(\mathbf{x})</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\frac{1}{S}\sum_{r=1}^{S}\sum_{j=1}^{M_{i}}p_{j}^{(r)}(\mathbf{x})\,\log p_{j}^{(r)}(\mathbf{x}),</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\kappa_{\mathrm{ret}}^{\mathrm{ep}}(\mathbf{x})</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\kappa_{\mathrm{ret}}^{\mathrm{tot}}(\mathbf{x})-\kappa_{\mathrm{ret}}^{\mathrm{al}}(\mathbf{x}),</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

where the sign convention ensures that higher values correspond to lower
uncertainty.
Note that <code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code> equals the negative
entropy of the expected candidate distribution, while
<code data-m>\kappa_{\mathrm{ret}}^{\mathrm{al}}</code> equals the negative expected
conditional entropy, so that <code data-m>-\kappa_{\mathrm{ret}}^{\mathrm{ep}}</code>
corresponds to the mutual information between <code data-m>\boldsymbol{\theta}</code> and the
predicted candidate.

<a id="S5.SS2.SSSx2"></a>

##### Rank variance

For each spectrum <code data-m>\mathbf{x}</code>, let
<code data-m>\mathcal{S}_{K}(\mathbf{x})</code> denote the top-<code data-m>K</code> candidate set under the
mean prediction.

For each candidate
<code data-m>\mathbf{c}_{j}\in\mathcal{S}_{K}(\mathbf{x})</code>, let
<code data-m>\rho_{j}^{(r)}</code> denote its rank when candidates are re-ranked using
sample <code data-m>\boldsymbol{\theta}^{(r)}</code>.
The rank-variance scoring function is defined as

<a id="S5.Ex7"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\kappa_{\mathrm{rank}}(\mathbf{x})=-\frac{1}{K}\sum_{\mathbf{c}_{j}\in\mathcal{S}_{K}(\mathbf{x})}\mathrm{Var}_{r}\!\bigl[\rho_{j}^{(r)}\bigr]\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

where the variance is taken over the <code data-m>S</code> posterior samples.
High rank variance indicates that the relative ordering of top candidates
is sensitive to parameter uncertainty, suggesting unreliable retrieval.

<a id="S5.SS3"></a>

#### 5.3 Distance-based scoring functions

Let <code data-m>\mathbf{h}(\mathbf{x})\in\mathbb{R}^{d_{h}}</code> denote the
penultimate-layer representation of the model for input <code data-m>\mathbf{x}</code>,
and let
<code data-m>\mathcal{H}_{\mathrm{train}}=\{\mathbf{h}(\mathbf{x}_{i})\}_{i=1}^{N}</code>
be the set of training representations.
<br />

<a id="S5.SS3.SSSx1"></a>

##### KNN distance

Let <code data-m>\mathbf{h}_{1}^{\mathrm{nn}},\ldots,\mathbf{h}_{k}^{\mathrm{nn}}</code> be
the <code data-m>k</code> nearest elements of <code data-m>\mathcal{H}_{\mathrm{train}}</code> to
<code data-m>\mathbf{h}(\mathbf{x})</code> in Euclidean distance. Then

<a id="S5.Ex8"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\kappa_{\mathrm{knn}}(\mathbf{x})=-\frac{1}{k}\sum_{i=1}^{k}\bigl\|\mathbf{h}(\mathbf{x})-\mathbf{h}_{i}^{\mathrm{nn}}\bigr\|_{2}\,.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

<a id="S5.SS3.SSSx2"></a>

##### Mahalanobis distance

Let <code data-m>\boldsymbol{\mu}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{h}(\mathbf{x}_{i})</code>
and
<code data-m>\boldsymbol{\Sigma}=\frac{1}{N}\sum_{i=1}^{N}(\mathbf{h}(\mathbf{x}_{i})-\boldsymbol{\mu})(\mathbf{h}(\mathbf{x}_{i})-\boldsymbol{\mu})^{\!\top}</code>
be the sample mean and covariance of the training representations. Then

<a id="S5.Ex9"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\kappa_{\mathrm{mah}}(\mathbf{x})=-\sqrt{(\mathbf{h}(\mathbf{x})-\boldsymbol{\mu})^{\!\top}\boldsymbol{\Sigma}^{-1}(\mathbf{h}(\mathbf{x})-\boldsymbol{\mu})}\,.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

<a id="S5.SS3.SSSx3"></a>

##### Configuration and hyperparameter search

We evaluate both scoring functions under the Deep Ensemble
trained with ranking loss and with focal loss.
We use the
<code data-m>1024</code>-dimensional encoder representation
with optional PCA dimensionality reduction to 64 or 128
components, and neighbourhood sizes
<code data-m>k\in\{1,10,50,100\}</code> for
<code data-m>\kappa_{\mathrm{knn}}</code>.
All embeddings are <code data-m>\ell_{2}</code>-normalised.
The best relAURC across all configurations is <code data-m>0.886</code>
(k-NN, encoder, PCA to 128 dimensions, <code data-m>k{=}100</code>,
Hit@20, focal loss), compared to <code data-m>0.30</code> for confidence.

<a id="S6"></a>

### 6 Risk control algorithm

This appendix provides the algorithmic details of the risk control
procedure described in Section <a href="#S2.SS4">2.4</a>, namely, the global risk control method SGR <a href="#bib.bib37">Geifman and El-Yaniv (2017)</a>.
To this end, we assume access to a
calibration set <code data-m>\mathcal{D}_{\mathrm{cal}}=\{(\mathbf{x}_{i},\mathbf{y}_{i},\mathcal{C}_{i})\}_{i=1}^{n}</code> of <code data-m>n</code> i.i.d. samples from the data distribution <code data-m>P</code>.
In the following, let <code data-m>\kappa:\mathcal{X}\rightarrow\mathbb{R}</code> be a scoring function.
We start by sorting the calibration samples by ascending confidence:
<code data-m>\kappa(\mathbf{x}_{(1)})\leq\cdots\leq\kappa(\mathbf{x}_{(n)})</code>.
For any candidate threshold <code data-m>\tau</code>, one then defines the accepted subset
<code data-m>\mathcal{A}(\tau)=\{i:\kappa(\mathbf{x}_{i})\geq\tau\}</code> with
<code data-m>n_{\tau}=|\mathcal{A}(\tau)|</code>, and the empirical selective risk on this subset:

<a id="S6.Ex10"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\hat{r}(\tau)=\frac{\sum_{i\in\mathcal{A}(\tau)}\ell_{K}(\mathbf{x}_{i},\mathbf{y}_{i})}{n_{\tau}}\,.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

Since <code data-m>\ell_{K}\in\{0,1\}</code>, the number of errors
<code data-m>k_{\tau}=\sum_{i\in\mathcal{A}(\tau)}\ell_{K}(\mathbf{x}_{i},\mathbf{y}_{i})</code> among <code data-m>n_{\tau}</code> accepted samples is a sufficient statistic.
The Clopper–Pearson upper bound <a href="#bib.bib40">Gascuel and Caraux (1992)</a>
<code data-m>B^{*}(\hat{r},\delta^{\prime},n_{\tau})</code> is the solution <code data-m>b</code> of

<a id="S6.Ex11"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\sum_{j=0}^{k_{\tau}}\binom{n_{\tau}}{j}\,b^{j}\,(1-b)^{n_{\tau}-j}=\delta^{\prime}\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

which yields the tightest <code data-m>b</code> such that
<code data-m>\mathbb{P}\bigl(R(f,g_{\tau})&gt;b\bigr)&lt;\delta^{\prime}</code> for a fixed
threshold <code data-m>\tau</code>.
The SGR algorithm performs a binary search over threshold indices
<code data-m>z\in\{1,\ldots,n\}</code>, examining at most
<code data-m>k=\lceil\log_{2}n\rceil</code> thresholds.
At iteration <code data-m>i</code>, it sets <code data-m>\tau=\kappa(\mathbf{x}_{(z)})</code>,
computes the empirical risk <code data-m>\hat{r}(\tau)</code>, and evaluates the bound
<code data-m>b^{*}_{i}=B^{*}(\hat{r},\delta/k,n_{\tau})</code> with adjusted significance
<code data-m>\delta/k</code>.
If <code data-m>b^{*}_{i}&lt;r^{*}</code>, the search moves toward higher coverage (lower <code data-m>z</code>),
otherwise toward lower coverage (higher <code data-m>z</code>).
The output is the final threshold <code data-m>\tau^{*}</code> and bound <code data-m>b^{*}</code>, satisfying
the guarantee

<a id="S6.Ex12"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathbb{P}\bigl(R(f,g_{\tau^{*}})&gt;b^{*}\bigr)&lt;\delta.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

<a id="S7"></a>

### 7 Experimental details

<a id="S7.SS1"></a>

#### 7.1 Dataset characterisation

The MassSpecGym test set contains <code data-m>17\,556</code> spectra with candidate set
sizes ranging from <code data-m>1</code> to the benchmark cap of <code data-m>256</code>.
The recently reported retrieval leakage on MassSpecGym stems from inconsistent canonical and
non-canonical SMILES representations in candidate lists <a href="#bib.bib57">Liu et al. (2026)</a>. As here we rank Morgan fingerprints, this specific leakage mechanism cannot
be exploited in this setup.
Figure <a href="#S7.F6">6</a> characterises the candidate sets obtained by filtering
by molecular formula
through three pairwise relationships.
Candidate set size correlates negatively with precursor mass:
heavier molecules have fewer database matches, yielding smaller
candidate sets.
At the same time, larger candidate sets exhibit lower average pairwise
cosine similarity among their members, indicating greater structural
diversity.
These two effects are linked: low-mass molecules are more densely
represented in chemical databases, producing large candidate sets
of structurally diverse molecules, while high-mass molecules yield
small, structurally homogeneous candidate sets.
This variation has direct consequences for both retrieval difficulty
and uncertainty estimation, as analyzed in
Section <a href="#S3.SS3">3.3</a>.

<a id="S7.F6"></a>

<img src="assets/05bcc8e503-candidate_stats_v2.png" alt="Refer to caption" />

Figure 6: Pairwise scatter plots of precursor mass, average pairwise cosine
similarity and number of candidates per spectrum in the candidate sets of the
MassSpecGym test set. Spearman rank correlations are shown in each panel.
Histograms on the top and right axes show the marginal distribution of each
variable. Larger candidate sets arise for lower precursor masses and contain
more structurally diverse candidates.

<a id="S7.SS2"></a>

#### 7.2 Model architecture and training

The base model is a three-layer MLP following the fingerprint predictor
of De Waele et al. <a href="#bib.bib52">De Waele et al. (2026)</a>
The input spectrum is binned with binwidth <code data-m>0.1\,\text{Da}</code>, yielding a vector
<code data-m>\mathbf{x}\in\mathbb{R}^{10\,050}</code>.
Three fully connected layers with hidden dimension <code data-m>1024</code>, GeLU
activations, layer normalisation and dropout (<code data-m>p=0.3</code>) map the input
to a <code data-m>1024</code>-dimensional representation.
A linear output layer
<code data-m>W_{\mathrm{out}}\in\mathbb{R}^{4096\times 1024}</code> followed by a
component-wise sigmoid produces the fingerprint prediction
<code data-m>\boldsymbol{\theta}=\sigma(W_{\mathrm{out}}f(\mathbf{x}))\in[0,1]^{4096}</code>.
We train two model variants.
The first is trained with focal loss <a href="#bib.bib7">Lin et al. (2017)</a> on
individual bits (<code data-m>\gamma=2.0</code>, learning rate <code data-m>3\times 10^{-4}</code>).
The second is trained with the contrastive ranking loss
(Eqn. <a href="#S2.E11">11</a>) using cosine similarity and temperature
<code data-m>T=0.003</code> (learning rate <code data-m>1\times 10^{-4}</code>).
Both variants use the Adam optimizer, a batch size of <code data-m>64</code>,
gradient clipping at <code data-m>1.0</code> and are trained
for a maximum of <code data-m>50</code> epochs.
Model selection is based on the best validation Hit@20 under cosine
similarity retrieval.

<a id="S7.SS3"></a>

#### 7.3 Posterior approximation methods

<a id="S7.SS3.SSSx1"></a>

##### Deep Ensemble

Five copies of the base model are trained independently with different
random initialisations (seeds <code data-m>42</code>–<code data-m>46</code>) and data-loader shuffles.
Model selection is performed per member independently.

<a id="S7.SS3.SSSx2"></a>

##### MC Dropout

A single trained model (one ensemble member) is evaluated with dropout
enabled at test time, using <code data-m>S=50</code> stochastic forward passes with
the training dropout rate (<code data-m>p=0.3</code>).

<a id="S7.SS3.SSSx3"></a>

##### Laplace approximation

A diagonal last-layer Laplace approximation <a href="#bib.bib44">Daxberger et al. (2021)</a>
is fitted to a single trained model.
The posterior is a Gaussian over the final linear layer
<code data-m>W_{\mathrm{out}}</code>, with precision estimated via the diagonal
generalised Gauss–Newton (GGN) approximation accumulated over
<code data-m>200</code> training batches.
The prior precision is tuned via marginal likelihood maximisation
over a logarithmically spaced grid.
At test time, <code data-m>S=50</code> weight samples are drawn and
passed through the sigmoid to produce fingerprint probability samples.

<a id="S8"></a>

### <span data-e style="color:#000000">8 Supplementary experimental results</span>

<a id="S8.SS1"></a>

#### <span data-e style="color:#000000">8.1 Fingerprint-level selective prediction</span>

The main analysis in Section <a href="#S3.SS2">3.2</a> evaluates
selective prediction with the retrieval loss
<code data-m>\ell_{K}=1-\mathrm{Hit}@K</code>, where retrieval-level scoring functions
such as confidence and aleatoric uncertainty achieve the best
risk-coverage tradeoffs. Here we evaluate with fingerprint-level
similarity losses to test whether the level-alignment principle extends
bidirectionally.

<a id="S8.SS1.SSSx1"></a>

##### Similarity losses

Let <code data-m>\overline{\boldsymbol{\theta}}\in[0,1]^{D}</code> denote the ensemble-mean
predicted probabilities and
<code data-m>\hat{\mathbf{y}}=\mathbb{I}[\overline{\boldsymbol{\theta}}&gt;0.5]\in\{0,1\}^{D}</code> the binarised prediction,
with ground truth <code data-m>\mathbf{y}\in\{0,1\}^{D}</code>.

We consider three similarity measures, each of which can be evaluated
with either the continuous or the discrete predicted fingerprint:

<a id="S8.EGx2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathrm{Tanimoto}(\mathbf{a},\mathbf{y})</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\frac{\sum_{j}a_{j}\,y_{j}}{\sum_{j}a_{j}+\sum_{j}y_{j}-\sum_{j}a_{j}\,y_{j}}\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathrm{Cosine}(\mathbf{a},\mathbf{y})</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\frac{\mathbf{a}^{\top}\mathbf{y}}{\|\mathbf{a}\|_{2}\,\|\mathbf{y}\|_{2}}\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathrm{Hamming}(\mathbf{a},\mathbf{y})</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=1-\frac{1}{D}\sum_{j=1}^{D}\mathbb{I}[a_{j}\neq y_{j}]\,,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

where <code data-m>\mathbf{a}=\overline{\boldsymbol{\theta}}</code> for the continuous prediction and
<code data-m>\mathbf{a}=\hat{\mathbf{y}}</code> for the discrete prediction.
The corresponding losses are
<code data-m>\ell_{\mathrm{sim}}=1-\mathrm{sim}(\mathbf{a},\mathbf{y})</code>.
Hamming loss requires binary inputs and is therefore always evaluated
on <code data-m>\hat{\mathbf{y}}</code>.

<a id="S8.SS1.SSSx2"></a>

##### Continuous evaluation

When Tanimoto and cosine similarity are evaluated on the continuous
probabilities, the loss is sensitive not only to which bits cross the
binarisation threshold, but also to how far each prediction is from it.
Table <a href="#S8.T5">5</a> (left) shows that bitwise
total uncertainty achieves the lowest relAURC for both Tanimoto and
cosine loss, reversing the retrieval-level dominance observed for hit
rate. This pattern is consistent across all three posterior
approximation methods.
The explanation is that continuous Tanimoto and bitwise total uncertainty
measure the same property: both are determined by how peaked the
per-bit probabilities are near zero or one, rather than by which side
of the decision boundary they fall on.

<a id="S8.SS1.SSSx3"></a>

##### Discrete evaluation

To test whether this alignment reflects genuine substructure-level
prediction quality or merely probability calibration, we repeat
the analysis with the binarised fingerprint
(Table <a href="#S8.T5">5</a>, right).
The advantage of bitwise scoring functions largely vanishes:
bitwise entropy, which is entirely about distance-from-boundary, loses
its predictive power.
This reveals that the apparent level alignment in the continuous setting
was driven by a coupling between bitwise entropy and probability
calibration, rather than by genuine predictive value at the
substructure level.

<a id="S8.SS1.SSSx4"></a>

##### Hamming loss

Nearly all scoring functions perform worse than random rejection
(relAURC <code data-m>&gt;1</code>), because Hamming weights all bits equally while
both bitwise and retrieval-level scoring functions concentrate
their signal on the sparse minority of active bits.
The sole exception is bitwise epistemic uncertainty, which captures
disagreement on inactive bits that other scores ignore:
on these bits the aleatoric component vanishes, so any inter-sample disagreement manifests
entirely as epistemic uncertainty.
This gives it a more uniform sensitivity across all bits, matching
the uniform weighting of Hamming loss.

<a id="S8.T5"></a>

Table 5: Selective prediction quality for fingerprint-level similarity losses,
reported as relAURC (Eqn. <a href="#S2.E10">10</a>). Lower is better.
Left: continuous evaluation on predicted
probabilities <code data-m>\overline{\boldsymbol{\theta}}</code>.
Right: discrete evaluation on binarised
fingerprints <code data-m>\hat{\mathbf{y}}=\mathbb{I}[\overline{\boldsymbol{\theta}}&gt;0.5]</code>.
Hamming always uses discrete inputs.
Results are shown for the Deep Ensemble (<code data-m>S=5</code>) trained with focal loss,
and the experimental setup as described in Section <a href="#S2.SS6">2.6</a>.

<a id="S8.T5.5"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_l&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<td colspan="2" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Continuous</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td colspan="2" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Discrete</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_border_tt&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa</code></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Tan.</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Cos.</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Tan.</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">Cos.</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">Ham.</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="7" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-style:italic">Fingerprint-level</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{tot}}</code>  total</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">0.367</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">0.712</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.818</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.974</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">1.335</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{al}}</code>  aleatoric</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.534</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.713</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.853</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.971</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">1.171</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{ep}}</code>  epistemic</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.142</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.150</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.099</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.061</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">0.777</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="7" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-style:italic">Retrieval-level</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{al}}</code>  aleatoric</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.755</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.768</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">0.809</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">0.867</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">1.156</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{conf}}</code>  confidence</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.826</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.835</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.859</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.908</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">1.130</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code>  <code data-m>K\!=\!5</code></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.852</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.871</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.849</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.900</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">1.062</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="7" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-style:italic">Other</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>|\mathcal{C}|</code>  num. candidates</th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">0.921</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">0.948</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_bb&#x27;]"></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">1.002</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">1.033</td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">1.255</td></tr>
</tbody>
</table>

<a id="S8.SS2"></a>

#### 8.2 Scoring function correlations

Figure <a href="#S8.F7">7</a> shows pairwise Spearman rank
correlations among the main scoring functions for the MLP Deep
Ensemble trained with ranking loss. Results are computed on the official
formula-filtered MassSpecGym test candidate sets at
<code data-m>T_{\mathrm{eval}}=0.003</code>. All quantities are oriented such that higher
values indicate greater confidence: uncertainty measures are negated, and
candidate-set size is represented by <code data-m>-\log|\mathcal{C}|</code>.

The retrieval-level scores are correlated but not interchangeable. Total and
aleatoric retrieval uncertainty are strongly correlated
(<code data-m>\rho=0.95</code>), and both are closely associated with confidence
(<code data-m>\rho=0.84</code> and <code data-m>\rho=0.82</code>, respectively). The score
gap also correlates with confidence (<code data-m>\rho=0.69</code>), but is only weakly
associated with retrieval epistemic uncertainty (<code data-m>\rho=0.09</code>). The relationship of rank
variance to the other scores changes with the retrieval cutoff: its
correlation with total uncertainty decreases from <code data-m>\rho=0.78</code> for <code data-m>K=1</code>
to <code data-m>\rho=0.62</code> for <code data-m>K=20</code>, whereas its correlation with
<code data-m>-\log|\mathcal{C}|</code> increases from <code data-m>\rho=0.32</code> to <code data-m>\rho=0.78</code>.
Thus, rank variance is increasingly associated with candidate-set size at
broader cutoffs. The stratified analysis in
Section <a href="#S3.SS3">3.3</a>, however, shows that rank variance
remains informative when candidate-set size is fixed and is therefore not
solely a proxy for set size.

The fingerprint-level scores are strongly correlated with one another but
only weakly with the retrieval-level scores (<code data-m>|\rho|\leq 0.16</code>). This
supports the conclusion that uncertainty is most informative when evaluated
at the level of the target loss.

<a id="S8.F7"></a>

<img src="assets/e41ff56d61-mlp_formula_confidence_spearman_heatmap.png" alt="Refer to caption" />

Figure 7: Pairwise Spearman rank correlations among the main scoring
functions for the MLP Deep Ensemble trained with ranking loss, evaluated
on the official formula-filtered MassSpecGym test candidate sets at
<code data-m>T_{\mathrm{eval}}=0.003</code>. All quantities are oriented so that higher
values indicate greater confidence; the candidate-set-size criterion is
therefore shown as <code data-m>-\log|\mathcal{C}|</code>. Horizontal and vertical lines
separate retrieval-level scores, fingerprint-level scores, and the
candidate-set-size criterion.

<a id="S8.SS3"></a>

#### 8.3 Transformer spectrum encoder

<a id="S8.F8"></a>

<img src="assets/b4af582937-x1.svg" alt="Figure asset" />

<span data-e style="color:#000000">Figure 8: Average <code data-m>\mathrm{Hit}@K</code> rate for <code data-m>K\in\{1,5,20\}</code> for the individual transformer ensemble
members (grey) and their aggregate (blue, green, purple), for a Deep Ensemble of <code data-m>S=5</code> members on the
MassSpecGym test set with candidates filtered by molecular formula.</span>

To test whether our conclusions depend on the MLP fingerprint predictor, we repeat the main
selective-prediction analysis with a transformer spectrum encoder, following the
architecture of <a href="#bib.bib52">De Waele et al. (2026)</a>. In contrast to the binned-spectrum representation, the transformer
represents each spectrum by its most intense peaks, where each peak is tokenised through
sinusoidal encodings of its <code data-m>m/z</code> and intensity.
The model is trained with the same contrastive ranking loss
and all remaining hyperparameters and the training procedure as for the MLP setup. We again
form a Deep Ensemble of <code data-m>S=5</code> independently trained members. As for the MLP, aggregating over the
ensemble members improves the hit rate over the individual members, as can be seen in Figure <a href="#S8.F8">8</a>.

<a id="S8.SS3.SSSx1"></a>

##### Risk-coverage

Table <a href="#S8.T6">6</a> reports the relAURC values for the
transformer ensemble, and Figure <a href="#S8.F9">9</a> shows the
corresponding risk–coverage curves. The transformer again showsthat selection criteria should
be task-aligned: retrieval-level scores clearly outperform
fingerprint-level uncertainty, whose relAURC remains close to random
rejection.
The strongest criterion depends on the retrieval cutoff. Confidence performs
best for <code data-m>K=1</code>, followed by total retrieval
uncertainty. Total retrieval uncertainty performs best for <code data-m>K=5</code> and <code data-m>K=20</code>
and consistently outperforms its
aleatoric and epistemic components. Rank variance remains competitive for larger <code data-m>K</code>: for <code data-m>K=5</code>, it is the second-best criterion,
but, unlike for the MLP, it does not outperform total
uncertainty. Thus, the transformer confirms the overall advantage of
retrieval-level total uncertainty while showing that the relative ordering of
confidence and rank stability depends on the architecture and cutoff.

<a id="S8.T6"></a>

<span data-e style="color:#000000">Table 6: relAURC (lower is better) of all scoring functions for the transformer Deep Ensemble
(<code data-m>S=5</code>) trained with ranking loss, on the MassSpecGym test set with candidates filtered by molecular
formula.</span>

<a id="S8.T6.8"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\kappa</code></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\ell_{1}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\ell_{5}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\ell_{20}</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="4" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000;font-style:italic">Retrieval-level</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{conf}}</code><span data-e style="color:#000000">  confidence</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.356</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.367</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.420</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{gap}}</code><span data-e style="color:#000000">  score gap</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.384</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.513</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.606</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code><span data-e style="color:#000000">  total</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.365</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.317</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.320</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{al}}</code><span data-e style="color:#000000">  aleatoric</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.377</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.342</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.369</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{ep}}</code><span data-e style="color:#000000">  epistemic</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.501</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.542</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.591</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000">  <code data-m>K\!=\!1</code></span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.446</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.404</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.401</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000">  <code data-m>K\!=\!5</code></span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.579</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.429</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.347</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000">  <code data-m>K\!=\!20</code></span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.609</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.500</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.409</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="4" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000;font-style:italic">Fingerprint-level</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{tot}}</code><span data-e style="color:#000000">  total</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.933</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.954</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.957</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{al}}</code><span data-e style="color:#000000">  aleatoric</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.938</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.965</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.971</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\kappa_{\mathrm{bit}}^{\mathrm{ep}}</code><span data-e style="color:#000000">  epistemic</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.921</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.910</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.913</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="4" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000;font-style:italic">Other</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>|\mathcal{C}|</code><span data-e style="color:#000000">  num. candidates</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.634</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.549</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.484</span></td></tr>
</tbody>
</table>

<a id="S8.F9"></a>

<img src="assets/9c1c829038-transformer_formula_rc_aurc_paired_retrieval_score.svg" alt="Figure asset" />

<span data-e style="color:#000000">Figure 9: Risk–coverage analysis for the transformer spectrum encoder ensemble on the MassSpecGym test set,
for <code data-m>\ell_{K}=1-\mathrm{Hit@}K</code>, <code data-m>K\in\{1,5,20\}</code>.</span>

<a id="S8.SS3.SSSx2"></a>

##### Risk-controlled selection

We repeat the SGR analysis from Section <a href="#S3.SS4">3.4</a> for the
transformer Deep Ensemble. For each retrieval cutoff, the scoring function is
selected independently on the official validation fold by relAURC. This selects
confidence for Hit@1 and retrieval-level total uncertainty for Hit@5 and Hit@20.
The SGR threshold is then calibrated on one half of the test set and evaluated on
the held-out half, using the same split, target risks, and <code data-m>\delta=0.001</code> as for
the MLP.

Figure <a href="#S8.F10">10</a> shows the coverage and held-out empirical
risk for the evaluated scoring functions. Table <a href="#S8.T7">7</a>
reports the numerical results for the validation-selected score at each cutoff.
The stronger base retrieval performance of the transformer permits higher coverage
than the MLP, particularly for Hit@20. At a target risk of <code data-m>r^{*}=0.5</code>, the selected
scores retain 18.25%, 55.80%, and 99.97% of the evaluation spectra for
Hit@1, Hit@5, and Hit@20, respectively. At every feasible operating point reported
in the table, the held-out empirical risk remains below the target risk.

<a id="S8.F10"></a>

<img src="assets/f504891f11-sgr_coverage_transformer_formula_seed42.svg" alt="Figure asset" />

<span data-e style="color:#000000">Figure 10: Risk-controlled annotation for the transformer Deep Ensemble with
<code data-m>\delta=0.001</code> and target risks <code data-m>r^{*}</code>. Thresholds are calibrated on one half of
the MassSpecGym test set and evaluated on the held-out half, using formula-filtered
candidates. <span data-e style="font-weight:bold">Top</span>: coverage at each target risk for
<code data-m>K\in\{1,5,20\}</code>. <span data-e style="font-weight:bold">Bottom</span>: held-out empirical risk versus target risk.</span>

<a id="S8.T7"></a>

<span data-e style="color:#000000">Table 7: Numerical SGR results for the transformer Deep Ensemble. For each
retrieval cutoff, the scoring function is selected on the official validation
fold: confidence for Hit@1 and retrieval-level total uncertainty for Hit@5 and
Hit@20. Coverage and empirical risk are percentages evaluated on the held-out
half of the test set after threshold calibration on the other half, with
<code data-m>\delta=0.001</code>. A dash indicates that no non-empty feasible selection was found.</span>

<a id="S8.T7.8"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_l&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th colspan="2" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Hit@1, <code data-m>\kappa_{\mathrm{conf}}</code></span></th>
<th colspan="2" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Hit@5, <code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code></span></th>
<th colspan="2" style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Hit@20, <code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code></span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>r^{*}</code></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">Coverage</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">Risk</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">Coverage</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">Risk</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">Coverage</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">Risk</span></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.10</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">—</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">7.67</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">6.84</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">15.54</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">6.74</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">0.15</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">1.80</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">5.70</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">9.23</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">10.00</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">32.71</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">12.75</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">0.20</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">5.14</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">13.08</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">14.99</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">16.95</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">42.48</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">17.35</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">0.25</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">7.29</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">20.47</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">22.98</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">22.01</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">51.91</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">22.16</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">0.30</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">8.74</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">24.51</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">28.05</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">26.24</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">64.91</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">27.99</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">0.40</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">13.10</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">38.70</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">41.40</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">37.34</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">88.43</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">37.70</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.50</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">18.25</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">47.63</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">55.80</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">47.06</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">99.97</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">42.80</span></td></tr>
</tbody>
</table>

<a id="S8.SS4"></a>

#### 8.4 Supervised combination of uncertainty scores

COSMIC <a href="#bib.bib56">Hoffmann et al. (2022)</a> derives its confidence score from a supervised model trained on features
of the annotation pipeline. To test the value of supervised feature combination in our setting, we fit
a separate logistic-regression model for each architecture and <code data-m>K\in\{1,5,20\}</code>. The binary target is
whether the reference molecule occurs in the top-<code data-m>K</code> set. As features, the model uses: highest candidate score
<code data-m>s_{(1)}</code>, the top-<code data-m>1</code> score gap, the cutoff-specific boundary gap
<code data-m>s_{(K)}-s_{(K+1)}</code>, <code data-m>\log|\mathcal{C}|</code>, confidence, normalized entropy, cutoff-matched rank variance,
retrieval-level total, aleatoric and epistemic uncertainty, the predicted- and top-candidate fingerprint
cardinalities and their absolute difference, precursor <code data-m>m/z</code>, and peak count. Softmax-derived features
use <code data-m>T_{\mathrm{eval}}=0.003</code>.
All preprocessing and model selection are confined to the official validation fold. The
inverse regularization strength is selected by mean validation log loss. The model is then refit on the complete validation fold.

<a id="S8.T8"></a>

<span data-e style="color:#000000">Table 8: Comparison of relAURC values for the supervised logistic score described in Section <a href="#S8.SS4">8.4</a> with the strongest individual score.
A separate model is trained for each architecture and retrieval cutoff. Lower relAURC is better.
<code data-m>\Delta</code> is the relAURC of the best individual score minus that of the score combination, so positive
values favor supervised combination. </span>

<a id="S8.T8.9"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Architecture</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>K</code></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Best individual score</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Individual relAURC</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">relAURC of combination</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\Delta</code></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">MLP</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">1</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.347</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.362</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>-0.014</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="color:#000000">MLP</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="color:#000000">5</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.323</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.306</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.017</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="color:#000000">MLP</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="color:#000000">20</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{rank}}</code><span data-e style="color:#000000"> (<code data-m>K\!=\!5</code>)</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.322</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.277</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.045</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="color:#000000">Transformer</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="color:#000000">1</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{conf}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.356</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.363</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>-0.007</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="color:#000000">Transformer</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="color:#000000">5</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.317</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.297</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.019</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">Transformer</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">20</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.320</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.275</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.044</span></td></tr>
</tbody>
</table>

In Table <a href="#S8.T8">8</a>, we see that for this setting, a supervised combination does not
improve hit rate for <code data-m>K=1</code>: the relAURC values are slightly
higher than that of the strongest individual score for both architectures.
It however provides modest gains for Hit@<code data-m>5</code> and larger gains for Hit@<code data-m>20</code>, where
relAURC decreases by approximately <code data-m>0.045</code> for both the MLP and transformer.
This consistent pattern suggests that the scores and context features contain
complementary information for larger top-<code data-m>K</code> decisions, whereas a single
score already captures most of the useful signal for top-<code data-m>1</code> confidence.
Supervised combination can therefore be valuable when representative labeled
validation data are available, but it is not uniformly better than a strong
individual criterion.

<a id="S8.SS5"></a>

#### 8.5 Sensitivity to the softmax temperature

<a id="S8.F11"></a>

<img src="assets/ceb83cfe66-temperature_sensitivity_rel_aurc.svg" alt="Figure asset" />

<span data-e style="color:#000000">Figure 11: Sensitivity of selective prediction quality (relAURC, lower is better) to the evaluation
temperature <code data-m>T_{\mathrm{eval}}</code> of the candidate softmax, for the MLP model (top) and the transformer model (bottom)
Deep Ensembles and <code data-m>\ell_{K}=1-\mathrm{Hit@}K</code>, <code data-m>K\in\{1,5,20\}</code>, on the MassSpecGym test set.
Dashed curves are the temperature-dependent uncertainty scores, solid lines are the temperature-independent scores. The dashed vertical
line marks the training temperature <code data-m>T_{\mathrm{train}}=0.003</code>.</span>

Several retrieval-level scores are computed from the temperature-scaled candidate softmax (Eqn. <a href="#S2.E7">7</a>) and
therefore depend on the temperature <code data-m>T_{\mathrm{eval}}</code> at which it is evaluated.
Figure <a href="#S8.F11">11</a> shows their relAURC as a function of <code data-m>T_{\mathrm{eval}}</code> for both
architectures, together with the temperature-independent scores (score gap and rank variance).
The softmax-based scores show a
clear optimum, whose location depends on the retrieval cutoff <code data-m>K</code>. It lies close to
the training temperature <code data-m>T_{\mathrm{train}}=0.003</code> for Hit@1 and shifts to higher temperatures for
Hit@5 and Hit@20. These scores can thus be improved by tuning the evaluation temperature, whereas the score gap and rank variance are unaffected by <code data-m>T</code> and
require no such tuning.

<a id="S8.SS6"></a>

#### 8.6 Alternative candidate sets

<a id="S8.F12"></a>

<img src="assets/a89785a25b-candidate_distribution_histograms.svg" alt="Figure asset" />

<span data-e style="color:#000000">Figure 12: Distribution of candidate-set sizes for the matched query pools used in the candidate-setting
evaluation. <span data-e style="font-weight:bold">Left</span>: formula-filtered candidate sets. Uncapped PubChem pools extend beyond the
MassSpecGym limit of 256 candidates; the horizontal axis is logarithmic. <span data-e style="font-weight:bold">Right</span>: comparison of
capped candidate sets based on molecular formula (blue) and precursor mass (turquoise).</span>

The MassSpecGym benchmark caps candidate sets at 256 entries. We examine two
alternative settings. First, the MLP and transformer ensembles trained on
the official capped formula setting are evaluated on matched capped and
uncapped formula-based PubChem pools. Second, an MLP ensemble is trained and
evaluated using candidates filtered by precursor mass. All comparisons use the same
spectra. Formula-based candidate sets contain compounds with the same elemental formula as the query.
Mass-based candidate sets contain compounds whose neutral monoisotopic mass is within <code data-m>10</code> ppm of the query mass
inferred from the precursor <code data-m>m/z</code>, charge, and adduct.

Removing the cap on the number of candidates substantially increases retrieval difficulty.
In the uncapped dataset, approximately <code data-m>59\%</code> of the formula pools contain more than 256 candidates,
with some containing more than <code data-m>20{,}000</code>. See Figure <a href="#S8.F12">12</a> for a comparison of distributions.
Consequently, Hit@<code data-m>K</code> decreases
for both architectures.
Nevertheless, the ordering of the scoring functions remains stable across both architectures. Total
retrieval uncertainty remains the strongest criterion, confidence and rank variance remain strong alternatives. The principal
conclusions therefore extend to substantially larger candidate pools.

<a id="S8.T9"></a>

<span data-e style="color:#000000">Table 9: Retrieval accuracy under alternative candidate constructions.
The formula models are trained on the official capped formula candidates; the paired capped and
uncapped evaluations are constructed from the same PubChem candidate pools and use the same query
mask. The mass-based results use an MLP trained and evaluated on capped mass-filtered candidates.
Hit@<code data-m>K</code> values are percentages.</span>

<a id="S8.T9.8"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Arch.</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Train</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Evaluation</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">H@1</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">H@5</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">H@20</span></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">MLP</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">Formula cap.</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">Formula paired cap.</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">13.19</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">27.64</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">47.68</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">MLP</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Formula cap.</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Formula uncapped</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">11.53</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">22.97</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">40.09</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Transformer</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Formula cap.</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Formula paired cap.</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">17.82</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">35.93</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">56.88</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Transformer</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Formula cap.</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Formula uncapped</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">14.74</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">28.77</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">47.65</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">MLP</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">Mass cap.</span></th>
<th style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">Mass cap.</span></th>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">14.06</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">27.65</span></td>
<td style="padding:0.2pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">45.22</span></td></tr>
</tbody>
</table>

Note that the lower relAURC values obtained after uncapping do not indicate improved
retrieval accuracy. Rather, they show that the scoring functions recover a
larger fraction of the achievable selective-prediction improvement. This is
consistent with the greater variation in candidate-set size providing a more
informative difficulty signal.

<a id="S8.T10"></a>

<span data-e style="color:#000000">Table 10: Selective-prediction quality under alternative candidate
constructions, measured by relAURC (lower is better). Formula models are
trained on the official capped formula candidates, whereas the mass-based
MLP is trained on capped mass-filtered candidates. The paired capped and uncapped
formula evaluations use matched query pools. Rank variance is matched to
the evaluated cutoff <code data-m>K</code>, and <code data-m>-\log|\mathcal{C}|</code> denotes the
confidence-oriented candidate-set-size criterion. All softmax-derived
scores use <code data-m>T_{\mathrm{eval}}=0.003</code>. The best value in each row is shown
in bold.</span>

<a id="S8.T10.10"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Arch.</span></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="color:#000000">Evaluation candidates</span></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>K</code></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\kappa_{\mathrm{conf}}</code></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\kappa_{\mathrm{gap}}</code></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{tot}}</code></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{al}}</code></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\kappa_{\mathrm{ret}}^{\mathrm{ep}}</code></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\kappa_{\mathrm{rank}}^{(K)}</code></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>-\log|\mathcal{C}|</code></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">MLP</span></th>
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">Formula paired cap.</span></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">1</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.363</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.437</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.346</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.362</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.431</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.494</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#000000">0.550</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">5</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.394</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.579</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.315</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.346</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.442</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.363</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.461</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">20</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.485</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.694</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.355</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.403</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.483</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.328</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.391</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">MLP</span></th>
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Formula uncapped</span></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">1</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.318</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.409</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.303</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.318</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.395</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.402</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.469</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">5</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.362</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.559</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.282</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.301</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.425</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.319</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.334</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">20</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.427</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.684</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.269</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.305</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.405</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.228</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.254</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Transformer</span></th>
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Formula paired cap.</span></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">1</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.346</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.376</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.361</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.371</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.503</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.429</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.645</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">5</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.369</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.520</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.320</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.348</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.536</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.434</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.552</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">20</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.421</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.610</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.321</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.367</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.591</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.409</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.480</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Transformer</span></th>
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">Formula uncapped</span></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">1</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.314</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.365</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.325</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.336</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.451</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.390</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.536</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">5</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.333</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.507</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.287</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.303</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.489</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.375</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.395</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">20</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.366</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.626</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.255</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.290</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.483</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.288</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.321</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">MLP</span></th>
<th rowspan="3" style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">Mass capped</span></th>
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">1</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.497</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.572</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.479</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.488</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.576</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.620</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.969</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="color:#000000">5</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.523</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.670</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.459</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.475</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.590</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.670</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="color:#000000">0.992</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">20</span></th>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.608</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.745</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000;font-weight:bold">0.531</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.554</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.651</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">0.742</span></td>
<td style="padding:0.2pt 2.5pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="color:#000000">1.021</span></td></tr>
</tbody>
</table>

The mass-based setting yields similar Hit@<code data-m>1</code> and Hit@<code data-m>5</code> but lower Hit@<code data-m>20</code> than
the capped formula setting. Total retrieval uncertainty is the
strongest criterion at every cutoff, although selective ordering is generally
weaker. Nearly all mass-filtered candidate sets reach the cap, making
candidate count uninformative and reducing the relative advantage of rank
variance. Thus, total retrieval uncertainty is robust across candidate
definitions, whereas the usefulness of candidate-size and rank-stability
criteria depends more strongly on how the candidate pool is constructed.

<a id="bib"></a>

[References removed]

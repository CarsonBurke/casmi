<!-- Source: arXiv 2605.19752v3 (https://arxiv.org/abs/2605.19752; HTML https://arxiv.org/html/2605.19752v3), v3 dated 2026-11-02 (v1 2026-05-19, v2 2026-09-25); NeurIPS 2026 poster (OpenReview 69xCNxFiTJ). Fetched 2026-11-19. Conversion: reading-list tools/convert_papers.py, HTML edition source-audited and verified (--verify --deep) against the exact-version arXiv HTML; reading-list file 2026-krzakala-msalign-molecule-spectra-alignment.pdf. References section removed; embedded figure images stripped (captions kept); all other text, equations (as source notation), tables, appendices and the NeurIPS checklist kept. -->

Complete article text, equations, tables, captions, references and appendices are verified against the exact-version HTML. Figures are local assets. The independent PDF page edition preserves every page for cross-checking HTML/PDF discrepancies. Read figures as well as their captions.

---

# MSAlign: Aligning Molecule and Mass Spectra 
<br />
Representations for Metabolite Identification

Paul Krzakala

Affiliation: LTCI, Télécom Paris &amp; CMAP, Ecole Polytechnique,

Affiliation: Institut Polytechnique de Paris

  
Gabriel Melo

Affiliation: LTCI, Télécom Paris,

Affiliation: Institut Polytechnique de Paris

  
Camille Lançon

Affiliation: CEA, INRAE, MetaboHUB,

Affiliation: Université Paris-Saclay

  
Charlotte Laclau

Affiliation: LTCI, Télécom Paris,

Affiliation: Institut Polytechnique de Paris

  
Rémi Flamary

Affiliation: CMAP, Ecole Polytechnique,

Affiliation: Institut Polytechnique de Paris

  
Etienne Thévenot

Affiliation: CEA, INRAE, MetaboHUB,

Affiliation: Université Paris-Saclay

  
Florence d’Alché-Buc

Affiliation: LTCI, Télécom Paris,

Affiliation: Institut Polytechnique de Paris

<a id="abstract1"></a>

###### Abstract

Accurately identifying metabolites i.e. small molecules from mass spectrometry
data remains a core challenge in metabolomics, with broad applications in drug
discovery, environmental analysis, and clinical research. We address the
Molecule Retrieval task, which consists in recovering the chemical structure of
a metabolite from its MS/MS spectrum given a set of candidate molecules. We make
three contributions. First, we propose a unified framework encompassing recent
approaches based on representation alignment and contrastive learning. Second,
we introduce MSAlign, a lightweight model that achieves state-of-the art
performances by aligning two frozen foundation models (DreaMS for mass spectra
and MolDeBERTa for molecules) and demonstrate that a score fusion strategy
further improves the performance for a very small computational cost. Third, we investigate a long-standing
evaluation problem: data splitting strategies in molecule retrieval implicitly
trade off data leakage against domain shift. We formalize this tension by
introducing a quantitative measure of distribution shift, and use it to evaluate
splitting strategies in existing benchmarks. All datasets, splits, candidate
sets, and a unified implementation of MSAlign and baselines are publicly
released to support reproducible research.

<a id="S1"></a>

## 1 Introduction

Metabolomics, the study of small molecules in biological systems, is central to understanding disease mechanisms, discovering biomarkers, and developing therapeutics &#91;<a href="#bib.bib16">63</a>, <a href="#bib.bib12">45</a>&#93;.
To identify small molecules (metabolites) present in biological samples, biochemists rely mainly on Liquid Chromatography coupled with tandem Mass Spectrometry (LC-MS/MS) &#91;<a href="#bib.bib1">2</a>&#93;. In a nutshell, the different types of ions generated from the molecule entering the mass spectrometer can be selected individually according to their mass-to-charge ratio (m/z) and fragmented at specific collision energies &#91;<a href="#bib.bib6">18</a>&#93;. The resulting measured MS/MS spectrum consists of a list of tuples (m/z, intensity) corresponding to the fragment ions, which provides information about the chemical bonds and substructures of the compound &#91;<a href="#bib.bib5">16</a>&#93;.
Recovering the full 2D structure from this spectrum, i.e., <span data-e style="font-style:italic">metabolite identification</span>, is critical yet fundamentally hard &#91;<a href="#bib.bib15">60</a>, <a href="#bib.bib8">21</a>, <a href="#bib.bib18">65</a>&#93;. The dominant practical approach to this problem relies on spectral library matching, where an experimental spectrum is compared against a database of reference spectra from known compounds &#91;<a href="#bib.bib14">56</a>, <a href="#bib.bib10">35</a>&#93;. However, these libraries cover less than 1% of the 110 million compounds in PubMed &#91;<a href="#bib.bib2">4</a>&#93;, which leaves most molecules unidentified.

Machine learning offers a way around this coverage bottleneck &#91;<a href="#bib.bib29">29</a>, <a href="#bib.bib11">42</a>&#93;, with rapid progress driven by large-scale datasets and the emergence of foundation models dedicated to mass spectrometry &#91;<a href="#bib.bib26">11</a>&#93;. Because the space of metabolites is largely unknown, the most general setting, <span data-e style="font-style:italic">de novo</span> structure elucidation, remains very difficult and its performance is still limited &#91;<a href="#bib.bib13">53</a>, <a href="#bib.bib35">41</a>, <a href="#bib.bib34">57</a>, <a href="#bib.bib36">62</a>, <a href="#bib.bib37">5</a>&#93;.
We focus instead on the more tractable <span data-e style="font-style:italic">molecule retrieval</span> task. Given a spectrum and a set of candidate molecules (e.g., from PubChem), the goal is to retrieve the correct structure. This mirrors practical settings, where
spectra are searched against large molecular datasets. Most of the proposed ML methods, even if not presented as such, fit the general energy-based framework &#91;<a href="#bib.bib47">39</a>&#93;, well suited to tackle structured output prediction as a retrieval task. The approaches to learning the scoring function are divided into two groups: some rely on fingerprint regression &#91;<a href="#bib.bib29">29</a>, <a href="#bib.bib30">20</a>&#93; or more sophisticated variants &#91;<a href="#bib.bib45">9</a>, <a href="#bib.bib51">22</a>, <a href="#bib.bib42">17</a>&#93;,
while others focus on learning spectra or molecule representations in a contrastive way &#91;<a href="#bib.bib22">33</a>, <a href="#bib.bib41">13</a>, <a href="#bib.bib32">26</a>&#93;.
In this work, we build on the latter approaches, exploiting the recent advances of multimodal alignment and chemical foundational models &#91;<a href="#bib.bib26">11</a>, <a href="#bib.bib28">1</a>&#93;.

<a id="S1.F1"></a>



Figure 1: (a) Modality-alignment recipe; MSAlign instantiates it with frozen foundation encoders (DreaMS, MolDeBERTa). (b) The recipe yields a zoo of models, complemented by a target-mass score. (c) Late fusion aggregates them via an optimal convex combination of scores.

<a id="S1.SS0.SSS0.Px1"></a>

#### Contributions.

This paper addresses molecular retrieval from mass spectra through several
complementary contributions detailed below:

<ul>
<li>•

<span data-e style="font-weight:bold">A Unified framework</span> for molecule retrieval, clarifying how prior methods relate (Section <a href="#S2">2</a>).

</li>

<li>•

<span data-e style="font-weight:bold">MSAlign</span>, a model that aligns frozen foundation models into a shared spectrum and molecule space, achieving state-of-the-art performance despite lightspeed training. We show that its components are optimal among the alternatives identified in the unified framework (Section <a href="#S3">3</a>).

</li>

<li>•

<code data-m>\overline{\mbox{MSAlign}}</code>, which further improves MSAlign with a score aggregation scheme, combining both alternative representations and one-dimensional chemical information.

</li>

<li>•

<span data-e style="font-weight:bold">Distribution shift analysis.</span> We show that splits that minimize data leakage tend to maximize domain shift, and vice versa. We then introduce a metric to navigate this trade-off and make benchmarks easier to interpret (Section <a href="#S4">4</a>).

</li>

<li>•

<span data-e style="font-weight:bold">Experiments.</span> We run extensive experiments and ablations that establish state-of-the-art results and validate our design choices (Sections <a href="#S5.SS2">5.2</a>, <a href="#S5.SS3">5.3</a>).

</li>

</ul>

The open-source code for reproducible implementation of MSAlign baselines is provided at:

<a href="https://github.com/KrzakalaPaul/MSAlign-NeurIPS2026">https://github.com/KrzakalaPaul/MSAlign-NeurIPS2026</a> 

<a id="S2"></a>

## 2 A unified framework for molecule retrieval

In this section, we introduce a unified framework to analyze the different approaches proposed in the recent literature for molecule retrieval from MS/MS spectra.

<a id="S2.SS0.SSS0.Px1"></a>

#### Molecule retrieval problem.

Let <code data-m>\mathcal{S}</code> denote the space of mass spectra and <code data-m>\mathcal{M}</code> the space of molecules. Given a dataset of paired observations <code data-m>(s_{i},m_{i})_{i=1}^{N}\in\mathcal{S}\times\mathcal{M}</code>, the goal of Metabolite Identification is to learn a model <code data-m>f:\mathcal{S}\to\mathcal{M}</code> that predicts the 2D molecular structure associated with a given spectrum.
This problem presents difficult challenges due to the discreteness and combinatorial nature of the output space <code data-m>\mathcal{M}</code> and fits the general framework of Structured Output Prediction &#91;<a href="#bib.bib38">3</a>, <a href="#bib.bib39">43</a>&#93;. Molecule Identification is generally cast into a Molecule Retrieval problem, where the search is limited to a candidate set <code data-m>C(s)\subset\mathcal{M}</code>. In that case, <code data-m>f_{\theta}</code>, the retrieval function, based on a scoring function <code data-m>\rho_{\theta}:\mathcal{S}\times\mathcal{M}\to\mathbb{R}</code> of parameter <code data-m>\theta</code>, writes as follows:

<a id="S2.E1"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>f_{\theta}(s)=\argmax_{m^{\prime}\in C(s)}\rho_{\theta}(s,m^{\prime}).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(1)</td></tr></tbody>
</table>

Then, the goal is to learn a scoring function that assign higher scores to the correct pairs than to the incorrect ones which
connects to the large body of works in energy-based models &#91;<a href="#bib.bib47">39</a>&#93;.

<a id="S2.T1"></a>

Table 1: Comparison of baselines methods within the proposed unified framework.

<span class="ltx_transformed_inner" style="transform:translate(-204.6pt,29.9pt) scale(0.457458162460336,0.457458162460336)">
<a id="S2.T1.5.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td colspan="2" style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Spectra encoder</span></td>
<td colspan="2" style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Molecule encoder</span></td>
<td colspan="2" style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Training objective</span></td>
<td colspan="2" style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Unsupervised data</span></td>
<td rowspan="2" style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Require</span></span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Formula</span></span>
</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="font-weight:bold">Method</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Fixed</span> (<code data-m>E_{ms}</code>)</span>
</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Trained</span> (<code data-m>\phi_{ms}</code>)</span>
</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Fixed</span> (<code data-m>E_{mol}</code>)</span>
</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Trained</span> (<code data-m>\phi_{mol}</code>)</span>
</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Pretrain</span></span>
</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Finetune</span></span>
</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Spectra</span></span>
</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding:1.15pt 3.0pt"><span data-e style="font-weight:bold">Mol.</span></span>
</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">FFN</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Binarize Spectra</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">—</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Fingerprint</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">—</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\mathcal{L}_{\text{FP}}</code> (<a href="#S2.E3">3</a>)</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">—</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">No</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">DeepSets</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Fourier Features</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">DeepSets</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Fingerprint</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">—</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{FP}}</code> (<a href="#S2.E3">3</a>)</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">—</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">No</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">MIST</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Peaks Subformulas</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Transformer</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Fingerprint</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">MLP</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{FP}}</code> (<a href="#S2.E3">3</a>)</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{cand}}</code> (<a href="#S3.E6">6</a>)</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Simulated</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Negatives</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">Yes</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Emb-Cos</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Binarize Spectra</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">MLP</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Fingerprint</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">MLP</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{cand}}</code> (<a href="#S3.E6">6</a>)</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">—</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Negatives</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">No</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">JESTR</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Binarize Spectra</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">MLP</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Graph</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">GNN</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{batch}}</code> (<a href="#S2.E4">4</a>)</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{cand}}</code> (<a href="#S3.E6">6</a>)</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Negatives</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">No</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">FLARE</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Peaks Subformulas</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Transformer</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Graph</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">GNN</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{batch}}</code> (<a href="#S2.E4">4</a>)</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{cand}}</code> (<a href="#S3.E6">6</a>)</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">Negatives</td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]">Yes</td></tr>
<tr style="--ltx-bg-color:#EBF8F2;" class="[&#x27;ltx_tr&#x27;]"><span data-e style="background-color:#EBF8F2">
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">MSAlign</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">DreaMS</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">MLP</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">ChemBERTa</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">MLP</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\mathcal{L}_{\text{cand}}</code><span data-e style="background-color:#EBF8F2"> (<a href="#S3.E6">6</a>)</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">—</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">DreaMS</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">ChemBERTa</span></td>
<td style="padding:1.15pt 3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">No</span></td></span></tr>
</table>

</span>

In our problem, the candidate sets are typically defined via a mass filter, i.e., <code data-m>C(s)=\{m^{\prime}\in\mathcal{M}:\mathrm{abs}(|m^{\prime}|-|m_{s}|)&lt;\epsilon\}</code> where <code data-m>|m^{\prime}|</code> (resp. <code data-m>|m_{s}|</code>) is the mass of a candidate (resp. target) molecule and <code data-m>\epsilon</code> a threshold. This is a reasonable assumption, as the determination of the mass of the neutral molecule given the MS/MS spectrum (i.e., the determination of the ion species that was fragmented) is a well-managed task both manually and automatically &#91;<a href="#bib.bib15">60</a>&#93;.

<a id="S2.SS0.SSS0.Px2"></a>

#### Scoring function and training loss.

We focus here on the large class of scoring functions <code data-m>\rho_{\theta}</code> defined as a similarity <span data-e style="font-style:italic">sim</span>: <code data-m>\mathcal{Z}\times\mathcal{Z}\to\mathbb{R}^{+}</code> over a shared representation <code data-m>\mathcal{Z}</code> of spectra and molecules, i.e.

<a id="S2.E2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\rho_{\theta}(s,m)=\mathrm{sim}(g_{\theta}(s),h_{\theta}(m))</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(2)</td></tr></tbody>
</table>

where <code data-m>g_{\theta}:\mathcal{S}\to\mathcal{Z}</code> and <code data-m>h_{\theta}:\mathcal{M}\to\mathcal{Z}</code> are encoders or <span data-e style="font-style:italic">feature maps</span> and <code data-m>\mathrm{sim}</code> is typically the cosine similarity. The two following approaches have been proposed to learn the score:

<span data-e style="font-style:italic">Retrieval through regression.</span> A first approach is to concentrate on learning the feature map <code data-m>g_{\theta}</code> while keeping <code data-m>h_{\theta}(m)=h(m)</code> fixed, either as a molecular fingerprint <code data-m>FP(m)</code> i.e. a binary vector representing the presence/absence of certain substructures &#91;<a href="#bib.bib29">29</a>, <a href="#bib.bib32">26</a>, <a href="#bib.bib31">32</a>&#93; or as a feature vector in a Hilbert space &#91;<a href="#bib.bib45">9</a>, <a href="#bib.bib50">7</a>&#93;. Learning the score function boils down to estimate the regression of the variable <code data-m>h(m)</code> by the variable <code data-m>s</code>.
Taking the example of fingerprint regression, the loss function can then be chosen as:

<a id="S2.E3"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{FP}}(\theta)=-\frac{1}{B}\sum_{i=1}^{B}\mathrm{sim}(g_{\theta}(s_{i}),\text{FP}(m_{i})).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(3)</td></tr></tbody>
</table>

<span data-e style="font-style:italic">Retrieval through constrastive learning.</span> The alternative is to jointly learn the feature maps <code data-m>g_{\theta}</code> and <code data-m>h_{\theta}</code>. This formulation connects self-supervised multimodal alignment &#91;<a href="#bib.bib19">46</a>&#93; with supervised retrieval, naturally leading to contrastive learning objectives &#91;<a href="#bib.bib53">12</a>, <a href="#bib.bib52">61</a>&#93;. The most common choice is the InfoNCE loss &#91;<a href="#bib.bib22">33</a>, <a href="#bib.bib41">13</a>, <a href="#bib.bib42">17</a>&#93;, which encourages the similarity of the true pair <code data-m>(s,m)</code> to be higher than that of negative pairs <code data-m>(s,m^{\prime})</code> and practical implementation differ in the definition of negatives pairs. As training is performed through mini-batch iteration, a common choice is to use the other molecules in the batch as negatives, leading to the following <span data-e style="font-style:italic">in-batch</span> InfoNCE loss:

<a id="S2.E4"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{batch}}(\theta)=-\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(\rho_{\theta}(s_{i},m_{i})/\epsilon)}{\sum_{j=1}^{B}\exp(\rho_{\theta}(s_{i},m_{j})/\epsilon)}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(4)</td></tr></tbody>
</table>

However, this approach is limited by the fact that in-batch negatives are not necessarily hard to distinguish, making the training loss less informative. A large body of work attempt to address this limitation through hard negative mining or by scaling the number of negatives &#91;<a href="#bib.bib55">49</a>, <a href="#bib.bib54">58</a>, <a href="#bib.bib20">66</a>&#93;. In the next section, we argue that these strategies are unnecessary for molecular retrieval, as the chemically defined candidate set <code data-m>C(s_{i})</code> provides a natural source of hard negatives which yields the <span data-e style="font-style:italic">candidate-based</span> InfoNCE loss (<a href="#S3.E6">6</a>).

<a id="S2.SS0.SSS0.Px3"></a>

#### Architecture and data representation.

The second key design choice is the architecture of the encoders <code data-m>g_{\theta}</code> and <code data-m>h_{\theta}</code> and the underlying data representation for each modality &#91;<a href="#bib.bib59">44</a>&#93;.

<span data-e style="font-style:italic">For spectra</span>, common approaches include discretizing the m/z axis into fixed bins &#91;<a href="#bib.bib22">33</a>, <a href="#bib.bib42">17</a>&#93;, applying convolutional neural networks &#91;<a href="#bib.bib48">37</a>&#93;, or modeling spectra as sequences of peaks (optionally enriched with formula annotations) and processed by transformer architectures &#91;<a href="#bib.bib32">26</a>, <a href="#bib.bib41">13</a>, <a href="#bib.bib4">14</a>&#93;.

<span data-e style="font-style:italic">For molecules</span>, classical representations rely on handcrafted fingerprints, optionally refined with an MLP &#91;<a href="#bib.bib32">26</a>&#93;, while more recent methods use graph neural networks (GNNs) to directly encode molecular structures &#91;<a href="#bib.bib22">33</a>, <a href="#bib.bib41">13</a>&#93;. An alternative paradigm represents molecules as SMILES or SELFIES strings and leverages transformer-based language models to learn molecular embeddings &#91;<a href="#bib.bib57">23</a>, <a href="#bib.bib23">28</a>&#93;.

<a id="S2.SS0.SSS0.Px4"></a>

#### Unified framework.

We summarize the possible encoding choices in a compact formulation:

<a id="S2.EGx1"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle g_{\theta_{1}}(s)=(\phi_{ms}^{\theta_{1}}\circ E_{ms})(s),\quad h_{\theta_{2}}(m)=(\phi_{mol}^{\theta_{2}}\circ E_{mol})(m),</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(5)</td></tr></tbody>
</table>

in which <code data-m>E_{ms}</code> and <code data-m>E_{mol}</code> are non-trainable preprocessing steps (e.g. binning for spectra, fingerprinting for molecules) and <code data-m>\phi_{ms}^{\theta_{1}}</code> and <code data-m>\phi_{mol}^{\theta_{2}}</code> are trainable encoders (e.g. MLP, GNN, transformer). Under this formulation, a large body of work can be reduced to the choice of <code data-m>E_{ms}</code>, <code data-m>E_{mol}</code>, <code data-m>\phi_{ms}^{\theta_{1}}</code> and <code data-m>\phi_{mol}^{\theta_{2}}</code>, as well as the loss function among those presented in (<a href="#S2.E3">3</a>), (<a href="#S2.E4">4</a>) or (<a href="#S3.E6">6</a>). Table <a href="#S2.T1">1</a> summarizes the comparison between recent methods along with the key design features discussed above.

<a id="S3"></a>

## 3 MSAlign: lightweight model with state-of-the-art performances

<a id="S3.SS0.SSS0.Px1"></a>

#### Foundation model alignment.

We propose a lightweight implementation of the general framework introduced above where <code data-m>E_{ms}:\mathcal{S}\mapsto\mathbb{R}^{d_{\mathrm{ms}}}</code>, <code data-m>E_{mol}:\mathcal{M}\mapsto\mathbb{R}^{d_{\mathrm{mol}}}</code> are fixed vector representation for each modality, and <code data-m>\phi_{ms}^{\theta_{1}}:\mathbb{R}^{d_{\mathrm{ms}}}\mapsto\mathbb{R}^{d}</code>, <code data-m>\phi_{mol}^{\theta_{2}}:\mathbb{R}^{d_{\mathrm{mol}}}\mapsto\mathbb{R}^{d}</code> are lightweight MLP adapters. Inspired by recent works in vision–language alignment &#91;<a href="#bib.bib20">66</a>, <a href="#bib.bib46">51</a>&#93; and the Platonic Representation Hypothesis &#91;<a href="#bib.bib21">31</a>&#93; we propose to align frozen foundation-model representations and leverage DreaMS &#91;<a href="#bib.bib26">11</a>&#93; as <code data-m>E_{\mathrm{ms}}</code> and MolDeBERTa &#91;<a href="#bib.bib65">15</a>&#93; as <code data-m>E_{\mathrm{mol}}</code>. Critically, since the foundation-model are frozen, the representations <code data-m>E_{ms}(s)</code> and <code data-m>E_{mol}(m)</code> can be precomputed which enables lightspeed training and
makes it possible to leverage the rich candidate-based InfoNCE loss described below. We refer to Appendix <a href="#A2">B</a> for additional architecture details and Table <a href="#S5.T4">4</a> for comparison with alternative frozen encoders.

<a id="S3.SS0.SSS0.Px2"></a>

#### Candidate-based training.

We argue that the <span data-e style="font-style:italic">in-batch</span> InfoNCE loss (<a href="#S2.E4">4</a>) is not suited for molecular retrieval, as molecules in the same batch are typically easy to distinguish (by mass or formula for instance). We refer to Appendix <a href="#A1">A</a> for further discussion on the topic. This is a classical limitation in contrastive learning, which typically calls for hard negative sampling strategies &#91;<a href="#bib.bib55">49</a>&#93;. Fortunately, in our setting, the chemically defined candidate set <code data-m>C(s_{i})</code> provides a natural source of hard negatives which can be exploited via the <span data-e style="font-style:italic">candidate-based</span> InfoNCE loss:

<a id="S3.E6"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{cand}}(\theta)=-\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(\rho_{\theta}(s_{i},m_{i})/\epsilon)}{\sum_{m^{\prime}\in C_{K}(s_{i})}\exp(\rho_{\theta}(s_{i},m^{\prime})/\epsilon)},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(6)</td></tr></tbody>
</table>

where <code data-m>C_{K}(s_{i})\subset C(s_{i})</code> is a subset of <code data-m>K</code> negatives sampled from the candidate set. This loss is much more informative than its <span data-e style="font-style:italic">in-batch</span> counterpart, and in particular it is a valid convex surrogate of the top-1 error as formalized in Proposition <a href="#A1.SS2">A.3</a>. The only limitation of (<a href="#S3.E6">6</a>) is its computational costs as it requires <code data-m>K\times B</code> similarity evaluations <code data-m>\rho_{\theta}(s_{i},m^{\prime})</code> with limited reuse of molecule embeddings across spectra. Critically, the pre-computation of embeddings, make the use of this loss tractable and even surprisingly fast, with less than 2minutes/epochs on MassSpecGym as reported in Table <a href="#A3.T10">10</a>.

<a id="S3.SS0.SSS0.Px3"></a>

#### Late score fusion.

The lightweight recipe described above makes it inexpensive to train several alignment models by varying the spectral and molecular frozen representations, yielding a model zoo (Figure <a href="#S1.F1">1</a>b). We hypothesize that models based on different representations yields uncorrelated errors (this is verified experimentally, see Figure <a href="#S5.F3">3</a>c), which naturally calls for a model aggregation strategy.

Following earlier work on molecular identification &#91;<a href="#bib.bib62">55</a>, <a href="#bib.bib63">54</a>, <a href="#bib.bib3">8</a>, <a href="#bib.bib33">40</a>&#93;, we combine <code data-m>L</code> fixed scores through a convex combination:

<a id="S3.E7"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\rho_{\boldsymbol{\alpha}}(s,m)=\sum_{\ell=1}^{L}\alpha_{\ell}\rho_{\ell}(s,m),\qquad\boldsymbol{\alpha}^{\star}\in\argmax_{\boldsymbol{\alpha}\in\Delta^{L-1}}\ \mathrm{R@1}_{\mathrm{val}}(\boldsymbol{\alpha}).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(7)</td></tr></tbody>
</table>

where <code data-m>\mathrm{R@1}_{\mathrm{val}}</code> is the top-1 accuracy on the held-out validation split and <code data-m>\Delta^{L-1}</code> is the simplex. This is a non-convex problem in <code data-m>L</code> weights which we approximate using a smooth surrogate and validation-based temperature selection. The procedure is detailed in Appendix <a href="#A2.SS2">B.2</a> and Algorithm <a href="#A2.SS2.SSS0.Px2">B.2</a>.

Fusion also accommodates one-dimensional chemical information. Let <code data-m>\widehat{M}(s)</code> be the neutral mass estimated from the precursor <code data-m>m/z</code>, accounting for charge and adduct, and <code data-m>M(m)</code> the candidate’s monoisotopic mass. We define

<a id="S3.E8"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>e_{\mathrm{ppm}}(s,m)=10^{6}\frac{\widehat{M}(s)-M(m)}{M(m)},\qquad\rho_{\sigma}^{\mathrm{mass}}(s,m)=\exp\!\left[-\frac{e_{\mathrm{ppm}}(s,m)^{2}}{2\sigma^{2}}\right].</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(8)</td></tr></tbody>
</table>

Ultimately, the proposed model,
<code data-m>\overline{\mbox{MSAlign}}</code>, combines <code data-m>L=7</code> scores: four alignment scores from pairing binned spectra or DreaMS with Morgan fingerprints or MolDeBERTa, and three mass scores with bandwidths <code data-m>\sigma\in\{0.01,0.1,1\}</code> ppm. Table <a href="#S5.T6">6</a> isolates the gains from alignment-score fusion and the additional mass scores, while Table <a href="#S5.T3">3</a> compares the resulting model with competing methods.

<span data-e style="font-weight:bold">MSAlign</span> refers to the raw model achieved by aligning DreaMS and MolDeBERTa representations (no score fusion), it is the strongest individual components of <code data-m>\overline{\mbox{MSAlign}}</code> (Table <a href="#S5.T6">6</a>).

<a id="S4"></a>

## 4 Assessing the challenges of data splitting in metabolite

Before moving to the experimental evaluation of MSAlign, we first discuss a critical aspect of the experimental protocol: the choice of data splitting strategy.

<a id="S4.F2"></a>



Figure 2: t-SNE visualization of the MassSpecGym MCES splits.

<a id="S4.SS0.SSS0.Px1"></a>

#### Challenge.

Data splitting is a non-trivial aspect of MS/MS benchmarking. The same molecule can appear in multiple spectra acquired under different experimental conditions, making naive random splits prone to <span data-e style="font-weight:bold">data leakage</span>. To mitigate this issue, existing benchmarks typically enforce some degree of molecular dissimilarity across folds. However, increasingly stringent splitting criteria can induce substantial <span data-e style="font-weight:bold">distribution shifts</span> between training and test sets &#91;<a href="#bib.bib49">47</a>&#93;, which may not reflect practical deployment settings and may require dedicated domain adaptation techniques &#91;<a href="#bib.bib43">24</a>&#93;.

A wide range of splitting strategies have therefore been proposed, differing primarily in how strongly they separate molecules across folds. For instance, the MassSpecGym MCES split requires molecules from different folds to have an edit distance of at least <code data-m>10</code> &#91;<a href="#bib.bib24">10</a>&#93;, whereas NPLIB1 only requires the corresponding structures to be distinct (InChIKey split). We refer to Appendix <a href="#A4">D</a> for a detailed presentation of alternative criterions.

Yet, to the best of our knowledge, there is no principled way to compare these strategies or quantify the distribution shift they induce. This makes it difficult to assess the trade-off between preventing data leakage and preserving a realistic train–test distribution. To address this issue, we introduce a quantitative metric that measures the degree of distribution shift induced by a given splitting strategy.

<a id="S4.SS0.SSS0.Px2"></a>

#### Quantitative measure.

We propose to compute the Sliced Wasserstein distance &#91;<a href="#bib.bib60">6</a>&#93; between the training and test distributions. This requires encoding each sample <code data-m>x=(s,m)</code> as a vector

<a id="S4.E9"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>F(x)=\operatorname{concat}\left(\frac{\operatorname{encode}_{s}(s)}{\|\operatorname{encode}_{s}(s)\|_{2}},\frac{\operatorname{encode}_{m}(m)}{\|\operatorname{encode}_{m}(m)\|_{2}}\right)\in\mathbb{R}^{d_{s}+d_{m}},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(9)</td></tr></tbody>
</table>

and we report the results both for foundation-model embeddings (<code data-m>\operatorname{encode}_{s}=\mathrm{DreaMS}</code> and <code data-m>\operatorname{encode}_{m}=\mathrm{MolDeBERTa}</code>) and for simple vectorization baselines i.e. a fingerprint (<code data-m>\operatorname{encode}_{m}=\mathrm{Morgan}</code>) for molecules and a binned spectrum (<code data-m>\operatorname{encode}_{s}=\mathrm{Binned}</code>) for spectra.

Finally, to make the metric more interpretable, we normalize it by the value obtained with a random split. Formally, let <code data-m>\mathcal{D}_{\text{train}}</code> and <code data-m>\mathcal{D}_{\text{test}}</code> denote the training and test sets to evaluate, and let <code data-m>(\mathcal{D}_{1},\mathcal{D}_{2})</code> be a random split such that <code data-m>\mathcal{D}=\mathcal{D}_{1}\cup\mathcal{D}_{2}=\mathcal{D}_{\text{train}}\cup\mathcal{D}_{\text{test}}</code>. We define the normalized sliced Wasserstein distance by

<a id="S4.E10"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{Shift}(\mathcal{D}_{\text{train}},\mathcal{D}_{\text{test}})=\frac{\mathrm{SWD}(\mathcal{D}_{\text{train}},\mathcal{D}_{\text{test}})}{\mathbb{E}_{(\mathcal{D}_{1},\mathcal{D}_{2})}[\mathrm{SWD}(\mathcal{D}_{1},\mathcal{D}_{2})]}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(10)</td></tr></tbody>
</table>

where <code data-m>\mathrm{SWD}</code> is the Sliced Wasserstein distance between the empirical distributions of the two sets. We use the implementation from the POT library &#91;<a href="#bib.bib61">25</a>&#93; with 100 random projections.

<a id="S4.T2"></a>

<span class="ltx_transformed_inner" style="transform:translate(-110.5pt,15.3pt) scale(0.584236443839036,0.584236443839036)">
<a id="S4.T2.3.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td colspan="6" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Data Splitting Criterion</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="font-weight:bold">Encoders</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Random</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">InChIKey</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Formula</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Murcko Scaffold</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">MCES</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Murcko Histogram</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\mathrm{Binned}-\mathrm{Morgan}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>1.00\pm 0.03</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>4.71\pm 0.17</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>5.19\pm 0.35</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>9.24\pm 1.02</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>9.10\pm 0.33</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>15.22\pm 4.83</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\mathrm{DreaMS}-\mathrm{Morgan}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>1.00\pm 0.03</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>4.99\pm 0.20</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>5.71\pm 0.35</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>9.76\pm 1.26</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>11.95\pm 0.53</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>17.66\pm 5.64</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>\mathrm{Binned}-\mathrm{MolDeBERTa}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>1.00\pm 0.02</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>4.00\pm 0.42</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>4.65\pm 0.27</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>7.01\pm 0.71</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>12.41\pm 0.86</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>15.12\pm 4.32</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\mathrm{DreaMS}-\mathrm{MolDeBERTa}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>1.00\pm 0.04</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>4.44\pm 0.28</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>4.98\pm 0.44</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>8.51\pm 0.57</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>15.89\pm 0.75</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>18.42\pm 5.62</code></td></tr>
</table>

</span>

Table 2: Normalized Sliced Wasserstein shift between the training and test sets for the different data-splitting strategies. We report average and standard deviation over five splits, except for MCES which has two splits.

<a id="S4.SS0.SSS0.Px3"></a>

#### Analysis on MassSpecGym.

In Table <a href="#S4.T2">2</a>, we report the proposed metric on MassSpecGym across the different splitting strategies and encoders <code data-m>\operatorname{encode}_{m}</code>, <code data-m>\operatorname{encode}_{s}</code>. We observe that the overall ranking is robust to the choice of encoders. MCES and Murcko splits are consistently the splits that induce the largest shifts. We illustrate this in Figure <a href="#S4.F2">2</a> by plotting a 2D visualization of the joint latent space (<a href="#S4.E9">9</a>) for the MCES split: we observe that the test set forms a distinct cluster far from the training data.

Hence, those splits are particularly challenging, and can be used to measure the out-of-distribution generalization capabilities of a model, this may be relevant for specific applications such as de novo drug discovery. However, such a strong shift may not reflect practical deployment in retrieval settings, where test molecules are likely to share some similarity with those in the training set. We encourage future works to address these challenging splits with dedicated domain adaptation techniques.

Overall, the Formula and 2D InChIKey splits provide a more balanced trade-off, with Shift values around 4-5. Of the two, we recommend Formula-split as it is strictly more challenging (two molecules with the same InChiKey necessarily have the same formula), and we adopt it for all subsequent experiments. For completeness, MassSpecGym’s harder original MCES split is also evaluated.

<a id="S5"></a>

## 5 Experimental Results

In this section, we first present the experimental setting <a href="#S5.SS1">5.1</a>, then we report the retrieval performances of MSAlign and <code data-m>\overline{\mbox{MSAlign}}</code>compared to a range of baselines <a href="#S5.SS2">5.2</a>. Finally, we validate step by step the key design choices of our method <a href="#S5.SS3">5.3</a>.

<a id="S5.SS1"></a>

### 5.1 Experimental Setting

<a id="S5.SS1.SSS0.Px1"></a>

#### Supervised Datasets

We consider two open-source benchmarks.
<span data-e style="font-weight:bold">MassSpecGym</span> &#91;<a href="#bib.bib24">10</a>&#93; provides 231,104 carefully curated and
standardized pairs, and is rapidly becoming the community standard for benchmarking.
<span data-e style="font-weight:bold">Spectraverse</span> &#91;<a href="#bib.bib25">27</a>&#93; is the larger (488,797 pairs) and
provides broader coverage of adducts and ionization modes, with more 50% of spectra
corresponding to non-&#91;M+H&#93;<sup>+</sup> adducts.
Note that pair counts overestimate chemical diversity as molecules frequently appear
under multiple ionization conditions; Table <a href="#A2.T7">7</a> reports unique
molecule counts along with pair counts for all datasets.

<a id="S5.SS1.SSS0.Px2"></a>

#### Candidates Sets.

Following the standardized protocol of MassSpecGym &#91;<a href="#bib.bib24">10</a>&#93;, candidate
molecules are retrieved from PubChem &#91;<a href="#bib.bib27">34</a>&#93; (118M compounds) by
selecting structures whose molecular mass matches the target molecule within a 10  ppm tolerance, prioritizing compounds sampled from databases of decreasing metabolite relevance (see Algorithm 1
of &#91;<a href="#bib.bib24">10</a>&#93; for details).
We keep <code data-m>K=256</code> candidates per spectrum; as illustrated in Figure <a href="#S5.F3">3</a>, these
candidates are typically structurally close to the target, making retrieval
challenging even at this moderate pool size.

<a id="S5.SS1.SSS0.Px3"></a>

#### Data Splitting and seeds.

Following the discussion in Section <a href="#S4">4</a>, we split the dataset using the chemical formula as a criterion, ensuring that molecules in the train/validation/test sets have distinct formulas, and report results averaged over three random seeds of the splitting algorithm. For completeness, we also report results on the official MassSpecGym MCES split. Since generating alternative MCES splits is computationally expensive, we instead average over its two variants obtained by swapping the validation and test sets, an important source of variability since the validation set is used for both calibration and checkpoint selection by MSAlign and baselines.

<a id="S5.SS1.SSS0.Px4"></a>

#### Baselines.

We propose a comprehensive list
of recent baselines: <span data-e style="font-weight:bold">
DeepSets</span> is a fingerprint prediction baseline introduced in MassSpecGym
&#91;<a href="#bib.bib24">10</a>&#93;. To maximize the performances, we use the Fourier Features variants and increase the number of
epochs to 50 which significantly improves this baseline compared to default settings.
<span data-e style="font-weight:bold">MIST</span> &#91;<a href="#bib.bib32">26</a>&#93; is more complex model that pretrains with
fingerprint prediction, finetunes with contrastive learning, and augments the
data with a forward model for spectra simulation. <span data-e style="font-weight:bold">JESTR</span> &#91;<a href="#bib.bib22">33</a>&#93; is a
simple contrastive model that pretrains with batch InfoNCE (<a href="#S2.E4">4</a>)
and finetunes with the more computationally expensive candidates InfoNCE (<a href="#S3.E6">6</a>). <span data-e style="font-weight:bold">MVP</span> &#91;<a href="#bib.bib56">67</a>&#93; builds on JESTR by introducing a multi-view setting (fingerprint, graph, spectra and consensus spectra).
<span data-e style="font-weight:bold">FLARE</span> &#91;<a href="#bib.bib41">13</a>&#93; is a direct follow-up work that considers a stronger spectra
encoder leveraging peak annotation with subformulas and a more
interpretable, richer similarity.
<span data-e style="font-weight:bold">Emb-Cos</span> is the
strongest of the four models proposed in &#91;<a href="#bib.bib42">17</a>&#93;; similarly to
MSAlign, it uses candidates InfoNCE to learn a shared space for molecules and
mass spectra, but it does not use pretrained encoders or score fusion.

<a id="S5.T3"></a>

Table 3: Recall score across datasets and models. We report the standard deviation <span data-e style="font-weight:bold">over 3 random splitting</span> of the dataset. Methods reported on the right require an oracle to predict the target’s formula.

<span class="ltx_transformed_inner" style="transform:translate(-148.4pt,33.9pt) scale(0.537498702308084,0.537498702308084)">
<a id="S5.T3.6.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td colspan="5" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_tt&#x27;]">Without molecular formula</td>
<td colspan="4" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Requires target molecular formula</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="font-weight:bold">Dataset</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="font-weight:bold">Metric</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">DeepSet</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">JESTR</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Emb-Cos</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">MSAlign</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\overline{\mbox{MSAlign}}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">MIST</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">MVP</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">FLARE</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold"> 

<code data-m>\overline{\mbox{MSAlign}}</code>

(+Filter)
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">SpectraVerse</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">R@1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">2.0 <code data-m>\pm</code> 0.4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">5.4 <code data-m>\pm</code> 0.2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">26.6 <code data-m>\pm</code> 1.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">31.8 <code data-m>\pm</code> 2.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">41.3</span> <code data-m>\pm</code> 2.7</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">22.7 <code data-m>\pm</code> 1.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">9.6 <code data-m>\pm</code> 0.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">14.2 <code data-m>\pm</code> 1.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">44.4</span> <code data-m>\pm</code> 2.6</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">R@5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">8.4 <code data-m>\pm</code> 1.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">17.5 <code data-m>\pm</code> 1.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">49.5 <code data-m>\pm</code> 1.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">58.2 <code data-m>\pm</code> 1.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><span data-e style="font-weight:bold">68.3</span> <code data-m>\pm</code> 1.7</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">41.5 <code data-m>\pm</code> 0.8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">25.9 <code data-m>\pm</code> 1.8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">34.7 <code data-m>\pm</code> 2.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">71.4</span> <code data-m>\pm</code> 1.5</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">R@20</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">22.9 <code data-m>\pm</code> 0.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">39.4 <code data-m>\pm</code> 2.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">71.0 <code data-m>\pm</code> 1.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">78.3 <code data-m>\pm</code> 1.7</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><span data-e style="font-weight:bold">85.4</span> <code data-m>\pm</code> 0.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">64.1 <code data-m>\pm</code> 0.5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">48.3 <code data-m>\pm</code> 0.7</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">60.3 <code data-m>\pm</code> 2.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">87.5</span> <code data-m>\pm</code> 0.9</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"> 

MassSpecGym

(Formula Split)
</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">R@1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">4.7 <code data-m>\pm</code> 0.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">13.9 <code data-m>\pm</code> 0.5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">42.7 <code data-m>\pm</code> 3.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">47.5 <code data-m>\pm</code> 3.4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">58.2</span> <code data-m>\pm</code> 3.4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">41.4 <code data-m>\pm</code> 1.7</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">23.3 <code data-m>\pm</code> 3.4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">32.8 <code data-m>\pm</code> 2.5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">60.4</span> <code data-m>\pm</code> 3.7</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">R@5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">13.0 <code data-m>\pm</code> 1.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">32.5 <code data-m>\pm</code> 0.8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">65.2 <code data-m>\pm</code> 2.8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">71.3 <code data-m>\pm</code> 2.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><span data-e style="font-weight:bold">80.7</span> <code data-m>\pm</code> 3.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">60.8 <code data-m>\pm</code> 0.7</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">47.3 <code data-m>\pm</code> 2.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">61.8 <code data-m>\pm</code> 2.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">82.1</span> <code data-m>\pm</code> 3.3</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">R@20</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">27.5 <code data-m>\pm</code> 2.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">57.0 <code data-m>\pm</code> 0.7</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">80.4 <code data-m>\pm</code> 1.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">87.0 <code data-m>\pm</code> 1.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><span data-e style="font-weight:bold">92.8</span> <code data-m>\pm</code> 1.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">76.2 <code data-m>\pm</code> 0.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">71.8 <code data-m>\pm</code> 0.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">82.3 <code data-m>\pm</code> 1.5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">93.6</span> <code data-m>\pm</code> 1.1</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"> 

MassSpecGym

(MCES Split)
</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">R@1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">1.9 <code data-m>\pm</code> 0.5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">7.9 <code data-m>\pm</code> 1.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">12.6 <code data-m>\pm</code> 0.2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">19.0 <code data-m>\pm</code> 3.2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">30.8</span> <code data-m>\pm</code> 2.5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">16.4 <code data-m>\pm</code> 0.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">25.6 <code data-m>\pm</code> 0.8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">28.4 <code data-m>\pm</code> 2.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">37.7</span> <code data-m>\pm</code> 1.3</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">R@5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">8.4 <code data-m>\pm</code> 0.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">22.3 <code data-m>\pm</code> 1.4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">29.9 <code data-m>\pm</code> 0.2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">41.2 <code data-m>\pm</code> 2.5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><span data-e style="font-weight:bold">59.3</span> <code data-m>\pm</code> 0.7</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">35.8 <code data-m>\pm</code> 0.7</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">55.3 <code data-m>\pm</code> 0.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">60.2 <code data-m>\pm</code> 1.4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">67.2</span> <code data-m>\pm</code> 1.0</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">R@20</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">21.8 <code data-m>\pm</code> 1.4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">44.8 <code data-m>\pm</code> 1.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">51.6 <code data-m>\pm</code> 0.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">64.9 <code data-m>\pm</code> 0.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_r&#x27;]"><span data-e style="font-weight:bold">82.0</span> <code data-m>\pm</code> 0.8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">60.2 <code data-m>\pm</code> 2.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">79.9 <code data-m>\pm</code> 2.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">82.8 <code data-m>\pm</code> 2.8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">87.1</span> <code data-m>\pm</code> 2.3</td></tr>
</table>

</span>

<a id="S5.SS2"></a>

### 5.2 Retrieval Performances and comparison to competitors

The performances of the <span data-e style="font-weight:bold">MSAlign</span> and the baselines presented above, are collected in Table <a href="#S5.T3">3</a>.

<a id="S5.SS2.SSS0.Px1"></a>

#### Formula oracle.

We note that some baselines require the molecular formula of the target to be provided. This is a strong assumption as in practice it is unknown and must be estimated, which remains an active research problem &#91;<a href="#bib.bib9">30</a>, <a href="#bib.bib7">19</a>, <a href="#bib.bib17">64</a>&#93;. Consequently, we propose to explicitly distinguish the methods that make this assumption (right panel) from those that don’t (left panel). For fair comparison, we propose a simple variant of our method (<code data-m>\overline{\mbox{MSAlign}}</code><span data-e style="font-weight:bold"> + Filter</span>) that leverage this oracle by filtering the candidates to keep only those matching the ground-truth formula.

<a id="S5.SS2.SSS0.Px2"></a>

#### Results.

Overall, we observe that <span data-e style="font-weight:bold">MSAlign</span> and its variants achieves strikingly strong results across settings.
Standalone <span data-e style="font-weight:bold">MSAlign</span> already provides a strong and computationally efficient baseline: it achieves the best mean recall on <span data-e style="font-weight:bold">Spectraverse</span> and <span data-e style="font-weight:bold">MassSpecGym</span> formula splits and outperforms all formula agnostic methods on <span data-e style="font-weight:bold">MassSpecGym</span> MCES split, while also being the fastest method to train (Table <a href="#A3.T10">10</a>). Each proposed extension further improves retrieval performance. Score fusion increases R@1 by <code data-m>9.5</code>, <code data-m>10.7</code>, and <code data-m>11.8</code> percentage points on SpectraVerse, MassSpecGym Formula, and MassSpecGym MCES, respectively. When the ground-truth molecular formula is additionally provided, formula filtering yields another gain of <code data-m>3.1</code>, <code data-m>2.2</code>, and <code data-m>6.9</code> percentage points. Consequently, the complete oracle variant, <code data-m>\overline{\mbox{MSAlign}}</code><span data-e style="font-weight:bold"> + Filter</span>, establishes a substantial performance gap over the strongest competing method in each setting, outperforming the second best method by <code data-m>17.8</code>, <code data-m>17.7</code> and <code data-m>9.3</code> percent, respectively. Finally, we note some discrepancies with previously reported results: JESTR performs below its original report, which echoes issues discussed in public implementations<a id="footnote1"></a><sup>1</sup><sup>1</sup>
1
<a href="https://github.com/HassounLab/JESTR1/issues/5">https://github.com/HassounLab/JESTR1/issues/5</a>. We observe a similar trend for FLARE, potentially due to shared implementation components.

<a id="S5.SS3"></a>

### 5.3 Ablation studies and interpretation of the results

<a id="S5.T4"></a>

Table 4: MassSpecGym performance (Formula split) across encoder pairs. The upper grid compares foundational and classical representations; the lower grid compares molecular foundation models.

<a id="S5.T4.5"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td colspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Encoders</span></td>
<td colspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Spectra (dim)</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Molecules (dim)</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">R@1</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">R@5</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">R@20</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Binned (10050)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Fingerprint (4096)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">34.3 <code data-m>\pm</code> 1.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">56.2 <code data-m>\pm</code> 2.4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">71.8 <code data-m>\pm</code> 1.3</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">DreaMS (1024)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Fingerprint (4096)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">38.6 <code data-m>\pm</code> 2.8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">60.4 <code data-m>\pm</code> 2.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">77.6 <code data-m>\pm</code> 0.8</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Binned (10050)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">MolDeBERTa (768)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">44.5 <code data-m>\pm</code> 5.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">68.5 <code data-m>\pm</code> 3.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">84.9 <code data-m>\pm</code> 0.7</td></tr>
<tr style="--ltx-bg-color:#EBF8F2;" class="[&#x27;ltx_tr&#x27;]"><span data-e style="background-color:#EBF8F2">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="background-color:#EBF8F2">DreaMS (1024)</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="background-color:#EBF8F2">MolDeBERTa (768)</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="background-color:#EBF8F2;font-weight:bold">47.5 <code data-m>\pm</code> 3.4</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="background-color:#EBF8F2">71.3</span><span data-e style="background-color:#EBF8F2"> <code data-m>\pm</code> 2.6</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="background-color:#EBF8F2">87.0</span><span data-e style="background-color:#EBF8F2"> <code data-m>\pm</code> 1.1</span></td></span></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">DreaMS (1024)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">ChemBERTa-13M (768)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">46.9 <code data-m>\pm</code> 3.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">71.6 <code data-m>\pm</code> 1.7</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">87.8 <code data-m>\pm</code> 1.6</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">DreaMS (1024)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">IBM MoLFormer (768)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">46.5 <code data-m>\pm</code> 5.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">69.1 <code data-m>\pm</code> 3.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">85.6 <code data-m>\pm</code> 0.9</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">DreaMS (1024)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">GROVER (3200)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">42.2 <code data-m>\pm</code> 5.0</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">67.4 <code data-m>\pm</code> 2.6</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">84.9 <code data-m>\pm</code> 0.7</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">DreaMS (1024)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">MHG-GED (1024)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">47.0 <code data-m>\pm</code> 5.2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">70.3 <code data-m>\pm</code> 2.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">85.9 <code data-m>\pm</code> 1.8</td></tr>
</table>

<a id="S5.SS3.SSS0.Px1"></a>

#### Encoders.

In Section <a href="#S3">3</a>, we introduced the alignment of precomputed representations as a general recipe for molecular retrieval. MSAlign instantiates this approach by aligning DreaMS and MolDeBERTa representations. We now assess this default choice against a broad range of alternative encoders. On the molecular side, we consider representations ranging from classical Morgan fingerprints &#91;<a href="#bib.bib64">59</a>&#93; to SMILES-based &#91;<a href="#bib.bib28">1</a>, <a href="#bib.bib65">15</a>, <a href="#bib.bib66">52</a>&#93; and graph-based foundation models &#91;<a href="#bib.bib44">50</a>, <a href="#bib.bib58">36</a>&#93;. For spectra, we compare DreaMS &#91;<a href="#bib.bib26">11</a>&#93; with a classical histogram representation using bins of width <code data-m>0.1</code>Da &#91;<a href="#bib.bib22">33</a>&#93;.

Results on MassSpecGym are reported in Table <a href="#S5.T4">4</a>. We observe that foundation models consistently outperform classical vectorization techniques: replacing spectral histograms with DreaMS improves performance by <code data-m>+4.3\%</code>, replacing Morgan fingerprints with MolDeBERTa by <code data-m>+10.2\%</code>, and combining both foundation models yields <code data-m>+13.2\%</code>. In contrast, the choice among molecular foundation models has a comparatively limited impact: the different models perform similarly overall, with MolDeBERTa consistently achieving the best or second-best results in R@k scores.

<a id="S5.SS3.SSS0.Px2"></a>

#### Training loss.

MSAlign is trained with the candidate-based InfoNCE loss (<a href="#S3.E6">6</a>), we compare this approach against batch InfoNCE (<a href="#S2.E4">4</a>) and regression losses, <code data-m>\mathcal{L}_{\mathrm{reg}}(\theta)=-\frac{1}{N}\sum_{i=1}^{N}\rho_{\theta}(s_{i},m_{i})</code>.
For regression, we consider both spectrum prediction, <code data-m>\rho_{\theta}(s,m)=\operatorname{sim}(E_{ms}(s),h_{\theta}(m))</code>, and molecule prediction, <code data-m>\rho_{\theta}(s,m)=\operatorname{sim}(g_{\theta}(s),E_{mol}(m))</code>. As shown in Table <a href="#S5.T6">6</a>, candidate-based InfoNCE substantially outperforms all alternatives. We attribute this gap to three observations:

<ul>
<li>•

<span data-e style="font-weight:bold">Regression</span> (mol <code data-m>\to</code> ms): under-performs because this mapping is inherently one-to-many: in MassSpecGym, each molecule is associated with <code data-m>19</code> spectra on average.

</li>

<li>•

<span data-e style="font-weight:bold">Regression</span> (ms <code data-m>\to</code> mol): is also challenging as candidates are tightly clustered in molecular space (Figure <a href="#S5.F3">3</a>a), such that even small regression errors can substantially degrade retrieval accuracy.

</li>

<li>•

<span data-e style="font-weight:bold">In-batch InfoNCE</span> trades informative candidate negatives for cheaper training. Figure <a href="#S5.F3">3</a>b shows that this trade-off is unfavorable: candidate-based InfoNCE consistently outperforms its in-batch counterpart across batch sizes <code data-m>B</code> and numbers of negatives <code data-m>K</code>.

</li>

</ul>

<a id="S5.T6"></a>

<a id="S5.T6.fig1"></a>

Table 5: Training loss comparison on MassSpecGym Formula split (Average over 3 seeds).

<span class="ltx_transformed_inner" style="transform:translate(-27.2pt,7.1pt) scale(0.806654957770895,0.806654957770895)">
<a id="S5.T6.fig1.5.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Training Loss</span></td>
<td colspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">R@1</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">R@5</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">R@20</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Regression (mol <code data-m>\rightarrow</code> ms)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">22.8 <code data-m>\pm</code> 2.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">42.0 <code data-m>\pm</code> 1.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">60.3 <code data-m>\pm</code> 0.6</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Regression (ms <code data-m>\rightarrow</code> mol)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">16.7 <code data-m>\pm</code> 1.9</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">32.3 <code data-m>\pm</code> 2.4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">49.6 <code data-m>\pm</code> 2.4</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Contrastive (in-batch)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">19.5 <code data-m>\pm</code> 2.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">42.6 <code data-m>\pm</code> 1.8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">67.7 <code data-m>\pm</code> 2.8</td></tr>
<tr style="--ltx-bg-color:#EBF8F2;" class="[&#x27;ltx_tr&#x27;]"><span data-e style="background-color:#EBF8F2">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="background-color:#EBF8F2">Contrastive (candidate-based)</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="background-color:#EBF8F2;font-weight:bold">47.5 <code data-m>\pm</code> 3.4</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="background-color:#EBF8F2;font-weight:bold">71.3 <code data-m>\pm</code> 2.6</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="background-color:#EBF8F2;font-weight:bold">87.0 <code data-m>\pm</code> 1.1</span></td></span></tr>
</table>

</span>

<a id="S5.T6.fig2"></a>

Table 6: Scorer ablation on MassSpecGym Formula split (Average over 3 seeds).

<span class="ltx_transformed_inner" style="transform:translate(-18.3pt,5.8pt) scale(0.843311850419774,0.843311850419774)">
<a id="S5.T6.fig2.5.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="2" style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Model</span></td>
<td colspan="3" style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">R@1</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">R@5</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">R@20</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">MSAlign</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">47.5</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">71.3</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">87.0</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">+ 3 Modalities</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">54.4<sup><span data-e style="font-style:italic">+6.9</span></sup></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">75.8<sup><span data-e style="font-style:italic">+4.5</span></sup></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">89.9<sup><span data-e style="font-style:italic">+2.9</span></sup></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">+ Mass <code data-m>\sigma\in\{0.01,0.1,1\}</code></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">51.3<sup><span data-e style="font-style:italic">+3.8</span></sup></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">76.7<sup><span data-e style="font-style:italic">+5.4</span></sup></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">91.0<sup><span data-e style="font-style:italic">+4.0</span></sup></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">+ Both (<code data-m>\overline{\mbox{MSAlign}}</code>)</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">58.2<sup><span data-e style="font-style:italic">+10.7</span></sup></span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">80.7<sup><span data-e style="font-style:italic">+9.4</span></sup></span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">92.8<sup><span data-e style="font-style:italic">+5.8</span></sup></span></td></tr>
</table>

</span>

<a id="S5.F3"></a>



Figure 3: <span data-e style="font-weight:bold">a) distribution of pairwise cosine distance between pairs of candidates <code data-m>(m^{\prime},m^{\prime\prime})\in C(s)</code>. Candidates are very close in MolDeBERTa space (<code data-m>E[d(m^{\prime},m^{\prime\prime})]=0.09</code>) and thus hard to distinguish. On the contrary, MSAlign shared disentangle the candidates which facilitates retrieval (<code data-m>E[d(m^{\prime},m^{\prime\prime})]=0.67</code>). b) Performances of in-batch and candidate InfoNCE when scaling the number of negatives i.e. the batchsize <code data-m>B</code> for in-batch and the hyperparameter <code data-m>K</code> for candidate InfoNCE. In the second case batchsize is fixed to <code data-m>B=128</code>. c) Pairwise Jaccard index between the sets of candidates incorrectly ranked above the target by each scorer.</span>

<a id="S5.SS3.SSS0.Px3"></a>

#### Late score fusion.

In Section <a href="#S3">3</a>, we introduced
late score fusion as a simple yet effective approach to model aggregation and
defined <code data-m>\overline{\mbox{MSAlign}}</code> as the fusion of <code data-m>7</code> complementary scorers: four
alignment models (including MSAlign) and several one-dimensional heuristics
based on the estimated mass of the target molecule. As shown in
Table <a href="#S5.T3">3</a>, score fusion consistently improves R@1 by
approximately <code data-m>10</code>% over MSAlign, making <code data-m>\overline{\mbox{MSAlign}}</code> the best-performing
method by a substantial margin. Importantly, this gain is not only due to
combining several equally strong models: Table <a href="#S5.T6">6</a> shows that
MSAlign is itself the strongest individual scorer while the mass scorer are weak
on their own.

The ablation in Table <a href="#S5.T6">6</a> further reveals a striking near-additivity of the gains: the alternative alignment models improve R@1 by <code data-m>+6.9</code>%, the mass-based scorers by <code data-m>+3.8</code>%, and combining both yields <code data-m>+10.7</code>%. To understand this complementarity, we analyze whether the different scorers make the same errors. For a scorer <code data-m>\rho</code>, query spectrum <code data-m>s\in\mathcal{S}</code>, and target molecule <code data-m>m\in\mathcal{M}</code>, define the set of candidates incorrectly ranked above the target as <code data-m>C_{\rho}(s,m)=\left\{m^{\prime}\in C(s)\;\middle|\;\rho(s,m^{\prime})&gt;\rho(s,m)\right\}</code>. For each pair of scorers <code data-m>(\rho,\rho^{\prime})</code>, we then compute the average Jaccard overlap between these sets,

<a id="S5.Ex1"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>J(\rho,\rho^{\prime})=\frac{1}{N}\sum_{i=1}^{N}\frac{\left|C_{\rho}(s_{i},m_{i})\cap C_{\rho^{\prime}}(s_{i},m_{i})\right|}{\left|C_{\rho}(s_{i},m_{i})\cup C_{\rho^{\prime}}(s_{i},m_{i})\right|},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

where the terms with zero denominator are discarded from the average.

Results are reported in Figure <a href="#S5.F3">3</a>c. Overall, the pairwise overlaps are small, particularly between alignment- and mass-based scorers. For instance, the overlap between MSAlign (DreaMS–MolDeBERTa) and the mass scorer with <code data-m>\sigma=1</code> is smaller than <code data-m>5</code>% . This confirms that the different scorers make largely complementary errors, providing a natural explanation for the effectiveness and near-additivity of late score fusion. Note that the Jaccard index can be somewhat misleading and we report a more detailed metric in Figure <a href="#A3.F7">7</a>.

<a id="S5.F4"></a>





Figure 4: Using LIME to quantify peak importance. (Left) We illustrate the output of LIME by highlighting the two most important peaks of a spectra from MassSpecGym. (Right) We report the fraction samples (MassSpecGym test set) such that <code data-m>K</code> peaks are sufficient to explain MSAlign output.

<a id="S5.SS4"></a>

### 5.4 Interpretability of peak importance with LIME

MSAlign is a deep learning model with no built-in interpretability features which can be a limitation for practitioners. In this section, we demonstrate that this limitation can be mitigated by adapting <span data-e style="font-weight:bold">LIME</span>, a celebrated general purpose interpretability technique &#91;<a href="#bib.bib67">48</a>&#93;, to our setting.

<a id="S5.SS4.SSS0.Px1"></a>

#### Adapating LIME to molecular retrieval.

LIME estimates individual feature contribution by fitting a linear regression under a user-defined distribution of feature perturbations. This approach can be smoothly adapted to molecular retrieval. Formally,
consider a sample <code data-m>(s,m)\in\mathcal{S}\times\mathcal{M}</code> where the spectra is composed of <code data-m>n</code> peaks: <code data-m>s=(p_{1},\ldots,p_{n})</code>. We propose to explain the contribution of each peak to the scalar prediction margin

<a id="S5.E11"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>f(s)=\rho(s,m)-\max_{c\in\mathcal{C}\setminus\{m\}}\rho(s,c).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(11)</td></tr></tbody>
</table>

To this end, we perturb the input spectra <code data-m>s</code> by randomly dropping some peaks: for any <code data-m>z\in\{0,1\}^{n}</code>, we denote <code data-m>s_{z}</code> the spectra such that <code data-m>z_{i}=1</code> if and only if peak <code data-m>p_{i}</code> is dropped.
Then, following the general LIME strategy, we fit a linear regression to approximate <code data-m>f(s)</code> locally and the linear coefficient define the importance <code data-m>r_{i}</code> of peak <code data-m>i</code>:

<a id="S5.Ex2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>f(s_{z})\approx\beta_{0}+\sum_{i=1}^{n}\beta_{i}z_{i},\quad r_{i}=\frac{|\beta_{i}|}{\sum_{j=1}^{n}|\beta_{j}|}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

In practice, <code data-m>z</code> is sampled from a Bernoulli distribution with parameter <code data-m>q=0.1</code> for each peak and the linear regression is fit using <code data-m>n=1024</code> samples.

<a id="S5.SS4.SSS0.Px2"></a>

#### Number of peaks contributing to MSAlign output.

To illustrate the interest of this method, we propose to quantify how many peaks are needed to support MSAlign prediction. To this end, we define <code data-m>r_{K}^{\mathrm{tot}}=\sum_{i=1}^{K}r_{i}</code>, the total importance of the <code data-m>K</code> most important peaks (assuming <code data-m>r_{1}&gt;...&gt;r_{n}</code>). For different values of <code data-m>K</code>, we compute the fraction on spectra in MassSpecGym test set such that <code data-m>r_{K}^{\mathrm{tot}}&gt;0.95</code>% i.e. the fraction of samples such that <code data-m>K</code> peaks are sufficent to explain most of MSAlign prediction. The results are reported in Figure <a href="#S5.F4">4</a> (Right). Overall, we observe that MSAlign decision are based on at most <code data-m>K=60</code> peaks and require less that <code data-m>K\leq 10</code> for about half of the samples.

<a id="S6"></a>

## 6 Conclusion

We addressed molecule retrieval from mass spectra and unify recent approaches within a single scoring framework. Inspired by vision–language alignment, we introduced MSAlign, a model that aligns pretrained spectrum and molecule foundation models within a shared space using candidate-based InfoNCE loss. Additionally, we presented a simple late score fusion strategy that significantly boosts the performances of the model. Finally, we contributed to the interpretability of the existing benchmarks by defining a practical metric to navigate the tradeoff between data leakage and distribution shift. A natural direction for future work is to attach a (possibly pre-trained) decoder to MSAlign shared space to tackle the challenging task of <span data-e style="font-style:italic">de novo</span> molecular identification. Pseudo-labeling with a forward model also appears as a key addition which should be explored in the future.

<a id="Sx1"></a>

## Acknowledgments and Disclosure of Funding

The study was funded by French National Research Agency (ANR) through the following projects: PEPR IA FOUNDRY (ANR-23-PEIA-0003), e-Lucid (ANR-25-TSIA-0002-01), MetaboHUB (ANR-11-INBS-0010) and through the
France 2030 program (ANR-23-IACL-0005) under the MacLeOD project (ANR-25-PEIA-0005).

It also received funding from the European Union’s Horizon Europe research and innovation programme under grant agreement 101120237 (ELIAS).

The first author received a PhD scholarship from Institut Polytechnique de Paris.
We thanks NeurIPS reviewers and AC for the fruitful rebuttal. Anonymous reviewer vvVF questions on mass filtering motivated the addition of mass based scorers and score fusion in general.

<a id="bib"></a>


## Appendix A Comparison of in-batch and candidate-based InfoNCE

<a id="A1.SS1"></a>

### A.1 In-batch InfoNCE is decorrelated from accuracy

In-batch InfoNCE (<a href="#S2.E4">4</a>) leverages the other samples in the batch as negatives. We argue that, in a molecular setting, this strategy yields weak negatives, i.e. negatives that are easy to distinguish from the target. Consequently, a weak scorer can achieve a low in-batch infoNCE while performing poorly on the retrieval accuracy.

Formally, for any score <code data-m>\rho:\mathcal{S}\times\mathcal{M}\mapsto\mathbb{R}_{+}</code> and batch of pairs <code data-m>\mathcal{B}=(s_{i},m_{i})_{i=1}^{B}</code>, we define the <span data-e style="font-style:italic">in-batch</span> InfoNCE as,

<a id="A1.E12"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{batch}}(\rho)\equiv-\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(\rho(s_{i},m_{i}))}{\sum_{j=1}^{B}\exp(\rho(s_{i},m_{j}))}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(12)</td></tr></tbody>
</table>

and the top-1 accuracy as,

<a id="A1.E13"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{R@1}(\rho)\equiv\frac{1}{B}\sum_{i=1}^{B}\mathbf{1}\!\left\{\argmax_{m^{\prime}\in C_{K}(s_{i})}\rho(s_{i},m^{\prime})=m_{i}\right\},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(13)</td></tr></tbody>
</table>

and we claim that (<a href="#A1.E12">12</a>) and (<a href="#A1.E13">13</a>) can become surprisingly decorrelated.

This can be illustrated by introducing a handcrafted score, defined solely from the masses of the target and candidate:

<a id="A1.E14"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\rho_{\lambda,\epsilon}(s,m)\equiv\lambda\ \mathbf{1}[\mathrm{abs}(|m^{\prime}|-|m_{s}|)&lt;\epsilon]</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(14)</td></tr></tbody>
</table>

where <code data-m>|m_{s}|</code> is the mass of target, which can be computed exactly if we assume access to the target’s formula as metadata of the spectra <code data-m>s</code> which is the case for FLARE &#91;<a href="#bib.bib41">13</a>&#93; for instance.

In practice, all candidates sets feature at least one candidate with the exact same mass, and thus the accuracy of this score is always zero,

<a id="A1.E15"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{R@1}(\rho_{\lambda,\epsilon})=0.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(15)</td></tr></tbody>
</table>

Despite this catastrophic performance (below a random guess), we can show both empirically and theoretically that the <span data-e style="font-style:italic">in-batch</span> InfoNCE of the same scorer can go to zero.

<a id="A1.SS1.SSS0.Px1"></a>

#### Empirical result.

Empirically, we set <code data-m>\epsilon(\lambda)=\frac{1}{\lambda}</code>, and report the expected loss

<a id="A1.E16"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}(\lambda)=E_{\mathcal{B}}[\mathcal{L}_{\text{batch}}(\rho_{\lambda,\epsilon(\lambda)})],</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(16)</td></tr></tbody>
</table>

on MassSpecGym and Spectraverse dataset at batchsize <code data-m>B=32</code> (Figure <a href="#A1.F5">5</a>). In both case, we see that simply increasing <code data-m>\lambda</code> decrease the in-batch InfoNCE loss by several order of magnitude, while the accuracy remains null.

<a id="A1.F5"></a>





Figure 5: Expected in-batch InfoNCE loss (<a href="#A1.E16">16</a>) for MassSpecGym (Left) and SpectraVerse (Right). In both cases, the trivial scorer can achieve a loss below <code data-m>10^{-2}</code> while achieving 0<code data-m>\%</code> top-1 accuracy.

<a id="A1.SS1.SSS0.Px2"></a>

#### Theoretical observation.

More generally, we can demonstrate that the trivial score <code data-m>\rho_{\lambda,\epsilon}</code> can always achieve low loss values and that this issue worsen when dataset size increase.

###### <span data-e style="font-weight:bold">Proposition 0</span><span data-e style="font-weight:bold"> </span>(Upper bound of the in-batch loss)<span data-e style="font-weight:bold">.</span>

<span data-e style="font-style:italic">Introduce the expected loss,</span>

<a id="A1.E17"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}(\lambda,\epsilon)=E_{\mathcal{B}}[\mathcal{L}_{\text{batch}}(\rho_{\lambda,\epsilon})],</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(17)</td></tr></tbody>
</table>

<span data-e style="font-style:italic">For any dataset we have,</span>

<a id="A1.E18"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}(\lambda,\epsilon)\leq\log\left(1+(B-1)(e^{-\lambda}(1-p_{\epsilon})+p_{\epsilon})\right)</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(18)</td></tr></tbody>
</table>

<span data-e style="font-style:italic">where <code data-m>p_{\epsilon}</code> is the probability for two random samples to have the same mass up to <code data-m>\epsilon</code>. In particular, if the molecules in the dataset can take <code data-m>N_{m}</code> different and equiprobable masses, we have</span>

<a id="A1.E19"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}(+\infty,0)\leq\log\left(1+\frac{B-1}{N_{m}-1}\right).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(19)</td></tr></tbody>
</table>

<span data-e style="font-style:italic">Thus, by construction, the loss goes to zero when <code data-m>N_{m}</code> increases.</span>

###### <span data-e style="font-style:italic">Proof.</span>

For a given batch we have,

<a id="A1.Ex3"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{batch}}(\rho_{\lambda,\epsilon})=\frac{1}{B}\sum_{i=1}^{N}\log\left(1+\sum_{j\neq i}\exp(\rho_{\lambda,\epsilon}(s_{i},m_{j})-\rho_{\lambda,\epsilon}(s_{i},m_{i}))\right)</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

Where <code data-m>\rho_{\lambda,\epsilon}(s_{i},m_{j})=\lambda\delta_{i,j}</code> for

<a id="A1.Ex4"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\delta_{i,j}=\mathbf{1}[\mathrm{abs}(|m_{i}|-|m_{j}|)&lt;\epsilon].</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

This rewrites as,

<a id="A1.EGx2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathcal{L}_{\text{batch}}(\rho_{\lambda,\epsilon})=\frac{1}{B}\sum_{i=1}^{N}\log\left(1+\sum_{j\neq i}\exp(-\lambda)\exp(\lambda\delta_{i,j})\right)</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

Applying Jensen inequality we have,

<a id="A1.EGx3"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle E_{\mathcal{B}}[\mathcal{L}_{\text{batch}}(\rho_{\lambda,\epsilon})]</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\leq\frac{1}{B}\sum_{i=1}^{N}\log\left(1+\sum_{j\neq i}\exp(-\lambda)E_{\mathcal{B}}[\exp(\lambda\delta_{i,j})]\right)</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_eqn_cell&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\leq\frac{1}{B}\sum_{i=1}^{N}\log\left(1+\sum_{j\neq i}(B-1)(p_{\epsilon}+e^{-\lambda}(1-p_{\epsilon})]\right)</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_eqn_cell&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\leq\log\left(1+\sum_{j\neq i}(B-1)(p_{\epsilon}+e^{-\lambda}(1-p_{\epsilon})]\right).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

In particular <code data-m>\mathcal{L}(+\infty,0)=\log(1+(B-1)p_{\epsilon})</code>. Finally, in the hypothesis of a dataset with <code data-m>N_{m}</code> equiprobable masses, we have <code data-m>p_{\epsilon}=\frac{1}{N_{m}-1}</code> which concludes the proof.
∎

Thus, increasing the number of unique molecular masses in the dataset is sufficient to guarantee that the in-batch InfoNCE loss of the trivial scorer goes to zero, even though the accuracy is still null.

We envision three options to prevent this behavior:

<ul>
<li>•

Option 1: increase the batchsize <code data-m>B</code>. This is the simplest approach to make in-batch InfoNCE more informative, and in was successfully applied in language–vision alignment &#91;<a href="#bib.bib20">66</a>, <a href="#bib.bib46">51</a>&#93;. We tested this approach (with limtied success) in the experimental section, see Figure <a href="#S5.F3">3</a><span data-e style="font-weight:bold">b</span>.

</li>

<li>•

Option 2: hard negative mining &#91;<a href="#bib.bib55">49</a>&#93;. This is the approach we implement, using the candidate set as a cheap source of hard negatives.

</li>

<li>•

Option 3: batch sampling can be modified such that molecules that are similar are more likely to be sampled in the same batch. This approach is left for future works.

</li>

</ul>

<a id="A1.SS2"></a>

### A.2 Candidate-based InfoNCE is a valid surrogate loss for accuracy

We first establish a scalar softmax bound, then apply it to the temperature-scaled candidate scores.

###### <span data-e style="font-weight:bold">Lemma 0</span><span data-e style="font-weight:bold">.</span>

<span data-e style="font-style:italic">For <code data-m>x^{+},x^{-}_{1},\ldots,x^{-}_{J}\in\mathbb{R}</code>, with <code data-m>J\geq 1</code>, define</span>

<a id="A1.EGx4"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\ell\big(x^{+},\{x^{-}_{k}\}_{k=1}^{J}\big)</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=-\log\frac{\exp(x^{+})}{\exp(x^{+})+\sum_{k=1}^{J}\exp(x^{-}_{k})},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\operatorname{err}\big(x^{+},\{x^{-}_{k}\}_{k=1}^{J}\big)</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\mathbf{1}\!\left\{\max_{1\leq k\leq J}x^{-}_{k}&gt;x^{+}\right\}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

<span data-e style="font-style:italic">Then</span>

<a id="A1.E20"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\operatorname{err}\big(x^{+},\{x^{-}_{k}\}_{k=1}^{J}\big)\leq\frac{\ell\big(x^{+},\{x^{-}_{k}\}_{k=1}^{J}\big)}{\log 2}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(20)</td></tr></tbody>
</table>

###### <span data-e style="font-style:italic">Proof.</span>

Let <code data-m>\Delta=\max_{k}x^{-}_{k}-x^{+}</code>. If <code data-m>\Delta\leq 0</code>, then <code data-m>\operatorname{err}=0</code> and the inequality follows from <code data-m>\ell\geq 0</code>. Otherwise, <code data-m>\operatorname{err}=1</code> and

<a id="A1.Ex11"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\ell=\log\!\left(1+\sum_{k=1}^{J}\exp(x^{-}_{k}-x^{+})\right)\geq\log(1+\exp(\Delta))&gt;\log 2.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

This proves the strict-error bound. To obtain its non-strict version, observe that <code data-m>\Delta=0</code> also gives <code data-m>\ell\geq\log 2</code>. Therefore,

<a id="A1.E21"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathbf{1}\!\left\{\max_{k}x^{-}_{k}\geq x^{+}\right\}\leq\frac{\ell\big(x^{+},\{x^{-}_{k}\}_{k=1}^{J}\big)}{\log 2}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(21)</td></tr></tbody>
</table>

∎

###### <span data-e style="font-weight:bold">Proposition 0</span><span data-e style="font-weight:bold">.</span>

<span data-e style="font-style:italic">Define the empirical top-1 retrieval accuracy as</span>

<a id="A1.Ex12"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{R@1}(\theta)=\frac{1}{B}\sum_{i=1}^{B}\mathbf{1}\!\left\{\argmax_{m^{\prime}\in C_{K}(s_{i})}\rho_{\theta}(s_{i},m^{\prime})=m_{i}\right\}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

<span data-e style="font-style:italic">The candidate-based InfoNCE loss satisfies</span>

<a id="A1.Ex13"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>1-\mathrm{R@1}(\theta)\leq\frac{\mathcal{L}_{\mathrm{cand}}(\theta)}{\log 2}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

###### <span data-e style="font-style:italic">Proof.</span>

Apply Lemma <a href="#A1.SS2">A.2</a> with <code data-m>x^{+}=\rho_{\theta}(s_{i},m_{i})/\epsilon</code> and negative scores <code data-m>x^{-}_{k}=\rho_{\theta}(s_{i},m^{\prime})/\epsilon</code> for <code data-m>m^{\prime}\in C_{K}(s_{i})\setminus\{m_{i}\}</code>. Since <code data-m>\epsilon&gt;0</code>, the ranking is unchanged and the scalar loss equals <code data-m>\ell_{i}(\theta)</code>. Let <code data-m>\widehat{m}_{i}=\argmax_{m^{\prime}\in C_{K}(s_{i})}\rho_{\theta}(s_{i},m^{\prime})</code> denote the predicted molecule. An incorrect prediction implies that a negative scores at least as high as the target. Hence, by (<a href="#A1.E21">21</a>),

<a id="A1.Ex14"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathbf{1}\{\widehat{m}_{i}\neq m_{i}\}\leq\mathbf{1}\!\left\{\max_{m^{\prime}\in C_{K}(s_{i})\setminus\{m_{i}\}}\rho_{\theta}(s_{i},m^{\prime})\geq\rho_{\theta}(s_{i},m_{i})\right\}\leq\frac{\ell_{i}(\theta)}{\log 2}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

Averaging over queries gives

<a id="A1.Ex15"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>1-\mathrm{R@1}(\theta)\leq\frac{1}{B\log 2}\sum_{i=1}^{B}\ell_{i}(\theta)=\frac{\mathcal{L}_{\mathrm{cand}}(\theta)}{\log 2}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

∎

<a id="A2"></a>

## Appendix B Implementation Details

<a id="A2.SS1"></a>

### B.1 Pre-processing and training.

<a id="A2.T7"></a>

Table 7: Dataset statistics.

<a id="A2.T7.5"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Spectraverse</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold"># Mol/MS pairs</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">231,104</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">488,797</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="font-weight:bold"># Unique molecules</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">28,936</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">44,307</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">Non &#91;M+H&#93;+</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">15%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">52%</td></tr>
</table>

<a id="A2.SS1.SSS0.Px1"></a>

#### Molecule pre-processing.

All SMILES strings are canonicalized and sanitized using RDKit &#91;<a href="#bib.bib40">38</a>&#93;. Chemical formulas and weights are computed by explicitly accounting for implicit hydrogen atoms. The molecular masses are computed with RDKit ExactMolWt function which uses the monoisotopic atomic mass (mass of the most abundant isotope). All baselines are trained using the hyperparameters reported in their respective original works.

<a id="A2.SS1.SSS0.Px2"></a>

#### Model training.

MSAlign is trained on a single NVIDIA V100 GPU, using the AdamW optimizer with linear warmup followed by cosine decay. Following common practice, we augment the contrastive losses with a temperature parameter <code data-m>\epsilon</code>, for instance <code data-m>\mathcal{L}_{\text{batch}}</code> writes as:

<a id="A2.E22"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\text{batch}}(\theta)=-\sum_{i=1}^{B}\log\frac{\exp(\rho_{\theta}(s_{i},m_{i})/\epsilon)}{\sum_{j=1}^{B}\exp(\rho_{\theta}(s_{i},m_{j})/\epsilon)}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(22)</td></tr></tbody>
</table>

and <code data-m>\epsilon</code> is a trainable parameters parametrized in log scale and initialized to <code data-m>0.07</code>.

<a id="A2.T8"></a>

Table 8: Main MSAlign hyperparameters.

<span class="ltx_transformed_inner" style="transform:translate(-67.0pt,28.8pt) scale(0.720391356458392,0.720391356458392)">
<a id="A2.T8.5.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Hyperparameter</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym MCES</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym Formula</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">SpectraVerse Formula</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">MS representation</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">DreaMS</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">DreaMS</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">DreaMS</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Molecular representation</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">MolDeBERTa</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">MolDeBERTa</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">MolDeBERTa</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Shared dimension <code data-m>d_{\mathrm{model}}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">512</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">512</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">512</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Metadata dimension <code data-m>d_{\mathrm{meta}}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">64</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">64</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">64</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">MS MLP hidden layers</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">2</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Molecule MLP hidden layers</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">MLP hidden dimension</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2048</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2048</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2048</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Activation / normalization</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">GELU / LayerNorm</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">GELU / LayerNorm</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">GELU / LayerNorm</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">MLP dropout</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.2</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Loss
Score temperature</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Learned (<code data-m>0.07</code> init.)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Learned (<code data-m>0.07</code> init.)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">Learned (<code data-m>0.07</code> init.)</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Candidates per query</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">128</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">128</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">128</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Batch size</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">128</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">128</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">128</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Learning rate</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>10^{-4}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>10^{-4}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>10^{-4}</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Weight decay</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>10^{-6}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>10^{-6}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>10^{-6}</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Warmup steps</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2,000</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2,000</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2,000</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">Maximum training steps</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">20,000</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">30,000</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">50,000</td></tr>
</table>

</span>

<a id="A2.SS2"></a>

### B.2 Late score fusion.

<a id="A2.SS2.SSS0.Px1"></a>

#### Smooth surrogate.

The validation top-1 accuracy is defined as

<a id="A2.Ex16"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{R@1}_{\mathrm{val}}(\boldsymbol{\alpha})=\frac{1}{|\mathcal{D}_{\text{val}}|}\sum_{(s_{i},m_{i})\in\mathcal{D}_{\text{val}}}\mathbf{1}\!\left\{\argmax_{m^{\prime}\in C(s_{i})}\rho_{\boldsymbol{\alpha}}(s_{i},m^{\prime})=m_{i}\right\}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

To approximate this objective, we maximize a concave log-softmax surrogate over the simplex for each fixed fusion temperature <code data-m>T&gt;0</code>:

<a id="A2.E23"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\boldsymbol{\alpha}_{T}\in\argmax_{\boldsymbol{\alpha}\in\Delta^{L-1}}\frac{1}{|\mathcal{D}_{\text{val}}|}\sum_{(s_{i},m_{i})\in\mathcal{D}_{\text{val}}}\log\frac{\exp(\rho_{\boldsymbol{\alpha}}(s_{i},m_{i})/T)}{\sum_{m^{\prime}\in C(s_{i})}\exp(\rho_{\boldsymbol{\alpha}}(s_{i},m^{\prime})/T)}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(23)</td></tr></tbody>
</table>

This is a convex optimization problem. Here, <code data-m>T</code> is distinct from the learned training temperature <code data-m>\epsilon</code>. The component scores remain fixed, and each full candidate set <code data-m>C(s_{i})</code> includes the target <code data-m>m_{i}</code>.

<a id="A2.SS2.SSS0.Px2"></a>

#### Temperature selection.

The surrogate need not share the maximizer of R@1. We therefore fit weights for each temperature in a finite grid <code data-m>\mathcal{T}\subset(0,\infty)</code> and select them using the original validation metric:

<a id="A2.E24"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>T^{\star}\in\argmax_{T\in\mathcal{T}}\mathrm{R@1}_{\mathrm{val}}(\boldsymbol{\alpha}_{T}),\qquad\widehat{\boldsymbol{\alpha}}=\boldsymbol{\alpha}_{T^{\star}}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(24)</td></tr></tbody>
</table>

Both stages use validation data; the test split is reserved for evaluation. This procedure approximates the direct R@1 objective without guaranteeing its global optimum. Component scores are cached once and reused across temperatures, so fitting requires no further model evaluations. Algorithm <a href="#A2.SS2.SSS0.Px2">B.2</a> summarizes the procedure. At inference, rank candidates by <code data-m>\rho_{\widehat{\boldsymbol{\alpha}}}</code>. The fusion temperature is used only to fit the weights.

<a id="A2.SS2.SSS0.Px2.fig1"></a>

<span data-e style="background-color:black"> </span>

<span data-e style="font-weight:bold">Algorithm 1: Late fusion with temperature selection</span>

<span data-e style="background-color:black"> </span>

<span data-e style="font-weight:bold">Input:</span> Fixed score functions <code data-m>\rho_{1},\ldots,\rho_{L}</code>; validation split
<code data-m>\mathcal{D}_{\text{val}}</code>; full candidate sets <code data-m>C(s_{i})</code> containing <code data-m>m_{i}</code>;
fusion-temperature grid <code data-m>\mathcal{T}\subset(0,\infty)</code>.

<span data-e style="font-weight:bold">Output:</span> Fusion weights <code data-m>\widehat{\boldsymbol{\alpha}}\in\Delta^{L-1}</code>.

<ol>
<li>1.

Cache <code data-m>S_{i\ell}(m^{\prime})\leftarrow\rho_{\ell}(s_{i},m^{\prime})</code> for every validation pair <code data-m>(s_{i},m_{i})</code>, candidate <code data-m>m^{\prime}\in C(s_{i})</code>, and component <code data-m>\ell</code>.

</li>

<li>2.

For each <code data-m>T\in\mathcal{T}</code>:

<ol>
<li>(a)

Solve (<a href="#A2.E23">23</a>) for <code data-m>\boldsymbol{\alpha}_{T}</code> using the cache and a convex solver over the simplex. Evaluate the objective with a numerically stable log-sum-exp.

</li>

<li>(b)

Compute <code data-m>r_{T}\leftarrow\mathrm{R@1}_{\mathrm{val}}(\boldsymbol{\alpha}_{T})</code> from the cached weighted scores, using the fixed tie-breaking rule.

</li>

</ol>

</li>

<li>3.

Select <code data-m>T^{\star}\in\argmax_{T\in\mathcal{T}}r_{T}</code> and return <code data-m>\widehat{\boldsymbol{\alpha}}=\boldsymbol{\alpha}_{T^{\star}}</code>.

</li>

</ol>
<span data-e style="background-color:black"> </span>

<a id="A2.SS3"></a>

### B.3 MSAlign architecture

<a id="A2.SS3.SSS0.Px1"></a>

#### MLPs.

The main workhorse of the proposed alignement models are Multi Layers Perceptrons (MLPs). In this work, a MLP with <code data-m>L</code> hidden layers applies an affine map, layer normalization, GELU, and dropout in each hidden block, followed by an affine output projection:

<a id="A2.Ex17"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>h_{0}=x,\qquad h_{\ell}=\operatorname{Dropout}\!\left(\operatorname{GELU}\!\left(\operatorname{LayerNorm}(W_{\ell}h_{\ell-1}+b_{\ell})\right)\right),\qquad\operatorname{MLP}_{L}(x)=W_{\mathrm{out}}h_{L}+b_{\mathrm{out}}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

<a id="A2.SS3.SSS0.Px2"></a>

#### Adduct encoding.

Query spectra often contains meta-data such as the ionization mode which is a presented as a discrete adduct class <code data-m>a\in\{1,...,N_{a}\}</code>. The adduct encoder concatenates a learned class embedding with a learned polarity embedding, allocating half of its 64-dimensional output to each:

<a id="A2.Ex18"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\phi_{a}(a)=\big[E_{\mathrm{class}}(a)\,;\,E_{\mathrm{sign}}(\sigma(a))\big]\in\mathbb{R}^{64}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

Unknown or dropped adducts use a dedicated unknown class and unknown-sign embedding.

<a id="A2.SS3.SSS0.Px3"></a>

#### Collision energy.

Similarly, the collision energy uses a fixed 64-dimensional Fourier encoding, with 32 sine–cosine pairs applied to the scalar normalized by <code data-m>e_{\max}=100</code>:

<a id="A2.Ex19"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\phi_{e}(e)_{2j:2j+2}=\left[\sin\left(\frac{e/e_{\max}}{b^{j/32}}\right),\cos\left(\frac{e/e_{\max}}{b^{j/32}}\right)\right],\qquad j=0,\ldots,31,\quad b=10^{4}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

A missing energy value is represented by a separate learned vector.

<a id="A2.SS3.SSS0.Px4"></a>

#### Full architecture.

The spectrum representation passes through a linear input projection, is concatenated with both metadata encodings, and passes through an output MLP; the molecular representation has its own MLP. Both towers produce 512-dimensional vectors:

<a id="A2.Ex20"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>z_{s}=\operatorname{MLP}_{\mathrm{ms,out}}\!\left(\big[\operatorname{Linear}_{\mathrm{ms,in}}(s)\,;\,\phi_{e}(e)\,;\,\phi_{a}(a)\big]\right),\qquad z_{m}=\operatorname{MLP}_{\mathrm{mol}}(m).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

<a id="A3"></a>

## Appendix C Additional Results

<a id="A3.F6"></a>



Figure 6: Four MSAlign failures cases, in each case we report both the prediction (in red) and the target (in green). The displayed failure cases are randomly sampled from the <code data-m>5</code>% hardest samples, in the sense that the Tanimoto distance between the target and closest candidate is the smallest.

<a id="A3.SS1"></a>

### C.1 MSAlign failure cases

We observe that MSAlign failures are often due to a particularly challenging set of candidates i.e. when at least one of the candidate is particularly similar to the target.

To quantify this phenomenon, we propose to define the difficulty of a sample <code data-m>(s,m)\in\mathcal{S}\times\mathcal{M}</code> with candidate set <code data-m>C(s)\subset\mathcal{M}</code> as:

<a id="A3.E25"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{Difficulty}(s)=\min_{c\in C(s)}d(m,c)</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(25)</td></tr></tbody>
</table>

where <code data-m>d</code> is distance over the set of molecules such as the (negative) MCES or Tanimoto similarity. Next we propose to restrict the test dataset the top-<code data-m>K</code>% of most difficult samples and compute the accuracy on this subset. Results are reported in Table <a href="#A3.T9">9</a> and we observe a correlation between the difficulty of the sample as defined in (<a href="#A3.E25">25</a>) and MSAlign performances.

<a id="A3.T9"></a>

Table 9: MSAlign R@1 accuracy on increasingly difficult subsets of MassSpecGym Formula-split test set. The subsets are defined by selecting the top-<code data-m>K</code>% of most difficult samples as defined by (<a href="#A3.E25">25</a>). We report the results both for MCES and Tanimoto metrics.

<span class="ltx_transformed_inner" style="transform:translate(-94.4pt,6.6pt) scale(0.646343951507052,0.646343951507052)">
<a id="A3.T9.5.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">K</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">100%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">80%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">60%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">40%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">20%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">10%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">5%</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">MCES</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">47.52 ± 3.39</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">46.25 ± 4.10</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">45.83 ± 5.68</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">43.45 ± 7.57</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">35.26 ± 5.67</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">22.34 ± 6.76</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">21.96 ± 14.88</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">Tanimoto</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">47.52 ± 3.39</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">46.06 ± 4.18</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">42.93 ± 4.34</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">37.75 ± 8.30</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">29.31 ± 5.33</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">24.02 ± 9.90</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">25.17 ± 17.33</td></tr>
</table>

</span>

<a id="A3.SS2"></a>

### C.2 Methods training time comparison.

<a id="A3.T10"></a>

Table 10: Training time in hours.min for the different methods on a single NVIDIA V100 GPU. 

<span class="ltx_transformed_inner" style="transform:translate(-74.3pt,7.4pt) scale(0.698910792670579,0.698910792670579)">
<a id="A3.T10.5.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Dataset</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">DeepSet</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">JESTR</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Emb-Cos</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MIST</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MVP</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">FLARE</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MSAlign</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>\overline{\mbox{MSAlign}}</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">MassSpecGym Formula</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.65</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">7.34</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">4.45</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">2.30</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">16.53</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">2.50</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.82</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">3.29</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">MassSpecGym MCES</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.76</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">9.18</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">4.58</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">1.05</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">15.00</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2.22</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.75</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3.02</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">SpectraVerse Formula</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">1.43</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">13.32</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">4.56</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">3.1.</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">25.00</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">4.17</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">1.31</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">5.71</td></tr>
</table>

</span>

We report the training time of the different methods in Table <a href="#A3.T10">10</a>. Note that the training time reported for MSAlign<sup>∗</sup> includes the training of the 4 independent alignment models (DreaMS/MolDeBERTa, DreaMS/Fingerprint…) and can be largely parallelized. The pre-computation of MolDeBERTa and DreaMS embedding takes about 5 hours but it needs to be run only once for the full project and is amortized across runs, seeds and models. Note that JESTR, FLARE and MVP are particularly slow despite using the cheaper candidate-based InfoNCE. This is due to the large number of epochs (1000 for JESTR) recommended in the original papers
&#91;<a href="#bib.bib22">33</a>, <a href="#bib.bib41">13</a>, <a href="#bib.bib56">67</a>&#93;.

<a id="A3.SS3"></a>

### C.3 Additionnal results on score fusion.

<a id="A3.SS3.SSS0.Px1"></a>

#### Scorers ablation.

In Table <a href="#A3.T11">11</a> we report the performances of each individual scorer used in <code data-m>\overline{\mbox{MSAlign}}</code> and different combinations of scorers aggregations. In particular, we observe that MSAlign (DreaMS/MolDeBERTa model) is the best performing of all the individual scorers while on the contrary the 1-dimensional mass scorers achieve very poor performances on their own.

<a id="A3.T11"></a>

Table 11: Individual scorers and calibrated scorer combinations. B: binned spectra; D: DreaMS; FP: Morgan fingerprint; MD: MolDeBERTa. Mass columns give the Gaussian scorer scale in ppm. R@1 values are mean <code data-m>\pm</code> sample standard deviation over the three MassSpecGym formula test splits.

<span class="ltx_transformed_inner" style="transform:translate(-90.7pt,23.2pt) scale(0.655356903676078,0.655356903676078)">
<a id="A3.T11.5.1"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Configuration</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">B/FP</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">B/MD</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">D/FP</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">D/MD</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Mass .01</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Mass .1</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Mass 1</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">R@1</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Alternative Modality Pair</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">34.3 <code data-m>\pm</code> 1.3</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">44.5 <code data-m>\pm</code> 5.1</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">38.6 <code data-m>\pm</code> 2.8</td></tr>
<tr style="--ltx-bg-color:#EBF8F2;" class="[&#x27;ltx_tr&#x27;]"><span data-e style="background-color:#EBF8F2">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="background-color:#EBF8F2">MSAlign</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="color:#009900;background-color:#EBF8F2">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="background-color:#EBF8F2">47.5 <code data-m>\pm</code> 3.4</span></td></span></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">MSAlign + Other modalities</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">54.4 <code data-m>\pm</code> 3.0</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td rowspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Gaussian Mass Scorer</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.6 <code data-m>\pm</code> 0.1</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.8 <code data-m>\pm</code> 0.2</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.7 <code data-m>\pm</code> 0.2</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">MSAlign + Mass</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\times</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">51.3 <code data-m>\pm</code> 3.4</td></tr>
<tr style="--ltx-bg-color:#EBF8F2;" class="[&#x27;ltx_tr&#x27;]"><span data-e style="background-color:#EBF8F2">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2">MSAlign<sup><span data-e style="font-style:italic">4M</span></sup></span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900;background-color:#EBF8F2">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900;background-color:#EBF8F2">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900;background-color:#EBF8F2">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900;background-color:#EBF8F2">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900;background-color:#EBF8F2">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900;background-color:#EBF8F2">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_r&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="color:#009900;background-color:#EBF8F2">✓</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="background-color:#EBF8F2;font-weight:bold">58.2 <code data-m>\pm</code> 3.4</span></td></span></tr>
</table>

</span>

<a id="A3.SS3.SSS0.Px2"></a>

#### Scorer failure-case overlaps.

In Figure <a href="#S5.F3">3</a>c, we reported the pairwise Jaccard index between the failure sets of the individual scorers, defined for a scorer <code data-m>\rho</code>, query spectrum <code data-m>s</code>, and target molecule <code data-m>m</code> as

<a id="A3.E26"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>C_{\rho}(s,m)=\left\{m^{\prime}\in C(s)\;\middle|\;\rho(s,m^{\prime})&gt;\rho(s,m)\right\}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(26)</td></tr></tbody>
</table>

In other words, <code data-m>C_{\rho}(s,m)</code> contains all candidate molecules incorrectly ranked above the target by <code data-m>\rho</code>.

While the Jaccard index provides a symmetric measure of overlap, it can be difficult to interpret when the failure sets have substantially different sizes. A small Jaccard index may reflect genuinely complementary errors, but can also result from one failure set being much larger than the other. To obtain a more fine-grained picture, we therefore consider the following asymmetric overlap:

<a id="A3.Ex21"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>J^{\prime}(\rho,\rho^{\prime})=\frac{1}{N}\sum_{i=1}^{N}\frac{\left|C_{\rho}(s_{i},m_{i})\cap C_{\rho^{\prime}}(s_{i},m_{i})\right|}{\left|C_{\rho}(s_{i},m_{i})\right|}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

<code data-m>J^{\prime}(\rho,\rho^{\prime})</code> can be interpreted as the average fraction of failure cases of <code data-m>\rho</code> that also fool <code data-m>\rho^{\prime}</code>. Unlike the Jaccard index, it is asymmetric: <code data-m>J^{\prime}(\rho,\rho^{\prime})</code> and <code data-m>J^{\prime}(\rho^{\prime},\rho)</code> need not coincide. All pairwise values are reported in Table <a href="#A3.F7">7</a>.

For completeness, we also report the average size of <code data-m>C_{\rho}(s_{i},m_{i})</code> for each scorer. Interestingly, these failure-set sizes exhibit a relatively heavy-tailed distribution: a scorer may correctly rank the target first for a large fraction of queries while ranking it below many candidates on a smaller number of difficult queries. For instance, for MSAlign (DreaMS–MolDeBERTa), we obtain

<a id="A3.EGx5"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_eqn_cell&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\text{R@1}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\left|C_{\rho}(s_{i},m_{i})\right|)=0]=47.5\%</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(27)</td></tr></tbody>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_eqn_cell&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\text{Average}=\frac{1}{N}\sum_{i=1}^{N}\left|C_{\rho}(s_{i},m_{i})\right|=9.7</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(28)</td></tr></tbody>
</table>

Thus, despite ranking the correct molecule first for nearly half of the queries, MSAlign has an average of <code data-m>9.7</code> candidates ranked above the target, illustrating the strong heterogeneity of failure severity across queries which also contributes to the efficiency of model aggregation.

<a id="A3.F7"></a>



Figure 7: Average fraction of candidates incorrectly ranked by <code data-m>\rho</code> (rows) that also fool scorer <code data-m>\rho^{\prime}</code> (column). The diagonal reports the average number of incorrectly ranked candidates for each individual scorer. MSAlign is the first scorer (DreaMS-MolDeBERTa) and <code data-m>\overline{\mbox{MSAlign}}</code> is the aggregate of all scorers via late score fusion.

<a id="A4"></a>

## Appendix D Existing criterion for ms/ms dataset data splitting.

Data splitting requires particular care in MS/MS benchmarks, as the same molecule may be associated with multiple spectra acquired under different experimental conditions. A naive random split can therefore place spectra of the same, or highly similar, molecules in both training and test sets, leading to data leakage and overly optimistic performance estimates. To mitigate this issue, several splitting strategies have been proposed, differing in the notion and degree of molecular similarity that they enforce across folds:

<ul>
<li>•

<span data-e style="font-weight:bold">InChIKey split.</span> The InChIKey provides a unique identifier for a molecule’s 2D structure. Splitting by InChIKey ensures that the same molecular structure does not appear in different folds &#91;<a href="#bib.bib32">26</a>&#93;.

</li>

<li>•

<span data-e style="font-weight:bold">Formula split.</span> Similarly, molecules are grouped according to their molecular formula, ensuring that molecules with the same formula do not appear in different folds. This criterion is strictly more restrictive than the InChIKey split: molecules with the same InChIKey necessarily have the same molecular formula, whereas distinct molecular structures may share the same formula.

</li>

<li>•

<span data-e style="font-weight:bold">Murcko scaffold split.</span> Molecules are grouped according to their Murcko scaffold &#91;<a href="#bib.bib40">38</a>&#93;, ensuring that molecules sharing the same underlying scaffold do not appear in different folds.

</li>

<li>•

<span data-e style="font-weight:bold">Murcko histogram split.</span> DreaMS &#91;<a href="#bib.bib26">11</a>&#93; introduces a stronger variant of the Murcko scaffold split, in which even a coarse histogram representation of the Murcko scaffold must differ across folds.

</li>

<li>•

<span data-e style="font-weight:bold">MCES split.</span> MassSpecGym &#91;<a href="#bib.bib24">10</a>&#93; uses the Maximum Common Edge Subgraph (MCES) distance to explicitly constrain structural similarity across folds, requiring an edit distance of at least <code data-m>10</code> between molecules assigned to different folds.

</li>

</ul>

These strategies do not form a single hierarchy of increasingly restrictive splits. The InChIKey split is strictly less restrictive than all the alternatives above, while the Murcko histogram split is strictly more restrictive than the standard Murcko scaffold split. Beyond these relations, the criteria are generally incomparable: for instance, separating molecules by molecular formula, scaffold, or MCES distance captures different notions of structural similarity. Consequently, there is no obvious way to rank these strategies by their strength, making it difficult to make a principled choice between them.

<a id="Ax1"></a>

## NeurIPS Paper Checklist

<ol>
<li>1.

<span data-e style="font-weight:bold">Claims</span>

<ul>
<li>

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Justification: Yes all claims are justified and in particular we provide detailed ablations studies.

</li>

<li>

Guidelines:

<ul>
<li><span data-e style="font-weight:bold">–</span>

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the abstract and introduction do not include the claims made in the paper.

</li>

<li><span data-e style="font-weight:bold">–</span>

The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A <span data-e style="color:#FF8000">&#91;No&#93; </span> or <span data-e style="color:#808080">&#91;N/A&#93; </span> answer to this question will not be perceived well by the reviewers.

</li>

<li><span data-e style="font-weight:bold">–</span>

The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

</li>

<li><span data-e style="font-weight:bold">–</span>

It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

</li>

</ul>

</li>

</ul>

</li>

<li>2.

<span data-e style="font-weight:bold">Limitations</span>

</li>

<li>

Question: Does the paper discuss the limitations of the work performed by the authors?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Justification: Yes we explcitly state that our works relies on the quality of the underlying foundation models and that the proposed approach do not apply to de novo structure elucidation.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper has no limitation while the answer <span data-e style="color:#FF8000">&#91;No&#93; </span> means that the paper has limitations, but those are not discussed in the paper.

</li>

<li>•

The authors are encouraged to create a separate “Limitations” section in their paper.

</li>

<li>•

The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.

</li>

<li>•

The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.

</li>

<li>•

The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.

</li>

<li>•

The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.

</li>

<li>•

If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.

</li>

<li>•

While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

</li>

</ul>

</li>

<li>3.

<span data-e style="font-weight:bold">Theory assumptions and proofs</span>

</li>

<li>

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>.

</li>

<li>

Yes, the proof are provided and correct.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper does not include theoretical results.

</li>

<li>•

All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

</li>

<li>•

All assumptions should be clearly stated or referenced in the statement of any theorems.

</li>

<li>•

The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

</li>

<li>•

Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

</li>

<li>•

Theorems and Lemmas that the proof relies upon should be properly referenced.

</li>

</ul>

</li>

<li>4.

<span data-e style="font-weight:bold">Experimental result reproducibility</span>

</li>

<li>

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Justification: Yes, we provided a dedicated "implementation details" section in the appendix, which includes all the necessary information to reproduce our results. Moreover the code, dataset splits and pretrained checkpoints will be released upon publication.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper does not include experiments.

</li>

<li>•

If the paper includes experiments, a <span data-e style="color:#FF8000">&#91;No&#93; </span> answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.

</li>

<li>•

If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.

</li>

<li>•

Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.

</li>

<li>•

While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

<ol>
<li>(a)

If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

</li>

<li>(b)

If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

</li>

<li>(c)

If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

</li>

<li>(d)

We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

</li>

</ol>

</li>

</ul>

</li>

<li>5.

<span data-e style="font-weight:bold">Open access to data and code</span>

</li>

<li>

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Justification: Yes, we will release the code, dataset splits and pretrained checkpoints upon publication.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that paper does not include experiments requiring code.

</li>

<li>•

Please see the NeurIPS code and data submission guidelines (<a href="https://neurips.cc/public/guides/CodeSubmissionPolicy">https://neurips.cc/public/guides/CodeSubmissionPolicy</a>) for more details.

</li>

<li>•

While we encourage the release of code and data, we understand that this might not be possible, so <span data-e style="color:#FF8000">&#91;No&#93; </span> is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark).

</li>

<li>•

The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines (<a href="https://neurips.cc/public/guides/CodeSubmissionPolicy">https://neurips.cc/public/guides/CodeSubmissionPolicy</a>) for more details.

</li>

<li>•

The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc.

</li>

<li>•

The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why.

</li>

<li>•

At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable).

</li>

<li>•

Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted.

</li>

</ul>

</li>

<li>6.

<span data-e style="font-weight:bold">Experimental setting/details</span>

</li>

<li>

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Justification: Yes. In particular section <a href="#S4">4</a> carefully explore the question of data splitting.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper does not include experiments.

</li>

<li>•

The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

</li>

<li>•

The full details can be provided either with the code, in appendix, or as supplemental material.

</li>

</ul>

</li>

<li>7.

<span data-e style="font-weight:bold">Experiment statistical significance</span>

</li>

<li>

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Yes, we applicable, we report the standard deviation over different random splitting of the datasets.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper does not include experiments.

</li>

<li>•

The authors should answer <span data-e style="color:#0000FF">&#91;Yes&#93; </span> if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper.

</li>

<li>•

The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions).

</li>

<li>•

The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.)

</li>

<li>•

The assumptions made should be given (e.g., Normally distributed errors).

</li>

<li>•

It should be clear whether the error bar is the standard deviation or the standard error of the mean.

</li>

<li>•

It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a 96% CI, if the hypothesis of Normality of errors is not verified.

</li>

<li>•

For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g., negative error rates).

</li>

<li>•

If error bars are reported in tables or plots, the authors should explain in the text how they were calculated and reference the corresponding figures or tables in the text.

</li>

</ul>

</li>

<li>8.

<span data-e style="font-weight:bold">Experiments compute resources</span>

</li>

<li>

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Justification: As explained in Appendix <a href="#A2">B</a> all experiment are conducted on a single V100 GPU and the execution time are also reported.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper does not include experiments.

</li>

<li>•

The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

</li>

<li>•

The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

</li>

<li>•

The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

</li>

</ul>

</li>

<li>9.

<span data-e style="font-weight:bold">Code of ethics</span>

</li>

<li>

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics <a href="https://neurips.cc/public/EthicsGuidelines">https://neurips.cc/public/EthicsGuidelines</a>?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Justification: Yes, the research conducted in the paper conforms to the Code of Ethics.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the authors have not reviewed the NeurIPS Code of Ethics.

</li>

<li>•

If the authors answer <span data-e style="color:#FF8000">&#91;No&#93; </span>, they should explain the special circumstances that require a deviation from the Code of Ethics.

</li>

<li>•

The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

</li>

</ul>

</li>

<li>10.

<span data-e style="font-weight:bold">Broader impacts</span>

</li>

<li>

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

</li>

<li>

Answer: <span data-e style="color:#808080">&#91;N/A&#93; </span>

</li>

<li>

Justification: Metabolite Elucidation is a fundamental problem in metabolomics, which is a key technology for understanding biological systems and has applications in health, agriculture, and environmental science. The proposed method, MSAlign, has the potential to significantly improve the accuracy of metabolite identification from mass spectrometry data, which could accelerate research in these fields and lead to new discoveries. We do not identify any direct negative societal impacts of this work.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that there is no societal impact of the work performed.

</li>

<li>•

If the authors answer <span data-e style="color:#808080">&#91;N/A&#93; </span> or <span data-e style="color:#FF8000">&#91;No&#93; </span>, they should explain why their work has no societal impact or why the paper does not address societal impact.

</li>

<li>•

Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

</li>

<li>•

The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

</li>

<li>•

The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

</li>

<li>•

If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

</li>

</ul>

</li>

<li>11.

<span data-e style="font-weight:bold">Safeguards</span>

</li>

<li>

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

</li>

<li>

Answer: <span data-e style="color:#808080">&#91;N/A&#93; </span>

</li>

<li>

Justification: There is no risk for misuse of the data or models released in this paper, so we do not have any safeguards to put in place.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper poses no such risks.

</li>

<li>•

Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

</li>

<li>•

Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

</li>

<li>•

We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

</li>

</ul>

</li>

<li>12.

<span data-e style="font-weight:bold">Licenses for existing assets</span>

</li>

<li>

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Justification: The authors have properly credited the creators of both models, benchmarks and datasets mentioned in the paper.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper does not use existing assets.

</li>

<li>•

The authors should cite the original paper that produced the code package or dataset.

</li>

<li>•

The authors should state which version of the asset is used and, if possible, include a URL.

</li>

<li>•

The name of the license (e.g., CC-BY 4.0) should be included for each asset.

</li>

<li>•

For scraped data from a particular source (e.g., website), the copyright and terms of service of that source should be provided.

</li>

<li>•

If assets are released, the license, copyright information, and terms of use in the package should be provided. For popular datasets, <a href="https://paperswithcode.com/datasets">paperswithcode.com/datasets</a> has curated licenses for some datasets. Their licensing guide can help determine the license of a dataset.

</li>

<li>•

For existing datasets that are re-packaged, both the original license and the license of the derived asset (if it has changed) should be provided.

</li>

<li>•

If this information is not available online, the authors are encouraged to reach out to the asset’s creators.

</li>

</ul>

</li>

<li>13.

<span data-e style="font-weight:bold">New assets</span>

</li>

<li>

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

</li>

<li>

Answer: <span data-e style="color:#0000FF">&#91;Yes&#93; </span>

</li>

<li>

Justification: Upon publication, we will release the code, dataset splits and pretrained checkpoints. The code will be accompanied by documentation to facilitate its use by other researchers.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper does not release new assets.

</li>

<li>•

Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

</li>

<li>•

The paper should discuss whether and how consent was obtained from people whose asset is used.

</li>

<li>•

At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

</li>

</ul>

</li>

<li>14.

<span data-e style="font-weight:bold">Crowdsourcing and research with human subjects</span>

</li>

<li>

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

</li>

<li>

Answer: <span data-e style="color:#808080">&#91;N/A&#93; </span>

</li>

<li>

Justification: We did not conduct any crowdsourcing experiments nor research with human subjects.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper does not involve crowdsourcing nor research with human subjects.

</li>

<li>•

Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

</li>

<li>•

According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

</li>

</ul>

</li>

<li>15.

<span data-e style="font-weight:bold">Institutional review board (IRB) approvals or equivalent for research with human subjects</span>

</li>

<li>

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

</li>

<li>

Answer: <span data-e style="color:#808080">&#91;N/A&#93; </span>

</li>

<li>

Justification: We did not conduct any research with human subjects.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the paper does not involve crowdsourcing nor research with human subjects.

</li>

<li>•

Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

</li>

<li>•

We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

</li>

<li>•

For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

</li>

</ul>

</li>

<li>16.

<span data-e style="font-weight:bold">Declaration of LLM usage</span>

</li>

<li>

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does <em><span data-e style="font-style:italic">not</span></em> impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

</li>

<li>

Answer: <span data-e style="color:#808080">&#91;N/A&#93; </span>

</li>

<li>

Justification: The core method development in this research does not involve LLMs beyond formating the paper and standard code auto-completion, which do not impact the core methodology, scientific rigor, or originality of the research.

</li>

<li>

Guidelines:

<ul>
<li>•

The answer <span data-e style="color:#808080">&#91;N/A&#93; </span> means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

</li>

<li>•

Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.

</li>

</ul>

</li>

</ol>

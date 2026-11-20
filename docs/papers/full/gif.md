<!-- Source: arXiv 2511.09571v1 HTML (https://arxiv.org/html/2511.09571v1), fetched 2026-11-19; converted by reading-list tools/convert_papers.py (verified HTML edition); references removed; figure image links point to reading-list assets (markdown/2025-martin-gif-llm-fragmentation-peak-labeled-spectra/assets/). -->

# General Intelligence-based Fragmentation (GIF): A framework for peak-labeled spectra simulation

Margaret R. Martin

  
Soha Hassoun

<a id="abstract1"></a>

###### Abstract

Despite growing reference libraries and advanced computational tools, progress in the field of metabolomics remains constrained by low rates of annotating measured spectra.
The recent developments of large language models (LLMs) have led to strong performance across a wide range of generation and reasoning tasks, spurring increased interest in LLMs’ application to domain-specific scientific challenges, such as mass spectra annotation.
Here, we present a novel framework, General Intelligence-based Fragmentation (GIF), that guides pretrained LLMs through spectra simulation using structured prompting and reasoning. GIF utilizes tagging, structured inputs/outputs, system prompts, instruction-based prompts, and iterative refinement. Indeed, GIF offers a structured alternative to ad hoc prompting, underscoring the need for systematic guidance of LLMs on complex scientific tasks.
Using GIF, we evaluate current generalist LLMs’ ability to use reasoning towards fragmentation and to perform intensity prediction after fine-tuning. We benchmark performance on a novel QA dataset, the MassSpecGym QA-sim dataset, that we derive from the MassSpecGym dataset.
Through these implementations of GIF, we find that GPT-4o and GPT-4o-mini achieve a cosine similarity of 0.36 and 0.35 between the simulated and true spectra, respectively, outperforming other pretrained models including GPT-5, Llama-3.1, and ChemDFM, despite GPT-5’s recency and ChemDFM’s domain specialization. GIF outperforms several deep learning baselines.
Our evaluation of GIF highlights the value of using LLMs not only for spectra simulation but for enabling human-in-the-loop workflows and structured, explainable reasoning in molecular fragmentation.

###### keywords

American Chemical Society, <span class="ltx_text ltx_LaTeX_logo" style="letter-spacing:-0.2em;margin-right:0.1em">L<span data-e style="font-variant:small-caps">a</span>T<span data-e style="font-variant:small-caps">e</span>X</span>

<a id="id2"></a><sup>†</sup><sup>†</sup>affiliation: Department of Computer Science, Tufts University, Medford, MA 02155, USA<a id="id3"></a><sup>†</sup><sup>†</sup>affiliation: Department of Computer Science, Tufts University, Medford, MA 02155, USA<a id="id4"></a><sup>†</sup><sup>†</sup>affiliation: Department of Chemical and Biological Engineering, Tufts University, Medford, MA 02155, USA<a id="id5"></a><sup>†</sup><sup>†</sup>email: soha.hassoun@tufts.edu<a id="id6"></a><sup>†</sup><sup>†</sup>abbreviations: IR,NMR,UV
<a id="S1"></a>

## 1 Introduction

Metabolomics plays a pivotal role in elucidating the chemical composition of biological samples, thereby enabling phenotyping, biomarker discovery, and research on health and disease. However, progress in metabolomics is often hindered by low spectra annotation rate, leaving many detected metabolites without chemical nor molecular identities. Traditionally, annotation involves matching experimental spectra to those in reference libraries such as GNPS(<a href="#bib.bib1">Wang et al., 2016</a>) and NIST23(<a href="#bib.bib2">NIST, 2023</a>). However, due to experimental costs and efforts, the size and coverage of reference libraries are limited.
Further, as fragmentation patterns depend on experimental settings, e.g., collision energy, the same metabolite will produce differing spectra based on such settings. This variability further confounds annotation.
To expand coverage, in silico approaches simulate spectra for putative candidate molecules that lack experimental references. Simulated spectra are then compared against the query spectrum to identify the most plausible match. Despite recent advances, generating accurate simulated spectra remains a significant challenge.

An increasing number of spectra simulation methods are structured to first identify molecular fragments corresponding to spectral peaks and then to assign intensity values (or scores) to these fragments. Two exceptions are MassFormer(<a href="#bib.bib3">Young et al., 2024</a>) and ESP(<a href="#bib.bib4">Li et al., 2024</a>), which learn to directly generate a binned spectrum from the query molecule. Decoupling fragment prediction and intensity prediction aligns more naturally with the physical process of tandem mass spectrometry,
where fragmentation and detection are sequential and mechanistically distinct.
Indeed, the fragments themselves correspond to specific molecular substructures resulting from bond cleavages, while fragment ion intensity reflects the relative stability and abundance of those fragments.
Current spectra simulation methods vary in how they incorporate chemical knowledge into the fragmentation process.
CFM-ID(<a href="#bib.bib5">Wang et al., 2021</a>) uses explicit, human-curated fragmentation rules, e.g., single bond breaks (C–C, C–N, C–O), to combinatorially enumerate fragments. CFM-ID then assigns scores to these fragments using learned probabilistic models that estimate the likelihood of observing each fragment given its parent ion and corresponding fragmentation pathway. FraGNNet(<a href="#bib.bib6">Young et al., 2024</a>) implements an algorithm for plausible bond breaking to generate fragments and uses a graph neural network to learn the likelihood of fragmentation events. In contrast, ICEBERG(<a href="#bib.bib7">Goldman et al., 2024</a>) and FIORA(<a href="#bib.bib8">Nowatzky et al., 2025</a>) learn to generate fragments using data-driven approaches, without explicit chemical rules. ICEBERG learns to generate fragmentation pathways as directed acyclic graphs from data and uses a set transformer to assign intensity values to the resulting fragments. FIORA iteratively generates fragments by breaking bonds stepwise and is trained end-to-end to predict fragment intensity.

We propose in this paper a novel reasoning-based approach for spectra simulation. Reasoning tasks are often multi-step problems that involve sequential decision-making, compositional logic, and the integration of context to produce structured outputs, and cannot be easily solved using simple mechanisms such as data recall or pattern matching(<a href="#bib.bib9">Kojima et al., 2022</a>). Large language models (LLMs) have shown capacity for reasoning and generalization
(<a href="#bib.bib10">Wei et al., 2022</a>; <a href="#bib.bib9">Kojima et al., 2022</a>; <a href="#bib.bib11">Bran et al., 2023</a>). These capabilities suggest that LLMs may be able to reason through the fragmentation process, rather than relying on chemical rules or learned fragment generation. Given this potential, we conjecture that LLMs are well-suited for fragment generation.

General-purpose LLMs are trained on a large corpus of human language(<a href="#bib.bib12">Touvron et al., 2023</a>; <a href="#bib.bib13">Achiam et al., 2023</a>) and have reasoning abilities(<a href="#bib.bib10">Wei et al., 2022</a>; <a href="#bib.bib9">Kojima et al., 2022</a>), making them applicable broadly across domains. When evaluated on chemistry related tasks, they exhibit understanding of chemistry-domain rules(<a href="#bib.bib14">Guo et al., 2024</a>; <a href="#bib.bib15">Bhattacharya et al., 2024</a>).
In parallel, there are now domain-adapted LLMs that are trained for general molecular understanding and generalize on related downstream tasks (BioT5(<a href="#bib.bib16">Pei et al., 2023</a>), MolCA(<a href="#bib.bib17">Liu et al., 2023</a>), and ChemDFM(<a href="#bib.bib18">Zhao et al., 2025</a>)).
Further, specialized LLMs are trained for specific chemistry tasks, such as molecular property prediction (MolecularGPT(<a href="#bib.bib19">Liu et al., 2024</a>) and ChemBERTa(<a href="#bib.bib20">Chithrananda et al., 2020</a>)), and
drug discovery and molecular generation (DrugGPT(<a href="#bib.bib21">Li et al., 2023</a>), DrugLLM(<a href="#bib.bib22">Liu et al., 2024</a>), FragLlama(<a href="#bib.bib23">Shen et al., 2024</a>)).
For mass spectra annotation, MolPuzzle(<a href="#bib.bib14">Guo et al., 2024</a>) creates three sub-tasks that address molecular structure elucidation and develops a QA dataset to evaluate general-purpose LLMs’ performance against a human baseline. SpectraLLM(<a href="#bib.bib24">Su et al., 2025</a>) is trained using instruction-style prompts to perform spectrum-to-structure prediction.
However, no prior work utilizes LLMs for spectra simulation.

In this paper, we evaluate how general-purpose LLMs can be prompted and fine-tuned for spectra simulation.
To systematically evaluate this potential, we introduce a novel framework, General Intelligence-based Fragmentation (GIF). GIF consists of two steps that are executed sequentially through structured LLM queries. The fragmentation step leverages the LLM’s reasoning abilities to identify likely fragments, while the intensity prediction step is achieved via fine-tuning the model to estimate relative fragment abundance.
Each of these steps is performed iteratively, allowing the model to reflect and to perform iterative refinement(<a href="#bib.bib25">Elhenawy et al., 2024</a>; <a href="#bib.bib26">Madaan et al., 2023</a>; <a href="#bib.bib27">Iklassov et al., 2024</a>).
We develop a novel QA dataset derived from the MassSpecGym dataset(<a href="#bib.bib28">Bushuiev et al., 2024</a>), and evaluate GIF using multiple pretrained LLMs and benchmark the results against previous methods.
We present an example application of GIF where a user can query the LLM to generate fragments for candidate molecules and assess the similarity of the generated spectra against a query spectra.
The contributions of this work are as follows:

<ol>
<li>1.

Framing fragmentation as a reasoning task suited for general-purpose LLMs and introducing GIF, a fragment-then-score framework that incorporates structured prompting, fine-tuning, and iterative refinement to guide the application of general-purpose LLMs for spectra simulation.

</li>

<li>2.

Developing the MassSpecGym QA-sim dataset, a novel QA dataset to evaluate LLMs on spectra simulation through two structured molecule–spectrum tasks: fragment generation and intensity prediction.

</li>

<li>3.

Implementing and evaluating GIF using multiple pretrained LLMs on the MassSpecGym QA-sim dataset.
GPT-4o and GPT-4o-mini achieve significantly higher performance compared to other general models, GPT-5, Llama-3.1, and to the chemistry-adapted ChemDFM.
A single refinement step boosts fragment accuracy from below 1% to 31.63% and 24.37% for GPT-4o and GPT-4o-mini, respectively, with continued improvement over multiple iterations. When combined with fine-tuning, cosine similarity increases from under 0.05 to 0.36 and 0.35, highlighting the effectiveness of targeted prompting and refinement. Importantly, we demonstrate that GIF achieves non-trivial performance in this difficult scientific simulation task when compared to other spectra simulation methods.

</li>

<li>4.

Through substructure peak labeling, GIF transforms spectra annotation from an opaque prediction process into an interactive and explainable one. By enabling users to query, interpret, and refine fragment assignments, LLMs recast annotation as a collaborative reasoning task between human expertise and model inference. Human oversight can then be selectively applied to increase confidence and deepen interpretability when needed.

</li>

</ol>

<a id="S1.F1"></a>

<img src="assets/5a308571b1-method_overview.png" alt="Refer to caption" />

Figure 1: GIF overview. Grey boxes represent offline processing steps, yellow boxes represent LLM queries, and pink boxes represent data.
(A) GIF has two steps, fragment generation and intensity prediction, with an offline step for calculating the m/z values of the fragments.
(B) Fragment-generation step:
Given the query molecule and the relevant experiment settings, the LLM suggests SELFIES fragments, which are filtered and used to prompt the LLM anew through iterative refinement.
(C) Intensity-prediction step: Given the results of the first step, the LLM is prompted to predict the intensity values. The base LLM in this step is fine-tuned on intensity prediction and the prompting process utilizes a refinement step.

<a id="S2"></a>

## 2 Methods

<a id="S2.SS1"></a>

### 2.1 Method overview

GIF consists of two steps (Figure <a href="#S1.F1">1</a>A).
The first step focuses on fragmentation
(Figure <a href="#S1.F1">1</a>B).
Given a query molecule, GIF first generates a list of likely fragments, calculates the m/z values of the corresponding simulated mass spectrum peaks, and then predicts the corresponding intensity value of each peak. The predicted spectrum comprises the m/z values and predicted intensities form the simulated spectrum. Further, each generated peak has a fragment label reflecting the molecular fragment’s structure, expressed as a SELFIES string.
Fragment generation is performed by querying an LLM with the SELFIES representing the query molecule and the relevant experiment settings. The generated fragments are then filtered and used to create a new LLM query to refine the list of generated fragments. Filtering for invalid fragments and query refinement are performed five times to create the final list.
The second step of GIF focuses on intensity prediction (Figure <a href="#S1.F1">1</a>C), and utilizes an LLM that is fine-tuned for intensity prediction.
Given all collected information determined up to this point (SELFIES of query molecule, experiment settings, generated fragments, m/z values of simulated peaks), a fine-tuned LLM is prompted to predict the intensities.
The LLM query response contains the predicted intensity values, and this response is cleaned and used to create a new LLM query to refine the peak intensity predictions. The refinement step is performed once to yield the finalized simulated spectrum with refined intensity values, completing the GIF process.

<a id="S2.SS2"></a>

### 2.2 Prompt design

To maximize LLM performance, we apply similar prompting strategies across both steps, including system prompts, instruction-based formatting, JSON-structured inputs and outputs, tagging, and temperature control, all techniques that have previously shown effective in prompting LLMs.
We utilize system prompts to specify the domain of the query and a simplified summary of the task, fragmentation generation vs intensity prediction. System prompting yields consistent and higher-quality assistant responses(<a href="#bib.bib29">Djeffal, 2025</a>; <a href="#bib.bib30">Schulhoff et al., 2024</a>).
User prompts contain the specific instructions and the input data. The assistant response reflects the LLM’s generated output.

To support consistency and standardized analyses, the user’s input data and the assistant response are formatted as JSON objects.
In the user prompt, we use tags to specify the task (e.g., "&lt;​&lt;FragmentListPrediction&gt;​&gt;") and the provided data (e.g., "&lt;​&lt;MOL&gt;​&gt;" and "&lt;​&lt;EXP&#95;SETTINGS&gt;​&gt;"). Tagging increases performance when adapting general models to specialized domains, especially with fine-tuning(<a href="#bib.bib31">Shen et al., 2024</a>).
Further, we format the prompts as instructions to guide the model’s reasoning and perform instruction-tuning for increased task generalization(<a href="#bib.bib32">Shengyu et al., 2023</a>).
Lastly, we vary the temperature of the user prompts. A high temperature (0.9) is used for the first four iterative refinement fragment generation steps to introduce more variety and novelty into the assistant response(<a href="#bib.bib33">Peeperkorn et al., 2024</a>). All other prompts use a temperature of 0.1 so that the final response is generated more deterministically.
For molecular representations, the tokenization of SELFIES(<a href="#bib.bib34">Krenn et al., 2020</a>) is generally more robust towards generating chemically valid SELFIES as opposed to SMILES for general-purpose LLMs(<a href="#bib.bib35">Krenn et al., 2022</a>). However, when evaluating GIF on ChemDFM(<a href="#bib.bib18">Zhao et al., 2025</a>), which is trained on SMILES(<a href="#bib.bib36">Weininger, 1988</a>), we utilize SMILES instead of SELFIES.

<a id="S2.SS3"></a>

### 2.3 Fragment generation

Given a query molecule and the target experiment settings, the system and user prompts are iteratively queried to generate a list of likely fragments in the assistant response (Figure <a href="#S1.F1">1</a>B).
Here, the user prompt contains the SELFIES of the query molecule and the experiment settings formatted as a dictionary, containing the adduct, instrument, and collision energy.
The desired assistant response is a list of fragments in order of descending intensity represented as SELFIES strings in JSON format. Each fragment in the output of this first query is filtered based on whether the fragment can be converted to a valid mol object using RDKit and whether that mol object represents a valid substructure of the query molecule. The list of valid fragments after filtering and the number of invalid fragments, as well as the SELFIES of the query molecule and the experiment settings again, are used to make a new user prompt that is queried with the corresponding system prompt to the base LLM to generate a new list of fragments.
This iterative prompting is done 5 times, and the output of the last query is filtered one last time and becomes the final list of fragments. An example of prompting and responses for fragment generation is provided as the first step in Figure <a href="#S3.F2">2</a>(A).

<a id="S2.SS4"></a>

### 2.4 Intensity prediction

The second GIF step is intensity prediction to determine the final simulated spectrum (Figure <a href="#S1.F1">1</a>C). The intensities are discretized on a scale from 1 to 10 to improve performance. The user prompt includes the SELFIES of the query molecule, the experiment settings, the generated fragments, and the calculated m/z values of the generated fragments.

As each fragment represents a peak in the simulated spectrum, the corresponding m/z value of each fragment is calculated offline using the mass of the fragment and the adduct. The generated fragments are listed in the same order as they were generated, as they were queried to be listed in order of descending intensity in step 1. The intensity values are discretized, and the prompt requests an intensity value for each m/z value on a scale of 1 to 10. The desired output of the LLM query is a list of dictionaries in JSON format where each entry contains the m/z and intensity values.

The initial response of the LLM is post-processed and cleaned. Specifically, any peak entries are removed if the returned m/z value is not included in the query, the m/z value is a duplicate, or the intensity value is invalid.
The intensity values are merged with the previously queried list of generated fragments and corresponding m/z values.
A new user prompt is created which includes the new fragment list, the query molecule, and the experiment settings for one iterative refinement step.
The output of this query is the final output of GIF and represents the simulated spectrum. An example of prompting and responses for intensity prediction generation is provided as the second step in Figure <a href="#S3.F2">2</a>(A).

To enhance intensity prediction, we fine-tune GPT-4o-mini, GPT-4o, and Llama-3.1 in a supervised manner using the MassSpecGym QA-sim dataset. To explore performance, the models are trained using random subsets of the dataset of varying sizes. For GPT models, training is performed using API calls. For the Llama model, we use LLaMA-factory(<a href="#bib.bib37">Zheng et al., 2024</a>) to perform LoRA(<a href="#bib.bib38">Hu et al., 2022</a>).
Because LLMs are trained for next-token prediction and perform best with predictable and informative sequences, we order the fragments by descending intensity during fine-tuning, where higher intensity fragments appear earlier in the sequence. This ordering matches that used in step 1 during generation.
Further, we order the data in the training set by increasing complexity, which creates a specific type of curriculum learning scenario that has been shown to decrease runtime, improve training convergence, and increase performance(<a href="#bib.bib39">Kim and Lee, 2024</a>; <a href="#bib.bib40">Li et al., 2022</a>). In our case, we calculate complexity as the sum of the normalized number of tokens in the prompt and the normalized number of fragments, where each value is divided by its respective maximum value.

<a id="S2.SS5"></a>

### 2.5 Pretrained LLMs

We implement GIF using multiple state-of-the-art pretrained general-intelligence LLMs: GPT-4o-mini, GPT-4o, and GPT-5 from OpenAI(<a href="#bib.bib13">Achiam et al., 2023</a>) and Llama-3.1-8B-Instruct (Llama-3.1) from Meta(<a href="#bib.bib41">Grattafiori et al., 2024</a>). The architectures of these models are decoder-only transformers, except GPT-5, which is composed of a system of cooperating decoder-only sub-modules. Each such sub-model is an LLM trained in an autoregressive manner for next-token prediction but vary in size and specialization. A real-time router dynamically determines which sub-models are activated for a given input.
We also evaluate ChemDFM(<a href="#bib.bib18">Zhao et al., 2025</a>), which uses a pretrained Llama-13B as a base model with additional chemistry-domain pretraining on literature and instruction tuning on molecular and biochemical tasks. As a result, ChemDFM is similar in architecture, intelligence, and reasoning to the other included models, but has additional domain knowledge.
The relevant code and detailed instructions are available as open source under the MIT license at https://github.com/HassounLab/GIF.

<a id="S3"></a>

## 3 Results and discussion

<a id="S3.SS1"></a>

### 3.1 MassSpecGym QA-sim dataset

To train and evaluate GIF, we develop a novel QA dataset from the MassSpecGym benchmark dataset(<a href="#bib.bib28">Bushuiev et al., 2024</a>) that we refer to as the MassSpecGym QA-sim dataset. This dataset is designed to support the reasoning then scoring paradigm utilized by GIF. For each unique spectrum in the MassSpecGym dataset, we create a QA pair for fragment generation and another pair for intensity prediction. We apply the designed prompts as templates to create the QA pairs from MassSpecGym. The only additional data required that are not present in MassSpecGym are the substructure peak labels, which we calculate using MAGMa(<a href="#bib.bib42">Ridder et al., 2014</a>). From a query molecule, MAGMa combinatorially breaks bonds and applies neutral losses to generate fragments, matches those fragments to peaks in the query spectrum, and then assigns scores to the matches.
The resulting MassSpecGym QA-sim dataset consists of 462,208 QA pairs, derived from the 231,104 annotated spectra in MassSpecGym.
Following the specified training split for MassSpecGym, 213,548 and 17,556 of the QA pairs for each task are assigned to training and testing sets, respectively. In this work, we utilize random subsets of the training set of varying sizes to fine-tune for intensity prediction, and we evaluate GIF and report results on the test set for fragment generation and intensity prediction.
As these QA pairs have been developed for LLMs and fine-tuning, they can be utilized as a benchmark dataset covering the MassSpecGym dataset for the development of future LLM models for annotation.

<a id="S3.SS2"></a>

### 3.2 Evaluation of pretrained LLMs

We first assess the performance of several pretrained LLMs on GIF. For this evaluation, we simulate spectra for a random subset of 300 query molecules in the test set of MassSpecGym using GPT-4o-mini, GPT-4o, GPT-5, Llama-3.1, and ChemDFM. We select the GPT models to evaluate small and large sizes of generalist models. We include Llama-3.1 as a generalist model sized between GPT-4o-mini and GPT-4o. We include ChemDFM as a domain-specific model. We evaluate the results using three metrics. Subformula accuracy captures the proportion of "true" subformulae, as determined by MAGMa, of the generated fragments. It is calculated with respect to the total number of fragments determined by MAGMa. The cosine similarity and Jensen-Shannon similarity capture
angular and distributional similarity, respectively, and are calculated as specified in MassSpecGym(<a href="#bib.bib28">Bushuiev et al., 2024</a>). Both metrics compare the similarity between two vectorized spectra and are on a scale from 0 to 1, where 1 represents a perfect match.

Across all metrics, GPT-4o and GPT-4o-mini achieve the highest and second highest results, respectively (Table <a href="#S3.T1">1</a>). When using the other models, the subformula accuracy is below 5%, naturally leading to lower cosine and Jensen-Shannon similarities. As fine-tuning is not currently available for GPT-5, it is not evaluated on the intensity prediction step. The low scores on subformula accuracy suggests potential issues in routing the query to an appropriate expert sub model within GPT-5.
ChemDFM, the only in-domain model, resulted in the lowest performance, despite pretraining on the Llama-13B model. This finding suggests that reasoning and task generalization abilities of the GPT models is more important for this application than the chemistry knowledge.

<a id="S3.T1"></a>

<a id="S3.T1.2"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]">Pretrained LLM</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Subformula accuracy (%)</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Cosine similarity</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Jensen-Shannon similarity</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">GPT-4o-mini</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">39.05</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.35</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.38</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">GPT-4o</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">61.60</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.36</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.37</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">GPT-5</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2.58</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Llama-3.1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">4.62</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.01</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.01</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">ChemDFM</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.99</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.00</td></tr>
</table>

Table 1: Comparison of GIF using several pretrained LLMs using subformula accuracy, cosine similarity, and Jensen-Shannon similarity. This evaluation is on a random subset of 300 query molecules in MassSpecGym. 

<a id="S3.SS3"></a>

### 3.3 Ablation studies

To evaluate the impact of iterative refinement and fine-tuning, we perform ablation studies (Table <a href="#S3.T2">2</a>) on the same random subset of data as the previous analysis. As GPT-4o and GPT-4o-mini are the only base models for GIF that achieve a cosine similarity above 0.1, we assess these models for the ablation studies. We report on additional metrics. The fragment accuracy represents the proportion of "true" fragments that were generated. It is calculated as the number of generated fragments that exhibit the same two-dimensional structure of the MAGMa fragments divided by the total number of MAGMa fragments. Chemical validity represents the proportion of the generated SELFIES that are valid strings. We confirmed validity by converting SELFIES to SMILES using the SELFIES package(<a href="#bib.bib43">Lo et al., 2023</a>) and then to a valid Mol object using RDKit(<a href="#bib.bib44">Landrum, </a>). Lastly, substructure validity is the proportion of generated fragments that are true substructures of the query molecule, determined using RDKit. Fragment accuracy, subformula accuracy, chemical validity, and substructure validity act as metrics for evaluating fragment generation results of step 1, whereas cosine similarity and Jensen-Shannon similarity act as metrics evaluating intensity prediction results of step 2.

We evaluate the impact of iterative refinement for fragment generation by reporting the relevant metrics for a baseline model and after each of the five iterative refinement steps.
Using GPT-4o and GPT-4o-mini, GIF using the base model without iterative refinement or fine-tuning achieves low results. For example, the fragment accuracy is less than 1% for GPT-4o-mini and GPT-4o, and one step of iterative refinement increases the fragment accuracy to 24.37% and 31.63%, respectively. For each step of iterative refinement for fragment generation, the metrics continue to improve. The only exceptions are chemical validity and substructure validity, but they remain above 98% for subsequent iterative refinement steps.

For intensity prediction, we evaluate the impact of fine-tuning using a select number of data points, 500, 1000, 2000, 5000, 10000, where the larger sets were needed for fine-tuning the smaller models. We also evaluate the impact of including iterative refinement.
Whether only iterative refinement or only fine-tuning is applied, cosine similarity is no higher than 0.06. However, when both are applied, cosine similarity is at least 0.18. Examining the results without fine-tuning, the model neglects to include the exact queried m/z values in the response. We limited iterative refinement to one step as additional steps lowered the results.
The ablation studies also show the effect of the number of training data points on the result. Our results suggest that fine-tuning with too many training points leads to overfitting. The best performing fine-tuned model was trained on 5,000 points for GPT-4o-mini and on 1,000 points for GPT-4o.

<a id="S3.T2"></a>

<a id="S3.T2.2"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]">Method</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">Fragment</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">accuracy(%)</span>
</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">Subformula</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">accuracy(%)</span>
</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">Chemical</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">validity(%)</span>
</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">Substructure</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">validity(%)</span>
</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">Cosine</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">similarity</span>
</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"> 

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">Jensen-Shannon</span>

<span class="ltx_td ltx_nopad_r ltx_align_center" style="padding-left:4.0pt;padding-right:4.0pt">similarity</span>
</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td colspan="7" style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">(A) GPT-4o-mini</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Base model</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.03</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">9.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">72.33</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">45.33</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.04</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.03</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 1 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">24.37</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">32.75</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">93.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">84.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 2 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">28.38</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">35.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">97.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">94.33</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 3 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">31.26</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">37.84</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">99.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">93.33</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 4 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">31.65</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">38.45</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">99.33</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">99.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">32.34</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">39.05</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">99.67</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">99.33</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + 1 IntIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.21</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.21</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 1000</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.06</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.06</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 1000 + 1 IntIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.18</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.18</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 5000</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.07</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 5000 + 1 IntIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.35</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.38</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 10000</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.06</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.12</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 10000 + 1 IntIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.20</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.22</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td colspan="7" style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">(B) GPT-4o</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Base model</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.17</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">5.81</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">97.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">55.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.01</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.01</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 1 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">31.63</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">34.74</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">98.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">72.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 2 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">44.93</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">47.11</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">100.00</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">89.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 3 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">55.21</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">57.65</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">99.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">93.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 4 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">57.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">60.06</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">99.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">99.33</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">59.66</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">61.60</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">99.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">98.33</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.04</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.04</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + 1 IntIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.04</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 500</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.06</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 500 + 1 IntIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.24</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.25</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 1000</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.06</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 1000 + 1 IntIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.36</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.37</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Base model + 5 FragIR + FT 2000</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.06</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">Base model + 5 FragIR + FT 2000 + 1 IntIR</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_bb&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_bb&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_bb&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_bb&#x27;]"></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.18</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.20</td></tr>
</table>

Table 2: Ablation studies to evaluate the impact of iterative refinement and fine-tuning for GIF when using (A) GPT-4o-mini and (B) GPT-4o. The number of iterative refinement steps used for fragment generation and intensity prediction are denoted by "FragIR" and "IntIR", respectively. If fine-tuning is applied, it is denoted by "FT" and the following number is the number of training and validation data points used. As iterative refinement of fragment generation directly affects the results of step 1, we report the corresponding first four metrics only. Similarly, we report the final two metrics when applying fine-tuning and iterative refinement of intensity prediction.
The best performance of each metric for each section of the table are indicated in bold. 

<a id="S3.T3"></a>

<a id="S3.T3.2"></a>
<table>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]">Method</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Cosine similarity</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]">Jensen-Shannon similarity</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Precursor m/z</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.15</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.59</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">FFN Fingerprint</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.25</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.69</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">GNN</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.19</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.64</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">FraGNNet</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.52</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.91</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">GIF</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.35</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.37</td></tr>
</table>

Table 3: Benchmark performance of GIF against baseline methods evaluated on the MassSpecGym test set.

<a id="S3.SS4"></a>

### 3.4 Benchmark results

GPT-4o-mini and GPT-4o achieved comparable cosine and Jensen-Shannon similarity scores. Due to cost considerations, we implement GIF using GPT-4o-mini rather than GPT-4o to simulate spectra for all 17,556 test data points in MassSpecGym. Our results (Table <a href="#S3.T3">3</a>) are compared to previous baseline methods as reported in the MassSpecGym publication(<a href="#bib.bib28">Bushuiev et al., 2024</a>).
Precursor m/z is a simplified method that simulates a single-peak spectrum where the only peak represents the precursor m/z, which is calculated using the mass of the query molecule and the adduct. The other three methods are deep-learning approaches. FFN Fingerprint is a feedforward network that simulates the spectra based on the fingerprint representations of the query molecules.
GNN is a Graph Isomorphism Network variant of a graph neural network, where the query molecule is represented as a 2D graph. FraGNNet(<a href="#bib.bib6">Young et al., 2024</a>) consists of first performing combinatorial fragmentation and then uses a GNN to learn a probability distribution over molecule fragments. Notably, GIF achieves higher cosine similarity than FFN Fingerprint and GNN. GPT-4o-mini guided by GIF therefore outperforms deep learning baseline model. However, GIF does not outperform the current state-of-the-art method, FraGNNet, which achieves a cosine similarity of 0.52.

<a id="S3.SS5"></a>

### 3.5 Example application of GIF

To demonstrate the utility and interpretability enabled by GIF, we highlight its use in a real-world analysis scenario requiring spectrum–molecule reasoning and explainability (Figure <a href="#S3.F2">2</a>). A user is pondering which of two candidate molecules best matches a query spectrum. The user utilizes an LLM guided by GIF to simulate a spectrum for each candidate and then compares the simulated spectra to the query spectrum. Here, molecule 1 is the target molecule, Suxibuzone, and molecule 2 is a likely candidate molecule, Methyl 4-&#91;3-&#91;cycloheptyl(furan-2-carbonyl)amino&#93;-2,5-dioxopyrrolidin-1-yl&#93;benzoate.

We showcase the textual format used in each step of GIF as well as an example of the format of the assistant’s response (Figure <a href="#S3.F2">2</a>A). In step 1, the system and user prompt are queried and a list of fragments is generated in the assistant response. The user prompt contains the data: molecular structure of molecule 1 and the experiment settings. Offline iterative refinement processing determines that 0 of the generated fragments were invalid substructures, and a new user prompt is queried with this information. The assistant response is a new list of generated fragments. Iterative refinement is performed 5 times. Step 2 assigns intensity values to generated fragments. The user prompt contains all necessary data, including molecular structure, experiment settings, and the generated fragments with corresponding m/z values. Offline iterative refinement determines that all of the fragments were labeled with a valid intensity value, and an additional user prompt is queried. GIF is applied separately to molecules 1 and 2 and varying results are generated (Figure <a href="#S3.F2">2</a>B and C). The user then creates a prompt that includes the GIF results and the experimental spectrum to query the LLM to determine which molecule is more likely to be represented in the experimental spectrum (Figure <a href="#S3.F2">2</a>D). The LLM reasons through the prompt and identifies the correct molecule. This last step leverages the LLM’s reasoning abilities. It is formatted using our prompting strategy, and it is zero-shot, without prior training or fine-tuning of the LLM.

<a id="S3.F2"></a>

<img src="assets/53aaf7181e-gif_application.png" alt="Refer to caption" />

Figure 2: An example of GIF guiding LLMs in spectra simulation of two candidate molecules. (A) An abridged textual representation of the application of GIF to molecule 1 (Suxibuzone) through steps 1 and 2. (B) The corresponding visualization of GIF’s application to molecule 1. (C) The visualization of GIF’s application to molecule 2 (Methyl 4-&#91;3-&#91;cycloheptyl(furan-2-carbonyl)amino&#93;-2,5-dioxopyrrolidin-1-yl&#93;benzoate). (D) An abridged textual representation of the example downstream application that uses the output of GIF when querying molecule 1 and molecule 2.
The blue boxes represent GIF steps, either fragment generation or intensity prediction. The yellow boxes are prompts queried to the LLM, where the lighter box is the system prompt and the darker boxes are user prompts. The pink boxes are the LLM responses. We use GPT-4o for all queries in this example.

<a id="S3.SS6"></a>

### 3.6 Discussion

While LLMs exhibit strong reasoning capabilities, applying them directly to spectra simulation introduces domain-specific challenges, such as representing molecular structures, incorporating experimental conditions, and generating chemically valid fragments. Developing appropriate
prompting strategies is challenging to the user, and may lead to inconsistent and poor outcomes.
The GIF framework addresses these issues by translating the task into a structured reasoning problem: it guides the LLM through prompting, validity checks, formatting to ensure consistency, and leverages iterative self-refinement to improve accuracy. To evaluate the capabilities of LLMs in mass spectra simulation and support reproducibility, we developed the MassSpecGym QA-sim dataset, a structured QA benchmark designed to test fragment generation and intensity prediction.

The GIF framework is model agnostic as we showed that it can be implemented and evaluated using multiple pretrained LLMs. GIF achieves a cosine similarity of 0.35 when evaluated on the MassSpecGym test set using GPT-4o-mini. GPT-4o and GPT-4o-mini achieve the highest accuracy and cosine similarity, outperforming other pretrained models including GPT-5, Llama-3.1, and ChemDFM. Despite size and domain knowledge, using ChemDFM to deploy GIF results in the lowest cosine similarity of 0.00 and annotating the peaks with substructure labels at 0.99% accuracy. These results suggest that reasoning abilities, and not domain-specific knowledge, have the greatest impact on performance.
When implemented with GPT-4o-mini, GIF is competitive with baseline deep learning methods, but does not outperform the current state-of-the-art method.

Our ablation studies using GPT-4o and GPT-4o-mini underscore the importance of fine-tuning and iterative refinement in achieving high performance on spectra simulation. The first iterative refinement step of fragment generation increases the fragment accuracy from less than 1% to 31.63% and 24.37% for GPT-4o and GPT-4o-mini, respectively. The combination of iterative refinement and fine-tuning is critical to enhance performance on intensity prediction, achieving a cosine similarity of 0.36 and 0.35 for GPT-4o and GPT-4o-mini, respectively.

Beyond performance, GIF’s implementation using LLMs provides an interpretable, user-centered paradigm for spectra simulation.
In our example application of GIF, we demonstrate how a user may include the GIF-based simulated spectra and substructures to annotate an experimental spectrum given two candidates.
GIF in this scenario exemplifies the practical application of models that exhibit understanding of language, molecule, and spectra.
Further, the two-step structure of GIF supports "human-in-the-loop" interaction, enabling users to add or remove fragments before intensity prediction and final spectra simulation. This capability facilitates including additional domain knowledge and stopping model errors from continuing to downstream steps. Indeed, language-capable models play a crucial role in enhancing usability. The ability to follow instructions, support structured prompts, and generalize across tasks makes such models easy to deploy and adapt in real-world settings. These traits are vital for making computational tools more accessible, transparent, and collaborative in domains such as metabolomics.

To further advance the GIF framework, future work will prioritize improving performance and usability. Using reinforcement learning from human feedback (RLHF) instead of supervised fine-tuning in cases like fragmentation, where data is limited or qualitative, would likely achieve higher performance(<a href="#bib.bib45">Mandal et al., 2025</a>; <a href="#bib.bib46">Kaufmann et al., 2024</a>). Similarly, dynamic fine-tuning, which rescales the objective function based on token probability, has been shown to achieve higher generalization to unseen data than traditional supervised fine-tuning, and as a result, may increase the performance on intensity prediction(<a href="#bib.bib47">Wu et al., 2025</a>).
Tool integration with LLMs(<a href="#bib.bib48">Gao et al., 2025</a>) can significantly streamline complex tasks such as mass spectra annotation. In the current GIF implementation, we calculated m/z values for the fragments offline
in between queries as the LLMs inconsistently calculated such values. Structure validity checks were also performed offline. Structural annotation from MAGMa can be presented to the LLM as multiple-choice queries thus combining traditional tools with LLMs for annotation. Indeed, multiple-choice answers conceptually change the task from generation to classification and often leads to higher performance(<a href="#bib.bib49">Ghosal et al., 2022</a>). Looking forward, we suggest that fine-tuning general-purpose LLMs with additional molecular and spectral data can enable deeper reasoning about fragmentation and spectra annotation.

Research reported in this publication was supported by the National
Institute of General Medical Sciences of the National Institutes of Health
under award number R35GM148219.
The content is solely the responsibility of the authors and does not necessarily represent the official views of the NIH.

<a id="bib"></a>


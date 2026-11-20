<!-- Source: arXiv 2610.02249v1 (v1, 30 Sep 2026; only version as of fetch; 6-page report, no venue). Text from the source-verified reading-list edition ~/Documents/repositories/reading-list/markdown/2026-khoo-nearest-neighbour-fingerprint-baselines/paper.md (converted from https://arxiv.org/html/2610.02249v1); fetched 2026-11-19. References removed; supplementary notes kept. The paper has no figures with data beyond its tables. -->

# Nearest-neighbour baselines for fingerprint prediction from MS/MS spectra under different assumptions

Ling Min Serena Khoo

Email: <a href="mailto:">klingmin@mit.edu</a>

<a id="S1"></a>

## 1 Introduction

It has recently been shown that nearest-neighbour retrieval provides a strong baseline for molecular fingerprint prediction from MS/MS spectra, with several variants matching or outperforming current deep learning models <a href="#bib.bib1">Khoo and Barzilay (2026)</a>; <a href="#bib.bib3">Liu and others (2026)</a>; <a href="#bib.bib2">Gupta et al. (2026)</a>. Importantly, “nearest neighbour” encompasses a family of retrieval methods that differ in the information assumed to be available at inference time. In this report, we systematically compare several nearest-neighbour variants, making explicit the information available to each method at inference time and demonstrating how these differing assumptions affect their performance. We consider three assumptions, each giving the retrieval strictly more information than the previous one:

<ol>
<li>1.

<span data-e style="font-weight:bold">No chemical formula.</span> Only the spectrum (and its precursor <code data-m>m/z</code>) is known. The test spectrum is compared with every training spectrum by a spectral similarity, and the fingerprint of the best match is returned.

</li>

<li>2.

<span data-e style="font-weight:bold">Chemical formula.</span> The chemical formula of the test compound is known. Retrieval is restricted to the training spectra with the same formula; when there are none, the search falls back to the whole training set as under assumption 1.

</li>

<li>3.

<span data-e style="font-weight:bold">Peaks annotated with the ground-truth chemical formula.</span> The chemical formula is known and is used to annotate each measured peak with a sub-formula of the precursor ion. The formula is the ground truth, but the peak annotations themselves are predicted (by mass decomposition) rather than known. Formula-annotated fragments and neutral losses can be compared between spectra of different formulas, so test spectra without a same-formula training spectrum are retrieved by this sub-formula rule instead. We also apply the sub-formula rule to every test spectrum.

</li>

</ol>

Assumption 3 corresponds to the type of input used by current state-of-the-art fingerprint prediction models. MIST <a href="#bib.bib4">Goldman et al. (2023)</a>, for example, takes as input spectral peaks annotated with sub-formulas derived from the known precursor formula. In our implementation of NN, we selected a total of 100 peaks. The number of peaks retained is a modeling choice that may vary across methods; nevertheless, we emphasize that the type of information available under this setting is consistent with that used by current fingerprint prediction models.

Under each assumption we compare five spectral similarities (cosine, modified cosine and neutral-loss cosine as implemented in matchms <a href="#bib.bib8">de Jonge and others (2024)</a>, the cosine between DreaMS embeddings <a href="#bib.bib6">Bushuiev and others (2025)</a>, and the cosine between binned spectra) on two datasets, NPLIB1 <a href="#bib.bib7">Dührkop and others (2021)</a> and MassSpecGym <a href="#bib.bib5">Bushuiev and others (2024)</a>, each under a scaffold and a random split. All methods are described in detail in the Supplementary Information.

<a id="S2"></a>

## 2 Results

Table <a href="#S2.T1">1</a> compares the methods by the binary Jaccard index (Tanimoto similarity) between the predicted and the true fingerprint, and Table <a href="#S2.T2">2</a> by the cosine similarity between the raw prediction and the true fingerprint, which does not require binarising the prediction (Supplementary Note S1). Every nearest-neighbour method returns a prediction for every test spectrum.

<a id="S2.T1"></a>

<a id="S2.T1.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<td colspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">NPLIB1</span></td>
<td colspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="font-weight:bold">Assumption</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="font-weight:bold">Similarity</span></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Scaffold</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Random</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Scaffold</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Random</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="5" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">

(1) No chemical
formula
</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.208</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.519</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.235</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.740</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Modified cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.236</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.517</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.246</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.700</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Neutral-loss cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.187</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.533</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.220</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.749</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Cosine Similarity (DreaMS)</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.263</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.691</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.299</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.895</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Binned cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.178</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.592</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.231</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.850</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="5" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">

(2) Chemical
formula
</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.221</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.717</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.278</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.933</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Modified cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.242</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.732</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.291</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.934</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Neutral-loss cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.206</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.707</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.268</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.936</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Cosine Similarity (DreaMS)</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.259</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.745</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.308</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.945</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Binned cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.197</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.696</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.258</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.929</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="6" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">

(3) Formula-
annotated peaks
</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Cosine + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.309</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.753</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.365</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.937</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Modified cosine + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.309</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.752</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.365</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.937</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Neutral-loss cosine + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.308</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.751</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.364</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.942</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Cosine Similarity (DreaMS) + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.311</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.758</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.371</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.947</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Binned cosine + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.312</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.752</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.365</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.935</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">Sub-formula rule only</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.337</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.757</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.381</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.937</td></tr>
</tbody>
</table>

Table 1: Binary Jaccard index (Tanimoto similarity) between the predicted and the true fingerprint (Morgan, radius 2, 4096 bits). Predictions are binarised at 0.5. Mean over the full test split. <em><span data-e style="font-style:italic">+ sub-formula</span></em>: same-formula retrieval with the given similarity, sub-formula rule for test spectra without a same-formula training spectrum. Best value per column in bold.

<a id="S2.T2"></a>

<a id="S2.T2.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<td colspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">NPLIB1</span></td>
<td colspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="font-weight:bold">Assumption</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="font-weight:bold">Similarity</span></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Scaffold</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Random</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Scaffold</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">Random</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="5" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">

(1) No chemical
formula
</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.313</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.593</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.331</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.777</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Modified cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.346</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.598</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.347</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.745</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Neutral-loss cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.290</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.602</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.311</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.781</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Cosine Similarity (DreaMS)</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.380</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.754</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.400</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.913</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Binned cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.276</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.650</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.315</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.869</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="5" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">

(2) Chemical
formula
</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.331</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.768</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.372</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.945</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Modified cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.356</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.784</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.388</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.946</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Neutral-loss cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.315</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.759</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.359</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.947</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Cosine Similarity (DreaMS)</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.377</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.797</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.407</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.955</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Binned cosine</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.302</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.746</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.346</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.941</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="6" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">

(3) Formula-
annotated peaks
</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Cosine + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.476</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.820</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.519</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.952</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Modified cosine + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.476</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.818</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.519</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.952</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Neutral-loss cosine + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.475</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.817</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.518</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.955</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Cosine Similarity (DreaMS) + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.479</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.824</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.524</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><span data-e style="font-weight:bold">0.960</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Binned cosine + sub-formula</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.479</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.819</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.518</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.949</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">Sub-formula rule only</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.528</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.842</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.556</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.952</td></tr>
</tbody>
</table>

Table 2: Cosine similarity between the raw prediction (the retrieved fingerprint, the sub-formula consensus before thresholding) and the true fingerprint. Mean over the full test split. <em><span data-e style="font-style:italic">+ sub-formula</span></em>: same-formula retrieval with the given similarity, sub-formula rule for test spectra without a same-formula training spectrum. Best value per column in bold.

<a id="S2.SS0.SSS0.Px1"></a>

#### No chemical formula.

Without the formula, retrieval with DreaMS embeddings is the strongest method on every dataset and split under both metrics (Jaccard index 0.263, 0.691, 0.299 and 0.895 on NPLIB1 scaffold, NPLIB1 random, MassSpecGym scaffold and MassSpecGym random). The choice of spectral similarity matters under this assumption: the five similarities span up to 0.195 in Jaccard index.

<a id="S2.SS0.SSS0.Px2"></a>

#### Chemical formula.

Restricting retrieval to training spectra of the same formula helps most where most test formulas occur in the training set, i.e. on the random splits (80.7% of NPLIB1 and 97.1% of MassSpecGym test spectra have a same-formula training spectrum). Under the scaffold splits this holds for only 38.2% and 41.0% of the test spectra, and the remaining spectra, which fall back to the whole training set, are predicted poorly (Jaccard index 0.135–0.236 on NPLIB1 and 0.119–0.194 on MassSpecGym across similarities).

<a id="S2.SS0.SSS0.Px3"></a>

#### Formula-annotated peaks.

Using the formula to annotate the peaks gives the best results on every dataset and split (best Jaccard index 0.337, 0.758, 0.381 and 0.947; best cosine similarity 0.528, 0.842, 0.556 and 0.960). The gain over assumption 2 is largest on the scaffold splits (+0.078 and +0.073 in Jaccard index on NPLIB1 and MassSpecGym, against +0.014 and +0.003 on the random splits), where most test spectra lack a same-formula training spectrum and the sub-formula rule replaces the weak whole-set fallback. Applying the sub-formula rule to every test spectrum is the best method on both scaffold splits under both metrics; on the random splits it is close to the variants that retrieve by spectral similarity within the same formula. Under this assumption the choice of spectral similarity hardly matters (the five <em><span data-e style="font-style:italic">+ sub-formula</span></em> variants lie within 0.013 in Jaccard index on every split).

<a id="Ax1"></a>

## Supplementary Information

<a id="Ax1.SSx1"></a>

### S1. Data, splits and evaluation

<a id="Ax1.SSx1.SSS0.Px1"></a>

#### Datasets and splits.

We use NPLIB1 <a href="#bib.bib7">Dührkop and others (2021)</a> and MassSpecGym <a href="#bib.bib5">Bushuiev and others (2024)</a>, each under a scaffold split and a random split into training, validation and test sets (Table <a href="#Ax1.T3">3</a>). All retrieval is against the training split. The validation split is used only to select the four hyperparameters of the sub-formula rule (Note S5), and the test split is never used for any choice.

<a id="Ax1.T3"></a>

<a id="Ax1.T3.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Dataset</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Split</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Train</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Val</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Test</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Coverage</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Leakage</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">FP oracle</span></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">NPLIB1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Scaffold</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">12,909</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">2,688</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">2,689</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">38.2%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">1.6%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.523</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">NPLIB1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Random</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">12,800</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2,742</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2,744</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">80.7%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">62.9%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.870</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">MassSpecGym</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Scaffold</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">76,243</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">16,041</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">16,042</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">41.0%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">14.3%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.562</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">MassSpecGym</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">Random</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">75,828</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">16,248</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">16,250</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">97.1%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">95.3%</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.977</td></tr>
</tbody>
</table>

Table 3: Datasets and splits. <em><span data-e style="font-style:italic">Coverage</span></em>: test spectra whose neutral formula occurs in the training split (the spectra that same-formula retrieval can serve). <em><span data-e style="font-style:italic">Leakage</span></em>: test spectra whose structure (first InChIKey block) occurs in the training split. <em><span data-e style="font-style:italic">FP oracle</span></em>: mean over test spectra of the highest Tanimoto similarity between the true fingerprint and any training fingerprint, i.e. the ceiling of any method that returns a single training fingerprint.

<a id="Ax1.SSx1.SSS0.Px2"></a>

#### Fingerprints.

The target of every method is the RDKit Morgan fingerprint of radius 2 with 4096 bits, computed from the SMILES of the compound.

<a id="Ax1.SSx1.SSS0.Px3"></a>

#### Metrics.

Each method produces a raw prediction <code data-m>\mathbf{r}(q)\in[0,1]^{4096}</code> for a test spectrum <code data-m>q</code> with true fingerprint <code data-m>\mathbf{y}(q)\in\{0,1\}^{4096}</code>. For methods that return the fingerprint of a single training compound, <code data-m>\mathbf{r}</code> is that binary fingerprint; for the sub-formula rule it is the weighted average of the top-<code data-m>k</code> training fingerprints (Note S5). We report

<a id="Ax1.Ex1"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathrm{Jaccard}(q)=\frac{\lvert\hat{\mathbf{y}}\wedge\mathbf{y}\rvert}{\lvert\hat{\mathbf{y}}\vee\mathbf{y}\rvert},\quad\hat{\mathbf{y}}=\mathds{1}[\mathbf{r}\geq 0.5],\qquad\mathrm{cosine}(q)=\frac{\mathbf{r}^{\top}\mathbf{y}}{\lVert\mathbf{r}\rVert\,\lVert\mathbf{y}\rVert},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

averaged over the test spectra. The Jaccard index is computed on the binarised prediction and the cosine similarity on the raw prediction, without a threshold; for a binary prediction the cosine similarity equals <code data-m>\lvert\hat{\mathbf{y}}\wedge\mathbf{y}\rvert/\sqrt{\lvert\hat{\mathbf{y}}\rvert\,\lvert\mathbf{y}\rvert}</code>.

<a id="Ax1.SSx2"></a>

### S2. Spectral similarities

Let a spectrum <code data-m>x</code> consist of peaks <code data-m>\{(m_{i},I_{i})\}</code> with <code data-m>m/z</code> values <code data-m>m_{i}</code> and normalised intensities <code data-m>I_{i}</code>, and let <code data-m>p(x)</code> denote its precursor <code data-m>m/z</code>.

<a id="Ax1.SSx2.SSS0.Px1"></a>

#### Peak-matching similarities.

The cosine, modified cosine and neutral-loss cosine similarities follow matchms <a href="#bib.bib8">de Jonge and others (2024)</a> (CosineGreedy, ModifiedCosine and NeutralLossesCosine). For two spectra <code data-m>x</code> and <code data-m>y</code>, a set of candidate peak pairs <code data-m>(i,j)</code> is formed, the pairs are sorted by the intensity product <code data-m>I_{i}I_{j}</code>, and pairs are accepted greedily such that every peak is used at most once. With <code data-m>\mathcal{A}</code> the accepted pairs,

<a id="Ax1.Ex2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>s(x,y)=\frac{\sum_{(i,j)\in\mathcal{A}}I_{i}I_{j}}{\sqrt{\sum_{i}I_{i}^{2}}\,\sqrt{\sum_{j}I_{j}^{2}}}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

The three similarities differ only in the candidate pairs, with tolerance <code data-m>\tau=0.1</code> Da and <code data-m>\Delta=p(x)-p(y)</code>:

<ul>
<li>•

<em><span data-e style="font-style:italic">Cosine</span></em>: <code data-m>\lvert m_{i}-m_{j}\rvert\leq\tau</code>. No filter on the precursor <code data-m>m/z</code> is applied (open search).

</li>

<li>•

<em><span data-e style="font-style:italic">Modified cosine</span></em> <a href="#bib.bib9">Watrous and others (2012)</a>: <code data-m>\lvert m_{i}-m_{j}\rvert\leq\tau</code> or <code data-m>\lvert m_{i}-(m_{j}+\Delta)\rvert\leq\tau</code>, so fragments that are shifted by the difference of the precursor masses also match.

</li>

<li>•

<em><span data-e style="font-style:italic">Neutral-loss cosine</span></em>: peaks at or above the precursor <code data-m>m/z</code> are removed, and <code data-m>\lvert m_{i}-(m_{j}+\Delta)\rvert\leq\tau</code>, i.e. the neutral losses <code data-m>p(x)-m_{i}</code> and <code data-m>p(y)-m_{j}</code> agree within <code data-m>\tau</code>.

</li>

</ul>

We use the matchms defaults (tolerance 0.1 Da, intensities raised to the power 1, <code data-m>m/z</code> to the power 0) on the stored normalised intensities. For the few NPLIB1 spectra with more than 500 peaks (some are close to profile data, with up to 361,000 peaks), only the 500 most intense peaks are kept; MassSpecGym spectra have at most 299 peaks and are unaffected. To score every test spectrum against every training spectrum (about <code data-m>1.2\times 10^{9}</code> pairs on MassSpecGym), the three similarities were re-implemented as a compiled kernel that follows the matchms code path pair by pair; before every search, 600 pairs are scored with matchms itself and the search is aborted on any difference (the largest difference observed was below <code data-m>10^{-9}</code>).

<a id="Ax1.SSx2.SSS0.Px2"></a>

#### DreaMS.

Each spectrum is embedded with the self-supervised DreaMS model <a href="#bib.bib6">Bushuiev and others (2025)</a> (pre-trained checkpoint, without contrastive fine-tuning), and spectra are compared by the cosine similarity of their embeddings.

<a id="Ax1.SSx2.SSS0.Px3"></a>

#### Binned cosine.

Each spectrum is binned at 0.25 Da up to 2000 Da by summing the intensities within each bin, with the precursor <code data-m>m/z</code> added as a peak of intensity 100, and spectra are compared by the cosine similarity of the binned vectors.

<a id="Ax1.SSx3"></a>

### S3. Assumption 1: no chemical formula

For a test spectrum <code data-m>q</code> and a similarity <code data-m>s</code>, the prediction is the fingerprint of the most similar training spectrum,

<a id="Ax1.Ex3"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\hat{t}(q)=\argmax_{t\in\mathcal{C}(q)}\;s(q,t),\qquad\mathbf{r}(q)=\mathrm{FP}(\hat{t}(q)),</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

with candidate pool <code data-m>\mathcal{C}(q)=\mathcal{T}</code>, the whole training split. The formula is not used at any point. This is the nearest-neighbour baseline of <a href="#bib.bib2">Gupta et al. (2026)</a>, which there ranks the candidate structures of a retrieval task by their similarity to <code data-m>\mathrm{FP}(\hat{t}(q))</code>; here the retrieved fingerprint itself is evaluated. Ties are broken by the order of the training split.

<a id="Ax1.SSx4"></a>

### S4. Assumption 2: chemical formula

Let <code data-m>F(x)</code> be the neutral chemical formula of the compound behind spectrum <code data-m>x</code>. The candidate pool is restricted to the training spectra with the formula of the test spectrum when there are any,

<a id="Ax1.Ex4"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{C}(q)=\begin{cases}\{t\in\mathcal{T}:F(t)=F(q)\}&amp;\text{if this set is non-empty,}\\
\mathcal{T}&amp;\text{otherwise,}\end{cases}</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

and the prediction is the fingerprint of the most similar spectrum in <code data-m>\mathcal{C}(q)</code> under the same similarity as in Note S3. The first case is the nearest-neighbour baseline of our original Comment <a href="#bib.bib1">Khoo and Barzilay (2026)</a>; the second makes the method return a prediction for every test spectrum. With the peak-matching similarities, a test spectrum may share no peak with any training spectrum of its formula; all scores are then zero and the first training spectrum of that formula is returned. This affects at most 272 of the 16,042 MassSpecGym scaffold test spectra (neutral-loss cosine) and at most 26 on the other splits.

<a id="Ax1.SSx5"></a>

### S5. Assumption 3: formula-annotated peaks

Under assumption 3 the chemical formula is used to annotate the peaks, which yields a similarity that is meaningful between spectra of different formulas. Let <code data-m>F^{+}(x)</code> denote the precursor ion formula and <code data-m>\mathbf{e}(F)</code> the vector of element counts of a formula <code data-m>F</code>.

<a id="Ax1.SSx5.SSS0.Px1"></a>

#### Sub-formula similarity <code data-m>s_{SF}</code>.

The 100 most intense peaks of each spectrum are annotated by mass decomposition against <code data-m>F^{+}</code>: each peak is assigned the sub-formula <code data-m>f\leq F^{+}</code> whose monoisotopic mass is closest to its <code data-m>m/z</code> within <code data-m>\max(0.01\,\mathrm{Da},20\,\mathrm{ppm})</code>, subject to a loose valence check; peaks without an admissible sub-formula are discarded. The formula is the ground truth, but the annotation of each peak is predicted. Each annotated peak with normalised intensity <code data-m>I</code> generates a fragment token <code data-m>f</code> and a complementary neutral-loss token <code data-m>F^{+}-f</code>, each with weight <code data-m>\sqrt{I}</code>; if multiple peaks generate the same token, its weight is the maximum <code data-m>\sqrt{I}</code> among those peaks. A spectrum is represented by the L2-normalised sparse vector <code data-m>\mathbf{v}(x)</code> over these tokens, and <code data-m>s_{SF}(q,t)=\mathbf{v}(q)^{\top}\mathbf{v}(t)</code>. Because the tokens are formulas rather than masses, fragments and losses are comparable between spectra of different precursor formulas.

<a id="Ax1.SSx5.SSS0.Px2"></a>

#### Formula similarity <code data-m>s_{F}</code>.

An element-weighted Bray–Curtis similarity of the element-count vectors of the neutral formulas,

<a id="Ax1.Ex5"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>s_{F}(q,t)=1-\frac{\sum_{e}w_{e}\,\lvert e_{q}-e_{t}\rvert}{\sum_{e}w_{e}\,(e_{q}+e_{t})}\in[0,1],\qquad w_{e}=\begin{cases}w&amp;e\notin\{\mathrm{C},\mathrm{H}\}\\
1&amp;e\in\{\mathrm{C},\mathrm{H}\},\end{cases}</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

where <code data-m>e_{q}</code> and <code data-m>e_{t}</code> are the counts of element <code data-m>e</code> in <code data-m>F(q)</code> and <code data-m>F(t)</code>. It acts as a soft prior towards compositionally close training compounds, and equals 1 for identical formulas. The heteroatom weight <code data-m>w\geq 1</code> makes a mismatch in a heteroatom count <code data-m>w</code> times as costly as a mismatch in carbon or hydrogen, since analogues that share a scaffold typically differ in C and H but keep their heteroatom composition; <code data-m>w=1</code> recovers the plain Bray–Curtis similarity.

<a id="Ax1.SSx5.SSS0.Px3"></a>

#### Sub-formula rule.

Training spectra are scored by <code data-m>\mathrm{score}(q,t)=s_{SF}(q,t)+\alpha\,s_{F}(q,t)</code>. Instead of copying the fingerprint of the single best match, the raw prediction is a softmax-weighted average of the fingerprints of the <code data-m>k</code> highest-scoring training spectra <code data-m>t_{(1)},\dots,t_{(k)}</code> with scores <code data-m>s_{(1)}\geq\dots\geq s_{(k)}</code>,

<a id="Ax1.Ex6"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathbf{r}(q)=\sum_{i=1}^{k}w_{i}\,\mathrm{FP}(t_{(i)}),\qquad w_{i}\propto\exp\big((s_{(i)}-s_{(1)})/T\big),\quad\sum_{i}w_{i}=1,</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

which is binarised at 0.5 for the Jaccard index. With <code data-m>k=1</code> this reduces to copying the best match; the temperature <code data-m>T</code> controls how sharply the weight concentrates on the top of the ranking.

<a id="Ax1.SSx5.SSS0.Px4"></a>

#### Two variants.

(i) <em><span data-e style="font-style:italic">+ sub-formula</span></em>: test spectra with a same-formula training spectrum are retrieved as under assumption 2 with the given spectral similarity, and the remaining test spectra by the sub-formula rule over the whole training split. The rule uses no spectral similarity, so its predictions for these spectra are identical for the five variants. (ii) <em><span data-e style="font-style:italic">Sub-formula rule only</span></em>: every test spectrum is retrieved by the sub-formula rule over the whole training split. There is no hard formula filter; the formula enters only through <code data-m>\alpha\,s_{F}</code>.

<a id="Ax1.SSx5.SSS0.Px5"></a>

#### Hyperparameter selection.

The four hyperparameters <code data-m>(w,\alpha,T,k)</code> are selected separately for each dataset and split on the validation split, with the protocol used at test time: validation spectra are retrieved against the training split, and the configuration with the highest mean Jaccard index is chosen from the grid <code data-m>w\in\{1,2,4,8,16\}</code>, <code data-m>\alpha\in\{0,0.25,0.5,1,2,4\}</code>, <code data-m>T\in\{0.01,0.02,0.05,0.1,0.2,0.5\}</code>, <code data-m>k\in\{1,3,5,10,20,50\}</code> (ties broken towards smaller <code data-m>k</code>, then larger <code data-m>T</code>, smaller <code data-m>\alpha</code> and smaller <code data-m>w</code>). For variant (i) the selection uses the validation spectra without a same-formula training spectrum (1,409, 547, 8,875, 530 spectra for NPLIB1 scaffold, NPLIB1 random, MassSpecGym scaffold and MassSpecGym random), i.e. the spectra the rule is applied to; for variant (ii) it uses all validation spectra. The selected values are listed in Table <a href="#Ax1.T4">4</a>. The mass tolerances, the 100-peak cut-off and the <code data-m>\sqrt{I}</code> token weighting were fixed a priori, and no parameters are learned.

<a id="Ax1.T4"></a>

<a id="Ax1.T4.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td colspan="4" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Fallback (+ sub-formula)</span></td>
<td colspan="4" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Sub-formula rule only</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="font-weight:bold">Dataset</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="font-weight:bold">Split</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>w</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\alpha</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>T</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>k</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>w</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\alpha</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>T</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>k</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">NPLIB1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Scaffold</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.05</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">10</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">0.05</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]">10</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">NPLIB1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Random</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">10</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">MassSpecGym</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Scaffold</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">20</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">8</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">0.05</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">20</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">MassSpecGym</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">Random</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.05</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">10</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">0.01</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]">5</td></tr>
</tbody>
</table>

Table 4: Hyperparameters of the sub-formula rule selected on the validation split: on the validation spectra without a same-formula training spectrum when the rule is the fallback, and on all validation spectra when it is applied to every test spectrum.

<a id="Ax1.SSx6"></a>

### S6. Reproducibility

We make the code for the mentioned nearest-neighbour implementations publicly available <a href="https://github.com/serenaklm/ML_MS_analysis">on GitHub</a> to facilitate further benchmarking. Instructions for downloading the artifacts used in our evaluations are also provided in the repository. All results are produced by benchmarked&#95;models/nearest&#95;neighbour/run&#95;nn.py, whose settings correspond to the rows of Tables <a href="#S2.T1">1</a> and <a href="#S2.T2">2</a>: &lt;sim&gt;&#95;no&#95;formula&#95;filter (assumption 1), &lt;sim&gt;&#95;with&#95;formula&#95;filter (assumption 2), &lt;sim&gt;&#95;subformula&#95;match (assumption 3, <em><span data-e style="font-style:italic">+ sub-formula</span></em>) and subformula&#95;only (assumption 3, sub-formula rule only), with &lt;sim&gt; one of cosine, modified&#95;cosine, neutral&#95;loss, dreams and binned. The command python run&#95;nn.py --all --audit runs every setting on both datasets and splits and computes the properties in Table <a href="#Ax1.T3">3</a>; python run&#95;nn.py --summarize writes the tables to results/nearest&#95;neighbour/.

<a id="bib"></a>


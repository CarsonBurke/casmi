<!-- Source: arXiv 2610.12694v1 (v1, 8 Oct 2026; only version as of fetch; a shorter version is a NeurIPS 2026 ICBINB-BIO workshop poster, OpenReview fp32tXFEAo, 'Critical Mass: A Fixed Threshold is Not a Fixed Benchmark'). Text from the source-verified reading-list edition ~/Documents/repositories/reading-list/markdown/2026-oga-critical-mass-structure-disjoint-splits/paper.md (converted from https://arxiv.org/html/2610.12694v1); fetched 2026-11-19. References removed; appendices kept. Figures are images in the reading-list edition. -->

# Critical Mass: Structure-Disjoint Splits Drift With the Libraries They Are Built On

Tomo Oga
<a id="id1"></a><sup>†</sup><sup>†</sup>thanks: Corresponding author: tomo@matterworks.ai
  
Devesh Shah

  
Cailum M. K. Stienstra

  
Gabriel Asher

Affiliation: <span data-e style="font-weight:bold">Antonio H. de O. Fonseca   Niall O’Connor   Michael Widrich</span>

Affiliation: &#91;0.3em&#93;
Matterworks, Inc.

Affiliation: Somerville, MA 02143, USA

<a id="abstract1"></a>

###### Abstract

Molecular machine learning evaluates out-of-distribution performance with structure disjoint splits, a construction rule fixed once at the scale its library happened to have: threshold a pairwise distance, then assign whole connected components to folds. For predicting structures from mass spectra, the field has converged on single-linkage clustering under the myopic Maximum Common Edge Subgraph (MCES) distance at a threshold of 10. This convention was set on 29,000 molecules but public libraries now hold 227,690 molecules. MCES is NP-hard per pair over a quadratically growing set, and so the criterion has never been evaluated at that scale. We propose an optimized version of this criterion, allowing for computationally feasible application on the public libraries: Admissible bounds and a union-find skip reduce <code data-m>2.6\times 10^{10}</code> molecular pairs to only <code data-m>1.15\times 10^{7}</code> integer programs, a <code data-m>2{,}259\times</code> saving, while provably producing the lossless partition. We find that at this scale the graph percolates. A single component holds <code data-m>95.5\%</code> of the library, capping any test set at <code data-m>4.5\%</code>. What remains is not merely smaller, but systematically different: a held-out compound outweighs a training compound 88.1% of the time, because a fixed absolute budget is a tighter relative tolerance on a larger molecule. Large library benchmarks using this splitting rule naively therefore conflate structural novelty with extrapolation to larger, more complex chemistry.

<a id="S1"></a>

## 1 Introduction

Shared benchmarks have driven much of the progress in machine learning, though how well a reported result transfers depends on the split it was built on &#91;<a href="#bib.bib13">1</a>, <a href="#bib.bib14">2</a>&#93;. The problem is acute in molecular machine learning, where random partitions place near-identical structures in different splits and reward recall of the training data over generalization &#91;<a href="#bib.bib11">3</a>&#93;. Structure-disjoint evaluation has therefore become central to establishing whether a model generalizes beyond known chemical neighborhoods &#91;<a href="#bib.bib1">4</a>, <a href="#bib.bib4">5</a>&#93;. Such splits compute pairwise distances between molecules, retain only the edges below a threshold <code data-m>T</code>, and assign each connected component to a single fold. Which distance should define <span data-e style="font-style:italic">near</span>, however, remains an open question &#91;<a href="#bib.bib21">6</a>, <a href="#bib.bib22">7</a>, <a href="#bib.bib10">8</a>, <a href="#bib.bib1">4</a>&#93;.

In MS/MS structure elucidation, deep learning based methods have been developed to translate spectra to structure <span data-e style="font-style:italic">de novo</span> or retrieve them from candidate sets &#91;<a href="#bib.bib5">9</a>, <a href="#bib.bib6">10</a>, <a href="#bib.bib7">11</a>, <a href="#bib.bib8">12</a>, <a href="#bib.bib9">13</a>&#93;, and are evaluated out-of-distribution on MassSpecGym &#91;<a href="#bib.bib1">4</a>&#93;.
This benchmark adopts the myopic Maximum Common Edge Subgraph (MCES) distance, an absolute edit distance on the molecular graph, and requires every test compound to lie at distance <code data-m>&gt;10</code> (MCES-10) from every training compound, enforced by single-linkage clustering of the <span data-e style="font-style:italic">near</span> graph, arguing that MCES is more interpretable and reflects biochemical modification more faithfully than faster alternatives such as fingerprint Tanimoto.

However, fixed-threshold single-linkage partitions are sensitive to sampling density, so the same rule applied to a grown library may define a fundamentally different benchmark. Each molecule can form edges that can bridge previously separate regions, until percolation yields a single giant component &#91;<a href="#bib.bib18">14</a>, <a href="#bib.bib16">15</a>&#93;. The effect is documented in chemical similarity networks &#91;<a href="#bib.bib12">16</a>&#93; and sequence-identity benchmarks &#91;<a href="#bib.bib19">17</a>&#93;, where larger datasets yield fewer separable clusters. Percolation can occur for single-linkage splits under any distance; what an <span data-e style="font-style:italic">absolute</span> threshold determines is which compounds survive it, since a fixed budget of <code data-m>T</code> edits perturbs a small molecule far more than a large one. This is no longer a hypothetical concern. Public ML libraries for MS/MS have since grown from <code data-m>\sim</code>29,000 structures to 227,690 unique structures, following the release of SpectraVerse &#91;<a href="#bib.bib2">18</a>&#93; and Enveda-180 &#91;<a href="#bib.bib3">19</a>&#93;, contributing 44,240 and 183,476 respectively. At this scale MCES-10 is also computationally intractable: MCES is NP-hard, and molecular pairs grow quadratically with library size &#91;<a href="#bib.bib10">8</a>&#93;.

<span data-e style="font-weight:bold">Contributions.</span>
We show that MCES-10 partitioning defines a benchmark that is not invariant to library size. Its separation guarantee holds at every scale, but the holdout it permits collapses. Moreover, the compounds that remain are systematically heavier, because an absolute threshold is a size-dependent relative one. To measure this, we introduce an optimized MCES that makes splitting feasible at modern library sizes, reducing <code data-m>2.6\times 10^{10}</code> pairs to <code data-m>1.15\times 10^{7}</code> integer programs while preserving the exact partition.

<a id="S2"></a>

## 2 Methods

<a id="S2.F1"></a>

<img src="assets/b0a434c912-fig_funnel.svg" alt="Figure asset" />

Figure 1: <span data-e style="font-weight:bold">The union-find skip turns a quadratic problem into a near-linear one.</span> (a) Integer programs solved against library size <code data-m>N</code>: all pairs and myopic-MCES both scale as <code data-m>N^{2}</code>, ours as <code data-m>N^{0.93}</code>, a <code data-m>70\times</code> gap at the full union. (b) The union-skip is the only stage that improves substantially with <code data-m>N</code>. (c) One 24-structure cluster: of the 276 pairs among its members, 30 were solved near, 23 merging components, and 7 closing cycles, 11 were solved and returned far, and 235 never reached the solver. Myopic-MCES counts in (a) are calculated with <code data-m>5\times 10^{6}</code>-pair samples per rung (Appendix <a href="#A3">C</a>).

<span data-e style="font-weight:bold">Problem formulation.</span> MCES distance <code data-m>d(A,B)</code> between structures <code data-m>A</code> and <code data-m>B</code> uses a molecular graph to represent each heavy atom as a vertex carrying an element label and each bond as an edge carrying a weight <code data-m>w(e)</code> &#91;<a href="#bib.bib10">8</a>&#93;.
It then minimizes, over all one-to-one pairings of same-element atoms, the total weight of unpaired bonds plus the weight difference of the paired ones (Appendix <a href="#A1.SS1">A.1</a>).

Clusters are then constructed such that <code data-m>\{A,B\}</code> are within a component (<span data-e style="font-style:italic">near</span>) when <code data-m>d(A,B)&lt;T</code>, and <em><span data-e style="font-style:italic">far</span></em> otherwise.
To create MCES-10 splits MassSpecGym used
myopic MCES &#91;<a href="#bib.bib10">8</a>&#93;, which computes admissible bounds,
such that only pairs for which the bound cannot place beyond <code data-m>T</code> reach the integer program.
Myopic MCES introduces two such bounds:
filter1 sorts both molecules’ atoms by weighted degree and compares the two sequences per position,
since atoms whose connectivity differs must be reconciled by bond edits;
filter2 optimally matches atoms of the same element by the similarity of their local neighborhoods, giving a strictly tighter bound at cubic cost.

<span data-e style="font-weight:bold">Exploiting the partition.</span>
We propose two algorithmic modifications to enable the computation of myopic MCES at larger scale: <span data-e style="font-style:italic">Expanded bounds</span> and <span data-e style="font-style:italic">union-find skipping</span>.
In <span data-e style="font-style:italic">expanded bounds</span>,
we expand the admissible bounds of <a href="#bib.bib10">Kretschmer et al. &#91;8&#93;</a> by
(a) the difference in total bond weight <code data-m>|W(A)-W(B)|</code>,
since any excess weight in one molecule has no partner in the other,
and (b) the <code data-m>l_{1}</code> distance between bond-weight histograms of unordered pairs of endpoint elements,
since a surplus of one bond class cannot match outside it.
Both are applied vectorized and ascending in cost alongside filter1 (Appendix <a href="#A1.SS2">A.2</a>).
In <span data-e style="font-style:italic">union-find skipping</span>,
we leverage Kruskal’s cycle rule &#91;<a href="#bib.bib17">20</a>&#93;:
a pair whose endpoints are already connected by proven near pairs cannot change the partition, whatever its verdict.
We bucket candidates by ascending bound and solve cheapest first over a union-find,
skipping any pair whose endpoints already share a component.
Because every bound is admissible,
no near pair is ever discarded,
Kruskal’s cycle rule further guarantees that skipping a pair whose endpoints are already joined by proven near edges cannot change the components.
Pruning is therefore lossless and returns the partition that solving all <code data-m>\binom{N}{2}</code> pairs with the same solver would (Appendix <a href="#A2.SS6">B.6</a>).
The solver runs under a five seconds budget. Pairs that exhaust it are conservatively treated as near, which prevents leakage (Appendix <a href="#A2.SS5">B.5</a>).

<span data-e style="font-weight:bold">Experimental design.</span>

Public MS/MS reference data is concentrated in SpectraVerse 1.0.1 &#91;<a href="#bib.bib2">18</a>&#93; and Enveda-180 &#91;<a href="#bib.bib3">19</a>&#93;,
contributing 44,240 and 183,476 structures respectively.
Applying SpectraVerse’s standardization pipeline &#91;<a href="#bib.bib2">18</a>&#93;
gives a public union of 227,690 unique canonical SMILES.
As the two libraries overlap in only 26 structures and cover different mass ranges (Figure <a href="#S3.F3">3</a>a),
any mass bias in a split of the union could reflect composition rather than the criterion.
Thus, we evaluate both the union and Enveda-180,
where Enveda-180 provides the largest amount of spectra and is narrow enough in mass range to discourage formation of mass-based holdouts.
We subsample each arm at <code data-m>\{10,20,40,80,160\}\times 10^{3}</code> unique compounds and the full libraries,
using three (first three rungs) and two (otherwise) random seeds (Appendix <a href="#A4.SS3">D.3</a>).
Each subsample is split by the protocol in Section <a href="#S2">2</a> with threshold <code data-m>T=10</code>.

We report two metrics to measure how MCES-10 splits change with scale. The <span data-e style="font-style:italic">achievable holdout</span> <code data-m>1-g/N</code>, where <code data-m>g</code> is the largest cluster, upper-bounds the fraction of the library available for evaluation, since the giant cluster is indivisible. The <span data-e style="font-style:italic">mass AUC</span> is the probability that a uniformly drawn holdout compound is heavier than a uniformly drawn training compound, where 0.5 indicates no bias.

<a id="S3"></a>

## 3 Results &amp; Discussion

<span data-e style="font-weight:bold">MCES integer program reduction.</span>
The public union induces <code data-m>2.6\times 10^{10}</code> pairs, <code data-m>43\times</code> more than MassSpecGym, and materializes a 207GB dense distance matrix for clustering alone. The vectorized bounds certify 87% of pairs as <span data-e style="font-style:italic">far</span>, followed by a 97.8% reduction by union-find skip (Figure <a href="#S2.F1">1</a>), and filter2 applied per pair inside the solver to <code data-m>1.15\times 10^{7}</code> integer programs (0.04% of all pairs), resulting in a <code data-m>2,259\times</code> reduction (Appendix <a href="#A2">B</a>).

<a id="S3.F2"></a>

<img src="assets/f96e804f64-scale_n.png" alt="Refer to caption" />

Figure 2: <span data-e style="font-weight:bold">The vanishing holdout of MCES with increasing dataset size skews high mass</span>. Structure-disjoint splits at MCES-10. (a) The largest cluster is indivisible, so the fraction outside it, <code data-m>1-g/N</code>, upper-bounds any evaluation set; horizontal lines mark what each split ratio would require. (b) The mass holdout AUC, the probability that a compound outside the giant component is heavier than one inside it, reaches 0.881 for the union and 0.836 for Enveda-180. Bands are min-max across seeds.

<span data-e style="font-weight:bold">The achievable holdout collapses, and its mass bias grows with it.</span>
The holdout fraction for generalization estimation under an MCES-10 graph split shrinks with increasing library size (Figure <a href="#S3.F2">2</a>a), falling to 4.5% for the union and 0.84% for Enveda-180. Moreover, the probability that a holdout compound is heavier than a training compound increases monotonically, from <code data-m>\approx 0.70</code> ROC AUC at <code data-m>N=10^{4}</code> to <code data-m>\approx 0.88</code> at <code data-m>N=10^{5}</code> (Figure <a href="#S3.F2">2</a>b). The MCES holdout therefore becomes not only smaller, but progressively enriched in high-mass structures as libraries scale.

<span data-e style="font-weight:bold">The bias is a property of MCES, not the library.</span>
The two arms have markedly different mass profiles: Enveda-180 dominates the shape of the union distribution (Figure <a href="#S3.F3">3</a>a), while SpectraVerse contributes substantially more high-mass compounds, making the union more representative of the broader experimental MS/MS landscape. Conventional MCES splitting nonetheless skews the holdout toward high mass in both arms (Figure <a href="#S3.F3">3</a>b,c). The effect is strongest for the union (Figure <a href="#S3.F3">3</a>b), whose holdout carries a long tail above 500 Da largely absent from training. The bias persists even for Enveda-180, where the underlying distribution is far more narrow (IQR 44 Da) and has little room for a mass split to occur, with median mass 329.2 Da in training against 384.3 Da in holdout.

<span data-e style="font-weight:bold">An absolute threshold is a relative one.</span>
Under single-linkage clustering, a molecule joins the giant component as soon as one connection falls below threshold. Ten edge edits is a large fraction of a small molecular graph but a small fraction of a large one. Low-mass molecules cross that threshold more readily and denser sampling at larger <code data-m>N</code> gives them progressively more opportunities to do so (Appendix <a href="#A5">E</a>). Because the distance is unnormalized, larger molecules stay comparatively unconnected under the same absolute threshold and survive in the small components left for holdout, concentrating the split in the high-mass regime as library size grows.

<a id="S3.F3"></a>

<img src="assets/bd7fd90111-fig1_mass_2.png" alt="Refer to caption" />

Figure 3: <span data-e style="font-weight:bold">MCES splitting results in high-mass skew for holdout set, irrespective of dataset mass distributions.</span> (a) The two libraries the public union pools. Enveda-180 supplies 80.6% of the union and its shape dominates. (b) The union’s giant component against the available holdout. (c) The same on Enveda-180 alone. 

<span data-e style="font-weight:bold">Consequences for <span data-e style="font-style:italic">de novo</span> structure elucidation.</span>
Whether these observed effects achieve the aim of MCES-10 splits as envisioned by the original authors is doubtful &#91;<a href="#bib.bib1">4</a>, <a href="#bib.bib10">8</a>&#93;. Holdout compounds remain structurally distinct, but that distinction now arrives partly through molecular mass. Because fragmentation complexity grows with molecular size, the benchmark conflates structural out-of-distribution generalization with extrapolation across mass and fragmentation regime, a difficulty imposed by the splitting procedure rather than by structural novelty.

<span data-e style="font-weight:bold">Limitations.</span>
Both experimental libraries used in this study contain meaningful biases in their compound-mass distributions. These biases are complementary (e.g., Enveda is relatively narrow and skewed toward lighter compounds) but benchmarking on more regular mass distributions would be preferable. However, our goal is to evaluate MCES under realistic deployment conditions for MS/MS prediction, which requires reflecting the experimental libraries currently available. Public MS/MS datasets have only recently entered the <code data-m>10^{5}</code>-compound regime &#91;<a href="#bib.bib3">19</a>, <a href="#bib.bib15">21</a>&#93;: broader benchmarking would therefore require non-open datasets or synthetic libraries (Appendix <a href="#A6">F</a>).

<a id="S4"></a>

## 4 Conclusion

We introduce an exact, scalable extension of myopic MCES that reduces the public-union problem to <code data-m>1.15\times 10^{7}</code> integer programs, 0.04% of all molecular pairs, while preserving a lossless connected-component partition.
Applying it at scale reveals that MCES-10 is not invariant to dataset size: as libraries grow, percolation collapses the achievable holdout and enriches the survivors in high molecular mass.
Splits built for <span data-e style="font-style:italic">de novo</span> elucidation benchmarks now conflate structural novelty with extrapolation across molecule size and fragmentation regime.
This may not be specific to MCES,
as percolation follows from single-linkage thresholding of any distance,
and the mass bias from thresholding on an <span data-e style="font-style:italic">absolute</span> one.
A fixed threshold therefore does not define a fixed benchmark,
but one that drifts with the size of the library it is applied to.
Crucially, a main premise of molecular machine learning is that
such an increase in library size and broader coverage of chemical space improves model generalization.
However, the measurement of this generalization improvement is increasingly impacted as the holdout size decreases and its mass bias increases.
The existing benchmark procedure therefore does not provide an invariant measure of this generalization improvement as today’s chemical libraries grow in size.
Instead, structure-disjoint benchmarks must adopt criteria whose meaning is stable under scale.

<a id="S5"></a>

## 5 Acknowledgments &amp; Disclosure of Funding

We thank all members of Matterworks, Inc. for their advice and help on completing this work.
All authors of this work are employees or shareholders of Matterworks, Inc.

<a id="bib"></a>

## Use of large language models

Claude Opus 5 was used to aid in writing and implementation of code, including the vectorized bound cascade, the dispatch harness, and the plotting scripts that render figures from computed results. It was also used for copy-editing and prose polishing of the manuscript.

<a id="A1"></a>

## Appendix A The distance and the bounds

<a id="A1.SS1"></a>

### A.1 The distance

A molecule is its heavy-atom graph: vertices are heavy atoms carrying an element label, edges are bonds carrying a weight <code data-m>w(e)</code> (single <code data-m>1</code>, aromatic <code data-m>1.5</code>, double <code data-m>2</code>, triple <code data-m>3</code>). <code data-m>W(G)</code> represents the total bond weight. <a href="#bib.bib10">Kretschmer et al. &#91;8&#93;</a> define:

<a id="A1.E1"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>d(A,B)=W(A)+W(B)-2\,W\bigl(\mathrm{MCES}(A,B)\bigr)</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(1)</td></tr></tbody>
</table>

where the maximum-weight common edge subgraph is taken over correspondences between the two graphs induced by an injective, element-preserving partial map on atoms, and a matched bond pair contributes <code data-m>\min(w_{A},w_{B})</code>. They also give an equivalent edit-distance form, which is the one used below. Such a map pairs up
some bonds and leaves the rest unmatched, and

<a id="A1.E2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>d(A,B)\;=\;\min\Big[\underbrace{\textstyle\sum_{\text{unpaired}}w}_{\text{bonds present in one molecule only}}\;+\;\underbrace{\textstyle\sum_{\text{paired}}|w_{A}-w_{B}|}_{\text{bonds present in both, differing in order}}\Big]</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(2)</td></tr></tbody>
</table>

minimized over all such maps. The two agree termwise via <code data-m>a+b-2\min(a,b)=|a-b|</code>.
Equation <a href="#A1.E2">2</a> is what the bounds lower-bound and what the integer program minimizes.

Two conventions matter for what follows. Bond weights are read after the standardization pipeline (Appendix <a href="#A4.SS2">D.2</a>), with aromaticity perceived identically for both inputs; otherwise a kekulized and an aromatic encoding of the same ring would give <code data-m>d(A,A)\neq 0</code>. And every weight is a multiple of <code data-m>\tfrac{1}{2}</code>, so all three bounds are exactly representable in binary floating point and the strict comparisons below carry no tolerance.

<a id="A1.SS2"></a>

### A.2 The three vectorized bounds

A bound is <span data-e style="font-style:italic">admissible</span> if it never exceeds <code data-m>d</code>; a pair is discarded only when a bound proves <code data-m>d\geq T</code>, so an overstatement would drop a genuinely near pair and leak. Each bound below is admissible because it lower-bounds the edit cost of <span data-e style="font-style:italic">every</span> correspondence, maximal or not, and hence of the minimizing one.

<a id="A1.SS2.SSS0.Px1"></a>

#### 1. Total bond weight, <code data-m>|W(A)-W(B)|</code>.

Splitting both totals by the correspondence and applying the triangle inequality (weights are non-negative, so the unmapped sums need no absolute value) bounds <code data-m>W(A)-W(B)</code> by the edit cost. Evaluated as a range query: with <code data-m>W</code> sorted once, all partners of <code data-m>i</code> within <code data-m>T</code> form a contiguous slice located by two binary searches, so this stage never materializes a per-pair value.

<a id="A1.SS2.SSS0.Px2"></a>

#### 2. Per-class bond-weight imbalance, <code data-m>\sum_{\ell}|a_{\ell}-b_{\ell}|</code>.

Let the class of a bond be the <span data-e style="font-style:italic">unordered</span> pair of its endpoint element labels, and <code data-m>a_{\ell}</code>, <code data-m>b_{\ell}</code> the total weight of each molecule’s bonds in class <code data-m>\ell</code>. Element labels are preserved by the correspondence, so a bond can only be matched within its own class; unorderedness is needed because a bond may be matched with its endpoints exchanged. The edit cost therefore splits into independent per-class problems, and bound 1 applied within each class gives <code data-m>|a_{\ell}-b_{\ell}|</code>. Summing proves admissibility. The same argument shows <code data-m>|W(A)-W(B)|\leq\sum_{\ell}|a_{\ell}-b_{\ell}|</code>, so bound 2 is strictly stronger. Bound 1 is just faster, being a range query.

The class label must contain nothing the correspondence fails to preserve, and refining it can only raise the computed value, so an inadmissible label fails silently, in the leaking direction. Bond order is the tempting case, since a matched pair is explicitly allowed to cost <code data-m>|w_{A}-w_{B}|&gt;0</code>. Table <a href="#A1.T1">1</a> shows the failure on benzene and cyclohexane. Atom degree is also inadmissible for the same reason, as an atom’s degree in the common subgraph is generally lower than its parent.

<a id="A1.T1"></a>

Table 1: <span data-e style="font-weight:bold">Bond order must not enter the class label.</span> Benzene and cyclohexane have the same six-carbon skeleton and differ only in bond order, so their true distance is <code data-m>3.0</code>: match all six bonds, each costing <code data-m>|1.5-1.0|=0.5</code>. Under the correct label both molecules occupy the single class C-C, their totals meet, and the bound is exactly <code data-m>d</code>. Folding bond weight into the label splits them into disjoint classes in which each molecule holds zero weight in the other’s, so the <code data-m>l_{1}</code> sum accumulates where it should cancel, overstating <code data-m>d</code> five-fold. Any threshold in <code data-m>(3,15]</code> would then discard a pair at distance <code data-m>3</code>.

<a id="A1.T1.5"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">endpoint elements</th>
<th colspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">elements <code data-m>+</code> bond weight</th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;]">class</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">C-C</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">C-C:1.5</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">C-C:1.0</th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">benzene <code data-m>a_{\ell}</code></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>9.0</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>9.0</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>0.0</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">cyclohexane <code data-m>b_{\ell}</code></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>6.0</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>0.0</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>6.0</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>|a_{\ell}-b_{\ell}|</code></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>3.0</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>9.0</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>6.0</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">bound <code data-m>\sum_{\ell}|a_{\ell}-b_{\ell}|</code></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\mathbf{3.0}</code></td>
<td colspan="2" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\mathbf{15.0}</code></td></tr>
</tbody>
</table>

<a id="A1.SS2.SSS0.Px3"></a>

#### 3. Per-element weighted-degree sequences, filter1.

For each element, take the weighted degrees (<code data-m>\deg(u)=\sum_{e\ni u}w(e)</code>) of that element’s atoms in each molecule, sort both descending, zero-pad to a common length, and sum the <code data-m>l_{1}</code> distances across elements; halve the total. Two facts make this admissible. A bond edit perturbs the weighted degree of at most two atoms, so the total degree discrepancy between corresponding atoms is at most twice the edit cost, and the factor of <code data-m>\tfrac{1}{2}</code> is exactly the handshake identity <code data-m>\sum_{u}\deg(u)=2W(G)</code>, correcting for each bond being counted at both endpoints. Sorting both sequences in the same direction is the optimal one-dimensional coupling, so the computed value is a <span data-e style="font-style:italic">minimum</span> over pairings rather than the cost of one arbitrary alignment; the zero-padding makes a partial matching, in which an unmatched atom pays its full degree, equivalent to a perfect one. For the vectorized re-implementation we are careful that (1) both sequences are sorted in the <span data-e style="font-style:italic">same</span> direction (opposite directions maximize <code data-m>l_{1}</code> instead) and (2) elements are kept separate (pooling is still admissible, since a larger feasible set lowers the minimum, but is strictly weaker).

<a id="A1.SS2.SSS0.Px4"></a>

#### The bounds are incomparable.

Neither of bounds 2 and 3 dominates the other, so both run. For benzene vs. cyclohexane all three give <code data-m>d=3.0</code>; for CCO vs benzene, bound 2 gives <code data-m>d=9.0</code> while filter1 gives <code data-m>8.0</code>. Pairs where filter1 wins also occur.

The entire bound cascade is checked exhaustively over the MassSpecGym distance matrix to ensure validity (see Appendix <a href="#A3">C</a>).

<a id="A2"></a>

## Appendix B The pipeline

The numbers in this section are for the full public union at <code data-m>T=10</code> unless stated otherwise. The bounds themselves are Appendix <a href="#A1.SS2">A.2</a>.

<a id="A2.SS1"></a>

### B.1 Candidate generation

The three vectorized bounds are evaluated over all <code data-m>\binom{N}{2}</code> pairs without ever materializing them. Bond weights <code data-m>W</code> are sorted once; for each structure <code data-m>i</code> the partners satisfying <code data-m>|W(A)-W(B)|&lt;T</code> form a contiguous slice of that order, located by two binary searches, so bound 1 is a range query rather than a comparison. Only the pairs inside those bands are enumerated, and bounds 2 and 3 are applied to them as batched array operations, bound 3 against a zero-padded per-element degree matrix. On the union the three stages reduce <code data-m>25{,}921{,}254{,}205</code> pairs to <code data-m>18{,}525{,}485{,}344</code>, then <code data-m>3{,}634{,}287{,}497</code>, then <code data-m>3{,}351{,}843{,}806</code> candidates (<code data-m>12.93\%</code>).

Each surviving pair is assigned to one of <code data-m>20</code> buckets by its filter1 value, in steps of <code data-m>0.5</code> from <code data-m>0</code> to <code data-m>9.5</code>. There is no bucket at 10 as filter1 is a lower bound and the near test is strict, so a value of exactly <code data-m>T</code> already proves <code data-m>d\geq T</code> and the pair is discarded. Candidates are written to disk per bucket in shards, so the working set is one shard rather than the whole candidate array.

<a id="A2.SS2"></a>

### B.2 Dispatch

Buckets are walked in ascending order, with the cheapest bound first, and the bucket is consumed in blocks. Before a block is dispatched, every pair in it is tested against a union-find over <span data-e style="font-style:italic">proven-near</span> edges, and pairs whose endpoints already share a component are skipped. The block is then solved in parallel, and its merges applied afterwards, so every skip test within one block sees the same forest. That snapshot property is what allows the test to be a single batched root chase rather than a per-candidate find; moving a merge inside the skip loop would make the batched form skip fewer pairs than the scalar form, i.e. change the solve set. On the union the skip removes <code data-m>3{,}277{,}225{,}708</code> of the <code data-m>3{,}351{,}843{,}806</code> candidates (<code data-m>97.77\%</code>), leaving <code data-m>74{,}618{,}098</code> dispatched pairs (Table <a href="#A2.T2">2</a>).

Ascending-bound order is a throughput heuristic, but not a correctness requirement. It forms components early and so makes more later pairs skippable. Its effect is visible per bucket: the first two buckets skip nothing at all, because no components exist yet, and the last skips <code data-m>96.5\%</code> (Figure  <a href="#A2.F4">4</a>).

Block size trades skip quality against parallelism, since pairs inside one block cannot benefit from each other’s results. Measured on this codebase, the end-to-end saving is <code data-m>6.45\times</code> at block size 1, <code data-m>6.27\times</code> at 50,000 and <code data-m>5.01\times</code> at 1,000,000; the runs reported here used 2,000,000, chosen for worker occupancy at 240 processes.

<a id="A2.T2"></a>

Table 2: The pipeline on the public spectral union, <code data-m>N=227{,}690</code>, <code data-m>T=10</code>. What each test removes. Stage 1 and 2 are vectorized bounds that we introduce; Stage 3 is a vectorized version of filter1; Stage 4 is our union-find based skipping we introduce; Stage 5 is the per-pair neighborhood bound (filter2), applied immediately before the solver. 99.956% of pairs are pruned before ever touching a solver.

<a id="A2.T2.11"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_tt&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Test</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Pairs removed</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Pairs left</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Saving</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_t&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">all pairs <code data-m>\binom{N}{2}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">—</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25,921,254,205</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">—</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td colspan="5" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><em><span data-e style="font-style:italic">vectorized, over all pairs</span></em></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">1</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">total bond weight</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">7,395,768,861</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">18,525,485,344</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>1.40\times</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">2</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">per-class weight imbalance</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">14,891,197,847</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">3,634,287,497</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>5.10\times</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">3</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">per-element degree sequences</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">282,443,691</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">3,351,843,806</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>1.08\times</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td colspan="5" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><em><span data-e style="font-style:italic">per pair</span></em></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">4</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">endpoints already co-clustered</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">3,277,225,708</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">74,618,098</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>\mathbf{44.92\times}</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;]">5</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">neighbourhood bound, per pair</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">63,141,783</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11,476,315</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>6.50\times</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">end to end</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">25,909,777,890</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">11,476,315</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>\mathbf{2{,}259\times}</code></td></tr>
</tbody>
</table>

<a id="A2.F4"></a>

<img src="assets/4686449587-fig_buckets.svg" alt="Figure asset" />

Figure 4: <span data-e style="font-weight:bold">Both per-pair reductions strengthen along dispatch order.</span> Candidates are dispatched cheapest-first, in ascending order of their vectorized bound. Together they concentrate integer programs to the cheaper end of the dispatch order, which is also the end that builds components. The last 4 buckets hold 31.8% of dispatched pairs but only 3.0% of the programs. (a) The union-find skip cannot skip at all in the first few buckets as no components exist yet, but removes 96% of the last bucket, because by then the giant has absorbed most of the library and a candidate’s endpoints are usually already connected. (b) The per-pair bound’s rejection rate climbs because a pair whose weaker bound already sits near <code data-m>T</code> is exactly the pair a stronger bound most easily pushes past. It rises from skipping 2.5% of pairs to 99.8% of them

<a id="A2.SS3"></a>

### B.3 The per-pair solver

A dispatched pair is first tested against filter2, the neighborhood bound of <a href="#bib.bib10">Kretschmer et al. &#91;8&#93;</a> which is computed through a bipartite matching and does not vectorize over <code data-m>10^{10}</code> pairs; it is therefore applied here, per pair, and nowhere earlier. It proves <code data-m>63{,}141{,}783</code> of the <code data-m>74{,}618{,}098</code> dispatched pairs far (<code data-m>84.62\%</code>) without an integer program, leaving <code data-m>11{,}476{,}315</code> programs actually constructed.

We use myopic-MCES’s integer program unmodified &#91;<a href="#bib.bib10">8</a>&#93;. The property we rely on is that when a threshold is set the program carries it as the hard constraint <code data-m>\sum_{e}w_{e}c_{e}\leq T</code> on the objective, so its feasible region is exactly the set of correspondences of cost at most <code data-m>T</code>: an integer-feasible solution witnesses <code data-m>d\leq T</code> even when optimality is unproven, and a proof of infeasibility witnesses <code data-m>d&gt;T</code>. It is given a 5s wall-clock budget and solved in process by HiGHS with threads=1 and <span data-e style="font-weight:bold">presolve disabled</span>. Presolve is off for correctness, as on threshold-constrained instances stock HiGHS reports infeasible for pairs that are demonstrably near. Since infeasible is read here as a proof of far-ness, we disable it as it would be a leak.

Three exits are possible for the solver: <span data-e style="font-weight:bold">(1) Optimal.</span> The program proves an optimum, giving <code data-m>d</code> exactly. <span data-e style="font-weight:bold">(2) Infeasible.</span> The program proves no correspondence achieves cost <code data-m>\leq T</code>, hence <code data-m>d&gt;T</code>. This is a proof of <em><span data-e style="font-style:italic">far</span></em>, not an undecided outcome, and most programs end this way (Table <a href="#A2.T3">3</a>). <span data-e style="font-weight:bold">(3) Timeout.</span> A budget expiry is reported as a single outcome by the solver, but it covers two cases that change what is resolved. If the search holds a solution whose optimality is unproven, that solution is a valid correspondence of cost at most <code data-m>T</code>, so the pair is certified near. If it ends having no solution at all, no proof of verdict is exhibited and the pair is merged near, in the leakage safe direction.

<a id="A2.T3"></a>

Table 3: <span data-e style="font-weight:bold">The exit outcomes of the 11,476,315 pairs that survived every pruning measure.</span> Infeasibility proves farness, by construction of the program. The near verdicts form a graph of 744,758 edges, of which 220,598 merge components and 524,160 close cycles, for a total of 7,092 clusters with a giant of 217,440 (95.50%). The dispatch stage took 3,813 core hours, against 58,901 for myopic-MCES under MassSpecGym’s settings. 

<a id="A2.T3.5"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">How the integer program terminates</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Programs</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Share</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Verdict</span></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">proves infeasibility</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">10,531,154</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>91.76\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">far</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">proves an optimum, <code data-m>d\geq T</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">200,403</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>1.75\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;]">far</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">proves an optimum, <code data-m>d&lt;T</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">689,280</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>6.01\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;]">near</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">budget expires, unproven solution</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2,415</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>0.02\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;]">near</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">budget expires, no solution found</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">53,063</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>0.46\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_left&#x27;]">near, conservatively</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">total</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">11,476,315</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>100\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]"></td></tr>
</tbody>
</table>

<a id="A2.SS4"></a>

### B.4 The edge rule and re-solving timeouts

A pair is near if and only if it timed out, or was solved exactly with <code data-m>d&lt;T</code>. Undecided pairs are banked near because the two errors are not symmetric: wrongly separating a near pair leaks, whereas wrongly merging a far pair only costs holdout.

Because a timed-out pair is banked near, a reported giant fraction is an <span data-e style="font-style:italic">upper</span> bound. Timeouts can be recovered exactly from the banked rows and re-solved at a longer budget. These timed-out edges mostly do not change the partition: by contracting the proven-near edges first, a timeout whose endpoints already share a proven component cannot change the partition however it resolves. We find that on the union it leaves 3,265 of 55,478 timeouts (5.89%) to be re-solved. Solving these to completion moves the giant from 95.4983% to 95.3441% (0.154 percentage points), and the mass AUC from 0.8810 to 0.8853 (+0.0043).

<a id="A2.SS5"></a>

### B.5 Every rung and its lower bound

A timed-out pair is banked near so every giant fraction is an upper bound, and the timeout count does grow with library size (Table <a href="#A2.T4">4</a>). What governs the interval is not how many pairs timeout but how many of them bridge two <span data-e style="font-style:italic">proven</span> components; the rest cannot change the partition however they resolve. Both ends come from the same banked verdicts with no further solving. The upper end treats every timeout as near, which is what we report; the lower end treats every timeout as far, which is the leaky assignment; these two bound the possible size of the giant component.

The interval never exceeds <code data-m>0.58</code> percentage points, so the trend is not an artifact of a budget that bites harder at scale. It also survives the pessimistic reading: taking the lower end at every rung, the giant still climbs monotonically from <code data-m>63.02\%</code> to <code data-m>95.33\%</code>.

<a id="A2.T4"></a>

Table 4: <span data-e style="font-weight:bold">Every rung of the ladder is bounded.</span> Timeout counts grow with <code data-m>N</code> while the interval does not. The public union at <code data-m>T=10</code>; rungs with several seeds are averaged and the interval is the widest of them.

<a id="A2.T4.3"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>N</code></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">timeouts</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">giant, all far</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">giant, all near</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">interval</th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>10{,}000</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>993</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>63.02\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>63.45\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>0.58</code> pp</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>20{,}000</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>2{,}587</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>76.89\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>77.13\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>0.30</code> pp</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>40{,}000</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>5{,}652</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>86.08\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>86.22\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>0.17</code> pp</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>80{,}000</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>12{,}764</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>91.31\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>91.38\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>0.08</code> pp</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>160{,}000</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>32{,}198</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>94.41\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>94.51\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>0.17</code> pp</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>227{,}690</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>55{,}478</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>95.33\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>95.50\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>0.17</code> pp</td></tr>
</tbody>
</table>

<a id="A2.SS6"></a>

### B.6 The pipeline computes the dense partition

Clusters are the connected components of the near graph, so it suffices that neither pruning step removes a near edge that could change those components. Every bound is a lower bound on <code data-m>d</code>, so a bound reaching <code data-m>T</code> proves <code data-m>d\geq T</code> and the pair is far. All three tests are strict and no near pair is ever discarded. The union-find skip removes a pair only when its endpoints already lie in one component of the <span data-e style="font-style:italic">confirmed-near</span> graph, which tracks edges that are <span data-e style="font-style:italic">proven</span> near. An edge created by a solver timeout is not confirmed, so no pair is ever skipped on the unresolved verdict. This is also what makes the timeout re-solve of Appendix <a href="#A2.SS4">B.4</a> sound, as the timeouts that could still matter are exactly those bridging two proven components.

The pruning is lossless, and keeps the same leakage guarantee. The partition is therefore exactly the one a dense computation over all <code data-m>\binom{N}{2}</code> pairs would produce, <span data-e style="font-style:italic">given the same solver configuration</span>. This gives an upper bound on the giant component. Appendix <a href="#A2.SS5">B.5</a> bounds it at every scale, and Appendix <a href="#A3">C</a> settles it outright on MassSpecGym: re-solving until nothing is left unproven recovers their published partition exactly.

<a id="A2.SS7"></a>

### B.7 Redundant solves, and speedup reliance on percolation

The near graph is not a forest. On the union, 744,758 near verdicts produce only 220,598 merges, and so 70.4% of near edges close cycles rather than connect anything. The skip is tested when a pair is <span data-e style="font-style:italic">dispatched</span>, not when it returns, and a block is solved in parallel, so two pairs in one block can come back near across the same cut while only the first merges. The merging edges are therefore not a <span data-e style="font-style:italic">minimum</span> spanning forest: dispatch orders by filter1
bucket rather than by true distance, and a bucket spans a range of distances, so the forest actually built has total weight <code data-m>1,345,783.5</code> against <code data-m>1,124,467.0</code>, 19.7% heavier. Neither fact affects the partition, which does not depend on which spanning forest is found.

Union-find admits at most <code data-m>N-1</code> merges on any corpus, and here 220,598 of a possible 227,689 are used (96.9%). That near-saturation is equivalently percolation, and it is also precisely what makes union-find skipping fast. The skip’s saving grows because the giant grows, and so the method is fastest exactly on the libraries where the split is least usable. The redundancy is pure waste (524,160 solves that change nothing about the partition), and a smaller dispatch block would recover part of it at the cost of parallelism; we did not tune it.

<a id="A3"></a>

## Appendix C Validation against MassSpecGym

MassSpecGym publishes an all-pairs myopic-MCES matrix over its 34,731 structures (603,103,815 pairs), used here as an external oracle. Its entries carry the same three-way semantics as ours: below the threshold is an exact distance, exactly 10.0 is the integer program returning infeasible, larger is whatever bound proved the pair.

<a id="A3.SS0.SSS0.Px1"></a>

#### Bounds and dispatcher.

Substituting the matrix for the solver isolates everything but the integer program. Exhaustively over the full set, every one of the 1,710,273 below-threshold entries survives the cascade, with zero dropped. The union-find partition is identical to resolving every candidate.

<a id="A3.SS0.SSS0.Px2"></a>

#### Partition.

At the 5s budget our partition is coarser, as the conservative rule requires: 7,659 clusters and a giant of 23,427 against their 7,770 and 22,768. Resolving the 13,437 bridging timeouts without a budget yields 731 near and 12,706 far, with none left unproven. The partition is then <span data-e style="font-style:italic">identical</span> to MassSpecGym’s at <code data-m>7{,}770</code> and a giant of <code data-m>22{,}768</code>. Across the <code data-m>125{,}803</code> pairs we prove near, none is recorded at or above the threshold by them, and across the <code data-m>25{,}272</code> we prove far, none is recorded below it, and their distances are bit-identical.

<a id="A3.SS0.SSS0.Px3"></a>

#### Bound equivalence.

Admissibility is a property of a bound and is proved in Appendix <a href="#A1.SS2">A.2</a>; agreeing with the published <span data-e style="font-style:italic">implementation</span> is a property of the code. Our vectorized filter1 was checked differentially against myopic-mces’s on 500,000 pairs drawn uniformly from the union, from our packed descriptors on one side and the networkx graphs on the other. The two agree exactly on every pair, maximum absolute difference of 0, over bound values from 0 to 89.

<a id="A3.SS0.SSS0.Px4"></a>

#### The myopic-MCES baseline.

Myopic-MCES has no candidate generation and no dispatch skip, so splitting a library with it means calling its distance function on every pair. Its cost was measured, by timing the published function on <code data-m>300{,}000</code> pairs drawn uniformly from the union with the solver configured as ours: <code data-m>13.844\pm 0.108</code> ms per call, or <code data-m>100{,}774</code> core-hours over the union’s <code data-m>2.59\times 10^{10}</code> pairs. MassSpecGym builds its splits with always&#95;stronger&#95;bound=False, which computes filter1 first and short-circuits when it already exceeds <code data-m>T</code>; that is <code data-m>8.180</code> ms per call and <code data-m>58{,}901</code> core-hours. Dispatch counts were measured per rung over <code data-m>5\times 10^{6}</code> sampled pairs, anchored by an exhaustive enumeration of all <code data-m>49{,}995{,}000</code> pairs at <code data-m>N=10{,}000</code> which the sample reproduces to <code data-m>0.091\%</code>: a near-constant <code data-m>3.00</code>–<code data-m>3.11\%</code> of pairs across a <code data-m>23\times</code> range in <code data-m>N</code>, hence <code data-m>N^{2.01}</code> against <code data-m>N^{0.93}</code> for ours, and <code data-m>803{,}175{,}246</code> programs against <code data-m>11{,}476{,}315</code> at the full union.

<a id="A4"></a>

## Appendix D Experimental details

<a id="A4.SS1"></a>

### D.1 Compound sets.

Structures were drawn from two public spectral-library deposits, SpectraVerse 1.0.1 &#91;<a href="#bib.bib2">18</a>&#93; (Zenodo 10.5281/zenodo.17252773) and Enveda-180 &#91;<a href="#bib.bib3">19</a>&#93; (Zenodo 10.5281/zenodo.21346580).

<span data-e style="font-weight:bold">Exactly one field is read from each deposit.</span> From SpectraVerse we take the SMILES field; from Enveda-180 we take smiles, discarding null rows. Only unique entries are taken, so a structure measured under many adducts, collision energies, or instruments enters once (molecular splitting is invariant to these). Nothing else is consumed: no peak lists, precursor masses, adducts, collision energies, instrument or ionization metadata, retention or ion-mobility values, compound names, or database identifiers. This study needs only the structure set.

Two further quantities are <span data-e style="font-style:italic">derived</span> from that column and used downstream. The canonical SMILES produced by standardization is the identity key on which the union is deduplicated. The heavy-atom graph parsed from it is the sole input for the distance (Appendix <a href="#A1.SS1">A.1</a>). Monoisotopic exact mass, reported throughout the paper, is computed from the standardized structure from RDKit.

<a id="A4.SS2"></a>

### D.2 Standardization

The criterion reads the heavy-atom graph, so any difference in how a compound is <span data-e style="font-style:italic">recorded</span> is a difference in its distance. This matters because the two deposits were curated independently and record the same compound under different registration conventions. A pair of records that standardization would collapse but does not is a harmless duplicate: two encodings of one compound at <code data-m>d=0</code> merge and cost little holdout, but an encoding difference large enough to reach <code data-m>T</code> certifies two records of the same compound <span data-e style="font-style:italic">far</span>, and they are then free to land on opposite sides of the split. That is precisely the leakage the split exists to prevent, and it is not a small effect. Salt forms are the clear case, since a disconnected counter-ion contributes its entire bond weight as unpaired: chloride carries none, but maleate carries <code data-m>10.0</code>, tartrate <code data-m>11.0</code>, and citrate and besylate <code data-m>14.0</code>, each at or beyond <code data-m>T=10</code> on its own. A free base and its tartrate salt would therefore be proven far by bound 1 alone, without a solver ever seeing them.

Stereochemistry is invisible to an element-labeled graph, so stereoisomeric records already sit at <code data-m>d=0</code>; stripping it removes duplicate nodes and computations rather than changing any verdict. Tautomer and aromaticity conventions must be applied to both inputs for the reason given in Appendix <a href="#A1.SS1">A.1</a>: a kekulized and an aromatic encoding of one ring would otherwise give <code data-m>d(A,A)\neq 0</code>.

We re-purpose SpectraVerse’s own step2-3&#95;standardization.py pipeline so that compound identity in this study matches theirs. In order: SMILES are stripped and then the base SMILES is parsed; stereochemistry removed; sanitized and explicit hydrogens dropped; rdMolStandardize.Cleanup disconnects metals and performs reionization, followed by FragmentParent, to desalt; charge-separated sulfur and phosphorus bonds are repaired; charges are neutralized by Uncharger, then nine SMARTS patterns covering imidazoles, amines, carboxylates and alcohols, thiols, sulfonamides, enamines, tetrazoles, sulfoxides, and amides, then by Uncharger again; sanitized; tautomers canonicalized with TautomerEnumerator; and finally round-tripped through canonical non-isomeric SMILES, since Canonicalize can leave an implicit-hydrogen state that differs from a freshly parsed molecule.

<a id="A4.SS3"></a>

### D.3 The rung grid

Each arm is measured on a ladder of library sizes. A rung at size <code data-m>n&lt;N</code> is a uniform sample without replacement of <code data-m>n</code> structures from that arm’s pool, drawn with numpy.random.default&#95;rng(1000 + s) for seed index <code data-m>s</code> and then sorted, so a rung is reproducible from its arm and seed alone. Rungs at the full library size involve no sampling.

<a id="A4.T5"></a>

Table 5: <span data-e style="font-weight:bold">Every run reported.</span> Seeds are <code data-m>1000+s</code> for <code data-m>s</code> in the listed range; a full-library rung is unsampled and unseeded. All runs use <code data-m>T=10</code>, a <code data-m>5</code> s per-program budget, 240 workers and a dispatch block of <code data-m>2{,}000{,}000</code>, except the threshold sweep as noted.

<a id="A4.T5.3"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">Arm</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">Pool</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">Rungs <code data-m>n</code></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">Seeds <code data-m>s</code></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">Public union</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">227,690</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]">10,000 / 20,000 / 40,000</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>0,1,2</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">80,000 / 160,000</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>0,1</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">227,690 (full)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">—</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">Enveda-180 alone</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">183,476</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">10,000 / 20,000 / 40,000</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>0,1,2</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]">80,000 / 160,000</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><code data-m>0,1</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_bb&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_border_bb&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">183,476 (full)</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_border_bb&#x27;]">—</td></tr>
</tbody>
</table>

<a id="A4.SS3.SSS0.Px1"></a>

#### Each rung is solved from scratch.

No rung is obtained by restricting a larger run’s output, and none can be. The banked verdicts are a <span data-e style="font-style:italic">spanning</span> structure: the dispatch skip never solves a pair whose endpoints are already connected, so a smaller set of structures may need edges that were never proven in the near graph of the full library. Restricting would therefore under-count near edges, and always in the leaking direction.

<a id="A4.SS4"></a>

### D.4 Run configuration

Every split in this paper uses the same solver settings: threshold <code data-m>T=10</code> (the value MassSpecGym adopts, varied only in Appendix <a href="#A5.SS1">E.1</a>), a <code data-m>5</code> s wall-clock budget per integer program, HiGHS in process with threads=1 and presolve disabled for the correctness reason in Appendix <a href="#A2">B</a>, and timed-out pairs banked near. Candidates are bucketed into <code data-m>20</code> bins of width <code data-m>0.5</code> on filter1 and dispatched cheapest-first in blocks of <code data-m>2{,}000{,}000</code> across 240 worker processes. The full-union run at these settings takes <code data-m>57{,}193</code> s of wall clock (<code data-m>15.89</code> h).

Two quantities are reported throughout. <span data-e style="font-style:italic">Achievable holdout</span> is <code data-m>1-g/N</code> for a giant component of <code data-m>g</code> structures: the giant is indivisible, so this is the largest evaluation set the cluster structure could ever permit, whatever assignment procedure is applied afterwards. <span data-e style="font-style:italic">Mass holdout AUC</span> is the Mann–Whitney statistic for monoisotopic exact mass separating the giant from its complement; <code data-m>0.5</code> is no mass difference, and higher means the compounds outside the giant are heavier.

<a id="A4.SS5"></a>

### D.5 The COCONUT arm

The third library of Appendix <a href="#A6">F</a> draws on the COCONUT 09-2024 dump &#91;<a href="#bib.bib20">22</a>&#93;, Zenodo record 13692394, standardized by the identical pipeline. One filter is applied to it: structures at or above <code data-m>1000</code> Da are dropped, since the study concerns small-molecule spectrum-to-structure prediction and instruments in these deposits rarely operate above that mass. No structural filter is applied to any source.

SpectraVerse’s 44,240 structures are held fixed and the 183,450 structures Enveda-180 contributes exclusively to the union are replaced by the same number drawn uniformly from the filtered COCONUT pool, with seed 20260820. The result is a library of the same size as the public union, differing from it in exactly one respect. Its rungs are random subsamples on the same grid as the main ladder rather than nested prefixes, so a comparison at matched <code data-m>n</code> is like-for-like.

<a id="A4.SS6"></a>

### D.6 Hardware and software

One machine, 384 cores, 1,511 GB RAM; splits computed using 240 worker processes and the measurement sweeps of Appendix <a href="#A3">C</a> used 220. Python 3.10.12, NumPy 2.2.6, RDKit 2026.03.4, PuLP 3.3.2, highspy 1.15.1, myopic-mces 1.2.2.

<a id="A5"></a>

## Appendix E The size filter is the criterion

Bound 1 (i.e. total bond weight) additionally gives us a characterization for which molecules can be linked at all. Since <code data-m>|W(A)-W(B)|</code> lower-bounds <code data-m>d</code>, any pair whose total bond weights differ by <code data-m>T</code> or more is far, so a molecule’s possible partners lie in a window of <span data-e style="font-weight:bold">fixed absolute width <code data-m>2T</code></span> around its own bond weight. For a molecule with <code data-m>W=14</code> that window spans <code data-m>\pm 71\%</code> of its own weight, while at <code data-m>W=83</code> it spans <code data-m>\pm 12\%</code>. This allows us to formulate an exact factorization of the chance that a uniformly drawn library member is near a given molecule:

<a id="A5.E3"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>P(\text{near})\;=\;\underbrace{P(\text{in band})}_{\text{composition}}\;\times\;\underbrace{P(\text{near}\mid\text{in band})}_{\text{criterion}},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(3)</td></tr></tbody>
</table>

where the two factors answer different questions. The first asks how many molecules happen to sit at a similar weight, which is a property of the library composition. The second asks how many of those that are similar in weight, are actually near, which is the criterion itself: clearing <code data-m>d&lt;T</code> means sharing all but <code data-m>T</code> of the combined weight, so the relative tolerance <code data-m>T/2W</code> tightens as molecules grow.

<a id="A5.F5"></a>

<img src="assets/d1fad34cf7-fig_band.svg" alt="Figure asset" />

Figure 5: Probability that a uniformly drawn library member is near a molecule of the given total bond weight on MassSpecGym’s complete matrix, split by Equation <a href="#A5.E3">3</a>. Because of the fixed absolute width, the probability a library member has a near neighbor falls with total bond weight.

We evaluate these factors on MassSpecGym’s published all-pairs matrix rather than our own verdicts as that matrix is <span data-e style="font-style:italic">complete</span>, with every one of the 603,103,815 pairs carrying a distance, which makes the near-degree of every structure exact.

Over the range holding most of the library, <span data-e style="font-style:italic">composition</span> opposes the effect, but the criterion overwhelms it. This is the sense in which the bias follows from thresholding an absolute distance and no choice of library escapes it.

<a id="A5.SS1"></a>

### E.1 The collapse is a function of the chosen threshold

Everything reported at <code data-m>T=10</code> follows MassSpecGym’s choice. Since the mechanism above is that an <span data-e style="font-style:italic">absolute</span> threshold becomes a size filter, the threshold is the one parameter that should move the result, and it does. Re-running the full public union at <code data-m>T=5</code> with every other setting fixed:

<a id="A5.SS1.p2.1"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>T=10</code></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>T=5</code></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">clusters</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>7{,}092</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>85{,}602</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">giant</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>95.50\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>26.54\%</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">achievable holdout</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>4.50\%</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>\mathbf{73.46\%}</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">mass holdout AUC</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>0.881</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\mathbf{0.637}</code></td></tr>
</tbody>
</table>

<a id="A5.SS1.SSS0.Px1"></a>

#### A representative split.

At <code data-m>T=10</code> an 80/10/10 split does not exist. The giant holds <code data-m>95.5\%</code> of the library and is indivisible, so whichever fold receives it overshoots to <code data-m>95.5\%</code> whatever ratios are requested, and no assignment procedure can do better. At <code data-m>T=5</code> the giant is <code data-m>26.5\%</code>, the ratios become achievable, and folds can actually be shown. Routing whole clusters largest-first to the fold furthest below its target gives <code data-m>182{,}152</code> / <code data-m>22{,}769</code> / <code data-m>22{,}769</code> structures, which is <code data-m>0.800</code> / <code data-m>0.100</code> / <code data-m>0.100</code> to three decimal places.

The mass bias is largely gone from that split (Figure <a href="#A5.F6">6</a>a). Median exact mass is <code data-m>331.2</code> Da in train against <code data-m>343.1</code> Da in the holdout, a shift of <code data-m>11.9</code> Da, where the <code data-m>T=10</code> giant and its complement differ by <code data-m>122.1</code> Da.

<a id="A5.SS1.SSS0.Px2"></a>

#### What a threshold does and does not buy.

The construction guarantees that no cross-fold pair is within MCES <code data-m>T</code>. It does not guarantee the holdout is <span data-e style="font-style:italic">unfamiliar</span>, and those are different claims. Figure <a href="#A5.F6">6</a>b takes the maximum ECFP4 Tanimoto from each holdout compound to any training compound, for the largest evaluation set each threshold permits, against a random split of the same library at the same fold sizes.

Read together with the table, the panel prices the threshold on both axes at once. Lowering <code data-m>T</code> from <code data-m>10</code> to <code data-m>5</code> buys a factor of <code data-m>16</code> in achievable holdout and removes most of the mass bias, and costs novelty: the median max-Tanimoto rises from <code data-m>0.427</code> to <code data-m>0.566</code>, and the fraction of holdout compounds with a training neighbor above <code data-m>0.7</code> from <code data-m>4.1\%</code> to <code data-m>8.7\%</code>. Both remain far below the random control at <code data-m>0.648</code> and <code data-m>34.9\%</code>, so both thresholds are doing real work; <code data-m>T</code> chooses where on that curve to sit.

Lowering the threshold is not a free fix. <code data-m>T</code> defines <span data-e style="font-style:italic">near</span>, and therefore defines the leakage the split exists to prevent, so a lower threshold buys usability by weakening the guarantee: pairs at MCES distance 5 to 10, which at these molecular sizes can be a single ring substitution, become free to straddle folds. This is visible through the max-Tanimoto of the holdout to train. What neither threshold removes is the tail at Tanimoto <code data-m>1.0</code>. At <code data-m>T=10</code>, <code data-m>0.254\%</code> of the holdout (<code data-m>26</code> compounds) is fingerprint-identical to a training compound; at <code data-m>T=5</code>, <code data-m>0.154\%</code> (<code data-m>70</code> compounds).

<a id="A5.F6"></a>

<img src="assets/7d2d16cfde-fig_t5.png" alt="Refer to caption" />

Figure 6: <span data-e style="font-weight:bold">At a lower threshold a conventional split exists and is nearly mass unbiased, but its holdout is less novel.</span> (a) Train against holdout for an achievable 80/10/10 split of the public union at <code data-m>T=5</code>. Median mass is 331.2 Da against 343.1 Da, compared to a <code data-m>T=10</code>, where the giant component and the available holdout differ by 122.1 Da. (b) Maximum ECFP4 Tanimoto to any training compound. Medians are 0.427 at <code data-m>T=10</code>, 0.566 at <code data-m>T=5</code>, and 0.648 at random, so the stricter threshold does buy a novel holdout.

<a id="A5.SS2"></a>

### E.2 Where fingerprint and MCES disagree most

On MassSpecGym’s complete all-pairs matrix, 2,853 pairs attain ECFP4 Tanimoto
<code data-m>\geq 0.999</code> while being provably distant at MCES <code data-m>\geq 10</code>. These pairs span 953
structures across 129 disjoint families, a general property of the
representation rather than one pathological series. Their MCES distances run
from 11 to 109 (median 16), and <code data-m>43.5\%</code> of the pairs differ by an exact
multiple of CH<sub>2</sub>. Tetradecanoic and pentacosanoic acid are the clearest case
(Figure <a href="#A5.F7">7</a>a): eleven methylenes apart, yet fingerprint-identical,
with an MCES distance of 11, so a <code data-m>T=10</code> split is free to place them on
opposite sides.

The blind spot is one of counting. A fingerprint records a hashed set of
substructural environments, so molecules built from repeating units collapse onto the same bit vector.
Tetraethylene and octaethylene glycol are likewise fingerprint-identical,
despite sitting four ethylene oxide units and MCES 12 apart
(Figure <a href="#A5.F7">7</a>b). A further 3,599 pairs fall between Tanimoto 0.9 and 1.0 while remaining provably distant.
The most fingerprint-similar of these, at 0.9833, is a pair of quercetin
glycosides differing by a single hexose, 162.05 Da of added sugar, MCES 12
(Figure <a href="#A5.F7">7</a>c), and diphenylamine against its phenylenediamine
homologue reproduces the same failure in an aromatic system
(Figure <a href="#A5.F7">7</a>d).

<a id="A5.F7"></a>

<img src="assets/8cd595b5bd-fig_pairs.png" alt="Refer to caption" />

Figure 7: <span data-e style="font-weight:bold">Homologous pairs that are near-identical to ECFP4 yet provably distant
under MCES.</span> Green marks the maximum common edge subgraph; red marks the
unmatched bonds that constitute the MCES distance. (a) Tetradecanoic vs. pentacosanoic acid and (b) tetra- vs. octaethylene glycol are
fingerprint-identical (Tanimoto 1.000) despite MCES distances of 11 and 12;
(c) quercetin di- vs. triglycoside (Tanimoto 0.983, MCES 12) and
(d) diphenylamine vs. <code data-m>N,N^{\prime}</code>-diphenyl-<code data-m>p</code>-phenylenediamine (Tanimoto 0.923,
MCES 11) show the same repeat-unit blindness at high but sub-unit Tanimoto.

These are the exact failure modes that a split should prevent, and they leak through two distinct channels.

The premise of molecular networking is that structurally related molecules fragment similarly, yet spectral similarity is only a loose proxy for structural similarity &#91;<a href="#bib.bib24">23</a>, <a href="#bib.bib23">24</a>&#93;. The regime in which the proxy is most reliable is exactly the one these pairs occupy: a single additive modification on an otherwise intact scaffold, which leaves the core fragmentation ladder untouched and displaces the remaining peaks by a constant offset. A model trained on tetradecanoic acid has therefore already seen most of the spectrum that pentacosanoic acid produces. Splitting the two by MCES places a compound in the test fold whose fragmentation behavior the model was taught in training.

ECFP4 fingerprints are what the field has largely landed on as the intermediary prediction from spectra for retrieval or <span data-e style="font-style:italic">de novo</span>. MIST is a spectrum encoder trained to predict molecular fingerprints directly from spectra &#91;<a href="#bib.bib6">10</a>&#93;, and many recent state-of-the-art <span data-e style="font-style:italic">de novo</span> methods decode structures from a predicted fingerprint produced by an encoder of that lineage &#91;<a href="#bib.bib8">12</a>, <a href="#bib.bib9">13</a>, <a href="#bib.bib7">11</a>&#93;. For a fingerprint-identical pair split across folds, the encoder’s supervision target for the held-out molecule is bit-for-bit the vector it was trained to emit for the training molecule.

<a id="A6"></a>

## Appendix F A third library: SpectraVerse with COCONUT

Both arms in the main text draw on MS/MS reference deposits. It is fair to ask whether what we observe is peculiar to them, so we repeated the experiment on a third library assembled from a different source, and report it here as corroboration.

COCONUT &#91;<a href="#bib.bib20">22</a>&#93; is an open collection of natural products. SpectraVerse is itself enriched in natural products and small metabolites, a consequence of the molecules of interest for MS/MS, so the two cover broadly similar chemistry, and their mass distributions nearly coincide (Figure <a href="#A6.F8">8</a>).

The library is built by substituting the 183,450 structures contributed by Enveda-180 with a matched number of compounds randomly sampled from COCONUT. This allows us to apply the same rung grid, with random subsampling, thresholding at <code data-m>T=10</code>.

<a id="A6.F8"></a>

<img src="assets/51c21bf3e4-fig_coconut.png" alt="Refer to caption" />

Figure 8: <span data-e style="font-weight:bold">A natural-product library behaves the same way.</span> <span data-e style="font-weight:bold">(a)</span> Achievable holdout falls monotonically, <code data-m>40.6\%</code> to <code data-m>14.6\%</code>. <span data-e style="font-weight:bold">(b)</span> Mass holdout AUC rises monotonically, <code data-m>0.647</code> to <code data-m>0.726</code>, <span data-e style="font-weight:bold">(c)</span> Its two sources against their union. SpectraVerse and COCONUT
overlap closely, medians <code data-m>406.3</code> and <code data-m>412.3</code> Da, which follows from both covering natural
products and small metabolites. <span data-e style="font-weight:bold">(d)</span> The split at <code data-m>N=160{,}000</code>: the giant sits at median <code data-m>393.1</code> Da and everything outside it at <code data-m>538.4</code> Da.

Both trends reappear (Figure <a href="#A6.F8">8</a>a,b). The achievable holdout falls monotonically from 40.6% to 14.6%, and the mass holdout AUC rises monotonically from 0.647 to 0.726. At <code data-m>N=160,000</code> the giant sits at median 393.1 Da against 538.4 Da outside it, a 145 Da shift. It percolates more slowly as natural products are structurally more diverse than one deposit of drug-like synthetics, and at <code data-m>N=160,000</code> it retains nearly three times the union’s holdout.

Two caveats apply. Spectra exist for only 19.4% of this library, and it is here as a counterfactual rather than an MS/MS benchmark anyone could build today. The ladder stops at <code data-m>N=160,000</code> due to compute constraints: the library percolates less and therefore skips less, dispatching 10.55% of its candidates at that size against the union’s 2.23%, which puts a complete run several days of wall clock beyond the others.

<!-- Source: arXiv 2610.23617v1 (v1, 16 Oct 2026; only version as of fetch; also ICLR 2027 submission, OpenReview BnxBls3w8x). Text from the source-verified reading-list edition ~/Documents/repositories/reading-list/markdown/2026-acikalin-gems-isomer-graph-search/paper.md (converted from https://arxiv.org/html/2610.23617v1); fetched 2026-11-19. References removed; appendices kept. Figures are images in the reading-list edition (assets/), not reproduced here. -->

# GEMS: Molecular Structure Elucidation as Learned Search over Isomer Graphs

Utku Umur Acikalin

Affiliation: Department of Computer Science, Cornell University

  
Yingheng Wang

Affiliation: Department of Computer Science, Cornell University

  
Goncalo J. Gouveia

Affiliation: Department of Chemistry and Chemical Biology, Cornell University

Affiliation: Boyce Thompson Institute, Cornell University

  
Tyler J. Schwertfeger

Affiliation: Department of Chemistry and Chemical Biology, Cornell University

Affiliation: Boyce Thompson Institute, Cornell University

  
Frank C. Schroeder

Affiliation: Department of Chemistry and Chemical Biology, Cornell University

Affiliation: Boyce Thompson Institute, Cornell University

  
Carla P. Gomes

Affiliation: Department of Computer Science, Cornell University

<a id="abstract1"></a>

###### Abstract

Identifying small-molecule structures from molecular formulas and tandem mass
spectra remains a bottleneck in untargeted metabolomics and natural-product
discovery. Even when database retrieval or de novo prediction does not identify
the exact molecular structure, the resulting candidates can provide starting
points for exploring nearby structures through a few bond edits.
We introduce GEMS (Guided Editing of Molecular Structures), which refines
candidates through learned 2-switch bond edits that preserve the molecular
formula and each atom’s total valence. Molecular fingerprints encode local
structural features and can be computed directly from candidate structures.
GEMS uses MIST, a pretrained spectrum-to-fingerprint model, to predict fingerprint
probabilities once per spectrum. A neural policy compares each candidate’s fingerprint
with these predictions, links present features to the atoms and bonds that
generate them, and scores all valid edits in one forward pass. The policy is
trained on shortest edit paths between structures, so it can be pretrained on
PubChem isomers without spectra and then fine-tuned with spectrum-predicted
fingerprints. At inference,
GEMS searches from multiple initial candidates matching the supplied molecular
formula and ranks candidates by fingerprint agreement and multi-start consensus.
With the target structure excluded from PubChem initialization, three edit
rounds achieve Hit@1/Hit@10 of 29.64%/50.81% on NPLIB1 and
30.22%/41.33% on MassSpecGym, exceeding published baselines under
comparable settings. On NPLIB1, GEMS achieves higher identification accuracy
in about 3.3 minutes end to end, compared with
26.2 hours for our FRIGID run. GEMS also improves identification from
generated candidates, including those refined by FRIGID. Experiments with exact target fingerprints
identify fingerprint prediction error as a bottleneck in target recovery and
final ranking. Deeper search recovers additional targets without retraining,
with larger gains from weaker initial candidates.

<a id="p1.1"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;]"><span data-e style="background-color:black"></span></td></tr>
</tbody>
</table>

<a id="S1"></a>

## 1 Introduction

Identifying unknown small molecules is a central challenge in untargeted
metabolomics and natural-product discovery. Many measured spectra remain
unassigned to structures, limiting what experiments reveal about a sample’s
chemistry (<a href="#bib.bib3">Bushuiev et al., 2024</a>). Tandem mass spectrometry (MS/MS)
measures the mass-to-charge ratios and intensities of fragment ions, providing
clues about substructures whose arrangement can remain ambiguous. We study
the known-formula setting, which fixes elemental composition while leaving
connectivity to be determined. Even then, many isomers can be consistent
with the observed spectrum.

Database retrieval ranks existing structures, so success requires the
target to be in the database
(<a href="#bib.bib6">Dührkop et al., 2015</a>; <a href="#bib.bib20">Goldman et al., 2023</a>). Generative methods can propose new
structures, but recovering exact connectivity remains difficult
(<a href="#bib.bib11">Stravs et al., 2022</a>; <a href="#bib.bib2">Bohde et al., 2025</a>; <a href="#bib.bib24">Zhao et al., 2026</a>). Yet even when these methods miss the target, their candidates are often only a few
bond edits away. For each NPLIB1 spectrum, we remove the target from
PubChem and retrieve up to five isomers whose fingerprints best match the one
predicted from the spectrum.
For at least 72.85% of spectra, one of these isomers lies within three bond edits of the target (Appendix <a href="#A9.SS2">I.2</a>).
FRIGID, a recent de novo method
(<a href="#bib.bib23">Bohde et al., 2026</a>), shows a similar pattern in its initial candidate pool:
among spectra with no correct selected starting candidate, at least 47.79%
have a starting candidate within three bond edits of the target
(Appendix <a href="#A8.SS3">H.3</a>).

These near misses suggest correcting candidates locally rather than discarding
them. Two recent methods do this with ICEBERG, a structure-to-spectrum model (<a href="#bib.bib16">Goldman et al., 2024</a>).
FRIGID remasks and regenerates candidate regions (<a href="#bib.bib23">Bohde et al., 2026</a>), and FOAM
mutates candidates and selects them by predicted spectra
(<a href="#bib.bib26">Manjrekar et al., 2026</a>). We instead supply candidate–fingerprint
correspondences directly to a learned policy, which learns to select bond edits
from this evidence without simulating spectra.

We introduce GEMS (Guided Editing of Molecular Structures), which formulates
structure elucidation as learned search over molecular isomers
(Figure <a href="#S1.F1">1</a>). Each search step applies a 2-switch edit, which
removes one bond unit from each of two bonds and reconnects their endpoints. One
bond may be to a hydrogen. These edits preserve the molecular formula
and each atom’s total valence. MIST, a pretrained spectrum-to-fingerprint model,
predicts the target fingerprint probabilities once per spectrum
(<a href="#bib.bib20">Goldman et al., 2023</a>). The policy compares these probabilities with the
candidate’s fingerprint and links the candidate’s present features to their generating atoms
and bonds. A present feature with low predicted probability,
for example, points to where an edit may help. A candidate can admit hundreds or
thousands of valid edits, all scored in one forward pass without
fingerprinting every possible product. GEMS runs beam searches from
several initial candidates, then ranks the retained molecules by fingerprint
agreement and by how many independent searches reach them.

<a id="S1.F1"></a>

<img src="assets/cfd3275f4c-gems_figure1_nplib1.svg" alt="Figure asset" />

Figure 1: <span data-e style="font-weight:bold">GEMS: fingerprint-guided search over molecular isomers.</span>
(a) MIST predicts fingerprint probabilities <code data-m>q</code> once from the MS<sup>2</sup> spectrum
and molecular formula <code data-m>\mathcal{F}</code>. Fingerprint likelihood selects five same-formula
seeds, excluding the target.
(b) Supported present bits have <code data-m>x_{i}=1</code> and high <code data-m>q_{i}</code>, unsupported present
bits have <code data-m>x_{i}=1</code> and low <code data-m>q_{i}</code>, and likely missing bits have <code data-m>x_{i}=0</code> and
high <code data-m>q_{i}</code>. Present bits are mapped to the atoms and bonds that generate them,
while missing bits have no local occurrence. One policy evaluation scores all
valid 2-switch edits. For Seed 5, the four highest-ranked edits receive
96.4% of policy probability, and each begins a shortest three-edit path to the
reference structure. The illustrated path (purple) starts
with <code data-m>a_{2}</code>.
(c) Initial and retained states are pooled and
ranked by <code data-m>s(m;q)+16\log(1+c(m))</code>, where <code data-m>s(m;q)</code> measures fingerprint agreement
and <code data-m>c(m)</code> counts the distinct seeds whose searches reach <code data-m>m</code>, including
through their initial states. The target ranks first among 33 distinct
candidate structures. Panel (c) omits Seeds 3 and 4, which still vote. NPLIB1 query
CCMSLIB00001058451. The example uses <code data-m>K=5</code> starts, proposal and beam
widths <code data-m>P=B=4</code>, and depth <code data-m>D=3</code>. The main experiments use <code data-m>P=B=16</code>.

We train the policy on shortest edit paths between molecular structures. Several
edits can be equally good first steps toward the target, so rather than picking
one as the label, we maximize the total probability of all edits that begin a
shortest path. Both this supervision and the exact target fingerprint can be
computed from structures alone, so we pretrain the policy on pairs of PubChem
isomers without any spectra, then fine-tune it on benchmark training spectra with
MIST-predicted fingerprints. Because the best next edit depends only on the
current molecule and the target, the policy is Markovian: its inputs, including
the fingerprint correspondence, are computed from the current molecule and
predicted fingerprint, with no trajectory history or depth index. The same policy
can therefore search at greater depths and refine retrieved or generated
candidates without retraining or changing the generator architecture.

Our contributions are: <span data-e style="font-weight:bold">(1)</span> We formulate known-formula structure
elucidation as search over an isomer graph whose edges are formula- and
valence-preserving 2-switch edits, allowing retrieved or generated candidates
to be corrected locally. Because one close start is enough, we search from
several starts, and even a simple Enumerate &amp; Score (E&amp;S) search, which
scores every valid one-edit product by fingerprint agreement without a learned
policy, matches or exceeds the compared published baselines on the same splits
in Hit@1 and Hit@10. <span data-e style="font-weight:bold">(2)</span> We introduce GEMS, whose policy
links present fingerprint features to the atoms and bonds that generate them
and scores all valid edits in one forward pass. Even from PubChem starts that exclude every isomer
with Tanimoto similarity of at least 0.7 to the target, GEMS exceeds
all Table <a href="#S5.T1">1</a> baselines in Hit@1 and Hit@10 on both datasets.
It ranks more targets first than E&amp;S at matched width, and outperforms it at
wider width with 13–21-fold lower runtime.
From FRIGID’s initial NPLIB1 candidates, without database retrieval, GEMS also
outperforms FRIGID’s refinement of the same pool. <span data-e style="font-weight:bold">(3)</span> We introduce a pretraining strategy that uses all shortest edit paths
between pairs of structures as supervision, so it requires no spectra. A policy
pretrained only on PubChem isomers, without training on any spectra, already
exceeds all Table <a href="#S5.T1">1</a> baselines on NPLIB1 in Hit@1 and Hit@10
(28.89% Hit@1). When both are trained from scratch on experimental NPLIB1
spectra, this supervision also outperforms REINFORCE with exact-fingerprint rewards. <span data-e style="font-weight:bold">(4)</span> We study how start
quality, search width and depth, and fingerprint accuracy shape recovery and
identification. Deeper search helps most from weak starts but raises recovery more than
identification, while exact fingerprints improve both.

<a id="S2"></a>

## 2 Related Work

<a id="S2.SS0.SSS0.Px1"></a>

#### Candidate ranking.

CSI:FingerID and MIST predict molecular fingerprints from MS/MS spectra to
rank database candidates
(<a href="#bib.bib6">Dührkop et al., 2015</a>; <a href="#bib.bib20">Goldman et al., 2023</a>). Other approaches, including CFM-ID,
ICEBERG, MassFormer, FraGNNet, GLACIER, and AIMe, use spectrum prediction to
support ranking by spectral similarity
(<a href="#bib.bib1">Allen et al., 2014</a>; <a href="#bib.bib16">Goldman et al., 2024</a>; <a href="#bib.bib17">Young et al., 2024</a>; <a href="#bib.bib18">Young et al., 2025</a>; <a href="#bib.bib31">Wang et al., 2026</a>; <a href="#bib.bib30">Acikalin et al., 2026</a>). These approaches rank a supplied candidate
set. GEMS uses MIST retrieval to select starting structures, then edits their
connectivity to explore additional isomers.

<a id="S2.SS0.SSS0.Px2"></a>

#### De novo generation.

MSNovelist, Spec2Mol, and MS2Mol generate molecular strings from spectra or
predicted fingerprints (<a href="#bib.bib11">Stravs et al., 2022</a>; <a href="#bib.bib19">Litsa et al., 2023</a>; <a href="#bib.bib4">Butler et al., 2023</a>).
DiffMS and MBGen generate molecular graphs through diffusion, while FlowMS
uses discrete flow matching (<a href="#bib.bib2">Bohde et al., 2025</a>; <a href="#bib.bib12">Sun et al., 2026</a>; <a href="#bib.bib9">Nie and Gao, 2026</a>). All three use MIST
encoders and pretrain their decoders on fingerprint–structure pairs.
FRIGID-base (without ICEBERG refinement) and MS-GPT generate SAFE strings,
a fragment-based molecular representation, from predicted fingerprints through
masked diffusion and autoregressive decoding, respectively
(<a href="#bib.bib23">Bohde et al., 2026</a>; <a href="#bib.bib24">Zhao et al., 2026</a>). MS-GPT handles fingerprint uncertainty
through multiple calibrated binary queries. Generated structures can
initialize GEMS, which explores additional isomers through learned bond edits.

<a id="S2.SS0.SSS0.Px3"></a>

#### Scaffold conditioning and candidate refinement.

MADGEN completes a retrieved scaffold, while MSAnchor predicts a scaffold and
its attachment sites to guide generation (<a href="#bib.bib14">Wang et al., 2025</a>; <a href="#bib.bib27">Qin et al., 2026</a>).
FRIGID refines complete candidates using ICEBERG fragment predictions
(<a href="#bib.bib23">Bohde et al., 2026</a>; <a href="#bib.bib16">Goldman et al., 2024</a>). It uses discrepancies between a
candidate’s predicted fragments and the experimental spectrum to set masking
probabilities through a fixed rule, and its learned diffusion model then
regenerates the masked regions from the predicted fingerprint and formula,
without explicitly receiving the discrepancy information. FOAM searches from
retrieved or generated structures through random formula-preserving mutations
and crossovers, and uses ICEBERG-predicted spectra, together with a
structural-complexity penalty, only to select candidates (<a href="#bib.bib26">Manjrekar et al., 2026</a>).
GEMS learns to select valid bond edits from candidate–fingerprint
correspondences, using the same MIST fingerprint prediction throughout search,
without simulating candidate spectra.

<a id="S2.SS0.SSS0.Px4"></a>

#### Molecular graph editing.

Chemical graph enumeration has a long history, from DENDRAL to Surge
(<a href="#bib.bib28">Lindsay et al., 1993</a>; <a href="#bib.bib29">McKay et al., 2022</a>), and learned graph edits have also been
used for chemical reaction prediction (<a href="#bib.bib5">Do et al., 2019</a>).
GEMS builds on classical degree-preserving 2-switches
(<a href="#bib.bib10">Senior, 1951</a>; <a href="#bib.bib8">Hakimi, 1962</a>; <a href="#bib.bib13">Taylor, 1981</a>; <a href="#bib.bib7">Fernandes, 2022</a>), adapting them to molecular
bonds and attached hydrogens and learning which valid edits to apply from
spectral evidence.

<a id="S3"></a>

## 3 Structure Elucidation as Search over Isomers

<a id="S3.SS1"></a>

### 3.1 Molecular Candidates and Bond Edits

We represent each candidate by its heavy atoms, integer bond orders, and each heavy atom’s hydrogen count. We consider connected,
neutral molecules without isotopic labels or radicals, and evaluate
connectivity with stereochemistry removed. Each search step applies a
formula-preserving bond edit.

<a id="S3.F2"></a>

<img src="assets/cf15333b4d-edit_examples.svg" alt="Figure asset" />

Figure 2: <span data-e style="font-weight:bold">Formula- and valence-preserving 2-switch edits.</span>
(a) <span data-e style="font-variant:small-caps">Type-A</span> exchanges hydroxyl and amino attachments to reach tyrosine. (b) <span data-e style="font-variant:small-caps">Type-B</span> exchanges one carbonyl bond unit and one C–H bond for a new C–O
bond and a new C–H bond, forming a four-membered ring. This is action <code data-m>a_{1}</code>
from Seed 5 in Figure <a href="#S1.F1">1</a>.
Each affected atom loses and gains one bond unit. Orange marks removed bond units,
teal marks added ones, and purple marks the moving hydrogen.

We use two types of 2-switch edits (Figure <a href="#S3.F2">2</a>), where a bond
unit is one bond-order unit. <span data-e style="font-variant:small-caps">Type-A</span> removes one bond unit from each
of two heavy-atom bonds, <code data-m>(u,v)</code> and <code data-m>(w,z)</code>, with four distinct atoms, and
adds one unit each to <code data-m>(u,w)</code> and <code data-m>(v,z)</code>. The other pairing adds <code data-m>(u,z)</code>
and <code data-m>(v,w)</code> instead.

<span data-e style="font-variant:small-caps">Type-B</span> uses the same switch with a hydrogen endpoint. Let
<code data-m>u</code>, <code data-m>v</code>, and <code data-m>w</code> be distinct heavy atoms, with a hydrogen on <code data-m>u</code>
and a bond between <code data-m>v</code> and <code data-m>w</code>. The edit removes the <code data-m>u</code>–H bond, reduces the
<code data-m>v</code>–<code data-m>w</code> bond order by one, adds a <code data-m>u</code>–<code data-m>v</code> bond unit, and attaches
the hydrogen to <code data-m>w</code>. Exchanging <code data-m>v</code> and <code data-m>w</code> gives the other pairing.
For example, keto–enol interconversion can be represented by one
<span data-e style="font-variant:small-caps">Type-B</span> edit.

In both edit types, every affected atom loses and gains one bond unit.
The edits therefore preserve the formula and each atom’s total bond order,
including attached hydrogens. We retain products with nonnegative integer
bond orders up to three, nonnegative attached-hydrogen counts, and a connected
heavy-atom graph. Appendix <a href="#A1.SS1">A.1</a> gives the matrix
representation and invariants.

<a id="S3.SS2"></a>

### 3.2 Search over Isomers

Applying a valid edit produces another candidate with the same molecular
formula. These transitions define an implicit isomer graph
<code data-m>\mathcal{G}_{\mathcal{F}}=(\mathcal{V}_{\mathcal{F}},\mathcal{E}_{\mathcal{F}})</code>. Each node is a molecular
state as defined in Section <a href="#S3.SS1">3.1</a> with formula <code data-m>\mathcal{F}</code>, and an
edge corresponds to a valid edit between two states. A sequence of edits
traces a path through this graph. The edits also preserve each atom’s total
valence, so sharing a molecular formula does not guarantee that two states
can be connected by a path of valid edits.

We enumerate outgoing edits only when expanding a state. For <code data-m>E</code> heavy-atom
bond units and <code data-m>n</code> heavy atoms, there are <code data-m>O(E^{2})</code> potential <span data-e style="font-variant:small-caps">Type-A</span> and
<code data-m>O(nE)</code> potential <span data-e style="font-variant:small-caps">Type-B</span> edits, each checked for validity. Rapid neighborhood
growth (Appendix <a href="#A11.SS3">K.3</a>) motivates learned beam search
that selects edits before fingerprinting their products.

<a id="S3.SS3"></a>

### 3.3 Candidate Recovery and Ranking

Search starts from initial isomers and returns a pool of candidate structures.
It <em><span data-e style="font-style:italic">reaches</span></em> the target when the pool contains a structure with the target’s
InChIKey14, the first 14 characters of the InChIKey. GEMS can fail at three
stages. Initialization may supply no candidate from which the target is
reachable within the search depth. Search may discard a path to the target.
Ranking may place other candidates above a recovered target. We examine
initialization and depth in Section <a href="#S5.SS5">5.5</a>, and fingerprint
errors in navigation and ranking in Section <a href="#S5.SS6">5.6</a>.

<a id="S4"></a>

## 4 GEMS

At each step, the candidate molecule specifies present local structural
features and their locations. Fingerprint probabilities predicted from the
experimental spectrum indicate the unknown target’s likely features. The navigation policy uses their agreement and
discrepancies to choose bond edits.

Given a spectrum <code data-m>S</code> and molecular formula <code data-m>\mathcal{F}</code>, GEMS uses MIST, a frozen
spectrum-to-fingerprint model, to predict <code data-m>q\in[0,1]^{4096}</code>. These probabilities
are computed once and remain fixed throughout search. GEMS selects initial
isomers, searches from each independently, and ranks the retained candidates
by fingerprint agreement and support from distinct starts:

<a id="S4.E1"></a>
<table>
<tbody>
<a id="S4.E1X"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle q</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=g_{\mathrm{MIST}}(S,\mathcal{F}),</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="4" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(1)</td></tr>
<a id="S4.E1Xa"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathcal{M}_{0}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\mathcal{I}(q,\mathcal{F}),</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr>
<a id="S4.E1Xb"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathcal{C}_{\theta}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\operatorname{Search}_{\theta}(q,\mathcal{M}_{0},\mathcal{G}_{\mathcal{F}}),</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr>
<a id="S4.E1Xc"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\widehat{m}</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\arg\max_{m\in\mathcal{C}_{\theta}}R(m;q).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

<a id="S4.SS1"></a>

### 4.1 Initialization

GEMS starts from chemically valid molecules with formula <code data-m>\mathcal{F}</code>. These can
come from database retrieval or a de novo generator such as
FRIGID (<a href="#bib.bib23">Bohde et al., 2026</a>) or MS-GPT (<a href="#bib.bib24">Zhao et al., 2026</a>). Our main configuration
selects initial PubChem isomers by agreement with the predicted
fingerprint.

For a candidate fingerprint <code data-m>x(m)\in\{0,1\}^{4096}</code>, we measure agreement with
<code data-m>q</code> using the independent-bit Bernoulli log likelihood

<a id="S4.E2"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>s(m;q)=\sum_{i}\bigl[x_{i}(m)\log\widetilde{q}_{i}+(1-x_{i}(m))\log(1-\widetilde{q}_{i})\bigr],</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(2)</td></tr></tbody>
</table>

where <code data-m>\widetilde{q}_{i}=\operatorname{clip}(q_{i},10^{-7},1-10^{-7})</code>.
This score is used for both retrieval and final ranking.

We rank PubChem molecules with formula <code data-m>\mathcal{F}</code> by <code data-m>s(m;q)</code>, retain the
highest-scoring representative of each InChIKey14 group, and select up to
<code data-m>K=5{}</code> initial structures. In target-excluded evaluation, we remove
the target InChIKey14 group before selecting the starts. A correct prediction
therefore requires at least one edit to a retrieved structure.

<a id="S4.SS2"></a>

### 4.2 Candidate–Fingerprint Correspondence

GEMS compares the candidate’s radius-two, 4,096-bit Morgan fingerprint <code data-m>x(m)</code>
(<a href="#bib.bib22">Rogers and Hahn, 2010</a>) with the spectrum-predicted probabilities <code data-m>q</code>
(Figure <a href="#S1.F1">1</a>b). <em><span data-e style="font-style:italic">Supported present bits</span></em> occur in the
candidate and have high <code data-m>q_{i}</code>, while <em><span data-e style="font-style:italic">unsupported present bits</span></em> occur in
the candidate and have low <code data-m>q_{i}</code>. <em><span data-e style="font-style:italic">Likely missing bits</span></em> are absent from
the candidate but have high <code data-m>q_{i}</code>. Together, they suggest which features to
preserve, change, or introduce.

An atom environment comprises a center atom and surrounding atoms and
bonds within zero, one, or two bond steps. For each present fingerprint bit,
we retain all environments that generate it, linking the bit to the
candidate’s atoms and bonds. In Figure <a href="#S1.F1">1</a>(b), bit 3480 is
present in Seed 5 and corresponds to a radius-one environment centered on
its carbonyl carbon, but has predicted probability below 0.001. The policy
uses this localized evidence to score edits. Missing bits have no corresponding
environment in the candidate, but still provide target evidence through
their fingerprint tokens.

The policy receives 128 fingerprint tokens, initially allocated as 48 likely
missing, 48 unsupported present, and 32 supported present bits
(Appendix <a href="#A3">C</a>). Each encodes bit identity, role, <code data-m>q_{i}</code>,
<code data-m>x_{i}</code>, and uncertainty and discrepancy features.

<a id="S4.SS3"></a>

### 4.3 Fingerprint-Conditioned Navigation Policy

A transformer encodes the fingerprint tokens, and a Graphormer-style molecular
encoder (<a href="#bib.bib15">Ying et al., 2021</a>) processes the candidate. Atom representations
attend to fingerprint tokens with learned biases distinguishing environment
centers, other members, and atoms outside the environment. Directed-bond
representations are then constructed from atom representations and bond
features. They attend to fingerprint tokens using separate biases that
describe whether a bond and its endpoints belong to an environment. These
connections let the policy associate predicted fingerprint support with the
atoms and bonds involved in an edit. Appendix <a href="#A4.SS2">D.2</a> gives the
layer arrangement.

Each valid edit is scored from the representations of the atoms and bonds it
changes. We concatenate the relevant representations with action-type and
global molecular features and combine them using multilayer perceptrons.
The same edit can be written with its endpoints in different orders. To make
its score independent of these equivalent orderings, we average their action
representations before projecting to a logit. A softmax over the valid edit
set <code data-m>\mathcal{A}(m)</code> gives

<a id="S4.E3"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>p_{\theta}(a\mid m,q,\mathcal{F})=\operatorname{softmax}_{a\in\mathcal{A}(m)}\ell_{\theta}(a;m,q,\mathcal{F}).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(3)</td></tr></tbody>
</table>

One forward pass scores all valid edits. Product molecules are constructed
and fingerprinted only for actions selected by search. The Markovian
policy conditions on the current molecule, fingerprint probabilities, and
formula, without trajectory history or a depth index.

<a id="S4.SS4"></a>

### 4.4 Training the Navigation Policy

During training, the chosen target graph <code data-m>t</code> is known. We identify edits that
move a source molecule <code data-m>m</code> one step closer to <code data-m>t</code> along a shortest valid path.
Several edits may be equally good: if three edits are required, every first
edit that leaves a two-edit path to <code data-m>t</code> is optimal. Let <code data-m>\mathcal{A}^{+}(m;t)</code> contain
all such optimal first edits. We maximize their total probability by minimizing

<a id="S4.E4"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{L}_{\mathrm{nav}}=-\log\sum_{a\in\mathcal{A}^{+}(m;t)}p_{\theta}(a\mid m,q,\mathcal{F}).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(4)</td></tr></tbody>
</table>

This objective does not require choosing a single optimal edit as the
label. In Figure <a href="#S1.F1">1</a>(b), Seed 5’s four highest-ranked edits each
begin a shortest three-edit path and jointly receive 96.4% of policy
probability. D<code data-m>k</code> denotes sources whose shortest valid path to the chosen
target graph <code data-m>t</code> has <code data-m>k</code> edits.<a id="footnote1"></a><sup>1</sup><sup>1</sup>
1

            Training paths exclude held-out
structures and match the chosen target graph up to atom renumbering.
Evaluation accepts any structure with the target’s InChIKey14, so evaluation
distances can be shorter (Appendix <a href="#A1.SS2">A.2</a>).

Structure-only pretraining first teaches the policy
to navigate with exact target fingerprints. Fine-tuning then adapts it to
fingerprints predicted by a frozen MIST encoder from experimental spectra.

<a id="S4.SS4.SSS0.Px1"></a>

#### PubChem pretraining.

We mine PubChem isomer pairs one or two edits apart and keep all optimal first
edits for each. The input is the exact target fingerprint, <code data-m>q=x(t)</code>, so no
spectra are needed. If each source had a single target, the policy
could learn a molecule’s typical edits and ignore the fingerprint.
Half the examples therefore come in groups that share a source but have
different targets, preferably with different optimal edits, encouraging the
policy to use the target fingerprint. The other half selects one pair per
sampled source group to cover more formulas and molecules. Both benchmark
models start from one shared checkpoint, selected on validation after
37.5 million examples (Appendix <a href="#A4">D</a>).

<a id="S4.SS4.SSS0.Px2"></a>

#### Fine-tuning with predicted fingerprints.

Fine-tuning pairs benchmark training targets with same-formula PubChem sources
one to three edits away, using fingerprint probabilities predicted from the
target’s spectrum by the frozen MIST encoder. It varies the source for a fixed
target, complementing the fixed-source, varying-target groups in pretraining.
We find shortest paths by meeting in the middle: the target is expanded by
up to two edits, each source by one, and the neighborhoods are matched.
Targets above 35 heavy atoms use D1 and D2 only, because two-step expansion is
costly. We keep all available D1 and D2 observations and a capped number of D3
sources per spectrum, selected by MIST Bernoulli agreement to approximate how
starting candidates are selected at inference (Appendix <a href="#A2">B</a>).

<a id="S4.SS5"></a>

### 4.5 Multi-Start Policy Beam Search

GEMS runs an independent beam search from each of <code data-m>K</code> initial structures,
with proposal width <code data-m>P</code>, beam width <code data-m>B</code>, and maximum depth <code data-m>D</code>.
Our main setting uses <code data-m>K=5{}</code>, <code data-m>P=16{}</code>, <code data-m>B=16{}</code>, and
<code data-m>D=3{}</code>.
For a trajectory <code data-m>\pi_{d}=(m_{0},a_{1},m_{1},\ldots,a_{d},m_{d})</code>, the score is the
cumulative policy log probability:

<a id="S4.E5"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>L_{\theta}(\pi_{d};q,\mathcal{F})=\sum_{t=1}^{d}\log p_{\theta}(a_{t}\mid m_{t-1},q,\mathcal{F}).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(5)</td></tr></tbody>
</table>

At each depth, the policy scores all valid edits from each beam state.
We construct product molecules and compute their fingerprints only for the
top <code data-m>P</code> selected actions. Within each start’s search, previously visited
products are removed, and duplicate products retain their highest-scoring
trajectory. The top <code data-m>B</code> trajectories under <code data-m>L_{\theta}</code> form the next beam.
The visited set records all proposed products, including those outside the
next beam (Algorithm <a href="#alg1">1</a>, Appendix <a href="#A5">E</a>).

The final candidate pool contains the initial structures and beam states
retained at every depth across all starts. With our main setting, search
uses at most <code data-m>K[1+B(D-1)]=165{}</code> state-level policy evaluations
and retains at most <code data-m>K(1+BD)=245{}</code> states before final
deduplication.

<a id="S4.SS6"></a>

### 4.6 Final Ranking by Fingerprint Evidence and Consensus

Searches from different seeds can reach the same molecule. This
agreement is an additional ranking signal. Let <code data-m>c(m)</code> count the distinct
seeds whose retained search pools contain <code data-m>m</code>, including the seeds themselves.
Each seed contributes at most one vote. In Figure <a href="#S1.F1">1</a>(c),
candidate A receives five votes and candidate C receives three, including
a vote because C is Seed 1’s initial structure. Support merges atom renumberings
and alternative Kekulé assignments while keeping tautomers distinct
(Appendix <a href="#A1.SS3">A.3</a>).

The final score is <code data-m>R(m;q)=s(m;q)+\lambda\log(1+c(m))</code>,
where <code data-m>s(m;q)</code> measures fingerprint agreement and <code data-m>\lambda</code> weights consensus.
We use <code data-m>\lambda=16{}</code> for both benchmarks, selected on MassSpecGym validation. We retain each InChIKey14 group’s highest-scoring candidate
and rank these representatives by <code data-m>R(m;q)</code>.

<a id="S5"></a>

## 5 Experiments

<a id="S5.SS1"></a>

### 5.1 Setup and Evaluation

<a id="S5.SS1.SSS0.Px1"></a>

#### Datasets and metrics.

We use the same NPLIB1 split as FRIGID, with 803 protonated test spectra
(<a href="#bib.bib21">Dührkop et al., 2021</a>; <a href="#bib.bib23">Bohde et al., 2026</a>), and the structurally held-out MassSpecGym
split with all 17,556 test spectra, 14,066 protonated and 3,490 sodiated
(<a href="#bib.bib3">Bushuiev et al., 2024</a>). One MassSpecGym policy serves both adducts.
Hit@<code data-m>k</code> measures correctness among the first <code data-m>k</code> ranked connectivities.
All queries contribute to accuracy and reach, including 17 NPLIB1 and 200
MassSpecGym queries without starts. MassSpecGym hit counts are pooled across
adducts.

<a id="S5.SS1.SSS0.Px2"></a>

#### Comparisons.

Published baselines come from FRIGID Table 1 and <em><span data-e style="font-style:italic">MassSpecGym in the Wild</span></em>
Table 9 (<a href="#bib.bib23">Bohde et al., 2026</a>; <a href="#bib.bib25">Liu et al., 2026</a>). Appendix <a href="#A6.SS2">F.2</a>
reports MS-GPT’s published results and our best-effort reproduction
with corrected masking and retraining on the same benchmark splits.

<a id="S5.SS2"></a>

### 5.2 Main Results

GEMS achieves the highest Hit@1 and Hit@10 in Table <a href="#S5.T1">1</a> on both benchmarks. Relative to the
strongest baseline, FRIGID on NPLIB1 and our MS-GPT reproduction on MassSpecGym, the gains
are 4.61/17.44 and 6.99/13.63 percentage points. Because PubChem starts exclude the target
connectivity, every hit requires at least one edit.

<a id="S5.T1"></a>

Table 1: Known-formula structure elucidation (H@<code data-m>k</code> in %). GEMS rows use <code data-m>K=5</code>, <code data-m>P=B=16</code>, <code data-m>D=3</code>,
and <code data-m>\lambda=16</code>. PubChem starts exclude the target connectivity, and Tani. <code data-m>&lt;0.7</code> also
excludes starts with target similarity <code data-m>\geq 0.7</code> (Appendix <a href="#A8.SS2">H.2</a>). Generator <code data-m>\to</code> GEMS
starts from MIST-selected outputs, which may contain the target. <code data-m>\dagger</code>: our same-split
reproduction. Bold marks the best per dataset. Lower maximum common edge subgraph
(MCES) distance and higher Tanimoto similarity are better. Empty outputs receive MCES 100.
Baselines are from <a href="#bib.bib25">Liu et al. (2026)</a>
and <a href="#bib.bib23">Bohde et al. (2026)</a>.

<a id="S5.T1.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Method</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@1</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">MCES@1</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">Tani.@1</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@10</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">MCES@10</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">Tani.@10</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="7" style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">NPLIB1</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST + MolForge</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2.24</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">14.16</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.40</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">5.11</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.96</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.47</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">DiffMS</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.34</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.46</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.35</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">15.44</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.54</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.47</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID-base</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">19.80</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">7.88</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.54</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.41</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">6.20</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.61</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.03</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">7.10</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.58</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">33.37</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">5.56</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.64</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT<sup><span data-e style="font-style:italic">†</span></sup></th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">21.05</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">18.49</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.50</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.64</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">17.79</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.54</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MS-GPT<sup><span data-e style="font-style:italic">†</span></sup> <code data-m>\rightarrow</code> GEMS</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">26.28</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">20.61</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.52</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">42.22</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">19.54</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.60</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID-base <code data-m>\rightarrow</code> GEMS</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.02</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.38</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.56</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">43.34</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.23</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.64</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (PubChem, Tani. <code data-m>&lt;0.7</code>)</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.90</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.59</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.56</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.45</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">6.97</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.67</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"><span data-e style="font-weight:bold">GEMS</span></th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">29.64</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">7.73</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">0.59</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">50.81</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">6.08</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">0.71</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th colspan="7" style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]"><span data-e style="font-weight:bold">MassSpecGym</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">DiffMS</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2.30</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">13.96</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.28</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">4.25</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.68</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.39</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FOAM (DiffMS + PubChem)</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.50</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">12.21</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.35</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.28</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">6.06</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.53</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST + MolForge (corrected)</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.73</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.15</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.37</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">14.48</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">17.88</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.41</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID-base</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">16.09</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">15.02</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.41</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">18.19</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.95</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.46</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">18.29</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">13.49</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.43</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.00</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.65</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.47</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT<sup><span data-e style="font-style:italic">†</span></sup></th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.23</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.15</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.48</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.70</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.71</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.50</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MS-GPT<sup><span data-e style="font-style:italic">†</span></sup> <code data-m>\rightarrow</code> GEMS</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.56</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">26.66</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.48</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">34.07</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.91</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.52</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (PubChem, Tani. <code data-m>&lt;0.7</code>)</th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.93</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.95</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.50</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">31.75</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">9.61</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.55</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">GEMS</span></th>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">30.22</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">9.68</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.55</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">41.33</span></td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">8.26</td>
<td style="padding:-0.5pt 4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.61</span></td></tr>
</tbody>
</table>

GEMS also has the highest Top-10 Tanimoto similarity among these methods:
0.71 versus 0.64 for FRIGID on NPLIB1, and 0.61 versus 0.53 (FOAM) on MassSpecGym.
MCES results are mixed across benchmarks and ranks, with full comparisons
in Appendix <a href="#A6.SS2">F.2</a>.

With starts of Tanimoto similarity <code data-m>\geq 0.7</code> to the target also excluded,
GEMS still exceeds every baseline in Table <a href="#S5.T1">1</a> in Hit@1
and Hit@10 on both benchmarks (Appendix <a href="#A8.SS2">H.2</a>).

<a id="S5.SS3"></a>

### 5.3 Refining Generator Initializations

GEMS refines generated candidates without retraining
(Table <a href="#A8.T10">10</a>). From the NPLIB1 FRIGID-base
pool, it raises Hit@1/Hit@10 of the selected starts from
20.42%/23.91% to
28.02%/43.34%, above
24.03%/33.13% for our FRIGID run
after 24 ICEBERG refinement rounds, and those of FRIGID’s final pool from
22.54%/30.14% to
28.27%/46.82%. For our MS-GPT
reproduction, it raises Hit@1 from 21.05% to 26.28%
on NPLIB1 and from 23.23% to 25.56% on MassSpecGym
(Appendix <a href="#A8.SS3">H.3</a>).

<a id="S5.SS4"></a>

### 5.4 Learned Proposals Enable Wider Search

We compare learned proposals with Enumerate &amp; Score (E&amp;S) from the same
five MIST-ranked, target-excluded starts. E&amp;S constructs and fingerprints
every valid one-edit neighbor, retaining the best <code data-m>B</code> trajectories per start
by fingerprint log likelihood. Both methods search three edits deep and rank
retained candidates with <code data-m>\lambda=16</code>. We test E&amp;S widths <code data-m>B\in\{1,2,4\}</code>
and GEMS widths <code data-m>P=B\in\{4,16\}</code> (Table <a href="#A7.T6">6</a>). Every tested
E&amp;S width exceeds the published baselines in Table <a href="#S5.T1">1</a>
in Hit@1 and Hit@10 on both benchmarks.

At width sixteen, GEMS exceeds all tested E&amp;S widths in Hit@1, Hit@10, and
reach on both benchmarks. Against E&amp;S <code data-m>B=4</code>, NPLIB1 Hit@1/Hit@10 rises from
26.03%/49.07% to 29.64%/50.81%,
and reach from 54.17% to 57.78%. MassSpecGym Hit@1 rises
from 28.16% to 30.22% and reach from 44.24% to 46.88%.
Learned proposals make the wider beam practical: GEMS takes 200.12 s
on NPLIB1 versus 2,524.59 s for E&amp;S (<code data-m>B=4</code>), a
12.62-fold difference. The MassSpecGym ratio is
21.36 (Appendix <a href="#A11">K</a>).

Random-weight policies achieve <code data-m>4.61\pm 2.90</code>% NPLIB1 Hit@1 under the same
proposal and beam budget (Appendix <a href="#A7.SS1">G.1</a>).

<a id="S5.SS5"></a>

### 5.5 Initialization, Search Width, and Depth

At depth three, up to five MIST-ranked starts from the same-formula PubChem
pool reach 57.78% of NPLIB1 targets. Ranking within a random 250-isomer subset
reaches 50.44%, and using five random starts reaches 22.17%
(Table <a href="#A8.T7">7</a>). At width sixteen, extending search
from three to ten rounds adds 18.68 points of reach from up to five random starts but
2.12 points from full-pool MIST-ranked starts.

We next vary width and depth from up to five MIST-ranked starts or up to
100 random starts, keeping the checkpoint and each starting set fixed
(Figure <a href="#A9.F4">4</a>, Appendix <a href="#A9.SS1">I.1</a>). From <code data-m>P=B=D=3</code>,
widening to <code data-m>P=B=10</code> at <code data-m>D=3</code> and deepening to <code data-m>D=10</code> at <code data-m>P=B=3</code> each retain
at most 30 search states plus the initial structure per start. Under MIST
guidance, widening gives higher Hit@1 than deepening from ranked starts
(29.89% versus 29.02%), while deepening gives higher Hit@1 from up to 100
random starts (29.39% versus 25.90%). With exact fingerprints, deepening
helps more from both starting sets. Hit@10 and per-seed reach follow the same
ordering. The relative benefits of width and depth therefore depend on
initialization and fingerprint evidence.

With up to five MIST-ranked starts, D1–D2/D2–D3 adds 2.37/0.25 Hit@1
points on NPLIB1 and 0.34/<code data-m>-0.21</code> on MassSpecGym. Removing starts within
one edit of the target makes D1 Hit@1 zero by construction; D2/D3 reaches
24.16%/25.53% and 20.31%/22.44%, respectively
(Appendix <a href="#A8.SS2">H.2</a>).

<a id="S5.SS6"></a>

### 5.6 Fingerprint Errors Limit Search and Ranking

MIST fingerprints guide retrieval, navigation, and ranking. We keep the
MIST-selected starts and trained checkpoint fixed and replace the navigation
fingerprint, ranking fingerprint, or both with the exact target fingerprint.
A ranking-only substitution preserves the retained pool and consensus counts.

On fixed candidate pools, exact-fingerprint ranking raises Hit@1 from 29.64% to 56.66% on
NPLIB1 and from 30.22% to 45.12% on MassSpecGym (Figure <a href="#S5.F3">3</a>), placing the target first for
nearly all recovered queries. Exact navigation raises reach from 57.78% to 72.85% and from
46.88% to 56.07%, respectively. With MIST ranking, however, Hit@1 rises only to 33.25%
and 33.82%. Fingerprint prediction error thus limits both recovery and final ranking
(Appendix <a href="#A10">J</a>). Reranking the top ten with an ICEBERG spectral score adds 2.24 and 1.38 Hit@1
points on the two benchmarks (Appendix <a href="#A10.SS3">J.3</a>).

<a id="S5.F3"></a>

<img src="assets/35d0567d0f-fingerprint_interventions.svg" alt="Figure asset" />

Figure 3: <span data-e style="font-weight:bold">Finding the target and ranking it first.</span>
Dark bars show Hit@1, total bar length gives reach, and ticks show
Hit@10 for rows ranked with MIST. Labels specify navigation/ranking fingerprints.
Exact FP is computed from the target as an oracle. Each dataset uses fixed
starts and checkpoint, <code data-m>K=5</code>, <code data-m>P=B=16</code>, <code data-m>D=3</code>, and <code data-m>\lambda=16</code>.
All 803 NPLIB1 and 17,556 MassSpecGym queries count, including queries without starts.
Table <a href="#A10.T15">15</a> gives the values.

<a id="S6"></a>

## 6 Discussion and Limitations

GEMS shows that local correction of complete candidates is effective for known-formula structure
elucidation. Needing only same-formula structures and a predicted fingerprint, one policy refines
retrieved candidates and outputs of generators with different architectures. It makes wider search
practical and remains useful at greater depths with weak starts. The exact-fingerprint interventions
point to better spectrum-to-fingerprint prediction as a route to better recovery and ranking.

The method assumes a known formula and evaluates connectivity without
stereochemistry. Formula uncertainty would require searching and ranking
across multiple formula hypotheses. The policy reflects its PubChem training
data, PubChem initialization depends on available same-formula candidates,
and valence-preserving edits restrict the states reachable from each start.

<a id="Sx1"></a>

## Ethics Statement

This work develops computational methods for molecular annotation in
metabolomics and natural-product research. More accurate structure proposals
may accelerate discovery, but predictions require experimental validation and
should not be the sole evidence for safety-critical chemical identification.

<a id="Sx2"></a>

## AI Use Statement

Generative AI assisted implementation and debugging, experiment planning and
coordination, analysis, literature search, and drafting and editing manuscript
text. The authors tested the code, checked numerical results against experiment
outputs and bibliographic claims against primary sources, and take
responsibility for the final content.

<a id="Sx3"></a>

## Reproducibility Statement

Appendices <a href="#A1">A</a>–<a href="#A5">E</a> specify molecular states,
supervision construction, model inputs, training, and search.
Appendices <a href="#A6">F</a>–<a href="#A11">K</a> give full results,
evaluation conventions, and timing boundaries.
Upon publication, we will publicly release our code, trained GEMS checkpoints,
and supporting artifacts, including experiment configurations, starting-candidate
lists, and data-preparation scripts, to enable reproduction of the reported results.

<a id="bib"></a>

## Appendix A Molecular States and Target Equivalence

<a id="A1.SS1"></a>

### A.1 Molecular Representation and Transition Invariants

A molecular state contains an ordered tuple of heavy-atom symbols and an
integer adjacency matrix <code data-m>\mathbf{A}</code>. For <code data-m>i\neq j</code>, <code data-m>A_{ij}\in\{0,1,2,3\}</code> gives
the bond multiplicity between heavy atoms <code data-m>i</code> and <code data-m>j</code>. The diagonal entry
<code data-m>A_{ii}</code> gives the number of hydrogens attached to atom <code data-m>i</code>. Atom indices
specify the endpoints affected by an individual edit. Every retained state is
connected, neutral, non-isotopic, and non-radical. Stereochemistry is removed.

###### <span data-e style="font-weight:bold">Proposition 1</span><span data-e style="font-weight:bold"> </span>(Transition invariants)<span data-e style="font-weight:bold">.</span>

<span data-e style="font-style:italic">For every retained transition <code data-m>m^{\prime}=T(m,a)</code> and aligned atom <code data-m>i</code>,</span>

<a id="A1.E6"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathsf{form}(m^{\prime})=\mathsf{form}(m),\qquad A^{\prime}_{ii}+\sum_{j\neq i}A^{\prime}_{ij}=A_{ii}+\sum_{j\neq i}A_{ij}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(6)</td></tr></tbody>
</table>

<span data-e style="font-style:italic">Thus each action preserves the molecular formula and the total bond order
incident to every aligned atom.</span>

The equalities follow from the balanced bond-unit subtraction and addition in
both action types. The transition filter separately enforces supported bond
orders and connectedness.

<a id="A1.SS2"></a>

### A.2 Training and Evaluation Target Equivalence

Let <code data-m>\mathcal{T}_{\mathrm{train}}(t)</code> contain the states isomorphic to the chosen
target graph, preserving heavy-atom symbols, integer bond orders, and attached
hydrogens. Atom numbering may differ, but a match must preserve the complete
literal graph. The matching key preserves the chosen Kekulé assignment and tautomer.
The evaluation target class is

<a id="A1.E7"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>\mathcal{T}_{\mathrm{eval}}(t)=\{u\in\mathcal{V}_{\mathcal{F}}:\operatorname{IK14}(u)=\operatorname{IK14}(t)\}.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(7)</td></tr></tbody>
</table>

The training class is contained in the evaluation class.

Write <code data-m>\mathcal{G}_{\mathcal{F}}^{\mathrm{train}}</code> for the edit graph restricted to states
admitted by the training exclusions, including removal of held-out
intermediates. For admitted sources and targets, define

<a id="A1.E8"></a>
<table>
<tbody>
<a id="A1.E8X"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle d_{\mathrm{train}}(s,t)</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\min_{u\in\mathcal{T}_{\mathrm{train}}(t)}d_{\mathcal{G}_{\mathcal{F}}^{\mathrm{train}}}(s,u),</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="2" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(8)</td></tr>
<a id="A1.E8Xa"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle d_{\mathrm{eval}}(s,t)</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\min_{u\in\mathcal{T}_{\mathrm{eval}}(t)}d_{\mathcal{G}_{\mathcal{F}}}(s,u).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

An unreachable target class has infinite distance. Every admissible training
path is also an admissible evaluation path, and the evaluation goal is broader.
Consequently,

<a id="A1.E9"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>d_{\mathrm{eval}}(s,t)\leq d_{\mathrm{train}}(s,t).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(9)</td></tr></tbody>
</table>

A source can require three edits to reach the chosen training target and only
two to reach another evaluation-equivalent structure.

<a id="A1.SS3"></a>

### A.3 Path Matching and Search Deduplication

Training joins use a canonical key for the literal integer-bond graph without
aromatizing or changing its Kekulé assignment. A proposed match must admit an
atom mapping that preserves the complete adjacency matrix and heavy-atom
symbols. Target-side actions are reversed and transported through that mapping
into the source coordinates. Each resulting forward action is checked against
the valid edit set, intermediate exclusions are enforced, and the final state
must match the reference target graph.

Online beam search and consensus use canonical stereo-free aromatic SMILES as
a structural key. This key identifies alternative Kekulé assignments and
keeps tautomers distinct. Search retains one concrete
state for each selected key and applies subsequent edits to that state.
Retaining one representation per key can discard distinct edit continuations.
InChIKey14 is used for target exclusion and connectivity evaluation.
Search paths consist of valid edits between concrete molecular states.

<a id="A1.T2"></a>

Table 2: Identity conventions. Training exclusions additionally restrict
admissible intermediate states.

<a id="A1.T2.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:91.4pt">
Identity
</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:159.0pt">
Representations merged
</span></th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:107.3pt">
Use
</span></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_border_t&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:91.4pt">
Literal integer-bond graph
</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_border_t&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:159.0pt">
Atom renumberings preserving elements,
bond orders, and attached hydrogens. The chosen Kekulé assignment is
retained.
</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_border_t&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:107.3pt">
Training path joins and distance labels
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:91.4pt">
Canonical stereo-free aromatic SMILES
</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:159.0pt">
Atom renumberings and alternative
Kekulé assignments. Tautomers remain distinct.
</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:107.3pt">
Search deduplication
and consensus votes
</span></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_border_bb&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:91.4pt">
InChIKey14
</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_border_bb&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:159.0pt">
Structures assigned the same connectivity block by InChI,
including some tautomeric forms
</span></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_align_top&#x27;, &#x27;ltx_border_bb&#x27;]">
<span class="ltx_inline-block ltx_align_top" style="width:107.3pt">
Target exclusion, recovery, and final
connectivity ranking
</span></td></tr>
</tbody>
</table>

<a id="A2"></a>

## Appendix B Supervision Construction

<a id="A2.SS1"></a>

### B.1 Identity, Validity, and Held-Out Exclusion

Supervision and online search use the same action enumeration, application,
and validation code. Appendix <a href="#A1">A</a> defines the molecular
states, matching rules, and identity conventions.

Before PubChem pretraining pairs are mined, every validation and test
connectivity from both evaluation benchmarks is excluded from source and
target structures. Generated intermediates with an excluded connectivity are
also removed.

<a id="A2.SS2"></a>

### B.2 Exact-Fingerprint PubChem Pairs

For each formula, every valid one-edit product of every remaining PubChem
structure is generated and identical exact products are merged. Two PubChem
structures connected directly define a directed D1 pair. Two structures whose
expansions meet at a shared product define a D2 pair when no direct transition
exists. All valid first actions that realize a shortest direct connection or
enter a shortest shared intermediate are retained as positives.

Pairs are grouped by source molecule. Half of the sampled examples come from
contrast groups containing up to four D1 or D2 targets for the same source,
prioritizing different sets of optimal first edits and a mixture of distances.
The other half selects one pair from each sampled group to broaden coverage
across formulas and source molecules, preferring a D1 target when present and
otherwise using a D2 target. Each example uses the exact target fingerprint.

The mined corpus contains 986,681,148 directed source–target examples.
Pretraining samples 125 million examples with a 50:50 contrast/coverage
allocation. Contrast groups contribute at most four examples and coverage
groups one.

<a id="A2.SS3"></a>

### B.3 Target-Conditioned D1–D3 Supervision

A distance shell contains states at a given shortest-path distance from the
target. For a fixed target <code data-m>t</code>, define these shells and optimal first-action
sets as

<a id="A2.E10"></a>
<table>
<tbody>
<a id="A2.E10X"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathcal{D}_{k}(t)</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\{m:d_{\mathrm{train}}(m,t)=k\},</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="2" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(10)</td></tr>
<a id="A2.E10Xa"></a><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle\mathcal{A}^{+}(m;t)</code></td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_eqn_cell&#x27;]"><code data-m>\displaystyle=\{a\in\mathcal{A}(m):T(m,a)\in\mathcal{D}_{k-1}(t)\},\quad m\in\mathcal{D}_{k}(t),\ k\geq 1.</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

Here <code data-m>d_{\mathrm{train}}</code> uses the target class and training exclusions defined
in Appendix <a href="#A1.SS2">A.2</a>. Thus <code data-m>\mathcal{D}_{0}(t)</code> contains the
atom-renumbered versions of the reference target graph.

For the D1–D3 corpus, containing molecules with at most 35 heavy atoms,
each chosen training target is expanded through two edits. States are matched by the literal bond-and-hydrogen graph up to atom
renumbering. Held-out intermediates are excluded during construction, so the
resulting shells are complete in the admissible training graph. Reusing these
target neighborhoods avoids expanding every PubChem source through two steps.

Same-formula, target-excluded PubChem sources matching the target’s D1 or D2
shell receive the corresponding distance. Every source is expanded once and
its products are matched to the target shells. For a source outside the
two-step neighborhood, a valid join to the D2 shell gives a three-step path
after reversing the target-side path and mapping its atom indices to those
of the source-side meeting state. Shorter shell membership is checked first, so the joined path
certifies distance three to the chosen training goal. Every retained path is
replayed forward under the edit rules and exclusions described in
Appendix <a href="#A1.SS3">A.3</a>.

For a source <code data-m>m\in\mathcal{D}_{k}(t)</code>, every valid first action entering the
complete <code data-m>\mathcal{D}_{k-1}(t)</code> shell is positive. All such first actions are
retained for each selected training pair, with a replayed path witnessing each
one.

<a id="A2.SS3.SSS0.Px1"></a>

#### Larger molecules.

For molecules with more than 35 heavy atoms, we construct a separate D1–D2
corpus to avoid the cost of exhaustive two-step target expansion. We enumerate
the one-edit neighbors of each target and each same-formula PubChem source.
A direct source–target connection gives D1 supervision. If no direct connection
exists, a shared one-edit neighbor gives a shortest two-edit path. All source
edits entering such shared neighbors are retained as positive actions, and the
corresponding paths are replayed and verified. Thus, one-step expansion on each
side supplies supervision at distances one and two without a target D2 shell.

<a id="A2.SS3.SSS0.Px2"></a>

#### Training observations.

D3 sources are capped independently for each target spectrum by

<a id="A2.E11"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>N_{\mathrm{D3}}^{\mathrm{keep}}=\min\!\left(N_{\mathrm{D3}},\max(50,N_{\mathrm{D2}})\right).</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td>
<td rowspan="1" class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_eqno&#x27;, &#x27;ltx_align_middle&#x27;, &#x27;ltx_align_right&#x27;]">(11)</td></tr></tbody>
</table>

The D3 sets contain 378,563 source–target pairs for NPLIB1 and
1,677,732 for MassSpecGym. After pairing these with the target spectra,
the cap retains 155,625 and 6,486,972 training observations, respectively. Membership is selected by descending
MIST Bernoulli agreement for each spectrum, so spectra of the same target can
select different D3 sources. All available D1 and D2 observations are retained.

MIST predicts the target fingerprint from the spectrum, formula, and
formula-based peak annotations. The target structure supplies the shortest-path
labels. Training excludes source–target pairs at distance zero and mixes
D1–D3 examples for molecules with at most 35 heavy atoms with D1–D2 examples
for molecules with more than 35 heavy atoms, using the batch schedules in
Appendix <a href="#A4">D</a>.

<a id="A3"></a>

## Appendix C Fingerprint Correspondence Details

The candidate fingerprint is a binary radius-two Morgan fingerprint with
4,096 hashed bits, bond types enabled, and chirality disabled
(<a href="#bib.bib22">Rogers and Hahn, 2010</a>). Each of the 128 fingerprint tokens encodes a bit’s
identity, evidence type, target probability, candidate presence, and
uncertainty and discrepancy features. We initially allocate 48 tokens to
high-probability bits missing from the candidate, 48 to present bits with
low predicted support, and 32 to present bits with high predicted support.
Unfilled slots are filled from the remaining bits by confidence ranking.

The numerical features for a selected bit are

<a id="A3.Ex1"></a>
<table>
<tbody><tr class="[&#x27;ltx_equation&#x27;, &#x27;ltx_eqn_row&#x27;, &#x27;ltx_align_baseline&#x27;]">
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padleft&#x27;]"></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_align_center&#x27;]"><code data-m>(q_{i},x_{i},q_{i}(1-x_{i}),(1-q_{i})x_{i},q_{i}x_{i},q_{i}-x_{i},h(q_{i})),</code></td>
<td class="[&#x27;ltx_eqn_cell&#x27;, &#x27;ltx_eqn_center_padright&#x27;]"></td></tr></tbody>
</table>

where <code data-m>h(q)=-q\log q-(1-q)\log(1-q)</code> is Bernoulli entropy, with
<code data-m>h(0)=h(1)=0</code>. The discrepancy feature is signed.

The occurrence map retains every environment that generates each present bit.
Radius-zero membership contains only the center atom. Radius-one and
radius-two membership expand through the candidate adjacency and include the
corresponding heavy bonds. These relations connect fingerprint evidence to
atom and directed-bond tokens in the policy.
Atom relations distinguish centers and other members at each radius from
atoms outside the environment. Bond relations record how many endpoints
belong to an environment and whether the bond itself belongs. Missing bits
have a separate relation code because they have no occurrence in the candidate.

<a id="A4"></a>

## Appendix D Training Protocol

<a id="A4.SS1"></a>

### D.1 MIST Encoders and Input Processing

We use the released FRIGID MIST encoders mist&#95;canopus.pt for NPLIB1
and mist&#95;msg.pt for MassSpecGym.
Each benchmark uses one fixed MIST encoder for all training and evaluation
spectra.
NPLIB1 uses public formula-only peak assignments. MassSpecGym training uses
formula-only subformula assignment with 15 ppm tolerance. Protonated evaluation spectra use 20 ppm on both benchmarks.
Sodiated MassSpecGym evaluation uses 15 ppm. Peak assignment and fingerprint
prediction use the spectrum and formula.
Sodiated inference uses the same MassSpecGym encoder with corrected padding
and pairwise formula masks, a single square-root intensity transform, the raw
Top-60 peaks, and all peaks retained after annotation.
Fingerprint prediction uses the sodium adduct. The navigation policy does not
take adduct as an input. Adduct-dependent evidence enters through the MIST
fingerprint probabilities.

<a id="A4.SS2"></a>

### D.2 Network Configuration

All reported fingerprint policies use the same architecture. The embedding
width is 256, the feed-forward width is 512, and every attention block uses
eight heads. The target fingerprint encoder has two self-attention layers. The molecular encoder has six layers before the two atom–fingerprint
cross-attention layers and two layers afterward. Directed bond
representations use two self-attention and two fingerprint cross-attention
layers. Residual and attention dropout are both 0.1. Atom and bond
cross-attention gates and the global target gate are initialized with logit
<code data-m>-2</code>. Collision energy is not used.

Action heads concatenate directed-bond representations, action-type
embeddings, and global molecular features before an MLP. Type A averages
four equivalent endpoint orderings. Type B first constructs a hydrogen-transfer
representation from donor and recipient atom states and the global state,
combines it with directed-bond representations, and averages two orderings.
The averaged action representation is projected to a logit.

<a id="A4.SS3"></a>

### D.3 PubChem Pretraining

Pretraining uses four H100 GPUs with distributed data parallelism, global
batch size 256, and AdamW with learning rate <code data-m>4\times 10^{-4}</code>, weight decay
<code data-m>10^{-2}</code>, and <code data-m>\beta=(0.9,0.999)</code>. The learning rate follows cosine decay
to zero, starting at the specified rate. Gradient norm is clipped at 1.
We use full-precision training, one batch per optimizer step, and random seed 42.
The run processes 125 million examples in 488,282 optimizer steps,
saving checkpoints at 20 evenly spaced training milestones.
Downstream training begins from the checkpoint after 37,499,904 examples,
selected by validation Hit@1. We initialize the policy weights
from this checkpoint and reset the optimizer, learning-rate schedule, and
random states before fine-tuning.

<a id="A4.SS4"></a>

### D.4 Target-Conditioned Fine-Tuning

Fine-tuning minimizes Equation <a href="#S4.E4">4</a> and alternates batches from
the D1–D3 set (at most 35 heavy atoms) and the D1–D2 set (more than 35
heavy atoms).
NPLIB1 uses a 63:1 batch ratio, and MassSpecGym uses a 15:1 ratio.
After removing distance-zero pairs, the combined sets contain 314,220
training observations for NPLIB1 and 13,412,519 for MassSpecGym.
NPLIB1 trains for three epochs with 5,746 steps per epoch, and MassSpecGym
trains for one epoch with 221,855 steps. The reported NPLIB1 checkpoint is
from step 8,619, halfway through epoch two. The MassSpecGym checkpoint is
from the end of its training epoch.

Both models use one H100, batch size 64, learning rate <code data-m>5\times 10^{-5}</code>,
AdamW with weight decay <code data-m>10^{-2}</code> and <code data-m>\beta=(0.9,0.999)</code>, and cosine decay
to zero from the initial learning rate. Gradient norm is clipped at 1.
We use full precision, one batch per optimizer step, seed 42, and two data
loader workers with unpinned batches.

<a id="A5"></a>

## Appendix E Search Algorithm

Valid-action enumeration checks bond-order bounds and heavy-atom connectivity
using temporary adjacency arrays. Search materializes product states and
constructs RDKit molecules for fingerprinting only for selected top-<code data-m>P</code>
actions. These proposals can later be removed by duplicate/visited checks or
beam pruning. Trajectories use policy log probability to preserve sequences
of learned edit choices, which need not monotonically improve the current
molecule’s fingerprint agreement.

<a id="alg1"></a>

<span data-e style="font-weight:bold">Algorithm 1</span>  Multi-start policy beam search

0:

           Fingerprint probabilities <code data-m>q</code>, formula <code data-m>\mathcal{F}</code>, initial isomers
<code data-m>\{m_{0}^{k}\}_{k=1}^{K}</code>, policy <code data-m>p_{\theta}</code>, proposal width <code data-m>P</code>, beam width <code data-m>B</code>,
depth <code data-m>D</code>

1:

           <code data-m>\mathcal{C}\leftarrow\{m_{0}^{1},\ldots,m_{0}^{K}\}</code>

2:

           <span data-e style="font-weight:bold">for</span> <code data-m>k=1,\ldots,K</code> <span data-e style="font-weight:bold">do</span>

3:

            <code data-m>\mathcal{H}_{k}\leftarrow\{(m_{0}^{k},0)\}</code>. <code data-m>\mathcal{V}_{k}\leftarrow\{m_{0}^{k}\}</code>

4:

           <span data-e style="font-weight:bold">end</span> <span data-e style="font-weight:bold">for</span>

5:

           <span data-e style="font-weight:bold">for</span> <code data-m>d=1,\ldots,D</code> <span data-e style="font-weight:bold">do</span>

6:

            <span data-e style="font-weight:bold">for</span> <code data-m>k=1,\ldots,K</code> <span data-e style="font-weight:bold">do</span>

7:

             <code data-m>\mathcal{P}_{k}\leftarrow\emptyset</code>

8:

             <span data-e style="font-weight:bold">for</span> <code data-m>(m,L)\in\mathcal{H}_{k}</code> <span data-e style="font-weight:bold">do</span>

9:

              enumerate valid edits <code data-m>\mathcal{A}(m)</code>

10:

              <span data-e style="font-weight:bold">for</span> top-<code data-m>P</code> actions <code data-m>a</code> under <code data-m>p_{\theta}(\cdot\mid m,q,\mathcal{F})</code> <span data-e style="font-weight:bold">do</span>

11:

               <code data-m>m^{\prime}\leftarrow T(m,a)</code>.
<code data-m>L^{\prime}\leftarrow L+\log p_{\theta}(a\mid m,q,\mathcal{F})</code>

12:

               add <code data-m>(m^{\prime},L^{\prime})</code> to <code data-m>\mathcal{P}_{k}</code>

13:

              <span data-e style="font-weight:bold">end</span> <span data-e style="font-weight:bold">for</span>

14:

             <span data-e style="font-weight:bold">end</span> <span data-e style="font-weight:bold">for</span>

15:

             remove members of <code data-m>\mathcal{V}_{k}</code> and deduplicate <code data-m>\mathcal{P}_{k}</code>,
retaining the largest <code data-m>L^{\prime}</code> per structure

16:

             <code data-m>\mathcal{H}_{k}\leftarrow</code> top-<code data-m>B</code> members of <code data-m>\mathcal{P}_{k}</code> by <code data-m>L^{\prime}</code>

17:

             <code data-m>\mathcal{V}_{k}\leftarrow\mathcal{V}_{k}\cup\{m^{\prime}:(m^{\prime},L^{\prime})\in\mathcal{P}_{k}\}</code>

18:

             <code data-m>\mathcal{C}\leftarrow\mathcal{C}\cup\{m^{\prime}:(m^{\prime},L^{\prime})\in\mathcal{H}_{k}\}</code>

19:

            <span data-e style="font-weight:bold">end</span> <span data-e style="font-weight:bold">for</span>

20:

           <span data-e style="font-weight:bold">end</span> <span data-e style="font-weight:bold">for</span>

21:

           compute multi-start support <code data-m>c(m)</code> for every <code data-m>m\in\mathcal{C}</code>,
including each seed’s depth-zero visit

22:

           <span data-e style="font-weight:bold">return</span> unique InChIKey14 classes ranked using the score in
Section <a href="#S4.SS6">4.6</a>

<a id="A6"></a>

## Appendix F Evaluation Protocol and Baseline Comparisons

<a id="A6.SS1"></a>

### F.1 Conventions

Unless stated otherwise, GEMS uses up to <code data-m>K=5</code> MIST-ranked, target-excluded
PubChem starts, <code data-m>P=B=16</code>, <code data-m>D=3</code>, <code data-m>\lambda=16</code>, and the reported checkpoint for
each benchmark. Query-level results use all 803 NPLIB1 and 17,556 MassSpecGym
test queries. MassSpecGym results pool 14,066 protonated and 3,490 sodiated
spectra. Queries without starts count as failures. With PubChem
initialization, these are 17 NPLIB1 and 200 MassSpecGym queries (129
protonated and 71 sodiated). Appendix <a href="#A8.SS3">H.3</a> gives the
corresponding counts for generated pools.

Reach is the fraction of queries whose retained candidate pool contains a
structure with the target’s InChIKey14. It does not depend on ranking and is an
upper bound on Hit@<code data-m>k</code>. Per-seed reach, used in Appendix <a href="#A9">I</a>,
is the fraction of seed–target pairs whose own retained lineage contains the
target. Queries without starts contribute no pairs, and queries with more
starts receive more weight.

Results at a depth <code data-m>D</code> below the searched maximum are prefixes of longer
searches, with candidates and consensus votes restricted to states retained by
depth <code data-m>D</code>. A target first recovered at depth <code data-m>D</code> shows a path of <code data-m>D</code> edits, but
the beam may have discarded a shorter one.

Labels such as MIST and Exact FP name the fingerprint used for navigation,
ranking, or both. Exact FP is computed from the target structure. It is an
oracle diagnostic that is unavailable at inference. Starting sets are fixed
across corresponding MIST and exact-fingerprint conditions. Ranked starting
sets are selected with MIST. Each training setting uses one random seed.
The random-five comparison in Appendix <a href="#A8.SS1">H.1</a>
reports repeated starting-set selections.

<a id="A6.SS2"></a>

### F.2 Structural Metrics and Published Baselines

Tables <a href="#A6.T3">3</a> and <a href="#A6.T4">4</a> give the
complete published comparisons. NPLIB1 values come from FRIGID Table 1.
MassSpecGym values come from <em><span data-e style="font-style:italic">MassSpecGym in the Wild</span></em> Table 9, with
FRIGID-base from FRIGID Table 1. We use the corrected MolForge results.
<em><span data-e style="font-style:italic">MS-GPT (published)</span></em> provides contextual comparisons
(<a href="#bib.bib24">Zhao et al., 2026</a>), with a different NPLIB1 split from ours. For numerical
comparisons and refinement experiments, we use <em><span data-e style="font-style:italic">MS-GPT (ours)</span></em>, our
best-effort reproduction retrained on the same benchmark splits after
correcting the MIST attention masking issue described below. This reproduction
has not been validated by the original authors.
The reproduction uses the same full test sets and FRIGID-compatible structural
metric implementation as GEMS. The NPLIB1 adapter checkpoint was selected
on its 396 validation spectra, and the MassSpecGym checkpoint by validation
cross-entropy.

<a id="A6.SS2.SSS0.Px1"></a>

#### MIST masking in MS-GPT.

The released MS-GPT implementation retains the MIST padding-mask issue
documented in <em><span data-e style="font-style:italic">MassSpecGym in the Wild</span></em>
(<a href="#bib.bib25">Liu et al., 2026</a>, Section 6.1.1).<a id="footnote2"></a><sup>2</sup><sup>2</sup>
2

              Code inspected at
<a href="https://github.com/VIKI623/MS-GPT/blob/f2c844e61f079051baf3014c33df5ba2f0524363/src/ms_gpt/external/mist/transformer_layer.py#L630-L635">MS-GPT commit f2c844e</a>.
Padded tokens can contribute to attention, making fingerprint predictions
depend on batch padding. GEMS excludes padded tokens from attention. The effect of the released
masking code on MS-GPT’s reported accuracy has not been measured.

GEMS structural metrics use the ranked top-ten unique InChIKey14 candidates
and include every test query. We reuse FRIGID’s implementation with RDKit
2026.3.5, myopic&#95;mces 1.2.2, and PuLP 3.3.2. Molecules are converted
through InChI, tautomer-canonicalized using FRIGID’s two-transform canonicalizer,
and stripped of stereochemistry. Tanimoto uses binary radius-two Morgan
fingerprints with 2,048 bits. For each query, Top-<code data-m>k</code> Tanimoto is the maximum
similarity among its first <code data-m>k</code> candidates, averaged over all queries.

MCES (maximum common edge subgraph) distance measures differences in molecular
bonding under the best correspondence between atoms of the same element,
accounting for bond order. Lower values indicate closer structural agreement,
including when a candidate is not an exact match.

We report thresholded MCES with threshold 15. FRIGID’s evaluator removes
invalid or disconnected structures and duplicate InChIs from the first ten
ranked candidates, preserving order without backfilling. Thresholded scoring
can return lower bounds instead of exact distances. If canonicalization or
MCES computation fails, the evaluator substitutes a bond-count score: the
sum of target and candidate bond counts, or twice the target bond count.
For each query, Top-<code data-m>k</code> MCES is the minimum returned score among the first
<code data-m>k</code> remaining candidates, capped at 100 and averaged over all test queries. Queries
without eligible candidates receive MCES 100 and Tanimoto zero. In our
best-effort MS-GPT reproduction, 106 NPLIB1 and 3,295 MassSpecGym queries have
no eligible candidates after structural preprocessing. Their MCES-100
penalties contribute 13.20 and 18.77, respectively, to the reported mean MCES.

The full results show the same pattern as Table <a href="#S5.T1">1</a>: GEMS
improves exact-match accuracy and Top-10 Tanimoto over the baselines evaluated
on the same splits. FRIGID has lower MCES on NPLIB1. On MassSpecGym, GEMS reduces both
MCES measures relative to FRIGID, while FOAM has lower Top-10 MCES
(6.06 versus 8.26).

<a id="A6.T3"></a>

Table 3: NPLIB1 known-formula baselines and GEMS variants. Non-MS-GPT published values come from FRIGID Table 1 (<a href="#bib.bib23">Bohde et al., 2026</a>). <code data-m>\dagger</code>: our best-effort same-split MS-GPT reproduction with corrected masking and retraining. <code data-m>\ddagger</code>: published MS-GPT values are contextual comparisons with protocol qualifications in this section (<a href="#bib.bib24">Zhao et al., 2026</a>). All GEMS variants use up to five starts, <code data-m>P=B=16</code>, <code data-m>D=3</code>, and <code data-m>\lambda=16</code>. PubChem starts exclude the target connectivity. The one-edit row additionally excludes every target-specific one-edit neighbor connectivity group, without a Tanimoto filter. Generator and Tanimoto-filtered starts follow Table <a href="#S5.T1">1</a>. Our evaluations retain all test queries. Best displayed values are bold, including ties.

<a id="A6.T3.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Method</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">MCES@1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">Tani.@1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">MCES@10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">Tani.@10</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Spec2Mol</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">48.57</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.12</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">17.58</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.16</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MADGEN</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2.10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">20.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.22</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2.39</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">12.69</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.27</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST + Neuraldecipher</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2.32</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.26</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.35</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">6.11</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.53</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.43</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST + MolForge</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2.24</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">14.16</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.40</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">5.11</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.96</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.47</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST + MSNovelist</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">5.40</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">13.10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.34</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.04</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.57</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.44</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-BART</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">7.45</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">9.66</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.44</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.99</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.31</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.51</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">DiffMS</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.34</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.46</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.35</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">15.44</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.54</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.47</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID-base</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">19.80</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">7.88</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.54</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.41</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">6.20</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.61</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.03</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">7.10</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.58</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">33.37</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">5.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.64</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT (published)<sup><span data-e style="font-style:italic">‡</span></sup></th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">29.76</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">7.38</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">0.61</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">41.07</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">5.51</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.67</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT<sup><span data-e style="font-style:italic">†</span></sup></th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">21.05</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">18.49</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.50</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.64</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">17.79</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.54</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MS-GPT<sup><span data-e style="font-style:italic">†</span></sup> <code data-m>\rightarrow</code> GEMS</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">26.28</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">20.61</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.52</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">42.22</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">19.54</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.60</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID-base <code data-m>\rightarrow</code> GEMS</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.02</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.38</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">43.34</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.23</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.64</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (PubChem, Tani. <code data-m>&lt;0.7</code>)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.90</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.59</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.45</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">6.97</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.67</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (one-edit starts excluded)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.53</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">8.69</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.55</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">42.22</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">7.06</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.66</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">GEMS</span></th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">29.64</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">7.73</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">0.59</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">50.81</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">6.08</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.71</span></td></tr>
</tbody>
</table>

<a id="A6.T4"></a>

Table 4: MassSpecGym known-formula baselines and GEMS variants. Non-MS-GPT published values come from MassSpecGym in the Wild Table 9 (<a href="#bib.bib25">Liu et al., 2026</a>), with FRIGID-base from FRIGID Table 1 (<a href="#bib.bib23">Bohde et al., 2026</a>). <code data-m>\dagger</code>: our best-effort same-split MS-GPT reproduction with corrected masking and retraining. <code data-m>\ddagger</code>: published MS-GPT values are contextual comparisons with protocol qualifications in this section (<a href="#bib.bib24">Zhao et al., 2026</a>). All GEMS variants use up to five starts, <code data-m>P=B=16</code>, <code data-m>D=3</code>, and <code data-m>\lambda=16</code>. PubChem starts exclude the target connectivity. The one-edit row additionally excludes every target-specific one-edit neighbor connectivity group, without a Tanimoto filter. Generator and Tanimoto-filtered starts follow Table <a href="#S5.T1">1</a>. Our evaluations retain all test queries. Best displayed values are bold, including ties.

<a id="A6.T4.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Method</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">MCES@1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">Tani.@1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">MCES@10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">Tani.@10</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST + MSNovelist</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">39.84</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.06</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">18.83</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.15</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Spec2Mol</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">36.78</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.12</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">36.02</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.16</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST + Neuraldecipher</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.93</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.14</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">21.76</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.16</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MADGEN</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.31</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.47</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.20</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.54</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">16.84</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.26</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-BART</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.07</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">16.47</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.23</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.11</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">15.12</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.28</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">DiffMS</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2.30</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">13.96</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.28</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">4.25</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.68</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.39</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FOAM (DiffMS + PubChem)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.50</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">12.21</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.35</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.28</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><span data-e style="font-weight:bold">6.06</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.53</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST + MolForge (corrected)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.73</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.15</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.37</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">14.48</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">17.88</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.41</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID-base</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">16.09</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">15.02</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.41</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">18.19</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.95</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.46</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">18.29</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">13.49</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.43</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.65</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.47</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT (published)<sup><span data-e style="font-style:italic">‡</span></sup></th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.91</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">15.50</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.52</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.65</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.74</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.54</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT<sup><span data-e style="font-style:italic">†</span></sup></th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.23</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.15</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.48</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.70</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.71</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.50</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MS-GPT<sup><span data-e style="font-style:italic">†</span></sup> <code data-m>\rightarrow</code> GEMS</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">26.66</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.48</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">34.07</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.91</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.52</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (PubChem, Tani. <code data-m>&lt;0.7</code>)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.93</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.95</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.50</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">31.75</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">9.61</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.55</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (one-edit starts excluded)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.44</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.02</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.49</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.57</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">9.65</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.55</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">GEMS</span></th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">30.22</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">9.68</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.55</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">41.33</span></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">8.26</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><span data-e style="font-weight:bold">0.61</span></td></tr>
</tbody>
</table>

<a id="A7"></a>

## Appendix G Learning the Navigation Policy

<a id="A7.SS1"></a>

### G.1 Pretraining and Supervision

Table <a href="#A7.T5">5</a> compares random-weight and trained policies
under the same MIST-guided search and <code data-m>\lambda=16</code> ranking. The random-weight
policy uses the reported architecture without training and gives
<code data-m>4.61\pm 2.90</code>% Hit@1 and <code data-m>8.30\pm 5.29</code>% reach on NPLIB1 across three
weight initializations (mean <code data-m>\pm</code> sample standard deviation), well below every
trained NPLIB1 policy. Training improves performance under this fixed proposal and beam budget.

PubChem pretraining alone gives 28.89% Hit@1 on NPLIB1 without downstream
fine-tuning, exceeding supervised training from scratch at 28.02%, although
its Hit@10 and reach are lower. Fine-tuning adds 0.75 percentage points in
Hit@1, 3.99 in Hit@10, and 7.72 in reach. It therefore improves identification
as well as recovery. This contrast combines downstream training with
adaptation from exact target fingerprints to MIST predictions.

Pretraining followed by fine-tuning outperforms supervised training from
scratch in Hit@1, Hit@10, and reach on both benchmarks. The supervised models
use the same benchmark-specific navigation examples and validation-selected checkpoints.
From-scratch training uses six epochs on NPLIB1 and two on MassSpecGym,
with an initial learning rate of <code data-m>10^{-4}</code> and cosine decay to zero without
warmup on both benchmarks.

<a id="A7.T5"></a>

Table 5: Evaluation of random-weight and trained policies with <code data-m>K=5</code>, <code data-m>P=B=16</code>, <code data-m>D=3</code>, MIST fingerprints for navigation and ranking, and <code data-m>\lambda=16</code>. All 803 NPLIB1 and 17,556 MassSpecGym queries count. Pretrained only uses the PubChem checkpoint without downstream fine-tuning. Pretraining uses exact target fingerprints as inputs. REINFORCE uses MIST inputs and exact target fingerprints for its training reward. The random-weight row reports mean <code data-m>\pm</code> sample standard deviation across three weight initializations. Each trained setting uses one training random seed. Training schedules and selection details are given in the text.

<a id="A7.T5.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Dataset</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Policy</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">Reach</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Random weights</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>4.61\pm 2.90</code></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>7.97\pm 4.98</code></td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]"><code data-m>8.30\pm 5.29</code></td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">RL from scratch (exact-FP reward)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.78</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">42.59</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47.20</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Supervised from scratch</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.02</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47.45</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">52.80</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Pretrained only</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.89</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.82</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">50.06</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Pretrained + fine-tuned</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.64</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">50.81</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.78</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Supervised from scratch</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">29.14</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">39.46</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">44.20</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">Pretrained + fine-tuned</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">30.22</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">41.33</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">46.88</td></tr>
</tbody>
</table>

<a id="A7.SS1.SSS0.Px1"></a>

#### Shortest-path supervision versus REINFORCE.

We compare training from scratch with shortest-path supervision against
REINFORCE using exact-target-fingerprint rewards on NPLIB1. The matched
recipe uses the same source–spectrum training examples, source-batch
schedule, global batch size of 64, and optimizer schedule. REINFORCE samples
32 three-edit trajectories per source. Rewards measure improvement in the
best Bernoulli agreement with the exact target fingerprint along a trajectory,
divided by 100, with a leave-one-out baseline across trajectories. Policy
inputs remain MIST predictions. The training schedule specifies 34,476
updates over six epochs, with four validation evaluations per epoch. Both
selected checkpoints are at step 27,293, with supervised checkpoint selection
based on <code data-m>\lambda=16</code> validation Hit@1.

Shortest-path supervision exceeds REINFORCE in Hit@1, Hit@10, and reach
(Table <a href="#A7.T5">5</a>). Matching the update and source-exposure
schedules does not match GPU-hours or establish
variability across training runs. The comparison does not isolate the effect
of retaining multiple optimal actions rather than one.

<a id="A7.SS2"></a>

### G.2 Learned Search versus Enumerate &amp; Score

Table <a href="#A7.T6">6</a> reports the accuracy and cost of each depth-three
configuration. At <code data-m>P=B=4</code>, GEMS gives 27.65% Hit@1 on NPLIB1 and 29.18% on
MassSpecGym, with processing times of 81.11 and
1,456.71 seconds. This setting costs less than width sixteen,
but recovers fewer targets. At the same beam width four, E&amp;S
reaches 54.17% of NPLIB1 targets and 44.24% of MassSpecGym targets, compared
with 49.07% and 41.35% for GEMS. GEMS has higher Hit@1 on both benchmarks
at this width and reduces processing time by factors of
31.1 and 60.0,
respectively. E&amp;S has higher NPLIB1 Hit@10.

Increasing the learned beam to sixteen raises reach to 57.78% and 46.88%.
At this width, GEMS exceeds every tested E&amp;S width in Hit@1, Hit@10, and reach.
Compared with the widest tested E&amp;S beam (<code data-m>B=4</code>), GEMS reduces reported
runtime by factors of 12.6 on NPLIB1 and
21.4 on MassSpecGym.

<a id="A7.T6"></a>

Table 6: GEMS versus Enumerate &amp; Score (E&amp;S), with <code data-m>K=5</code>, <code data-m>D=3</code> and <code data-m>\lambda=16</code>. Each search task uses 32 physical CPU cores and 32 workers; GEMS also uses one H100. NPLIB1 GEMS at <code data-m>P=B=16</code> reports end-to-end wall time, including loading and output writing. Other runtime entries report accumulated processing time for preprocessing, retrieval, search, and final ranking (Appendix <a href="#A11.SS2">K.2</a>). MassSpecGym search covers 16 tasks.

<a id="A7.T6.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th colspan="5" style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">NPLIB1</span></th>
<th colspan="5" style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;]">

Search
(Params.)
</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@1</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@10</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Reach</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">

Search
(s)
</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">

Runtime
(s)
</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@1</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@10</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Reach</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">

Search
(s)
</th>
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">

Runtime
(s)
</th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">E&amp;S, <code data-m>B=1</code></th>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.40</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">43.84</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">44.21</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">770.01</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">802.88</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">28.03</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">37.98</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">38.57</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25,250.45</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25,351.17</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">E&amp;S, <code data-m>B=2</code></th>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.65</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47.57</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">50.19</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1,364.69</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1,397.98</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.18</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">39.25</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">41.55</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47,022.92</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">47,131.94</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">E&amp;S, <code data-m>B=4</code></th>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.03</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">49.07</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">54.17</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2,491.07</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">2,524.59</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.16</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">39.05</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">44.24</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">87,247.68</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">87,372.32</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS, <code data-m>P=B=4</code></th>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.65</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47.07</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">49.07</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47.14</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">81.11</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.18</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">39.39</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">41.35</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1,333.48</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">1,456.71</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">GEMS, <code data-m>P=B=16</code></th>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">29.64</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">50.81</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">57.78</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">129.28</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">200.12</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">30.22</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">41.33</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">46.88</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">3,869.90</td>
<td style="padding-left:2.4pt;padding-right:2.4pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">4,091.00</td></tr>
</tbody>
</table>

<a id="A8"></a>

## Appendix H Where Search Starts

<a id="A8.SS1"></a>

### H.1 PubChem Starting Sets

Table <a href="#A8.T7">7</a> compares query-level identification and
recovery across four NPLIB1 starting sets at depths three, five, and ten.
The full-catalog and sampled-250 settings select up to five starts by MIST
agreement, using either the complete same-formula PubChem pool or a uniform
250-candidate draw. Random starts are the first up to 100 candidates of that
draw before fingerprint sorting. The fixed random-five condition uses their
first five starts. The same trained checkpoint and <code data-m>P=B=16</code> are used throughout.
MIST and exact-fingerprint conditions share the same starts, and each uses
its stated fingerprints for both navigation and ranking. Candidates and
consensus votes are restricted to the corresponding depth and starting set.

<a id="A8.T7"></a>

Table 7: NPLIB1 query-level Hit@1, Hit@10, and reach (%) across initialization and depth, with <code data-m>P=B=16</code>, <code data-m>\lambda=16</code>, and the same trained checkpoint. All 803 queries count, including 17 without starts. MIST and Exact FP specify both navigation and ranking. Starts are fixed across guidance conditions. Random, up to 5 uses the first five starts of the random-100 searches. The ten-repeat random-five comparison is reported separately in the text.

<a id="A8.T7.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th rowspan="2" style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Initialization</th>
<th rowspan="2" style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>D</code></th>
<th colspan="3" style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MIST</span></th>
<th colspan="3" style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">Exact FP (oracle)</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@1</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@10</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Reach</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@1</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@10</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Reach</th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Full-catalog MIST, up to 5</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">3</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">29.64</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">50.81</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">57.78</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">68.99</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">72.73</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">72.85</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.76</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">50.56</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">58.78</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">73.23</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">77.58</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">77.96</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.64</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">50.81</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">59.90</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">79.45</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">84.43</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">84.93</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Sampled-250 MIST, up to 5</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">3</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">26.15</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">43.46</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">50.44</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">61.15</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">64.38</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">64.51</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.90</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">53.80</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">68.99</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">73.23</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">73.60</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.90</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">48.19</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">56.54</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">77.58</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">82.57</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">83.06</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Random, up to 5 (fixed)</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">3</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">11.83</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">18.93</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">22.17</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">29.76</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">32.50</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">32.63</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">17.43</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.27</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">32.88</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">48.69</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">52.43</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">52.80</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.29</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">35.24</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">40.85</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">68.62</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">72.23</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">72.60</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Random, up to 100</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">3</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.53</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">43.96</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">57.66</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">66.63</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">69.74</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">69.74</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.40</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.58</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">62.39</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">76.96</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">80.32</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;]">80.57</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">10</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">28.89</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">49.07</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">66.00</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">85.43</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">89.54</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_nopad_r&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">89.91</td></tr>
</tbody>
</table>

<a id="A8.SS1.SSS0.Px1"></a>

#### Start quality.

Under MIST guidance, full-catalog MIST selection gives the strongest D3
results among the tested initializations. Ranking within a 250-candidate
sample lowers Hit@1 from 29.64% to 26.15% and reach from 57.78% to
50.44%. Up to 100 random starts nearly match full-catalog reach at 57.66%,
but identify fewer targets, with 25.53% Hit@1.

<a id="A8.SS1.SSS0.Px2"></a>

#### Depth and identification.

Deeper search partly compensates for weaker starts. At D10, the fixed
random-five setting achieves 22.29% Hit@1 and 40.85% reach, still below
the full-catalog ranked setting at D3. At D10, the random-100 setting reaches
more targets than the ranked setting (66.00% versus 59.90%), but identifies
fewer (28.89% versus 29.64% Hit@1).

<a id="A8.SS1.SSS0.Px3"></a>

#### Exact guidance.

With exact fingerprints, the fixed random-five setting at D10 nearly matches
full-catalog ranked reach at D3 (72.60% versus 72.85%). Exact-guided search
from up to 100 random starts recovers the target for 89.91% of queries by
D10. These starting sets therefore contain useful edit paths that MIST-guided
search does not fully exploit.

<a id="A8.SS1.SSS0.Px4"></a>

#### Repeated random-five selection.

Across ten runs drawing up to five starts from the same fixed random-100
pool, D3 Hit@1 is <code data-m>11.41\pm 0.73\%</code>, Hit@10 is <code data-m>20.40\pm 0.74\%</code>, and reach
is <code data-m>23.79\pm 1.00\%</code> (mean <code data-m>\pm</code> sample standard deviation). These runs use
different subsets from the fixed five-start prefix in
Table <a href="#A8.T7">7</a>.

<a id="A8.SS2"></a>

### H.2 Starts Filtered by Similarity to the Target

Target-excluded PubChem starts can still include close analogs of the target.
Motivated by the analysis of close analogs in pretraining data by
<a href="#bib.bib25">Liu et al. (2026)</a>, we test sensitivity to similar structures
among inference-time starts. We exclude candidates whose Tanimoto similarity
to the target is at or above each cutoff, using radius-two, 2,048-bit Morgan
fingerprints after the molecular standardization described in
Appendix <a href="#A6.SS2">F.2</a>. In a separate condition, we exclude
all target-specific connectivity groups identified as one-edit neighbors
by exhaustive enumeration. Both conditions retain target-connectivity
exclusion. We then select up to five remaining candidates from the full
same-formula catalog by MIST agreement. The checkpoint, search settings,
and final ranking remain unchanged.

<a id="A8.T8"></a>

Table 8: Hit@1, Hit@10, and reach (%) at <code data-m>D=3</code>, with <code data-m>P=B=16</code>, <code data-m>\lambda=16</code>, and up to five MIST-ranked starts after exclusion. Tanimoto rows keep only starts below the cutoff. One-edit exclusion removes every starting connectivity one valid edit from the target. Target-connectivity exclusion applies throughout. MassSpecGym Tanimoto filtering was evaluated at cutoffs of 0.7 and above. All test queries count, including those without starts.

<a id="A8.T8.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th colspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">NPLIB1</th>
<th colspan="3" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">MassSpecGym</th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;]">Starts removed</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@1</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@10</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Reach</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@1</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@10</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Reach</th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Target only (reported)</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">29.64</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">50.81</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">57.78</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">30.22</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">41.33</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">46.88</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Tanimoto <code data-m>\geq 0.9</code></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.39</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">50.44</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.04</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.94</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">40.62</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.07</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Tanimoto <code data-m>\geq 0.8</code></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.27</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">49.07</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">55.79</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.49</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">38.29</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">42.61</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Tanimoto <code data-m>\geq 0.7</code></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.90</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.45</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">52.18</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.93</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">31.75</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">34.64</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Tanimoto <code data-m>\geq 0.6</code></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.16</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">42.84</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47.95</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">–</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">–</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">–</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Tanimoto <code data-m>\geq 0.5</code></th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">21.92</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">36.36</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">40.10</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">–</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">–</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">–</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">One edit from target</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">25.53</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">42.22</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">46.58</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">22.44</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">29.57</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">32.03</td></tr>
</tbody>
</table>

<a id="A8.SS2.SSS0.Px1"></a>

#### Results.

Accuracy falls as stricter similarity cutoffs are applied
(Table <a href="#A8.T8">8</a>). At a cutoff of 0.7, the threshold used
for close analogs in <em><span data-e style="font-style:italic">MassSpecGym in the Wild</span></em>
(<a href="#bib.bib25">Liu et al., 2026</a>), GEMS gives 27.90%/46.45% Hit@1/Hit@10 on
NPLIB1 and 23.93%/31.75% on MassSpecGym, above FRIGID’s
25.03%/33.37% and 18.29%/22.00%
(Table <a href="#S5.T1">1</a>). MassSpecGym is more sensitive to the filter,
losing about 6.3 Hit@1 points at 0.7 compared with 1.7 on NPLIB1. On NPLIB1,
Hit@1 falls below FRIGID’s only at a cutoff of 0.5 (21.92%), while Hit@10
remains higher (36.36% versus 33.37%). At this cutoff, additional edit
rounds raise NPLIB1 Hit@1 from 9.34% at <code data-m>D=1</code> to 19.05% at <code data-m>D=2</code> and
21.92% at <code data-m>D=3</code>.

With up to five MIST-ranked starts and <code data-m>P=B=16</code>, the D1/D2/D3 Hit@1
values are 27.02%/29.39%/29.64% on NPLIB1 and
30.09%/30.43%/30.22% on MassSpecGym without Tanimoto filtering.
At cutoff 0.7, they are 22.79%/27.27%/27.90% and
18.75%/22.76%/23.93%, respectively. The D1–D2 gains are therefore
4.48 and 4.02 percentage points after filtering, compared with 2.37 and
0.34 without it; the D2–D3 gains are 0.62 and 1.17, compared with
0.25 and <code data-m>-0.21</code>. Gains are computed from hit counts before rounding.

With every one-edit neighbor removed, no target is recovered at <code data-m>D=1</code>.
Every target recovered by <code data-m>D=3</code> is therefore reached through two or three
edits. GEMS gives 25.53%/42.22% Hit@1/Hit@10 on NPLIB1 and
22.44%/29.57% on MassSpecGym, still above FRIGID on both benchmarks.
Increasing depth from two to three raises
Hit@1 from 24.16% to 25.53% on NPLIB1 and from 20.31% to 22.44% on
MassSpecGym.
With target exclusion alone, the corresponding Hit@1 values change from
29.39% to 29.64% on NPLIB1 and from 30.43% to 30.22% on MassSpecGym.
These depth comparisons use up to five starts and <code data-m>P=B=16</code>.

Additional starts give larger identification gains under stricter similarity
filtering. Increasing the maximum number of starts from five to twenty raises
NPLIB1 Hit@1 by 0.75 points without filtering and by 2.12 points at a cutoff
of 0.5, and Hit@10 by 1.99 and 5.35 points, respectively. Reach rises by
about eight to nine points at every cutoff.

<a id="A8.SS3"></a>

### H.3 Generated Starting Pools and Refinement

For both FRIGID and MS-GPT, we select up to five executable same-formula
candidates by MIST Bernoulli score, retaining the target when present.
The original-ranking rows in Table <a href="#A8.T10">10</a> preserve
each generator’s output order. Selected (D0) evaluates the chosen
starts, and GEMS (D3) adds states retained during three edit rounds from those
same starts. Both use MIST fingerprints and <code data-m>\lambda=16</code> ranking, with
<code data-m>P=B=16</code> for search. All 803 NPLIB1 and 17,556 MassSpecGym queries remain
included, counting queries without executable starts as misses.

<a id="A8.SS3.SSS0.Px1"></a>

#### FRIGID candidate pools.

The NPLIB1 FRIGID-base pool is the initial round of the same run that produces
the final FRIGID pool. Its 65,151 candidates precede all ICEBERG
refinement. FRIGID selects up to twelve parents by its own ranking in each
of 24 refinement rounds, producing eight masked variants per parent and
adding 32 fresh samples. Missing refinement slots are filled with fresh
samples. GEMS and FRIGID therefore share the initial generated pool, while
parent selection, ranking, and computational budgets differ.
For further refinement, GEMS selects from the top 128 saved candidates per
query after the 24 FRIGID refinement rounds. The original FRIGID row reports
identification accuracy only because the full cumulative pool was not saved.
There are 45 NPLIB1 queries without executable
FRIGID-base starts and 23 without executable
refined FRIGID starts. MassSpecGym includes 474 queries for which FRIGID-base outputs are
unavailable.

<a id="A8.SS3.SSS0.Px2"></a>

#### MS-GPT candidate pools.

We use outputs from our best-effort corrected and retrained MS-GPT
reproduction (Appendix <a href="#A6.SS2">F.2</a>), applying the same
MIST-based selection and GEMS refinement procedure. There are 128 NPLIB1
and 3,633 MassSpecGym queries without executable selected starts.

<a id="A8.SS3.SSS0.Px3"></a>

#### Proximity of generated starts.

Table <a href="#A8.T9">9</a> compares the three NPLIB1 starting
pools. D0 checks whether a selected start already matches the target, and
D1 exhaustively enumerates every valid one-edit product. D2/D3 combine this
coverage with saved MIST- and oracle-guided paths, giving lower bounds on
the fraction of queries with a start within that many edits.
Among queries without a correct selected start, three-edit coverage is at
least 292/611 (47.79%) for FRIGID-base, 275/561 (49.02%) for refined FRIGID,
and 240/582 (41.24%) for MS-GPT. Queries without starts remain included.
These conditional sets differ between generators. The counts establish
proximity of the selected starts, independently of final ranking.

<a id="A8.T9"></a>

Table 9: NPLIB1 queries with at least one selected start within D edits of the target. Each generator pool supplies up to five MIST-selected starts. All 803 queries count, including those without starts. D0/D1 are exact. D2/D3 are lower bounds combining exhaustive one-edit coverage with saved MIST- and oracle-guided paths. MS-GPT (ours) is our best-effort reproduction. These counts measure proximity, independently of final ranking.

<a id="A8.T9.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th colspan="2" style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">FRIGID-base</th>
<th colspan="2" style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">FRIGID after refinement</th>
<th colspan="2" style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">MS-GPT (ours)</th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;]">Maximum edits</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Queries</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">%</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Queries</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">%</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Queries</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">%</th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">D0</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">192</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">23.91</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">242</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">30.14</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">221</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">27.52</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">D1</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">319</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">39.73</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">377</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.95</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">344</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">42.84</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">D2</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>\geq</code>420</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>\geq</code>52.30</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>\geq</code>453</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>\geq</code>56.41</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>\geq</code>410</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]"><code data-m>\geq</code>51.06</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">D3</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\geq</code>484</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\geq</code>60.27</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\geq</code>517</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\geq</code>64.38</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\geq</code>461</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]"><code data-m>\geq</code>57.41</td></tr>
</tbody>
</table>

<a id="A8.SS3.SSS0.Px4"></a>

#### Refinement results.

Table <a href="#A8.T10">10</a> compares the original generator rankings,
selected starts, and GEMS refinement. Three edit rounds improve Hit@1,
Hit@10, and reach over the selected-start baseline for every evaluated
generator pool. On NPLIB1, GEMS exceeds our FRIGID run’s original Hit@1 of
24.03%, reaching 28.02% from its initial pool and 28.27% from its refined
pool. GEMS also improves on the original ranking of our best-effort MS-GPT
reproduction, raising Hit@1 from 21.05% to 26.28% on NPLIB1 and from
23.23% to 25.56% on MassSpecGym. These results use MIST predictions for
both navigation and ranking.

<a id="A8.T10"></a>

Table 10: Generator outputs and GEMS refinement. FRIGID-base and FRIGID are the initial and final pools of the same NPLIB1 run. MS-GPT (ours) is our best-effort reproduction with corrected masking and retraining. Original ranking uses the generator output order. Selected (D0) and GEMS (D3) use the same up-to-five MIST-ranked starts and <code data-m>\lambda=16</code>. All 803 NPLIB1 and 17,556 MassSpecGym queries count. Oracle results are separate in Table <a href="#A8.T11">11</a>.

<a id="A8.T10.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Dataset</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Initializer</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Stage</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">Reach</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">FRIGID-base</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Selected (D0)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">20.42</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">23.91</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">23.91</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID-base</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (D3)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.02</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">43.34</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.20</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Original ranking</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.03</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">33.13</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">–</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Selected (D0)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.54</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">30.14</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">30.14</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (D3)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.27</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.82</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">50.31</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Original ranking</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">21.05</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.64</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">–</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Selected (D0)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.52</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.52</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (D3)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.28</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">42.22</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">45.08</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">FRIGID-base</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Selected (D0)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">11.60</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">12.16</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">12.16</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID-base</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (D3)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">18.12</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.43</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.72</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Original ranking</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.23</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.70</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">–</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Selected (D0)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.00</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.68</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.68</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">GEMS (D3)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">25.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">34.07</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">36.64</td></tr>
</tbody>
</table>

<a id="A8.SS4"></a>

### H.4 Oracle Guidance from Generated Starts

Table <a href="#A8.T11">11</a> replaces navigation and ranking evidence
with exact target fingerprints for the FRIGID and MS-GPT starts. Seed selection still
uses MIST, so the starting pools are identical to the corresponding
refinement runs. These are oracle diagnostics. Oracle D3 results are prefixes
of completed ten-round searches, as are the corresponding MIST results for
MS-GPT. The FRIGID MIST comparisons use standalone three-round searches.

With the starting pools fixed, exact fingerprints improve recovery and
identification from both FRIGID pools on NPLIB1 and from MS-GPT on both
benchmarks. On NPLIB1, Hit@1
rises from 28.02% to 57.91% for FRIGID-base and from 28.27% to 61.52%
for refined FRIGID. Navigation and ranking change together in these
comparisons. FRIGID-base oracle reach is 60.15%, while the 60.27% proximity
bound in Table <a href="#A8.T9">9</a> also includes exhaustive
one-edit coverage and paths witnessed by other searches.

Generated starting pools often contain candidates connected to the target by
short edit paths. However, proximity alone does not ensure successful refinement:
MIST-guided search misses some reachable targets, and final ranking does not
consistently place recovered targets first. Exact-fingerprint interventions
improve both recovery and identification from the same starting pools.

<a id="A8.T11"></a>

Table 11: Oracle diagnostics for generated starts. Exact target fingerprints guide navigation and ranking, using the same MIST-selected starts as Table <a href="#A8.T10">10</a>. Search uses up to <code data-m>K=5</code> starts, <code data-m>P=B=16</code>, <code data-m>D=3</code>, and <code data-m>\lambda=16</code>. MS-GPT (ours) is our best-effort reproduction. All 803 NPLIB1 and 17,556 MassSpecGym queries count, including missing starts.

<a id="A8.T11.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Dataset</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Initializer</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Stage</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@1</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">H@10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">Reach</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">FRIGID-base</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">GEMS (D3)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">57.91</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">59.90</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">60.15</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">FRIGID</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (D3)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">61.52</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">64.38</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">64.38</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Selected (D0)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.27</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.52</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.52</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS (D3)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">55.17</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.41</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.41</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Selected (D0)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">26.13</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">26.68</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">26.68</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">MS-GPT (ours)</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">GEMS (D3)</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">41.05</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">42.87</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">42.92</td></tr>
</tbody>
</table>

<a id="A9"></a>

## Appendix I Search Width and Depth

<a id="A9.SS1"></a>

### I.1 Width versus Depth

The NPLIB1 grid varies <code data-m>P=B</code> and depth using the reported model and fixed
ordered starting sets: up to five MIST-ranked starts or up to 100 random
starts per query. Depths are prefixes of ten-round searches.
Table <a href="#A9.T12">12</a> reports query-level identification, while
Figure <a href="#A9.F4">4</a> and Table <a href="#A9.T13">13</a> report per-seed
reach, the fraction of individual seed–target searches that recover the
target. Per-seed reach separates individual search success from the number
of opportunities per query, although queries with more starts receive more
weight and the starting distributions differ.

<a id="A9.SS1.SSS0.Px1"></a>

#### Width versus depth under MIST.

From the reference setting <code data-m>P=B=D=3</code>, we compare widening to <code data-m>P=B=10</code> at
<code data-m>D=3</code> with deepening to <code data-m>D=10</code> at <code data-m>P=B=3</code>. Both expanded settings retain at
most <code data-m>BD=30</code> search states plus the initial structure per seed before final
deduplication. This matches the maximum retained-candidate budget, while
actual unique candidate counts and computation can differ.
From ranked starts, widening raises Hit@1 from 28.02% to 29.89%, compared
with 29.02% for deepening. Per-seed reach similarly rises from 32.43% to
38.79% with widening and 37.22% with deepening. From random starts, the
ordering reverses: widening raises Hit@1 from 24.91% to 25.90%, while
deepening raises it to 29.39%. Per-seed reach rises from 5.58% to 7.10%
and 20.38%, respectively. Hit@10 follows the same ordering for both starting
sets. Ranked starts therefore benefit more from exploring alternatives
within a short search, whereas random starts benefit more from extending
trajectories in this comparison.

<a id="A9.SS1.SSS0.Px2"></a>

#### Exact fingerprint evidence changes the tradeoff.

With exact fingerprints, deepening is more beneficial for both starting
sets. From ranked starts, reference Hit@1 is 68.99%, compared with 68.87%
for widening and 78.46% for deepening. From random starts, the corresponding
values are 66.25%, 66.50%, and 84.18%. Per-seed reach and Hit@10 support
the same ordering. Deeper search can thus yield substantially greater gains
with more informative fingerprint evidence. Exact fingerprints replace
both navigation and ranking inputs here, so this comparison does not
isolate their individual contributions.

<a id="A9.SS1.SSS0.Px3"></a>

#### Diminishing returns in identification.

From ranked starts under MIST, widths ten and sixteen differ by at most
0.50 percentage points in Hit@1 at the reported depths <code data-m>D\in\{1,3,5,10\}</code>.
Recovery still improves: at <code data-m>D=3</code>, per-seed reach rises from 38.79% to
41.31% between these widths. At width sixteen, extending <code data-m>D=3</code> to <code data-m>D=10</code>
further raises per-seed reach to 45.99%, while Hit@1 and Hit@10 remain at
29.64% and 50.81% at the two endpoints. Additional search therefore
continues to improve recovery without necessarily improving identification.

<a id="A9.F4"></a>

<img src="assets/e4cd487fd6-width_depth_2x2.svg" alt="Figure asset" />

Figure 4: <span data-e style="font-weight:bold">Width and depth affect recovery differently.</span>
Per-seed reach on NPLIB1 from up to five MIST-ranked starts or up to 100 random
starts per query. Each curve uses <code data-m>P=B</code> and the same trained checkpoint.
The vertical line marks the main depth <code data-m>D=3</code>. Exact FP uses fingerprints
computed from the known targets and is an oracle diagnostic. Denominators
are 3,888 ranked and 68,811 random seed–target pairs. Queries without starts
contribute no pairs. Table <a href="#A9.T13">13</a> gives the numerical values.

<a id="A9.T12"></a>

Table 12: Query-level Hit@1 / Hit@10 (%) on NPLIB1 for the width–depth settings in Table <a href="#A9.T13">13</a>. All 803 queries count, including 17 without starts. Each run uses <code data-m>P=B</code> and <code data-m>\lambda=16</code> consensus with initial-seed support. Fingerprints specify both navigation and ranking. Exact FP uses the known target structure and is an oracle diagnostic. Candidates and consensus votes are restricted to depth <code data-m>D</code>.

<a id="A9.T12.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Initialization</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Fingerprints</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>P=B</code></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>D=1</code></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>D=3</code></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>D=5</code></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>D=10</code></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST-ranked, up to 5</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">1</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">23.54 / 32.38</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.16 / 36.74</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.78 / 37.24</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">26.03 / 37.48</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">3</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.03 / 40.35</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.02 / 45.58</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.39 / 45.95</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.02 / 47.07</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.15 / 43.09</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.52 / 47.95</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.89 / 48.32</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.89 / 48.19</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.65 / 45.70</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.89 / 49.56</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.76 / 50.06</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">30.14 / 50.56</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">16</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">27.02 / 46.82</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.64 / 50.81</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.76 / 50.56</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.64 / 50.81</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST-ranked, up to 5</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Exact FP</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">1</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">54.55 / 55.29</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">66.00 / 68.12</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">68.99 / 71.61</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">74.10 / 76.71</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">3</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">56.91 / 57.66</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">68.99 / 71.48</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">72.35 / 75.47</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">78.46 / 81.82</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.16 / 58.41</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">68.74 / 71.36</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">73.10 / 75.97</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">79.45 / 82.57</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.53 / 58.78</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">68.87 / 72.23</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">73.10 / 77.21</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">78.83 / 83.56</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">16</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.66 / 58.90</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">68.99 / 72.73</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">73.23 / 77.58</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">79.45 / 84.43</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Random, up to 100</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">1</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">15.57 / 23.91</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">23.04 / 35.99</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.65 / 39.10</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">27.27 / 42.47</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">3</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">16.56 / 29.51</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.91 / 41.34</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.90 / 43.84</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.39 / 46.45</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">16.94 / 30.64</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.40 / 42.59</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.77 / 44.33</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.64 / 46.95</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">17.93 / 32.38</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.90 / 42.84</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.65 / 46.08</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.14 / 48.19</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">16</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">18.31 / 32.88</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.53 / 43.96</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.40 / 46.58</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.89 / 49.07</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Random, up to 100</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Exact FP</th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">1</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">43.21 / 44.33</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">63.64 / 64.76</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">71.73 / 73.35</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">80.57 / 82.44</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">3</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">45.58 / 46.70</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">66.25 / 68.37</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">75.22 / 78.08</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">84.18 / 87.30</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">45.58 / 47.20</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">66.25 / 68.74</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">75.84 / 79.08</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">84.81 / 88.29</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">45.83 / 47.32</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">66.50 / 68.99</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">76.46 / 80.07</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">85.06 / 89.17</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"></th>
<th style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">16</th>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">45.95 / 47.32</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">66.63 / 69.74</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">76.96 / 80.32</td>
<td style="padding-left:3.0pt;padding-right:3.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">85.43 / 89.54</td></tr>
</tbody>
</table>

<a id="A9.T13"></a>

Table 13: Per-seed reach (%) on NPLIB1 for the searches in Figure <a href="#A9.F4">4</a>. A seed–target pair succeeds when its own retained lineage contains the target by depth <code data-m>D</code>. Denominators are 3,888 pairs for MIST-ranked starts and 68,811 pairs for random starts. Queries without starts contribute no pairs. All runs use <code data-m>P=B</code> and the same trained checkpoint. Exact FP is an oracle diagnostic.

<a id="A9.T13.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Starts</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Guidance</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>P=B</code></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>D=1</code></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>D=3</code></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>D=5</code></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><code data-m>D=10</code></th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST-ranked, up to 5</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">1</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">13.94</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">22.25</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">23.84</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">24.31</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">3</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">19.19</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">32.43</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">34.93</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">37.22</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">21.01</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">35.75</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">38.32</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">40.82</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.61</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">38.79</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">41.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">43.96</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">16</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">41.31</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">44.14</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">45.99</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST-ranked, up to 5</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">1</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">25.51</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">48.20</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">54.48</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">59.95</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">3</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.01</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">55.25</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">63.81</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">72.43</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.47</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">55.99</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">64.92</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">73.66</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.60</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.02</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">66.23</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">75.10</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">16</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.73</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">66.95</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">76.62</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Random, up to 100</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">1</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.76</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">3.55</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">7.12</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">12.56</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">3</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.08</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">5.58</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.18</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">20.38</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.21</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">6.33</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">12.49</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">22.67</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.36</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">7.10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">13.97</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.81</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">16</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.46</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">7.57</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">15.04</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">26.47</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Random, up to 100</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">1</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">1.44</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">8.84</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">18.73</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">35.33</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">3</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.62</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.64</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">23.23</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">45.96</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">5</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.67</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">10.98</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">24.55</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">48.55</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">10</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.72</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">11.26</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">25.89</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">51.42</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">16</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">1.74</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">11.39</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">26.65</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">53.25</td></tr>
</tbody>
</table>

<a id="A9.SS2"></a>

### I.2 Recovery by Depth on Both Benchmarks

Table <a href="#A9.T14">14</a> reports query-level recovery by depth
on both benchmarks, using the reported trained policies, up to five
MIST-ranked PubChem starts, and <code data-m>P=B=16</code>. The retained paths show that many
target-excluded retrieved isomers are close to an accepted target. With
MIST guidance, at least one start reaches the target within a single edit
for 51.56% of NPLIB1 queries and 43.30% of MassSpecGym queries. Recovery
rises to 57.78% and 46.88% by depth three. These measurements
depend on the candidate pool, independently of final ranking.

On both benchmarks, additional depth yields substantially larger recovery
gains with exact fingerprint evidence. Extending search from D3 to D10
adds 2.12 percentage points of reach on NPLIB1 and 0.94 on MassSpecGym under
MIST guidance. With exact fingerprints, the same extension adds 12.08 and
8.96 points.

Additional recovery does not consistently improve top-ranked identification.
We compare depth-three and depth-five prefixes of the same searches, using
the candidates and lineage votes retained through each depth. Under MIST
guidance, extending search from D3 to D5 raises NPLIB1 reach from 57.78%
to 58.78%, while Hit@1 changes from 29.64% to 29.76%. On MassSpecGym,
reach rises from 46.88% to 47.30%, while Hit@1 decreases from 30.22%
to 29.88%.

<a id="A9.T14"></a>

Table 14: Queries with a witnessed path of at most D edits from at least one MIST-ranked starting isomer. All queries remain in the denominator, including queries without starts. Percentages are recovery, independent of final ranking. These provide lower bounds on the fraction of queries having a seed within D edits. Failures do not establish a larger shortest distance. Exact FP is an oracle diagnostic.

<a id="A9.T14.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Dataset</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Guidance</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Queries</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">D1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">D2</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">D3</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">D5</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">D10</th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">803</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">51.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">56.66</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">57.78</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">58.78</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">59.90</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">NPLIB1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">803</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">59.03</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">69.49</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">72.85</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">77.96</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">84.93</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">17556</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">43.30</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">45.94</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.88</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47.30</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">47.82</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">MassSpecGym</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">17556</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">48.18</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">53.86</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">56.07</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">58.40</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">65.03</td></tr>
</tbody>
</table>

<a id="A9.SS3"></a>

### I.3 Witnessed Paths and Certified Distances

A recovered target establishes a valid edit path, but the first recovery
depth need not be the shortest possible distance. Certifying that distance
requires both a verified path and exhaustive exclusion of shorter paths.
Figure <a href="#S1.F1">1</a> illustrates a certified three-edit example.
Table <a href="#A9.T14">14</a> reports witnessed paths across the
benchmarks, where this certification procedure has not been applied to every
starting seed. Failure to recover a target with a finite beam leaves its
distance unresolved.

We measure <code data-m>d_{\mathrm{eval}}(s,t)</code> from the exact initial seed state, accepting
any endpoint whose InChIKey14 matches the reference target. For a
target-excluded seed, exhaustive forward search through two edits tests every
reachable state for a match. A first match at depth one or two certifies that
distance. If neither depth contains a match, the distance is at least three.

To search for a three-step path, we also expand the reference target by one
edit. The InChIKey14 values in that neighborhood select promising
seed-reachable states at depth two. We then expand those states forward from
their actual bond-and-hydrogen configurations. A path is accepted only when
its endpoint matches the target InChIKey14 and all three edits replay
successfully. Combined with the two-step lower bound, this certifies distance
three.

The target-side filter can miss paths ending at other accepted target
structures. When no verified path is found, the lower bound remains three
and the exact distance is unresolved.

<a id="A10"></a>

## Appendix J Fingerprint Evidence in Navigation and Ranking

<a id="A10.SS1"></a>

### J.1 Fingerprint Interventions with PubChem Starts

Table <a href="#A10.T15">15</a> reports fingerprint interventions with and
without consensus. Its <code data-m>\lambda=16</code> rows give the numerical results for
Figure <a href="#S5.F3">3</a>.

<a id="A10.T15"></a>

Table 15: Fingerprint replacement during navigation and ranking at <code data-m>K=5</code>, <code data-m>P=B=16</code>, and <code data-m>D=3</code>, with pure Bernoulli ranking (<code data-m>\lambda=0</code>) or consensus (<code data-m>\lambda=16</code>). All rows use the same MIST-selected starts. Changing only the ranking fingerprint preserves the candidate pool and reach. Metrics are percentages. MassSpecGym includes both adducts. Rows with <code data-m>\lambda=16</code> give the values in Figure <a href="#S5.F3">3</a>.

<a id="A10.T15.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]"></th>
<th colspan="3" style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">NPLIB1</span></th>
<th colspan="3" style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_center&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]"><span data-e style="font-weight:bold">MassSpecGym</span></th></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;]">Navigation</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;]">Ranking</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;]"><code data-m>\lambda</code></th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@10</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Reach</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@1</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">H@10</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_t&#x27;]">Reach</th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">0</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">28.02</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">50.56</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">57.78</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">29.47</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">40.94</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">46.88</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">16</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">29.64</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">50.81</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.78</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">30.22</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">41.33</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.88</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">0</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">55.54</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.66</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.78</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">44.76</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.74</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.88</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">16</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">56.66</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.53</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">57.78</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">45.12</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.79</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">46.88</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">0</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">29.39</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">58.78</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">72.85</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">31.19</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">47.10</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">56.07</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">16</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">33.25</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">61.89</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">72.85</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">33.82</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">49.74</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">56.07</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">0</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">67.62</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">72.60</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">72.85</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">51.04</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">55.87</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">56.07</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">Exact FP</th>
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">16</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">68.99</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">72.73</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">72.85</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">53.09</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">55.94</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">56.07</td></tr>
</tbody>
</table>

<a id="A10.SS1.SSS0.Px1"></a>

#### Navigation.

With <code data-m>\lambda=16</code> and MIST ranking, replacing the navigation fingerprint with
the exact target fingerprint raises reach from 57.78% to 72.85% on NPLIB1
and from 46.88% to 56.07% on MassSpecGym. Hit@1 increases from 29.64% to
33.25% and from 30.22% to 33.82%, respectively. Recovery therefore
improves more than top-ranked identification.

<a id="A10.SS1.SSS0.Px2"></a>

#### Ranking.

Many recovered targets are not placed first by MIST ranking. With the
MIST-guided candidate pools fixed, replacing only the ranking fingerprint
raises Hit@1 from 29.64% to 56.66% on NPLIB1 and from 30.22% to 45.12%
on MassSpecGym. These values approach the corresponding reach of 57.78%
and 46.88%. Candidate pools and consensus counts remain unchanged, so the
improvement comes from selecting among already recovered candidates rather
than additional search.

Replacing both navigation and ranking fingerprints raises Hit@1 further,
to 68.99% on NPLIB1 and 53.09% on MassSpecGym. Together, these oracle
interventions show scope to improve both target recovery and selection
from the recovered pool, with the starting sets and trained checkpoints
held fixed.

<a id="A10.SS2"></a>

### J.2 Effect of Consensus

We select <code data-m>\lambda=16{}</code> by MassSpecGym validation Hit@1 across
both adducts and use it for both benchmarks.

Consensus reorders a fixed candidate pool without changing reach. It raises
Hit@1 from 28.02% to 29.64% on NPLIB1 and from
29.47% to 30.22% on MassSpecGym
(Table <a href="#A10.T15">15</a>). The improvement in NPLIB1 Hit@10 is smaller,
from 50.56% to 50.81%.

Among the tested interventions, consensus gives its largest Hit@1 gains with
exact navigation and MIST ranking: 3.86 percentage points on NPLIB1 and 2.63
on MassSpecGym.

Removing consensus leaves the main conclusion of the fingerprint experiment
unchanged (Table <a href="#A10.T15">15</a>). With the MIST-guided pools fixed,
exact-fingerprint ranking raises Hit@1 from 28.02% to 55.54% on NPLIB1 and
from 29.47% to 44.76% on MassSpecGym. Using exact fingerprints for both
navigation and ranking raises these values to 67.62% and 51.04%.
These comparisons use the same seeds, checkpoint, and candidate pools as the
<code data-m>\lambda=16</code> conditions. Only the consensus term is removed.

<a id="A10.SS3"></a>

### J.3 Reranking with Predicted Spectra

We test whether predicted spectra provide complementary ranking evidence by
reranking the fixed top-ten lists from the main GEMS configuration. ICEBERG
(<a href="#bib.bib16">Goldman et al., 2024</a>) predicts a spectrum for each candidate using the
benchmark-specific checkpoints released with FRIGID. We add a spectral score
<code data-m>S(m)</code> to the GEMS score, giving <code data-m>R(m;q)+\beta S(m)</code>, while keeping
<code data-m>\lambda=16</code>. The metric, energy aggregation, and <code data-m>\beta</code> are selected by
validation Hit@1, with <code data-m>\beta\in\{0,4,8,16,32,64,128\}</code>.

NPLIB1 selects <code data-m>\beta=128</code> and experimental intensity coverage, the fraction
of observed intensity matched by predicted peaks. MassSpecGym selects
<code data-m>\beta=32</code> and cosine similarity of square-root intensities. Both use
one-to-one peak matching within 20 ppm and exclude precursor and
above-precursor peaks. For NPLIB1, scores use matched recorded collision
energies when available and otherwise average over 10–90 eV in 10 eV
increments. MassSpecGym uses the nearest grid energy to the recorded value,
or 40 eV when energy is unavailable.

<a id="A10.T16"></a>

Table 16: ICEBERG reranking of the fixed GEMS top-ten lists. Hit@1 is reported in percent. Gains and their paired 95% bootstrap intervals, grouped by target connectivity, are in percentage points.

<a id="A10.T16.2"></a>
<table>
<thead class="[&#x27;ltx_thead&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Ranking</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">NPLIB1</th>
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_column&#x27;, &#x27;ltx_border_tt&#x27;]">MassSpecGym</th></tr>
</thead>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">GEMS</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">29.64</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">30.22</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS + ICEBERG</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">31.88</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">31.60</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">Gain &#91;95% interval&#93;</th>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">+2.24 &#91;0.62, 3.96&#93;</td>
<td class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;, &#x27;ltx_border_t&#x27;]">+1.38 &#91;0.40, 2.80&#93;</td></tr>
</tbody>
</table>

The validation-selected spectral scores improve Hit@1 on both benchmarks
(Table <a href="#A10.T16">16</a>), showing that forward spectral predictions
complement fingerprint-based ranking. Substantial identification error
remains within the fixed candidate lists. All test queries remain in the
denominators. Hit@10 and full-pool reach are unchanged because reranking
preserves candidate membership and cannot rescue targets outside the top ten.
Appendix <a href="#A11.SS2.SSS0.Px3">K.2</a> reports the additional prediction cost.

<a id="A11"></a>

## Appendix K Runtime Measurements

At <code data-m>K=5</code>, <code data-m>P=B=16</code>, and <code data-m>D=3</code>, GEMS takes 200.12 seconds
end to end on NPLIB1, the median of three runs over all 803 test spectra,
or 0.249 seconds per spectrum. This wall time includes
process startup, model and data loading, spectrum preprocessing, peak
annotation, MIST prediction, fresh fingerprint database construction,
retrieval, search, final ranking, and output writing. Post-hoc accuracy
evaluation and correctness audits are excluded, as are queue waiting and
prior PubChem download and catalog ingestion.
The MassSpecGym measurement is accumulated processing time of
4,091.00 seconds, or 0.233 seconds per
spectrum, and excludes startup and file I/O. Table <a href="#A11.T17">17</a>
reports these runtimes alongside their component costs.

<a id="A11.SS1"></a>

### K.1 Search Timing Boundaries

Search timers start after the main-process model has been initialized and
include worker initialization, warm-up, and search until results are returned
in memory. NPLIB1 processes the full test set in one task. MassSpecGym is
divided into sixteen contiguous groups, with at most two tasks running
concurrently. Reported time is the sum of all sixteen task durations. Each
task uses 32 physical CPU cores, 32 workers, and 192 GiB RAM. Learned search
also uses one H100.

<a id="A11.SS2"></a>

### K.2 Pipeline Timing Boundaries

The NPLIB1 <code data-m>P=B=16</code> GEMS timer starts at process launch and stops after
ranked predictions have been written and the process exits. It measures one
continuous execution from available raw spectra and formula catalogs.
All three runs start fresh processes and reload the models; filesystem
caches are not flushed. The end-to-end value is used consistently in
Tables <a href="#A7.T6">6</a> and <a href="#A11.T17">17</a>.

The component rows in Table <a href="#A11.T17">17</a> isolate in-memory
processing costs. Preprocessing parses and normalizes spectrum peaks;
annotation assigns molecular subformulas; MIST predicts fingerprint
probabilities. Database construction freshly fingerprints validated
candidate SMILES, and retrieval selects the starting structures. Final
ranking includes consensus scoring, molecule validation, connectivity
deduplication, and worker startup and shutdown. Input-component and ranking
times are medians of three repetitions, as is the NPLIB1 <code data-m>P=B=16</code> search
time; other search times retain the recorded task measurements.

Continuous end-to-end timing is available only for NPLIB1 GEMS at <code data-m>P=B=16</code>.
The remaining entries in Table <a href="#A7.T6">6</a> report accumulated
processing costs for the shared inputs, each method’s search, and final
ranking, excluding startup, file I/O, and post-hoc evaluation. Thus the
NPLIB1 comparison charges loading and output overhead to GEMS alone.
MassSpecGym search costs cover sixteen tasks, with final ranking measured
separately over the full cohort on 32 CPU workers.

<a id="A11.T17"></a>

Table 17: Runtime measurements for <code data-m>K=5</code>, <code data-m>P=B=16</code>, and <code data-m>D=3</code>, using one H100 and 32 physical CPU cores. NPLIB1 reports median end-to-end wall time, including startup, loading, and output writing. MassSpecGym reports accumulated processing time excluding this overhead; its search covers 16 tasks. Component rows show in-memory processing costs. Per-spectrum values divide the reported runtimes by 803 or 17,556 spectra.

<a id="A11.T17.2"></a>
<table>
<tbody class="[&#x27;ltx_tbody&#x27;]">
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_tt&#x27;]">Component</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">NPLIB1 (s)</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_tt&#x27;]">MassSpecGym (s)</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Spectrum preprocessing</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.57</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">0.40</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Peak annotation</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.61</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">3.04</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">MIST prediction</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.40</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">4.91</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Build fingerprint database from SMILES</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">28.01</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">77.41</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Retrieve top-5 seeds</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">0.32</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">1.50</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">GEMS search</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">129.28</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">3,869.90</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;]">Final ranking</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">6.06</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;]">133.85</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_t&#x27;]">Reported runtime</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">200.12</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_t&#x27;]">4,091.00</td></tr>
<tr class="[&#x27;ltx_tr&#x27;]">
<th style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_left&#x27;, &#x27;ltx_th&#x27;, &#x27;ltx_th_row&#x27;, &#x27;ltx_border_bb&#x27;]">Per spectrum</th>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">0.249</td>
<td style="padding-left:4.0pt;padding-right:4.0pt;" class="[&#x27;ltx_td&#x27;, &#x27;ltx_align_right&#x27;, &#x27;ltx_border_bb&#x27;]">0.233</td></tr>
</tbody>
</table>

<a id="A11.SS2.SSS0.Px1"></a>

#### FRIGID-base generation.

A separate FRIGID-base generation run over all 803 NPLIB1 spectra
took 5,353 seconds on one H100. This standalone timing is distinct
from the run supplying the initial pool for the paired FRIGID/GEMS
refinement comparison. FRIGID’s published accuracy in
Table <a href="#S5.T1">1</a> includes subsequent ICEBERG refinement.

<a id="A11.SS2.SSS0.Px2"></a>

#### FRIGID with ICEBERG refinement.

Our NPLIB1 run takes 94,408 seconds, approximately
26.2 hours, for all 803 test spectra. It uses one
H100, 32 allocated CPU cores, and 128 GB host memory, with 128 attempted
samples per spectrum per round and initial
generation followed by 24 refinement rounds. The final saved ranking gives
Hit@1/Hit@10 of 24.03%/33.13%.
This benchmark wall time includes model and data loading, MIST prediction,
generation, ICEBERG subprocesses, per-round ranking and evaluation, and
output writing. GEMS’s end-to-end runtime is 200.12 seconds,
approximately 3.3 minutes, using one H100, 32 physical
CPU cores, and 192 GiB host memory. It includes loading and writing through
the final ranked predictions, with post-hoc evaluation excluded as described
above.

<a id="A11.SS2.SSS0.Px3"></a>

#### ICEBERG reranking.

Producing the test prediction caches for Appendix <a href="#A10.SS3">J.3</a>
takes 16 minutes 58 seconds on one H100 for NPLIB1 and 9 minutes 59 seconds
across eight H100s for MassSpecGym, totaling 17.0 and 79.2 GPU-minutes,
respectively. These prediction-job times include model setup and output
writing, but exclude queue waiting, input preparation, GEMS search, and
coefficient selection. CPU spectral scoring adds approximately 15 and
81 seconds, respectively. The caches support multiple scoring and energy
choices. The selected rules require only 60,622 of 69,425 cached conditions
on NPLIB1 and 106,676 of 355,912 on MassSpecGym.

<a id="A11.SS3"></a>

### K.3 Illustrative Neighborhood Enumeration

For a 32-heavy-atom NPLIB1 molecule, one-edit enumeration produced 1,904
distinct connectivities in 2.10 seconds. Extending to two edits processed
4.57 million valid proposals and found 1.72 million additional connectivities
in 41 minutes 39 seconds on one CPU worker.<a id="footnote3"></a><sup>3</sup><sup>3</sup>
3

            The
example is <code data-m>\mathrm{C}_{24}\mathrm{H}_{30}\mathrm{F}_{2}\mathrm{O}_{6}</code>,
InChIKey14 FEBLZLNTKCEFIT.
A third exhaustive round would expand 2.20 million atom-aligned states,
with an upper bound of 5.68 billion raw edit proposals before validity filtering.
This rapid neighborhood growth motivates GEMS’s selective edit expansion
and bounded beam at each depth.

<a id="A12"></a>

## Appendix L Illustrative Search Trajectories

Figures <a href="#A12.F5">5</a> and <a href="#A12.F6">6</a> show
MIST-guided paths from selected PubChem seeds at certified distances one,
two, and three on each benchmark. Distance refers to the displayed seed,
not the closest seed in the query’s starting pool. Each sequence follows a
retained seed lineage to its first target hit. All displayed edits were
replayed from the saved initial state, checking formula and atom-valence
preservation and the final target InChIKey14. The shorter-path exclusion
procedure is described in Appendix <a href="#A9.SS3">I.3</a>.
These examples were selected after evaluation for illustration.

<a id="A12.F5"></a>

<img src="assets/baf861d7a9-nplib_d1_d2_d3.svg" alt="Figure asset" />

Figure 5: <span data-e style="font-weight:bold">NPLIB1 paths from seeds at certified distances D1–D3.</span>
MIST-guided search reaches the target in one, two, and three edits,
respectively, matching the minimum distance from each displayed seed.
The examples show side-chain rearrangement, changes in substituent
attachment, and ring expansion followed by contraction.
All use the reported checkpoint, ranked PubChem starts, and <code data-m>P=B=16</code>.
A/B denote edit types. Magenta highlights mark bond-order decreases in
the outgoing edit, and teal marks increases in the incoming edit.
These are graph-edit paths, not proposed chemical reactions.

<a id="A12.F6"></a>

<img src="assets/bd81aa99a4-massspecgym_d1_d2_d3.svg" alt="Figure asset" />

Figure 6: <span data-e style="font-weight:bold">MassSpecGym paths from seeds at certified distances D1–D3.</span>
MIST-guided search follows a shortest path from each displayed seed.
The examples include ring expansion, rearrangement through a larger-ring
intermediate, and redistribution of substituents between aromatic rings.
All use the reported checkpoint, ranked PubChem starts, and <code data-m>P=B=16</code>.
Display conventions follow Figure <a href="#A12.F5">5</a>.

<a id="A12.SS0.SSS0.Px1"></a>

#### Longer paths under predicted fingerprints.

Figures <a href="#A12.F7">7</a> and <a href="#A12.F8">8</a>
compare guidance from MIST predictions and exact target fingerprints.
Within each pair, the initial seed state, trained checkpoint, search widths,
and final target structure are identical. The first retained target path
from that seed takes five versus three edits on NPLIB1 and six versus three
on MassSpecGym. The certified distance is three in both cases, so the
MIST-guided paths contain two and three additional edits, respectively.
These comparisons concern navigation; they do not depend on the target’s
final rank or imply that another seed could not reach it sooner.

<a id="A12.F7"></a>

<img src="assets/05d7dd5550-nplib_guidance_comparison.svg" alt="Figure asset" />

Figure 7: <span data-e style="font-weight:bold">A five-edit MIST path and a three-edit exact-guided path on NPLIB1.</span>
Both paths start from Seed 3 of CCMSLIB00000846601.
They share their first edit and then diverge. Exact guidance reaches the
target in the certified minimum of three edits, while MIST first reaches
it after five. Search uses <code data-m>P=B=16</code> with a ten-round budget.
The displayed paths stop at the first hit from this seed.
Dashed boxes repeat the preceding row’s final state to continue the same path.

<a id="A12.F8"></a>

<img src="assets/d7c0988fc3-massspecgym_guidance_comparison.svg" alt="Figure asset" />

Figure 8: <span data-e style="font-weight:bold">A six-edit MIST path and a three-edit exact-guided path on MassSpecGym.</span>
Both paths start from Seed 4 of MassSpecGymID0214184 and
end at the same target structure. Exact guidance follows a shortest path.
MIST takes three additional edits in this search before its first retained
target hit from this seed. Search uses <code data-m>P=B=16</code> with a ten-round budget.
Display conventions follow Figure <a href="#A12.F7">7</a>.

<a id="A12.SS0.SSS0.Px2"></a>

#### A longer path from a random start.

Figure <a href="#A12.F9">9</a> follows one of 100 random PubChem
starts for an NPLIB1 query. The retained path opens and reconnects rings
before reaching the target at its tenth edit. This is an observed path
length; its shortest possible distance has not been certified.
Other seeds for this query recover the target earlier.

<a id="A12.F9"></a>

<img src="assets/d252f4c659-random100_ten_edits.svg" alt="Figure asset" />

Figure 9: <span data-e style="font-weight:bold">A ten-edit MIST-guided path from a random seed.</span>
Seed 60 of the 100-seed random pool first reaches the target at depth ten
for NPLIB1 query CCMSLIB00001058417.
Every displayed transition is a replayed retained edge from the
<code data-m>P=B=16</code>, <code data-m>D=10</code> search. The example illustrates substantial structural
rearrangement along a successful lineage, rather than a certified
ten-edit distance or a requirement for ten rounds across all seeds.

<!-- Source: ChemRxiv https://chemrxiv.org/doi/full/10.26434/chemrxiv.15007794/v1 (v1, posted 2026-08-24; PDF fetched 2026-11-19). Conversion: pdftotext of the PDF; standalone line-number tokens removed and paragraphs re-joined; figure-internal text left in place (garbled, see page images in reading-list markdown/2026-lai-fera-ms-formula-ce-aware-msms-prediction/); references removed. Supplementary information (Texts S1-S13, Tables S1-S26) is cited as "available at Bioinformatics online" and was not posted on ChemRxiv; not obtained. -->

# FERA-MS: formula- and collision-energy-aware tandem mass spectrum prediction for molecular identification

24 August 2026

FERA-MS: formula-and collision-energy-aware tandem mass spectrum prediction for molecular identiﬁcation

Runquan Lai , Weihua Li

1. School of Information Science and Engineering, Yunnan University

Abstract Motivation: High-resolution in silico MS/MS prediction can expand spectral-library coverage and facilitate small-molecule identiﬁcation. However, accurate prediction requires the joint modeling of chemically plausible fragment ions, collisionenergy-dependent fragmentation, and spectrum-level competition among candidate ions. Results: We propose FERA-MS, a formula-and collision-energy-aware framework for high-resolution MS/MS prediction. FERA-MS generates fragment-ion candidates from a depth-3 fragment directed acyclic graph with bounded hydrogen-transfer states and composition-valid neutral-loss channels, incorporates collision energy at multiple levels of fragment-ion scoring, and transforms candidate probabilities into spectra through local m/z rendering, chemical reranking, and spectrum-wise intensity allocation. Across 19 659 unmerged positive-ion QTOF/CID spectra from 2 274 molecules, FERA- MS consistently outperformed four collision-energy-conditioned baselines under both molecule-disjoint random and scaﬀold-disjoint evaluation, reaching mean micro CBIN/JSS values of 0.656/0.622 on the random test and 0.622/0.602 on the scaﬀold-disjoint test. In ﬁxed mass-compatible candidate-structure pools containing the true structure and 49 ﬁngerprintsimilar non-target structures, FERA-MS achieved Top-1 accuracies of 28.89% and 28.51% on the random and scaﬀold-disjoint tests, respectively, demonstrating that improved spectral ﬁdelity translates into more reliable structure ranking. Perturbation and ablation analyses further conﬁrmed that FERA-MS beneﬁts from multi-level collision-energy conditioning and mass-resolved fragment-ion rendering. Availability and implementation: Source code, preprocessing and split-construction scripts, locked conﬁgurations and evaluation scripts are available at https://github.com/lrq-one/FERA-MS. Contact: liweihua@ynu.edu.cn Supplementary information: Supplementary data are available at Bioinformatics online. Posted on 24 August 2026 — CC-BY 4.0 — This is a preprint and has not been peer reviewed. Data may be preliminary. — https:// doi.org/10.26434/chemrxiv.15007794/v1

Keywords Tandem Mass Spectrometry, Spectrum Prediction, Collision Energy, Molecular Fragmentation, Molecular Identiﬁcation

Posted on 24 August 2026 — CC-BY 4.0 — This is a preprint and has not been peer reviewed. Data may be preliminary. — https:// doi.org/10.26434/chemrxiv.15007794/v1

Bioinformatics

Structural bioinformatics

FERA-MS: formula- and collision-energy-aware tandem mass spectrum prediction for molecular identification Runquan Lai1 and Weihua Li 1,∗

School of Information Science and Engineering, Yunnan University, 650500, Kunming, China Corresponding author. liweihua@ynu.edu.cn

∗

Abstract Motivation: High-resolution in silico MS/MS prediction can expand spectral-library coverage and facilitate small-molecule identification. However, accurate prediction requires the joint modeling of chemically plausible fragment ions, collisionenergy-dependent fragmentation, and spectrum-level competition among candidate ions. Results: We propose FERA-MS, a formula- and collision-energy-aware framework for high-resolution MS/MS prediction. FERA-MS generates fragment-ion candidates from a depth-3 fragment directed acyclic graph with bounded hydrogentransfer states and composition-valid neutral-loss channels, incorporates collision energy at multiple levels of fragment-ion scoring, and transforms candidate probabilities into spectra through local m/z rendering, chemical reranking, and spectrum-wise intensity allocation. Across 19 659 unmerged positive-ion QTOF/CID spectra from 2 274 molecules, FERAMS consistently outperformed four collision-energy-conditioned baselines under both molecule-disjoint random and scaffold-disjoint evaluation, reaching mean micro CBIN/JSS values of 0.656/0.622 on the random test and 0.622/0.602 on the scaffold-disjoint test. In fixed mass-compatible candidate-structure pools containing the true structure and 49 fingerprint-similar non-target structures, FERA-MS achieved Top-1 accuracies of 28.89% and 28.51% on the random and scaffold-disjoint tests, respectively, demonstrating that improved spectral fidelity translates into more reliable structure ranking. Perturbation and ablation analyses further confirmed that FERA-MS benefits from multi-level collision-energy conditioning and mass-resolved fragment-ion rendering. Availability and implementation: Source code, preprocessing and split-construction scripts, locked configurations and evaluation scripts are available at https://github.com/lrq-one/FERA-MS. Contact: liweihua@ynu.edu.cn Supplementary information: Supplementary data are available at Bioinformatics online. Key words: Tandem Mass Spectrometry, Spectrum Prediction, Collision Energy, Molecular Fragmentation, Molecular Identification

1. Introduction Liquid chromatography coupled with tandem mass spectrometry (LC–MS/MS) is widely used to characterize small molecules in metabolomics, clinical analysis, drug discovery and environmental research (Glish and Vachet, 2003; Gowda and Djukovic, 2014; Alseekh et al., 2021). Product-ion masses and relative intensities form structure-dependent spectral signatures, making comparison with spectra from authenticated standards a widely used approach to compound identification (Stein and Scott, 1994; Horai et al., 2010; Wang et al., 2016). However, experimental libraries cover only a small fraction of the structures represented in chemical databases (da Silva et al., 2015; Wishart et al., 2022; Kim et al., 2023). In silico prediction of tandem mass spectra from candidate structures can expand effective spectral coverage and provide complementary evidence for small-molecule identification (Schymanski et al., 2014). Computational annotation generally proceeds in two complementary directions. Spectrum-to-compound methods infer formulae, fingerprints or structures from an observed spectrum, as in CSI:FingerID (Dührkop et al., 2015), SIRIUS

(Dührkop et al., 2019) and MS-FINDER (Tsugawa et al., 2016). Conversely, compound-to-spectrum methods instead predict a spectrum for each candidate structure and rank the candidate structures according to their agreement with the query spectrum. Early forward-prediction approaches relied on expert-defined fragmentation rules or combinatorial bond cleavage, including MetFrag (Ruttkies et al., 2016), MAGMa (Ridder et al., 2014) and competitive fragmentation modelling (Allen et al., 2015; Wang et al., 2021). Although these methods preserve a direct link between peaks and their underlying fragments, exhaustive enumeration is costly and fixed rules capture only a restricted set of rearrangements. More recently, neural spectrum predictors have progressed from molecular fingerprints to graphs, graph transformers, three-dimensional conformations, structural motifs and quantum-chemical edge features (Wei et al., 2019; Zhu et al., 2020; Young et al., 2024; Hong et al., 2023; Park et al., 2024; Overstreet et al., 2024; Liu et al., 2025). Nevertheless, many direct decoders still map a pooled molecular representation to a fixed intensity vector, leaving exact peak masses and peak provenance implicit.

2

Lai et al.

Recent high-resolution models make fragment chemistry more explicit. SCARF (Goldman et al., 2023) decodes precursor subformulae, GrAFF-MS (Murphy et al., 2023) predicts distributions over molecular formulae, ICEBERG (Goldman et al., 2024) generates and scores structural fragments, FraGNNet (Young et al., 2025) defines a probability distribution over fragments, and FIORA (Nowatzky et al., 2025) predicts fragment-ion probabilities from local cleavage environments. These advances improve mass accuracy and interpretability, but bond-cleavage products alone cannot account for all observed fragment ions. Hydrogen rearrangement, charge retention and neutral loss can shift an ion away from the mass of an unmodified substructure (Tsugawa et al., 2016; Goldman et al., 2024; Nowatzky et al., 2025). Expanding the fragment-ion candidate space improves chemical coverage, but also introduces many plausible ions that compete for limited spectral intensity. Furthermore, hard assignment to a single mass bin can turn a small local mass discrepancy into a complete mismatch, whereas independently scoring these candidates may preserve chemically unsupported or mutually competing peaks. The central challenge is therefore not only to identify chemically plausible fragment-ion masses, but also to render candidate probabilities as measured peaks and allocate intensity consistently across the spectrum. Moreover, collision energy (CE) adds a second layer of variation. The same precursor can produce different peak sets and intensity profiles as energy changes, and existing predictors have shown that collision energy is informative as metadata or as a covariate for fragment intensity (Young et al., 2024; Nowatzky et al., 2025). Nevertheless, several high-resolution benchmarks merge spectra acquired at different collision energies before training (Goldman et al., 2023, 2024; Young et al., 2025), replacing energy-resolved responses with an averaged target. Such cross-energy merging obscures genuine fragmentation differences for the same precursor and weakens the correspondence between collision energy, fragment generation and intensity variation. Retaining spectra acquired at different collision energies as independent prediction targets, together with their spectrum-specific collision-energy labels, therefore provides the basis for learning energy-resolved rather than averaged spectral responses. Moreover, a single global energy embedding may not resolve energy effects on individual cleavage transitions, fragment depths, formula states or hydrogentransfer channels. Predicting these unmerged, collision-energyspecific spectra therefore requires energy conditioning across multiple levels of fragment-ion candidate reasoning and intensity assignment. To address these challenges, we introduce FERA-MS (Formula- and Energy-aware Fragment Refinement and Allocation for Mass Spectrometry), a framework for highresolution MS/MS prediction designed to facilitate smallmolecule identification. FERA-MS generates fragment-ion candidates from an offline depth-3 fragment DAG whose nodes incorporate bounded hydrogen-transfer states and neutralloss-supported exact-mass channels. The resulting candidates are scored under multi-level collision-energy conditioning and rendered into mass-resolved spectra through spectrum-level intensity allocation. To systematically evaluate both spectrum prediction performance and its contribution to downstream structure identification, we evaluate FERA-MS on positiveion QTOF/CID spectra retained as independent prediction targets, with their spectrum-specific absolute collision-energy labels preserved and without cross-energy merging. Under both molecule-disjoint and scaffold-disjoint splits, FERAMS demonstrated robust performance in spectrum prediction,

collision-energy response modeling, and fragment candidate generation. Further structure-ranking experiments using fixed candidate pools showed that these improvements in spectrum prediction translated into more accurate candidate ranking, demonstrating the practical value of FERA-MS for smallmolecule structure identification.

2. Materials and methods 2.1. Dataset construction and independent test sets The benchmark was constructed from NIST20 by retaining valid single-molecule positive-ion QTOF/CID spectra with [M + H]+ precursors and recorded absolute collision energy (ACE). Invalid structures, unsupported records and spectra with inconsistent molecular metadata were excluded. Spectra from the same molecule at different ACE values remained separate, yielding 19,659 ACE-specific spectra from 2,274 molecules. ACE ranged from 1 to 60 eV (median 20 eV; interquartile range 12–30 eV). Normalized collision energy and vendor/model identifiers were unavailable, so analyses were conducted at the common retained QTOF/CID acquisition-class level. We constructed molecule-disjoint random and scaffolddisjoint partitions, each assigning approximately 60% of the molecules to training and 20% each to validation and testing. All spectra from the same molecule were assigned to the same subset. The random partition contained 11,774 training spectra, 3,954 validation spectra and 3,931 test spectra, corresponding to 1,362, 456 and 456 molecules, respectively. For the scaffold-disjoint partition, molecules with a nonempty Bemis–Murcko scaffold were grouped by scaffold identity (Bemis and Murcko, 1996). These scaffold groups were greedily assigned to balance both spectrum and molecule counts across subsets, with seeded tie-breaking to ensure reproducibility. Because acyclic molecules do not yield a non-empty ring scaffold, each was treated as a molecule-specific singleton group. This avoided both grouping chemically unrelated acyclic structures under a shared empty-scaffold label and excluding them from the benchmark. The training, validation and test subsets contained 11,741, 3,958 and 3,960 spectra from 1,374, 450 and 450 molecules, respectively. Both test sets were defined and locked before model development. No molecule was shared across subsets in either protocol, and no non-empty Bemis–Murcko scaffold was shared across subsets in the scaffold-disjoint protocol. Validation data were used for model and checkpoint selection, whereas the test sets were evaluated only after the complete pipeline had been fixed. A summary of dataset screening, preprocessing and partition statistics is provided in Supplementary Tables S1–S2.

2.2. Model overview For spectrum i, FERA-MS maps a molecular graph Gi , an ACE value ei and precursor context ci to a non-negative, spectrum-normalized intensity distribution on a 0.01-Da grid. The framework integrates three coupled stages (Figure 1): offline construction of structure-derived exact-mass fragmention candidates; collision-energy-aware candidate scoring and rendering; and chemically informed reranking followed by spectrum-wise residual allocation. Together, these stages integrate chemically constrained fragment-ion generation and energy-resolved peak formation with spectrum-level intensity competition.

3

B. CE-conditioned structured candidate-to-spectrum prediction

Depth 1

Depth 2

O

O

O

O

O

�(1)

�(2)

OH

�(4)

OH

O

O

OH

�(6)

peak channels

�(9)

O

m/z = 137.023

O

peak channels

�(8)

m/z = 88.013

Formula/H-transfer peak channels (3)

O

O

�

Collision energy

OH O

O

�(8)

∆�=-1

∆�=0

∆�=+1

� 9 �9 �3

Candidate features for hybrid refinement

peak channels

Neutral loss - H2 O - CO - CO2 - NH3

m/z = 83.03

peak channels

m/z = 127.023

C. Hybrid reranking and spectrum allocation Chemically rich candidate descriptors

peak channels

Backbone score and rank

m/z = 98.013

Cached D3 candidate package

DAG

Candidate mass context CE / precursor context

node features

edge features

Local structural neighborhood

�9 �10 �3

�9 �11 �3

...

Formula/H channels

Transition Path/depth Formula/H gate prior response

Precursor context

H channels OH

State gate

C

C

fragment × formula × H

CE

CE-guided DAG flow

Candidate-to-spectrum rendering

H

OH O

�(10)

m/z = 93.03

peak channels

�(7)

NL support

OOS gate

F F Formula Peak-entry aggregation channels

CE

precursor anchor

Backbone candidate spectrum

Residual listwise spectrum allocator LightGBM reranker

Base joint distribution

Spectrum-level refinement

CE-aware joint logits

CE

CE conditioning controller

O

O

OH

Cached D3 candidate package

O

O

Neutral-loss peak templates

OH O

O

�(5)

�(8)

Atom-mask projection

OH

O

O

O

Depth 3

O

�(3)

FragmentDAG GINE

Molecular graph

OH

OH O

OH

Molecular GINE

CE-conditioned candidate reasoning

..

OH O

Structured graph encoding

Mass-preserving rendering

O

Recursive bond-cut enumeration

Model inputs

�(0)

O

Rendered-entry gate

Depth 0

Spectrum-wise normalization

OH

Local m/z expansion

A. Offline fragmentation candidate construction

Residual score

Candidate descriptors precursor m/z

Final predicted spectrum

m/z

Latent structural context

NL-supported peaks

Fig. 1. FERA-MS workflow. (A) Offline fragmentation candidate construction. (B) CE-conditioned structured candidate-to-spectrum prediction. (C) Hybrid reranking and spectrum allocation.

Alt text: Three panels show offline fragmentation candidate construction, CE-conditioned structured candidate-to-spectrum prediction, and hybrid reranking and spectrum allocation.

2.3. Offline fragment-ion candidate construction Candidate packages were constructed once per molecule, independently of experimental peak intensities. Recursive bond removal generated a depth-3 fragment directed acyclic graph (DAG), in which connected components formed fragment nodes and parent–child edges recorded the corresponding cleavage events and local chemical environments. The cached package retained the structural provenance and cleavage context required for downstream candidate scoring. Each structural fragment node v was expanded into exactmass fragment-ion candidates defined by its fragment formula, a bounded hydrogen-transfer state, and an optional neutralloss channel. The theoretical mass of fragment-ion candidate c = (v, h, ℓ) was µc = M (fv ) + h mH − ∆ℓ ,

c = (v, h, ℓ),

(1)

where M (fv ) is the monoisotopic mass of the fragment formula, h is the signed hydrogen adjustment, mH is the mass increment for one hydrogen, and ∆ℓ is the mass correction associated with neutral-loss channel ℓ. Here, a fragment-ion candidate denotes a chemically supported product-ion exact-mass hypothesis associated with a structural fragment node rather than an additional structural node in the DAG. Additional peak channels were attached to depth-3 frontier nodes without extending the structural depth of the DAG. Candidates with the same cached source and theoretical mass were merged while retaining their provenance. Detailed construction constraints and cached fields are provided in Supplementary Table S3.

2.4. Collision-energy-conditioned candidate scoring and rendering

A molecular GINE (Xu et al., 2019; Hu et al., 2020) first encodes the precursor graph, and cached fragment masks pool its atom embeddings to initialize the fragment-DAG nodes. A second GINE propagates information over the DAG using cleavageaware cut-chemistry edge features. An out-of-support (OOS) head reserves probability mass for ions outside the enumerated candidate support. ACE conditions candidate reasoning through bounded residual controllers acting on fragment states, cleavage transitions, path/depth responses, and formula/H responses. A spectrum-level interaction module subsequently refines the highest-scoring valid candidates, producing the candidate probabilities used for mass-resolved rendering. Each fragment-ion candidate c is expanded into five rendered entries around its theoretical mass using the fixed local offset set δk ∈ {−0.002, −0.001, 0, 0.001, 0.002} Da. The offsets are weighted by a normalized Gaussian prior with σm = 0.0012 Da and modulated by a rendered-entry gate:

mck = µc + δk , (2)

Each pair (c, k) defines one rendered entry. Here, πc (e) is the ACE-conditioned candidate probability, αk is the normalized offset prior, gck is the rendered-entry gate logit, and sg = 0.5 is P the deployed attenuation scale. Because k αk = 1, the local basis redistributes candidate probability across nearby mass positions rather than creating independent copies. Gated entries are subsequently renormalized within each spectrum before accumulation on the 0.01-Da grid, allowing local peak support

s

reck = πc (e) αk [σ(gck )] g .

4

Lai et al.

to be adjusted while preserving the assigned spectrum-level mass. The fixed-Da offsets define a prespecified local rendering basis rather than an instrument-specific ppm calibration; both the offset set and Gaussian width were fixed before training. Full forward-model and rendering definitions are provided in Supplementary Text S3, and the locked architectural settings are summarized in Supplementary Table S4.

2.5. Hybrid reranking and spectrum-wise allocation

The frozen neural backbone provides candidate probabilities and intermediate chemical representations. A LightGBM reranker (Ke et al., 2017) combines explicit chemical descriptors, local candidate-density context and internal backbone features to predict a bounded residual correction to each backbone logprobability. A candidate-wise residual multilayer perceptron subsequently refines the reranked scores. Although both residual models act independently on individual candidates, normalization over the complete candidate set introduces competition within each spectrum:

uic =

log pbackbone + ηGBM HGBM (xic ) + 0.4 AΨ (xic ) ic T exp(uic ) final pic = X . exp(uic′ )

, (3)

c′ ∈Ci

Here, ηGBM is the validation-selected reranker coefficient and T = 1 is the deployed temperature. The candidatewise residuals provide chemically informed score corrections, whereas the shared denominator determines spectrum-level competition and normalization. Full reranker and allocator definitions are provided in Supplementary Text S3, and the deployed 76-dimensional descriptor is detailed in Supplementary Table S5.

2.6. Training, evaluation and molecular identification

FERA-MS was fitted sequentially. The neural predictor was trained from random initialization using the sparse spectrum objective together with spectrum-derived formula and renderedentry targets. After validation-based checkpoint selection, the neural backbone was frozen, followed by fitting of the LightGBM reranker and the spectrum-wise residual allocator. Seeds 42, 43 and 44 used the same locked data partitions. All modelselection and operating rules were fixed before test evaluation, and every CE-conditioning and component-ablation variant was independently retrained. Detailed objectives and staged optimization settings are provided in Supplementary Text S4 and Table S6. Spectrum prediction was evaluated using CBIN and JSS on the 0.01-Da grid with spectrum-micro and molecule-macro aggregation, together with CHUN for continuous-mass peak matching. Molecular identification used the prespecified CBINSQRT ranking score. Complete metric definitions are provided in Supplementary Text S6, and the locked ACE perturbation and ablation protocols are described in Supplementary Text S7. Molecular identification used locked PubChem candidatestructure pools containing the true structure and the 49 most fingerprint-similar valid non-target structures within a ±10ppm neutral exact-mass window. All models included in the fixed-pool identification experiment evaluated identical query

spectra and frozen candidate-structure pools. We report Top-1, Top-5, Top-10 and mean reciprocal rank (MRR). Uncertainty was assessed using 20,000 molecule-level paired bootstrap replicates, with separate prespecified Holm families for spectrum prediction and molecular identification. Pool construction, cohort exclusions, tie handling and statistical procedures are detailed in Supplementary Text S7 and Tables S7–S9.

3. Results 3.1. FERA-MS advances spectrum prediction We compared FERA-MS with NEIMS (Wei et al., 2019), MassFormer (Young et al., 2024), FraGNNet-D3 (Young et al., 2025) and ICEBERG (Goldman et al., 2024). For each comparison model, spectrum-specific ACE was introduced through a model-specific conditioning adaptation, while its native molecular representation, core architecture, training objective and, where applicable, fragment-candidate construction pipeline were retained. Implementation details and the common comparison controls are provided in Supplementary Text S8. Under both spectrum-micro and molecule-macro aggregation, FERA-MS outperformed all evaluated models on the random and scaffold-disjoint splits (Table 1). On the moleculedisjoint random test set, micro CBIN/JSS reached 0.656/0.622, compared with 0.540/0.528 for NEIMS, the strongest baseline. On the scaffold-disjoint test set, the corresponding values were 0.622/0.602 and 0.486/0.475, respectively. The same ordering was retained under molecule-macro aggregation. Scaffold separation reduced FERA-MS micro CBIN by 5.1%, compared with 10.0% for NEIMS and 12.3% for MassFormer (Supplementary Table S10). Continuous-mass CHUN also favoured FERA-MS: scores were 0.620/0.571 on the random/scaffold tests, compared with 0.287/0.256 for FraGNNet-D3 (Supplementary Table S12). In the paired bootstrap analysis, all 32 prespecified CBIN/JSS comparisons remained significant after Holm correction (adjusted P ≤ 0.0016; Supplementary Table S11). As expected, CBIN scores increased with mass-bin width under both intensity-scaling schemes (Table 2). FERA-MS also maintained strong performance at the most stringent 0.01-Da setting.

3.2. Contributions of candidate enrichment and spectrum rendering Introducing hydrogen-transfer and neutral-loss channels substantially increased the coverage of observed spectra by the FERA-MS fragment-ion candidate space (Figure 2A). On the random test set, depth-3 structure-derived fragment-ion candidates covered 37.5% of observed peaks and 46.7% of total spectral intensity. Adding hydrogen-transfer channels increased these values to 85.5% and 91.8%, and the complete fragment-ion candidate set including neutral losses reached 92.7% peak recall and 96.3% explained intensity. The scaffold-disjoint test showed the same pattern, with final values of 92.1% and 96.3%. To determine whether these gains resulted merely from the increased number of candidates, we constructed a same-count circular-shift control. This control preserved the number and relative mass spacing of the candidates while disrupting the chemical correspondence between their mass locations and the molecular structure. Peak recall and explained intensity were only 7.1% and 6.6% on the random test set and 6.8% and 6.4%

5

Table 1. Spectrum prediction on the molecule-disjoint random and scaffold-disjoint test sets.

Split

Model

Micro CBIN

Macro CBIN

Micro JSS

Macro JSS

Random

FERA-MS NEIMS MassFormer FraGNNet-D3 ICEBERG

0.656 ± 0.006 0.540 ± 0.002 0.489 ± 0.005 0.398 ± 0.007 0.355 ± 0.002

0.701 ± 0.004 0.609 ± 0.004 0.570 ± 0.006 0.445 ± 0.008 0.426 ± 0.001

0.622 ± 0.005 0.528 ± 0.002 0.477 ± 0.004 0.380 ± 0.002 0.358 ± 0.002

0.651 ± 0.003 0.587 ± 0.001 0.545 ± 0.004 0.409 ± 0.003 0.420 ± 0.001

FERA-MS 0.622 ± 0.005 0.665 ± 0.003 0.602 ± 0.003 0.625 ± 0.003 NEIMS 0.486 ± 0.014 0.547 ± 0.011 0.475 ± 0.007 0.522 ± 0.003 MassFormer 0.429 ± 0.005 0.502 ± 0.002 0.417 ± 0.003 0.475 ± 0.002 FraGNNet-D3 0.376 ± 0.007 0.435 ± 0.005 0.361 ± 0.004 0.396 ± 0.002 ICEBERG 0.321 ± 0.006 0.386 ± 0.007 0.323 ± 0.006 0.374 ± 0.008 Note: Values are reported as mean ± standard deviation over seeds 42, 43, and 44 using raw-intensity CBIN and JSS. Scaffold

Table 2. CBIN sensitivity to mass-bin width and intensity scaling on the molecule-disjoint random test set.

Aggregation Scale

0.01 Da

0.05 Da

0.10 Da

Raw 0.656 ± 0.006 0.747 ± 0.004 0.749 ± 0.004 √ I 0.651 ± 0.004 0.753 ± 0.004 0.758 ± 0.003 Macro Raw 0.701 ± 0.004 0.793 ± 0.003 0.801 ± 0.003 √ I 0.677 ± 0.003 0.779 ± 0.003 0.788 ± 0.003 Note: Values are mean ± standard deviation over seeds 42, 43, and 44. Micro and macro denote spectrum-micro and √ molecule-macro aggregation, respectively; I denotes square-root intensity scaling. Micro

on the scaffold-disjoint test set. Thus, the increased coverage arose from chemically plausible, formula-constrained hydrogentransfer and neutral-loss candidates rather than candidate multiplicity alone. Importantly, candidate coverage indicates whether the observed peaks are represented in the available candidate space and therefore reflects representational support rather than final prediction accuracy. Converting this support into an accurate predicted spectrum additionally depends on mass rendering, candidate gating, reranking and spectrum-level intensity allocation. Candidate-space size, density and complete control results are provided in Supplementary Text S10 and Supplementary Tables S13–S15. The independently retrained ablations further clarify the contribution of each model component (Figure 2D). Restricting collision-energy conditioning to the global molecular embedding reduced micro-averaged CBIN/JSS from 0.656/0.622 for the full model to 0.616/0.566, indicating that multi-level energy conditioning during fragment-candidate reasoning provides information beyond a global energy representation. Removing local m/z expansion caused the largest component-level decline, reducing CBIN/JSS to 0.589/0.551. Removing the renderedentry gate, reranker or intensity allocator also produced consistent performance losses. Together, these results show that the chemically enriched candidate space provides broad support for observed fragment ions, while multi-level energy conditioning and candidate-tospectrum rendering determine how effectively this support is translated into accurate spectrum prediction. Full-precision ablation results are reported in Supplementary Table S16.

3.3. FERA-MS captures spectrum-specific collision-energy responses To determine whether FERA-MS captures spectrumspecific relationships between collision energy and molecular fragmentation, we evaluated its performance across energy ranges, conducted ACE perturbation experiments, and examined representative predicted spectra.

FERA-MS achieved the highest micro CBIN in every ACE stratum under both the random and scaffold-disjoint splits (Figure 2C; Supplementary Tables S17–S18). Although prediction performance decreased with increasing ACE, highenergy micro CBIN remained 0.530 on the random test and 0.527 on the scaffold-disjoint test. FERA-MS also showed the smallest low-to-high reductions, at 23.6% and 19.2%, respectively. To determine whether FERA-MS truly used the ACE information associated with each spectrum, we designed two energy-perturbation experiments. On the random test, replacing the recorded ACE with the training-set median reduced micro CBIN/JSS from 0.656/0.622 to 0.504/0.499, whereas spectrumwise ACE shuffling reduced them further to 0.448/0.454 (Figure 2B). Molecule-macro CBIN/JSS and CHUN showed the same ordering (Supplementary Table S19). Because shuffling preserved the marginal ACE distribution while disrupting its spectrum-specific assignment, the additional decline indicates that FERA-MS used query-specific energy information rather than only the overall ACE distribution. Together with the independently retrained global-only comparison, these results support complementary contributions from correct spectrumlevel ACE values and distributed CE conditioning across candidate reasoning. Representative mirror spectra illustrate the peak-level prediction behaviour of FERA-MS (Figure 3). In both the random and scaffold-disjoint examples, the model reproduced dominant and intermediate-intensity peaks across broad m/z ranges. Supplementary Figure S1 compares predictions for fixed molecular structures at 15, 30 and 45 eV, with the corresponding spectrum identifiers reported in Supplementary Table S20. A channel-resolved comparison further shows that the full model more closely reproduced selected deep-fragment, neutral-loss and hydrogen-transfer peaks than the global-only CE variant (Figure 4).

3.4. FERA-MS improves molecular structure ranking Improved spectrum prediction is valuable for compound annotation only if it translates into more reliable structure ranking. Because ranking difficulty depends on candidate-pool size and structural similarity, higher spectral similarity does not necessarily distinguish near-isomers (Zhu et al., 2020; Li et al., 2024; Bittremieux et al., 2022). We therefore evaluated whether the predictive advantage of FERA-MS translated into improved structure ranking under molecule-disjoint random and scaffold-disjoint test protocols. Structure ranking used the prespecified CBIN-SQRT score for all models included in the fixed-pool experiment and the locked 50-candidate pools. After pool validation, the random and scaffold-disjoint evaluations retained 3,917 and 3,949 query spectra from 454 and 448 molecules, respectively.

6

Lai et al.

B Collision-energy perturbation

A Candidate-space coverage

Peak recall · Random Peak recall · Scaffold

Explained intensity · Random Explained intensity · Scaffold

0.7

96.3 96.3 91.8 85.5

92.7 92.1

90.2

True ACE 0.656

Median ACE

Shuffled ACE 0.622

0.620

0.6

83.5

0.504

0.499

0.5

0.475 0.454 0.424

46.7

37.5 33.4

Similarity

Coverage (%)

0.448

44.3

0.4

0.3

36.1

31.4

0.2

23.8 22.8

13.0

0.1

9.2 4.6

3.8

0.0

D1

D2

D3

D3 + H

CBIN

D3 + H + NL

JSS

CHUN

C ACE-stratified spectrum prediction Highest micro CBIN in all strata 0.694

0.7

FERA-MS

FraGNNet-D3

NEIMS

ICEBERG

MassFormer

D CE conditioning and component ablations

0.619

0.6

Micro CBIN

0.564

0.656

0.5

0.66

0.63

0.424 0.402

0.4

Micro JSS 0.651

0.647

0.470

0.461

Similarity

Micro CBIN

0.530

0.521

0.515

0.340

0.332 0.313

0.622

0.620 0.616

0.614

0.613

0.589

0.60

0.3

0.578 0.250

0.566

0.57

0.551

0.187

0.2

Low ≤20 eV

Middle 20–40 eV

0.54

High >40 eV

Full FERA-MS

Global-only CE

w/o local m/z expansion

w/o renderedentry gate

w/o candidate reranker

w/o spectrum allocator

Fig. 2. Mechanistic analyses of FERA-MS. (A) Candidate-space peak recall and explained intensity for nested candidate supports on the random and scaffold-disjoint tests. (B) Random-test performance under true, median-replaced and shuffled ACE. (C) Random-test micro CBIN across ACE strata. (D) Random-test performance of independently retrained CE-conditioning and component-ablation variants. Error bars denote standard deviations across seeds 42, 43 and 44 (n = 3).

Alt text: Four panels summarize candidate-space coverage on the random and scaffold-disjoint tests, ACE perturbation, ACE-stratified performance, and independently retrained CE-conditioning and component-ablation variants. Random test example

1.0

FERA-MS

234.1

217.1

N

N O

N

O

O N

N

N N

175.1

70.1

0.5

158.1

120.1

Square root of relative intensity

0.5

217.1

158.1

70.1

120.1

Observed

175.1

(a) 1.0

OO

Mass/Charge (m/z)

252.1

0.5

158.1

70.1

175.1

110.1

Observed

1.0

1.0

FERA-MS

N

235.1

O

N

O

O N

N

N

N N

110.1

0.5

207.1

158.1

175.1

Square root of relative intensity

Scaffold test example

235.1

(b)

N

N

OO

Mass/Charge (m/z)

Fig. 3. Representative FERA-MS mirror spectra for (a) a molecule-disjoint random-test example and (b) a scaffold-disjoint test example. Observed peaks are shown above the horizontal axis and predicted peaks below it. Square-root intensities are used only for visualization; the exampleselection procedure is described in Supplementary Text S7.

Alt text: Two mirror plots compare observed peaks above the horizontal axis with FERA-MS predictions below it for one molecule-disjoint random-test example and one scaffold-disjoint test example.

FERA-MS achieved spectrum-micro Top-1 accuracies of 28.89% and 28.51% on the random and scaffold-disjoint tests, compared with 19.39% and 19.96% for FraGNNet-D3, the

strongest comparison model (Table 3). MRR increased from 0.3321 to 0.4371 on the random test and from 0.3301 to 0.4273 on the scaffold-disjoint test. The same ordering was retained for Top-5, Top-10 and molecule-macro evaluation. Complete spectrum-micro results, including mean and median true-structure ranks, are provided in Supplementary Table S21. Molecule-level paired bootstrap analysis confirmed these gains. Relative to FraGNNet-D3, spectrum-micro Top-1 increased by 0.095 (95% CI 0.075–0.116) on the random test and by 0.085 (95% CI 0.064–0.108) on the scaffold-disjoint test. The corresponding MRR increases were 0.105 (95% CI 0.086–0.125) and 0.097 (95% CI 0.077–0.117). All 48 prespecified comparisons across the three comparison models remained significant after Holm correction (Padj ≤ 0.0048; Supplementary Text S13 and Table S22). The paired distributions show that the ranking gains were broadly distributed rather than driven by a small subset of queries (Figure 5). At the query level (Figure 5A,B), FERA-MS improved the true-structure rank for 61.1% and 60.8% of random and scaffold-disjoint queries, respectively. At the molecule level (Figure 5C,D), FERA-MS achieved a higher MRR for 73.8% and 68.1% of molecules in the random and scaffold-disjoint splits, respectively. The predominance of points above the identity line indicates that FERA-MS more frequently ranked the correct structure near the top.

7

Table 3. Structure ranking in locked 50-candidate pools using CBIN-SQRT.

Split

Aggregation

Metric

FERA-MS

FraGNNet-D3

NEIMS

MassFormer

Spectrum-micro

Top-1 (%) Top-5 (%) Top-10 (%) MRR

28.89 ± 1.59 60.34 ± 0.51 75.29 ± 1.12 0.4371 ± 0.0106

19.39 ± 0.76 45.87 ± 0.53 63.16 ± 1.00 0.3321 ± 0.0052

16.43 ± 1.09 37.99 ± 0.87 51.85 ± 0.47 0.2808 ± 0.0099

14.31 ± 0.62 34.48 ± 0.36 49.66 ± 1.51 0.2571 ± 0.0050

Molecule-macro

Top-1 (%) Top-5 (%) Top-10 (%) MRR

40.91 ± 1.22 69.56 ± 0.04 81.21 ± 0.65 0.5428 ± 0.0064

27.92 ± 1.53 55.73 ± 0.80 70.52 ± 0.74 0.4178 ± 0.0105

19.99 ± 1.02 45.55 ± 1.41 59.71 ± 0.79 0.3292 ± 0.0106

15.83 ± 0.69 41.26 ± 0.35 56.99 ± 1.51 0.2906 ± 0.0061

Spectrum-micro

Top-1 (%) Top-5 (%) Top-10 (%) MRR

28.51 ± 0.09 57.99 ± 0.61 73.61 ± 0.46 0.4273 ± 0.0010

19.96 ± 1.08 45.13 ± 0.19 60.44 ± 0.59 0.3301 ± 0.0091

12.46 ± 0.87 32.73 ± 1.74 48.05 ± 1.73 0.2408 ± 0.0108

11.93 ± 0.29 30.54 ± 1.13 46.60 ± 0.39 0.2295 ± 0.0053

Molecule-macro

Top-1 (%) Top-5 (%) Top-10 (%) MRR

39.01 ± 0.85 66.04 ± 0.36 78.24 ± 0.65 0.5198 ± 0.0062

28.52 ± 1.67 55.24 ± 0.79 67.92 ± 0.69 0.4174 ± 0.0142

15.84 ± 1.22 39.24 ± 1.14 54.70 ± 1.67 0.2838 ± 0.0114

13.51 ± 1.30 35.66 ± 2.38 52.17 ± 0.94 0.2564 ± 0.0156

Random

Scaffold

Note: Values are mean ± standard deviation over seeds 42, 43 and 44. Spectrum-micro weights queries equally; molecule-macro first aggregates queries within each molecule. Full FERA-MS vs global-only CE Molecular formula: C11H12N4O2S ACE = 23.0 eV · Precursor m/z = 265.0754 ([M+H]+) Identical 0.01-Da grid, m/z range and spectrum-wise normalization (base peak = 100)

Experimental spectrum

Relative intensity (%)

Full FERA-MS

CBIN 0.8787 · JSS 0.8519

Global-only CE

CBIN 0.8318 · JSS 0.7692

m/z

m/z 92.05 Shared shallow fragment

m/z 80.05 Deep fragment

m/z 108.04 Neutral-loss channel

m/z 110.07 H-transfer channel

C6H5N · node 12 · depth 1 Direct fragment

C5H5N · node 73 · depth 2 Deep-fragment channel

C3H7N2O2S · nodes 147/157 Depth 3 · neutral-loss supported

C5H7N3 · node 5 · depth 1 ΔH = +1 · H-transfer channel

Exp 100.0

Exp 4.1

Exp 80.0

Exp 62.2

Full 100.0

Global 100.0

Full 2.9

Global 1.7

Full 11.7

Global 2.7

Full 68.0

Global 79.3

Fig. 4. Channel-resolved comparison of full FERA-MS and the global-only CE variant for a 23-eV random-test spectrum. The aligned experimental and predicted spectra share the same m/z range and normalization. Colored guides indicate selected shallow-fragment, deep-fragment, neutralloss and hydrogen-transfer channels. CBIN/JSS were 0.879/0.852 for full FERA-MS and 0.832/0.769 for the global-only variant. The formulas shown in the channel annotations denote cached source-fragment formulas, whereas the labelled m/z values correspond to the resulting product-ion channels after channel-specific hydrogen adjustment and, where applicable, neutral-loss correction.

Alt text: Three aligned spectra compare the experiment, full FERA-MS and the global-only CE variant for the same 23-eV query. Colored guides mark selected shallow-fragment, deep-fragment, neutral-loss and hydrogen-transfer channels.

These analyses indicate that the identification gains extended across queries and molecules and persisted under scaffold separation.

4. Discussion FERA-MS jointly models chemically plausible fragment-ion support, collision-energy-dependent activation and spectrumlevel competition among candidate ions for spectrum prediction. It consistently outperformed the baselines across different evaluation settings. Notably, FERA-MS exhibited a smaller performance decline from the random to the scaffold-disjoint

split than NEIMS and MassFormer, further suggesting that its structured fragment-ion representation generalizes beyond molecule-disjoint random evaluation. Performance stratified by maximum training-set fingerprint similarity provides an additional, graded view of this structural generalization (Supplementary Table S23), while cyclic and acyclic subgroup results are reported in Supplementary Table S24. The fragment-ion candidate-space analysis clarifies why chemically enriched support is important. Depth-3 structural fragments alone accounted for less than half of the observed spectral intensity, whereas the addition of hydrogentransfer and neutral-loss channels increased explained intensity to approximately 96% under both test protocols. The large separation from the same-count circular-shift control demonstrates that this gain arose from chemically localized fragment-ion candidate masses rather than fragment-ion candidate multiplicity alone. Fragment-ion candidate enrichment therefore expands the set of experimentally relevant ions available to the predictor, while the rendering and allocation stages determine how this support is converted into a normalized spectrum. The independently retrained ablations reinforce this division of roles: local m/z expansion and rendered-entry gating contributed most strongly at the fragment-ion rendering interface, while the reranker and allocator provided additional, consistent refinement. These findings position mass-resolved rendering as an important complement to chemically structured fragment prediction (Goldman et al., 2023, 2024; Young et al., 2025; Nowatzky et al., 2025). The collision-energy experiments further show that FERAMS learns energy-resolved fragmentation behaviour rather than treating ACE as only a global metadata variable. Replacing the recorded ACE with the training-set median or disrupting its spectrum-specific assignment reduced CBIN, JSS and CHUN, and the independently retrained globalonly variant was consistently less accurate than the full multi-level model. Together, these results support the use of unmerged, ACE-specific spectra and the distribution of energy conditioning across fragment state, cleavage transition, path/depth and formula/H response. This design provides a more expressive representation of energy-dependent fragmentation than conditioning only a shared molecular embedding (Young et al., 2024; Nowatzky et al., 2025). The

8

Lai et al.

A Query-level rank shifts — Random

B Query-level rank shifts — Scaffold

61.1% improved · 12.1% tied · 26.9% worsened mean Δrank = 2.75 · median = 1.00

60.8% improved · 12.6% tied · 26.6% worsened mean Δrank = 3.03 · median = 1.00

Large loss

Small loss

Tied

8.9% 18.0% 12.1%

Small gain

Large gain

Large Small loss loss

33.4%

27.6%

9.6% 17.0% 12.6%

FraGNNet-D3 better

FERA-MS better

Tied

Small gain

Large gain

32.2%

28.7%

FraGNNet-D3 better

FERA-MS better

Queries (%)

Queries (%)

C Molecule-level paired MRR — Random

D Molecule-level paired MRR — Scaffold

73.8% of molecules higher with FERA-MS mean ΔMRR = 0.125 · median = 0.087

68.1% of molecules higher with FERA-MS mean ΔMRR = 0.102 · median = 0.063

1.0

1.0

FERA-MS better

FERA-MS molecule-level MRR

FERA-MS molecule-level MRR

FERA-MS better 0.8

0.6

0.4

0.2

0.8

0.6

0.4

0.2

FraGNNet-D3 better

FraGNNet-D3 better

0.0

0.0 0.0

0.2

0.4

0.6

0.8

1.0

FraGNNet-D3 molecule-level MRR

0.0

0.2

0.4

0.6

0.8

1.0

FraGNNet-D3 molecule-level MRR

Fig. 5. Paired structure-ranking behaviour of FERA-MS relative to FraGNNet-D3. (A, B) Query-level changes in true-structure rank on the random and scaffold-disjoint tests, defined as ∆rank = rankFraGNNet−D3 − rankFERA−MS . Positive values favour FERA-MS, and large gains denote improvements of at least five rank positions. True-structure ranks were averaged over seeds 42, 43 and 44 before comparison. (C, D) Molecule-level MRR calculated from seed-averaged query reciprocal ranks. Points above the identity line favour FERA-MS.

Alt text: Four panels compare FERA-MS with FraGNNet-D3. Panels A and B show query-level rank losses, ties and gains on the random and scaffold-disjoint tests. Panels C and D compare molecule-level MRR, with most points lying above the identity line.

present QTOF/CID evaluation establishes this effect under a common acquisition class and provides a well-defined basis for subsequent assessment across additional instrument and collision-energy conventions. Improved forward prediction translated directly into more accurate prioritization of candidate structures in both locked 50-candidate pools. The query-level rank distributions, moleculelevel MRR comparisons and paired bootstrap results consistently showed that the gains were distributed across the evaluation cohorts rather than concentrated in a small number of examples. Because all methods included in the fixed-pool comparison used identical query spectra, candidate structures and collision-energy values, together with the same prespecified CBIN-SQRT ranking criterion, the comparison isolates differences attributable to the predicted spectra when distinguishing the correct molecular connectivity from mass-compatible and fingerprint-similar alternatives. The controlled hard candidate-structure pools therefore provide direct evidence that the improved spectral representation is relevant to molecular identification, rather than improving only an isolated spectrum similarity metric. In practical annotation workflows, FERA-MS predictions can also be combined with complementary evidence such as isotope

patterns, retention time and ion mobility (Schymanski et al., 2014; Bushuiev et al., 2024; Wang et al., 2025). The current study focuses on positive-ion QTOF/CID spectra with [M + H]+ precursors and recorded ACE, enabling a controlled evaluation of chemically enriched fragment-ion candidate construction and multi-level energy conditioning. This framework is directly extensible to additional instrument classes, collision-energy representations, ionization modes and adduct types. Similarly, deeper fragment graphs and additional rearrangement, radical and multistep neutral-loss channels offer natural routes for further expanding fragment-ion candidate support, with computational cost and fragment-ion candidate competition providing useful criteria for model selection. The measured single-GPU inference efficiency and deployed component sizes (Supplementary Tables S25–S26) indicate that the complete pipeline remains suitable for large-scale candidatestructure evaluation. Extension to experimentally acquired unknowns and larger candidate-structure collections will further broaden the identification settings in which FERA-MS can be applied.

9

5. Conclusion FERA-MS provides a framework for high-resolution MS/MS prediction. By integrating chemically grounded fragment candidate generation, constrained hydrogen-transfer and neutral-loss-supported exact-mass channels, multi-level collisionenergy conditioning, and spectrum-level intensity allocation, FERA-MS explicitly connects molecular fragmentation with collision-energy-dependent spectral responses. Comprehensive experiments under both molecule-disjoint random and scaffolddisjoint splits demonstrate consistent improvements in spectrum prediction. Further analyses confirm the contributions of candidate enrichment and spectrum rendering and show that FERA-MS captures spectrum-specific responses to collision energy. Importantly, these improvements translate into more accurate molecular structure ranking in fixed candidate pools, demonstrating the practical value of high-quality spectrum prediction for downstream structure identification. Overall, FERA-MS provides a chemically informed and energy-aware framework that bridges high-resolution spectrum prediction and small-molecule structure identification.

6. Conflict of interest None declared.

7. Funding National Natural Science Foundation of China (32060151) and Yunnan Provincial Foundation for Leaders of Disciplines in Science and Technology, China (202305AC160014).

8. Data availability The NIST20 mass spectral library is available from the National Institute of Standards and Technology under its licensing terms and cannot be redistributed by the authors. Source code, preprocessing and split-construction scripts, locked configurations and evaluation scripts are available at https:// github.com/lrq-one/FERA-MS. NIST20-derived records, recordlevel split files, model checkpoints and per-spectrum prediction outputs are not redistributed.

9. Author contributions Runquan Lai: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft. Weihua Li: Conceptualization, Methodology, Supervision, Project administration, Funding acquisition, Writing – review and editing.


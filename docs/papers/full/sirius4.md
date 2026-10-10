# SIRIUS 4: a rapid tool for turning tandem mass spectra into metabolite structure information

Source: author preprint hosted by the Böcker lab,
https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/DuehrkopEtAl_SIRIUS4RapidTool_preprint_2019.pdf
(preprint title: "SIRIUS 4: Turning tandem mass spectra into metabolite structure information").
Published version: Dührkop, Fleischauer, Ludwig, Aksenov, Melnik, Meusel, Dorrestein, Rousu, Böcker.
Nature Methods 16, 299–302 (2019), DOI 10.1038/s41592-019-0344-8 (paywalled; not fetched). Fetched
2026-10-09 and converted with pdftotext; ligatures (fi/fl/ff/ffi), dashes and quotes restored by hand.

Conversion notes: verbatim text of the preprint's main text and the Online Methods subsections relevant
to structure retrieval. Omitted (marked below): figure-internal axis labels, references, author
affiliations, the isotope-pattern likelihood derivation (equations garbled by PDF extraction), the
web-service operations and graphical-user-interface descriptions. Supplementary Notes/Tables (kernels,
biomolecule database composition, CASMI re-evaluation details) are not part of this PDF and were not
fetched.

## Abstract

Mass Spectrometry is one of the two predominant experimental techniques in metabolomics and related
fields, but structural elucidation remains highly challenging. A BLAST-like computational tool for
swiftly searching in structure databases, is currently missing but highly anticipated. We have developed
a new computational approach that represents a milestone in identification performance, achieving
identification rates of more than 70 % on challenging metabolomics datasets, and is also very swift in
application.

## Main text

Identification of molecules remains a central question in analytical chemistry, in particular for
natural products research, untargeted metabolomics, environmental research, and biomarker discovery. Due
to its high sensitivity, Mass Spectrometry (MS) is well-suited for the high-throughput characterization
of biomolecules. Automated interpretation of tandem mass spectra (MS/MS) is often limited to searching in
spectral libraries, so that we can only dereplicate compounds for which a reference sample has been
measured and stored. Manual interpretation is cumbersome and work-intense, as current MS technology can
produce hundreds of thousands of MS/MS spectra per day on a single instrument.

Many existing tools in untargeted metabolomics are generalist tools for the complete metabolomics
analysis pipeline [1–5], others concentrate on particular classes of metabolites. In contrast, SIRIUS 4
is a highly specialized tool addressing two inevitable and fundamental questions: What is the molecular
formula of the query compound, among all molecular formulas, previously observed or unobserved? And,
given a database of molecular structures, what is the structure that best explains the experimental
data? Molecular formula identification using isotope pattern analysis was first addressed by SIRIUS
version 1 released in 2009 [6]. In 2011, SIRIUS 2 added methods for the analysis of MS/MS data using
fragmentation trees [7]. Version 3.0 of SIRIUS was released in May 2015; it was a complete rewrite of the
software, and implemented the Maximum A Posteriori Estimation from [8], improving correct molecular
formula identification rates from MS/MS data 2.5-fold. Different from previous versions, version 3.0 did
not have a graphical user interface. CSI:FingerID [9] was introduced in Oct 2015, and is based on
predicting a molecular fingerprint of a query compound from its fragmentation tree and spectrum [10].
Different to its ancestor FingerID [11], it integrates fragmentation trees in the prediction pipeline,
resulting in a significant increase in correct identifications. In this first incarnation of
CSI:FingerID, users had to submit queries through a web interface.

On the conceptual level, SIRIUS 4 integrates high-resolution isotope pattern analysis and fragmentation
trees with structural elucidation, to provide a combined and coherent assessment of molecular structures
from MS/MS data for large data sets. Users can now analyze full LC-MS datasets with the best-in-class
tool, and not just a spectrum at the time; MS-driven annotations can be obtained for all detected
features, not just those passing a preliminary statistical test, say, on fold change. This paves the
road to more sophisticated data mining techniques, exploiting the structure of metabolic pathways [12]
or structural similarity of molecules [13].

On the technical level, SIRIUS 4 and its web service include 213,071 lines of Java code, of which about
94% are new from SIRIUS 3.0. Novel functionalities were added to enable a true synergism that goes well
beyond the sum of the two original parts: CSI:FingerID is now seamlessly integrated into SIRIUS 4 via a
RESTful (Representational State Transfer) web service (Fig. 1a), allowing users to process full LC-MS
datasets instead of individual compounds. SIRIUS 4 provides an intuitive graphical user interface with
six views (Supplementary Fig. 1), including views for CSI:FingerID results and predicted fingerprints.
Using extensive algorithm engineering and parallelization through a novel job scheduling system
(Supplementary Fig. 2), SIRIUS 4 running times were reduced by more than two orders of magnitude,
reducing the time needed to analyze a full LC-MS run from hours to minutes. SIRIUS 4 integrates a new
model for scoring isotope patterns that combines absolute and relative noise for peak intensities,
outperforming all previous scorings. Furthermore, MS/MS spectra with isotope peaks can be processed
(Supplementary Fig. 3). Fragmentation tree computation is based on Maximum A Posteriori Estimation from
[8] to choose the molecular formula that best explains the data. SIRIUS 4 also implements automated
element detection from isotope patterns [14] using a Deep Neural Network. The CSI:FingerID web service
uses ten novel kernels (Supplementary Table 1) and predicts more than thousand additional molecular
properties, mostly from combinatorially generated fingerprints. MS/MS data from 11,728 compounds have
been added to the training data; furthermore, CSI:FingerID can now also analyze negative ion mode data.
To score structure candidates, SIRIUS 4 implements the Bayesian network scoring from [15]. Between Jul
2016 and Aug 2018, the CSI:FingerID web service has processed 5.8 million queries submitted by users
from 36 countries and six continents.

SIRIUS 4 can identify the molecular formula of a query compound with very high accuracy; no spectral or
structural databases are required for this step of the analysis, as all theoretically possible
molecular formulas are considered, allowing one to overcome limitations of current structure databases.
Molecular formulas highly atypical for a biomolecule may be penalized (Supplementary Fig. 4) but are
never discarded. SIRIUS 4 offers outstanding accuracy both for the identification of molecular formulas
and, through the CSI:FingerID web service, for searching in molecular structure databases (see
Supplementary Note 1 for related work): In an evaluation on independent data, correct molecular
formulas and structures were ranked in first place (i.e., successfully identified) for more than 90 %
and 70 % of the compounds, respectively. Using suspect databases, databases with hypothetical
metabolites, or the predicted fingerprint of a query compound (Fig. 1b-f and Supplementary Fig. 5),
SIRIUS 4 even allows to overcome boundaries of the known chemical space.

CSI:FingerID provides structural information (namely, the predicted molecular fingerprint) without
requiring any molecular structure database, or if no similar structure is present in any database
today: The predicted fingerprint is now prominently featured in the user interface (Fig. 1b-f). When
searching structure databases, these may (Supplementary Table 2) or may not [16] be restricted to
molecules with known biological relevance, and may also comprise hypothetical metabolites [17]. In
addition, user-defined structures (suspects) can be added to the candidate lists. Results are seamlessly
integrated into the SIRIUS 4 user interface, allowing users to examine CSI:FingerID's reasoning by a
graphical display of predicted molecular properties. Links are provided for structure and spectral
databases where a particular compound structure is included.

For the new isotope pattern scoring, we compare the performance of SIRIUS 3.0 and SIRIUS 4 using data
from 3,965 compounds (Supplementary Fig. 6a, Supplementary Result 1). When using only isotope patterns,
correct molecular assignments (top 1) improve by 74.3 % (26.6 percentage points). Using both MS1 and
MS/MS data, the improvement is still 6.3 percentage points, and the number of wrongly assigned molecular
formulas (792 for SIRIUS 3.0, 541 for SIRIUS 4) drops by 31.7 %. Improved rates can be observed
throughout all ranks. For running time evaluation, we again compare SIRIUS 4 against SIRIUS 3.0. We use
two datasets, one with 1,553 compounds (MS/MS only) and the above dataset with 3,965 compounds (MS1 and
MS/MS). For the first dataset, we restrict the set of elements to CHNOPS, to avoid proliferating running
times of particularly SIRIUS 3.0. Here, SIRIUS 4 reached a 332-fold speedup. For the second dataset, we
also consider the halogens BrClFI. We ordered compounds by mass, and divided them into batches of 50
compounds each. SIRIUS 4 processed all compounds in 5 h 41 min. SIRIUS 3.0 ran into time and memory
issues for the last two batches; it processed the 3850 lightest compounds in 4 d 1 h, compared to 25
min 4 s for SIRIUS 4, corresponding to a 231-fold speedup. See Supplementary Fig. 6b and Supplementary
Result 2.

Preliminary versions of SIRIUS and CSI:FingerID were used to participate in the CASMI (Critical
Assessment of Small Molecule Identification) 2016 contest [18]. For the 127 compounds with positive ion
mode data, CSI:FingerID was the best-performing automated method by far, reaching 55.1 % correct and
unambigious identifications of structures (ranking the correct structure on first place) when
searching ChemSpider [19]. CSI:FingerID showed particularly good performance when independent MS/MS
data for the same structure was present in the training data; removing MS/MS data of these structures
from the training data (structure-disjoint training data, see Supplementary Note 2), the rate of
unambiguous and correct identifications decreased to 27.6 %, which still outperformed all other methods
participating in CASMI 2016 for positive ion mode data. We re-analyze the CASMI 2016 data with the
version presented here (Supplementary Result 3): For 93.8 % of the compounds, SIRIUS 4 assigns the
correct molecular formula using MS/MS and isotope pattern data (96.2 % in the top 2). When evaluating
CSI:FingerID, we ensure structure-disjoint training data. Here, the rate of unambiguous and correct
identifications in positive ion mode increases to 39.4 % (74.8 % in the top 10). For negative ion mode
data, we unambiguously and correctly identify 28.4 % of the compounds (60.5 % in the top 10), again
outperforming all other tools. Numbers are comparable or better than the 31.8 % correct identifications
reported in Oct 2015 for cross-validation evaluation and positive ion mode [9]. In comparison, the
current version reaches 40.4 % correct identifications in structure-disjoint cross-validation on GNPS,
replicating the evaluation setup from ref. [9] (Supplementary Figs. 7 and 8, Supplementary Result 4). In
practice, it is often reasonable to search in a database focusing on biomolecule structures: Searching
CASMI 2016 data in a biomolecular structure database with 0.5 million structures (Supplementary Table 2)
results in 74.0 % correct identifications (84.3 % in the top 3) for positive ion mode data, again using
structure-disjoint cross-validation. For CASMI 2017 category 4 (automatic candidate ranking), SIRIUS and
CSI:FingerID reached more than six times the number of correct identifications, compared to the best
non-CSI:FingerID method (http://www.casmi-contest.org/2017/results.shtml).

In two biological case studies from human fecal and human skin data, we demonstrate how SIRIUS 4 can be
used to derive knowledge otherwise unavailable (Fig. 1, Supplementary Fig. 9, Supplementary Results 5
and 6). Clearly, lack of structure annotations often impedes meaningful interpretation of the data and
in silico structural elucidation becomes indispensable. In both studies, we investigated structures of
molecules that arose as potentially important for understanding biological processes in these studies,
but where no structural elucidations could initially be made. Application of SIRIUS 4 allowed
determining structures of these key compounds, later confirmed by using standards, and thus provided a
starting point for further exploration. We use spectral library search and propagation of annotation
through molecular networks [1]; analogously, in silico annotations can be propagated through the
network. Molecular networking and in silico annotation can be synergistic, but also allow us to verify
in silico and network-propagated structure annotations, thus reducing the chance of misannotations.

> **Figure 1.** SIRIUS 4 embracing CSI:FingerID. (a) Integration of CSI:FingerID into SIRIUS 4 via a
> RESTful web service: Fragmentation trees are computed locally with SIRIUS 4 (1). Fragmentation spectra
> and trees are uploaded to the CSI:FingerID web service (2). A job is created and temporarily stored in
> a relational database (3). The compute server fetches each job, predicts the fingerprint, and stores
> the result in the job database (4). Structures and fingerprints of candidates are retrieved from the
> structure database (5). The predicted fingerprint plus structures and fingerprints of candidates are
> returned via the web interface (6). The predicted fingerprint is locally scored against the candidate
> fingerprints; results are presented in the SIRIUS user interface (7). (b-f) Predicted Fingerprint Tab.
> (b) Structure of clobutinol, not known to SIRIUS 4 and CSI:FingerID. (c) MS/MS of query clobutinol;
> this, plus the precursor MS1, is the only input for SIRIUS 4 and CSI:FingerID. (d,e) Clobutinol is
> novel, in the sense that no MS/MS data for this structure is present in the training data of
> CSI:FingerID (Supplementary Note 2). The structurally closest compound in the training data (measured
> by PubChem Tanimoto coefficient) is 4-(4-Chlorophenyl)-4-piperidinol (d), mass spectrum in (e). Cosine
> similarity (c,e) is below 0.01. (f) Predicted fingerprint of the query clobutinol. At this point, no
> structure database has been searched. Only molecular properties with at least 8 heavy atoms are
> displayed. One molecular property that is predicted to be present (indicated by green bars) has been
> selected; A few example structures that contain the corresponding property are displayed. For each
> property, SIRIUS 4 display the F1 score that this classifier reached in cross validation, and the
> number of positive examples in the training data. As expected, most molecular properties are predicted
> to be absent (indicated by red bars).

> **Figure 2.** In silico annotation of novel N-acyl amide molecules. (a) A network cluster containing
> m/z values matching to those of putative N-acyl amide compounds postulated in [20], none of the
> compounds could be annotated via library search. (b) Fragmentation tree that explains experimentally
> observed MS/MS fragmentation pattern of the ion with m/z 387.322. (c) Structure of the compound with
> the highest score, N-3-OH-palmitoyl ornithine, a compound reported in [20] (note enol tautomerism).
> This structure served as a starting point for annotation of other nodes in the cluster resulting in a
> discovery of several novel N-acyl amides not described previously using accurate molecular formula
> predictions.

Code availability. SIRIUS 4 is written in Java, is open source under the GNU General Public License
(Version 3), and works on Windows, OS X and Linux. In addition to the graphical front end, a
comprehensive command-line version allows batch processing and integration into workflows; integration
into GNPS [1], OpenMS [2] and MZmine [4] is ongoing. We also provides source code, executable binaries,
documentation, support, example files and additional information on the SIRIUS website
(https://bio.informatik.uni-jena.de/sirius/); a source copy is hosted on GitHub
(https://github.com/boecker-lab/sirius).

Data availability. Data for the CASMI 2016 reevaluation are available from
https://bio.informatik.uni-jena.de/data under the Creative Commons CC-BY license. Cross validation data
for the GNPS search reevaluation are available from https://bio.informatik.uni-jena.de/data/ (Creative
Commons CC0 1.0 Universal license). [Remainder of data-availability statement (American Gut and
clothing case-study MassIVE/GNPS links), acknowledgments, author contributions and competing-interest
statement omitted. The acknowledgments thank "the GNPS community, S. Stein, and F. Kuhlmann and Agilent
Technologies, Inc. (Santa Clara, USA) for providing data that was used to estimate the hyperparameters
of SIRIUS 4 and to train CSI:FingerID."]

## Methods

Running time improvements, algorithm engineering and parallelization. Over the last decade, numerous
algorithmic improvements and algorithmic engineering have resulted in the current fast speed of SIRIUS
4, be it with regards to the decomposition of masses [21, 22], the simulation of isotope patterns
[6,23], or the computation of fragmentation trees [24,25]. Recall that finding the fragmentation tree
that best explains the experimental data is an NP-hard problem [24], which forbids the existence of a
polynomial-time algorithm for this problem, unless P = NP.

Beyond this, SIRIUS 4 uses additional algorithmic tricks to further cut down running times:

- If isotope pattern data are available and at least one molecular formula candidate receives a
  reasonable positive score, then SIRIUS 4 computes fragmentation trees only for those molecular
  formula candidates with isotope pattern score reasonably close to the best score.
- When interpreting the fragmentation spectrum, at most 60 peaks are considered, sorted by intensity;
  peaks that have no decomposition are excluded.
- To significantly speed up fragmentation tree computation, SIRIUS 4 proceeds in two rounds: In the
  first round, it uses a heuristic to get an estimate of the score of a molecular formula candidate. In
  the second round, only high-scoring molecular formula candidates are processed by an exact algorithm.
  We ensure that not only the best solution is computed exactly, but also a number of suboptimal
  solutions; this is necessary, for example, to make sure that for molecular formula candidates
  selected by soft-thresholding, the optimal fragmentation tree is also computed. Details can be found
  in [26].
- SIRIUS 4 uses hypothesis-driven recalibration, as described in [8]: For each molecular formula
  candidate, a fragmentation tree is computed; then, ideal masses from this tree are used to recalibrate
  the measured mass spectrum. To speed up the recalibration, SIRIUS 4 uses the heuristic fragmentation
  tree to recalibrate the measured spectrum.
- In case the user provides a "suspect list" of candidate structures, SIRIUS 4 uploads the InChI keys of
  all suspects to the web service, and retrieves molecular fingerprints for those present in the
  structure database. Only for suspects without precomputed fingerprints, SIRIUS 4 computes
  fingerprints locally. As computing thousands of molecular properties for thousands of candidates is
  very time-consuming, this procedure significantly reduces running times.

[Omitted: two paragraphs on the job scheduling system and ILP solvers (GLPK, Gurobi, CPLEX).]

Molecular formula determination. SIRIUS 4 considers all molecular formulas that can possibly explain a
certain monoisotopic mass. SENIOR rules [27] are used to filter out chemically infeasible molecular
formulas; beyond this, no filtering is performed. SIRIUS 4 penalizes molecular formulas which are
unlikely to correspond to a biomolecule using a linear Support Vector Machine. SIRIUS 4 *never* discards
chemically feasible molecular formulas, and *never* rewards molecular formulas. SIRIUS 4 also includes a
list of "outlier molecular formulas" which are atypical for a biomolecule but which are not penalized,
such as C10HF19O2 for perfluorodecanoic acid. SIRIUS 4 can consider numerous ion types; for ion type
"unknown", SIRIUS will consider ion types protonation, sodium, and potassium for positive ion mode, and
deprotonation and chlorine for negative ion mode. For a combined search with CSI:FingerID, SIRIUS 4 can
be restricted to molecular formulas that are found in a structure database such as PubChem. See
Supplementary Note 3 for details.

SIRIUS 4 uses the Maximum A Posteriori Estimation from [8] for the computation of fragmentation trees.
Compared to SIRIUS versions before version 3.0, this resulted in massive improvements in molecular
formula identification: Evaluations in [8] (Fig. 4) show that molecular formula identification rates
practically double, compared to earlier versions, when relying solely on MS/MS data. Böcker and Dührkop
[8] argue that the improved performance is due to an increase in fragmentation tree structural quality.
High fragmentation tree quality is, in turn, required for a successful structural identification via
CSI:FingerID.

[Omitted: "Isotope pattern analysis" subsection (intensity-error model Y = x + D + E with relative noise
D ~ x·N(0, σ_rel^2) and absolute noise E ~ N(0, σ_abs^2); equations garbled in extraction; default
parameters stated in text: σ_abs = 0.01 and σ_rel = 0.08), "Isotope pattern analysis for MS/MS data",
and "Automated detection of uncommon elements" (a DNN replaces the earlier Random Forest; detects S, Cl,
Br, B, Se; silicon predictor disabled by default).]

SIRIUS 4 step-by-step computational workflow. We now describe in detail the steps that SIRIUS 4 performs
when analyzing the data from a single compound. For each compound, SIRIUS 4 inputs an MS/MS spectrum
and, optionally, an isotope pattern in MS1. SIRIUS 4 aims to identify the molecular formula of the query
compound and annotate the MS/MS spectrum with a fragmentation tree. Dührkop et al. [26] noted that
fragmentation trees computed by heuristics can have structures that deviate notably from that of the
optimal solution; to this end, we want to ensure that all fragmentation trees of the top-scoring
candidate molecular formulas are computed exactly. This is based on the general assumption that the
structure of the optimum solution is closer to the true structure than some arbitrary suboptimal
solution.

In detail, SIRIUS 4 proceeds as follows:

1. If an isotope pattern is provided, we use the Deep Neural Network from Supplementary Note 6 to
   restrict the set of elements used.
2. Enumerate over all molecular formulas that explain the precursor ion peak, or (if provided) the
   monoisotopic peak of the isotope pattern using the Round Robin algorithm [21, 22].
3. If an isotope pattern is given, score each of these molecular formulas using the Maximum Likelihood
   scoring described above. In case at least one isotope pattern receives a reasonable score, discard
   all molecular formula candidates with very low score.
4. For each molecular formula candidate we do the following: Create a fragmentation graph from the
   MS/MS data rooted in the molecular formula candidate. Edge weights in this graph are chosen as
   described in [8]. Different from there, we use the Deep Neural Network from Supplementary Note 3 to
   penalize outlier molecular formulas. If a MS1 isotope pattern is given, we modify the weight of the
   root by maximum likelihood score from the isotope pattern analysis. For the nodes of the graph, we
   decompose the sixty most intense peaks in the MS/MS spectrum, enumerating all molecular formula
   explanations.
5. If in-source fragments are detected in the MS1, we use their isotope score to modify the score of the
   corresponding nodes in the fragmentation graph.
6. For each molecular formula candidate and corresponding fragmentation graph, we compute a
   fragmentation tree (colorful subtree) using the Critical Path 3 heuristic from [26].
7. We sort the molecular formula candidates according to their scores.
8. For the top k molecular formula candidate and corresponding fragmentation trees:
   (a) We use hypothesis-driven recalibration [8, 31] to recalibrate the MS/MS spectrum, see [8].
   (b) We compute the fragmentation graph and edge weights as described above, but using the
   recalibrated MS/MS spectrum.
   (c) We compute the optimum fragmentation tree (maximum colorful subtree) using an exact algorithm;
   namely, the Integer Linear Program from [24].
9. We sort these k fragmentation trees according to their new scores; top scoring trees are reported to
   the user.

By default, SIRIUS 4 computes k = 20 fragmentation trees exactly.

[Omitted: "Integrating CSI:FingerID as a web service" (REST service; fingerprint prediction for a single
compound in less than a second of wall-clock time; scoring and ranking done on the client side) and
service-redundancy paragraphs.]

Negative ion mode support for CSI:FingerID. Until recently, CSI:FingerID did not support the analysis of
negative ion mode spectra; this was due to the lack of publicly available training data. With the
integration of negative ion mode spectra from NIST (see below), CSI:FingerID 1.1 can now analyze negative
ion mode spectra. Positive and negative ion mode spectra are trained separately. With the exception of
the multiple kernel learning weights (Supplementary Note 7), integrating negative ion mode did not
require any changes to the CSI:FingerID method.

Novel kernels for CSI:FingerID. We integrated ten novel kernels into the Support Vector Machine used for
predicting fingerprints, and removed old ones that did not contribute to the search performance of
CSI:FingerID. CSI:FingerID 1.1 uses the kernels described in Supplementary Table 1; kernel weights are
computed using the ALIGNF [32] and ALIGNF+ [33] multiple kernel learning methods.

Additional training data for CSI:FingerID. We have integrated new training data into the CSI:FingerID web
service. Next to spectra from MassBank [34] and GNPS [1] we trained CSI:FingerID on 16,858 compounds
from the NIST 2017 database (National Institute of Standards and Technology, v17). In full, CSI:FingerID
1.1 is trained on 16,083 structures, with 19,118 independent MS/MS measurements (compounds) in positive
mode and 10,823 measurements in negative mode. We observe that the prediction performance of
CSI:FingerID decreases when trained on all available spectra from GNPS and MassBank. Therefore, we train
CSI:FingerID in a two-step approach removing outliers [35], using a 10-fold cross validation. In this
way, we discard 757 structures. See Supplementary Note 8 for details.

Novel molecular properties for CSI:FingerID. For CSI:FingerID 1.1, we have added Extended Connectivity
Fingerprints (ECFP) to the list of predicted molecular properties [36]. We use molecular properties from
ECFP6 that are found sufficiently often in the training structures. Molecular properties are computed
using the Chemistry Development Kit [37]. In total, 7,593 molecular properties are available for
learning. We find that 2,937 molecular properties in positive and 1,996 in negative ion mode can be
learned sufficiently well from the training data. See Supplementary Note 9 for details.

Candidate retrieval and adduct types for CSI:FingerID. SIRIUS 4 considers all structure candidates from
the selected structure database which agree with the molecular formula of the parent ion determined in
the previous analysis step. To prevent that candidates with slightly suboptimal molecular formula are not
considered in this search, SIRIUS 4 uses a *soft threshold*: All molecular formula candidates of the
parent ion with score above 0.75 of the optimal score are considered.

When retrieving candidates, SIRIUS 4 can consider numerous adduct types as well as in-source fragments:
For example, [M + H]+ for protonation, [M]+ for intrinsically charged molecules, [M − H2O + H]+ for
in-source fragments, and [M + NH4]+, [M + CH4O]+, [M + C2H3N]+, [M + C4H6N2]+, etc. for adducts. Note
that ion types (protonation, sodium, potassium, deprotonation, chlorine) have already been selected for
molecular formula determination (Supplementary Note 3). In the graphical user interface, the user can
select or unselect all of these adduct types and in-source fragments individually. For example, if
SIRIUS 4 determined the molecular formula of the parent ion to be C17H25N2O4+ and adduct type [M + NH4]+
(ammonium adduct) is selected, then candidate structures with molecular formula C17H21NO4 are retrieved
from the structure database; the union of these candidate structures is scored against the predicted
fingerprint, sorted and displayed by SIRIUS 4. Furthermore, SIRIUS 4 can consider user-defined adduct
types.

Tree-based Maximum A Posteriori Estimation as a CSI:FingerID score. For searching in molecular structure
databases, we have integrated a posterior probability score [15] which outperforms both all scores from
the original CSI:FingerID release [9]. The novel score models dependencies between molecular properties
when scoring candidate structures. See Supplementary Note 10 and [15] for details.

Structure databases. We have updated the PubChem database used for searching; the current version
(downloaded August 13, 2017) contains 93,859,798 compounds and 73,444,774 unique structures,
constituting a 77.3 % increase in compounds and a 80.0 % increase in structures over [9]. As our
biomolecule structure database, we combine compound structures from numerous public databases
(Supplementary Table 2). The combined database contains 492,921 unique structures of biomolecules and
compounds that can be expected in biological samples. Furthermore, CSI:FingerID allows to search the
MINE databases [17] (EcoCyc, YMDB, KEGG) of 651,824 in silico generated structures. Finally, users can
provide a suspect list of structures as a text file of InChI strings, SMILES, or as SDF or MDL files.
This suspect list can be searched in addition to, say, the biomolecule structure database. The numbers
reported above represent only snapshots, as structure databases are continuously updated and extended.

[Omitted: "Graphical User Interface" and "Biological case studies" subsections.]

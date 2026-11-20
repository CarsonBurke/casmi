<!-- Source: bioRxiv 10.64898/2026.08.05.743095v1 (posted 2026-08-06), PDF https://www.biorxiv.org/content/10.64898/2026.08.05.743095v1.full.pdf plus supplementary files media-1.pdf (Supplementary Information) and media-2.pdf (Supplementary User Interface Guide). Fetched 2026-11-19. Conversion: pdftotext (main, raw order; supplements -layout) of the PDF edition; bioRxiv page headers/license lines and bare page numbers removed; reference list removed; supplementary synthesis/NMR procedures and supplementary references omitted. Extraction is not certified for reading order or notation; the authoritative copy is reading-list 2026-acikalin-aime-neuro-symbolic-ms-annotation.pdf. The "Supplementary AI Methods" cited throughout the main text were not among the posted supplementary files. -->

# Charting the small-molecule universe from mass spectra with neuro-symbolic AI


Charting the small-molecule universe from mass spectra
with neuro-symbolic AI
Utku U. Acikalin1†, Dieqiao Feng1†, Aaron M. Ferber1†, Goncalo J. Gouveia2,3†, Tyler J.
Schwertfeger2,3, Di Chen1, Delia Qu1, Marissa A. Fontaine2,3, Yingheng Wang1, Richard A.
Bernstein1, Haofan Wang2,3, Tae-Hyung Won2, Christopher N. Parkhurst4, Bart Selman1, David
Artis4, Frank C. Schroeder2,3*, Carla P. Gomes1*


Department of Computer Science, Cornell University, Ithaca, NY, USA.


Boyce Thompson Institute, Cornell University, Ithaca, NY 14853, USA.


Department of Chemistry and Chemical Biology, Cornell University, Ithaca, NY 14853, USA.


Jill Roberts Institute for Research in Inflammatory Bowel Disease, Weill Cornell Medicine, New
York, NY, USA.

Sungkyunkwan University School of Medicine, 2066 Seobu-Ro, Suwon 16419, Korea.

†

These authors contributed equally: Utku U. Acikalin, Dieqiao Feng, Aaron M. Ferber, Goncalo
J. Gouveia.
*Correspondence and requests for materials should be addressed to Carla Gomes or Frank
Schroeder. gomes@cs.cornell.edu; schroeder@cornell.edu



Abstract
Mass spectrometry (MS) has revealed millions of small organic molecules across organisms,
yet most remain uncharacterized, limiting progress in biology and medicine. Despite
computational advances, MS workflows rely heavily on expert input and reference libraries that
cover only a fraction of known chemical space. Here, we introduce AIMe (AI Molecule Explorer),
a multi-agent neuro-symbolic AI framework that transforms the interpretation of unknown
spectra into an omics-scale exploration across the known structural space, providing chemically
interpretable annotations. At its core, AIMe combines chemical reasoning with structureinformed learning to predict MS2 spectra by modeling fragmentation as a sequence of actions,
outperforming existing methods. AIMe dynamically constructs fragmentation pathways by
assigning likelihoods to individual fragmentation actions, linking spectral peaks to explicit
fragment molecular formulas and structures. At scale, AIMe predicted MS2 spectra for over 100
million small organic molecules in PubChem and organized them into MS2KOSMOS, a
substructure-informed community resource comprising over 800 million predicted spectra that
expands the searchable small-molecule universe by roughly three orders of magnitude relative
to experimental libraries. Analogous to sequence homology-based searches in genomics and
proteomics, AIMe maps unknown spectra to molecular neighborhoods in MS 2KOSMOS. Exactformula indexing enables ranked retrieval of candidates and related structures, with peak-level
structural and fragmentation-pathway annotations. Applied to mouse microbiota-dependent
metabolites, AIMe enabled putative annotation of knowns and guided structure elucidation of
unknowns, revealing previously unreported types of microbiota-dependent polyamines that also
occur in humans. At repository scale, AIMe enabled putative annotation of roughly a third of 7
million spectral clusters representing most of the unknowns in the GNPS database. By
extending MS2 annotation beyond curated-library matching to interpretable search across the
known small-molecule universe, AIMe accelerates discovery and large-scale exploration of
small molecules across biomedicine, agriculture, and ecology.



Main
The identification of the molecular structures of small organic molecules remains a major
bottleneck to advancing chemistry, biology, and medicine 1–3. The widespread adoption of highresolution tandem mass spectrometry (MS2) has revealed that microorganisms, plants, and
animals produce millions of small organic molecules that may play important biological
functions, yet the chemical structures of the vast majority remain undetermined 4–9. Similarly,
structure elucidation of unknown compounds remains a critical challenge for drug discovery 10,
food safety11, and environmental analyses12. In a typical metabolomics study, samples are
analyzed by combining liquid chromatography (LC) with MS 2, followed by comparing the
acquired spectra against MS2 reference libraries. However, available reference libraries contain
spectra for fewer than 1% of known compounds7,9,13, representing only a tiny fraction of the
astronomically larger space of all chemically possible small molecules 10,14. As a result, for any
given complex biological sample, more than 80% of detected metabolites remain usually
unidentified7,9,15. In contrast to DNA or proteins, whose structures are constrained by a small
number of building blocks, the diversity of small organic molecules is limited only by the basic
chemical properties of the constituting elements. As a result, a single molecular formula can
often correspond to thousands of distinct structures 15,16. Therefore, expanding experimentally
curated reference libraries alone is unlikely to solve the structure elucidation challenge.
Here we propose an alternative vision, in which structure elucidation is facilitated by the ability
to predict, at scale and with high fidelity, the MS2 spectra of any previously detected or
hypothetical compound, to then organize these predictions into a comprehensive spectral space
that can be rapidly queried for spectral and structural similarities. Our approach builds on early
efforts at the intersection of AI and mass spectrometry6,17–22, including the landmark Dendral
expert system, which laid the foundation for computational approaches to molecular formula
inference and structure elucidation through rule-based reasoning23. Although the field has
advanced considerably since, current MS2-based workflows for small-molecule structure
elucidation remain constrained by challenges in both accuracy and scalability 24–27.
To address the structure elucidation challenge, we developed the AI Molecule Explorer (AIMe),
a multi-agent, neuro-symbolic AI28 framework that integrates symbolic chemical reasoning with
structure-informed neural learning29 to enable MS2 prediction, interpretation, and annotation at
omics scale. AIMe consists of modular agents that collaboratively reason over MS2
fragmentation, molecular structure, and spectral relationships (Fig. 1a-d). At its core, AIMe’s
DeepMS2Reasoner combines symbolic construction of chemically feasible fragmentation
pathways with neural-network-based assignment of fragmentation-action likelihoods, enabling it
to jointly predict MS2 spectra and fragmentation pathways (Fig. 1b). By explicitly considering
stepwise fragmentation actions during pathway construction, including bond-cleavage, excision,
and hydrogen transfer, DeepMS2Reasoner produces interpretable fragmentation pathways and
enables the representation of fragment ion structures that are inaccessible to fixed-maximumdepth, bond-cleavage-only models.
Next, we constructed the MS2 Known Organic Small Molecule Space (MS2KOSMOS) as an
efficiently queryable community resource comprising >800 million predicted MS2 spectra for
>100 million compounds, covering essentially the entire set of known small organic molecules in
PubChem.30 (Fig. 1c). MS2KOSMOS was generated by another specialized AIMe agent that
leverages DeepMS2Reasoner to orchestrate large-scale spectral prediction and organize the
resulting spectra into a vast, searchable space. By indexing predicted fragments using symbolic


fragment-formula representations, fast similarity queries across the entire MS2KOSMOS
become feasible at a scale that would be intractable using raw spectra. Conceptually analogous
to BLAST-based homology searches of nucleotide or protein sequences, AIMe’s
MS2KOSMOSMapper maps any query spectrum to spectral neighborhoods within
MS2KOSMOS, representing likely related chemical structures with analogous fragmentation
patterns (Fig. 1d).
Finally, we demonstrate that AIMe can accelerate structure elucidation and repository-scale
annotation. In a study of microbiota-dependent metabolites in mice, MS2KOSMOSMapper
enabled rapid annotation of spectra likely representing known metabolites and prioritized
plausible candidate substructures for unknowns, facilitating the discovery of unusual
macrocyclic polyamines and other microbiota-dependent metabolites that were validated by
synthesis and are also present in humans. At repository scale, applying MS2KOSMOSMapper to
the GNPS database enabled putative annotation or identification of likely structural analogues
for roughly a third of previously unannotated spectral clusters. Together, these applications
position AIMe as a framework for scalable MS2-based structure elucidation, empowering
researchers across disciplines to annotate unknown small molecules at scale.

Fig. 1: Overview of AIMe, a multi-agent neuro-symbolic AI framework for prediction, interpretation,



exploration, and mapping of small-molecule MS data. AIMe comprises three modular agents,
DeepMS2Reasoner, which predicts MS2 spectra and fragmentation pathways; MS2KOSMOSGenerator,
which builds and indexes MS²KOSMOS, a searchable space of predicted MS 2 spectra for known small
organic molecules; and MS2KOSMOSMapper, which maps query spectra onto MS 2KOSMOS. a,
Schematic showing the DeepMS2Reasoner training set as a subset of the known chemical space, which
in turn represents a subset of the universe of all theoretically possible small-molecule structures. The
training set includes spectra acquired across multiple collision energies. b, DeepMS2Reasoner jointly
predicts MS2 spectra and fragmentation pathways for any given precursor by modeling fragmentation as a
sequence of symbolically enumerated chemically valid bond-breaking transitions with neural-assigned
likelihoods. c, MS2KOSMOSGenerator orchestrates DeepMS2Reasoner to construct MS2KOSMOS, a
searchable MS 2 space of >800 million predicted MS2 spectra for >100 million small organic molecules in
PubChem. d, MS2KOSMOSMapper maps query spectra onto the MS2KOSMOS to retrieve candidates
and related structural neighborhoods taking into account the query’s exact experimental conditions.

Results
Fragmentation modeling: from structure to spectra
MS2 spectra are produced by fragmenting small molecules via collision with an inert gas at a
defined kinetic energy (collision energy) 31. Depending on the structural features of the parent
molecule (the precursor), fragmentation can involve multiple consecutive bond breaks and
rearrangements, producing a highly characteristic pattern of fragments with specific mass-tocharge ratios (m/z) and intensities that functions as a fingerprint of a compound’s molecular
structure.26,32,33. At AIMe’s core is the DeepMS2Reasoner, a neuro-symbolic AI model that
learns how the MS2 fragmentation process depends on molecular structure and collision energy
for a given ionization mode. Starting from the precursor structure, DeepMS2Reasoner
dynamically constructs a directed acyclic graph (DAG)34 representing fragmentation pathways,
without imposing a predefined maximum depth. Symbolic chemical operators generate feasible
fragmentation actions, while neural learning assigns their likelihoods, from which fragment
intensities and the predicted MS2 spectrum are derived.
At each generated node (fragment) of the fragmentation DAG, DeepMS2Reasoner enumerates
all permitted fragmentation actions, including halting (no further fragmentation), using three
chemical operators; linear-bond cleavage, ring-bond cleavage, and excision (Fig 2a). The bond
cleavage operators model charge and hydrogen transfers between fragments, with the excision
operator additionally modeling removal of internal substructures followed by reconnection of the
retained boundary atoms35 (Fig 2b).
Conceptually, DeepMS2Reasoner implicitly searches the space of all possible fragmentation
pathways, which increase exponentially with molecular size and complexity. However, guided
by its Action Likelihood Estimator Advisor (ALEA), a structure-informed graph transformer36 that
predicts the likelihood of candidate fragmentation actions, DeepMS2Reasoner typically expands
only pathways with non-negligible likelihood, leaving unlikely branches unexpanded and thereby
approximating the relative probabilities of different fragmentation events in the spectrometer.
To decide whether to expand a candidate action, DeepMS2Reasoner considers its global
contribution to the spectrum, weighing ALEA's action likelihood against the cumulative
probability of reaching the current fragment, aggregated over all paths from the precursor. This
decision is revisited dynamically: because a fragment can be reached by many routes,
whenever a new path to a fragment or any of its ancestors is found, DeepMS2Reasoner updates
the affected probabilities and reconsiders actions it had previously not expanded, refining the


fragmentation DAG. ALEA plays a central role in guiding this symbolic pathway construction by
ranking the large number of theoretically possible bond-breaking and excision actions according
to their neural-assigned probabilities and identifying the most likely patterns of charge and
hydrogen transfers between the resulting fragments (Fig 2a,b).
DeepMS2Reasoner also tracks all atoms through each bond-breaking action, which is critical for
the more complex fragmentation mechanisms defined by the excision and ring-breaking
operators. Only fragments that satisfy symbolically enforced chemical feasibility constraints are
retained as plausible and further expanded, ensuring interpretable, physically meaningful
fragmentation pathways (see Methods). While chemical constraints are enforced at individual
bond-breaking events, ALEA assigns a normalized probability distribution over the complete
fragmentation action set, conditioned only on the current fragment state and experimental
context, which are then aggregated to produce individual fragment intensities (Fig 2c,d).
Training uses a Kullback-Leibler- (KL-)37 divergence-based loss that measures agreement
between the predicted and experimentally observed spectra (Fig. 2d), with additional
regularization terms prioritizing simple linear-bond breaks over more complex actions.
Memoization avoids redundant expansion by merging previously encountered fragments,
allowing DeepMS2Reasoner to reason about exponentially many different pathways of
fragmentation in time polynomial in the DAG size, taking advantage of the Markovian 38 property
of the fragmentation model. A direct consequence of this Markovian property is that the MS2
spectrum of a precursor can be expressed recursively as a convex combination of the spectra of
its one-step fragments and its halting probability. This recursive decomposition naturally
captures the observation that the fragmentation behavior of a molecular superstructure is highly
informative about the fragmentation behavior of its constituent substructures . Together, these
mechanisms enable DeepMS2Reasoner to efficiently explore the fragmentation space without
being restricted to a fixed maximum fragmentation depth, while predicting chemically plausible
fragmentation pathways and MS2 spectra. In addition, to accelerate learning,
DeepMS2Reasoner is trained using a curriculum learning strategy39 that starts with simple
molecules and gradually progresses to more complex structures. For simpler molecules,
DeepMS2Reasoner explores a large number of fragmentation pathways, allowing ALEA to learn
generalizable fragmentation patterns that in turn accelerate convergence and improve
performance on larger, more complex compounds.
A central distinction from prior approaches is that DeepMS2Reasoner dynamically generates
compound-specific fragmentation pathways without a predetermined maximum depth using an
expanded set of fragmentation actions. In contrast, recent deep learning–based methods19,20,40,
predict spectral intensities from fragment-level representations that are constructed
independently from the learned intensity model, constrained to predetermined maximum depth
fragmentation pathways, and a limited set of fragmentation actions. DeepMS2Reasoner instead
predicts and explains spectral intensities at the level of individual fragmentation actions,
dynamically constructing the fragmentation pathways step by step through symbolic chemical
reasoning guided by ALEA’s neural likelihood estimates. Importantly, its action space includes
excision, which creates product-ion bonds not present in the precursor and thus cannot be
represented
by
bond-cleavage-only
fragmentation
models.
Moreover,
because
DeepMS Reasoner constructs pathways step by step, hydrogen transfer is represented as part
of the evolving fragmentation state rather than as a post hoc scoring step, which is important
because alternative hydrogen-shift outcomes generate distinct fragment states that can undergo


different downstream fragmentation. Thus, subsequent fragmentation decisions are conditioned
on the specific sequence of bond-cleavage, excision, and hydrogen-transfer events that
produced the current fragment (Fig 2c). Together, pathway construction without a
predetermined fixed maximum depth and explicit consideration of excision and sequential
hydrogen transfer events enable DeepMS2Reasoner to represent fragmentation sequences and
product-ion connectivities that are systematically inaccessible to fixed maximum depth fragment
enumeration approaches and bond-cleavage-only action spaces19,20,40.



Fig. 2: Fragmentation pathway generation and MS 2 spectrum prediction in DeepMS2Reasoner. a,
Overview of the roles of different components within DeepMS2Reasoner. ALEA, a structure-informed
graph transformer, plays a central role by determining the relative likelihoods of all considered
fragmentation outputs. b, Three different types of fragmentation mechanisms are considered by
DeepMS2Reasoner in the form of chemical operators for (i) linear-bond cleavage, (ii) ring-bond cleavage,
and (iii) excision, together with possible hydrogen transfer and respective learned probabilities by ALEA.
Chemical feasibility checkers (e.g., connectivity and hydrogen balance) exclude invalid actions. c,
Example DAG generated by DeepMS 2Reasoner for a molecule under positive ionization at 18 eV. Nodes
correspond to fragment ions annotated with molecular structure, formula, and m/z, while edges represent
linear-bond cleavage (red), ring-bond cleavage (green), or excision events (blue). Note in the upper left
example (C7H5ClNO2+ >> C6H5ClNO+), excision of the C-O moiety from the imide motif results in new C–
N bond absent in the precursor ion. Color-coded annotations at the bottom of each node indicate, for
each fragment, the number of possible bond-breaking and excision actions per fragmentation type and
the number of actions actually expanded. Edge labels indicate transition probabilities assigned by ALEA.
Loop arrows denote ALEA-calculated probability of halting fragmentation at a specific node, which
contributes directly to the corresponding peak in the predicted spectrum. d, Experimental MS2 spectrum
(bottom) and predicted MS2 spectrum (top), obtained by reasoning globally over all fragmentation
pathways in the DAG and aggregating halting probabilities.

DeepMS2Reasoner significantly improves prediction accuracy
For training DeepMS2Reasoner we used the NIST 2020 dataset41, which was split into three
parts, with 80% reserved for training, 10% for validation, and 10% for testing (see Methods).
Evaluation of the trained model yielded predicted MS 2 spectra with average cosine similarity
scores to the experimental data of 0.83, with 50% of the predicted spectra having a cosine
similarity greater than 0.89 (Fig. 3a,b). This is comparable to, and surpasses, the minimum
thresholds commonly used for annotation via library matching 42. Other evaluated models
achieved average cosine similarity scores between 0.61 and 0.75 for the same test
dataset20,40,43–45 (see Supplementary Table 1 for additional metrics). DeepMS2Reasoner
performed best across the full molecular-weight range (Fig. 3c), although performance of all
models generally declined with molecular weight increase across all benchmarks (Extended
Data Figs. 1-3), likely owing to a greater number of possible fragmentation actions and sparser
training coverage of larger-molecule structure space.
Next, we tested AIMe on two other datasets that have been used extensively for evaluating the
performance of MS2 prediction algorithms: the CASMI 2022 challenge dataset46 and the
community-developed benchmark dataset, MassSpecGym (MSG)47. Both encompass a diverse
range of organic molecules selected specifically for testing MS2 prediction models46,47. AIMe’s
DeepMS2Reasoner, achieved the highest average cosine similarity on both test sets (CASMI:
0.67 MSG: 0.59, Fig. 3d,f), producing the closest predictions to the experimental spectra in
>40% of cases, compared with the average cosine similarity runner-up ICEBERG20 in <20% of
the cases (Fig. 3e, Extended Data Figs. 2b,3b and Supplementary Tables 2,3).
Similarly, DeepMS2Reasoner outperformed all other evaluated tools across all benchmark
datasets in retrieval of the correct structure from a set of predicted decoy spectra, using either
the entropy (Fig. 3g,h,i) or cosine similarity metrics (Extended Data Fig. 1-3 and
Supplementary Tables 4-6). The decoy sets were generated following previous
examples19,20,40, and include spectra of the target molecule and up to 49 PubChem candidates
selected within 10 ppm of the target mass, prioritized by Tanimoto similarity 48. In addition, for
the much smaller CASMI dataset, we designed more challenging, and perhaps more realistic,
decoy sets that for each target compound include all of its isomers in PubChem.
DeepMS2Reasoner achieved top-1, top-10, and top-50 accuracies of 35.6%, 64.4%, and 79.8%,


respectively, consistently outperforming the runner-up, FraGNNet40, with >10% in top-1 and top10 retrievals (Fig. 3i and Supplementary Table 5b).
DeepMS2Reasoner's strong performance across all tested benchmarks and decoy-set
comparisons (Supplementary Tables 1-6) validates its core architecture, in which pathway
construction and spectral-intensity derivation are tightly coupled to capture multistep
fragmentation cascades even in challenging chemical structures. For example, in the case of
biotin, a cofactor commonly detected in metabolomic analyses (Fig. 3k), DeepMS2Reasoner
predicts the spectrum, matched to the experimental collision energy, with an overall cosine
similarity of 0.88. Importantly, the most prominent fragment ion at m/z 166.0874 is derived from
a multi-step fragmentation cascade, including loss of CONH from the ureido ring, opening of the
tetrahydrothiophene ring, and elimination of H2S. Furthermore, the fragment at m/z 122.0975
cannot be explained by a single fragmentation event of the precursor and instead can be
derived only via multi-step fragmentation. These deep fragmentation cascades are uncovered
by DeepMS2Reasoner via exploration of the very large number of theoretically possible
fragmentation pathways, including for larger and more complex molecules (Fig. 3j, Extended
Data Fig. 4 for additional examples).
The generalizable fragmentation patterns learned during training further position
DeepMS2Reasoner to predict spectra with high fidelity across a range of collision energies (Fig.
3l). The underlying fragmentation is modulated by varying collision energy, reflecting deeper
and more extensive fragmentation cascades at higher energies31,32. This capability is particularly
valuable in practice, where MS2 spectra are routinely acquired at multiple and often nonstandardized collision energies across different instruments and thus energy-matched
experimental references may not be available.



Fig. 3: MS 2 prediction by DeepMS2Reasoner outperforms existing approaches. a, Aggregate cosine
similarity between experimental and predicted spectra for the NIST20 test set, comparing
DeepMS2Reasoner with other models. All models were trained and tested with the same data splits, in
both positive and negative modes (see Methods). b, Cosine similarity profile of all tested models,
representing the number of spectra above or equal to any given cosine threshold. The 50% line denotes
the median cosine similarity (0.89 for DeepMS2Reasoner). c, Performance of all models with increasing
molecular weight. The total number of spectra within each bin in the training set is represented by gray



bars. d, Cosine similarity of all predicted spectra for the CASMI2022 challenge dataset. e, Comparison of
spectral prediction quality by different AI models for the CASMI set. Different colors in the stacked bars
represent percentages of predicted spectra from a specific model that, when compared with the
experimental data by cosine, are most similar, second-most similar etc. among the six evaluated models.
f, Aggregate cosine similarity between experimental and predicted spectra for the MSG test set,
comparing DeepMS2Reasoner with other models. g, NIST20 test set retrieval using entropy. The top 50
candidates from PubChem, ranked by Tanimoto similarity, were predicted for each model and compared
against the corresponding experimental spectrum in the NIST20 test set, generating top-k retrieval of the
correct matching structure. h, Using the MSG predefined test set, the top 50 candidates from PubChem
were predicted, and retrieval was calculated for each model using entropy (additional performance with
MSG-defined criteria can be found in Supplementary Table 6). i, CASMI test set retrieval using entropy to
all isomers present in PubChem for each spectrum in the CASMI test set. j, Out-of-training-distribution
example spectra from the CASMI dataset. k, DeepMS2Reasoner-generated fragmentation DAG for biotin,
whose predicted spectrum achieved a cosine similarity of 0.88 (ICEBERG 0.39, FraGNNet 0.59). l,
Experimental MS2 spectra (bottom) and predicted MS2 spectra (top) for a morphinan alkaloid glucuronide
at 3 different collision energies.

Predicting mass spectra for the small-molecule universe
A major first goal in the process of identifying any unknown molecule from MS2 spectra is its
chemical contextualization, which relies on identifying candidates and related molecules that
share some of the unknown’s structural characteristics. This serves two purposes: (i) structural
features of related molecules can provide inspiration for proposing candidate structures for the
unknown, and (ii) the likely presence of specific structural features as well as the biochemical
origin and/or biological properties of related molecules can assist with prioritization of unknowns
for more detailed characterization. Given that the identities of most peaks in untargeted HPLCMS analyses are usually unknown, such prioritization is highly desirable.
Inspired by genomic and proteomic annotation strategies, where gene or protein sequences are
contextualized via homology search (e.g., BLAST), we envisioned that MS 2 spectra could
analogously be mapped onto a space organized by shared MS2 fragment formulas. As a first
step toward developing such a tool for the chemical contextualization of MS2 spectra, AIMe’s
MS2KOSMOSGenerator orchestrates DeepMS2Reasoner to predict mass spectra across the
entirety of organic compounds with m/z <1000 in the PubChem database (see Methods for
details), encompassing >105 million chemical structures representing the vast majority of known
organic molecules from any source, predicting their mass spectra in positive and negative
ionization modes, at four different collision energies, resulting in > 800 million predicted spectra.
These predictions are then organized into MS2KOSMOS, a fragment-formula-informed space in
which molecules are embedded according to their shared predicted fragments (Fig. 4a). Each
spectrum is represented in a discrete Formula Coordinate System derived from predicted
fragmentation pathways, which spans roughly 30 million dimensions in positive-ion mode and
26 million in negative and is indexed by exact fragment formulas rather than m/z values, so that
spectra with shared fragment formulas lie close together . This representation supports scalable
vector-based similarity search and neighborhood-based reasoning for both structural and
spectral queries, in the spirit of homology-based approaches such as BlastGraph49 or
BlastAlign50.



Localizing unknowns in MS2KOSMOS
MS2KOSMOS can now be queried with any unknown spectrum, not only to identify realistic
spectral and structural candidates but also, importantly, to define likely chemical neighborhoods
in which matched fragments carry structural assignments shared with or related to those of the
query spectrum (Fig. 4b). Existing scoring functions, however, are imperfect proxies for
chemical similarity and are limited when used as stand-alone metrics for spectral retrieval.33,51–53
This limitation becomes more acute as the search space expands from a few hundred thousand
metabolites in a single library to more than 100 million compounds in MS2KOSMOS.
To address this challenge, we developed the MS2KOSMOSMapper, which contextualizes
queries through a coarse-to-fine workflow. It first queries the fragment-formula inverted index,
built by MS2KOSMOSGenerator, to retrieve an initial set of candidate molecules that share
fragments with the query, scoring only molecules with at least one shared fragment rather than
all of MS2KOSMOS. It then re-ranks these candidates using DeepMS2Reasoner spectra
predicted under the query's exact experimental conditions, scoring fine-grained, energydependent agreement. The result is a set of ranked candidates, which may span several disjoint
structural neighborhoods in MS2KOSMOS, reflecting different aspects of the query. For each
candidate spectrum, the results include a detailed fragmentation DAG in which every fragment
is annotated with its mass, molecular formula and putative chemical structure (Fig. 4b).
Mapping query spectra onto MS2KOSMOS enables their contextualization across a wide range
of use cases. For each query, MS2KOSMOSMapper outputs within seconds a ranked list of
candidates supported by shared fragments that may suggest related structures or inform about
shared structural features (Fig. 4b). If the query compound is present in PubChem, i.e., if it
represents a known molecule, the correct structure is highly likely to be found among the top
candidates, based on the retrieval performance of our model (Supplementary Tables 4-6). If
the query compound is unknown, candidates from one or more spectral neighborhoods can
provide priors for alternative structure proposals (Fig. 4c). The proposed structures can then be
evaluated by predicting their MS2 spectra with DeepMS2Reasoner and comparing them to the
query spectrum, as part of an iterative workflow that refines structural hypotheses and prioritizes
candidates for further characterization, e.g., via synthesis of authentic samples for direct
comparison and validation (Fig. 4c). This approach has the potential to dramatically accelerate
the structure elucidation process and enable systematic annotation of the large numbers of
unknowns typically detected in metabolomics.



Fig. 4: Contextualizing unknowns within MS2KOSMOS. a, MS2KOSMOSGenerator orchestrates
DeepMS2Reasoner to predict MS2 spectra for 105.3 unique organic molecules with m/z <1,000 in
PubChem. These predictions are organized into MS²KOSMOS, in which each predicted spectrum is
encoded as a vector in a >30-million-dimensional fragment-formula space for positive-ion mode (~26
million in negative), with each coordinate corresponding to a unique fragment or neutral-loss molecular
formula across all structures. b, Experimental query spectra are encoded in the same fragment-formula
embedding and matched against MS2KOSMOS using the inverted index to retrieve initial candidates,
which MS2KOSMOSMapper then re-ranks using DeepMS2Reasoner spectra predicted under the query's
exact experimental conditions. Each candidate is accompanied by its predicted MS 2 spectrum and a
corresponding fragmentation DAG annotated with fragment formulas and putative chemical structures,
enabling direct comparison with the query (see Supplementary Interface Guide). c, The retrieved
candidates provide a basis for selecting structures for validation and serve as inspiration for proposing
alternative structures. Proposed structures can be evaluated by predicting their MS 2 spectra with
DeepMS2Reasoner, enabling iterative refinement of structural hypotheses for novel molecules beyond the
boundaries of existing chemical databases.

AIMe enables annotation of microbiota-dependent metabolites in mouse
To illustrate the potential of AIMe for compound discovery, we applied this framework to
investigate metabolic differences between germ-free (GF) mice and mice with a replete gut
microbiota (specific pathogen free (SPF) mice). Gut-microbiota-derived metabolites play a
central role in animal physiology, including the development and maintenance of the immune
system, regulation of fat metabolism, and anti-tumor responses54–56. Comparative HPLC-MS
analysis of fecal samples from GF and SPF mice revealed several 1000 features that are
significantly depleted or enriched more than 4-fold in GF mice relative to SPF mice, most of
which could not be identified using available standards and reference libraries 41. We then
mapped MS2 spectra of the 111 most abundant unidentified microbiota-dependent features
(Supplementary Table 7) onto MS2KOSMOS to retrieve spectral neighborhoods that would
enable contextualized interpretation at both the fragment and structure levels (Fig. 5a).
Roughly a third of the unidentified metabolites had close matches with MS 2KOSMOS spectra
suggesting that they represent known compounds or closely related isomers (for examples, see


Fig. 5b and Supplementary Fig. 1). The remaining microbiota-dependent metabolites did not
map to isomers with highly similar spectra in MS2KOSMOS, indicating that they likely represent
yet undescribed metabolites. These unknowns included some of the most abundant microbiotadependent metabolites in our dataset. Two examples are shown in Fig. 5c.
Toward elucidating the structures of these unknowns, we aimed to first develop viable
hypotheses about the structures of the fragments in their MS 2 spectra, based on examination of
the predicted MS2 spectra and DAGs of their respective best matches from MS 2KOSMOS (Fig.
5d). Here we took advantage of the chemically interpretable DAGs that AIMe provides for each
predicted spectrum, which include explicit structures for all fragments and provide a rationale for
their sequential origin from the parent structure (for DAGs of the spectra shown in Fig. 5c., see
Supplementary User Interface Guide).
Next, we generated arrays of potential candidates for each query via combinatorial assembly of
building blocks derived from the inferred fragment structures, e.g., 6 candidates in the case of
query#1, a putative putrescine derivative, and 18 structures in the case of query#2, putatively
assigned as a spermine derivative (Fig. 5e,f). For all proposed structures, MS2 spectra were
predicted at query-matched collision energies and then compared with the query spectra (see
Extended Data Figs. 5-7) to prioritize candidates for further validation (Fig. 5g). In case of
query#2, even the best-matching candidate spectra (cosine 0.79) lacked several key fragments
prominent in the experimental spectra, which led us to expand our search to consider a wider
range of candidates, including cyclized variants, for which AIMe predicted production of the
fragments that were missing in the spectra the initial 18 candidates (Extended Data Fig. 6-8).
We then synthesized reference samples for the best matching candidates for both queries (see
Supplementary Information). Retention times and MS2 spectra of the highest ranked (by
cosine) candidate for query#1 (Extended Data Fig. 5) and the cyclic candidate for query#2, a
highly unusual macrocyclic spermine derivative that was predicted to produce the key fragments
absent from the MS2 spectra of other high-ranking candidates, were identical to those of the
corresponding query metabolites, confirming their chemical identities (Extended Data Figs. 68).
Identification of the macrocyclic spermine and putrescine derivatives representing queries#1
and #2 enabled putative assignments for additional previously undescribed polyaminederivatives whose MS2 spectra appeared to be closely related (Fig. 5h and Supplementary
Fig. 2). These include metabolites enriched or exclusively present in SPF mice, which could be
directly microbiota-derived, as well as polyamines that are enriched in GF mice, e.g., because of
lack of microbial degradation or altered host metabolism, highlighting the multi-layered effects of
microbiota deletion on host metabolic networks. Search for the MS 2 spectra across the GNPS
database indicates that many of the identified microbiota-dependent metabolites, including the
macrocyclic spermine derivatives, are also present in samples of human origin (Extended Data
Fig. 9).
The structures of the identified macrocyclic polyamine derivatives are unlike any previously
identified from mouse or human, but are reminiscent of a family of macrocyclic alkaloids of plant
and microbial origin that exhibit diverse bioactivities 57. In the context of human biology,
polyamines are increasingly recognized to sit at the nexus of diet, microbiota, epithelial biology,
and immune signaling, and thus identification of new families of microbiota-dependent
polyamines may contribute to understanding the multifaceted physiological roles of the
microbiota. From a metabolomics perspective, our results show that combining search across


MS2KOSMOS with combinatorial generation of candidate structures followed by MS2 predictionguided ranking of candidates provides a powerful resource for structure elucidation, even in
cases of unusual or unexpected scaffolds, such as the macrocyclic spermine derivatives.

Fig. 5: AIMe-powered identification of gut-microbiota-dependent metabolites. a, Unidentified
microbiota dependent metabolites detected via comparative metabolomics of feces from germ-free (GF)
and specific pathogen-free (SPF) mice are mapped onto spectral neighborhoods in MS 2KOSMOS. b, A
subset of metabolites had close matches with MS 2KOSMOS spectra suggesting that they represent
known compounds or related isomers. c,d, Many other microbiota-dependent metabolites did not map to
isomers with highly similar MS2 spectra, indicating that they likely represent yet undescribed metabolites.
Shown are two examples, query #1 (m/z 385.2115) and query #2 (m/z 541.3394). For these unknowns,
analysis of the most similar MS2 spectra from MS2KOSMOS (c) suggested possible fragment structures
and connectivities (d). e, Combinatorial assembly of inferred fragments allowed proposing arrays of
potential candidate structures. Shown are a selection of most intuitive possibilities (6 for query#1 and 18



for query#2). For all proposed structures, MS2 spectra were predicted at query-matched collision energies
and then compared with the query spectra. Numbers adjacent to the proposed structures reflect
calculated cosine scores in positive ion mode (best matches highlighted in red). f, Experimental positiveion MS2 spectra for queries #1 and #2 and predicted MS2 spectra for the best-matching proposed
structures. Closer inspection of the predicted spectra for query#2 revealed the lack of key fragments in all
predicted candidates, prompting an expanded search. g, Validation of proposed structures via synthesis
and subsequent direct comparison of retention times and MS 2 spectra (see Extended Data Fig. 5-8). h,
Previously undescribed microbiota-dependent polyamine metabolites related to queries#1 and #2
identified via MS2 prediction-guided structure elucidation.

AIMe supports repository-scale annotation
To explore the potential of utilizing AIMe for spectral annotation at repository-scale, we
employed a large previously published MS 2 dataset derived from the GNPS repository42,58, a
critical community resource that enables researchers to host, share, organize and analyze MS2
data. Reflecting the typically very low annotation level of metabolomics datasets, the chemical
structures of the vast majority of the 521 million experimental MS2 spectra hosted at GNPS are
unknown. Previous efforts to increase annotation levels organized these MS 2 data into
8,543,020 spectral clusters, with each cluster representing a group of related spectra across
several source datasets (Fig 6a).
To determine the extent to which querying MS2KOSMOS could further increase annotation
levels, we filtered this dataset to eliminate multiply charged species and large molecules above
m/z 1000, resulting in a test set of 7,144,480 consensus spectra. We then used
MS2KOSMOSMapper to retrieve spectral neighborhoods for each of these consensus spectra in
MS2KOSMOS. For roughly a third (~2.69 million) of the queried experimental spectra we
obtained annotations supported by a cosine similarity above 0.7 to predicted spectra of known
compounds in PubChem, compared to 416,277 previous annotations at cosine 0.742. At stricter
cosine similarity above 0.8, querying MS2KOSMOS added approximately 1.27 million
annotations for the consensus spectra, representing a total of >26 million previously
unannotated spectra in GNPS. Restricting candidates to within 20 ppm or 0.01 Da of the query
precursor mass yielded 272,142 annotations enriched for likely isomers (Fig 6b). Detailed
procedures for linking GNPS cluster representatives to raw spectra and searching
MS2KOSMOS are provided in the Supplementary AI methods.
These results demonstrate that AIMe provides a scalable route to transforming the vast and
rapidly expanding space of publicly available but unannotated MS2 spectra into interpretable
outputs with meaningfully annotated DAGs available for each retrieved candidate, facilitating the
interpretation and contextualization of MS2 spectra at the scale of large metabolomics datasets.



Fig. 6: AIMe supports repository-scale annotation. a, GNPS derived network from a previous study42
consisting of 8,543,020 clusters, of which 7,144,480 were searched after filtering. b, AIMe retrieved
1,276,371 annotations, considering top-ranked candidates with a spectral similarity to the query of 0.8
and above. For similarity matches of 0.7 and above, 2,687,253 annotations, of which 379,856 were above
0.9 cosine similarity to the experimental spectra. Restricting MS2KOSMOS search space to candidates
within 20 ppm or 0.01 Da of the query precursor, a stricter criterion than used previously 42, yields subsets
of annotations representing likely isomers. c, Bioinformatic tools for sequence searching such as BLAST
inspired AIMe’s design for mapping of experimental MS2 spectra onto the PubChem-derived
MS2KOSMOS, providing chemical contextualization as a basis for structure elucidation. Analogous to
retrieving nucleotide or protein sequences based on homology, the MS2KOSMOSMapper ranks candidate
structures from MS2KOSMOS based on similarity of molecular formula-encoded spectral embeddings.



Discussion
The majority of small organic molecules detected across biology remain unannotated, primarily
because of their essentially infinite structural diversity, only a small fraction of which is covered
by experimental reference libraries. Consequently, metabolomic data interpretation and followup typically focus on known metabolites, whereas potentially important but unidentified
molecules are not pursued because elucidation of their structures would require specialist
expertise and often prohibitive manual effort.
AIMe extends MS2 spectral annotation beyond searches of experimental libraries toward
fragment-informed molecular neighborhood retrieval across most of known structure space as
well as user-specified sets of hypothetical structures. At the core of this framework lies
DeepMS2Reasoner, which bidirectionally couples symbolic chemical reasoning with structureinformed neural learning to model MS2 fragmentation. Learned probabilities guide the
construction of chemically plausible sequences of bond-breaking and excision events, while the
resulting fragmentation pathways provide spectral feedback that refines those probabilities. This
coupling, incorporating a rich set of fragmentation actions, advances spectral prediction
capabilities beyond those of other models (Fig. 3) and enables the joint prediction of spectra
and fragmentation DAGs without a predetermined fixed maximum depth, across collision
energies. Importantly, these outputs not only complement the sparse coverage of experimental
libraries but also provide putative mechanistic rationalizations for the fragmentation events
leading to every node in the fully annotated DAG.
Inspired by genomic and proteomic annotation workflows, in which novel genes or proteins are
functionally characterized by sequence homology searches, we envisioned that MS2 spectra
could be interpreted against a chemically meaningful space of shared fragments, analogous to
BLAST homology searches (Fig. 6c). Toward this goal, we predicted MS2 spectra for the
entirety of small organic molecules in PubChem, representing most of the known organic smallmolecule universe, and organized these predictions into MS2KOSMOS as an efficiently
searchable community resource. By indexing fragments through symbolic fragment-formula
representations MS2KOSMOS makes similarity searches across this vast spectral space
computationally feasible. MS2KOSMOSMapper uses this index to map any experimental MS2
spectrum onto MS2KOSMOS and retrieve molecular neighborhoods within seconds, with shared
putative fragment structures supporting candidate ranking and structural-neighborhood
discovery. An important distinction is that gene or protein sequence searches operate on
database entries represented using a linear, well-defined alphabet and can exploit exact or
near-exact k-mer matches, whereas the candidate search space for small molecules is
combinatorial and embedded in a vast, extremely high-dimensional chemical space. Thus, while
a BLAST match provides a deterministic entry point into local homology, an MS 2 match is
chemically informative but not definitive: an individual fragment may arise from different
fragmentation pathways and parent structures, occur at varying intensities, and correspond to
many chemically plausible substructures. Moreover, the same structure can produce different
spectra depending on the fragmentation conditions31,59–61.
AIMe addresses these challenges by combining high-fidelity MS2 spectrum prediction and
interpretable fragmentation pathways with rapid, fragment-informed molecular-neighborhood
mapping across MS2KOSMOS, shifting the objective from identifying a single best‑matching
candidate to mapping unknowns into structurally similar molecular neighborhoods within
MS2KOSMOS. We demonstrated the utility of this approach with the identification of previously


unreported microbiota‑dependent metabolites in mice. For each query metabolite, mapping onto
MS2KOSMOS revealed sets of previously described compounds that appeared structurally
related through matched fragments, enabling the proposal of sets of candidate structures (Fig.
5c,d). Predicting MS2 spectra for the proposed structures allowed to prioritize among the many
candidates for validation via chemical synthesis (Fig. 5f,g), which revealed previously
unreported families of polyamines, including highly unusual macrocyclic structures that
nonetheless represent some of the largest peaks in our mouse metabolomics datasets and are
also present in samples of human origin. This example demonstrates that even for metabolite
classes such as polyamines, which are generally considered well annotated62,63, chemical
characterization remains highly incomplete and that interactive use of AIMe to map unknowns,
develop structural hypotheses, and predict MS2 spectra of putative matches, can greatly
accelerate structure elucidation . The metabolite identification challenge further demands
approaches that reach beyond a single molecule, test set, or study and can complement
community efforts to improve current annotation rates. Application of AIMe to MS2 spectra
deposited at the GNPS repository enabled putative annotation of a substantial fraction of the
queried spectra, significantly increasing annotation levels at GNPS and demonstrating that
AIMe supports small-molecule contextualization at repository scale.
DeepMS2Reasoner and other spectrum-prediction models remain constrained by limited
chemical diversity and uneven molecular-weight representation in their training data47. Larger
molecules often fragment through more complex and diverse pathways, and their sparse
representation in training data likely contributes to the decline in performance observed with
increasing molecular weight across the evaluated models (Fig. 3c). More chemically diverse,
higher-quality, and better-curated training spectra should therefore improve prediction accuracy.
Evaluation also remains sensitive to the choice of spectral comparison metric (Supplementary
Tables 1-6), as existing metrics exhibit structure-dependent biases and emphasize different
spectral properties59,60,64,65. AIMe’s Formula Coordinate System partially mitigates this by
enabling efficient comparison of spectra in a shared fragment-formula space, but further gains
will likely require closer integration of fragmentation-aware similarity functions with retrieval
objectives.
Without additional orthogonal information, AIMe outputs correspond most closely to level 3
annotations under the Metabolomics Standards Initiative framework 66, providing a foundation for
validation, as demonstrated in the mouse microbiota-dependent structural elucidation.
Nonetheless, the interpretable framework for prioritizing candidates, organizing spectral
neighborhoods, and generating mechanistic hypotheses when direct matches are unavailable
provides valuable information beyond a confidence score, establishing AI-enabled ComputerAssisted Structural Elucidation 26 as a practical approach. Because AIMe provides explicit
fragment structures within a detailed fragmentation DAG, it could also serve as a testbed for
MS3 and MSn experiments. Conversely, including MS3 and MSn data in model training sets may
improve spectral prediction accuracy.
AIMe integrates specialized reasoning agents that combine symbolic, chemistry-aware
operators, and validation modules with neural learning to (i) predict MS2 spectra and
interpretable fragmentation pathways and (ii) map experimental spectra to contextualize
unknowns, prioritize candidate structures, and guide structure elucidation. Future versions of
AIMe could augment its specialized agents with language-model-based and multimodal
reasoning capabilities, enabling integration of orthogonal sources of evidence, including


chromatographic retention times, NMR spectra, biochemical knowledge bases, scientific
literature, and experimental metadata. More broadly, AIMe illustrates how neural learning,
symbolic reasoning, and explicit chemical domain knowledge can be integrated within a unified
framework to accelerate discovery across vast, sparsely explored scientific spaces, with a wide
range of applications in biology, medicine, and environmental sciences.



Methods
AIMe: a multi-agent framework, combining neural learning with symbolic reasoning and
search over chemical space.
AI Molecule Explorer (AIMe) is a multi-agent neuro-symbolic AI28 framework. AIMe couples
three goal-directed agents around a shared resource, MS 2KOSMOS: DeepMS2Reasoner, a
forward fragmentation agent that predicts MS2 spectra by combining neural learning with
symbolic and combinatorial reasoning over sequential fragmentation events in chemical space;
MS2KOSMOSGenerator, a generation-and-curation agent that builds and indexes
MS2KOSMOS by orchestrating DeepMS2Reasoner; and MS2KOSMOSMapper, an on-demand
query-mapping agent that searches MS2KOSMOS to contextualize unknown spectra.
A central design principle of AIMe is the separation of large-scale, amortized pre-computation
from on-demand, query-specific inference. Expensive neuro-symbolic reasoning over molecular
structure and fragmentation is performed once at scale, producing predicted spectra, fragment
annotations, fragmentation pathways, and an inverted index over fragment formulas. At query
time, MS2KOSMOSMapper encodes experimental spectra into MSeKOSMOS’ Formula
Coordinate System and uses this index to search MS 2KOSMOS efficiently. Initial candidate
rankings are then refined by targeted DeepMS2Reasoner predictions under the query-specific
experimental conditions and contextualized into interpretable structural neighborhoods.
In this setting, the forward problem is to predict the fragmentation pathway and resulting MS 2
spectrum for a molecule under a specified experimental configuration. AIMe approaches the
inverse problem through two tractable tasks: constructing MS 2KOSMOS as an efficiently
searchable space of predicted spectra, and retrieving and re-ranking candidates for an
experimental query. AIMe therefore couples forward neuro-symbolic fragmentation reasoning
with inverse, query-driven retrieval over MS2KOSMOS. Its output is not only a ranked candidate
list, but a fragment-resolved molecular neighborhood in which shared peaks can be traced to
predicted fragment formulas, structures and the fragmentation pathways that generate them.
Results are returned in seconds. Formal notation, problem definitions and complete agent
specifications are provided in Supplementary AI Methods.
Deep MS2 Reasoner: Joint fragmentation-pathway and spectrum generation. At the core of
AIMe is the Deep MS2 Reasoner (DeepMS2Reasoner), a structure-informed neuro-symbolic
generative model that reasons forward over an implicitly exponential space of bond
dissociations to construct fragmentation pathways and derive the corresponding MS 2 spectrum.
The spectrum is obtained by propagating probability mass across the pathway and reading out
an intensity from a learned halting probability at each fragment.
A molecule, whether the precursor or an intermediate product ion, is represented as a featureaugmented heavy-atom graph, with atoms as nodes and bonds as edges. Hydrogen atoms are
not represented as explicit graph nodes; instead, hydrogen counts, hydrogen shifts and chargerelated bookkeeping are encoded as atom-level features. Each fragmentation action
deterministically updates the molecular graph and its chemical state. DeepMS2Reasoner
considers three structural fragmentation operators: linear-bond cleavage, ring-bond cleavage
and excision. Linear-bond cleavage separates a fragment into two complementary pieces, with
the two possible charge assignments represented as distinct actions. Ring-bond cleavage
opens a ring without immediately detaching atoms and may therefore proceed through multiple
consecutive actions. Excision removes an internal substructure as a neutral loss and reconnects
the retained boundary atoms, allowing the model to represent product-ion bonds that were not


present in the precursor. Because both boundary atoms remain in the retained fragment, which
carries the charge, excision does not branch into two charge assignments. Charge localization
and hydrogen transfers are represented as part of the evolving fragment state, so subsequent
fragmentation decisions are conditioned on the specific state produced by earlier actions. Exact
action encodings, hydrogen-transfer states and operator-specific constraints are provided in the
Supplementary Information. Fragmentation is formulated as a Markov process 38 over molecular
graphs: each state is a chemically annotated fragment, and each transition is a fragmentation
action with a learned probability. DeepMS2Reasoner does not predict fragment intensities
directly. Instead, fragment intensities emerge from transition and halting probabilities through
probability-mass propagation, so that the model learns the fragmentation process rather than
regressing peak intensities conditioned on the precursor.
The Action Likelihood Estimator Advisor (ALEA), a structure-informed graph transformer36,
scores every enumerated fragmentation action, including halting, as a single probability
distribution conditioned on the current fragment state and experimental configuration. Scoring
halting alongside fragmentation actions lets the model balance continuation against termination
using the same information. DeepMS2Reasoner implements pathway construction and
generation as a coordinated, event-driven exploration over active fragment states using
deterministic symbolic chemical operators and feasibility checkers together with ALEA.
Fragmentation pathway generation proceeds by repeatedly expanding actions under their
accumulated probability mass, incrementally constructing a probabilistic fragmentation directed
acyclic graph (DAG). For a fragment (F), a non-halting action (a) is extended only when its
contribution to the overall spectrum exceeds a predefined threshold, 𝑝𝑖𝑛 (𝐹) × 𝑝( 𝑎 ∣ 𝐹, ℰ ) ≥ 𝜖
where 𝑝𝑖𝑛 (𝐹) is the accumulated probability of reaching (F) through all constructed pathways
and 𝑝( 𝑎 ∣ 𝐹, ℰ ) is ALEA’s action likelihood under experimental conditions ℰ . This mass-based
selection leaves low-probability branches unexpanded while permitting fragmentation cascades
without a predetermined maximum depth when supported by sufficient probability mass.
A ring-bond break can produce a transient ring-opening intermediate in which one or more
bonds have been broken but no atoms have yet been detached. During such intermediate
states, halting and excision are disabled, and ring opening is constrained to proceed through
actions that make progress toward separating the initially selected parts of the ring. These
actions are re-enabled once a fragmentation step detaches a piece and produces a product ion.
This prevents intensity from being assigned to a ring-opening state that has not yet formed a
fragment and ensures that ring opening proceeds as a coherent sequence. The exact chargecommitment, connectivity and action-enumeration rules are described in Supplementary
Information.
For each selected non-halting action, the child fragment is constructed deterministically and
subjected to hard symbolic chemical-feasibility constraints, including hydrogen-transfer
constraints. Valid actions are added as directed transitions. Canonical graph hashing over
fragment connectivity and chemical state merges previously encountered fragments, allowing
distinct pathways that reach the same state to share a single DAG node. When additional
probability mass later reaches an existing node, that fragment is reactivated and its outgoing
actions are reconsidered under the updated incoming mass. Actions that were previously below
the expansion threshold may therefore be extended later, so the DAG is refined as probability
mass accumulates rather than in a single pass. The complete queue-based construction and
reactivation procedure is given in Supplementary AI Methods, Algorithm 1.


An action that fails the feasibility checks is not added to the DAG, and its probability mass is not
redistributed to the surviving actions. Instead, it is retained as unexplained mass, making
probability placed on chemically invalid fragmentation visible to the training objective.
Together, these steps couple ALEA’s learned action selection, deterministic chemical operators,
hard chemical constraints, canonical state merging and probability-mass–based expansion,
allowing DeepMS2Reasoner to model chemically plausible fragmentation and predict spectra
within a unified reasoning framework while explicitly exploring only a small fraction of the
combinatorial pathway space and pruning highly unlikely regions.
Deep MS2 Reasoner Training. DeepMS2Reasoner is trained by optimizing ALEA’s parameters

using the same probabilistic fragmentation-pathway construction procedure employed during
inference, supplemented during training with sampling of residual fragmentation trajectories as
described below and in Supplementary Information. This creates a bidirectional coupling
between symbolic DAG construction and neural learning: ALEA assigns action and halting
probabilities that guide pathway expansion and determine path weights within the fragmentation
DAG, while the resulting DAG and sampled residual trajectories define the predicted spectrum,
fragment intensities, and spectral loss through which ALEA is updated. Within
DeepMS2Reasoner’s neuro-symbolic architecture, ALEA is the only learned neural-network
component. All other components, including action enumeration, chemical-feasibility checks,
fragment-graph edits, canonical state merging, and threshold-based expansion, are
implemented through deterministic symbolic operators and constraints. Neural learning
therefore shapes fragmentation exclusively through ALEA’s action and halting probabilities,
which guide DAG construction and are, in turn, learned from the resulting spectral error.
ALEA is implemented as a graph-based transformer (Graphormer36) that operates directly on
a feature-augmented molecular graph of the current fragment state. Node- and edge-level
features encode local chemical properties including atom identity, bond type, ring context,
hydrogen bookkeeping together with global experimental metadata including collision energy,
instrument, adduct. Learned structural bias terms derived from pairwise graph features are
incorporated into the self-attention mechanism67, enabling ALEA to reason over both local
chemical environments and longer-range structural dependencies within the fragment. Actionspecific prediction heads produce logits for linear-bond cleavage, ring opening, excision, and
halting. Complete feature definitions, architectural specifications, and decoder inputs are
provided in Supplementary AI Methods.
For each training example, consisting of a molecular structure, experimental configuration, and
observed MS2 spectrum, DeepMS2Reasoner executes the threshold-based fragmentationpathway construction procedure described above. Predicted fragment contributions are aligned
to retained experimental peaks within mass tolerance. Low-intensity experimental peaks
removed during preprocessing are aggregated into an additional other target bin. Predicted
fragments that do not match a retained experimental peak, together with probability assigned to
chemically invalid actions, are assigned to the same bin. Invalid actions are not inserted into the
fragmentation DAG, and their probability is not redistributed among valid actions.
Actions whose probability-mass contribution falls below the expansion threshold are not
included in the realized DAG. Although each omitted action carries little mass individually, their
combined residual probability can be non-negligible. During training, this residual mass is
accounted for by sampling additional fragmentation trajectories from the unexpanded action
distribution. Each trajectory is continued under ALEA's local action probabilities until halting or


an invalid action, and is weighted by its share of the residual probability mass. These sampled
trajectories are used only during training and do not alter the threshold-based inference
procedure. Exact probability contributions from the realized DAG and weighted contributions
from the sampled residual trajectories are aggregated into the aligned predicted spectrum,
which is normalized before loss computation.
The model is trained using a KL-divergence–based loss37 that measures agreement between
the normalized predicted and experimentally observed spectra. The loss includes additional
regularization terms that penalize the expected use of ring-opening and excision actions, softly
favoring simpler linear-bond explanations when multiple fragmentation mechanisms account for
the same observed peaks. The complete objective, regularization weights, spectral alignment
procedure, and residual-trajectory estimator are provided in Supplementary Information.
Conditioned on the realized fragmentation DAG and sampled residual trajectories, gradients
with respect to ALEA's local action probabilities could be obtained by automatic differentiation
through the complete probability-propagation computation. In our implementation, the initial
derivatives of the spectral and regularization losses with respect to the local log action
probabilities are instead computed analytically, which we found to be faster and more
numerically stable. These derivatives are supplied as upstream gradients, and automatic
differentiation then propagates them through ALEA's action softmax, action-specific prediction
heads, and graph-transformer encoder to its learnable parameters. The discrete pathway
topology, chemical-feasibility decisions, canonical state merging, threshold comparisons, and
sampled trajectory outcomes are treated as fixed during differentiation.
To stabilize optimization over the highly combinatorial fragmentation space, DeepMS2Reasoner
is trained using a curriculum strategy39 that gradually introduces higher-mass molecules.
Training begins with lower-mass compounds, where action spaces are smaller and
fragmentation pathways are shallower, allowing ALEA to learn transferable local fragmentation
preferences. As training progresses and the learned action probabilities become more selective,
larger and more complex molecules are introduced, enabling stable learning of deep, multi-step
fragmentation behavior. Stochastic augmentation of experimental metadata is additionally used
to improve robustness to instrument variability and metadata uncertainty.
Training and test data processing. We processed the NIST20 41 tandem mass-spectrometry
dataset by retaining only MS2 spectra for protonated ([M+H]+) and deprotonated ([M-H]-)
precursor ions, excluding compounds containing metals, and requiring each spectrum to have a
valid molecular structure whose formula and InChIKey connectivity matched the NIST20
annotation. Spectra were split by full InChIKey into training, validation, and held-out test sets
before peak processing, using an 80%, 10%, 10% split, respectively. Peaks were merged within
20 ppm mass tolerance and filtered to retain signals explainable by chemically feasible
molecular subformulas within 5 ppm; spectra with no explainable peaks or large unexplained
peaks were discarded. Molecular structures were canonicalized with RDKit 68 tautomer
enumeration. For final evaluation we removed held-out target molecules that were identical to
any training molecule under Morgan fingerprint 69,70 Tanimoto similarity48 of 1.0. CASMI and
MassSpecGym47 were used only as external test benchmarks. CASMI 46 spectra were
standardized and filtered to retain formula-supported peaks before scoring. MassSpecGym
[M+H]+ spectra were evaluated using the provided test spectra and annotations. For both
benchmarks, targets identical to NIST training molecules by Morgan-fingerprint Tanimoto
similarity of 1.0 were removed. For MassSpecGym, we additionally removed exact two24


dimensional matches and test molecules with a Maximum Common Edge Subgraph (MCES 71)
distance below 10 to any NIST training molecule, applying the benchmark’s original structuralseparation criterion relative to our NIST-trained model.
For inverse structure-identification evaluations, we followed the candidate-selection procedure
used by FraGNNet40. For each test spectrum, we identified candidate molecules whose
precursor m/z was within 10 ppm of the query neutral monoisotopic exact mass and selected
up to 49 candidates with the highest molecular-fingerprint Tanimoto similarity to the true
structure as decoys. Because selection is by precursor m/z rather than exact formula (following
FraGNNet), this set can include near-isobaric non-isomers. Together with the true molecule, this
yielded at most 50 candidates per query for the NIST, CASMI, and MassSpecGym inverse
evaluations. For CASMI, we additionally evaluated a broader PubChem30-isomer setting in
which candidates were restricted to the dataset-provided true molecular formula, but all
PubChem structures with that formula were included rather than limiting the set to 49 decoys;
this yielded almost 2.5 million candidate spectra in total.
MS2KOSMOSGenerator: constructing MS2KOSMOS, a Map of Known Organic SmallMolecule Space. MS2KOSMOS extends chemically grounded fragmentation modeling from
individual molecules to the known chemical space captured by PubChem.
MS2KOSMOSGenerator builds this resource by orchestrating DeepMS2Reasoner across the
PubChem-derived small-molecule space and organizing the resulting predicted MS 2 spectra and
fragmentation pathways into a unified, efficiently queryable representation, which will be made
publicly available. From predictions generated at four collision energies and two ionization
modes, MS2KOSMOSGenerator derives molecular-formula spectra, in which fragment
intensities are aggregated in discrete molecular-formula space rather than continuous, noisy
m/z space.
Each spectrum is represented as a sparse vector over a mode-specific vocabulary of fragment
and neutral-loss formulas defining the Formula Coordinate System. Equivalently, the collection
can be represented as a sparse spectra-by-formula matrix whose nonzero entries connect
predicted spectra to their fragment formulas with the corresponding intensities. Assigning each
peak to a formula coordinate once removes the need to repeat peak alignment for every
pairwise spectrum comparison.
MS2KOSMOSGenerator stores this sparse representation as an inverted index that maps each
fragment formula to the molecules whose predicted spectra contain it. A query therefore visits
only formula coordinates populated by the query and scores only molecules sharing at least one
such coordinate. Molecule pairs with no shared fragment formula have zero similarity and are
never explicitly compared, making similarity search across MS2KOSMOS computationally
feasible. Exact PubChem filtering, formula-vocabulary construction, spectrum transformation,
sparse storage, and index-construction procedures are described in Supplementary AI Methods.
MS2KOSMOSMapper: contextualization of small-molecule MS2 spectra in MS2KOSMOS.
MS2KOSMOSMapper performs on-demand inference over MS2KOSMOS to contextualize
experimental MS2 spectra through a coarse-to-fine workflow. Because predicted spectra in
MS2KOSMOS carry exact fragment formulas whereas experimental peaks do not,
MS2KOSMOSMapper first assigns a formula to each experimental peak. Candidate formulas
must fall within the specified mass tolerance and be consistent with the precursor formula, with
the count of each element no greater than that of the precursor. This places the query in the
same Formula Coordinate System as MS2KOSMOS while suppressing matches caused only by


coincident m/z values. Formula-enumeration, ambiguous-formula assignment, uncertainprecursor handling, and query-cleaning procedures are provided Supplementary AI Methods.
The resulting sparse query vector is searched against the inverted index to retrieve a coarse
neighborhood of candidate molecules that share fragment formulas with the query. When
several spectra of the same feature are available, for example at different collision energies,
their formula representations are combined for coarse retrieval; when only one spectrum is
available, it is searched against the nearest precomputed collision-energy condition. The exact
aggregation and normalization procedures are described in Supplementary AI Methods.
The coarse candidates are then re-ranked using fresh DeepMS2Reasoner predictions generated
on demand under the query's exact experimental conditions. Each available query spectrum is
compared with the corresponding condition-matched prediction using fragment-formulainformed spectral similarity, and the resulting scores are aggregated across experimental
conditions. MS2KOSMOSMapper returns a ranked candidate list, together with conditionmatched predicted spectra and fully annotated fragmentation DAGs, allowing shared peaks to
be inspected at the level of putative fragment formulas, structures, and pathways. Because
retrieval is based on shared fragment formulas rather than exact whole-molecule identity, the
returned neighborhood can remain informative when the query structure itself is absent from
PubChem. Complete coarse-retrieval, re-ranking, scoring, and interface procedures are
provided in Supplementary AI Methods.
AIMe annotation of GNPS repository. We used the data made available in Bittremieux et
al.42, consisting of 1,335 publicly available datasets derived from the GNPS repository. In this
previous study, a total of 520,823,130 MS2 spectra were processed and 168,193,526 nonsingleton spectra were grouped into 8,543,020 non-singleton spectra clusters, of which 454,091
were annotated by GNPS spectral-library searching using a precursor ion tolerance of 2.0 m/z, a
fragment ion tolerance of 0.5 m/z, a minimum cosine similarity of 0.7, and minimum six matched
peaks. From this reported dataset, we linked cluster representatives to the GNPS Living
Data42,58 raw spectra using exact raw-filenames and scan numbers. Consensus spectra were
retained when at least one exact match was available, and no contributing spectrum had an
explicit label of charge greater than one. A total of 168,193,526 non-singleton spectra were
used for AIMe search. We further filtered this dataset for precursors m/z<1000, excluding
199,960 spectra. Searches across MS2KOSMOS take into account ionization mode, and
therefore spectra were categorized as derived from positive ionization (6,321,796 spectra) or
negative ionization mode (818,578 spectra), leaving 4,106 spectra with unknown or conflicting
ionization labels. The search covered all 7,144,480 analyzed cohort spectra, with zero missing
spectra. Spectra with known ionization mode were evaluated against the corresponding
predicted ionization mode, whereas spectra with unknown ionization were evaluated against
both modes and the higher cosine similarity was retained. To obtain annotations representing
likely isomers, the MS2KOSMOS search space was restricted to a precursor-mass window of 20
ppm with a minimum absolute window of 0.01 Da. For both the unrestricted MS2KOSMOS
search and the precursor-restricted likely-isomer analysis, candidates retrieved across the four
MS2KOSMOS collision energies (20, 30, 50, and 80 NCE) were pooled, and the top 50
candidates per query were retained. Annotations were counted as unique consensus spectra at
cosine similarity thresholds of 0.7, 0.8, and 0.9, and previously annotated GNPS spectra were
excluded when reporting new AIMe annotations (see Supplementary AI Methods for more
details).


Mice. C57BL/6 (Jax, 000664) and Nr1h4-/- (Jax, 007214) mice were originally purchased from
The Jackson Laboratories and bred at Weill Cornell Medicine (WCM). Vnn1-/-mice60 were bred
at the Yale School of Medicine (gift of Dr. Phillipe Nasquet (CIML, France) and Dr. Ruslan
Medzhitov (Yale University, USA). GF C57BL/6J mice were bred and housed in flexible PVC
isolators (Park Bioservices) at WCM. Other mice were maintained under specific pathogen-free
condition. All mice used were between 6 and 12 weeks old, age- and sex-matched for each
experiment, maintained on a 12-h light–dark cycle, an average ambient temperature of 21 °C
and an average humidity of 48%, and provided food and water ad libitum. All protocols were
approved by the Weill Cornell Medicine Institutional Animal Care and Use Committees (IACUC),
and all mice were used in accordance with governmental and institutional guidelines for animal
welfare.
Metabolite extraction from mouse feces. 600 µL of methanol were added to 30 mg of feces in
1.7 mL Eppendorf tubes. The tubes were sonicated for 1 min, followed by another 10 min of
vigorous stirring. Extracts were pelleted at 5,000 g for 5 min, and supernatants were transferred
to 2 mL HPLC vials. Remaining pellets were further extracted with another 10 min of vigorous
stirring in 600 µL ethanol. Extracts were pelleted at 5, 000 g for 5 min, and the combined
supernatants were then dried in a SpeedVac (ThermoFisher Scientific) vacuum concentrator.
Samples were then resuspended in 100 µL of methanol and pelleted at 5,000 g for 5 min, and
the clarified extracts were transferred to fresh HPLC vials and stored at −20 °C until analysis.
MS methods and equipment overview. High-resolution LC-MS was performed on a
ThermoFischer Vanquish UHPLC system coupled with a Q-Exactive HF hybrid quadrupoleorbitrap high-resolution mass spectrometer equipped with a HESI ion source. Metabolites were
separated using acetonitrile containing 0.1% formic acid (organic phase) and 0.1% formic acid
in water (aqueous phase) as solvents on a ThermoFisher Hypersil GOLD C18 column (150 mm
× 2.1 mm, particle size 1.8 µm). The gradient started at 1% organic for 3 min after injection and
increased linearly to 100% organic over 20 min, then 100% organic for 5 min, and down to 1%
organic for 3 min at a flow rate of 0.5 mL/min. Mass spectrometer parameters: spray voltage 3.5
kV, capillary temperature 380 °C, probe heater temperature 400 °C; 60 sheath flow rate, 20
auxiliary flow rate, and one spare gas; S-lens RF level 50, resolution 240,000, AGC target 3 ×
106. The instrument was calibrated weekly with positive and negative ion calibration solutions
(ThermoFisher). Each sample was analyzed in negative and positive ionization modes using a
m/z range of 100 to 1000.
Feature detection and characterization. LC-MS RAW files for all mouse fecal samples were
converted to mzXML format (centroid mode) using MSconvert (ProteoWizard version 3.0.18250994311be0), followed by analysis using the XCMS analysis feature in Metaboseek version 0.9.7
(metaboseek.com)72 based on the centWave XCMS algorithm 73,74 to extract features. Peak
detection values were set as: 4 ppm, 3 to 20 peakwidth, 3 snthresh, 3 and 100 prefilter, FALSE
fitgauss, 1 integrate, TRUE firstBaselineCheck, 0 noise, wMean mzCenterFun, -0.005 mzdiff.
XCMS feature grouping values were set as: 0.2 minfrac, 2 bw, 0.002 mzwid, 500 max, 1
minsamp, FALSE usegroup. Metaboseek peak filling values set as: 5 ppm 5 rtw, TRUE rtrange.
Resulting tables of all detected features were then processed with the Metaboseek data
explorer. To remove background derived features, we first applied filters that only retained
entries with a retention time window of 1 to 20 min, and then applied maximum intensity (at least
one repeat > 10,000), and Peak Quality (>0.98) thresholds, as calculated by Metaboseek 72. To
select differential features, we applied a filter retaining entries with peak area ratios more than


4-fold reduced or 4-fold increased in GF mice compared to SPF mice, as calculated by
Metaboseek. We manually curated the resulting list to remove false positive entries, i.e.,
features that upon manual inspection of raw data were not differential. For verified differential
features, we examined elution profiles, isotope patterns, and MS 1 spectra to find molecular ions
and remove adducts, fragments, and isotope peaks. Remaining masses were put on the
inclusion list for MS2 (ddMS2) characterization. To acquire MS2 spectra, we ran a top-10 data
dependent MS2 method on the Thermo Q-exactive-HF mass spectrometer with MS1 resolution
60,000, AGC target 1 × 106, maximum IT (injection time) 50 ms, MS2 resolution 45,000, AGC
target 5 × 105, maximum IT 80 ms, isolation window 1.0 m/z, NCE (normalized collision energy)
20, 35, 50 and 80 for positive and negative ionization mode, dynamic exclusion 3 s.



Data availability
Source data for Figs. 1-3,5 and Extended Data Figs. 4-8 are provided with this paper. MS data
for all mouse metabolome samples analyzed in this study are available at the GNPS website
(massive.ucsd.edu) under MassIVE ID number MSV000102710.

Code availability
During review, AIMe is accessible at https://www.cs.cornell.edu/gomes/udiscoverit/kosmos/
Upon acceptance of the manuscript, AIMe will be accessible as a community resource
https://www.cs.cornell.edu/gomes/udiscoverit/kosmos/search.html.
The source code will be made publicly available at https://github.com/gomes-lab/aime and will
also be archived in a public long-term repository.

Acknowledgements
We thank all members of the Gomes and Schroeder laboratories for discussion and critical
reading of the manuscript, Christian Belardi, Yuanqi Du, and Alexandros Polyzois for assistance
with literature searches and helpful discussions and Daniel N. Salter for assistance with
chemical syntheses. The figure schematics were created using Adobe Illustrator 2026 30.2.1.
All chemical structures were created with ChemDraw 25.5.0. This work was partly supported by
an AI2050 Senior Fellowship (to C.P.G.), the use of a Schmidt Sciences high-performance
computing cluster, whose GPU resources partly supported the large-scale computations
presented in this work (to C.P.G.), and an Eric and Wendy Schmidt AI in Science Postdoctoral
Fellowship (to T.J.S.), Schmidt Sciences programs; the National Institute of Food and
Agriculture (USDA/NIFA; 2023-67021-39829, to C.P.G); the Air Force Office of Scientific
Research (AFOSR; FA9550-23-1-0322, to C.P.G.); the NIH (R35 GM131877 to F.C.S). D.A.
and F.C.S. were supported by a grant from the Biocodex Microbiota Foundation. C.N.P. was
supported by a Brain and Behavior Research Foundation (NARSAD) Young Investigator Award,
NIMH K08MH130773. M.A.F. was supported by an NIH Predoctoral Training Grant
(T32GM138826).

Author contributions
C.P.G. and F.C.S. conceived and supervised the study. U.U.A., D.C. D.F., A.M.F. designed and
implemented AIMe under the guidance of C.P.G. and F.C.S., G.J.G. developed a metabolomics
framework compatible with AI-based analyses and G.J.G. T.J.S., T.H.W. and M.A.F carried out
the metabolomics, and analyzed and curated newly acquired MS 2 data under the guidance of
F.C.S. U.U.A., R.A.B., and G.J.G designed and developed the user interface under the
guidance of C.P.G. and F.C.S. H.W. conducted chemical syntheses. C.N.P. and D.A.
generated GF and SPF mouse samples and contributed to design of the comparative


metabolomics study. U.U.A., G.J.G., T.J.S., F.C.S. and C.P.G. wrote the manuscript with input
from all co-authors.

Competing interests
F.C.S. is a cofounder of Ascribe Bioscience and Holoclara Inc., and a member of the scientific
advisory board of Hexagon Bio. D.A. has contributed to scientific advisory boards at Pfizer,
Takeda, Nemagene and the Kenneth Rainin Foundation. The other authors declare no
competing interests.

Additional information
Correspondence and requests for materials should be addressed to Carla Gomes
(gomes@cs.cornell.edu) or Frank Schroeder (schroeder@cornell.edu).



Extended Data Figures

Extended Data Figure 1: Additional metrics for AIMe performance on the NIST test set. a, Entropy
similarity for spectra predicted by all evaluated models compared with experimental spectra. The average
cosine was calculated per bin of 200 m/z. Grey bars correspond to the normalized number of spectra per
bin for both training and testing datasets. b, For each experimental spectrum we ranked which model
predicted the most similar spectra. AIMe achieved the highest ranked prediction for more than 50% of the
NIST test set. Different colors in the stacked bars represent percentages of predicted spectra from a
specific model that, when compared with the experimental data by cosine, are most similar, second-most
similar etc. among the six evaluated models. c, Cosine similarity profile of all tested models, representing
the number of spectra above or equal to any given cosine threshold. d, NIST test set retrieval using
cosine similarity. The top 50 candidates from PubChem, ranked by Tanimoto similarity, were predicted for
each model and compared against the corresponding experimental spectrum in the NIST test set,
generating top-k retrieval of the correct matching structure.



Extended Data Figure 2: Additional metrics for AIMe performance on the CASMI data set. a, Cosine
similarity for spectra predicted by all evaluated models compared with experimental spectra. The average
cosine was calculated per bin of 200 m/z. Grey bars correspond to the normalized number of spectra per
bin in the testing dataset. b, For each experimental spectrum we ranked which model predicted the most
similar spectra. AIMe achieved the highest ranked prediction for 40% of the spectra in the CASMI test set.
Different colors in the stacked bars represent percentages of predicted spectra from a specific model that,
when compared with the experimental data by cosine, are most similar, second-most similar etc. among
the six evaluated models. c, Cosine similarity profile of all tested models, representing the number of
spectra above or equal to any given cosine threshold. d, CASMI data set retrieval using entropy. The top
50 candidates from PubChem, ranked by Tanimoto similarity, were predicted for each model and
compared against the corresponding experimental spectrum in the CASMI data set, generating top-k
retrieval of the correct matching structure.



Extended Data Figure 3: Additional metrics for AIMe performance on the MSG data set. a, Cosine
similarity for spectra predicted by all evaluated models compared with experimental spectra. The average
cosine was calculated per bin of 200 m/z. Grey bars correspond to the normalized number of spectra per
bin in the testing dataset. b, For each experimental spectrum we ranked which model predicted the most
similar spectra. AIMe achieved the highest ranked prediction for near 50% of the MSG test set. Different
colors in the stacked bars represent percentages of predicted spectra from a specific model that, when
compared with the experimental data by cosine, are most similar, second-most similar etc. among the six
evaluated models. c, Cosine similarity profile of all tested models, representing the number of spectra
above or equal to any given cosine threshold. d, MSG data set retrieval using cosine. The top 50
candidates from PubChem, ranked by Tanimoto similarity, were predicted for each model and compared
against the corresponding experimental spectrum in the MSG data set, generating top-k retrieval of the
correct matching structure.



Extended Data Figure 4: Additional examples of AIMe-predicted MS2 spectra with a collision
energy matched to each experimental spectrum. The cosine similarity was calculated for each
predicted/experimental pair. a, Arachidoyl-CoA, [M-H]-, NCE 35%, cosine similarity 0.96. b, Ferulamide,
[M+H]+, NCE 65%, cosine similarity 0.91. c, Arg-Gln, [M-H]-, NCE 45%, cosine similarity 0.93. d, 4,7Dimethyl-3(4'-methoxyphenyl)coumarin, [M+H]+, NCE 60%, cosine similarity 0.92. e, Naringenin 6-Cglucoside 4′-O-apiofuranoside, [M-H]-, NCE 35%, cosine similarity 0.92. f, N-(2,3,7-trimethyl-5-oxo-5Hthiazolo[3,2-a]pyrimidin-6-yl)tetrahydrofuran-2-carboxamide, [M+H]+, NCE 30%, cosine similarity 0.92. g,
Leukotriene B3, [M-H]-, NCE 40%, cosine similarity 0.94. h, 2-(5-carboxypentanoylamino)benzoic acid,
[M+H]+, NCE 45%, cosine similarity 0.89.



Extended Data Figure 5: Structural validation of query#1 proposed structure. a, Building blocks
derived from MS 2 KOSMOS retrieved candidates allowed to propose a combinatorial space of possible
structures. Each structure was predicted and compared against the experimental spectra, with the R 2 (C)
positional isomer on both terminal ends of the putrescine scaffold producing the highest cosine similarity
score. b, The elution profile for the synthetic standard of the highest-ranking candidate matched exactly to
the mouse metabolome extract. c, MS2 Mirror plots of the synthetic standard, predicted and SPF mouse
metabolome extract, further illustrating AIMe structural annotations for each matching fragment. d, An
additional isomer at 8.82 min lies between the R2 (C) and R3 (D) isomers of the synthetic standards,
suggesting a different conformation on the terminal building blocks. Comparing this experimental MS 2
spectrum against the predicted candidates and the elution profiles suggests C and D arrangement as the
most likely structure.



Extended Data Figure 6: Predictions for candidates identified for query#2. a, Comparison of
experimental MS2 spectrum of m/z 541.33854 (C30H45N4O5+) and predicted spectra for the best-matching
candidate shown in Figure 5 (“linear” isomer, merged cosine 0.86). Despite otherwise excellent fit,
fragments at m/z 100.0757 and 151.0754 (highlighted in red) are absent in the prediction for this linear
isomer (and any other predicted linear candidate). This mismatch led to expanding our search to consider
additional variants for moiety A (i.e., isomers of 3,4-dimethoxycinnamoyl) as well as other connection



variants. Within this search space, only the shown cyclic candidate was predicted to generate m/z
100.0757 and 151.0754. A parallel search for other microbiota-dependent compounds in our data set
whose MS2 spectra showed prominent fragments at m/z 100.0757 and 151.0754 revealed several
putatively related metabolites (see Supplementary Fig. 3), including a metabolite represented by m/z
393.28523 (C21H37N4O3+). b, Comparison of experimental MS2 spectrum of m/z 393.28523 (C 21H37N4O3+)
and predicted spectra for cyclic and linear candidates (measured at and predicted for 35 eV). As in a, key
fragments m/z 100.0757 and 151.0754 appear only in the prediction for the cyclic candidate.



Extended Data Figure 7: Comparison of the MS2 spectra and retention times of synthetic samples
obtained for the linear and cyclic candidates for m/z 393.28523 (C21H37N4O3+). a, Similar to the
corresponding predicted spectrum (Extended Data Fig. 6), the MS2 spectrum of the linear isomer (top)
lacks key fragments (highlighted in red) present in the MS 2 spectra of the cyclic isomer (middle), which
matches the MS2 spectrum (bottom) of the natural compound. b, HPLC (using a HILIC column) retention
times of synthetic linear (top) and cyclic isomers differ greatly. c, Retention times of the natural compound
(top) and the synthetic sample of the cyclic isomer (bottom) match.



Extended Data Figure 8: Comparison of the MS2 spectra of synthetic samples obtained for the linear and
cyclic candidates for m/z 541.33854 (C30H45N4O5+). Similar to the corresponding predicted spectrum
(Extended Data Fig. 6), the experimental MS2 spectrum of the linear isomer (top) lacks key fragments
(highlighted in red) present in the experimental MS 2 spectra of a cyclic isomer (middle), which matches
the MS2 spectrum (bottom) of the natural compound.



Extended Data Figure 9. Detection of query#2 (N,N'-(butane-1,4-diyl)bis(3-(3-hydroxyphenyl)
propanamide)) in human fecal metabolomics data (MSV000082629). a, Mirror plot comparing the MS2
spectrum of query#2 detected in mouse feces with a spectrum acquired from human feces. The mouse
and human spectra were acquired at normalized collision energies (NCE) of 35 and 30, respectively, and
had a cosine similarity of 0.93. b, Blank-subtracted peak areas of the feature corresponding to query#2
across 99 human fecal samples from the publicly available MassIVE dataset MSV000082629. Each bar
represents an individual human fecal sample. The feature corresponding to query#2 was detected in 57
out of 99 human fecal samples using a peak area threshold of 3E 5.




## Supplementary Information (media-1.pdf): tables and figure captions

```text
Supplementary Tables


Supplementary Table 1. AIMe forward prediction performance for the NIST test set. Reported
similarity of the predicted to the experimental spectra, calculated for both positive and negative
ionization modes and averaged using cosine and entropy.
                         Cosine similarity                           Entropy similarity
   Model           Average     ESI+              ESI-      Average         ESI+         ESI -
   AIMe             0.83       0.84              0.81       0.73           0.74         0.72
 ICEBERG            0.74       0.75              0.73       0.67           0.67         0.66
 FraGNNet           0.73       0.74              0.72       0.55           0.56         0.53
MassFormer          0.70       0.71              0.69       0.64           0.64         0.62
  Graff-MS          0.67       0.68              0.66       0.60           0.60         0.58
    GNN             0.61       0.62              0.59       0.53           0.54         0.52

Supplementary Table 2. AIMe forward prediction performance for CASMI. Reported similarity of the
predicted to the experimental spectra, calculated for both positive and negative ionization modes and
averaged using cosine and entropy.
                          Cosine similarity                         Entropy similarity
   Model           Average      ESI+         ESI-         Average        ESI+          ESI -
   AIMe             0.66        0.67        0.637          0.56          0.58          0.52
 ICEBERG            0.59        0.63        0.546          0.56          0.59          0.51
MassFormer          0.56        0.60        0.513          0.54          0.59          0.48
 FraGNNet           0.56       0.566        0.546          0.42          0.44          0.39
  Graff-MS          0.54        0.57        0.481          0.52          0.56          0.46
    GNN             0.49        0.53        0.435          0.48          0.53          0.42


Supplementary Table 3. AIMe forward prediction performance on the MassSpecGym dataset.
Reported cosine and entropy similarity metrics of the predicted to the experimental spectra,
calculated for positive ionization mode and averaged. The MassSpecGym data set does not contain
spectra acquired in negative ionization mode.
                             Cosine similarity                          Entropy similarity
    Model            Average       ESI+            ESI-         Average        ESI+          ESI -
    AIMe              0.594       0.594             -/-          0.506        0.506           -/-
  ICEBERG             0.515       0.515             -/-          0.462        0.462           -/-
  FraGNNet            0.514       0.514             -/-          0.311        0.311           -/-
 MassFormer           0.383       0.383             -/-          0.331        0.331           -/-
   Graff-MS           0.363       0.363             -/-          0.309        0.309           -/-
     GNN              0.305       0.305             -/-          0.265        0.265           -/-




Supplementary Table 4. AIMe retrieval performance on the NIST test set using cosine and entropy.
For every compound in the test set, the 50 most similar isomers in PubChem, measured by Tanimoto
similarity to the query structure, were predicted. Results represent the percentage of the test set for
which the correct predicted spectra were among the top 1 to 50. Spectra retrieval was performed
using two methods: single-spectrum, where each individual spectrum was paired and their similarity
was compared, and multi-spectra, where spectra for different collision energies of the same
compound were compared and the results were aggregated to provide a final Top-k rank.
                               NIST test set retrieval - top-k (%)
                                   Single spectrum                         Multi-spectra
Metric         Model
                              k-1     k-5      k-10      k-50    k-1        k-5    k-10       k-50
Cosine         AIMe          34.63    74.83     87.43     100    42.140    81.40     91.05     100
Cosine       FraGNNet        27.29    67.12     82.10     100     36.13    76.44     88.18     100
Cosine       ICEBERG         20.66    57.51     75.27     100     27.27    66.45     81.28     100
Cosine      MassFormer       17.05    50.02     68.43     100     22.64    58.78     75.7      100
Cosine        Graff-MS       14.79    45.69     63.56     100     19.35    52.76     70.33     100
Cosine          GNN           9.35    35.44     53.74     100     11.94    41.40     60.88     100
Entropy        AIMe          36.07    77.91     89.54     100     42.81    82.36     91.89     100
Entropy      FraGNNet        30.78    70.76     85.34     100     36.70    76.32     89.00     100
Entropy      ICEBERG         24.74    64.83     81.31     100     30.35    70.89     85.40     100
Entropy     MassFormer       20.35    56.52     74.92     100     24.58    63.39     79.99     100
Entropy       Graff-MS       16.68    50.68     69.19     100     20.65    57.49     75.23     100
Entropy         GNN          11.27    39.21     59.33     100     14.97    45.49     64.95     100




Supplementary Table 5. AIMe retrieval performance on the CASMI data set using a) single spectrum
retrieval and b) multi-spectra retrieval. For each compound in the test set, retrieval is reported for the
50 most similar structures in PubChem to the query structure, and is also calculated across all
isomers found in PubChem. Results represent the percentage of the CASMI set for which the correct
predicted spectra were among the top 1 to 50 using both entropy and cosine metrics.

         a)                                      Single spectrum retrieval (%)
                               Top-1              Top-5                Top-10                   Top-50
Metric        Model       All         50        All            50        All        50                   50
                                                                                           All CASMI
                        CASMI     PubChem     CASMI        PubChem     CASMI    PubChem              PubChem
                                                                                            isomers
                       isomers     isomers   isomers        isomers   isomers    isomers              isomers
Cosine    AIMe    29.32           35.46      50.14         68.39      58.49     81.94      73.15       100
Cosine ICEBERG 13.01              18.33      30.00         52.72      39.73     69.32      60.82       100
Cosine MassFormer 10.55           13.15      24.11         44.75      31.78     64.28      55.62       100
Cosine FraGNNet 22.88             30.41      43.29         61.75      52.74     76.10      68.49       100
Cosine  Graff-MS   8.90           11.16      20.96         38.51      29.18     56.71      51.51       100
Cosine    GNN      8.08            7.57      17.53         28.29      23.15     46.61      43.42       100
Entropy    AIMe        32.60      36.52      52.60         72.24      60.82     84.86      77.81       100
Entropy FraGNNet       21.51      27.09      39.73         60.56      49.18     76.36      66.16       100
Entropy ICEBERG        15.89      21.91      35.62         55.11      45.75     70.65      65.34       100
Entropy MassFormer     14.38      18.33      30.41         50.60      39.73     68.13      62.05       100
Entropy Graff-MS       10.68      13.81      24.93         41.04      34.66     61.89      56.16       100
Entropy    GNN          6.58       7.04      17.12         29.08      25.34     49.54      46.58       100
b)                                                   Multi-spectra retrieval (%)
                               Top-1                 Top-5                Top-10                   Top-50
Metric        Model        All        50        All            50                   50         All        50
                                                                      All CASMI
                         CASMI    PubChem     CASMI        PubChem              PubChem      CASMI    PubChem
                                                                       isomers
                        isomers    isomers   isomers        isomers              isomers    isomers    isomers
Cosine     AIMe          33.20     38.82     54.66          70.20       61.13     84.31      74.49       100
Cosine   ICEBERG        13.77      20.00     31.98          56.08       42.11     71.37      65.18       100
Cosine MassFormer        12.55     12.94     27.13          49.02       35.22     68.24      58.70       100
Cosine   FraGNNet        27.13     36.08     46.15          66.27       57.09     78.43      73.28       100
Cosine    Graff-MS       10.93     13.73     23.48          40.39       32.39     58.04      54.66       100
Cosine      GNN           7.69      8.24     18.62          31.76       23.48     47.45      46.96       100
Entropy    AIMe          35.63     39.61     57.09          76.47       64.37     87.06      79.76       100
Entropy  FraGNNet        21.46     29.41     43.32          63.53       53.04     78.82      70.85       100
Entropy  ICEBERG         19.43     27.84     39.27          60.00       51.82     72.16      69.64       100
Entropy MassFormer       15.79     20.00     33.20          52.16       42.11     71.76      63.56       100
Entropy   Graff-MS       12.55     14.51     27.94          44.71       35.63     61.96      58.70       100
Entropy     GNN           9.31      8.24     18.62          28.63       27.53     49.80      48.58       100




Supplementary Table 6. AIMe retrieval performance on the MassSpecGym data set using a) single
spectrum retrieval and b) multi-spectra retrieval. For each compound in the test set, retrieval is
calculated across all isomers in PubChem and across the 250 structures with the smallest Maximum
Common Edge Subgraph distance to the query structure. Results represent the percentage of the
CASMI set for which the correct predicted spectra were among the top 1 to 50 using both entropy and
cosine metrics for comparing spectra.



a)                                                Single spectrum match (%)
                             Top-1               Top-5            Top-10                     Top-50
 Metric      Model      All MSG    MCES     All MSG       MCES     All MSG   MCES     All MSG
                                                                                                MCES filter
                        isomers    filter   isomers       filter   isomers   filter   isomers

 Cosine      AIMe        36.84     40.58     79.32    83.62     90.73    93.64         100            100
 Cosine    FraGNNet      36.57     38.70     78.75    81.54     89.89    92.04         100            100
 Cosine    ICEBERG       25.30     28.74     65.27    69.33     82.19    85.24         100            100
 Cosine   MassFormer      8.67      8.45     35.47    33.29     57.25    55.68         100            100
 Cosine     Graff-MS      7.59      7.48     30.62    30.43     50.41    50.06         100            100
 Cosine       GNN         4.96      4.68     22.22    21.95     40.48    39.61         100            100
Entropy      AIMe        43.02     47.44     83.38    87.56     92.84    95.43         100            100
Entropy    FraGNNet      39.51     42.98     80.28    83.57     91.32    93.47         100            100
Entropy    ICEBERG       32.26     36.10     73.14    77.60     87.15    90.68         100            100
Entropy   MassFormer     10.58     10.68     39.54    37.96     60.52    58.81         100            100
Entropy     Graff-MS      9.02      9.24     34.07    33.29     53.91    52.82         100            100
Entropy       GNN         6.02      6.30     25.67    25.38     43.23    42.77         100            100
b)                                                 Multi-spectra match (%)
                             Top-1               Top-5              Top-10                   Top-50
Metric       Model       All MSG   MCES     All MSG       MCES     All MSG   MCES     All MSG     MCES
                         isomers   filter   isomers       filter   isomers   filter   isomers     filter
Cosine       AIMe        47.87     49.08    89.29         90.35     96.29    96.48      100           100
Cosine     FraGNNet      46.47     46.64    89.24         89.75     96.85    97.13      100           100
Cosine     ICEBERG       34.93     36.61    78.94         80.21     91.51    91.97      100           100
Cosine    MassFormer     12.52     11.61    43.41         41.21     64.94    63.39      100           100
Cosine      Graff-MS     10.16      9.00    37.29         35.74     58.53    56.78      100           100
Cosine        GNN         6.45      6.02    26.72         26.14     46.99    46.04      100           100
Entropy      AIMe        54.73     56.51    92.39         93.06     97.22    97.29      100           100
Entropy    FraGNNet      50.42     51.25    90.07         90.56     97.26    97.51      100           100
Entropy    ICEBERG       43.27     44.69    85.34         86.71     94.85    95.39      100           100
Entropy   MassFormer     14.61     13.94    48.47         47.02     68.88    67.25      100           100
Entropy     Graff-MS     12.29     11.33    42.35         40.84     62.48    60.57      100           100
Entropy       GNN         7.93      7.65    31.45         31.02     50.74    49.84      100           100


Supplementary Table 7: MS data for the 111 most abundant unidentified microbiota-
dependent metabolites. This table is provided as a separate file.


Supplementary Table 8: Additional information for the numbered structures in the main
document figures detailing SMILES strings, monoisotopic mass, molecular formula,
ionization mode, collision energy and experimental spectra source. This table is provided as
a separate file.




Supplementary Figures




Supplementary Figure 1. AIMe-predicted spectra for metabolites represented in Fig. 5b
that had close matches with MS2KOSMOS spectra, suggesting that they represent known
compounds or closely related isomers. Structure numbers shown in bold. Further details for
each structure can be found in Supplementary Table 8.



Supplementary Figure 2. AIMe predicted MS2 spectra for additional previously undescribed
polyamine derivatives listed in Fig. 5h, compared against the experimental spectra. Structure
numbers are represented in bold. Further details of each structure can be found in
Supplementary Table 8.



Supplementary Figure 3. MS2 spectra and putative structures of metabolites related to the
newly identified cyclic polyamide metabolite shown in Fig.5 c, Query#2. a-d, spectra
collected at NCE: 20, 35, 50 and 80 in positive mode ionization.




```

## Supplementary User Interface Guide (media-2.pdf)

```text
Table of Contents
Supplementary User Interface Guide
      Search Page Guide                  4
      Visualizer Guide                   10
Supplementary User Interface Guide
AIMe user interface step-by-step guide detailing each field, inputs and outputs.
There are two main use-case scenarios:
      1- From the Home page, you can select the “Search” icon that redirects to a page
         where you can:
            a. upload a .mgf file for a single compound (multiple spectra for different collision
                 energies are allowed)
            b. manually input a peak list and respective parameters.
      2- Select the “Visualize” button. This allows for .json files previously downloaded from
         AIMe UI to be loaded, bypassing the search page.
- Home: https://www.cs.cornell.edu/gomes/udiscoverit/kosmos/
- Search: https://www.cs.cornell.edu/gomes/udiscoverit/kosmos/search.html
- Visualize: https://www.cs.cornell.edu/gomes/udiscoverit/kosmos/visualize.html
For a list of .json files available, see the “Source data” section.
Quick “Search page” overview:
  Step      Description                                             Additional information
  1         Fill in the experiment metadata manually or upload an   Precursor m/z or molecular formula are mandatory
            MGF/MSP/TXT file                                        inputs and are automatically populated if imported
                                                                    from a file. The Experiment name and InChiKey are
                                                                    optional inputs.
  2         Enter one or more MS2 spectra, including peak list,     The search request requires ionization mode (M+H
            instrument, ionization mode and collision energy.       and M-H only), suitable for any orbitrap/High
                                                                    resolution MS instrument and collision energy
  3         Optional setting:                                       The tool predicts spectra only for the supplied
            “User-defined candidates”.                              candidate molecules, rather than running a search
            Enter one SMILES string per line. No adduct             over PubChem-predicted spectra.
            modification or ionization unless the compound is       The button at the end will change to “Validate
            constitutively charged                                  candidates”
  4         Select search settings:                                 The 6 parameters at the end of this section define
                •    “Isomer/Identity search” or “Full search”      criteria to clean up and process spectra. In addition,
                •    “Precomputed” or “Predict spectra”             a check of every peak is made to assess consistency
                •    Top K                                          with the precursor molecular formula.
  5         Click “Predict spectra”                                 An initial candidate list is displayed with links to
                                                                    PubChem entries.
  6         Click “Open Visualizer”                                 The search results can also be downloaded as a
                                                                    .json file
Search Page: Auto-Fill and Metadata
 #    Field                 Description                          Use/info
 1    Auto-Fill from File   File picker for .MGF, .MSP, and      Use this when a supported spectrum file is
      (optional)            .TXT spectrum files.                 available. The page can populate precursor
                                                                 m/z and collision energy from compatible files.
                                                                 Files can be downloaded from Mass Bank of
                                                                 North America, GNPS etc
 2    Experiment Name       Human-readable name for the          --
      (optional)            query.
 3    Precursor m/z         Observed precursor ion mass-to-      --
                            charge ratio.
 4    Precursor Formula     Molecular formula consistent with    Enter the molecular formula for the precursor
                            precursor m/z                        ion, not the neutral molecule. The placeholder
                                                                 reminds you that [M+H]+ adds H.
 5    Auto-fill             Already predefined fields that get   Click on the drop-down menu and select one
                            automatically populated              of the examples
Search Page: Spectra input and Candidate Validation
 #    Field              Description                        Use/info
 6    Add Spectrum       Adds another spectrum block        --
                         for cases where multiple
                         collision energies are available
 7    Instrument         Instrument selection is the        The current version does not support instrument-specific
                         default Orbitrap defined by the    parameters. However, in the future, this may extend to
                         training data.                     other High Resolution Mass Spectrometer options.
 8    Ion Mode           Adduct/ion mode selector.          Choose [M+H]+ for positive mode protonated ions or [M-
                                                            H]- for negative mode deprotonated ions.
 9    Collision Energy   Two numeric fields: NCE            Enter NCE or eV matching those of the experimental
                         percent and eV.                    spectra. Stepped collision energy is not yet supported.
                                                            Integer values are expected.
 10   Peak List          Experimental MS2 peaks as          Enter one peak per line.
                         m/z intensity pairs.
 11   Validate           Switches the workflow from         Enable to test specific candidate SMILES.
      candidates only    broad search to a validation of    This setting enables de-novo prediction of candidate
                         user input molecules.              molecules, even if absent from MS2KOSMoS.
 12   Candidate          One candidate molecule per         This field is disabled until validation is enabled. Paste
      SMILES             line.                              plain SMILES strings only. One string per line. The
                                                            SMILES string should be the neutral/unionized form
                                                            unless the compound is constitutively charged.
 13   Validate           Runs the workflow according to     Appears when validation mode is enabled; search
      Candidates         the set parameters                 options are hidden in this mode.
Search Page: Search Options
 #    Field                    Description                         Use/info
 14   Number of retrieved      Maximum number of                   Use a small number for quick review or increase it
      candidates               candidates to return.               when you need broader candidate coverage.
 15   Search Mode              Select “Isomer/Isobaric             Use Isomer Search for precursor-constrained or
                               Search” or                          Molecular formula constrained lookup. Use Full
                               “Full Search”                       Search when a broader search is desired.
 16   Rank candidates          Chooses precomputed                 “precomputed” mode uses precomputed NCE 20%,
      mode                     database spectra or model-          30%, 50%, 80%, spectra for the entire predicted
                               predicted spectra.                  MS2 KOSMoS. “Predict” mode predicts the
                               Precomputed search does             candidate spectra at custom collision energy after
                               not contain fragment                a behind the scenes pre-computed search and
                               annotations or fragmentation        recalculates cosine similarities and re-ranks the
                               tree.                               candidates. The pre-computed search is always
                                                                   done to the closest experimental collision energy
                                                                   input.
 17   Precursor ppm            Relative mass tolerance             Lower values are stricter; raise only when
      tolerance                around precursor m/z.               instrument mass accuracy requires it.
 18   Precursor abs            Absolute precursor mass             Used together with ppm tolerance. Whichever
      tolerance Da             tolerance.                          value is largest is the defined tolerance (ppm/abs).
 19   Fragment ppm             Relative tolerance for matching     Controls how tightly fragment m/z values are
      tolerance                fragment peaks.                     matched during preprocessing/scoring.
 20   Fragment abs             Absolute fragment mass              Used together with ppm tolerance. Whichever
      tolerance Da             tolerance.                          value is largest is the defined tolerance (ppm/abs).
 21   Mapped peak cap          Maximum number of                   Keeps scoring focused on the top N intensity
                               processed peaks used for            peaks.
                               search/scoring.
 22   Min relative intensity   Minimum relative intensity filter   Raise this to ignore very minor peaks; leave at 0 to
                               from 0 to 1.                        keep all processed peaks.
 23   “Predict Spectra”        Starts the selected workflow.       The label changes based on mode: Search
                                                                   Precomputed Database, Predict Spectra, or
                                                                   Validate Candidates.
Search Page: Run-progress visualization
 #    Field                   Description                            Use/info
 24   Step-by-step progress   Informs the user of the current step   --
                              in progress with specific timings
 25   Timing summary          Displays the timings for each step     --
                              as well and search counts.
Search Page: Processing output and data summary
 #    Field                      Description                             Use/info
 26   Processing summary         Describe number of input peaks,         Additionally defines the number of peaks
                                 filtered out peaks, and final cosine    considered from the above parameter, and
                                 score to the input spectrum             total number of selected peaks.
 27   Spectral overview of the   Color coded spectrum of the input       Top input bottom after processing
      pre- and post-             spectrum and processing effects
      processing
 28   Peaks excluded             Separates the excluded peaks            Reports each excluded peak intensity and m/z.
                                 based on the types of filters applied
Search Page: Candidate list summary
 #     Field                    Description                             Use/info
 29    Candidate list from      Details the retrieved compounds         Unique identifiers for each retrieved compound
       search matched to        from PubChem and respective             and cosine similarity based on predicted
       experimental collision   links. Cosine similarity to predicted   spectra at the specified collision energy. Lists
       energy                   spectra.                                re-ranked Top-k candidates.
 30    Candidate list from      Details the unique identifiers and      Original ranking of precomputed search. Top-k
       search precomputed       cosine similarity to the closest        retrieval
       spectra at specified     precomputed collision energy
       collision energy
Download search results as .json file and/or open visualizer in a new window
Visualizer Page: Overview:
Use case scenarios:
      1- Load spectra from pre-loaded examples
      2- Load a .jason file from previously saved session
      3- Display after clicking “Open Visualizer” in the search page.
 #   Field                     Description                            Use/info
 1   Load data file            Previously save sessions can be        Loads previously saved session in a .json
                               loaded and visualized again.           format.
 2   Candidate list            Lists all the details for a given      Rank, chemical identifier, structure, molecular
                               candidate                              formula, cosine and entropy similarity link to
                                                                      PubChem entry.
 3   Spectra comparison plot   Experimental spectra at the top,       Each predicted fragment is clickable. A yellow
                               predicted at the bottom.               “x” denotes a clicked fragment. Tool tips on
                                                                      mouse hover show the predicted m/z and the
                                                                      experimental m/z when they match within 5
                                                                      ppm.
 4   Clicked and hovered       Left panels indicate the clicked       This display allows comparison of two
     point fragment cards      fragment. Panels below show all        fragments side-by-side
                               possible structures that generated a
                               clicked fragment. Right panel
                               displays the same information but
                               on hover.
 5       Experimental MS2          Experimental acquisition metadata.           Displays collision energy, instrument, etc. for
         Spectra details                                                        the queried experimental spectrum
 6       Fragmentation             Toggle display between                       The interface indicates whether you are
         tree/candidate network    fragmentation tree and candidate             currently viewing Candidate Net or Fragment
         display                   network.                                     Tree. Clicking the blue button in the top-left
                                                                                corner switches between these two views.
                                                                                Each element of both views is clickable,
                                                                                updating the spectrum viewer accordingly.
 7       MS1 details               Precursor m/z, adduct type and               --
                                   retention time is available
 8       Fragment list             All fragments generated for the              --
                                   selected candidate are displayed,
                                   with their respective structure, m/z,
                                   intensity, formula and SMILES.
Visualizer Page: Candidate table fields
 Field                        Description                                  Use/info
 Molecule                     Rendered structure preview.                  Quick visual comparison of candidate structures.
 Mass (Da)                    --                                           --
 Formula                      Candidate molecular formula.                 --
 SMILES                       Candidate structure as a SMILES              --
                              string.
 InChiKey                     Candidate structure as an InChIKey           --
                              identifier.
 PubChem CID                  PubChem compound identifier.                 Click the linked CID to open the PubChem record.
 Hungarian cosine             Average spectral similarity score.           Higher values generally indicate better
                                                                           experimental/predicted agreement.
 Entropy                      Alternative overall spectral similarity      Use alongside cosine when ranking candidates.
                              score.
 Hungarian cosine             Per-spectrum cosine score.                   Useful when multiple spectra or energies are
 (individual)                                                              present.
 Entropy (individual)         Per-spectrum entropy score.                  Useful when multiple spectra or energies are
                                                                           present.
 Index                        Internal row/candidate index.                --
Visualizer Page: Mouse click & hover fragment cards
 #     Field              Description                             Use/info
 9     Summary            Pinned peak summary with m/z,           Use after clicking a peak to keep a stable
                          intensity, and M-m/z (difference        reference while reviewing fragments.
                          between precursor m/z and
                          fragment m/z
 10    Fragment cards     Details the structure, and              Number of implicit unsaturations on the
                          sequential bond-breaking                bottom right corner. Probability of the
                          probabilities or halting probability.   fragment and intensity as well as molecular
                                                                  formula predicted by the model and the
                                                                  remaining molecular formula to the
                                                                  precursor (neutral loss-like)
Visualizer Page: Fragmentation DAG and candidate network
 #    Field                   Description                          Use/info
 11   Network display         The center red node corresponds to   Clicking on a node will update the spectrum
                              the experimental spectrum.           visualizer to that candidate. Hover tool tip
                              Remaining nodes are displayed        displays candidate information.
                              according to their similarity.
 12   Network/Fragmentation   Switch between views                 --
      DAG toggle
 13   DAG layout options      Slider defines the probability       The drop-down menu allows further
                              threshold for nodes.                 customization of display options, especially
                                                                   useful for large DAGs
 14   Mouse hover edge tool   Allows for visualization of the      Structure and neutral loss are displayed as
        tip                       parent fragment and child fragment   a purple highlighted color alongside
                                  in one tool tip                      fragment details.
  15    Mouse hover node          Allows for visualization of the      --
        display                   structure of the fragment and its
                                  corresponding substructure from
                                  the parent molecule.
Visualizer Page: Fragment table
 #                                  Field                                   Description
 All predicted fragments can be     Similar to the fragment cards           The table can be sorted by m/z and
 visualized in this table           above, the structure and bond-          probability.
                                    breaking probabilities are              For identical fragments that originate from
                                    displayed. The shaded area              different fragmentation pathways, their
                                    represents one possible                 molecular formula will be the same, with
                                    substructure from the previous          different assigned probabilities that all
                                    step.                                   contribute to the spectra prediction.
```

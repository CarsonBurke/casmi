<!-- Source: ChemRxiv doi:10.26434/chemrxiv.15000101/v1 (posted 16 Feb 2026, not peer reviewed, CC-BY-NC 4.0); PDF fetched 2026-11-19. Text from the reading-list PDF page edition ~/Documents/repositories/reading-list/markdown/2026-harnik-denims-ms-molecule-alignment/. References removed. The Supporting Information (separate file; SI Tables S2, S7, S12, S14 and SI Section 4.2 cited in the text) was not fetched (ChemRxiv bot challenge). Figure 2B and 3B numbers are transcribed from the page images (pages 15 and 17) into the note. -->

<!-- page 1 -->

16 February 2026
Aligning Mass Spectrometry with Molecular
Representations for Guiding de novo Structure
Prediction
Yonatan Harnik
1, Nir Cohen
2, Shai Kendler
3, Nitzan Tzanani
2, Anat Milo
1
1. Department of Chemistry, Ben-Gurion University of the Negev
2. Department of Analytical Chemistry, IIBR
3. Faculty of Civil and Environmental Engineering, Technion -Israel Institute of Technology
Abstract
Interpreting mass spectrometry (MS) data is challenging because reconstructing molecular
structures from fragment patterns is an inherently ambiguous task, even for experienced analysts.
Recent advances in MS instrumentation and acquisition protocols have created new opportunities
for data-driven structural elucidation by leveraging large amounts of experimental spectra. This
work presents DeniMS, a deep learning framework for a de novo generation of molecular structures
from tandem mass spectrometry (MS/MS) data. We use a contrastive learning strategy to train a
model to produce a joint representation that aligns spectra with their corresponding molecular
graphs, resulting in embeddings that organize MS data in a chemically meaningful manner. These
MS embeddings then guide a discrete graph diﬀusion model to predict molecular structures
directly from spectra. Rather than returning a single answer, the model produces a ranked list
of plausible structures, which better reﬂects practical MS/MS analysis, where isomers and closely
related compounds can yield similar spectra. The framework can also integrate multiple spectra
per molecule, improving robustness by pooling complementary evidence across measurements. We
train and evaluate the method on the open FragHub dataset and release the code and pretrained
models at https://github.com/Milo-group/DeniMS.
Posted on 16 February 2026 — CC-BY-NC 4.0 — This is a preprint and has not been peer reviewed. Data may be preliminary. — https://
doi.org/10.26434/chemrxiv.15000101/v1

<!-- page 2 -->

Aligning Mass Spectrometry with Molecular
Representations for Guiding de novo
Structure Prediction
Yonatan Harnik,
1 Nir Cohen,
2 Shai Kendler,
*,3 Nitzan Tzanani,
*,2 and Anat
Milo
*,1
1Department of Chemistry, Ben-Gurion University of the Negev, Beer Sheva, Israel
2Department of Analytical Chemistry, IIBR, Ness Ziona, Israel
3Faculty of Civil and Environmental Engineering, Technion - Israel Institute of Technology,
Haifa, Israel
E-mail: skendler@technion.ac.il; nitzant@iibr.gov.il; anatmilo@bgu.ac.il
Abstract
Interpreting mass spectrometry (MS) data is challenging because reconstructing
molecular structures from fragment patterns is an inherently ambiguous task, even for
experienced analysts. Recent advances in MS instrumentation and acquisition proto-
cols have created new opportunities for data-driven structural elucidation by leveraging
large amounts of experimental spectra. This work presents DeniMS, a deep learning
framework for a de novo generation of molecular structures from tandem mass spec-
trometry (MS/MS) data. We use a contrastive learning strategy to train a model to
produce a joint representation that aligns spectra with their corresponding molecular
graphs, resulting in embeddings that organize MS data in a chemically meaningful
manner. These MS embeddings then guide a discrete graph diffusion model to predict
molecular structures directly from spectra.
Rather than returning a single answer,
the model produces a ranked list of plausible structures, which better reflects practi-
cal MS/MS analysis, where isomers and closely related compounds can yield similar
spectra. The framework can also integrate multiple spectra per molecule, improving
robustness by pooling complementary evidence across measurements. We train and
evaluate the method on the open FragHub dataset and release the code and pretrained
models at https://github.com/Milo-group/DeniMS.
1

<!-- page 3 -->

Introduction
High-resolution mass spectrometry (HRMS) is a cornerstone of non-targeted screening work-
flows for the identification of organic compounds, as it exploits the relationship between
molecular structure and MS/MS fragmentation patterns produced when molecular ions dis-
sociate into smaller species. Despite the ability of modern HRMS instruments to generate
large volumes of fragmentation data, the reliable interpretation of these spectra remains a
significant challenge. Acquired spectra are commonly searched against extensive mass spec-
tral libraries to identify matches to reference spectra of known compounds.1 Such library-
based searches also produce putative structural assignments made in the absence of reference
standards (known as level-2 identifications), which may subsequently be confirmed through
targeted analytical validation.2 However, the growth of curated spectral library reposito-
ries is substantially outpaced by advances in data acquisition capabilities, and the majority
of compounds detected in environmental or biological samples lack corresponding reference
spectra.3 This disparity highlights the need for computational frameworks capable of de novo
structural elucidation and inference directly from experimental fragmentation data, rather
than relying exclusively on spectral library matching.
To this end, advances in Machine learning (ML) provide opportunities to interpret
MS/MS data beyond library searching. One could imagine an ML model that learns the
fragmentation patterns of specific substructures and chemical classes and uses them to pre-
dict spectra for unseen compounds. Such a model would need a way to connect two dif-
ferent types of information, MS spectra and molecular structures. In practice, this means
translating each spectrum into a numerical representation that can be directly compared to
corresponding representations of candidate molecules. Once a model can map spectra into
a shared representation, it can be used for interpretation by retrieval or de novo generation.
In retrieval, the predicted representations are used as queries to search a large database
of candidate molecules. Each molecule in the database is represented in the same format,
and candidates are ranked by similarity to the spectrum-derived representation. Several
2

<!-- page 4 -->

ML-based methods have been reported using this strategy.4–9 Such methods substantially
expand the scope of MS based annotation, from approximately ∼105 molecules represented
in spectral libraries10 to more than ∼108 compounds contained in large chemical databases
such as PubChem.11 However, these methods remain insufficient for elucidating compounds
that are absent from the chemical literature. The vastness of the chemical space coupled
with the profound interest in identifying unknown molecules provide motivation to address
this limitation.12
De novo approaches do not stop at producing a searchable representation but also in-
clude the generation of a molecular structure. This enables exploration of broader regions
of chemical space and the proposal of novel molecular scaffolds; however, as the scope of
the problem increases, so does its complexity. This challenge is highlighted by the low per-
formance of methods reported on the MassSpecGym benchmark dataset,13 where, in some
cases, randomly generated molecules outperformed trained ML models, emphasizing the need
for better models. Progress, therefore, depends on improving all stages of the spectrum-to-
structure pipeline: spectral encoding, the shared representation, and the decoding model
which generates structure from a representation. Spectrum-encoding and molecular struc-
ture generation have been explored extensively.4,5,8,14–18 However, comparatively little atten-
tion has been paid to improving the shared representation produced by the encoder and fed
into the decoder.17 This stands in contrast to broader trends in ML for chemistry, where
improving molecular representations and the information passed between model components
has become central.19,20
In this work, we integrated these ideas to create DeniMS, a framework for de novo iden-
tification of MS/MS data. The model combines a spectrum encoder that explicitly leverages
fragment ion formulas with a learned joint representation space that aligns spectra and
molecular graphs. These shared embeddings are then fed into a generative decoder to pro-
duce molecular structures directly from MS, while supporting a variable number of spectra
per molecule, reflecting the heterogeneous and often incomplete scope of real-world datasets.
3

<!-- page 5 -->

We train and evaluate the approach on several benchmark datasets, achieving strong perfor-
mance. Code, trained models, and instructions are publicly available on GitHub.
4

<!-- page 6 -->

Methodology
Molecular structures can be naturally represented as graphs, where atoms correspond to
nodes and chemical bonds to edges. Generative models operating on graphs aim to produce
molecular structures by organizing these atoms and bonds. Graph diffusion models provide a
powerful way for graph generation by starting from a highly perturbed version of a graph and
progressively refining it through a series of denoising steps to achieve a chemically meaningful
structure.21 In this work, we used learned representations of MS spectra to guide a graph
diffusion model toward generating the corresponding molecular structure. This strategy is
conceptually similar to DiffMS,16 which also applies diffusion, but is fundamentally unique
because our diffusion model was guided by learned representations produced by a contrastive
learning procedure.
Contrastive learning is a way to teach a model which pieces of information belong to the
same molecule, even when they come in different formats. In this case, the two formats are
MS data and molecular graphs. In the contrastive approach, instead of training a model
to encode MS and directly produce molecular structures, two encoders are trained: one for
MS and another for molecular structures. These encoders map their respective inputs into
representation vectors in an embedding space. During contrastive training, the embeddings of
a matched spectrum and its corresponding molecule are brought closer, while the embeddings
of mismatched spectrum-molecule pairs are pushed apart. This process enables the model
to learn a chemically organized joint embedding space that effectively represents the two
distinct data modalities.
Contrastive approaches are widely used in deep-learning research to align heteroge-
neous data sources and enhance representation quality.22 Within mass-spectrometry appli-
cations, several studies have demonstrated the utility of contrastive methods for MS-related
tasks.6,9,17,18,23,24 However, to the best of our knowledge, contrastive learning has not previ-
ously been applied to guide a diffusion model for de novo molecular prediction directly from
MS spectra.
5

<!-- page 7 -->

Our workflow (Figure 1) was organized into three stages: (1) Using a contrastive ap-
proach, we trained a model to learn a joint embedding space of MS spectra and molecular
graphs. (2) We subsequently trained a graph diffusion model to generate molecular struc-
tures based on the graph-derived features. This stage involved taking a molecular graph,
embedding it using a pretrained graph encoder from the first stage, and using it to guide
the reconstruction of the molecule through a diffusion-based decoding process. (3) Finally,
we finetuned the diffusion model using MS-derived features. This allowed for the direct
generation of molecular graphs from spectral information.
Figure 1: Overview of our workflow. I - Contrastive training aligns MS and molecular
graphs in a shared embedding space using dedicated MS and graph encoders. II - A diffusion
model is trained for graph-to-graph reconstruction. The diffusion model is fed with graph-
related embeddings from the frozen pretrained encoder. The diffusion operates only on the
bonds, whereas the atoms are predefined, because we can derive the molecular formula from
the high-resolution MS. III - The diffusion model is finetuned with the guidance of MS
embeddings, enabling de novo molecular graph generation directly from spectra.
6

<!-- page 8 -->

Dataset Curation
The datasets utilized in this study were derived from two HRMS libraries: NIST23 and
FragHub.25 Both libraries were processed through a standardized data preparation pipeline
to exclude invalid entries, annotate fragment formula, and associate metadata (full details
are provided in SI section 1).
For example, in the FragHub dataset25 which is comprised of several open spectral li-
braries, many spectra lacked instrument information or other vital information and where ex-
cluded. Similarly, many spectra were excluded due to contamination or instrument noise. As
a result, the majority of the spectra and unique structures included in the cleaned FragHub
dataset originate in the MSnLib spectral library.26 This cleaned version of the FragHub
dataset is now openly available, along with the fragment annotations and the cleaned ver-
sion for the spectra (see code and data availability).
We used two data splitting strategies, random and Maximum Common Edge Subgraph
(MCES) splitting. In MCES, molecules are partitioned into train, validation, and test sets in
a way that minimizes structural overlap between splits.27,28 Thereby, making the evaluation
more realistic and reducing the risk of overly optimistic results that might occur when near-
identical molecules appear in both the training and test sets. For both splitting strategies,
we used an 80-10-10 ratio for the train, validation, and test sets, respectively.
Creating a joint representation
Creating a unified representation of molecules and their mass spectra requires two neural
networks, one that processes the mass spectrum, and another that processes the molecular
graph. Each network acts as an encoder, compressing its input into an embedding vector.
Using contrastive learning, encoders are optimized together to create a meaningful embed-
ding space, where spectra and molecular structures are related through their embedding
proximity.
The points below highlight key design choices of our approach:
7

<!-- page 9 -->

1. Each molecule in the dataset may have multiple spectra acquired under different colli-
sion energies and adduct conditions. During each iteration of contrastive training, for
each molecule one spectrum was randomly selected and was related to its corresponding
molecular graph. This practice encourages the model to assign spectra arising from the
same molecule to a single underlying projection in the graph-based embedding space.
2. To improve the organization of the learned representation space, training batches were
constructed to include both structurally similar and dissimilar molecules. This batching
strategy encouraged the model to capture a broad range of relationships within the
chemical space.
3. Contrastive training uses a temperature coefficient that regulates the sensitivity of
the model to similarity differences. Lower temperatures produce sharper distinctions
between embeddings, whereas higher temperatures allow greater tolerance to similar-
ity.29 In our setup, we used a trainable temperature coefficient, giving the model the
ability to explore both broad and finer-grained distinctions. Reference trials with fixed
temperatures (see SI Section 2.4.2) did not yield notable improvements.
Complete details of the contrastive training procedure and model configuration appear
in SI Section 2.1. In our contrastive setup, we employed specialized encoders for each data
modality (see Figure 1-I). For the molecular graph encoder, we used a graph-transformer
architecture (see SI Section 2.1.3 for details). To facilitate a Transformer-based architecture
for the MS data as well, we used an MS encoder that treats each spectrum as a sequence of
fragment peaks. This approach is capable of modeling dependencies among fragments and
aggregating them into global molecular features (see SI Section 2.1.2 for details). During
preprocessing, molecular formulas were assigned to the observed fragments, which were then
treated as discrete tokens analogous to words in a sentence. As a reference to this contrastive
learning approach, we evaluated a fingerprint (FP) predictor with the same MS encoder
architecture. However, instead of training it in a contrastive manner, we trained it to predict
8

<!-- page 10 -->

Morgan fingerprints (2048 bits, radius of 2; see SI 2.2 for more details), which can be viewed
as a deterministic molecular representation.
Graph Diffusion Model
After contrastive learning produced a joint embedding space for spectra and molecules, our
next objective was to leverage it to generate molecular structures. To this end, we employed
a diffusion model that generates molecules as graphs. The first step involved a graph-only
generation stage (see Figure 1-II), starting with a known molecular graph and feeding it into
the pretrained graph encoder from the contrastive learning stage. The resulting embeddings
were then used to guide the diffusion model in reconstructing the graph. This stage functions
as an autoencoder, taking a graph as input, encoding it, and reconstructing it.
Guiding a diffusion model to only produce a certain molecular representation is referred
to as conditioning. During diffusion training, the model is introduced to perturbed versions
of the molecular graph, and its objective at each step is to undo that corruption and produce
the proper graph. The molecular embeddings are provided alongside the noisy graph at every
step, so the model can use them as a hint on the final structure. By denoising across these
iterations, the model learns to interpret different embeddings as distinct molecules. In our
setup, these embeddings are fixed throughout diffusion training, and the pretrained encoder
is kept frozen.
For the diffusion model settings, we employed DiGress, a method specifically designed for
discrete graph data that has demonstrated strong performance in molecular graph generation.
30 As outlined in the data curation section, accurate HRMS measurements enable the reliable
determination of molecular formulas for all compounds in our dataset.
In practice, this
provides atom identities, which significantly reduces the complexity of the generation task,
allowing the model to concentrate on bond generation.
The model produces an adjacency matrix indicating, for each pair of atoms, whether a
bond exists and, if so, its type (single, double, triple, or aromatic). Since the model predicts
9

<!-- page 11 -->

only bond attributes, it cannot distinguish between atoms that differ in hydrogen count,
charge state, or valency. For example, pyridinium and pyridine would be considered the
same by our model.
Although contrastive learning directs the MS and graph encoders to produce aligned
representations, these two related yet distinct embedding spaces still originate from different
modalities. Therefore, in the final stage (Figure 1-III), we finetune the resulting diffusion
model (Figure 1-II) using MS-derived embeddings generated by our pretrained MS encoder
(Figure 1-I). This finetuning aims to reduce discrepancies between the MS and graph em-
beddings, allowing the diffusion process to accommodate MS embeddings better and thereby
improve the overall MS-to-Graph pipeline.
Application and Evaluation
To apply the trained model, unseen MS data is preprocessed similarly to the training data
and each spectrum is encoded into embeddings using the trained MS encoder. During molec-
ular generation, a random graph is initialized and iteratively denoised across diffusion steps,
progressively refining the structure toward one that aligns with the MS embedding. Be-
cause initialization is random, multiple independent samples are produced stochastically
and the results can then be statistically aggregated. This procedure yields a set of candidate
molecules that can be ranked by their generation frequency across repeated runs.
In our evaluations, all results were calculated based on 25 sampling repeats per molecule.
Top-1 or Top-5 results were determined by frequency across repeats. To quantify how well the
generated candidates match the ground truth, we used several metrics, detailed in Appendix
A.
The datasets we used included molecules that correspond to multiple spectra. In such
cases, each spectrum is encoded independently, and the mean of the resulting embeddings
serves as the unified conditioning vector for generation. This aggregation strategy leverages
all available spectral information while remaining compatible with scenarios in which only
10

<!-- page 12 -->

a single spectrum is available.
We evaluated alternative aggregation methods, but none
improved performance (see Section 2.4.3 of the SI).
11

<!-- page 13 -->

Results and discussion
Representation quality
The contrastive model is trained to learn a shared embedding space that jointly represents
MS spectra and molecular graphs. To evaluate the quality of the alignment, we report the
pairwise matching accuracy (PMA) metric, which checks whether each MS embedding re-
trieves its corresponding graph embedding as its nearest neighbor in the shared space, and
vice versa (Figure 2-a). PMA provides a discriminative assessment of how effectively the
model aligns spectra and molecular graphs into a coherent embedding space. We also mea-
sured Mean Absolute Error (MAE) and cosine similarity between the encoded MS and graph
embeddings, which are standard metrics of representation agreement.5,23,31). Additional de-
tails of the evaluation protocol appear in SI Section 2.3.
On NIST23, PMA reached 91.1% under random splitting (see SI Table S2). MCES-based
splitting was also evaluated, where the training and test sets contain structurally less simi-
lar molecules, making generalization harder (see data Curation section).13,28 Under MCES
splitting, PMA decreased to 77.7%. The same evaluation was conducted using a reference
FP predictor (see SI section 2.2 for details), with the predicted FP used as embeddings to
guide the diffusion model. In this setting, PMA was consistently lower than that of the
contrastive model (68.0% under random splitting and 34.9% under MCES splitting). This
result aligns with expectations, as contrastive learning explicitly optimizes a shared embed-
ding space to improve discriminability, whereas molecular fingerprints are predefined, sparse
representations that are not adapted during training.
Generation evaluation
We ran our diffusion model on the NIST23 test set and Figure 2-b summarizes the evaluation
metrics.
Across all metrics, the contrastive setting outperforms the FP-based reference.
The improvement is more pronounced for top-5 retrieval, where Top-1 accuracy reaches
12

<!-- page 14 -->

22.7% under contrastive settings and 22.2% with FP, and top-5 accuracy increases to 41.5%
compared to 34.1%, respectively.
This gap reflects the ability of contrastive training to
structure the embedding space such that nearby points correspond to chemically similar
molecules. As a result, the correct structure is more likely to appear among the nearest
neighbors even when it is not ranked first. Fixed molecular fingerprints, by contrast, are
binary and sparse, which limits their sensitivity to similarity.
Differences in the representation of similarity also affected the confidence distribution.
The contrastive model appeared to be less decisive than the FP baseline (Figure 2-b), mean-
ing that it tends to spread probability across several options rather than putting most of its
confidence on one structure. From an MS analysis perspective, this behavior may be con-
sidered desirable because closely related compounds can yield very similar, and sometimes
even identical, spectra. Hence, offering several plausible candidates can be more informative
than committing to a single prediction.
The above-mentioned results are reported for the random split, but we also evaluated
MCES-based splitting. As expected for a more challenging split, overall performance de-
creased, yet the contrastive approach remained superior (SI Table S7). The drop under
MCES splitting is mainly attributed to the distribution shift induced by the stringent split-
ting, but is further strengthened by a shift in the test-set size distribution toward larger
molecules. SI Tables S12 and S14 report the binned molecular-size distributions of the test
set under random and MCES splitting, respectively, and show that the MCES split is skewed
toward larger molecules. This result led us to question whether the size of the evaluated
molecule could impact model performance. Indeed, Figure 2-c shows a clear drop in evalua-
tion metrics as molecular size increases. This trend fits with the intuition that as the number
of atoms increases, the number of possible bond configurations grows combinatorially, mak-
ing the generation task increasingly difficult.
13

<!-- page 15 -->

Figure 2: A. Schematic of the pairwise matching accuracy evaluation using batches of 512
paired MS and molecular graphs. B. Top-1 and top-5 metrics for the contrastive model
compared to the fingerprints-based approach, under random splitting. For each test case, we
rank candidates by the number of times they are generated across 25 independent sampling
runs, and report the best-achieved score within the top-k ranked candidates for each metric.
Explanations of the used metrics are provided in Appendix A. C. Contrastive model top-1
accuracy across molecule size (number of atoms bins). We observe a trend toward lower
performance as molecular size increases. D. Contrastive model top-1 accuracy across data
depth (number of spectra bins), showing a slightly improved performance with more spectra
per molecule. The trend is weaker than the effect of size.
14

<!-- page 16 -->

During model application, embeddings from all available spectra for a single molecule are
averaged to form a unified, representative MS embedding. As a result, molecules differ in
data depth, defined as the number of spectra contributing to the aggregated representation.
Whereas data depth is correlated with improved accuracy, the relationship is relatively weak
(see Figure 2-d). A possible explanation for the weakness of this trend is that additional
spectra do not always provide new information, but raise the likelihood of including high-
quality spectra, which might have a weak positive effect on results. Another possibility is
Notably, the model’s strong performance even in limited data depth indicates robustness to
realistic experimental settings where a small number of spectra may be available.
Training on FragHub
FragHub is a large, high-quality, open dataset, and therefore a natural choice for bench-
marking our method.
Besides reporting results on another benchmark, having a second
large and reliable dataset alongside NIST enables a cross-dataset evaluation, where we train
on FragHub and test on NIST. We view this evaluation setting as more representative of real-
istic usage than evaluation within a dataset using splitting. Random splits are often viewed
as too lenient because MS libraries often contain families of closely related compounds, so the
train and test sets might remain too chemically similar. Conversely, MCES-based splits can
be overly stringent, because they may enforce excessive train-test dissimilarity or introduce
distributional artifacts. For example, in our MCES-based splitting trials on NIST, the re-
sulting validation and test sets were skewed toward larger molecules. Thus, cross-evaluation
between datasets offers a middle ground toward a more realistic assessment of generalizabil-
ity. On top of that, training on the open dataset of FragHub enabled us to publish a usable
pretrained model to the community (see data and code availability section).
We trained our model across all three training stages on FragHub, then evaluated it both
internally using a random split of FragHub and externally on NIST23 after filtering out
overlapping molecules. Because the two datasets differ substantially in their molecular size
15

<!-- page 17 -->

distributions (Figure 3-a), a direct comparison of aggregate metrics is not straightforward.
The model attains top-1 accuracies of 7.8% on FragHub and 10.8% on NIST23, which may
seem unexpected, given that it achieves higher accuracy on NIST23 as an external dataset.
However, this result reflects the distribution mismatch between the datasets. When strat-
ifying results by molecular size (Figure 3-b), the analysis shows that the FragHub-trained
model performs better on the FragHub test set than on NIST23 within comparable size
ranges. The complete analysis and all supporting metrics appear in SI Section 4.2.
Figure 3: A. Size distribution plots of FragHub and NIST23 datasets. The distributions are
clearly different, with a higher prevalence of larger molecules in FragHub. B. Size-stratified
top-1 accuracy of the FragHub-trained model on the randomly split FragHub test set, and on
NIST23. Stratifying by size enables a size-dependent comparison across datasets and shows
consistently higher performance on FragHub than on NIST23
16

<!-- page 18 -->

Conclusions
In this work, we provide a model for de novo generation of molecules from MS data. This
was done using a graph diffusion model conditioned on embeddings via contrastive learning.
Our method achieves strong performance compared to a FP-based reference. We showed
cross-dataset evaluation using FragHub for training and NIST23, which demonstrates that
the method is robust across datasets, still achieving competitive performance.
Whereas this framework performs impressively, it does not replace library searching when
high-quality reference spectra are available.32,33 In addition, the approach relies on curated,
formula-annotated spectral data and multi-stage model training, which may require nontriv-
ial computational effort. To alleviate some of this effort, our model with its weights from
training on FragHub are openly available to the community. Moreover, the strong perfor-
mance observed here emphasizes the value of continued investment in well-annotated MS
datasets. As richer datasets become available, the capabilities of data-driven models are
likely to improve.34
Beyond de novo generation, the learned joint embedding space can be viewed as an
MS-informed molecular representation, encoding structural information supported by frag-
mentation evidence. This representation could be useful for downstream tasks where frag-
mentation patterns carry mechanistic or chemical context, for example metabolomics35 or
reactivity prediction in settings where spectra are available. Exploring these directions are
promising and will likely benefit from broader data availability and improved annotation.
Overall, this work demonstrates that designing an MS-graph embedding space offers a
viable route for de novo molecular structure prediction from MS/MS data. By bridging
the representational gap between spectra and molecular structure, this approach provides a
strong starting point for future methods that aim to interpret MS data.
17

<!-- page 19 -->

Data and Code Availability
Code for training and application is available on https://github.com/Milo-group/DeniMS.
Weights for models trained with FragHub, as well as filtered and curated data files, can be
found at https://zenodo.org/records/18539020.
18

<!-- page 20 -->

Appendix A - generation evaluation metrics
• Accuracy (%) - How often the generated molecule is exactly the same as the target
(without considering charges, valencies, or number of hydrogens).
• MCES (average) - Graph level structural similarity defined as the minimum number
of bond edits needed to transform the predicted molecule into the actual molecule
under the maximal alignment. Smaller values mean a closer structural match.
• Tanimoto (average) - A standard similarity measure between molecular fingerprints
on a scale from 0 to 1, where 1 indicates identical fingerprints (almost always cor-
responding to identical structures).We compute Morgan fingerprints (2048 bits, ra-
dius=2) for the predicted and target molecules and report their Tanimoto similarity.
• MCES ≤6 (%) - The fraction of generated molecules with MCES distance smaller
than 6 compared to the target, indicating near-miss predictions that differ from the
true graph by only a few bond edits. We set the threshold at 6 because it corresponds
roughly to three functional-group moves.
• Fragment match (%) - How often the generated molecule shares the exact same
chemical fragments as the true molecule. We use a customized fragment list, provided
in SI Table S5.
• Decisiveness (average of %) - The number of iterations that yield the most frequent
candidate divided by the number of iterations that yielded valid molecules. We average
this fraction over the test set. Higher values indicate the model concentrates probability
mass on a clear winner rather than spreading it across many alternatives.
19

<!-- page 21 -->


[References removed.]

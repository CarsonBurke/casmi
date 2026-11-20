<!-- Source: OpenReview forum jbM66K0TYe (https://openreview.net/forum?id=jbM66K0TYe), PDF https://openreview.net/pdf?id=jbM66K0TYe as served on 2026-11-19 (ICLR 2027 Conference Withdrawn Submission; submitted 17 Sept 2026, modified 11 Nov 2026; licence CC BY 4.0; authors de-anonymised on the withdrawn forum page: Shanjie Ma, Jing Wang, Jianhua Li, Yi Guo, Bin Ji (East China University of Science and Technology), Shiliang Li (East China Normal University)). Fetched 2026-11-19. Conversion: reading-list PDF page edition (2026-ma-ms-cher-cost-aware-evidence-routing-retrieval, native PDF text layer; extracted text, notation and reading order NOT certified; equations and tables must be checked against the PDF page images). Embedded page images, line numbers, running headers and the ICLR reviewer footer removed; the reference list (end of page 10 through page 12) removed. All other text kept, including appendices. -->

# Cost-Aware Hierarchical Evidence Routing for Molecular Retrieval from Mass Spectra (MS-CHER)

## Page 1

COST-AWARE HIERARCHICAL EVIDENCE ROUTING
FOR MOLECULAR RETRIEVAL FROM MASS SPECTRA
Anonymous authors
Paper under double-blind review
ABSTRACT
Molecular retrieval from tandem mass spectra aims to rank candidate structures
based on their compatibility with observed fragmentation patterns. Existing ap-
proaches based on global spectrum–molecule representations do not adequately
distinguish candidates with subtle structural differences and therefore struggle to
rank structurally similar molecules accurately. Fine-grained structural evidence
can improve discrimination among these candidates, but uniformly evaluating such
evidence for all candidates incurs substantial computational costs and overlooks
query-specific refinement needs. To address this challenge, we propose MS-
CHER, a two-stage molecular retrieval framework with Cost-aware Hierarchical
Evidence Routing. The key idea is to tailor fine-grained evidence computation
to the refinement needs of each query. We obtain an initial candidate ranking
through global spectrum–molecule matching using structure-aware molecular rep-
resentations. Building on this ranking, a hierarchical routing policy determines
a query-dependent refinement scope and selectively activates structural evidence
within this scope according to predicted ranking benefits and computational costs.
Experiments on multiple MS/MS retrieval benchmarks demonstrate competitive
retrieval performance across diverse candidate settings. Notably, compared with
exhaustive evidence evaluation on MassSpecGym, MS-CHER reduces structural
evidence evaluation runtime by approximately 79.2% and 82.4% in the mass and
formula settings, respectively, while maintaining comparable retrieval accuracy.
1
INTRODUCTION
Tandem mass spectrometry (MS/MS) records the mass-to-charge ratios and intensities of fragment
ions from precursor fragmentation, providing observations for small-molecule structure identification
(D¨uhrkop et al., 2019; Bushuiev et al., 2026). However, collision-induced fragmentation reveals
partial information about the parent molecule, while experimental spectra often contain missing
peaks, noise, and incomplete fragmentation patterns. Inferring molecular structure from incomplete
observations remains challenging in computational metabolomics (Bushuiev et al., 2024).
Spectral library matching, widely used for molecular identification, compares query spectra against
references from known compounds (Tsugawa et al., 2015; Wang et al., 2016). Despite its effectiveness
with high-quality references, experimental availability and library size inherently limit coverage
(Bushuiev et al., 2026). Molecule retrieval provides a more open alternative for ranking ground-truth
molecules highly among candidates constrained by precursor mass, formula, or a chemical database,
using MS/MS spectrum compatibility (D¨uhrkop et al., 2015; Bushuiev et al., 2024).
Recent deep learning approaches have substantially improved molecular retrieval by learning rep-
resentations capturing spectrum–structure relationships (Goldman et al., 2023; Kalia et al., 2025;
Zhou Chen & Hassoun, 2026). While global similarity efficiently captures overall spectrum–molecule
compatibility, it may not fully exploit the structural evidence required to distinguish closely com-
peting candidates. When candidate molecules share similar scaffolds, functional groups, or closely
related fragmentation patterns, the evidence determining the final ranking can reside in substantially
finer-grained structural relationships (Zhou Chen et al., 2026). Moreover, queries may require differ-
ent degrees of structural refinement: some are already well separated by global similarity, whereas
others require additional structural evidence (Figure 1a). Uniformly evaluating such evidence for

## Page 2

Query MS/MS spectrum ②
 
Candidate A
Candidate B
Matching score
Matching score
(a) Global matching
Query MS/MS spectrum  ①
  
Matching score
Matching score
Candidate A
Candidate B
(b) Uniform fine-grained reranking
Structural evidence
A
B
Evaluate all candidates
Reranking scores
A
B
Ranking unchanged
Extra computation
Reranking scores
A
B
Ranking corrected
Useful computation
Structural evidence
A
B
Evaluate all candidates
Reranking scores
Reranking scores
Figure 1:
Motivation for query-dependent evidence allocation. (a) Global matching clearly
separates candidates for one query but leaves structurally similar candidates ambiguous for another.
(b) Uniform fine-grained reranking evaluates structural evidence for both queries, preserving the first
ranking while correcting the second. Differing ranking gains motivate query-dependent allocation
of evidence computation. Examples are schematic, and stars mark ground-truth candidates.
every query and candidate can therefore introduce unnecessary computation (Figure 1b), motivating
query-dependent allocation of evidence computation (Jeong et al., 2024; Genc et al., 2026).
Based on these observations, we propose MS-CHER, a two-stage molecular retrieval framework
with cost-aware hierarchical evidence routing. We obtain an initial candidate ranking through global
spectrum–molecule matching using structure-aware molecular representations. For fine-grained
refinement, we develop two structural evidence modules: LOCAL captures spectrum–substructure cor-
respondence through local structural matching, while FRAG evaluates spectral support for candidate-
specific fragmentation paths. Before expert execution, a cost-aware hierarchical routing policy selects
a query-dependent refinement scope and then determines which evidence modules to activate within
this scope according to predicted ranking benefits and computational costs. By tailoring structural
evidence computation to query-specific refinement needs, MS-CHER reduces unnecessary evidence
evaluation while maintaining strong retrieval performance.
Our main contributions are summarized as follows:
• We formulate fine-grained refinement in molecular retrieval as a query-dependent evidence
allocation problem and develop two structural evidence modules for local spectrum–
substructure matching and fragmentation-path matching.
• We introduce a cost-aware hierarchical routing mechanism that sequentially determines
the refinement scope and evidence activation before expert execution, enabling adaptive
allocation of structural evidence computation.
• We evaluate MS-CHER on multiple MS/MS retrieval benchmarks and demonstrate competi-
tive retrieval performance across diverse candidate settings. Moreover, on MassSpecGym,
MS-CHER substantially reduces structural evidence evaluation runtime compared with
exhaustive evidence evaluation while maintaining comparable retrieval accuracy.
2
RELATED WORK
Molecular retrieval from tandem mass spectra. Existing molecular retrieval methods rank
candidate structures through fingerprint prediction or learned spectrum–molecule representations.
Fingerprint-based methods, including CSI:FingerID and MIST, infer structural properties or molec-
ular fingerprints from spectra and use them for candidate ranking (D¨uhrkop et al., 2015; Goldman
et al., 2023). Representation-based approaches learn spectrum–molecule correspondences through
joint or cross-modal embedding spaces, including JESTR, CMSSP, MVP, CSU-MS2, and FLARE
(Kalia et al., 2025; Chen et al., 2024; Zhou Chen & Hassoun, 2026; Xie et al., 2025; Zhou Chen et al.,
2026). Together, these approaches motivate combining efficient global retrieval with more detailed
structural evidence for challenging candidate discrimination.

## Page 3

Self-supervised molecular representation learning. Self-supervised learning has become an
effective strategy for molecular representation learning. SMILES-based and graph-based approaches
learn representations through sequence modeling, graph pretraining, and masked reconstruction
(Chithrananda et al., 2020; Ross et al., 2022; Hu et al., 2020; Rong et al., 2020; Wang et al., 2022;
Hou et al., 2022). Recent joint-embedding predictive methods capture structural dependencies by
predicting masked regions from contextual information (Assran et al., 2023; Skenderi et al., 2025;
Rottach et al., 2026). Motivated by these studies, MS-CHER employs structure-aware latent prediction
to obtain molecule-level and region-level representations for retrieval and structural refinement.
Adaptive retrieval and re-ranking. Multi-stage retrieval systems combine efficient initial re-
trieval with more expressive candidate refinement, as demonstrated by retrieve-and-rerank and
late-interaction approaches (Nogueira & Cho, 2019; Khattab & Zaharia, 2020). In molecular reason-
ing, multi-stage systems such as MADGEN and GLMR similarly decompose an expensive prediction
problem into an initial retrieval stage followed by more expressive refinement (Wang et al., 2025;
Zhang et al., 2026). Recent adaptive retrieval methods further allocate retrieval or reranking computa-
tion according to query complexity (Jeong et al., 2024; Genc et al., 2026). Inspired by this perspective,
MS-CHER treats fine-grained structural evidence as a query-dependent computational resource and
dynamically allocates evidence according to its expected ranking utility and computational cost.
3
METHODS
3.1
PROBLEM DEFINITION AND FRAMEWORK OVERVIEW
Given an MS/MS spectrum q and its protocol-defined candidate set Cq = {mi}Nq
i=1, molecular retrieval
assigns each candidate a compatibility score Si = S(q, mi) and sorts candidates in descending score
order to obtain the ranking πq, aiming to rank the ground-truth molecule m⋆highly:
πq = argsortmi∈Cq Si.
(1)
As illustrated in Figure 2, MS-CHER uses a two-stage retrieval framework. Stage-1 computes global
spectrum–molecule compatibility scores over Cq and produces an initial ranking. Stage-2 performs
query-dependent structural refinement with two complementary evidence modules: local structural
matching (LOCAL) models correspondence between spectral peaks and molecular regions, while
fragmentation-path matching (FRAG) evaluates spectral support for candidate-specific fragmentation
paths. A hierarchical router first selects a refinement prefix through the Scope Router and then
activates LOCAL, FRAG, both, or neither through the Evidence Router according to their predicted
ranking contributions and execution costs. The activated evidence is fused with the global scores to
obtain the final scores over Cq.
3.2
STRUCTURE-AWARE MOLECULAR PRETRAINING
The molecular encoder provides the molecule-level and region-level representations used by global
retrieval and local structural matching. We pretrain it from molecular graphs alone with a structure-
aware joint-embedding predictive objective (Assran et al., 2023; Skenderi et al., 2025).
Structural target construction. For a molecular graph G = (V, E), we select a connected atom
region T ⊆V with reference to its Murcko scaffold. Removing T produces the context graph
C = G[V \ T]. The encoder is therefore trained to infer a missing substructure from the remaining
molecular context and its attachment sites, which provides a shared representation basis for molecule-
level retrieval and region-level matching.
Attachment-conditioned latent prediction. The online encoder fθ summarizes the context graph,
while an exponential-moving-average (EMA) target encoder f¯θ encodes the complete graph. The
predictor combines the context summary zC, attachment representation zA, cut-bond representation
z∂E, and target-type embedding eT to estimate the latent representation of the masked region:
ˆ︁zT = gψ(zC, zA, z∂E, eT ) ,
zT = sg[MeanPool(f¯θ(G)[T])] ,
(2)
where zC is derived from fθ(C) and sg[·] stops gradients through the target branch. The target
encoder is updated by EMA, and the pretraining objective is:
Lpre = Ltarget + Laux,
Ltarget = 1 −cos(ˆ︁zT , zT ) ,
(3)

## Page 4

Cost-Aware Hierarchical Evidence Routing
Score Fusion
Scope Router
How many candidates?
Query spectrum 
Mol
encoder
Spec
encoder
Global Retrieval
...
Initial ranking
#1
#2
#3
0.91
0.63
0.02
...
Query(spectrum)
Candidate(molecules)
Candidate molecules
Pretrained
Frag matching
Local matching
if activated
if activated
Evidence Router
Which evidence?
Final ranking
#1
#3
#4
...
#2
regions
peaks
Figure 2: Overview of MS-CHER. Stage-1 performs global spectrum–molecule retrieval to obtain
an initial candidate ranking. Stage-2 performs query-dependent structural refinement: the Scope
Router selects a refinement prefix, and the Evidence Router selectively activates LOCAL and FRAG
based on predicted ranking contributions and execution costs. The activated evidence is fused with
global scores to produce the final ranking.
where Laux supplies additional structural supervision; its detailed terms are given in the appendix A.
After pretraining, the frozen EMA encoder produces atom-level representations Hi = f¯θ(Gi). Global
mean pooling yields the molecule-level representation mi for Stage-1, while mean pooling over
structural regions Ri,v followed by ℓ2 normalization yields region tokens {ui,v}Mi
v=1 for LOCAL:
mi = MeanPool(Hi),
ui,v = Norm2 (MeanPool (Hi[Ri,v])) ,
v = 1, . . . , Mi.
(4)
3.3
GLOBAL SPECTRUM–MOLECULE RETRIEVAL
Stage-1 combines a pretrained DreaMS representation dq (Bushuiev et al., 2026) with a 1-Da-binned
spectrum bq. Separate projection towers map the two spectral representations and the molecular
representation mi into a shared retrieval space:
hq = Norm2 (TD(dq) + tanh(α)TB(bq)) ,
hi = Norm2 (TM(mi)) .
(5)
Their scaled inner product defines the global compatibility score:
sG
i = η h⊤
q hi,
πG
q = argsortmi∈Cq sG
i ,
(6)
where α is a learned scalar controlling the contribution of the binned spectrum, η > 0 is a learned
logit scale, and candidates in πG
q are ordered by decreasing score. We denote by ρq(i) the position of
candidate mi in πG
q . This initial ranking provides the pre-execution retrieval state for Stage-2 routing.
3.4
COST-AWARE HIERARCHICAL EVIDENCE ROUTING
Figure 3 summarizes the two routing decisions made before structural evidence execution. The Scope
Router selects a query-dependent refinement prefix, after which the Evidence Router estimates the
marginal ranking contribution of each evidence source and determines its activation by considering
the corresponding execution cost.
Query-dependent refinement scope. For rank position r in the Stage-1 ranking, let fq,r denote
the routing features of the candidate occupying that position and cq the query representation. A
position-wise scoring network with shared parameters combines the candidate features, the query
representation, and the mean context of the valid candidate set:
ℓq,r = Hs
⎛
⎝Cs(fq,r) + Qs(cq) +
1
|Vq|
∑︂
j∈Vq
Cs(fq,j)
⎞
⎠,
pq = MaskedSoftmaxVq(ℓq),
(7)
here, Vq indexes the valid candidate positions in the complete Stage-1 ranking, and pq,r estimates the
probability that the ground-truth molecule occupies position r. The refinement depth Kq is the length

## Page 5

Predicted rank CDF(�1)
�
1.0
0.0
��
��= ��
1
…
12
13
…
��
 LOCAL utilit�   ��
FRAG �������   ��
��,��
Predicted Gain 
��,�(��)
Cost: ��,�(��)
Gain − Cost penalty ≥ Threshold  ?
��,�= � ��,�(��) −����,�(��) ≥��  , �∈{�, �}
Global Retrieval
Illustrative queries
��
��
��
��
...
12
1
1
BOTH
1
0
LOCAL
26
0
0
NONE
75
0
1
FRAG
��,�
��,�
��
��
�2
�3
�4
Query
Activated Evidence
pre-execution state
Evidence Router
Scope Router
�
F
��
Cost-Aware Hierarchical Evidence Routing
  ��,�= 1     ��,�= 1
Figure 3: Cost-aware hierarchical evidence routing. The Scope Router selects a query-dependent
refinement prefix, after which the Evidence Router activates LOCAL and FRAG according to their
predicted marginal utilities and execution costs.
of the shortest prefix whose cumulative probability reaches a threshold γ. This prefix determines the
candidates eligible for structural refinement, while all candidates remain in the final ranking:
Kq = min
{︄
k ∈{1, . . . , Nq} :
k
∑︂
r=1
pq,r ≥γ
}︄
.
(8)
Scope-conditioned evidence utility. Let E = {L, F} denote LOCAL and FRAG. For an expert
subset S ⊆E evaluated within a prefix of length K, let rq(S; K) denote the ground-truth molecule’s
rank over the complete candidate set and define Uq(S; K) = 1/rq(S; K). The target utility of expert
e averages its contribution when used alone and when added to the other expert:
ϕq,e(K) = 1
2
[︁
Uq({e}; K) −Uq(∅; K) + Uq(E; K) −Uq(E \ {e}; K)
]︁
.
(9)
An expert-specific router predicts this utility from the retrieval state available before structural
evidence execution:
ˆ︁ϕq,e(K) = Re(xq,K),
e ∈E,
(10)
where xq,K summarizes the query representation, the Stage-1 ranking state, and the evidence avail-
ability within the prefix.
Cost-aware expert selection. Let ve
q,i ∈{0, 1} indicate whether candidate mi has valid inputs
for expert e. For a prefix of length K, the number of eligible candidates and the corresponding
normalized execution cost are:
nq,e(K) =
∑︂
i:ρq(i)≤K
ve
q,i,
˜︁Cq,e(K) =
nq,e(K)ce
Nq(cL + cF ),
(11)
where ce is the measured per-pair execution cost of expert e. The denominator defines a query-specific
reference for applying both expert costs to the complete candidate set. Expert activation follows:
aq,e = I
[︂
ˆ︁ϕq,e(Kq) −λe ˜︁Cq,e(Kq) ≥δe
]︂
.
(12)
Here, λe controls the cost penalty, while δe is the activation threshold on the cost-adjusted utility.
Local structural matching. LOCAL establishes a soft correspondence between spectral peaks and
molecular structural regions. Let p′
q,u and u′
i,v denote the projected representations of peak u and
structural region v, respectively. Their pairwise affinity is:
Ai,uv = (p′
q,u)⊤u′
i,v.
(13)
Dustbin entries augment the affinity matrix, allowing unmatched peaks and molecular regions under
the partial-matching formulation common in optimal-transport matching (Sarlin et al., 2020). An
entropy-regularized optimal-transport layer (Peyr´e & Cuturi, 2019) produces the transport plan:
Pi = Sinkhornε
(︂
˜︁Ai; µq, νi
)︂
,
(14)

## Page 6

where ˜︁Ai is the dustbin-augmented affinity matrix and µq and νi are the peak and region marginals.
Matched and unmatched transport mass and affinity statistics yield the candidate-level score:
sL
i = w⊤
Lt(Pi, ˜︁Ai) + bL
τL
.
(15)
t collects transport and affinity statistics; wL and bL are readout parameters; τL controls score scale.
Fragmentation-path matching. FRAG evaluates whether candidate-specific fragmentation paths are
supported by the observed spectrum. Theoretical fragment and neutral-loss masses are matched to
observed peaks under a combined absolute and relative tolerance:
|mobs −mtheo| ≤max (ϵabs, ϵrel|mtheo|) ,
(16)
where ϵabs and ϵrel denote the absolute and relative mass tolerances. The resulting matching features
are first aggregated within each fragmentation path and then pooled across valid paths:
sF
i = Fcand
(︂
TopPathPool {Fpath (xi,p, Pool{xi,p,c}c)}p
)︂
,
(17)
where xi,p describes the parent-fragment evidence of path p and xi,p,c describes the corresponding
descendant-fragment evidence.
Selective score fusion. For each query, global scores are standardized over all candidates in Cq.
Expert scores are standardized over the evaluated candidates using query-specific moments shrunk
toward frozen Train-OOF reference statistics. The final score is:
Si = ˜︁sG
i + I[ρq(i) ≤Kq]
∑︂
e∈E
aq,eve
q,iβe˜︁se
i,
(18)
where βe is the fusion weight of expert e. Evaluated candidate–expert pairs contribute score correc-
tions, and all candidates remain in the final ranking.
3.5
TRAINING AND CALIBRATION
MS-CHER is trained sequentially. We first pretrain the molecular encoder using the structure-aware
objective in Section 3.2. The Stage-1 retriever is then optimized with listwise cross-entropy and a
hard-negative margin loss, while LOCAL and FRAG are trained independently with their retrieval
objectives. These modules are frozen for router training. Molecule-grouped Train-OOF expert scores
provide normalization statistics and, combined with validation-selected fusion weights, yield the
counterfactual rankings used to compute the marginal-utility targets in Eq. (9). The Scope Router is
trained with cross-entropy on the ground-truth Stage-1 position, while the Evidence Routers regress
these utility targets using SmoothL1 loss. Routing thresholds and cost weights are calibrated on a
validation subset. The models and calibration parameters remain fixed during testing.
4
EXPERIMENTS
4.1
EXPERIMENTAL SETTINGS
Datasets and evaluation metrics. We evaluate MS-CHER on three public MS/MS benchmarks:
MassSpecGym (Bushuiev et al., 2024), NPLIB1 (D¨uhrkop et al., 2021), and SpectraVerse (Gupta
et al., 2026). On MassSpecGym, a general MS/MS-based molecular discovery benchmark, we
evaluate precursor-mass- and molecular-formula-constrained candidate retrieval. NPLIB1 is a natural-
product-oriented MS/MS dataset introduced for CANOPUS (D¨uhrkop et al., 2021); we use its
complete, untruncated formula-based candidate lists. SpectraVerse is a large-scale curated MS/MS
collection integrating spectra from multiple public repositories; we evaluate precursor-mass- and
molecular-formula-constrained retrieval.
We evaluate retrieval performance using Hit@k for k ∈{1, 5, 20} and mean reciprocal rank (MRR).
Given the ground-truth rank rq of query q among its candidate set and the total number of test queries
Q, the metrics are defined as:
Hit@ k = 100
Q
Q
∑︂
q=1
I[rq ≤k],
MRR = 100
Q
Q
∑︂
q=1
1
rq
.
(19)

## Page 7

Baselines. We compare MS-CHER with representative MS/MS retrieval methods. We include
Random, FFN, DeepSets, and DeepSets with Fourier features from MassSpecGym (Bushuiev et al.,
2024), as well as JESTR (Kalia et al., 2025), MVP (Zhou Chen & Hassoun, 2026), MIST (Goldman
et al., 2023), and FLARE (Zhou Chen et al., 2026). Following the leakage-aware protocol of
MassSpecGym v1.5 (Liu et al., 2026), methods in the mass setting do not use the query’s ground-
truth molecular formula. Therefore, methods relying on formula information are evaluated only
under the formula setting. MIST and FLARE are reported for formula retrieval, while MVP adopts
BinnedSpec and FormSpec for mass and formula retrieval, respectively. All baselines are evaluated
under the same candidate-set construction and evaluation protocol per benchmark. We estimate
95% confidence intervals using 20,000 bootstrap resamples; complete results for three datasets are
provided in Appendix B.
Training setup and efficiency measurement. The molecular encoder is initialized through structure-
aware pretraining on the filtered molecule set from MassSpecGym v1.5 (Liu et al., 2026). Model
selection and cost calibration use validation data only, and parameters are frozen before test evaluation.
Evidence runtime is measured after GPU synchronization, following one warm-up run and three
repetitions; we report the median wall-clock time per query. The timed interval covers LOCAL and
FRAG evidence evaluation and excludes Stage-1 retrieval, routing, and score fusion. Experiments use
two NVIDIA GeForce RTX 4090 GPUs with 24 GB memory each.
4.2
MAIN RETRIEVAL RESULTS
Table 1 shows that MS-CHER achieves the best results across all reported metrics on MassSpecGym.
Under the mass setting, MS-CHER reaches 30.88% Hit@1 and 44.36% MRR, exceeding MVP by
18.65 and 23.12 percentage points, respectively. The consistent improvements in Hit@5 and Hit@20
indicate better overall candidate ordering. Under the formula setting, MS-CHER achieves 23.47%
Hit@1 and 36.69% MRR, improving over FLARE by 1.26 and 1.37 percentage points.
Table 1: MassSpecGym retrieval results under mass and formula settings. Each column’s best
result is bolded; the second-best is underlined. Dashes indicate protocol-incompatible results.
mass
formula
Method
Hit@1
Hit@5
Hit@20
MRR
Hit@1
Hit@5
Hit@20
MRR
Random
0.43
1.94
8.06
2.43
3.02
11.44
27.96
8.40
FFN
1.56
7.29
21.54
5.76
4.85
14.51
30.54
10.57
DeepSets
1.65
6.45
19.96
5.46
4.55
14.75
30.15
10.41
DeepSets + Fourier
3.49
11.45
27.34
8.65
5.86
15.64
34.40
11.91
JESTR
11.87
27.96
51.23
20.77
12.50
32.27
57.60
22.77
MVP
12.23
29.27
50.97
21.24
11.33
31.43
62.30
22.05
MIST
–
–
–
–
10.53
24.66
47.04
18.35
FLARE
–
–
–
–
22.21
49.95
75.12
35.32
MS-CHER
30.88
59.90
81.82
44.36
23.47
51.54
75.90
36.69
To assess cross-dataset transfer, we directly evaluate the trained models on SpectraVerse and NPLIB1
without additional training or fine-tuning. Despite the distribution shift, MS-CHER maintains strong
performance on SpectraVerse(Table 2). MS-CHER achieves the highest scores across all metrics in
the mass setting. Its Hit@1 and MRR exceed the strongest baseline, DeepSets with Fourier features,
by 10.12 and 13.50 percentage points. In the formula setting, MS-CHER obtains the highest MRR
with competitive Hit@1. These results indicate MS-CHER maintains strong retrieval performance
under a shifted candidate distribution.
4.3
ABLATION STUDIES
Effect of Stage-2 Refinement. We evaluate the overall contribution of the Stage-2 refinement
pipeline. Stage-1 ranks candidates using the global compatibility score sG
i , whereas the complete
MS-CHER model performs query-dependent structural refinement through hierarchical evidence

## Page 8

Table 2: SpectraVerse retrieval results under mass and formula settings. Each column’s best
result is bolded; the second-best is underlined. Dashes indicate protocol-incompatible results.
mass
formula
Method
Hit@1
Hit@5
Hit@20
MRR
Hit@1
Hit@5
Hit@20
MRR
Random
0.67
2.95
9.44
2.72
1.07
4.58
12.56
3.71
FFN
3.79
11.35
23.87
8.35
3.94
13.13
26.52
9.28
DeepSets
4.94
13.40
27.46
10.03
5.19
15.26
29.91
11.06
DeepSets + Fourier
19.25
31.78
47.21
25.92
19.41
32.93
48.73
26.53
JESTR
3.03
7.80
19.76
6.62
3.30
8.88
21.94
7.32
MVP
6.98
19.56
35.75
13.67
3.04
11.76
28.46
8.38
MIST
–
–
–
–
31.17
39.18
46.75
35.16
FLARE
–
–
–
–
16.65
37.71
56.29
26.68
MS-CHER
29.37
50.79
66.11
39.42
29.67
49.91
66.52
39.36
routing and selective LOCAL/FRAG evaluation. Both variants share the same candidate sets and
frozen Stage-1 model, allowing the comparison to isolate the contribution of the refinement pipeline.
As shown in Table 3, adding Stage-2 structural refinement improves Hit@1 by 12.96 and 8.80
percentage points under the mass and formula settings, respectively, while MRR increases by 14.65
and 11.51 points. Consistent improvements in Hit@5 and Hit@20 show that the benefits extend
beyond first-position identification to recovering correct molecules within larger candidate shortlists.
These gains demonstrate that Stage-2 provides discriminative structural evidence beyond global
compatibility, substantially improving the initial candidate ordering under both retrieval settings.
Table 3: Effect of Stage-2 refinement on MassSpecGym. Bold values indicate better performance.
mass
formula
Method
Hit@1
Hit@5
Hit@20
MRR
Hit@1
Hit@5
Hit@20
MRR
Stage-1
17.92
42.50
65.77
29.71
14.67
35.47
59.83
25.18
MS-CHER
30.88
59.90
81.82
44.36
23.47
51.54
75.90
36.69
Analysis of Hierarchical Routing. This ablation examines how candidate-scope and evidence-type
selection contribute to the trade-off between retrieval performance and evidence-execution cost. By
removing each router separately, we assess its role. All variants share the same frozen Stage-1 model,
structural experts, and score-fusion parameters. w/o Scope Router sets Kq = Nq while retaining the
Evidence Router. w/o Evidence Router retains the query-dependent scope but evaluates all eligible
LOCAL and FRAG evidence pairs within that scope. Full-Eval removes both routing decisions by
setting Kq = Nq and evaluating all eligible candidate–expert pairs.
Table 4: Ablation of hierarchical routing policies on MassSpecGym. Bold indicates the best
retrieval score or lowest evidence-execution cost. Second-best values are underlined.
Setting
Method
Hit@1 Hit@5 Hit@20 MRR Relative Runtime Evidence s/query
Mass
w/o Scope Router
29.89
58.72
81.62
43.29
0.2502
0.2085
w/o Evidence Router 30.71
60.13
82.22
44.38
0.5405
0.4504
Full-Eval
30.50
60.14
82.60
44.30
1.0000
0.8334
MS-CHER
30.88
59.90
81.82
44.36
0.2076
0.1730
Formula
w/o Scope Router
23.07
51.10
76.34
36.32
0.2140
0.0954
w/o Evidence Router 23.15
51.62
76.46
37.36
0.7988
0.3561
Full-Eval
23.70
51.77
76.92
36.99
1.0000
0.4458
MS-CHER
23.47
51.54
75.90
36.69
0.1760
0.0785

## Page 9

Hit@1
Hit@5
Hit@20
MRR
0
20
40
60
80
Score (%)
30.50
60.14
82.60
44.30
30.88
59.90
81.82
44.36
(a) MassSpecGym · mass
Full-Eval
MS-CHER
0.0
0.5
1.0
Relative time
1.000×
0.208×
−79.2%
(b) Evidence runtime
Hit@1
Hit@5
Hit@20
MRR
0
20
40
60
80
Score (%)
23.70
51.77
76.92
36.99
23.47
51.54
75.90
36.69
(c) MassSpecGym · formula
Full-Eval
MS-CHER
0.0
0.5
1.0
Relative time
1.000×
0.176×
−82.4%
(d) Evidence runtime
Full-Eval
MS-CHER
Figure 4: Full-Eval and MS-CHER retrieval performance and measured evidence-execution
runtime on MassSpecGym. Runtime is normalized to setting-specific Full-Eval.
Table 4 shows that removing the Scope Router lowers Hit@1 and MRR while increasing evidence
runtime in both settings, supporting query-dependent scope selection within the joint routing policy.
Removing the Evidence Router substantially increases runtime and improves Hit@5, Hit@20, and
MRR, but slightly lowers Hit@1. Thus, selective activation reduces evidence runtime at the expense
of some ranking metrics, rather than uniformly improving retrieval. The Scope Router determines
where refinement occurs, while the Evidence Router selects which structural evidence to evaluate.
Together, they yield the lowest evidence runtime among the compared variants in both settings, while
retaining retrieval performance close to Full-Eval.
Figure 4 compares MS-CHER with exhaustive evidence evaluation. Relative to Full-Eval, MS-
CHER changes Hit@1 by +0.38 and −0.23 percentage points under the mass and formula settings,
respectively, while using 0.2076× and 0.1760× of its measured evidence-execution runtime. The
MRR differences are +0.06 and −0.30 points. Thus, MS-CHER retains retrieval performance close
to Full-Eval while substantially reducing the time spent evaluating structural evidence. These findings
suggest that the ranking benefits of structural evidence can largely be retained without exhaustive
evaluation of every candidate–expert pair. By jointly adapting the refinement scope and expert
activation to each query, MS-CHER allocates structural computation according to expected ranking
benefits and execution costs, enabling more efficient use of fine-grained evidence for molecule
retrieval.
5
CONCLUSION
We presented MS-CHER, a two-stage molecular retrieval framework that enhances global spectrum–
molecule matching with query-adaptive structural evidence refinement. By integrating complementary
evidence from local structural matching and fragmentation-path matching, MS-CHER improves
retrieval accuracy beyond global similarity modeling. Cost-Aware Hierarchical Evidence Routing fur-
ther enables efficient evidence utilization by adaptively allocating refinement computation according
to ranking benefits and costs.
Experiments across multiple benchmarks demonstrate strong retrieval performance, while the
MassSpecGym analysis shows that hierarchical routing retains performance close to exhaustive
refinement with substantially lower evidence-execution cost. These results highlight the effectiveness
of combining structural evidence with adaptive computation for scalable molecular retrieval. Future
extensions may incorporate richer molecular evidence sources and further improve robustness under
challenging retrieval scenarios with incomplete or ambiguous structural information.

## Page 10

AI USE STATEMENT
During the preparation of this manuscript, we used generative AI tools to assist with language
editing and translation, literature discovery, manuscript organization, and the presentation of the
proposed methodology. We also used these tools to obtain feedback on experimental design and
result interpretation, and to assist with code debugging and implementation verification. All such
outputs were treated as suggestions rather than authoritative results.
The final methodological choices, experimental protocols, and scientific claims were determined
by the authors. All reported experiments and numerical results were produced from the authors’
implementations, and AI-assisted interpretations, citations, and manuscript content were reviewed
and verified before inclusion. We take full responsibility for the accuracy, originality, and integrity of
the submitted work.
REPRODUCIBILITY STATEMENT
To facilitate reproducibility, we provide detailed descriptions of the proposed framework, training
procedures, and evaluation protocols in the main paper and supplementary material. The appendix
includes additional implementation details, dataset processing information, experimental settings,
and ablation configurations. All experiments are conducted using publicly available datasets, includ-
ing MassSpecGym, NPLIB1, and SpectraVerse, following the corresponding evaluation protocols
described in the paper. The released resources will include the necessary components for reproducing
the reported results, including model training, inference, and performance evaluation.

## Page 13

A
ADDITIONAL METHOD AND EVALUATION DETAILS
A.1
MOLECULAR PRETRAINING
Structure-aware target construction. For each molecular graph, one connected target region is
sampled at each training epoch using a structure-aware priority. The molecular core is defined by
the Murcko scaffold; when no valid scaffold is available, a compact graph-center region is used as a
fallback. We first sample an eligible non-core branch connected to the core through a single boundary
bond. If no such branch exists, a valid ring system is selected after merging rings that share atoms.
When neither structural target is available, a connected region is generated by breadth-first expansion
from a randomly selected atom. The resulting target is required to be a proper subset of the molecular
graph. The sampling policy is summarized in Table 5.
Table 5: Structural target sampling used for molecular pretraining.
Priority
Target type
Construction
1
Branch
Eligible single-attachment non-core branch
2
Ring
Valid merged ring system
3
Connected region
Random connected 2–6 atom region
4
None
Regional prediction objective is skipped
After sampling target T, its atoms and incident edges are removed to form the context graph
C = G[V \ T]. Context-side atoms adjacent to T provide the attachment representation, while
the removed boundary bonds provide complementary bond information. These representations are
combined with the global context representation and the target-type embedding by the predictor
described in the main paper. Unlike random atom masking, this construction requires prediction of a
coherent missing structural region from the remaining molecular context.
Pretraining objectives. In addition to the regional latent-prediction objective Ltarget defined in the
main paper, we employ global latent prediction, masked atom recovery, masked bond recovery, and
variance–covariance regularization. The global objective predicts the EMA representation pooled
over the complete molecule. Atom and bond recovery randomly mask 15% of the corresponding
inputs and reconstruct their original classes using cross-entropy supervision. The variance and
covariance terms regularize batch-level global predictions by encouraging sufficient variation across
representation dimensions while suppressing redundant cross-dimensional correlation.
The complete molecular pretraining objective is
Lpre = Ltarget + λgLglobal + λaLatom + λbLbond + λvLvar + λcLcov.
(20)
The fixed loss weights used throughout pretraining are reported in Table 6.
Table 6: Loss weights used for molecular pretraining.
Term
Target
Global
Atom
Bond
Var.
Cov.
Weight
1.00
0.20
0.25
0.25
0.05
0.01
A.2
GLOBAL RETRIEVAL AND STRUCTURAL EVIDENCE
Stage-1 training. For query q, let i⋆denote the ground-truth candidate index. Stage-1 combines
candidate-level listwise cross-entropy with a hard-negative margin loss:
LG
list = −log
exp(sG
i⋆)
∑︁Nq
j=1 exp(sG
j )
,
LG
margin =
1
|Hq|
∑︂
j∈Hq
max
(︁
0, m −sG
i⋆+ sG
j
)︁
.
(21)
Here, Hq contains the indices of the 16 highest-scoring negative candidates, and m = 0.1. The
training objective is LG = LG
list + 0.2 LG
margin.

## Page 14

LOCAL evidence. LOCAL uses a deterministic dictionary of overlapping structural regions compris-
ing the whole molecule, the molecular core, boundary anchors, connected non-core branches, ring
components, and single-atom fallback regions. Regions are retained in a fixed priority order up to the
specified capacity. Each token is obtained by mean-pooling the corresponding atom representations
from the frozen molecular encoder and applying ℓ2 normalization.
The dustbin-augmented transport plan is summarized by matched affinity, matched assignment mass,
unmatched peak mass, and unmatched region mass. These four statistics form ti = t(Pi, ˜︁Ai) used
by the LOCAL scoring function. LOCAL is trained with bidirectional spectrum–molecule contrastive
supervision and candidate-level listwise ranking:
LL = 1
2
[︁
CE(S, I) + CE(S⊤, I)
]︁
+ 0.5 LL
list,
(22)
where S is the batch spectrum–molecule score matrix, I specifies the matched pairs, and LL
list is the
listwise loss over query-specific candidates.
FRAG evidence. FRAG constructs candidate fragmentation paths through two successive bond
cleavages. Eligible bonds are non-aromatic single bonds outside rings, and each cleavage must
divide the current graph into exactly two connected components. Both components from the first
cleavage are considered as first-step fragments, within which a second cleavage generates descendant
fragments. Bonds involving heteroatoms and terminal substituents receive higher priority, followed
by stable structural tie-breaking.
For each fragment, matching descriptors summarize direct fragment-ion support, neutral-loss support,
their joint evidence, matching coverage, mass accuracy, and high-intensity peak support. Mass
matching follows Eq. (16), using an absolute tolerance of 0.02 Da and a relative tolerance of 20 ppm.
Descendant evidence is aggregated within each first-step branch and combined with parent-fragment
evidence and acquisition information. A learned scorer then selects and pools the highest-scoring
paths to obtain the candidate-level FRAG score.
The FRAG ranking objective is listwise cross-entropy over candidates with valid fragmentation
evidence:
LF = −log
exp(sF
i⋆)
∑︁
j: mj∈CF
q exp(sF
j ),
(23)
where CF
q denotes the valid candidate set for FRAG.
A.3
ROUTER SUPERVISION AND CALIBRATION
The training split is partitioned into five folds grouped by molecular identity, with all spectra associated
with the same molecule assigned to the same fold. LOCAL and FRAG are trained on four folds and
evaluated on the held-out fold to obtain Train-OOF expert scores for router supervision. The final
experts used for validation and testing are refitted on the complete training split. Stage-1 remains
frozen during router training.
For each training query and sampled refinement depth, we construct counterfactual rankings using
no expert, LOCAL only, FRAG only, and both experts. Ground-truth ranks are computed over the
complete candidate set and converted into marginal-utility targets using Eq. (9). The Scope Router
uses cross-entropy supervision on the ground-truth Stage-1 position, while the Evidence Routers
regress these utility targets using SmoothL1 loss. Routing inputs comprise query features, Stage-1
ranking statistics, prefix statistics, and evidence availability. These inputs are available before expert
execution and contain neither expert scores nor ground-truth ranks.
Table 7 summarizes the principal training settings, and Table 8 provides the router architecture and
additional optimization settings. The mass and formula settings use identical router architectures, loss
weights, and training configurations. LOCAL and FRAG have separate utility-prediction networks
with the same architecture.
The validation split is divided into non-overlapping selection and calibration subsets. The selection
subset is used to select fusion weights and router checkpoints. Fusion weights are fixed before
constructing counterfactual training targets. Expert-score normalization uses query-specific moments
shrunk toward frozen Train-OOF reference statistics with a pseudocount of 4.

## Page 15

Table 7: Principal training settings. Router training settings are identical for mass and formula.
Component
Learning rate
Batch size
Training duration
Stage-1
3 × 10−4
≤20,000 steps
LOCAL
2 × 10−4
8
1,500 steps
FRAG
2 × 10−4
4
1,500 steps
Routers
3 × 10−4
64
6 epochs
Table 8: Router architecture and additional training settings shared by mass and formula.
Configuration
Value
Candidate / query / evidence-state dimensions
5 / 27 / 61
Scope candidate encoder
5 →128 →128
Scope query projection
27 →128
Scope position scorer
128 →128 →1
Each expert-utility network
61 →256 →128 →1
Dropout rate
0.1
Scope / LOCAL-utility / FRAG-utility loss weights
1.0 / 1.0 / 1.0
Weight decay
0.01
Gradient clipping threshold
5.0
Training precision
bfloat16
The calibration subset is used to measure per-pair expert costs and select an accuracy–cost operating
point. Among the evaluated routing policies, we choose the one with the lowest mean normalized
cost of activated evidence subject to calibration decreases of at most 0.25 percentage points in Hit@1
and MRR and 0.50 percentage points in Hit@5 relative to Full-Eval. These tolerances govern policy
selection on the calibration subset and do not guarantee test performance. Model weights, fusion
weights, reference normalization statistics, measured cost coefficients, and routing-policy parameters
are frozen before test evaluation.
A.4
INFERENCE AND RUNTIME MEASUREMENT
Algorithm 1 summarizes inference. The refinement scope and expert activations are determined
before structural evidence execution. Activated experts evaluate only candidates with valid inputs
inside the selected prefix, and their standardized scores contribute corrections according to Eq. (18).
All remaining candidates retain their standardized global scores and participate in the final ranking.
If neither expert is activated, the Stage-1 ordering is preserved.
Evidence runtime is measured using wall-clock timing with GPU synchronization before and after
the timed interval. Following one warm-up run, we perform three timed repetitions and report the
median duration divided by the number of evaluated queries. The timed interval covers LOCAL and
FRAG evidence evaluation. Relative evidence runtime is the ratio of the measured per-query evidence
time to that of Full-Eval under the same candidate setting. Full-Eval evaluates both experts over
all valid candidate–expert pairs in the complete candidate set. This runtime ratio is computed from
actual execution times, whereas the normalized cost in Eq. (11) is an estimate used for routing and
policy selection. The reported runtime savings therefore concern structural-evidence evaluation.
B
ADDITIONAL EXPERIMENTAL RESULTS
B.1
DATASET DETAILS
MassSpecGym and SpectraVerse are evaluated under both precursor-mass and molecular-formula
constraints. For NPLIB1, we use the complete formula-based candidate lists without truncation
and do not evaluate a separate mass setting. Table 9 summarizes dataset statistics and average
candidate-set sizes.

## Page 16

Algorithm 1 MS-CHER inference
Require: Query q, candidate set Cq, frozen models and calibration parameters
Ensure: Final ranking over Cq
1: Compute global scores and Stage-1 rank positions ρq(i)
2: Standardize global scores; initialize Si ←˜︁sG
i
3: Select prefix length Kq using Eq. (8)
4: Construct the pre-execution state xq,Kq
5: Predict expert utilities ˆ︁ϕq,e(Kq) for e ∈{L, F}
6: for all e ∈{L, F} do
7:
Jq,e ←{i : ρq(i) ≤Kq, ve
q,i = 1}
8:
Compute ˜︁Cq,e(Kq) using Eq. (11)
9:
Determine aq,e using Eq. (12)
10: end for
11: for all e ∈{L, F} do
12:
if aq,e = 1 and Jq,e̸ = ∅then
13:
Evaluate and standardize expert scores on Jq,e
14:
Si ←Si + βe˜︁se
i for i ∈Jq,e
15:
end if
16: end for
17: return All candidates sorted by decreasing Si
Table 9: Dataset statistics and candidate-set configurations. Dashes indicate settings not evaluated.
Dataset
# Spectra
# Structures
Avg. cand. (Mass)
Avg. cand. (Formula)
MassSpecGym
231,104
28,936
252.85
212.06
NPLIB1
8,203
7,130
–
2,207.70
SpectraVerse
488,797
44,304
3,075.41
1,440.05
B.2
COMPLETE RESULTS
Evaluation and bootstrap confidence intervals. Tables 10, 11, and 12 report the complete results
for 41 method–setting configurations across MassSpecGym, NPLIB1, and SpectraVerse. Each entry
contains a point estimate and a 95% confidence interval obtained from 20,000 bootstrap resamples.
Hit@1, Hit@5, Hit@20, and MRR are reported as percentages, with higher values indicating better
retrieval performance. These metrics include queries with empty retrieval outputs, which are counted
as failures. Bold and underlined retrieval scores indicate the best and second-best point estimates
within each setting; these markings do not denote statistical significance. Across the five dataset–
setting combinations, MS-CHER achieves the highest point estimates on 15 of the 20 retrieval
metrics. The gains are particularly pronounced under mass constraints, while performance remains
competitive under formula constraints: MS-CHER leads all four metrics on MassSpecGym and three
on SpectraVerse, and ranks second in all three Hit metrics on NPLIB1. These results support the
effectiveness of MS-CHER across multiple benchmarks and candidate-set configurations.
B.3
ABLATION STUDIES
Structural Evidence Ablation. Table 13 compare Stage-1 with LOCAL only, FRAG only, and both
experts to examine the contribution of structural evidence. These comparisons use the same frozen
Stage-1 model, expert parameters, candidate sets, and fusion weights. Evidence is evaluated over the
complete candidate scope without routing; Full-Eval applies both experts to all valid candidate–expert
pairs. This separates the ranking contribution of the evidence sources from the execution policy
examined in the main paper.
Both evidence sources improve Stage-1 retrieval, with FRAG providing the larger gains. Combining
LOCAL with FRAG further increases Hit@1 by 0.95 and 0.58 percentage points under the mass and
formula settings, respectively, and increases MRR by 1.29 and 0.67 points. Full-Eval also obtains the
highest Hit@5 and Hit@20 among these configurations. These results identify FRAG as the main
source of the structural-refinement gains, with LOCAL providing additional ranking information.

## Page 17

Table 10: Complete results on MassSpecGym. Each cell reports a point estimate with its 95%
bootstrap confidence interval in brackets.
Method
Hit@1 (%)
Hit@5 (%)
Hit@20 (%)
MRR (%)
mass
Random
0.43 [0.34, 0.53]
1.94 [1.74, 2.15]
8.06 [7.66, 8.46]
2.43 [2.32, 2.55]
FFN
1.56 [1.38, 1.75]
7.29 [6.90, 7.67]
21.54 [20.94, 22.15]
5.76 [5.55, 5.97]
DeepSets
1.65 [1.46, 1.84]
6.45 [6.09, 6.82]
19.96 [19.37, 20.55]
5.46 [5.24, 5.67]
DeepSets + Fourier
3.49 [3.22, 3.75]
11.45 [10.98, 11.92]
27.34 [26.68, 28.00]
8.65 [8.36, 8.94]
JESTR
11.87 [11.38, 12.35]
27.96 [27.28, 28.62]
51.23 [50.49, 51.98]
20.77 [20.29, 21.24]
MVP
12.23 [11.75, 12.72]
29.27 [28.60, 29.94]
50.97 [50.23, 51.70]
21.24 [20.75, 21.72]
MS-CHER
30.88 [30.20, 31.58]
59.90 [59.16, 60.61]
81.82 [81.24, 82.39]
44.36 [43.77, 44.94]
formula
Random
3.02 [2.77, 3.28]
11.44 [10.98, 11.92]
27.96 [27.30, 28.63]
8.40 [8.12, 8.68]
FFN
4.85 [4.54, 5.18]
14.51 [14.00, 15.03]
30.54 [29.87, 31.22]
10.57 [10.23, 10.91]
DeepSets
4.55 [4.25, 4.86]
14.75 [14.23, 15.28]
30.15 [29.48, 30.83]
10.41 [10.09, 10.74]
DeepSets + Fourier
5.86 [5.52, 6.21]
15.64 [15.11, 16.19]
34.40 [33.69, 35.10]
11.91 [11.56, 12.28]
JESTR
12.50 [12.01, 12.99]
32.27 [31.58, 32.96]
57.60 [56.87, 58.33]
22.77 [22.29, 23.24]
MVP
11.33 [10.86, 11.80]
31.43 [30.75, 32.12]
62.30 [61.58, 63.00]
22.05 [21.59, 22.50]
MIST
10.53 [10.08, 10.98]
24.66 [24.04, 25.30]
47.04 [46.30, 47.78]
18.35 [17.90, 18.80]
FLARE
22.21 [21.60, 22.82]
49.95 [49.21, 50.69]
75.12 [74.48, 75.74]
35.32 [34.77, 35.87]
MS-CHER
23.47 [22.84, 24.10]
51.54 [50.80, 52.28]
75.90 [75.27, 76.53]
36.69 [36.13, 37.25]
Table 11:
Complete results on SpectraVerse. Each cell reports a point estimate with its 95%
bootstrap confidence interval in brackets.
Method
Hit@1 (%)
Hit@5 (%)
Hit@20 (%)
MRR (%)
mass
Random
0.67 [0.60, 0.74]
2.95 [2.81, 3.09]
9.44 [9.19, 9.69]
2.72 [2.64, 2.80]
FFN
3.79 [3.63, 3.95]
11.35 [11.09, 11.62]
23.87 [23.52, 24.22]
8.35 [8.18, 8.52]
DeepSets
4.94 [4.77, 5.13]
13.40 [13.12, 13.69]
27.46 [27.09, 27.83]
10.03 [9.84, 10.22]
DeepSets + Fourier
19.25 [18.92, 19.58]
31.78 [31.40, 32.17]
47.21 [46.79, 47.63]
25.92 [25.60, 26.23]
JESTR
3.03 [2.89, 3.17]
7.80 [7.58, 8.02]
19.76 [19.42, 20.09]
6.62 [6.47, 6.78]
MVP
6.98 [6.77, 7.19]
19.56 [19.22, 19.88]
35.75 [35.35, 36.15]
13.67 [13.45, 13.89]
MS-CHER
29.37 [28.99, 29.74]
50.79 [50.37, 51.20]
66.11 [65.72, 66.51]
39.42 [39.08, 39.77]
formula
Random
1.07 [0.99, 1.16]
4.58 [4.41, 4.76]
12.56 [12.28, 12.84]
3.71 [3.61, 3.81]
FFN
3.94 [3.78, 4.10]
13.13 [12.85, 13.41]
26.52 [26.16, 26.88]
9.28 [9.11, 9.46]
DeepSets
5.19 [5.01, 5.38]
15.26 [14.96, 15.56]
29.91 [29.53, 30.30]
11.06 [10.86, 11.26]
DeepSets + Fourier
19.41 [19.07, 19.73]
32.93 [32.54, 33.32]
48.73 [48.32, 49.16]
26.53 [26.21, 26.84]
JESTR
3.30 [3.15, 3.45]
8.88 [8.64, 9.11]
21.94 [21.59, 22.28]
7.32 [7.16, 7.48]
MVP
3.04 [2.90, 3.19]
11.76 [11.50, 12.03]
28.46 [28.08, 28.83]
8.38 [8.23, 8.54]
MIST
31.17 [30.78, 31.56]
39.18 [38.78, 39.59]
46.75 [46.34, 47.16]
35.16 [34.79, 35.53]
FLARE
16.65 [16.34, 16.96]
37.71 [37.31, 38.12]
56.29 [55.88, 56.71]
26.68 [26.39, 26.98]
MS-CHER
29.67 [29.29, 30.05]
49.91 [49.49, 50.33]
66.52 [66.13, 66.92]
39.36 [39.01, 39.72]

## Page 18

Table 12:
Complete results on NPLIB1 under the formula setting. Each cell reports a point
estimate with its 95% bootstrap confidence interval in brackets.
Method
Hit@1 (%)
Hit@5 (%)
Hit@20 (%)
MRR (%)
Random
1.83 [0.98, 2.81]
7.81 [6.10, 9.65]
16.85 [14.29, 19.41]
5.35 [4.32, 6.45]
FFN
1.71 [0.85, 2.69]
8.91 [6.96, 10.87]
20.15 [17.46, 22.83]
5.60 [4.61, 6.68]
DeepSets
1.83 [0.98, 2.81]
9.52 [7.57, 11.60]
18.68 [16.00, 21.37]
5.82 [4.77, 6.96]
DeepSets + Fourier
10.74 [8.67, 12.94]
24.05 [21.25, 26.98]
38.10 [34.80, 41.39]
17.39 [15.27, 19.57]
JESTR
8.42 [6.59, 10.38]
25.76 [22.71, 28.82]
43.96 [40.66, 47.37]
17.06 [15.12, 19.07]
MVP
13.43 [11.11, 15.75]
36.63 [33.33, 39.93]
61.42 [58.00, 64.71]
24.97 [22.74, 27.26]
MIST
35.41 [32.11, 38.71]
59.83 [56.41, 63.13]
76.68 [73.75, 79.49]
46.61 [43.68, 49.44]
FLARE
31.38 [28.33, 34.55]
70.45 [67.28, 73.50]
88.64 [86.45, 90.72]
48.55 [46.00, 51.13]
MS-CHER
32.36 [29.18, 35.53]
62.39 [59.10, 65.69]
81.68 [79.00, 84.25]
46.11 [43.40, 48.82]
Table 13: Structural evidence ablation on MassSpecGym. All metrics are reported in percent. Bold
values indicate the best result within each setting.
Setting
Configuration
Hit@1 (%) Hit@5 (%) Hit@20 (%) MRR (%)
Mass
Stage-1
17.92
42.50
65.77
29.71
Stage-1 + LOCAL
18.82
44.76
67.32
30.42
Stage-1 + FRAG
29.55
58.36
81.44
43.01
Full-Eval
30.50
60.14
82.60
44.30
Formula Stage-1
14.67
35.47
59.83
25.18
Stage-1 + LOCAL
15.47
36.11
60.57
25.98
Stage-1 + FRAG
23.12
51.07
76.16
36.32
Full-Eval
23.70
51.77
76.92
36.99
Molecular Pretraining and Encoder Comparison. We evaluate molecular representations using
Stage-1 alone on MassSpecGym-mass. Table 14 compares the proposed pretrained encoder with the
same architecture without molecular pretraining and with ChemBERTa-77M-MLM and MoLFormer.
Table 14: Molecular encoder comparison and pretraining ablation for Stage-1 on MassSpecGym-mass.
All metrics are reported in percent. The best result in each column is bold.
Encoder
Hit@1 (%)
Hit@5 (%)
Hit@20 (%)
MRR (%)
ChemBERTa-77M-MLM
12.22
31.52
56.54
22.35
MoLFormer
16.42
40.01
65.99
28.20
Ours w/o pretraining
10.70
31.99
55.50
21.10
Ours
17.92
42.50
65.77
29.71
Removing molecular pretraining decreases Hit@1 from 17.92% to 10.70% and MRR from 29.71%
to 21.10%. Among the compared encoders, the proposed representation achieves the highest Hit@1,
Hit@5, and MRR, while MoLFormer obtains a slightly higher Hit@20. These results support the use
of molecular pretraining for the initial global retrieval stage.
B.4
CASE STUDIES
Rank recovery across benchmarks. Figure 5 presents three selected examples of successful rank
recovery on MassSpecGym, SpectraVerse, and NPLIB1. The ground-truth molecules move from
Stage-1 ranks 209, 152, and 14, respectively, to first place after MS-CHER’s Stage-2 refinement. In
particular, the first two cases demonstrate recovery of correct structures lying far outside the initial
top-20 shortlist. Because refinement operates on the existing candidate set, these recoveries highlight
its ability to exploit structural evidence that is not fully captured by the global compatibility score.

## Page 19

The displayed molecular structures connect these rank changes to the specific candidates retrieved
before and after refinement. Across the three benchmarks, these examples illustrate how Stage-2 can
correct substantial initial ranking errors and turn low-ranked ground-truth candidates into successful
top-1 identifications.
Experimental MS/MS
Ground truth
Stage-1 top-1
MS-CHER top-1
MS-CHER top-2
MS-CHER top-3
MS-CHER top-4
(a) MassSpecGym · MassSpecGymID0204419
Rank recovery | True-structure rank: 209 →1
0
m/z
0
25
50
75
Relative intensity (%)
9 peaks · [M+H]+
Precursor m/z 322.0412
C14H12ClN3O2S
Rank 209 →1
Tan. sim. = 0.13 · non-match
Final rank 5
Tan. sim. = 1.00 · GT match
Stage-1 rank 209
Tan. sim. = 0.52 · non-match
Stage-1 rank 225
Tan. sim. = 0.30 · non-match
Stage-1 rank 122
Tan. sim. = 0.13 · non-match
Stage-1 rank 5
(b) SpectraVerse · SPECTRAVERSE0000314764
Rank recovery | True-structure rank: 152 →1
0
50
m/z
0
25
50
75
Relative intensity (%)
108 peaks · [M+H]+
Precursor m/z 176.1070
C11H13NO
Rank 152 →1
Tan. sim. = 0.04 · non-match
Final rank 2
Tan. sim. = 1.00 · GT match
Stage-1 rank 152
Tan. sim. = 0.04 · non-match
Stage-1 rank 1
Tan. sim. = 0.10 · non-match
Stage-1 rank 2
Tan. sim. = 0.10 · non-match
Stage-1 rank 3
(c) NPLIB1 · mona_1405
Rank recovery | True-structure rank: 14 →1
0
50
m/z
0
25
50
75
Relative intensity (%)
7 peaks · [M+H]+
Precursor m/z 248.0706
C16H9NO2
Rank 14 →1
Tan. sim. = 0.23 · non-match
Final rank 35
Tan. sim. = 1.00 · GT match
Stage-1 rank 14
Tan. sim. = 0.73 · non-match
Stage-1 rank 30
Tan. sim. = 0.55 · non-match
Stage-1 rank 32
Tan. sim. = 0.42 · non-match
Stage-1 rank 41
Figure 5: Selected retrieval examples from MassSpecGym, SpectraVerse, and NPLIB1, showing
the experimental spectrum, ground truth, Stage-1 top-1 candidate, and MS-CHER top-4 candidates.
Tanimoto similarity to the ground truth is computed using 4096-bit ECFP4 fingerprints.
MassSpecGym · mass · Test · Evidence within selected K
GLOBAL + LOCAL
+ FRAG
+ BOTH
Adaptive
MassSpecGymID0051219
Scope K = 122 / 256
GLOBAL
1
6
4
7
1
MassSpecGymID0251345
Scope K = 149 / 256
GLOBAL + LOCAL
6
1
15
4
1
MassSpecGymID0204554
Scope K = 203 / 256
GLOBAL + FRAG
1
1
1
MassSpecGymID0244372
Scope K = 164 / 256
GLOBAL + LOCAL + FRAG
85
17
4
1
1
Figure 6: Ground-truth ranks under different evidence configurations. Alternative configurations
are evaluated within each query’s selected refinement prefix in the MassSpecGym mass setting.
Adaptive denotes the configuration selected by MS-CHER. Lower ranks are better.
Query-dependent evidence selection. Figures 6 and 7 present four selected queries from the
MassSpecGym mass setting, covering global retrieval without additional evidence, LOCAL-only
refinement, FRAG-only refinement, and joint refinement. For each query, alternative evidence

## Page 20

configurations are evaluated within the selected refinement prefix. The rank comparison shows
how the evidence choices affect retrieval, while the molecular examples display the corresponding
candidate structures and final rankings.
In case (a), MS-CHER preserves the correct global rank of 1 without activating either expert, whereas
adding LOCAL, FRAG, or both yields ranks 6, 4, and 7. In case (b), the selected LOCAL refinement
improves the rank from 6 to 1, while FRAG and joint refinement yield ranks 15 and 4. In case (c),
FRAG alone improves the rank from 202 to 1, matching joint refinement without activating LOCAL.
In case (d), combining both experts improves the rank from 85 to 1, compared with ranks 17 and
4 using LOCAL and FRAG individually. These cases highlight how MS-CHER matches structural
computation to query-specific needs: preserving correct global results, selecting effective individual
experts, and combining complementary evidence when beneficial, while avoiding unnecessary expert
execution.
Experimental MS/MS
Ground truth
Stage-1 top-1
MS-CHER top-1
MS-CHER top-2
MS-CHER top-3
MS-CHER top-4
(a) MassSpecGym · MassSpecGymID0051219
mass · Test · GLOBAL | True-structure rank: 1 →1
0
m/z
0
25
50
75
Relative intensity (%)
273 peaks · [M+H]+
Precursor m/z 461.1555
C22H24N2O9
Rank 1 →1
Tan. sim. = 1.00 · GT match
Final rank 1
Tan. sim. = 1.00 · GT match
Stage-1 rank 1
Tan. sim. = 0.54 · non-match
Stage-1 rank 2
Tan. sim. = 0.35 · non-match
Stage-1 rank 3
Tan. sim. = 0.57 · non-match
Stage-1 rank 4
(b) MassSpecGym · MassSpecGymID0251345
mass · Test · GLOBAL + LOCAL | True-structure rank: 6 →1
0
m/z
0
25
50
75
Relative intensity (%)
172 peaks · [M+H]+
Precursor m/z 391.1310
C21H23ClO5
Rank 6 →1
Tan. sim. = 0.12 · non-match
Final rank 2
Tan. sim. = 1.00 · GT match
Stage-1 rank 6
Tan. sim. = 0.12 · non-match
Stage-1 rank 1
Tan. sim. = 0.10 · non-match
Stage-1 rank 25
Tan. sim. = 0.10 · non-match
Stage-1 rank 4
(c) MassSpecGym · MassSpecGymID0204554
mass · Test · GLOBAL + FRAG | True-structure rank: 202 →1
0
m/z
0
25
50
75
Relative intensity (%)
12 peaks · [M+H]+
Precursor m/z 368.1969
C21H25N3O3
Rank 202 →1
Tan. sim. = 0.17 · non-match
Final rank 2
Tan. sim. = 1.00 · GT match
Stage-1 rank 202
Tan. sim. = 0.17 · non-match
Stage-1 rank 1
Tan. sim. = 0.15 · non-match
Stage-1 rank 17
Tan. sim. = 0.12 · non-match
Stage-1 rank 8
(d) MassSpecGym · MassSpecGymID0244372
mass · Test · GLOBAL + LOCAL + FRAG | True-structure rank: 85 →1
0
m/z
0
25
50
75
Relative intensity (%)
78 peaks · [M+H]+
Precursor m/z 332.1470
C14H17N7O3
Rank 85 →1
Tan. sim. = 0.06 · non-match
Final rank 9
Tan. sim. = 1.00 · GT match
Stage-1 rank 85
Tan. sim. = 0.12 · non-match
Stage-1 rank 136
Tan. sim. = 0.12 · non-match
Stage-1 rank 32
Tan. sim. = 0.14 · non-match
Stage-1 rank 10
Figure 7: Molecular retrieval examples with different adaptive evidence choices. Cases (a)–(d)
use global retrieval alone, LOCAL refinement, FRAG refinement, and joint refinement, respectively.
Each row shows the experimental spectrum, ground-truth molecule, Stage-1 top-ranked candidate,
and the top four candidates after MS-CHER refinement. Tanimoto similarity to the ground truth is
computed using 4096-bit ECFP4 fingerprints.

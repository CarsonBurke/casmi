<!-- Source: https://openreview.net/pdf?id=0MvcBVlsZD (forum https://openreview.net/forum?id=0MvcBVlsZD), ICLR 2027 submission, later withdrawn; PDF b17d6efb0387cfa1ecdfe08ace5ef5ff297e484b, 21 pages. Fetched 2026-11-19. Conversion route: PDF -> pdftotext (poppler) of the PDF archived in the reading list as 2026-zhao-activems-feedback-conditioned-candidate-verification.pdf; the line-number gutter and the repeated ICLR reviewer-guideline footer were removed; References section removed. PDF text extraction scrambles multi-column tables and figure labels into column runs; clean transcriptions of Tables 1-5 read from the page images are appended at the end ("Table transcriptions"). Equations are as extracted (not certified); check the PDF for notation. -->

# From Static Ranking to Active Planning: Feedback-Conditioned Candidate Verification for Molecule Identification with Neural Spectrum Prediction

Under review as a conference paper at ICLR 2027
F ROM S TATIC R ANKING TO ACTIVE P LANNING :
F EEDBACK -C ONDITIONED C ANDIDATE V ERIFICATION
FOR M OLECULE I DENTIFICATION WITH N EURAL
S PECTRUM P REDICTION
Anonymous authors
Paper under double-blind review
A BSTRACT
Molecule identification with neural spectrum prediction ranks candidate molecular structures by agreement between their predicted spectra and observed experimental spectra, then verifies candidates in this order. However, simply following this static ranking overlooks spectral similarity feedback obtained during
candidate verification. We introduce ActiveMS, an active planning framework
for MS/MS-based molecule identification that incorporates this feedback to determine which unverified candidate structures to verify next. ActiveMS-GP models
feedback residuals with a Gaussian process, while ActiveMS-FCP learns an amortized feedback-conditioned posterior over candidate structures across verification
rollouts. For evaluation, we construct ActiveMS Bench from the SpectraVerse
and NIST spectral libraries as two separate benchmarks, with feedback supplied
by an independent non-neural simulator. On ActiveMS Bench, both planners consistently outperform static-ranking verification with MassFormer and ICEBERG
spectrum predictors. With either predictor, ActiveMS-GP and ActiveMS-FCP
reduce mean verification rounds by 33.3–46.9% and 38.4–52.2% respectively.
ActiveMS-FCP further raises identification success within 16 verification rounds:
with MassFormer, from 50.9% to 77.7% on SpectraVerse and from 70.9% to
86.0% on NIST; with ICEBERG, from 87.2% to 93.7% on SpectraVerse and from
88.6% to 95.0% on NIST. These results indicate that feedback-conditioned planning and neural spectrum prediction improve identification along complementary
axes: better predictions sharpen the initial ranking, while feedback during verification further reduces the rounds needed to reach the target.
1
I NTRODUCTION
Tandem mass spectrometry (MS/MS) is a central technique for identifying unknown molecules in
complex samples by matching their experimental spectra against spectral libraries of known structures. However, experimental spectral libraries cover only a small fraction of known molecular
structures (Stein, 2012; Bittremieux et al., 2022). For molecules beyond library coverage, candidate
structures sharing the target’s molecular formula are retrieved from structure databases, and a spectrum predictor generates spectra for each candidate, ranking them by agreement between predicted
and observed experimental spectra (Kind et al., 2018; Ruttkies et al., 2016; Wang et al., 2021; Hong
et al., 2025). Recent advances in neural spectrum prediction have improved the fidelity of predicted
spectra, with methods such as GrAFF-MS (Murphy et al., 2023), MassFormer (Young et al., 2024),
3DMolMS (Hong et al., 2023), SCARF (Goldman et al., 2023), ICEBERG (Goldman et al., 2024;
Wang et al., 2025), and GLACIER (Wang et al., 2026). Despite these advances, identifying an unknown molecule still requires successive rounds of experimental verification, each testing a batch
of ranked candidates by acquiring reference standards and measuring spectra under matching conditions. When a round does not identify the target, verification proceeds to the next batch in the
ranking. Under this static ranking, information revealed by each round goes unexploited.
Verification returns more than a match or mismatch. Comparing a verified candidate’s experimental
spectrum with the target’s provides spectral similarity feedback. For compounds sharing a molecular
1
Under review as a conference paper at ICLR 2027
NH2
O
O
O
N
H
O
O
C
N
O
m1
Predictor
ON
O
Low
m1
m2
m3
m2
O
O
m4
Intensity
O
1
1
0
0
Medium
1
0
50
0
50
m/z
0
Low
1
0
0
50
Medium
1
0
0
m/z
0
50
0
0
50
Static Ranking
0
50
0
0
m/z
50
Low
m1
m2
m3
m4
1
m/z
Compare
m7
m403
m43
m4
0.9
4
0.9
m2
m5
m259
6
0.6
m21 0.65
m149
6
m3
0.94
0.6
5
0.95
m16
m74
0.97
m191
Medium
High
s0
0.765
0.731
Not Use Feedback
Hit
m21
Order standards
Acquire spectra
~3-6 weeks
~1-2 weeks
m74
$
~$50–500/mol
Observed
Priority Changes
0.773
0.717
m149
m6
50
m/z
Updated Ranking at(m)
m16
m54
6
0.8
0.7
3
m115
m331
m1
0
Candidate verification
Next Round Verify Candidates
Spectral Geometry
0
m/z
Verify Candidates
ActiveMS
50
High
1
1
1
0
High
Unknown Target
MS/MS
Intensity
Predicted Spectra
Intensity
O
0.93
Candidates
0.86
Neural Spectral Prediction
7
0.8
Round
$
Compare
Done
~$80–170/sample
m1
m3
m4
m2
Spectral Similarity
0.410 0.020 0.479 0.084
Feedback
Feedback Propagation
Figure 1: From static ranking to feedback-conditioned candidate verification. ActiveMS transfers
spectral similarity feedback through the in silico spectral geometry to update verification priorities.
formula, high spectral similarity to the target is more common among close structural analogs but
does not uniquely identify them (Wang et al., 2016; Uritboonthai et al., 2026). Feedback from
each verified candidate therefore constrains but does not determine which remaining candidates are
likely to be the target. This raises a question complementary to improving spectrum prediction: can
feedback obtained during verification guide which candidates to verify next?
We address this question with ActiveMS, an active planning framework for candidate verification in
MS/MS-based molecule identification, as illustrated in Figure 1. The central challenge is to transfer
feedback from verified candidates to unverified ones that have no experimental spectra yet. The
neural spectrum predictor, which supplies the initial ranking, also provides the basis for this transfer:
its predicted spectra define an in silico spectral geometry that places all candidates in a shared space
before any is verified. Over this geometry, ActiveMS-GP models the feedback with a Gaussian
process, while ActiveMS-FCP learns a feedback-conditioned posterior over candidate structures, as
illustrated in Figure 2. On ActiveMS Bench, built from SpectraVerse and NIST spectral libraries,
both planners identify targets in fewer verification rounds than static ranking with MassFormer and
ICEBERG spectrum predictors.
Our contributions are as follows:
• We introduce ActiveMS, extending static-ranking verification with feedback-conditioned
active planning. We construct ActiveMS Bench from SpectraVerse and NIST, with spectral
similarity feedback for each candidate simulated by an independent non-neural simulator.
• We propose two ActiveMS planners. ActiveMS-GP models the feedback by inferring feedback residuals with a Gaussian process. ActiveMS-FCP models the target by learning an
amortized feedback-conditioned target posterior.
• With MassFormer and ICEBERG on both benchmarks, both planners reduce mean verification rounds by 33.3–52.2% over static ranking and consistently improve identification
success rates. Experiments and further analysis show that the gains of ActiveMS-FCP rely
on spectral geometry and correct feedback correspondence.
Related work is discussed in Appendix E.
2
Under review as a conference paper at ICLR 2027
2
ACTIVE MS: P ROBLEM F ORMULATION
2.1
P ROBLEM S ETUP
A molecule identification query q consists of observed experimental MS/MS spectra acquired at
different collision energies from an unknown target molecule m⋆ , and a candidate molecule set
Cq = {m1 , . . . , mK } with m⋆ ∈ Cq . All candidates in Cq share the molecular formula of the target
Jq
, where Jq is the number of
molecule m⋆ . These observed spectra are denoted Sq = {(Sj , ej )}j=1
experimental spectra and ej is the collision energy associated with spectrum Sj .
Let Vt−1 denote the candidates verified before round t, with V0 = ∅. The planner selects and
verifies a batch of up to B candidates:
Bt ⊆ Cq \ Vt−1 ,
|Bt | = min{B, |Cq \ Vt−1 |}.
Verification returns candidate–target spectral similarity feedback yq (m) ∈ [0, 1] for each selected
m ∈ Bt . If no candidate matches the target structure in the current round, this feedback guides
candidate selection in the next round.
After each round, the verified set becomes Vt = Vt−1 ∪ Bt . The sequence of selected batches and
their spectral similarity feedback forms a verification trajectory, ending when m⋆ ∈ Bt or a budget
of Rmax verification rounds is exhausted.
2.2
F ORWARD P REDICTION
Trained on the training split of the corresponding benchmark, a neural spectrum predictor fsp maps
each candidate molecule m and collision energy e to a predicted spectrum Ŝ(m, e) = fsp (m, e). At
the query’s collision energies Eq = {e1 , . . . , eJq }, matching these predictions to the experimental
spectra gives energy-specific matching scores and an initial ranking score:
Jq
sj (q, m) = entropy (Sj , fsp (m, ej )) ,
s0 (q, m) =
1 X
sj (q, m),
Jq j=1
where entropy denotes spectral-entropy similarity (Li et al., 2021). The static ranking verifies
candidates in descending order of s0 (q, m). The predicted spectra Ŝ(m, e), matching scores
sj (q, m), s0 (q, m), and collision energies Eq together form the forward prediction Fq .
2.3
P LANNING O BJECTIVE
Before round t, the verification history contains feedback from verified candidates mv ∈ Vt−1 :
Ht−1 = {(mv , yq (mv )) : mv ∈ Vt−1 }.
A policy π conditions on the verification history Ht−1 and the forward prediction Fq to select the
next batch Btπ ⊆ Cq \ Vt−1 of up to B candidates.
Let Rqπ denote the number of verification rounds for policy π to select m⋆ for query q:
Rqπ = min{t : 1 ≤ t ≤ Rmax , m⋆ ∈ Btπ },
π
with Rq = Rmax if the target remains unverified. The objective is to reduce the mean number of
verification rounds Eq [Rqπ ] across all queries (verification budgets), while achieving Rqπ ≤ r on
as many queries as possible with r ≪ Rmax (identification success rate). Section 5.1 defines the
evaluation metrics for these two objectives.
3
ACTIVE MS P LANNERS
ActiveMS planners combine the forward prediction Fq with spectral feedback yq (mv ) recorded
in the verification history Ht−1 , assign each unverified candidate structure m an acquisition score
at (m), and select up to B highest-scoring candidates for verification in round t. Feedback Greedy
serves as a diagnostic reference baseline through local feedback propagation in the in silico spectral
space. We develop two complementary planners: ActiveMS-GP estimates the posterior feedback
mean, while ActiveMS-FCP learns to estimate the probability that each unverified candidate is the
target structure.
3
Under review as a conference paper at ICLR 2027
(a) ActiveMS-GP
Modeling Feedback Residuals
Verified Candidates
y
r = y − s0
m1 0.410
m2 0.020
−0.363
m3 0.479
m4 0.084
−0.252
Spectral Kernel
Estimated Feedback
m1
μt(m) = s0(q,m) + E[r | H]
m2
m3
−0.745
GP Conditioning
m4
On Residuals r
K(m, m′)
−0.633
(b) ActiveMS-FCP
m1
s1
0.410
0.020
0.479
0.084
−0.363
−0.745
−0.252
−0.633
s0
y
With Statistics Feather
Candidate
Encoder
r
0.342
m29
0.320
m54
0.317
2 Aggregate Feedback
Matching Scores
s3
0.368
m21
Next Batch
m21
m29
m54
From Verification Evidence To Target Posterior
1 Encode Candidate–History Pairs
s2
m16
m16
m2
Static Prior Logit
s0(q,m) / τ
Weights Head
m4
m3
3 Update Target Posterior
w
(k)
(k)
0.19
= softmaxv(η )
0.09
0.59
0.12
m1
m2
obs
hm hm,t
Verified Candidates + Aligned Feedback
Fuse + Correction
m3
m4
Δθ(m)
Feedback Encoder
fb
(hv, yv, rv) → hv
Pair-Specific Values
zt
Global Context
hm
Masked Softmax
m5
m1
m16
m2
m3
Mask Verified
Normalize Unverified
m4
m21
pθ(m | Fq, Ht−1)
Weighted Sum
w·v
m54
Static Prior
Inside Each Candidate–History Pair
h16
Candidate
fb
Feedback
h3
xm,v
Pair Features
(k)
Weight Logit
(k)
Pair Value
η
v
Concatenate
obs
hm,t
Shared Pair Encoder
Posterior
m5
m16
m21
m54
Next Batch
m16, m21, m149, m74
Figure 2: Feedback-conditioned candidate selection. (a) ActiveMS-GP conditions a Gaussian process on feedback residuals r = y − s0 with a spectral kernel and selects by posterior mean. (b)
ActiveMS-FCP encodes candidate–history pairs via spectral geometry and multi-head attention, then
corrects a static prior to yield the target posterior over unverified candidates.
3.1
F EEDBACK G REEDY
Feedback Greedy propagates observed spectral feedback yq (mv ) from verified to unverified candidates according to the similarity of their predicted spectra. For candidate structures mi and mj , we
average the spectral similarity sim between their binned predicted spectra across collision energies
to obtain ksim (mi , mj ):
ksim (mi , mj ) =


1 X
sim Ŝ(mi , e), Ŝ(mj , e) .
|Eq |
e∈Eq
We compute the feedback estimate gt (m) for each unverified candidate m as a similarity-weighted
average of observed feedback yq (mv ):
v
v
mv ∈Vt−1 ksim (m, m ) yq (m )
,
v
mv ∈Vt−1 ksim (m, m ) + ϵ
P
gt (m) =
P
where 0 < ϵ ≪ 1 stabilizes the denominator. The acquisition score combines the initial ranking
score and the feedback estimate with a mixing weight α ∈ [0, 1]:
aGreedy
(m) = (1 − α) s0 (q, m) + α gt (m).
t
4
Under review as a conference paper at ICLR 2027
3.2
The Gaussian Process planner (ActiveMS-GP) estimates the posterior feedback mean µt (m) to
guide candidate selection. It takes the initial ranking score s0 (q, m) as the prior mean. A Gaussian
process (Rasmussen & Williams, 2006) over the in silico spectral space then models the feedback
residual r(mv ) = yq (mv ) − s0 (q, mv ) of each verified candidate mv .
ACTIVE MS-GP
Kernel. To infer feedback residuals r(m) for unverified candidates from those already observed,
we assume that candidates with similar predicted spectra have correlated residuals. We encode this
dependence with a radial basis function (RBF) kernel. Averaging energy-specific kernels across
collision energies gives k(mi , mj ):


1 X
de (i, j)2
k(mi , mj ) =
exp −
,
|Eq |
2ℓ2
e∈Eq
where de (i, j) is the Euclidean distance between normalized binned predicted spectra at energy e.
The length scale ℓ equals the median positive pairwise distance, pooled across candidate pairs and
collision energies, scaled by cℓ > 0.
Acquisition. Conditioning on the observed residuals rVt−1 , ActiveMS-GP selects candidates by
posterior mean (PM) acquisition:

2 −1
aGP
rVt−1 ,
t (m) = µt (m) = s0 (q, m) + KmVt−1 KVt−1 Vt−1 + σn I
where the K blocks collect pairwise kernel values indicated by their subscripts, rVt−1 stacks observed residuals, and σn2 is the observation-noise variance.
3.3
ACTIVE MS-FCP
The Feedback-Conditioned Posterior planner (ActiveMS-FCP) learns to update the probability that
each unverified candidate m is the target structure m⋆ as verification feedback yq (mv ) accumulates.
It combines a static prior derived from initial ranking scores s0 (q, m) with candidate-specific corrections. Cross-attention computes these corrections over encoded spectral feedback from verified
candidates mv ∈ Vt−1 , conditioned on the in silico spectral geometry. The model is trained on
verification rollouts for training-split queries to amortize posterior inference. At test time, a single
forward pass updates candidate probabilities without retraining.
Candidate and feedback representations. A candidate encoder fcand maps the energy-specific
matching scores sj (q, m) and initial ranking score s0 (q, m) to a candidate representation hm :
hm = fcand (s1 (q, m), . . . , sJq (q, m), s0 (q, m)).
For each verified candidate mv ∈ Vt−1 , a feedback encoder ffb maps the candidate representation
hmv , observed feedback yq (mv ), and feedback residual r(mv ) to a feedback representation hfb
mv :
v
v
hfb
mv = ffb (hmv , yq (m ), r(m )).
Geometry-aware feedback conditioning. Multi-head cross-attention (Vaswani et al., 2017) transfers feedback from verified candidates mv ∈ Vt−1 to each unverified candidate m, conditioned on
the pairwise in silico spectral geometry. We represent this geometry by energy-specific spectral
similarities between the binned predicted spectra of m and mv :


ej
Jq
ρem,mv = sim Ŝ(m, e), Ŝ(mv , e) ,
ρm,mv = (ρm,m
v )j=1 .
A pairwise feature vector xm,mv augments this geometry with verification outcomes:


xm,mv = ρm,mv , s0 (q, m), s0 (q, mv ), yq (mv ), r(mv ), ρ̄m,mv yq (mv ), ρ̄m,mv r(mv ) ,
where ρ̄m,mv is the mean similarity across energies.
5
Under review as a conference paper at ICLR 2027
A shared pair encoder fpair maps each candidate–verified pair to per-head attention logits and value
vectors:
n
oNhead

(k)
(k)
ηm,mv , vm,mv
= fpair hm , hfb
mv , xm,mv .
k=1
Attention-weighted aggregation across verified candidates yields the feedback-conditioned representation hobs
m,t :


X
Nhead
(k)
(k)
(k)
(k) 

wm,mv ,t vm,mv  ,
wm,mv ,t = softmax
hobs
η
v ,
m,m
m,t = Concat
v
k=1
m ∈Vt−1
mv ∈Vt−1
where Nhead is the number of attention heads.
Posterior update and selection. A fusion network ffuse combines the candidate representation
ctx
hm , feedback-conditioned representation hobs
m,t , and a global context ht summarizing the candidate
set and verification history:
obs
ctx
hjoint
m,t = ffuse (hm , hm,t , ht ).
A linear head predicts a correction ∆θ to the static prior, yielding the updated candidate score
ztFCP (m) =
s̃0 (q, m)
+ ∆θ (m | Fq , Ht−1 ),
τ
where s̃0 (q, m) is s0 (q, m) standardized across Cq , τ > 0 is a learned temperature, and θ denotes
all trainable parameters. The acquisition score is the target posterior over unverified candidates:
aFCP
(m) = pθ (m | Fq , Ht−1 ) =
t
exp(ztFCP (m))
X
.
exp(ztFCP (mi ))
mi ∈Cq \Vt−1
Training with bootstrapped rollouts. Each training example (Fq , Ht−1 ) pairs the forward prediction Fq with a verification history Ht−1 before some round t where the target m⋆ remains unverified. Examples are pooled from three rollout sources: prior rollouts follow the static ranking
s0 (q, m); an FCP model trained on prior rollouts generates greedy rollouts that select candidates
with the highest posterior pθ ; and a second model trained on both generates stochastic rollouts that
sample candidate batches from pθ . The final model is trained from scratch on examples pooled from
prior, greedy, and stochastic rollouts.
The training objective combines a cross-entropy loss on the target posterior with an auxiliary residual
loss Lres :
L = − log pθ (m⋆ | Fq , Ht−1 ) + λres Lres ,
where λres ≥ 0 controls the auxiliary contribution. The auxiliary head on hjoint
m,t predicts feedback
residuals r(m) for unverified non-target candidates under a feedback-weighted Smooth-L1 loss.
Network architecture, rollout construction, and auxiliary loss are detailed in Appendix B.
4
ACTIVE MS B ENCH
We develop ActiveMS Bench with separate benchmarks built from the SpectraVerse (Gupta et al.,
2026a) and NIST (National Institute of Standards and Technology, 2014) experimental spectral libraries, as reported in Table 1. Each query pairs three experimental MS/MS spectra of a target structure m⋆ at low, medium, and high collision energies with a candidate set Cq of up to 1,024 structures
sharing the target’s molecular formula. Candidates comprise PubChem (Kim et al., 2025) decoys
and generated decoys sampled from a chemical language model (Bushuiev et al., 2024; Gupta et al.,
2026b); queries with fewer than 128 candidates are filtered out. SpectraVerse follows a structurebased split with MCES distance (Kretschmer et al., 2025) at least 10 between targets in different
splits; NIST follows a temporal split (NIST20 for training, NIST23 for validation and test). In both
benchmarks, ECFP4 Tanimoto similarity (Rogers & Hahn, 2010) between targets across splits is
below 0.7.
6
Under review as a conference paper at ICLR 2027
Table 1: Statistics of the SpectraVerse and NIST benchmarks.
Benchmark Split
#Queries #Molecules #Spectra Avg. #Cand.
SpectraVerse Train
Validation
Test
7,161
7,161
21,483
2,685
2,685
845.0
770.8
788.4
NIST
18,994
6,673
6,674
18,759
6,672
6,671
56,982
20,019
20,022
819.7
775.3
775.7
Train
Validation
Test
Because experimental spectral libraries do not cover candidate structures, ActiveMS Bench generates verification feedback with CFM-ID 4.0, an independent non-neural simulator. Feedback yq (m)
averages spectral-entropy similarity between the simulated spectra of candidate m and target m⋆
across three energy channels. The resulting feedback is an informative but probabilistic indicator
of structural relatedness to the target: excluding target matches, mean within-set Spearman correlations with normalized MCES similarity are 0.208 on SpectraVerse and 0.276 on NIST. Benchmark
construction and feedback diagnostics are detailed in Appendix C.
5
E XPERIMENTS
5.1
E XPERIMENTAL S ETUP
Each query is evaluated with a budget of Rmax = 64 verification rounds and B = 4 candidate
structures per round. Initial rankings are based on spectral-entropy similarity between predicted and
experimental spectra. In the first round, Feedback Greedy and both ActiveMS planners verify the
top-B candidates in this ranking.
Neural spectrum predictors. MassFormer and ICEBERG are trained separately on the training
split of each benchmark and then frozen during candidate verification. On the test queries, MassFormer achieves Top-4 hit rates of 11.17% on SpectraVerse and 19.07% on NIST, while ICEBERG
achieves 55.75% and 42.81%, respectively.
Baselines. Random verifies candidate structures in a random order. Static Ranking verifies candidates in descending order of their initial ranking scores s0 (q, m). Feedback Greedy re-ranks candidates by mixing the initial ranking score s0 (q, m) with similarity-weighted feedback estimates, as
described in Section 3.1.
Evaluation metrics. Mean verification rounds (MVR) is the average number of rounds required
to identify the target molecule across evaluation queries. S@Rr measures the percentage of queries
for which the target molecule is identified within r verification rounds. R@Pp measures the fewest
verification rounds needed to resolve at least p% of queries. If this proportion is not reached within
Rmax rounds, R@Pp is reported as > Rmax . We report S@Rr for r ∈ {4, 16} and R@Pp for
p = 90.
Implementation. Forward predictions Fq for ActiveMS-FCP training come from cross-fitting: the
neural spectrum predictor is trained on each molecule-disjoint half of the training split and predicts
candidate spectra for queries in the other half. CFM-ID supplies the feedback yq (m) along the
resulting training rollouts. Cosine similarity between binned predicted spectra defines the in silico
spectral geometry for Feedback Greedy and ActiveMS-FCP. For the stochastic methods (Random
and ActiveMS-FCP), S@Rr and MVR are averaged over five seeds, and R@Pp is computed from
the mean query-coverage curve. Hyperparameters and training details are provided in Appendix D.
5.2
M AIN R ESULTS
Table 2 shows that ActiveMS-GP and ActiveMS-FCP improve S@R4 and S@R16 over Static Ranking on both benchmarks with each neural spectrum predictor. With MassFormer, S@R16 on Spec7
Under review as a conference paper at ICLR 2027
traVerse increases from 50.95% for Static Ranking to 72.07% for ActiveMS-GP and 77.70% for
ActiveMS-FCP. The same ordering holds on NIST, where ActiveMS-FCP again achieves the highest
success rates. With ICEBERG, Static Ranking already reaches S@R16 of 87.15% on SpectraVerse
and 88.63% on NIST. Both planners further improve identification success, with ActiveMS-FCP
reaching 93.68% on SpectraVerse and 94.97% on NIST. The larger absolute gains with MassFormer
are consistent with the greater room for improvement over its static ranking, while the gains with
ICEBERG demonstrate that feedback-conditioned planning also complements more accurate initial
rankings.
These improvements in identification success are accompanied by lower verification costs. Relative to Static Ranking, MVR decreases by 33.3–46.9% with ActiveMS-GP and by 38.4–52.2% with
ActiveMS-FCP. On SpectraVerse with ICEBERG, ActiveMS-FCP reaches 90% identification coverage in 9 rounds, compared with 10 rounds for ActiveMS-GP and 29 rounds for Static Ranking.
Feedback Greedy also improves upon Static Ranking, but both ActiveMS planners achieve higher
success rates and lower MVR, extending the gains beyond simple feedback propagation. ActiveMSFCP outperforms ActiveMS-GP on S@R4, S@R16, MVR, and R@P90 in all four settings, with
larger advantages under MassFormer. Across-seed variation and paired statistical comparisons are
reported in Appendix A.1.
Table 2: Verification budgets and identification success rates on the SpectraVerse and NIST benchmarks. > 64 indicates that 90% query coverage is not reached within 64 rounds. Bold marks the
best result for each benchmark and neural spectrum predictor.
MassFormer
5.3
ICEBERG
Method
MVR↓ S@R4↑ S@R16↑ R@P90↓ MVR↓ S@R4↑ S@R16↑ R@P90↓
SpectraVerse
Random
Static Ranking
Feedback Greedy
ActiveMS-GP
ActiveMS-FCP
50.56
24.88
18.66
14.78
11.89
2.41
27.49
33.85
35.87
39.33
10.86
50.95
63.46
72.07
77.70
> 64
> 64
64
42
30
50.56
8.44
5.48
4.49
4.37
2.41
73.74
77.88
80.67
82.46
10.86
87.15
91.73
93.18
93.68
> 64
29
13
10
9
NIST
Random
Static Ranking
Feedback Greedy
ActiveMS-GP
ActiveMS-FCP
49.90
15.40
12.87
9.70
8.69
2.92
42.36
47.00
52.02
54.02
11.82
70.90
76.10
83.19
85.99
> 64
52
40
25
22
49.90
7.06
6.16
4.71
4.35
2.92
69.49
72.40
76.40
78.07
11.82
88.63
90.73
93.90
94.97
> 64
19
15
10
9
A BLATION S TUDY
Table 3 compares mixed-rollout training with three single-source variants, each trained on prior,
greedy, or stochastic rollouts alone. To our surprise, each single-source variant already retains most
of the gains over Static Ranking, suggesting that limited rollout diversity suffices to train an effective planner. On NIST with MassFormer, single-source variants reach S@R16 of 84.25–85.67% and
MVR of 8.75–9.28 rounds, compared with 85.99% and 8.69 rounds for mixed training. With ICEBERG, their MVR of 4.36–4.45 rounds nearly matches the 4.35 rounds of mixed training. Mixed
training attains the lowest MVR in all four settings, with the largest differences on SpectraVerse
with MassFormer. The SpectraVerse ablation is reported in Appendix A.2.
To isolate the contribution of spectral geometry, Zeroed Geometry in Table 3 sets all in silico spectral
geometry inputs to zero at inference while retaining initial ranking evidence and observed spectral
feedback. Across all four settings, S@R16 decreases and MVR increases, approaching Static Ranking performance. On NIST with MassFormer, S@R16 falls from 85.99% to 70.90%, matching Static
Ranking. These results indicate that the trained model relies on spectral geometry to turn verification
feedback into improved candidate selection.
8
Under review as a conference paper at ICLR 2027
Table 3: Ablation of ActiveMS-FCP on the NIST benchmark.
MassFormer
Variant
MVR↓ S@R4↑ S@R16↑ R@P90↓ MVR↓ S@R4↑ S@R16↑ R@P90↓
Full ActiveMS-FCP
8.69
54.02
85.99
22
4.35
78.07
94.97
9
w/o Mixed Rollouts
Prior rollouts only
Greedy rollouts only
Stochastic rollouts only
8.94
9.28
8.75
53.61
52.61
53.40
85.26
84.25
85.67
23
24
22
4.36
4.40
4.45
77.69
77.49
77.28
94.89
94.82
94.79
10
10
10
w/o In Silico Spectral Geometry
Zeroed Geometry
15.41
42.71
70.90
53
6.95
70.03
88.95
18
5.4
F EEDBACK C ORRESPONDENCE A NALYSIS
Shuffled Feedback examines whether ActiveMS-FCP’s gains depend on the correct correspondence
between verified candidates and their spectral similarity feedback. At each planning update, observed feedback values are randomly permuted among verified candidates, while the trained model,
initial ranking evidence, and in silico spectral geometry remain unchanged. As Table 4 shows, shuffling on NIST lowers S@R4 and increases MVR with each neural spectrum predictor, and SpectraVerse shows the same pattern. With MassFormer on NIST, S@R4 falls from 54.02% to 42.31%,
while MVR increases from 8.69 to 15.35. The SpectraVerse results are reported in Appendix A.3.
After shuffling, performance approaches Static Ranking across all four settings: S@R4 differs by
at most 0.69 percentage points and MVR by at most 0.83 rounds. Because the trained model is
unchanged, this degradation indicates that feedback obtained during verification guides candidate
selection. The planning gains of ActiveMS-FCP depend on correctly associating observed spectral
feedback with verified candidate structures.
Table 4: ActiveMS-FCP feedback correspondence analysis on the NIST benchmark. Results are
five-seed averages. ∆ reports the mean ± std of Shuffled minus the reference.
MVR↓
ICEBERG
Predictor
MassFormer
ICEBERG
6
S@R4 (%)↑
Shuffled ∆ vs. Original ∆ vs. Static Shuffled ∆ vs. Original ∆ vs. Static
15.35
6.76
+6.67±0.34 −0.04±0.22
+2.41±0.14 −0.30±0.07
42.31
70.09
−11.71±0.70 −0.05±0.53
−7.98±0.50 +0.60±0.29
C ONCLUSION
ActiveMS formulates candidate verification after neural spectrum prediction as active planning,
moving from static ranking to decisions conditioned on the spectral similarity feedback that each
verification returns. Predicted spectra serve two roles in this formulation: they supply the initial
ranking and define the in silico spectral geometry through which feedback from verified candidates
transfers to unverified ones. Over this geometry, ActiveMS-GP models the feedback and ActiveMSFCP models the target. On ActiveMS Bench, built from two spectral libraries with an independent
non-neural simulator for verification feedback, both planners identify targets in fewer verification
rounds than static ranking with MassFormer and ICEBERG. Ablation and shuffling experiments
trace the gains of ActiveMS-FCP to spectral geometry and correct feedback correspondence, while
revealing robustness to the choice of rollout source. With ICEBERG, the gains persist even when
the initial ranking is already strong, indicating that feedback-conditioned planning complements advances in spectrum prediction. Two directions remain open: planning with experimental feedback
measured on reference standards rather than simulated by CFM-ID, and candidate sets that may not
contain the target, where a planner must decide when to stop verifying.
9
Under review as a conference paper at ICLR 2027
R EPRODUCIBILITY S TATEMENT
Reproducing our results requires the planners, the benchmarks, and the experimental protocol. The
planners are specified in Section 3, and the ActiveMS-FCP architecture and training procedure are
detailed in Appendix B. Benchmark construction, including query selection, candidate sets, data
splits, and CFM-ID verification feedback, is documented in Section 4 and Appendix C. The evaluation protocol, predictor training, planner configurations, and random seeds are described in Section 5.1 and Appendix D. Upon acceptance, we will release source code, trained model weights, the
SpectraVerse portion of ActiveMS Bench, and CFM-ID verification feedback for both benchmarks,
along with scripts to rebuild the NIST portion from licensed NIST20 and NIST23 exports.
AI U SE S TATEMENT
Generative AI tools assisted with language polishing of the authors’ original draft and code debugging. The authors reviewed and verified the suggested textual revisions and code changes, and take
responsibility for the content of this paper.

[References removed]

Under review as a conference paper at ICLR 2027
A
A DDITIONAL R ESULTS AND A NALYSIS
A.1
F ULL C OVERAGE C URVES
(a) SpectraVerse / MassFormer
Queries identified, %
Static Ranking
Feedback Greedy
ActiveMS-GP
ActiveMS-FCP
(b) SpectraVerse / ICEBERG
98
98
95
95
90
90
80
60
80
(c) NIST / MassFormer
Queries identified, %
Figure 3 shows query coverage as a function of the verification round. With MassFormer, ActiveMSFCP reaches 98.2% coverage on each benchmark by round 64, compared with 82.2% on SpectraVerse and 92.6% on NIST for Static Ranking. With ICEBERG, both planners exceed 99% by round
64. Across five training seeds, ActiveMS-FCP’s standard deviations are 0.14–0.32 pp for S@R4,
0.35–0.63 pp for S@R16, and 0.11–0.23 rounds for MVR. Paired molecule-level bootstrap with
10,000 replicates, additionally resampling training seeds, yields positive 95% confidence intervals
for both planners’ gains over Static Ranking in all four settings.
(d) NIST / ICEBERG
98
98
95
95
90
90
80
60
80
4
8
16
Verification round
32
64
4
8
16
Verification round
32
64
Figure 3: Query coverage as a function of the verification round. (a, b) SpectraVerse; (c, d) NIST.
Left column: MassFormer; right column: ICEBERG. Horizontal axes are logarithmic. ActiveMSFCP curves show five-seed means with shaded bands indicating ±1 std.
A.2
ACTIVE MS-FCP A BLATION S TUDY ON S PECTRAV ERSE
Table 5: Ablation of ActiveMS-FCP on the SpectraVerse benchmark.
MassFormer
ICEBERG
Variant
MVR↓ S@R4↑ S@R16↑ R@P90↓ MVR↓ S@R4↑ S@R16↑ R@P90↓
Full ActiveMS-FCP
11.89
39.33
77.70
30
4.37
82.46
93.68
9
w/o Mixed Rollouts
Prior rollouts only
Greedy rollouts only
Stochastic rollouts only
13.22
13.19
13.03
38.86
39.35
38.84
74.70
74.84
75.20
35
36
35
4.43
4.55
4.54
81.81
81.97
81.83
93.74
93.27
93.09
9
10
10
w/o In Silico Spectral Geometry
Zeroed Geometry
24.91
27.55
50.79
> 64
8.53
73.90
86.97
28
14
Under review as a conference paper at ICLR 2027
Table 5 reports the SpectraVerse ablation. With MassFormer, single-source variants reach S@R16 of
74.70–75.20% and MVR of 13.03–13.22 rounds, compared with 77.70% and 11.89 rounds for mixed
training. With ICEBERG, single-source and mixed training yield similar performance. Zeroed
Geometry brings performance close to Static Ranking; with MassFormer, S@R16 falls to 50.79%,
compared with 50.95% for Static Ranking.
A.3
Table 6 reports the SpectraVerse feedback correspondence analysis. Shuffling increases MVR and
lowers S@R4 with each predictor, approaching Static Ranking performance.
Table 6: ActiveMS-FCP feedback correspondence analysis on the SpectraVerse benchmark. Results
are five-seed averages. ∆ reports the mean ± std of Shuffled minus the reference.
MVR↓
Predictor
MassFormer
ICEBERG
A.4
24.05
8.39
+12.16±0.85 −0.83±0.68
+4.02±0.20 −0.05±0.20
26.93
74.44
−12.40±0.89 −0.56±0.91
−8.02±0.76 +0.69±0.62
ACTIVE MS-GP A BLATION S TUDY ON K ERNELS
Table 7: ActiveMS-GP kernel ablation with Posterior Mean acquisition.
MassFormer
S@R4 (%)↑
Shuffled ∆ vs. Original ∆ vs. Static Shuffled ∆ vs. Original ∆ vs. Static
Table 7 compares cosine, RBF, Matérn- 21 , Matérn- 32 , and Matérn- 52 kernels with Posterior Mean
acquisition. RBF is the main configuration. Each covariance is averaged over the same collision
energies. The observation noise and batch-correlation threshold remain fixed, and the radial kernels
share the same length-scale multiplier without retuning.
ACTIVE MS-FCP F EEDBACK C ORRESPONDENCE ON S PECTRAV ERSE
ICEBERG
Kernel
MVR↓ S@R4↑ S@R16↑ R@P90↓ MVR↓ S@R4↑ S@R16↑ R@P90↓
SpectraVerse
Static Ranking
Cosine
RBF
Matérn- 21
Matérn- 32
Matérn- 25
24.88
15.68
14.78
15.09
14.83
14.71
27.49
35.87
35.87
36.20
36.42
36.20
50.95
69.05
72.07
68.60
71.28
70.95
> 64
45
42
40
42
41
8.44
5.03
4.49
4.58
4.47
4.42
73.74
80.11
80.67
80.34
81.34
80.78
87.15
91.96
93.18
93.07
93.30
93.52
29
12
10
11
11
11
NIST
Static Ranking
Cosine
RBF
Matérn- 21
Matérn- 23
Matérn- 25
15.40
10.15
9.70
9.42
9.60
9.65
42.36
50.66
52.02
51.57
52.26
51.80
70.90
82.20
83.19
84.18
83.50
83.53
52
28
25
24
26
26
7.06
4.87
4.71
4.66
4.66
4.63
69.49
76.37
76.40
75.95
76.72
76.55
88.63
93.53
93.90
94.11
94.04
94.05
19
11
10
11
11
10
Every kernel improves S@R4, S@R16, and MVR over Static Ranking in all four settings. Matérn- 23
attains the highest S@R4 throughout, while the best S@R16 and MVR depend on the benchmark
and spectrum predictor. RBF attains the highest S@R16 on SpectraVerse with MassFormer, at
72.07%. On NIST with MassFormer, Matérn- 12 reduces MVR from 9.70 rounds with RBF to 9.42
rounds. The gains over Static Ranking therefore persist across covariance families.
A.5
ACTIVE MS-GP A BLATION S TUDY ON ACQUISITION RULES
Table 8 compares five acquisition rules with the RBF kernel, GP parameters, and batch-selection settings held fixed: posterior mean (PM), probability of improvement (PI) and expected improvement
(EI) (Brochu et al., 2010), upper confidence bound (UCB) (Srinivas et al., 2010), and Thompson
15
Under review as a conference paper at ICLR 2027
sampling (TS) (Russo et al., 2018). PM provides a competitive reference, achieving higher S@R16
and lower MVR than PI, EI, and TS across all four settings. UCB attains the highest S@R16 and the
lowest MVR in every setting. On SpectraVerse with MassFormer, UCB reduces MVR from 14.78
to 14.19 and R@P90 from 42 to 39 rounds relative to PM.
Table 8: ActiveMS-GP acquisition rule ablation with a fixed RBF kernel.
MassFormer
Acquisition
ICEBERG
MVR↓ S@R4↑ S@R16↑ R@P90↓ MVR↓ S@R4↑ S@R16↑ R@P90↓
SpectraVerse
Thompson Sampling
39.54
Expected Improvement
26.88
Probability of Improvement 18.84
Posterior Mean
14.78
Upper Confidence Bound
14.19
13.54
18.55
29.83
35.87
37.65
23.64
44.02
63.13
72.07
72.51
> 64
> 64
60
42
39
17.62
9.24
5.22
4.49
4.18
57.94
70.95
78.44
80.67
80.89
65.32
83.69
92.51
93.18
94.75
> 64
36
12
10
10
NIST
Thompson Sampling
Expected Improvement
Probability of Improvement
Posterior Mean
Upper Confidence Bound
23.40
28.81
44.01
52.02
51.65
37.53
54.90
72.45
83.19
83.86
> 64
> 64
49
25
24
29.61
21.50
8.71
4.71
4.64
44.32
50.90
71.01
76.40
76.58
47.81
58.86
86.84
93.90
94.13
> 64
> 64
28
10
10
A.6
29.29
21.51
14.74
9.70
9.47
F EEDBACK G REEDY A BLATION S TUDY ON S IMILARITY M ETRIC AND P ROPAGATION
W EIGHT
Table 9: Feedback Greedy ablation on similarity metric and propagation weight α.
MassFormer
Configuration
ICEBERG
MVR↓ S@R4↑ S@R16↑ R@P90↓ MVR↓ S@R4↑ S@R16↑ R@P90↓
SpectraVerse
Static Ranking
24.88
Cosine (α = 0.25)
23.49
Cosine (α = 0.50)
21.50
Cosine (α = 0.75)
18.66
Cosine (α = 1.00)
21.52
Entropy (α = 0.25) 23.40
Entropy (α = 0.50) 21.28
Entropy (α = 0.75) 18.49
Entropy (α = 1.00) 21.25
27.49
29.27
30.61
33.85
21.45
29.61
30.84
33.85
23.46
50.95
53.52
57.09
63.46
55.42
53.63
57.77
63.58
55.08
> 64
> 64
> 64
64
61
> 64
> 64
62
59
8.44
6.75
6.21
5.48
8.48
6.79
6.27
5.56
8.37
73.74
75.98
77.09
77.88
64.47
76.31
77.32
77.43
64.25
87.15
89.16
90.50
91.73
84.25
89.27
90.61
91.84
86.26
29
17
15
13
26
19
15
13
26
NIST
Static Ranking
15.40
Cosine (α = 0.25)
14.88
Cosine (α = 0.50)
14.15
Cosine (α = 0.75)
12.87
Cosine (α = 1.00)
18.18
Entropy (α = 0.25) 14.82
Entropy (α = 0.50) 14.02
Entropy (α = 0.75) 12.63
Entropy (α = 1.00) 17.77
42.36
43.51
45.07
47.00
30.64
43.68
45.22
47.38
31.51
70.90
72.00
73.27
76.10
62.23
72.10
73.55
76.66
63.59
52
49
46
40
55
49
45
39
53
7.06
6.89
6.65
6.16
12.39
6.87
6.60
6.08
12.01
69.49
70.26
71.11
72.40
49.60
70.29
71.23
72.55
49.52
88.63
88.99
89.51
90.73
75.92
89.06
89.66
90.85
76.79
19
18
17
15
39
18
17
15
37
Table 9 reports the complete test grid with entropy-based initial scores s0 (q, m) and CFM-ID
feedback yq (m) held fixed. Every configuration starts with the Static top-four batch. Both propagation metrics improve S@R4, S@R16, and MVR over Static Ranking in all four settings for
α ∈ {0.25, 0.5, 0.75}. At α = 0.75, entropy gives slightly higher S@R16 throughout, while MVR
favors entropy in three settings and cosine in one. At α = 1, subsequent selections discard the
initial scores, and S@R4 falls below Static Ranking in every setting with either metric. This grid is
a descriptive sensitivity analysis; the main configuration remains cosine propagation with α = 0.75.
16
Under review as a conference paper at ICLR 2027
B
ACTIVE MS-FCP D ETAILS
B.1
N ETWORK A RCHITECTURE
The candidate encoder receives 12 features: the three energy-specific matching scores and their
mean s0 (q, m), their four standardized values across the candidate set, and the standard deviation,
range, maximum, and minimum of the three energy-specific scores. The static prior is the standardized s0 (q, m) divided by the learned temperature τ , which is constrained to [0.1, 10].
The pairwise feature vector xm,mv contains energy-specific spectral similarities ρm,mv and their
mean, minimum, and maximum; initial ranking scores s0 (q, m), s0 (q, mv ), and their difference;
and observed feedback yq (mv ) and residual r(mv ). The products ρ̄m,mv yq (mv ) and ρ̄m,mv r(mv )
encode geometry–feedback interactions, where ρ̄m,mv is the mean similarity across energies.
The global context hctx
pools candidate representations hm and verified feedback representations
t
:
hfb
v
m

v
hctx
= fctx Concat Pool{hm : m ∈ Cq }, Pool{hfb
,
t
mv : m ∈ Vt−1 }, ut
where fctx is a learned context encoder and Pool concatenates mean and element-wise max pooling.
The auxiliary feature vector ut contains the log candidate-set size log K, verified fraction |Vt−1 |/K,
and normalized collision energies from Eq . The resulting context hctx
is shared across candidates in
t
round t.
A fusion network ffuse forms the joint representation hjoint
m,t , from which a linear head predicts the
correction:

obs
ctx
hjoint
,
m,t = ffuse Concat hm , hm,t , ht
⊤ joint
∆θ (m | Fq , Ht−1 ) = w∆
hm,t + b∆ ,
where w∆ and b∆ are the weight vector and bias of the correction head.
All encoding and fusion networks have two linear layers with a hidden dimension of 64, SiLU
activation, and dropout of 0.1. Geometry-aware cross-attention has Nhead = 4 heads with 16dimensional value vectors, yielding the 64-dimensional feedback-conditioned representation hobs
m,t .
The correction head’s weights w∆ and bias b∆ are initialized to zero, and the learned temperature τ
starts at 1, so the initial model preserves the static ranking.
B.2
ROLLOUT C ONSTRUCTION
Rollout collection proceeds in stages. An intermediate ActiveMS-FCP model π0 , trained on priorrollout examples Dprior , collects greedy-rollout examples Dgreedy . A second model π1 , trained on
their union, collects stochastic-rollout examples Dstoch with Gumbel-top-B sampling (Kool et al.,
2019) at temperature 1.0. The final training set is
Dtrain = Dedup(Dprior ∪ Dgreedy ∪ Dstoch ) ,
where examples are deduplicated by (q, Vt−1 ). Examples are collected for decisions in rounds 2–16
while the target remains unverified. The final model is trained from scratch on this combined set.
B.3
AUXILIARY R ESIDUAL S UPERVISION
Let Uq,t = Cq \ (Vt−1 ∪ {m⋆ }) denote the unverified non-target candidates in a training example. The auxiliary head predicts their feedback residuals r(m) = yq (m) − s0 (q, m) from the joint
representation hjoint
m,t :


⊤ joint
r̂θ (m | Fq , Ht−1 ) = tanh wres
hm,t + bres ,
17
Under review as a conference paper at ICLR 2027
where wres and bres are the weight and bias of the residual head. The feedback-weighted residual
loss is
X
w(m) ℓSL1 (r̂θ (m | Fq , Ht−1 ) − r(m))
Lres =
m∈Uq,t
X
,
w(m)
m∈Uq,t
w(m) = 1 + 2yq (m).
Here, ℓSL1 is the Smooth-L1 loss with transition parameter 0.1. The residual head participates only
in training.
C
ACTIVE MS B ENCH D ETAILS
C.1
Q UERY C ONSTRUCTION
Queries are constructed from structure-annotated records in SpectraVerse 1.0.2 and NIST20/23.
Both benchmarks retain positive-ion Orbitrap MS/MS spectra with [M + H]+ adducts and scalar
NCE annotations. Spectra are grouped by acquisition conditions and InChIKey-14 (the first 14 characters of the InChIKey that disregard stereochemistry) (Heller et al., 2015). Each group must contain
nonempty spectra at three or more distinct collision energies.
Within each eligible group, an ordered triple of distinct energies is selected to minimize the total
absolute deviation from the NCE anchors 20, 30, and 40. One experimental spectrum is retained at
each selected energy, and the resulting spectrum–energy pairs form the query observation Sq .
C.2
C ANDIDATE S ET C ONSTRUCTION
For each target structure m⋆ , up to 512 PubChem decoys are selected from structures sharing its
molecular formula, ranked by ECFP4 Tanimoto similarity to the target. S4 chemical language models (Özçelik et al., 2024) trained separately on the molecular structures of each benchmark provide
the generated structure pools, which are filtered by the target’s molecular formula. After removing target matches and structures already selected from PubChem, up to 256 generated decoys are
selected by the same similarity criterion, followed by up to 255 sampled uniformly without replacement from the remaining pool.
Candidates are restricted to valid, neutral, single-component structures and deduplicated by
InChIKey-14. The target is retained once alongside the selected decoys, yielding a candidate set
Cq of up to 1,024 structures. When a source cannot fill its quota, the available candidates are retained; queries with fewer than 128 candidates are filtered out. Candidate order is randomized
before evaluation.
C.3
DATA S PLITS
SpectraVerse follows a component-based structural split. Target molecules form the nodes of a
graph, with an edge connecting two molecules if their MCES distance is below 10 or their ECFP4
Tanimoto similarity is at least 0.7. Each connected component is assigned as a whole to training,
validation, or test, with proportions of approximately 80%, 10%, and 10% respectively. Component
assignment accounts for molecular weight and heavy-atom count to balance molecular characteristics across splits. All queries associated with a target molecule inherit its split assignment.
NIST follows a temporal split, with NIST20 target molecules forming the training set. Molecules
newly appearing in NIST23 are filtered to retain targets whose maximum ECFP4 Tanimoto similarity to any training target is below 0.7. Among the retained targets, those connected by similarities of
at least 0.7 are grouped into connected components, which are assigned as a whole to two approximately equal validation and test splits, balancing target and query counts as well as molecular and
acquisition attributes.
18
Under review as a conference paper at ICLR 2027
C.4
ActiveMS propagates verification feedback to guide subsequent candidate selection. Because the
target structure is unknown during identification, structural similarity to it cannot be computed directly. Spectral feedback provides an accessible alternative: candidate spectra can be compared with
the query spectrum without knowing the target. This is useful only if spectral feedback yq (m) correlates with structural similarity between candidate m and target m⋆ . The following analysis tests
this assumption on both benchmarks.
Structural relatedness is measured by ECFP4 Tanimoto and normalized MCES similarity,


dMCES (m⋆ , m)
⋆
sMCES (m , m) = max 0, 1 −
,
nbond (m⋆ ) + nbond (m)
1000
1001
1002
1003
1004
1005
1006
1007
1008
1009
1010
1011
1012
1013
1014
1015
1016
1017
1018
1019
1020
1021
1022
1023
1024
1025
S IMULATED F EEDBACK AND S TRUCTURAL R ELATEDNESS
where dMCES is the MCES distance and nbond (m) counts the bonds in molecule m. Spectral feedback is computed from CFM-ID spectra projected onto a 15,000-bin grid spanning m/z 0–1,500,
normalized to unit total intensity, and compared via spectral-entropy similarity.
Per-query Spearman correlation ρ measures whether candidates with higher feedback tend to be
structurally closer to the target. Table 10 reports results for the 895 SpectraVerse and 6,671 NIST
test queries. Positive MCES correlations occur in 86.48% and 92.88% of queries respectively, with
positive correlations also predominating under ECFP4. Structural enrichment is the mean structural
similarity of the top 5% of non-target candidates ranked by feedback minus the query-level average.
This quantity is positive under both metrics on both benchmarks. The association is nonetheless
probabilistic: within the top-5% subsets, on average 24.24% of candidates on SpectraVerse and
20.62% on NIST have MCES similarity at or below the query median. These results characterize
feedback as a graded indicator of molecular relatedness, consistent with the association observed by
Uritboonthai et al. (2026) in experimental METLIN spectra.
Table 10: Structural information in non-target candidate feedback on the SpectraVerse and NIST
test splits.
Benchmark Structural measure Mean ρ ρ > 0 queries (%) Top-5% enrichment
C.5
SpectraVerse MCES
ECFP4
0.208
0.194
86.48
82.01
0.081
0.092
NIST
0.276
0.249
92.88
90.05
0.103
0.109
MCES
ECFP4
E XPERIMENTAL S PECTRAL C OVERAGE
Experimental spectral feedback requires reference spectra for candidate structures as well as query
targets. NIST23 is among the largest tandem MS libraries, containing 2.4 million spectra for 51,501
compounds.1 In the NIST23 records analyzed here, same-formula coverage is sparse: after deduplicating by InChIKey-14, excluding training molecules, and restricting to positive-ion Orbitrap/HCD
spectra with [M + H]+ adducts at three or more collision energies, the largest same-formula group
contains only 29 structures, well below the 128-candidate lower bound of ActiveMS Bench. Constructing candidate sets from experimental spectra alone is therefore infeasible at benchmark scale.
D
E XPERIMENTAL D ETAILS
D.1
N EURAL S PECTRUM P REDICTORS
Training. Both predictors are trained separately on the training spectra of SpectraVerse and NIST.
MassFormer is initialized with PCQM4Mv2-pretrained graph weights, while ICEBERG follows its
fragment-generation, intensity-prediction, and contrastive fine-tuning procedure. Training employs
Adam with batch sizes of 128 for MassFormer and 32 for ICEBERG. Initial learning rates are
1
https://www.nist.gov/programs-projects/nist23-updates-nist-tandem-andelectron-ionization-spectral-libraries
19
Under review as a conference paper at ICLR 2027
1026
1027
1028
1029
1030
1031
1032
1033
1034
1035
1036
1037
1038
1039
1040
1041
1042
1043
1044
1.4 × 10−4 for MassFormer, 9.96 × 10−4 for ICEBERG fragment generation, and 7.36 × 10−4 for
intensity prediction. Checkpoints are selected by minimum validation loss. Predictors trained on the
full training split provide predicted candidate spectra for benchmark evaluation.
Prediction and scoring. For each query, candidate spectra Ŝ(m, e) are predicted at the three
selected collision energies in Eq . Spectral representations span m/z 0–1,500 with 15,000 bins.
MassFormer retains the 100 highest-intensity output bins, whereas ICEBERG retains up to 100
highest-intensity predicted peaks before binning. Spectral-entropy matching against the experimental spectra yields energy-specific scores sj (q, m) and initial ranking scores s0 (q, m). For the in silico
spectral geometry, binned intensities are square-root transformed and L2 -normalized. The resulting
forward predictions Fq are cached and shared across planners evaluated with the same predictor.
D.2
Feedback Greedy uses α = 0.75 across all settings. ActiveMS-GP and ActiveMS-FCP hyperparameters are listed in Table 11. ActiveMS-FCP training states are resampled each epoch, balancing
queries and the round ranges 2–4, 5–8, and 9–16; AdamW is used with early stopping based on
internal validation loss. Models are trained with seeds 11, 23, 37, 53, and 71 in each setting.
Table 11: Planner configurations for each benchmark and neural spectrum predictor.
SpectraVerse
NIST
1045
1046
1047
1048
1049
1050
Parameter
1051
1052
1053
1054
1055
1056
1057
1058
1059
1060
1061
1062
1063
1064
1065
1066
1067
1068
1069
1070
1071
1072
1073
1074
1075
1076
1077
1078
1079
P LANNER T RAINING AND C ONFIGURATION
E
MassFormer ICEBERG MassFormer ICEBERG
ActiveMS-GP
Length-scale multiplier cℓ
Noise standard deviation σn
Correlation threshold
2.0
0.25
1.00
2.0
0.10
1.00
2.0
0.10
0.98
1.0
0.25
0.98
ActiveMS-FCP
Training states per epoch
Internal validation states
Auxiliary loss weight λres
12,000
1,500
0.20
12,000
1,500
0.20
12,000
1,500
0.20
8,000
1,000
0.10
R ELATED W ORK
Forward MS/MS prediction provides a practical route to molecule identification beyond the coverage
of experimental spectral libraries. By predicting spectra for candidate molecular structures and
comparing them with observed experimental spectra, these methods rank candidates by spectral
agreement. Neural spectrum prediction spans direct prediction from molecular representations and
explicit fragmentation modeling, with representative methods including GrAFF-MS (Murphy et al.,
2023), MassFormer (Young et al., 2024), 3DMolMS (Hong et al., 2023), SCARF (Goldman et al.,
2023), ICEBERG (Goldman et al., 2024; Wang et al., 2025), and GLACIER (Wang et al., 2026).
ActiveMS builds on spectra generated by frozen neural spectrum predictors to initialize candidate
rankings and define an in silico spectral geometry over candidate structures.
Candidate verification can provide spectral similarity feedback by comparing experimental spectra
of the candidate and the unknown target. The structural information conveyed by spectral similarity
underpins molecular networking (Wang et al., 2016), as well as learned similarity measures such as
Spec2Vec (Huber et al., 2021a) and MS2DeepScore (Huber et al., 2021b). Structure–spectrum fidelity analyses show that high spectral similarity is enriched among structurally related compounds,
although closely related structures can produce substantially different spectra (Uritboonthai et al.,
2026). This motivates treating spectral similarity feedback as informative but probabilistic evidence
to guide further candidate verification. ActiveMS investigates how feedback from unmatched verified candidates can revise the assessment of unverified candidates within the in silico spectral space.
This formulation is closely related to active search, which allocates a limited query budget to discover members of a target class (Garnett et al., 2012), with extensions to nonmyopic planning (Jiang
et al., 2017) and batch selection (Jiang et al., 2018). ActiveMS seeks a single target molecular
20
Under review as a conference paper at ICLR 2027
1080
1081
1082
1083
1084
1085
1086
1087
structure, with continuous spectral similarity feedback accompanying each identity check. Bayesian
optimization provides a related framework for selecting queries from posterior predictions and uncertainty (Shahriari et al., 2016). ActiveMS-GP models continuous feedback residuals with a Gaussian process and derives acquisition scores from the resulting posterior. ActiveMS-FCP models the
target structure with a neural posterior over candidate structures and selects candidates by posterior
probability. Its rollout-based training amortizes posterior updates conditioned on frozen forward
predictions and observed verification feedback, connecting to conditional neural processes (Garnelo
et al., 2018) and their attentive extensions (Kim et al., 2019).
1088
1089
1090
1091
1092
1093
1094
1095
1096
1097
1098
1099
1100
1101
1102
1103
1104
1105
1106
1107
1108
1109
1110
1111
1112
1113
1114
1115
1116
1117
1118
1119
1120
1121
1122
1123
1124
1125
1126
1127
1128
1129
1130
1131
1132
1133
21


---

## Table transcriptions (read from the page images)

Table 1: Statistics of the SpectraVerse and NIST benchmarks.

| Benchmark | Split | #Queries | #Molecules | #Spectra | Avg. #Cand. |
|---|---|---|---|---|---|
| SpectraVerse | Train | 7,161 | 7,161 | 21,483 | 845.0 |
| SpectraVerse | Validation | 895 | 895 | 2,685 | 770.8 |
| SpectraVerse | Test | 895 | 895 | 2,685 | 788.4 |
| NIST | Train | 18,994 | 18,759 | 56,982 | 819.7 |
| NIST | Validation | 6,673 | 6,672 | 20,019 | 775.3 |
| NIST | Test | 6,674 | 6,671 | 20,022 | 775.7 |

Table 2: Verification budgets and identification success rates (Rmax = 64, B = 4). "> 64": 90% coverage not reached within 64 rounds.

| Benchmark | Method | MF MVR | MF S@R4 | MF S@R16 | MF R@P90 | ICE MVR | ICE S@R4 | ICE S@R16 | ICE R@P90 |
|---|---|---|---|---|---|---|---|---|---|
| SpectraVerse | Random | 50.56 | 2.41 | 10.86 | > 64 | 50.56 | 2.41 | 10.86 | > 64 |
| SpectraVerse | Static Ranking | 24.88 | 27.49 | 50.95 | > 64 | 8.44 | 73.74 | 87.15 | 29 |
| SpectraVerse | Feedback Greedy | 18.66 | 33.85 | 63.46 | 64 | 5.48 | 77.88 | 91.73 | 13 |
| SpectraVerse | ActiveMS-GP | 14.78 | 35.87 | 72.07 | 42 | 4.49 | 80.67 | 93.18 | 10 |
| SpectraVerse | ActiveMS-FCP | 11.89 | 39.33 | 77.70 | 30 | 4.37 | 82.46 | 93.68 | 9 |
| NIST | Random | 49.90 | 2.92 | 11.82 | > 64 | 49.90 | 2.92 | 11.82 | > 64 |
| NIST | Static Ranking | 15.40 | 42.36 | 70.90 | 52 | 7.06 | 69.49 | 88.63 | 19 |
| NIST | Feedback Greedy | 12.87 | 47.00 | 76.10 | 40 | 6.16 | 72.40 | 90.73 | 15 |
| NIST | ActiveMS-GP | 9.70 | 52.02 | 83.19 | 25 | 4.71 | 76.40 | 93.90 | 10 |
| NIST | ActiveMS-FCP | 8.69 | 54.02 | 85.99 | 22 | 4.35 | 78.07 | 94.97 | 9 |

(MF = MassFormer, ICE = ICEBERG.)

Table 3: Ablation of ActiveMS-FCP on the NIST benchmark.

| Variant | MF MVR | MF S@R4 | MF S@R16 | MF R@P90 | ICE MVR | ICE S@R4 | ICE S@R16 | ICE R@P90 |
|---|---|---|---|---|---|---|---|---|
| Full ActiveMS-FCP | 8.69 | 54.02 | 85.99 | 22 | 4.35 | 78.07 | 94.97 | 9 |
| Prior rollouts only | 8.94 | 53.61 | 85.26 | 23 | 4.36 | 77.69 | 94.89 | 10 |
| Greedy rollouts only | 9.28 | 52.61 | 84.25 | 24 | 4.40 | 77.49 | 94.82 | 10 |
| Stochastic rollouts only | 8.75 | 53.40 | 85.67 | 22 | 4.45 | 77.28 | 94.79 | 10 |
| Zeroed Geometry | 15.41 | 42.71 | 70.90 | 53 | 6.95 | 70.03 | 88.95 | 18 |

Table 4: ActiveMS-FCP feedback correspondence (shuffled feedback), NIST, five-seed averages; Delta = Shuffled minus reference (mean +- std).

| Predictor | MVR Shuffled | MVR Delta vs Original | MVR Delta vs Static | S@R4 Shuffled | S@R4 Delta vs Original | S@R4 Delta vs Static |
|---|---|---|---|---|---|---|
| MassFormer | 15.35 | +6.67 +- 0.34 | -0.04 +- 0.22 | 42.31 | -11.71 +- 0.70 | -0.05 +- 0.53 |
| ICEBERG | 6.76 | +2.41 +- 0.14 | -0.30 +- 0.07 | 70.09 | -7.98 +- 0.50 | +0.60 +- 0.29 |

Table 5: Ablation of ActiveMS-FCP on SpectraVerse.

| Variant | MF MVR | MF S@R4 | MF S@R16 | MF R@P90 | ICE MVR | ICE S@R4 | ICE S@R16 | ICE R@P90 |
|---|---|---|---|---|---|---|---|---|
| Full ActiveMS-FCP | 11.89 | 39.33 | 77.70 | 30 | 4.37 | 82.46 | 93.68 | 9 |
| Prior rollouts only | 13.22 | 38.86 | 74.70 | 35 | 4.43 | 81.81 | 93.74 | 9 |
| Greedy rollouts only | 13.19 | 39.35 | 74.84 | 36 | 4.55 | 81.97 | 93.27 | 10 |
| Stochastic rollouts only | 13.03 | 38.84 | 75.20 | 35 | 4.54 | 81.83 | 93.09 | 10 |
| Zeroed Geometry | 24.91 | 27.55 | 50.79 | > 64 | 8.53 | 73.90 | 86.97 | 28 |

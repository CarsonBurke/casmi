<!-- Source: OpenReview forum https://openreview.net/forum?id=ZqoUV0nMb0 (ICLR 2027 Conference Submission32218, under review; revised PDF as of 2026-11-14, includes rebuttal-added Figures 5-6), PDF https://openreview.net/pdf?id=ZqoUV0nMb0 fetched 2026-11-19. Licence: CC BY 4.0 (per forum page). Conversion: reading-list PDF page edition (2026-anonymous-uncertfp-evidential-fingerprint-prediction), native text supplement per page; text extraction NOT certified (equations, tables and reading order may be garbled; check the page PNGs in the reading-list edition). Page-image markdown, PDF line numbers and the reference list removed; all other text kept. -->

# UncertFP: Uncertainty-Aware Multi-View Evidence Fusion for Molecular Fingerprint Prediction from Tandem Mass Spectra

Anonymous authors (double-blind ICLR 2027 submission).

<!-- page 1 -->
UNCERTFP: UNCERTAINTY-AWARE MULTI-VIEW EVI-
DENCE FUSION FOR MOLECULAR FINGERPRINT PRE-
DICTION FROM TANDEM MASS SPECTRA
Anonymous authors
Paper under double-blind review
ABSTRACT
Molecular fingerprint prediction from tandem mass spectrometry (MS/MS) is hin-
dered by incomplete fragmentation and by the fact that distinct molecular structures
can produce similar spectra. Existing methods rely mainly on a single view and
thus ignore complementary compositional cues. Moreover, similar bit-presence
probabilities can reflect different evidence strengths, obscuring whether a predic-
tion has weak or substantial support. Multiple views provide additional structural
information, but shared observations can inflate accumulated evidence and conflict-
ing views can undermine prediction. We propose UncertFP, an uncertainty-aware
multi-view evidence fusion framework that infers per-bit positive and negative
evidence from fragment-peak, neutral-loss, and peak-difference views. Specifically,
UncertFP adjusts the contribution of each view through bit reliability and uses
a learnable fusion coefficient to control evidence accumulation by interpolating
between direct accumulation and weighted averaging. Disagreement discounting
further reduces fused evidence when strongly supported views favor opposing bit
states. Subsequently, the fused evidence and the shared prior jointly yield a proba-
bilistic fingerprint and an uncertainty mass that quantifies evidence insufficiency.
We leverage the relative ranking of whole-fingerprint prediction errors to supervise
spectrum-level uncertainty, thereby enabling selective prediction. Across three
datasets, two encoders, and three fingerprint dimensionalities, UncertFP improves
Soft Tanimoto by 0.07-0.16 over baselines. The complete prediction and scor-
ing pipeline also improves candidate-structure ranking, while uncertainty-based
spectrum selection prioritizes predictions with lower average error.
1
INTRODUCTION
Tandem mass spectrometry (MS/MS) is widely used to annotate small-molecule structures in un-
targeted metabolomics through fragmentation-pattern analysis (Alseekh et al., 2021). Extended-
connectivity fingerprints (ECFPs), which encode local atomic environments as binary bits, serve
as a common structural representation for spectrum-based prediction and candidate-structure re-
trieval (Rogers & Hahn, 2010). In a typical spectrum-to-fingerprint workflow, a model first predicts a
molecular fingerprint from an observed spectrum and then ranks candidate structures by comparing
the predicted fingerprint with those computed from candidate molecules (D¨uhrkop et al., 2015; Gold-
man et al., 2023). Here, we focus on predicting molecular fingerprints given an MS/MS spectrum,
the precursor molecular formula, and the adduct type. This task is inherently ill-posed because a
limited set of fragmentation observations can be compatible with multiple molecular structures, while
acquisition conditions and adduct forms can substantially alter the spectrum of the same molecule;
consequently, many fingerprint bits cannot be uniquely determined from a single spectrum (Heinonen
et al., 2012; Stravs et al., 2022; Hoang et al., 2024; Liu et al., 2025).
Kernel methods, formula-aware encoders, and spectral pretraining have advanced this task by exploit-
ing spectral and fragmentation-tree similarities, incorporating neural representations into kernel-based
predictors, extracting structural cues from compositional information, and learning transferable repre-
sentations from large unlabeled spectral collections (D¨uhrkop et al., 2015; D¨uhrkop, 2022; Goldman
et al., 2023; Bushuiev et al., 2026). However, these advances do not resolve a fundamental limitation
of bit-presence probabilities: the same probability can reflect markedly different amounts of sup-
1


<!-- page 2 -->
porting evidence, making probability alone insufficient to distinguish a prediction based on scarce
information from one supported by substantial observations; see Appendix B.2 for detailed proof.
In fact, the same spectrum can derive views that capture more clues and supporting evidence, yet this
is often overlooked by existing methods. For example, fragment peaks represent the compositions
of observed fragments and provide direct evidence of retained substructures; neutral losses capture
the compositional differences between the precursor and its fragments, indicating what is lost during
fragmentation, and they complement the structural similarity information in fragment spectra; inter-
fragment differences describe compositional changes that point to related local substructures and
provide clues to molecular core structures (Aisporna et al., 2022; Xing et al., 2020). Although these
views expose distinct structural signals, they are derived from the same spectrum, share observations,
and may provide unequal or conflicting support for the state of an individual fingerprint bit.
As in Figure 1, for the same fingerprint bit, one view supplies weak evidence for one state, while the
other two supply strong evidence for opposing states. In such case, equal-weight probability averaging
gives weakly supported predictions the same influence as strongly supported ones. Conversely, direct
evidence accumulation can count shared information multiple times and inflate the apparent support
for the fused prediction without adequately accounting for disagreement among views. Multi-view
fusion for molecular fingerprint prediction therefore faces two challenges: how to allocate view
contributions while controlling the scale of evidence accumulation under shared observations; and
how to retain less evidence when strongly supported views favor opposing states, while falling back
to a shared prior when evidence is scarce across all views (Xu et al., 2024; Bezirganyan et al., 2025).
Precursor ion
Fragmentation
MS/MS spectrum
Intensity
m/z
j
i
+
Predict
Fingerprint
Bit k
?
Evidence for bit k
0
1
Fragment peaks (F)
Neutral losses (N)
Peak differences (∆)
i
j
P
+ −
i
i −
j
Weak evidence
Conflict
Figure 1: Illustrative example of sparse and conflicting evidence for one fingerprint bit across three
views of an MS/MS spectrum. In this example, the fragment-peak (F) view provides weak support,
whereas the neutral-loss (N) and peak-difference (∆) views provide stronger support for opposite
states. Bar lengths indicate evidence strength; red and green denote support for bit absence (0) and
presence (1), respectively.
To address these challenges, we propose UncertFP, an uncertainty-aware multi-view evidence fusion
framework for molecular fingerprint prediction. Specifically, UncertFP learns positive and negative
evidence for each fingerprint bit from the fragment-peak, neutral-loss, and peak-difference views,
thereby integrating structural information from different views. Since view reliability varies across
fingerprint bits, UncertFP introduces bit-wise weights to adjust the contribution of each view and
employs learnable interpolation between direct accumulation and weighted averaging to control
the scale of fused evidence under shared observations. When views with strong evidence support
opposite bit states, disagreement discounting further reduces the evidence retained after aggregation.
Combining the fused evidence with a shared prior gives per-bit Beta distributions whose means
form the probabilistic fingerprint and whose uncertainty masses quantify evidence insufficiency. The
training process jointly optimizes bit-wise classification and whole-fingerprint similarity. Further-
more, the ranking of whole-fingerprint errors provides supervision for spectrum-level uncertainty
mass, enabling its use in selecting spectra with lower prediction error. The main contributions are
summarized as follows:
1. We propose UncertFP, an uncertainty-aware multi-view evidence fusion framework for molecular
fingerprint prediction that integrates bitwise positive and negative evidence from three comple-
mentary views with a shared prior to generate a probabilistic fingerprint and uncertainty mass.
2


<!-- page 3 -->
2. We develop an evidence fusion mechanism that incorporates bitwise reliability weighting, a
learnable fusion coefficient, and disagreement discounting, and provide theoretical analyses of the
monotonicity of disagreement discounting and shrinkage toward the prior under low evidence.
3. We jointly optimize bitwise classification, whole-fingerprint similarity, and error-ranking to learn
probabilistic fingerprints while encouraging spectrum-level uncertainty mass to reflect whole-
fingerprint error ranking.
2
RELATED WORK
Spectrum-to-fingerprint prediction.
FingerID and CSI:FingerID map spectra to molecular fin-
gerprints through bitwise classification and probability estimation. Subsequent deep kernel and
neural models improve the representations used for this task (Heinonen et al., 2012; D¨uhrkop et al.,
2015; D¨uhrkop, 2022; Baygi & Barupal, 2024). Metabolite Inference with Spectrum Transformers
(MIST) improves fingerprint prediction through formula-aware spectral encoding (Goldman et al.,
2023). MultiView Projection (MVP) jointly aligns molecular graphs, fingerprints, individual spectra,
and consensus spectra through contrastive learning, then ranks candidates in the shared embedding
space (Zhou Chen & Hassoun, 2026). These fingerprint prediction methods focus on improving the
mapping from spectral representations to fingerprints, whereas MVP aligns different representations
for candidate retrieval. UncertFP constructs fragment-peak, neutral-loss, and peak-difference views
from the same spectrum. It estimates each view’s positive and negative evidence for every fingerprint
bit and incorporates evidence strength into fusion. Appendix A provides further comparisons of
spectral representations and downstream applications.
Evidential prediction and risk estimation.
Evidential Deep Learning (EDL) uses nonnegative
evidence to construct a Dirichlet distribution over class probabilities (Sensoy et al., 2018). Multi-
label evidential learning extends this formulation with per-label Beta distributions for co-occurring
classes (Zhao et al., 2023). The prior weight controls the relative influence of evidence and the prior,
allowing the model to represent evidence strength alongside the predictive mean (Chen et al., 2024).
The identifiability and risk interpretation of uncertainty measures from second-order distributions
depend on the training objective and evaluation protocol (Bengs et al., 2022; Juergens et al., 2024;
Shen et al., 2024). Failure prediction and selective prediction provide ways to use confidence for
assessing prediction quality and selecting samples (Corbi`ere et al., 2019; Geifman & El-Yaniv, 2017).
In contrast to failure prediction methods that learn true class probabilities, UncertFP supervises a
spectrum-level metric using the relative ordering of whole-fingerprint prediction errors. This metric
aggregates per-bit uncertainty mass, linking uncertainty mass to whole-fingerprint prediction quality
for spectrum selection.
Multi-view evidence fusion.
Trusted multi-view classification combines predictions and reliability
across views by aggregating evidential opinions (Han et al., 2023; Liu et al., 2022; 2023). Evidential
Conflictive Multi-view Learning (ECML) aggregates opinions through an operation equivalent to
evidence averaging to handle differences in view reliability (Xu et al., 2024). Discounted Belief
Fusion (DBF) measures conflict using probability distances and joint certainty, discounts individual
opinions, and then applies generalized averaging (Bezirganyan et al., 2025). These methods account
for conflict, but compositional views of the same spectrum also share observations. This requires
assigning view contributions per binary fingerprint bit and controlling the accumulation of shared
information. In contrast to ECML’s evidence averaging, UncertFP assigns view contributions through
bitwise reliability weights. A global learnable fusion coefficient controls the combination of direct
accumulation and weighted averaging. Whereas DBF discounts individual opinions before fusion,
UncertFP discounts aggregated positive and negative evidence according to disagreement at each
fingerprint bit. The shared prior is then added once to the discounted evidence.
3
PROBLEM FORMULATION
Given an MS/MS spectrum and its precursor information, we aim to predict the molecular fingerprint
and quantify evidence insufficiency for each bit. The input spectrum S = {(mi, Ii)}L
i=1 contains L
peaks, where mi and Ii denote the mass-to-charge ratio and relative intensity of peak i. The precursor
information is M = (cprec, aadduct), where cprec ∈ND
0 records atom counts in a fixed order of
3


<!-- page 4 -->
D elements and aadduct denotes the adduct type. For spectrum n, the prediction target is a K-bit
molecular fingerprint yn ∈{0, 1}K, with yn,k = 1 indicating an active bit.
Similar bit-presence probabilities can reflect different evidence strengths. The model therefore outputs
a probabilistic fingerprint µn ∈[0, 1]K together with per-bit uncertainty masses un ∈[0, 1]K that
quantify evidence insufficiency. These outputs support spectrum selection and candidate-structure
ranking. Bold symbols denote vectors; we omit the sample index n when considering a single
spectrum.
4
UNCERTAINTY-AWARE MULTI-VIEW EVIDENCE FUSION AND FINGERPRINT
PREDICTION
Complementary compositional views provide evidence for fingerprint prediction, but shared observa-
tions and conflicting predictions require control over evidence accumulation and retention. UncertFP
therefore estimates positive and negative evidence from each view, combines them through bitwise
reliability weights and a learnable fusion coefficient, and discounts disagreement (Figure 2). The re-
tained evidence and a shared prior define per-bit Beta distributions through a conjugate Beta–Bernoulli
update parameterization (Sensoy et al., 2018; Chen et al., 2024). Their means form the probabilistic
fingerprint, while uncertainty mass quantifies evidence insufficiency. To use this uncertainty for
spectrum selection, error-ranking supervision aligns its spectrum-level ranking with whole-fingerprint
prediction errors.
MS/MS
F
N
∆
+
−
−
Shared
encoder
Evidence
head
F
N
∆
Bit evidence
Absent
Present
Reliability score
Evidence
F
N
∆
Weights
F
N
∆
Weighted average
Sum
0
1
F
N
∆
Fusion
Disagreement
N
∆
Less evidence
Shared
prior
Beta
Fingerprint
Uncertainty
Figure 2: UncertFP evidence fusion and fingerprint prediction. The fragment-peak (F), neutral-loss
(N), and peak-difference (∆) views share an encoder to estimate per-bit positive and negative evidence.
Bitwise reliability weighting and a learnable coefficient η interpolate between direct accumulation
and reliability-weighted averaging; disagreement discounting by δk reduces retained evidence. The
retained evidence and a shared prior define per-bit Beta distributions whose means µ and uncertainty
masses u form the outputs. Pale outlines mark pre-discount evidence; bars and shades are illustrative.
4.1
SPECTRAL VIEWS AND VIEW-SPECIFIC EVIDENCE
Complementary compositional views capture observed fragments and their relationships to the
precursor and to one another. Neutral losses and pairwise fragment mass differences support molecular
similarity analysis (Aisporna et al., 2022; Xing et al., 2020). Using MIST preprocessing and
subformula representations (Goldman et al., 2023), we construct three views. For annotated peaks,
the fragment-peak view uses formula vectors ci and transformed intensities ˜︁Ii. The neutral-loss and
peak-difference views use cprec −ci and ci −cj, respectively, with peak differences directed from
higher to lower mass. We retain componentwise nonnegative composition differences and append a
token encoding the precursor formula and adduct type to each sequence (Appendix C.2).
We denote the fragment-peak, neutral-loss, and peak-difference views by F, N, and ∆, respectively.
For each view v ∈V = {F, N, ∆}, a shared encoder produces a representation hv and bit-presence
probabilities πv. To distinguish evidence strength from bit-presence probability, an evidence head
estimates how much support each view provides and how it should contribute to fusion. It projects
hv to 256 dimensions, followed by layer normalization and a sigmoid linear unit (SiLU). Two linear
4


<!-- page 5 -->
maps produce evidence preactivations ℓv ∈RK and reliability scores qv ∈RK. A capped softplus
converts ℓv,k into positive, bounded evidence strength κv,k. We then use πv,k to divide this evidence
into support for bit presence and absence, as defined below. Appendix C.3 specifies the transformation
and its bounds.
Definition 1 (View-specific evidence mapping). For each view v and fingerprint bit k, given πv,k ∈
(0, 1), κv,k > 0, prior bit-presence probability ak ∈(0, 1), and prior strength W > 0, define
rv,k = κv,kπv,k and sv,k = κv,k(1 −πv,k) as positive and negative evidence. The view-specific
uncertainty mass and predictive mean are
uv,k =
W
κv,k + W ,
µv,k = (1 −uv,k)πv,k + uv,kak.
(1)
Less evidence raises uv,k and pulls µv,k toward ak. These quantities feed view weighting and
evidence fusion in Eqs. 2–3; after fusion, Un supports spectrum selection and 1 −u supports
candidate ranking.
4.2
CONFLICT-AWARE FUSION AND PER-BIT PREDICTION
Because the views share spectral observations, direct summation can lead to excessive evidence
accumulation. Their reliability also varies across fingerprint bits, so fusion must control both view
contributions and the amount of retained evidence. Subjective logic uses cumulative fusion for
independent evidence and averaging fusion for dependent evidence (Jøsang et al., 2010; van der
Heijden et al., 2018). Accordingly, UncertFP interpolates between direct accumulation and bitwise
reliability-weighted averaging using a global learnable scalar η ∈[0, 1]. For each fingerprint bit k,
the reliability scores qv,k and the available-evidence fractions 1 −uv,k jointly determine the view
weights:
λv,k = softmaxv∈V[qv,k + γ log sg(max{1 −uv,k, εu})] ,
(2)
where softmax normalizes across views, γ ≥0 controls the influence of the evidence fraction, and
εu > 0 lower-bounds the logarithm’s argument. The stop-gradient operator sg(·) preserves input
values while blocking gradients through this term. Thus, for each bit k, the aggregated positive and
negative evidence components are given by the following expressions, with ∑︁
v∈V λv,k = 1:
r(0)
k
= (1 −η)
∑︂
v∈V
rv,k + η
∑︂
v∈V
λv,krv,k,
s(0)
k
= (1 −η)
∑︂
v∈V
sv,k + η
∑︂
v∈V
λv,ksv,k.
(3)
where λv,k controls contributions within the weighted term, while adjustment coefficient η controls
the total evidence and the influence of learned weights. Appendix C.3 gives their parameterizations
and settings.
Even after controlling accumulation, strong views may disagree on bit-presence probabilities. To
determine how much of their combined evidence to retain, we quantify per-bit disagreement using
probability distance and joint certainty (Xu et al., 2024; Bezirganyan et al., 2025):
χk =
2
|V|(|V| −1)
∑︂
v<v′
|µv,k −µv′,k| (1 −uv,k)(1 −uv′,k),
(4)
where v < v′ counts each unordered pair once, and the joint evidence fraction reduces contributions
from weak-evidence views. Then, we retain evidence using δk = exp(−τχk), where strength τ > 0
is learnable.
rk = δkr(0)
k ,
sk = δks(0)
k .
(5)
With τ and undiscounted evidence fixed, greater disagreement reduces total evidence while preserving
its positive-to-negative ratio. For |V| = 1, we define χk = 0 because no pair of views is available.
To provide a reference when retained evidence is weak, we use the clipped training frequency ak
and fixed strength W to define a shared prior Beta(Wak, W(1 −ak)). Since all views share this
reference, its contributions are added only once after fusion and discounting. For a query (S, M), let
ρk denote the random bit-presence probability, while ak remains its fixed prior mean. The retained
evidence determines the Beta shape parameters αk = rk + Wak and βk = sk + W(1 −ak):
5


<!-- page 6 -->
ρk | S, M ∼Beta(αk, βk),
µk =
αk
αk + βk
,
uk =
W
rk + sk + W .
(6)
The means form the probabilistic fingerprint µ = (µk)K
k=1, while u = (uk)K
k=1 quantifies evidence
insufficiency for its bits.
To characterize how discounting changes prediction, consider one bit and write E = r + s > 0
and p = r/E, omitting k. Equation 6 gives u = W/(E + W) and µ = (1 −u)p + ua, hence
|µ −a| = (1 −u)|p −a|. Discounting scales both evidence components equally, changing E while
preserving p.
Proposition 1 (Monotonicity of disagreement discounting). Fix the prior parameters, τ > 0, and the
undiscounted evidence with total E0 > 0. As χ increases, E = e−τχE0 strictly decreases, u strictly
increases, and |µ −a| is nonincreasing.
Proposition 2 (Shrinkage toward the prior under low evidence). Fix p ∈[0, 1], a ∈(0, 1), and
W > 0. As E →0+, u →1 and µ →a. If p = a, then µ = a for every E > 0, although u varies
with E.
Proofs are provided in Appendices B.1 and B.2. Together, the propositions justify the downstream
use of uncertainty: conflict increases u and shrinks predictions toward the prior, whereas weak
evidence yields prior fallback. These properties motivate Eq. 5, Un-based spectrum retention, and
1 −u-weighted candidate ranking, evaluated in Secs.5.1, 5.2, and 5.3.
4.3
TRAINING OBJECTIVE AND CANDIDATE-STRUCTURE RANKING
We jointly optimize bitwise prediction, whole-fingerprint overlap, and spectrum-level uncertainty
ranking with class-weighted BCE, Soft Tanimoto, and ranking losses.
Soft Tanimoto measures active-bit overlap without rewarding joint absence; its weighted form
also supports evidential candidate scoring. For any soft fingerprint z ∈[0, 1]K, binary fingerprint
b ∈{0, 1}K, and nonnegative bit weights w ∈RK
≥0, the training errors and candidate scores share a
weighted Tanimoto function, defined as
Tan(z, b; w) =
wT(z ⊙b)
max
{︁
wT(︁
z + b −z ⊙b
)︁
, εT
}︁,
(7)
where ⊙denotes elementwise multiplication, T denotes transposition, and εT > 0 lower-bounds the
denominator. For spectrum selection, Eq. 8 summarizes each spectrum by whole-fingerprint error en
and mean uncertainty mass Un:
en = 1 −Tan(µn, yn; 1),
Un = 1
K
K
∑︂
k=1
un,k,
(8)
where 1 is the K-dimensional all-ones vector. Within minibatch B, the Soft Tanimoto loss Lsim =
1
|B|
∑︁
n∈B en measures mismatch, while pairs in Prank = {(n, n′) ∈B2 : en > en′ + ∆e} train Un
to follow the error ranking; the ranking loss is
Lrank =
1
|Prank|
∑︂
(n,n′)∈Prank
max {0, mrank −Un + Un′} ,
(9)
where mrank > 0 is the target margin; the loss is zero when the pair set is empty.
Ultimately, the overall objective of UncertFP is
L = λBCELBCE + λsimLsim + λrankLrank.
(10)
where class-weighted BCE λBCE supervises bits, while Soft Tanimoto and ranking losses supervise
fingerprint overlap and uncertainty ranking; Appendix C.5 gives formula details and settings.
At inference, lower Un prioritizes spectra. Candidate ranking uses Tu(x) = Tan(µ, g(x); 1 −u)
and R(x) = Tu(x) −λV ˆ︁σB(x); Appendices B.3 and B.4 give sampling and variance details.
6


<!-- page 7 -->
5
EXPERIMENTS
We evaluate UncertFP on three datasets:
CANOPUS (Goldman et al., 2023), MassSpec-
Gym (Bushuiev et al., 2024), and SpectraVerse-positive (Gupta et al., 2026), against matched
MIST (Goldman et al., 2023) and DiffMS (Bohde et al., 2025) baselines under each dataset, encoder,
and fingerprint-dimensionality setting. Soft and Binary Tanimoto measure probabilistic and thresh-
olded fingerprint overlap with the ground truth, respectively; candidate ranking uses Acc@k and
MRR, and selective risk is mean error 1 −Soft at matched coverage. Dataset and protocol details are
provided in Appendices C.1 and C.6.
5.1
MOLECULAR FINGERPRINT PREDICTION AND CANDIDATE-STRUCTURE RANKING
Fingerprint prediction. Across two spectral encoders and three fingerprint dimensionalities, three
datasets with 1024-, 2048-, and 4096-bit fingerprints yield 18 paired comparisons using weights
trained in our experiments. We additionally evaluate four pairs initialized from released 4096-
bit encoder weights on CANOPUS and MassSpecGym; within each pair, UncertFP starts from
the corresponding baseline weights. As shown in Table 1, UncertFP consistently improves both
fingerprint metrics across all trained-weight pairs, with absolute gains of 0.07–0.16 in Soft Tanimoto
and 0.06–0.19 in Binary Tanimoto. For example, on CANOPUS, UncertFP improves DiffMS-4096
from 0.31 to 0.47 in Soft Tanimoto and from 0.40 to 0.51 in Binary Tanimoto. Both metrics also
improve in all four released-weight comparisons, so the gains are consistent across datasets, encoders,
dimensionalities, and initialization sources.
Table 1: Molecular fingerprint prediction on three datasets. Rows marked “released” use encoder
weights released by the original authors; all other rows use weights trained in our experiments.
UncertFP initializes from the corresponding baseline weights. Slashes indicate unavailable released
encoder weights. Bold values mark the higher score in each pair; ↑indicates that higher is better.
CANOPUS
MassSpecGym
SpectraVerse-positive
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-1024
0.28
0.35
0.21
0.26
0.24
0.19
UncertFP-MIST-1024
0.39
0.48
0.33
0.45
0.38
0.31
MIST-2048
0.31
0.37
0.22
0.31
0.23
0.20
UncertFP-MIST-2048
0.45
0.50
0.36
0.43
0.35
0.37
MIST-4096
0.34
0.43
0.24
0.35
0.27
0.32
UncertFP-MIST-4096
0.48
0.52
0.38
0.49
0.39
0.43
MIST-4096 (released)
0.33
0.44
0.23
0.28
/
/
UncertFP-MIST-4096 (released)
0.47
0.51
0.37
0.46
/
/
DiffMS-1024
0.28
0.39
0.29
0.37
0.26
0.30
UncertFP-DiffMS-1024
0.41
0.46
0.38
0.48
0.41
0.43
DiffMS-2048
0.29
0.38
0.31
0.42
0.25
0.27
UncertFP-DiffMS-2048
0.43
0.49
0.39
0.50
0.40
0.45
DiffMS-4096
0.31
0.40
0.35
0.46
0.29
0.37
UncertFP-DiffMS-4096
0.47
0.51
0.42
0.52
0.44
0.48
DiffMS-4096 (released)
0.33
0.45
0.33
0.44
/
/
UncertFP-DiffMS-4096 (released)
0.47
0.53
0.41
0.53
/
/
Candidate ranking. Because fingerprint overlap does not directly test whether predicted fingerprints
identify the true molecule among structures sharing a formula, we evaluate trained 4096-bit models
on identical candidate sets within each dataset. UncertFP improves Acc@1 by 0.92–10.37 percentage
points and raises DiffMS-4096 MRR from 0.53 to 0.60 on MassSpecGym; complete candidate-set
details and retrieval results are provided in Appendix D.
5.2
ABLATION STUDIES
Complementarity of spectral views. We ablate the Fragment-peak (F), Neutral-loss (N), and Peak-
difference (∆) views, together with view fusion, across all 18 configurations, holding data splits,
7


<!-- page 8 -->
Table 2: CANOPUS spectral-view ablation using trained 4096-bit encoders. Checkmarks ✓denote
included views; bold marks column maxima.
Spectral views
MIST-4096
DiffMS-4096
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-4096 / DiffMS-4096
✓
0.34
0.43
0.31
0.40
UncertFP-F
✓
0.36
0.45
0.32
0.41
UncertFP-N
✓
0.35
0.43
0.31
0.40
UncertFP-∆
✓
0.39
0.40
0.29
0.40
UncertFP-FN
✓
✓
0.43
0.50
0.42
0.50
UncertFP-F∆
✓
✓
0.41
0.50
0.41
0.50
UncertFP-N∆
✓
✓
0.41
0.49
0.41
0.49
UncertFP-FN∆
✓
✓
✓
0.48
0.52
0.47
0.51
initialization, training budgets, and checkpoint selection fixed within each comparison. We report
representative results for MIST-4096 and DiffMS-4096 on CANOPUS in Table 2, with complete
results provided in Appendix E. Fusing views consistently outperforms individual views for both
encoders, and a view’s standalone performance does not fully reflect its contribution to fusion.
For DiffMS-4096 on the CANOPUS dataset, the UncertFP-∆achieves lower Soft Tanimoto than
UncertFP-F (0.29 vs. 0.32), yet adding ∆to UncertFP-FN improves Soft Tanimoto from 0.42 to 0.47.
The full UncertFP-FN∆achieves the highest Soft and Binary Tanimoto for both encoders, and this
advantage holds across all the configurations. These results support the complementary value and
necessity of using three spectral views and validate the effectiveness of our UncertFP.
Contribution of ranking supervision. We ablate each loss by setting its weight to zero. Adding
ranking supervision to class-weighted BCE and Soft Tanimoto improves both fingerprint metrics by
0.01–0.03 across all settings; complete configurations and results are provided in Appendix F.
Effectiveness of evidence fusion. Using the same three views, we compare uniform probability
averaging, deterministic bitwise weighting, and UncertFP to determine whether the gains come from
evidence-aware fusion rather than from adding views alone. EqualAvg < DetFusion < UncertFP
holds for both metrics across all evaluated settings, indicating that the gains arise from reliability-
and conflict-aware fusion; complete comparisons are provided in Appendix G.
Contributions of disagreement discounting and the learnable fusion coefficient. As the learnable
fusion coefficient η controls evidence accumulation and disagreement discounting controls evidence
retained under conflict, we cross fixed versus learned η with disabled versus enabled discounting. For
CANOPUS DiffMS-4096, discounting raises Soft from 0.41 to 0.45 at η = 0.5, and learning η with
discounting retained raises it to 0.47; across all 18 configurations, each component improves both
metrics and their combination performs best, as detailed in Appendix H.
5.3
SPECTRUM SELECTION USING UNCERTAINTY MASS
Predictive entropy measures ambiguity in predicted probabilities, whereas uncertainty mass measures
evidence insufficiency. To compare their ranking utility with predictions held fixed, we rank the
spectra of the 22 configurations across the three datasets in ascending order of mean uncertainty mass
or mean bitwise predictive entropy. We evaluate selective risk, defined as the mean error 1 −Soft
among spectra retained at the same coverage, against random ranking and the infeasible error-oracle
lower bound. As shown in Figures 4–6 (protocol in Appendix C.7), at 25% and 50% coverage,
uncertainty-mass ranking has lower observed selective risk than entropy ranking and random ranking
in all 22 configurations. Selective risk generally decreases as coverage decreases across both encoders,
all three self-trained dimensionalities, and the four released configurations, so uncertainty mass yields
the lower observed selective risk across all three datasets.
5.4
CASE STUDIES
Two structural patterns recur among the spectra that baseline predictors misread. The first is a large
ring, whose cleavages can follow a chain-like fragmentation route and thus produce a spectrum
resembling that of an open-chain molecule. The second is a repeated substructure, such as a nitrogen-
8


<!-- page 9 -->
or oxygen-containing heterocycle, whose local fragmentation pattern appears several times within
one molecule so that different molecules carrying it produce mutually similar spectra. In both patterns
the peaks alone do not separate the molecules, and the baseline responds with low probabilities for
bits whose ground-truth states differ. Both patterns follow from how these molecules fragment, so
the look-alikes recur rather than arise from measurement noise.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
(a)
(b)
C46H60N2O13
C39H50O20
Soft Tanimoto 0.083
Soft Tanimoto 0.699
Binary reference
y ∈{0, 1}
Soft Tanimoto 0.124
Soft Tanimoto 0.838
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
A
B
C
D
E
F
G
H
I
J
K
L
A
B
C
D
E
F
G
Figure 3: Recovery of annotated fingerprint bits in (a) a larger ring and (b) repeated oxygen-containing
heterocycles. Each panel shows the molecular structure, baseline and UncertFP probabilistic fin-
gerprints, and ground truth. Letters link local environments to hashed bits; one bit may represent
multiple environments. Grids show a subset in matching bit order, with gray padding; Soft uses all
4096 bits.
Figure 3 examines two SpectraVerse-positive MIST-4096 cases, one per pattern. For the larger ring
(a), the baseline assigns probabilities of 0.022–0.136 to the 12 annotated positive bits, and for the
repeated oxygen-containing heterocycles (b), 0.003–0.051 to the seven annotated bits. UncertFP
raises these probabilities to 0.993–0.995 and 0.933–0.994, recovering every annotated bit at the 0.5
threshold, and Soft Tanimoto increases from 0.083 to 0.699 and from 0.124 to 0.838, respectively.
The difference lies not in the spectra, which remain similar to those of competing structures, but in
the evidence they carry: because positive and negative evidence is represented per bit and per view,
an ambiguous fragmentation pattern can support a present bit strongly in one molecule and only
weakly in another. Appendix I extends this analysis to further molecules.
6
DISCUSSION AND CONCLUSION
In this paper, we propose UncertFP, an uncertainty-aware multi-view evidence fusion framework for
molecular fingerprint prediction from tandem mass spectra that distinguishes evidence strength from
predictive probability. UncertFP models bitwise positive and negative evidence across complementary
spectral views, integrating reliability weighting, a learnable fusion coefficient, and disagreement
discounting under a shared prior to produce probabilistic fingerprints and uncertainty mass. Experi-
ments across three datasets, two spectral encoders, and three fingerprint dimensionalities demonstrate
consistent improvements in molecular fingerprint prediction, while the complete prediction and
scoring pipeline also improves candidate-structure ranking. Beyond prediction accuracy, spectrum-
level uncertainty mass, supervised through the relative ordering of whole-fingerprint errors, supports
selective prediction and yields lower observed selective risk than predictive entropy.
9


<!-- page 10 -->
AI USE STATEMENT
We used generative AI tools to assist with language polishing. The authors reviewed the AI-assisted
content and take responsibility for the final content of this paper.
REFERENCES
[References removed.]

<!-- page 13 -->
The appendix follows the paper’s argument from problem framing to empirical evidence. We first
position UncertFP relative to related representation, uncertainty, and fusion methods; then prove
how disagreement and insufficient evidence affect the proposed quantities. We next specify the data,
training, and evaluation protocols, followed by complete candidate-ranking and ablation results. We
close with qualitative fingerprint-recovery cases that connect aggregate metrics to local molecular
environments.
A
ADDITIONAL COMPARISONS WITH RELATED METHODS
This appendix asks three questions that connect related methods to UncertFP’s design: what spectral
information is represented, what prediction target is supervised, and at which stage reliability
or conflict is handled. These questions distinguish representation learning, cross-representation
alignment, risk estimation, and evidence fusion—the four design choices needed to interpret the
comparison below.
Spectral representations and structure prediction.
Which spectral relationships become avail-
able to a fingerprint predictor depends on the representation. Fragmentation trees organize can-
didate fragmentation relationships, and multiple kernel learning combines them with spectral fea-
tures (Rasche et al., 2011; Shen et al., 2014). Sparse interactions between peaks and neural spectrum-
to-fingerprint mappings provide additional approaches to extracting structural information (Nguyen
et al., 2018; Baygi & Barupal, 2024). Large-scale spectral pretraining learns transferable representa-
tions (Bushuiev et al., 2026), while MIST explicitly encodes peak formulae and inter-peak formula
differences (Goldman et al., 2023). UncertFP constructs three compositional views so that fragment,
precursor–fragment, and interfragment information can contribute separate positive and negative
evidence to each fingerprint bit.
Alignment across representations and fingerprint applications.
Multi-view approaches differ
in the information represented by their views and the predictions those views support. MVP aligns
molecular graphs, fingerprints, individual spectra, and consensus spectra through pairwise contrastive
objectives, then ranks candidates by embedding similarity (Zhou Chen & Hassoun, 2026). Con-
sensus spectra combine multiple measurements of the same molecule. UncertFP instead constructs
three views of one spectrum and fuses their support for individual fingerprint bits, producing both
bit-presence probabilities and uncertainty mass. Fingerprints also support structure generation in
MSNovelist, DiffMS, and FRIGID (Stravs et al., 2022; Bohde et al., 2025; 2026). Our downstream
evaluation ranks structures within a supplied candidate set using fingerprint similarity and variability
in sampled scores.
Prediction targets for risk estimation.
The target of a confidence measure determines which
prediction decisions it can support. COSMIC combines candidate scores and spectrum-related
features to assess top-ranked CSI:FingerID annotations (Hoffmann et al., 2022). Our selection
task concerns the quality of the entire predicted fingerprint. We therefore supervise spectrum-level
uncertainty mass using the relative ordering of whole-fingerprint errors and evaluate the mean error of
retained spectra. Multi-label evidential learning provides per-label Beta distributions for co-occurring
labels (Zhao et al., 2023). UncertFP applies this representation to fingerprint bits, with prior means
determined by training-set bit frequencies.
Reliability weights and the stage of discounting.
Quality-aware Multimodal Fusion (QMF) uses
historical unimodal losses to constrain fusion weights (Zhang et al., 2023), whereas our ranking
supervision acts on spectrum-level uncertainty mass derived from fused predictions. Computational-
trust methods learn instance-specific, probability-sensitive view discounts (Lu et al., 2025). ECML
aggregates opinions through evidence averaging, and DBF discounts individual opinions before
generalized averaging (Xu et al., 2024; Bezirganyan et al., 2025). UncertFP assigns contributions at
the fingerprint-bit level and controls the balance between direct accumulation and weighted averaging.
Inter-view disagreement then discounts the aggregated positive and negative evidence, after which
the shared prior is added once. This construction separates the allocation of view contributions from
the reduction of retained evidence under conflict.
13


<!-- page 14 -->
B
THEORETICAL PROOFS
Building on these design choices, the proofs answer four linked questions. First, does the discounting
rule respond to inter-view conflict by retaining less evidence while preserving the positive-versus-
negative balance? Second, when all views provide little support, does the predictive mean fall back to
the shared prior while uncertainty mass records the loss of support? Third, does uncertainty-mass-
weighted similarity recover the ranking induced by the true fingerprint in the ideal limit? Finally,
how does per-bit posterior variance enter the variability of a sampled candidate score? We retain the
main-text notation, omitting sample indices and, in scalar analyses, bit indices. Each result specifies
the quantities held fixed. Sampling expectations and variances condition on the query spectrum S,
precursor information M, and trained model parameters.
B.1
MONOTONICITY OF EVIDENCE AND UNCERTAINTY MASS WITH INTER-VIEW
DISAGREEMENT
First, we ask whether the discounting rule has the intended response to inter-view conflict: as
disagreement grows, does it retain less evidence while preserving the positive-versus-negative
balance? Fix one fingerprint bit and its undiscounted evidence r(0), s(0) ≥0, with total evidence
E0 = r(0) + s(0) > 0 and positive-evidence fraction p0 = r(0)/E0. Keep the prior parameters
a ∈(0, 1), W > 0, and discount strength τ > 0 fixed. For disagreement χ ≥0, the discounting rule
gives
E(χ) = e−τχE0,
u(χ) =
W
E(χ) + W ,
µ(χ) = (1 −u(χ))p0 + u(χ)a.
(11)
Proof. Differentiating with respect to χ yields
dE(χ)
dχ
= −τE(χ) < 0,
du(χ)
dχ
= τu(χ)(1 −u(χ)) > 0.
(12)
Both evidence components receive the same discount: r(χ) = e−τχr(0) and s(χ) = e−τχs(0). Their
positive-evidence fraction remains p0, giving
|µ(χ) −a| = (1 −u(χ))|p0 −a|,
d|µ(χ) −a|
dχ
= −τu(χ)(1 −u(χ))|p0 −a| ≤0.
(13)
Increasing disagreement therefore strictly reduces total evidence and increases uncertainty mass.
The predictive mean moves toward the prior mean when p0̸ = a and remains at a when p0 = a.
Disagreement discounting increases prior influence while preserving the balance between positive
and negative evidence.
B.2
SHRINKAGE TOWARD THE PRIOR AS EVIDENCE VANISHES
After conflict is considered, we ask what happens when all views provide little support: does the
predictive mean fall back to the shared prior, and does uncertainty mass still record the loss of
support? Fix one fingerprint bit, the prior parameters a ∈(0, 1), W > 0, and the positive-evidence
fraction p = r/(r + s) ∈[0, 1]. For total evidence E = r + s > 0,
u =
W
E + W ,
µ = (1 −u)p + ua.
Proof. Holding p fixed gives
du
dE = −
W
(E + W)2 < 0,
|µ −a| =
E
E + W |p −a|.
(14)
14


<!-- page 15 -->
As E →0, uncertainty mass approaches 1, while |µ −a| →0 and hence µ →a. When p = a,
every E > 0 yields µ = a, although u = W/(E + W) varies with E. This explains why uncertainty
mass complements the predicted probability: identical means can correspond to different levels of
evidential support.
B.3
LIMITING RANKING CONSISTENCY OF UNCERTAINTY-MASS-WEIGHTED TANIMOTO
With the limiting behavior of the fused prediction established, we next ask whether uncertainty-mass-
weighted similarity recovers the ranking induced by the true fingerprint in the ideal limit.
Corollary 1 (Limiting ranking consistency of uncertainty-mass-weighted Tanimoto). Fix a query
spectrum and its precursor information, with a finite nonempty candidate set C(S, M). Let y∗denote
its ground-truth binary fingerprint, corresponding to yn in the main text. If µ →y∗, u →0, and the
limiting scores are distinct, then
Tu(x) = Tan
(︁
µ, g(x); 1 −u
)︁
−→T ∗(x) = Tan
(︁
y∗, g(x); 1
)︁
.
(15)
Sufficiently close to this limit, Tu and T ∗induce the same candidate ranking.
Proof. Write the predicted and limiting scores as
Tu(x) = Tan(µ, g(x); 1 −u),
T ∗(x) = Tan(y∗, g(x); 1).
(16)
The result is immediate for a singleton candidate set. For at least two candidates, µ →y∗and u →0
imply 1 −u →1. Because εT > 0, weighted Tanimoto is continuous, giving Tu(x) →T ∗(x) for
every candidate. Finiteness and distinct limiting scores give a positive minimum gap,
∆gap = min
x̸=x′ |T ∗(x) −T ∗(x′)| > 0.
(17)
Pointwise convergence on a finite set implies uniform convergence. Thus, sufficiently close to the
limit,
max
x∈C(S,M) |Tu(x) −T ∗(x)| < ∆gap
2
.
(18)
Every pairwise score difference retains its sign, preserving the candidate ordering.
With the denominator floor set to 10−8, T ∗equals ordinary binary Tanimoto for a nonempty finger-
print union; an empty union receives zero. This establishes the ideal ranking limit of Tu: accurate
fingerprint probabilities and vanishing uncertainty mass recover the corresponding reference ordering.
B.4
PER-BIT BETA SAMPLING AND A SIMILARITY-VARIANCE BOUND
After the deterministic ranking limit, we ask how posterior variability enters candidate scoring.
When the predicted fingerprint is sampled from the fitted Beta distributions, the standard-deviation
penalty measures the resulting variability in candidate scores. With the query and trained model fixed,
sampling uses a factorized model in which fingerprint bits are conditionally independent:
p(ρ | S, M) =
K
∏︂
k=1
Beta(ρk; αk, βk),
(19)
νk = Var(ρk | S, M) =
µk(1 −µk)
rk + sk + W + 1.
(20)
For each query, we draw B ≥2 independent bit-presence probability vectors. All candidates for that
query share these draws. Their entries and candidate scores are
15


<!-- page 16 -->
ρ(ℓ)
k
∼Beta(αk, βk),
k = 1, . . . , K,
ℓ= 1, . . . , B,
(21)
Z(ℓ)(x) = Tan
(︁
ρ(ℓ), g(x); 1 −u
)︁
.
(22)
The sample mean centers the sampled scores when calculating their standard deviation:
ZB(x) = 1
B
B
∑︂
ℓ=1
Z(ℓ)(x),
(23)
ˆ︁σB(x) =
⌜⃓⃓
⎷
1
B −1
B
∑︂
ℓ=1
[︁
Z(ℓ)(x) −ZB(x)
]︁2.
(24)
The quantity ˆ︁σB(x) supplies the standard-deviation penalty in the candidate score defined in Sec-
tion 4.3.
Proposition 3 (Variance bound for weighted Beta-sampled similarity). Fix a candidate molecule x,
its fingerprint g = g(x) ∈{0, 1}K, and query-dependent weights wk = 1 −uk ∈[0, 1]. Under the
factorized model, the independent variables ρk ∼Beta(αk, βk) have variances νk. Define
Gw =
K
∑︂
k=1
wkgk,
M = max{Gw, εT },
Z(x) = Tan(ρ, g; w).
(25)
Then the score variance satisfies
Var[Z(x)] ≤
1
M 2
K
∑︂
k=1
w2
kνk.
(26)
Proof. Write ψ(ρ) = Tan(ρ, g; w). Before applying the denominator floor, weighted Tanimoto has
numerator and denominator
NT(ρ) =
K
∑︂
k=1
wkρkgk,
DT(ρ) = Gw +
∑︂
k:gk=0
wkρk.
(27)
Because 0 ≤ρk ≤1, we have 0 ≤NT ≤Gw and DT ≥Gw. When gk = 1, the denominator is
independent of ρk, giving a derivative magnitude at most wk/M. When gk = 0 and DT > εT , its
magnitude is NTwk/D2
T ≤wk/M. When gk = 0 and DT < εT , the derivative is zero. Therefore,
wherever the derivative exists,⃓⃓⃓⃓
∂ψ
∂ρk⃓⃓⃓⃓
≤wk
M .
(28)
Continuity at DT = εT gives the coordinatewise Lipschitz bound wk/M. Let ρ′
k be an independent,
identically distributed copy of ρk, and let ρ[k] replace coordinate k by ρ′
k. Square brackets distinguish
coordinate replacement from the sampling index. The Efron–Stein inequality gives
Var[Z(x)] ≤1
2
∑︂
k
E
[︂(︁
ψ(ρ) −ψ(ρ[k])
)︁2]︂
≤
1
2M 2
∑︂
k
w2
kE[(ρk −ρ′
k)2]
=
1
M 2
∑︂
k
w2
kνk.
(29)
16


<!-- page 17 -->
The final equality uses E[(ρk −ρ′
k)2] = 2νk. The sample variance ˆ︁σ2
B(x) is an unbiased estimator
of Var[Z(x)] and converges almost surely to it as B →∞. This bound links per-bit probability
variability to candidate-score variability, providing an interpretation of the standard-deviation penalty.
C
IMPLEMENTATION AND EVALUATION DETAILS
To make the comparisons in Section 5 interpretable, this appendix follows the experimental data
flow from inputs to evaluation. We first fix the datasets and spectral views, then specify the evidence
parameterization and training objectives, and finally define the metrics, candidate-ranking, and
selective-risk protocols used to interpret the results.
C.1
DATASETS AND SPLITS
To ensure that differences across configurations reflect model behavior rather than different ex-
amples, all encoder and fingerprint-size configurations within a dataset use the same splits,
so their comparisons refer to the same training and evaluation spectra.
CANOPUS uses the
positive-ion version curated by MIST (Goldman et al., 2023), with spectra from Global Natu-
ral Products Social Molecular Networking (GNPS) (Wang et al., 2016) and assignments from
canopus hplus 100 0.tsv. MassSpecGym uses split.tsv from its data package (Bushuiev
et al., 2024). SpectraVerse-positive contains positive-ion spectra (Gupta et al., 2026), with assign-
ments from connectivity strict.tsv. Labels and split records are matched by spectrum
identifier. Table 3 reports the dataset statistics.
Table 3: Dataset statistics.
Dataset
Spectra
Formulae
Structure IDs
Train
Validation
Test
CANOPUS
8,030
4,804
7,131
6,810
MassSpecGym
231,104
17,634
28,929
194,119
19,429
17,556
SpectraVerse-positive
331,834
20,680
36,789
264,864
33,686
33,284
C.2
SPECTRUM PREPROCESSING
Once the evaluation samples are fixed, the next question is what information each spectral view
contributes. The three views expose fragment compositions and their relationships to the shared
encoder while retaining the same precursor context. Among duplicate peaks, we retain the highest-
intensity peak, then apply base-peak normalization and a square-root intensity transformation to
obtain ˜︁Ii. After filtering peaks outside the precursor mass range and low-intensity peaks, we retain at
most Lmax peaks by intensity. Both encoders receive peaks annotated with subformulae (Goldman
et al., 2023; Bohde et al., 2025). MassSpecGym configurations trained in our experiments use
Lmax = 10; CANOPUS and SpectraVerse-positive retain all valid peaks after preprocessing, with
Lmax = L.
Let LS ≤min{L, Lmax} peaks remain. After reindexing, peak i has transformed intensity ˜︁Ii and
subformula vector ci ∈ND
0 , using the precursor formula’s element order. Neutral-loss compositions
are ni = cprec −ci, with valid indices IN = {i | ni ∈ND
0 }.
Let m(c) denote monoisotopic formula mass, while mi remains the observed mass-to-charge ratio.
Valid directed peak pairs satisfy m(ci) > m(cj) and dij = ci −cj ∈ND
0 . We rank pairs by
Jij =
√︂
˜︁Ii˜︁Ij, favoring pairs supported by stronger transformed intensities. At most L∆= 128 pairs
are retained to control sequence length; their index set is PL∆.
The precursor token tprec encodes the precursor formula and adduct type. With ∥denoting token
appending, the three views are
17


<!-- page 18 -->
Table 4: Construction of the three spectral views.
View
Relationship
Representation
Fragment peaks
(F)
Observed fragments
Subformula vectors with transformed intensities
Neutral
losses
(N)
Precursor–fragment
Composition differences with corresponding in-
tensities
Peak differences
(∆)
Fragment pairs
Composition differences with pair weights
XF =
(︁
(ci, ˜︁Ii)
)︁LS
i=1∥tprec,
XN =
(︁
(ni, ˜︁Ii)
)︁
i∈IN ∥tprec,
X∆=
(︁
(dij, Jij)
)︁
(i,j)∈PL∆∥tprec.
(30)
When fewer than L∆valid pairs are available, all are retained. The full model uses V = {F, N, ∆}.
Single-view ablations set χk = 0, giving λv,k = 1 and δk = 1, so fusion returns that view’s evidence.
C.3
EVIDENCE PARAMETERIZATION
The parameterization separates bit-presence probabilities from evidence strength while keeping
evidence positive and bounded. Each view uses the shared encoder parameters θenc:
(hv, πv) = Φθenc(Xv).
(31)
The evidence head projects hv to 256 dimensions, followed by layer normalization and a sigmoid
linear unit (SiLU) activation. Two linear maps produce evidence preactivations and reliability scores,
(ℓv, qv) = ge(hv).
(32)
Here, πv ∈(0, 1)K and ℓv, qv ∈RK. A capped softplus maps each real-valued output to total
evidence κv,k ∈(κmin, κmax], with 0 < κmin < κmax:
κv,k = κmin + min {softplus(ℓv,k), κmax −κmin} .
(33)
We use κmin = 10−4, κmax = 300, and shared prior strength W = 2. The prior mean is determined
by training-set bit frequencies,
ak = clip
(︄
1
Ntrain
Ntrain
∑︂
n=1
yn,k, εa, 1 −εa
)︄
,
εa = 10−4.
(34)
Clipping with 0 < εa < 1/2 keeps both Beta prior shape parameters positive. Definition 1 gives the
view-specific predictive means and uncertainty masses. Reliability scores qv,k and available-evidence
fractions 1 −uv,k jointly determine bitwise fusion weights in Equation 2, with γ = 1 and εu = 10−8.
The parameter γ ≥0 controls the influence of the evidence fraction, and εu > 0 lower-bounds the
logarithm’s argument. The stop-gradient operator preserves the evidence fraction in the forward pass
and blocks gradients through its contribution to the fusion weights.
The fusion coefficient and conflict strength are learned through unconstrained scalars:
η = ηmin + (ηmax −ηmin)σ(ξ),
τ = softplus(ζτ) > 0.
(35)
Here, σ is the logistic sigmoid, and 0 ≤ηmin < ηmax ≤1. We set ηmin = 0.2, ηmax = 0.9, and
initialize ξ = 0 and ζτ = 1.
18


<!-- page 19 -->
C.4
MODEL TRAINING SETTINGS
We evaluate both trained and released encoder initializations to examine UncertFP across the weight
sources used in the main comparisons. MIST and DiffMS training procedures follow Goldman
et al. (2023) and Bohde et al. (2025). Both MassSpecGym baselines trained in our experiments use
the MIST encoder training settings released with FRIGID (Bohde et al., 2026), fixed to commit
5e537521. The same preset is used for 1024-, 2048-, and 4096-bit fingerprints.
Released-weight comparisons cover 4096-bit encoders on CANOPUS and MassSpecGym. CANO-
PUS MIST uses the public MIST release; MassSpecGym MIST uses mist msg.pt from the
MIST-FRIGID release. Both datasets use encoders from the public DiffMS release. We also train
corresponding baselines for these four configurations, together with the 1024- and 2048-bit configura-
tions and all three SpectraVerse-positive dimensionalities. On all 17,556 MassSpecGym test spectra,
released MIST achieves Soft Tanimoto of 0.229119 and Binary Tanimoto of 0.282436 at threshold
0.5, reported as 0.23 and 0.28 in the main table.
UncertFP initializes from the corresponding trained baseline’s best encoder checkpoint or the released
4096-bit weights and continues training. Its epoch counts denote additional epochs after initialization.
Separate initial learning rates of 10−5 and 10−3 adapt the encoder and newly added evidence head
at different update scales. Training uses Adam with weight decay 10−7, random seed 1, and 32-
bit floating-point precision (FP32) across four graphics processing units (GPUs). Dataset-specific
settings are listed below.
Table 5: Training settings for each dataset.
Setting
CANOPUS
MassSpecGym
SpectraVerse-positive
Global batch size
Baseline initial learning rate
7.7 × 10−4
7.7 × 10−4
3 × 10−4
Maximum baseline epochs
Maximum UncertFP epochs
The MassSpecGym preset uses learning-rate warmup over 10% of training steps, cosine decay, and
an exponential moving average of parameters with decay 0.995. Trained baseline checkpoints are
selected by validation fingerprint cosine similarity, while UncertFP checkpoints are selected by
validation Soft Tanimoto.
C.5
TRAINING LOSSES
The losses supervise complementary aspects of prediction: individual bit states, complete-fingerprint
overlap, and the ordering of spectrum-level uncertainty. Positive-class weighting increases the
contribution of rare active bits; square-root scaling and capping control the magnitude of these
weights:
¯ωk =
√︃
1 −ak
ak + εω
,
ωk = min(¯ωk, ωmax),
(36)
εω = 10−8,
ωmax = 20.
For a minibatch B, class-weighted binary cross-entropy (BCE) is
LBCE = −
1
|B|K
∑︂
n∈B
K
∑︂
k=1
[ωkyn,k log µn,k + (1 −yn,k) log(1 −µn,k)] .
(37)
Logarithms without a specified base are natural logarithms. Sample error en and mean uncertainty
mass Un follow Section 4.3. The Soft Tanimoto loss supervises complete-fingerprint overlap through
the mean minibatch error,
1Public MIST-FRIGID code, commit 5e53752.
19


<!-- page 20 -->
Lsim = 1
|B|
∑︂
n∈B
en.
(38)
Ranking pairs are constructed from whole-fingerprint error differences as specified in Section 4.3,
using ∆e = 0.05 and uncertainty-mass margin mrank = 0.02. This objective trains the relative
ordering needed for spectrum selection. The ranking loss is zero when the pair set is empty. The
full model weights BCE, Soft Tanimoto, and uncertainty-mass ranking losses by 1, 1, and 0.1,
respectively.
C.6
EVALUATION METRICS AND CANDIDATE SCORING
Fingerprint metrics measure agreement with the target fingerprint, while candidate ranking tests
whether the prediction and scoring pipeline distinguishes structures sharing the query formula. Soft
Tanimoto for spectrum n is 1 −en, with denominator floor εT = 10−8. Binary Tanimoto thresholds
probabilities at 0.5 and compares the resulting binary fingerprint with ground truth. Both metrics are
averaged over test spectra.
CANOPUS follows the MIST protocol, selecting PubChem structures with the same molecular
formula as the query (Goldman et al., 2023). SpectraVerse-positive uses the same filtering procedure.
MassSpecGym uses its official candidate sets for known-formula retrieval (Bushuiev et al., 2024).
For each query, all methods use identical candidates with their respective predicted fingerprints and
scoring procedures.
UncertFP weights fingerprint bits by 1 −uk, reducing the contribution of predictions with insufficient
evidence. The standard deviation of Beta-sampled scores accounts for candidate-specific variability
in similarity. Section 4.3 defines the complete score, and Appendix B.4 details sampling.
Top-k accuracy, Acc@k, is the fraction of queries whose true structure appears among the first k
candidates. Mean reciprocal rank (MRR) averages the reciprocal rank of the true structure across
queries. Appendix C.7 specifies coverage and selective risk.
C.7
SELECTIVE-RISK PROTOCOL
This protocol asks whether uncertainty mass ranks spectra with lower fingerprint error than predictive
entropy when the predictions themselves are held fixed. We therefore keep predictions fixed within
each configuration and compare the two rankings at matched coverage. Figure 4 covers eight
CANOPUS configurations: MIST and DiffMS with trained 1024-, 2048-, and 4096-bit encoders,
plus both released 4096-bit encoders. Figures 5 and 6 repeat this analysis on MassSpecGym and
SpectraVerse-positive. MassSpecGym uses the same eight configurations; SpectraVerse-positive has
no released encoder weights and thus only the six trained configurations. Within each configuration,
uncertainty mass and predictive entropy rank the same test spectra in ascending order and retain equal
numbers at matched coverage. Mean uncertainty mass follows Section 4.3. Mean per-bit entropy is
normalized by log 2:
Hn = 1
K
K
∑︂
k=1
−µclip
n,k log µclip
n,k −(1 −µclip
n,k) log(1 −µclip
n,k)
log 2
,
(39)
µclip
n,k = clip(µn,k, εH, 1 −εH),
εH = 10−8.
(40)
Let Ntest be the test-set size and set Qn = Un or Qn = Hn. At coverage c ∈(0, 1], retain
Nc = clip (⌈cNtest⌉, 1, Ntest) .
(41)
Here, ⌈·⌉is the ceiling function. If IQ(c) indexes the first Nc spectra under ranking Q, selective risk
is
RQ(c) = 1
Nc
∑︂
n∈IQ(c)
en.
(42)
20


<!-- page 21 -->
Coverage ranges from 5% to 100% in increments of 1%. The CANOPUS test set contains 819
spectra, so 5%, 50%, and 100% coverage retain 41, 410, and 819 spectra. Within each configuration,
all rankings yield the same mean error at full coverage.
For interval estimation, spectra are grouped by the connectivity block of their molecular InChIKey.
We sample groups with replacement, retaining all spectra in each sampled group and preserving
the multiplicity of repeated groups. Each resample uses its own total spectrum count to recompute
retained counts, rerank spectra, and calculate risk at every coverage. Across 2000 resamples, the 2.5th
and 97.5th percentiles of uncertainty-mass-ranked risk form pointwise 95% confidence intervals,
shown in teal. These intervals describe test-sample variability with predictions held fixed.
The random baseline uses 2000 permutations of the correspondence between uncertainty mass and
spectra, holding errors, labels, and predictions fixed. Black dotted curves show mean risk; gray
shading gives the 2.5th–97.5th percentile range of random-ranking outcomes. The error oracle orders
spectra by true prediction error, giving the lowest mean error at matched coverage, shown as gray
dashed curves.
25% 50% 75% 100%
0.1
0.2
0.3
0.4
0.5
0.6
0.7
Self-trained
1024-bit
25% 50% 75% 100%
0.1
0.2
0.3
0.4
0.5
0.6
0.7
Self-trained
2048-bit
25% 50% 75% 100%
0.1
0.2
0.3
0.4
0.5
0.6
0.7
Self-trained
4096-bit
25% 50% 75% 100%
0.1
0.2
0.3
0.4
0.5
0.6
0.7
Official
4096-bit
25% 50% 75% 100%
0.1
0.2
0.3
0.4
0.5
0.6
0.7
25% 50% 75% 100%
0.1
0.2
0.3
0.4
0.5
0.6
0.7
25% 50% 75% 100%
0.1
0.2
0.3
0.4
0.5
0.6
0.7
25% 50% 75% 100%
0.1
0.2
0.3
0.4
0.5
0.6
0.7
CANOPUS
MIST
CANOPUS
DiffMS
Coverage
Selective risk (1 - Soft-Tanimoto)
Mean uncertainty mass
Mean bitwise predictive entropy
Permutation null
Error oracle (infeasible lower bound)
Figure 4: CANOPUS mean error 1 −Soft versus retained fraction. Curves use uncertainty mass
(teal), predictive entropy (orange), random ranking (black dotted), or the error-oracle lower bound
(gray dashed). Shading gives pointwise 95% confidence intervals from grouped resampling (teal) and
95% random-ranking ranges (gray).
21


<!-- page 22 -->
Mean uncertainty mass
Mean bitwise predictive entropy
Permutation null
Error oracle (infeasible lower bound)
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
Self-trained
1024-bit
MassSpecGym
MIST
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
Self-trained
2048-bit
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
Self-trained
4096-bit
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
Official
4096-bit
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
MassSpecGym
DiffMS
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
Coverage
Selective risk (1 - Soft-Tanimoto)
Figure 5: MassSpecGym mean error 1 −Soft versus retained fraction. Curves and shading are as in
Figure 4.
Mean uncertainty mass
Mean bitwise predictive entropy
Permutation null
Error oracle (infeasible lower bound)
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
Self-trained
1024-bit
SpectraVerse-positive
MIST
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
Self-trained
2048-bit
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
Self-trained
4096-bit
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
SpectraVerse-positive
DiffMS
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
25% 50% 75%100%
0.7
0.6
0.5
0.4
0.3
0.2
0.1
Coverage
Selective risk (1 - Soft-Tanimoto)
Figure 6: SpectraVerse-positive mean error 1 −Soft versus retained fraction. Curves and shading are
as in Figure 4.
22


<!-- page 23 -->
D
COMPLETE CANDIDATE-STRUCTURE RANKING RESULTS
To test whether fingerprint gains translate into structure identification, we report the complete formula-
matched retrieval results. Tables 6, 7, and 8 cover all three datasets, both encoders, and trained 1024-,
2048-, and 4096-bit configurations, together with released 4096-bit configurations on CANOPUS and
MassSpecGym. Each query uses identical candidates across methods, with prediction and scoring as
specified in Appendix C.6.
UncertFP improves every Acc@k and MRR entry in all 22 paired comparisons. Across trained
configurations, Acc@1 gains are 1.95-3.42% on CANOPUS, 5.38-10.37% on MassSpecGym, and
0.68-1.72% on SpectraVerse-positive. Released 4096-bit encoder weights follow the same ordering.
The ranking benefit is therefore consistent across datasets, encoders, dimensionalities, and weight
sources, but its magnitude is dataset-dependent: largest on MassSpecGym, moderate on CANOPUS,
and smallest on the harder SpectraVerse-positive pool, where baseline Acc@1 is only 12-13%.
The gains are not confined to the top rank. On MassSpecGym, trained Acc@5 rises by 9.96-14.35%,
exceeding the corresponding Acc@1 lifts, and MRR increases from 0.35-0.36 to 0.43-0.45 for MIST
and from 0.53-0.54 to 0.60-0.61 for DiffMS. On CANOPUS the improvement is smaller and more
uniform along the list; on SpectraVerse-positive, Acc@1 gains are modest but Acc@10 and Acc@100
still increase. Because improvements persist from Acc@1 through Acc@100 at every fingerprint
length, UncertFP changes the rank of the true structure throughout the candidate list, rather than only
increasing aggregate fingerprint overlap.
Table 6: Molecular retrieval performance on CANOPUS. Acc@k is the percentage of test queries
whose true structure appears among the top k candidates; MRR denotes mean reciprocal rank.
Bold marks the better value in each baseline–UncertFP pair with the same encoder, fingerprint
dimensionality, and weight source.
Retrieval accuracy (%)↑
MRR ↑
Method
Acc@1 Acc@5 Acc@10 Acc@20 Acc@50 Acc@100
Value
MIST-1024
26.62
56.65
66.30
73.63
82.42
86.08
0.39
UncertFP-MIST-1024
29.67
58.61
68.13
75.82
84.00
87.79
0.43
MIST-2048
26.13
56.65
66.42
73.75
82.78
88.40
0.40
UncertFP-MIST-2048
29.30
59.22
69.84
76.80
85.23
89.50
0.43
MIST-4096
26.25
57.39
67.16
73.75
82.78
85.71
0.40
UncertFP-MIST-4096
28.82
61.90
70.82
77.17
84.37
89.13
0.44
MIST-4096 (released)
26.13
54.58
65.69
72.65
81.93
86.81
0.39
UncertFP-MIST-4096 (released)
28.33
58.36
67.89
77.53
85.71
89.74
0.42
DiffMS-1024
24.42
55.07
65.69
73.75
81.32
86.32
0.38
UncertFP-DiffMS-1024
26.37
57.26
68.25
76.68
84.13
87.91
0.41
DiffMS-2048
26.62
55.80
66.42
73.99
81.20
85.35
0.40
UncertFP-DiffMS-2048
30.04
58.73
68.62
76.19
84.37
88.03
0.43
DiffMS-4096
25.89
55.31
65.20
75.09
82.66
86.69
0.39
UncertFP-DiffMS-4096
28.21
58.24
68.74
76.80
84.13
87.67
0.42
DiffMS-4096 (released)
26.25
55.92
65.45
73.63
81.20
86.69
0.39
UncertFP-DiffMS-4096 (released)
29.06
59.95
70.09
79.24
86.32
90.60
0.43
23


<!-- page 24 -->
Table 7: Molecular retrieval performance on MassSpecGym. Acc@k is the percentage of test
queries whose true structure appears among the top k candidates; MRR denotes mean reciprocal
rank. Bold marks the better value in each baseline–UncertFP pair with the same encoder, fingerprint
dimensionality, and weight source.
Retrieval accuracy (%)↑
MRR ↑
Method
Acc@1 Acc@5 Acc@10 Acc@20 Acc@50 Acc@100
Value
MIST-1024
27.51
42.49
51.40
61.67
76.98
86.61
0.35
UncertFP-MIST-1024
34.08
56.80
61.75
68.36
81.60
90.30
0.43
MIST-2048
28.73
42.97
51.84
61.95
76.76
86.68
0.36
UncertFP-MIST-2048
34.52
57.32
62.17
69.19
81.79
90.48
0.43
MIST-4096
28.00
43.00
51.47
60.41
75.66
87.11
0.35
UncertFP-MIST-4096
38.37
57.12
61.29
68.21
81.72
91.10
0.45
MIST-4096 (released)
26.48
43.01
51.38
60.00
75.52
86.26
0.35
UncertFP-MIST-4096 (released)
34.88
53.87
60.93
69.40
82.41
90.27
0.44
DiffMS-1024
47.46
56.51
62.37
69.63
82.00
88.59
0.53
UncertFP-DiffMS-1024
53.33
66.58
71.43
78.22
86.50
92.46
0.60
DiffMS-2048
48.75
56.94
62.86
69.97
81.73
88.70
0.54
UncertFP-DiffMS-2048
54.61
67.24
72.03
79.16
86.68
92.50
0.61
DiffMS-4096
47.96
57.01
62.42
68.39
80.62
89.08
0.53
UncertFP-DiffMS-4096
53.34
66.97
71.27
78.20
86.74
93.10
0.60
DiffMS-4096 (released)
47.28
56.91
61.76
68.20
79.94
88.78
0.52
UncertFP-DiffMS-4096 (released)
52.59
66.21
70.83
78.27
85.94
92.73
0.59
Table 8: Molecular retrieval performance on SpectraVerse-positive. Acc@k is the percentage of test
queries whose true structure appears among the top k candidates; MRR denotes mean reciprocal
rank. Bold marks the better value in each baseline–UncertFP pair with the same encoder, fingerprint
dimensionality, and weight source.
Retrieval accuracy (%)↑
MRR ↑
Method
Acc@1
Acc@5
Acc@10
Acc@20
Acc@50
Acc@100
Value
MIST-1024
12.70
30.97
40.20
50.00
63.28
70.01
0.21
UncertFP-MIST-1024
14.42
31.62
42.15
52.64
66.05
72.41
0.24
MIST-2048
13.01
30.96
40.15
49.51
63.84
70.59
0.22
UncertFP-MIST-2048
13.69
31.63
41.70
52.31
66.58
73.28
0.23
MIST-4096
13.43
31.46
40.75
49.72
64.02
71.08
0.22
UncertFP-MIST-4096
14.51
32.38
43.11
52.25
66.06
73.40
0.24
DiffMS-1024
11.81
29.43
39.16
49.63
63.58
70.20
0.20
UncertFP-DiffMS-1024
12.80
30.74
40.31
50.00
64.79
71.45
0.22
DiffMS-2048
12.45
30.14
39.98
48.98
63.27
70.06
0.21
UncertFP-DiffMS-2048
13.77
31.74
41.19
51.48
65.32
71.81
0.22
DiffMS-4096
12.42
31.37
40.88
50.44
65.05
71.24
0.21
UncertFP-DiffMS-4096
13.34
32.86
42.15
52.03
65.85
72.07
0.23
E
ADDITIONAL SPECTRAL-VIEW ABLATION RESULTS
The key question is whether a spectral view can add information that is not visible in its standalone
score. We therefore extend the two CANOPUS-4096 comparisons in Table 2 to the remaining 16
configurations. Together, these comparisons cover three datasets, two encoders, and three fingerprint
dimensionalities. We vary the input combination of fragment-peak (F), neutral-loss (N), and peak-
difference (∆) views while fixing splits, initialization, training budgets, and checkpoint selection
within each group. Throughout Appendices E–H, Soft and Binary denote Soft Tanimoto and Binary
Tanimoto. Tables pair MIST and DiffMS within each dataset and fingerprint dimensionality.
24


<!-- page 25 -->
Single-view UncertFP remains close to the F-only encoder baseline, so most of the gain appears
only after views are fused. Two-view models provide the first substantial lift, and FN is typically
the strongest pair, consistent with F being the primary compositional view. Adding the third view
then further improves both metrics. Complementarity is not predicted by standalone scores. For
CANOPUS MIST-1024 in Table 9, ∆alone obtains Soft of 0.25, below 0.29 for F, yet adding ∆to FN
increases Soft from 0.35 to 0.39 and Binary from 0.45 to 0.48. The converse also holds: ∆can be the
strongest standalone view, as on MassSpecGym MIST-2048 and SpectraVerse-positive MIST-4096,
while FN∆still exceeds ∆and every two-view combination. Across all 18 configurations, FN∆
attains the unique maximum on both Soft and Binary, and adding ∆to FN never decreases either
metric. In summary, F, N, and ∆contribute complementary evidence rather than redundant copies
of the same signal. This further validates the effectiveness of our UncertFP in fusing multi-view
evidence for molecular fingerprint prediction.
E.1
CANOPUS
Table 9: Spectral-view ablation on CANOPUS (1024-bit fingerprints). Checkmarks denote included
views and blanks omitted views. Bold marks the highest score in each column.
Spectral views
MIST-1024
DiffMS-1024
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-1024 / DiffMS-1024
✓
0.28
0.35
0.28
0.39
UncertFP-F
✓
0.29
0.36
0.29
0.42
UncertFP-N
✓
0.29
0.35
0.30
0.41
UncertFP-∆
✓
0.25
0.40
0.27
0.39
UncertFP-FN
✓
✓
0.35
0.45
0.34
0.45
UncertFP-F∆
✓
✓
0.34
0.42
0.33
0.42
UncertFP-N∆
✓
✓
0.31
0.40
0.33
0.42
UncertFP-FN∆
✓
✓
✓
0.39
0.48
0.41
0.46
Table 10: Spectral-view ablation on CANOPUS (2048-bit fingerprints). Checkmarks denote included
views and blanks omitted views. Bold marks the highest score in each column.
Spectral views
MIST-2048
DiffMS-2048
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-2048 / DiffMS-2048
✓
0.31
0.37
0.29
0.38
UncertFP-F
✓
0.34
0.39
0.31
0.39
UncertFP-N
✓
0.32
0.40
0.29
0.38
UncertFP-∆
✓
0.31
0.39
0.31
0.35
UncertFP-FN
✓
✓
0.42
0.44
0.40
0.42
UncertFP-F∆
✓
✓
0.42
0.41
0.39
0.42
UncertFP-N∆
✓
✓
0.40
0.40
0.39
0.39
UncertFP-FN∆
✓
✓
✓
0.45
0.50
0.43
0.49
Table 11: Spectral-view ablation on CANOPUS (4096-bit fingerprints). Checkmarks denote included
views and blanks omitted views. Bold marks the highest score in each column.
Spectral views
MIST-4096
DiffMS-4096
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-4096 / DiffMS-4096
✓
0.34
0.43
0.31
0.40
UncertFP-F
✓
0.36
0.45
0.32
0.41
UncertFP-N
✓
0.35
0.43
0.31
0.40
UncertFP-∆
✓
0.39
0.40
0.29
0.40
UncertFP-FN
✓
✓
0.43
0.50
0.42
0.50
UncertFP-F∆
✓
✓
0.41
0.50
0.41
0.50
UncertFP-N∆
✓
✓
0.41
0.49
0.41
0.49
UncertFP-FN∆
✓
✓
✓
0.48
0.52
0.47
0.51
25


<!-- page 26 -->
E.2
MASSSPECGYM
Table 12: Spectral-view ablation on MassSpecGym (1024-bit fingerprints). Checkmarks denote
included views and blanks omitted views. Bold marks the highest score in each column.
Spectral views
MIST-1024
DiffMS-1024
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-1024 / DiffMS-1024
✓
0.21
0.26
0.29
0.37
UncertFP-F
✓
0.22
0.26
0.31
0.40
UncertFP-N
✓
0.22
0.27
0.30
0.39
UncertFP-∆
✓
0.20
0.31
0.31
0.41
UncertFP-FN
✓
✓
0.31
0.38
0.36
0.43
UncertFP-F∆
✓
✓
0.28
0.38
0.32
0.41
UncertFP-N∆
✓
✓
0.28
0.37
0.31
0.41
UncertFP-FN∆
✓
✓
✓
0.33
0.45
0.38
0.48
Table 13: Spectral-view ablation on MassSpecGym (2048-bit fingerprints). Checkmarks denote
included views and blanks omitted views. Bold marks the highest score in each column.
Spectral views
MIST-2048
DiffMS-2048
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-2048 / DiffMS-2048
✓
0.22
0.31
0.31
0.42
UncertFP-F
✓
0.23
0.33
0.33
0.43
UncertFP-N
✓
0.24
0.33
0.31
0.43
UncertFP-∆
✓
0.26
0.30
0.31
0.45
UncertFP-FN
✓
✓
0.32
0.37
0.37
0.46
UncertFP-F∆
✓
✓
0.32
0.34
0.35
0.45
UncertFP-N∆
✓
✓
0.31
0.34
0.33
0.45
UncertFP-FN∆
✓
✓
✓
0.36
0.43
0.39
0.50
Table 14: Spectral-view ablation on MassSpecGym (4096-bit fingerprints). Checkmarks denote
included views and blanks omitted views. Bold marks the highest score in each column.
Spectral views
MIST-4096
DiffMS-4096
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-4096 / DiffMS-4096
✓
0.24
0.35
0.35
0.46
UncertFP-F
✓
0.26
0.37
0.37
0.48
UncertFP-N
✓
0.27
0.35
0.37
0.47
UncertFP-∆
✓
0.21
0.37
0.38
0.43
UncertFP-FN
✓
✓
0.37
0.47
0.41
0.50
UncertFP-F∆
✓
✓
0.35
0.43
0.40
0.49
UncertFP-N∆
✓
✓
0.35
0.43
0.39
0.47
UncertFP-FN∆
✓
✓
✓
0.38
0.49
0.42
0.52
26


<!-- page 27 -->
E.3
SPECTRAVERSE-POSITIVE
Table 15: Spectral-view ablation on SpectraVerse-positive (1024-bit fingerprints). Checkmarks denote
included views and blanks omitted views. Bold marks the highest score in each column.
Spectral views
MIST-1024
DiffMS-1024
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-1024 / DiffMS-1024
✓
0.24
0.19
0.26
0.30
UncertFP-F
✓
0.25
0.20
0.29
0.30
UncertFP-N
✓
0.25
0.20
0.26
0.30
UncertFP-∆
✓
0.26
0.21
0.26
0.32
UncertFP-FN
✓
✓
0.32
0.28
0.39
0.37
UncertFP-F∆
✓
✓
0.31
0.27
0.38
0.35
UncertFP-N∆
✓
✓
0.31
0.26
0.36
0.35
UncertFP-FN∆
✓
✓
✓
0.38
0.31
0.41
0.43
Table 16: Spectral-view ablation on SpectraVerse-positive (2048-bit fingerprints). Checkmarks denote
included views and blanks omitted views. Bold marks the highest score in each column.
Spectral views
MIST-2048
DiffMS-2048
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-2048 / DiffMS-2048
✓
0.23
0.20
0.25
0.27
UncertFP-F
✓
0.23
0.21
0.28
0.28
UncertFP-N
✓
0.23
0.22
0.28
0.27
UncertFP-∆
✓
0.28
0.20
0.29
0.31
UncertFP-FN
✓
✓
0.33
0.31
0.37
0.42
UncertFP-F∆
✓
✓
0.30
0.30
0.37
0.39
UncertFP-N∆
✓
✓
0.29
0.30
0.35
0.38
UncertFP-FN∆
✓
✓
✓
0.35
0.37
0.40
0.45
Table 17: Spectral-view ablation on SpectraVerse-positive (4096-bit fingerprints). Checkmarks denote
included views and blanks omitted views. Bold marks the highest score in each column.
Spectral views
MIST-4096
DiffMS-4096
Method
F
N
∆
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-4096 / DiffMS-4096
✓
0.27
0.32
0.29
0.37
UncertFP-F
✓
0.29
0.33
0.32
0.38
UncertFP-N
✓
0.28
0.32
0.30
0.39
UncertFP-∆
✓
0.31
0.29
0.28
0.38
UncertFP-FN
✓
✓
0.36
0.41
0.40
0.45
UncertFP-F∆
✓
✓
0.34
0.41
0.39
0.42
UncertFP-N∆
✓
✓
0.32
0.40
0.37
0.39
UncertFP-FN∆
✓
✓
✓
0.39
0.43
0.44
0.48
F
COMPLETE LOSS ABLATION RESULTS
These ablations ask whether bitwise prediction, whole-fingerprint overlap, and uncertainty ordering
provide complementary supervision. Therefore, we first denote class-weighted BCE, Soft Tanimoto
loss, and uncertainty-mass ranking loss as B, S, and R, respectively. Then, we compare B, S, BS,
BR, SR, and BSR across three datasets, two encoders, and three fingerprint dimensionalities. Within
each configuration, view construction, fusion, splits, initialization, and training budgets remain fixed.
Removing a loss sets its weight to zero while retaining the others.
We observe that individual objectives emphasize different aspects. Across all configurations, S
outperforms B on the Soft Tanimoto metric, while B generally performs better on the Binary
Tanimoto metric. Combining the two captures the advantages of both. In all 18 configurations, BS
27


<!-- page 28 -->
matches or surpasses either individual objective on both metrics, and the two-loss model already
accounts for most of the performance gain relative to B or S. Introducing R on top of this yields a
strictly positive improvement: BSR improves over BS by 0.01–0.03 on both metrics and achieves the
unique maximum. BR and SR still underperform BSR, indicating that ranking supervision cannot
replace either the bit-wise loss or the full fingerprint loss.
Overall, class-weighted BCE (B), Soft Tanimoto loss (S), and uncertainty-mass ranking loss (R)
provide supervision over different but complementary aspects of the same prediction: bit-wise
accuracy, fingerprint overlap, and the ranking of spectrum-level uncertainty, and should therefore be
optimized jointly.
F.1
CANOPUS
Table 18: Training-loss ablation on CANOPUS (1024-bit fingerprints). Checkmarks denote included
losses and blanks omitted losses. Bold marks the highest score in each column.
Training losses
MIST-1024
DiffMS-1024
Method
B
S
R
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP-B
✓
0.33
0.43
0.36
0.40
UncertFP-S
✓
0.34
0.40
0.37
0.37
UncertFP-BS
✓
✓
0.38
0.47
0.40
0.44
UncertFP-BR
✓
✓
0.38
0.46
0.39
0.43
UncertFP-SR
✓
✓
0.38
0.44
0.39
0.41
UncertFP-BSR
✓
✓
✓
0.39
0.48
0.41
0.46
Table 19: Training-loss ablation on CANOPUS (2048-bit fingerprints). Checkmarks denote included
losses and blanks omitted losses. Bold marks the highest score in each column.
Training losses
MIST-2048
DiffMS-2048
Method
B
S
R
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP-B
✓
0.40
0.44
0.38
0.42
UncertFP-S
✓
0.44
0.42
0.39
0.44
UncertFP-BS
✓
✓
0.44
0.48
0.42
0.48
UncertFP-BR
✓
✓
0.44
0.47
0.42
0.47
UncertFP-SR
✓
✓
0.44
0.45
0.41
0.45
UncertFP-BSR
✓
✓
✓
0.45
0.50
0.43
0.49
Table 20: Training-loss ablation on CANOPUS (4096-bit fingerprints). Checkmarks denote included
losses and blanks omitted losses. Bold marks the highest score in each column.
Training losses
MIST-4096
DiffMS-4096
Method
B
S
R
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP-B
✓
0.42
0.47
0.42
0.46
UncertFP-S
✓
0.44
0.45
0.45
0.42
UncertFP-BS
✓
✓
0.47
0.51
0.46
0.49
UncertFP-BR
✓
✓
0.47
0.48
0.46
0.49
UncertFP-SR
✓
✓
0.46
0.48
0.46
0.47
UncertFP-BSR
✓
✓
✓
0.48
0.52
0.47
0.51
28


<!-- page 29 -->
F.2
MASSSPECGYM
Table 21: Training-loss ablation on MassSpecGym (1024-bit fingerprints). Checkmarks denote
included losses and blanks omitted losses. Bold marks the highest score in each column.
Training losses
MIST-1024
DiffMS-1024
Method
B
S
R
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP-B
✓
0.28
0.40
0.33
0.43
UncertFP-S
✓
0.30
0.39
0.34
0.40
UncertFP-BS
✓
✓
0.31
0.44
0.37
0.47
UncertFP-BR
✓
✓
0.31
0.41
0.37
0.44
UncertFP-SR
✓
✓
0.31
0.42
0.36
0.44
UncertFP-BSR
✓
✓
✓
0.33
0.45
0.38
0.48
Table 22: Training-loss ablation on MassSpecGym (2048-bit fingerprints). Checkmarks denote
included losses and blanks omitted losses. Bold marks the highest score in each column.
Training losses
MIST-2048
DiffMS-2048
Method
B
S
R
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP-B
✓
0.31
0.38
0.34
0.46
UncertFP-S
✓
0.32
0.39
0.35
0.44
UncertFP-BS
✓
✓
0.35
0.42
0.37
0.49
UncertFP-BR
✓
✓
0.35
0.42
0.38
0.47
UncertFP-SR
✓
✓
0.35
0.41
0.37
0.47
UncertFP-BSR
✓
✓
✓
0.36
0.43
0.39
0.50
Table 23: Training-loss ablation on MassSpecGym (4096-bit fingerprints). Checkmarks denote
included losses and blanks omitted losses. Bold marks the highest score in each column.
Training losses
MIST-4096
DiffMS-4096
Method
B
S
R
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP-B
✓
0.33
0.45
0.37
0.48
UncertFP-S
✓
0.35
0.43
0.38
0.48
UncertFP-BS
✓
✓
0.37
0.48
0.41
0.51
UncertFP-BR
✓
✓
0.37
0.48
0.41
0.50
UncertFP-SR
✓
✓
0.37
0.46
0.41
0.49
UncertFP-BSR
✓
✓
✓
0.38
0.49
0.42
0.52
F.3
SPECTRAVERSE-POSITIVE
Table 24: Training-loss ablation on SpectraVerse-positive (1024-bit fingerprints). Checkmarks denote
included losses and blanks omitted losses. Bold marks the highest score in each column.
Training losses
MIST-1024
DiffMS-1024
Method
B
S
R
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP-B
✓
0.29
0.29
0.36
0.36
UncertFP-S
✓
0.32
0.26
0.38
0.36
UncertFP-BS
✓
✓
0.35
0.30
0.40
0.41
UncertFP-BR
✓
✓
0.34
0.30
0.40
0.40
UncertFP-SR
✓
✓
0.35
0.30
0.40
0.39
UncertFP-BSR
✓
✓
✓
0.38
0.31
0.41
0.43
29


<!-- page 30 -->
Table 25: Training-loss ablation on SpectraVerse-positive (2048-bit fingerprints). Checkmarks denote
included losses and blanks omitted losses. Bold marks the highest score in each column.
Training losses
MIST-2048
DiffMS-2048
Method
B
S
R
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP-B
✓
0.29
0.32
0.35
0.41
UncertFP-S
✓
0.33
0.32
0.37
0.41
UncertFP-BS
✓
✓
0.34
0.36
0.39
0.44
UncertFP-BR
✓
✓
0.34
0.34
0.38
0.43
UncertFP-SR
✓
✓
0.34
0.33
0.39
0.42
UncertFP-BSR
✓
✓
✓
0.35
0.37
0.40
0.45
Table 26: Training-loss ablation on SpectraVerse-positive (4096-bit fingerprints). Checkmarks denote
included losses and blanks omitted losses. Bold marks the highest score in each column.
Training losses
MIST-4096
DiffMS-4096
Method
B
S
R
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP-B
✓
0.34
0.38
0.39
0.44
UncertFP-S
✓
0.36
0.36
0.42
0.43
UncertFP-BS
✓
✓
0.38
0.42
0.43
0.47
UncertFP-BR
✓
✓
0.37
0.41
0.43
0.46
UncertFP-SR
✓
✓
0.37
0.39
0.43
0.45
UncertFP-BSR
✓
✓
✓
0.39
0.43
0.44
0.48
G
COMPLETE VIEW-FUSION ABLATION RESULTS
Since all three views are available in every comparison, the question is whether the gain comes from
adding multiple views alone or from modeling their bitwise reliability and inter-view disagreement.
We compare fusion configurations across three datasets, two encoders, and three fingerprint dimen-
sionalities, fixing splits, initialization, training budgets, and checkpoint selection within each group.
EqualAvg averages view-specific bit-presence probabilities equally, while DetFusion weights these
probabilities bitwise. Full UncertFP uses the evidence fusion and training configuration: positive and
negative evidence are aggregated, discounted according to inter-view disagreement, and combined
with the shared prior.
We observe that uniform averaging of the three views is not sufficient and is often harmful. UncertFP-
EqualAvg falls below the F-only encoder baseline in 15 of 18 configurations, so additional views do
not by themselves improve fingerprint prediction. Bitwise probability weighting recovers this loss:
DetFusion exceeds both EqualAvg and the encoder baseline on both metrics in every configuration.
Full UncertFP then adds a further strictly positive margin, and EqualAvg < DetFusion < UncertFP
holds for Soft and Binary Tanimoto across all settings.
Therefore, uniform probability averaging cannot allocate per-bit reliability or reduce evidence under
conflict, whereas our uncertainty-aware multi-view evidence fusion strategy does both. This ordering
further separates the benefit of using multiple views from the benefit of allocating and discounting
their evidence. Appendix H separates the contributions of disagreement discounting and the learnable
fusion coefficient within that configuration.
G.1
CANOPUS
Table 27: View-fusion ablation on CANOPUS (1024-bit fingerprints). Bold marks the highest score
in each column.
MIST-1024
DiffMS-1024
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-1024 / DiffMS-1024
0.28
0.35
0.28
0.39
UncertFP-EqualAvg
0.29
0.36
0.23
0.37
UncertFP-DetFusion
0.37
0.43
0.33
0.42
UncertFP
0.39
0.48
0.41
0.46
30


<!-- page 31 -->
Table 28: View-fusion ablation on CANOPUS (2048-bit fingerprints). Bold marks the highest score
in each column.
MIST-2048
DiffMS-2048
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-2048 / DiffMS-2048
0.31
0.37
0.29
0.38
UncertFP-EqualAvg
0.26
0.33
0.22
0.32
UncertFP-DetFusion
0.40
0.47
0.32
0.41
UncertFP
0.45
0.50
0.43
0.49
Table 29: View-fusion ablation on CANOPUS (4096-bit fingerprints). Bold marks the highest score
in each column.
MIST-4096
DiffMS-4096
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-4096 / DiffMS-4096
0.34
0.43
0.31
0.40
UncertFP-EqualAvg
0.35
0.44
0.25
0.33
UncertFP-DetFusion
0.38
0.47
0.39
0.47
UncertFP
0.48
0.52
0.47
0.51
G.2
MASSSPECGYM
Table 30: View-fusion ablation on MassSpecGym (1024-bit fingerprints). Bold marks the highest
score in each column.
MIST-1024
DiffMS-1024
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-1024 / DiffMS-1024
0.21
0.26
0.29
0.37
UncertFP-EqualAvg
0.15
0.23
0.20
0.31
UncertFP-DetFusion
0.32
0.40
0.37
0.42
UncertFP
0.33
0.45
0.38
0.48
Table 31: View-fusion ablation on MassSpecGym (2048-bit fingerprints). Bold marks the highest
score in each column.
MIST-2048
DiffMS-2048
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-2048 / DiffMS-2048
0.22
0.31
0.31
0.42
UncertFP-EqualAvg
0.17
0.27
0.29
0.41
UncertFP-DetFusion
0.28
0.36
0.32
0.43
UncertFP
0.36
0.43
0.39
0.50
Table 32: View-fusion ablation on MassSpecGym (4096-bit fingerprints). Bold marks the highest
score in each column.
MIST-4096
DiffMS-4096
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-4096 / DiffMS-4096
0.24
0.35
0.35
0.46
UncertFP-EqualAvg
0.21
0.34
0.31
0.44
UncertFP-DetFusion
0.29
0.46
0.40
0.50
UncertFP
0.38
0.49
0.42
0.52
31


<!-- page 32 -->
G.3
SPECTRAVERSE-POSITIVE
Table 33: View-fusion ablation on SpectraVerse-positive (1024-bit fingerprints). Bold marks the
highest score in each column.
MIST-1024
DiffMS-1024
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-1024 / DiffMS-1024
0.24
0.19
0.26
0.30
UncertFP-EqualAvg
0.26
0.20
0.18
0.25
UncertFP-DetFusion
0.36
0.27
0.39
0.40
UncertFP
0.38
0.31
0.41
0.43
Table 34: View-fusion ablation on SpectraVerse-positive (2048-bit fingerprints). Bold marks the
highest score in each column.
MIST-2048
DiffMS-2048
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-2048 / DiffMS-2048
0.23
0.20
0.25
0.27
UncertFP-EqualAvg
0.17
0.17
0.22
0.23
UncertFP-DetFusion
0.34
0.32
0.32
0.35
UncertFP
0.35
0.37
0.40
0.45
Table 35: View-fusion ablation on SpectraVerse-positive (4096-bit fingerprints). Bold marks the
highest score in each column.
MIST-4096
DiffMS-4096
Method
Soft ↑
Binary ↑
Soft ↑
Binary ↑
MIST-4096 / DiffMS-4096
0.27
0.32
0.29
0.37
UncertFP-EqualAvg
0.22
0.26
0.24
0.34
UncertFP-DetFusion
0.28
0.33
0.41
0.45
UncertFP
0.39
0.43
0.44
0.48
H
COMPLETE CONFLICT-DISCOUNTING AND FUSION-COEFFICIENT
ABLATIONS
After the preceding comparison establishes the benefit of evidence-aware fusion, we ask which two
operations account for that gain. Evidence accumulation and inter-view conflict affect different
aspects of fusion: the coefficient η controls how evidence is accumulated, whereas disagreement
discounting controls how much evidence is retained under conflict. We cross these components across
all 18 configurations.
Discounting is disabled with δk ≡1 or enabled with δk = exp(−τχk). The coefficient η is fixed
at η = 0.5 or learned using Appendix C.3. The three-view evidence model and all loss terms and
weights remain identical. Within each group, models are trained separately from the same initial
encoder and evidence-head weights, with identical splits, random seeds, optimizers, training budgets,
and checkpoint selection. Full UncertFP rows use the corresponding trained-model results from
Table 1.
We can observe that each factor helps on its own. Enabling discounting at η = 0.5 improves both
metrics in every configuration, as does learning η without discounting. Neither operation subsumes
the other: discounting can outperform a learned η on Binary Tanimoto, while a learned η can
outperform discounting on Soft Tanimoto, as on CANOPUS MIST-4096 (0.50 vs. 0.49 Binary; 0.46
vs. 0.45 Soft). Their combination is strictly best. Full UncertFP attains the unique maximum in every
column of Tables 36–44 and improves Soft Tanimoto by 0.04–0.07 over the no-discount, fixed-η
32


<!-- page 33 -->
evidence model. For CANOPUS DiffMS-4096, matching the main-text example, discounting raises
Soft from 0.41 to 0.45 at η = 0.5, and learning η with discounting raises it further to 0.47.
Overall, η and disagreement discounting are complementary controls inside the same fusion rule,
rather than interchangeable implementations of it. Learning η sets how evidence is accumulated
across views; discounting then reduces retained evidence when those views conflict. Both are required
for the full UncertFP framework.
H.1
CANOPUS
Table 36: Discounting and fusion-coefficient ablation on CANOPUS (1024-bit fingerprints). Check-
marks indicate enabled disagreement discounting or a learned fusion coefficient; a blank in the
Learn-η column means that η is fixed at 0.5; bold marks the highest score in each column.
Fusion components
MIST-1024
DiffMS-1024
Method
Discount
Learn η
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP (no discount, fixed fusion)
0.32
0.42
0.34
0.41
UncertFP (fixed fusion)
✓
0.35
0.45
0.38
0.44
UncertFP (no discount)
✓
0.37
0.47
0.39
0.45
UncertFP
✓
✓
0.39
0.48
0.41
0.46
Table 37: Discounting and fusion-coefficient ablation on CANOPUS (2048-bit fingerprints). Check-
marks indicate enabled disagreement discounting or a learned fusion coefficient; a blank in the
Learn-η column means that η is fixed at 0.5; bold marks the highest score in each column.
Fusion components
MIST-2048
DiffMS-2048
Method
Discount
Learn η
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP (no discount, fixed fusion)
0.38
0.46
0.36
0.43
UncertFP (fixed fusion)
✓
0.43
0.49
0.40
0.47
UncertFP (no discount)
✓
0.44
0.48
0.41
0.48
UncertFP
✓
✓
0.45
0.50
0.43
0.49
Table 38: Discounting and fusion-coefficient ablation on CANOPUS (4096-bit fingerprints). Check-
marks indicate enabled disagreement discounting or a learned fusion coefficient; a blank in the
Learn-η column means that η is fixed at 0.5; bold marks the highest score in each column.
Fusion components
MIST-4096
DiffMS-4096
Method
Discount
Learn η
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP (no discount, fixed fusion)
0.42
0.46
0.41
0.45
UncertFP (fixed fusion)
✓
0.45
0.50
0.45
0.47
UncertFP (no discount)
✓
0.46
0.49
0.46
0.47
UncertFP
✓
✓
0.48
0.52
0.47
0.51
33


<!-- page 34 -->
H.2
MASSSPECGYM
Table 39: Discounting and fusion-coefficient ablation on MassSpecGym (1024-bit fingerprints).
Checkmarks indicate enabled disagreement discounting or a learned fusion coefficient; a blank in the
Learn-η column means that η is fixed at 0.5; bold marks the highest score in each column.
Fusion components
MIST-1024
DiffMS-1024
Method
Discount
Learn η
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP (no discount, fixed fusion)
0.27
0.39
0.34
0.43
UncertFP (fixed fusion)
✓
0.31
0.43
0.36
0.45
UncertFP (no discount)
✓
0.32
0.44
0.37
0.47
UncertFP
✓
✓
0.33
0.45
0.38
0.48
Table 40: Discounting and fusion-coefficient ablation on MassSpecGym (2048-bit fingerprints).
Checkmarks indicate enabled disagreement discounting or a learned fusion coefficient; a blank in the
Learn-η column means that η is fixed at 0.5; bold marks the highest score in each column.
Fusion components
MIST-2048
DiffMS-2048
Method
Discount
Learn η
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP (no discount, fixed fusion)
0.31
0.39
0.33
0.46
UncertFP (fixed fusion)
✓
0.34
0.41
0.36
0.48
UncertFP (no discount)
✓
0.35
0.42
0.38
0.47
UncertFP
✓
✓
0.36
0.43
0.39
0.50
Table 41: Discounting and fusion-coefficient ablation on MassSpecGym (4096-bit fingerprints).
Checkmarks indicate enabled disagreement discounting or a learned fusion coefficient; a blank in the
Learn-η column means that η is fixed at 0.5; bold marks the highest score in each column.
Fusion components
MIST-4096
DiffMS-4096
Method
Discount
Learn η
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP (no discount, fixed fusion)
0.33
0.44
0.38
0.48
UncertFP (fixed fusion)
✓
0.36
0.46
0.40
0.50
UncertFP (no discount)
✓
0.36
0.47
0.41
0.51
UncertFP
✓
✓
0.38
0.49
0.42
0.52
H.3
SPECTRAVERSE-POSITIVE
Table 42: Discounting and fusion-coefficient ablation on SpectraVerse-positive (1024-bit fingerprints).
Checkmarks indicate enabled disagreement discounting or a learned fusion coefficient; a blank in the
Learn-η column means that η is fixed at 0.5; bold marks the highest score in each column.
Fusion components
MIST-1024
DiffMS-1024
Method
Discount
Learn η
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP (no discount, fixed fusion)
0.31
0.25
0.34
0.38
UncertFP (fixed fusion)
✓
0.34
0.29
0.38
0.42
UncertFP (no discount)
✓
0.37
0.29
0.40
0.42
UncertFP
✓
✓
0.38
0.31
0.41
0.43
Table 43: Discounting and fusion-coefficient ablation on SpectraVerse-positive (2048-bit fingerprints).
Checkmarks indicate enabled disagreement discounting or a learned fusion coefficient; a blank in the
Learn-η column means that η is fixed at 0.5; bold marks the highest score in each column.
Fusion components
MIST-2048
DiffMS-2048
Method
Discount
Learn η
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP (no discount, fixed fusion)
0.29
0.31
0.34
0.40
UncertFP (fixed fusion)
✓
0.32
0.34
0.35
0.43
UncertFP (no discount)
✓
0.33
0.36
0.36
0.44
UncertFP
✓
✓
0.35
0.37
0.40
0.45
34


<!-- page 35 -->
Table 44: Discounting and fusion-coefficient ablation on SpectraVerse-positive (4096-bit fingerprints).
Checkmarks indicate enabled disagreement discounting or a learned fusion coefficient; a blank in the
Learn-η column means that η is fixed at 0.5; bold marks the highest score in each column.
Fusion components
MIST-4096
DiffMS-4096
Method
Discount
Learn η
Soft ↑
Binary ↑
Soft ↑
Binary ↑
UncertFP (no discount, fixed fusion)
0.34
0.37
0.38
0.42
UncertFP (fixed fusion)
✓
0.36
0.40
0.41
0.45
UncertFP (no discount)
✓
0.38
0.42
0.42
0.46
UncertFP
✓
✓
0.39
0.43
0.44
0.48
I
VISUAL ANALYSIS OF MOLECULAR FINGERPRINT PREDICTION
Whole-fingerprint metrics show whether predictions improve; the gallery asks which local structural
bits account for those gains and whether the pattern extends across datasets. We therefore inspect
recovered positive bits at the molecular-environment level, using the two main-text cases as the
reference point and the additional galleries as cross-dataset checks. The gallery is qualitative and
illustrates local structural contexts rather than estimating their prevalence.
A positive bit is recovered when its ground-truth value is 1 and its predicted probability increases
from below 0.5 under the baseline to at least 0.5 under UncertFP. Each figure presents the molecular
structure, baseline prediction, UncertFP prediction, and ground-truth fingerprint. The three grids
display the same fingerprint subset in matching bit order. Predictions share a probability scale from 0
to 1, ground truth is binary, and gray cells provide padding. Soft Tanimoto uses all 4096 bits.
Letters connect local atomic environments to fingerprint bits; the associated annotations report bit
indices, environment radii, and predicted probabilities. In these figures, p, y, and r denote predicted
probability, binary ground truth, and environment radius in bonds. A hashed fingerprint bit can
represent multiple local environments, and the annotations identify the environments shown in each
example.
I.1
BIT-LEVEL RESULTS FOR THE MAIN-TEXT EXAMPLES
The main-text cases examine two structural patterns associated with spectral ambiguity: larger rings,
whose spectra can resemble those of chain structures, and repeated heterocyclic substructures that
can produce similar spectral patterns across molecules. Figure 3 in the main-text uses SpectraVerse-
positive MIST-4096 predictions for a larger-ring example and an example with repeated oxygen-
containing heterocycles.
Table 45: Representative fingerprint bits from the two main-text examples. All listed bits have
ground-truth value 1; letter labels are assigned separately within each panel.
Panel
Label
Bit
Radius
Baseline
probability
UncertFP
probability
(a)
B
1
0.022
0.993
C
1
0.023
0.993
L
1
0.136
0.995
(b)
B
2
0.009
0.983
C
2
0.040
0.993
F
1
0.036
0.993
Panel (a) corresponds to SPECTRAVERSE0000143996, with formula C46H60N2O13. The 12
annotated positive-bit probabilities rise from 0.022–0.136 to 0.993–0.995, while Soft Tanimoto
increases from 0.083 to 0.699. Panel (b), SPECTRAVERSE0000155991, has formula C39H50O20.
Its seven annotated positive-bit probabilities increase from 0.003–0.051 to 0.933–0.994, and Soft
rises from 0.124 to 0.838.
35


<!-- page 36 -->
All annotated bits cross the 0.5 threshold, recovering local structural features missed by the baseline.
These observations illustrate the structural predictions supported by UncertFP’s per-bit evidence
representation. Table 45 lists representative values; Figures 19 and 25 show all annotations.
I.2
MASSSPECGYM
Do the same bit-level recoveries appear outside the SpectraVerse-positive cases? The MassSpecGym
gallery uses MIST-FRIGID-4096 to inspect this question across local environments within a molecule.
In Figure 7, eight annotated positive bits describe environments in different molecular regions. Their
baseline probabilities of 0.030–0.187 increase to 0.801–0.982 under UncertFP, changing all eight bit
predictions from absent to present. Whole-fingerprint Soft Tanimoto rises from 0.128 to 0.369.
A further example, shown in Figure 8, recovers seven annotated positive bits and increases Soft
from 0.122 to 0.718. The recovered environments have radii of one and two bonds, connecting the
improved fingerprint predictions to identifiable local molecular neighborhoods.
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C36H41N5O8S
Soft Tanimoto 0.128
Soft Tanimoto 0.369
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 232 · r = 2
p = 0.044
p = 0.932
y = 1
A
A
A
A
bit 11 · r = 2
p = 0.030
p = 0.886
y = 1
B
B
B
B
bit 249 · r = 2
p = 0.124
p = 0.959
y = 1
C
C
C
C
bit 3065 · r = 1
p = 0.108
p = 0.913
y = 1
D
D
D
D
bit 1325 · r = 1
p = 0.187
p = 0.982
y = 1
E
E
E
E
bit 119 · r = 1
p = 0.059
p = 0.839
y = 1
F
F
F
F
bit 1747 · r = 1
p = 0.139
p = 0.880
y = 1
G
G
G
G
bit 2621 · r = 1
p = 0.086
p = 0.801
y = 1
H
H
H
H
A
B
C
D
E
F
G
H
Figure 7: Recovery of 8 positive fingerprint bits.
36


<!-- page 37 -->
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C34H41N3O8S
Soft Tanimoto 0.122
Soft Tanimoto 0.718
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 899 · r = 2
p = 0.003
p = 0.966
y = 1
A
A
A
A
bit 11 · r = 2
p = 0.015
p = 0.956
y = 1
B
B
B
B
bit 690 · r = 1
p = 0.031
p = 0.947
y = 1
C
C
C
C
bit 3065 · r = 1
p = 0.078
p = 0.986
y = 1
D
D
D
D
bit 2362 · r = 1
p = 0.139
p = 0.989
y = 1
E
E
E
E
bit 1027 · r = 1
p = 0.135
p = 0.983
y = 1
F
F
F
F
bit 3786 · r = 1
p = 0.198
p = 0.987
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 8: Recovery of 7 positive fingerprint bits.
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C38H42N4O8S
Soft Tanimoto 0.127
Soft Tanimoto 0.342
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 680 · r = 2
p = 0.038
p = 0.918
y = 1
A
A
A
A
bit 249 · r = 2
p = 0.091
p = 0.945
y = 1
B
B
B
B
bit 3779 · r = 2
p = 0.016
p = 0.846
y = 1
C
C
C
C
bit 2362 · r = 1
p = 0.120
p = 0.972
y = 1
D
D
D
D
bit 3786 · r = 1
p = 0.117
p = 0.950
y = 1
E
E
E
E
bit 1855 · r = 1
p = 0.020
p = 0.812
y = 1
F
F
F
F
bit 41 · r = 1
p = 0.132
p = 0.808
y = 1
G
G
G
G
A
B
C
D
E
F G
Figure 9: Recovery of 7 positive fingerprint bits.
37


<!-- page 38 -->
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C35H41N5O6S
Soft Tanimoto 0.192
Soft Tanimoto 0.504
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 11 · r = 2
p = 0.039
p = 0.936
y = 1
A
A
A
A
bit 249 · r = 2
p = 0.137
p = 0.973
y = 1
B
B
B
B
bit 3494 · r = 2
p = 0.177
p = 0.958
y = 1
C
C
C
C
bit 3992 · r = 1
p = 0.030
p = 0.971
y = 1
D
D
D
D
bit 3065 · r = 1
p = 0.182
p = 0.978
y = 1
E
E
E
E
bit 2621 · r = 1
p = 0.159
p = 0.914
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 10: Recovery of 6 positive fingerprint bits.
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C35H44N4O8S2
Soft Tanimoto 0.116
Soft Tanimoto 0.382
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1892 · r = 2
p = 0.015
p = 0.854
y = 1
A
A
A
A
bit 245 · r = 1
p = 0.008
p = 0.867
y = 1
B
B
B
B
bit 3992 · r = 1
p = 0.008
p = 0.835
y = 1
C
C
C
C
bit 1325 · r = 1
p = 0.177
p = 0.975
y = 1
D
D
D
D
bit 2400 · r = 1
p = 0.134
p = 0.931
y = 1
E
E
E
E
bit 2787 · r = 1
p = 0.068
p = 0.808
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 11: Recovery of 6 positive fingerprint bits.
38


<!-- page 39 -->
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C37H42N4O6S2
Soft Tanimoto 0.129
Soft Tanimoto 0.338
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1637 · r = 2
p = 0.001
p = 0.868
y = 1
A
A
A
A
bit 249 · r = 2
p = 0.121
p = 0.966
y = 1
B
B
B
B
bit 3992 · r = 1
p = 0.003
p = 0.876
y = 1
C
C
C
C
bit 736 · r = 1
p = 0.006
p = 0.839
y = 1
D
D
D
D
bit 1747 · r = 1
p = 0.038
p = 0.853
y = 1
E
E
E
E
bit 394 · r = 1
p = 0.039
p = 0.830
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 12: Recovery of 6 positive fingerprint bits.
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C46H59BrO6
Soft Tanimoto 0.166
Soft Tanimoto 0.492
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3908 · r = 2
p = 0.026
p = 0.897
y = 1
A
A
A
A
bit 3332 · r = 2
p = 0.031
p = 0.827
y = 1
B
B
B
B
bit 3781 · r = 2
p = 0.090
p = 0.823
y = 1
C
C
C
C
bit 1693 · r = 1
p = 0.064
p = 0.953
y = 1
D
D
D
D
bit 3932 · r = 1
p = 0.084
p = 0.962
y = 1
E
E
E
E
bit 2646 · r = 1
p = 0.119
p = 0.932
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 13: Recovery of 6 positive fingerprint bits.
39


<!-- page 40 -->
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C30H31ClFN5O4
Soft Tanimoto 0.223
Soft Tanimoto 0.523
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 357 · r = 2
p = 0.030
p = 0.843
y = 1
A
A
A
A
bit 2109 · r = 2
p = 0.012
p = 0.804
y = 1
B
B
B
B
bit 1741 · r = 2
p = 0.092
p = 0.854
y = 1
C
C
C
C
bit 2296 · r = 2
p = 0.104
p = 0.816
y = 1
D
D
D
D
bit 4070 · r = 1
p = 0.031
p = 0.804
y = 1
E
E
E
E
bit 456 · r = 1
p = 0.188
p = 0.917
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 14: Recovery of 6 positive fingerprint bits.
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C37H41BrN4O6
Soft Tanimoto 0.095
Soft Tanimoto 0.394
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1637 · r = 2
p = 0.027
p = 0.889
y = 1
A
A
A
A
bit 249 · r = 2
p = 0.010
p = 0.800
y = 1
B
B
B
B
bit 1747 · r = 1
p = 0.014
p = 0.906
y = 1
C
C
C
C
bit 3992 · r = 1
p = 0.017
p = 0.898
y = 1
D
D
D
D
bit 1088 · r = 1
p = 0.052
p = 0.909
y = 1
E
E
E
E
bit 3793 · r = 1
p = 0.024
p = 0.863
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 15: Recovery of 6 positive fingerprint bits.
40


<!-- page 41 -->
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C38H47N3O8S
Soft Tanimoto 0.100
Soft Tanimoto 0.325
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1892 · r = 2
p = 0.010
p = 0.840
y = 1
A
A
A
A
bit 3992 · r = 1
p = 0.000
p = 0.849
y = 1
B
B
B
B
bit 245 · r = 1
p = 0.052
p = 0.899
y = 1
C
C
C
C
bit 736 · r = 1
p = 0.012
p = 0.856
y = 1
D
D
D
D
bit 2400 · r = 1
p = 0.094
p = 0.913
y = 1
E
E
E
E
bit 1028 · r = 1
p = 0.134
p = 0.820
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 16: Recovery of 6 positive fingerprint bits.
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C36H44N4O8
Soft Tanimoto 0.140
Soft Tanimoto 0.312
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1892 · r = 2
p = 0.035
p = 0.895
y = 1
A
A
A
A
bit 245 · r = 1
p = 0.008
p = 0.858
y = 1
B
B
B
B
bit 2331 · r = 1
p = 0.095
p = 0.914
y = 1
C
C
C
C
bit 2342 · r = 1
p = 0.083
p = 0.895
y = 1
D
D
D
D
bit 3992 · r = 1
p = 0.052
p = 0.837
y = 1
E
E
E
E
bit 2400 · r = 1
p = 0.174
p = 0.918
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 17: Recovery of 6 positive fingerprint bits.
41


<!-- page 42 -->
2D molecule
MassSpecGym
Baseline
MIST-FRIGID
4096-bit fingerprint
UncertFP-
MIST-FRIGID
4096-bit fingerprint
Ground-truth
fingerprint
C38H49N3O8S
Soft Tanimoto 0.183
Soft Tanimoto 0.343
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1892 · r = 2
p = 0.082
p = 0.874
y = 1
A
A
A
A
bit 245 · r = 1
p = 0.062
p = 0.894
y = 1
B
B
B
B
bit 3992 · r = 1
p = 0.009
p = 0.831
y = 1
C
C
C
C
bit 2400 · r = 1
p = 0.094
p = 0.907
y = 1
D
D
D
D
bit 117 · r = 1
p = 0.038
p = 0.828
y = 1
E
E
E
E
bit 2787 · r = 1
p = 0.181
p = 0.841
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 18: Recovery of 6 positive fingerprint bits.
I.3
SPECTRAVERSE-POSITIVE
To extend the main-text analysis within the same dataset, we inspect additional molecules with
different local environments. The representative example below reports the quantitative change,
while the remaining panels provide qualitative structural context for the recovered bits. In Figure 65,
UncertFP recovers six annotated positive bits, while whole-fingerprint Soft Tanimoto increases from
0.103 to 0.223. The accompanying structures and bit annotations connect these changes to the
corresponding local environments, extending the case analysis beyond the two examples in the main
text.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C46H60N2O13
Soft Tanimoto 0.083
Soft Tanimoto 0.699
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2 · r = 2
p = 0.068
p = 0.993
y = 1
A
A
A
A
bit 2910 · r = 1
p = 0.022
p = 0.993
y = 1
B
B
B
B
bit 2212 · r = 1
p = 0.023
p = 0.993
y = 1
C
C
C
C
bit 3342 · r = 1
p = 0.052
p = 0.994
y = 1
D
D
D
D
bit 1060 · r = 1
p = 0.054
p = 0.994
y = 1
E
E
E
E
bit 35 · r = 1
p = 0.057
p = 0.994
y = 1
F
F
F
F
bit 937 · r = 1
p = 0.071
p = 0.993
y = 1
G
G
G
G
bit 574 · r = 1
p = 0.078
p = 0.994
y = 1
H
H
H
H
bit 3777 · r = 1
p = 0.103
p = 0.993
y = 1
I
I
I
I
bit 3065 · r = 1
p = 0.107
p = 0.994
y = 1
J
J
J
J
bit 1950 · r = 1
p = 0.125
p = 0.994
y = 1
K
K
K
K
bit 1274 · r = 1
p = 0.136
p = 0.995
y = 1
L
L
L
L
A
B
C
D
E
F
G
H
I
J
K
L
Figure 19: Recovery of 12 positive fingerprint bits.
42


<!-- page 43 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C50H58N4O12S
Soft Tanimoto 0.081
Soft Tanimoto 0.774
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 260 · r = 2
p = 0.007
p = 0.991
y = 1
A
A
A
A
bit 2940 · r = 2
p = 0.023
p = 0.986
y = 1
B
B
B
B
bit 3682 · r = 1
p = 0.016
p = 0.993
y = 1
C
C
C
C
bit 3705 · r = 1
p = 0.032
p = 0.993
y = 1
D
D
D
D
bit 3131 · r = 1
p = 0.041
p = 0.993
y = 1
E
E
E
E
bit 2910 · r = 1
p = 0.045
p = 0.993
y = 1
F
F
F
F
bit 2212 · r = 1
p = 0.030
p = 0.978
y = 1
G
G
G
G
bit 1950 · r = 1
p = 0.088
p = 0.994
y = 1
H
H
H
H
bit 3065 · r = 1
p = 0.097
p = 0.994
y = 1
I
I
I
I
bit 841 · r = 1
p = 0.149
p = 0.995
y = 1
J
J
J
J
A
B
C
D
E
F
G
H
I
J
Figure 20: Recovery of 10 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C47H55ClN4O14
Soft Tanimoto 0.109
Soft Tanimoto 0.728
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 260 · r = 2
p = 0.056
p = 0.987
y = 1
A
A
A
A
bit 2940 · r = 2
p = 0.046
p = 0.923
y = 1
B
B
B
B
bit 574 · r = 1
p = 0.023
p = 0.992
y = 1
C
C
C
C
bit 3344 · r = 1
p = 0.049
p = 0.992
y = 1
D
D
D
D
bit 2910 · r = 1
p = 0.058
p = 0.992
y = 1
E
E
E
E
bit 3705 · r = 1
p = 0.072
p = 0.993
y = 1
F
F
F
F
bit 937 · r = 1
p = 0.093
p = 0.994
y = 1
G
G
G
G
bit 2212 · r = 1
p = 0.071
p = 0.971
y = 1
H
H
H
H
bit 3065 · r = 1
p = 0.094
p = 0.993
y = 1
I
I
I
I
bit 1950 · r = 1
p = 0.151
p = 0.994
y = 1
J
J
J
J
A
B
C
D
E
F
G
H
I
J
Figure 21: Recovery of 10 positive fingerprint bits.
43


<!-- page 44 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C29H31N7O
Soft Tanimoto 0.132
Soft Tanimoto 0.719
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1085 · r = 2
p = 0.072
p = 0.967
y = 1
A
A
A
A
bit 2485 · r = 2
p = 0.084
p = 0.954
y = 1
B
B
B
B
bit 3433 · r = 1
p = 0.086
p = 0.993
y = 1
C
C
C
C
bit 2255 · r = 1
p = 0.078
p = 0.984
y = 1
D
D
D
D
bit 491 · r = 1
p = 0.167
p = 0.987
y = 1
E
E
E
E
bit 191 · r = 1
p = 0.175
p = 0.994
y = 1
F
F
F
F
bit 3770 · r = 1
p = 0.186
p = 0.985
y = 1
G
G
G
G
bit 3839 · r = 1
p = 0.090
p = 0.841
y = 1
H
H
H
H
A
B
C
D
E
F
G
H
Figure 22: Recovery of 8 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C44H64N6O11
Soft Tanimoto 0.090
Soft Tanimoto 0.337
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3990 · r = 2
p = 0.000
p = 0.876
y = 1
A
A
A
A
bit 3908 · r = 2
p = 0.010
p = 0.885
y = 1
B
B
B
B
bit 2613 · r = 2
p = 0.000
p = 0.872
y = 1
C
C
C
C
bit 989 · r = 1
p = 0.042
p = 0.953
y = 1
D
D
D
D
bit 2600 · r = 1
p = 0.027
p = 0.911
y = 1
E
E
E
E
bit 3488 · r = 1
p = 0.079
p = 0.944
y = 1
F
F
F
F
bit 1309 · r = 1
p = 0.144
p = 0.986
y = 1
G
G
G
G
bit 3612 · r = 1
p = 0.182
p = 0.847
y = 1
H
H
H
H
A
B
C
D
E
F
G
H
Figure 23: Recovery of 8 positive fingerprint bits.
44


<!-- page 45 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C35H54O13
Soft Tanimoto 0.151
Soft Tanimoto 0.826
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1613 · r = 2
p = 0.017
p = 0.993
y = 1
A
A
A
A
bit 529 · r = 2
p = 0.073
p = 0.993
y = 1
B
B
B
B
bit 1844 · r = 2
p = 0.074
p = 0.993
y = 1
C
C
C
C
bit 1474 · r = 2
p = 0.005
p = 0.843
y = 1
D
D
D
D
bit 2105 · r = 1
p = 0.054
p = 0.994
y = 1
E
E
E
E
bit 1154 · r = 1
p = 0.099
p = 0.994
y = 1
F
F
F
F
bit 2362 · r = 1
p = 0.124
p = 0.996
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 24: Recovery of 7 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C39H50O20
Soft Tanimoto 0.124
Soft Tanimoto 0.838
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3630 · r = 2
p = 0.016
p = 0.993
y = 1
A
A
A
A
bit 550 · r = 2
p = 0.009
p = 0.983
y = 1
B
B
B
B
bit 222 · r = 2
p = 0.040
p = 0.993
y = 1
C
C
C
C
bit 2829 · r = 2
p = 0.003
p = 0.933
y = 1
D
D
D
D
bit 3650 · r = 1
p = 0.021
p = 0.994
y = 1
E
E
E
E
bit 3652 · r = 1
p = 0.036
p = 0.993
y = 1
F
F
F
F
bit 2573 · r = 1
p = 0.051
p = 0.989
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 25: Recovery of 7 positive fingerprint bits.
45


<!-- page 46 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C32H44N2O8
Soft Tanimoto 0.125
Soft Tanimoto 0.686
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2206 · r = 2
p = 0.019
p = 0.983
y = 1
A
A
A
A
bit 849 · r = 2
p = 0.018
p = 0.979
y = 1
B
B
B
B
bit 2927 · r = 2
p = 0.042
p = 0.986
y = 1
C
C
C
C
bit 2193 · r = 1
p = 0.013
p = 0.962
y = 1
D
D
D
D
bit 2342 · r = 1
p = 0.145
p = 0.992
y = 1
E
E
E
E
bit 2650 · r = 1
p = 0.165
p = 0.987
y = 1
F
F
F
F
bit 2727 · r = 1
p = 0.190
p = 0.993
y = 1
G
G
G
G
A
B
C
D
E
F G
Figure 26: Recovery of 7 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C44H70O16
Soft Tanimoto 0.066
Soft Tanimoto 0.614
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 192 · r = 2
p = 0.003
p = 0.994
y = 1
A
A
A
A
bit 1037 · r = 2
p = 0.003
p = 0.995
y = 1
B
B
B
B
bit 669 · r = 2
p = 0.007
p = 0.994
y = 1
C
C
C
C
bit 1951 · r = 2
p = 0.011
p = 0.994
y = 1
D
D
D
D
bit 1070 · r = 1
p = 0.045
p = 0.994
y = 1
E
E
E
E
bit 231 · r = 1
p = 0.099
p = 0.995
y = 1
F
F
F
F
bit 2646 · r = 1
p = 0.100
p = 0.994
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 27: Recovery of 7 positive fingerprint bits.
46


<!-- page 47 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C33H37N3O8
Soft Tanimoto 0.104
Soft Tanimoto 0.562
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 680 · r = 2
p = 0.023
p = 0.977
y = 1
A
A
A
A
bit 3779 · r = 2
p = 0.084
p = 0.985
y = 1
B
B
B
B
bit 249 · r = 2
p = 0.138
p = 0.991
y = 1
C
C
C
C
bit 3786 · r = 1
p = 0.039
p = 0.990
y = 1
D
D
D
D
bit 2715 · r = 1
p = 0.057
p = 0.979
y = 1
E
E
E
E
bit 2362 · r = 1
p = 0.155
p = 0.995
y = 1
F
F
F
F
bit 197 · r = 1
p = 0.150
p = 0.979
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 28: Recovery of 7 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C38H46O9
Soft Tanimoto 0.142
Soft Tanimoto 0.570
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3078 · r = 2
p = 0.000
p = 0.926
y = 1
A
A
A
A
bit 3622 · r = 2
p = 0.044
p = 0.952
y = 1
B
B
B
B
bit 1136 · r = 2
p = 0.080
p = 0.939
y = 1
C
C
C
C
bit 2166 · r = 2
p = 0.168
p = 0.987
y = 1
D
D
D
D
bit 3524 · r = 1
p = 0.076
p = 0.964
y = 1
E
E
E
E
bit 3650 · r = 1
p = 0.130
p = 0.995
y = 1
F
F
F
F
bit 547 · r = 1
p = 0.133
p = 0.923
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 29: Recovery of 7 positive fingerprint bits.
47


<!-- page 48 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C39H46O14
Soft Tanimoto 0.153
Soft Tanimoto 0.468
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3015 · r = 2
p = 0.003
p = 0.873
y = 1
A
A
A
A
bit 3888 · r = 2
p = 0.131
p = 0.986
y = 1
B
B
B
B
bit 3394 · r = 2
p = 0.054
p = 0.897
y = 1
C
C
C
C
bit 3193 · r = 1
p = 0.000
p = 0.920
y = 1
D
D
D
D
bit 1070 · r = 1
p = 0.110
p = 0.934
y = 1
E
E
E
E
bit 2132 · r = 1
p = 0.149
p = 0.972
y = 1
F
F
F
F
bit 2727 · r = 1
p = 0.161
p = 0.970
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 30: Recovery of 7 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C18H16N2O8
Soft Tanimoto 0.121
Soft Tanimoto 0.751
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2419 · r = 2
p = 0.012
p = 0.963
y = 1
A
A
A
A
bit 1691 · r = 1
p = 0.006
p = 0.988
y = 1
B
B
B
B
bit 3652 · r = 1
p = 0.019
p = 0.992
y = 1
C
C
C
C
bit 2270 · r = 1
p = 0.031
p = 0.993
y = 1
D
D
D
D
bit 534 · r = 1
p = 0.029
p = 0.989
y = 1
E
E
E
E
bit 3992 · r = 1
p = 0.032
p = 0.982
y = 1
F
F
F
F
bit 2801 · r = 1
p = 0.023
p = 0.967
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 31: Recovery of 7 positive fingerprint bits.
48


<!-- page 49 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C27H25ClN2O3
Soft Tanimoto 0.123
Soft Tanimoto 0.676
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2829 · r = 2
p = 0.149
p = 0.983
y = 1
A
A
A
A
bit 3118 · r = 2
p = 0.192
p = 0.933
y = 1
B
B
B
B
bit 249 · r = 2
p = 0.189
p = 0.823
y = 1
C
C
C
C
bit 2349 · r = 1
p = 0.003
p = 0.902
y = 1
D
D
D
D
bit 4048 · r = 1
p = 0.060
p = 0.893
y = 1
E
E
E
E
bit 2975 · r = 1
p = 0.103
p = 0.923
y = 1
F
F
F
F
bit 2362 · r = 1
p = 0.184
p = 0.995
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 32: Recovery of 7 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C35H46O6
Soft Tanimoto 0.095
Soft Tanimoto 0.541
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3660 · r = 2
p = 0.001
p = 0.909
y = 1
A
A
A
A
bit 3046 · r = 2
p = 0.004
p = 0.877
y = 1
B
B
B
B
bit 1737 · r = 1
p = 0.008
p = 0.910
y = 1
C
C
C
C
bit 3819 · r = 1
p = 0.005
p = 0.898
y = 1
D
D
D
D
bit 2331 · r = 1
p = 0.098
p = 0.989
y = 1
E
E
E
E
bit 3343 · r = 1
p = 0.000
p = 0.882
y = 1
F
F
F
F
bit 2342 · r = 1
p = 0.139
p = 0.927
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 33: Recovery of 7 positive fingerprint bits.
49


<!-- page 50 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C25H24ClN3O6
Soft Tanimoto 0.091
Soft Tanimoto 0.502
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 486 · r = 2
p = 0.036
p = 0.859
y = 1
A
A
A
A
bit 2886 · r = 1
p = 0.032
p = 0.950
y = 1
B
B
B
B
bit 3650 · r = 1
p = 0.072
p = 0.984
y = 1
C
C
C
C
bit 2193 · r = 1
p = 0.050
p = 0.940
y = 1
D
D
D
D
bit 2414 · r = 1
p = 0.144
p = 0.989
y = 1
E
E
E
E
bit 3770 · r = 1
p = 0.128
p = 0.962
y = 1
F
F
F
F
bit 1145 · r = 1
p = 0.174
p = 0.936
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 34: Recovery of 7 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C29H40O7
Soft Tanimoto 0.150
Soft Tanimoto 0.530
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2270 · r = 1
p = 0.041
p = 0.969
y = 1
A
A
A
A
bit 764 · r = 1
p = 0.091
p = 0.980
y = 1
B
B
B
B
bit 3397 · r = 1
p = 0.086
p = 0.973
y = 1
C
C
C
C
bit 1609 · r = 1
p = 0.082
p = 0.963
y = 1
D
D
D
D
bit 2966 · r = 1
p = 0.128
p = 0.981
y = 1
E
E
E
E
bit 231 · r = 1
p = 0.122
p = 0.923
y = 1
F
F
F
F
bit 2892 · r = 1
p = 0.181
p = 0.840
y = 1
G
G
G
G
A
B
C
D
E
F
G
Figure 35: Recovery of 7 positive fingerprint bits.
50


<!-- page 51 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C49H84O7
Soft Tanimoto 0.155
Soft Tanimoto 0.752
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2537 · r = 2
p = 0.001
p = 0.992
y = 1
A
A
A
A
bit 1951 · r = 2
p = 0.002
p = 0.983
y = 1
B
B
B
B
bit 81 · r = 2
p = 0.006
p = 0.978
y = 1
C
C
C
C
bit 2646 · r = 1
p = 0.001
p = 0.990
y = 1
D
D
D
D
bit 231 · r = 1
p = 0.012
p = 0.990
y = 1
E
E
E
E
bit 3821 · r = 1
p = 0.012
p = 0.982
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 36: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C26H29N3O6
Soft Tanimoto 0.123
Soft Tanimoto 0.590
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3087 · r = 2
p = 0.140
p = 0.905
y = 1
A
A
A
A
bit 807 · r = 1
p = 0.136
p = 0.997
y = 1
B
B
B
B
bit 147 · r = 1
p = 0.067
p = 0.916
y = 1
C
C
C
C
bit 3420 · r = 1
p = 0.137
p = 0.969
y = 1
D
D
D
D
bit 2886 · r = 1
p = 0.176
p = 0.992
y = 1
E
E
E
E
bit 841 · r = 1
p = 0.183
p = 0.995
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 37: Recovery of 6 positive fingerprint bits.
51


<!-- page 52 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C45H72O16
Soft Tanimoto 0.155
Soft Tanimoto 0.682
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2433 · r = 2
p = 0.017
p = 0.981
y = 1
A
A
A
A
bit 529 · r = 2
p = 0.050
p = 0.991
y = 1
B
B
B
B
bit 359 · r = 2
p = 0.004
p = 0.887
y = 1
C
C
C
C
bit 3196 · r = 1
p = 0.008
p = 0.958
y = 1
D
D
D
D
bit 119 · r = 1
p = 0.008
p = 0.910
y = 1
E
E
E
E
bit 1781 · r = 1
p = 0.026
p = 0.918
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 38: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C27H38N2O9
Soft Tanimoto 0.114
Soft Tanimoto 0.729
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 132 · r = 2
p = 0.000
p = 0.937
y = 1
A
A
A
A
bit 1933 · r = 2
p = 0.000
p = 0.918
y = 1
B
B
B
B
bit 1444 · r = 2
p = 0.114
p = 0.987
y = 1
C
C
C
C
bit 128 · r = 2
p = 0.000
p = 0.855
y = 1
D
D
D
D
bit 3650 · r = 1
p = 0.143
p = 0.995
y = 1
E
E
E
E
bit 1088 · r = 1
p = 0.190
p = 0.991
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 39: Recovery of 6 positive fingerprint bits.
52


<!-- page 53 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C26H26ClN3O6
Soft Tanimoto 0.095
Soft Tanimoto 0.533
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3640 · r = 2
p = 0.075
p = 0.983
y = 1
A
A
A
A
bit 843 · r = 2
p = 0.001
p = 0.895
y = 1
B
B
B
B
bit 3422 · r = 2
p = 0.001
p = 0.850
y = 1
C
C
C
C
bit 2886 · r = 1
p = 0.049
p = 0.960
y = 1
D
D
D
D
bit 3770 · r = 1
p = 0.140
p = 0.993
y = 1
E
E
E
E
bit 841 · r = 1
p = 0.139
p = 0.953
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 40: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C17H24O6
Soft Tanimoto 0.134
Soft Tanimoto 0.866
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1609 · r = 1
p = 0.034
p = 0.985
y = 1
A
A
A
A
bit 2892 · r = 1
p = 0.086
p = 0.991
y = 1
B
B
B
B
bit 253 · r = 1
p = 0.094
p = 0.987
y = 1
C
C
C
C
bit 3083 · r = 1
p = 0.056
p = 0.917
y = 1
D
D
D
D
bit 2966 · r = 1
p = 0.137
p = 0.991
y = 1
E
E
E
E
bit 2362 · r = 1
p = 0.186
p = 0.964
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 41: Recovery of 6 positive fingerprint bits.
53


<!-- page 54 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C35H42N2O9
Soft Tanimoto 0.171
Soft Tanimoto 0.755
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2766 · r = 2
p = 0.105
p = 0.989
y = 1
A
A
A
A
bit 3360 · r = 1
p = 0.073
p = 0.980
y = 1
B
B
B
B
bit 2633 · r = 1
p = 0.053
p = 0.924
y = 1
C
C
C
C
bit 3786 · r = 1
p = 0.098
p = 0.960
y = 1
D
D
D
D
bit 937 · r = 1
p = 0.013
p = 0.812
y = 1
E
E
E
E
bit 1126 · r = 1
p = 0.097
p = 0.895
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 42: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C31H27F2N5O3S2
Soft Tanimoto 0.104
Soft Tanimoto 0.498
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1637 · r = 2
p = 0.046
p = 0.921
y = 1
A
A
A
A
bit 2232 · r = 2
p = 0.102
p = 0.965
y = 1
B
B
B
B
bit 1990 · r = 2
p = 0.066
p = 0.912
y = 1
C
C
C
C
bit 3665 · r = 1
p = 0.020
p = 0.943
y = 1
D
D
D
D
bit 841 · r = 1
p = 0.064
p = 0.966
y = 1
E
E
E
E
bit 980 · r = 1
p = 0.087
p = 0.948
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 43: Recovery of 6 positive fingerprint bits.
54


<!-- page 55 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C23H24N4O5
Soft Tanimoto 0.092
Soft Tanimoto 0.566
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 197 · r = 1
p = 0.008
p = 0.929
y = 1
A
A
A
A
bit 875 · r = 1
p = 0.099
p = 0.996
y = 1
B
B
B
B
bit 3793 · r = 1
p = 0.103
p = 0.993
y = 1
C
C
C
C
bit 841 · r = 1
p = 0.097
p = 0.952
y = 1
D
D
D
D
bit 3786 · r = 1
p = 0.123
p = 0.974
y = 1
E
E
E
E
bit 929 · r = 1
p = 0.000
p = 0.847
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 44: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C25H25N3O5
Soft Tanimoto 0.105
Soft Tanimoto 0.494
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2270 · r = 2
p = 0.095
p = 0.968
y = 1
A
A
A
A
bit 494 · r = 2
p = 0.000
p = 0.852
y = 1
B
B
B
B
bit 2715 · r = 1
p = 0.064
p = 0.968
y = 1
C
C
C
C
bit 3770 · r = 1
p = 0.139
p = 0.993
y = 1
D
D
D
D
bit 3500 · r = 1
p = 0.103
p = 0.956
y = 1
E
E
E
E
bit 1917 · r = 1
p = 0.197
p = 0.996
y = 1
F
F
F
F
A
B C
D
E
F
Figure 45: Recovery of 6 positive fingerprint bits.
55


<!-- page 56 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C24H26FN3O4
Soft Tanimoto 0.119
Soft Tanimoto 0.684
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 852 · r = 2
p = 0.004
p = 0.992
y = 1
A
A
A
A
bit 2832 · r = 2
p = 0.055
p = 0.991
y = 1
B
B
B
B
bit 90 · r = 2
p = 0.131
p = 0.951
y = 1
C
C
C
C
bit 322 · r = 1
p = 0.019
p = 0.942
y = 1
D
D
D
D
bit 1312 · r = 1
p = 0.070
p = 0.932
y = 1
E
E
E
E
bit 2342 · r = 1
p = 0.098
p = 0.829
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 46: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C18H18N2O6
Soft Tanimoto 0.089
Soft Tanimoto 0.508
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3711 · r = 2
p = 0.049
p = 0.962
y = 1
A
A
A
A
bit 585 · r = 2
p = 0.029
p = 0.892
y = 1
B
B
B
B
bit 2270 · r = 1
p = 0.010
p = 0.962
y = 1
C
C
C
C
bit 2672 · r = 1
p = 0.029
p = 0.975
y = 1
D
D
D
D
bit 3652 · r = 1
p = 0.107
p = 0.988
y = 1
E
E
E
E
bit 3992 · r = 1
p = 0.026
p = 0.869
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 47: Recovery of 6 positive fingerprint bits.
56


<!-- page 57 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C27H34N4O5S
Soft Tanimoto 0.098
Soft Tanimoto 0.593
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2303 · r = 1
p = 0.059
p = 0.987
y = 1
A
A
A
A
bit 1200 · r = 1
p = 0.067
p = 0.987
y = 1
B
B
B
B
bit 1257 · r = 1
p = 0.006
p = 0.917
y = 1
C
C
C
C
bit 1160 · r = 1
p = 0.148
p = 0.994
y = 1
D
D
D
D
bit 117 · r = 1
p = 0.178
p = 0.993
y = 1
E
E
E
E
bit 2579 · r = 1
p = 0.192
p = 0.986
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 48: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C26H32N8O3
Soft Tanimoto 0.098
Soft Tanimoto 0.382
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2257 · r = 2
p = 0.078
p = 0.971
y = 1
A
A
A
A
bit 2787 · r = 1
p = 0.052
p = 0.963
y = 1
B
B
B
B
bit 1457 · r = 1
p = 0.082
p = 0.983
y = 1
C
C
C
C
bit 1028 · r = 1
p = 0.116
p = 0.986
y = 1
D
D
D
D
bit 3693 · r = 1
p = 0.102
p = 0.953
y = 1
E
E
E
E
bit 3864 · r = 1
p = 0.181
p = 0.963
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 49: Recovery of 6 positive fingerprint bits.
57


<!-- page 58 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C46H47ClN8O9S
Soft Tanimoto 0.159
Soft Tanimoto 0.574
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1707 · r = 2
p = 0.000
p = 0.948
y = 1
A
A
A
A
bit 3313 · r = 2
p = 0.000
p = 0.902
y = 1
B
B
B
B
bit 383 · r = 2
p = 0.004
p = 0.878
y = 1
C
C
C
C
bit 1060 · r = 1
p = 0.030
p = 0.895
y = 1
D
D
D
D
bit 2715 · r = 1
p = 0.139
p = 0.941
y = 1
E
E
E
E
bit 1325 · r = 1
p = 0.197
p = 0.965
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 50: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C24H25FN4O2
Soft Tanimoto 0.093
Soft Tanimoto 0.515
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3530 · r = 2
p = 0.025
p = 0.932
y = 1
A
A
A
A
bit 1487 · r = 2
p = 0.141
p = 0.976
y = 1
B
B
B
B
bit 2552 · r = 1
p = 0.047
p = 0.972
y = 1
C
C
C
C
bit 3177 · r = 1
p = 0.000
p = 0.807
y = 1
D
D
D
D
bit 1855 · r = 1
p = 0.198
p = 0.991
y = 1
E
E
E
E
bit 1088 · r = 1
p = 0.194
p = 0.948
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 51: Recovery of 6 positive fingerprint bits.
58


<!-- page 59 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C39H62O13
Soft Tanimoto 0.065
Soft Tanimoto 0.363
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1764 · r = 2
p = 0.015
p = 0.993
y = 1
A
A
A
A
bit 1037 · r = 2
p = 0.022
p = 0.979
y = 1
B
B
B
B
bit 320 · r = 2
p = 0.032
p = 0.956
y = 1
C
C
C
C
bit 1950 · r = 1
p = 0.109
p = 0.974
y = 1
D
D
D
D
bit 1154 · r = 1
p = 0.122
p = 0.976
y = 1
E
E
E
E
bit 1292 · r = 1
p = 0.182
p = 0.966
y = 1
F
F
F
F
A
B
C
D
E F
Figure 52: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C44H70O18
Soft Tanimoto 0.096
Soft Tanimoto 0.394
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1977 · r = 2
p = 0.007
p = 0.987
y = 1
A
A
A
A
bit 529 · r = 2
p = 0.027
p = 0.914
y = 1
B
B
B
B
bit 1205 · r = 2
p = 0.009
p = 0.894
y = 1
C
C
C
C
bit 3844 · r = 2
p = 0.110
p = 0.991
y = 1
D
D
D
D
bit 1781 · r = 1
p = 0.028
p = 0.882
y = 1
E
E
E
E
bit 1070 · r = 1
p = 0.124
p = 0.969
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 53: Recovery of 6 positive fingerprint bits.
59


<!-- page 60 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C49H53ClN2O12
Soft Tanimoto 0.276
Soft Tanimoto 0.740
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1932 · r = 2
p = 0.123
p = 0.983
y = 1
A
A
A
A
bit 1920 · r = 2
p = 0.029
p = 0.867
y = 1
B
B
B
B
bit 2212 · r = 1
p = 0.193
p = 0.982
y = 1
C
C
C
C
bit 2381 · r = 1
p = 0.198
p = 0.986
y = 1
D
D
D
D
bit 2345 · r = 1
p = 0.193
p = 0.965
y = 1
E
E
E
E
bit 4039 · r = 1
p = 0.154
p = 0.848
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 54: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C21H24N2O3
Soft Tanimoto 0.173
Soft Tanimoto 0.523
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3174 · r = 2
p = 0.024
p = 0.956
y = 1
A
A
A
A
bit 1783 · r = 2
p = 0.085
p = 0.989
y = 1
B
B
B
B
bit 231 · r = 1
p = 0.070
p = 0.967
y = 1
C
C
C
C
bit 2270 · r = 1
p = 0.049
p = 0.931
y = 1
D
D
D
D
bit 2892 · r = 1
p = 0.138
p = 0.989
y = 1
E
E
E
E
bit 3994 · r = 1
p = 0.166
p = 0.989
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 55: Recovery of 6 positive fingerprint bits.
60


<!-- page 61 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C33H34N2O3
Soft Tanimoto 0.098
Soft Tanimoto 0.401
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 119 · r = 1
p = 0.087
p = 0.984
y = 1
A
A
A
A
bit 3291 · r = 1
p = 0.088
p = 0.975
y = 1
B
B
B
B
bit 3802 · r = 1
p = 0.117
p = 0.990
y = 1
C
C
C
C
bit 322 · r = 1
p = 0.126
p = 0.958
y = 1
D
D
D
D
bit 1279 · r = 1
p = 0.141
p = 0.932
y = 1
E
E
E
E
bit 1917 · r = 1
p = 0.147
p = 0.814
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 56: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C40H44O14
Soft Tanimoto 0.142
Soft Tanimoto 0.412
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3888 · r = 2
p = 0.053
p = 0.955
y = 1
A
A
A
A
bit 841 · r = 1
p = 0.081
p = 0.980
y = 1
B
B
B
B
bit 1070 · r = 1
p = 0.107
p = 0.946
y = 1
C
C
C
C
bit 3804 · r = 1
p = 0.007
p = 0.806
y = 1
D
D
D
D
bit 1477 · r = 1
p = 0.154
p = 0.908
y = 1
E
E
E
E
bit 2193 · r = 1
p = 0.059
p = 0.810
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 57: Recovery of 6 positive fingerprint bits.
61


<!-- page 62 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C28H31NO6
Soft Tanimoto 0.168
Soft Tanimoto 0.659
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1794 · r = 2
p = 0.000
p = 0.928
y = 1
A
A
A
A
bit 389 · r = 2
p = 0.139
p = 0.993
y = 1
B
B
B
B
bit 222 · r = 2
p = 0.164
p = 0.971
y = 1
C
C
C
C
bit 762 · r = 2
p = 0.122
p = 0.806
y = 1
D
D
D
D
bit 2342 · r = 1
p = 0.171
p = 0.958
y = 1
E
E
E
E
bit 3291 · r = 1
p = 0.106
p = 0.879
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 58: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C25H24N4O2
Soft Tanimoto 0.110
Soft Tanimoto 0.624
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3134 · r = 2
p = 0.002
p = 0.883
y = 1
A
A
A
A
bit 389 · r = 2
p = 0.104
p = 0.979
y = 1
B
B
B
B
bit 3650 · r = 1
p = 0.104
p = 0.993
y = 1
C
C
C
C
bit 2700 · r = 1
p = 0.132
p = 0.971
y = 1
D
D
D
D
bit 140 · r = 1
p = 0.121
p = 0.939
y = 1
E
E
E
E
bit 119 · r = 1
p = 0.163
p = 0.970
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 59: Recovery of 6 positive fingerprint bits.
62


<!-- page 63 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C40H62O15
Soft Tanimoto 0.195
Soft Tanimoto 0.554
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 3196 · r = 2
p = 0.028
p = 0.941
y = 1
A
A
A
A
bit 1951 · r = 2
p = 0.066
p = 0.978
y = 1
B
B
B
B
bit 1816 · r = 2
p = 0.139
p = 0.958
y = 1
C
C
C
C
bit 3770 · r = 1
p = 0.065
p = 0.961
y = 1
D
D
D
D
bit 750 · r = 1
p = 0.133
p = 0.990
y = 1
E
E
E
E
bit 2331 · r = 1
p = 0.158
p = 0.993
y = 1
F
F
F
F
A
B
C
D
E F
Figure 60: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C45H73N7O11
Soft Tanimoto 0.167
Soft Tanimoto 0.426
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2593 · r = 2
p = 0.113
p = 0.922
y = 1
A
A
A
A
bit 1543 · r = 2
p = 0.198
p = 0.965
y = 1
B
B
B
B
bit 1283 · r = 2
p = 0.123
p = 0.876
y = 1
C
C
C
C
bit 3504 · r = 2
p = 0.166
p = 0.904
y = 1
D
D
D
D
bit 750 · r = 1
p = 0.080
p = 0.973
y = 1
E
E
E
E
bit 3650 · r = 1
p = 0.124
p = 0.960
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 61: Recovery of 6 positive fingerprint bits.
63


<!-- page 64 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C18H15BrF2N4O2
Soft Tanimoto 0.150
Soft Tanimoto 0.399
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 249 · r = 2
p = 0.154
p = 0.958
y = 1
A
A
A
A
bit 3458 · r = 2
p = 0.090
p = 0.825
y = 1
B
B
B
B
bit 1145 · r = 1
p = 0.173
p = 0.992
y = 1
C
C
C
C
bit 1917 · r = 1
p = 0.194
p = 0.964
y = 1
D
D
D
D
bit 191 · r = 1
p = 0.156
p = 0.882
y = 1
E
E
E
E
bit 833 · r = 1
p = 0.158
p = 0.871
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 62: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C40H62O16
Soft Tanimoto 0.180
Soft Tanimoto 0.456
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 1951 · r = 2
p = 0.103
p = 0.969
y = 1
A
A
A
A
bit 3648 · r = 2
p = 0.093
p = 0.912
y = 1
B
B
B
B
bit 750 · r = 1
p = 0.057
p = 0.989
y = 1
C
C
C
C
bit 3624 · r = 1
p = 0.035
p = 0.946
y = 1
D
D
D
D
bit 2808 · r = 1
p = 0.089
p = 0.902
y = 1
E
E
E
E
bit 1309 · r = 1
p = 0.181
p = 0.807
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 63: Recovery of 6 positive fingerprint bits.
64


<!-- page 65 -->
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C38H38N6O3S
Soft Tanimoto 0.081
Soft Tanimoto 0.187
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 2455 · r = 1
p = 0.138
p = 0.987
y = 1
A
A
A
A
bit 3770 · r = 1
p = 0.176
p = 0.993
y = 1
B
B
B
B
bit 2534 · r = 1
p = 0.171
p = 0.985
y = 1
C
C
C
C
bit 1236 · r = 1
p = 0.058
p = 0.814
y = 1
D
D
D
D
bit 3145 · r = 1
p = 0.183
p = 0.921
y = 1
E
E
E
E
bit 1535 · r = 1
p = 0.170
p = 0.843
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 64: Recovery of 6 positive fingerprint bits.
2D molecule
SpectraVerse
Baseline MIST
4096-bit fingerprint
UncertFP-MIST
4096-bit fingerprint
Ground-truth
fingerprint
C27H26ClN3O7S2
Soft Tanimoto 0.103
Soft Tanimoto 0.223
Binary reference
y ∈{0, 1}
Fingerprint probability
0.00
0.25
0.50
0.75
1.00
bit 249 · r = 2
p = 0.151
p = 0.986
y = 1
A
A
A
A
bit 3770 · r = 2
p = 0.110
p = 0.904
y = 1
B
B
B
B
bit 2362 · r = 1
p = 0.165
p = 0.993
y = 1
C
C
C
C
bit 2414 · r = 1
p = 0.144
p = 0.961
y = 1
D
D
D
D
bit 2062 · r = 1
p = 0.193
p = 0.980
y = 1
E
E
E
E
bit 2555 · r = 1
p = 0.097
p = 0.841
y = 1
F
F
F
F
A
B
C
D
E
F
Figure 65: Recovery of 6 positive fingerprint bits.
65

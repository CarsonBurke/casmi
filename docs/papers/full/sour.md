<!-- Source: OpenReview forum kNv8oDYazu (ICLR 2027 submission, anonymous, "Under review"; PDF fetched 2026-11-19 from https://openreview.net/pdf?id=kNv8oDYazu). Text from the reading-list PDF page edition ~/Documents/repositories/reading-list/markdown/2026-anonymous-sour-synthetic-data-structure-elucidation/ (native text per page; line-number gutter stripped). References removed; appendices kept. Tables and figures are only reliable as the page images in that edition; extracted table text may be out of order. -->

<!-- page 1 -->

Under review as a conference paper at ICLR 2027
SOUR:
SCALING SYNTHETIC DATA
FOR SMALL
MOLECULE STRUCTURE ELUCIDATION VIA TRAIN-
AND TEST-TIME GUIDANCE
Anonymous authors
Paper under double-blind review
ABSTRACT
Synthetic data can reduce reliance on scarce experimental annotations but naively
increasing its volume does not guarantee that it improves model performance. This
is pronounced for structural elucidation from tandem mass spectra, where high-
quality experimental annotation is limited and spectral simulators remain imperfect.
We introduce SOUR, a framework for scaling synthetic supervision at training
and/or test time by tailoring it to experimental evidence and accommodating imper-
fect simulations. We use forward simulation to select synthetic examples relevant
to experimental spectra of interest and construct virtual refinement trajectories.
In training, this supervision supports spectral encoder adaptation and teaches an
autoregressive generator to interpret imperfect fingerprints and revise candidate
structures. At test time, observed spectra guide query-specific adaptation, while
comparisons with newly simulated spectra provide feedback for iterative correc-
tion. Our empirical study supports a general strategy for synthetic-data scaling
whose benefits transfer across model architectures. On public benchmarks for
mass spectrum-based structure elucidation, SOUR-full achieves state-of-the-art
identification accuracy, substantially outperforming prior models. These results
highlight a novel strategy for how imperfect forward simulation can find useful
synthetic supervision around an unlabeled observation of interest to guide model
adaptation and correction both at train and test time.
1
INTRODUCTION
SO
SOUR
Synthetic Observation-guided Updates and Reﬁnement  
Observation-aware 
component updates
Input signal 
alignment
Learned target
alignment
Error adaptation
and reﬁnement
Error-mapping
mid-training
simulator-based reﬁnement
post-training
Figure 1: Overview of SOUR. We introduce a multi-
stage recipe for leveraging synthetic data generated
with a forward model G(x) →ˆy to improve in-
verse model D(E(y)) →ˆx components previously
bottlenecked by scarce data (left), while calibrating
other non-bottlenecked components to understand
the synthetic-data-induced errors and utilize forward
model feedback dynamically at test time (right).
Scaling generative models increasingly re-
lies on synthetic data, from language-model
pretraining to instruction tuning (Gunasekar
et al., 2023; Wang et al., 2023; Kang et al.,
2025). It holds enormous potential in low-
data regimes (Sennrich et al., 2015), which
are prevalent in biology and chemistry: high-
quality experimental annotations are scarce,
while unlabeled sequences or small-molecule
structures are abundant (Dou et al., 2023; van
Breugel et al., 2024).
In these domains, certain inductive biases
or physical constraints may help train mod-
els to perform the forward task of map-
ping input structures/sequences to proper-
ties. The inverse problem of generating struc-
tures/sequences conditioned on desired prop-
erties tends to prove more challenging, in part
because these inductive biases are harder to
impose in this direction. However, learned forward simulators can facilitate synthetic data generation
for the inverse task. As shown in Figure 1, denoting x →ˆy as the forward task and y →ˆx as
inverse generation, Hsu et al. (2022) defined x as the protein sequence and y as its 3D structure,
1

<!-- page 2 -->

Under review as a conference paper at ICLR 2027
and trained protein inverse-folding models using AlphaFold-predicted structures. Parallel efforts
in small-molecule structural elucidation, where x is the molecular structure and y is the observed
spectrum, e.g., a mass spectrum or an NMR spectrum, have similarly improved structure retrieval
performance by augmenting training data with simulated spectra (Goldman et al., 2023).
Yet, these models inevitably introduce approximation errors and provide uneven coverage of the
underlying data distribution, both of which are inherited by the synthetic examples they generate.
Naively increasing the amount of synthetic data used to train an inverse model does not necessarily
improve performance. We observe this phenomenon in small-molecule structure elucidation, specifi-
cally when we augment an inverse mass spectrum-to-structure model, MIST (Goldman et al., 2023),
trained on the MassSpecGym (Bushuiev et al., 2024) benchmark with a random selection of simulated
data. As shown in Figure 2 (gray markers), randomly selecting up to 10 million synthetic (structure,
spectrum) pairs yields only marginal improvements in spectrum-to-structure performance. This
observation motivates a more strategic approach to synthetic data selection that prioritizes examples
that are most relevant to the target data.
In this work, we draw on the idea of test-time adaptation (Hardt & Sun, 2023) to use the unlabeled
target data distribution itself to guide the selection of relevant synthetic examples at test time, and
pair this with train-time synthetic supervision. We investigate this opportunity in small-molecule
structure elucidation from tandem mass spectrometry (MS/MS), though we note that these same
observations are applicable to other scientific inverse problems. In MS/MS, collisions fragment a
molecular ion, and the resulting fragments are recorded by their mass-to-charge ratios (m/z) and
relative intensities. A mass spectrum is therefore represented as a set of peaks, each defined by an
m/z value and an intensity. Recovering molecular structure from these peaks is central to identifying
compounds from biological and environmental samples (Bushuiev et al., 2024; 2026). Forward
mass spectrum simulators (Young et al., 2024; Murphy et al., 2023; Goldman et al., 2024; Wang
et al., 2025b) predict mass spectra (ˆy) from molecular structures (x). Recent approaches combining
explicit fragmentation modeling with geometric deep learning have improved prediction accuracy
and generalization (Young et al., 2025; Wang et al., 2025a; 2026).
No aug. 1K
10K
100K
1M
10M
0.25
0.30
0.35
0.40
0.45
0.50
No aug. 1K
10K
100K
1M
10M
0
4
8
12
16
MassSpecGym
Augmentation pairs (log scale)
ECFP prediction
de novo generation
Figure 2: Query-conditioned synthetic data (SOUR) offers stronger, mono-
tonic improvements in spectrum-to-fingerprint model performance (MIST),
while randomly selected synthetic data provides only modest gains with
unstable scaling trends. The modified MISTSOUR encoders plotted here
augment the MIST No-aug. encoder.
For
the
inverse
problem of de novo
generation, dominant
strategies
utilize
encoder-decoder
architectures via an in-
termediate molecular
fingerprint
represen-
tation
learned
from
a mass spectrum and
subsequent generation
of molecular structures
conditioned on that
fingerprint (Dührkop
et
al.,
2015;
Litsa
et al., 2023; Bohde
et al., 2025; Neo et al., 2025; Han et al., 2025; Bohde et al., 2026; Qin et al., 2026; Zhao et al.,
2026). This decomposition enables large-scale decoder pretraining on molecule-only libraries since
molecular fingerprints can be computed deterministically from structures; recent generative decoders
have been pretrained on up to one billion molecules (Bohde et al., 2026). The spectrum-to-fingerprint
encoder remains a key bottleneck in overall performance (Liu et al., 2026).
To relieve this bottleneck caused by limited experimental annotations, forward simulators, although
imperfect, can provide highly useful synthetic data for encoder training. In particular, when we
prioritize learning from the examples that are most relevant to unlabeled target queries at test time,
encoder performance improves substantially relative to random augmentation schemes (Figure 2,
SOUR Phase 1 and Phase 1+2). However, using synthetic data for the encoder requires that the
downstream decoder also adapt to upstream prediction errors in order to bridge the gap between
deterministic Morgan fingerprint inputs introduced in pretraining and imperfect fingerprint predictions
at test time. Beyond preparing the decoder for noisy fingerprint inputs in one-shot generation (Stravs
et al., 2022), we can further use forward simulation to provide the decoder with feedback during
2

<!-- page 3 -->

Under review as a conference paper at ICLR 2027
training. Specifically, we teach the decoder structural revision by comparing candidates’ simulated
spectra with the observed spectrum, to guide iterative refinement at test time.
We incorporate these strategies into SOUR, Synthetic Observation-guided Updates and Refinement,
a framework that scales synthetic supervision via train- and test-time guidance leveraging unlabeled
test queries. On the encoder side, at test time, we adapt MIST (Goldman et al., 2023) to an unlabeled
query y by fine-tuning on the most spectrally similar synthetic data (x, ˆy) retrieved from a simulated
corpus of predicted spectra for the ∼100M PubChem library (Kim et al., 2025), then using the
encoder’s improved fingerprint predictions to select structurally similar synthetic data for a second
round of encoder adaptation.
On the decoder side, at train time, we start with a pretrained fingerprint-to-structure decoder, then
mid-train the model on 100M unlabeled structures with perturbed fingerprints matching calibrated
encoder error rates. We further post-train it on synthetic refinement trajectories where matched and
unmatched peaks between simulated neighbor spectra and observed spectra provide fragment-level
feedback to revise candidates and improve spectral consistency. At test time, the decoder iteratively
refines generated candidates ˆx using this feedback between its candidates’ simulated spectra and
the query y. We use the recently developed spectral simulator, GLACIER (Wang et al., 2026), to
generate all synthetic data for this framework.
Our contributions are summarized as follows: (1) A framework for train- and test-time synthetic-
data scaling in inverse design problems. We introduce SOUR, which combines train- and test-
time guidance to adapt model components constrained by limited experimental data and refine
downstream generation, scaling far more effectively than random synthetic augmentation. (2) A
progressive synthetic augmentation scheme following test-time queries for spectral encoders.
Our two-phase strategy progressively expands query-relevant supervision through spectral-side
retrieval and fingerprint-side pseudo-labeling. Spectral-side augmentation transfers across encoder
architectures, and the adapted fingerprint predictions consistently improve downstream molecular
decoders. (3) An autoregressive decoder trained to accommodate prediction errors and refine
molecular structures. We extend large-scale molecular pretraining with synthetic supervision that
teaches the decoder to handle imperfect encoder predictions, and revise candidate structures with
forward-model-guided virtual refinement trajectories. At test time, forward-simulator feedback guides
successive refinements of candidates. (4) State-of-the-art MS/MS de novo structure elucidation
accuracy at competitive inference cost. SOUR achieves state-of-the-art accuracy in both candidate
retrieval and de novo generation. The amortized overall inference cost of SOUR-full, including
test-time synthetic-data generation and encoder training, is comparable to or lower than that of
previous models such as FRIGID (Bohde et al., 2026) and MS-GPT (Zhao et al., 2026).
2
RELATED WORK
Synthetic data for scientific inverse design problems. Synthetic data have become an important
source of supervision for scientific inverse problems, including protein inverse folding (Hsu et al.,
2022), medical imaging (Unberath et al., 2018), and molecular structure elucidation. Their utility de-
pends not only on simulator fidelity but also on how synthetic examples are selected and incorporated
into learning; poorly curated or naively mixed synthetic data can degrade performance (Gerstgrasser
et al., 2024; Shi et al., 2025). Recent work has therefore explored more selective synthetic supervision,
such as confidence-aware training in protein generation (Daras et al., 2025). In spectroscopy-based
small-molecule elucidation, physics-based simulators and learned forward models have been used
to generate synthetic MS/MS, NMR, and other spectroscopic measurements for training inverse
models (Alberts et al., 2024). These approaches, however, predominantly generate synthetic examples
independently of the specific test query. In contrast, we use the target spectrum to guide synthetic-data
selection, which we find critical for scaling synthetic supervision in mass-spectrometry-based de
novo structure elucidation.
Test-time adaptation and feedback-guided correction. Test-time adaptation updates model pa-
rameters using information available for a specific query (Sun et al., 2020), with supervision from
high-quality, query-relevant, or uncertainty-reducing examples (Hardt & Sun, 2023; Hübotter et al.,
2025). Separately, test-time scaling allocates additional inference compute to feedback and revision
without necessarily updating model weights (Snell et al., 2025), through iterative feedback (Madaan
et al., 2023) or learned multi-turn correction (Kumar et al., 2025). In small-molecule elucidation,
3

<!-- page 4 -->

Under review as a conference paper at ICLR 2027
Mismetti et al. (2025) adapt a spectrum-to-SMILES model using neighboring spectra from a fixed
training set. Forward-model feedback has also been used to retain candidates with high simulated
spectral consistency (Manjrekar et al., 2026) or selectively correct inconsistent substructures (Bohde
et al., 2026). FRIGID is closest to our test-time reasoning approach, but uses synthetic spectra only
as inference-time feedback without model updates. In contrast, we use query-specific synthetic data
as supervision for test-time training, extending synthetic data scaling from training to test time.
De novo generation in MS/MS-based structure elucidation. Since Stravs et al. (2022) introduced
the spectrum–fingerprint–molecule paradigm, subsequent work has largely followed this thread.
DiffMS (Bohde et al., 2025) demonstrated non-zero de novo accuracy on MassSpecGym, overcoming
earlier pessimistic conclusions (Le et al., 2020), while recent models (Bohde et al., 2026; Han
et al., 2025; Zhao et al., 2026) leverage pretraining on up to one billion structure–fingerprint pairs.
Consequently, the spectrum-to-fingerprint encoder (Dührkop et al., 2015; Goldman et al., 2023;
Kalia et al., 2025) has emerged as a primary bottleneck, with imperfect retrieval performance
limiting downstream generation (Liu et al., 2026). Motivated by the long-standing success of spectral
networking in MS/MS (van der Hooft et al., 2016), retrieval-based augmentation has improved
forward spectrum prediction (Shahneh et al., 2024; Wang et al., 2025b). However, exploiting query-
relevant molecular neighborhoods for de novo elucidation, particularly in conjunction with learned
forward oracles, remains comparatively underexplored.
query spectrum
Adapt to
spectral neighborhood
2
1
1
2
3
[BOS]C1CcccC2
Scalable pretraining on 
ﬁngerprint-molecule pairs 
Midtraining on noisy
encoder ﬁngerprints
[BOS]C1O=CccC..
Iterative correction with fragment-based feedback
SOUR decoder
Only train new (fragment, 
score) attention layers
OH
[BOS]C1CcccC2
SOUR decoder
Adapt to      ’s
neighborhood
SOUR decoder
O
O
Sim.
Exp.
GLACIER
GLACIER-based fragment
consistency scores
encoder
encoder
encoder
Figure 3:
SOUR overview.
Left:
Encoder learns from
the query’s synthetic spec-
tral neighborhood, followed
by fingerprint-side neighbor-
hood adaptation. Right: De-
coder pretraining is only con-
ditioned on ground-truth fin-
gerprints and chemical for-
mulae; mid-training learns to
adapt to encoder prediction im-
perfections; post-training al-
lows for GLACIER-guided it-
erative structural revision.
3
SCALING SYNTHETIC SUPERVISION FOR SPECTRAL ENCODING
We posit that selecting synthetic data points that are close to the test inputs can relieve the experimental
data bottleneck more so than randomly selected synthetic data. We generate a large synthetic library
of predicted spectra, using all small molecule structures from PubChem, then select synthetic spectra
that most resemble the test spectra in order to improve the spectrum-to-fingerprint encoder. In a
second stage, predicted fingerprints for the test spectra are used to retrieve additional structurally-
related synthetic data. Throughout this process, test queries’ ground truth fingerprints or structures
are never used to score retrieval candidates, identify the best representatives, compute training losses,
or serve any purpose other than final performance evaluation.
Let Dreal = {(yj, z(xj))}j contain labeled training spectra (to distinguish from synthetic data
selections), and let Q = {(yi, Fi, ai, ui)}n
i=1 be a set of unlabeled queries. Each query comprises a
spectrum yi with known molecular formula Fi, adduct ai, and acquisition conditions ui (e.g., collision
energy, instrument type). For molecule x, we can deterministically compute its radius-2 Morgan
fingerprint z(x) ∈{0, 1}d, with d = 4096 (Rogers & Hahn, 2010); we write z when the molecule
is clear from context. We adopt GLACIER (Wang et al., 2026) as a spectral simulator, denoted as
ˆy = G(x; a, u), which first performs bond-breaking predictions then predicts the intensities of each
fragment predicted. While our strategy supports any choice of spectral encoder Eθ, we demonstrate
the majority of our experiments on MIST (Goldman et al., 2023), which produces a d-dimensional
fingerprint ˆz = Eθ(y) ∈[0, 1]d, reflecting a set of per-bit predicted probabilities. These continuous
fingerprint vectors are rounded to 0 or 1 based on a validation-set calibrated threshold, so that a
discrete set of on-bits can be passed on to the choice of molecular decoder. We denote the starting
encoder weights before any SOUR-based augmentation as E0
θ; the weights following the two phases
of encoder adaptation are denoted by E1
θ and E2
θ.
4

<!-- page 5 -->

Under review as a conference paper at ICLR 2027
3.1
PHASE 1: SPECTRAL-SIDE SYNTHETIC AUGMENTATION
To assemble the first set of molecule-spectrum pairs DPhase 1 to train Phase 1, we first include all
labeled training molecule-spectrum pairs Dreal, as well as Knbr greedily selected fingerprint neighbors
of each labeled training molecule Dnbr defined as
Dnbr =
⋃︂
(yj,zj)∈Dreal
{︁
(G(x; aj, u), z(x)) : x ∈TopKnbr
x∈P
T
(︁
z(x), zj
)︁
, u ∈Ωj
}︁
,
(1)
where P is the PubChem library, T is the Tanimoto similarity, and Ωj is a set of acquisition
settings that keeps the instrument of the anchor spectrum but varies the collision energy over
{10, 20, 30, 40, 50} eV; Knbr is set per dataset so that Dnbr contains about one million distinct struc-
tures (Knbr = 70 for MassSpecGym and 291 for the smaller NPLIB1 training set) (Appendix A.2).
For each query yi, we retrieve Kqry library structures within δ of its neutral precursor mass mi whose
simulated spectra, under the query’s acquisition conditions, best match the query spectrum:
R(yi) =
TopKqry
x∈P, |m(x)−mi|≤δ
sspec
(︁
yi, G(x; ai, ui)
)︁
,
(2)
where sspec is the cosine similarity between spectra binned at a resolution of 0.1 m/z. A spectrum
is predicted for each retrieved structure with the query’s adduct and instrument, sweeping over the
aforementioned range of collision energies specified by Ωi:
Dqry, spec(Q) =
n
⋃︂
i=1
{︁
(G(x; ai, u), z(x)) : x ∈R(yi), u ∈Ωi
}︁
.
(3)
These query-relevant neighbors contribute the bulk of DPhase 1, defined as Dreal ∪Dnbr ∪Dqry, spec.
Finally, to improve the augmentation quality, we randomly drop peaks and perturb peak intensities,
denoted ˜y ∼A(y). To update the base encoder E0
θ(y), we minimize
LPhase 1(θ; Q) = E(y,z)∼DPhase 1 E˜y∼A(y)
[︁
ℓfp, Phase 1(Eθ(˜y), z)
]︁
.
(4)
This Phase 1 fingerprint loss ℓfp, Phase 1 combines cosine and soft Tanimoto distances (Appendix B.1).
Training with this loss produces an updated encoder E1
θ(y).
3.2
PHASE 2: FINGERPRINT-SIDE SYNTHETIC AUGMENTATION
After Phase 1 training, the updated encoder’s predictions are far closer to the true fingerprints of the
queries. This enables retrieving other library molecules whose fingerprints resemble these predictions,
which would otherwise be less informative with the weaker base encoder. Within the same mass
window as Eq. 2, we therefore use the predicted fingerprint for each query spectrum, E1
θ(yi), to
retrieve additional unlabeled molecules on the basis of fingerprint similarity:
F(yi) =
TopK
x∈P, |m(x)−mi|≤δ
T
(︁
E1
θ(yi), z(x)
)︁
,
(5)
using the soft (unrounded) Tanimoto similarity T, then fuse this ranking with the spectral rankings
R(yi) calculated by Eq. 2 by equal reciprocal-rank fusion (RRF): rri(x) =
1
κ+rspec,i(x) +
1
κ+rfp,i(x),
where rspec,i and rfp,i are the ranks of x in R(yi) and F(yi), a term is zero if x is absent from that
list, and κ is the standard RRF constant (Cormack et al., 2009). From these leading fused candidates,
we identify a fingerprint medoid of the top Kmed fused candidates xi,1, . . . , xi,Kmed (ordered by
rri), with a small bonus η for higher fused rank: z⋆
i = z(xi,k⋆), where k⋆= arg maxk
[︁
(Kmed −
1)−1 ∑︁
k′̸=k T(z(xi,k), z(xi,k′)) + η/k
]︁
. We then pseudo-label each experimental query with this
fingerprint medoid, Dqry, fp(Q) = {(yi, z⋆
i )}n
i=1. Performance is not sensitive to the exact rank-fusion
or medoid settings, which remain fixed across datasets without per-benchmark tuning (Appendix B).
We obtain the second-phase encoder E2
θ by minimizing the following objective over these pairs as
well as the original labeled training corpus:
LPhase 2(θ; Q) = E(yi,z⋆
i )∈Dqry, fp(Q)E˜y∼A(yi)[ℓfp, Phase 2(Eθ(˜y), z⋆
i )]
+ λreal E(y,z)∈DrealE˜y∼A(y)[ℓfp, Phase 2(Eθ(˜y), z)],
(6)
with all spectra also being perturbed as ˜y ∼A(y) for further augmentation. ℓfp, Phase 2 represents the
simpler fingerprint loss used for this phase, which only utilizes soft Tanimoto distance (Appendix B.1):
ℓfp, Phase 2(Eθ(y), z) = 1 −T(Eθ(y), z).
5

<!-- page 6 -->

Under review as a conference paper at ICLR 2027
3.3
ENCODER ARCHITECTURES AND TEST-TIME DEMONSTRATIONS
While our strategy admits any spectral encoder, we use MIST (Goldman et al., 2023) as our main
spectral encoder due to its empirical scalability and denote its augmented version by MISTSOUR.
We also demonstrate our same query-conditioned adaptation strategy to augment several other
spectral encoders, including MVP (Chen & Hassoun, 2026) and FLARE (Chen et al., 2026) using
their respective representations and training objectives; we denote these variants by MVPSOUR and
FLARESOUR. Appendix B.5 describes the inputs and prediction targets, as well as detailed training
implementations for these architectures.
Data augmentation is most convenient when using all query spectra simultaneously to train one shared
encoder that is aligned with the overall test set. This augmentation can alternatively be performed
on a per-sample basis, |Q| = 1, to yield one encoder per query spectrum. In this setting, we use a
shared pretrained base encoder and fine-tune separate encoder models for each query spectrum, with
no parameter transfer between queries. We denote this setting by MISTSOUR (single-query). Table 1
reflects that both settings yield comparable performance. We therefore report all major results on the
pooled-query adapted encoders as this incurs less total computational cost. Appendix B specifies the
initialization, data mixtures, and update budgets.
4
SCALING SYNTHETIC SUPERVISION FOR MOLECULAR GENERATION
Following recent work on scaling fingerprint-to-structure decoder pretraining (Bohde et al., 2026;
Zhao et al., 2026), we first pretrain an autoregressive decoder on large molecule-only collections with
structure-derived formulae and fingerprints. This pretraining step does not expose the decoders to
any synthetic data, which makes them sensitive to errors provided by the upstream encoders adapted
on the imperfect synthetic data. Therefore, we additionally train the decoder on data mimicking the
distribution of imperfect fingerprints that the encoder generates from experimental training spectra;
this enables more robust decoding of experimental or synthetic inputs. We finally post-train the
decoder on virtual refinement trajectories, using forward simulation to turn discrepancies between
simulated and observed spectra into supervision for structural correction. All three stages of decoder
training exclude exact matches to test structures to prevent data leakage.
4.1
DECODER PRETRAINING ON UNLABELED MOLECULAR STRUCTURES
We derive the formula and fingerprint directly from each training molecule, allowing pretraining
to use molecule-only collections without paired experimental spectra. We represent each molecule
as a SAFE sequence x = (x1, . . . , xL), including its end token (Noutahi et al., 2024). The SOUR
decoder Dϕ is a transformer decoder with the input constructed to accept conditioning formula and
active fingerprint bit tokens, trained with
Lpre(ϕ) = −Ex∼Dmol
[︄L
∑︂
ℓ=1
log Dϕ(xℓ| F(x), z(x), x<ℓ)
]︄
.
(7)
We supervise only the molecular sequence and end token, masking the conditioning prefix in
the loss. In our experiments, we define Dmol to be the SAFE-GPT dataset, totaling 1.1 billion
molecules (Noutahi et al., 2024) excluding all test structures (Appendix A.2).
4.2
DECODER MID-TRAINING ON IMPERFECT FINGERPRINTS
While decoder pretraining uses ground-truth structural fingerprints, {z(x)}, we expect the encoder to
produce imperfect fingerprints that omit active bits or include inactive ones. These imperfect finger-
print predictions create a misalignment between train-time and inference-time decoder conditioning.
We therefore align the decoder input to match the expected error rates of the SOUR-augmented
encoder’s predicted fingerprints in the molecular corpus, as estimated from encoder predictions on
labeled, non-synthetic spectra (Dreal). For each bit j and rounding threshold setting τr across R = 20
evenly spaced values in [0.07, 0.24], let αrj and βrj denote the calibrated probabilities of retaining an
active bit and activating an inactive bit, respectively, as calculated from {E2
θ(y), z(x) : x, y ∈Dreal}.
We estimate these rates on training spectra and calibrate them on validation spectra. We retain the
exact fingerprint with probability ρ. Otherwise, we uniformly sample r once per molecule and perturb
6

<!-- page 7 -->

Under review as a conference paper at ICLR 2027
its bits independently. The resulting perturbation distribution is
Π(˜z | z) = ρ 1{˜z = z} + 1 −ρ
R
R
∑︂
r=1
d
∏︂
j=1
Bern(˜zj; zjαrj + (1 −zj)βrj) ,
(8)
where Bern(·; p) is the Bernoulli probability mass function, defined per-bit to incorporate separate
perturbation probabilities for αrj and βrj. Keeping the molecular target unchanged, mid-training
minimizes
Lmid(ϕ) = −Ex∼Dmid E˜z∼Π(·|z(x))
[︄L
∑︂
ℓ=1
log Dϕ(xℓ| F(x), ˜z, x<ℓ)
]︄
.
(9)
We apply this corrective mid-training procedure, defining Dmid as 100 million molecules (excluding
test structures) uniformly downsampled from the SAFE-GPT dataset. Appendix C details the full
calibration procedure and training settings.
4.3
DECODER POST-TRAINING ON REFINEMENT TRAJECTORIES
To further account for mistakes the decoder might make in generating candidate structures, we sample
virtual refinement trajectories as supervised correction steps. For a labeled training pair (y, x) with
adduct a and conditions u, we retrieve a plausible but incorrect alternative x′ from the fingerprint
neighborhood of x. We match the peaks of its simulated spectrum G(x′; a, u) to y and score each
atom of x′ by the intensities of matched minus unmatched simulated fragments (as provided from
GLACIER) containing it. The feedback e(y, x′) tokenizes the lowest- and highest-scoring positions
as edit and keep cues, together with unexplained observed peaks (Appendix C.2). Conditioned on
the formula F, predicted fingerprint ˆz = Eθ(y), candidate x′, and feedback e(y, x′), the decoder
predicts the corrected structure x:
Lcorr(ψ) = −E(y,x,x′) log Dϕ,ψ(x | F, ˆz, x′, e(y, x′)) .
(10)
To accommodate these new inputs, we introduce two appended transformer blocks and feedback-
token embeddings, denoted by trainable correction parameters ψ, to the decoder architecture while
freezing all other mid-trained weights. We implement an auxiliary loss that increases likelihood for
accurate correction cues over cues constructed to be faulty, such that model training is encouraged to
directly discriminate genuinely helpful feedback from misleading ones. Appendix C.2 details the
synthetic data and objective.
4.4
ITERATIVE CORRECTION AT TEST TIME
Given the known molecular formula and encoder’s fingerprint prediction ˆz, the decoder generates
an initial pool of K = 50 candidates via beam search. We simulate up to the top eight candidates
with GLACIER, compare their spectra with the observed query, and use the resulting feedback to
generate revisions. We also simulate the revised candidates, then rank them together with the original
pool using a linear combination of normalized beam rank, spectral entropy distance dspec(y, G(x))
(normalized Jensen–Shannon divergence), fingerprint Tanimoto distance 1 −T(ˆz, z(x)), and a scalar
offset brev1{x is revised} (0 on MassSpecGym, −0.05 on NPLIB1). Further rounds use the same
observed spectrum to compute feedback for the current candidates. Decoder parameters remain fixed
throughout. Details of generation and the ranking calculations are given in Appendix C.3.
5
EXPERIMENTS
5.1
BENCHMARKS AND EVALUATION SETUP
Following prior work, we evaluate on MassSpecGym and NPLIB1 and focus on the setting where
molecular formula is provided (Bushuiev et al., 2024; Goldman et al., 2023). We evaluate (a) encoder
improvements, by measuring Tanimoto similarity of predictions and candidate retrieval; as well as
(b) decoder improvements via de novo evaluation, including exact structure recovery and generated
structures’ fingerprint similarity. To demonstrate our encoder augmentation strategy, we focus on
three different comparisons: (1) MISTSOUR versus MIST without synthetic data augmentation or
with randomized-structure augmentation; (2) MISTSOUR adaptation considering all query spectra
7

<!-- page 8 -->

Under review as a conference paper at ICLR 2027
simultaneously versus independent single-query adaptation; and (3) additional evaluations of the
encoder-based spectrum-side augmentation strategy with other encoders, namely MVP and FLARE.
In all settings, GLACIER is only trained on the provided labeled training datapoints; and all simulated
(structure, spectrum) pairs or unlabeled structures used during training exclude test structures. Further
details on data splits, exclusions, and metric definitions are provided in Appendix A.
To demonstrate the strength of our error- and feedback-adapted decoder over other previous decoders,
we consider a fourth evaluation setting where we fix the choice of encoder model to measure the
benefit of our decoder (Table 3). To address previously identified errors (Liu et al., 2026) in MIST’s
latest checkpoint for two recent MIST-dependent models, FRIGID and MS-GPT, we reimplement both
using two separate MIST encoders first augmented with query-independent structure pairs, utilizing 4
million structures for MassSpecGym and 2 million structures for NPLIB1. For shorthand, we refer to
these base models jointly as MIST 4M/2M-aug. (details in Appendix A.4). This reimplementation
does not change the relative ranking on benchmarks and was confirmed by the original authors.
5.2
IMPROVEMENTS TO SPECTRAL ENCODING EVALUATED THROUGH FINGERPRINT
SIMILARITY AND RETRIEVAL PERFORMANCE
SOUR augmentation efficiently improves core fingerprint reconstruction objective. We first
report the improvements of the SOUR synthetic data adaptation strategy on the spectral encoders
tested. First, we evaluate the MIST fingerprint reconstruction accuracy, as measured by Tanimoto
Table 1: Fingerprint Tanimoto similarity measures of en-
coders; † indicates experiments run with a representative
subset of 1,000 queries; all other experiments utilize full
test sets (NPLIB1: n = 819, MassSpecGym: n = 17,556).
We denote MISTSOUR as the MIST No-aug. encoder with
SOUR-based augmentation.
Mean Tanimoto Similarity
Encoder
NPLIB1
MassSpecGym
1. MIST No-aug.
0.468
0.264
+ SOUR (single-query)
0.495 (+5.58%)
0.352 (+34.15%)†
+ SOUR (bulk-query)
(MISTSOUR)
0.606 (+29.49%)
0.527 (+99.62%)
2. MIST 4M/2M-aug.
0.533
0.433
+ SOUR (single-query)
0.563 (+5.64%)
0.535 (+23.88%)†
similarity. We observe our two-stage,
query-driven alignment of the en-
coder model, MISTSOUR, drastically
improves the prediction objective of
fingerprint reconstruction, rising to
0.527 and 0.606 Tanimoto similarity
on MassSpecGym and NPLIB1, re-
spectively, reflecting improvements of
29.49% and 99.62% over MIST No-
aug. (and 13.70% and 21.71% over
MIST 4M/2M-aug.; Table 1).
Adaptation to a single query main-
tains performance.
Starting from
MIST
4M/2M-aug.,
single-query
adaptation
reaches
comparable
fingerprint Tanimoto similarities of
0.563 on NPLIB1 and 0.535 on a
representative subset of the MassSpecGym test set, improving over the paired baselines by 5.64%
and 23.88% (Table 1). The MIST No-aug. comparisons also show gains from a weaker initialization.
While a single query might offer more custom retrieval evidence than a wide range of spectra,
shared adaptation can pool information across related measurements and amortize total training cost.
Switching one option for another trades off little performance.
Table 2: Formula-known retrieval on MassSpecGym. Hit rates are percentages; MCES@1 is the
mean top-candidate MCES distance. Parentheses give 99.9% BCa intervals with 20,000 resamples.
Baseline results are from Liu et al. (2026). See Appendix B.5 for details.
Encoder / setting
Hit rate@1 ↑
Hit rate@5 ↑
Hit rate@20 ↑
MCES@1 ↓
DeepSets
4.42 (3.92–4.97)
14.46 (13.58–15.36)
30.76 (29.67–31.93)
15.04 (14.89–15.19)
Fingerprint FFN
5.09 (4.57–5.66)
14.69 (13.83–15.56)
31.97 (30.86–33.10)
14.94 (14.79–15.09)
DeepSets + Fourier
6.56 (5.95–7.16)
16.46 (15.58–17.35)
33.46 (32.39–34.59)
14.14 (13.98–14.31)
MVP (Chen & Hassoun, 2026)
13.96 (13.10–14.82)
36.88 (35.71–38.02)
68.12 (67.00–69.26)
10.36 (10.19–10.53)
MVPSOUR
19.16 (18.22–20.15)
43.19 (42.00–44.37)
72.04 (70.92–73.16)
9.57 (9.39–9.74)
FLARE (Chen et al., 2026)
22.66 (21.63–23.74)
50.00 (48.78–51.22)
75.15 (74.10–76.22)
9.00 (8.82–9.18)
FLARESOUR
23.74 (22.70–24.85)
49.82 (48.57–51.11)
77.23 (76.23–78.26)
8.57 (8.38–8.76)
MIST No-aug.
12.16 (11.35–12.99)
22.00 (20.98–23.02)
40.08 (38.86–41.28)
12.45 (12.29–12.62)
MIST 4M-aug.
40.87 (39.63–42.07)
59.27 (58.07–60.47)
73.43 (72.30–74.46)
7.18 (7.00–7.37)
MISTSOUR
43.04 (41.86–44.32)
64.09 (62.92–65.27)
77.74 (76.72–78.72)
5.83 (5.65–6.00)
8

<!-- page 9 -->

Under review as a conference paper at ICLR 2027
SOUR-augmentation boosts encoder capabilities of candidate retrieval. Measuring the utility
of this improvement toward candidate retrieval, we observe that MISTSOUR achieves state-of-the-art
retrieval on MassSpecGym, improving hit rates by 5-8% over the next best model and reducing
Top-1 MCES to below 6 graph edits on average (Table 2). We also demonstrate the spectrum-side
alignment benefits other spectral encoders, improving Top-1 retrieval in all cases. While the relative
improvement is most pronounced for MVP at 37%, FLARE demonstrates less drastic benefits. Finally,
as a separate control, we apply the real-neighbor tuning strategy of Mismetti et al. (2025) to MIST,
which produces almost negligible fingerprint changes compared to SOUR (Appendix D.4).
5.3
IMPROVEMENTS TO THE FULL ENCODER-DECODER MODEL EVALUATED THROUGH de novo
STRUCTURE ELUCIDATION
On the de novo structural elucidation challenge, we show a combination of SOUR-based encoder and
decoder pairings to fully demonstrate how our synthetic data-based approach enables complementary
improvements on exact match accuracy and structural similarity.
Table 3: De novo structure elucidation with known molecular formulae. Acc@k is exact recovery
(%); Tani@k is average 2048-bit ECFP4 Tanimoto similarity. Bold and underlined entries indicate the
best and second-best values. Entries marked with † are quoted from existing publications, the others
are re-evaluated. SOUR-base uses one-shot generation; SOUR-full incorporates GLACIER-guided
correction. Appendix A.4 specifies candidate ranking and generation budgets.
NPLIB1
MassSpecGym
Model
Acc@1 Tani@1 Acc@10 Tani@10
Acc@1 Tani@1 Acc@10 Tani@10
Spec2Mol† (Litsa et al., 2023)
0.00
0.12
0.00
0.16
0.00
0.12
0.00
0.16
MIST + Neuraldecipher† (Le et al., 2020)
2.32
0.35
6.11
0.43
0.00
0.14
0.00
0.16
MIST + MSNovelist† (Stravs et al., 2022)
5.40
0.34
11.04
0.44
0.00
0.06
0.00
0.15
MADGEN† (Wang et al., 2025c)
2.10
0.22
2.39
0.27
1.31
0.20
1.54
0.26
MS-BART† (Han et al., 2025)
7.45
0.44
10.99
0.51
1.26
0.23
1.28
0.28
MSAnchor† (Qin et al., 2026)
8.51
0.38
16.90
0.49
2.68
0.32
4.67
0.41
DiffMS† (Bohde et al., 2025)
8.34
0.35
15.44
0.47
2.30
0.28
4.25
0.39
Models using the MIST encoder, with the base 2M (NPLIB1) or 4M (MassSpecGym) augmentation
FRIGID-base (Bohde et al., 2026)
12.94
0.50
18.93
0.56
8.21
0.37
9.82
0.42
MS-GPT (Zhao et al., 2026)
11.72
0.41
17.09
0.44
9.73
0.35
11.75
0.38
SOUR-base
14.77
0.53
27.11
0.59
10.87
0.42
14.56
0.45
SOUR-full
18.32
0.53
28.57
0.59
11.67
0.40
14.94
0.43
Models using the MISTSOUR encoder, with the full query-spectrum-aware synthetic supervision
FRIGID-base (Bohde et al., 2026)
20.17
0.56
27.65
0.63
12.14
0.45
14.79
0.50
FRIGID (Bohde et al., 2026)
20.51
0.58
34.31
0.65
12.82
0.45
17.48
0.49
MS-GPT (Zhao et al., 2026)
20.27
0.52
27.35
0.56
15.16
0.46
19.51
0.49
SOUR-base
23.20
0.61
37.36
0.67
17.09
0.52
24.06
0.56
SOUR-full
27.35
0.61
40.42
0.67
17.98
0.50
24.70
0.54
Decoder-side improvements. First, utilizing a pre-SOUR-augmented encoder, we highlight that
our scalable autoregressive decoder, SOUR-base (-base indicates no test-time correction), improves
upon previous state-of-the-art decoders introduced in FRIGID and MS-GPT, increasing Acc@10 to
27.11% on NPLIB1 and 14.56% on MassSpecGym. These values represent a roughly 50% relative
improvement over FRIGID on both benchmarks, and 59% relative improvement over MS-GPT on
NPLIB1. We further highlight the addition of test-time fragment-based correction to our novel
decoder, denoted as SOUR-full; we observe it improves Acc@1 most noticeably, rising to 18.32 from
14.77 on NPLIB1 and to 11.67 from 10.87 on MassSpecGym. The Acc@10 and Tanimoto similarity
metrics stay more steady, suggesting this iterative correction helps to resolve close yet inaccurate
structure proposals.
Encoder-side improvements. Second, we next focus on demonstrating the effect of encoder-side
improvements in MISTSOUR across multiple choices of molecular decoders, including FRIGID,
MS-GPT, and our new molecular decoder (Table 3). Replacing MIST 4M/2M-aug. with MISTSOUR
improves FRIGID-base’s Top-1 exact match (Acc@1) by 55% on NPLIB1 and 47% on MassSpecGym.
We observe similar gains for MS-GPT in terms of structural similarity and Acc@10 improvement.
9

<!-- page 10 -->

Under review as a conference paper at ICLR 2027
Coupling this work’s decoder, SOUR-base, to MISTSOUR also improves one-shot Acc@1 to 23.20%
and 17.09% on the two datasets. When we permit one round of test-time feedback and subsequent
self-correction, SOUR-full achieves state-of-the-art exact-match accuracies among the evaluated
methods: 27.35%/40.42% at Acc@1/Acc@10 on NPLIB1 and 17.98%/24.70% on MassSpecGym.
Compared to previously introduced decoder choices paired with MISTSOUR, SOUR-full’s Acc@1
gains over the strongest alternatives are 6.84 points over FRIGID on NPLIB1 and 2.82 points over
MS-GPT on MassSpecGym (33.3% and 18.6% relative). Altogether, these results demonstrate how
multiple state-of-the-art molecular decoders improve in de novo accuracy from the SOUR-based
alignment of the encoder.
Decoder perturbation and fragment-based feedback conditioning. We evaluate the mid-training
decoder error preparation in a controlled NPLIB1 comparison and identify it substantially improves
generation of the true structure in the Top-10 candidates from 27.72% to 37.36% on NPLIB1
and from 18.44% to 24.06% on MassSpecGym (35% and 30% relative improvements; Table 10).
With the final MISTSOUR encoders, one feedback-aware correction round raises Acc@1/10 from
23.20%/37.36% to 27.35%/40.42% on NPLIB1 and from 17.09%/24.06% to 17.98%/24.70% on
MassSpecGym. A second round does not provide meaningful improvement (Appendix D), indicating
sharply diminishing returns from this approach to self-correction.
Top-1 accuracy (%)
Inference cost (seconds / spectrum)
0.1
1
10
0
5
10
15
20
25
30
MSNovelist
MS-BART
DiffMS
MADGEN
FRIGID
MS-GPT
SOUR
(MISTSOUR)
SOUR
(MIST        )
2M-aug.
 NPLIB1
0.1
1
10
0
5
10
15
20
MSNovelist
MS-BART
MADGEN
FRIGID
MS-GPT
SOUR
(MIST        )
DiffMS
4M-aug.
 MassSpecGym
SOUR
(MISTSOUR)
Figure 4: Top-1 structure recovery versus inference cost on NPLIB1 and
MassSpecGym. Curves vary the test-time generation and correction budgets.
The two SOUR decoder curves use MIST 4M/2M-aug. (▲) and MISTSOUR
(♦) as their encoders. The leftmost point of each SOUR curve represents
SOUR-base performance; subsequent points represent SOUR-full perfor-
mance. MS-GPT and FRIGID use MIST 4M/2M-aug. in their encoders (▲).
All other decoders represented use their originally packaged encoders (•).
Computational cost.
As shown in Figure 4,
SOUR
establishes
a new Pareto front
(toward top left) in
the performance–cost
trade-off while scaling
more efficiently than
prior
models.
In
comparing
SOUR-
full
with
other
de
novo
elucidators,
we break down the
compute
costs
of
steps (synthetic data
generation,
training,
and
inference-based
correction) in Table 12.
We observe that even
when MISTSOUR adds more test-time synthetic-data generation and training cost compared to
previous models, by amortizing to a per-test-sample basis, it still achieves similar overall inference
cost, outperforming diffusion-based models like FRIGID and DiffMS.
6
DISCUSSION AND CONCLUSION
SOUR establishes a novel, query-conditioned synthetic scaling strategy to guide the usage of relevant
synthetic data as demonstrated in the context of MS/MS-based structure elucidation. Our query-
conditioned augmentation strategy improves spectral encoding across multiple encoder architectures,
and, when coupled with existing fingerprint-to-structure decoders, improves de novo elucidation
accuracy. We further introduce a scalable autoregressive decoder that learns to adapt to imperfect
predicted fingerprints and iteratively refine candidates through forward-model feedback. We demon-
strate improvements to state-of-the-art elucidation accuracy for both retrieval and de novo settings at
reduced inference cost. We acknowledge that these data augmentation approaches benefit from the
use of unlabeled structures similar to test structures; we emphasize, however, that test structures are
fully excluded and that the information used for prediction is realistic information to have accessible
at inference time in de novo elucidation settings, i.e., the unknown query spectrum only. Looking
forward, we anticipate methods to build upon SOUR by further considering simulator uncertainty
and to source libraries of hypothetical structures from generative models rather than a fixed library
such as PubChem. We expect SOUR to readily apply to other scientific inverse problems where
forward models are performant, such as generative protein design (inverse of protein folding) and
property-conditioned molecular design (inverse of molecular property prediction).
10

<!-- page 11 -->

Under review as a conference paper at ICLR 2027
AI USE STATEMENT
AI-assisted tools were used for language editing, implementation review, and evaluation scripting.
REPRODUCIBILITY STATEMENT
Appendix A describes the data and evaluation protocols. Appendices B and C specify encoder and
decoder training. Appendix D reports supplementary results and computational costs. The entire
codebase can be found at https://anonymous.4open.science/r/MSReasoner-0B86.

[References removed.]

A
DATA AND EVALUATION
A.1
BENCHMARKS AND METRICS
We use the supplied molecular formula and the official splits of MassSpecGym and NPLIB1.
MassSpecGym contains 194,119 training, 19,429 validation, and 17,556 test spectra; NPLIB1
contains 9,181, 401, and 819, respectively. Results are averaged over spectra, so molecules with
repeated measurements retain their benchmark weighting. Our de novo evaluations keep the full test
denominator and count unavailable predictions as failures.
Encoder Tanimoto compares the thresholded binary fingerprint prediction with the target fingerprint
using 4096-bit radius-2 Morgan fingerprints (d = 4096 in Section 3). For formula-based retrieval,
Hit rate@k measures exact connectivity recovery within the top k candidates, and MCES@1 is the
maximum common edge subgraph distance to the top-ranked candidate. For de novo generation,
Acc@k measures exact recovery within the top k candidates and Tani@k reports the maximum
2048-bit radius-2 Morgan (ECFP4) Tanimoto similarity among the top k candidates, averaged over
queries following standard benchmark conventions (Bushuiev et al., 2024; Bohde et al., 2025). Exact
recovery in all evaluations is defined by planar molecular connectivity via the first 14 InChIKey
characters, without requiring stereochemical recovery. Empty candidate lists receive zero accuracy
and similarity.
Retrieval confidence intervals follow the MassSpecGym 99.9% BCa bootstrap protocol: 20,000
resamples and seed 20260505. Each resampled unit is a test spectrum. These intervals describe
test-spectrum variability for a fixed model; they do not capture variation across training runs or
account for dependence between measurements of the same molecule. MCES uses threshold 15, the
stronger bound, and a 600-second solver limit. The threshold is an algorithm setting, not a cap on
reported distances.
A.2
MOLECULAR COLLECTIONS AND SYNTHETIC SPECTRA
We distinguish query-independent augmentation, which samples molecules without consulting test
spectra, from the two synthetic sources used by SOUR: fingerprint neighbors of labeled train-
ing molecules (Dnbr) and candidates retrieved for the observed queries (Dqry, spec(Q)). The query-
independent baselines use the official refined four-million-molecule MassSpecGym collection and
two million PubChem molecules for NPLIB1. Consistent with Section 5, we denote these encoders
by MIST 4M-aug. and MIST 2M-aug., or MIST 4M/2M-aug. jointly. These counts refer to distinct
source molecules prior to multi-condition simulation and multi-epoch training.
Query-conditioned retrieval searches the PubChem library P of approximately 104 million structures
after removing all MassSpecGym and NPLIB1 validation and test structures (matched by 14-character
InChIKey connectivity) in advance, guaranteeing that every synthetic corpus is free of held-out
exact matches. Candidates are filtered within a neutral precursor mass window δ of ±0.01 Da
for MassSpecGym and ±0.1 Da for NPLIB1, then ranked by spectral cosine similarity sspec on
max-normalized, 0.1-Da binned spectra (with precursor peaks removed) under the query’s adduct
ai and instrument ui (Eq. 2). For Phase 1, we retain up to Kqry = 64 candidates per MassSpecGym
query and Kqry = 2048 per NPLIB1 query in R(yi) and simulate each across collision energies
Ωi = {10, 20, 30, 40, 50} eV (Eq. 3). The narrower mass window and smaller per-query cap on
MassSpecGym versus the wider window and larger cap on NPLIB1 are chosen to compensate
for the > 21× difference in query-set size (n = 17,556 vs. n = 819) and sparser high-mass
natural-product coverage in PubChem, bringing Dqry, spec(Q) to a comparable multi-million scale
on both benchmarks without incurring prohibitive simulation cost on MassSpecGym; validation
checks confirm that encoder performance is insensitive to moderate changes in δ and Kqry once
pool coverage reaches this regime. Deduplicating shared molecule–adduct–instrument–energy tuples
across queries and excluding simulator-incompatible structures yields the exact realized counts of
2,538,635 synthetic spectra (462,115 molecules) for MassSpecGym and 7,654,065 synthetic spectra
(1,457,761 molecules) for NPLIB1. For Phase 2, constructing one medoid pseudo-label per supported
query spectrum produces Dqry, fp(Q) with 17,556 pairs for MassSpecGym and 803 pairs for NPLIB1
(16 of the 819 NPLIB1 queries have no simulator-compatible candidate within ±0.1 Da during
pseudo-label construction, though all 819 queries remain in test evaluation).
16

<!-- page 17 -->

Under review as a conference paper at ICLR 2027
Training-neighbor augmentation (Dnbr, Eq. 1) retrieves PubChem structures by Tanimoto similarity
T(z(x), zj) to labeled training molecules. Because the two training splits differ substantially in size
(194,119 vs. 9,181 spectra), we sweep neighbors one rank at a time up to Knbr = 70 on MassSpecGym
and Knbr = 291 on NPLIB1 and deduplicate across anchors so that both datasets gather approximately
one million unique neighbor structures (1,004,194 and 975,467 molecules after held-out connectivity
exclusion). For MassSpecGym, we uniformly retain 2,461,365 simulated neighbor spectra as Dnbr
specifically to complement the 2,538,635 query-conditioned spectra, rounding the combined Phase 1
synthetic pool (Dqry, spec∪Dnbr) to an exact 5,000,000 spectra with an approximately balanced split. For
NPLIB1, simulating the 975,467 neighbor structures across the five collision energies of their anchor
spectra and deduplicating repeated molecule–condition tuples yields 5,551,565 spectra (13,205,630
Phase 1 synthetic spectra in total alongside Dqry, spec). Similarly, for the query-independent baselines
MIST 4M-aug. and MIST 2M-aug., simulating each compatible structure under 20 canonical settings
(two adducts, [M + H]+ and [M + Na]+; two instruments, Orbitrap and QTOF; and five collision
energies) produces 78,450,460 spectra from the 3,922,523 model-compatible structures in the refined-
4M MassSpecGym collection and 40,000,000 spectra from 2,000,000 compatible PubChem molecules
for NPLIB1. Thus, all non-round corpus totals arise deterministically from mass-window candidate
availability, cross-query condition deduplication, compatibility filtering, or complementing the pool
to a target round budget.
For decoder pretraining (Section 4.1), we construct Dmol by pooling all entries across the
train, validation, and test splits of the SAFE-GPT dataset (datamol-io/safe-gpt
v2) (Noutahi et al., 2024), which aggregates ZINC20 and UniChem compounds into approximately
1.17 billion unique molecules (∼933M train, ∼117M validation, and ∼117M test, re-
ferred to in aggregate as ∼1.1 billion molecules in Noutahi et al. (2024) and Section 4.1). Because
SAFE-GPT’s upstream splits partition unlabeled structures solely for unconditional language-model
perplexity evaluation and carry no mass-spectrometry annotations, combining all three splits intro-
duces no benchmark leakage: prior to both pretraining and mid-training (Dmid, a 100M-molecule
uniform subsample), we strictly exclude every molecule matching any MassSpecGym or NPLIB1
validation or test structure by 14-character InChIKey connectivity, and discard invalid conversions or
sequences exceeding the 512-token context limit. Post-training correction targets come from labeled
training structures; their candidate neighbors are described in Appendix C.2.
A.3
FORWARD SIMULATOR
GLACIER (ˆy = G(x; a, u) in Section 3) predicts fragments and intensities from a molecular graph x,
conditioned on molecular formula, adduct a, and acquisition conditions u (instrument and collision
energy) (Wang et al., 2026). We train one simulator on each benchmark’s labeled training split and
keep it fixed during encoder adaptation and decoder training. Each model uses hidden width 256, five
graph-encoding layers, four fragment-decoder layers, and three layers in each intensity module. The
fragment decoder has 200 slots and permits up to six broken bonds per fragment. Fragment atom
assignments supply the structural evidence used in correction.
Training combines cosine spectral loss with MAGMa fragment supervision weighted by 0.1. AdamW
uses learning rate 4 × 10−4, zero weight decay, and per-device batch size 32. Annotated fragments
supply intensity training during the first 2,500 updates; their contribution then decays by 0.9 every
2,500 updates. The learning rate warms up over 2,000 updates and decays by 0.9 every 5,000
updates thereafter. Training runs for at most 200 epochs, with validation-loss checkpoint selection
and early-stopping patience five after epoch 20. NPLIB1 adds retrieval fine-tuning against formula-
matched and graph-mutated decoys, using learning rate 2.7×10−4 and an entropy-based ranking loss.
Architectural and optimization hyperparameters follow the standard GLACIER configuration (Wang
et al., 2026) validated on held-out validation spectra. Because the simulator remains an imperfect
predictor, agreement with its predicted fragments serves as structural guidance rather than a guarantee
of correctness.
A.4
BASELINE ENCODERS AND GENERATION PROTOCOLS
Our FRIGID and MS-GPT re-evaluations share the corrected MIST implementation described by
Liu et al. (2026), removing the inherited attention-mask error that made predictions depend on batch
padding. We evaluate each decoder with MIST 4M/2M-aug. and with MISTSOUR. Published reference
17

<!-- page 18 -->

Under review as a conference paper at ICLR 2027
results are identified separately in Table 3 and retain their original evaluation conventions. All de
novo similarity metrics use 2048-bit ECFP4 fingerprints.
MS-GPT draws 100 candidates per query and uses its posterior-based ranking and formula filter-
ing (Zhao et al., 2026), with its continuation checkpoint selected on validation spectra. FRIGID-base
reports the initial 128 proposals; FRIGID adds 24 ICEBERG-guided rounds, with up to 12 parents,
eight masked variants per parent, and masking probability 0.75 (Bohde et al., 2026). Encoder com-
parisons use the two FRIGID-base rows at the same generation budget, whereas comparisons with
full FRIGID evaluate the complete systems including their respective forward simulators.
SOUR-base and SOUR-full use the same dataset-specific molecular decoders across both encoder
settings. Binary fingerprint prefixes from MIST 4M-aug. and MIST 2M-aug. use validation-calibrated
thresholds of 0.176 and 0.201, respectively, and prefixes from MISTSOUR use 0.213. Because
decoder mid-training explicitly perturbs fingerprints across R = 20 thresholds spanning [0.07, 0.24]
(Section 4.2), downstream generation accuracy is insensitive to small shifts around these validation-
selected thresholds. Generation budgets and candidate ranking are detailed in Appendix C.3.
B
SPECTRAL ENCODER TRAINING
B.1
REPRESENTATION AND OBJECTIVE
MIST represents a spectrum y with up to ten fragment-formula peaks and a precursor token (Goldman
et al., 2023). Across both benchmarks, we use a unified 72.3M-parameter architecture with hidden
width 1024, four peak-attention layers, four pairwise formula-difference refinement layers (retaining
pairwise differences only when all nonzero element-count differences share the same sign), 16
attention heads, and dropout 0.1, without the optional instrument embedding or MAGMa head.
Intermediate fingerprint readouts have widths d′ ∈{256, 512, 1024, 2048}, followed by the final
d = 4096-bit output ˆz = Eθ(y) ∈[0, 1]d. Thresholding ˆzbin
j
= 1{ˆzj ≥τ} is applied only
at evaluation or decoder-conditioning time, whereas training operates directly on the continuous
probabilities ˆz.
Writing C(ˆz, z) for cosine similarity and T(ˆz, z) = ∑︁d
j=1 ˆzjzj/ max{∑︁d
j=1(ˆzj +zj −ˆzjzj), 10−8}
for soft (unrounded) Tanimoto similarity, the Phase 1 spectrum-side objective (Section 3.1) is
ℓfp, Phase 1(Eθ(y), z) = 1 −C(Eθ(y), z) + 0.1
[︁
1 −T(Eθ(y), z)
]︁
+ 0.4
∑︂
d′∈{256,512,1024,2048}
[︁
1 −C(Eθ,[d′](y), z[d′])
]︁
.
(11)
Here, Eθ,[d′](y) ∈[0, 1]d′ denotes MIST’s coarse-to-fine intermediate fingerprint readout at width d′
(produced from the pooled spectrum representation via progressive gated sigmoid layers spanning
256 to d = 4096), z[d′] folds the binary target fingerprint z ∈{0, 1}d to width d′ via a bitwise OR
over indices sharing the same remainder modulo d′, and intermediate losses are summed. This is the
same loss as is used to train the base MIST encoder. The Phase 2 fingerprint loss (Section 3.2) uses
only the soft Tanimoto distance, ℓfp, Phase 2(Eθ(y), z) = 1 −T(Eθ(y), z), evaluated against structural
pseudo-labels z⋆
i on Dqry, fp(Q) and ground-truth fingerprints on Dreal (Eq. 6).
For stochastic spectral augmentation ˜y ∼A(y), base training and Phase 1 perturb each spectrum
with probability 0.5 by independently dropping fragment peaks with probability 0.1 and multiplying
intensities by log-normal noise (log standard deviation 0.2), renormalizing intensities while retaining
the precursor token. Phase 2 instead drops each fragment peak with probability 0.7 on every view
without intensity noise while holding the fingerprint target fixed, encouraging consistent predictions
across partial fragment subsets of each observed query. Objective term weights and augmentation
rates were selected on validation spectra, and performance is insensitive to moderate variations around
these values.
B.2
SHARED ENCODER
The query-independent baselines (MIST 4M/2M-aug.) train from random initialization with the
settings in Table 4; the step counts (478,850 and 244,150) and warmup horizons (9,577 and 4,883)
correspond to 50 epochs and 1 epoch, respectively, over the synthetic pools at a global synthetic batch
18

<!-- page 19 -->

Under review as a conference paper at ICLR 2027
size of 4 × 2048 = 8,192, paired with ∼3.5% and ∼10% real training rehearsal. Validation spectra
select the best EMA checkpoint and fingerprint binarization threshold. For MISTSOUR, Phase 1
(E0
θ →E1
θ) likewise starts from random initialization and samples jointly from Dqry, spec(Q), Dnbr,
and Dreal using the recipe in Table 5.
Table 4: MIST 4M/2M-aug. training with query-independent synthetic augmentation. Batch sizes are
per device across four GPUs.
Setting
MassSpecGym
NPLIB1
Synthetic / real batch (per GPU)
2,048 / 75
2,048 / 225
Optimizer
Adam
AdamW
Peak learning rate
2 × 10−4
2 × 10−4
Weight decay
10−6
10−6
Training steps (50 synthetic epochs)
478,850
244,150
Warmup steps (1 synthetic epoch)
9,577
4,883
EMA decay
0.997497
0.999
Table 5: Shared MISTSOUR training settings. Each phase runs on one GPU with four gradient
accumulation steps. Phase 1 query (Dqry, spec) and training-neighbor (Dnbr) entries are synthetic
spectra; Phase 2 query entries (Dqry, fp) are experimental query spectra paired with fingerprint pseudo-
labels.
Setting
MassSpecGym
NPLIB1
Phase 1 query / train-neighbor / real microbatch
461 / 230 / 77
230 / 461 / 77
Phase 1 accumulation / effective batch
4 / 3,072
4 / 3,072
Phase 1 optimizer
AdamW
AdamW
Phase 1 steps
80,000
30,000
Phase 1 learning rate
3.75 × 10−4
3.75 × 10−4
Phase 1 weight decay
10−6
10−6
Phase 1 warmup / schedule horizon
250 / 120,000
250 / 120,000
Phase 1 EMA decay
0.9995
0.999
Phase 2 pseudo-query / real microbatch
245 / 5
24 / 1
Phase 2 accumulation / effective batch
4 / 1,000
4 / 100
Phase 2 optimizer
Adam
Adam
Phase 2 steps
Phase 2 learning rate
2 × 10−5
2 × 10−5
Phase 2 weight decay
10−7
10−7
Phase 2 warmup / schedule horizon
400 / 4,000
400 / 4,000
Phase 2 EMA decay
0.98061
0.98061
The microbatch integers in Table 5 discretize target mixing ratios into a microbatch of 768 (effective
batch 3,072): 60% query-conditioned synthetic, 30% training-neighbor synthetic (a 2:1 synthetic
split), and 10% real rehearsal on MassSpecGym (461 / 230 / 77), and 30%, 60% (a 1:2 synthetic
split), and 10% on NPLIB1 (230 / 461 / 77); these sampling-ratio hyperparameters are selected
on validation spectra and encoder performance is not sensitive to moderate variations around them.
Phase 2 similarly uses 98%:2% (245 / 5, effective batch 1,000) and 96%:4% (24 / 1, effective batch
100) sampling ratios, implementing the real-rehearsal weight λreal in Eq. 6. Phase 1 runs for 80,000
updates on MassSpecGym and 30,000 on NPLIB1; Phase 2 (E1
θ →E2
θ) initializes from the Phase 1
EMA weights, resets the optimizer and EMA (using an EMA decay of 0.98061 along the initial
segment of a 4,000-step cosine schedule), and returns the final EMA weights. Both phases clip
gradients at norm 5; Phase 1 uses bfloat16 and Phase 2 uses float32. Update horizons, learning rates,
and EMA decays were likewise selected via validation experiments, and downstream fingerprint
Tanimoto is not sensitive to moderate changes around these settings.
To construct Phase 2 pseudo-labels (Section 3.2), we retain up to 64 candidates in both the spec-
tral ranking R(yi) (Eq. 2) and the Phase 1 fingerprint ranking F(yi) (scored by soft Tanimoto
T(E1
θ(yi), z(x))), and fuse them via equal reciprocal-rank fusion rri(x) with the standard constant
κ = 60 (Cormack et al., 2009). From the top Kmed = min(10, |Ci|) fused candidates xi,1, . . . , xi,Kmed,
we instantiate the medoid rule of Section 3.2 with rank-tiebreak bonus η = 0.02:
k⋆= arg max
1≤k≤Kmed
⎡
⎣
1
max(Kmed −1, 1)
∑︂
k′̸=k
T
(︁
z(xi,k), z(xi,k′)
)︁
+ 0.02
k
⎤
⎦,
z⋆
i = z(xi,k⋆), (12)
19

<!-- page 20 -->

Under review as a conference paper at ICLR 2027
where max(Kmed −1, 1) guards against singleton candidate lists. The small η/k term breaks ties in
favor of higher fused ranks when structural centrality is comparable. Pseudo-labels are computed
once and held fixed throughout Phase 2; κ = 60, Kmed = 10, and η = 0.02 remain fixed across
both benchmarks without per-dataset tuning, and validation ablations confirm insensitivity to these
constants. Query ground-truth structures and target fingerprints never enter candidate ranking,
pseudo-label selection, or optimization.
For standalone encoder evaluation, we calibrate a single binarization threshold τ on validation spectra
by matching the total predicted active-bit count to the validation target count, yielding τ = 0.148
for MassSpecGym and τ = 0.179 for NPLIB1 (distinct from the decoder-prefix thresholds in
Appendix A.4).
B.3
SYNTHETIC-DATA SCALING STUDY
Figure 2 compares query-independent random augmentation with the two-phase SOUR augmentation
procedure on MassSpecGym, reporting standalone encoder fingerprint Tanimoto similarity (left)
and downstream one-shot de novo exact recovery (Acc@1) with the MassSpecGym SOUR-base
decoder (right). Figure 5 extends the encoder comparison by applying SOUR Phase 2 directly to
the random-augmentation checkpoints, and Appendix D.1.1 (Table 8) reports the numerical values
and phase-interaction analysis for all plotted series across both figures. All encoders use the same
corrected MIST architecture with 72,296,996 parameters and predict 4096-bit, radius-2 Morgan
fingerprints without chirality. Evaluation uses all 17,556 test spectra, representing 2,998 molecular
connectivities, and encoder evaluation reports binary fingerprint Tanimoto averaged over spectra. For
each evaluated checkpoint, a single prediction threshold is calibrated on the 19,429 validation spectra
by matching the total predicted active-bit count to the target count, then held fixed on the test set.
Synthetic-data budget.
The horizontal axis counts the total number of unique synthetic aug-
mentation pairs, comprising simulated spectrum–fingerprint records in Phase 1 (including both
query-conditioned and training-neighbor records for SOUR) and query–pseudo-label pairs in Phase 2.
Different acquisition conditions for the same molecule count as separate records. This count excludes
experimental training spectra and repeated minibatch presentations during optimization. We decouple
the two phases of encoder augmentation into Phase 1 alone (light pink) and Phase 1 and 2 com-
bined (dark pink). The displayed positive Phase 1 budgets are N ∈{1,000, 5,000, 10,000, 62,500,
250,000, 106, 5 × 106, 107} simulated records; series incorporating Phase 2 add the 17,556 unique
query–pseudo-label pairs in Dqry, fp(Q) and are therefore plotted at N + 17,556 pairs. Optimization
step budgets remain fixed across all pool sizes N (up to 30,000 updates in Phase 1, plus 500 updates
in Phase 2), separating synthetic data volume and selection from total training compute. The no-
augmentation point represents zero synthetic records and is placed separately from the logarithmic
positive-count axis.
Random augmentation.
We construct nested random subsets from a PubChem atlas containing
104,300,613 molecules. Before sampling, we exclude the union of MassSpecGym and NPLIB1
validation and test connectivities, identified by the first 14 InChIKey characters, together with failed
records and structures incompatible with the model’s atom-count or formula representation limits.
Molecules are ordered by a deterministic randomized hash with seed 20260921. Each selected
molecule contributes 20 spectra generated by the MassSpecGym GLACIER model: two adducts,
[M + H]+ and [M + Na]+; two instrument settings, Orbitrap and QTOF; and five collision energies,
10, 20, 30, 40, and 50 eV. Subsets are sampled at the molecule level and retain all 20 simulated
spectra per selected molecule (N/20 molecules at budget N), so the largest displayed random budget
contains 500,000 molecules and ten million spectrum–fingerprint pairs. This control samples from
the filtered full PubChem atlas rather than the refined four-million-molecule collection used by MIST
4M-aug. elsewhere in the paper.
SOUR-selected augmentation.
For each scaling setting, we construct query-conditioned (Dqry, spec)
and training-neighbor (Dnbr) subsets using different query and training-neighbor budgets, following
the procedures in Appendix A.2. The query-conditioned source retrieves molecular candidates for
the observed test spectra. Candidates within the precursor-mass window are ranked by spectral
cosine similarity under the query’s adduct and instrument conditions. The training-neighbor source
retrieves molecular structures by fingerprint Tanimoto similarity to labeled training molecules. The
20

<!-- page 21 -->

Under review as a conference paper at ICLR 2027
query and training-neighbor budgets control the amount of data contributed by these two sources at
each scale. Selected structures are paired with their molecular fingerprints and spectra simulated
under the corresponding acquisition conditions, including collision energies of 10, 20, 30, 40, and
50 eV. Repeated molecule–adduct–instrument–energy tuples are deduplicated when assembling the
synthetic records. The resulting query-conditioned and training-neighbor records together form the
Phase 1 synthetic dataset for that setting, whose size is measured by the total number of unique
spectrum–fingerprint pairs. Varying the two source budgets therefore yields synthetic subsets of
different sizes. Training batch proportions remain fixed across scaling settings.
Phase 1 training.
Both augmented conditions train from random initialization for 30,000 optimizer
updates with seed 20260920. Each update accumulates four microbatches (effective batch size 3,072).
A random-augmentation microbatch contains 691 synthetic records and 77 experimental training
records; a SOUR microbatch contains 461 query-conditioned synthetic records, 230 training-neighbor
synthetic records, and the same 77 experimental records, matching Table 5. Both conditions use
ℓfp, Phase 1 in Eq. 11, AdamW with peak learning rate 3.75 × 10−4 and weight decay 10−6, 250
warmup updates, a cosine schedule with a 120,000-update horizon, gradient clipping at norm 5,
bfloat16 precision, and EMA decay 0.9995. Input augmentation A(y) is applied with probability
0.5, independently dropping fragment peaks with probability 0.1 and adding log-normal intensity
noise with log standard deviation 0.2. Validation is performed every 3,000 updates, and the EMA
checkpoint with the highest validation mean Tanimoto is selected. These scaling runs therefore use a
shorter Phase 1 budget than the 80,000-update MassSpecGym encoder used for the main benchmark
results.
Phase 2 adaptation.
Each Phase 2 run (SOUR Phase 1+2, as well as the Random + SOUR Phase 2
control in Figure 5) applies 500 updates of the shared Phase 2 procedure, initialized from that
budget’s validation-selected Phase 1 EMA checkpoint E1
θ. Pseudo-labels are constructed once from
the complete observed test spectra via equal reciprocal-rank fusion (κ = 60) between spectral
retrieval R(yi) and E1
θ fingerprint retrieval F(yi), followed by the Kmed = 10 fingerprint medoid
with rank bonus η = 0.02 (Eq. 12). All 17,556 test queries participate in this shared adaptation,
contributing 17,556 unique query–pseudo-label pairs to the horizontal-axis data budget (N + 17,556).
Each microbatch contains 245 query–pseudo-label pairs and five labeled experimental training pairs,
with four accumulation steps per update. We use seed 20260913, Adam with learning rate 2 × 10−5
and weight decay 10−7, 400 warmup updates, a 4,000-update cosine-schedule horizon, EMA decay
0.98061, and the Phase 2 soft Tanimoto loss ℓfp, Phase 2(Eθ(y), z) = 1 −T(Eθ(y), z). Every training
view independently drops each fragment peak with probability 0.7, retains the precursor token, and
uses no intensity noise. Evaluating the final EMA E2
θ after 500 updates corresponds to 490,000
minibatch query–pseudo-label presentations (≈28 passes over those 17,556 unique pairs, excluded
from the horizontal-axis pair count) at every synthetic-data budget. Ground-truth query target
fingerprints never enter candidate scoring, pseudo-label construction, or adaptation losses.
No-augmentation reference.
The MIST No-aug. reference value of 0.264 comes from a separately
trained real-only MIST model with the same architecture. It uses Adam with learning rate 5 × 10−5,
batch size 1,024, and no peak dropping or intensity jitter. Within each of three confirmation runs,
the checkpoint is selected by validation performance; the run with the median best validation score
supplies the reference model, selected at update 5,000. This point is therefore a separately selected
real-only reference rather than the zero-data endpoint of the augmented training schedule.
B.4
SINGLE-QUERY ADAPTATION
Single-query adaptation (|Q| = 1) starts each query independently from the shared MIST 4M-aug.
or MIST 2M-aug. base encoder E0
θ and discards all updated parameters and optimizer states after
predicting that query’s fingerprint. The recipe and update budgets in Table 6 remain fixed across
queries: microbatch counts discretize target source proportions into a batch size of 64 in Phase 1
(45 / 13 / 6 on MassSpecGym; 12 / 24 / 19 / 9 on NPLIB1) and 50 or 25 in Phase 2 (49 / 1 and
24 / 1), while pool limits reflect per-query simulation caps (320 = 64 × 5 collision energies on
MassSpecGym, or power-of-two retrieval caps on NPLIB1). Phase 1 uses AdamW with learning
rate 3.75 × 10−4, weight decay 10−6, EMA decay 0.99, and ℓfp, Phase 1 (Eq. 11). On NPLIB1, a
query-local training-neighbor pool (2,048 rows selected via κ = 60 RRF between spectral similarity
and E0
θ fingerprint similarity) is combined with a 100,000-row global neighbor sample.
21

<!-- page 22 -->

Under review as a conference paper at ICLR 2027
Denoting the base encoder by E0
θ and the query-specific Phase 1 EMA encoder by E1
θ, candidate
fingerprint ranking in F(yi) uses the blended prediction 0.25E0
θ(yi) + 0.75E1
θ(yi). After equal-RRF
fusion (κ = 60, up to 64 candidates per list), we select the local medoid z⋆
i from the top Kmed = 10
candidates with η = 0.02 via Eq. 12, and form the softened Phase 2 target
¯zi = (1 −γ)
[︁
0.25E0
θ(yi) + 0.75E1
θ(yi)
]︁
+ γz⋆
i .
(13)
Phase 2 initializes from E1
θ and minimizes the soft Tanimoto loss ℓfp, Phase 2(Eθ(˜yi), ¯zi) = 1 −
T(Eθ(˜yi), ¯zi) on augmented query views ˜yi ∼A(yi) alongside real-spectrum rehearsal from Dreal.
The resulting Phase 2 EMA encoder E2
θ is thresholded directly without a further blend (the calibrated
thresholds are numerically smaller than in bulk adaptation because short updates toward the soft target
¯zi produce more conservative marginal probabilities). All adaptation hyperparameters, blend weights,
and binarization thresholds were calibrated on held-out validation queries and exhibit low sensitivity
to moderate perturbations. If query-synthetic candidates are unavailable (16 NPLIB1 queries),
the unadapted E0
θ(yi) prediction is retained and the query remains in the evaluation denominator.
For adaptation from MIST 4M-aug., MassSpecGym evaluation uses a fixed 1,000-spectrum subset
Table 6: Single-query adaptation from MIST 4M/2M-aug. Pool sizes are maximum numbers of
spectral rows per query. Both phases update all encoder parameters.
Setting
MassSpecGym
NPLIB1
Query-synthetic pool / microbatch
320 / 45
8,192 / 12
Training-neighbor pool / microbatch
10,000 / 13
2,048 / 24 (retrieved)
Additional global-neighbor pool / microbatch
–
100,000 / 19
Real-training pool / microbatch
1,000 / 6
1,000 / 9
Phase 1 updates
Phase 1 warmup / schedule horizon
8 / 512
8 / 1,024
Hard-medoid weight γ
0.10
0.25
Phase 2 query / real microbatch
49 / 1
24 / 1
Phase 2 gradient accumulation
4
4
Phase 2 updates
16
96
Phase 2 optimizer
Adam
Adam
Phase 2 learning rate
10−4
2 × 10−5
Phase 2 weight decay
10−7
10−7
Phase 2 warmup / schedule horizon
4 / 4,000
4 / 4,000
Phase 2 EMA decay
0.98061
0.98061
Calibrated prediction threshold τ
0.0507
0.0104
matched to the full test set’s baseline-score distribution and molecular and spectral covariates,
constructed without consulting adapted outcomes; NPLIB1 evaluates all 819 test spectra. The paired
initialization/adaptation means are 0.4321/0.5353 on MassSpecGym and 0.5327/0.5627 on NPLIB1,
giving relative gains of 23.88% and 5.64% (Table 1). Standalone initialization rows in Table 1
report full-test means and therefore need not match the subset baseline identically; the MIST No-aug.
controls likewise use fixed evaluation cohorts. Because shared and single-query adaptation start from
different initializations and mixtures, their comparison characterizes two practical deployment modes
rather than isolating pooling alone.
B.5
TRANSFER TO MVP AND FLARE
To obtain MVPSOUR and FLARESOUR (Section 3.3, Table 2), we train MVP and FLARE with
Phase 1 spectrum-side synthetic pairs while retaining their native representations and contrastive
objectives (Chen & Hassoun, 2026; Chen et al., 2026). MVPSOUR uses 250,000 synthetic rows and
FLARESOUR uses 62,500 (selected on the MassSpecGym validation split, with retrieval accuracy
insensitive to nearby pool budgets), combining query-conditioned (Dqry, spec) and training-neighbor
(Dnbr) rows in the same 461:230 (2:1) ratio with validation and test connectivities excluded. Each
minibatch samples distinct structures and then one spectrum per structure, preventing replicate spectra
of the same molecule from acting as contrastive negatives. Neither model applies the MIST Phase 2
pseudo-label objective.
MVPSOUR jointly trains molecular-graph, molecular-fingerprint, individual-spectrum, and consensus-
spectrum views with all six pairwise contrastive losses, at temperature 0.05. Formula encoders use
22

<!-- page 23 -->

Under review as a conference paper at ICLR 2027
two transformer layers and 512-dimensional outputs. Training starts from random initialization and
uses 400,000 Adam updates, learning rate 7 × 10−5, zero weight decay, and batches of 48 real plus
16 synthetic structures. The reported consensus view pools spectra sharing a molecular identity in
the benchmark metadata; it requires known replicate groups. Retrieval uses cosine similarity to the
molecular-graph embedding and retains all 2,909,859 official query–candidate pairs, with ties broken
by candidate order.
FLARESOUR retains its bidirectional peak–atom alignment objective and released initialization,
inheriting FLARE’s published optimizer hyperparameters (Chen et al., 2026) without re-tuning:
120,000 Adam steps, batch size 512, learning rate 2.88134 × 10−6, weight decay 1.83762 × 10−5,
and a 691:77 (≈90%:10%) synthetic-to-real sampling ratio. Both encoders evaluate these fixed
endpoints and retain their backbone-specific evaluation conventions: FLARE uses up to 60 peaks,
20-ppm tolerance, relative-intensity threshold 0.001, and worst-rank tie handling over 2,823,799
individual-spectrum query–candidate pairs.
C
MOLECULAR DECODER TRAINING AND INFERENCE
C.1
PRETRAINING AND FINGERPRINT PERTURBATION
The molecular decoder Dϕ (Section 4) is a 208-million-parameter causal transformer with 16
layers, hidden width 1024, 16 attention heads, feed-forward width 4096, and context length 512. It
uses GELU activations, learned positional embeddings, pre-layer normalization, tied input/output
embeddings, and dropout 0.1. We extend the SAFE tokenizer with d = 4096 fingerprint-bit tokens
and three conditioning markers. Conditioning prefixes encode the molecular formula F(x) and
active fingerprint bits (z(x) in Eq. 7 or ˜z in Eq. 9); only the target SAFE sequence x = (x1, . . . , xL)
(including its end token) contributes to the negative log-likelihood loss.
Pretraining (Dmol) and mid-training (Dmid) use structure-derived formulae, fingerprints, and SAFE
sequences without experimental spectra as decoder inputs; labeled spectra are used solely to fit the
perturbation model Π(˜z | z) in Eq. 8. Specifically, across R = 20 evenly spaced rounding thresholds
τr ∈[0.07, 0.24], we estimate bitwise active-bit retention rates αrj and inactive-bit false-positive rates
βrj from continuous predictions ˆz = E2
θ(y) ∈[0, 1]d of the post-augmented encoder on Dreal and
held-out validation spectra Dval (excluding any structures present in Dreal). For each bit j ∈{1, . . . , d}
on Dreal, let N +
j
= ∑︁
(y,z)∈Dreal zj and N −
j
= |Dreal| −N +
j
denote the active and inactive bit
counts, and let c+
rj = ∑︁
(y,z)∈Dreal zj1{ˆzj ≥τr} and c−
rj = ∑︁
(y,z)∈Dreal(1 −zj)1{ˆzj ≥τr}
denote the corresponding retained active-bit and false-positive counts, with pooled training rates
¯αr = (∑︁d
j=1 c+
rj)/(∑︁d
j=1 N +
j ) and ¯βr = (∑︁d
j=1 c−
rj)/(∑︁d
j=1 N −
j ). Sparse per-bit counts are
smoothed toward these global rates with pseudocount strength ν selected from {1, 5, 20, 100},
˜αrj =
c+
rj + ν ¯αr
N +
j + ν ,
˜βrj =
c−
rj + ν ¯βr
N −
j + ν ,
(14)
where ν minimizes the class-balanced Bernoulli negative log-likelihood on Dval (the equal aver-
age of active-bit and inactive-bit negative log-likelihoods across all R thresholds). Because Dreal
participates in encoder rehearsal, uncalibrated training rates overestimate out-of-sample retention
(¯αr ∈[0.902, 0.909] on MassSpecGym and [0.942, 0.943] on NPLIB1) and underestimate false posi-
tives (¯βr ≤9.6 × 10−4). We therefore apply separate threshold-specific logit offsets ∆+
r , ∆−
r ∈R
preserving relative bit-level predictability while calibrating aggregate retention and false-positive
rates on Dval:
αrj = σ
(︁
logit(˜αrj) + ∆+
r
)︁
,
βrj = σ
(︂
logit(˜βrj) + ∆−
r
)︂
,
(15)
where σ(u) = (1+e−u)−1, logit(p) = log(p/(1−p)) (clipped to [10−6, 1−10−6]), and (∆+
r , ∆−
r )
are solved by bisection so that the validation-incidence-weighted means (∑︁d
j=1 w+
j αrj)/(∑︁d
j=1 w+
j )
and (∑︁d
j=1 w−
j βrj)/(∑︁d
j=1 w−
j ), with w+
j = ∑︁
(y,z)∈Dval zj and w−
j
= |Dval| −w+
j , match the
empirical validation aggregate rates αval
r
= (∑︁
(y,z)∈Dval
∑︁d
j=1 zj1{ˆzj ≥τr})/(∑︁d
j=1 w+
j ) and
βval
r
= (∑︁
(y,z)∈Dval
∑︁d
j=1(1 −zj)1{ˆzj ≥τr})/(∑︁d
j=1 w−
j ).
23

<!-- page 24 -->

Under review as a conference paper at ICLR 2027
Validation selection chooses ν = 1 on MassSpecGym (194,119 training spectra) and ν = 100 on
NPLIB1 (9,181 training spectra, where 576 bits have fewer than 10 positive training occurrences).
As τr increases from 0.07 to 0.24 on MassSpecGym, the fitted offsets shift from (∆+
1 , ∆−
1 ) =
(−3.01, +2.48) to (∆+
20, ∆−
20) = (−3.09, +2.84), yielding calibrated incidence-weighted retention
rates αval
r from 0.538 to 0.492 and false-positive rates βval
r
from 9.7 × 10−3 to 6.5 × 10−3 (retaining
34.2 to 31.3 of 63.7 mean active bits per validation molecule while adding 39.3 to 26.2 false-
positive bits across inactive positions); across all (r, j), individual bit rates span αrj ∈[3.8 ×
10−5, 0.998] (interquartile range [0.013, 0.271]) and βrj ∈[1.2 × 10−5, 0.686] (interquartile range
[1.4 × 10−4, 6.5 × 10−3]). On NPLIB1, the offsets shift from (−2.86, +3.32) to (−3.04, +3.90),
giving αval
r from 0.730 to 0.698 and βval
r
from 4.2 × 10−3 to 2.8 × 10−3 (retaining 32.0 to 30.6 of
43.8 mean active bits while adding 17.2 to 11.4 false-positive bits per molecule), with bitwise rates
spanning αrj ∈[0.085, 0.988] (interquartile range [0.287, 0.509]) and βrj ∈[3.9 × 10−5, 0.392]
(interquartile range [4.3 × 10−5, 3.0 × 10−3]).
During mid-training, we retain the exact fingerprint (˜z = z) with probability ρ = 0.2, and oth-
erwise draw r ∼Unif{1, . . . , R} once per molecule and sample each bit independently from
Bern(˜zj; zjαrj + (1 −zj)βrj) (Eq. 8), keeping the target structure x unchanged. Sampling r per
molecule captures variation in overall prediction quality across thresholds, although conditional bit
independence does not model higher-order inter-bit correlations. Validation checks confirm that
mid-training gains are insensitive to small variations in ρ, R, or the threshold interval [0.07, 0.24].
All decoder stages use AdamW (β1 = 0.9, β2 = 0.999, ϵ = 10−8), cosine learning-rate decay,
Table 7: SOUR decoder training settings. Mid-training runs share the pretrained Dϕ initialization and
use dataset-specific encoder error models Π(˜z | z). Post-training (Dϕ,ψ) starts from the corresponding
mid-trained decoder (MassSpecGym / NPLIB1 steps shown where they differ).
Setting
Pretraining
Mid-training
Post-training
Devices (GPUs)
6
4
4
Per-device batch
64
32
16
Gradient accumulation
5
10
2
Global batch
1,920
1,280
Optimizer steps
500,000
78,125
12,000 / 8,000
Peak learning rate
3 × 10−4
3 × 10−5
10−3
Warmup steps
50,000
2,000
600 / 400
Weight decay
0
0
0
Trainable layers
16
16
2 appended (ψ)
bfloat16 precision, and gradient clipping at norm 1. Pretraining processes 500,000 × 1,920 = 960
million molecular presentations streamed from the ∼1.17-billion-molecule Dmol corpus, and each
dataset-specific mid-training run processes 78,125 × 1,280 = 100 million presentations over Dmid.
Optimization budgets and learning rates in Table 7 were validated on held-out validation spectra, and
we evaluate the terminal checkpoints without test-set checkpoint selection.
C.2
LEARNING FROM SYNTHETIC CORRECTION PAIRS
Post-training (Section 4.3) pairs each labeled training spectrum (y, x) (with adduct a and conditions
u) with an incorrect molecular neighbor x′ and supervises recovery of x. To assemble synthetic
trajectory pools of comparable million-pair scale despite NPLIB1’s smaller training set, we retrieve up
to 64 fingerprint neighbors per MassSpecGym training reference and up to 176 per NPLIB1 reference,
exclude exact connectivity matches to x, and retain pairs with Tanimoto similarity T(z(x′), z(x)) ∈
[0.2, 0.98] (candidates need not share the target formula F). Simulating G(x′; a, u) and filtering
invalid conversions yields the exact realized pools of 1,648,746 MassSpecGym and 1,030,051 NPLIB1
correction examples. Each example supervises a single revision step; iterative refinement at test time
composes this learned operator.
To construct the feedback sequence e(y, x′), observed and simulated spectra (y and G(x′; a, u)) are
normalized to their maximum intensities; we retain up to 100 peaks above relative intensity 0.01,
exclude the precursor region, and match peaks one-to-one within 20 ppm. With matched simulated
fragments M, unmatched simulated fragments U, intensities Iq, and GLACIER fragment atom masks
Aq, each atom b of x′ receives consistency score vb = ∑︁
q∈M Iq1{b ∈Aq} −∑︁
q∈U Iq1{b ∈Aq},
24

<!-- page 25 -->

Under review as a conference paper at ICLR 2027
normalized by maxb′ |vb′|. Unmatched observed peaks contribute their assigned subformulae and
binned intensities. Tokenizing up to 16 lowest-scoring edit cues, 12 highest-scoring keep cues, and
12 unexplained observed peaks forms e(y, x′), from which Dϕ,ψ(x | F, ˆz, x′, e(y, x′)) (with encoder
prefix ˆz = Eθ(y)) autoregressively predicts the complete corrected SAFE sequence x without
ground-truth fingerprints or target-derived graph edits in the input.
Architecturally, post-training freezes all pretrained/mid-trained parameters ϕ and introduces trainable
parameters ψ comprising two appended transformer blocks (with output residual projections zero-
initialized so Dϕ,ψ initially acts as Dϕ) and 308 feedback-token embeddings. Alongside Lcorr(ψ)
in Eq. 10, we apply an auxiliary contrastive margin loss on half of each batch comparing the mean
token negative log-likelihood n+ under genuine feedback e(y, x′) against n−under a corrupted
control (reversing edit/keep cues and perturbing missing-peak tokens): Lpost(ψ) = Lcorr(ψ) +
0.25 E[softplus(0.2 + n+ −n−)]. The neighbor similarity bounds, cue budgets, and auxiliary loss
constants (0.25, margin 0.2) were chosen on validation spectra, held fixed across both benchmarks
without per-dataset tuning, and show low sensitivity in validation ablations. Decoder parameters
(ϕ, ψ) remain fixed at test time.
C.3
GENERATION AND CANDIDATE RANKING
SOUR-base uses deterministic beam search with 50 beams and at most 256 new tokens. Candidates
are parsed, canonicalized without stereochemistry, and deduplicated by connectivity. Formula-
matching candidates are preferred; if none match, valid candidates provide a fallback. SOUR-full
applies one correction round to up to eight parents in MassSpecGym and NPLIB1, with eight beams
per parent. Revised structures are simulated and merged with the parent pool.
We rank this deduplicated union in ascending order of
srank(x) =
a(x)
max(1, K −1) +wspecdspec
(︁
y, G(x)
)︁
+wfp
[︁
1−T(ˆz, z(x))
]︁
+brev1{x is revised}, (16)
where K = 50 is the initial beam budget, ˆz is the thresholded encoder fingerprint prefix, G(x) ≡
G(x; a, u) denotes the simulated spectrum under the query’s adduct and acquisition conditions, and
a(x) is the zero-based initial beam rank (or, for a revised candidate, its parent’s rank plus (rbeam+1)/5
for zero-based correction beam index rbeam). For precursor-removed binned spectra normalized to
unit total intensity, dspec(y, y′) = [2H((y +y′)/2)−H(y)−H(y′)]/ log 4 ∈[0, 1] is the normalized
Jensen–Shannon spectral distance with Shannon entropy H(y) = −∑︁
m ym log ym. The ranking
weights (wspec, wfp, brev) are selected on validation spectra as (0.2, 2.0, 0) for MassSpecGym and
(0.5, 0.5, −0.05) for NPLIB1 (reflecting stronger retrieval-tuned GLACIER spectral discrimination
on NPLIB1), and we retain at most K = 50 candidates. Validation sweeps indicate that de novo
recovery is insensitive to moderate changes in (wspec, wfp, brev) and parent/beam budgets, all of which
remain fixed during test evaluation. Because ranking and truncation operate over the merged pool,
additional rounds need not monotonically increase recovery.
D
SUPPLEMENTARY RESULTS AND COMPUTATION
D.1
ENCODER AUGMENTATION IMPROVEMENT
We examine encoder synthetic-data scaling along two dimensions: Section D.1.1 reports how
fingerprint reconstruction and one-shot de novo recovery scale with the synthetic data budget on
MassSpecGym (Figure 5 and Table 8), and Section D.1.2 stratifies compound-level encoder gains by
synthetic structural coverage across MassSpecGym and NPLIB1 (Figure 6).
D.1.1
SCALING RELATIONSHIP BETWEEN DATA BUDGET AND ENCODER IMPROVEMENT
Table 8 lists the numerical values for all MassSpecGym scaling curves in Figure 2 and Figure 5
(experimental protocol in Appendix B.3). Random augmentation remains below the unaugmented
MIST No-aug. reference (0.264 Tanimoto, 0.006% Acc@1) through N = 250,000 (0.262 Tanimoto),
peaks at N = 5 × 106 (0.328 Tanimoto, 1.077% Acc@1), and degrades at 107 (0.291 Tanimoto,
0.325% Acc@1). By contrast, query-conditioned SOUR Phase 1 already surpasses the 5 × 106
random-augmentation peak at N = 62,500 (0.345 Tanimoto, 3.321% Acc@1, using 80× fewer
synthetic spectra) and improves monotonically across the full range to 0.442 Tanimoto at 107.
25

<!-- page 26 -->

Under review as a conference paper at ICLR 2027
Adding the 17,556 Phase 2 medoid pseudo-label pairs (SOUR Phase 1+2) yields a consistent gain
of +0.055 to +0.078 Tanimoto across budgets (and +2.7 to +3.8 percentage points in SOUR-base
Top-1 accuracy), reaching 0.507 Tanimoto and 15.448% one-shot Acc@1 at N = 5 × 106 before
plateauing at 107 (0.505 Tanimoto, 15.379% Acc@1) as the query-conditioned and training-neighbor
pools are further expanded to 10 million pairs (Appendix B.3).
No aug.
1K
10K
100K
1M
10M
0.25
0.30
0.35
0.40
0.45
0.50
MassSpecGym
Augmentation pairs (log scale)
Random augmentation
Random + SOUR Phase 2
SOUR Phase 1
SOUR Phase 1+2
No augmentation
Figure 5: Applying SOUR Phase 2 to random-
augmentation encoders across synthetic budgets on
MassSpecGym. Random augmentation and SOUR
Phase 1 use N; Phase 2 series add the 17,556 pairs
in Dqry, fp(Q) (N + 17,556).
Figure 5 further isolates how Phase 2 interacts
with the preceding Phase 1 encoder. Applying
SOUR Phase 2 to random-augmentation check-
points improves Tanimoto similarity by +0.019
to +0.063 for N ≥5,000 (peaking at 0.374 at
N = 5×106), showing that adapting directly on
peak-dropped views of the observed query spec-
tra helps reduce simulator-to-experiment dis-
crepancy even after query-independent Phase 1
training. At the same time, Phase 2 remains
bounded by E1
θ, which both initializes opti-
mization and supplies the fingerprint predic-
tions E1
θ(yi) used to rank candidates in F(yi)
prior to reciprocal-rank fusion and medoid se-
lection: at N = 1,000, where random Phase 1
falls below the unaugmented reference (0.243
vs. 0.264), Phase 2 slightly decreases similarity
to 0.239, and when random Phase 1 degrades
from 5 × 106 to 107 (0.328 to 0.291), Random
+ SOUR Phase 2 drops from 0.374 to 0.310,
trailing SOUR Phase 1 alone at 250,000 pairs
(0.377). Query-conditioned Phase 1 provides cleaner structural neighborhoods across all budgets,
enabling reliable medoid pseudo-labels for Phase 2.
Table 8: Numerical values for the MassSpecGym synthetic-data scaling study in Figure 2 and Figure 5,
with all metrics reported to three decimal places. Random augmentation and SOUR Phase 1 use the
Phase-1 synthetic budget N on the horizontal axis, whereas series incorporating Phase 2 include the
17,556 query–pseudo-label pairs in Dqry, fp(Q) and use N + 17,556. For the unaugmented MIST
No-aug. reference (0 pairs), MIST Tanimoto similarity is 0.264 and SOUR-base Top-1 accuracy is
0.006% (1/17,556).
Synthetic Budget
MIST Tanimoto Similarity
SOUR-base Top-1 Accuracy (%)
Phase-1
pairs N
With Phase 2
(N + 17,556)
Random
aug.
Random +
SOUR Phase 2
SOUR
Phase 1
SOUR
Phase 1+2
Random
aug.
SOUR
Phase 1
SOUR
Phase 1+2
0 (No-aug.)
–
0.264
0.006
1,000
18,556
0.243
0.239
0.254
0.309
0.000
0.518
3.389
5,000
22,556
0.241
0.282
0.266
0.338
0.023
0.473
4.004
10,000
27,556
0.246
0.292
0.282
0.360
0.023
1.435
5.263
62,500
80,056
0.242
0.289
0.345
0.417
0.000
3.321
6.943
250,000
267,556
0.262
0.325
0.377
0.432
0.091
5.588
8.863
1,000,000
1,017,556
0.297
0.338
0.415
0.478
0.461
9.552
12.298
5,000,000
5,017,556
0.328
0.374
0.441
0.507
1.077
11.711
15.448
10,000,000
10,017,556
0.291
0.310
0.442
0.505
0.325
11.626
15.379
D.1.2
ENCODER IMPROVEMENT VERSUS SYNTHETIC STRUCTURAL COVERAGE
For each unique test compound (N = 2,997 on MassSpecGym; N = 714 on NPLIB1), we separately
count the number of distinct Phase 1 synthetic structures in the greedy training-neighbor pool Mnbr
(from Dnbr, top row) and the spectrum-retrieved query pool Mqry (from Dqry, spec, bottom row) that
have a ground-truth Tanimoto similarity of ≥0.50 to the target compound. Similarities were computed
using 4096-bit binary Morgan fingerprints with radius 2 and stereochemistry ignored (Figure 6). Test
compounds were grouped into bins containing 0, 1–9, 10–99, 100–999, or ≥1,000 similar structures.
26

<!-- page 27 -->

Under review as a conference paper at ICLR 2027
For a given query compound, molecules retrieved by another query compound still count toward the
binning.
0%
20%
40%
60%
share of test compounds
0%
20%
40%
60%
share of test compounds
0
1–9
10–99
100–999
≥1,000
0.0
0.2
0.4
0.6
0.8
encoder gain (Tanimoto)
SOUR - MIST, no aug.
n=1,313
n=897
n=549
n=233
n=5†
MassSpecGym (N=2,997)
greedy training neighbors (|Mnbr|=1,004,194)
0.159
0.188
0.262
0.321
0.427
0
1–9
10–99
100–999
≥1,000
n=27
n=79
n=175
n=348
n=85
NPLIB1 (N=714)
greedy training neighbors (|Mnbr|=961,051)
0.029
0.059
0.130
0.170
0.128
0
1–9
10–99
100–999
≥1,000
0.0
0.2
0.4
0.6
0.8
encoder gain (Tanimoto)
SOUR - MIST,
n=518
n=1,626
n=781
n=71
n=1†
spectrum-retrieved molecules (|Mqry|=461,617)
0.068
0.158
0.351
0.444
0.740
0
1–9
10–99
100–999
≥1,000
n=41
n=212
n=336
n=110
n=15
NPLIB1 (N=714)
0.082
0.113
0.160
0.143
0.092
count of synthetic structures with Tanimoto ≥ 0.5 to target
mean gain ± 95% CI (left axis)
compound distribution (right axis)
 no aug.
MassSpecGym (N=2,997)
spectrum-retrieved molecules (|Mqry|=1,456,088)
Figure 6: Stratification of encoder fingerprint Tanimoto gain (MISTSOUR minus MIST No-aug.) by
Phase 1 synthetic structural coverage on MassSpecGym (left) and NPLIB1 (right). Test compounds
are binned by the number of distinct synthetic structures with Morgan Tanimoto ≥0.50 to the target
in the training-neighbor pool Mnbr (top) and spectrum-retrieved pool Mqry (bottom). Points show
compound-weighted mean gains with 95% bootstrap confidence intervals (left axis); bars show
test-compound shares and counts (right axis; † marks bins with n < 10).
Within each bin, we report the mean improvement in encoder fingerprint Tanimoto for MISTSOUR
relative to MIST without augmentation. Paired score differences were first averaged across each
compound’s spectra, then averaged across compounds with equal weight. Dark-pink points and
numerical labels show these mean gains; error bars indicate 95% percentile confidence intervals
from 5,000 paired compound-bootstrap samples. Pale bars show the proportion of test compounds
in each bin, with sample counts annotated. Hollow markers (†) flag bins containing fewer than ten
compounds; bins with a single compound have no such interval to plot.
On MassSpecGym, where benchmark splits separate test from training structures by MCES dis-
tance, training-neighbor expansion (Mnbr) leaves 43.8% of test compounds (1,313/2,997) with zero
synthetic structures above 0.50 Tanimoto. Query-conditioned spectral retrieval (Mqry) reduces this
uncovered fraction to 17.3% (518/2,997) while using fewer than half as many distinct structures
(461,617 vs. 1,004,194). Mean encoder gain increases monotonically with local structural cover-
age under both pools, rising from +0.068 (0 query-retrieved neighbors) to +0.158 (1–9), +0.351
(10–99), and +0.444 (100–999), while compounds with zero training neighbors (n = 1,313) still
gain +0.159 on average through query-conditioned retrieval and Phase 2 adaptation. On NPLIB1,
where test compounds lie closer to the training distribution, both Mnbr (96.2% with ≥1 similar
structure) and Mqry (94.3%) cover nearly all test compounds; gains rise from +0.029 and +0.082 in
the zero-neighbor bins to +0.170 and +0.160 across 10–999 neighbors before moderating at ≥1,000
neighbors (+0.128 and +0.092), where MIST without augmentation already benefits from dense
experimental training coverage.
27

<!-- page 28 -->

Under review as a conference paper at ICLR 2027
D.1.3
END-TO-END STRUCTURE ELUCIDATION ACCURACY BINNED BY MAXIMUM
STRUCTURAL SIMILARITY TO SYNTHETIC NEIGHBORS AND DECODER PRETRAINING
SET
Table 9: Exact-match accuracy (%) of SOUR-base stratified by maximum structural similarity to the
eligible decoder-pretraining corpus and the pooled Phase 1 synthetic-source molecules. Similarity
is computed between ground-truth structures using 4096-bit ECFP4. Parentheses report unique
molecule counts as ndec/nsyn; memberships differ between the two reference-based stratifications.
Max. similarity (ndec/nsyn)
Decoder pretraining
P1 synthetic sources
Acc@1
Acc@10
Acc@1
Acc@10
MassSpecGym
< 0.5 (57/300)
1.0
1.0
0.2
0.8
[0.5, 0.7) (636/968)
5.7
9.2
3.9
5.8
[0.7, 0.9) (1,587/1,420)
7.0
13.8
14.4
20.7
≥0.9 (717/309)
31.6
40.0
36.5
50.1
NPLIB1
< 0.5 (8/6)
0.0
0.0
0.0
0.0
[0.5, 0.7) (99/82)
14.3
28.6
3.4
8.0
[0.7, 0.9) (352/332)
21.1
33.2
19.2
29.7
≥0.9 (255/294)
29.1
46.1
32.0
52.2
D.2
DECODER MID-TRAINING
Table 10 evaluates fingerprint-perturbation mid-training on NPLIB1 and MassSpecGym while holding
the final MISTSOUR encoders (E2
θ), validation-calibrated fingerprint threshold (0.213), target formulae,
beam-50 generation budget, and predicted-fingerprint ranking fixed. Comparing the pretrained
molecular decoder (Dϕ trained on Dmol only) against the intermediate (5,000 steps) and final (78,125
steps, used in SOUR-base) mid-training checkpoints under Π(˜z | z) isolates the benefit of adapting
Dϕ to imperfect encoder fingerprint predictions across both benchmarks.
Table 10: Controlled decoder mid-training comparison on NPLIB1 and MassSpecGym.
The
MISTSOUR encoders, fingerprint inputs, candidate ranking rule, and beam-50 generation budget
are held fixed across stages. Accuracy is in percent.
NPLIB1
MassSpecGym
Decoder stage
Acc@1 Tani@1 Acc@10 Tani@10
Acc@1 Tani@1 Acc@10 Tani@10
Molecular pretraining only
21.86
0.60
27.72
0.63
15.73
0.52
18.44
0.53
+ 5,000 mid-training steps
23.08
0.60
37.36
0.67
17.34
0.52
24.15
0.56
Final mid-training ckpt. (78,125 steps)
23.20
0.61
37.36
0.67
17.09
0.52
24.06
0.56
D.3
CORRECTION AND CANDIDATE SELECTION
Table 11 decomposes the performance gains from SOUR-base to SOUR-full across NPLIB1 and
MassSpecGym. Starting from the initial beam-50 candidates decoded by SOUR-base and ranked by
MISTSOUR fingerprint similarity, we separately evaluate applying the GLACIER spectral–fingerprint
hybrid reranker (Eq. 16) without structural revision and applying one round of feedback-guided re-
finement ranked solely by MISTSOUR fingerprint similarity without GLACIER reranking. Combining
one refinement round with hybrid reranking (SOUR-full) achieves the highest exact-match recovery
on both benchmarks while trading a modest amount of average Tanimoto similarity, whereas a second
refinement round brings negligible additional gain relative to its simulation and decoding cost.
D.4
ADAPTATION WITH EXPERIMENTAL NEIGHBORS
As a control, we apply the real-neighbor tuning strategy of Mismetti et al. (2025) to MIST. We
cluster normalized test fingerprint predictions into 500 groups and choose the spectrum nearest each
centroid. For each representative, the encoder retrieves 64 experimental training spectra by cosine
28

<!-- page 29 -->

Under review as a conference paper at ICLR 2027
Table 11: Ablation of candidate ranking and iterative refinement with the final MISTSOUR encoders.
Accuracy is in percent. Starting from SOUR-base (beam-50 decoding ranked by predicted fingerprint
similarity), “+ GLACIER hybrid ranking only” reranks the initial SOUR-base candidates with
Eq. 16 without generating revisions, whereas “+ one-round refinement only” performs one round of
GLACIER-guided revision (decoding eight beams for each of the top eight initial candidates) and
ranks the merged candidate set by MISTSOUR fingerprint similarity alone. SOUR-full combines one
round of refinement with hybrid reranking over the merged candidate set, and “+ second round” adds
a second refinement round.
NPLIB1
MassSpecGym
Setting
Acc@1
Tani@1
Acc@10
Tani@10
Acc@1
Tani@1
Acc@10
Tani@10
SOUR-base
23.20
0.61
37.36
0.67
17.09
0.52
24.06
0.56
+ GLACIER hybrid ranking only
25.64
0.61
38.10
0.68
16.75
0.52
24.15
0.56
+ one-round refinement only
25.15
0.60
39.19
0.66
17.77
0.50
24.48
0.54
SOUR-full (one round)
27.35
0.61
40.42
0.67
17.98
0.50
24.70
0.54
+ second round
27.35
0.61
40.54
0.67
17.98
0.50
24.82
0.54
Table 12: Estimated core computational cost per test spectrum on an NVIDIA RTX PRO 6000, in
seconds. SOUR-full includes inference, test-conditioned synthetic generation, and encoder training.
Appendix D.5 details the calculation and scope.
MSNovelist
MS-BART
MADGEN
DiffMS
(100 candidates)
FRIGID
(25 rounds)
MS-GPT
(100 candidates)
SOUR-full
Dataset
Inference
and correction
Synthetic
generation
Phase 1 and
Phase 2 training
Total
NPLIB1
0.031
0.98
3.77
32.58
162.40
0.67
2.99
5.52
5.60
14.11
MassSpecGym
0.036
0.53
7.25
55.59
232.68
0.94
3.61
0.097
0.70
4.41
similarity and takes one supervised update. Representations are refreshed every 50 updates. AdamW
uses learning rate 5 × 10−5 with decay 0.995 per update, zero weight decay, and the native MIST
fingerprint loss ℓfp, Phase 1 (Eq. 11). The run ends after 500 updates, with thresholds calibrated on
validation spectra.
Figure 7 shows the full-test trajectory on MassSpecGym. At the fixed 500-update endpoint, mean
fingerprint Tanimoto changes from 0.2643 to 0.2666 for MIST No-aug. and from 0.4331 to 0.4316
for MIST 4M-aug. Under this budget, retrieved experimental neighbors alone provide negligible
improvement over either initialization.
0
Optimizer updates
0.262
0.264
0.266
0.268
0.270
0.272
Fingerprint Tanimoto
no-aug. MIST
Adapted model
Initialization
0
Optimizer updates
0.426
0.428
0.430
0.432
0.434
0.436
Fingerprint Tanimoto
4M-aug. MIST
Adapted model
Initialization
Figure 7: Real-neighbor adaptation on MassSpecGym over a fixed 500-update budget. Each point
evaluates all 17,556 test spectra. Dashed lines mark the initialization; the panels have equal vertical
spans.
D.5
COMPUTATIONAL COST
Table 12 reports estimated core computational cost per test spectrum using an NVIDIA RTX PRO
6000 Blackwell Server Edition as the reference device. For SOUR-full, we include molecular
inference and correction, generation of test-conditioned synthetic spectra, and both phases of shared
encoder training. Let Ntest denote the number of test spectra, Nsyn the number of test-conditioned
29

<!-- page 30 -->

Under review as a conference paper at ICLR 2027
synthetic spectra, ¯tsyn the measured generation time per synthetic spectrum, and Ttrain the total encoder
optimization time. We calculate
Ctotal = Cinference + Nsyn¯tsyn
Ntest
+ Ttrain
Ntest
,
(17)
where Ntest = 819 for NPLIB1 and Ntest = 17,556 for MassSpecGym.
Inference and correction.
We retain the component timing convention of Figure 4: MSNovelist
and MS-BART use 100 beams, MADGEN uses 50 candidates, DiffMS uses 100 candidates, FRIGID
uses 128 candidates over 25 generation rounds, and MS-GPT uses 100 candidates (Figure 4 sweeps
MS-GPT from 100 to 1,500 candidates). For SOUR-full, beam search uses width 50, followed by
one correction round with up to eight parents and beam width eight per parent, giving 2.990 and
3.612 seconds per spectrum on NPLIB1 and MassSpecGym, respectively. These timings already
include GLACIER forward simulation for candidate feedback, which is therefore not double-counted
under synthetic training-data generation.
Test-conditioned synthetic generation.
Whereas training-neighbor spectra (Dnbr) depend only on
Dreal and are generated once offline prior to test time, test-conditioned synthetic generation accounts
for the full query-conditioned pools Dqry, spec(Q) containing Nsyn = 7,654,065 synthetic spectra for
NPLIB1 and Nsyn = 2,538,635 for MassSpecGym. We uniformly sample 2,048 physical rows from
each pool (seed 20260926) and time the native GLACIER forward simulator in FP32 with batch size
256, discarding one warmup pass and averaging two subsequent passes to obtain ¯tsyn = 0.590738
and 0.671728 milliseconds per synthetic spectrum, respectively:
CNPLIB1
syn
= 7,654,065 × 0.000590738
≈5.521 s,
(18)
CMassSpecGym
syn
= 2,538,635 × 0.000671728
17,556
≈0.097 s.
(19)
Each generated spectrum is counted once; epochs, repeated minibatch sampling, and stochastic input
augmentation do not increase the generation count.
Encoder training.
We estimate optimization time by multiplying the measured time per optimizer
step by the fixed training budget:
Ttrain = S1¯t1 + S2¯t2,
(20)
where Sk and ¯tk denote the number of optimizer steps and mean step time in Phase k. The timings
include gradient accumulation, forward and backward computation, gradient clipping, optimizer
updates, and exponential moving-average updates. NPLIB1 uses 30,000 Phase 1 steps and 400
Phase 2 steps; MassSpecGym uses 80,000 and 500 steps. The resulting totals are 1.2742 and 3.4221
GPU-hours, giving
CNPLIB1
train
= 1.2742 × 3600
≈5.601 s,
(21)
CMassSpecGym
train
= 3.4221 × 3600
17,556
≈0.702 s.
(22)
These totals include optimization on all training sources used in both phases. Combining the three
components yields 14.11 seconds per test spectrum on NPLIB1 and 4.41 seconds on MassSpecGym.
30

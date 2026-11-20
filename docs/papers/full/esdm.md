<!-- Source: OpenReview forum tAarud9irD (https://openreview.net/forum?id=tAarud9irD), ICLR 2027 submission, anonymous authors, 15-page PDF fetched 2026-11-19. Text is the native PDF text layer of the reading-list edition ~/Documents/repositories/reading-list/markdown/2026-anonymous-esdm-efficient-spectrum-diffusion/ (pages/NNNN.txt), with line-number gutters, running headers and the ICLR reviewer-instruction footer removed, and the reference list removed. Figure 1's text layer is garbled diagram labels; Figures 2-3 are images only (pages/0012.png-0015.png). Reading order, equations and tables are NOT certified; use the page images. -->

<!-- page 1 -->

ESDM:
EFFICIENT
SPECTRUM-CONDITIONED
MOLECULAR DIFFUSION MODELS FOR MOLECULAR
STRUCTURE ELUCIDATION
Anonymous authors
Paper under double-blind review
ABSTRACT
De novo molecular generation from tandem mass spectrometry (MS/MS) has be-
come an important direction for unknown compound identification and molecular
discovery. Diffusion-based methods have demonstrated strong molecular recon-
struction capability by modeling conditional graph generation processes. How-
ever, their inference procedure still relies on long sequential reverse diffusion,
resulting in substantial computational overhead and limited practical applicability
in high-throughput scenarios. To address this issue, we propose an efficient in-
ference framework for diffusion-based molecular generation conditioned on mass
spectra, incorporating two lightweight inference optimization modules: Sampling
Acceleration and Sampling Corrector. The Sampling Acceleration module re-
duces redundant denoising evaluations through jump-step reverse diffusion and
non-uniform timestep scheduling, while the Sampling Corrector improves sam-
pling stability via lightweight posterior refinement on edge logits. Since both
Sampling Acceleration and Sampling Corrector are implemented exclusively dur-
ing inference, the proposed framework is potentially applicable to other diffusion-
based molecular generation models without requiring retraining. Experimental
results on the NPLIB1 and MassSpecGym benchmarks demonstrate that ESDM
significantly reduces inference cost (reducing inference time by up to 58.9% on
NPLIB1 and 62.8% on MassSpecGym) while maintaining competitive molecu-
lar reconstruction performance. Compared with DiffMS, ESDM achieves a fa-
vorable balance between generation quality and computational efficiency under
multiple accelerated sampling configurations, highlighting its practical value for
large-scale molecular generation and high-throughput molecular annotation.
1
INTRODUCTION
In metabolomics, drug discovery, and environmental exposure analysis, reconstructing molecular
structures from mass spectrometry (MS) data is critical for bridging analytical signals and chemical
interpretation Hufsky et al. (2014); Hu et al. (2024); Gentry et al. (2024). Compared with spec-
tral library matching, de novo methods directly generate candidate structures from tandem mass
spectrometry (MS/MS) data, offering greater potential for identifying unknown compounds, under-
represented chemical classes, and novel natural products Stravs et al. (2021); Schneider et al. (2026).
This task can be formulated as a high-dimensional inverse problem that infers molecular graphs from
fragment observations by jointly modeling spectral representations, chemical constraints, and com-
binatorial search Mqawass et al. (2026). Its practical value lies in translating unknown peaks into
testable structural hypotheses for downstream experimental design and decision-making Nie & Gao
(2026); Dorigatti et al. (2025).
However, direct molecular generation from MS/MS remains challenging. First, fragmentation spec-
tra are intrinsically incomplete and ambiguous: structurally distinct molecules, particularly isomers,
may produce similar spectra, while the same molecule can vary across collision energies, ionization
modes, and instruments Schneider et al. (2026); Nie & Gao (2026). Second, the enormous chemical
space requires models to balance structural validity, spectral consistency, and generative diversity
Mqawass et al. (2026).
1

<!-- page 2 -->

Existing studies have developed several paradigms to address these challenges. Early approaches
such as CSI:FingerID D¨uhrkop et al. (2015) follow spectrum-to-fingerprint or retrieval pipelines,
but their dependence on predefined candidate libraries limits identification of truly novel molecules.
This motivated de novo generation methods such as MSNovelist Stravs (2024), which predicts
molecular fingerprints before generating structures. Although this reduces reliance on reference
databases, reconstruction remains sensitive to intermediate fingerprint errors that can propagate
through decoding. End-to-end methods such as MassGenie Shrivastava et al. (2021a) and Spec2Mol
Litsa et al. (2021) therefore directly map spectra to molecular representations without handcrafted
intermediate descriptors or multi-stage prediction pipelines Neo et al. (2025). Together, these ad-
vances have shifted molecular annotation from in-database identification toward out-of-database
generation Schneider et al. (2026), enabling broader chemical-space exploration and applications
such as metabolite identification and natural product discovery. As such systems move toward
large-scale analytical workflows, both generation quality and computational efficiency become in-
creasingly important.
Despite this progress, the spectrum-to-structure mapping remains inherently ambiguous, as a single
spectrum may correspond to multiple chemically plausible structures. To better capture this uncer-
tainty and structural diversity, diffusion-based generative models have recently been introduced into
spectrum-conditioned molecular generation. DiffMS Bohde et al. (2025), for example, formulates
molecular reconstruction as conditional graph diffusion and achieves state-of-the-art performance on
multiple benchmarks. However, its fixed and relatively long reverse diffusion process may perform
redundant denoising evaluations, while multiple-candidate generation further increases inference
latency Yang et al. (2023).
This overhead mainly arises from iterative reverse diffusion, whose inference cost grows approxi-
mately linearly with the number of sampling steps. Fixed timestep schedules also allocate identical
computational budgets to samples of different reconstruction difficulty. Simply reducing sampling
steps without reliable cross-step transition modeling can introduce posterior estimation errors and
unstable reverse transitions, degrading reconstruction quality Ikeda et al. (2025); Ho et al. (2020);
Song et al. (2021). Therefore, the key challenge is to reduce sampling cost while preserving both
sampling stability and competitive reconstruction performance Karras et al. (2022); Song et al.
(2023).
To address this challenge, we propose ESDM, an efficient spectrum-conditioned molecular diffusion
framework built upon DiffMS. ESDM introduces two complementary techniques: Sampling Ac-
celeration and Sampling Corrector. Sampling Acceleration reduces denoising evaluations through
non-uniform timestep scheduling and jump-step reverse diffusion, while Sampling Corrector per-
forms lightweight posterior refinement on edge logits to mitigate structural instability caused by
large timestep intervals. Together, they improve inference efficiency and sampling stability while
maintaining competitive reconstruction performance, with a lightweight and modular design that
facilitates integration into broader diffusion-based molecular generation frameworks.
The main contributions of this work are summarized as follows:
1. We propose ESDM, an efficient spectrum-conditioned molecular diffusion framework that
jointly improves inference efficiency and sampling stability while maintaining competitive
reconstruction performance.
2. We design a Sampling Acceleration module using non-uniform timestep scheduling and
jump-step reverse diffusion to reduce redundant denoising evaluations.
3. We develop a lightweight Sampling Corrector that refines posterior predictions during ac-
celerated sampling to improve reverse diffusion stability without additional denoising eval-
uations.
2
BACKGROUND AND RELATED WORK
2.1
DE NOVO MOLECULAR STRUCTURE GENERATION FROM MS/MS
De novo molecular structure generation from tandem mass spectrometry (MS/MS) aims to infer
molecular structures directly from fragmentation spectra without relying on reference databases Bo-
hde et al. (2025); Stravs et al. (2021); Schneider et al. (2026), offering greater potential than library-
2

<!-- page 3 -->

search-based annotation for identifying unknown compounds and novel chemical entities. However,
the task is inherently challenging because spectrum-to-structure mapping is ambiguous: different
molecules, especially structural isomers, may produce similar fragmentation patterns, while incom-
plete and noisy spectra further complicate reconstruction Hufsky et al. (2014); D¨uhrkop et al. (2021);
?. The combinatorial growth of molecular search space further makes exhaustive exploration infea-
sible.
Early approaches relied mainly on spectrum retrieval and fingerprint prediction.
CSI:FingerID
D¨uhrkop et al. (2015); H´ajek et al. (2023) predicts molecular fingerprints from spectra and retrieves
candidate structures from databases, but its performance remains constrained by database coverage.
MSNovelist Stravs et al. (2021) combines fingerprint prediction with neural structure generation,
although errors in intermediate representations may propagate during reconstruction. More recent
end-to-end methods, including Spec2Mol Litsa et al. (2021), MassGenie Shrivastava et al. (2021a),
and FlowMS Nie & Gao (2026), directly learn spectrum-to-molecule mappings with neural gener-
ative models, reducing dependence on intermediate predictions and extending exploration beyond
reference databases Litsa et al. (2021); Neo et al. (2025).
2.2
DIFFUSION-BASED MOLECULAR GENERATION
Diffusion models have shown strong capability in molecular generation by modeling complex struc-
tural dependencies and molecular topologies Yang et al. (2023); Ho et al. (2020). DiffMS Bohde
et al. (2025) extends this paradigm to spectrum-conditioned molecular generation by formulating re-
construction as conditional discrete graph diffusion with a transformer-based spectrum encoder and
GraphTransformer decoder, achieving state-of-the-art performance on several benchmarks. How-
ever, repeated reverse denoising introduces substantial inference cost, with latency growing approx-
imately linearly with the number of sampling timesteps Yang et al. (2023); Ikeda et al. (2025),
limiting scalability in high-throughput annotation.
2.3
INFERENCE ACCELERATION FOR DIFFUSION MODELS
Existing diffusion acceleration methods mainly follow three directions: reducing sampling steps
with non-Markovian methods such as DDIM Song et al. (2021), using efficient diffusion ODE
solvers such as DPM-Solver Lu et al. (2022), and compressing multi-step denoising through progres-
sive distillation or consistency learning Salimans & Ho (2022); Song et al. (2023). However, these
methods are primarily designed for continuous diffusion in Euclidean domains and do not directly
transfer to discrete molecular graph diffusion, where discrete graph transitions and chemical validity
impose additional constraints. Efficient inference for spectrum-conditioned discrete graph diffusion
therefore remains challenging. We address this gap through inference-only sampling acceleration
and posterior refinement to improve diffusion efficiency and stability.
3
METHOD
3.1
PROBLEM FORMULATION
Given an input tandem mass spectrum s, the objective of spectrum-conditioned molecular genera-
tion is to reconstruct the corresponding molecular structure conditioned on spectral observations.
Following DiffMS Bohde et al. (2025), molecular structures are represented as discrete molecular
graphs G = (X, E), where X ∈RN×dX denotes atom representations and E ∈RN×N×E denotes
bond representations. Here, N denotes the maximum number of atoms, while dX and dE indicate
the dimensions of atom and bond feature spaces, respectively.
A spectrum encoder first extracts conditional information from the input spectrum c = E(s), where s
denotes the input mass spectrum, E(·) denotes the spectrum encoder, and c represents the spectrum-
conditioned latent representation. Following the discrete graph diffusion framework, a forward dif-
fusion process gradually perturbs molecular graphs into noisy latent states: zt = (Xt, Et), where
t ∈[0, T] denotes the diffusion timestep and T represents the total number of diffusion steps, and
z0 = G. A denoising network parameterized by θ learns the reverse diffusion transition conditioned
on spectral information: pθ
(︁
zt−1) | zt, c
)︁
. The objective of this work is to improve reverse diffusion
efficiency while preserving molecular reconstruction quality.
3

<!-- page 4 -->

Formula 
Transformer
C

Timestep Embedding
(sinusoidal)
t
(1,T)
U

Timestep Embedding
(sinusoidal)
t
(1,T)
U

(Pre-train Encoder)
Conditional Timestep 
Tuner(optional)
(
)


,
1,
c t
t
T



→

Conditional Timestep 
Tuner(optional)
(
)


,
1,
c t
t
T



→

Denoising Loss (Noise Prediction)
Denoising Loss (Noise Prediction)
Denoising Loss (Noise Prediction)
(
)
2
2
, ,
diff
tx
t c



=
−

Timestep Tuner Loss(optional)
(
)
2
2
,
,
tu n e r
tx
t
c




=
−

Timestep Tuner Loss(optional)
(
)
2
2
,
,
tu n e r
tx
t
c




=
−

Total Loss
Total Loss
Total Loss
diff
tuner

=
+

Total Loss
diff
tuner

=
+

Train/Finetune
Denoising Diffusion Model
(Pre-train Decoder)
Graph 
Transformer
(
)
(
)
0
0
, ,
0
1
, ,
t
t
A A X c CTT
CTT
A A X c






=

=

Denoising Diffusion Model
(Pre-train Decoder)
Graph 
Transformer
(
)
(
)
0
0
, ,
0
1
, ,
t
t
A A X c CTT
CTT
A A X c






=

=

Formula 
Transformer
C

(Pre-train Encoder)
Conditional Timestep 
Tuner(optional)
(
)


,
1,
c t
t
T


→

Conditional Timestep 
Tuner(optional)
(
)


,
1,
c t
t
T


→

Inference/Application
Denoising Model
(Graph Transformer)
(
)
, ,
tx t c



1
Sampling Acceleration 
1
Sampling Acceleration 
Sampling_schedule:quadrat
ic,uniform,Cosine,etc.
1
Sampling Acceleration 
Sampling_schedule:quadrat
ic,uniform,Cosine,etc.
pred_X
pred_X
pred_X
pred_E
(logits)
pred_E
(logits)
corrected_E
(logits)
corrected_E
(logits)
Softmax
prob E
Softmax
prob E
2
Sampling Corrector 
2
Sampling Corrector 
Corrector (edge logits)
Temperature scaling
Temperature scaling
Edge prior bias
Edge prior bias
Logit clipping
Logit clipping
Step-aware gating
Step-aware gating
Temperature scaling
Edge prior bias
Logit clipping
Step-aware gating
Corrector (edge logits)
Temperature scaling
Edge prior bias
Logit clipping
Step-aware gating
(
)
*
0
,
,
t
A A
X c


Posterior 
Sampling
Posterior 
Sampling
Steps:
 in T
t

1 Sampling Acceleration (Train) 
1 Sampling Acceleration (Train) 
Figure 1: Overview of the proposed ESDM framework. (A) In the training stage, the Conditional
Timestep Tuner learns spectrum-conditioned timestep preferences jointly with the diffusion denois-
ing model. (B) In the inference stage, ESDM consists of two components: 1) Sampling Acceler-
ation, which constructs a reduced timestep trajectory for jump-step reverse diffusion, and 2) Sam-
pling Corrector, which refines edge predictions before posterior sampling.
3.2
FRAMEWORK OF ESDM
ESDM is built upon the conditional discrete graph diffusion framework of DiffMS and focuses
on improving inference efficiency during reverse diffusion sampling. DiffMS adopts a standard
sequential reverse diffusion procedure:
zT →zT −1 →. . . →z0,
(1)
where molecular graphs are iteratively reconstructed through multiple denoising transitions. Al-
though this iterative process provides strong molecular generation capability, repeated denoising
evaluations introduce considerable computational overhead. Since each reverse transition requires
decoder(Graph Transformer) inference, inference cost grows approximately linearly with the sam-
pling length. This limitation becomes increasingly critical in large-scale molecular annotation and
deployment-oriented scenarios. Moreover, directly reducing sampling steps often introduces pos-
terior approximation errors during accelerated reverse diffusion, particularly for bond prediction,
resulting in unstable molecular structures and degraded reconstruction quality.
To address these issues, ESDM introduces two complementary components: Sampling Acceleration
and Sampling Corrector. Sampling Acceleration reduces redundant denoising evaluations through
non-uniform timestep scheduling and jump-step reverse diffusion. Sampling Corrector further im-
proves accelerated sampling stability through lightweight posterior refinement on bond prediction
logits. By jointly integrating these two components, ESDM improves diffusion inference efficiency
while preserving competitive molecular reconstruction capability.
The overall framework consists of a training stage and an inference stage, as illustrated in Fig. 1.
During training (Fig. 1-A), a Conditional Timestep Tuner is introduced to learn spectrum-dependent
timestep schedules from spectral conditions and diffusion states. The learned tuner is then deployed
4

<!-- page 5 -->

Algorithm 1 Sampling Acceleration & Sampling Corrector
Input: Mass spectrum s, sampling steps K, diffusion model εθ
Output: Generated molecular graph G
1: c ←Es(s)
2: zT ∼p(zT )
3: T ′ = {tK, . . . , t0} ←BuildSchedule(T, K)
4: for (t, u) ∈T ′ do
5:
predX, predElogits ←εθ(zt, t, c)
6:
if use sampling corrector then
7:
predElogits ←Corrector(predElogits, t)
8:
end if
9:
zu ∼p(zu | zt, predX, predElogits)
10:
zt ←zu
11: end for
12: return G
during inference (Fig. 1-B) to construct reduced timestep trajectories for Sampling Acceleration.
Based on these trajectories, Sampling Corrector further refines bond predictions to improve genera-
tion stability under accelerated diffusion.
3.3
SAMPLING ACCELERATION
To improve inference efficiency, ESDM introduces a Sampling Acceleration module consisting of a
Conditional Timestep Tuner (CTT) and an adaptive schedule construction strategy. During training
(Fig. 1-A-1), the CTT is optimized using the proposed tuner loss to learn condition-aware sam-
pling difficulty estimation. During inference (Fig. 1-B-1), the trained CTT generates a condition-
dependent timestep allocation, which is subsequently used by the schedule construction strategy to
build a shortened sampling schedule for accelerated denoising. Unlike DiffMS, which relies on a
fixed diffusion schedule, the proposed tuner learns sample-specific timestep preferences conditioned
on the input spectrum and diffusion state. Specifically, the tuner takes the spectrum embedding and
timestep embedding as input and predicts adaptive timestep positions that are optimized jointly with
the diffusion denoising objective through an auxiliary timestep tuning loss. During inference, the
learned timestep schedules can be directly used to construct reduced sampling trajectories, providing
a data-driven foundation for the proposed Sampling Acceleration strategy. And instead of traversing
all diffusion timesteps, the reverse process is conducted over a subset of timesteps:
T
′ = {tK, tK−1, . . . , t0},
(2)
where tK = T, t0 = 0, K ≈(T/8, T/5) and T is the total number of diffusion timesteps, K is
the number of accelerated sampling steps used in ESDM. Accordingly, the reverse diffusion process
becomes:
ztK →ztK−1 →. . . →zt0,
(3)
and the pseudocode of the inference procedure is shown in Algorithm 1. Therefore, the proposed
jump-step reverse diffusion strategy enables the model to traverse only a subset of timesteps, sub-
stantially reducing the number of denoising evaluations and improving inference efficiency.
In our implementation, the timestep schedule is constructed before sampling through the function:
BuildSchedule(S, T, K), where S denotes a selectable predefined strategy, such as quadratic, co-
sine, etc, which generates non-uniform(except for the default strategy uniform) reverse timesteps
according to the predefined sampling schedule.
For example, when ESDM adopts a quadratic
timestep schedule to allocate more denoising steps to the late-stage diffusion process. Specifically,
the timestep positions are generated as:
ui = i
K ,
ti = T
(︁
1 −u2
i
)︁
.
(4)
This design allows larger timestep skipping during the early denoising stage while preserving finer
reverse transitions near the final reconstruction stage. Since molecular structures become increas-
ingly sensitive to edge prediction errors during late-stage denoising, the quadratic schedule improves
structural refinement stability under accelerated sampling.
5

<!-- page 6 -->

Unlike standard Denoising Diffusion Probabilistic Model (DDPM) Ho et al. (2020) sampling, accel-
erated reverse diffusion in ESDM requires transitions between non-adjacent timesteps. Specifically,
instead of only performing: zt →zt−1, ESDM allows direct transitions: zt →zs, s < t, where t
and s denote two arbitrary timesteps in the accelerated schedule T.
To support timestep skipping, ESDM constructs the corresponding forward transition matrix be-
tween arbitrary timesteps. Let:
αt =
t∏︂
i=1
αi,
(5)
denote the cumulative noise retention coefficient at timestep t. The conditional retention coefficient
between timestep s and timestep t is defined as:
αt|s = αt
αs
.
(6)
Following the discrete diffusion formulation used in DiffMS, the transition matrix between timestep
s and timestep t is constructed as:
Qt|s = αt|sI +
(︁
1 −αt|s
)︁
K,
(7)
where I denotes the identity transition matrix and K denotes the categorical noise prior matrix. This
formulation enables diffusion-consistent jump-step transitions under non-uniform timestep intervals.
By reducing the number of denoising evaluations from T to K, the computational complexity of
sampling decreases from O(T · Cd) to O(K · Cd), where Cd denotes the computational cost of
a single Graph Transformer denoising operation. Therefore, the theoretical acceleration ratio of
ESDM is T/K.
3.4
SAMPLING CORRECTOR
Although the Sampling Acceleration module significantly reduces the number of reverse diffusion
evaluations, aggressive timestep skipping may introduce distribution distortion during reverse diffu-
sion, particularly for edge generation. In practice, large timestep intervals tend to produce unstable
edge posterior distributions, leading to over-confident bond predictions, invalid molecular structures,
and degraded structural consistency during late-stage denoising.
To alleviate this issue, ESDM introduces a lightweight Sampling Corrector module that performs
logit-level posterior refinement during reverse diffusion. Different from additional denoising net-
works or iterative refinement strategies, the proposed corrector directly operates on the predicted
edge logits ˆ︁Elogits, generated by the GraphTransformer denoiser εθ (zt, t, c). The corrected edge
logits are denoted as:
˜︁Elogits = C
(︂
ˆ︁Elogits, t
)︂
,
(8)
where C() represents the correction operation conditioned on the current timestep t.
The Sampling Corrector mainly consists of three lightweight operations: temperature calibration,
prior-guided edge biasing, and logit clipping. First, temperature scaling is applied to adjust the
sharpness of the posterior distribution:
ˆ︁Elogits ←
ˆ︁Elogits
τ
,
(9)
where τ denotes the temperature coefficient. This operation prevents over-confident edge predic-
tions caused by accelerated timestep skipping and improves posterior smoothness during late-stage
denoising. Second, ESDM introduces a prior-guided correction term to stabilize edge generation:
ˆ︁Elogits ←ˆ︁Elogits + λPedge,
(10)
where Pedge denotes the edge prior distribution and λ controls the correction strength. This operation
biases the posterior distribution toward chemically plausible edge patterns and suppresses unrealistic
bond configurations under accelerated sampling. Afterward, logit clipping is performed to avoid
numerical instability caused by excessively large posterior logits:
ˆ︁Elogits ←clip
(︂
ˆ︁Elogits, −c, c
)︂
,
(11)
6

<!-- page 7 -->

where c denotes the clipping threshold. This operation stabilizes the subsequent softmax normal-
ization and reduces posterior saturation during reverse diffusion. Unlike globally applied refine-
ment strategies, the Sampling Corrector in ESDM is only activated during selected reverse diffusion
stages. Specifically, correction is performed only when the current timestep satisfies t < tcorr,
where tcorr denotes the maximum timestep for correction. In addition, the corrector is executed
every n reverse diffusion steps to further reduce computational overhead. This design is motivated
by the observation that early-stage diffusion states mainly contain random noise, while late-stage
denoising is considerably more sensitive to edge prediction quality. Finally, the corrected logits
˜︁Elogits are used for posterior sampling:
zs ∼p
(︂
zs | zt, predX, ˜︁Elogits
)︂
,
(12)
thereby improving molecular validity and structural stability under accelerated reverse diffusion.
Since the Sampling Corrector only involves lightweight tensor operations without additional de-
noising evaluations, its computational overhead is negligible compared with the GraphTransformer
inference cost. Consequently, ESDM can effectively stabilize accelerated sampling while preserv-
ing high inference efficiency. The complete inference procedure of ESDM, including both Sampling
Acceleration and Sampling Corrector, is summarized in Algorithm 1, corresponding to the inference
stage shown in Fig. 1-B.
4
EXPERIMENTS
4.1
EXPERIMENTAL SETTINGS
Datasets: We evaluate ESDM on two widely used MS/MS-based molecular identification bench-
marks: NPLIB1 and MassSpecGym. NPLIB1 contains high-quality reference spectra collected from
natural products, while MassSpecGym provides a large-scale benchmark for spectrum-conditioned
molecular structure elucidation. The datasets are publicly available at the corresponding reposito-
ries12.
Baselines: We compare ESDM with representative spectrum-conditioned molecular generation
methods, including retrieval-based, sequence-based, graph-based, and diffusion-based approaches.
Specifically, we consider Spec2Mol Schneider et al. (2026), MADGEN Shrivastava et al. (2021b),
MIST+NeuralDecipher H´ajek et al. (2023), MIST+MSNovelist Stravs (2024), and DiffMS Bohde
et al. (2025) as baselines.
Evaluation Metrics: Following previous works Bohde et al. (2025); Bushuiev et al. (2024), we
adopt Top-1 accuracy, Top-10 accuracy, and Tanimoto similarity as the main evaluation metrics. In
addition, inference time and sampling steps are further reported to evaluate the acceleration capabil-
ity of ESDM.
Implementation Details: ESDM is implemented based on the official DiffMS framework while
keeping the original GraphTransformer denoiser and training strategy unchanged. During inference,
accelerated timestep schedules are constructed using the Sampling Acceleration module, and the
Sampling Corrector is enabled during reverse diffusion. Unless otherwise specified, the quadratic
timestep schedule is adopted by default. On NPLIB1, all experiments were conducted using a single
12GB NVIDIA RTX 2080Ti GPU, following the original DiffMS experimental setting. Due to the
substantially larger scale of the MassSpecGym dataset, experiments on MassSpecGym were per-
formed using four 12GB NVIDIA RTX 2080Ti GPUs for efficient evaluation. Our code is available
at GitHub.
4.2
MAIN RESULTS
Table 1 summarizes the de novo structural elucidation performance on NPLIB1 and MassSpecGym.
On NPLIB1, ESDM substantially reduces inference cost while preserving competitive generation
quality. Compared with the reproduced DiffMS baseline, the 150/500→100 configuration improves
1https://zenodo.org/record/8316682/files/canopus_train_export_v2.tar
2https://zenodo.org/records/15008938/files/msg_preprocessed.tar.gz
7

<!-- page 8 -->

Table 1: De novo structural elucidation performance on the NPLIB1 D¨uhrkop et al. (2021) and
MassSpecGym Bushuiev et al. (2024) datasets. Bold and underlined values indicate the best and
second-best results, respectively. ∗denotes baseline results reproduced in our experimental environ-
ment; other results are adopted from existing literature or benchmarks.
Model
Top-1
Top-10
Time
Sample/Step
Accuracy
Tanimoto
Accuracy
Tanimoto
NPLIB1
Spec2Mol
0.00%
0.12
0.00%
0.16
–
–
MADGEN
2.10%
0.22
2.39%
0.27
–
–
MIST + Neuraldecipher
2.32%
0.35
6.11%
0.43
–
–
MIST + MSNovelist
5.40%
0.34
11.04%
0.44
–
–
DiffMS∗
7.098%
0.324
13.574%
0.430
61h 30m 39s
100/500
ESDM(Ours)
5.600%
0.318
12.204%
0.420
14h 10m 21s
100/500→q(80)
6.475%
0.320
15.442%
0.435
16h 17m 28s
120/500→q(80)
7.596%
0.326
14.944%
0.435
25h 17m 03s
150/500→q(100)
MassSpecGym
SMILES Transformer
0.00%
0.03
0.00%
0.10
–
–
MIST + MSNovelist
0.00%
0.06
0.00%
0.15
–
–
SELFIES Transformer
0.00%
0.08
0.00%
0.13
–
–
Spec2Mol
0.00%
0.12
0.00%
0.16
–
–
MIST + Neuraldecipher
0.00%
0.14
0.00%
0.16
–
–
MADGEN
1.31%
0.20
1.54%
0.26
–
–
DiffMS∗
1.703%
0.232
3.716%
0.331
347h 51m 3s
100/500
ESDM(Ours)
2.019%
0.286
4.176%
0.349
129h 30m 23s
150/500→q(120)
Top-1 accuracy from 7.098% to 7.596% and Tanimoto similarity from 0.324 to 0.326, while re-
ducing inference time from 61h 30m 39s to 25h 17m 03s, corresponding to a 58.9% reduction and
approximately 2.43× acceleration. Under more aggressive acceleration, the 120/500→80 configu-
ration achieves the best Top-10 accuracy of 15.442%, exceeding DiffMS at 13.574%, while using
fewer denoising evaluations. The fastest 100/500→80 configuration further reduces inference over-
head while maintaining competitive Tanimoto similarity.
On MassSpecGym, ESDM shows a similar speed-quality trade-off. Compared with DiffMS, it
improves Top-1 accuracy from 1.703% to 2.019% and Top-10 Tanimoto similarity from 0.331 to
0.349, while reducing inference time from 347h 51m 03s to 129h 30m 23s. This corresponds to a
62.8% reduction in inference cost and approximately 2.69× acceleration. These results indicate that
ESDM consistently reduces the high inference overhead of diffusion-based molecular generation
while maintaining or improving reconstruction quality.
4.3
ABLATION STUDY
Effect of Sampling Acceleration: Comparing fs100 quadratic with fs100 uniform under the same
sampling budget shows that quadratic scheduling improves both Top-1 accuracy (5.230%→5.604%)
and Tanimoto similarity (0.306→0.318), supporting finer allocation of denoising steps to later
reverse stages. Comparing fs120 quadratic C and fs150 quadratic C further shows that a larger
sampling budget improves reconstruction quality (6.475%→7.596% Top-1 accuracy) at the cost
of increased runtime.
Under the aggressive 10-sample setting, fs10 quadratic C outperforms
fs10 cosine C (3.860% vs. 3.486% Top-1 accuracy), indicating that the quadratic schedule is more
effective than the cosine schedule under the same 80-step budget.
Effect of Sampling Corrector: The effect of the Sampling Corrector is isolated by comparing
fs10 quadratic C with fs10 quadratic on NPLIB1, where enabling the corrector improves Top-1
accuracy from 2.739% to 3.860% and Tanimoto similarity from 0.261 to 0.272 with only a small
runtime increase. On MassSpecGym, msg fs10 TT C also improves over msg fs10 TT in both Top-
1 accuracy (0.280%→0.293%) and Tanimoto similarity (0.189→0.190). For the full-step setting,
msg fs10 C slightly improves Top-1 accuracy over msg fs10 org (0.295%→0.298%) but decreases
8

<!-- page 9 -->

Table 2: Ablation study of ESDM on the NPLIB1 dataset and MSG dataset. In ‘Sample/Step”, the
value before the slash indicates the number of generated molecular samples per spectrum, while the
value after the slash specifies the timestep schedule used for reverse diffusion. Specifically, u(N)
denotes a uniform timestep schedule with N sampling steps, and q(N) denotes a quadratic timestep
schedule with N sampling steps. ‘Corrector” indicates whether the Sampling Corrector is enabled
to refine bond prediction logits under accelerated sampling. The results demonstrate the individual
and combined contributions of the two proposed components.
Top 1 Acc/Top 1 Tan
Time
Sample/Step
Corrector
NPLIB1
fs100 uniform
5.230% / 0.306
14h 14m 40s
100/u(80)
×
fs100 quadratic
5.604% / 0.318
14h 10m 21s
100/q(80)
×
fs120 quadratic C
6.475% / 0.320
16h 17m 28s
120/q(80)
✓
fs150 quadratic C
7.596% / 0.326
25h 17m 03s
150/q(100)
✓
fs10 quadratic C
3.860% / 0.272
2h 5m 12s
10/q(80)
✓
fs10 quadratic
2.739% / 0.261
1h 59m 15s
10/q(80)
×
fs10 cosine C
3.486% / 0.266
2h 15m 17s
10/c(80)
✓
MassSpecGym
msg fs10 TT C
0.293% / 0.190
31h 08m 10s
10/q(80)
✓
msg fs10 TT
0.280% / 0.189
30h 32m 04s
10/q(80)
×
msg fs10 C
0.298% / 0.192
122h 49m 39s
10/u(500)
✓
msg fs10 org
0.295% / 0.197
121h 04m 27s
10/u(500)
×
Tanimoto similarity (0.197→0.192), suggesting that the benefit of posterior correction is more evi-
dent under accelerated sampling.
4.4
HYPERPARAMETER SENSITIVITY ANALYSIS
We further investigate the sensitivity of the Sampling Corrector to four key hyperparameters, in-
cluding the temperature coefficient τ, prior-guidance weight λ, clipping threshold c, and correction
timestep tcorr. The results show that ESDM maintains stable performance across a broad range of
parameter configurations, indicating the robustness of the proposed correction mechanism. Detailed
optimization procedures and parameter-wise analysis are provided in Appendix A.1.
4.5
CASE STUDY
To qualitatively evaluate the molecular structures generated by ESDM, we visualize representative
reconstruction examples on the NPLIB1 dataset. The results show that ESDM can recover exact
molecular structures or chemically similar candidates under accelerated sampling. More qualitative
examples are presented in Appendix A.2.
5
CONCLUSION AND FUTURE WORK
In this work, we propose ESDM, an efficient inference framework for diffusion-based molecular
generation conditioned on mass spectra. By introducing Sampling Acceleration and Sampling Cor-
rector, ESDM reduces redundant reverse diffusion evaluations while improving accelerated sam-
pling stability. Experimental results on NPLIB1 and MassSpecGym demonstrate that ESDM sig-
nificantly reduces inference cost while maintaining competitive molecular reconstruction perfor-
mance. Compared with DiffMS, ESDM achieves favorable speed-quality tradeoff under multiple
accelerated sampling configurations. In future work, we plan to further explore adaptive timestep
scheduling strategies and chemically-aware correction mechanisms to improve accelerated molecu-
lar generation quality. Extending ESDM to larger molecular discovery benchmarks and Multimodal
generation tasks is also a promising direction.
9

<!-- page 10 -->

AI USE STATEMENT
Generative AI tools were used to assist with language polishing and text condensation during
manuscript preparation. The authors reviewed and verified all AI-assisted content and take full
responsibility for the final manuscript. The AI tools were not used to generate experimental data,
conduct experiments, or independently determine the scientific conclusions of this work.

[References removed.]

A.1
HYPERPARAMETER SENSITIVITY ANALYSIS
Figure 2: Hyperparameter Analysis.
We further investigate the sensitivity of ESDM to four key hyperparameters introduced in the Sam-
pling Corrector, namely the temperature coefficient τ, the prior-guidance weight λ, the clipping
threshold cclip, and the correction activation timestep tcorr. Hyperparameter optimization is con-
ducted on the CANOPUS dataset using Gaussian-process-based Bayesian optimization over the pre-
defined search space. Following the evaluation protocol, each candidate configuration is assessed in
12

<!-- page 13 -->

test-only mode with 10 generated molecular samples per spectrum. To jointly consider reconstruc-
tion accuracy and structural similarity, a composite score is adopted as the optimization objective:
Score = Top −1 + 5 × Tanimoto.
The optimization results are summarized in Fig. 2. Fig. 2(a) presents the optimization trajec-
tory across 20 trials. The raw score, smoothed score, and best-so-far curve indicate that the search
converges rapidly and identifies a near-optimal region after approximately the first half of the eval-
uations. Fig. 2(b) shows the evolution of Top-1 accuracy, Tanimoto similarity, and the composite
score throughout the optimization process. Although fluctuations are observed among different tri-
als, the overall trend remains stable, suggesting that the proposed Sampling Corrector is reasonably
robust to moderate hyperparameter variations.
Figs. 2(c)–(f) further analyze the influence of individual hyperparameters on the final score. The
best-performing configuration is obtained at τ = 1.18, λ = 0.098, cclip = 20.52, and tcorr =
0.10, achieving a composite score of approximately 1.49. As shown in Fig. 2(c), moderate-to-high
values of τ generally lead to better performance, indicating that an appropriate degree of posterior
smoothing helps stabilize the denoising process. Fig. 2(d) reveals a positive correlation between λ
and the optimization score, suggesting that stronger structural prior guidance can effectively improve
molecular reconstruction quality.
Regarding the clipping threshold, Fig. 2(e) shows that excessively small clipping values tend to
restrict the corrective effect, whereas moderately large values around 20–25 yield more favorable
results. Fig. 2(f) demonstrates that activating the correction mechanism at earlier denoising stages
generally produces higher scores than late-stage activation. This observation indicates that early
structural guidance is more effective for steering the reverse diffusion trajectory toward chemically
plausible molecular structures.
Overall, the optimization landscape exhibits relatively smooth behavior without abrupt performance
degradation across the explored parameter ranges. These results demonstrate that the proposed Sam-
pling Corrector is not overly sensitive to hyperparameter selection and that a balanced combination
of posterior smoothing, prior-guided correction, and logit clipping contributes to improved molecu-
lar generation performance.
A.2
ADDITIONAL CASE STUDY
To further investigate the qualitative behavior of ESDM, we conduct a case study on representative
samples from the NPLIB1 test set. Figure 3 presents several molecular reconstruction examples
generated by ESDM under accelerated diffusion sampling.
For each spectrum, the leftmost molecule corresponds to the ground-truth structure, while the re-
maining molecules represent the Top-5 generated candidates ranked according to their occurrence
frequency across repeated sampling runs. The value (n) above each candidate denotes the number of
times that the corresponding molecular structure appears during repeated generations. The colored
bars indicate the similarity between the generated structure and the reference molecule, where green
denotes an exact match, orange indicates a highly similar structure with Tanimoto similarity greater
than 0.675, and gray represents lower-similarity candidates.
Several observations can be drawn from these examples. First, ESDM is capable of accurately recov-
ering the target molecular structure for a subset of samples even under accelerated sampling settings,
demonstrating that the proposed acceleration strategy preserves essential spectrum-to-structure map-
ping information. Second, when exact reconstruction is not achieved, many generated candidates
still exhibit high structural similarity to the ground-truth molecule, suggesting that the generated
molecular graphs capture meaningful chemical substructures and functional group patterns. Third,
the occurrence frequencies indicate that chemically plausible structures are repeatedly sampled, re-
flecting the stability of the proposed Sampling Corrector during accelerated reverse diffusion.
Overall, the qualitative results demonstrate that ESDM can maintain competitive molecular recon-
struction capability while substantially reducing inference cost. The generated candidates remain
chemically meaningful and structurally consistent with the underlying spectral observations, sup-
porting the effectiveness of the proposed acceleration and correction mechanisms.
13

<!-- page 14 -->

14

<!-- page 15 -->

Figure 3: Qualitative case studies on the NPLIB1 dataset. For each test sample, the leftmost structure
corresponds to the ground-truth molecule, while the remaining columns show the Top-5 candidate
structures generated by ESDM and ranked according to their occurrence frequency. The value n
above each candidate denotes the number of times that the structure appears among repeated gen-
erations. The colored bars indicate the similarity between the generated molecule and the ground
truth: green denotes an exact structural match, orange denotes a close match with Tanimoto similar-
ity greater than 0.675, and gray denotes all other generated structures. These examples demonstrate
the ability of ESDM to recover correct or chemically similar molecular structures under accelerated
diffusion sampling.
15

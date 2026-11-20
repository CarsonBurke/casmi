<!-- Source: OpenReview https://openreview.net/forum?id=zNQW5l7c8z (ICLR 2027 Conference Submission 53581, anonymous; revised PDF as of 18 Nov 2026, fetched 2026-11-19 via https://openreview.net/pdf?id=zNQW5l7c8z). PDF-only edition: converted with pdftotext -layout, line-number gutter stripped; references removed; tables kept in layout form (check numbers against the PDF / reading-list page images in markdown/2026-anonymous-iona-ms-foundation-model-scaling). Figure plots are not transcribed. -->
      Under review as a conference paper at ICLR 2027

      I ONA : S CALING L AWS FOR M ASS S PECTROMETRY
F OUNDATION M ODELS

Anonymous authors
Paper under double-blind review

A BSTRACT

Mass spectrometry is a core analytical technique for identifying chemical
molecules, with applications ranging from cancer biomarker and metabolite de-
tection to heavy isotope analysis, pathogen identification, and explosive screening
at airports. Models that learn transferable representations of spectra, which adapt
to many such tasks with little labelled data, are therefore valuable. Recent trans-

               former models trained on tandem mass spectra span roughly 1M to 400M param-
               eters, yet a basic question remains unanswered: do larger models actually learn

               better spectrum representations, and how large is large enough? No published

               spectrum model reports a systematic size sweep or a fitted scaling law. In this
work, we conduct the first such study for self-supervised mass spectrometry
foundation models. We present Iona, a family of encoders pretrained at 25M,
50M, 100M, 200M, and 400M parameters on MSConsensus-100M, a corpus of
100 million consensus MS/MS spectra, using a masked intensity-reconstruction
objective. Evaluation loss follows a power law in pretraining compute, with a
compute-efficient frontier on which each larger model overtakes the previous one,
and extrapolating the frontier places the compute-optimal model size well beyond
the largest spectrum transformer published to date; we therefore aim to push Iona

               past 1 billion parameters next. Capability grows with scale downstream as well,
               from denoising and retrieval to chimeric-spectrum decomposition, and with sim-

               ple fine-tuning Iona reaches or surpasses strong specialised models in real iden-

               tification pipelines. Random-initialisation controls show that this performance
comes from pretraining, not fine-tuning. We further test a previously unexam-
ined hypothesis: can a model succeed without encoding any absolute m/z? In our
design, all mass information enters through a learned Fourier-feature bias on pair-
wise mass differences, making the encoder translation-invariant in m/z. Contrary
to the assumption that absolute mass positioning is necessary, this relative-only
design solves every task above, and its learned bias recovers amino-acid residue,
neutral-loss and isotope masses without supervision: the model learns chemical
reality from data.

      1   I NTRODUCTION

      Tandem mass spectrometry (MS/MS) is the workhorse technology for identifying proteins and small
molecules. In tandem mass spectrometry, molecules are isolated and fragmented, and the instrument
records the mass-to-charge ratio (m/z) and abundance of every fragment. The output, a spectrum,
is a set of peaks {(mi , Ii )} with continuous coordinates and variable cardinality. Each molecule and
fragment has a definite mass, and peaks from different molecules can overlap. The fragmentation
chemistry is written in the differences between positions (∆m/z). In proteomics, for example,
adjecent peptide fragments are separated by a residue mass, isotope peaks by a fixed 13 C spacing,
and neutral losses by the mass of the lost group. Tasks across the field, from denoising, retrieval,
search, rescoring, intensity prediction, and chimeric-spectrum detection, all read these relationships,

      yet each task is still handled by a separate, largely hand-engineered pipeline (Kong et al., 2017; Käll
      et al., 2007; Gessulat et al., 2019; Bittremieux et al., 2022).

Deep learning first reached this field through supervised task-specific models for fragment inten-
sity prediction (Gessulat et al., 2019; Gabriels et al., 2019), retention time prediction (Bouwmeester
      et al., 2021) and de novo peptide sequencing (Yilmaz et al., 2024; Eloff et al., 2025; Lapin et al.,

                                                         1
      Under review as a conference paper at ICLR 2027

      2025). More recently, self-supervised spectrum encoders have been developed for small-molecule
MS/MS (Bushuiev et al., 2026; Zhang et al., 2024; Asher et al., 2024; Enveda Biosciences, 2024),
MALDI-TOF (Waele et al., 2025) and MS1 data (Zhou et al., 2026), and for peptide MS/MS
(Sanders et al., 2025), including the concurrent InstaNovo-FM (Nieuwoudt et al., 2026).

      Despite the advancements of deep learning in the field, two open questions remain (Table 4, Ap-

      pendix B):

            • Does scale help? In language, vision, and protein sequences, scaling laws relate size, data,
and loss to guide how best to spend compute (Kaplan et al., 2020; Hoffmann et al., 2022;
Cheng et al., 2024). However, no comparable scaling laws exist for mass spectra. Across
33 published spectrum models with disclosed sizes, the median is about 64M parameters,
yet no study varies model size beyond 15M, and none reports a fitted compute–loss relation
(Appendix B). The only multi-size study, Maldi Transformer, trained models from 1.65M
to 14.84M parameters and found no benefit from the largest (Waele et al., 2025), and a
recent survey reports no scaling results (Carnoli et al., 2026).

            • Is absolute mass necessary? Every published spectrum transformer feeds each peak’s ab-

              solute m/z into its embedding as either sinusoidal, Fourier, tokens, or bin features (Yilmaz
et al., 2024; Eloff et al., 2025; Bushuiev et al., 2026; Lapin et al., 2025; Zhang et al., 2024;
Enveda Biosciences, 2024; Bittremieux et al., 2022). Two models additionally add relative
mass, the pairwise difference mi − mj , as an attention bias and report that it helps (Lapin
et al., 2025; Bushuiev et al., 2026). However, encoding absolute mass has a cost as it ties
the model to the calibration of its training data; a model that relies on absolute positions
may therefore degrade under drift (Section 4.3). No study has removed absolute mass, so
whether the relational structure alone suffices is unknown.

We answer both questions with Iona, a family of five transformer encoders (25.6M to 395.5M pa-

      rameters) pretrained with one recipe on 100 million consensus MS/MS spectra by masked intensity
      prediction, in which mass enters only through a learned Fourier-feature bias on pairwise mass dif-

      ferences. Our contributions are:

           1. The first scaling-law study of mass spectrometry foundation models. Over five sizes,
we observe a power law in held-out loss with model size and training data (Eq. 4) and the
compute-efficient frontier places the optimal model beyond our largest (Section 4.1).

           2. Real-world utility in identification pipelines. Adding Iona embeddings as rescoring fea-

              tures yields 20,763 additional peptide–spectrum matches at 1% FDR on 18 unseen runs; a

              shuffled-embedding control adds none. On the weakest single-cell acquisitions, Iona de-
noising recovers 37–60% more peptides and 20–43% more protein groups without inflating
the error rate (Section 4.6).

           3. Capability grows with scale, and simple fine-tuning reaches specialized models. De-

              noising, retrieval, chimera decomposition, chimericity and DIA precursor prediction im-
prove with size (Section 4.4). We do not beat every specialized system, but fine-tuned Iona-
400M surpasses a supervised Casanovo encoder by 0.033 AUROC on real chimeric spectra
and matches Prosit on intensity prediction and MS2Rescore on rescoring (Section 4.5).
With a Casanovo-style decoder, pretrained Iona-50M exceeds the released Casanovo v5
model in de novo peptide recall (0.683 vs. 0.620; Section 4.4).
4. The relative-mass design learns chemistry from data. With no absolute m/z and no
annotation, the learned attention bias is enriched 2–3× at residue, neutral-loss and isotope
mass differences (Section 4.2). Because only mass differences enter the model, it is un-
changed by a constant calibration offset and degrades 5–9× less than an absolute-mass
encoder under ppm drift (Section 4.3).
5. The performance comes from pretraining, and the recipe extends beyond proteomics.
Random-initialization controls fall far behind at every size and a 2% pretraining check-
point recovers most of the downstream gain (Section 4.4). The pretraining recipe uses no
peptide labels, precursor information, or ion annotation, so it transfers unchanged to small
molecules; pretrained on metabolomics spectra, Iona outperforms DreaMS on spectral li-
              brary search (Section 4.5).

                                                        2
      Under review as a conference paper at ICLR 2027

      2     R ELATED W ORK

      Spectral foundation models. DreaMS (Bushuiev et al., 2026) pretrains a 116M encoder on small-

      molecule spectra by masked m/z classification plus retention-order prediction and reports that data
quality beats quantity. MSBERT and LSM1-MS2 add contrastive learning to masked peak modeling
(Zhang et al., 2024; Asher et al., 2024); PRISM qualitatively reports no leveling with data (Enveda
Biosciences, 2024); MS1-MPM reconstructs masked precursor intensities (Zhou et al., 2026). In
proteomics, Casanovo Foundation reuses a supervised sequencing encoder for spectrum-quality,
chimericity and modification classification (Sanders et al., 2025), and the concurrent InstaNovo-FM
(Nieuwoudt et al., 2026) pretrains one 89.5M encoder on 185M PSMs from a corpus of 1.63B MS2
spectra by physics-aware masked reconstruction, at a single size and without a scaling study. None
of these studies reports a systematic size sweep, so whether larger spectrum models help remains

      untested. We answer this with a five-size sweep, a fitted scaling law and downstream transfer tasks.
Relative mass-difference attention. Pairwise bias on attention logits comes from AlphaFold2’s
pair representation (Jumper et al., 2021) and Graphormer (Ying et al., 2021). Pairwise Attention
(Lapin et al., 2025) applies it to spectra: each ∆mij is expanded in Fourier features (Tancik et al.,
2020), mapped by a small network to one scalar per head and added to the logit; the 29k-parameter
bias raises de novo precision by 6.7 points, although the gain narrows on larger corpora. DreaMS

      uses the same construction. Both keep absolute m/z in the peak embedding and train one size.
      Iona adopts this mechanism but removes the absolute-mass channel, making the encoder invariant

      to calibration offsets (Section 4.3), and predicts masked intensity, which is sequence-dependent and

      informative for identification (Gessulat et al., 2019), rather than masked mass, which is ill-posed
when valid fragments are absent.

3     I ONA M ODEL

3.1   A RELATIVE - MASS - ONLY SPECTRUM ENCODER

      A spectrum is S = {(mi , Ii )}N                                       ¯           ∑︁
i=1 with intensities normalized to Ii = Ii /      j Ij , so that it is a
probability mass function over its own peaks (Figure 5). Each peak is a token whose embedding is

      a learned projection of log I¯i plus a mask indicator; the token contains no m/z value, and there is
      no positional encoding, precursor token or absolute-mass side channel. Mass enters only through

      pairwise differences ∆mij = mi − mj , mapped to Fourier features

                            [︁                                                                 ]︁
ϕ(x) = sin(2πf1 x), . . . , sin(2πfK x), cos(2πf1 x), . . . , cos(2πfK x) ,              (1)

with K = 256 frequencies log-spaced from 10−3 to 190 cycles per Da, and then, per head h, through
a two-layer network with 32 hidden units to a scalar added to the attention logit:
(h)    (h)
(h)                                (h)    qi    ·k          (h)
                                                                           √ j
                                     (︁       )︁
                           bij = MLPh ϕ(∆mij ) ,              Aij =                  + bij .                (2)
dh

      The bias network is shared across layers, so each head learns one readable function bh (∆m) (Sec-

      tion 4.2). Fourier features are needed to resolve a residue mass to about 0.01 Da over a 2,000 Da

      span (Tancik et al., 2020). Two properties follow: the encoder is permutation-equivariant over peaks,
and it is invariant to a common shift of all coordinates, so it cannot memorize absolute positions and
must transfer through relationships. Against a matched absolute-mass encoder, this design is un-
affected by constant calibration offsets and degrades 5–9× less under ppm drift, at a small cost in
pretraining loss (Section 4.3). Five sizes, 25M, 50M, 100M, 200M and 400M, share this design and
differ only in depth and width (Appendix C). Inputs are capped at 512 peaks, which covers 92.2%
of corpus spectra.

3.2   M ASKED INTENSITY PREDICTION AND PRETRAINING RECIPE

Masked m/z prediction is ill-posed, because valid fragments are often absent from a spectrum.
Masked intensity keeps every peak’s m/z visible, so the target is well defined, and intensities are
      strongly sequence-dependent and informative for identification (Gessulat et al., 2019). We mask

                                                          3
      Under review as a conference paper at ICLR 2027

0.16
                                                                   25M                                                                        Category target ∆m             Random ∆m sets

                                                                              Mean absolute local bias deviation (logits)
                                                                   50M
0.12                                       100M                                                                                                   2.9×
                                                                   200M                                                                                            corrected p < 0.001
2.0

      Evaluation loss
                                                                   400M                                                              2.7×
                         0.1                                                                                                  corrected p < 0.001

                                                                                                                                                       2.0×
                                                                                                                                                corrected p < 0.001
0.08                                                                                                1.5

1.0
                        0.06                                                                                                                                                                  1.0×
                                                                                                                                                                                         negative control

0.05                                                                                                0.5

                        0.04
1018        1019         1020                                                            0.0
                                                                                                                                    Amino acid Neutral losses          Isotope     Random masses
Cumulative training compute (FLOPs)                                                                residue masses                      differences (negative control)

Figure 1: Left: held-out masked-intensity loss against cumulative training compute for the five
sizes; each point is a post-warm-up checkpoint. Compute is the proxy 6N D (D = nominal peak
positions processed). Dashed black: empirical compute-efficient frontier. Gold: compute-optimal

      loss implied by the joint fit, solid where the optimal size lies within 25M–400M and dotted where
      it extrapolates beyond. Right: chemical enrichment of the learned relative-mass bias of Iona-50M:

      mean absolute local bias deviation at known mass differences versus equally sized random mass sets

      (bootstrap 95% intervals; Holm-corrected permutation p over 10,000 random sets; negative control:
two halves of the random null).

the intensity embedding of about 50% of peaks M with a learned token, keep m/z, and predict the
distribution of intensity over the masked peaks with a linear head giving logits ui :

                                              exp ui                          Ii                                                                           ∑︂                qi
pi = ∑︁             ,           qi = ∑︁                                                         ,      LMIP =                  qi log       .                      (3)
j∈M exp uj                   j∈M Ij                                                                          i∈M
                                                                                                                                                                             pi

      The model must therefore infer how much signal a peak carries from the visible intensities and from
      the mass relationships among all peaks. All sizes are trained for 540,423 steps (three epochs at an

      effective batch of 512) with AdamW (Loshchilov & Hutter, 2019), β = (0.9, 0.95), weight decay

      0.01, peak learning rate 1.3 × 10−4 , 2,000 warm-up steps then cosine decay, clipping at 1.0 and
dropout 0.1; hyperparameters were tuned at 50M and reused unchanged at every size, as is common
in scaling studies (Kaplan et al., 2020; Hoffmann et al., 2022). Per-size tuning could only improve
the other sizes, so their results are lower bounds. Training used 8–32 supercomputer nodes for two
to three days per model; loss on 1M held-out spectra was logged at 40 post-warm-up checkpoints
across the family.

3.3                  P RETRAINING CORPUS

Iona is pretrained on MSConsensus-100M (Gao et al., 2026), a 100-million-spectrum release built
from 1.01 PB of public raw data in 1,500 PRIDE repositories (Perez-Riverol et al., 2022). Identified
spectra sharing a peptide, charge and fixed modification are clustered and a weighted-score bin-
ning algorithm emits several consensus spectra per cluster, suppressing instrument- and laboratory-

      specific batch effects; the release is 19–55× larger than existing consensus libraries (Wang et al.,
      2018). All downstream datasets are listed in Appendix D.

4                   R ESULTS

4.1                  P RETRAINING SCALING LAW

Held-out loss falls monotonically with size, at every checkpoint and at the end of training. To
separate the effects of model size N and training exposure D, we fit all 40 post-warm-up checkpoints
jointly with the additive power law of Hoffmann et al. (2022). It treats loss as separate contributions
      from finite size and finite data, and because it is the standard form in the scaling literature, our

                                                                              4
      Under review as a conference paper at ICLR 2027

      exponents are directly comparable to those reported for other modalities:

                                                 (︂ N )︂−α       (︂ D )︂−β
                                  L(N, D) = A               +  B                                          (4)
108             1010

      The fit gives A = 0.053, α = 0.14, B = 0.029, β = 0.57, log-space R2 = 0.99 (mean abso-

      lute error 1.1%). Both exponents are positive, so neither parameters nor exposure has saturated in

      the sampled regime, and the data exponent is four times the parameter exponent. Independently
of the fit, the empirical frontier (Figure 1) shows each larger model overtaking the smaller ones
as the budget grows, with 400M on the frontier at the largest budgets we trained. The fit places
the compute-optimal size beyond 400M. Compute is estimated with the 6N D proxy rather than
measured on hardware, and the fit is in-sample, with one run per size (Appendix G).

4.2   T HE LEARNED BIAS IS CHEMICALLY STRUCTURED

Iona receives neither chemical annotation nor absolute mass, so whatever it knows about chemistry
must be expressed in the learned functions bh (∆m), which we read directly from the pretrained
50M model. For each target mass difference we take the absolute deviation of bh from its median at
flanking offsets (±0.1–0.8 Da), average over heads and over the masses in a category, and compare
with 10,000 random mass sets of equal size drawn from 0–200 Da away from known masses. The

      19 amino-acid residues show a 2.72× larger deviation than random masses, the 7 common neutral
      losses 1.95× and the 5 isotope spacings 2.93×, each with Holm-adjusted p = 3 × 10−4 , while the

      negative control gives 1.00× (Figure 1, right). Without being told what an amino acid is, the model

      has placed sharp features in its attention bias exactly at the differences that connect fragments of one
peptide, a fragment to its dehydrated form, and isotopes to each other: attention between two peaks
is modulated by whether they are chemically related. Per-category statistics are in Appendix I.

      4.3   R ELATIVE VERSUS ABSOLUTE MASS

To isolate what removing absolute mass costs, we trained a matched 25M ablation in which mass
enters only through absolute m/z in the peak embedding, with no relative bias, and with corpus,
objective, schedule and hyperparameters unchanged (Appendix S). On held-out pretraining loss the
absolute variant is slightly better (0.0658 vs. 0.0688, one seed), a gap smaller than half of one model-
size doubling in our sweep (0.0073 from 25M to 50M). We therefore do not claim that relative-only
mass is superior on clean, well-calibrated data. Its advantage is robustness to mass calibration error,
which is common in practice: the single-cell acquisitions in this study carry a systematic fragment

      mass error of about +5 ppm (Appendix P). We fine-tuned both encoders identically for denoising
      and perturbed test-set m/z values (Table 25, Appendix S). A constant offset leaves the relative-only

      encoder unchanged by construction (Section 3.1), whereas the absolute variant loses up to 15.1%

      AUROC. Proportional (ppm) drift also stretches mass differences and so affects both designs, yet
the relative-only model degrades 5–9× less. Relative-only mass thus gives up a small amount of
pretraining fit in exchange for substantially greater robustness to miscalibrated or cross-instrument
data.

      4.4   D OWNSTREAM SCALING LADDER

We evaluate the pretrained encoders on five downstream tasks, ordered from closest to the pretrain-
ing objective to furthest from it. Denoising labels each peak as a fragment or as noise. Retrieval
embeds spectra so that those of the same peptide lie together. Chimera decomposition assigns the
peaks of a mixed spectrum to the peptides that produced them, and chimericity detects whether a
spectrum is mixed at all. DIA precursor prediction identifies which precursors lie in an isolation
window. We also test de novo sequencing, which reads the peptide directly from the spectrum, at a
single size.
To adapt the encoders to these tasks we use four protocols, each with a single recipe applied iden-
tically at every size (Figure 2, Table 1; heads and recipes in Appendix E). A frozen probe keeps
the encoder fixed and trains only a task head on its per-peak outputs or pooled embedding. Fine-
tuning also updates the encoder, at a lower learning rate than the head. Contrastive specialization
      fine-tunes the encoder so that spectra of the same peptide embed together (Khosla et al., 2020), and

                                                         5
      Under review as a conference paper at ICLR 2027

                                                             IONA-50M                    IONA-100M                     IONA-200M                 IONA-400M             fit

                                              (a) Denoising loss                                        (b) Reducible loss                             (c) Retrieval

                                                                          reducible loss L − EN
                                       0.38                                                                    β = 0.46 ± 0.04

                 denoising test loss
                                                                                                                                                 0.7
0.05
                                       0.36

                                                                                                                                         MAP@R

                                                                                                                                                 0.6
0.34
                                                                                           0.02
0.32
                                                                                                                                                 0.5
0.01
                                       0.30
10k        100k      500k                                 10k          100k       500k                   10k        100k       500k
pretraining steps                                         pretraining steps                               pretraining steps

                                              (d) Synthetic AUROC                                       (e) Synthetic F1                               (f) HCT116 F1
1.000                                                                                      +.000               0.8
                                                                                                               +.017
0.9
                                  0.975                                                                                +.017
                                                                                                                                                 0.7
+.028
                                  0.950                                                           0.8
0.6
                                  0.925
0.7
0.900                                                                                                          0.5
                                                                                                  0.6
25   50   100 200 400                                    25    50     100 200 400                        25   50   100 200 400
encoder size (M params)                                   encoder size (M params)                        encoder size (M params)

                                                                 IONA, fine-tuned (3 seeds)                                 random-init backbone, fine-tuned
IONA, frozen encoder                                       peak statistics

      Figure 2: Downstream scaling ladder. Top a,b: fine-tuned denoising test loss against pretraining

      steps per size with the fit of Eq. 5 (dotted) and the reducible loss L − EN on log–log axes. Top c:
contrastive retrieval MAP@R against pretraining checkpoint and size. Bottom: chimera decompo-
sition against size: synthetic detection AUROC, synthetic assignment F1 with adjacent-size paired
∆, and HCT116 F1; fine-tuned versus frozen with random-backbone and peak-statistics references.

Table 1: Scaling ladder table. Fine-tuned (FT) rows are seed means (3 seeds unless noted); frozen
rows are single fits.

       Task                                         Metric                                              25M        50M         100M     200M            400M      Control

       Pretraining                                  held-out loss, 540k steps                       0.0688         0.0615      0.0583   0.0549         0.0543     –
Denoising, FT                                test AUROC, 540k encoder                           –            0.936       0.943    0.946          0.945     from scratch 0.882–0.898
Denoising, FT                                loss floor EN of Eq. 5                             –           0.3125      0.2955   0.2892         0.2906     –
Retrieval, contrastive                       MAP@R, 220k encoder                                –            0.657       0.665    0.658          0.703     random init ≈ chance
       Decomposition, FT                            synthetic F1                                     0.851          0.879      0.896    0.913           0.913     random backbone 0.716
Decomposition, FT                            HCT116 F1                                        0.657          0.692      0.701    0.757           0.767     random backbone 0.643
DDA chimericity, FT                          mean project AUROC                               0.832          0.846      0.859    0.862           0.872     random init 0.727
       DIA precursors, FT                           bin AP                                           0.698          0.716      0.728    0.739           0.748     random init 0.533
Reranking, 8 runs                            net PSM gain over null                             –           +1.3%          –        –           +2.5%      null −0.1 to +0.3%
Peak selection                               peptides, % of original                            –             68.2       68.6     73.7            75.2     matched top-k 63.5–69.5

trains a peptide encoder (the student) to map sequences into the same space. Every task also has a
random-initialization control, which uses the same architecture and recipe without pretraining.
Denoising. Each peak is either a fragment of the analyzed peptide or noise. Fine-tuning a per-peak
head for four epochs from pretraining checkpoints between 10k and 540k steps, pretraining adds
about +0.05 AUROC at every size over the same architecture from scratch; a 10k-step checkpoint
(2% of pretraining) already recovers most of the gain, and gains flatten after about 330k steps (Ap-
pendix J). AUROC rises with size to 200M (0.946) and is marginally lower at 400M (0.945; seed
SD 0.0005). The test loss gives a cleaner statement: across 29 (size, checkpoint) points,

                                              L(N, S) = EN + B (S/105 )−β ,                                             β = 0.46 ± 0.04, R2 = 0.997,                                   (5)

with one power law in pretraining steps S shared by all sizes and one floor EN per size (Table 1).
The pretraining benefit therefore transfers with a single exponent regardless of size, while size enters
only through the floor, which improves to 200M and not beyond. Fitting without the 540k checkpoint
      predicts it to within 0.002 at every size.

                                                                                                                 6
      Under review as a conference paper at ICLR 2027

Table 2: De novo sequencing on the nine-species validation split after one epoch of encoder-decoder
training on MassIVE-KB, from pretrained or random initialization. Results on the full benchmark
are in Table 26.

                         Encoder                 AA precision    AA recall   Peptide recall

Iona-50M, pretrained        0.809         0.810         0.675
                         Iona-50M, random init       0.547         0.547         0.398

Retrieval. Retrieval asks whether spectra of the same peptide land close together in embedding
space, which is the basis of spectral library search and clustering. Contrastive fine-tuning only
works on top of pretraining; run from random initialization, identical contrastive training stays at
chance at every size (MAP@100 about 0.01 versus 0.34–0.41), suggesting that a contrastive loss
alone cannot find peptide identity in raw spectra. From a pretrained encoder, retrieval improves
steadily as pretraining progresses and levels off after about 40% of it, so most of what retrieval

      needs is learned early. Across sizes, MAP@R is flat from 50M to 200M (0.66) and rises at 400M
      (0.70). Checkpoint curves, seeds and recipes are in Appendix K.

Chimera decomposition. Co-isolated peptides produce chimeric spectra that are identified at half
the rate of clean ones (Houel et al., 2010; Michalski et al., 2011); the useful output is a per-peak
assignment of fragments to the two sources. With one recipe (60,000 exposures, 40k synthetic
MSConsensus mixtures then 20k half-real, three seeds), fine-tuned Iona detects two-component

      mixtures with AUROC 0.994–0.998 at every size against 0.913 for an intensity-split heuristic, and
      assignment F1 scales cleanly: synthetic F1 rises from 0.851 at 25M to 0.913 at 200M with paired

      adjacent-size gains of +0.028, +0.017, +0.017, then saturates (+0.000 to 400M), while F1 on

      1,376 search-corroborated HCT116 pairs rises through every size from 0.657 to 0.767. A random-
initialized 200M backbone that keeps only the pretrained bias table reaches 0.716, and the fine-
tuning gain over frozen encoders grows with size on real data (+0.087 at 25M to +0.168 at 400M).
Limits: synthetic mixtures come from the pretraining source, only three HCT116 acquisitions con-
tribute real pairs, and on an external HEK set (200M) the advantage over the random backbone
vanished (Appendix R).

      Chimericity and DIA precursors with fine-tuning. Two further benchmarks fine-tune every size
with one recipe (one seed each; Appendix U). Detecting chimeric DDA spectra across 101 human
PRIDE projects split by project, mean test-project AUROC rises monotonically from 0.832 at 25M
to 0.872 at 400M, against 0.834 for CasanovoTL (Sanders et al., 2025) fine-tuned with the same
head and recipe. Predicting which precursors lie in a DIA isolation window (104 charge-by-m/z
bins, HeLa runs at 5–25 Da windows) gives the cleanest scaling in the ladder, AP 0.698 to 0.748 in
steps of about 0.01, against 0.657 for fine-tuned CasanovoTL.
Reading the ladder. Real-data tasks keep improving up to 400M, and on DDA chimericity and
DIA precursor prediction, performance tracks held-out pretraining loss across all five sizes (Pearson
r = −0.98 for DIA AP and −0.97 for DDA AUROC), so lower pretraining loss translates into
downstream gains. The denoising floor and synthetic decomposition saturate at 200M. These are the
tasks closest to the pretraining objective, both use consensus-derived data, and pretraining loss itself
barely changes between 200M and 400M (0.0549 vs. 0.0543).
De novo sequencing. We attach a Casanovo-style autoregressive decoder (Yilmaz et al., 2024) to
Iona-50M and train the encoder-decoder for one epoch on MassIVE-KB (Wang et al., 2018), from
pretrained and from random initialization. Pretraining raises validation peptide recall from 0.398
to 0.675 on the yeast evaluation split of the nine-species benchmark (Tran et al., 2017) (Table 2);
across the full benchmark the pretrained model also exceeds the released Casanovo v5 model in
mean peptide recall (0.683 vs. 0.620; Appendix T).
Performance comes from pretraining. Every task carries a control with the same architecture
and recipe but no pretraining, and every control falls far behind: denoising from scratch is about
0.05 AUROC lower at every size, contrastive retrieval from random initialization stays at chance,
de novo peptide recall falls from 0.675 to 0.398, the median spectral angle of fragment-intensity
prediction falls from 0.91 to 0.83 (Appendix N), a randomly initialized 25M encoder is no better
than a head with no encoder on DDA chimericity (0.727 vs. 0.733) and DIA precursors (0.533 vs.
      0.532), and a random backbone on decomposition reaches F1 0.716 against 0.913. The gain also

                                                         7
      Under review as a conference paper at ICLR 2027

(a) Spectrum retrieval                                                                             (b) PSM rescoring

                                                                                         additional PSMs at 1% FDR (%)
seen unseen                                                                                                        8 runs HCT116,
18 unseen
                    1.0
                                                                               .92                                       6                                     +5.8%
.87
                                                                 .79
0.8                                                      .77
                             .71 .73

            MAP@R
                                                             .68       .60
                                .65
4
                    0.6                        .53
                                                  .55   .52
                                                                         .52
.47                                                                                 +2.6%

0.4
                                                                                                                         2     +1.3%                                   +1.6%
+0.7%
                                                                                                                                       +0.5%
                    0.2                  .17

                                           .02                                                                           0
0.0
                          MS-contr.        HEK            yeast          yeast                                               search rich search rich search rich
100k test       low-res       9-species         20k
                                                                                                                               Iona-50M        Iona-400M       Iona-400M

Iona-400M contrastive             GLEAMS                                                       + Iona embedding           + shuffled null
Iona-400M first stage             binned cosine

Figure 3: Left: spectrum retrieval MAP@R (same modified peptide and charge) on the in-
distribution test set and four unseen benchmarks for contrastively fine-tuned Iona-400M, its first-
stage model, GLEAMS and binned cosine at its better bin width; Iona values are 3-seed means
except mouse and human (validation-selected seed). Right: additional PSMs at 1% FDR from Iona
embedding features versus the shuffled-embedding null, by cohort, feature set and encoder size.

arrives early and largely without adaptation: a 10k-step checkpoint (2% of pretraining) recovers
most of the denoising benefit, and the frozen 400M encoder with an MLP head already matches the
frozen supervised Casanovo encoder on chimericity (Section 4.5).

4.5   S IMPLE FINE - TUNING REACHES SPECIALIZED MODELS

We next explore what simple fine-tuning of Iona achieves against specialised systems built for each
task. Retrieval. Contrastive specialisation of Iona-400M reaches MAP@R 0.868 on its own distri-
bution, far above GLEAMS (Bittremieux et al., 2022) (0.646) and cosine on 0.1 Da bins (Stein &

      Scott, 1994) (0.729). On unseen data the picture is mixed (Figure 3, left): Iona leads on nine-species
      human (0.876 versus 0.841 and 0.809), is level with GLEAMS on mouse (0.846 versus 0.834, both

      below binned cosine at 0.916), and loses on high-resolution yeast (0.600 versus 0.770 and 0.916)

      and, badly, on low-resolution ion-trap HEK spectra (0.170 versus 0.530 and 0.554). Contrastive
fine-tuning on one acquisition distribution narrows the embedding, whereas the frozen encoder with
ABTT post-processing (Mu & Viswanath, 2018) transfers to yeast better than any fine-tuned model
(0.71, Appendix H). The peptide student trained against this model identifies peptides with no mass
filter for 92% of in-distribution and 93% of unseen mouse queries, against 20% and 24% for yHydra
(Altenburg et al., 2026) (Appendix L).

      Fragment intensities. Given only a peptide’s theoretical fragment masses, fine-tuned Iona-200M
and 400M reach a median spectral angle of 0.909 on the Prosit 2020 HCD holdout, matching the
Prosit RNN (Gessulat et al., 2019) though below Prosit Transformer (Ekvall et al., 2022) (Ap-
pendix N).

      Chimericity against Casanovo. We compare Iona-400M with the Casanovo v5.2.0 encoder (Yil-

      maz et al., 2024), the supervised proteomics encoder used as a foundation model by Sanders et al.

      (2025), under one protocol (same top-512 peaks, pooling, MLP head, three head seeds, validation-
only selection, and search-derived labels: positive if two peptides are accepted at q ≤ 0.01). The
primary endpoint is the mean within-acquisition AUROC over four test acquisitions from a differ-
ent day, column and a human–yeast mixture, with paired block-bootstrap intervals. Both pretrained
encoders are far above hand-crafted baselines (0.660–0.688; Figure 4). Frozen, Iona-400M matches
or slightly exceeds Casanovo (0.811 versus 0.802, +0.009). Under equal-data-budget adaptation the
gap opens: fully fine-tuned Iona reaches 0.854 against 0.820, ∆ = +0.033 [+0.031, +0.036], on
      every test role. 400M was chosen post hoc, and the frozen sweep over all sizes is in Appendix Q.

                                                                                     8
      Under review as a conference paper at ICLR 2027

(a) T1: HeLa replicate                  (b) T1b: HeLa, other day                 (c) T2: human–yeast mix
                                    1

             True positive rate
                                  0.75

                                   0.5
AUROC                                    AUROC                                      AUROC
                                                                     0.857                                    0.908                                      0.836
0.819                                    0.876                                      0.802
                                  0.25                               0.811                                    0.855                                      0.797
0.808                                    0.855                                      0.785
                                                                     0.704                                    0.719                                      0.678
0.695                                    0.664                                      0.659
                                    0
0     0.25    0.5        0.75       1   0        0.25       0.5   0.75       1   0      0.25     0.5     0.75           1
False positive rate                        False positive rate                    False positive rate
Iona-400M, FFT                       Iona-400M, frozen + MLP                  Peak statistics (HGB)
                                                Casanovo v5.2.0, FFT                 Casanovo v5.2.0, frozen + MLP            Binned spectrum (HGB)

Figure 4: Real-spectrum chimericity (60k labels): ROC curves of Iona-400M and the supervised
Casanovo v5.2.0 encoder, frozen with an MLP head or fully fine-tuned (FFT) under equal budgets,
with two hand-crafted baselines. Curves average over acquisitions and three head seeds; legend
values are the mean within-acquisition AUROC.

      Small molecules. To test whether the recipe carries beyond proteomics, we pretrained the same ar-

      chitectures on 25.2M unlabelled small-molecule spectra with the same objective for 100k steps (Ap-

      pendix V). After contrastive fine-tuning on the MassSpecGym training fold (Bushuiev et al., 2024),
the 25M model leads open library search on the MassSpecGym test fold (Hit@1 0.943 against 0.831
for DreaMS) and on 20,000 MSnLib 2025 (Brungs et al., 2025) queries from molecules absent from
all training data (0.963 against 0.935); the proteomics-pretrained 25M model also beats DreaMS on
both (0.924 and 0.954). On MassSpecGym molecule retrieval, metabolomics-pretrained Iona-100M
reaches Hit@1 21.4% among same-formula candidates and 27.5% among same-mass candidates,
behind only FLARE (Chen et al., 2026), which is given the true molecular formula. Metabolomics
pretraining beats proteomics pretraining in Hit@1 at every size, and gains level off beyond 100M.

4.6   I ONA IN REAL IDENTIFICATION PIPELINES

Rescoring. Database search proposes candidate peptides for each spectrum, and a rescorer such

      as Percolator (Käll et al., 2007) decides which matches to accept. We give the rescorer one extra
      signal: how close each MSFragger candidate’s peptide embedding is to the spectrum’s embedding

      (Kong et al., 2017) (Appendix M). As a control, we compute the same features from a randomly

      chosen other spectrum. This shuffled null adds nothing (−0.1 to +0.3%), while Iona features add
identifications in every setting (Figure 3, right). On 18 HCT116 runs that no model saw, 400M
features raise PSMs at 1% FDR from 370,982 to 392,350, a net gain of 20,763 (5.6%) over the
null. The gain is 8,624 on a richer four-engine feature table, and 50M gives about half the 400M
gain. Shuffling target and decoy labels yields no PSMs, which rules out label leakage. Added to the
full MS2Rescore pipeline (Buur et al., 2024; Gabriels et al., 2019; Bouwmeester et al., 2021), Iona
features give a smaller net gain of 251 PSMs.
Peak selection at a matched budget. On seven Q Exactive Plus files searched with MSFragger,
MSBooster and Percolator (Yang et al., 2023), Iona-denoised spectra yield more identified peptides
than a control keeping the same number of peaks per spectrum chosen by intensity, with a margin
that grows with size (75.2% versus 69.5% of the original count at 400M; paired t-tests across files,
BH q < 0.05). Both filtered arms stay below the unfiltered originals, so this measures information
per retained peak (Appendix O).
Weak single-cell acquisitions. Where filtering does pay is single-cell proteomics, where proteins
cannot be amplified and some cells yield spectra with signal barely above the noise floor (Budnik
et al., 2018; Slavov, 2021). A per-peak head on the frozen 400M encoder, its policy fixed before
these cells were searched, cleaned four single K562 cells from an Orbitrap Astral (Guzman et al.,
2024), re-searched with an otherwise unchanged pipeline (Table 3; Appendix P). In the two low-
signal cells (fewer than 1,000 original peptides) the model recovers 37% and 60% more unique
      peptides and 20–43% more protein groups, leaves the two deeper cells within ±2%, and shows

                                                                                                 9
      Under review as a conference paper at ICLR 2027

Table 3: Single K562 cells (Orbitrap Astral, 8 Th DIA): unique peptides at 1% peptide-level q,
protein groups and pooled entrapment FDP at q = 0.01; the denoising policy was fixed before these
cells were searched (Appendix P).

            Unique peptides                    blo5run12        blo5run7         blo5run3        blo5run38     Pooled FDP

            Original search                        718             947             1,970            2,707        1.10%
Intensity floor 1% (baseline)     935 (+30.2%)   1,282 (+35.4%)   1,957 (−0.7%)    2,609 (−3.6%)     0.99%
Iona-400M denoising               984 (+37.0%)   1,518 (+60.3%)    2,009 (+2.0%)   2,694 (−0.5%)     0.88%
Protein groups, original → Iona    495 → 596      569 → 816        975 → 1,052     1,246 → 1,323

no error inflation under entrapment (Wen et al., 2025) (pooled FDP 0.88% against 1.10%). A 1%
intensity floor recovers 30% and 35% in the same cells, so the learned margin over the strongest
simple baseline is 7 and 25 points.

5   D ISCUSSION AND L IMITATIONS

Pretraining loss is not a proxy for utility. Loss scales regularly and the frontier says a larger model
would spend our compute better, yet the downstream ladder is task dependent. Fixed adaptation
budgets, the three-epoch schedule and the diversity of a consensus corpus are untested candidate
explanations for the saturating tasks; scale must be evaluated per task.

      The model learns chemistry from data alone. An encoder that never sees an absolute m/z solves
every task above, and the matched ablation shows that this costs a little pretraining fit but buys
robustness to calibration error, rather than higher accuracy on clean data (Section 4.3). How a
hybrid absolute+relative encoder compares is left for future work.

      Nothing in the recipe is proteomics-specific. The input is a set of (m/z, intensity) pairs, the

      objective is the intensity distribution over masked peaks, and pretraining uses no peptide labels,

      precursor information or annotation; the only proteomic ingredient is the corpus. Swapping in a
small-molecule corpus gives a family that leads spectral library search (Section 4.5), and even the
proteomics encoder transfers; lipidomics and MALDI remain untested.

      Domain shift and concurrent work. Contrastive fine-tuning produced an embedding that loses to
      binned cosine on external and low-resolution data while the frozen encoder transfers better, which

      points to the adaptation recipe. The concurrent InstaNovo-FM trains one 89.5M absolute-mass

      encoder on a larger annotated corpus; a same-protocol comparison is the obvious next experiment
(Appendix J).

Limitations. One pretraining run per size; hyperparameters tuned only at 50M; the absolute-mass

      ablation is one seed at 25M with synthetic test-time drift; no alternative self-supervised objective
      was compared at equal compute; the compute-optimal size beyond 400M is extrapolated from the

      fit and not verified by an IsoFLOP sweep; contrastive retrieval transfers poorly to external and low-

      resolution data.

6   C ONCLUSION

We trained the first size-swept family of self-supervised mass spectrometry foundation models and
fitted the first scaling law for the modality; the compute-optimal model lies beyond our 400M en-

      coder, so we aim next to train Iona beyond 1B parameters. With simple fine-tuning, one encoder sur-
      passes a supervised proteomics encoder on real chimeric spectra, matches Prosit and MS2Rescore,

      and improves rescoring and single-cell denoising, and random-initialisation controls show that this

      comes from pretraining. With no absolute mass and no annotation, the same recipe learns chemical
structure from data and carries over to small molecules.

E THICS STATEMENT

All data are public cell-line proteomics datasets (HeLa, HEK293, HCT116, K562, yeast, mouse)
cited by accession in Appendix D, public small-molecule spectral libraries and corpora (Ap-
      pendix V), plus local cell-line acquisitions; no patient-derived or personally identifiable data were

                                                                  10
      Under review as a conference paper at ICLR 2027

      used. The models predict properties of spectra and carry no foreseeable dual-use risk beyond exist-
ing proteomics software.

R EPRODUCIBILITY STATEMENT

All code used to generate Iona and the evaluations are available at
https://anonymous.4open.science/r/iona-7E82/ Pretraining exports are in Anonymous HF, links
provided in the supplementary; configurations in Appendix C; recipes in Appendix E; accessions
and splits in Appendix D. The chimera experiments were frozen before test inference with integrity

      manifests. Checkpoints are released under Apache-2.0 and the corpus under CC BY 4.0.

      AI USE STATEMENT
Large language model tools were used to edit and polish the text of this manuscript. All experiments,
analyses, results and claims were designed, executed and verified by the authors, who take full
responsibility for the content.

      A    A PPENDIX

∆m3
∆m2
∆m1
?
                                            ?

                                                           ?
                          Input                                         ?             ?

pairwise
                                                                                             ∆mij

Peak tokens        I1   [M]   I3   I4   [M]    I6   [M] [M]   I9   [M]

Iona encoder

             Predicted intensity
of masked peaks

Figure 5: Iona architecture and pretraining objective. Each of up to 512 peaks becomes a token
carrying its log-normalised intensity Ii ; for about half of the peaks the intensity is replaced by a
learned mask token [M]. Peak masses mi never enter the token embeddings: each pairwise dif-
ference ∆mij = mi − mj is expanded in Fourier features and mapped to a per-head bias on the
attention logits, shared across layers (Section 3.1). The encoder predicts how intensity is distributed
over the masked peaks (Section 3.2).

B    M ODEL - SIZE CENSUS OF THE FIELD

The census (Table 5) was compiled on 18 September 2026 from 420 sources and covers neural mod-
      els trained primarily on mass-spectrometry data (MS/MS, MS1, GC-MS, MALDI). Of 33 models

                                                           16
      Under review as a conference paper at ICLR 2027

      with numeric sizes, the median is about 64M parameters and the range is 1.3M–400M: 6 models
below 10M, 9 between 10M and 50M, 7 between 50M and 100M, 9 between 100M and 200M, none
between 200M and 350M, and 2 above 350M. Both models above 200M were trained on simulated
spectra: MassGenie (Shrivastava et al., 2021) (about 400M, in-silico spectra from ZINC) and Spec-
TUS (Hájek et al., 2026) (354M, synthetic pretraining then NIST20 fine-tuning). The largest model
trained end-to-end on experimental MS/MS is InstaNovo+ at 170M (Eloff et al., 2025); the largest
self-supervised model on experimental spectra with a stated size is DreaMS at 116M (Bushuiev
et al., 2026). Corpus size and model size are decoupled: InstaNovo-FM trains on 185M PSMs
(from 1.63B MS2 spectra) at 89.5M parameters, PRISM on 1.2B spectra at an undisclosed size.

      Iona-400M therefore ties the all-time field maximum and is 2.3× the experimental-data record; the
      200M→400M step of our sweep crosses a regime no published spectrum model has occupied.

Table 4: Representative spectrum models (Yilmaz et al., 2024; Eloff et al., 2025; Lapin et al., 2025;
Bushuiev et al., 2026; Enveda Biosciences, 2024; Waele et al., 2025; Nieuwoudt et al., 2026); full
census in Appendix B. Iona is the only model with relative mass alone and the only size sweep above
15M parameters.

                  Model                Params        Objective (training data)                 Mass encoding          Size sweep

                  Casanovo             47M           supervised de novo (30M PSMs)             absolute               no
InstaNovo / +        95M / 170M    supervised de novo (PSMs)                 absolute               no
Pairwise Attention   48M           supervised de novo (PSMs)                 absolute + relative    no
                  DreaMS               116M          masked m/z + RT order (GNPS)              absolute + relative    no
PRISM                undisclosed   masked peak masses (1.2B spectra)         absolute (tokens)      no
Maldi Transformer    1.7–14.8M     peak shuffling (MALDI-TOF)                absolute               4 (≤15M)
                  InstaNovo-FM         89.5M         masked reconstr. (185M PSMs)              absolute               2 (confounded)

                  Iona (ours)          26M–396M      masked intensity KL (100M cons.)          relative only          5 sizes

Table 5: Spectrum models with disclosed or computable parameter counts (S = stated, C = computed
from configuration, B = benchmark or secondary source). FM = self-supervised foundation model;
DeNovo = supervised sequencing; Gen = small-molecule generative or similarity model.

      Model                                     Params                        Class    Domain / data                                   Year      Conf.
MassGenie                                 ∼400M                         FM       small molecules; 21M in-silico spectra          2021      S
SpecTUS                                   354M                          FM       GC-MS; synthetic pretraining + NIST20           2025      S
      FRIGID                                    182M                          Gen      small molecules (decoder over frozen encoder)   2026      S
InstaNovo+                                170M                          DeNovo   proteomics; experimental PSMs                   2025      S
      LSM1-MS2                                  137–205M                      FM       small molecules; >100M spectra (commercial)     2024      C
MS-GPT                                    150M                          Gen      small molecules                                 2026      S
MS2Mol / MS-BART / TTT-BART               ∼139M                         Gen      small molecules; BART-base                      2023–25   B
      DreaMS                                    116M                          FM       small molecules; GNPS                           2025      S
MSBERT                                    116M total (13M encoder)      FM       small molecules; GNPS/MoNA                      2024      C
      InstaNovo                                 95M                           DeNovo   proteomics; MassIVE-KB                          2025      S
InstaNovo-FM                              89.5M                         FM       proteomics; 1.63B MS2, 185M PSMs                2026      S
IDSL MINT                                 80M                           FM       small molecules                                 2024      S
      AdaNovo                                   66M                           DeNovo   proteomics                                      2024      B
Pairwise Attention                        48M                           DeNovo   proteomics                                      2025      S
      Casanovo v2                               47M                           DeNovo   proteomics; MassIVE-KB                          2024      S
π-HelixNovo                               47M                           DeNovo   proteomics                                      2024      B
π-PrimeNovo                               ∼32M                          DeNovo   proteomics                                      2025      C
      Maldi Transformer                         1.65 / 3.27 / 6.92 / 14.84M   FM       MALDI-TOF                                       2025      S
NovoB                                     ∼12M                          DeNovo   proteomics                                      2024      S
      CoSpred                                   ∼7M                           FM       proteomics; 7M spectra                          2025      S
PointNovo                                 4.8M                          DeNovo   proteomics                                      2021      B
      GLEAMS                                    1.7M                          Gen      proteomics; siamese CNN                         2022      C
MS2DeepScore                              1.3M                          Gen      small molecules                                 2021      S
PRISM, pUniFind, LSM-MS2 (2025), MS1-MPM undisclosed                    FM       large corpora                                   2024–26 U

C       M ODEL FAMILY AND CORPUS

Table 6 gives the configuration of each size, and Figure 6 the distribution of spectrum lengths in the
corpus.

MSConsensus-100M. The full MSConsensus corpus holds 110,209,043 consensus MS/MS spec-
tra built from 1.01 PB of raw data in 1,500 PRIDE repositories. Identified spectra sharing a (peptide,
charge, fixed modification) key are clustered and a weighted-score binning algorithm (WSBIN)
emits 5–100 consensus spectra per cluster; each consensus peak’s m/z is the intensity-weighted
      mean of the contributing peaks in a bin and its intensity a trimmed mean scaled by the bin’s weighted

                                                                        17
      Under review as a conference paper at ICLR 2027

Table 6: The Iona family parameter counts. All sizes use 256 Fourier frequencies log-spaced from
10−3 to 190 cycles per Da, a 32-unit per-head bias network, dropout 0.1, feed-forward width four
times the hidden size, and a 512-peak input cap.

                                       Model                     Parameters       Layers        Hidden          Heads             FFN

Iona-25M               25,616,393                 8           512               8          2,048
Iona-50M               49,813,771                10           640              10          2,560
                                       Iona-100M             100,785,291                13           800              10          3,200

                                       Iona-200M             202,858,513                16         1,024              16          4,096
Iona-400M             395,525,141                20         1,280              20          5,120

                                                                                                      ≤ 128: 18.47% coverage
≤ 256: 65.62% coverage
                                                                                                      ≤ 512: 92.23% coverage
≤ 1024: 99.03% coverage

                                                 Density

128     256           512                               1024
                                                                         Sequence length per spectrum

      Figure 6: Distribution of spectrum lengths in MSConsensus-100M. Vertical lines show the fractions

      of spectra covered by cut-offs of 128, 256, 512 and 1,024 peaks; 512 covers 92.23%.

support. The machine-learning release used here holds 100M training, 1M validation and 1M test
spectra (Parquet, 190 GB) with m/z and intensity arrays, precursor charge (1–7, mean 2.66) and
peptide string; spectra contain 1–5,505 peaks (median 207, mean 257). The full release on Harvard
Dataverse additionally carries per-peak ion annotations with confidence tiers, provenance metadata
(instrument, vendor, species, source accession) and the msz random-access container. Splits were
built with seed 42 and 1% validation and test fractions from the 90 source consensus files; the man-

      ifest records the SHA-256 of every shard.

D      D OWNSTREAM DATASETS AND ACCESSIONS

Table 7 lists every downstream dataset with its source and split.

Table 7: Downstream datasets. “Unseen” means excluded from the task-specific training data; over-
lap with the MSConsensus source accessions has not been audited for any row.
Use                              Dataset                                          Size                              Notes
Denoising                        ms-denoise-100k                                  8,567 test spectra                up to 512 peaks; noise ≈53% of test peaks
Contrastive stage 1              ms2-peptide-replicate-retrieval                  –                                 peptide-replicate groups
      Contrastive stage 2, retrieval   ms-contrastive-100k                              25,137 test queries               in-distribution benchmark
Retrieval (unseen)               nine-species yeast (Tran et al., 2017)           86,184 / 20,019                   high-resolution; groups ≥2, capped at 20
      Retrieval (unseen)               HEK293 low-resolution                            27,637                            1% FDR MSFragger PSMs; ion-trap MS2
Peptide student (unseen)         nine-species mouse                               19,710 queries                    high-resolution
Reranking                        psm-rerank-hek-hct116, 8 runs                    332,822 spectra                   6 HEK293 + 2 HCT116; MSFragger top-10
      Reranking (unseen)               HCT116, 18 runs                                  1,954,190 spectra                 none seen by any model
Peak selection                   PXD010540                                        7 files                           Q Exactive Plus
Single cell                      PXD070201                                        4 + 4 confirmation cells          K562 and HeLa; Orbitrap Astral, 8 Th DIA
      Chimericity                      PXD045500, PXD037985, local HCT116               60k train; 4 primary test acq.    Exploris 480 and Fusion Lumos
Decomposition                    MSConsensus mixtures; HCT116 pairs               5,000 synthetic; 1,376 real       search-corroborated pairs
      Intensity prediction             Prosit 2020 HCD (Gessulat et al., 2019)          9.9M / 2.8M / 1.42M               published splits

E      A DAPTATION RECIPES AND TASK HEADS

Denoising. We fine-tune with a per-peak MLP head (width 512) for 4 epochs at learning rate
      2 × 10−4 and effective batch 12, with the encoder at half the head’s learning rate. We chose this

                                                                                   18
       Under review as a conference paper at ICLR 2027

       setting with a 216-configuration search at 50M and used it unchanged at every size; from-scratch
runs use the same learning rate for encoder and head. Each point is the mean of three seeds (five for
50M at 540k steps), which vary the head initialisation, data order and dropout.

Contrastive spectrum embedding. The spectrum embedding is a projection of the mean-
and max-pooled per-peak outputs. We train it with a supervised contrastive loss (temperature
0.002, learning rate 10−4 ) on batches of 64 peptides with 4 replicate spectra each. Training
has two stages: the replicate corpus first (24 epochs at 50M, 12 at 400M), then one epoch of
ms-contrastive-100k. We report the seed with the best validation MAP@R; for 400M this
is seed 0 (0.8639, against 0.8629 and 0.8634 for the other seeds).

Peptide student. A 4.8M-parameter transformer encoder (4 layers, width 256, 8 heads) with one
token per residue; modification masses enter as Fourier features on the modified residues, and a

       charge embedding is added to every token. Mean and max pooling feed an MLP into the teacher’s
       2,560-dimensional embedding space. The student minimises the L2 distance to the frozen 400M

       teacher’s normalised spectrum embedding on ms-contrastive-100k (experimental spectra,

       replicate-corpus peptides excluded) for 3 epochs with AdamW (learning rate 10−3 , batch 64), keep-
ing the checkpoint with the best validation loss; three seeds.

       Reranking. Five features per candidate (cosine, margin to best other, rank, within-spectrum z-
score, top-2 gap). Per-run linear rescorer, 3-fold cross-validation by spectrum, iterative target/decoy
labels; PSMs at 1% FDR counted over runs. MS2Rescore v4.0.2 with default MS2 PIP and DeepLC
features for the external comparison. Shuffled-embedding null: the same features computed with a
random other spectrum’s embedding.

Chimericity classification. Both encoders receive the top 512 peaks by intensity sorted by m/z;
embedding is the masked mean of per-peak outputs (Casanovo’s global token excluded). Heads:
MLP with hidden width 512, or a linear probe; three head seeds; validation-only selection on a HeLa
replicate and a mouse IP run. Adaptation: 60,000 exposures, effective batch 64, learning rate from
{10−5 , 5×10−5 , 2×10−4 } selected on validation (Iona 5×10−5 , Casanovo 2×10−4 ); Iona keeps its

       pretrained mass-bias network frozen as a lookup table. Labels: MSFragger 4.4.1 DDA+ search with
       Percolator, positive if ≥ 2 distinct accepted peptide backbones at selection q ≤ 0.01, negative

       if exactly one. Uncertainty: paired moving-block bootstrap (100 retention-time-consecutive scans,

       1,000 resamples, identical resampled scans for both models and all seeds).

       Chimera decomposition. Detection head and a per-peak two-slot assignment head; 60,000 expo-
sures (40k synthetic then 20k half-real), encoder learning rate 5 × 10−5 , heads 10−3 , batch 32, seeds
17/29/43, checkpoint and decoding selected on validation, test cohort frozen before inference. The
random-backbone reference is a 200M architecture with a random encoder that keeps the pretrained
mass-bias table.

Intensity prediction. Each peptide is converted to its theoretical b/y-ion ladder with a peptide-
agnostic prior intensity; a head scores each ion from its encoder representation plus embeddings
of the ion slot, precursor charge and normalised collision energy; softmax over ions, reported in
Prosit’s 174-slot layout normalised to the base peak; Prosit’s masked spectral-distance loss, three
epochs.

Single-cell denoiser. Frozen Iona-400M, per-peak head trained with synthetic negatives (injected

       uniform and mass-randomised peaks drawn from the real peak m/z distribution). Policies: Iona-
       soft, intensity attenuation by (1 − pnoise )λ with λ = 0.1; Iona-hard, removal at pnoise > 0.95;

       selected on two separate cells and frozen before the confirmation cells.

F    M ETRICS

MAP@R (Musgrave et al., 2020): for a query with R relevant items in the gallery, average precision
is computed over the top R retrieved items and averaged over queries; relevant means the same
       modified peptide and charge. Hit@1: fraction of queries whose top-ranked candidate is the true

                                                         19
       Under review as a conference paper at ICLR 2027

       peptide. Denoising AUROC/AUPRC: pooled over all peaks of the test split with noise as the
positive class (AUPRC of a random classifier is about 0.53). Chimericity AUROC: computed
within each acquisition and averaged with equal weight. Decomposition F1: macro F1 of the two-
slot assignment over the better slot permutation; on HCT116, over exclusively supported fragments.
Spectral angle: 1 − π2 arccos(ŷ · y) on L2-normalised intensity vectors.

       G        P RETRAINING AND SCALING ROBUSTNESS

       The fit of Eq. 4 has A = 0.05294, B = 0.02878, α = 0.1375, β = 0.5709 and log-space R2 =

       0.9886 over 40 checkpoints. Compute is estimated with the 6N D proxy rather than measured on
hardware. Each size is a single pretraining run (one seed), and every size uses the hyperparameters
tuned at 50M, as is common in scaling studies (Kaplan et al., 2020; Hoffmann et al., 2022); per-
size tuning could only lower the other sizes’ losses, so their fitted losses are upper bounds. The 40
points are 8 checkpoints from each of the 5 runs, so points from the same run are correlated, and a
checkpoint taken partway through one cosine schedule is not equivalent to a separate run trained to
that budget.

H        Z ERO - SHOT BEHAVIOUR OF THE FROZEN ENCODERS

                     ms-contrastive-100k test (in distribution)                  Nine-species yeast 20k (unseen)

0.8         400M       100M       best layer + ABTT                          best layer, raw
                           200M       50M        best layer, raw                            best layer + ABTT                                       0.71
0.65                      0.63
                                                                                          0.60                           0.61
0.6

       MAP@R

                                                                                                        0.42
0.4

               0.2

0.0
                     10k      120k      220k      330k     430k      540k          20
                                                                                      k
                                                                                                  20k           2   0k           40k          20
                                                                                                                                                k
                                                                                                                                                           30
                                                                                                                                                             k
Pretraining steps                           @2            @2            @2               @5          @2           @4
                                                                              M           0M            0M               0M            0M           0M
                                                                            50        10              20            20               40        40

Figure 7: MAP@R of frozen encoders with no task training, best layer raw (dashed lines, grey bars)

       versus best layer after all-but-the-top (ABTT) post-processing (solid lines, blue bars). Left: every
       size at every pretraining checkpoint on the in-distribution test set. Right: the encoders scored on

       unseen yeast.

       Table 8 gives the best layer and D for each encoder. The raw pooled embedding is dominated by a

       few directions that encode spectrum-level nuisance factors; projecting them out raises MAP@R by

       1.3–2.5× for every encoder. In distribution, the frozen 400M encoder reaches 0.660, well above ev-
ery smaller size (at most 0.435). On unseen yeast the frozen 400M encoder with ABTT (0.709) beats
every contrastively fine-tuned model (at most 0.656 on any seed), though not GLEAMS (0.770).

       I       L EARNED BIAS STATISTICS

       The enrichment analysis of Section 4.2 uses the final checkpoint of Iona-50M: residues 2.72× (19
       targets, 95% CI of the known mean 1.37–1.62 versus random 0.49–0.62), neutral losses 1.95× (7

       targets), isotopes 2.93× (5 targets), random-vs-random 1.00×.

J       D ENOISING DETAILS

Figure 8 and Table 9 give denoising performance for every size and checkpoint, Table 10 the fit of
       Eq. 5, and Table 11 frozen-probe comparisons with other encoders.

                                                                     20
       Under review as a conference paper at ICLR 2027

Table 8: Zero-shot retrieval MAP@R of frozen encoders (size@pretraining steps). In-distribution
rows show each size at its best checkpoint; every checkpoint is in Figure 7. ABTT statistics (mean
and top-D principal components) are fitted on training spectra only: the ms-contrastive-100k
train split for the in-distribution and mouse rows, and 25,000 spectra from the eight other species for
yeast. The layer and D are the best on each benchmark’s test set, so ABTT values are upper bounds.

           Benchmark                               Encoder          Raw, final layer         Raw, best layer                          ABTT, best layer     Layer, D

in-distribution                         50M@220k              0.112                                          0.208              0.401           block 8, 64
           in-distribution                         100M@120k             0.108                                          0.182              0.399           block 10, 64

           in-distribution                         200M@120k             0.084                                          0.187              0.435           block 13, 64
in-distribution                         400M@330k             0.167                                          0.429              0.660           block 16, 128

           mouse 20k                               400M@220k             0.380                                          0.538              0.688           block 15, 128
mouse 20k                               400M@330k             0.390                                          0.555              0.703           block 14, 128

           yeast 20k                               50M@220k              0.316                                          0.385              0.602           block 7, 128

           yeast 20k                               100M@220k             0.153                                          0.178              0.421           block 10, 128
yeast 20k                               200M@220k             0.224                                          0.328              0.609           block 12, 128
yeast 20k                               200M@540k             0.221                                          0.339              0.654           block 12, 128
yeast 20k                               400M@220k             0.355                                          0.510              0.709           block 14, 128
yeast 20k                               400M@430k             0.286                                          0.381              0.634           block 9, 128

                                                                                                                        0.95
0.94

                    Denoising Test AUROC                                                         Denoising Test AUPRC
0.93                                                                         0.94
Parameters
                                           0.92                              50M                                        0.93
100M
                                                                             200M
0.91                              400M                                       0.92
                                                                             From scratch
0.90                                                                         0.91
0.89
                                                                                                                        0.90

                                           0.88
1018       1019          1020                                                1018     1019        1020
Cumulative pretraining compute (FLOPs)

Figure 8: Test AUPRC and AUROC of the fine-tuned denoiser against cumulative pretraining com-
pute of its encoder, one line per size.

Recipe selection. We chose the recipe from a grid of 216 configurations at 50M. Ranking the
grid by validation AUROC instead of test AUROC (or by validation AUPRC) selects the same
configuration apart from a narrower head (width 128 instead of 512), whose test AUROC differs
by 0.0001, and both rankings share the same top three.

       K       R ETRIEVAL DETAILS

Table 12 gives every method on every benchmark, Table 13 MAP@R against pretraining checkpoint
and size, and Figure 9 the random-initialisation control.

Fine-tuned      models     and     validation    selection. The  fine-tuned    400M     model
(iona-contrastive-400m) scores 0.868 in distribution and 0.596 on yeast 20k for its
validation-selected seed; another seed scores 0.656 on yeast and was not selected because that
would use the test set. The 3-seed mean on yeast 20k is 0.600.

       L      P EPTIDE STUDENT AND CROSS - MODAL IDENTIFICATION

       Figure 10 and Table 14 compare the peptide student with yHydra under three candidate windows.

                                                                                            21
       Under review as a conference paper at ICLR 2027

Table 9: Peak denoising test AUROC (mean over 3 seeds; 5 seeds at 50M/540k; 50M scratch is one
run scored on 8,584 rather than 8,567 spectra) against the pretraining checkpoint of the encoder,
and AUPRC at the final checkpoint. Seed SD is about 0.0005 except 50M/10k (0.008, real seed
variance).

                Size      scratch    10k     120k     220k        330k    430k     540k    AUPRC (540k)

50M       0.882     0.910    0.931    0.934       0.936   0.936    0.936      0.944
                100M      0.889     0.919    0.939    0.942       0.943   0.943    0.943      0.950

                200M      0.896     0.923    0.943    0.945       0.946   0.946    0.946      0.952
400M      0.898     0.923    0.941    0.944       0.944   0.945    0.945      0.952

       Table 10: Denoising loss-scaling fit, Eq. 5: weighted least squares over 29 points (4 sizes × 7–8

       checkpoints, 3–13 seeds each; weights from the standard error over seeds floored at 5 × 10−4 ).

Quantity                                                           Value
β (shared)                                                    0.46 ± 0.04
B                                                                0.021
EN , 50M / 100M / 200M / 400M              0.3125 / 0.2955 / 0.2892 / 0.2906 (each ±0.002)
R2                                                               0.997
Alternative with A N −α term                        χ2 /dof 5.5 vs 3.2; needs α ≈ 2

               Single power law in N × S                       R2 0.92, systematic residuals by size
               Held out: fit without 540k, predict 540k               within 0.002 at every size

       M    R ERANKING DETAILS

Features and rescorer. For MSFragger’s top-10 candidates we compute the cosine between the
spectrum embedding and each candidate’s peptide embedding from the student (Appendix E) and

       four within-spectrum relative features (rank, margin, z-score, top-2 gap), append them to either
       MSFragger’s scores or a rich table from four engines, train a per-run linear rescorer with 3-fold

       cross-validation, and count PSMs at 1% FDR. The shuffled-embedding null computes the same five

       features from a random other spectrum’s embedding, identical in dimension and marginal distribu-
tion but carrying no information about the match.

Figure 11 and Table 16 compare rescoring methods on the 8-run set, and Table 15 gives the net gain

       per cohort and seed.

Controls. With shuffled target/decoy labels the rescorer finds 0 PSMs at 1% FDR. The embedding
cosine alone gives AUROC 0.52–0.53 for target versus decoy (null 0.50). MS2Rescore with the

       embedding added: 128,909 against 128,658 with the null, a net +251; on the 6 HEK runs the gain
       is clean (+257 vs +6 for the null) while on the 2 small HCT116 runs the null gained more than the

       embedding (+452 vs +343), within MS2Rescore’s sensitivity to added features on those runs.

N    I NTENSITY PREDICTION

Given a peptide sequence, precursor charge and normalised collision energy, the model predicts the
relative intensities of all b- and y-ions. On the Prosit 2020 HCD holdout (Table 17), Iona-200M and
400M fine-tuned for three epochs reach a median normalised spectral angle of 0.909 (mean 0.900
and 0.902), matching the Prosit RNN (0.908 / 0.886) (Gessulat et al., 2019) and approaching Prosit
Transformer (0.927 / 0.906) (Ekvall et al., 2022), with a smaller training budget than either (Prosit
uses early stopping with a patience of 10 epochs). Since the encoder never sees a residue label, the
peptide’s identity reaches it only as the set of mass differences between its theoretical fragments.

Random-initialisation control. To test whether pretraining contributes to this task, we fine-tuned
a pretrained Iona-200M and an identical randomly initialised 200M model for one epoch on the
original Prosit 2020 HCD splits, with the same training settings. Pretraining raises the median
       spectral angle from 0.83 to 0.91 and the mean from 0.80 to 0.89 (Table 18).

                                                             22
       Under review as a conference paper at ICLR 2027

Table 11: Frozen-probe denoising against other encoders (AUPRC / AUROC), same head.

Frozen encoder         Fine-tuned (pretrained)      Fine-tuned (from scratch)
Model                      AUPRC          AUROC     AUPRC       AUROC            AUPRC        AUROC

        Casanovo 5.2.0 Orbitrap     0.874         0.795      0.877          0.803         0.867         0.778
InstaNovo-FM 0.1.0          0.890         0.840      0.897          0.856         0.840         0.683

        Iona-50M                    0.945         0.907          –           –              –             –

        Iona-100M                   0.952         0.918          –           –              –             –

Table 12: Spectrum retrieval MAP@R and Hit@1 for every method and benchmark, both bin widths

       for cosine. Iona rows are 3-seed means (yeast 20k stage-1 model: 1 seed).
Benchmark                   Method                     MAP@R         Hit@1

                       ms-contrastive-100k test    Iona-400M fine-tuned          0.868      0.914

                                                   Iona-400M stage 1 only        0.713      0.809
GLEAMS                        0.646      0.746
binned cosine, 1 Da           0.671      0.771
binned cosine, 0.1 Da         0.729      0.819
HEK293 low-resolution       Iona-400M fine-tuned          0.170      0.285
                                                   Iona-400M stage 1 only        0.017      0.044

                                                   GLEAMS                        0.530      0.684
binned cosine, 1 Da           0.554      0.746
binned cosine, 0.1 Da         0.247      0.463
nine-species yeast (86k)    Iona-400M fine-tuned          0.518      0.709
Iona-400M stage 1 only        0.474      0.685
                                                   GLEAMS                        0.676      0.820

                                                   binned cosine, 1 Da           0.790      0.892
binned cosine, 0.1 Da         0.789      0.891
yeast 20k subset            Iona-400M fine-tuned          0.600      0.784
Iona-400M stage 1 only        0.520      0.741
GLEAMS                        0.770      0.886
                                                   binned cosine, 1 Da           0.916      0.967

                                                   binned cosine, 0.1 Da         0.916      0.965

       O    M ATCHED - BUDGET PEAK SELECTION

Figure 12 and Table 19 compare the two arms at every size. The gain is concentrated in short

       peptides (+14.5 to +18.4% of the original short peptides); medium (+2.8 to +3.9%) and long
       (+0.9 to +1.2%) gains are small and mostly not significant. The largest gains are on the sparse,

       low-peak files.

P   S INGLE - CELL PILOT

Table 20 gives per-cell counts, Figure 13 the per-cell gains, and Table 21 the pooled entrapment
check.

       Mechanism check and diagnostics. On a quarantined pilot-development K562 run, repeat search,

       identity re-encode and exact injection removal all reproduce the original 2,023 peptides with iden-

       tical PSM sets, and injecting about 50% noise cuts peptides by 36.8%, so the search pipeline is
sensitive to the corruption the head is trained to find. The noise floor (median peak intensity 117–
122) and fragment mass error (+4.5 to +5.1 ppm) are identical across the four cells; the cells differ
in how much signal rises above the floor. The rescued cells are those in which MSFragger-DIA un-
derperformed Spectronaut most (2nd and 7th percentile of the 100-cell plate), and a plain intensity
floor recovers most of the same gain, so the hypothesis (untested) is that peak cleanup compensates
for engine underperformance on sparse spectra rather than recovering information the spectra lack.
       Four HeLa confirmation cells, all with more than 2,400 original peptides, changed by −1.9% to

                                                            23
       Under review as a conference paper at ICLR 2027

Random init                    0.8
                                                                  Iona pretrained
0.4

0.6

                           MAP@100
                                     0.3

                                                                                         Hit@1

                                                                                                 0.4
0.2

0.1
                                                                                                 0.2

                                     0.0                                                         0.0
                                             50M   100M    200M        400M                            50M     100M   200M   400M

                                                                             Model size

Figure 9: Identical contrastive training from the pretrained encoder and from random initialisation,

       six seeds per size, each size at its original pretraining checkpoint (50M 133k, 100M 138k, 200M
       193k, 400M 181k). This uses an earlier short recipe (temperature 0.07) scored on the replicate-

       corpus evaluation set with MAP@100 and Hit@1, so the values are not comparable with the

       MAP@R tables. From random initialisation MAP@100 stays at about 0.01 and Hit@1 at about
0.03 at every size, against 0.34–0.41 and 0.75–0.78 from the pretrained encoder.

Table 13: Contrastive retrieval MAP@R against pretraining checkpoint and size (replicate-corpus
recipe, 24 epochs, 3-seed means, ms-contrastive-100k test).

                                           Size     10k       120k                  220k               330k      430k / 540k

50M     0.447      0.627                 0.657              0.655     0.664 / 0.665
                                           100M    0.510      0.646                 0.665              0.666     0.672 / 0.671

                                           200M      –          –                   0.658                –             –
400M      –          –                   0.703                –             –

+2.8%. The pilot’s decision rule returned “inconclusive” and an extension with four more K562
cells is running.

       Q    C HIMERICITY FULL REPORT

ROC curves for every role and arm are in Figure 4 of the main text. Table 22 gives every role and
arm, Figure 14 the paired differences and label efficiency, and Table 23 the frozen sweep over all
sizes.

Pre-registered 200M analysis. Frozen + MLP: 0.764 ± 0.002, ∆ vs Casanovo −0.038 [−0.042,
−0.034]. Adapted (fixed bias, learning rate 5×10−5 ): 0.841 ± 0.013, ∆ +0.021 [+0.019, +0.023].
The 400M analysis (R1) was run under its own evaluation freeze written before any 400M adapted
test inference, with every other protocol element unchanged.

Label efficiency (400M vs Casanovo, MLP). 1k: 0.728 vs 0.747 (−0.019 [−0.023, −0.014]);
5k: 0.780 vs 0.786 (−0.006); 10k: 0.786 vs 0.794 (−0.009); 60k: 0.811 vs 0.802 (+0.009). With

       the linear probe, Iona-400M overtakes at 10k labels (+0.003 [−0.001, +0.007]). The 200M→400M
       step adds +0.066 at 1k labels.

       T3 (local HCT116 runs). Frozen: Casanovo better by 0.056 [0.023, 0.095]. Adapted: Iona-400M

       0.888 vs 0.877, ∆ +0.011 [−0.000, +0.025]. T3 includes a run with 13 positives that receives equal
weight and a run with 0 positives that is excluded.

Label-rule robustness. ∆ (frozen MLP) is +0.009 under all three label rules: selection q
≤ 0.01 (primary), ≤ 0.001 ([0.004, 0.015], three acquisitions because T1b has no positives), and
plain Percolator q ≤ 0.01 ([0.006, 0.013]). The primary rule was amended before the data freeze
from ≤ 0.001 to ≤ 0.01 because the stricter threshold is unreachable for secondary ranks in single-
run Percolator groups.

Disclosures. 400M was chosen as the main encoder after seeing the family-sweep test results on
       the same test acquisitions. Casanovo’s selected learning rate (2 × 10−4 ) is the upper edge of the grid

                                                                                    24
       Under review as a conference paper at ICLR 2027

(a) ms-contrastive-100k            (b) HEK                      (c) Nine-species mouse            (d) Nine-species yeast
1.0

               0.8

       Hit@1
               0.6

               0.4

0.2                                                                                                                         yHydra
Iona 400M
               0.0
Open       ±1.1 Da        20 ppm   Open      ±1.1 Da   20 ppm   Open       ±1.1 Da       20 ppm   Open       ±1.1 Da       20 ppm
                     search                             search                       search                            search

       Figure 10: Hit@1 of Iona peptide embeddings against yHydra under three candidate windows on

       (a) ms-contrastive-100k test (in distribution for Iona), (b) HEK293 low-resolution, (c) nine-species
mouse and (d) nine-species yeast.

Table 14: Hit@1 by candidate window (open search / ±1.1 Da / 20 ppm). Queries are the spectra
whose peptide yHydra can represent, identical for both methods; yHydra uses L2 distance (better
than cosine for it on every dataset). Our candidates are (peptide, charge) pairs, yHydra’s are se-
quences, so our lists are slightly larger. The yeast model was selected on the eight other species; the
others are the released 400M student. At 20 ppm, 24.9% of HEK and 11.9% of mouse queries have

       a recorded precursor mass belonging to a heavier isotope, which caps Hit@1 at 0.76 and 0.90.
Dataset (queries)                                                     yHydra                 Iona student

                          ms-contrastive-100k test (22,869; in distribution)             0.20 / 0.75 / 0.94        0.92 / 0.98 / 0.99

                          HEK293 low-resolution (26,628)                                 0.02 / 0.34 / 0.61        0.15 / 0.69 / 0.70
Nine-species yeast (75,476)                                    0.06 / 0.65 / 0.89        0.41 / 0.66 / 0.77
Nine-species mouse (19,710)                                    0.24 / 0.77 / 0.85        0.93 / 0.99 / 0.89

(10−5 : 0.783, 5 × 10−5 : 0.802, 2 × 10−4 : 0.808 on validation), whereas Iona-400M degrades at that
rate (0.697). Iona has about 20× more trainable parameters (395M vs 19.4M), and the Casanovo
checkpoint is v5.2.0 (Orbitrap), not the v4.0.0 checkpoint of the Casanovo Foundation paper.

R             C HIMERA DECOMPOSITION FULL REPORT

In Table 24, the 200M rows are the original six-hour frozen runs; 25M, 50M, 100M and 400M
were added later against the same frozen test cohort. On an external HEK set of 2,071 pairs evalu-
ated at 200M only, Iona’s F1 difference from the random-backbone control is −0.0072 [−0.0173,
+0.0022], a transfer failure we keep visible. No Casanovo comparison exists for this task; the
per-size runs skipped HEK and the random-backbone control; the random backbone keeps Iona’s
pretrained mass-bias table and is not fully from scratch; the synthetic mixtures come from MSCon-
sensus, the pretraining source; HCT116 labels are corroborated search-derived pseudo-labels, not
pair-level FDR. All runs use a fixed 60k-exposure budget, so these are fixed-budget comparisons,

       not convergence claims.

Synthetic mixtures. Source spectra are one shard of MSConsensus-100M, the pretraining corpus,

       so overlap with pretraining is unknown; duplicate (peptide, charge) entries are removed. Each pep-
       tide (modifications stripped, I/L merged) is hashed into train, validation or test (80/10/10) before

       mixing, mixtures are built within one split, and the two peptides of a mixture always differ. A mix-

       ture has one or two peptides with equal probability. For two, the partner is drawn from parents whose
precursor lies within ±0.6 Th of the anchor’s (a simulated 1.2 Th window; isotopes not considered),
each parent is normalised to unit total intensity, and the ratio is 1:1, 1:3, 1:10 or 1:30 with equal
probability. Perturbations (train and validation / test) are: random peak dropout 3% / 7%; per-peak
log-normal intensity jitter σ = 0.10 / 0.15; uniform background noise in one third of spectra each
at 0%, 5% or 15% of total intensity (10–60 peaks at uniform m/z in 100–1,500 with log-normal
intensities, not chemical noise); merging of peaks within 0.010 Th (0.012 on test) with intensities
       summed; and a global rescaling by a random factor in [104 , 106 ]. The top 512 peaks are kept, and

                                                                               25
       Under review as a conference paper at ICLR 2027

MSFragger                                                           89,693

                      MLP                                                                       99,247

                      MLP                                                                         101,859

                 MS2Rescore                                                                       100,974

                 MS2Rescore                                                                           102,751

                 MS2Rescore                                                                                             128,211

                 MS2Rescore                                                                                             128,909

                      MLP                                                                                               128,909

                      MLP                                                                                                129,756

                              MSFragger Rich       MS2PIP   DeepLC     Iona
features features                     embedding 80k   90k       100k      110k   120k   130k       140k
PSMs at 1% FDR (8 runs: 6 HEK, 2 HCT116)

Figure 11: PSMs at 1% FDR on the 8-run set for MSFragger alone, MS2Rescore with and without
MS2 PIP and DeepLC, and our per-run rescorer, each with and without Iona embedding features; the
grid shows which feature groups each method uses.

       Table 15: Net gain (embedding minus shuffled-embedding null) in PSMs at 1% FDR, per rescoring

       seed on the 8-run set and one seed on the 18 unseen HCT116 runs.

Cohort                   Base features         Iona 50M                                        Iona 400M
8 runs                   MSFragger             +1,495 / +1,215 / +1,186 (+1.3%)                +2,705 / +2,373 / +2,386 (+2.5%)
8 runs                   rich                  +398 / +738 / +473 (+0.4%)                      +564 / +924 / +544 (+0.5%)
HCT116, 18 runs          MSFragger             –                                               +20,763 (+5.6%)

        HCT116, 18 runs          rich                  –                                               +8,624 (+1.65%)

       a training mixture is rejected if either peptide keeps fewer than 3. Train, validation and test hold
       30,000, 3,000 and 5,000 mixtures (seeds 17, 29, 43).

       Peak labels. In synthetic spectra the generator records every peak’s exact intensity fraction from
       each peptide and from background. F1 uses hard labels, counting only peaks where one source

       supplies more than 99.9% of the intensity; shared peaks enter only the contribution-error metric. In

       real spectra, labels come from fragment matching: theoretical b and y ions at charges 1+ and 2+,
with each peptide’s modifications, are shifted by +0.035 Da and matched to the nearest observed
peak within ±0.15 Da among the 200 strongest peaks (offset and tolerance set once on HCT116
training fraction 10, before any training). A peak supported by exactly one peptide takes that label;
a peak supported by both or neither is unknown, is still input to the model, and is excluded from
loss and metrics. Labels cover a median 6.8% of encoded peaks and 26.5% of encoded intensity of
HCT116 pairs.

Half-real training. “Half real” describes how batches were filled, not separately built examples.
Steps 1–1,250 (40,000 exposures) are all synthetic; steps 1,251–1,875 (20,000 exposures) fill each
batch of 32 with 16 synthetic and 16 real examples. Real examples are HCT116 training pairs

       drawn with replacement from the 3,407 that remain after removing any pair whose peptides are in
       the synthetic validation or test splits, plus seven single-peptide proxy controls with their count loss

       switched off; each scan is seen about three times. Real examples supervise the per-peak slot labels

       on labelled peaks, the auxiliary affinity loss, and the “at least two components” target.

       HCT116 test pairs. The acquisitions are HCT116 whole-cell lysate in HILIC offline fractions

       (18 runs, 120 min gradients; fractions, not biological replicates) on an Orbitrap Fusion Lumos,
DDA with HCD at collision energy 32, a 1.2 Th isolation window and centroided MS2, MS1 375–
1,500 m/z and MS2 from about 95 m/z. MS2 resolution is low (1st-percentile adjacent-peak
spacing about 0.31 Th), which suggests ion-trap readout, although the analyser is not recorded in
the mzML; 95% of spectra have more than 512 peaks, and the top 512 keep a median 80% of a pair’s
intensity. Spectra were searched with MSFragger 4.4.1 (Kong et al., 2017) in DDA+ mode against
a human database with reversed decoys: fully tryptic, up to 2 missed cleavages, length 7–50, mass
       600–5,000 Da, precursor ±20 ppm, fragment 150 ppm, mass calibration on, isotope error 0, fixed

                                                                           26
       Under review as a conference paper at ICLR 2027

Table 16: Method comparison on the 8-run set, PSMs at 1% FDR (our rescorer: 3-seed mean).

Method                                                                      PSMs
MSFragger e-value                                                          89,693
MS2Rescore, MSFragger features                                            100,974
MS2Rescore, MSFragger features + Iona embedding                           102,751
                  MS2Rescore, MSFragger features + MS2 PIP + DeepLC                         128,211

                  MS2Rescore, MSFragger features + MS2 PIP + DeepLC + Iona embedding        128,909
Ours, MSFragger features                                                   99,247
Ours, MSFragger features + Iona embedding                                 101,859
Ours, rich features                                                       128,909
Ours, rich features + Iona embedding                                      129,756

Table 17: Fragment-intensity prediction on the Prosit 2020 HCD holdout (1.42M spectra); nor-
malised spectral angle, higher is better.

                                       Method                  Median     Mean
Prosit Transformer       0.927     0.906
Prosit RNN               0.908     0.886
                                       Iona-200M, fine-tuned    0.909     0.900

                                       Iona-400M, fine-tuned    0.909     0.902

       carbamidomethyl C, variable M oxidation and protein N-terminal acetylation (at most 3), precursor
       charge 2–3, precursor peak removed over the isolation window, top 100 peaks, b and y ions, no

       deisotoping, at least 15 peaks, and top 10 candidates per spectrum. All 18 outputs were pooled and

       rescored with Percolator 3.09 (Käll et al., 2007) (concatenated target-decoy, multiple matches per
spectrum, seed 17); each identification’s selection q is the larger of the Percolator q and a separate
target-decoy q computed for its rank. After sampling up to 2,000 candidate scans per run (seed 17),
a scan is accepted as a real pair only if (1) exactly two distinct peptides pass selection q ≤ 0.001; (2)
it has at least 15 peaks; (3) both precursors fit the isolation window, allowing isotope peaks 0–3 and
±0.02 Th of slack; (4) the two neutral masses differ by at least 0.05 Da; (5) each peptide has at least
4 exclusive supported peaks and at least 3 distinct cleavage positions among the encoded peaks;
and (6) each peptide is confidently identified in at least one other scan of the same split, which
corroborates identity but is not an independent search. Test fractions 2, 6, 12 and 16 contribute

       295, 1,080, 1 and 0 of the 1,376 pairs, which is why the HCT116 intervals are not credible. Only
       exclusive peaks are scored, so real-data F1 measures agreement on those peaks alone.

S     A BSOLUTE - MASS ABLATION

       Setup. The ablation changes only how mass enters the encoder. In Iona the peak token carries no
m/z and mass enters through the pairwise bias of Equation 2. In the absolute-only variant the bias
network is removed, so attention receives no mass information, and each peak’s absolute m/z is
added to its token embedding instead. The embedding applies the Fourier features of Equation 1 to
mi , with K = 256 frequencies log-spaced from 2.5 × 10−4 to 190 cycles per Da (the lower limit is
reduced from 10−3 so that the longest period, 4,000 Da, spans the whole m/z range), followed by a
two-layer GELU network of width 512:
(︁      )︁

                                         xi = ei + MLPabs ϕ(mi ) ,                                    (6)

       where ei is the intensity embedding, or the mask token for a masked peak. The mass term is added
after masking, so a masked peak still carries its m/z, just as it keeps its pairwise bias in Iona.
Removing the bias network (131,592 parameters) and adding MLPabs (525,312) gives 26,009,600
parameters against 25,615,880 for Iona-25M (+1.5%). Everything else matches Iona-25M: 8 layers,
width 512, 8 heads, MSConsensus-100M, masked intensity prediction, 540,423 steps, random batch
sampling and the optimiser settings of Section 3.2. Held-out loss on the same 1M spectra is 0.0658
for the absolute variant and 0.0688 for Iona-25M; for scale, the 25M→50M gain in our sweep is
       0.0073. Because of compute constraints the ablation has one seed.

                                                          27
       Under review as a conference paper at ICLR 2027

Table 18: Fragment-intensity prediction after one epoch of fine-tuning on the Prosit 2020 HCD
splits, from pretrained or random initialisation, with identical training settings; normalised spectral
angle, higher is better.

                                                                Encoder                           Median         Mean

Iona-200M, pretrained               0.91         0.89
Iona-200M, random init              0.83         0.80

Matched top-k          Iona denoising
PSMs                                                         Peptides

+4.9∗        +5.7∗
                                80                                                 +4.3∗              +4.7∗            +4.7∗

       % of unfiltered search
                                                                         ∗
+3.7
                                        +3.2∗        +3.1∗

                                60

40

20

0       50M         100M         200M             400M                50M             100M         200M         400M
17.1 peaks   19.0 peaks   19.6 peaks       20.3 peaks         17.1 peaks       19.0 peaks   19.6 peaks   20.3 peaks

Figure 12: Peptides and PSMs identified after Iona denoising (threshold 0.1) and after per-spectrum
matched top-k intensity selection, as a percentage of each file’s unfiltered search; mean ± SEM over
7 files; stars are paired t-tests across files, BH-adjusted.

Drift evaluation. Both encoders were fine-tuned for denoising with the identical recipe (Ap-

       pendix J) on undrifted data. At test time every fragment m/z was perturbed by either a proportional
       drift, m ↦→ m(1 + δ · 10−6 ), or a constant offset, m ↦→ m + c. Table 25 reports the relative change in

       test AUROC with respect to each model’s own undrifted score. A constant offset leaves every ∆mij

       unchanged, so Iona’s outputs are identical and its 0.00% entries are exact rather than rounded. A
ppm drift scales every ∆mij by (1+δ·10−6 ) and so perturbs both encoders. For reference, fragment
mass errors in our single-cell acquisitions are +4.5 to +5.1 ppm (Appendix P).

T                         D E NOVO SEQUENCING DETAILS

Motivation. De novo sequencing reads the peptide directly from the spectrum without a protein
database, which makes it the identification route when the sequences in a sample are unknown or
incomplete, as in metaproteomics, immunopeptidomics and the discovery of sequence variants (Tran

       et al., 2017; Yilmaz et al., 2024; Eloff et al., 2025). It is also a demanding test of transfer. The other
       tasks in this paper read per-peak or per-spectrum outputs, whereas de novo sequencing asks the

       encoder to support generating a full peptide residue by residue. We keep the decoder, training data

       and budget fixed and vary only how the encoder is initialised, so any difference between the two
models comes from pretraining.

       Model. The encoder is the final Iona-50M pretraining checkpoint, fine-tuned end to end; its per-

       peak outputs are projected to the decoder width by a linear layer and LayerNorm. Following
Casanovo (Yilmaz et al., 2024), the decoder is an autoregressive pre-norm transformer with 6 layers,
width 512, 8 heads, feed-forward width 2,048, dropout 0.1, causal self-attention over peptide tokens,
cross-attention to the encoded peaks and learned position embeddings. Its first token encodes the
precursor: the neutral mass passes through 64 Fourier features (log-spaced from 10−4 to 10 cycles
per Da) and a two-layer GELU network, and a learned embedding of the charge (1–10) is added.
The precursor mass therefore enters only the decoder, and the encoder remains relative-only. The
       vocabulary has 24 residue tokens (the 20 standard residues, carbamidomethyl C, oxidised M and

                                                                                             28
       Under review as a conference paper at ICLR 2027

Table 19: Model versus matched top-k, mean over 7 Q Exactive
                                                                  ∑︁ Plus files (PXD010540), ∑︁ MSFragger
4.1 + MSBooster + Percolator, 1% FDR. SNR = 10 log10 ( matched b/y intensity2 / unmatched
intensity2 ) at ±20 ppm. Stars: BH-adjusted paired t-test, * q < 0.05, ** q < 0.01, *** q < 0.001.

                                                             50M              100M           200M            400M

Peptides, % of original (top-k → model)          63.5 → 68.2*     63.8 → 68.6*    68.7 → 73.7*   69.5 → 75.2*
        PSMs, % of original (top-k → model)              57.2 → 60.4*     58.3 → 61.4*    63.2 → 66.8*   64.3 → 68.6*

        Short (7–10 aa) peptides kept, model / top-k       76 / 60%*        74 / 60%*       80 / 64%*      81 / 63%*
b/y SNR, model − top-k                            +2.7 dB***       +2.5 dB***      +2.6 dB***     +2.6 dB***
Hyperscore, model − top-k                           +1.1**           +1.4***         +1.4***        +1.7***

Table 20: Single K562 cells (PXD070201; Orbitrap Astral, 8 Th DIA, dry injection): unique stripped
peptides at 1% peptide-level q on the human database with every MS2 scan included, and change
relative to the original search.

                                                        blo5run12          blo5run7        blo5run3        blo5run38

        Original peptides                                   718               947            1,970           2,707
Iona-soft (λ = 0.1)                            984 (+37.0%)     1,518 (+60.3%)   2,009 (+2.0%)   2,694 (−0.5%)
Iona-hard (τ = 0.95)                           980 (+36.5%)     1,405 (+48.4%)   2,056 (+4.4%)   2,686 (−0.8%)
Intensity floor 1%                             935 (+30.2%)     1,282 (+35.4%)   1,957 (−0.7%)   2,609 (−3.6%)
        Gained / lost peptides, Iona-soft               +323 / −57        +624 / −53       +84 / −45       +71 / −84

        Protein groups, original → Iona-soft            495 → 596         569 → 816       975 → 1,052    1,246 → 1,323
Spectronaut peptides (lab reference)               5,108             8,239           10,530          10,825
MSFragger / Spectronaut (plate percentile)      0.141 (7th)       0.115 (2nd)     0.187 (26th)    0.250 (87th)

deamidated N and Q) and 4 N-terminal modification tokens (acetylation, carbamylation, ammonia
loss, and carbamylation with ammonia loss), plus end-of-sequence; peptides are capped at 72 tokens.

       Each spectrum keeps its 512 most intense peaks.

       Training and control. Both models are trained for one epoch on MassIVE-KB (Wang et al., 2018)
       with teacher-forced cross-entropy, using AdamW, β = (0.9, 0.95), weight decay 0.01, peak learning

       rate 3 × 10−4 with 2,000 warm-up steps and cosine decay, clipping at 1.0, per-device batch 64, bf16

       and seed 0. MassIVE-KB stores no measured precursor, so the training precursor m/z is computed
from the annotated peptide. The random-initialisation control is identical except that the encoder
weights are not loaded. Every 2,000 steps, peptide recall is computed on the first 2,000 spectra of
the benchmark’s validation split, and the best checkpoint is kept; Table 2 reports these validation
scores, and Table 26 evaluates the selected checkpoint on the full nine-species data.

Decoding and metrics. Decoding is greedy, and the precursor mass does not constrain it. Pre-
dicted and true residues are matched by mass as in Casanovo: prefix masses must agree within 0.5
Da and residue masses within 0.1 Da, so isobaric residues such as L and I match. Amino-acid preci-
sion and recall are matched residues over predicted and over true residues, and peptide recall is the
fraction of spectra whose every residue matches. For the precision-coverage curve, predictions are

       ranked by peptide score, the product of the residue probabilities and the end-of-sequence probability.

       Casanovo baseline. We ran Casanovo 5.2.1 with --model orbitrap, which loads the
       casanovo orbitrap v5-2-0 checkpoint. Each species was sequenced with casanovo

       sequence under Casanovo’s stock default configuration, with nothing overridden. This check-

       point was trained on about 2M MassIVE-KB PSMs, whereas Iona is fine-tuned on the full 30M-PSM
MassIVE-KB v1, so this compares released models, not matched training data.

       Results. Averaged over the nine species (Tran et al., 2017), the pretrained model exceeds
Casanovo v5 in peptide recall (0.683 vs. 0.620), amino-acid precision (0.832 vs. 0.813) and area
under the precision-coverage curve (0.896 vs. 0.883) after a single epoch of post-training (Table 26).
It has higher peptide recall on eight of the nine species and higher AUPC on seven. Casanovo leads
on M. musculus in every metric, on S. lycopersicum in AUPC, and on H. sapiens and Ca. Endo-
loripes in amino-acid precision and recall. The curves (Figure 15) show where the gain comes from:
Casanovo is as precise or more precise at low coverage on most species, while Iona keeps higher
       precision at high coverage.

                                                                29
       Under review as a conference paper at ICLR 2027

                                                Original          Iona-soft (λ = 0.1)                               Iona-hard (τ = 0.95)          Intensity floor 1%

K562 cells                                                              Gain vs depth                              Entrapment
60
                                                                                                           +60.3%
                                                                                                    60

       Peptides, % change                                                     Iona-soft, % change
40
                                                                                                    40 +37.0%

                            20
20

+2.0%
                                                                                                                                    -0.5%
0                                                                       0

718         947        1970   2707                                       1000          2000            3000   0.0      0.5         1.0   1.5
Original peptides in cell                                         Original peptides in cell              Peptide FDP at q = 0.01 (%)

Figure 13: Left: per-cell peptide change by condition for the 4 K562 confirmation cells. Middle:
Iona-soft gain against original peptide count; gains appear only below about 1,000 original peptides
(the 4 HeLa confirmation cells, all above 2,400, changed by −1.9% to +2.8%). Right: pooled K562
entrapment FDP at q = 0.01 per condition, with one-sided 95% Clopper–Pearson bounds; dashed
line, 1% nominal.

       Table 21: Pooled K562 entrapment check with a FDRBench peptide-level shuffled entrapment
database (v1.1.1; measured r = 2.23), same settings for every condition; combined FDP with
one-sided 95% Clopper–Pearson bounds scaled by (1 + 1/r).

Condition                        Discoveries                         Entrapment hits         Combined FDP          95% bounds
Original                              4,076                                          31            1.10%           0.80–1.48%
Iona-soft λ = 0.1                     4,749                                          29            0.88%           0.63–1.20%
Iona-hard τ = 0.95                    4,764                                          40            1.22%           0.92–1.58%
                                     Intensity floor 1%                    4,370                                          30            0.99%           0.72–1.35%

       U                         DDA CHIMERICITY AND DIA PRECURSOR PREDICTION

       Design. Both benchmarks separate training and test conditions (Table 27). Task A is split by
project, so no test project contributes training spectra. Task B is split by replicate, and 20% of
peptide sequences are masked from the training loss to test generalisation to unseen peptides.

Recipe and baselines. Every model is fine-tuned with one recipe: AdamW with weight decay
0.01, encoder learning rate 3 × 10−5 with layer-wise decay 0.9, head learning rate 10−4 , 3% warm-
up then cosine decay, batch 32, bf16, EMA 0.999, seed 17 and checkpoint selection on validation;
Task A sees 1.0M spectra (31,250 steps) and Task B 1.5M. Inputs are the top 512 peaks with square-
root unit-norm intensities, read by a shared transformer-decoder head over the per-peak outputs.
CasanovoTL (Sanders et al., 2025) is the pretrained checkpoint linked from its official repository;
fine-tuned, it uses exactly the Iona-400M recipe and our head (its learned spectrum token is dropped,

       and the decoder reads its per-peak outputs without mean pooling). We also report CasanovoTL as
       released with its built-in head and no training on our data, boosted trees on 63 peak statistics, a

       head with no encoder, a frozen Iona-25M encoder, and Iona-25M from random initialisation. Each

       configuration is one seed.

Metrics. For Task A, AUROC is computed per run, averaged within each project and then over
the 22 test projects; the 95% interval resamples the projects with replacement (2,000 resamples,
percentile), and paired differences resample per-project differences (5,000 resamples). For Task B,
AP is computed per bin over all test spectra and averaged over the five window widths; precision,
recall and F1 use greedy one-to-one matching within ±2 Da of neutral mass.

Findings. On Task A (Table 28), Iona-25M matches fine-tuned CasanovoTL (0.832 vs. 0.834)
and 400M reaches 0.872. Trained from scratch, Iona-25M (0.727) is no better than a head without
       an encoder (0.733); the frozen pretrained encoder recovers about a quarter of the fine-tuning gain

                                                                                                              30
       Under review as a conference paper at ICLR 2027

Table 22: Iona-400M against Casanovo v5.2.0, all roles and arms (T3 excluded). HGB = histogram
gradient boosting.

       Arm (60k labels)                               T1                    T1b                        T2                 T1b+T2 (primary)    AP (primary)
IONA-400M, frozen + MLP                 0.811 ± 0.004            0.855 ± 0.004             0.797 ± 0.003             0.811 ± 0.003        0.475
       Casanovo v5.2.0, frozen + MLP           0.808 ± 0.001            0.855 ± 0.004             0.785 ± 0.003             0.802 ± 0.003        0.470
IONA-400M, frozen + linear              0.793 ± 0.001            0.839 ± 0.002             0.779 ± 0.001             0.794 ± 0.002        0.449
       Casanovo v5.2.0, frozen + linear        0.783 ± 0.001            0.832 ± 0.002             0.765 ± 0.001             0.782 ± 0.001        0.442

       IONA-400M, adapted                      0.857 ± 0.002            0.908 ± 0.004             0.836 ± 0.002             0.854 ± 0.002        0.527
Casanovo v5.2.0, adapted                0.819 ± 0.005            0.876 ± 0.002             0.802 ± 0.006             0.820 ± 0.005        0.494

Peak statistics (HGB)                         0.704                  0.719                     0.678                     0.688            0.338
       Binned spectrum (HGB)                         0.695                  0.664                     0.659                     0.660            0.313
Paired ∆AUROC (IONA-400M − Casanovo v5.2.0), 95% conditional interval
∆ frozen + MLP             +0.003 [-0.002, +0.008] -0.000 [-0.007, +0.006]           +0.012 [+0.008, +0.016] +0.009 [+0.006, +0.013]
       ∆ frozen + linear          +0.010 [+0.003, +0.018] +0.008 [-0.000, +0.016]           +0.014 [+0.009, +0.020] +0.012 [+0.008, +0.017]
∆ adapted                  +0.038 [+0.035, +0.042] +0.031 [+0.027, +0.035]           +0.034 [+0.032, +0.037] +0.033 [+0.031, +0.036]

                          T1

                         T1b

T2
Frozen + MLP
Frozen + linear
             T1b+T2
(primary)                                                                                  Adapted (60k exposures)

0.00            0.01                    0.02               0.03            0.04
¢AUROC (IONA-400M ¡ Casanovo v5.2.0)

       60k labels. Paired within-acquisition block bootstrap (100-scan blocks, 1,000 resamples), 95% conditional interval.

(a) T1b: HeLa, other day/column, MLP probe                             (b) T2: human–yeast mixtures, MLP probe

                   0.8

           AUROC

                   0.7

                   0.6

                   0.5

                          1k                    5k         10k             60k                   1k                  5k     10k                60k
Training spectra (labels)                                                Training spectra (labels)

IONA encoder size (T1b)                                               IONA encoder size (T2)
                          25M             50M       100M         200M         400M               25M            50M      100M         200M        400M

Frozen encoders; mean ± seed SD over 3 head seeds; T2 = equal-weight mean of 3 acquisitions. Nested label subsets. T3 excluded.

Figure 14: Top: paired ∆AUROC (Iona-400M − Casanovo) with 95% conditional intervals per role
and arm. Bottom: label efficiency of the frozen family (1k–60k labels, MLP probe) on T1b and T2.

(0.754) and matches boosted trees on hand-crafted peak statistics (0.750). On Task B (Table 29),
AP rises by about 0.01 per size step from 0.698 to 0.748 under a shared recipe and 1.5M-spectrum
budget, with the same ordering at every validation checkpoint. No model plateaued (the final check-
point was always the best), and doubling the 25M budget to 3.0M spectra adds 0.030 AP, matching
Iona-100M at 1.5M. Pretraining adds 0.165 AP at 25M over random initialisation, and the frozen
       encoder captures about a third of that. The advantage grows with window width, from +0.10 AP

                                                                                    31
       Under review as a conference paper at ICLR 2027

Table 23: Frozen family sweep, MLP probe, 60k labels, primary T1b+T2 AUROC (mean ± SD over
3 head seeds), paired adjacent-size ∆ and ∆ versus Casanovo with 95% conditional intervals, and
frozen-extraction throughput.

        Encoder                            Primary AUROC                    ∆ vs previous size                       ∆ vs Casanovo                       Throughput (spectra/s)

        Iona-25M                            0.714 ± 0.007                       –                             −0.088 [−0.093, −0.083]                              938 (Ada)
Iona-50M                            0.770 ± 0.006             +0.055 [+0.051, +0.059]                 −0.033 [−0.037, −0.029]                              727 (Ada)
Iona-100M                           0.733 ± 0.007             −0.037 [−0.041, −0.033]                 −0.070 [−0.074, −0.065]                             354 (A6000)
Iona-200M                           0.764 ± 0.002             +0.032 [+0.028, +0.035]                 −0.038 [−0.042, −0.034]                             204 (A6000)
        Iona-400M                           0.811 ± 0.003             +0.047 [+0.043, +0.051]                 +0.009 [+0.006, +0.013]                             129 (A6000)
Casanovo v5.2.0                     0.802 ± 0.003                       –                                       –                                              –

Table 24: Two-component chimera decomposition against size. Synthetic: 5,000 held-out MSCon-
sensus mixtures (2,467 single-source, 2,533 two-component); AUROC over all spectra, macro F1
over the pairs. HCT116: F1 on exclusive supported fragments of 1,376 search-corroborated pairs.
Fine-tuned (FT): mean ± SD over seeds 17/29/43; frozen: one fit. Synthetic ∆ intervals resample
1,663 parent-connected groups; HCT116 intervals resample only 3 acquisitions (295, 1,080 and 1
pairs) and are not credible population intervals.
Encoder                             FT syn. AUROC     FT syn. F1     FT HCT116 F1 Frozen syn. F1 Frozen HCT116 F1      ∆ syn. F1 vs prev.     FT − frozen, syn. FT − frozen, HCT116
Iona-25M                             0.994 ± 0.001   0.851 ± 0.008   0.657 ± 0.007     0.668          0.570                    –                  +0.183              +0.087
       Iona-50M                             0.995 ± 0.001   0.879 ± 0.004   0.692 ± 0.012     0.695          0.590         +0.028 [+0.025, +0.030]       +0.183              +0.102
Iona-100M                            0.997 ± 0.000   0.896 ± 0.002   0.701 ± 0.027     0.690          0.593         +0.017 [+0.015, +0.019]       +0.206              +0.108
       Iona-200M                            0.997 ± 0.001   0.913 ± 0.002   0.757 ± 0.003     0.714          0.603         +0.017 [+0.015, +0.019]       +0.199              +0.155
Iona-400M
       Random backbone (200M arch.)
                                            0.998 ± 0.000
                                            0.951 ± 0.002
                                                            0.913 ± 0.006
                                                            0.716 ± 0.029
                                                                            0.767 ± 0.004
                                                                            0.643 ± 0.010
                                                                                              0.764
                                                                                                –
                                                                                                             0.600
                                                                                                               –
                                                                                                                           +0.000 [−0.002, +0.002]
                                                                                                                                      –
                                                                                                                                                         +0.148
                                                                                                                                                           –
                                                                                                                                                                             +0.168
                                                                                                                                                                               –
Peak statistics / intensity split        0.913           0.635           0.493           –              –                      –                    –                   –

at 5 Da to +0.16 at 25 Da, because narrow windows are partly solved by the window prior alone.
Every Iona model beats fine-tuned CasanovoTL, which is weakest on 3+ precursors (AP 0.249) and

       on held-out peptides (recall 0.519). Recall on the 20% of peptides masked from training is about
       0.05 lower than on seen peptides for every model, including the encoder-free head, so performance

       is not driven by memorising peptides.

V         S MALL - MOLECULE TRANSFER

Pretraining corpus. The metabolomics models are pretrained by masked intensity prediction for
100k steps at batch 512 on 25,247,011 spectra: 23,512,151 unlabelled MS/MS spectra from GeMS-
A10, the DreaMS pretraining set (Bushuiev et al., 2026); 1,561,285 MSnLib 2024 (Brungs et al.,
2025) reference spectra (MS2 and MSn ); and 173,575 spectra from the MassSpecGym training fold
(Bushuiev et al., 2024). Labels exist for the last two sources but are never read during pretraining.
Each metabolomics model has the same architecture and optimiser settings as the proteomics model

       of the same size (Section 3.2); only the corpus and the number of steps differ.

Overlap control. The MassSpecGym validation and test folds are not in pretraining. Every
MSnLib 2024 molecule that appears in the MassSpecGym validation or test fold was removed

       (290,769 spectra), matched on the first block of the InChIKey. All MSnLib 2025 libraries are held
       out of pretraining, and the 20,000 MSnLib 2025 queries come from 16,834 molecules found in nei-

       ther MassSpecGym (any fold) nor MSnLib 2024. GeMS-A10 carries no molecule identities, so its

       overlap with test molecules cannot be audited.

       Spectrum retrieval. A query is ranked against a library of reference spectra, and a hit means the

       top-ranked library spectrum comes from the same molecule. Open search uses the whole library;

       precursor search keeps only library spectra within ±0.01 Da of the query’s precursor mass; cross-
instrument search keeps only library spectra from a different instrument type. The contrastive fine-
tune trains the encoder and a projection head with InfoNCE so that two spectra of the same molecule
embed together (192 molecules × 2 spectra per batch, with the m/z 1.0 and precursor anchor
peaks), on the MassSpecGym training fold only (194,119 spectra, 22,746 molecules); the test fold is
never loaded. The proteomics-initialised model is taken at 8k steps and the metabolomics-initialised
model at 20k. Zero-shot and frozen rows use the pooled embedding of the pretrained model. Both
       DreaMS rows are off the shelf: “released” is the general embedding model the DreaMS package

                                                                                                 32
       Under review as a conference paper at ICLR 2027

Table 25: Relative change in denoising AUROC (%) under test-time m/z drift for matched 25M
encoders, fine-tuned identically. Ratio: degradation of the absolute variant divided by that of Iona.

Drift             Absolute only    Relative only (Iona)     Ratio
10 ppm               −0.52                 −0.06            8.7×
20 ppm               −2.24                 −0.25            9.0×

                                50 ppm               −6.49                 −0.94            6.9×
                                100 ppm              −8.58                 −1.77            4.8×

+0.01 Da            −7.10                   0.00               –
                                +0.1 Da             −12.68                  0.00               –

                                +0.5 Da             −15.11                  0.00               –

       Table 26: De novo sequencing on the nine-species benchmark. Iona-50M is pretrained and then

       trained as an encoder-decoder for one epoch on MassIVE-KB. AUPC: area under the precision-
coverage curve.

Species                     Spectra     Model              AA prec.    AA recall       Pep. recall   AUPC
Casanovo v5         0.810       0.793            0.528       0.831
            M. musculus                 25,522
Iona-50M            0.762       0.758            0.509       0.815
Casanovo v5         0.830       0.817            0.635       0.900
            H. sapiens                  44,555
Iona-50M            0.791       0.790            0.649       0.903
                                                    Casanovo v5         0.764       0.752            0.489       0.804
Ca. Endoloripes             82,514
                                                    Iona-50M            0.717       0.715            0.532       0.825
Casanovo v5         0.844       0.837            0.676       0.904
            V. mungo                108,402
Iona-50M            0.906       0.906            0.804       0.933
Casanovo v5         0.860       0.841            0.710       0.934
            S. lycopersicum         177,553
Iona-50M            0.869       0.867            0.747       0.933
                                                    Casanovo v5         0.749       0.745            0.549       0.846
A. mellifera            194,604
                                                    Iona-50M            0.808       0.805            0.632       0.875
Casanovo v5         0.806       0.805            0.636       0.901
            M. mazei                267,183
Iona-50M            0.866       0.866            0.730       0.927
Casanovo v5         0.842       0.835            0.702       0.923
            S. cerevisiae           585,846
Iona-50M            0.897       0.896            0.792       0.930
                                                    Casanovo v5         0.810       0.804            0.655       0.906
B. subtilis           1,351,938
                                                    Iona-50M            0.872       0.870            0.752       0.925

                                                    Casanovo v5         0.813       0.803            0.620       0.883
Mean over species
                                                    Iona-50M            0.832       0.830            0.683       0.896

       downloads, and “MassSpecGym checkpoint” is a second published checkpoint. Tables 30 and 31
give the results.

Molecule retrieval. Here there are no reference spectra: each of 17,556 MassSpecGym test spec-
tra, whose molecules are structurally disjoint from training, is ranked against up to 256 candidate
structures, one of them correct, and Hit@k asks whether the true molecule is in the top k. With
formula candidates all candidates share the true molecular formula, a pure structure-discrimination
test that assumes the formula is known. With mass candidates they share only the approximate mass
and may differ in formula, which is closer to practice, where only the precursor mass is measured.
Iona models see only the spectrum, as relative masses, except the “+ precursor” variant, which also
receives the precursor as an absolute mass. FLARE requires the true formula as input, which no

       other row receives. Table 32 gives the results.

                                                                  33
       Under review as a conference paper at ICLR 2027

M. musculus                              H. sapiens                            Ca. Endoloripes
1.0

             Peptide precision

0.8

                                 0.6

0.4
                                            V. mungo                           S. lycopersicum                              A. mellifera
1.0

             Peptide precision

                                 0.8

0.6

0.4
M. mazei                             S. cerevisiae                               B. subtilis
1.0

             Peptide precision

0.8

                                 0.6

                                 0.4
0       0.5                1 0                    0.5                 1 0                  0.5                 1
Coverage                                Coverage                                 Coverage
Casanovo v5                 iona (pretrained)

Figure 15: Peptide precision against coverage on each nine-species dataset, ranking predictions by
peptide score, for Casanovo v5 and the pretrained Iona-50M de novo model.

                                               Table 27: Design of the two fine-tuning benchmarks.

Task A: DDA chimericity                                    Task B: DIA precursor prediction
Objective                         Is an MS2 spectrum chimeric? (1 logit)                     Which precursors are in the window? (104 logits: 2+
or 3+ by 0.5 Th bin)
         Input                             MS2 spectrum, precursor m/z, charge, window                MS2 spectrum, isolation window
Source data                       293 runs from 101 human PRIDE projects                     15 HeLa runs (PXD003179), 5, 10, 15, 20 and 25 Da
windows
         Ground truth                      MSFragger (Kong et al., 2017) + Percolator (Käll          DIA-NN (Demichev et al., 2020) library mode, q ≤
et al., 2007), q ≤ 0.01, ≥ 2 peptides                      0.01 near the elution apex
Split                             60 train, 15 validation, 23 test projects                  replicates 1–2 train/validation, replicate 3 test; 20%
                                                                                                      of peptides masked from the loss
Training volume                   3.10M spectra (1.0M seen)                                  1.18M spectra, 5.4M labels (1.5M or 3.0M seen)
Test volume                       182,466 spectra, 26.1% chimeric, 22 projects               100,000 spectra, 20,000 per window width
         Primary metric                    mean per-project AUROC, 95% bootstrap CI                   average precision over bins, 5 windows

                                                                                    34
       Under review as a conference paper at ICLR 2027

Table 28: Task A, DDA chimericity on 22 held-out projects.

Model                                   Mean project AUROC (95% CI)             Pooled AUROC
Iona-400M                                     0.872 (0.854–0.891)                      0.888
Iona-200M                                     0.862 (0.845–0.880)                      0.882
Iona-100M                                     0.859 (0.839–0.877)                      0.876
Iona-50M                                      0.846 (0.825–0.866)                      0.866
              Iona-25M                                      0.832 (0.812–0.850)                      0.858

              CasanovoTL, fine-tuned                        0.834 (0.815–0.853)                      0.858
Iona-25M, frozen encoder                      0.754 (0.736–0.772)                      0.795
Boosted trees, 63 peak statistics             0.750 (0.732–0.767)                      0.796
CasanovoTL as released, built-in head         0.749 (0.733–0.766)                      0.772
No encoder (head only)                        0.733 (0.716–0.750)                      0.788
              Iona-25M, random init                         0.727 (0.712–0.742)                      0.784

       Table 29: Task B, DIA precursor prediction on 100,000 replicate-3 spectra. AP is averaged over
       bins and window widths; precision, recall and F1 follow one-to-one matching within ±2 Da.

Model                       Train spectra    Bin AP     Precision       Recall     F1       AP, 2+

             Iona-400M                       1.5M          0.748      0.831          0.620     0.710     0.838
Iona-200M                       1.5M          0.739      0.828          0.613     0.705     0.830
Iona-100M                       1.5M          0.728      0.796          0.621     0.698     0.820
Iona-50M                        1.5M          0.716      0.794          0.609     0.689     0.809
Iona-25M                        1.5M          0.698      0.781          0.597     0.677     0.792

             Iona-25M                        3.0M          0.728      0.791          0.626     0.699     0.817
             CasanovoTL, fine-tuned          1.5M          0.657      0.757          0.557     0.642     0.752
Iona-25M, frozen encoder        1.5M          0.578      0.624          0.551     0.585     0.669
Iona-25M, random init           1.5M          0.533      0.586          0.521     0.551     0.619
No encoder (head only)          1.5M          0.532      0.585          0.521     0.551     0.617

Table 30: Spectrum retrieval on the MassSpecGym test fold (17,217 queries, 231,104 library spec-
tra).

        Method                                 Open Hit@1      Open MAP          Prec. Hit@1     Cross-instr. Hit@1

Random                                    0.000            0.000             0.487               0.000
Iona proteomics-25M, zero-shot            0.316            0.065             0.790               0.167
        Iona metabolomics-25M, zero-shot          0.328            0.070             0.809               0.168

        DreaMS (released)                         0.822            0.441             0.963               0.600
DreaMS (MassSpecGym checkpoint)           0.831            0.464             0.972               0.601
Iona proteomics-25M, fine-tuned           0.924            0.666             0.972               0.714
Iona metabolomics-25M, fine-tuned         0.943            0.742             0.974               0.778

Table 31: Spectrum retrieval on MSnLib 2025 (20,000 queries from molecules absent from all
training data, 202,677 library spectra).

                 Method                                  Open Hit@1        Open MAP       Precursor Hit@1

Iona metabolomics, frozen                 0.399             0.056              0.707
                 DreaMS (released)                         0.935             0.483              0.955

                 DreaMS (MassSpecGym checkpoint)           0.934             0.484              0.957
Iona fine-tuned, proteomics init          0.954             0.535              0.959
Iona fine-tuned, metabolomics init        0.963             0.553              0.966

                                                          35
       Under review as a conference paper at ICLR 2027

Table 32: MassSpecGym molecule retrieval, test fold (17,556 spectra), Hit@1 / 5 / 20 in %. †:
values from the literature, not reproduced here. ∗: FLARE is given the true molecular formula.

       Bold marks the best literature row and the best Iona value per column. All Iona rows are single-
       seed, so differences under about 1 point are ties.

Method                                            Formula candidates    Mass candidates
†
             Random                                             3.1 / 11.4 / 27.7            –

             MIST† (Goldman et al., 2023)                        9.6 / 22.1 / 41.1   14.6 / 34.9 / 59.2
JESTR† (Kalia et al., 2025)                        11.9 / 33.0 / 61.5           –
MSAlign† (Krzakala et al., 2026) (formula-free)             –           16.2 / 35.6 / 59.9
MVP† (Zhou Chen & Hassoun, 2026) (uses formula)    11.1 / 31.1 / 62.0   26.4 / 58.9 / 86.9
FLARE†∗ (Chen et al., 2026)                        22.7 / 50.0 / 75.2      43.2 / – / –
Iona proteomics-25M                                17.4 / 37.6 / 61.8   20.7 / 41.7 / 61.7
Iona proteomics-50M                                17.0 / 36.5 / 60.3   20.3 / 40.9 / 62.1
Iona proteomics-100M                               19.0 / 39.5 / 62.9   22.6 / 43.9 / 64.5
Iona proteomics-200M                               20.0 / 40.6 / 64.9   24.5 / 46.5 / 66.3

             Iona proteomics-400M                               18.2 / 40.0 / 63.8   23.3 / 45.7 / 67.1
             Iona metabolomics-25M                              18.3 / 38.9 / 63.1   23.2 / 45.3 / 65.5
Iona metabolomics-25M + precursor                  20.5 / 42.8 / 66.2   26.2 / 48.0 / 66.4
Iona metabolomics-50M                              19.1 / 41.1 / 65.1   24.5 / 46.1 / 66.1
Iona metabolomics-100M                             21.4 / 42.6 / 67.2   27.5 / 49.9 / 69.2
Iona metabolomics-200M                             20.6 / 43.9 / 67.0   27.2 / 50.6 / 69.6

             Iona metabolomics-400M                             20.7 / 42.2 / 66.4   26.1 / 50.0 / 69.8

                                                      36

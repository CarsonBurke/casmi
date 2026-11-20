<!-- Source: https://arxiv.org/abs/2604.16648v3 (v3, 25 Oct 2026; v1 17 Apr, v2 27 Jul 2026). Text extracted from the v3 PDF with pdftotext -layout on 2026-11-19 (the arXiv HTML fetched as "v3" by the reading-list converter still carried v2 tables, so it was not used). Two-column pages are interleaved line by line; tables keep their layout. References removed (the right column of the "Software and Data / Acknowledgments / Impact Statement" page is references and is dropped). Figures are images: see ~/Documents/repositories/reading-list/markdown/2026-bohde-frigid-mass-spectra/visual.md (page renders of the v3 PDF). Venue: ICML 2026 (PMLR 306). -->

```text
                                                           FRIGID: Scaling Diffusion-Based Molecular Generation
                                                             from Mass Spectra at Training and Inference Time


                                             Montgomery Bohde * 1 2 Hongxuan Liu * 1 Mrunali Manjrekar 1 Magdalena Lederbauer 1 Shuiwang Ji 2
                                                                           Runzhong Wang 1 Connor W. Coley 1


                                                                    Abstract
                                                                                                                              0.15              FRIGID




arXiv:2604.16648v3 [cs.LG] 25 Oct 2026
                                                                                                                                                FRIGID-base
                                                                                                                                                Graph Diffusion
                                              Tandem mass spectrometry is prominent in scien-
                                                                                                                              0.12              Autoregressive
                                              tific discovery workflows for identifying unknown
                                              small molecules, yet high-throughput structural

                                                                                                                 Accuracy@1
                                              elucidation remains challenging. While recent                                   0.09                                           DiffMS

                                              autoregressive and graph diffusion models have
                                                                                                                                                                               MS-BART
                                              shown promise in de novo elucidation, perfor-                                          MSNovelist
                                                                                                                              0.06
                                              mance remains limited by poor scalability during
                                              both training and inference time. In this work,                                                                      MolForge
                                              we present FRIGID, a framework with a novel                                     0.03
                                                                                                                                                                  MADGEN
                                              diffusion language model that generates molec-
                                              ular structures conditioned on mass spectra via                                          10   0
                                                                                                                                                         10   1
                                                                                                                                                                       102             103
                                                                                                                                                   Training Compute (A100 GPU Hours)
                                              intermediate fingerprint representations and de-
                                              termined chemical formulae, training at the scale                Figure 1. Top-1 exact-match accuracy as a function of training
                                              of hundreds of millions of unlabeled structures.                 compute on the NPLIB1 dataset. Our FRIGID-base exhibits strong
                                              We then demonstrate how forward fragmentation                    scaling behavior, further amplified by 10 rounds of inference-
                                                                                                               time refinement. Data points correspond to models trained on
                                              models enable inference-time scaling by identify-                increasingly large corpora of unlabeled molecules.
                                              ing spectrum-inconsistent fragments and refining
                                              them through targeted remasking and denoising.                   1. Introduction
                                              While FRIGID already achieves strong perfor-
                                              mance with its diffusion base, inference-time scal-              Tandem mass spectrometry (MS/MS) is a cornerstone of
                                              ing further improves its accuracy. FRIGID almost                 modern analytical chemistry, enabling large-scale profiling
                                              triples the previous state-of-the-art Top-1 accu-                of small molecules in human health (Gentry et al., 2024),
                                              racy on MassSpecGym and yields a 69.8% rel-                      drug discovery (Prudent et al., 2021), and environmental
                                              ative improvement on NPLIB1, reaching 9.05%                      chemistry (Tian et al., 2021), yet determining the chemical
                                              and 14.16%, respectively. Further empirical anal-                structure from an observed spectrum remains difficult. Most
                                              yses show that FRIGID improves identification                    deployed identification pipelines are retrieval-based, match-
                                              accuracy with additional inference-time compute,                 ing a query spectrum against libraries of experimental or
                                              opening a promising new direction for continued                  simulated spectra, or searching a structure database using
                                              improvements in de novo structural elucidation.                  predicted molecular fingerprints. Among them, retrieval-
                                              FRIGID code is publicly available at https:                      based spectrum simulators have demonstrated strong empir-
                                              //github.com/coleygroup/FRIGID.                                  ical accuracy (Wang et al., 2025a) and gained wide adop-
                                                                                                               tion (Wang et al., 2021). However, retrieval pipelines funda-
                                                                                                               mentally inherit the coverage limits of the underlying chem-
                                           *
                                                                                                               ical libraries (e.g., PubChem) and cannot propose novel
                                             Equal contribution 1 Massachusetts Institute of Technology,       structures unless combined with an orthogonal method for
                                         Cambridge, MA, United States 2 Texas A&M University, College
                                         Station, TX, United States. Correspondence to: Runzhong Wang          molecular generation or enumeration (Qiang et al., 2026).
                                         <runzhong@mit.edu>, Connor W. Coley <ccoley@mit.edu>.                 De novo elucidation models address this limitation by gen-
                                                               rd
                                         Proceedings of the 43 International Conference on Machine             erating molecular structures directly from spectra. With the
                                         Learning, Seoul, South Korea. PMLR 306, 2026. Copyright 2026          pioneering development of end-to-end models (Shrivastava
                                         by the author(s).                                                     et al., 2021; Butler et al., 2023; Litsa et al., 2023), two-stage

                                                                                                           1
         FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

architectures have demonstrated promising empirical perfor-          Our contributions are summarized as follows:
mance. These methods typically consist of an encoder that
                                                                     (1) We present FRIGID, Fragment Refinement via
first translates spectra into molecular fingerprints (Dührkop
                                                                     ICEBERG-Guided Inference Diffusion, the first diffusion
et al., 2015; Goldman et al., 2023a), followed by a decoder
                                                                     language model (DLM) framework for de novo structural
that translates fingerprints into molecular structures (Le
                                                                     elucidation (Fig. 2a). Our DLM backbone, FRIGID-base,
et al., 2020; Stravs et al., 2022; Ucak et al., 2023; Bohde
                                                                     generates 1D SAFE sequences conditioned on chemical
et al., 2025). Fingerprint-to-molecule decoding is a critical
                                                                     formulae and utilizes MIST to translate spectra into finger-
step with ample room for improvement. Unlike molecular
                                                                     prints (Goldman et al., 2023a). By adopting a language-
generation tasks in drug discovery campaigns, the core chal-
                                                                     based architecture, FRIGID-base can be readily pretrained
lenge of exact reconstruction in elucidation requires strong
                                                                     on structure-only libraries encompassing hundreds of mil-
conditioning, self-correction, and robustness to fingerprint
                                                                     lions of structures. To further constrain the search space by
prediction errors.
                                                                     molecular formula, a unique aspect of the MS/MS context,
Existing fingerprint-to-molecule decoders largely repurpose          we use NGBoost (Duan et al., 2020) to model the distribu-
architectures originally developed for de novo drug dis-             tion of sequence lengths for a given molecular formula. In
covery, leaving the distinctive challenges and structure of          experiments, we demonstrate that FRIGID-base achieves
MS/MS data insufficiently addressed. Autoregressive mod-             strong performance even without any inference-time scaling
els (Stravs et al., 2022; Han et al., 2025; Neo et al., 2025)        and is significantly faster than peer diffusion models.
condition on predicted fingerprints to generate SMILES se-
                                                                     (2) We then demonstrate how forward fragmentation mod-
quences, whereas fragment-based representations—such as
                                                                     els such as ICEBERG can be leveraged for spectrum-
SAFE (Noutahi et al., 2023)—remain comparatively under-
                                                                     structure cycle consistency by simulating spectra of gen-
explored despite their natural alignment with the fragment-
                                                                     erated molecules, identifying hallucinated fragments (i.e.,
centric nature of both fingerprints and MS/MS spectra. Dis-
                                                                     mistaken subgraphs) that lack correspondence to experi-
crete graph diffusion decoders (Bohde et al., 2025; Wang
                                                                     mental signals, and performing targeted remasking of sub-
et al., 2025b) introduce stronger inductive biases, but suf-
                                                                     graphs responsible for these inconsistencies (Fig. 2b). This
fer from empirically slow inference. Although fingerprint-
                                                                     enables inference-time scaling that prioritizes inconsistent
structure pairs can be synthesized at virtually unlimited
                                                                     subgraphs.
scale, enabling large-scale training as a promising path for-
ward, systematic exploration of scaling effects remains lim-         (3) FRIGID achieves significant performance improvements
ited to preliminary evidence in Bohde et al. (2025). Finally,        over both diffusion and autoregressive baselines on estab-
existing de novo generators lack mechanisms for automatic            lished de novo generation benchmarks. On the challenging
correction of mistaken subgraphs, a capability that is crucial       MassSpecGym benchmark (Bushuiev et al., 2024), FRIGID
in the MS/MS context because a single token error typically          almost triples the previous state-of-the-art Top-1 exact-
leads to a wrong structural prediction.                              match accuracy, reaching 9.05%. On NPLIB1 (Dührkop
                                                                     et al., 2021), FRIGID reaches 14.16% Top-1 accuracy, a
To overcome these limitations, we introduce a diffusion lan-
                                                                     69.8% relative improvement over the previous state of the
guage model that jointly enables scalable training, efficient
                                                                     art, and achieves improved structural similarity even in cases
inference, fragment-based generation, and inference-time er-
                                                                     where the true molecule is not recovered. This work repre-
ror correction. As shown in Fig. 1, our architecture exhibits
                                                                     sents foundational progress towards the long-standing goal
favorable scaling behavior with increasing training data. In
                                                                     of computational structural elucidation from mass spectra.
addition, we propose an inference-time scaling strategy that
automatically corrects erroneous substructures—a capabil-
ity absent from all existing de novo generation methods.             2. Related Work
These design choices are motivated by the limitations of
                                                                     Generative molecular design. Molecular representation is
prior backbones: inference-time correction is nontrivial for
                                                                     an important design factor for modern molecular generators.
standard autoregressive models, and graph diffusion models
                                                                     One family of models chooses linearized representations,
incur prohibitively slow inference (Table 2). Moving be-
                                                                     which are convenient and fit soundly with infrastructures
yond naive inference-time scaling approaches such as longer
                                                                     developed for natural language. SMILES (Weininger, 1988)
denoising trajectories and stronger guidance (Karras et al.,
                                                                     enables the use of sequence models (Gómez-Bombarelli
2022; Ma et al., 2025), we leverage forward fragmentation
                                                                     et al., 2018; Segler et al., 2018). Fragment-based alter-
models, including ICEBERG (Wang et al., 2025a), which
                                                                     natives, such as SAFE (Noutahi et al., 2023), support con-
attribute predicted spectral peaks to specific molecular frag-
                                                                     strained editing and more stable generation in large chemical
ments. This spectral consistency signal enables targeted
                                                                     spaces. Efforts to approach de novo structural elucidation
masking and re-denoising of inconsistent subgraphs, rather
                                                                     using these linearized representations (Stravs et al., 2022;
than post hoc filtering of generated candidates.

                                                                 2
                   FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

  (a)                                         length                               [BOS] [M] [M] [M] ... [M] [M] [M] [M] [EOS]
                      Precursor              sampling
                      m/z: 194.1906 Chemical

intensity
                                                      NGBoost                              Self-
                                     formula                             Formula                                                    [BOS] [M] [M] [M] ... c        [M] [M] [M] [EOS]
                                                                                         Attention             Multi-head
                                                                         Encoder          Blocks                                    [BOS] [M] [M] [M] ... c        [M] [M] [M] [EOS]
                                                                                                               Attention
                            m/z                                                                                 Blocks              [BOS] [M] [M] [M] ... c        [M]     = [M] [EOS]
             Experimental
                                                                                                                                    [BOS] [M] [M] [M] ... c        [M] =       O [EOS]
               spectrum
                                                                                      Self-
                        Spectrum to Fingerprint                         Fingerprint
                                                                                    Attention
                               Encoder                                   Encoder                                FFN Layers          [BOS] [M]   1 [M] ... c            C   =   O [EOS]
                                                                                     Blocks
                                                                                                                                    [BOS] O     1    C ... c           C   =   O [EOS]
                                                                          Fingerprint to SAFE Decoder:


  (b) [BOS] [M] [M] [M] [M] [M] ... [M] [M] [M] [M] [EOS]                   Exp.                                 Identify inconsistent fragments and
                                                                                                                    apply inference-time renoising
                                                                                                          m/z
                                FRIGID
                                                                O   O       Sim.
                                                                                                                                                              O        O
                                                                                                     [BOS] O    1    [M] [M] [M] ... [M] C      =   O [EOS]
            [BOS] [M] [M]   c   C [M] ... [M] C [M] [M] [EOS]
                                                                                       Simulate
                                FRIGID                                                 fragments                           FRIGID
                                                                O   O
                                                                                       and intensities
                                                                                                                                                                   O             O
                                                                                                     [BOS] O    1    [M]   c   O ... [M] C      =   O [EOS]
            [BOS] [M] [M]   c   C [M] ... [M] C   =   O [EOS]

                                FRIGID                                                                                     FRIGID                                 HO


                                                                O   O                                                                                              O             O

            [BOS] O                                                                                  <BOS> O     1    c    c   O ... C   C      =   O [EOS]
                       1    c   C   c ... c   C   =   O [EOS]
                                                                                                                                                                  HO




Figure 2. (a) FRIGID-base includes a masked diffusion language model (MDLM) that generates SAFE (Noutahi et al., 2023) sequences.
The MDLM decoder is conditioned on a precursor formula (C) and a MIST (Goldman et al., 2023a)-predicted molecular fingerprint (f ),
injected via cross-attention. SAFE sequence lengths are predicted using NGBoost (Duan et al., 2020). Generated structures are first
filtered by chemical formula match, then ranked by Tanimoto similarity to the intermediate fingerprint f . (b) The inference-time scaling
pipeline enforces spectrum-structure consistency. ICEBERG model (Wang et al., 2025a) predicts simulated spectra for all generated
structures. Discrepancies between the simulated and experimental spectra (hallucinations) are used to mask inconsistent tokens, which are
then refined via targeted re-denoising.

Litsa et al., 2023; Butler et al., 2023; Shrivastava et al., 2021)                          discovery. These advancements establish the foundation for
have primarily been autoregressive in nature.                                               the core architecture of FRIGID-base.
Diffusion models (Sohl-Dickstein et al., 2015; Ho et al.,                                   Structural elucidation from MS/MS. Most existing
2020) have become a dominant paradigm for generative                                        MS/MS identification pipelines remain retrieval-based.
modeling and have been adapted to discrete and graph-                                       Classical methods search either experimental spectral li-
structured domains (Austin et al., 2023; Vignac et al., 2023),                              braries or larger structure databases using tandem MS, often
demonstrating beneficial utility for molecular machine learn-                               by computing fragmentation trees to explain fragment rela-
ing. These methods are particularly well-suited for under-                                  tionships (Böcker & Dührkop, 2016), predicting molecular
specified conditional generation, where many valid outputs                                  fingerprints from spectra as in CSI:FingerID (Dührkop et al.,
exist for a single condition—a common setting in chemical                                   2015), or simulating spectra from candidate structures as
design. Theoretically, these models enable inference-time                                   in CFM-ID and later neural predictors (Wang et al., 2021;
scaling through iterative renoising and denoising (Li et al.,                               Young et al., 2024; Wang et al., 2025a). These approaches
2023; 2025); however, it is computationally burdensome for                                  are highly effective when the true molecule or a close ana-
graph data structures compared to linearized counterparts                                   log is represented among the candidates, but they cannot
(e.g., SMILES).                                                                             directly recover structures absent from the reference set.
Diffusion language models (DLMs) (Li et al., 2022; Austin                                   Intermediate prediction modules have therefore become cen-
et al., 2023; Sahoo et al., 2024) offer a balanced trade-off in                             tral building blocks of modern elucidation pipelines. Molec-
efficiency while preserving the flexibility for inference-time                              ular formula inference methods, including fragmentation-
scaling. An exemplary DLM, GenMol (Lee et al., 2025),                                       tree-based approaches and learned models such as MIST-
demonstrates strong capabilities in unconstrained molecu-                                   CF and BUDDY (Goldman et al., 2023b; Xing et al.,
lar generation of SAFE sequences in the context of drug                                     2023), help constrain the candidate search space. Finger-


                                                                                        3
         FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

print prediction from spectra, originally popularized by                Masked diffusion language modeling. To parameterize
CSI:FingerID (Dührkop et al., 2015) and more recently                  pθ (x0 | f , C) non-autoregressively, we adopt a BERT-style
advanced by transformer-based spectrum encoders such as                 masked diffusion language model (MDLM) following De-
MIST (Goldman et al., 2023a), converts MS/MS into struc-                vlin et al. (2019); Lee et al. (2025), as the denoiser over
tural descriptors that are straightforward to match against             SAFE tokens. Intuitively, MDLM defines a forward cor-
chemical databases or pass to downstream generators.                    ruption process that gradually converts each token into a
                                                                        [MASK], and learns a reverse denoiser that imputes masked
To move beyond retrieval, de novo generators attempt to
                                                                        positions conditioned on the unmasked context and, in our
construct molecular structures from spectra themselves. Ex-
                                                                        case, the spectrum-derived conditions as well.
isting spectrum-to-molecule models span end-to-end ap-
proaches, such as MassGenie, Spec2Mol, and MS2Mol,                      Let x0 denote a clean SAFE token sequence. For a noise
that directly map spectra to molecular strings (Shrivastava             level t ∈ [0, 1], the forward process produces xt by inde-
et al., 2021; Litsa et al., 2023; Butler et al., 2023), as well         pendently masking tokens with probability 1 − α(t):
as the now-dominant two-stage spectra-to-fingerprint-to-
                                                                                                  L
structure paradigm built around learned spectrum encoders                                         Y
such as MIST (Goldman et al., 2023a). Representative ex-                        qt (xt | x0 ) =         qt (xt,i | x0,i ),
                                                                                                  i=1
amples include MSNovelist, which pairs CSI:FingerID with
                                                                                                                                           (2)
                                                                                                
an autoregressive SMILES decoder (Stravs et al., 2022),                                         α(t),
                                                                                                          xt,i = x0,i ,
pipelines using general fingerprint decoders such as Neu-                    qt (xt,i | x0,i ) = 1 − α(t), xt,i = [MASK],
raldecipher or MolForge (Le et al., 2020; Ucak et al., 2023;
                                                                                                
                                                                                                  0,       otherwise,
                                                                                                
Neo et al., 2025), graph-based diffusion systems such as
DiffMS (Bohde et al., 2025), scaffold-guided generators
                                                                                                                           
                                                                        where α(t) = exp (1 − t) log αmax + t log αmin is a
such as MADGEN (Wang et al., 2025b), and unified se-                    log-linear exponential noise schedule with αmax = 1 and
quence models such as MS-BART (Han et al., 2025). In                    αmin = 10−3 . The reverse model is a conditional denoiser
parallel, forward structure-to-spectrum models such as ICE-             that predicts the original tokens:
BERG provide strong in silico spectral prediction for can-
didate reranking (Wang et al., 2025a). FOAM (Manjrekar                                                     L
                                                                                                           Y
et al., 2026) further shows that forward fragmentation infor-                   pθ (x0 | xt , f , C) =           pθ (x0,i | xt , f , C),   (3)
mation can benefit inverse de novo generation. FRIGID com-                                                 i=1

bines these two lines: it adopts the modern de novo spectra-            implemented as a Transformer encoder that outputs per-
to-fingerprint-to-structure paradigm, while also leveraging             token categorical logits over V. Our network has Nlayers =12
the forward-modeling capability of ICEBERG inside the                   Transformer blocks, hidden size d=896, and H=14 atten-
generative loop for targeted iterative refinement rather than           tion heads; the maximum token length is set to 256.
only for post hoc scoring.
                                                                        Training objective. Following MDLM (Sahoo et al., 2024),
                                                                        we train by sampling t ∼ U (0, 1) and minimizing the
3. FRIGID-Base Diffusion Model                                          masked-token negative log-likelihood (ignoring [PAD]):
3.1. Diffusion language generation
                                                                         LMDLM (θ) = Ex0 ∼D, t∼U (0,1) Ext ∼qt (·|x0 )
As shown in Fig. 2, we cast de novo structural elucidation                          "                                           #
                                                                                            X                                      (4)
from MS/MS as a discrete conditional generation problem.                           · −                log pθ (x0,i | xt , f , C) .
Given a mass spectrum S, FRIGID-base models a condi-                                       i:xt,i =[MASK]
tional distribution over SAFE strings (Noutahi et al., 2023),
                                                                        In practice, we use continuous-time training with antithetic
      pθ (x0 | S),      x0 = (x0,1 , . . . , x0,L ) ∈ V L ,   (1)       time sampling for variance reduction and an exponential
                                                                        moving average (EMA) of model parameters for stability.
where x0 is a SAFE string tokenized by byte-pair encoding
(BPE), decomposing the string into frequently occurring                 Inference. To sample from the model, we first predict the
substructure fragments, and V is the resulting fixed vocabu-            target length L (details for length prediction are in Sec. 3.2)
lary containing additional special tokens: [BOS], [EOS],                and initialize x1 from a masked prior. For each step t,
[MASK], and [PAD]. In practice, we turn S into compact                  the conditional denoiser predicts logits zt,i ∈ R|V| for
conditioning signals: a chemical formula C inferred from                each i in masked positions Mt = {i : xt,i = [MASK]},
MS1 and precursor information, and a spectrum-derived fin-              inducing a categorical distribution π t,i = softmax(zt,i )
gerprint f predicted by MIST (Goldman et al., 2023a) (see               with components πt,i,v for each v ∈ V. We draw provi-
details in Sec. 3.2). Instead of learning pθ (x0 | S) directly,         sional tokens x̃t,i ∼ Cat(π t,i ) and compute a confidence
our network learns pθ (x0 | f , C).                                     score pt,i = maxv∈V πt,i,v (subsequently perturbed with

                                                                    4
          FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

annealed Gumbel noise to yield p̂t,i ), then unmask the sin-                ditioning length Lcond = |E| + Lf . Each cross-attention
gle most confident position i∗ = arg maxi∈Mt p̂t,i while                    layer is followed by an output projection and residual layer
keeping all other positions masked (Sahoo et al., 2024; Lee                 normalization (Vaswani et al., 2017).
et al., 2025). After L steps, we decode the resulting SAFE
                                                                            Token length prediction. The diffusion process requires
sequence and deterministically convert it to SMILES, from
                                                                            a target length L to initialize the masked sequence x1 .
which we generate RDKit objects for evaluation. Inference-
                                                                            We learn a formula-to-length predictor pϕ (L | C) using
time scaling design choices are discussed in Sec. 4.
                                                                            NGBoost (Duan et al., 2020), which uses a boosted en-
                                                                            semble of regression trees with natural-gradient updates
3.2. Model architecture                                                     to predict the parameters of a conditional Normal distri-
Our FRIGID-base architecture couples (i) an MS/MS en-                       bution from an element-count feature vector a(C) ∈ R|E| .
coder that produces conditioning fingerprint signals and                    This is well-suited as a lightweight model for the length
(ii) a diffusion language backbone that decodes SAFE se-                    prediction task, where L is inherently uncertain (multi-
quences under these conditions.                                             ple structures can share C but yield different tokeniza-
                                                                            tion lengths). At inference, we obtain      (µϕ (C), σϕ (C))
Conditioning signals from MS/MS. Given a spectrum S,                                                               
                                                                            and sample L̃ ∼ N µϕ (C), λ σϕ2 (C) , L = round(L̃),
we use the MIST encoder (Goldman et al., 2023a) to predict
                                                                            clipped to a valid range, and create a fully-masked
f , a 4096-bit radius-2 Morgan fingerprint (Rogers & Hahn,
                                                                            x1 = [[BOS], [MASK], . . . , [MASK], [EOS]] with L+2
2010). For NPLIB1 and MassSpecGym, we train separate
                                                                            tokens (including [BOS]/[EOS]), before padding to the
MIST encoders on experimental training spectra augmented
                                                                            batch maximum. The scale factor λ controls the sampling
with simulated spectra from 2 million PubChem molecules
                                                                            variance around µϕ (C), trading off exploration of plausible
and the official 4 million MassSpecGym molecules, respec-
                                                                            lengths against wasted compute on implausible lengths.
tively. We use these dataset-specific checkpoints for both
FRIGID and MolForge; training details are provided in
Appendix B.2.3. The chemical formula C can typically                        4. Cycle-Consistent Inference-Time Scaling
be inferred upstream from high-resolution MS1 measure-
                                                                            While our diffusion decoder provides a strong prior over
ments using dedicated formula annotation tools (Böcker &
                                                                            valid chemical structures, the model may still generate struc-
Dührkop, 2016; Xing et al., 2023; Goldman et al., 2023b).
                                                                            tures that are inconsistent with the observed spectrum. To
Conditioner embedding and cross-attention. We encode                        mitigate this, we introduce an iterative refinement strategy
and concatenate both C and f into a single conditioning                     for spectrum-structure cycle consistency (Fig. 3).
embedding sequence Z ≜ [Z(C) , Z(f ) ] and inject it via
cross-attention in every multi-head Transformer block. For                  4.1. Forward fragmentation simulation
the formula, we represent C as a count vector y ∈ N|E| over
a fixed element set E (|E|=30 in our implementation) and                    ICEBERG (Wang et al., 2025a) is a state-of-the-art forward
embed each element type together with its count, yielding                   fragmentation model that predicts tandem mass spectra from
a fixed-length formula embedding sequence Z(C) ∈ R|E|×d                     molecular structures, working in the opposite direction of
and a padding mask for zero-count elements.                                 FRIGID. Driving its strong empirical accuracy in spectral
                                                                            prediction, ICEBERG simulates spectra by predicting the
For the fingerprint f , we identify a set of active bit in-                 most likely fragment substructures of the candidate struc-
dices by selecting MIST-predicted probabilities exceeding                   ture and scores each fragment with a predicted intensity.
ϑ = 0.2042523548 on NPLIB1 and ϑ = 0.1879101470 on                          Formally, an ICEBERG simulated spectrum is a set of k
MassSpecGym1 . We retain a maximum of 256 indices fol-                      tuples Ssim = {(Gj , mj , Ij )}kj=1 , one tuple per peak in the
lowing the canonical bit order, and map each index to a learn-              simulated spectrum. For each peak j, Gj is a fragment (sub-
able embedding. We then apply 3 layers of self-attention                    graph) of the original molecule, mj is the mass-to-charge
without positional encodings to these embeddings, making                    ratio of the fragment Gj , and Ij is the predicted intensity.
the network permutation-equivariant while learning interac-                 Our core insight is that we can use ICEBERG’s predicted
tions among active substructures, yielding Z(f ) ∈ RLf ×d                   fragments to determine which atoms in a generated structure
with Lf ≤ 256 and a padding mask. In our cross-attention                    are incompatible with the observed spectrum.
layer, as shown in Fig. 2, we concatenate Z(C) and Z(f )
along the conditioning-length dimension (and concatenate                    4.2. ICEBERG-guided error refinement
their padding masks accordingly), resulting in a total con-
                                                                            We run inference-time scaling for R rounds. In the
   1
     The threshold for each checkpoint is calibrated to match the           first round, we simply generate B samples from the
total predicted on-bit count to the reference on-bit count on valida-       FRIGID-base with different sequence lengths Li ∼
tion spectra, then fixed for test evaluation.
                                                                            N(µϕ (C), λ σϕ2 (C)). In all future rounds, we use ICEBERG


                                                                        5
          FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

                                                                                                              OH
                              FRIGID-base                                                                                           Compute atom consistency scores
                                                                                                                   O
                                                                                                              O
                                                                                                                                                                    OH                  1.0

                                                                        ICEBERG                                                                               O
                                                                                                                             Unmatched
                                                                                              Sim.                           peaks
                                                        SAFE sequence from round 0                                                                                    Atom scores           Score
                                                                                                                                                                                        0

    Round 0                                                [BOS] O   = C 1 C C c   O [EOS]

                                                                                              Exp.                                     [BOS] O   = C 1 C C c             O [EOS]
                                                           [BOS] O C   1 C C C c   O [EOS]                                                                           Token scores       -1.0

                                                           [BOS] O   = C c 2 c c   O [EOS]
                                                           [BOS] O   = C c 2 c c   O [EOS]
                                                                                                                                                                  Randomly mask tokens
                                                         New sequences for round 1
    Round 1                                                                                                                                                       according to token scores
                                                                                                                   [BOS] O [M][M][M] C C    c      O [EOS]
                                                                                             FRIGID-base           [BOS] O   = C 1 [M][M] c        O [EOS]
                                                                                                                   [BOS] [M][M] C   1 C C c       [M] [EOS]


                                                                            Single expansion step within inference time scaling

Figure 3. Mechanism of ICEBERG-guided inference-time scaling. Left: the process first comprises a beam search, starting with structures
generated by FRIGID-base (Round 0). Right: at each expansion step, we use ICEBERG to simulate a mass spectrum, compare it
against the experimental spectrum to identify hallucinated peaks—peaks present in simulation but missing in the experiment. Atom-wise
consistency scores (Sa ) are collected based on an atom’s presence in fragments corresponding to matched or hallucinated peaks (Eq. (5)).
These scores are aggregated at the token-level to define a masking probability Pmask (Eq. (6)), to remask inconsistent substructures. The
masked sequence is then re-denoised by FRIGID-base to generate refined candidates, constructing candidates for Round 1.

Algorithm 1 ICEBERG-Guided Inference-Time Scaling                              then use ICEBERG to simulate the spectrum Ssim and at-
  Input: Observed Spectrum Sobs , MIST-Predicted Finger-                       tempt to match the simulated peaks in Ssim to peaks in
  print f , Chemical Formula C, Rounds R, Batch size B,                        the observed spectrum Sobs = {(mobs , Iobs )}li=1 within a
  Top-M count M , Number of renoised samples N                                 20 ppm (parts-per-million) tolerance as Pmatch , and (with
  Xpool ← ∅                                                                    slight abuse of notation) we label all unmatched peaks
  for r = 1 to R do                                                            Phalluc = Ssim \ Pmatch as hallucinations.
     if r = 1 then                                                             We then compute a consistency score Sa for every atom a
        Sample lengths Li ∼ N (µϕ (C), λσϕ2 (C))                                           (i)
                                                                               in sample x0 . Let atoms(Gj ) be the set of atoms involved
        Xpool ← Generate B samples Xnew using FRIGID-                          in fragment Gj . Atoms can be (and usually are) part of
        base with lengths Li                                                   multiple fragments. We define the score for each atom a by
     else                                                                      aggregating over the fragments a is in:
        Xtop ← arg maxM TaniSim(f p(x), f )
                    x∈Xpool
       Xnew ← ∅                                                                                              X
                                                                                                     Sa =                    I [a ∈ atoms(Gj )] · δ(Gj ),                                           (5)
       for x ∈ Xtop do
                                                                                                            Gj ∈Ssim
         Ssim ← ICEBERG(x)
         Compute atom consistency scores Sa using Ssim
         and Sobs using Eq. (5)                                                where δ(Gj ) is a reward function that assigns +1 if Gj ∈
         Calculate token masking probabilities Pmask from                      Pmatch and −γ if Gj ∈ Phalluc . Intuitively, atoms that fre-
         Sa using Eq. (6)                                                      quently participate in spectrum-consistent peaks accumulate
         Construct N renoised inputs x̃ by masking x us-                       positive scores while atoms in hallucinated fragments ac-
         ing Pmask                                                             cumulate negative scores. The parameter γ allows us to
         Xnew ← Xnew ∪ Denoise(x̃|f , C)                                       trade off between rewarding matched atoms and penaliz-
       end for                                                                 ing spectrum-inconsistent atoms. We then normalize the
    end if                                                                     atom-wise consistency scores such that S̃a ∈ [−1, 1].
    Xpool ← Xpool ∪ Xnew
  end for                                                                      Since our FRIGID-base operates over SAFE strings and
  return Xpool                                                                 each token may cover multiple atoms (e.g. in a ring or func-
                                                                               tional group) or similarly connect them (e.g., bond order
                                                                               tokens), we must aggregate atom consistency scores into
                                                                               token-level consistency scores. Let Aj be the set of atoms as-
for targeted remasking and denoising.                                          sociated with token xj . The score for token xj is determined
Let Xr−1 be the set of all generated molecules in rounds                       by the worst atom it covers, Stoken (j) = mina∈Aj S̃a .
1, . . . , r − 1. In each round r > 1, we select the top M                     This min aggregation ensures that if any part of the token is
molecules Xtop ranked by Tanimoto similarity to the MIST-                      predicted to be responsible for a hallucinated fragment, it
                                             (i)
predicted fingerprint f . For each sample x0 ∈ Xtop , we                       will still receive a negative score. Finally, we convert token

                                                                           6
         FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

scores into masking probabilities Pmask (j) for each token:            structures by connectivity-based (2D) InChIKey. Decoder
               (                                                       training details are provided in Appendix B.2.1. We train the
                 pmax · |Stoken (j)| if Stoken (j) ≤ 0,                ICEBERG models used for inference-time scaling on each
   Pmask (j) =                                           (6)
                 0                   if Stoken (j) > 0.                benchmark’s experimental training split (Appendix B.2.2).
                                                                       MIST training. We train separate MIST encoders (Gold-
           (i)                                              (i)
For each x0 ∈ Xtop , we construct N renoised inputs xt                 man et al., 2023a) from scratch on each benchmark’s exper-
for refinement by randomly and independently masking                   imental training spectra, augmented with spectra simulated
                  (i)
each token xj ∈ x0 with probability Pmask (j). These new               by GLACIER (Wang et al., 2026) from 2 million PubChem
samples are then denoised with our backbone and added to               molecules for NPLIB1 (MIST 2M-aug) and the official 4
Xr to be ranked in the following round. The full FRIGID                million unlabeled molecules for MassSpecGym (MIST 4M-
inference-time scaling approach is detailed in Algorithm 1.            aug). Both FRIGID and our MolForge reimplementation
                                                                       use these encoders. Training details are provided in Ap-
                                                                       pendix B.2.3. A previous version of this manuscript used
5. Experiments                                                         synthetic data augmentation that, while excluding any exact
5.1. Evaluation metrics                                                overlap with the test structures, made inappropriate use of
                                                                       test structure information. These prior results are discussed
We adopt the standard de novo generation metrics of                    in Appendix B.2.3.
Bushuiev et al. (2024) used by all recent works (Wang et al.,
2025b; Bohde et al., 2025; Han et al., 2025):                          Peer methods. Prior works fall into two categories:
                                                                       Spec2Mol (Litsa et al., 2023), MIST + Neuraldecipher (Le
   • Top-k accuracy: measures whether a molecule with                  et al., 2020; Bohde et al., 2025), MIST + MolForge (Neo
     the same connectivity-based 2D InChIKey as the true               et al., 2025), MIST + MSNovelist (Stravs et al., 2022), and
     molecule is ranked in the Top-k predictions                       MS-BART (Han et al., 2025) are all autoregressive mod-
   • Top-k maximum Tanimoto similarity: measures the                   els that predict SMILES/SELFIES sequences from spec-
     highest structural similarity to the true molecule among          tra, while MADGEN (Wang et al., 2025b), DiffMS (Bo-
     the Top-k predictions                                             hde et al., 2025), and FOAM (Manjrekar et al., 2026) are
   • Top-k minimum MCES: measures the smallest graph                   graph-based approaches, with FOAM further augmenting
     edit distance (maximum common edge subgraph) to                   a forward-model-guided iterative optimization pipeline us-
     the true molecule among the Top-k predictions                     ing DiffMS-generated + PubChem formula-matched seed
In Appendix A.1, we report additional close/meaningful                 candidates. Additionally, all baselines except for Spec2Mol
match metrics established by Butler et al. (2023).                     and MADGEN rely on MIST (Goldman et al., 2023a) to
                                                                       extract dense structural features from spectra.
5.2. Datasets and baselines                                            Because Neo et al. (2025) do not report results on NPLIB1
Datasets and benchmarks. Following prior works, we                     and do not have publicly available code, we re-implemented
evaluate FRIGID on the NPLIB1 (Dührkop et al., 2021)                  MIST + MolForge and report our reproduced results on both
and MassSpecGym (Bushuiev et al., 2024) benchmarks.                    benchmarks. Appendix A.3 describes the MIST checkpoint
The MassSpecGym benchmark poses a challenging out-of-                  and inference settings used to evaluate MolForge. Mismetti
distribution shift with a scaffold-based test split that ensures       et al. (2026) recently developed a test-time tuning strategy
no training molecules have an MCES < 10 compared to any                for de novo structural elucidation; however, we exclude this
test molecules. While historically some works also evalu-              method from comparison because it pretrains its model on
ated on NIST datasets (NIST, 2023), since this reference               a dataset (Alberts et al., 2024) without confirmation that
library is not publicly available, we focus on these two open-         NPLIB1 and MassSpecGym test structures are excluded
source libraries to enable comparison to the most recent               during training. We provide more details on this exclusion
works. In line with peer methods, we focus on the setting              in Appendix A.6. We also note that their test-time tuning is
where the ground-truth chemical formula is provided.                   orthogonal to our inference-time scaling, and future works
                                                                       may benefit from combining both ideas.
FRIGID training. While prior works typically train for
many epochs on a smaller dataset such as the 2.8M unla-                5.3. Results and Discussion
beled molecules used by DiffMS and MIST + MolForge,
we draw from LLM pretraining and train for a single epoch              Main results. As seen in Table 1, both FRIGID-base and
on a large corpus up to hundreds of millions of unlabeled              FRIGID achieve leading performance across both bench-
structures. Specifically, we train our FRIGID-base DLM                 marks, achieving state-of-the-art results across 9 of the 12
on up to 1 billion structures from Noutahi et al. (2023),              metrics. On the more challenging MassSpecGym bench-
excluding NPLIB1 and MassSpecGym validation and test                   mark, FRIGID almost triples the previous state-of-the-art

                                                                   7
          FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

Table 1. De novo structural elucidation performance on NPLIB1 (Dührkop et al., 2021) and MassSpecGym (Bushuiev et al., 2024) datasets,
assuming known chemical formulae. The best performing model for each metric is bold and the second best is underlined. † indicates our
implementations of baseline approaches without public code. Methods are approximately ordered by performance. FRIGID and MolForge
use MIST 2M-aug on NPLIB1 and MIST 4M-aug on MassSpecGym. FRIGID uses 10 refinements on both datasets. For MS-BART on
MassSpecGym, we report accuracy based on 2D InChIKey matching from Appendix C of Han et al. (2025), rather than the full InChIKey
matching accuracy reported in the main text.

                                                           Top-1                                       Top-10
      Model                               Accuracy ↑      MCES ↓        Tanimoto ↑     Accuracy ↑     MCES ↓        Tanimoto ↑
                                                                   NPLIB1
      Spec2Mol                               0.00%         48.57           0.12           0.00%         17.58          0.16
      MADGEN                                 2.10%         20.56           0.22           2.39%         12.69          0.27
      MIST + Neuraldecipher                  2.32%         10.26           0.35           6.11%          8.53          0.43
      MIST + MolForge†                       5.62%         20.72           0.43          11.36%         10.55          0.52
      MIST + MSNovelist                      5.40%         13.10           0.34          11.04%          8.57          0.44
      MS-BART                                7.45%          9.66           0.44          10.99%          8.31          0.51
      DiffMS                                 8.34%         10.46           0.35          15.44%          8.54          0.47
      FRIGID-base (ours)                    13.31%          7.58           0.50         20.15%           6.16          0.56
      FRIGID (ours)                         14.16%          7.16           0.51         25.27%           5.79          0.58
                                                              MassSpecGym
      MIST + MSNovelist                      0.00%         39.84           0.06           0.00%         18.83          0.15
      Spec2Mol                               0.00%         36.78           0.12           0.00%         36.02          0.16
      MIST + Neuraldecipher                  0.00%         22.93           0.14           0.00%         21.76          0.16
      MADGEN                                 1.31%         27.47           0.20           1.54%         16.84          0.26
      MS-BART                                1.26%         16.47           0.23           1.28%         15.12          0.28
      DiffMS                                 2.30%         13.96           0.28           4.25%         11.68          0.39
      FOAM (DiffMS + PubChem)                1.50%         12.21           0.35          10.28%          6.06          0.53
      MIST + MolForge†                       3.29%         31.77           0.31           5.65%         16.67          0.40
      FRIGID-base (ours)                    8.21%          13.16           0.38          9.82%          11.65          0.43
      FRIGID (ours)                         9.05%          12.60           0.39         12.23%          11.41          0.43


Top-1 accuracy, increasing it from 3.29% to 9.05%. On                  Table 2. Number of parameters and inference throughput of
                                                                       FRIGID backbone compared with baseline diffusion models.
NPLIB1, FRIGID achieves 14.16% Top-1 accuracy, a 69.8%                 Throughput evaluated using random samples from the NPLIB1
relative improvement over the leading baseline, and im-                dataset on a single NVIDIA 6000 Ada GPU.
proves structural similarity even in cases where the true
molecule could not be recovered. While FRIGID achieves                                               Inference Latency ↓      Relative
                                                                        Model        # Parameters
3.9× and 6.0× the exact-match accuracy of DiffMS and                                                   (sec. / spectrum)      Speedup
FOAM, respectively, these graph-based models still main-                DiffMS          53.2M               131.2              1.00×
tain competitive performance on the graph-based distance                MADGEN          2.51M               23.80              5.51×
metric, MCES. In Appendix A.1 and Appendix A.2–A.5, we                  FRIGID          247.0M               6.58              20.0×
report additional close/meaningful-match metrics, inference-
time scaling ablations, robustness analyses, and direct
spectra-conditioning ablations. Our DLM achieves strong                onds per spectrum, 20× faster than the graph-based DiffMS
performance on both benchmarks by itself; however, our pro-            (131.2 s/spectrum) and over 3.6× faster than MADGEN
posed inference-time scaling offers performance improve-               (23.80 s/spectrum). This significant speedup can be at-
ments across both benchmarks.                                          tributed to the efficiency of our parallel decoding scheme
Computational efficiency. Table 2 compares the inference               compared to the computationally expensive graph opera-
runtime of the FRIGID backbone against other diffusion                 tions required by existing diffusion models. This low la-
models. Despite using an architecture with 247.0M pa-                  tency provides the computational budget necessary to per-
rameters, FRIGID achieves an inference speed of 6.58 sec-              form massive inference-time scaling (next paragraph) while
                                                                       remaining practical for large-scale spectral annotation.

                                                                   8
                     FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

Table 3. ICEBERG-guided refinement applied to DiffMS on the NPLIB1 benchmark. ICEBERG improves DiffMS substantially,
confirming that the refinement strategy is model-agnostic; however, the resulting latency is much higher than for FRIGID.

                                                     Top-1                                         Top-10                  Inference Compute
         Model                       Accuracy ↑      MCES ↓         Tanimoto ↑       Accuracy ↑   MCES ↓      Tanimoto ↑     (sec./sample) ↓
         DiffMS                       8.34%           10.46            0.35           15.44%        8.54         0.47            131.21
         DiffMS + ICEBERG             13.33%           9.30            0.43           23.29%        6.91         0.54            1423.30
         FRIGID-base (ours)           13.31%          7.58             0.50           20.15%        6.16         0.56             6.58
         FRIGID (ours)                14.16%          7.16             0.51           25.27%        5.79         0.58             41.3


                                          NPLIB1                                     To test whether ICEBERG-guided refinement is specific
                                                                                     to FRIGID, we also apply the same refinement procedure
              0.15         FRIGID                                                    to DiffMS. On NPLIB1, DiffMS improves from 8.34% to
                           Graph Diffusion                                           13.33% Top-1 accuracy and from 0.35 to 0.43 Top-1 Tani-
              0.12



 Accuracy@1
                           Autoregressive
                                                                                     moto (Table 3), confirming that the refinement mechanism it-
                                                              DiffMS
              0.09             MS-BART                                               self is model-agnostic. However, this improvement requires
                                                                                     1423.30 seconds per sample, compared to approximately
              0.06     MSNovelist
                                                                                     41.3 seconds for FRIGID. This reinforces our core claim:
                                          MolForge                                   forward fragmentation guidance transfers across backbones,
              0.03
                                                      MADGEN
                                                                                     but a sequence-based diffusion decoder is what makes itera-
                          10−1        100            101             102             tive refinement practical. Appendix A.2 reports sensitivity
                         Inference Compute (seconds/sample)                          analyses over refinement hyperparameters.
                                    MassSpecGym                                      Pretraining scaling analysis. As illustrated in Figure 1,
              0.10
                                                                                     our DLM backbone exhibits strong scaling behavior with
              0.08                                                                   respect to training compute. Top-1 accuracy on NPLIB1 in-



 Accuracy@1
                                                                                     creases with the amount of compute used during pretraining
              0.06
                                                                                     (approximated by training duration on increasingly large
              0.04                  MolForge                                         datasets). Notably, even at lower compute budgets, FRIGID
                                                     DiffMS                          pushes the accuracy significantly beyond existing baselines,
              0.02          MS-BART            MADGEN
                                                                                     achieving higher accuracy with less training cost than graph-
                       MSNovelist                                                    based diffusion models like MADGEN. This trend suggests
              0.00
                                                                                     that our sequence-based architecture effectively leverages
                        10−1        100        101            102
                         Inference Compute (seconds/sample)                          large-scale unlabeled data, and that further scaling of the
                                                                                     pretraining corpus and model size is a promising avenue for
Figure 4. Inference-time scaling on NPLIB1 and MassSpecGym.                          continued performance gains.
The plots display Top-1 identification accuracy as a function of
inference compute time for FRIGID and baseline methods. The
blue dashed line illustrates FRIGID’s performance from initial
                                                                                     6. Conclusion
generation through 10 rounds of refinement. FRIGID significantly                     In this work, we present FRIGID, a DLM-based framework
outperforms autoregressive baselines (e.g., MS-BART, MSNov-
elist) and graph diffusion models (e.g., DiffMS, MADGEN) in                          for de novo structural elucidation from tandem mass spec-
accuracy, while remaining more efficient than graph diffusion mod-                   tra. In favor of a sequence-based diffusion backbone, we
els.                                                                                 achieve a 20× inference speedup over state-of-the-art graph
                                                                                     diffusion methods, enabling scalable decoder pretraining on
Inference-time compute scaling. Fig. 4 highlights the                                hundreds of millions of molecules without spectrum labels.
trade-off between identification accuracy and inference cost.                        Our efficient DLM architecture enables novel inference-time
FRIGID improves Top-1 accuracy with additional refine-                               scaling, leveraging a neural spectral simulator to iteratively
ment compute (blue dashed line). Ten refinements yield                               detect and correct spectral hallucinations through targeted
a 6.4–10.2% relative improvement over FRIGID-base (Ta-                               masking and denoising. Empirically, FRIGID almost triples
ble 1). Even the base model, without inference-time correc-                          the previous state-of-the-art Top-1 accuracy on MassSpec-
tion, outperforms both autoregressive and graph diffusion                            Gym and yields a 69.8% relative improvement on NPLIB1,
baselines in accuracy while remaining 20 times faster than                           reaching 9.05% and 14.16%, respectively. These results sug-
graph-based methods like DiffMS. This establishes FRIGID                             gest a promising new direction for continued improvements
as a flexible state-of-the-art that allows users to trade com-                       in de novo structural elucidation.
pute for precision on difficult samples.

                                                                                 9
         FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

Software and Data

FRIGID code and models are available at https://
github.com/coleygroup/FRIGID.

Acknowledgments

This work was partly supported by the MIT Generative AI
Impact Consortium (MAGIC) and DSO National Labora-
tories in Singapore. The authors acknowledge the MIT
Office of Research Computing and Data for providing high-
performance computing resources that have contributed to
the research results reported within this paper.


Impact Statement
Advances in computational methods for de novo structure
elucidation can substantially improve the identification of

previously unknown compounds, including metabolites that

serve as diagnostic biomarkers or illuminate underlying

biological processes. These capabilities have broad poten-

tial for positive societal impact across healthcare and life

sciences, with minimal foreseeable risk.

[References removed]
A. Additional Experimental Results
A.1. Additional metrics
Following (Bohde et al., 2025) we report additional metrics to further contextualize how close FRIGID predictions are to the
true molecule even in cases where the true structure cannot be recovered. In Table 4, we report the percentage of FRIGID
samples that correspond to valid molecules as well as the percentage of Top-1 and Top-10 predictions that are “close” and
“meaningful” structural matches according to the definitions of Butler et al. (2023). Specifically, a molecule is a “meaningful”
match if it has an RDKit fingerprint Tanimoto similarity ≥ 0.4 compared to the reference structure, and it is a close match
if the similarity is ≥ 0.675. These thresholds were selected based on domain-expert annotations, and close structural
matches can be considered to be useful in practical settings. As shown in Table 4, FRIGID achieves strong performance,
including achieving close Top-1 predictions on more than half of NPLIB1 test spectra. We also note that FRIGID-base
achieves similarly strong Top-10 performance and is able to consistently generate meaningful and close matches without
any inference-time scaling, however inference-time scaling helps to refine close matches into exact structural matches.
Table 4. Additional evaluation of molecule validity, and percentage above domain-expert-defined Tanimoto thresholds on NPLIB1
(Dührkop et al., 2021) and MassSpecGym (Bushuiev et al., 2024) de novo generation datasets. The best performing model for each metric
is bold and the second best is underlined. † indicates our implementations of baseline approaches without public code. Methods are
approximately ordered by performance. Definitions of meaningful match (Tanimoto similarity of RDKit fingerprints ≥ 0.4) and close
match (Tanimoto similarity of RDKit fingerprints ≥ 0.675) are taken from Butler et al. (2023).

                                 Overall                       Top-1                                       Top-10
  Model                         % Valid ↑    % Meaningful match ↑      % Close match ↑   % Meaningful match ↑       % Close match ↑
                                                                          NPLIB1
  Spec2Mol                        66.5%              4.09%                  0.00%                 8.05%                  0.00%
  MIST + Neuraldecipher          81.78%             65.81%                 28.57%                78.14%                 39.68%
  MIST + MSNovelist              98.60%             32.90%                 11.78%                44.79%                 19.02%
  MIST + MolForge†               79.88%             68.13%                 39.19%                81.20%                 52.14%
  DiffMS                         100.0%             77.10%                 42.82%                87.50%                 59.03%
  FRIGID-base (ours)             100.0%             79.49%                49.08%                 87.06%                60.56%
  FRIGID (ours)                 100.00%             80.59%                51.89%                 87.91%                61.29%
                                                                       MassSpecGym
  Spec2Mol                        68.5%              4.09%                   0%                  27.70%                   0%
  MIST + Neuraldecipher          91.11%             53.75%                 2.50%                 63.37%                 4.27%
  MIST + MSNovelist              98.58%              0.66%                 0.00%                  1.92%                 0.00%
  MIST + MolForge†               73.70%             56.39%                22.40%                 79.00%                30.84%
  DiffMS                         100.0%             78.56%                28.28%                 96.67%                51.74%
  FOAM (DiffMS+PubChem)          100.0%             78.00%                35.55%                 93.66%                62.94%
  FRIGID-base (ours)             100.0%             79.54%                 30.20%                88.81%                 40.87%
  FRIGID (ours)                  100.0%             80.15%                 31.95%                88.45%                 42.17%


A.2. Sensitivity to Refinement Hyperparameters
We evaluate sensitivity to the main refinement hyperparameters on NPLIB1. Specifically, we vary the maximum masking
probability pmax , the number of candidates refined per round (M ), the number of renoised variants per candidate (N ),
and the hallucination penalty weight γ. Across the tested settings, performance varies only modestly, suggesting that the
refinement procedure is reasonably robust and does not depend on a narrow hyperparameter regime.

A.3. MIST Encoders and MolForge Evaluation
We use MIST 2M-aug on NPLIB1 and MIST 4M-aug on MassSpecGym for both FRIGID and our MolForge reimplementa-
tion. Each encoder is trained from scratch on the corresponding experimental training split and synthetic spectra, with the
training procedure described in Appendix B.2.3.
Padding mask. The original MIST implementation adds a boolean mask to attention logits, assigning padded positions a
finite +1 offset rather than −∞. Padding remains in the softmax during training and inference.

                                                                 13
           FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

Table 5. Sensitivity analysis of FRIGID refinement hyperparameters on NPLIB1. The procedure is fairly stable across nearby settings of
pmax , M , N , and γ.

                       γ     pmax    M     N     Acc@1 ↑      Tanimoto@1 ↑        Acc@10 ↑        Tanimoto@10 ↑
                       1     0.75    12     8     14.16%           0.51            25.27%              0.58
                       1     0.50    12     8     14.16%           0.51            23.93%              0.58
                       1     0.50     6     6     14.53%           0.51            26.13%              0.58
                       1     0.75    16     4     14.53%           0.52            25.52%              0.58
                       1     0.25    12     8     14.16%           0.51            24.54%              0.58
                       1     1.00    12     8     15.02%           0.52            25.27%              0.58
                       1     0.75     8    12     14.65%           0.52            25.15%              0.58
                       5     0.75    12     8     13.80%           0.51            24.79%              0.58
                       10    0.75    12    8      14.29%           0.51            24.30%              0.58
Checkpoint and batch size. The MIST vDiffMS checkpoint also exhibits strongly batch-dependent performance (Table 6).
With the same MolForge decoder, reducing the inference batch size from 24 to 1 lowers fingerprint Tanimoto from 0.812 to
0.457 and Top-1 reconstruction accuracy from 31.75% to 10.73%. The unusually high batched performance has not been
reproduced from the documented training recipe, so checkpoint reproducibility is a separate issue from the padding-mask
error.
With MIST 4M-aug, MolForge and FRIGID achieve 3.29% and 9.05% Top-1 accuracy, respectively. Our MIST + MolForge
reimplementation is available at https://github.com/harrylaucngd/MIST-MolForge.
Table 6. MassSpecGym results with different MIST checkpoints and inference batch sizes. Gray rows report vDiffMS checkpoint
diagnostics; B denotes inference batch size.

     Model                                   MIST Tanimoto ↑       Top-1 Acc ↑      Top-1 Tan ↑      Top-10 Acc ↑       Top-10 Tan ↑
     MIST 4M-aug + MolForge                         0.433               3.29%             0.31           5.65%              0.40
     MIST vDiffMS + MolForge (B=1)                  0.457              10.73%             0.37          14.48%              0.41
     MIST vDiffMS + MolForge (B=24)                 0.812              31.75%             0.68          40.55%              0.74
     MIST 4M-aug + FRIGID                           0.433              9.05%              0.39          12.23%              0.43

A.4. Robustness to Imperfect Intermediate Predictions
The main paper evaluates the standard setting where the chemical formula is assumed known and the molecular fingerprint
is predicted from spectra. Here we test robustness when these intermediate signals are imperfect.

A.4.1. ROBUSTNESS TO F ORMULA U NCERTAINTY
To measure robustness to formula annotation errors, we use MIST-CF (Goldman et al., 2023b) to generate the top 5 formula
hypotheses for each test entry. To preserve a fair compute budget, we keep the total number of generated molecules fixed
and distribute that budget across the 5 candidate formulae. While performance degrades without oracle formulae, FRIGID
remains reasonably robust on NPLIB1.
Table 7. Robustness to unknown chemical formulae. We replace the ground-truth formula with the top 5 MIST-CF hypotheses while
keeping the total generation budget fixed. The upper block keeps the MIST fingerprints fixed; the lower block rebuilds them using the
known or predicted formula.

                                                                   Top-1                                      Top-10
   Model                                           Accuracy ↑     MCES ↓        Tanimoto ↑       Accuracy ↑   MCES ↓       Tanimoto ↑
                                                                NPLIB1
   FRIGID-base (fixed FP, known formula)             13.31%        7.58            0.50           20.15%         6.16         0.56
   FRIGID-base (fixed FP, predicted formula)         11.60%        9.85            0.46           16.12%         7.46         0.53
   FRIGID (fixed FP, known formula)                  14.16%        7.16            0.51           25.27%         5.79         0.58
   FRIGID (fixed FP, predicted formula)              12.33%        9.39            0.48           20.76%         7.47         0.54
                                                 NPLIB1: matched raw preprocessing
   FRIGID-base (rebuilt FP, known formula)           13.55%        7.51            0.50           20.15%         6.12         0.56
   FRIGID-base (rebuilt FP, predicted formula)       11.97%        11.23           0.43           16.12%         9.38         0.48
   FRIGID (rebuilt FP, known formula)                14.29%        7.10            0.51           24.54%         5.82         0.58
   FRIGID (rebuilt FP, predicted formula)            11.48%        10.90           0.44           21.00%         9.28         0.50

                                                                  14
          FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

A.4.2. F INGERPRINT Q UALITY D ISTRIBUTIONAL A NALYSIS
We also retrospectively bin test spectra by the Tanimoto similarity between the MIST-predicted fingerprint and the ground-
truth fingerprint. As expected, reconstruction accuracy and structural similarity improve monotonically with fingerprint
quality. Nonetheless, even when the predicted fingerprint has Tanimoto similarity below 0.5, the true molecule can still
occasionally be recovered among the Top-10 predictions, indicating that FRIGID can tolerate nontrivial upstream fingerprint
error.

Table 8. Distributional analysis of FRIGID performance as a function of upstream fingerprint quality. Test spectra are binned by the
Tanimoto similarity between the MIST-predicted fingerprint and the ground-truth fingerprint.

                               Metric             [0.0, 0.25)    [0.25, 0.5)   [0.5, 0.75)     [0.75, 1.0]
                                                                NPLIB1
                               Acc@1 ↑              0.00%          0.00%        10.71%          52.44%
                               Tanimoto@1 ↑          0.16           0.32         0.60            0.90
                               Acc@10 ↑             0.00%          3.32%        28.57%          71.95%
                               Tanimoto@10 ↑         0.19           0.39         0.71            0.93
                                                            MassSpecGym
                               Acc@1 ↑              0.00%          0.06%         8.50%          63.05%
                               Tanimoto@1 ↑          0.15           0.30          0.55           0.87
                               Acc@10 ↑             0.00%          0.35%        17.99%          69.97%
                               Tanimoto@10 ↑         0.18           0.35          0.62           0.89



A.5. Direct Spectra Conditioning Ablation
The two-stage spectra-to-fingerprint-to-structure pipeline is the standard design in modern de novo elucidation systems, but
one might ask whether direct end-to-end spectra conditioning is preferable with a stronger decoder. To test this, we fine-tune
our model directly on spectra-conditioned generation and compare against the fingerprint-conditioned backbone. Direct
end-to-end conditioning consistently hurts exact reconstruction, as shown on NPLIB1. These results support the use of the
intermediate fingerprint as a useful structural prior rather than an unnecessary decomposition.

Table 9. Direct spectra conditioning versus the standard fingerprint-conditioned pipeline. End-to-end conditioning underperforms the
two-stage formulation on NPLIB1.

                                                                 Top-1                                       Top-10
      Model                                    Accuracy ↑       MCES ↓     Tanimoto ↑        Accuracy ↑      MCES ↓   Tanimoto ↑
                                                                NPLIB1
      E2E FT-Base                                5.13%           10.27         0.34            9.40%          8.62       0.42
      E2E FT                                      7.69%           9.49         0.39           14.04%          7.96       0.46
      FRIGID-base (fingerprint-conditioned)      13.31%           7.58         0.50           20.15%          6.16       0.56
      FRIGID (fingerprint-conditioned)           14.16%           7.16         0.51           25.27%          5.79       0.58


A.6. Multimodal Spectroscopic Dataset Overlap
Mismetti et al. (2026) have recently developed a test-time tuning strategy that dynamically adapts a pretrained de novo
elucidation model to the most relevant experimental spectra at inference time. We have omitted a comparison with their
approach because their base model is pretrained on a dataset of simulated spectra (Alberts et al., 2024) which we found
contains substantial amounts of both NPLIB1 and MassSpecGym test structures. The full results of this analysis are shown
in Table 10, where we find more than 10% of both the NPLIB1 and MassSpecGym test sets overlap with the training
set. Additionally, the models used to build this simulated spectra dataset were likely trained on datasets which contain
true NPLIB1 and MassSpecGym test structures. Because of this overlap, it is not possible to fairly compare the method
in Mismetti et al. (2026) to FRIGID and other baselines. While we did not have the capacity to retrain their model from
scratch on cleaned data, we note that their test-time tuning strategy is orthogonal to our inference-time scaling and that
future works may benefit from combining both ideas.

                                                                  15
         FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

Table 10. Analysis of structures in the Multimodal Spectroscopic Dataset (Alberts et al., 2024) also present in the NPLIB1 and
MassSpecGym test splits. Two structures are considered to be a match if they have the same connectivity-based (2D) InChIKeys.


                                                               Train-Test Overlap
                                       Dataset
                                                         # of Structures % of Test Set
                                       NPLIB1                 122            14.90%
                                       MassSpecGym           1820            10.37%




B. Experimental Details
B.1. Model Details
As detailed in Sec. 3.2, we parametrize pθ (x0 | f , C) using a BERT-style masked diffusion language model (MDLM)
with an additional cross-attention mechanism added in each transformer layer to inject information from the conditioning
sequence. We set the MDLM backbone to a 12-layer Transformer encoder with hidden size d=896, H=14 attention
heads, and feed-forward dimension dff =3072, using dropout 0.1 throughout. We tokenize SAFE strings using a byte-pair
encoding (BPE) tokenizer; the resulting vocabulary size is |V|=1880, and we use a maximum token length of 256 (including
[BOS]/[EOS]), padding shorter sequences with [PAD].
Formula conditioning. We encode the precursor formula C as a fixed-dimensional count vector over a set of 30 common
elements, without normalization. For cross-attention conditioning, we represent C as a fixed-length embedding sequence
of length 30 by summing (i) a learnable element embedding, (ii) a learnable count embedding (with counts clipped to a
maximum of 200), and (iii) a learned positional embedding. We apply a conditioning mask that zeros out elements with
count 0. We do not apply formula conditional dropout during training (pdrop,C =0).
Fingerprint conditioning. We condition on a 4096-bit radius-2 Morgan fingerprint. We embed the fingerprint as an
unordered set of active bits, retaining up to 256 indices following canonical bit order; in our training configuration, the
activation threshold is 0 (i.e., all non-zero bits are treated as active). Each active index is mapped to a learnable embedding,
and we apply 3 layers of permutation-equivariant self-attention (without positional encodings) to model interactions among
active substructures, yielding a fingerprint embedding sequence and a corresponding padding mask. For robustness, we
apply fingerprint conditional dropout during training with probability pdrop,f =0.25.
Cross-attention injection. We inject formula and fingerprint conditions via cross-attention sublayers in every Transformer
block (with the same hidden size and number of heads as the backbone). We use a shared cross-attention pathway for the
two modalities.

B.2. Training Details
B.2.1. D ECODER T RAINING
We pretrain the FRIGID-base DLM on the SAFE-GPT molecular corpus (Noutahi et al., 2023), excluding NPLIB1 and
MassSpecGym validation and test structures by connectivity-based (2D) InChIKey. Approximately 17% of the SAFE strings
in the corpus cannot be parsed into valid molecular structures. We retain these samples for pretraining with an all-zero
conditioning mask, since their molecular formulae and fingerprints cannot be computed.
We train with AdamW (Loshchilov & Hutter, 2019) and cosine learning-rate decay (Loshchilov & Hutter, 2017). The largest
model is trained on over 1 billion structures. We use the pretrained decoder directly, as fine-tuning on NPLIB1 did not
improve end-to-end performance (Table 9).
The largest model is trained for 1,000,000 optimization steps with a global batch size of 1024, bfloat16 precision, and
gradient clipping at norm 1.0. We use continuous-time training (T =0), log-linear noise, antithetic time sampling, and
sampling ϵ=10−3 . We maintain an exponential moving average (EMA) of the parameters with decay 0.9999 for evaluation.
AdamW uses β1 =0.9, β2 =0.999, ϵ=10−8 , and zero weight decay. The learning rate increases linearly to 3 × 10−4 over
50,000 warmup steps, followed by cosine decay (CosineAnnealingLR) with Tmax =400,000 and ηmin =10−8 . We optimize
the MDLM reconstruction objective with global-mean loss aggregation and do not use bracket-SAFE tokens.
We set the auxiliary formula-matching loss weight to zero and prioritize formula-matched candidates at inference time.

                                                              16
         FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

B.2.2. ICEBERG T RAINING
We train separate ICEBERG models (Wang et al., 2025a) on the experimental training structures and spectra of NPLIB1 and
MassSpecGym (Table 11). ICEBERG predicts fragments from a candidate structure and assigns their intensities to produce
a simulated MS/MS spectrum.
                         Table 11. Number of training examples used to train each version of ICEBERG.

                                        Dataset      Training structures   Training spectra
                                      NPLIB1                6,810              9,272
                                    MassSpecGym            13,543             101,573

The fragmentation model predicts bond cleavages and is supervised with fragments enumerated and annotated by
MAGMa (Ridder et al., 2014). The intensity model takes these fragments and the candidate structure as input. Both
models are trained with cross-entropy loss. We further fine-tune the intensity model with a contrastive loss against decoy
structures to improve candidate ranking.

B.2.3. MIST T RAINING
Synthetic training data. We train a separate MIST encoder (Goldman et al., 2023a) for each benchmark using experimental
training spectra and synthetic spectra from dataset-specific GLACIER simulators (Wang et al., 2026). For NPLIB1, we
exclude validation and test connectivity InChIKeys from a 104,304,929-entry PubChem catalog, then select 2,000,000
molecules by deterministic hash-priority sampling (seed 20260909). We require at most 100 atoms per molecule and at most
254 occurrences of each element. For each molecule, we simulate two adducts ([M + H]+ and [M + Na]+ ), two instruments
(Orbitrap and QTOF), and five collision energies (10, 20, 30, 40, and 50 eV), yielding 40,000,000 synthetic spectra. We call
this encoder MIST 2M-aug.
For MassSpecGym, we use the official MassSpecGym v1.0 collection of approximately 4 million unlabeled molecules,
which excludes molecules within MCES distance 2 of the test set. We remove two molecules with unsupported formula
counts, leaving 3,922,525 molecules. For each, we sample five collision energies without replacement from 0 to 100 eV in
5 eV increments and use the same two adducts and instruments. This yields 78,450,500 synthetic spectrum–molecule pairs,
which we mix with 194,119 experimental training pairs to train MIST 4M-aug. The MassSpecGym GLACIER simulator is
trained on the experimental training split.
Architecture and objective. Both encoders have 72.3M parameters and predict 4096-bit radius-2 Morgan fingerprints from
peak-formula annotations, using up to 10 peaks per spectrum. Each uses positional–cosine formula embeddings, pairwise
peak features, four peak-attention layers with 16 heads, four fingerprint refinement layers, hidden size 1024, and dropout
0.1. We combine cosine fingerprint loss with soft Tanimoto loss (weight 0.1) and iterative fingerprint supervision (weight
0.4). We augment half of the input spectra with peak dropping (probability 0.1) and multiplicative intensity jitter (log-scale
standard deviation 0.2).
Optimization. Each effective batch contains 8,192 synthetic pairs and either 900 experimental pairs for NPLIB1 or 300 for
MassSpecGym. We train for approximately 50 passes through each synthetic corpus: 244,150 optimizer steps on NPLIB1
and 478,850 on MassSpecGym. We use AdamW for NPLIB1 and Adam for MassSpecGym, both with peak learning rate
2 × 10−4 , weight decay 10−6 , cosine decay, gradient clipping at norm 5, and bfloat16 precision. Warmup lasts 4,883 and
9,577 steps, and EMA decay is 0.999 and approximately 0.9975, respectively.
Checkpoint selection. We evaluate once per synthetic-data epoch and select the EMA checkpoint with the highest validation
fingerprint Tanimoto: step 166,022 for NPLIB1 and step 430,965 for MassSpecGym. We calibrate binarization thresholds
by matching predicted and reference on-bit counts on validation spectra, then fix them at 0.2042523548 for NPLIB1 and
0.1879101470 for MassSpecGym.
Our implementation builds on MIST (Goldman et al., 2023a) with distributed training and synthetic spectrum augmentation.
Code, data-preparation scripts, and training configurations are available at https://github.com/coleygroup/
MIST.
MIST in arXiv v2 (2604.16648v2). For MassSpecGym, we selected PubChem molecules whose structures closely
resembled those of the test molecules and used ICEBERG to simulate their spectra for MIST training. We excluded exact
test structures by connectivity-based (2D) InChIKey, but the selection of augmentation molecules still used test-set structural

                                                              17
         FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

information in a manner we only later determined to be inappropriate (i.e., biasing the molecules selected for ICEBERG
augmentation to be close structural analogs of test structures). Unfortunately, the associated MIST checkpoint was quickly
adopted by several subsequent studies, which now confounds comparison of recently reported results. We have attempted to
contact all authors of papers that report using this prior MIST checkpoint.
The revised evaluations use the MIST 2M-aug and 4M-aug encoders trained as described above. Table 12 compares the
results reported in arXiv v2 and v3. FRIGID Top-1 accuracy changes from 25.03% to 14.16% on NPLIB1 and from 18.29%
to 9.05% on MassSpecGym.


Table 12. FRIGID results reported in arXiv v2 and v3. Version 3 uses MIST 2M-aug on NPLIB1 and MIST 4M-aug on MassSpecGym.
MassSpecGym results are averaged over 17,082 test spectra in v2 and all 17,556 test spectra in v3.

                                                     Top-1                                 Top-10
            Model           Version   Accuracy ↑    MCES ↓      Tanimoto ↑   Accuracy ↑   MCES ↓      Tanimoto ↑
                                                             NPLIB1
            FRIGID-base     v2          19.80%        7.88            0.54     24.41%       6.20         0.61
            FRIGID-base     v3          13.31%        7.58            0.50     20.15%       6.16         0.56
            FRIGID          v2          25.03%        7.10            0.58     33.37%       5.56         0.64
            FRIGID          v3          14.16%        7.16            0.51     25.27%       5.79         0.58
                                                       MassSpecGym
            FRIGID-base     v2          16.09%       15.02            0.41     18.19%       11.95        0.46
            FRIGID-base     v3           8.21%       13.16            0.38      9.82%       11.65        0.43
            FRIGID          v2          18.29%       13.49            0.43     22.00%       11.65        0.47
            FRIGID          v3           9.05%       12.60            0.39     12.23%       11.41        0.43




B.3. Inference-time Scaling Details
Our inference-time scaling procedure implements the cycle-consistent refinement pipeline described in Sec. 4. For
each test spectrum, we obtain a binary fingerprint by thresholding the spectrum-predicted fingerprint probabilities with
ϑ = 0.2042523548 on NPLIB1 and ϑ = 0.1879101470 on MassSpecGym, and treat the molecular formula as known. After
each refinement round, we rank the pool of unique candidates by fingerprint Tanimoto similarity to the predicted fingerprint,
while prioritizing candidates whose molecular formula matches the target formula; we then report Top-k metrics on the
ranked list. Refinement is run for R rounds with a per-round sample budget B. In round 1, we generate B candidates from
scratch using the conditional DLM. In subsequent rounds, we refine the top M unique candidates from the current pool by
constructing N renoised variants per candidate (via masking) and denoising them, yielding up to N · M refined samples;
the remaining budget, B−N · M , is filled with additional from-scratch generations to preserve diversity. By default, we use
B=128, M =12, and N =8. For both datasets, we use R = 11 rounds in total: initial generation followed by 10 refinement
rounds, and evaluate intermediate rounds.
We simulate spectra using ICEBERG with collision energies {10, 20, 30, 40, 50, 60, 70, 80, 90} (eV) and adduct [M +H]+ .
We match simulated and experimental peaks within a 20 ppm tolerance and ignore the precursor peak. For each candidate,
we identify a small set of informative simulated peaks (by intensity thresholding and selecting the top few peaks) and mark
each peak as matched if it lies within the ppm tolerance of any experimental peak; otherwise it is treated as a hallucination.
ICEBERG associates each simulated peak with a fragment, enabling attribution of peaks to atoms in the candidate molecule.
As described in Sec. 4, atom-wise consistency scores are computed, then normalized and aggregated into token-wise
consistency scores, using rewards and penalties from matched and hallucinated peaks, respectively. Finally, tokens with
non-positive scores are independently masked with probability pmax · |Stoken |, where pmax =0.75. The resulting partially
masked sequence is then re-denoised under the original conditions to propose refined candidates.
We maintain a persistent candidate pool across rounds and deduplicate candidates by connectivity (stereochemistry-agnostic)
identifiers to ensure refinement invests compute in genuinely new structures rather than repeated samples. To amortize cost,
ICEBERG calls are batched across molecules and collision energies, and simulated spectra are cached for reuse across
rounds.

                                                              18
          FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

B.4. Compute Benchmarking Details
For our inference compute benchmarks (in Sec. 5.3), we measure the latency in seconds/spectrum on a single NVIDIA 6000
Ada GPU after an initial warmup period. Diffusion models, including FRIGID, DiffMS, and MADGEN, generate many
samples and then apply some ranking procedure to determine the final ranked predictions. Specifically, FRIGID and DiffMS
generate 100 samples, and MADGEN generates 50 samples. The reported seconds/spectrum refers to the total time taken to
generate all samples (which is different for each model). We omit speed comparisons to Spec2Mol (Litsa et al., 2023) and
MIST + Neuraldecipher (Bohde et al., 2025; Le et al., 2020) as the inference code reproduced in Bohde et al. (2025) is not
publicly available. Similarly, to benchmark the GPU hours required to train each baseline in Sec. 5.3, we train each model
for one epoch on a single NVIDIA A100 GPU and multiply by the number of epochs used to train each model.

B.5. Train Compute Scaling Details
In Table 13 we provide settings and additional experimental results for each of the models in our training compute scaling
study. We train each model for a single epoch with increasingly large numbers of training structures ranging from 3.2M to
over 1B. For models with less than 10M training structures, we find that smaller models achieve better empirical performance.
We hypothesize that larger models might be appropriate when scaling training to billions of structures.
Table 13. Compute and accuracy evaluations from progressive scaling of the pretraining set. Across the evaluated pretraining sets, Top-1
and Top-10 reconstruction and structural similarity continue to improve with additional molecules observed.

                   # Training                 Training                 Top-1                       Top-10
                                # Params
                   Structures                GPU Hours      Accuracy ↑     Tanimoto ↑     Accuracy ↑    Tanimoto ↑
                     3.2M        82.5M          3.92          5.25%            0.36        9.28%            0.43
                       8M         82.5M         9.89           8.91%           0.42        14.04%           0.48
                     25.1M       182.2M         54.12         10.38%           0.46        16.85%           0.52
                     49.9M       182.2M        107.83         12.09%           0.48        19.66%           0.54
                    112.8M       182.2M        243.65         13.43%           0.50        21.86%           0.56
                      1.0B       247.0M        2777.77        14.16%           0.51        25.27%           0.58




                                                                  19
          FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

C. FRIGID Predictions
C.1. NPLIB1 Predictions




Figure 5. Examples of selected test spectra from the NPLIB1 dataset where FRIGID makes successful reconstructions. Rows #1 and
#2: Two examples of immediate success, where the true structure was correctly generated and identified as the Top 1 (as in Row #1) or
Top 2 (as in Row #2) candidate in Round 1 (where no inference-time correction has yet been applied). The panels here show the top 5
ranked candidates. Rows #3 and #4: Examples of an eventual success, where FRIGID fails to create the true molecule in earlier rounds,
but eventually corrects its predictions to create the true molecule. Row #3 shows this eventual success after 3 rounds of inference-time
correction; Row #4 after 5 rounds of correction.




                                                                  20
          FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time




Figure 6. Examples of selected test spectra from the NPLIB1 dataset where FRIGID makes errors. Row #1: Failure example where
FRIGID fails to make or rank the true molecule highly, even after iterative refinement. Row #2: Failure case where applying inference-time
correction worsens the Top 1 ranked structure, from a true structure to a slightly mimicked decoy structure. Note that this structure
technically differs in formula and would thus be excluded in a formula filtering step, but we visualize it to highlight a possible failure
mode.




                                                                   21
          FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time

C.2. MassSpecGym Predictions




Figure 7. Examples of selected test spectra from the MassSpecGym dataset. Rows #1 and #2: Two examples of immediate success, where
the true structure was correctly generated and identified as the Top 1 (as in Row #1) or Top 2 (as in Row #2) candidate in Round 1 (where
no inference-time correction has yet been applied). The panels here show the top 5 ranked candidates. Rows #3 and #4: Examples of an
eventual success, where FRIGID fails to create the true molecule in earlier rounds, but eventually corrects its predictions to create the true
molecule. Row #3 shows this eventual success after 3 rounds of inference-time correction; Row #4 after 4 rounds of correction. Row #4’s
intermediate molecules show a progressive improvement in structural similarity leading up to the discovery of the true structure. Row #5:
Failure example where FRIGID fails to make or rank the true molecule highly, even after iterative refinement.




                                                                     22
```

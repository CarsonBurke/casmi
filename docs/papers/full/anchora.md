<!-- Source: OpenReview forum g4n0Jwuo0x (https://openreview.net/forum?id=g4n0Jwuo0x), ICLR 2027 submission, anonymous authors, 21-page PDF fetched 2026-11-19. Text is the native PDF text layer of the reading-list edition ~/Documents/repositories/reading-list/markdown/2026-anonymous-anchora-retrieval-guided-aems-completion/ (pages/NNNN.txt), with line-number gutters and running headers removed and the reference list removed. Reading order, equations and tables are as extracted and NOT certified; tables and figures are page images in that edition (pages/NNNN.png) and the transcribed tables in ../anchora.md were checked against them. -->

<!-- page 1 -->

ANCHORA: RETRIEVAL-GUIDED AEMS COMPLETION
FOR MOLECULAR STRUCTURE ELUCIDATION FROM
TANDEM MASS SPECTRA
Anonymous authors
Paper under double-blind review
ABSTRACT
Inferring molecular structure from tandem mass spectra is difficult because isomers
can share same formula and similar fragments. Structure-database retrieval is appli-
cable when the target or a close analogue is covered, but depends strongly on library
coverage and cannot directly recover an out-of-library target. De novo generation
can propose unseen molecules, yet constraining an entire molecular graph from
sparse spectral evidence creates a large search space and can cause structural drift.
To combine retrieval reliability with generative reach, we introduce ANCHORA, a
retrieval-augmented generation framework based on an anchor-extended molecular
scaffold (AEMS), which explicitly encodes side-chain anchoring points. Given a
spectrum and formula, ANCHORA ranks formula-compatible complete molecules,
extracts AEMS from the top reference, and represents it as a canonical AEMS–
SAFE prefix for side-chain completion by a pretrained discrete diffusion model.
Large-scale completion pretraining and spectrum–decoder adaptation support gen-
eration, while three ICEBERG-guided refinement rounds edit complete molecules
without preserving the prefix, providing a spectrum-guided correction route beyond
an erroneous prior. Reference-guided top-1 exact accuracy reaches 38.98% on
CANOPUS and 23.50% on MassSpecGym, exceeding the best baseline by 13.95
and 5.21 points, respectively. Zero-shot evaluation further shows that Anchora-
Base improves top-1 accuracy over FRIGID-base by 5.10–27.14 percentage points,
supporting robustness to distribution shifts. These results prove that ANCHORA
bridges chemical-structure retrieval and de novo molecular generation for MS/MS
structure elucidation.
1
INTRODUCTION
Tandem mass spectrometry (MS/MS) supports metabolomics, environmental analysis, natural-product
discovery, and chemical annotation (Kind et al., 2018). Reference collections such as MassBank and
GNPS are widely used (Horai et al., 2010; Wang et al., 2016), yet incomplete, instrument-dependent
fragmentation and isomeric ambiguity still hinder exact molecular-graph recovery. Structure elucida-
tion must reconcile sparse spectral evidence with global chemical validity.
Retrieval-based methods rank known molecules from structure databases such as PubChem, ChEBI,
and ChemSpider (Kim et al., 2016; Hastings et al., 2016; Pence & Williams, 2010). It is informative
when the target or a close analogue is indexed, but cannot return structures outside its candidates. De
novo generative models can propose unseen molecules (Shrivastava et al., 2021; Butler et al., 2023;
Litsa et al., 2021; Stravs et al., 2022; Wang et al., 2025b; Bohde et al., 2025; 2026), yet reconstructing
an entire molecule structure from sparse peaks creates a much larger search space and struggling to
generate accurate structure.
In order to reduce the search space of generative models, recent methods make attempts to constrain
generation with structural priors. MADGEN fixes a retrieved Murcko scaffold (Wang et al., 2025b),
while MSAnchor fixes a predicted anchor-extended molecular scaffold (AEMS) with explicit side-
chain attachment sites (Qin et al., 2026). However, two challenges remain, (1) Selecting informative
priors. An informative prior should capture both the scaffold and its attachment sites. Matching a
spectrum only to reduced scaffolds can discard substituent evidence that helps distinguish candidate
1

<!-- page 2 -->

priors. (2) Keeping the generation flexible. An inferred scaffold or attachment pattern can be wrong.
Keeping it fixed throughout generation excludes the target whenever that prior is incompatible, even
if the remaining structure is generated correctly.
Addressing the challenges, we introduce Anchora, which selects references at the full-molecule level
and uses their AEMS to guide initial generation. Ranking formula-compatible complete molecules
retains both scaffold and substituent information before the selected reference is reduced to a scaffold
with explicit attachment sites.
Anchora completes the missing side chains through a reversible AEMS-SAFE representation that
preserves attachment correspondence. Subsequent spectrum-guided refinement permits edits to entire
candidate molecules, allowing exploration beyond the initial scaffold. Together, these stages use the
retrieved prior to focus the initial search while keeping later molecular edits flexible.
Our main contributions are summarized as follows:
• Retrieval-guided anchored completion. We introduce Anchora, which selects AEMS priors
through complete-molecule retrieval, retaining both scaffold and substituent evidence. It combines
anchored completion with full-molecule refinement that permits edits beyond the fixed prefix.
• Attachment-consistent completion learning. We develop a reversible AEMS–SAFE representa-
tion that preserves attachment correspondence through scaffold canonicalization. This enables
completion-only diffusion training with large-scale pretraining and joint spectrum–decoder adap-
tation.
• Benchmark and transfer evaluation. With retrieved priors, Anchora achieves 38.98% and
23.50% top-1 accuracy on CANOPUS and MassSpecGym, respectively. Anchora-Base also
outperforms FRIGID-base in zero-shot evaluation across five external spectral libraries.
2
RELATED WORK
2.1
MOLECULAR STRUCTURE ELUCIDATION FROM MS/MS
Database-search pipelines rank enumerated molecules using in silico fragmentation (Wolf et al.,
2010; Ruttkies et al., 2016; Allen et al., 2014; Djoumbou-Feunang et al., 2019), fragmentation
trees (B¨ocker & D¨uhrkop, 2016; D¨uhrkop et al., 2019), or predicted fingerprints (Heinonen et al.,
2012; D¨uhrkop et al., 2015). MIST predicts fingerprints with formula-aware transformers (Goldman
et al., 2023), whereas CSU-MS2 learns spectrum–structure embeddings (Xie et al., 2025). These
methods efficiently exploit known chemistry, but their outputs remain library-bound. Direct spectrum-
to-scaffold matching additionally reduces structural evidence before ranking. Anchora instead ranks
complete molecules, extracts AEMS only after selection, and generates the unresolved structure.
Learned comparison signals include spectrum embeddings (Huber et al., 2021a;b), structure-to-
spectrum predictors (Wei et al., 2019; Zhu et al., 2020; Young et al., 2024; Li et al., 2024), and
joint spectrum–molecule embeddings (Kalia et al., 2025). They improve similarity or forward
prediction but do not remove library bounds by themselves. ICEBERG models chemically structured
fragmentation and supplies the simulated spectra used for Anchora’s refinement (Wang et al., 2025a).
Generative methods can leave an indexed collection: MassGenie, MS2Mol, and Spec2Mol map spec-
tra to molecular strings (Shrivastava et al., 2021; Butler et al., 2023; Litsa et al., 2021); MSNovelist
decodes predicted fingerprints under formula constraints (Stravs et al., 2022); and graph methods
model atoms and bonds directly (Wang et al., 2025b; Bohde et al., 2025). FRIGID combines SAFE
generation, molecular pretraining, and iterative correction (Bohde et al., 2026). This openness
requires whole-structure inference. Anchora narrows the primary search to AEMS completion, then
restores full-molecule editing for prior correction.
2.2
SCAFFOLD-CONDITIONED GENERATION
Bemis–Murcko frameworks retain rings and linkers (Bemis & Murcko, 1996) and organize analogue
exploration (Hu et al., 2016). Scaffold- and fragment-conditioned generators preserve supplied cores
while constructing substituents (Li et al., 2020; Lim et al., 2020; Podda et al., 2020; Green et al.,
2021), but a bare scaffold omits attachment sites. MADGEN fixes a retrieved scaffold; MSAnchor
2

<!-- page 3 -->

Figure 1: Anchora overview. a, Structure-database retrieval supplies an AEMS prior, fixed-prefix
diffusion completes its sidechains, and simulated-spectrum feedback refines full molecules to explore
alternatives beyond the retrieved prior. b, Formula-compatible molecules are ranked against a MIST-
predicted spectrum fingerprint; the top reference supplies AEMS rather than a complete output
structure.
predicts AEMS and preserves its edges during graph diffusion (Wang et al., 2025b; Qin et al., 2026).
These constraints ensure prior consistency but propagate an incompatible prior through conditional
generation. Anchora uses AEMS–SAFE completion for efficient constrained search, then sends
complete molecules to a generator that need not preserve the prefix.
2.3
MOLECULAR STRINGS AND DISCRETE DIFFUSION
SMILES is compact and ubiquitous (Weininger, 1988), while SELFIES guarantees robust decod-
ing (Krenn et al., 2020). SAFE represents connected fragments whose paired closures recover
molecular connectivity (Noutahi et al., 2024); its boundaries suit scaffold completion, but standard
conversion does not define a canonical AEMS prefix/completion split. Anchora adds canonical
anchored-prefix construction, closure reconciliation, and verified reverse conversion, forming a
common interface from retrieved AEMS to diffusion training and decoding.
Diffusion reverses progressive corruption (Sohl-Dickstein et al., 2015; Ho et al., 2020); categorical
variants act on discrete states (Austin et al., 2021; Hoogeboom et al., 2021) for graph and masked-
language generation (Vignac et al., 2023; Sahoo et al., 2024; Lou et al., 2024). Classifier-free
guidance adds conditional control (Ho & Salimans, 2022), while DiffMS and FRIGID apply discrete
diffusion to molecules (Bohde et al., 2025; 2026). Anchora specializes it to fixed-prefix completion
with a completion-only loss and separate length model, then uses ICEBERG as a complementary
signal for unrestricted full-molecule refinement (Wang et al., 2025a).
3
METHOD
3.1
PROBLEM FORMULATION AND SYSTEM OVERVIEW
Given an MS/MS spectrum s, known molecular formula f, and structure database D, Anchora returns
ranked molecular graphs {gi}. It retrieves d∗∈D, extracts its AEMS prior a, and samples
g ∼pθ(g | s, f, a).
(1)
Reference AEMS comes from the top database candidate; target-derived oracle AEMS estimates
performance with a correct prior.
The three stages are retrieval, fixed-prefix sidechain completion, and full-molecule refinement
(Figure 1a). Refinement can mask and regenerate any molecular region without preserving the
prefix, providing a correction route beyond an erroneous prior. Queries without usable AEMS use
full-molecule generation.
3.2
SPECTRUM-GUIDED AEMS RETRIEVAL
CSU-MS2-DB contains 672,681 deduplicated structures from 23 databases (Xie et al., 2025). We
use its molecular records, not its cross-modal encoder. Retrieval recalls exact-formula candidates
3

<!-- page 4 -->

Figure 2: Canonical AEMS–SAFE grammar. Aspirin is split into an anchored scaffold and two
sidechains. Paired closures restore the cut bonds: encoding gives fixed prefix c1ccc2c3c1. and
completion O3C(C)=O.C2(=O)O, while decoding reverses the process. Diffusion fixes prefix-side
closures and generates their sidechain partners.
with nonempty Murcko scaffolds, broadens to mass-compatible candidates when necessary, and
canonicalizes and deduplicates the results. MIST predicts ˆz = Eϕ(s, f); candidate d has Morgan
fingerprint m(d) (Morgan, 1965; Rogers & Hahn, 2010). We minimize their cosine distance,
δ(d | s, f) = 1 −
ˆzTm(d)
∥ˆz∥2∥m(d)∥2
(2)
selecting
d∗= arg min
d∈C(f) δ(d | s, f),
(3)
where C(f) is the recalled set (Figure 1b). Full-candidate fingerprints retain core and substituent
evidence until selection; only then is the reference compressed into AEMS for generation.
3.3
AEMS–SAFE GRAMMAR AND BIDIRECTIONAL CONVERSION
AEMS extraction.
AEMS explicitly encodes side-chain anchoring points on a molecular scaf-
fold (Qin et al., 2026). Given a molecular graph g, we extract its Murcko scaffold S(g) and cut every
bond with exactly one endpoint in the scaffold. This yields an anchored scaffold and one or more
sidechain components. In SAFE, each cut is represented by a paired closure, with one endpoint in the
scaffold prefix and the other in the completion; the bond symbol is retained when reconnecting the
two parts.
SMILES to AEMS–SAFE.
A direct cut is not yet canonical because serialization order and scaffold
symmetry can permute attachment sites. Anchora therefore canonically ranks the atoms of g, selects
the lowest-ranked scaffold atom as the serialization root, and applies a scaffold–sidechain SAFE
cut. The rooted encoding places the anchored scaffold before the first fragment separator and the
detached sidechains after it. We decode the raw prefix into a graph with dummy cut atoms, remove
temporary annotations, canonicalize the anchored graph, and re-encode it to obtain the authoritative
prefix PAEMS.
Because canonicalization may permute symmetry-equivalent anchors, prefix and completion must
be constructed jointly. We enumerate graph isomorphisms from the raw anchored scaffold to its
canonical form, apply each induced closure mapping to the sidechain string, and keep only mappings
whose full SAFE string decodes to the same canonical molecular graph as the input. The resulting
grammar is
[BOS]; PAEMS; .; Csidechain; [EOS],
(4)
where the period marks the prefix/completion boundary and Csidechain contains the missing fragments.
Closure numbers pair serialized endpoints rather than denote atom attributes or chemical labels. For
aspirin, the procedure yields
c1ccc2c3c1.O3C(C)=O.C2(=O)O,
(5)
where c1ccc2c3c1. is the fixed prefix and the remaining tokens form the completion. For this
molecule, the raw and canonical anchored serializations coincide, so no closure relabeling is needed.
4

<!-- page 5 -->

Figure 3: AEMS-conditioned completion diffusion. Spectrum, formula, and AEMS determine the
fingerprint, completion length, and decoder conditions. The decoder restores the canonical AEMS
prefix at every step, generates only the masked completion, and decodes the resulting SAFE sequence
to a molecular graph.
AEMS–SAFE to SMILES.
The reverse converter joins prefix and completion, resolves paired
closures, restores cut bonds, and emits canonical SMILES. Training examples must reconstruct the
input graph. Generated candidates instead undergo decoding and formula/AEMS checks, without
access to the target structure.
3.4
AEMS COMPLETION DIFFUSION
Figure 3 shows how Anchora turns AEMS completion into conditional masked diffusion. The
spectrum encoder maps the experimental spectrum and molecular formula to a probabilistic fingerprint
ˆz = Eϕ(s, f). Separate self-attention encoders transform the active fingerprint bits and elemental
composition into condition tokens, which the SAFE decoder reads through cross-attention. In parallel,
a probabilistic length model estimates
L ∼qψ(L | f, a),
(6)
where L counts tokens after the AEMS boundary, excluding the observed prefix. Generation starts
from
x1 = [BOS] PAEMS . [MASK]L [EOS].
(7)
Let Jp and Jc denote prefix and completion positions. A log-linear schedule masks completion
tokens; prefix tokens are restored after forward corruption and every reverse transition,
xt,j = x0,j
∀j ∈Jp.
(8)
The decoder thus preserves AEMS and prefix-side closures while generating all completion atoms,
bonds, branches, separators, and closure partners. Denoising loss applies only to Jc:
Lcomp = Et,xt

1
|Jc|
X
j∈Jc
ℓ(x0,j, pθ(x0,j | xt, t, ˆz, f, PAEMS))

.
(9)
This construction makes training and inference identical at the prefix/completion boundary. In
particular, the completion-side digits in Equation 5 are generated by diffusion; they are not inserted
by a deterministic post-processing rule.
During joint adaptation, spectrum-predicted fingerprints replace structural fingerprints. The encoder
and decoder optimize completion loss together with binary cross-entropy LFP against target molecular
fingerprints:
Ljoint = Lcomp + λfpLFP.
(10)
At inference, the same spectrum-predicted fingerprint is also compared with candidate Morgan
fingerprints to rank generated structures, aligning generation and selection around a shared spectrum-
derived signal.
5

<!-- page 6 -->

3.5
TRAINING CURRICULUM
Training has four stages. General SAFE initialization learns molecular syntax, token co-occurrence,
and full-molecule editing without a fixed/generated boundary. Large-scale AEMS completion
pretraining learns sidechain and closure statistics from codec-verified structures beyond the paired
benchmarks (Section 4). It conditions on formula, structural fingerprint, and canonical prefix,
restricting masking and loss to sidechains.Dataset adaptation continues completion training on
CANOPUS or MSG training structures, using structure-derived fingerprints to adapt the decoder to
benchmark-specific sidechain chemistry without updating the spectrum encoder. Spectrum–decoder
joint adaptation replaces structural with predicted fingerprints and trains both modules under Ljoint,
reducing the conditioning mismatch. Section 4.6 evaluates these transitions.
3.6
THREE-ROUND FULL-MOLECULE REFINEMENT
Fixed-prefix completion cannot revise retrieval errors, so refinement decodes candidates into ordinary
SMILES and permits editing anywhere, following FRIGID’s ICEBERG-guided workflow (Bohde
et al., 2026). The editor is the frozen FRIGID-base full-molecule diffusion model, trained on
SAFE-GPT molecular structures with formula and fingerprint conditioning. It shares the completion
decoder’s general initialization but has independent parameters during inference and does not preserve
the AEMS prefix.
Observed and predicted spectra are separately normalized by their maximum intensities and filtered
at intensity 0.05. For each retained predicted peak m, discrepancy is the distance to its nearest
observed peak, d(m) = minx |m −x|. We select up to three peaks with the largest discrepancies,
without an additional distance threshold; a 20-ppm window excludes only the predicted precursor
peak. The union of their fragment atoms defines the editing region. Unmatched observed peaks
without predicted fragments do not directly trigger masking.
Selected atoms map to SMILES character spans and then to tokens through tokenizer offsets. Each
selected token is independently masked with probability 0.5, giving a variable mask size. Mapping
failure invokes a full-sequence mask; missing predicted spectra skip editing for that candidate without
removing the query or existing candidates.
Each round takes up to K = 16 unique ranked molecules and draws M = 4 independent masked
variants per molecule. The resulting edits, fresh completions, and retained candidates are merged and
deduplicated. Formula-and-AEMS-compatible candidates precede formula-compatible and remaining
fallback candidates; within each tier, Morgan Tanimoto similarity to the jointly adapted encoder’s
predicted fingerprint determines ranking. This preserves AEMS-guided ranking while allowing
whole-molecule exploration. Queries lacking usable AEMS use full-molecule generation followed by
the same refinement.
4
EXPERIMENTS
Our evaluation try to answer three research questions: RQ1 Main Comparison. Compared with
baselines, how does ANCHORA perform on commonly used benchmarks? RQ2 Ablation Study. How
do the components in the method affect performance? RQ3 Zero-Shot Transferring. Can the model be
transferred to external spectral libraries? We compare against published baselines on two benchmarks,
analyze retrieval, training, and refinement, and evaluate frozen models on five external libraries.
4.1
DATASETS AND BASELINES
We evaluate on CANOPUS and MassSpecGym (MSG) using established splits (D¨uhrkop et al., 2021;
Bushuiev et al., 2024). CANOPUS contains curated GNPS spectrum–structure pairs, while MSG
uses a standardized split with stronger structural separation between train and test molecules. All
methods receive the molecular formula.
For zero-shot transfer, we additionally use five external GNPS libraries (Wang et al., 2016): ECRFS,
Pesticides, MIADB, IQAMDB, and WineDB, from the public exports dated 20 September 2026.
Molecules overlapping CANOPUS supervised training data are removed using the connectivity block
of non-stereochemical InChIKeys. These spectra are used only for evaluation.
6

<!-- page 7 -->

Table 1: Results on CANOPUS and MassSpecGym (MSG). Prior quality is exact Murcko-scaffold and
strict AEMS-signature accuracy on queries with defined target AEMS; oracle is 100% by construction,
and MADGEN reports published SPA. Anchora-Base includes initial AEMS completion and full-
molecule routing; Anchora adds three refinement rounds. Baselines are from the cited studies. Bold
and underline mark the best and second-best non-oracle structure results; prior columns are not
ranked.
Prior quality
Top-1
Top-10
Model
Scaf. (%) ↑AEMS (%) ↑Acc. (%) ↑MCES ↓Sim. ↑Acc. (%) ↑MCES ↓Sim. ↑
CANOPUS
MADGEN
17.70
–
2.10
20.56
0.22
2.39
12.69
0.27
DiffMS
–
–
8.34
11.95
0.35
15.44
9.23
0.47
MSAnchor
–
–
8.51
11.12
0.38
16.90
8.95
0.49
FRIGID
–
–
25.03
7.10
0.58
33.37
5.56
0.64
Anchora-Base (Reference)
66.53
59.78
36.86
5.54
0.64
39.85
4.69
0.68
Anchora (Reference)
66.53
59.78
38.98
5.42
0.65
41.72
4.63
0.68
Anchora-Base (Oracle)
100.00
100.00
60.27
2.39
0.83
68.74
1.47
0.89
Anchora (Oracle)
100.00
100.00
64.38
2.22
0.85
70.86
1.48
0.89
MassSpecGym
MADGEN
13.20
–
1.31
27.47
0.20
1.54
16.84
0.26
DiffMS
–
–
2.30
18.45
0.28
4.25
14.73
0.39
MSAnchor
–
–
4.73
13.92
0.37
6.16
12.53
0.46
FRIGID
–
–
18.29
13.49
0.43
22.00
11.65
0.47
Anchora-Base (Reference)
45.14
43.27
21.63
10.70
0.49
22.95
9.45
0.53
Anchora (Reference)
45.14
43.27
23.50
10.57
0.50
25.04
9.42
0.54
Anchora-Base (Oracle)
100.00
100.00
49.33
3.52
0.81
54.75
2.36
0.86
Anchora (Oracle)
100.00
100.00
52.94
3.30
0.82
58.37
2.31
0.87
We compare with MADGEN, DiffMS, MSAnchor, and FRIGID using published top-1 and top-10
results (Wang et al., 2025b; Bohde et al., 2025; Qin et al., 2026; Bohde et al., 2026). Anchora uses
either a retrieved reference AEMS or a target-derived oracle AEMS. Anchora-Base performs initial
completion with full-molecule routing, while Anchora adds three refinement rounds. Zero-shot
transfer compares frozen CANOPUS-trained Anchora-Base and FRIGID-base models.
4.2
EVALUATION METRICS
At k ∈{1, 10}, Acc@k measures exact target recovery, Sim@k the maximum target–candidate
Morgan Tanimoto similarity, and MCES@k the minimum maximum-common-edge-subgraph dis-
tance (Kretschmer et al., 2023). Acc and Sim are maximized; MCES is minimized. Predictions are
canonicalized and deduplicated. Scaffold Acc. measures exact Murcko-scaffold recovery, and AEMS
Acc. exact constraint-signature recovery.
4.3
EXPERIMENTAL SETTINGS
Following DiffMS (Bohde et al., 2025), we pretrain on 2.71 million AEMS completions from HMDB,
DSSTox, COCONUT, and MOSES (Wishart et al., 2022; Williams et al., 2017; Sorokina et al.,
2021; Polykovskiy et al., 2020). Molecules used for completion retraining are deduplicated by
non-stereochemical InChI, excluding overlaps with CANOPUS/MSG validation and test sets and
the five external GNPS test libraries. NGBoost predicts completion length (Duan et al., 2020).
Anchora uses 128 initial attempts; each of three refinement rounds adds 64 completions and up to 64
full-molecule edits, for up to 512 generation attempts. Valid unique candidates are ranked, with at
most 100 returned; K = 16 transition candidates each receive M = 4 masked variants.
For external GNPS evaluation, we retain spectra with supported positive-ion adducts, valid single-
component structures with computable formulas, and nonempty MS/MS peaks, yielding 1,066 spectra.
CANOPUS-trained models are evaluated directly without external-library training or fine-tuning.
7

<!-- page 8 -->

Table 2: Zero-shot transfer to five GNPS libraries using frozen CANOPUS generation models without
refinement; n counts eligible spectra. Scaf./AEMS evaluate generated Top-1 structures. Other metrics
follow Table 1; bold marks the best result per library.
Structural match
Top-1
Top-10
Model
Scaf. (%) ↑AEMS (%) ↑Acc. (%) ↑MCES ↓Sim. ↑Acc. (%) ↑MCES ↓Sim. ↑
ECRFS (n = 56)
FRIGID-base
32.14
19.64
14.29
7.09
0.39
21.43
5.50
0.48
Anchora-Base (Reference)
60.71
51.79
25.00
5.43
0.48
30.36
4.57
0.55
Pesticides (n = 90)
FRIGID-base
37.78
35.56
25.56
9.00
0.47
28.89
7.26
0.53
Anchora-Base (Reference)
84.44
83.33
34.44
6.02
0.63
36.67
4.61
0.69
MIADB (n = 239)
FRIGID-base
0.84
0.00
0.00
15.03
0.23
0.00
13.01
0.27
Anchora-Base (Reference)
27.20
25.52
13.81
10.06
0.43
14.23
8.93
0.45
IQAMDB (n = 269)
FRIGID-base
7.43
1.86
1.12
11.08
0.33
1.12
9.86
0.37
Anchora-Base (Reference)
67.29
43.49
28.25
3.28
0.70
37.17
2.50
0.74
WineDB (n = 412)
FRIGID-base
30.10
13.11
8.50
13.11
0.34
10.44
9.92
0.40
Anchora-Base (Reference)
51.46
26.21
13.59
7.99
0.44
16.99
6.89
0.49
4.4
MAIN RESULTS
Table 1 shows that Anchora improves both exact recovery and structural similarity. Reference-guided
Acc@1 reaches 38.98% on CANOPUS and 23.50% on MSG, exceeding FRIGID by 13.95 and
5.21 percentage points, respectively. Higher Acc@10 and Sim, together with lower MCES, indicate
that the benefit extends beyond top-ranked exact matches. This pattern is consistent with the role
of AEMS in narrowing the search around a plausible molecular core while retaining flexibility for
spectrum-conditioned side-chain reconstruction.
Prior-quality results support this interpretation.
Reference Scaffold/AEMS Acc.
reaches
66.53%/59.78% on CANOPUS and 45.14%/43.27% on MSG. Scaffold accuracy exceeds MAD-
GEN’s published results, while both metrics outperform CSU-MS2 (Xie et al., 2025) under matched
test subsets and prior-quality definitions (Figure 4c). The latter comparison shows that the advantage
extends beyond core identity to attachment-site specification, which determines where molecular
completion can proceed. These results support the design rationale of retaining core and substituent
evidence during complete-molecule ranking before compressing the selected reference into an AEMS
prior.
In targeted or multimodal applications, external structural evidence—such as a known synthetic
scaffold, a characterized congener, or NMR-resolved attachment sites—may specify an AEMS while
leaving the complete molecule unknown. We therefore evaluate target-derived oracle AEMS to model
this setting and separate prior selection from molecular completion. With oracle AEMS, Acc@1 rises
to 64.38% on CANOPUS and 52.94% on MSG. The strong performance under known AEMS shows
that Anchora has a high performance ceiling when supplied with an accurate structural prior, while
the reference–oracle gap highlights the importance of prior quality.
4.5
ZERO-SHOT TRANSFER TO EXTERNAL SPECTRAL LIBRARIES
To test whether Anchora’s gains extend beyond benchmark-specific distributions, we evaluate frozen
CANOPUS-trained models on five external GNPS libraries after removing overlaps with CANOPUS
training data. No external fine-tuning or refinement is used, isolating the transferability of retrieval-
guided AEMS completion.
8

<!-- page 9 -->

Figure 4: Retrieval, training, and refinement analysis. a, CANOPUS training-curriculum ablations
under reference (left) and oracle (right) priors. b, Acc@1 gain across three refinement rounds. c,
Scaffold and AEMS prior accuracy of the CSU-MS2 contrastive retriever and Anchora retrieval
on CANOPUS and MSG. d, Top-1 predictions satisfying the target AEMS before and after three
refinement rounds. Complete training and refinement values are provided in Appendix B.
Anchora-Base improves Acc@1 over FRIGID-base by 5.10–27.14 percentage points across all five
libraries (Table 2), with consistent gains in Acc@10, MCES, and Sim. Notably, it recovers exact
structures on MIADB and IQAMDB, where FRIGID-base achieves little exact recovery. These
results show that reference-guided completion remains effective when full-molecule generation
transfers poorly, supporting generalization beyond the CANOPUS distribution while indicating
library-dependent transfer difficulty.
4.6
ABLATION STUDIES
Figure 4a shows complementary gains from large-scale completion pretraining and joint adapta-
tion. Relative to the standard curriculum, their combination raises reference Acc@1/Acc@10 from
33.25%/36.49% to 36.86%/39.85% and oracle accuracy from 52.55%/62.76% to 60.27%/68.74%.
Intermediate variants indicate that joint adaptation contributes the larger exact-recovery gain, while
large-scale pretraining supplies complementary improvements. Appendix Table 4 reports all variants.
The first refinement round contributes the largest step. Across three rounds, Acc@1 gains are
2.12/4.11 points for CANOPUS reference/oracle and 1.87/3.61 for MSG (Figure 4b). Target-AEMS
Top-1 rises from 57.49% to 59.51% and from 39.72% to 41.98%, respectively (Figure 4d). Because
full-molecule editing is not confined to completion, these gains support a route beyond the fixed
prefix without implying universal correction. Appendix Table 5 gives absolute values.
Predicting completion rather than full target length reduces token RMSE from 5.33 to 3.18 and raises
AEMS pass from 62.92% to 74.99%, while preserving Acc@1 (Appendix Table 7).
MADGEN with the same structure source.
We replace MADGEN’s candidate source with CSU-
MS2, retain its official generation checkpoints and splits, and train its retrievers using the official
procedure.
9

<!-- page 10 -->

Table 3: MADGEN with CSU-MS2 and Anchora-Base (Reference), using method-specific test splits.
Prior and Acc values are percentages; MCES is minimized and other metrics are maximized.
Prior quality
Top-1
Top-10
Dataset
Method
Scaf. AEMS
Acc. MCES Sim.
Acc. MCES Sim.
CANOPUS MADGEN
37.46
–
5.59
15.94 0.29
9.97
14.62 0.37
Anchora-Base 66.53
59.78 36.86
5.54 0.64 39.85
4.69 0.68
MSG
MADGEN
36.67
–
2.36
34.68 0.22
4.89
33.57 0.28
Anchora-Base 45.14
43.27 21.63
10.70 0.49 22.95
9.45 0.53
Table 3 shows that Anchora-Base has higher scaffold accuracy and better values for all six generation
metrics on both datasets. These results demonstrate Anchora’s competitiveness in both obtaining
informative priors and reconstructing complete molecules.
5
DISCUSSION
Anchora combines complementary retrieval and generation. Formula-constrained full-molecule
retrieval retains core and substituent evidence before compressing the reference into AEMS; AEMS–
SAFE completion then narrows the generation space. Prefix-free full-molecule refinement can correct
an incompatible prior, but correction still depends on ranking. The reference–oracle gap therefore
shows that prior selection remains the main bottleneck.
6
CONCLUSION
Anchora unifies retrieval and de novo generation for known-formula MS/MS elucidation through
AEMS retrieval, reversible AEMS–SAFE completion, curriculum training, and full-molecule re-
finement. On CANOPUS and MassSpecGym, it improves exact recovery and structural similarity
while retaining a route beyond the retrieved molecule. Zero-shot evaluation on five external GNPS
libraries further shows consistent gains over FRIGID-base, supporting transfer beyond the benchmark
distributions. Future work will explore uncertainty-aware multi-prior retrieval.
10

<!-- page 11 -->

AI USE STATEMENT
Generative AI tools assisted with code inspection and manuscript drafting, LaTeX preparation,
and build-quality checks. They were not used to create experimental spectra, molecular labels, or
numerical measurements. The authors verified technical descriptions and reported values, reviewed
the manuscript and citations, and take responsibility for the final content.
REPRODUCIBILITY STATEMENT
The experimental settings describe the data sources, training, inference budget, and metrics. The
anonymous supplement provides the AEMS–SAFE codec, data-construction, training, and inference
code, configuration examples, environment information, and data-access instructions. Public datasets
remain governed by their providers’ terms.

[References removed.]

Table 4: CANOPUS training-curriculum ablation at the base-generation stage before iterative refine-
ment. “Large AEMS” denotes large-scale completion pretraining; “Full joint” denotes spectrum–
decoder adaptation. All variants use the same B=128 evaluation and full-molecule routing. Values
are percentages.
Training stage
Reference prior
Oracle prior
AEMS pass (%)
Large AEMS
Full joint
Acc@1
Acc@10
Acc@1
Acc@10
Reference
Oracle
No
No
33.25
36.49
52.55
62.76
64.30
62.37
No
Yes
35.74
38.48
57.78
64.38
67.45
65.84
Yes
No
33.13
37.86
53.67
63.39
74.19
72.43
Yes
Yes
36.86
39.85
60.27
68.74
75.69
73.77
Table 5: End-to-end accuracy across refinement rounds under a common output protocol. Target-
AEMS Top-1 compares top-ranked predictions before and after three refinement rounds.
Dataset
Prior
Anchora-Base
+Round 1
+Round 2
Anchora (+Round 3)
Acc@1 (%)
CANOPUS
Reference
36.86
38.73
38.98
38.98
CANOPUS
Oracle
60.27
63.64
64.01
64.38
MSG
Reference
21.63
22.65
23.11
23.50
MSG
Oracle
49.33
51.87
52.48
52.94
Acc@10 (%)
CANOPUS
Reference
39.85
41.10
41.72
41.72
CANOPUS
Oracle
68.74
69.49
70.61
70.86
MSG
Reference
22.95
23.96
24.58
25.04
MSG
Oracle
54.75
56.46
57.51
58.37
Target-AEMS Top-1 (%)
CANOPUS
Reference
57.49
–
–
59.51
MSG
Reference
39.72
–
–
41.98
A
DETAILED EXPERIMENTAL SETTINGS
The completion decoder is pretrained for 200,000 steps with global batch size 256 and learning rate
10−5. Dataset adaptation uses 10,000 steps, batch size 32, and learning rate 5 × 10−6. During joint
adaptation, the spectrum encoder and decoder use learning rates of 10−5 and 2 × 10−6, respectively,
with fingerprint-loss weight 0.1; CANOPUS uses 5,000 steps and MSG uses 10,000. Training uses
bfloat16 precision. Experiments were run on one NVIDIA GeForce RTX 5090 GPU (32 GB) with an
Intel Core Ultra 9 285K processor and 32 GB system memory.
B
ADDITIONAL ABLATION RESULTS
Table 4 gives the numerical training-curriculum results summarized in Figure 4a, including AEMS
consistency. Table 5 gives the absolute Acc@1 and Acc@10 values behind Figure 4b and the
Target-AEMS comparison in panel d.
Table 6 expands the round-wise analysis to all six structure metrics. Every displayed stage is a
complete ranked output: candidates satisfying both molecular-formula and AEMS constraints are
placed first, followed by formula-compatible and remaining candidates in joint-fingerprint order.
Queries without a usable AEMS follow the corresponding full-molecule route. This common protocol
makes Accuracy, Sim, and MCES directly comparable across rounds.
Target-AEMS Top-1 compares the AEMS of the highest-ranked generated structure with the target
AEMS on eligible reference queries. It rises from 57.49% for Anchora-Base to 59.51% for Anchora
on CANOPUS, and from 39.72% to 41.98% on MSG. This diagnostic complements exact whole-
molecule recovery by asking whether refinement improves the retrieved structural core represented in
the top prediction.
Table 7 separates validation error of the probabilistic length model from the realized generation-length
error. Training directly on completion length improves both quantities and substantially increases the
fraction of generated structures that retain the AEMS condition.
15

<!-- page 16 -->

Table 6: End-to-end round-wise results under a unified evaluation protocol. Round 1 and Round
2 outputs are ranked from their accumulated candidate pools using the same constraint-prioritized
completion and full-molecule routing rules as the complete model.
Dataset
Prior
Stage
Acc@1 (%)
MCES@1
Sim@1
Acc@10 (%)
MCES@10
Sim@10
CANOPUS
Reference
Anchora-Base
36.86
5.54
0.64
39.85
4.69
0.68
Round 1
38.73
5.45
0.64
41.10
4.67
0.68
Round 2
38.98
5.43
0.65
41.72
4.62
0.68
Anchora (Round 3)
38.98
5.42
0.65
41.72
4.63
0.68
CANOPUS
Oracle
Anchora-Base
60.27
2.39
0.83
68.74
1.47
0.89
Round 1
63.64
2.27
0.85
69.49
1.51
0.89
Round 2
64.01
2.28
0.85
70.61
1.50
0.89
Anchora (Round 3)
64.38
2.22
0.85
70.86
1.48
0.89
MSG
Reference
Anchora-Base
21.63
10.70
0.49
22.95
9.45
0.53
Round 1
22.65
10.63
0.50
23.96
9.45
0.53
Round 2
23.11
10.60
0.50
24.58
9.44
0.54
Anchora (Round 3)
23.50
10.57
0.50
25.04
9.42
0.54
MSG
Oracle
Anchora-Base
49.33
3.52
0.81
54.75
2.36
0.86
Round 1
51.87
3.41
0.82
56.46
2.34
0.87
Round 2
52.48
3.35
0.82
57.51
2.33
0.87
Anchora (Round 3)
52.94
3.30
0.82
58.37
2.31
0.87
Table 7: Completion-length prediction on the CANOPUS oracle setting. Errors are measured in
decoder tokens. Predicting only the missing completion improves calibration and AEMS consistency
while preserving exact recovery.
Length target
Acc@1 (%)
AEMS pass (%)
Formula success (%)
Gen. MAE
Gen. RMSE
Val. MAE
Val. RMSE
Full target sequence
42.71
62.92
95.27
3.82
5.33
2.92
4.03
Completion only
42.84
74.99
95.52
2.32
3.18
1.59
2.22
Figure 5: Anchora predictions on MassSpecGym test samples. Ground-truth molecules are shown
in the left column and the Top-1 to Top-4 predictions in the remaining columns. Tanimoto similarity
(Sim) and MCES are listed below every prediction using the definitions in Table 1. The first two
rows are exact Top-1 recoveries; the bottom two rows contain no exact match among the first four
predictions. These examples visualize representative successes and errors rather than aggregate
performance.
16

<!-- page 17 -->

C
TRAINING PROVENANCE AND STRUCTURAL INDEPENDENCE
C.1
TRAINING STAGES AND MODEL PROVENANCE
The curriculum first learns general AEMS completion, then adapts to benchmark chemistry and
spectrum-derived conditions. Table 8 records the data and updates used in the deduplicated retraining
experiment. Dataset adaptation trains the decoder with structure-derived fingerprints, whereas
joint adaptation replaces them with predicted fingerprints and updates both the spectrum encoder
and decoder. These stages address chemical-distribution adaptation and conditioning mismatch,
respectively.
Completion pretraining and the similarity reference collection use 2,659,168 training records; a
separate validation list contains 54,271 records. Length models use records satisfying their eligibility
rules. CANOPUS and MSG retain their original train/validation/test splits. Retrieval MIST, the
full-molecule editor, and ICEBERG remain separate frozen components.
Table 8: Training provenance for the deduplicated retraining experiment. Counts are train/validation
records rather than unique molecules.
Stage/component
Data and counts
Initialization and updates
AEMS pretraining
HMDB, DSSTox, COCONUT, MOSES;
2,659,168 / 54,271
FRIGID-base; all completion-decoder pa-
rameters; 200,000 steps
Dataset adaptation
CANOPUS: 6,119 / 354; MSG: 161,939 /
18,476
Pretrained completion decoder; structural
fingerprints; 10,000 steps each
Joint adaptation
Same dataset-specific records; no cross-
benchmark mixing
Adapted decoder and corresponding
MIST; joint updates; 5,000 / 10,000 steps
Completion length
General: 2,278,494 / 46,501; CANOPUS:
2,284,613 / 354; MSG: 2,440,433 / 18,476
Separate
NGBoost
models;
gen-
eral/domain sample weights 1:4 for
domain models
Retrieval predictor
Dataset-specific full-molecule MIST
Frozen; distinct from the jointly adapted
generation encoder
Editor / spectral pre-
dictor
FRIGID-base / dataset-specific ICEBERG
Frozen during inference; separate from
completion weights
C.2
STRUCTURE-LEVEL EXCLUSIONS
The self-curated AEMS completion corpus excludes overlaps with CANOPUS/MSG validation
and test structures and the five external GNPS test libraries, using the connectivity block of non-
stereochemical InChIKeys.
Table 2 evaluates 1,066 spectra. The supplementary GNPS audit additionally removes CANOPUS
validation overlaps, yielding 1,052 spectra and 625 unique connectivities, with 53, 87, 233, 267,
and 412 spectra from ECRFS, Pesticides, MIADB, IQAMDB, and WineDB. Both lists exclude
CANOPUS supervised-training overlaps. Frozen CANOPUS models are used without external
fine-tuning.
C.3
PRETRAINING–TEST MOLECULAR SIMILARITY
We compute full-molecule binary Morgan fingerprints with radius 2 and 2,048 bits, retaining bond
types and omitting stereochemistry. Each test structure is compared with the entire actual pretraining
collection, without formula or mass filtering. Nearest-neighbor distributions give equal weight to each
unique test connectivity within a library. When one connectivity has multiple non-stereochemical
graph representations, its value is the maximum nearest-neighbor similarity over those representations.
We also report the mean over all pretraining–test structure pairs.
All-pairs means range from 0.0945 to 0.1102, while nearest-neighbor medians range from 0.657 to
0.819 (Table 9). The corpus spans diverse structures while containing analogues related to the test
chemistry. CANOPUS and MSG have nearest-neighbor medians of 0.789 and 0.657, respectively.
17

<!-- page 18 -->

Table 9: Pretraining–test Morgan Tanimoto similarity. Q1 and Q3 are the 25th and 75th percentiles of
nearest-neighbor similarity.
Dataset
Nearest-neighbor median [Q1, Q3]
All-pairs mean
CANOPUS
0.789 [0.707, 0.857]
0.1036
MSG
0.657 [0.537, 0.788]
0.1102
ECRFS
0.750 [0.637, 0.825]
0.0945
Pesticides
0.819 [0.740, 0.833]
0.1061
MIADB
0.743 [0.626, 0.811]
0.1081
IQAMDB
0.804 [0.741, 0.879]
0.0993
WineDB
0.795 [0.699, 0.853]
0.0981
D
RETRIEVAL AND CONDITIONAL-GENERATION DIAGNOSTICS
D.1
COMPLETE-MOLECULE RETRIEVAL AND DATABASE COVERAGE
Anchora uses 672,681 CSU-MS2 structure records without associated experimental spectra. Frozen
MIST converts the query spectrum into a fingerprint for candidate ranking. Table 10 reports target
membership and Top-1/5/10 retrieval accuracy, using non-stereochemical molecular-graph identity.
Returning the top-ranked reference d∗under Equation 3 gives the retrieval Top-1 result.
Table 10: Full-molecule retrieval coverage and accuracy (%). Returning the reference directly gives
the Top-1 result.
Dataset
Target in database
Top-1
Top-5
Top-10
CANOPUS
81.44
52.50
67.28
72.16
MSG
57.35
40.81
51.52
55.72
From Top-1 to Top-10, retrieval accuracy rises by 19.66 and 14.91 percentage points on CANOPUS
and MSG. Correct structures are concentrated near the top of the ranking. The selected reference
supplies AEMS for subsequent completion of the unresolved molecular structure.
D.2
COMPLETION WITH A CORRECT PRIOR
Table 11 conditions on a correct reference AEMS. Anchora-Base already achieves substantial recov-
ery under this local structural condition, and refinement adds 4.06 and 4.19 percentage points on
CANOPUS and MSG. Refinement therefore also improves candidate exploration and selection when
prior identity is correct.
Table 11: Target-molecule Acc@1 with a correct reference AEMS (%). Gains are percentage points.
Dataset
Anchora-Base
Anchora
Gain
CANOPUS
64.79
68.85
4.06
MSG
46.82
51.01
4.19
D.3
TARGETS INSIDE AND OUTSIDE THE LIBRARY
We stratify the CANOPUS and MSG evaluations, containing 803 and 17,082 spectra, by target mem-
bership in the structure library. Membership and molecular recovery use the same stereochemistry
removal and tautomer normalization. Both models use reference priors.
Both out-of-library subsets have nonzero exact recovery (Table 12). Anchora can therefore return
structures absent from its retrieval entries by completing a retrieved local prior. Recovery remains
higher for library-contained targets, indicating that access to useful reference structures continues to
influence performance.
18

<!-- page 19 -->

Table 12: Recovery by target membership in the structure database. Both models use reference priors;
values are Acc@1/10 (%).
Dataset
Target membership
Anchora-Base
Anchora
CANOPUS
In database
42.59 / 46.04
45.04 / 48.20
Outside database
1.03 / 1.09
1.06 / 1.10
MSG
In database
32.98 / 35.00
35.93 / 38.16
Outside database
0.80 / 0.84
0.65 / 0.89
E
REFINEMENT BEYOND ADDITIONAL SAMPLING
E.1
EXACT RECOVERY WITH AN INCORRECT AEMS PRIOR
We select queries whose reference AEMS differs from the target signature: 298 CANOPUS spec-
tra and 9,544 MSG spectra. Table 13 compares molecular recovery before and after refinement.
Molecular Acc uses stereochemistry removal and tautomer normalization, whereas AEMS matching
preserves scaffold identity, attachment positions, and connecting bond types.
Table 13: Exact target-molecule recovery with an incorrect reference AEMS. Values are percentages,
with recovered query counts in parentheses.
Acc@1
Acc@10
Dataset
Queries
Anchora-Base
Anchora
Anchora-Base
Anchora
CANOPUS
3.02 (9)
3.36 (10)
3.36 (10)
4.36 (13)
MSG
9,544
2.94 (281)
3.03 (289)
3.46 (330)
3.66 (349)
Refinement increases Top-10 target hits from 10 to 13 on CANOPUS and from 330 to 349 on MSG.
More targets therefore enter the final candidate lists despite an incorrect initial AEMS.
E.2
SAMPLING-ONLY CONTROL
We fix the model and reference prior and allocate additional generation requests to completion
sampling without ICEBERG guidance or whole-molecule editing. Sampling-only and full refinement
match generation-request counts and use the same candidate filtering and ranking rules. Table 14
reports the supplementary evaluation cohorts and their corresponding Base predictions.
Table 14: Supplementary additional-sampling comparison (%). Sampling-only and full refinement
match generation-request counts.
Dataset
Method
Acc@1
Acc@10
AEMS@1
CANOPUS
Anchora-Base
36.74
39.85
51.68
Sampling-only
38.36
41.59
53.42
Anchora
39.10
42.59
54.05
MSG
Anchora-Base
25.06
26.59
42.66
Sampling-only
26.62
27.09
44.53
Anchora
27.38
28.89
45.87
Additional sampling improves recovery on both datasets. Full refinement retains higher Acc@1/10, by
approximately 0.75/1.00 percentage points on CANOPUS and 0.76/1.80 points on MSG. AEMS@1
also increases from 53.42/44.53% to 54.05/45.87%, respectively. Full refinement thus improves on
repeated completion sampling across all three metrics.
A single AEMS focuses sampling on sidechain combinations. Allocating a fixed total budget across
three distinct AEMS priors could broaden structural hypotheses before merging, deduplicating, and
ranking their candidates.
19

<!-- page 20 -->

F
ADDITIONAL METHOD COMPARISONS
F.1
PUBLISHED RETRIEVAL-ONLY RESULTS
Table 15 reproduces the known-formula ESP, MIST, and JESTR results reported by Kalia et al. (2025),
alongside Anchora’s Reference results. Each method uses its published test split and candidate
collection. JESTR’s CANOPUS candidates come from the larger PubChem source, while Anchora
uses CSU-MS2.
Table 15: Published known-formula retrieval results and Anchora (Reference). Values are Top-1
accuracy (%).
Method
CANOPUS
MSG
ESP
23.69
11.05
MIST
27.96
9.57
JESTR
45.76
11.85
Anchora (Reference)
38.98
23.50
Anchora’s MSG Top-1 exceeds all three tabulated retrieval-only results. On CANOPUS it exceeds
ESP and MIST but not JESTR. Unlike direct retrieval, completion is not restricted to database entries:
it can construct an out-of-library molecule from a local prior, as illustrated by Appendix D.
F.2
COMPARISON WITH GEMS
GEMS learns graph-edit search from complete starting candidates (Acikalin et al., 2026). Anchora
instead extracts the scaffold and attachment sites and regenerates the unknown sidechains. Table 16
reproduces the published results: GEMS uses target-excluded PubChem search, while Anchora uses
CSU-MS2 with its existing entries.
Table 16: Published GEMS results and Anchora (Reference) under their respective evaluation
protocols. Acc values are percentages.
Top-1
Top-10
Dataset
Method
Acc.
MCES
Sim.
Acc.
MCES
Sim.
CANOPUS
GEMS
29.64
7.73
0.59
50.81
6.08
0.71
Anchora
38.98
5.42
0.65
41.72
4.63
0.68
MSG
GEMS
30.22
9.68
0.55
41.33
8.26
0.61
Anchora
23.50
10.57
0.50
25.04
9.42
0.54
Anchora has better Top-1 accuracy, MCES, and similarity on CANOPUS, while GEMS has higher
Top-10 accuracy. GEMS has better tabulated metrics on MSG. The comparison illustrates how these
two uses of structural evidence perform across datasets and ranking depths.
20

<!-- page 21 -->

G
COMPUTATIONAL COST
Reference retrieval runs once per query, after which the same AEMS supports completion and
refinement. Table 17 separates retrieval, basic generation, and three additional refinement rounds.
Generation experiments use one NVIDIA GeForce RTX 5090 GPU with 32 GB memory. The com-
plete FRIGID times were extrapolated from existing run logs; the other entries use the corresponding
stage timings. Retrieval totals are 59.094/872.313 seconds on CANOPUS/MSG, converted to hours
in the table.
Table 17: Retrieval and generation-stage runtime. Additional refinement excludes initial completion;
CANOPUS/MSG contain 803/17,082 spectra.
Dataset
Stage
Total (h)
Mean (s/spectrum)
CANOPUS
Reference retrieval
0.0164
0.0736
FRIGID-base
1.71
7.68
FRIGID
15.9
71.4
Anchora: initial AEMS generation
1.24
5.57
Anchora: three additional refinement rounds
4.28
19.20
MSG
Reference retrieval
0.2423
0.0511
FRIGID-base
61.44
12.95
FRIGID
571.2
120.4
Anchora: initial AEMS generation
44.78
9.44
Anchora: three additional refinement rounds
119.25
25.13
Basic AEMS generation takes 5.57/9.44 seconds per spectrum, compared with 7.68/12.95 seconds
for FRIGID-base, a reduction of about 27% on each dataset. Fixing the AEMS leaves a shorter
unknown sequence to generate, consistent with the observed speedup. One-time retrieval adds only
0.0736/0.0511 seconds per spectrum.
Refinement trades additional runtime for broader exploration (Appendix E).
21

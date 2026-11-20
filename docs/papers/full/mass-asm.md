<!-- Source: OpenReview forum VMsOOEwJe4 (https://openreview.net/forum?id=VMsOOEwJe4), ICLR 2027 submission, anonymous authors, 11-page PDF fetched 2026-11-19 (Supplementary Information D1-D6 not included in the PDF and not fetched). Text is the native PDF text layer of the reading-list edition ~/Documents/repositories/reading-list/markdown/2026-anonymous-mass-asm-spectraforge-massproof/ (pages/NNNN.txt), with line-number gutters and running headers removed and the reference list removed. Figure text (Figures 1-4) is extracted as loose labels; see pages/0002.png, 0003.png, 0005.png, 0008.png for the figures. Reading order, equations and tables are NOT certified; use the page images. -->

<!-- page 1 -->

COMPILING SCIENCE INTO GENERATIVE MODELS FOR
MASS SPECTRAL STRUCTURE ELUCIDATION
Anonymous authors
Paper under double-blind review
ABSTRACT
De novo molecular structure elucidation from MS/MS facing two challenges: gen-
erating a valid structure meets chemical conservation and selecting the speciﬁc
connectivity that explains observed fragmentation peaks. Current generators op-
erate over unconstrained tokenizations or graphs, forcing neural models to waste
capacity learning deterministic accounting rules. Here we introduce Mass-ASM
(Mass Assembly Language), which turns molecular generation into executing a
step-by-step program to place atoms, form bonds, and close rings. At each de-
coding step, a state machine tracks chemical conservation, masking out illegal
actions so that illegal trajectories are strictly forbidden. Building on Mass-ASM,
we train SpectraForge, a ﬁngerprint-conditioned Transformer that predicts valid
construction instructions, and pair it with MassProof, a physical reranker that uses
the same mass-balance rules. Our framework achieves 25.8% Top-1 and 40.6%
Top-10 accuracy on the MassSpecGym benchmark (and 49.5% Top-1 under ora-
cle ﬁngerprints). SpectraForge and MassProof complement each other, combining
neural candidate generation with physical fragment veriﬁcation, establing a new
state of the art in de novo structure elucidation from tandem mass spectra.
1
INTRODUCTION
Tandem mass spectrometry molecular elucidation requires inferring molecular structure from a set of
peaks deﬁned by mass-to-charge ratios and intensities (Hong et al., 2025). Even when the molecular
formula is known, a single elemental composition can correspond to multiple connectivity patterns,
and bond cleavage, rearrangement, and neutral loss further render the mapping between structure
and spectrum ambiguous (Dührkop et al., 2019). A generative system must therefore distinguish
two separate questions: whether a candidate satisﬁes chemical and physical constraints, and whether
a candidate is the true structure of the measured molecule. The former concerns execution legality,
whereas the latter concerns identiﬁcation capability. A legal structure does not necessarily explain
the observed spectrum (Stravs et al., 2022).
Existing methods approach this task through ﬁngerprint prediction, candidate generation, and spec-
tral matching. CSI:FingerID (Dührkop et al., 2015) and MIST (Goldman et al., 2023) extract struc-
tural ﬁngerprints from spectra, MetFrag (Ruttkies et al., 2016) establishes structure-spectrum rela-
tionships through candidate fragmentation and peak matching, and MSNovelist (Stravs et al., 2022),
DiffMS (Bohde et al., 2025), and MS-GPT (Zhao et al., 2026) explore de novo candidate genera-
tion. Closest to our setting, MS-BART (Han et al., 2025), MolForge (Neo et al., 2025), and MS-
GPT (Zhao et al., 2026) condition generative decoding on MIST-predicted ﬁngerprints over stan-
dard string tokenizations — SELFIES, SMILES, and fragment-based SAFE, respectively — none
of which enforces mass, molecular-formula, or DBE closure during decoding. Collectively, these
works raise a systemic question: which properties should be guaranteed directly by deterministic
rules, and which capabilities should still be learned by models.
Grammar VAE (Kusner et al., 2017), Syntax-Directed VAE (Dai et al., 2018), and SELFIES (Krenn
et al., 2020) embed syntactic or chemical validity into generation through grammars, semantic at-
tributes, and robust molecular representations, respectively. Tool calling provides access to external
capabilities, while constrained decoding enforces speciﬁed action restrictions at runtime (Schick
et al., 2023; Scholak et al., 2021). We treat molecular generation as autoregressive program con-
struction over a domain-speciﬁc instruction set architecture (ISA). The ISA speciﬁes architectural
1

<!-- page 2 -->

Known formula: C₂H₆O
(a) Validity ≠ admissibility
(b) Admissibility ≠ identification
Methanol
CH₃
OH
CH₄O ≠ C₂H₆O
Wrong target composition
Ethanol
Dimethyl ether
CH₃
CH₂
OH
CH₃
O
CH₃
C₂H₆O
C₂H₆O
Same composition · different connectivity
Encoded rules determine
task admissibility
Learned search and spectral evidence
guide structure identification
Figure 1: Chemical validity and molecular identiﬁcation are distinct requirements. For the for-
mula C2H6O, methanol is chemically valid but compositionally inconsistent, whereas ethanol and
dimethyl ether satisfy the same formula and require spectral evidence to distinguish their connectiv-
ity.
state, instruction semantics, and acceptance conditions. Its deterministic executor enforces state
transitions and conservation rules, while the Transformer model selects among admissible instruc-
tions. This separates learned instruction selection from rule-governed execution.
We call this design principle Scientiﬁc Compilation: scientiﬁc rules deﬁne the execution seman-
tics, while the model learns to navigate the resulting admissible space. We instantiate this princi-
ple for mass spectrometry–based structure elucidation through two core components. Mass-ASM
(Mass Assembly Language) deﬁnes molecular construction instructions, and its deterministic execu-
tor enforces chemical and physical constraints during construction and acceptance. SpectraForge is
a Transformer-based molecular language model that generates candidate structures by composing
Mass-ASM programs. Beam scores are then combined with MassProof and MetFrag scores to
rank these candidates. The resulting system achieves 25.8% Top-1 accuracy on MassSpecGym.
By making scientiﬁc rules part of the execution semantics of generation, this approach integrates
deterministic constraints, learned search, and physical evidence for de novo metabolite structure
elucidation.
2
SCIENTIFIC COMPILATION AND MASS-ASM
2.1
EXECUTABLE MOLECULAR REPRESENTATION
For a molecular graph G in its representation domain, Mass-ASM encodes construction as an in-
struction program. With ﬁxed atom ordering and traversal settings, depth-ﬁrst compilation produces
a deterministic reference program that can be replayed and decompiled.
Each instruction couples a graph operation to execution guards and state updates (Table 1).
For target formula f, the executor maintains
st =
element quota, valence budget, topology state, mass and unsaturation ledger

.
Element quotas track composition consumption; valence budgets track available bonding capacity.
The topology state stores the cursor, branch stack, and open ring labels. Mass and double-bond-
equivalent (DBE) ledgers track consistency with the target formula. Supplementary Information
D1–D4 speciﬁes the vocabulary, state ﬁelds, and hydrogen accounting.
2.2
HARD CONSTRAINTS ON GENERATION
Let Σ denote the Mass-ASM vocabulary and gj(st, a; f) the deterministic guard for rule j. The
admissible actions at state st are
Π(st; f) = {a ∈Σ : gj(st, a; f) = 1, ∀j} .
2

<!-- page 3 -->

(a) Graph ↔ executable program
(b) Guarded state transition
(c) Termination and acceptance
(d) Shared mass accounting
OH
2
3
4
5
6
7
1
Cyclohexanol
C₆H₁₂O
Fixed atom order
DFS
ATOM_O_H1 BOND_-
ATOM_C_H1 TAG_<T1>
PUSH
BOND_- ATOM_C_H2
…
RING_<T1>_- POP HALT
Actual compiler excerpt;
initialization and repeats omitted
Recovered graph · same IK14
Execute and
decompile
Neural scores zθ(a)
Hard mask
State sₜ
Element / valence
budgets
Topology state
Mass / DBE ledgers
Guards Π(sₜ; f)
Choose a ∈ Π
Update state
Masked action: z̃ₜ(a) = −∞ ⇒ pθΠ(a) = 0
Guarded execution
Authorized HALT
Decompile / repair
Validate returned graph
Accepted graph
Explicit
failure
No successor
Budget exhausted
Rejected output
HALT permission
and final acceptance
are distinct checks.
Xaccept ⊆ Xhalt ⊆ Xexec ⊆ Σ*
OH
Candidate G
Aₑ : OH
original H retained
Bₑ : C₆H₁₁
original H retained
Cut e
m(Aₑ) + m(Bₑ) = M(G)
No endpoint saturation.
Ion / adduct corrections are separate.
Construction ← shared mass definitions → Interpretation
Figure 2: Scientiﬁc Compilation turns chemical rules into an executable generation contract. Mass-
ASM compiles a molecular graph into a deterministic instruction program, maintains composi-
tion, valence, topology, mass, and unsaturation state, and masks inadmissible actions during neural
search. Authorized HALT states are decompiled and checked for structural acceptance; the same
conservation semantics then support spectrum-based physical ranking.
Table 1: Mass-ASM instructions, guards, and state updates
Instruction
Operation
Guards
State update
ATOM
Introduce an atom and
its attributes
Context,
quotas,
con-
nectivity
Composition
and
local
state
BOND
Set the pending bond
type
Context, valence
Pending bond and ledgers
PUSH/POP
Save or restore branch
context
Stack state
Stack and cursor
TAG/RING
Register an anchor or
close a ring
Anchor,
connectivity,
valence
Ring labels and connec-
tivity
HALT
End construction
Composition, hydrogen,
mass, DBE, closure
Proceed to structural ac-
ceptance
The GPU executor maintains a separate state for each sample and search branch and evaluates its
guards in parallel. Given neural logits zθ(a), it masks inadmissible actions before normalization:
ezt(a) =
zθ(a),
a ∈Π(st; f),
−∞,
a /∈Π(st; f).
When Π(st; f) is nonempty and normalization is well deﬁned, prohibited actions have zero proba-
bility. With optional conditioning c, the masked distribution satisﬁes
supp pΠ
θ (· | a<t, f, c) ⊆Π(st; f) ⊆Σ.
3

<!-- page 4 -->

For ﬁxed st, f, and execution settings, conditioning changes preferences within this support; se-
lected actions determine the subsequent state. The executor deﬁnes which actions are admissible,
while the model determines their relative probabilities.
2.3
EXECUTION AND ACCEPTANCE
For target formula f, initialize the ledgers from f with an empty construction, branch stack, and ring
registry. Let Xexec(f) denote the instruction preﬁxes admitted by the guards, Xhalt(f) the subset
ending in an authorized HALT, and Xaccept(f) the subset of halted programs whose decompiled
structures pass structural and formula checks. Thus,
Xaccept(f) ⊆Xhalt(f) ⊆Xexec(f) ⊆Σ∗.
HALT requires exhausted heavy-atom quotas, a closed hydrogen ledger, mass and DBE balances
within the conﬁgured tolerances, and no unﬁnished branches, ring labels, or pending bonds. Accep-
tance is evaluated on the reconstructed graph returned by the executor.
With model preﬁxes and executor states synchronized, retaining only admitted extensions preserves
the support restriction at every step. Neural scores therefore cannot promote a prohibited action
into an accepted trajectory. If search ends without an accepted candidate, the system reports failure.
Supplementary Information D5 speciﬁes initialization and veriﬁcation conditions.
2.4
SHARED CONSERVATION SEMANTICS
Construction and spectral interpretation use the same elemental mass functions and monoisotopic
mass table. For a connected candidate graph G, removing a bridge e yields disjoint components Ae
and Be. Retaining the original atoms and their hydrogen assignments gives
m(Ae) + m(Be) = M(G),
where M(G) is the candidate’s neutral mass and m(Ae) and m(Be) are the composition masses
of its complementary components. Charge, adduct, and hydrogen-transfer corrections are applied
when mapping these neutral masses to observed ions (Supplementary Information D6).
Generation enforces target composition; physical ranking tests whether candidate fragmentation and
complementary masses explain the spectrum. This shared accounting connects accepted construc-
tions to spectral evidence.
3
NEURAL SEARCH AND PHYSICAL RERANKING
3.1
MOLECULAR PRIOR AND FINGERPRINT CONDITIONING
SpectraForge generates Mass-ASM programs x = (a1, . . . , aT ) conditioned on molecular formula
f and ﬁngerprint preﬁx c:
pθ(x | f, c) =
T
Y
t=1
pθ(at | a<t, f, c).
Pretraining uses molecular formula f alone. Adaptation ﬁrst trains the ECFP embedding, then
jointly updates it and the query/value LoRA parameters while keeping the base weights frozen.
Training structures supply oracle ECFP; at inference, MIST predicts ECFP probabilities from spec-
trum S.
The 4096-dimensional ﬁngerprint is thresholded, capped at the 256 highest-probability active bits,
and sorted by bit index. Dedicated embeddings encode this preﬁx; the output head predicts Mass-
ASM instructions. Each decoding step applies the hard mask from Section 2 to obtain pΠ
θ .
3.2
CONSTRAINED SEARCH AND CANDIDATE POOLS
Beam search retains up to K high-scoring preﬁxes under formula f and ﬁngerprint condition c.
It is a budget-limited, prior-guided search: the model assigns priorities, and Mass-ASM governs
admissible extensions. Each branch carries its own Mass-ASM state and expands only admissible
4

<!-- page 5 -->

Training · thresholded fingerprint baseline
Formula-conditioned
pretraining
Base model trainable
ECFP adaptation
Train: ECFP embedding
Base model frozen
Navigation adaptation
Train: ECFP + Q/V LoRA
Base model frozen
MIST
4096 fingerprint probabilities
Threshold + select
≤ 256 active bits
Sort by bit index
SpectraForge
Neural action scores
Scores
Mass-ASM FSM
State + hard guards
Hard mask
Constrained Beam Search
HALT → Decompile
RDKit Validation
State
update
each
step
MassProof
Graph & Mass
MetFrag
Fragments
Output
Structure
Observed spectrum S
Known formula f
Formula
also
conditions
scores
Beam width ≠ candidate count
Empty pool → explicit failure
Beam Score
Figure 3: SpectraForge couples ﬁngerprint-conditioned search with physical selection. MIST pre-
dicts ﬁngerprint conditions; Mass-ASM constrains each construction step. Accepted structures form
a ﬁxed pool ranked by MassProof, MetFrag, and beam scores. The training inset shows the thresh-
olded ﬁngerprint baseline; the oracle branch supplies ground-truth conditions for diagnosis.
actions; branch selection keeps the execution state and model context synchronized. The candidate
pool is
C = DedupIK14
Accept

BeamSearchK
pΠ
θ (· | f, c)

.
Accept retains trajectories that terminate with an authorized HALT, decompile, and pass structural
and formula validation. Deduplication uses the InChIKey connectivity block (IK14), keeping the
highest-scoring representative of each identity. If no trajectory passes acceptance, the pool is empty.
3.3
MASSPROOF, METFRAG, AND BEAM-SCORE FUSION
Physical reranking combines MassProof and MetFrag with the generator’s beam score. MassProof
evaluates spectral coverage, complementary fragment masses, and structure-gated fragmentation
events. MetFrag scores matches between in silico fragments and observed peaks. The beam score
contributes the retained program’s generative log-likelihood. On the frozen candidate pools, both
physical scores have near-zero mean within-pool Spearman correlation with beam scores: they pro-
vide approximately orthogonal evidence to the learned likelihood and complementary evidence to
each other.
For a ﬁxed nonempty pool C, SMS is the weighted sum of beam, MassProof, and MetFrag scores
after separate min–max normalization within the pool, with weights 1 : 0.5 : 0.5. The two-channel
variant combines beam and MassProof scores with weights 1 : 0.5. The selected structure satisﬁes
G∗∈arg max
G∈C SMS(G | S, C).
Pool-wise normalization accounts for the dependence on C. Scores are sorted in descending or-
der; exact ties preserve input order, and the ﬁrst candidate is returned. Physical evidence therefore
changes selection within an accepted pool.
5

<!-- page 6 -->

Table 2: Preprocessed spectrum-labeled data
Split
Source
Spectra
Molecules
Training
Spectraverse + NIST 20 - {MCES < 10}
1,050,092
52,637
Validation
MassSpecGym
14,995
3,063
Test
MassSpecGym
13,702
2,903
3.4
COVERAGE AND SELECTION
For a ﬁxed protocol, AnyHit denotes the event that the pool contains the target IK14 identity, and
Top1 that the ﬁrst-ranked candidate matches it under Section 3.3; empty pools count as misses. For
P(AnyHit) > 0,
P(Top1) = P(AnyHit) P(Top1 | AnyHit) ≤P(AnyHit).
Conditioning and constrained search determine coverage; reranking a ﬁxed pool changes only con-
ditional selection.
4
EXPERIMENTS
4.1
DATA AND EXPERIMENTAL PROTOCOL
Pretraining uses 110,223,235 molecular records (approximately 110M SMILES). We exclude
matches to validation or test molecules by InChIKey-14, canonical aromatic SMILES, or canonical
Kekulé SMILES. Applying the original MassSpecGym recommendation to exclude neighbors with
maximum common edge subgraph (MCES) distance below 2 (Bushuiev et al., 2024) was compu-
tationally infeasible within our preprocessing budget. The spectrum-labeled training set combines
Spectraverse (Gupta et al., 2026) and NIST 20 (Wallace & Moorthy, 2023), excluding molecules
with MCES distance below 10 from validation or test references. Both sources are used under their
respective licenses. The NIST 20 library is a commercial resource and cannot be publicly redis-
tributed; Validation and test spectra follow the corresponding MassSpecGym folds (Bushuiev et al.,
2024).
Structural identity is determined by the InChIKey-14 connectivity block. Multiple spectra of one
identity remain separate observations; empty candidate pools count as misses.
Preprocessing retains parseable, single-component, carbon-containing structures that pass RDKit
Kekulization and the conﬁgured element whitelist; wildcard and disconnected structures are re-
moved. Pretraining additionally requires a C–C bond and molecular weight in (0, 2000] Da. Spectral
preprocessing standardizes precursor, adduct, and collision-energy metadata; removes invalid pre-
cursor values, peaks within 0.02 Da of the precursor, and peaks below 1% of the base peak; requires
at least ﬁve peaks; and retains at most 125 peaks. NIST conversion also removes isotope-labeled
structures and spectra whose fragment peaks all exceed the precursor.
For interpreter auditing, within-split canonical-SMILES deduplication yields 61,907 structure in-
stances (55,586/3,254/3,067 for training/validation/test). These representation-level counts are dis-
tinct from the InChIKey-14 molecule counts in Table 2.
4.2
MASS-ASM INTERPRETER AUDIT
Using the formal 2,048-token vocabulary with strict T1–T16 hardware ring tracking, we audit ref-
erence replay, adversarial injection, and dead-state behavior. Across all 6,321 test and validation
molecules, every reference trajectory preserves structural identity and reaches terminal closure with
zero rejected reference actions (Table 3). Across the 61,907-molecule corpus, 61,906 structures
achieve veriﬁed round-trip ﬁdelity, with exactly one 17-ring outlier deterministically rejected as an
out-of-speciﬁcation compile error.
The adversarial suite covers quotas, valence, mass balance, ring anchors, branch state, and execution
phase. When masking is bypassed, 3,629 of 360,391 forced continuations still reach an authorized
6

<!-- page 7 -->

Table 3: Mass-ASM interpreter audit
Check
Passed / evaluated
Forward compilation
61,906 / 61,907
Structure reconstruction
61,906 / 61,907
Round-trip InChIKey-14 agreement
61,906 / 61,907
Reference-action admissibility
4,657,064 / 4,657,064
Terminal closure
61,906 / 61,907
Adversarial-injection rejection
6,635,476 / 6,635,476
HALT, showing why stepwise state enforcement is required. All 1,000 uniform walks over admissi-
ble actions enter dead preﬁxes (mean 4.929 steps). A 16-formula search explores 1,611,317 states,
ﬁnds no violation of the tested sufﬁcient criterion, and exposes 120 counterexamples to its converse.
4.3
RANDOM-WEIGHT CONTROL
We randomly initialize a 13.15M-parameter SpectraForge model (six layers, hidden dimension 384,
six heads), retaining formula and MIST conditioning and the constrained decoder. The control uses
500 deterministically subsampled test spectra representing 432 InChIKey-14 identities, ﬁngerprint
threshold 0.5, at most 256 active bits, beam width 8, a 224-token generation limit, length penalty
1.0, and seed 618.
Successful termination, Top-1/5/8 accuracy, and Any-Hit are all zero. Of 3,902 returned trajectories,
3,888 hit the length limit and 14 enter dead preﬁxes; 498/500 highest-scoring trajectories contain at
least 50% PUSH/POP actions, with a mean share of 96.92%. The result isolates learned navigation
from execution legality.
4.4
CANDIDATE SEARCH, JOINT RANKING, AND CONDITIONING
We sweep beam widths 1–256 under Oracle and MIST conditioning. Six arms rank each pool after
pool-wise normalization: Beam, Beam + MassProof (1 : 0.5), three-channel fusion (1 : 0.5 : 0.5),
MassProof only, MetFrag only, and MassProof + MetFrag (1 : 1). Beam 256 is the available GPU-
memory limit, not an architectural limit.
At beam 256, Any-Hit reaches 47.7% under MIST and 76.7% under Oracle; three-channel Top-
1/3/10 reaches 25.8%/34.3%/40.6% and 49.5%/61.5%/70.6%, respectively (Figure 4C–D). From
beam 32 to 256, Any-Hit rises by 12.8 and 19.6 percentage points, while MIST Beam Top-1 rises
by only 0.7 points and three-channel Top-1/10 by 2.9/6.6 points. The ﬁnal doubling from 128 to 256
still adds 4.1 and 4.9 points of coverage, respectively.
Physical correction becomes more valuable at wider beams: from beam 32 to 256, three-channel
gain over Beam increases from +0.3 to +2.5 percentage points under MIST and from +5.0 to +7.0
under Oracle. At beam 256, MassProof alone, MetFrag alone, and their 1:1 combination reach
only 2.4%/2.5%/3.3% Top-1 under MIST and 3.5%/4.9%/6.0% under Oracle. The physical scores
provide complementary correction when combined with the model prior. Adding MetFrag to Beam
+ MassProof contributes another 0.9 and 1.0 points, respectively.
The Oracle–MIST gap is 23.7 percentage points under three-channel ranking (49.5% vs. 25.8%) and
23.6 points under the same two-channel scoring rule (48.5% vs. 24.9%). The gap persists despite
training a larger MIST predictor on the prescribed training fold, showing that the quality of the
conditioning signal remains a major limitation under the evaluated setting.
4.5
MASSPROOF ON CASMI CANDIDATE POOLS
We evaluate MassProof on ﬁxed candidate pools from CASMI 2016 (127 positive-ion queries;
184,036 ChemSpider entries). Candidates are grouped by InChIKey-14; ties receive average rank,
and strict Top-1 requires a unique winner. The ﬁxed score combines cascade-fragment coverage,
precursor-mass gating, and kinetic bridge evidence, with SCScore tie-breaking. Table 5 compares
7

<!-- page 8 -->

1
2
4
8
16
32
64
128 256
Beam width (log2 scale)
0
10
20
30
40
50
Top-1 accuracy (%)
25.8
A. MIST: Ranking Methods
1
2
4
8
16
32
64
128 256
Beam width (log2 scale)
0
10
20
30
40
50
Top-1 accuracy (%)
49.5
B. Oracle: Ranking Methods
1
2
4
8
16
32
64
128 256
Beam width (log2 scale)
0
20
40
60
80
Hit rate (%)
25.8
34.3
40.6
47.7
C. MIST: Coverage and Top-k
Top-1
Top-3
Top-10
Any-Hit
1
2
4
8
16
32
64
128 256
Beam width (log2 scale)
0
20
40
60
80
Hit rate (%)
49.5
61.5
70.6
76.7
D. Oracle: Coverage and Top-k
Top-1
Top-3
Top-10
Any-Hit
1
2
4
8
16
32
64
128 256
Beam width (log2 scale)
0
20
40
60
80
MIST / Oracle (%)
E. MIST / Oracle: Relative Top-k
Top-1
Top-3
Top-10
1
2
4
8
16
32
64
128 256
Beam width (log2 scale)
0.3
0.4
0.5
0.6
0.7
0.8
Tanimoto similarity
0.5013
0.7236
F. Fingerprint Similarity
MIST
Oracle
1
2
4
8
16
32
64
128 256
Beam width (log2 scale)
0.0
0.2
0.4
0.6
Mean reciprocal rank
0.3114
0.5683
G. Three-Channel Ranking Quality
MIST
Oracle
1
2
4
8
16
32
64
128 256
Beam width (log2 scale)
−2
0
2
4
6
8
Top-1 gain (pp)
+2.5
+7.0
H. Three-Channel Gain over Beam
MIST
Oracle
Three-channel
Beam
Beam + MassProof
MassProof only
MetFrag only
MassProof + MetFrag
Three-channel
Beam
Beam + MassProof
MassProof only
MetFrag only
MassProof + MetFrag
Figure 4: Wider beams expand candidate coverage and increase joint-ranking gains while physical-
only ranking deteriorates. A–B compare six Top-1 scoring arms under MIST and Oracle; C–D
show pool Any-Hit (the target InChIKey-14 occurs at any rank) together with three-channel Top-
1/3/10; reranking a ﬁxed pool leaves Any-Hit unchanged. E plots 100×Top-kMIST/Top-kOracle for
the separate evaluation series, F compares reported Tanimoto similarity, G compares three-channel
mean reciprocal rank (MRR), and H shows three-channel Top-1 minus Beam Top-1 in percentage
points (pp). Pool-normalized weights are Beam:MassProof = 1 : 0.5, Beam:MassProof:MetFrag
= 1 : 0.5 : 0.5, and MassProof:MetFrag = 1 : 1; all beam axes use a base-2 logarithmic scale.
Table 4: De novo structure identiﬁcation on MassSpecGym under the formula-conditioned (bonus)
protocol (Bushuiev et al., 2024). Baseline values are as published (Bohde et al., 2025; 2026; Che
et al., 2026; Han et al., 2025; Sun et al., 2026; Zhao et al., 2026), cross-checked against the au-
dited MassSpecGym leaderboard (Liu et al., 2026). Notice the last two rows are based on oracle
ﬁngerprints rather than deployed systems.
System
Decoding and conditioning
Top-1 (%)
Top-10 (%)
MS-BART (Han et al., 2025)
SELFIES decoding, MIST-predicted
ﬁngerprint
1.07
1.11
DiffMS (Bohde et al., 2025)
Graph diffusion, spectrum
2.30
4.25
MBGen (Sun et al., 2026)
Edge diffusion, spectrum and formula
7.58
12.54
MIST + MolForge,
corrected (Bohde et al., 2026; Liu
et al., 2026; Neo et al., 2025)
SMILES decoding, MIST-predicted
ﬁngerprint and formula
10.73
14.48
FRIGID (Bohde et al., 2026)
SAFE-masked diffusion,
MIST-predicted ﬁngerprint and
formula
18.29
22.00
DualLGD (Che et al., 2026)
Line-graph diffusion, spectrum and
formula
23.89
33.08
MS-GPT (Zhao et al., 2026)
SAFE decoding, MIST posterior and
formula
23.91
28.65
SpectraForge (this work)
Mass-ASM decoding, MIST-predicted
ﬁngerprint and formula
25.8
40.6
MIST + MolForge, ground-truth
ﬁngerprint (Neo et al., 2025)
SMILES decoding, ground-truth
ﬁngerprint and formula
46.00
59.28
SpectraForge, Oracle
conditioning (this work)
Mass-ASM decoding, ground-truth
ﬁngerprint and formula
49.5
70.6
CASMI 2016 results with non-learning and learning-based competition entries (Dührkop et al.,
2015; Schymanski et al., 2017): MassProof identiﬁes 33 queries at strict Top-1 and reaches 0.3472
MRR.
8

<!-- page 9 -->

Table 5: CASMI 2016 results. Top-k columns report query counts; strict Top-1 also includes per-
centages.
Method
Strict Top-1
Top-3
Top-10
MRR
MetFrag 2.3 (Ruttkies et al., 2016)
15 (11.81%)
33
61
0.2393
MS-FINDER 1.62
32 (25.20%)
49
58
0.3381
MAGMa
14 (11.02%)
–
–
–
CFM-ID (Machine Learning)
27 (21.26%)
52
78
0.3462
CSI:FingerID (Machine
Learning) (Dührkop et al., 2015)
70 (55.12%)
90
0.6488
CSI:IOKR (Machine Learning)
53 (41.73%)
78
90
0.5332
MassProof
33 (25.98%)
45
72
0.3472
5
CONCLUSION
Scientiﬁc Compilation turns scientiﬁc rules into executable generation semantics. Mass-ASM in-
stantiates this paradigm by binding representation, state transitions, conservation laws, and accep-
tance to one execution contract. The abstraction shifts from validity-aware representations and de-
coding constraints to executable scientiﬁc programs whose semantics support both generation and
interpretation. The resulting division of labor is precise: execution enforces legality, a learned prior
guides budget-limited search, and spectral evidence reﬁnes selection. The random-weight control
demonstrates why legal actions alone do not provide effective navigation.
The beam-width study shows that wider search increases the value of physical correction when the
model prior is retained, while the Oracle–MIST gap makes the conditioning interface a priority for
improvement. Better spectrum-to-ﬁngerprint prediction and models that internalize physical evi-
dence offer complementary routes forward without changing the execution contract. Mass-ASM
is currently the sole instantiation of Scientiﬁc Compilation. It motivates a broader research pro-
gram: scientiﬁc compilation deﬁnes the feasible space and reshapes which algorithms can explore it
efﬁciently. Representation, conditioning, and search therefore become joint design choices.
AI USE STATEMENT
In this work, we used generative AI tools for research ideation and execution: proposing and re-
ﬁning hypotheses, implementing and debugging experimental code, and assisting in interpreting
experimental results. We have not used generative AI tools for designing the experimental method-
ology, formulating mathematical propositions, providing elements of proofs, generating synthetic
datasets, cleaning or rearranging datasets, supporting qualitative or thematic data analysis, or trans-
lation; the remaining required-disclosure tasks are not applicable to this work. Additionally, we used
generative AI tools for tasks with recommended disclosure: retrieving and discovering related work,
drafting sections of the manuscript, and polishing the writing for readability. We have reviewed all
AI-assisted work: AI-generated text was checked and revised by the authors, and reported numbers
were veriﬁed against machine-audited experimental records. We take responsibility for the ﬁnal
content of this work, including text, claims or artifacts produced with the aid of generative AI. See
the ICLR 2027 AI Policy for Authors for more details.
ETHICS STATEMENT
This work studies computational methods for molecular structure elucidation from tandem mass
spectrometry and does not involve human subjects, personal data, or biological experimentation.
All data sources are used under their respective licenses: the commercial NIST 20 library is not
redistributed, and all other datasets follow the MassSpecGym protocol. Improved structure eluci-
dation supports metabolomics, forensics, and drug discovery; as with any chemical-structure pre-
diction tool, outputs are hypotheses that require standard analytical validation, and we encourage
responsible use consistent with applicable safety and regulatory practices.
9

<!-- page 10 -->

REPRODUCIBILITY STATEMENT
Our pipeline is designed to be reproducible end to end. The Mass-ASM interpreter derives every
mask, acceptance decision, and failure mode from explicit deterministic rules, so the audit results
in Section 4.2 are exact machine-veriﬁed counts rather than estimates. The random-weight control
ﬁxes the architecture, data subsample, seed, and decoding parameters (Section 4.3), and the beam-
width sweeps, conditioning variants, and score-fusion weights are fully speciﬁed in Sections 3 and
4.4. The Supplementary Information speciﬁes the vocabulary, state ﬁelds, hydrogen accounting,
initialization and veriﬁcation conditions, and shared mass accounting (Sections D1–D6), enabling
independent reimplementation of the interpreter and of the evaluation protocol.

[References removed.]

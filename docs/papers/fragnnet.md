# FraGNNet: A Deep Probabilistic Model for Tandem Mass Spectrum Prediction

| | |
|---|---|
| Authors, venue, year | Young et al. (full author list not in the local full text); TMLR 08/2025 (arXiv 2404.02360v2; v1 April 2024) |
| Links | arXiv [2404.02360](https://arxiv.org/abs/2404.02360) / OpenReview [UsqeHx9Mbx](https://openreview.net/forum?id=UsqeHx9Mbx) / code [github.com/FraGNNet/fragnnet](https://github.com/FraGNNet/fragnnet) |
| Full text | [full/fragnnet.md](full/fragnnet.md) |
| Task | forward prediction (compound to MS/MS, "C2MS"), evaluated also as retrieval (MS2C by predicted-spectrum ranking) |
| Input → output | molecular graph (+ merged collision energies; [M+H]+ only) → distribution over fragment formulas, i.e. a high-resolution spectrum with formula and fragment annotations |

## Claim in one paragraph

FraGNNet deterministically enumerates an approximate fragmentation DAG by recursive single-bond removal on
the heavy-atom skeleton (depth d = 3 or 4), gives every fragment node a window of 2j+1 hydrogen counts
(j = 4), and lets a small two-stage GNN predict a joint distribution P(n, f) over (fragment node, formula).
Marginalising over nodes gives P(f) and hence a spectrum with exact formula masses; Bayes gives P(n|f) as
fragment annotations. An explicit out-of-support (OS) probability absorbs peaks the DAG cannot explain.
On NIST20 [M+H]+ (Orbitrap HCD, CE-merged) FraGNNet-D4 has the best cosine (C_BIN 0.736 InChIKey /
0.678 scaffold, Table 1) and best or tied retrieval among 50 Tanimoto-similar PubChem candidates (Top-1
36.0% InChIKey / 30.3% scaffold, Table 2), ahead of ICEBERG with ~11x fewer parameters (1.6M vs 17.6M,
Table 11). An oracle ablation shows most of ICEBERG's gap is its learned fragment generator (Table 8).

## Method

**Fragment support (Sec. 4.2, App. A.1-A.2).** Work on the heavy-atom skeleton H(G) (on NIST20 it has ~43%
fewer edges than G). RecFrag removes one edge at a time; the connected components containing the two
endpoints become child nodes; recursion runs to depth d (D3: d = 3, D4: d = 4). Nodes with identical atom
sets are merged (ring-bond removals that do not disconnect produce the same atom set; self-edges allowed,
so it is "not always a true DAG"). Isomorphic fragments from different molecule locations stay distinct
nodes (WL-hash isomorphism classes only used for annotation analysis, App. A.3).

Our own reading (not a claim in the paper): every bond between a fragment S and the rest of the molecule
must have been removed explicitly on the path to S, and removing exactly those bonds reaches S. So the
node atom sets at depth <= d are exactly the connected heavy-atom subsets with <= d boundary bonds. That is
the same support definition as our MolStore "<= 3 boundary cuts": **FraGNNet-D3 support ~= forward-v2
support; FraGNNet-D4 ~= our rejected 4-cut extension.** Caveat: verified against the paraphrased
Algorithm 1, not against their Cython code.

**Hydrogens (Sec. 4.2, Def. 4.3).** h_n = hydrogens bonded to the node's atoms in the intact molecule;
allowed formulas f_n^i carry h_n + i hydrogens, i in -j..+j with j = 4, i.e. 2j+1 = 9 formulas per node
before a chemical-validity filter (footnote 1). The text does not say how the ionising proton and electron
mass enter the peak mass (it treats [M+H]+ spectra as "a distribution over masses"), so the exact mapping to
our "H shift -3..+3 plus proton carrier" convention is ambiguous; either way their window (9 H states) is
wider than ours (7 H states), and they have no separate water-loss or adduct-carrier slots (water loss is
represented by fragments that lack the O atom, so it costs a bond removal).

**Probabilistic structure (Sec. 4.3).** P(n, f) = P(n) P(f|n); in practice the output MLP emits 2j+1 logits
per node for the joint P(n, f_n^i) (Sec. 4.4.2), normalised over all (node, formula) pairs. P(f) =
sum_n P(n, f); P(m) = sum_f P(f) P(m|f) with P(m|f) a truncated Gaussian centred at mass(f), "variance
sigma(f) proportional to f", truncated at +-1 sd (Eq. 1); a Dirac delta at inference. P(n|f) by Bayes is
the fragment annotation. Same-formula marginalisation over nodes is mathematically what our
log-sum-exp pooling of same-formula fragment logits into ion logits does.

**Network (Sec. 4.4, App. A.4-A.5).** Molecule GNN: GINE (Eq. 3) on atom/bond one-hot features (Table 5).
Fragment GNN node input = mean atom embedding of the fragment || Fourier embedding of heavy-atom counts ||
multi-hot DAG depth set (Eq. 4, 20). Merged collision energies: mean of Fourier embeddings, concatenated
before the output MLP (Eq. 23). The DAG message passing was dropped: "+Edges" did not help (Table 7), so
the Fragment GNN is effectively a node-wise MLP. No complement or cut-bond representation is used in the
final model (edge features carrying the neutral-loss formula exist only in the "+Edges" ablation).

**Loss (Sec. 4.5-4.6).** Cross-entropy of the observed (CE-merged, sum-normalised) spectrum under P(m):
L = mean_i [ -P(OS_i) log P_theta(OS_i) + sum_{m in IS_i} -P(m) log P_theta(m) ] (Eq. 8), where OS peaks
are those with zero predicted probability (10 ppm, App. A.7) and P_theta(OS) is an extra predicted mass.
No square-root intensity transform is mentioned for FraGNNet's own targets (baselines were trained on
sqrt-binned cosine, App. A.14). Optional normalised latent-entropy regularisers on N, F, F|n, N|f (Eq. 9),
used only for the annotation-consistency study. Hyperparameters: 100-sample random sweep selected by
validation C_BIN (App. A.18).

**Retrieval scoring (Sec. 5.2, App. A.11).** Rank candidates by similarity of predicted to query spectrum;
the best of {cosine, Jensen-Shannon} x {sqrt, identity} x {0.01 Da bins, Hungarian 10 ppm} plus "-L" (the
model's own loss with the query as ground truth) is reported per model. For FraGNNet-D4 the headline
InChIKey numbers use -L; scaffold numbers use C_HUN + sqrt.

## Data

NIST20 MS/MS only (App. A.9-A.10): Orbitrap HCD, [M+H]+, precursor m/z <= 1500, <= 60 heavy atoms,
elements H C O N P S F Cl Br I Se Si; 262,319 spectra / 21,113 molecules, merged across CEs to one
spectrum per molecule. 60/20/20 split by InChIKey (random) or Murcko-scaffold clusters. Retrieval test
~4,000 pairs. **NIST is forbidden for us**: none of their trained weights or numbers transfer as-is; the
method itself uses no NIST-specific inputs (formula annotations are used only by the GrAFF-MS baseline and
for evaluation in Table 3). No NPAtlas / NPASS / HMDB use. No MassSpecGym, NPLIB1 or CASMI experiments in
the paper.

## Results

**Spectrum prediction, NIST20, 5 seeds (Table 1).** C_BIN = 0.01 Da binned cosine, C_HUN = Hungarian
cosine at 10 ppm.

| Model | InChIKey C_BIN | InChIKey C_HUN | Scaffold C_BIN | Scaffold C_HUN |
|---|---|---|---|---|
| FraGNNet-D4 | 0.736 +- 0.002 | 0.709 +- 0.002 | 0.678 +- 0.005 | 0.654 +- 0.006 |
| FraGNNet-D3 | 0.721 +- 0.002 | 0.693 +- 0.002 | 0.659 +- 0.001 | 0.633 +- 0.001 |
| GrAFF-MS | 0.596 +- 0.005 | 0.602 +- 0.004 | 0.520 +- 0.005 | 0.518 +- 0.004 |
| ICEBERG | 0.707 +- 0.001 | - | 0.636 +- 0.002 | - |
| MassFormer | 0.639 +- 0.002 | - | 0.562 +- 0.003 | - |
| NEIMS | 0.635 +- 0.001 | - | 0.546 +- 0.003 | - |
| Precursor-Only | 0.319 +- 0.000 | 0.285 +- 0.000 | 0.313 +- 0.000 | 0.280 +- 0.000 |

**Retrieval, NIST20 (Table 2).** Setting: each test spectrum vs its true molecule + 49 PubChem molecules
chosen for high fingerprint Tanimoto similarity (50 candidates; **not stated to be same-formula or
same-mass**), [M+H]+ only, best ranking method per model, 5 seeds.

| Model | InChIKey Top-1 | Top-3 | Top-5 | Scaffold Top-1 | Top-3 | Top-5 |
|---|---|---|---|---|---|---|
| FraGNNet-D4 | 36.0 +- 0.4 | 66.3 +- 0.5 | 78.4 +- 0.5 | 30.3 +- 0.6 | 59.8 +- 0.3 | 73.2 +- 0.4 |
| ICEBERG | 36.0 +- 0.8 | 63.9 +- 0.3 | 75.4 +- 0.3 | 27.9 +- 0.9 | 55.0 +- 0.7 | 68.3 +- 0.8 |
| MassFormer | 24.2 +- 0.5 | 51.7 +- 0.2 | 65.7 +- 0.6 | 20.4 +- 0.4 | 45.2 +- 0.8 | 60.1 +- 0.8 |
| NEIMS | 26.0 +- 0.7 | 52.7 +- 0.8 | 65.1 +- 0.9 | 19.9 +- 0.8 | 42.0 +- 0.9 | 54.6 +- 0.8 |

Scoring rule matters more than the model gap (Tables 9-10, same 50-candidate setting). FraGNNet-D4,
InChIKey: C_BIN Top-1 25.3 +- 0.5 (MRR 0.436), C_BIN+sqrt 35.0 +- 0.6 (MRR 0.534), C_HUN+sqrt 35.7 +- 0.4
(MRR 0.539), J_BIN+sqrt 36.1 +- 0.4 (MRR 0.54), -L 36.0 +- 0.4 (MRR 0.541). ICEBERG best: J_BIN+sqrt 36.0
+- 0.8 (MRR 0.532). Scaffold: FraGNNet-D4 C_HUN+sqrt 30.3 +- 0.6 (MRR 0.489), -L 29.8 +- 1.0 (MRR 0.484);
ICEBERG J_BIN+sqrt 27.9 +- 0.9 (MRR 0.456). The model's own likelihood (-L) is as good a retrieval score as
the best tuned similarity, but no better.

**Support coverage, NIST20 (Table 4, 10 ppm, min 0.002 Da).** Medians: D3 527 formulas / 280 nodes, peak
weighted recall (PWR) 0.88, peak recall 0.64; D4 679 formulas / 677 nodes, PWR 0.94, peak recall 0.75. Max
nodes: D3 5022, D4 32902. Peak weighted precision median 0.07 for both. OS intensity (Table 6): D3 0.171
InChIKey / 0.193 scaffold; D4 0.098 / 0.110; predicted OS total-variation error D4 0.057 / 0.067.

**Ablations (Tables 7-8).** Removing CE: D4 C_BIN 0.736 -> 0.721; adding DAG edges to D3: 0.721 -> 0.716.
ICEBERG with oracle MAGMa fragments from the true spectrum (+OptFrag): C_BIN 0.732 InChIKey / 0.668
scaffold vs 0.707 / 0.636 learned, close to FraGNNet-D4's 0.736 / 0.678.

**Formula annotations, scaffold (Table 3).** FraGNNet-D4 AF1 0.89 / AWF1 0.95; GrAFF-MS 0.74 / 0.88;
ICEBERG AF1 0.79 (AWF1 undefined). Ensembles of K = 15 raise cosine by 4.2-4.3% and agree on the top
fragment annotation (PFA >= 82%, CFA ~76%; isomorphism-merged PFA >= 91%, CFA ~89%) (Sec. 5.4, App. A.17;
the per-configuration values are figure only; not transcribed).

**Speed (Table 12, 1000 NIST20 test spectra, 24-core i9 + RTX A6000).** Fragmentation per spectrum
(per core): D4 1.534 s, D3 0.343 s, ICEBERG 1.601 s; spectrum stage per spectrum: D4 0.004 s, D3 0.002 s,
ICEBERG 0.022 s. Parameters (Table 11): D4 1.6M, D3 1.2M, ICEBERG 17.6M, MassFormer 165.3M.

**Third-party numbers (not in this paper).** MassSpecGym, FraGNNet as quoted by GLACIER Table 1 (from the
MassSpecGym benchmark; 99.9% bootstrap CIs; test subset not specified in those tables): mass challenge
(up to 256 same-mass candidates) Recall@1 46.64 (44.98-48.26), @5 72.56, @20 83.58; formula challenge (up
to 256 same-formula candidates) @1 31.93 (30.40-33.50), @5 63.20, @20 82.70, vs ICEBERG 2.0 44.35 and
GLACIER 49.88 on the formula challenge ([glacier.md](full/glacier.md) Table 1; MARASON 34.03,
[marason.md](full/marason.md) Table 2). MARASON's App. B re-evaluates ICEBERG on the NIST20 [M+H]+ subset
and finds it ahead of the FraGNNet numbers it quotes (0.238 Top-1), concluding single-bond breaking "might
not be superior"; those quoted numbers are from FraGNNet v1 (below), not v2.

## Limitations and caveats

- **Version conflict.** arXiv v1 Table 2 (InChIKey split, fetched from arxiv.org/html/2404.02360v1, full text in [full/fragnnet-v1.md](full/fragnnet-v1.md)) reported Top-1/3/5/10 of 23.8/50.4/65.2/83.1% for FraGNNet-D4, 23.3/50.1/63.8/81.2%
  for D3 and 23.0/48.5/62.1/78.9% for ICEBERG, ranked by Hungarian cosine. v2's 36.0% comes from choosing
  the best ranking method per model (sqrt / JS / -L); v1's numbers are close to v2's unsquared C_HUN row
  (25.4%). Third-party tables (MARASON, GLACIER) quote v1. In v1, D3 vs D4 retrieval differed by only
  0.5 pt Top-1.
- Per-model selection of the best of 7 ranking methods on the test set is mild test-set tuning.
- Candidates are Tanimoto-similar PubChem molecules, not formula-matched; 50 candidates. On MassSpecGym
  the same-formula setting is much harder for FraGNNet (31.93 vs 46.64 Recall@1, third-party).
- NIST20 only, [M+H]+ only, one instrument type, CE-merged spectra; the authors list unmerged spectra,
  other instruments and adducts as future work (Sec. 6).
- Fragmentation cost is superlinear: D4 has up to 32,902 nodes / 249,138 edges (Table 4); D4 fragmentation
  is ~4.5x slower than D3 (Table 12). OS peaks (cyclisations, rearrangements) remain unexplained.
- Fragment annotations cannot be validated against ground truth; only consistency is shown (Sec. 5.4).
- sigma(f) "proportional to f" is underspecified in the text.

## Relevance to CASMI

**Closest published design to forward-v2.** Same enumerated-support idea, same heavy-atom fragments, same
fragment-to-formula marginalisation. Differences that matter:

1. *Support.* By the boundary-cut argument above, our <= 3 cuts is FraGNNet-D3. Their D3 -> D4 gain is
   real for spectrum fit on NIST20 (C_BIN +0.015, OS mass 0.171 -> 0.098), but v1 retrieval moved only
   23.3 -> 23.8% Top-1, and our own ablation found 4 cuts lowers the truth-vs-isomer reach ratio. Their
   evidence agrees with ours: deeper support buys likelihood/cosine, not discrimination. Do not revisit
   4 cuts. Our cap 8192 exceeds their D3 maximum of 5022 nodes on NIST20 (<= 60 heavy atoms); NP glycosides
   can be larger, so the overflow retry path matters more for us than for them.
2. *Hydrogens.* 9 H states (j = 4) vs our 7 plus water slots. Our ablation found extra H shifts lowered
   reach ratio; nothing in FraGNNet tests H-window width (no j ablation), so it gives no evidence either
   way.
3. *Per-fragment representation.* FraGNNet uses only mean atom embedding + formula + depth, no
   complement/cut states, no DAG message passing, and still beats ICEBERG on cosine. That is evidence that
   on formula-level spectrum fit the support and the marginalisation do most of the work; it says nothing
   about same-formula isomer discrimination, where our losses are dominated by intensity on shared peaks.
4. *Objective.* Their Eq. 8 is our likelihood in all but name: cross-entropy of observed intensity mass
   under a formula mixture, plus an explicit OS mass instead of our learned noise density. They use raw
   (merged) intensities; we use sqrt weights. No ranking or contrastive loss.
5. *Retrieval by likelihood.* -L ranks as well as the best tuned cosine (36.0 vs 36.1 Top-1, Table 9) and
   unsquared cosine is ~10 pt worse. This supports keeping fwd_ll as the forward score and, if any
   similarity feature is added to the ranker, using sqrt-intensity or JS variants.

**What it predicts for us.** FraGNNet is a likelihood-trained model with our support, so it should share our
failure mode: same-formula isomers with ~70-76% identical ion formulas. The third-party MassSpecGym gap
(formula challenge 31.93 vs mass challenge 46.64 Recall@1; ICEBERG 2.0 and GLACIER, which add contrastive
or ranking-aware training, reach 44.35 and 49.88) fits our finding that likelihood quality does not
select for ranking. Extrapolation, not tested by them.

**Concrete, testable ideas.**
- *OS-surprise feature (cheap).* Our noise gate already plays the role of P_theta(OS). Expose, per
  candidate, observed unexplained sqrt-weight (1 - fwd_explained) minus the model's predicted noise share
  as a ranker feature. Hypothesis: a generated near-isomer that "explains" peaks the truth cannot should
  show negative surprise. Test: add to LambdaRank, MRR@25 on the same-formula shortlist, split database vs
  generated candidates.
- *Small latent ensemble.* Their K = 15 ensembles gave +4.2-4.3% cosine. On a T4, 2-3 forward-v2 seeds
  averaged in P(m) space on the top-500 shortlist is affordable; test whether the ensemble fwd_ll moves
  MRR@25 (given dropout 0.1 improved likelihood but hurt ranking, expect a small or zero effect; worth a
  one-off check only if seeds already exist).
- *Not recommended:* D4 support, a wider H window, DAG-edge message passing (no gain in their Table 7),
  or the GrAFF-style formula library (needs NIST annotations).

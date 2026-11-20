# DeepMS2Reasoner (AIMe): Charting the small-molecule universe from mass spectra with neuro-symbolic AI

| | |
|---|---|
| Authors, venue, year | Acikalin, Feng, Ferber, Gouveia (equal), ..., Selman, Artis, Schroeder, Gomes (Cornell CS / Boyce Thompson Institute / Weill Cornell). bioRxiv preprint 10.64898/2026.08.05.743095 v1, posted 2026-08-06, not peer reviewed |
| Links | https://doi.org/10.64898/2026.08.05.743095 ; web tool https://www.cs.cornell.edu/gomes/udiscoverit/kosmos/ ; code promised at https://github.com/gomes-lab/aime (not released at v1) |
| Full text | [full/deepms2reasoner.md](full/deepms2reasoner.md) (main text, Supplementary Information tables, UI guide) |
| Task | forward prediction (structure + CE + adduct -> MS/MS with fragment DAG), used for retrieval over a precomputed PubChem-scale predicted library (MS2KOSMOS) |
| Input → output | heavy-atom molecular graph + collision energy + instrument + adduct ([M+H]+ / [M-H]-) → fragmentation DAG whose halting probabilities are the peak intensities |

Note on sources: the main text repeatedly defers the exact action encoding, hydrogen-transfer states,
loss, regularisation weights, residual-trajectory estimator, Algorithm 1 and all MS2KOSMOS
indexing/scoring details to "Supplementary AI Methods". The two posted supplementary files
(media-1: Supplementary Information with Tables 1-8, figures, synthesis; media-2: user-interface guide)
do not contain it. Everything below about those internals is limited to what the main text and
Fig. 2 show.

## Claim in one paragraph

DeepMS2Reasoner models CID fragmentation as a Markov process over fragment states. At each fragment a
symbolic enumerator lists every allowed action (linear-bond cleavage with each charge assignment and
hydrogen transfer, ring-bond cleavage, excision of an internal substructure with reconnection of its
boundary atoms, and "halt"). One Graphormer (ALEA) gives a single softmax over all of them, conditioned on
the fragment graph and on CE, instrument and adduct. Probability mass flows from the precursor through a
memoised DAG with no fixed depth; branches are expanded only when their mass p_in(F) * p(a | F, E) is at
least epsilon. The intensity of a fragment is the mass that halts there. It is trained on NIST20 with a KL
loss between normalised predicted and observed spectra. On a NIST20 InChIKey split, against baselines the
authors retrained on the same split (ICEBERG v1, FraGNNet, MassFormer, GRAFF-MS, a GNN), it reports mean
cosine 0.83 vs 0.74 (ICEBERG) and entropy-retrieval top-1 among <=50 Tanimoto-nearest PubChem
same-mass candidates of 36.1% vs 30.8% (FraGNNet) and 24.7% (ICEBERG) (Supp. Table 4). On
MassSpecGym (filtered to MCES >= 10 from NIST training) top-1 is 43.0% vs 39.5% and 32.3% (Supp. Table 6a),
and on CASMI 2022 against all PubChem same-formula isomers top-1 is 32.6% vs 21.5% and 15.9% (Supp. Table
5a). The model is then run on more than 100 M PubChem structures (2 modes x 4 NCEs, more than 800 M spectra)
to build MS2KOSMOS. Retrieval uses an inverted index over fragment formulas, then re-ranks by
condition-matched prediction. Applications: annotating mouse microbiota metabolites (two confirmed by
synthesis) and putatively annotating about 2.69 M GNPS consensus spectra at cosine >= 0.7.

## Method

**State and operators (Results; Methods "Deep MS2 Reasoner"; Fig. 2a-b).**
- State: heavy-atom graph of the current fragment. H is not a node. H count, H shift and charge
  bookkeeping are atom features. Atoms are tracked through every action.
- Linear-bond cleavage: split into two pieces. The two charge assignments are distinct actions, and each
  is crossed with H-transfer outcomes. Fig. 2b shows transfers -2, -1, 0, +1 per bond break, scored by ALEA.
  In the example, "Agent possible actions: 48" for 6 target bonds = 6 bonds x 2 charge sides x 4 H states.
- Ring-bond cleavage: opens a ring without detaching atoms. It may take several consecutive actions
  ("joint 2-step fragmentation" in Fig. 2b: 36 actions for 6 ring bonds). During the transient opened
  state, halting and excision are disabled. Ring opening must make progress toward separating the
  initially chosen parts, so no intensity can sit on an un-detached intermediate.
- Excision: removes an internal substructure as a neutral loss and bonds the two retained boundary
  atoms together. This makes product-ion bonds absent from the precursor (example: C7H5ClNO2+ ->
  C6H5ClNO+, CO excised from an imide with a new C-N bond). There is no charge branching, because both
  boundary atoms stay on the charged piece. Fig. 2b shows 16 excision actions for 4 targets.
- Hard symbolic feasibility checks (connectivity, hydrogen balance, H-transfer limits) reject children.
  A rejected action's probability is NOT renormalised onto valid actions. It stays as "unexplained
  mass", so the loss penalises probability placed on invalid chemistry.
- The exact action encoding and the H-transfer state range are in the missing Supplementary AI Methods.
  The -2..+1 range is read from Fig. 2b only and may be illustrative.

**ALEA (the only learned part).**
- Architecture: Graphormer on the current fragment's feature-augmented graph. Node and edge features
  cover atom identity, bond type, ring context and H bookkeeping. Global metadata (collision energy,
  instrument, adduct) is injected as features; the paper does not say how CE is encoded. Learned
  pairwise structural attention biases are used.
- Heads: action-specific heads give logits for linear cleavage, ring opening, excision and halting.
  One softmax runs over the full action set, halting included (Methods). So per node,
  sum_a p(a | F, E) + p(halt | F, E) = 1.
- Conditioning: ALEA sees only the current fragment state and the experimental context. It does not see
  the precursor or the path, which is the Markov assumption. Path dependence enters only through the
  state: H shifts and charge site are part of the state, so different H-shift histories are different nodes.
- Layer sizes, widths and feature lists are not given.

**DAG construction and intensity (Methods; Fig. 2c-d).**
- Inflow: p_in(F) is the summed probability of all constructed paths from the precursor to F.
- Expansion rule: a non-halting action a at F is expanded iff p_in(F) * p(a | F, E) >= epsilon. The value
  of epsilon is not given.
- Merging: canonical graph hashing over connectivity plus chemical state merges identical fragments.
- Reactivation: when a node's inflow grows later (a new path is found), the node is reactivated and its
  previously sub-threshold actions are reconsidered. This is queue-based, event-driven construction
  (Algorithm 1, not available).
- Depth: there is no maximum depth. The authors' example is a node showing "10/48" linear, "0/36" ring
  and "2/16" excision actions explored out of the possible ones.
- Spectrum: predicted intensity of fragment F = p_in(F) * p(halt | F, E). Peaks are summed over fragments
  with the same m/z or formula.
- Recursive form: by the Markov property, the spectrum of a precursor is a convex combination of its
  one-step children's spectra plus its own halting mass:
  S(F) = p(halt|F) * delta_{m(F)} + sum_a p(a|F) * S(child(F,a)).
- Pruned mass: mass in unexpanded actions is simply missing at inference. Mass on invalid actions is
  unexplained.

**Training objective (Methods "Deep MS2 Reasoner Training").**
- Run the same threshold construction on each training (molecule, conditions, spectrum) example.
- Peak alignment: predicted fragment contributions are aligned to retained experimental peaks within a
  mass tolerance. The tolerance is not given; data prep uses 5 ppm subformula explanation.
- "Other" bin. Experimental side: the low-intensity peaks removed by preprocessing are pooled into an
  extra "other" bin. Predicted side: unmatched predicted fragments and mass placed on invalid actions are
  pooled into the same bin.
- Residual mass: during training only, trajectories are sampled from the unexpanded action distribution
  and rolled out under ALEA until halt or an invalid action. Each is weighted by its share of the
  residual mass and added to the predicted spectrum.
- Loss: the predicted spectrum is normalised, then
  L = KL(observed || predicted) [direction not stated] + lambda_ring * E[#ring-opening actions]
  + lambda_exc * E[#excision actions]. The regulariser softly prefers linear-bond explanations. The
  lambdas are not given.
- Gradients: d L / d log p(a|F) is computed analytically through the probability-propagation recursion
  and passed as the upstream gradient into ALEA's softmax and Graphormer. Topology, feasibility,
  merging, threshold decisions and sampled outcomes are held fixed. In effect this is an exact gradient
  of a differentiable mixture over the realised DAG, plus a REINFORCE-free weighted Monte Carlo term for
  the residual.
- Curriculum: low-mass molecules first, then larger ones as ALEA becomes selective, which keeps DAGs
  small early. Experimental metadata (CE, instrument) is stochastically augmented for robustness.
- There is no MAGMa or fragment-label supervision; the model learns from the spectrum alone, which is a
  real difference from ICEBERG. There is also no contrastive or candidate-discriminative term.

**MS2KOSMOS and retrieval (Methods "MS2KOSMOSGenerator", "MS2KOSMOSMapper"; Fig. 4).**
- Library: predictions for PubChem organic molecules with m/z < 1000, 105.3 M structures, in both polarity
  modes at NCE 20/30/50/80, more than 800 M spectra.
- Representation: each spectrum is a sparse vector over a fragment-formula and neutral-loss-formula
  vocabulary, the "Formula Coordinate System" (about 30 M dimensions in positive mode, 26 M in negative).
  It is stored as an inverted index from formula to molecules.
- Query side: each experimental peak gets a formula within tolerance, constrained to be a subformula of
  the precursor formula. The query vector visits only its populated coordinates.
- Coarse step: retrieval returns molecules that share at least one fragment formula. Multiple CEs are
  combined for coarse retrieval; a single spectrum is searched at the nearest precomputed NCE.
- Fine step: fresh DeepMS2Reasoner predictions at the query's exact CE(s) are scored by "fragment-formula
  informed spectral similarity" (the UI calls it "Hungarian cosine" plus entropy) and aggregated across
  conditions.
- Search modes: "Isomer/Isobaric search" restricts by precursor mass or formula; "Full search" is
  unrestricted, which is how analogues and neighbourhoods are found.

## Data

- **Training: NIST20 tandem library only (FORBIDDEN for us).**
  - Filtering: [M+H]+ and [M-H]- only, no metals, structure/formula/InChIKey consistency checked.
  - Split: 80/10/10 by full InChIKey, done before peak processing. Test molecules with a Morgan Tanimoto
    of 1.0 to any training molecule are removed afterwards.
  - Peak processing: merge within 20 ppm; keep only peaks explainable by a subformula within 5 ppm;
    discard spectra with no explainable peaks or large unexplained ones; RDKit tautomer canonicalisation.
  - The paper does not report the spectrum or molecule counts it used. The instruments are whatever NIST20
    contains; the UI says the current model is Orbitrap-only ("does not support instrument-specific
    parameters").
- **External tests.**
  - CASMI 2022: standardised, formula-supported peaks only, both modes.
  - MassSpecGym [M+H]+ test fold: targets identical to NIST training molecules removed (Tanimoto 1.0, exact
    2D match), and additionally any test molecule with MCES < 10 to any NIST training molecule (the
    benchmark's own separation criterion, applied against NIST). The resulting subset sizes are not
    reported.
- **Baselines.** ICEBERG v1 (Goldman 2024, ref. 20; not ICEBERG 2.0), FraGNNet, MassFormer, GRAFF-MS and a
  GNN (NEIMS-style) "were trained and tested with the same data splits" (Fig. 3a caption). No hyperparameter
  details are given for the retrained baselines.
- **Applications.** Mouse fecal LC-MS/MS on a Q-Exactive HF at NCE 20/35/50/80, MassIVE MSV000102710.
  GNPS repository clusters from Bittremieux et al. 2023.

## Results

Spectrum similarity (mean over test spectra; Supp. Tables 1-3; Fig. 3a,d,f):

| Model | NIST20 cos (avg / ESI+ / ESI-) | NIST20 entropy avg | CASMI22 cos avg | CASMI22 entropy avg | MSG cos (ESI+) | MSG entropy |
|---|---|---|---|---|---|---|
| DeepMS2Reasoner | 0.83 / 0.84 / 0.81 | 0.73 | 0.66 | 0.56 | 0.594 | 0.506 |
| ICEBERG (v1) | 0.74 / 0.75 / 0.73 | 0.67 | 0.59 | 0.56 | 0.515 | 0.462 |
| FraGNNet | 0.73 / 0.74 / 0.72 | 0.55 | 0.56 | 0.42 | 0.514 | 0.311 |
| MassFormer | 0.70 / 0.71 / 0.69 | 0.64 | 0.56 | 0.54 | 0.383 | 0.331 |
| GRAFF-MS | 0.67 / 0.68 / 0.66 | 0.60 | 0.54 | 0.52 | 0.363 | 0.309 |
| GNN | 0.61 / 0.62 / 0.59 | 0.53 | 0.49 | 0.48 | 0.305 | 0.265 |

The NIST median cosine is 0.89 (Fig. 3b). All models degrade with m/z, and 1000-1200 is the worst bin
(Fig. 3c). On CASMI, DeepMS2Reasoner is the per-spectrum best in about 40% of cases (Fig. 3e). The
CASMI entropy score ties ICEBERG (0.56), and for ESI+ ICEBERG is slightly higher (0.59 vs 0.58).

Retrieval, NIST20 test (Supp. Table 4).
- Candidate set: the true molecule plus up to 49 PubChem molecules within 10 ppm of the precursor
  mass, chosen by highest Morgan Tanimoto to the truth ("following FraGNNet"). These are
  same-mass, not same-formula, so near-isobaric non-isomers are included.
- Top-50 = 100% for every model.
- "Single" ranks each spectrum on its own. "Multi" aggregates the compound's spectra across CEs; the
  aggregation rule is not stated.

| Metric | Model | single top-1 / 5 / 10 | multi top-1 / 5 / 10 |
|---|---|---|---|
| Entropy | DeepMS2Reasoner | 36.07 / 77.91 / 89.54 | 42.81 / 82.36 / 91.89 |
| Entropy | FraGNNet | 30.78 / 70.76 / 85.34 | 36.70 / 76.32 / 89.00 |
| Entropy | ICEBERG | 24.74 / 64.83 / 81.31 | 30.35 / 70.89 / 85.40 |
| Entropy | MassFormer | 20.35 / 56.52 / 74.92 | 24.58 / 63.39 / 79.99 |
| Entropy | GRAFF-MS | 16.68 / 50.68 / 69.19 | 20.65 / 57.49 / 75.23 |
| Entropy | GNN | 11.27 / 39.21 / 59.33 | 14.97 / 45.49 / 64.95 |
| Cosine | DeepMS2Reasoner | 34.63 / 74.83 / 87.43 | 42.14 / 81.40 / 91.05 |
| Cosine | FraGNNet | 27.29 / 67.12 / 82.10 | 36.13 / 76.44 / 88.18 |
| Cosine | ICEBERG | 20.66 / 57.51 / 75.27 | 27.27 / 66.45 / 81.28 |

Retrieval, CASMI 2022 (Supp. Table 5). There are two candidate settings:
- "50 PubChem": the truth plus 49 same-mass, Tanimoto-nearest decoys, as for NIST.
- "All CASMI isomers": every PubChem structure with the true formula, about 2.5 M candidate spectra in
  total.

| Metric | Model | single, all isomers top-1 / 5 / 10 / 50 | single, 50-cand top-1 / 5 / 10 | multi, all isomers top-1 / 5 / 10 / 50 |
|---|---|---|---|---|
| Entropy | DeepMS2Reasoner | 32.60 / 52.60 / 60.82 / 77.81 | 36.52 / 72.24 / 84.86 | 35.63 / 57.09 / 64.37 / 79.76 |
| Entropy | FraGNNet | 21.51 / 39.73 / 49.18 / 66.16 | 27.09 / 60.56 / 76.36 | 21.46 / 43.32 / 53.04 / 70.85 |
| Entropy | ICEBERG | 15.89 / 35.62 / 45.75 / 65.34 | 21.91 / 55.11 / 70.65 | 19.43 / 39.27 / 51.82 / 69.64 |
| Entropy | MassFormer | 14.38 / 30.41 / 39.73 / 62.05 | 18.33 / 50.60 / 68.13 | 15.79 / 33.20 / 42.11 / 63.56 |
| Cosine | DeepMS2Reasoner | 29.32 / 50.14 / 58.49 / 73.15 | 35.46 / 68.39 / 81.94 | 33.20 / 54.66 / 61.13 / 74.49 |
| Cosine | FraGNNet | 22.88 / 43.29 / 52.74 / 68.49 | 30.41 / 61.75 / 76.10 | 27.13 / 46.15 / 57.09 / 73.28 |
| Cosine | ICEBERG | 13.01 / 30.00 / 39.73 / 60.82 | 18.33 / 52.72 / 69.32 | 13.77 / 31.98 / 42.11 / 65.18 |

The main text quotes "35.6%, 64.4%, 79.8%" top-1/10/50, which is the multi-spectra entropy row against all
isomers. The table layout for Supp. Table 5b is garbled in the PDF: its column headers are misaligned,
and the values above follow the 5a layout. Check the PDF page before citing the 5b top-5/top-10 columns.

Retrieval, MassSpecGym test (Supp. Table 6).
- The caption says retrieval is "across all isomers in PubChem and across the 250 structures with the
  smallest MCES distance". But top-50 = 100% in every column and the Methods state <= 50 candidates. So
  "All MSG isomers" is probably the <= 50-candidate set on the full test fold, and "MCES filter" the same
  on the MCES >= 10 subset. This is my reading of an internally inconsistent caption.
- The candidate set is not MassSpecGym's official retrieval set (up to 256 same-mass or same-formula
  candidates).

| Metric | Model | single, all MSG top-1 / 5 / 10 | single, MCES filter top-1 / 5 / 10 | multi, all MSG top-1 / 5 / 10 |
|---|---|---|---|---|
| Entropy | DeepMS2Reasoner | 43.02 / 83.38 / 92.84 | 47.44 / 87.56 / 95.43 | 54.73 / 92.39 / 97.22 |
| Entropy | FraGNNet | 39.51 / 80.28 / 91.32 | 42.98 / 83.57 / 93.47 | 50.42 / 90.07 / 97.26 |
| Entropy | ICEBERG | 32.26 / 73.14 / 87.15 | 36.10 / 77.60 / 90.68 | 43.27 / 85.34 / 94.85 |
| Entropy | MassFormer | 10.58 / 39.54 / 60.52 | 10.68 / 37.96 / 58.81 | 14.61 / 48.47 / 68.88 |
| Cosine | DeepMS2Reasoner | 36.84 / 79.32 / 90.73 | 40.58 / 83.62 / 93.64 | 47.87 / 89.29 / 96.29 |
| Cosine | FraGNNet | 36.57 / 78.75 / 89.89 | 38.70 / 81.54 / 92.04 | 46.47 / 89.24 / 96.85 |
| Cosine | ICEBERG | 25.30 / 65.27 / 82.19 | 28.74 / 69.33 / 85.24 | 34.93 / 78.94 / 91.51 |

On MSG cosine the margin over FraGNNet is small: 36.84 vs 36.57 top-1 single, and FraGNNet wins top-10 in
the multi rows.

**Applications (Figs. 5-6).**
- Mouse study: of 111 abundant unidentified microbiota-dependent features, about a third had close
  MS2KOSMOS matches. For two unknowns, the candidates were 6 and 18 hand-assembled structures built from
  inferred fragment building blocks. The top-cosine candidate for query 1, and a cyclic spermine
  derivative for query 2, were confirmed by synthesis.
- Query 2 matters for us. Every linear candidate's prediction (best cosine 0.79 at first, 0.86 merged)
  lacked two key fragments, m/z 100.0757 and 151.0754. Only a cyclic candidate was predicted to make them,
  and synthesis confirmed it. Here the forward model separated topological isomers by diagnostic
  fragments, not by overall cosine.
- GNPS: 7,144,480 consensus spectra were searched. At cosine >= 0.7 to the predicted spectrum of the top
  candidate, 2,687,253 got an annotation; 1,276,371 at >= 0.8; 379,856 at >= 0.9. The prior library
  annotations numbered 416,277. Restricting to a 20 ppm / 0.01 Da precursor window gives 272,142
  isomer-level annotations. None of these are validated; they are counts above a similarity threshold.

**Cost.**
- MS2KOSMOS is more than 800 M forward predictions, run on a Schmidt Sciences GPU cluster. The paper
  gives no per-molecule time, hardware total, epsilon or DAG sizes.
- Query mapping "within seconds" (Methods). The UI shows per-step timings, but the paper reports none.

## Answers to the lead's questions

(a) Fragment support: enumerated symbolically but expanded adaptively. Every action (bond, charge side, H
transfer, ring opening, excision) is enumerated at each visited node. Which nodes get visited is decided
by the learned ALEA mass, so the support is learned-pruned enumeration with unbounded depth. Not binned:
fragments are explicit structures with exact formulas. H-shift states are part of the node state rather
than a post-hoc label.

(b) Intensity: no direct regression. A fragment's intensity is p_in(F) * p(halt|F), with p_in a sum over
paths of products of ALEA softmax probabilities. Loss: KL between the normalised predicted and observed
spectra over aligned peaks plus a pooled "other" bin. Mass placed on invalid or unexplained fragments is
put in that bin. Regularisers penalise the expected number of ring-opening and excision actions. There
is no sqrt transform stated.

(c) Multi-CE: one model is conditioned on CE through ALEA's global features, so one structure is
predicted per CE. Fig. 3l shows NCE 45/75/110 predictions for one compound. Retrieval "multi-spectra"
aggregates a compound's spectra across CEs and adds about 6-12 points of top-1 everywhere. NIST entropy
goes 36.1 -> 42.8 (Supp. Table 4); MSG goes 43.0 -> 54.7 (Supp. Table 6). The aggregation rule is not
given. Stepped CE is not supported (UI guide).

(d) Instrument: "instrument" is listed as a global ALEA feature and metadata is augmented in training. In
practice the model is NIST20 Orbitrap-like: the UI states no instrument-specific support and defaults to
Orbitrap. There is no QTOF or timsTOF evaluation.

(e) Discriminative or contrastive training against candidates: none. Training is purely generative on
the true structure's spectrum. Candidates appear only at evaluation.

(f) Benchmarks.
- It reports NIST20 (own InChIKey split, own retrained baselines), MassSpecGym (filtered test, own
  <= 50-candidate protocol, not the official one) and CASMI 2022 (all PubChem isomers).
- It beats ICEBERG v1 and FraGNNet under those protocols.
- It does not compare with ICEBERG 2.0 (CE-conditioned, entropy loss, contrastive finetuning) or GLACIER.
  No number is on a protocol shared with them: GLACIER/ICEBERG 2.0 report MSG official-candidate top-1
  of about 64-70% (mass) and 44-50% (formula).
- Against ICEBERG 2.0's NIST20 isomer retrieval, 40.0% top-1 random split: the protocols differ
  (different split, same-formula isomers vs Tanimoto-nearest same-mass 49), so they cannot be compared
  directly.
- Whether it beats ICEBERG 2.0 or GLACIER is unknown.

## Limitations and caveats

- **NIST20 training (forbidden for us).** We cannot reuse weights or MS2KOSMOS outputs that derive from
  them without a ruling: they are NIST-derived predictions.
- **Missing methods.** The core methods (loss form, epsilon, action encodings, H-transfer range,
  architecture sizes, aggregation rules, candidate-scoring function) sit in a Supplementary AI Methods
  that is not posted. As released, the method cannot be reproduced.
- **Self-retrained baselines.** Baselines are retrained by the authors on their own split, with no tuning
  details. ICEBERG is v1, not the 2025 CE-aware version with an entropy loss. FraGNNet's entropy
  similarity (0.55 vs cosine 0.73 on NIST) is much lower than its cosine, which suggests an intensity
  or peak-count artefact of that retraining.
- **No uncertainty.** There are no seeds, error bars or significance tests. Test-set sizes for the
  filtered CASMI/MSG subsets are not reported.
- **Odd split hygiene.** The NIST split is by full InChIKey, so stereoisomers of training molecules can
  sit in test until the Tanimoto-1.0 removal (Morgan is stereo-blind, so that removal covers them). There
  is no scaffold or MCES split for NIST itself; MSG is filtered to MCES >= 10, which is the most
  OOD-honest test here.
- **Candidate-set choice.** Decoys are the 49 Tanimoto-nearest same-mass molecules, and top-50 is 100% by
  construction. The all-isomer CASMI setting is the only one close to our setting.
- **MSG caption.** The Supp. Table 6 caption contradicts the methods (all isomers / 250 MCES vs <= 50
  candidates).
- **Unvalidated GNPS counts.** The GNPS "annotations" are threshold counts with no false-discovery
  estimate. A cosine >= 0.7 to some predicted spectrum among more than 100 M is weak evidence at that
  library size; the authors concede MSI level 3.
- **Peak filtering in preprocessing.** Training and test spectra keep only subformula-explainable peaks,
  which removes noise both from targets and from the evaluation. Similarity scores are therefore
  inflated relative to raw spectra, for every model alike.
- **Pruning and excision.** Inference-time pruning with a fixed epsilon drops residual mass, which is
  fine for cosine but makes absolute probabilities incomplete. Excision allows rearrangement products,
  but which excisions are enumerated (ring size, element limits) is unspecified.

## Relevance to CASMI

- **The decomposition is a real alternative to our F.**
  - What F is: we enumerate <= 3-bond-cut fragments with fixed H-shift (-3..3) and water-loss items, then
    fit a peak density by max likelihood.
  - What DeepMS2Reasoner does instead: it learns a per-state action distribution, so intensity is
    p_in * p_halt. Three properties follow from that structure, not from any reported ablation.
  - Depth is unbounded where mass flows. Our 3-cut ceiling cannot express deep cascades, such as biotin's
    166/122 fragments. Their Fig. 3k argues these are often base peaks.
  - Excision gives rearrangement ions with new bonds. Our cut enumeration cannot make these; our water
    items are a hand-coded special case of excision.
  - Parameters are shared across substructures, because a fragment's spectrum is the spectrum of that
    fragment as a precursor (the recursive convex combination). This is a strong inductive bias for
    natural products, where large glycosides and esters fragment by sequential losses.
  - The paper does not isolate how much of the gain comes from each of these; no ablation is reported.
- **Unexplained-mass accounting is directly adoptable.**
  - Probability on infeasible actions and unmatched fragments goes to an explicit "other" bin; it is not
    renormalised away.
  - Our F is trained on positives only, with a density over enumerated items. An analogous "unexplained"
    bin on both sides, filled from observed peaks with no explanation and predicted mass with no match,
    would penalise candidates that predict mass where the spectrum has none. It would also make the
    likelihood comparable across candidates with different fragment support sizes.
  - Extrapolation: this addresses part of the "far-Tanimoto rivals win" failure if those rivals win by
    having more enumerable fragments.
- **Multi-CE aggregation is worth about +6-12 top-1 points in their retrieval (Supp. Tables 4-6).** This is
  the most transferable number for our truncation finding (one scorer reads only the first CE).
  Caveats: their gain mixes "more evidence" with "CE-matched prediction". Our hidden data is
  Enveda-180 timsTOF at fixed conditions, so the CE coverage per query must be checked before predicting
  the size of the gain.
- **Formula-coordinate retrieval.**
  - Mechanism: the query's peaks get subformulas of the known precursor formula, and spectra are compared
    in formula space via an inverted index.
  - For us: it is a cheap, exact pre-filter and analog finder over our DB, and it matches our
    "formula usually known" regime.
  - Our F already works in formula/ion-item space, so the index is the new piece. Shared-fragment-formula
    neighbourhoods could also supply rival generation or prior evidence for unlisted structures.
- **Isomer resolution.** The cyclic-vs-linear spermine case shows a forward model separating topological
  isomers by a few diagnostic low-mass fragments that overall cosine underweights (0.79-0.86 for wrong
  linear isomers). This supports scoring by per-peak explained/unexplained evidence rather than
  global cosine, which is relevant to our near-isomer losses.
- **What it does not give us.**
  - No discriminative training. The authors train nothing against rivals, so our "no scorer trained
    against serving rivals" gap is not addressed here.
  - No timsTOF conditioning.
  - Training data is NIST.
  - Its CASMI 2022 all-isomer top-1 of 32.6% (single spectrum) suggests a well-trained generative forward
    model alone ranks the truth first about a third of the time among all PubChem isomers. Our F's RR of
    .35 among DB same-formula windows on NP examples is in a similar regime. This is a loose
    extrapolation: the candidate sets, metric (top-1 vs RR) and data all differ.
- **Cost is the obstacle.**
  - DAG construction is sequential and data-dependent: a queue, reactivation and a Graphormer call per
    expanded node. Training needs Monte Carlo residual rollouts.
  - For our candidate volumes (tens to hundreds of near-isomers per query), per-candidate DAGs with
    memoisation across candidates would be needed. Shared substructures across near-isomers make
    fragment-state caching (by canonical hash) potentially very effective. That is an inference, and it
    fits our compute rule that per-structure values are computed once.
- **Design idea to test analytically before building.** Replace F's fixed-depth enumeration and
  per-item density with a Markov action model.
  - The halting/action softmax would run over our existing ion items (H shift, water loss, carrier) as
    actions.
  - Train with its KL-plus-other-bin objective, then add the rival-contrastive term it lacks.
  - Its Markov property means fragment-state values could be cached across candidates and spectra.

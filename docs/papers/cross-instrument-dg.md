# Cross-instrument DG: Contrastive Domain Generalization for Cross-Instrument Molecular Identification in Mass Spectrometry

| | |
|---|---|
| Authors, venue, year | Seunghyun Yoo, Sanghong Kim, Namkyung Yoon (equal), Hwangnam Kim (Korea University, School of Electrical Engineering); arXiv preprint 2602.00547v1, 31 Jan 2026 (only version as of 2026-11-19); 8 pages, workshop-length; no venue stated; funded by a Korean defence-technology grant (KRIT/DAPA) |
| Links | arXiv https://arxiv.org/abs/2602.00547 (HTML v1 https://arxiv.org/html/2602.00547v1); no code link |
| Full text | [full/cross-instrument-dg.md](full/cross-instrument-dg.md) |
| Task | inverse retrieval (spectrum embedding aligned to a chemical-language-model embedding); few-shot spectrum classification |
| Input → output | MS/MS peak list (m/z, intensity) → 2-normalised embedding scored by cosine against ChemBERTa(+LoRA) SMILES embeddings |

## Claim in one paragraph

A transformer over Fourier-encoded log-m/z peaks is trained with InfoNCE (in-batch negatives) to match a
LoRA-adapted ChemBERTa embedding of the molecule. On MassBank split by InChIKey first block (which the
paper calls "strict scaffold-disjoint"), it reports 42.16% Hit@1 in a "fixed 256-way" retrieval and sets
that beside the MassSpecGym MIST baseline (14.64%). It also reports 3.56% Hit@1 / 17.58% Hit@10 against a
pool of about 26k MassBank test entries, and 88.01% / 95.40% 5-way 1-shot / 5-shot classification
against meta-learning baselines (Tables 1-2). The title promises cross-instrument domain generalisation.
Nothing in the paper tests it: there is no held-out instrument, no per-instrument breakdown, and no
instrument variable anywhere in the method. The 256-way comparison with MassSpecGym is not like for
like (see Limitations). Read it as a weak, unaudited data point for the "align to a frozen chemical LM"
design, not as evidence about instrument transfer.

## Method

**Spectrum encoder (Sec. 3.2, Fig. 1, Alg. 1).**
- m/z transform: x_mz = ln(m/z + 1) (Eq. 1). The stated motivation is that the peak width scales with
  m/z, so a log turns constant relative width into constant absolute width.
- Intensity: I' = sqrt(I) / max(sqrt(I)) (Eq. 2), i.e. sqrt then base-peak normalisation.
- m/z embedding: Gaussian random Fourier features gamma(x) = [cos(2 pi B x), sin(2 pi B x)], with fixed
  B ~ N(0, sigma^2) and sigma = 30 (Eq. 3). The width of B is not given.
- Peak token: e_i = Linear(gamma(x_mz) || MLP(I')) (Eq. 4), called "orthogonal channel fusion".
  Fig. 1 shows a separate linear projection per channel, then concatenation and a linear fusion.
- Peaks are sorted by m/z (Alg. 1 line 10). A 6-layer, 8-head transformer encoder with a learnable CLS
  token pools them, followed by an L2 norm. Hidden width, peak cap, noise filtering and precursor
  handling are not stated. The precursor is not an input token as far as the text says.
- Conditioning: none. No adduct, collision energy, instrument type or precursor m/z goes in.
  "Domain-invariance" is expected to emerge from the contrastive alignment alone.

**Molecule encoder (Sec. 3.3).**
- ChemBERTa (Chithrananda et al. 2020; the checkpoint size and variant are not named) over the BPE
  tokenisation of SMILES, then mean pooling and L2 norm (Fig. 1).
- LoRA on the W_q, W_k and W_v projections, "less than 1% of trainable parameters". Rank and alpha are
  not given. The base weights are frozen (snowflake in Fig. 1).
- The SMILES canonicalisation policy is not stated.

**Loss (Sec. 3.4, Eq. 6).** A one-direction (spectrum → molecule) InfoNCE over the batch:

    L = -(1/N) sum_i log [ exp(cos(z_s_i, z_m_i)/tau) / sum_j exp(cos(z_s_i, z_m_j)/tau) ],  tau = 0.07 fixed

- Negatives are in-batch only, with no mass or formula matching and no hard mining.
- Several spectra of the same molecule can share a batch. The text does not say whether such duplicate
  positives are masked, so false negatives are likely.
- Batch size, optimiser, learning rate, epochs and model selection are not reported.

**Retrieval scoring.** Cosine between the spectrum embedding and each candidate's SMILES embedding. No
precursor-mass filter: the paper stresses that "no precursor-mass information or auxiliary filtering is
provided" (Sec. 4.2).

**Few-shot classification (Sec. 4.3).**
- 5-way K-shot episodes with 5 queries per class, 600 episodes, K = 1 or 5.
- Classes are presumably test molecules, each with several spectra. The paper does not define the class
  unit, how support and query spectra are chosen (same or different instrument), or whether the encoder
  is adapted.
- Prototype averaging is implied by the 1- to 5-shot gain discussion.
- The baselines (Baseline++, ProtoNet, TSL_MFL, RelationNet, MatchingNet) are CNN/FC meta-learners. Their
  inputs and training are not described.

## Data

- **Training and test:** MassBank only (Horai et al. 2010).
  - The version, the polarity and adduct filtering, and the instrument mix are not reported.
  - SMILES are parsed with RDKit, and invalid or ambiguous entries are dropped.
- **Split:** by InChIKey first block (2D connectivity).
  - Train: 106,189 spectra, "14,093 unique scaffolds". Test: 26,159 spectra, "3,524 novel scaffolds"
    (Sec. 4.1.1).
  - The "scaffold" counts are in fact distinct connectivities. This is a 2D-structure-disjoint split, not
    a Murcko-scaffold or MCES split. Close analogues (homologues, positional isomers) can sit on both
    sides.
- **Forbidden-data check:** MassBank only, so no NIST, HMDB, NPAtlas or NPASS. MassBank is an open
  library, and its collection overlaps the MassSpecGym sources. For us that only matters for leakage
  into anything we evaluate on MassSpecGym.
- **Instruments:** MassBank mixes QTOF, Orbitrap, ion-trap and other instrument types. The paper never
  tabulates them, never conditions on them, and never splits by them.

## Results

All numbers are single runs with no confidence intervals. Few-shot numbers are the mean over 600 episodes;
the standard deviation is shown only as error bars in Fig. 2.

Table 1 (Hit@1 %, zero-shot retrieval):

| Setting | Candidate pool | Pool size | Method | Hit@1 |
|---|---|---|---|---|
| Fixed 256-way | MassSpecGym (numbers copied from Bushuiev et al. 2024) | 256 | Random | 0.37 |
| | | | DeepSets | 1.47 |
| | | | Fingerprint FFN | 2.54 |
| | | | DeepSets + Fourier | 5.24 |
| | | | MIST | 14.64 |
| Fixed 256-way | MassBank only (theirs) | 256 | Random | 0.39 |
| | | | Ours | 42.16 |
| Global | MassBank test pool | ~26k | Random | < 0.01 |
| | | | Ours | 3.56 (Hit@10 17.58, text) |

- The MassSpecGym rows are the published mass-track baselines. That MIST 14.64 used the true formula
  (see [cluster_inverse.md](cluster_inverse.md)); MassSpecGym's candidates share the query's mass
  (up to 256 from the 1M/4M/118M cascade).
- How the authors' own 256 candidates are drawn is not specified.
  - The text says each query has "a predefined candidate set of 256 molecules, where exactly one molecule
    is correct" and that no mass information is used.
  - The random baseline (0.39%, about 1/256) only shows the pool size. It says nothing about
    difficulty. Random accuracy is 1/256 whether decoys are random molecules or same-mass isomers, so
    the authors' argument that "dataset composition alone does not substantially affect evaluation
    difficulty" (Sec. 4.2.1) does not follow.
  - If the 255 decoys are other test molecules, as the absence of any PubChem pool suggests, most differ
    from the query in mass. The task is then far easier than MassSpecGym's same-mass ranking.
- Global pool: the text says "approximately 26,000 molecules from MassBank". The test split has 26,159
  spectra but only 3,524 distinct InChIKey-14s, so "26k molecules" is probably 26k entries with
  repeated connectivities. If so, it is unclear how a hit is counted when the truth's InChIKey-14
  appears many times.

Table 2 (5-way, 5-query, 600 episodes, accuracy %):

| Model | 1-shot | 5-shot |
|---|---|---|
| Baseline++ (CNN) | 63.47 | 79.09 |
| ProtoNet (CNN) | 62.61 | 78.01 |
| TSL_MFL (CNN) | 64.37 | 73.25 |
| RelationNet (CNN) | 52.75 | 69.40 |
| MatchingNet (FC) | 59.72 | 67.89 |
| Ours | 88.01 | 95.40 |

Fig. 2 (5-shot) error bars: about ±5 for theirs and about ±14-18 for the baselines (read off the plot).

Table 3 (ablation; 256-way R@1 / 5-way 5-shot):

| Setting | R@1 | 5-shot |
|---|---|---|
| Full model | 42.16 | 95.40 |
| Without Gaussian Fourier projection | 32.95 | 89.44 |
| Without contrastive loss (MSE regression to the SMILES embedding) | 38.54 | 91.59 |
| Frozen ChemBERTa (no LoRA) | 40.55 | 95.32 |

- The "without Fourier" replacement is not specified (raw scalar? learned embedding?).
- The MSE variant is regression onto the LM embedding, i.e. SpecBridge-style. It loses only 3.6 points,
  consistent with an easy candidate set in which any spectrum-to-molecule map that roughly locates the
  molecule suffices.

**Comparison with MIST / JESTR / MVP / FLARE.** There is no comparable protocol. The paper reuses the
MassSpecGym MIST number without running MIST on its own split or candidates. It reports nothing on
MassSpecGym (no formula track, no mass track, no MCES split) and cites neither the MassSpecGym in the
Wild audit nor JESTR, MVP or FLARE.

**Inference cost.** Not reported. The design makes candidate embeddings precomputable (dual encoder), so
serving cost is one transformer pass per spectrum plus a matrix product.

## Limitations and caveats

Authors' concessions:
- None substantive. Future work is "additional sensing modalities".

Our concerns:
1. **The "cross-instrument" claim is unsupported.**
   - Instruments never enter the method or the evaluation. There is no train-on-A, test-on-B split, no
     per-instrument accuracy, and no instrument metadata.
   - The few-shot experiment is described as testing "robustness against instrument variability". But
     the episodes are not defined by instrument, and nothing shows that support and query spectra come
     from different instruments.
   - What the experiments do show is generalisation to unseen 2D structures within MassBank's own
     instrument mix.
2. **The headline 42.16 vs 14.64 is apples to oranges.**
   - The candidate construction differs: unspecified versus same mass from PubChem.
   - So do the dataset (MassBank versus MassSpecGym) and the split (InChIKey-14 versus MCES >= 10).
   - Even MassSpecGym's own MIST number used the true formula.
3. **"Scaffold-disjoint" is a misnomer.** The split is InChIKey-14 disjoint, which allows near-duplicate
   analogues across the split. For retrieval among unrelated decoys this inflates scores less than it
   would for de novo generation, but it is still weaker than claimed.
4. **Possible canonicalisation shortcut.**
   - MassBank SMILES come in heterogeneous formats, and ChemBERTa reads raw strings.
   - If candidate SMILES are written differently from query-paired SMILES (the shortcut found by
     MassSpecGym in the Wild, Sec. 5.1 there), a language-model tower can exploit formatting. That is
     unlikely here if every candidate is a MassBank SMILES processed the same way, but the paper does
     not say.
5. **Reproducibility.** No hyperparameters for training (batch size, learning rate, epochs, LoRA rank,
   hidden width, Fourier dimension), no code, one run, and no description of how the few-shot baselines
   were trained.
6. **Few-shot task design.** 5-way classification among test molecules does not match how identification
   is used. It measures embedding clustering ("separability"), which the separability-alignability paper
   shows does not imply retrieval quality.

## Relevance to CASMI

- **Instrument shift (our hidden set is Bruker timsTOF).**
  - This paper gives no evidence on cross-instrument transfer, despite its title. Do not cite it as
    showing that contrastive alignment buys instrument invariance.
  - Our question needs exactly the measurement the paper does not do: train on Orbitrap/QTOF-heavy
    public data and test on timsTOF (e.g. Enveda-180) per instrument. That remains ours to run.
- **Inputs.**
  - Log-m/z with Gaussian Fourier features (sigma = 30 on ln(m/z+1)) and sqrt intensity are reasonable
    peak encodings. Removing the Fourier projection cost about 9 R@1 points on their easy task.
  - Our encoders already Fourier-encode m/z. The log transform is a cheap variant worth checking only if
    a resolution-related failure shows up. A relative-ppm-scaled encoding matches the physics of
    TOF/Orbitrap peak width, and the log does the same thing more crudely. This is an inference, not a
    result from the paper.
- **Loss and negatives.**
  - In-batch InfoNCE against random molecules is the weakest negative regime in the literature.
    MSAlign's Table 5 (19.5 → 47.5 R@1 from in-batch to candidate-set negatives) is the relevant
    counter-evidence.
  - Nothing here addresses our gap that no scorer trains against the near-isomer rivals it meets at
    serving.
  - The small loss from MSE versus InfoNCE (Table 3) is a symptom of easy negatives. It does not tell us
    that the objective barely matters.
- **Frozen LM tower.**
  - LoRA adds only 1.6 R@1 over a frozen ChemBERTa here.
  - Pooled chemical-LM embeddings separate unrelated molecules well, but (per MSAlign and the
    separability-alignability paper) they compress same-mass and near-isomer candidates. For our setting,
    where the formula is known and rivals share the truth's scaffold, a frozen pooled SMILES-LM tower is
    the wrong tool unless it is combined with substructure-level evidence. This is an extrapolation from
    other papers, not shown here.
- **Takeaway.** Nothing to adopt beyond the peak featurisation detail. Treat its numbers as
  non-comparable.

# MassFormer: Tandem Mass Spectrum Prediction for Small Molecules using Graph Transformers

| | |
|---|---|
| Authors, venue, year | Adamo Young, Bo Wang, Hannes Röst; arXiv 2111.04824v3 (2023 revision; v1 2021) |
| Links | arXiv 2111.04824 / code: open source per the paper (repo link is in its Sec. 6, which the converted text does not include) |
| Full text | [full/massformer.md](full/massformer.md) |
| Task | forward prediction (molecule → binned spectrum), plus candidate ranking demos |
| Input → output | 2D molecular graph + NCE + precursor adduct + precursor mass → 1-Da binned spectrum (1000 bins) |

## Claim in one paragraph

MassFormer fine-tunes a pre-trained Graphormer "Large" graph transformer (global attention over all atom pairs,
biased by shortest-path distance and path edges), adds spectrum metadata, and regresses a 1-Da binned spectrum
with cosine loss. It predicts held-out NIST and MoNA spectra better than a fingerprint MLP, a WLN GNN, and
pre-trained CFM-ID; the exact cosines are in Fig. 5 only. In candidate ranking on CASMI 2016 [M+H]+ (124
queries, about 1250 ChemSpider candidates of similar mass each), it has the best average rank (27.1). The
fingerprint model has the best Top-1 (0.34 vs MassFormer 0.29) (Table 1).

## Method

- Featurization (Table 3, Sec. 4.2): element (C,N,O,P,S,F,Cl), degree, H count, hybridization, aromaticity,
  ring membership; bond type and conjugation. **No stereochemistry, conformer or 3D information** (Sec. 4.2).
  Metadata: NCE (0,200], one of 6 positive adducts, and precursor mass.
- Attention (Eq. 1): a_ij = softmax((W_Q h_i)^T (W_K h_j) / sqrt(d) + b_ij + c_ij). b_ij is a learned scalar
  per shortest-path distance; c_ij = (1/N) sum_p w_p^T e_p over the edges on the shortest path. A readout
  (CLS-like) node gives the molecule embedding, which is concatenated with the metadata and passed to an MLP
  that outputs a sparse positive binned vector.
- Pre-training: Graphormer on PCQM4Mv2, about 4M molecules with DFT HOMO-LUMO gaps (Sec. 4.4). Fine-tuning
  runs for 20 epochs. MassFormer has 56M parameters vs FP about 35M and WLN about 6M (Sec. 4.8).
- Loss: cosine distance CD = 1 - y^T y_hat / (||y|| ||y_hat||) (Eq. 3). For evaluation, target and prediction
  are averaged over collision energies before computing cosine (Sec. 4.5).
- Ranking: candidates are ranked by cosine between the predicted and query spectrum (Sec. 2.5). No ranking
  loss and no candidate-aware training.

## Data

- Training: **NIST 2020** MS/MS (forbidden for us). Orbitrap HCD, positive mode, 6 adducts. 375,406 spectra
  and 22,105 compounds, 11.33 NCEs per compound on average (Table 4). Split 70/10/20 (Sec. 2.2).
- MoNA (13,225 spectra, 1,376 compounds; Table 4) is evaluation only. It includes spectra originating from
  **HMDB** (Sec. 4.7), which is also forbidden for us, though only as an evaluation source.
- Splits: "InChIKey" (random by compound, ignoring stereo) and "Scaffold" (Murcko) (Sec. 4.7).
- CASMI 2016: 127 positive [M+H]+ queries, 3 with charged atoms removed, leaving 124. Spectra are merged over
  NCE 20/35/50. The candidate lists are the organizers' **ChemSpider mass-window lists**, not same-formula,
  with about 1250 candidates per query on average after preprocessing (Sec. 2.5, 4.9). Training on
  NIST-InChIKey is filtered to exclude CASMI query compounds.
- pCASMI: 400 NIST compounds with unique Murcko scaffolds were sampled, stratified by weight (75 per bin as
  written; this does not add up to 400 in the text). Table 5 lists 300 queries. Candidates are PubChem
  compounds within 0.5 ppm of the query mass (up to 10k), stereo-deduplicated, about 2201 per query
  (Sec. 4.9). This is a mass window, which in practice is mostly same-formula.

## Results

Table 1 (CASMI 2016 [M+H]+, 124 queries, about 1250 ChemSpider mass-window candidates; pCASMI about 2201
PubChem 0.5-ppm candidates). Rank is the mean rank of the truth. Mean ± sd over 10 training runs; CFM is
pre-trained.

| Model | CASMI Rank | CASMI Top-1 | CASMI Top-5 | pCASMI Rank | pCASMI Top-1 | pCASMI Top-5 |
|---|---|---|---|---|---|---|
| CFM | 46.0 | .25 | .44 | 391.5 | .07 | .23 |
| FP | 42.2 ± 5.4 | **.34 ± .03** | .60 ± .02 | 135.9 ± 9.5 | **.19 ± .02** | .44 ± .02 |
| WLN | 47.0 ± 11.8 | .24 ± .04 | .56 ± .02 | 91.8 ± 8.5 | .16 ± .01 | .41 ± .02 |
| MF | **27.1 ± 5.3** | .29 ± .02 | **.61 ± .03** | **85.4 ± 5.8** | .18 ± .02 | **.47 ± .01** |

Table 2 (normalized by candidate count; same settings): N-Rank for CASMI / pCASMI is CFM .091 / .198, FP
.050 / .097, WLN .055 / .073, MF .036 / .065. Top-1%: FP .65 is best on CASMI; MF .52 is best on pCASMI.

Spectrum similarity (Fig. 5, figure only; not transcribed). The text states that MassFormer was the best deep
model on NIST-InChIKey, NIST-Scaffold, MoNA-InChIKey and MoNA-Scaffold, and that MoNA and Scaffold splits are
harder. Ablation on NIST-Scaffold cosine (Extended Data Table 1): Small without pre-training .662; Large
without pre-training .609 ± .037; Large+PT .679; Large+PT+TL+LN .689. Re-initializing all transformer layers
costs nothing, which suggests that only the pre-trained token embeddings transfer.

Leakage audit (Table 5): CFM's training set overlaps 48/124 CASMI queries by InChIKey. This affects the CFM
row only.

## Limitations and caveats

- Trained on NIST. With 1-Da bins, formulas cannot be resolved (the authors concede this, Sec. 3). There are
  no peak or fragment annotations. Orbitrap positive mode only.
- No stereo features, so stereoisomers get identical predictions by construction.
- The authors note that better spectrum prediction "will often, but not always" improve identification. The
  FP model wins Top-1 despite worse cosine (Sec. 2.5). CASMI has only 124 queries, and many are similar to
  library compounds (Sec. 2.5).
- CASMI candidates come from a mass window. Many are not isomers of the truth, so these numbers overstate
  performance on a same-formula isomer problem.

## Relevance to CASMI

- Architecture: our forward-v2 encoder is already a graph transformer (6x256, 8 heads). MassFormer's specific
  extras are Graphormer shortest-path and edge-path attention biases plus PCQM4Mv2 pre-training. Their own
  ablation says the gain from pre-training is mostly the token embeddings and training stability at 12
  layers, not transferable chemistry. With our ~270k training molecules (vs their 22k compounds), the
  pre-training argument is weaker for us.
- Output: a 1-Da binned cosine model is strictly coarser than our formula-resolved ion vocabulary with
  Gaussian ppm mass error. Our ablations show that same-formula rivals share about 70-76% of explained mass
  at the formula level, and binning would merge even more. Nothing here suggests switching.
- Evidence that transfers: (i) FP beats graph models at Top-1 despite worse cosine, the same pattern as ESP
  (MLP-PD best rank@1). This again points to spectral fidelity and top-rank discrimination diverging. It
  supports a cheap fingerprint-based score as a complementary ranker feature, and selecting forward models on
  ranking metrics rather than cosine or likelihood. (ii) Their pCASMI design (scaffold-unique outliers,
  0.5-ppm PubChem candidates, normalized-rank metrics) is a reasonable template for an external sanity
  benchmark. We would have to build it from permitted libraries, not NIST.
- Not useful as a baseline number for us: NIST-trained, mass-window candidates, MRR not reported.

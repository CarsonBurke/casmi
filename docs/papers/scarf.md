# SCARF: Prefix-Tree Decoding for Predicting Mass Spectra from Molecules

| | |
|---|---|
| Authors, venue, year | Samuel Goldman, John Bradshaw, Jiayi Xin, Connor W. Coley. NeurIPS 2023; arXiv 2303.06470v3 |
| Links | arXiv https://arxiv.org/abs/2303.06470 ; code https://github.com/samgoldman97/ms-pred |
| Full text | [full/scarf.md](full/scarf.md) |
| Task | forward prediction (molecule → MS/MS), evaluated by spectrum similarity and candidate retrieval |
| Input → output | molecular graph + adduct (no collision energy; CEs pooled) → set of product formulae (subformulae of the precursor) with intensities |

## Claim in one paragraph

SCARF (Subformulae Classification for Autoregressively Reconstructing Fragmentations) predicts a spectrum as
a set of molecular formulae rather than fragments or bins. The prediction has two stages. SCARF-Thread
decodes the set of product formulae as a prefix tree, one element per tree level, with multi-label
classification of the allowed counts at each node; this avoids the combinatorial subformula space and any
fixed vocabulary. SCARF-Weave, a Set Transformer, then assigns intensities to the decoded formulae. On NIST20
it is the most accurate model tested (cosine 0.726; Table 2) and the best at retrieval (top-1 0.187 among 50
same-formula PubChem candidates; Table A1). Every predicted peak is a valid subformula, and SCARF needs 21.1 s per 100
molecules on one CPU vs 1114.7 s for CFM-ID (Table 2). On the natural-product library NPLIB1 it is weaker than the fixed-vocabulary formula
baseline on cosine (0.536 vs 0.568). It is also among the worst learned models at retrieval (top-1 0.135;
Table A2), and the authors note that cosine and retrieval are uncorrelated there.

## Method

Preprocessing (Sec. 4.1, A.2): positive mode HCD (NIST20 Orbitrap) spectra. All collision energies for a
compound-adduct pair are pooled into one spectrum. Intensities are square-rooted and max-normalized, peaks
under 0.003 are dropped, and the top 50 peaks are kept. Peaks are shifted by the adduct mass, so formulae are
neutral. Adducts are [M+H]+, [M+Na]+, [M+K]+, [M-H2O+H]+, [M+NH3+H]+ and [M-2H2O+H]+. No adduct switching is
modelled (A.2.1).

Formula labels (Sec. 4.1, A.2.1): MAGMa fragments each training molecule by atom removal to depth 3. Each peak
is assigned the nearest formula from that bank within 20 ppm. Labels are therefore contiguous heavy-atom
subsets, one formula per peak. The authors concede this under-represents rearrangements.

SCARF-Thread (Sec. 3.1, Eq. 2-3, A.5.4): the formulae of a spectrum form a prefix tree over a fixed element
order. At a node with prefix f'_{<j}, the context is
  c' = [gnn(M), counts(f'_{<j}), counts(F − f'_{<j}), onehot(j)]
gnn is a gated graph NN (4 layers, hidden 512; Table A10). counts is a sine-only Fourier-feature count encoder
with a learned token for "not yet decoded" (A.5.3). The probability that element j has count a is
  p(f'_j = a) = alpha_a * sigmoid(MLP_F(c'))_a + (1 − alpha_a) * sigmoid(MLP_D(c'))_{F_j − a}
This mixes a "forward" head (count present) and a "difference" head (count lost from the precursor), with a
learned gate alpha. (Code, 2026-11-19: the gate is a network output per context and count,
`scarf_pred/scarf_model.py:466-474`, not one parameter per count.) The idea follows NEIMS's mass-difference output. Counts above the precursor's count are
masked, with max count N = 160. Training is binary cross-entropy at every non-leaf node with teacher forcing;
levels are expanded in parallel. At inference the tree is grown level by level and the top 300 formulae by
probability are kept. A fixed top-300 worked better than a likelihood threshold (Sec. 3.3).

SCARF-Weave (Sec. 3.2, A.5.5): each formula is embedded as [gnn(M), counts(f), counts(F − f)], passed through
an MLP and 2 Transformer layers with 8 heads (Set Transformer), giving one intensity per formula. Weave is
trained on Thread's outputs so its train and test input distributions match (Sec. 3.3). The loss is the
negative cosine similarity on a binned spectrum: 15,000 bins of 0.1 Da from 0 to 1,500, max-pooled per bin
(Eq. A.1). There is no explicit hydrogen-shift or isotope output; formula labels carry H counts directly.

Hyperparameters were tuned with RayTune/Optuna/ASHA, 50 trials on a 10,000-spectrum NIST20 subset, for SCARF
and baselines alike (A.5.6). Training takes about 1.5 h (Thread) and 2.5 h (Weave) on one A5000 (A.5.1).
Evaluation caps predictions at 100 peaks per molecule (Sec. 4.2).

## Data

- NIST20 (commercial; FORBIDDEN for us): 35,129 spectra, 24,403 structures, 12,975 formulae (Sec. 4.1).
- NPLIB1 (GNPS subset prepared for CANOPUS): 10,709 spectra, 8,553 structures, 5,433 formulae (Sec. 4.1).
  It is enriched for steroids, coumarins and alkaloids (A.2.2). GNPS is permitted for us, but NPLIB1's
  provenance details are not given here.
- Split: structure-disjoint 90%/10% train/test, with 10% of train held out for validation. This is
  random-over-structures; no scaffold split in this paper. All results are on a single split, with
  re-trainable models averaged over 3 seeds.
- Retrieval candidates (Sec. 4.3): for each test molecule, the 49 PubChem isomers (same precursor formula)
  most similar by Morgan-fingerprint Tanimoto, i.e. 50 candidates including the truth. They are ranked by
  cosine between predicted and observed spectra. Formula is effectively known. Table A3 repeats this on a
  500-molecule NIST20 test subset with all PubChem isomers ("None" limit). That is more than 1,000,000
  candidates for the 500 queries, "approx. thousands each" (A.4).
- Test-set size by MW stratum for NIST20 retrieval (Table A8): 624 / 1358 / 900 / 387 / 129 / 56 / 89
  compounds in 0-200 / 200-300 / … / 700-2000 Da.

## Results

Formula coverage by SCARF-Thread: fraction of MAGMa-labelled true formulae (22.29 peaks on average in NIST20)
contained in the top-k decoded formulae. Single test split, 3 seeds (Table 1; ± SEM in Tables A4-A5):

| Coverage @ | NIST20 10 | 30 | 300 | 1000 | NPLIB1 10 | 30 | 300 | 1000 |
|---|---|---|---|---|---|---|---|---|
| Random | 0.009 | 0.026 | 0.232 | 0.532 | 0.004 | 0.014 | 0.126 | 0.336 |
| Frequency | 0.173 | 0.275 | 0.659 | 0.830 | 0.090 | 0.151 | 0.466 | 0.688 |
| CFM-ID | 0.197 | 0.282 | – | – | 0.170 | 0.267 | – | – |
| Autoregressive (LSTM) | 0.204 | 0.262 | 0.309 | 0.317 | 0.072 | 0.082 | 0.095 | 0.099 |
| SCARF-Thread-D (difference only) | 0.248 | 0.425 | 0.839 | 0.941 | 0.158 | 0.284 | 0.681 | 0.856 |
| SCARF-Thread-F (forward only) | 0.249 | 0.476 | 0.855 | 0.943 | 0.155 | 0.306 | 0.708 | 0.859 |
| SCARF-Thread | 0.308 | 0.552 | 0.907 | 0.968 | 0.164 | 0.309 | 0.724 | 0.879 |

Spectrum prediction at 0.1 Da bins, max 100 predicted peaks (Table 2; ± SEM in Table A6). Time is seconds to
load the model and predict 100 molecules on one CPU:

| Model | NIST20 cos | NIST20 coverage | NIST20 valid | NPLIB1 cos | NPLIB1 coverage | NPLIB1 valid | Time (s) |
|---|---|---|---|---|---|---|---|
| CFM-ID | 0.412 | 0.278 | 1.000 | 0.377 | 0.235 | 1.000 | 1114.7 |
| 3DMolMS | 0.510 | 0.734 | 0.945 | 0.394 | 0.507 | 0.919 | 3.5 |
| FixedVocab | 0.704 | 0.788 | 0.997 | 0.568 | 0.563 | 0.998 | 5.5 |
| NEIMS (FFN) | 0.617 | 0.746 | 0.948 | 0.491 | 0.524 | 0.949 | 3.9 |
| NEIMS (GNN) | 0.694 | 0.780 | 0.947 | 0.521 | 0.547 | 0.943 | 4.9 |
| SCARF | 0.726 | 0.807 | 1.000 | 0.536 | 0.552 | 1.000 | 21.1 |

With the precursor peak masked (Table A7), the NIST20 cosine is 0.663 for SCARF vs 0.637 FixedVocab and
0.620 NEIMS (GNN). The NPLIB1 masked cosine is 0.466 for SCARF vs 0.505 FixedVocab.

Retrieval top-k among 50 same-formula PubChem candidates (49 most Tanimoto-similar decoys + truth),
structure-disjoint split, mean ± SEM over 3 seeds (Table A1 NIST20, Table A2 NPLIB1):

| Model | NIST20 top-1 | NIST20 top-5 | NIST20 top-10 | NPLIB1 top-1 | NPLIB1 top-5 | NPLIB1 top-10 |
|---|---|---|---|---|---|---|
| Random | 0.026 ± 0.000 | 0.120 ± 0.000 | 0.233 ± 0.002 | 0.033 ± 0.001 | 0.141 ± 0.006 | 0.258 ± 0.006 |
| 3DMolMS | 0.055 ± 0.002 | 0.225 ± 0.004 | 0.394 ± 0.004 | 0.087 ± 0.001 | 0.317 ± 0.006 | 0.488 ± 0.005 |
| FixedVocab | 0.172 ± 0.002 | 0.522 ± 0.006 | 0.688 ± 0.003 | 0.193 ± 0.003 | 0.492 ± 0.001 | 0.635 ± 0.006 |
| NEIMS (FFN) | 0.105 ± 0.002 | 0.440 ± 0.007 | 0.607 ± 0.002 | 0.195 ± 0.003 | 0.488 ± 0.002 | 0.624 ± 0.010 |
| NEIMS (GNN) | 0.175 ± 0.003 | 0.515 ± 0.003 | 0.687 ± 0.003 | 0.174 ± 0.007 | 0.471 ± 0.002 | 0.640 ± 0.005 |
| SCARF | 0.187 ± 0.004 | 0.541 ± 0.005 | 0.708 ± 0.005 | 0.135 ± 0.007 | 0.444 ± 0.002 | 0.630 ± 0.008 |

The main text (Sec. 4.3) quotes SCARF's NIST20 top-1 / top-5 as 18.7% / 54.1%, against the best other top-1
of 17.5% (NEIMS (GNN)) and best other top-5 of 52.2% (FixedVocab).

Capped vs uncapped PubChem candidates, NIST20, 500-molecule test subset (Table A3):

| Model | 50-cap top-1 | 50-cap top-2 | 50-cap top-3 | all-isomers top-1 | all-isomers top-2 | all-isomers top-3 |
|---|---|---|---|---|---|---|
| FixedVocab | 0.168 ± 0.003 | 0.308 ± 0.003 | 0.410 ± 0.005 | 0.145 ± 0.004 | 0.258 ± 0.004 | 0.323 ± 0.001 |
| NEIMS (FFN) | 0.102 ± 0.002 | 0.237 ± 0.003 | 0.315 ± 0.004 | 0.087 ± 0.003 | 0.183 ± 0.008 | 0.236 ± 0.007 |
| NEIMS (GNN) | 0.169 ± 0.003 | 0.300 ± 0.004 | 0.402 ± 0.005 | 0.138 ± 0.004 | 0.239 ± 0.005 | 0.312 ± 0.008 |
| SCARF | 0.204 ± 0.009 | 0.326 ± 0.005 | 0.432 ± 0.009 | 0.167 ± 0.003 | 0.258 ± 0.001 | 0.336 ± 0.003 |

Removing the cap costs only about 3-4 pts top-1. Most of the difficulty is already in the 49 nearest isomers.

## Limitations and caveats

- Conceded by the authors: dependence on data (NIST20 vs NPLIB1) and on the quality of formula labels;
  rearrangements and adduct switching are not labelled; no CE or instrument conditioning; retrieval accuracy
  does not track cosine, and they suggest training on a ranking loss or a learned spectral distance
  (Sec. 6, A.6 item 5).
- Single split, with errors across seeds only. Baselines were re-implemented by the same authors.
  FixedVocab is their GRAFF-MS variant, and an earlier version of the paper under-reported it (A.3.5).
- Formula-level output is invariant to which substructure explains a peak. Isomers with identical subformula
  sets can differ only through Weave's intensities, which see the molecule via one pooled GNN embedding. The
  NPLIB1 retrieval result (0.135, below NEIMS FFN at 0.195) is consistent with this weakness on complex
  natural products.
- Retrieval is reported on 50-candidate near-neighbour sets. The all-isomer check covers only 500 NIST20
  molecules.
- Algorithm A.1's body is missing from the converted full text. The main text and A.5.4 describe it
  adequately.

## Relevance to CASMI

How it maps: SCARF is the pure formula-level end of the design space. Our forward-v2 also emits formula-level
ion logits, but they come from enumerated fragments: fragment, complement, cut and global states are pooled
and combined by log-sum-exp per formula. Structure-specific evidence therefore enters the per-formula
intensity, which SCARF only gets through a global embedding.

What their evidence predicts for us:
- SCARF's NPLIB1 retrieval failure (top-1 0.135 vs ICEBERG's 0.290 on the same 50-isomer protocol;
  [iceberg.md](iceberg.md) SI Table 5) agrees with our own finding that same-formula isomers share most
  formula-level support (70-76% of weighted mass). Discrimination must come from structure-conditioned
  intensities on shared formulae. Dropping our fragment grounding in favour of a SCARF-style decoder would
  likely hurt exactly where we are weakest.
- Their coverage numbers bound what a learned formula generator reaches: 0.724 on NPLIB1 and 0.907 on NIST20
  at 300 formulae. Our enumeration does not need a generator for support. Their labels come from MAGMa depth 3
  (atom removal), so "coverage" means coverage of MAGMa-explainable peaks, not of all peaks.
- Table A3 shows that near-neighbour isomers already carry most of the retrieval difficulty, which matches our
  setting, where the top competitors are near-isomers.

What we could adopt: little architecture. The forward-plus-difference output parameterization (a count head
plus a neutral-loss head with a learned gate) is the one idea with ablation support: coverage@30 on NIST20 is
0.552 combined vs 0.476 forward-only and 0.425 difference-only (Table 1). We already have complement (neutral
loss) states in pooling, so the analogue is likely present. No concrete experiment is recommended beyond
checking that the complement state actually feeds the ion head. The authors' own closing suggestion, to train
on a ranking-based loss for retrieval, is the line ICEBERG 2025 pursued ([iceberg2.md](iceberg2.md)). That is
the actionable lead, not SCARF itself.

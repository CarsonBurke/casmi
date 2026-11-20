# ICEBERG: Generating Molecular Fragmentation Graphs with Autoregressive Neural Networks

| | |
|---|---|
| Authors, venue, year | Samuel Goldman, Janet Li, Connor W. Coley (MIT / Harvard). arXiv 2304.13136v2 (2023); published in Anal. Chem. 2024 (author manuscript PMC12573212). This summary is based on arXiv v2. |
| Links | arXiv https://arxiv.org/abs/2304.13136 ; code + weights https://github.com/samgoldman97/ms-pred (later moved to coleygroup/ms-pred) |
| Full text | [full/iceberg.md](full/iceberg.md) |
| Task | forward prediction (molecule → MS/MS), evaluated by spectrum similarity and candidate retrieval |
| Input → output | molecular graph + adduct (no collision energy in this version) → set of fragment substructures with intensities at hydrogen-shifted masses (binned at 0.1 Da for evaluation) |

## Claim in one paragraph

ICEBERG is a two-stage, fragment-grounded forward model. "Generate" is a GNN that autoregressively decides
which atom to remove from the molecule (and then from each resulting fragment), building a fragmentation
DAG of up to 3 steps; it is trained to reproduce MAGMa-derived DAGs. "Score" is a Set Transformer that takes
the top 100 generated fragments and predicts an intensity for each fragment at up to 13 hydrogen-shifted
masses (0, ±1H … ±6H, capped by the number of broken bonds), trained with a binned cosine loss. Headline: on
the natural-product library NPLIB1 the cosine similarity is 0.627 vs 0.568 for MassFormer/FixedVocab
(Sec. 3.2, Table 3), and top-1 retrieval among 50 same-formula PubChem isomers is 0.290 vs 0.198 for the
next best (MassFormer) (Table 5). On NIST20 the cosine gain over SCARF is negligible on a random split
(0.727 vs 0.726) but larger on a scaffold split (0.699 vs 0.669) (Table 1). The authors' framing: grounding
in substructures helps most for complex natural products and for telling isomers apart.

## Method

Preprocessing (Sec. 2.1): all collision energies of a compound/adduct are merged into one spectrum; peaks
within 1e-4 m/z are merged; intensities are max-normalized and square-rooted; top 50 peaks with intensity
above 0.003 are kept; every peak is shifted by the adduct mass (so [M+H]+ peaks become neutral masses). No
adduct switching is modelled; hydrogen shifts are said to partly absorb wrongly annotated cases such as
[M+H]+ → [M]+.

Training labels (Sec. 2.2, Sec. 3.1): a re-implementation of MAGMa removes atoms iteratively (depth 3),
keeps fragments with >2 heavy atoms, and deduplicates fragments by a Weisfeiler-Lehman hash over heavy
atoms and bonds that deliberately ignores hydrogen count. Each fragment can explain peaks at its mass
shifted by up to (number of broken bonds) hydrogens. Peaks are matched to fragments within 20 ppm, MAGMa
score as tie-breaker; paths back to the root are kept; a greedy "cover the most peak-explaining nodes"
heuristic prunes parents; neutral-loss sibling fragments are added as stop signals. The authors concede
some annotations will be wrong.

ICEBERG Generate (Sec. 2.3, Eq. 1-2): for fragment S_i of molecule M with context C (adduct), per-atom
breakage probability
  p(F[S_i,j]) = sigmoid(MLP([GNN(M), GNN(M) - GNN(S_i), GNN(S_i)_j, onehot(b), Enc(f_i), Enc(f_0 - f_i)]))
where GNN is a gated GNN (6 layers, hidden 512, mean pooling; SI Table 9), b = number of broken bonds,
Enc = Fourier features of formula counts. Removing atom j can produce several disconnected child
fragments. Loss: binary cross-entropy over atoms of every fragment in the labelled DAG. Atom-level (MAGMa
convention) rather than bond-level (CFM-ID) breaks guarantee every event changes heavy-atom composition;
skeletal rearrangements and recombinations cannot be represented (Sec. 3.1).

Inference / DAG decoding (Sec. 2.3, Eq. 3; Sec. 3.1): fragment probability is the product of step
probabilities along its highest-likelihood path; a beam keeps the top 100 fragments at each depth; among
isomeric fragments only the highest-scoring is kept; the final 100 most likely fragments go to Score.
(Code at e2fc3a9, ICEBERG 2.1, differs: the beam is a global top-100 across depths with first-found
deduplication; there is no > 2-heavy-atom filter in `magma/fragmentation.py`; and the MAGMa fragment hash is one
WL iteration over element labels only, because of a `cur_hash`/`cur_hashes` typo (line 329), so distinct
fragments can collide. See [ms-pred-code-2026-11](ms-pred-code-2026-11.md) 1.1 and 1.5.)

ICEBERG Score (Eq. 4-7, 9): each fragment gets h_i = MLP([GNN(M), GNN(M) - GNN(S_i), GNN(S_i), onehot(b),
Enc(f_i), Enc(f_0 - f_i)]); a Transformer over all fragments (3 layers; SI Table 9) outputs, per fragment and
hydrogen shift delta, an unnormalized intensity y_hat(i, delta) and an attention logit. The attention is
softmaxed over all (fragment, shift) predictions that fall in the same 0.1 Da bin, and the bin intensity is
  y_hat(m) = sigmoid( sum over (i, delta) in bin m of alpha(i, delta) * y_hat(i, delta) ).
Up to 13 outputs per fragment ({0, ±1H, …, ±6H}), restricted per fragment to the number of broken bonds
(Sec. 3.1). The ±H outputs are also meant to absorb M+1 isotopes. Loss: cosine similarity to the binned
(0.1 Da, 0-1,500 Da) experimental spectrum. Note: Sec. 3.1 describes aggregation as "summing the
intensities of perturbed fragments with the same m/z", while Eq. 7 is an attention-weighted sum; Eq. 7 is the
more specific description.

Conditioning: adduct only (one-hot as atom feature). Collision energy and instrument are explicitly
excluded "as extensions for future work" (Sec. 2.4). Each module trains in under 3 hours on one RTX A5000
(Sec. 2.3).

## Data

- NIST20 (commercial; FORBIDDEN for us): 35,129 spectra, 24,403 structures, positive mode (Sec. 3.2;
  SI Table 6).
- NPLIB1 (GNPS subset used to train CANOPUS; previously called "CANOPUS"): 10,709 spectra, 8,553
  structures in Sec. 3.2 but 8,533 in SI Table 6 (internal inconsistency). GNPS itself is permitted for us;
  whether NPLIB1 contains NIST-derived spectra is not stated.
- Splits: "structurally disjoint 90%/10% train-test", 10% of train for validation (Sec. 3.2). Sec. 3.5 /
  Table 1 later calls this the "random split" (random over structures, i.e. no structure overlap but similar
  scaffolds can cross); a Murcko scaffold split (smaller clusters to test) is used only for the NIST20
  cosine comparison in Table 1/Table 2, run once. All retrieval numbers are on the random (structure-disjoint)
  split.
- Retrieval candidates (Sec. 3.4; Fig. 5 caption): for each test spectrum, up to 49 PubChem decoy isomers
  (same formula) with the highest Tanimoto similarity to the true structure, i.e. up to 50 candidates,
  ranked by cosine between predicted and observed spectrum. This is a hard, near-neighbour candidate set.
- CASMI 2022 (SI S1.1): 303 positive-mode challenge spectra (one >1,500 Da removed), candidates = all
  PubChem isomers of the true formula (formula assumed known): 268 formulae, 478,201 candidates, average
  1,784 per formula. Models trained on NPLIB1.
- Molecule-complexity proxies (Sec. 3.2): mean SA score 3.75 (NPLIB1) vs 3.01 (NIST20); mean MW 413 vs
  317 Da.

## Results

Spectrum prediction, cosine at 0.1 Da bins, mean ± 1.96 SEM over 3 seeds (SI Tables 2-3; Table 1 for the
scaffold split, single run). Time = seconds for 100 NIST20 spectra on one CPU incl. model load.

| Model | NIST20 random cos | NIST20 random coverage | NIST20 scaffold cos | NPLIB1 cos | NPLIB1 coverage | Time (s) |
|---|---|---|---|---|---|---|
| CFM-ID | 0.412 ± 0.000 | 0.278 | 0.411 | 0.377 ± 0.000 | 0.235 | 1114.7 |
| 3DMolMS | 0.510 ± 0.001 | 0.734 | 0.466 | 0.394 ± 0.004 | 0.507 | 3.5 |
| FixedVocab | 0.704 ± 0.001 | 0.788 | 0.658 | 0.568 ± 0.003 | 0.563 | 5.5 |
| NEIMS (FFN) | 0.617 ± 0.001 | 0.746 | 0.546 | 0.491 ± 0.003 | 0.524 | 3.9 |
| NEIMS (GNN) | 0.694 ± 0.001 | 0.780 | 0.643 | 0.521 ± 0.003 | 0.547 | 4.9 |
| MassFormer | 0.721 ± 0.004 | 0.790 | 0.682 | 0.568 ± 0.004 | 0.573 | 7.7 |
| SCARF | 0.726 ± 0.002 | 0.807 | 0.669 | 0.536 ± 0.013 | 0.552 | 21.1 |
| ICEBERG | 0.727 ± 0.002 | 0.754 | 0.699 | 0.627 ± 0.002 | 0.549 | 82.2 |

ICEBERG has the best cosine but not the best coverage (fraction of true peaks explained); the authors
attribute this to rigid fragment grounding missing low-intensity peaks (SI S1).

Retrieval top-k accuracy, up to 50 same-formula PubChem isomers (49 most Tanimoto-similar decoys + truth),
random structure-disjoint split, mean ± 1.96 SEM over 3 seeds (SI Table 4 = NIST20, SI Table 5 = NPLIB1):

| Model | NIST20 top-1 | NIST20 top-5 | NIST20 top-10 | NPLIB1 top-1 | NPLIB1 top-5 | NPLIB1 top-10 |
|---|---|---|---|---|---|---|
| Random | 0.026 ± 0.001 | 0.120 ± 0.001 | 0.233 ± 0.004 | 0.033 ± 0.002 | 0.141 ± 0.012 | 0.258 ± 0.012 |
| 3DMolMS | 0.055 ± 0.003 | 0.225 ± 0.009 | 0.394 ± 0.008 | 0.087 ± 0.003 | 0.317 ± 0.011 | 0.488 ± 0.010 |
| FixedVocab | 0.172 ± 0.004 | 0.522 ± 0.012 | 0.688 ± 0.006 | 0.193 ± 0.007 | 0.492 ± 0.003 | 0.635 ± 0.011 |
| NEIMS (FFN) | 0.105 ± 0.003 | 0.440 ± 0.014 | 0.607 ± 0.005 | 0.195 ± 0.005 | 0.488 ± 0.003 | 0.624 ± 0.020 |
| NEIMS (GNN) | 0.175 ± 0.005 | 0.515 ± 0.005 | 0.687 ± 0.005 | 0.174 ± 0.014 | 0.471 ± 0.003 | 0.640 ± 0.010 |
| MassFormer | 0.191 ± 0.008 | 0.550 ± 0.005 | 0.716 ± 0.003 | 0.198 ± 0.003 | 0.496 ± 0.012 | 0.653 ± 0.005 |
| SCARF | 0.187 ± 0.008 | 0.541 ± 0.009 | 0.708 ± 0.009 | 0.135 ± 0.014 | 0.444 ± 0.004 | 0.630 ± 0.015 |
| ICEBERG | 0.189 ± 0.012 | 0.623 ± 0.004 | 0.770 ± 0.002 | 0.290 ± 0.008 | 0.636 ± 0.004 | 0.764 ± 0.005 |

On NIST20 ICEBERG ties at top-1 and wins at k ≥ 2 (top-2 0.375 vs 0.328 MassFormer); on NPLIB1 it wins
at every k. Retrieval on the scaffold split is not reported.

CASMI 2022, positive mode, NPLIB1-trained models, all PubChem isomers of the true formula (SI Table 1):

| Model | Cosine sim. | Top-1 retrieval | Top-1 Tanimoto |
|---|---|---|---|
| Random | - | 1.3% | 0.196 |
| CFM-ID (actual contest submission, own library) | 0.248 | 8.6%† | - |
| FixedVocab | 0.409 | 7.3% | 0.324 |
| NEIMS (FFN) | 0.361 | 8.6% | 0.333 |
| MassFormer | 0.415 | 7.6% | 0.317 |
| ICEBERG | 0.417 | 12.9% | 0.378 |

† CFM-ID's number is from its CASMI22 submission (different, smaller candidate library, adducts not
assumed), so it is not like-for-like.

Interpretability (Sec. 3.3, Fig. 4): qualitative only; e.g. predicted most intense peak at −1H for a
hydroxyl-loss fragment, read as H2O neutral loss with H rearrangement.

## Limitations and caveats

- Conceded by authors: fragment explanations are not guaranteed physically correct (equal-mass alternatives;
  Score trained on binned cosine); about 1 CPU second per molecule, roughly an order of magnitude slower
  than SCARF (Sec. 4); no skeletal rearrangements (Sec. 3.1); no CE / instrument conditioning; no adduct
  switching (Sec. 2.1, 2.4); lower coverage than SCARF/MassFormer (SI S1); a few predicted peaks fail RDBE
  validity once H shifts are applied (SI S1).
- Training labels come from a greedy MAGMa heuristic, so the generator learns MAGMa's biases (depth ≤ 3,
  atom removal, >2 heavy atoms).
- Retrieval uses at most 50 candidates chosen by Tanimoto to the truth; results on full isomer sets are only
  shown for CASMI22 (n = 303), where absolute accuracy drops to 12.9%.
- Error bars are across training seeds on a single split, not across test resamples.
- The NIST20 top-1 gain is nil (0.189 vs 0.191); the large top-1 gain is on NPLIB1 only, the smaller
  dataset (10% structure-disjoint test split; the exact number of test spectra is not reported).
- All baselines were re-implemented by the same authors (FixedVocab is their GRAFF-MS variant; an earlier
  version under-reported it, SI S3), so baseline tuning effort is a possible confounder.
- NPLIB1 structure count inconsistent (8,553 vs 8,533).
- Speed claims disagree internally: Sec. 4 says "nearly an order of magnitude" slower than SCARF, but SI
  Table 2 gives 82.2 s vs 21.1 s per 100 molecules (both include model loading).

## Relevance to CASMI

What they do that we do not:
- Learned fragment support. ICEBERG generates ~100 fragments with a learned breakage policy; we enumerate
  all connected subsets from ≤3 boundary bond cuts (cap 8192) and let the network weight them. Ours has
  strictly more reach for ring-opening and multi-cut fragments; theirs has a learned prior over which
  fragments exist. Our own evidence (ABLATIONS.md) says reach is not the discriminator between same-formula
  isomers (70-76% of weighted mass on identical ion formulas), so a learned generator is unlikely to help us
  by itself; it could only matter as a speed device.
- Hydrogen shifts. ICEBERG allows ±1H per broken bond up to ±6H, with a per-(fragment, shift) attention that
  competes within a 0.1 Da bin. We use a fixed −3..+3 H × 0..2 water × carrier vocabulary. Our own test of
  more H shifts lowered the truth-vs-isomer reach ratio, so the bond-count cap is the interesting part, not
  the range: tying allowed shifts to the number of cut bonds makes H-shift peaks structure-specific. That
  could matter for our "rival-only minor H-shift peaks" loss bucket (10% of losses).
- Objective: binned cosine, not likelihood. ICEBERG2 later shows switching cosine to entropy loss was the
  largest single gain (see [iceberg2.md](iceberg2.md)).
- Candidate protocol. Their retrieval set (≤50 PubChem isomers most Tanimoto-similar to the truth) is the
  closest public analogue to our same-formula, near-neighbour shortlist. The NPLIB1 result (0.290 top-1 vs
  0.135 for formula-level SCARF and 0.198 for MassFormer) is their evidence that substructure grounding
  matters for natural-product isomers. Our forward model is already substructure-grounded (fragment, complement
  and cut states pooled per formula), so this is support for the design we have, not a new lever.
- Speed: 82.2 s per 100 molecules on one CPU (SI Table 2). Not directly comparable with our T4 GPU scoring
  of a top-500 shortlist.

What it predicts for us (extrapolation): their decoys are database isomers, not generated edits; nothing
here tests generated near-isomers, which are our hardest competitors (forward top-1 0.195 on generated-only
shortlists). Database-isomer retrieval gains may not transfer.

Concrete, testable recommendation: low priority to adopt ICEBERG v1 itself. Two cheap checks:
1. H-shift cap ablation: mask item slots whose |H shift| exceeds the number of cut bonds of the
   contributing fragment (our cut count is known at enumeration). Measure the truth-vs-rival gap on the
   "rival-only H-shift" loss bucket and forward top-1 on the same-formula shortlist. Prediction: small
   positive or neutral; abandon if neutral.
2. If a data-safe ICEBERG checkpoint (e.g. MassSpecGym v1.5 retrain, see
   [full/massspecgym-wild.md](full/massspecgym-wild.md), Table 3: 36.18% Hit@1 on the full MassSpecGym test with
   imputed CEs, formula-known candidates) has NIST-free provenance, its entropy similarity could be one extra
   LambdaRank feature. Verify the training-data provenance first; the original release is NIST20-trained and
   therefore unusable for us.

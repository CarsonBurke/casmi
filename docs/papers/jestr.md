# JESTR: Joint Embedding Space Technique for Ranking Candidate Molecules for the Annotation of Untargeted Metabolomics Data

| | |
|---|---|
| Authors, venue, year | Apurva Kalia, Yan Zhou Chen, Dilip Krishnan, Soha Hassoun (Tufts, Hassoun lab). Bioinformatics 41(7), btaf354, 2025; arXiv 2411.14464 (v1 Nov 2024, v3 Jun 2025) |
| Links | [arXiv](https://arxiv.org/abs/2411.14464) / [DOI 10.1093/bioinformatics/btaf354](https://doi.org/10.1093/bioinformatics/btaf354) ([PMC12233093](https://pmc.ncbi.nlm.nih.gov/articles/PMC12233093/)) / [code](https://github.com/HassounLab/JESTR1/) |
| Full text | [full/jestr.md](full/jestr.md) |
| Task | inverse retrieval |
| Input → output | MS/MS spectrum (binned) + candidate set (same formula from PubChem, or MassSpecGym's ≤256 mass/formula candidates) → candidates ranked by cosine similarity |

## Claim in one paragraph

JESTR treats a molecule and its spectra as two views of the same object. It trains a GCN molecule encoder
and an MLP encoder on 1-Da binned spectra with a CLIP/CMC-style InfoNCE loss on temperature-scaled cosine
similarity, then ranks candidates by cosine to the spectrum embedding. It adds no learned reranker and no
fingerprint or spectrum reconstruction. For the last 3 % of epochs it adds a "regularization" term that
lowers the cosine between each training spectrum and the same-formula PubChem isomers most
Tanimoto-similar to its target. On InChIKey-disjoint splits (NPLIB1, NIST2020, MoNA) it beats MIST and ESP
at rank@5 and rank@20 by large margins. On NPLIB1 and NIST2020 it also wins rank@1; on MoNA, MIST wins
rank@1 (Table 2). On the MCES-split MassSpecGym benchmark the gains shrink to about a point at rank@1
(formula candidates: 11.85 vs ESP 11.05, MIST 9.57), and the hard-negative regularization gives no
consistent benefit there.

## Method

- **Molecule encoder** (Section 2.1): multi-layer GCN (Kipf & Welling), then max-pool, then a 2-layer MLP. Node
  features: atom type, atomic mass, valence, ring membership, formal charge, radical electrons, chirality,
  degree, H count, aromaticity. Edge features: bond type, ring, conjugation, one-hot stereo. Eq. 1:
  z_mol = MLP x2(MAXPOOL(GCN(c))).
- **Spectrum encoder** (Section 2.1): peaks above 1000 m/z are dropped. Intensities are normalized to max 999 and
  summed into 1000 bins of 1 Da each. The vector is transformed by log10(.)/3 and passed through a 3-layer
  MLP (Eqs. 2–3). There is no precursor, adduct, formula, neutral-loss or peak-formula input.
- **Contrastive loss** (Section 2.2, Eqs. 4–5): h(z_spec, z_mol) = exp(cos(z_spec, z_mol)/tau). Each spectrum gets
  InfoNCE over the k molecules in the batch. Batch k = 32, tau = 0.05 (Supplementary S1).
- **Candidate regularization** (Section 2.3, Eqs. 6–7): candidates are same-formula PubChem molecules, sorted by
  Tanimoto (ECFP) to the target. Per spectrum, the next k_aug = 32 most-similar candidates are taken
  sequentially across epochs. The loss is L_reg = mean over spectra and candidates of cos(z_spec, z_cand),
  minimized directly with no softmax and no margin. L_total = alpha L_contrastive + beta L_reg, with
  (alpha, beta) = (1, 0) for the first 97 % of epochs and (0.9, 0.1) for the last 3 %. The grid search tried
  weights {0.1, 0.3, 0.5} and regularized-epoch shares {3, 10, 20} % (Table S1). For NPLIB1, 15.86 M
  candidates were retrieved and about 7 M were used in the regularization phase (Section 3.6).
- **Training** (Table S1, Section S1): Adam, lr 5e-4, batch 32, up to 1000 contrastive epochs, early stopping 80.
  NPLIB1 took 6 h for 800 epochs and 1.5 h for inference (Table S2).
- **Inference**: cosine between the query embedding and each candidate embedding. Rank@k is the share of
  targets ranked k or better.
- **Loss and similarity ablation** (Table 3, NPLIB1): with JESTR's architecture, CMSSP-style CE plus
  dot-product gives rank@1 of 3.20. Switching ranking to cosine gives 10.84, and InfoNCE plus cosine gives
  45.76. The authors credit cosine normalization and temperature-scaled InfoNCE.

## Data

Table 1:

| Dataset | Train spectra / molecules | Test spectra / molecules | Test candidates max / avg | Split |
|---|---|---|---|---|
| NPLIB1 (CANOPUS set as assembled by MIST; [M+H]+ only) | 7,211 / 6,417 | 819 / 714 | 25,929 / 2,274 (PubChem same formula) | MIST's InChIKey-disjoint split |
| NIST2020 (commercial) | 262,408 / 19,800 | 29,107 / 2,201 | 42,376 / 1,322 | molecule-disjoint |
| MoNA (experimental only) | 32,216 / 6,090 | 3,536 / 677 | 32,364 / 2,494 | molecule-disjoint |
| MassSpecGym ([M+H]+ and [M+Na]+) | 194,119 / 28,840 | 17,556 / 3,170 | 256 / 185 (benchmark candidates) | MCES > 10 (benchmark) |

- **Forbidden data.** NIST2020 is used as a full train/test dataset. NPLIB1 is built partly from NIST2020,
  GNPS and MoNA spectra (Section 3.1). Only the MassSpecGym results are NIST-free; MassSpecGym is drawn from
  MoNA, MassBank, GNPS and in-house MSnLib data. The regularization candidates come from PubChem, which we
  are allowed to use.
- The regularization candidate sets average 1,390–2,322 molecules per training target (Table 1).

## Results

**Table 2.** Rank@k in %. "Candidates by formula" is MassSpecGym's bonus formula track; "by mass" is the
main track (≤256 candidates). NR means no regularization.

| Dataset | Rank | ESP | MIST | CMSSP (retrained) | CMSSP (pretrained) | JESTR | JESTR_NR |
|---|---|---|---|---|---|---|---|
| NPLIB1 | @1 | 23.69 | 27.96 | 13.92 | 54.09 | 45.76 | 41.06 |
| NPLIB1 | @5 | 44.69 | 62.39 | 32.97 | 67.40 | 81.53 | 81.12 |
| NPLIB1 | @20 | 60.20 | 82.05 | 49.08 | 74.48 | 95.77 | 96.13 |
| NIST2020 | @1 | 20.47 | 20.95 | 1.90 | 2.45 | 38.62 | 36.38 |
| NIST2020 | @5 | 30.12 | 57.36 | 3.95 | 4.01 | 59.64 | 56.45 |
| NIST2020 | @20 | 48.76 | 78.83 | 5.34 | 4.86 | 81.03 | 77.94 |
| MoNA | @1 | 19.37 | 32.30 | 3.44 | 7.64 | 26.56 | 19.38 |
| MoNA | @5 | 38.37 | 54.93 | 7.13 | 11.49 | 64.21 | 52.82 |
| MoNA | @20 | 53.04 | 75.28 | 10.03 | 12.82 | 91.16 | 83.88 |
| MassSpecGym, by mass | @1 | 10.71 | 14.64 | 2.60 | 3.85 | 15.13 | 15.62 |
| MassSpecGym, by mass | @5 | 24.84 | 34.87 | 5.50 | 5.44 | 36.75 | 37.47 |
| MassSpecGym, by mass | @20 | 42.66 | 59.15 | 8.70 | 7.71 | 60.32 | 60.55 |
| MassSpecGym, by formula | @1 | 11.05 | 9.57 | 2.30 | 3.61 | 11.85 | 11.82 |
| MassSpecGym, by formula | @5 | 27.42 | 22.11 | 5.10 | 5.66 | 32.95 | 33.48 |
| MassSpecGym, by formula | @20 | 52.20 | 41.10 | 8.70 | 8.53 | 61.46 | 61.46 |

- The pretrained CMSSP beating JESTR at NPLIB1 rank@1 (54.09) is attributed to likely train/test overlap (Section 3.4).
- **Regularization ablation** (Section 3.6). Rank@1 improves by 11.4 % (NPLIB1), 6.0 % (NIST2020) and 37.1 % (MoNA),
  all relative. On NPLIB1, targets at rank 1 rise from 301 to 375. On MassSpecGym it "did not consistently boost
  model performance". By mass it is slightly worse at every k; by formula, rank@5 drops from 33.48 to 32.95.
- **SIRIUS** (6.1.0 GUI, custom database of all test candidates, formula track; Section 3.3). SIRIUS assigned
  structures to 7,766 of 17,556 test spectra, with 19.04 % rank@1 over all spectra against JESTR's 11.85. On the
  12,314 spectra whose molecules are not in SIRIUS training: SIRIUS 10.41 % vs JESTR 13.65 %.
- **CFM-ID 4.0** (three merged collision-energy spectra per molecule, formula track). Over 3,170 merged spectra:
  CFM-ID 1.96 % rank@1. JESTR scores 14.10 % using the best rank of the chosen spectra and 6.56 % using the
  median rank. Excluding CFM-ID training molecules (3,004): 2.00 % vs 14.61 % (best) and 6.76 % (median).
- **Internal inconsistency.** The text says JESTR "achieves 15.62 % rank@1 using candidates by mass", but in
  Table 2 15.62 is the JESTR_NR number; the regularized JESTR has 15.13. The MassSpecGym leaderboard CSV lists
  JESTR at 15.13 / 36.75 / 60.32 (mass) and 11.85 / 32.95 / 61.46 (formula).

**Follow-up from the same lab: MVP** (Zhou Chen & Hassoun, "Learning from All Views: A Multiview Contrastive
Framework for Metabolite Annotation", bioRxiv 10.1101/2025.11.12.688047,
[PMC12642559](https://pmc.ncbi.nlm.nih.gov/articles/PMC12642559/), code HassounLab/MVP). I read it from the PMC
HTML; it has no full-text conversion here. MVP uses the JESTR GCN plus a Morgan fingerprint MLP. Spectra are
encoded as up to 60 peaks annotated with MIST subformulae from the ground-truth formula (±20 ppm), fed to a
2-head transformer. A "consensus spectrum" view merges all spectra of the same molecule. Training uses pairwise
InfoNCE across all four views, tau 0.05, 1,500 epochs, and no hard-negative regularization. MassSpecGym results
(MVP Table 2, 99.99 % bootstrap CI omitted):

| MVP setting | Track | Rank@1 | Rank@5 | Rank@20 | MCES@1 |
|---|---|---|---|---|---|
| mol-s (single spectrum) | mass | 26.37 | 58.90 | 86.88 | 12.27 |
| mol-cs (consensus of all of a test molecule's spectra) | mass | 35.99 | 67.97 | 91.92 | 9.32 |
| mol-s | formula | 11.10 | 31.14 | 61.99 | 11.61 |
| mol-cs | formula | 13.96 | 36.88 | 68.12 | 10.37 |

Caveats on MVP:

- My inference, not the paper's claim: MVP's mass-track numbers feed ground-truth-formula peak annotations, so by
  the [MassSpecGym-in-the-Wild audit](full/massspecgym-wild.md) (Section 4) they belong on the formula track. That
  audit's random baseline rises from 0.43 to 12.98 % rank@1 on the mass track once ground-truth formula is known.
- The consensus view groups test spectra by their true molecule.
- On the formula track, the single-spectrum MVP (11.10) does not beat JESTR (11.85) at rank@1. MVP's own
  BinnedSpec ablation finds binned spectra better at formula-track rank@1, and peak formulae help mainly against
  candidates of other formulas (Section "Comparative study on spectra representation").
- On the [M+H]+ subset, removing the fingerprint view drops mass-track mol-s rank@1 from 29.73 to 25.56.

Other pointers:

- The MassSpecGym-in-the-Wild audit (arXiv 2606.19624, Table 3) lists JESTR (11.82 / 33.48 / 61.46) and MVP
  (13.96 / 36.88 / 68.12) on the formula track without flagging them, unlike DiffMS, MolForge and the
  canonicalization exploiters.
- Hassoun-lab SpecBridge (arXiv 2601.17204) aligned DreaMS to ChemBERTa and was withdrawn ("problem in the
  preprocessing/evaluation pipeline"). Its numbers should not be used; see [dreams.md](dreams.md).
- ESP (Li et al. 2024, Bioinformatics) is the lab's forward model.

## Limitations and caveats

- Three of the four benchmarks use InChIKey-disjoint splits. The authors concede that on MassSpecGym's MCES split
  the regularization does not help and all margins shrink. NPLIB1 test sets are small (819 spectra).
- **NIST.** NIST2020 is a main dataset and NPLIB1 contains NIST spectra. Only the MassSpecGym rows are relevant
  to a NIST-free pipeline.
- The spectrum encoder is very weak by current standards: 1-Da bins with no mass defect, no precursor and no
  adduct. The large NPLIB1/NIST gains over MIST and ESP may reflect baselines trained with the authors' settings
  ("confirmed with the respective teams") rather than a fundamental advantage. The MassSpecGym MIST number is
  the benchmark's own.
- The regularization claim ("+5.72 % rank@1 on average") is relative. It is mostly driven by MoNA (+37.1 %) and is
  null or negative on the hardest split. There is a single run with no variance.
- The SIRIUS comparison mixes coverage and accuracy: SIRIUS returned no structure for 9,790 of 17,556 spectra.
- CMSSP retrained numbers (about 2 % rank@1) suggest a broken retraining rather than a meaningful baseline.

## Relevance to CASMI

- **Hard negatives.** JESTR's "regularization" is a weak version of what v3_frag already does. v3_frag puts
  15 same-formula decoys into the retrieval CE for the whole run, not the last 3 %, and trains a cross head
  with a 1 + 15 softmax over owner and decoy slots. JESTR's term is an unnormalized cosine push with weight 0.1
  that does not need to rank the target above the candidate. It is the closer analogue of our `hard` option
  (Tanimoto-nearest isomers; `casmi.data.hard`), not of our random decoys.
- **What JESTR predicts for us.** On an MCES split, pushing away the nearest isomers gave nothing. CASMI candidate
  sets often share the truth's scaffold, so hard-decoy gains probably depend on how close our training split is
  to test. Measure on scaffold-held-out validation, not random-split validation. Our own runs agree
  (ABLATIONS.md, "Hard decoys, validation" and the `v3_mined8` table):
  - `v3_hard8`, with 8 of 15 slots holding the Morgan-nearest isomers, traded +0.005 on `val_hard_mrr`
    for −0.015 on random isomers. It was not adopted.
  - Mined embedding-nearest decoys (`v3_mined8`) gained +0.011 at stage 1. The gain vanished after the
    forward rerank (−0.001).

  JESTR-style candidate pushing alone should not be expected to move CASMI MRR.
- **InfoNCE plus cosine with low temperature (0.05).** Table 3's 3 → 46 % rank@1 swing from loss and similarity
  choices shows how sensitive these models are to temperature and normalization. Our inv score is a scaled
  embedding dot product of unit vectors, so it is already a cosine. Temperature is the main knob.
- **Ceiling reference.** On the MassSpecGym formula track, JESTR's 11.85 / 32.95 / 61.46 and MVP's 13.96 /
  36.88 / 68.12 (consensus) are the NIST-free contrastive-retrieval references at ≤256 isomer candidates.
  Neither paper reports MRR. Our training set (2.18 M spectra, 270k molecules) is roughly 10x MassSpecGym's, and our encoders are much
  stronger, so these are floor references rather than targets.
- **Multi-spectrum aggregation.** MVP finds that merging a molecule's spectra into one consensus input beats
  rank-then-aggregate over per-spectrum ranks. On 1,531 test molecules with exactly 3 spectra this holds against
  both average-rank and reciprocal-rank fusion (MVP Figures S5A–B; figure-only, so no numbers). CASMI challenges
  can carry several spectra per compound; our scoring takes mean/max over spectra (`joint_max`). A
  learned or merged multi-spectrum encoding is an untested alternative.
- **Data.** Nothing from JESTR's training data is usable except PubChem candidates and MassSpecGym. The JESTR1
  code is public but adds nothing beyond our tower.

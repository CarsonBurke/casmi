# 3DMolMS: prediction of tandem mass spectra from 3D molecular conformations

| | |
|---|---|
| Authors, venue, year | Yuhui Hong, Sujun Li, Christopher J. Welch, Shane Tichy, Yuzhen Ye, Haixu Tang; Bioinformatics 39(6), 2023 |
| Links | DOI 10.1093/bioinformatics/btad354 / PMC10281859 / code https://github.com/JosieHong/3DMolMS / web https://spectrumprediction.gnps2.org |
| Full text | [full/3dmolms.md](full/3dmolms.md) |
| Task | forward prediction (molecule conformer → binned spectrum); transfer to CCS and retention time |
| Input → output | RDKit ETKDG 3D conformer as a point set (xyz + 18 atom attributes) + precursor type + NCE → 0.2-Da binned spectrum (7500 bins, m/z 0-1500) |

## Claim in one paragraph

3DMolMS treats a molecule as a point cloud of atoms from one RDKit ETKDG conformer. It encodes the cloud with a
custom SE(3)- and permutation-invariant k-NN convolution ("3DMolConv") and decodes a 0.2-Da binned spectrum
trained with cosine loss. On Agilent Q-TOF test spectra (PCDL + NIST20), it reports mean cosine 0.691
(± 0.361) for [M+H]+ and 0.478 (± 0.379) for [M-H]-. This beats retrained MassFormer and NEIMS, pre-trained
CFM-ID 4.0, and point-cloud baselines (SchNet, PointNet, DGCNN) (Sec. 3.1, Fig. 3). Fine-tuning helps on
other-vendor MoNA Q-TOF data, and the encoder transfers to CCS and retention-time prediction (Table 4). **No
candidate-ranking or retrieval experiment is reported.**

## Method

- Conformer: `AllChem.EmbedMolecule()` (ETKDG) from SMILES, one conformer, padded to N=300 points (Sec. 2.2).
  Point features (Table 2): xyz, one-hot atom type, heavy-neighbour count, valence minus H, atomic mass,
  atomic charge, implicit H, aromatic, in-ring. **No chirality or stereo attribute is listed.**
- 3DMolConv (Eq. 3-6): x_i(l+1) = x_i(l) + sum over k-NN j of
  d(x_i, x_j) W1 ∘ phi(x_i, x_j) W2 ∘ x_j, where d is the Euclidean distance,
  phi(x_i, x_j) = sum_k e_ij^T e_ik, and e_ij = x_i^T x_j. The authors argue that this inner-product
  "direction" term has "the equivalent effect as encoding torsion angles" (Fig. 1) and prove SE(3) invariance
  (Supplementary S1). Note: SE(3) excludes reflections, so in principle the representation is not forced to be
  mirror-invariant. The paper does not discuss chirality or enantiomers.
- Encoder: six layers (64, 64, 128, 256, 512, 1024). The layer outputs are concatenated, max-pooled, and
  combined with metadata into a 2048-d vector. The decoder has 5 residual FC layers (Sec. 2.5).
- Targets: square-root intensities, cosine loss; predictions below 0.001 are zeroed and then squared
  (Sec. 2.3, 2.5). Metadata: one-hot precursor type and NCE converted from eV (Eq. 1). Unlabelled MoNA CEs are
  set to 20 eV.
- Speed: 0.13 s per spectrum plus 0.22 s for conformer generation; MassFormer 0.05 s, NEIMS 0.03 s, CFM-ID 4.0
  24.1 s (Sec. 3.1).

## Data

- Training/test: **NIST20** Q-TOF (forbidden for us) plus **Agilent PCDL** (commercial). Positive mode:
  27 085 + 35 373 spectra, 62 458 unique spectra from 13 295 compounds. Negative mode: 10 111 spectra from
  3080 compounds (Table 1). Random 90/10 split by compound (Sec. 2.1).
- Adducts: [M+H]+, [M-H]-, [M+Na]+, [M+H-H2O]+. Elements C,H,O,N,F,S,Cl,P,B,I,Br. At least 5 peaks
  (Sec. 2.1).
- MoNA Q-TOF (about 6000 spectra; Table 1) is an independent test and fine-tuning set. Overlapping compounds
  are excluded and the rest split 50/50 into fine-tune and test (Sec. 3.2). No NPAtlas, NPASS or HMDB use is
  stated (HMDB is only cited as a library).
- CCS: AllCCS for training, BushCCS for testing. Retention time: SMRT, random 9:1 split (Sec. 3.3).

## Results

- Q-TOF test, cosine (Sec. 3.1; the per-method bars are in Fig. 3, figure only): 3DMolMS 0.691 (± 0.361)
  [M+H]+ on 3482 spectra and 0.478 (± 0.379) [M-H]- on 770 spectra. The text says the point-based models
  (3DMolMS, SchNet, PointNet, DGCNN) all beat MassFormer, NEIMS and CFM-ID. CFM-ID is scored as the maximum
  cosine over its 10/20/40 eV predictions. The other methods' values are not given in the text.
- Collision energy (Table 3, PCDL; prediction-vs-experiment cosine, with experimental same-compound
  cross-energy similarity in parentheses):

  | | Pos 20 eV | Pos 40 eV | Neg 20 eV | Neg 40 eV |
  |---|---|---|---|---|
  | predicted @20 eV | 0.649 (1.000) | 0.567 (0.600) | 0.467 (1.000) | 0.385 (0.454) |
  | predicted @40 eV | 0.474 (0.600) | 0.758 (1.000) | 0.257 (0.454) | 0.616 (1.000) |

- MoNA, other-vendor Q-TOF (Sec. 3.2): from scratch 0.445 (± 0.379) pos / 0.236 (± 0.300) neg; fine-tuned
  0.506 (± 0.316) / 0.430 (± 0.322); CFM-ID 0.076 (± 0.127) / 0.291 (± 0.248). MoNA replicate ceiling 0.655 /
  0.804.
- Transfer (Table 4): CCS R^2 0.961 and MAE 5.030 (3DMolMS-TL) vs AllCCS 0.781 / 9.781 and DeepCCS
  0.850 / 9.205. Retention time R^2 0.787 and MAE 55.300 vs SMRT-DLM 0.775 / 58.534.

## Limitations and caveats

- **Isomers and stereo: not tested.** The paper has no isomer, stereoisomer or candidate-ranking experiment.
  Stereo can only enter through the ETKDG conformer geometry (if the input SMILES carries it). There is no
  chirality feature, a single random conformer is used, and the text does not say whether input SMILES keep
  stereo. Any claim that 3DMolMS separates stereoisomers would be extrapolation.
- The cosine standard deviations are large (± 0.36). The competitor numbers are figure-only. MassFormer and
  NEIMS were retrained on a relatively small set (about 13k compounds), which may disadvantage MassFormer.
- 0.2-Da binning does not resolve formulas.
- Training data is NIST20 plus commercial Agilent PCDL; neither is usable by us.

## Relevance to CASMI

- The question we care about is whether 3D or conformer input separates the same-formula isomers that our 2D
  graph transformer confuses. The paper gives **no evidence either way**: its wins are measured as cosine on
  random-split compounds, not as discrimination between near-isomers.
- Our hardest rivals are generated near-isomers (attach/detach/redox/move edits), which mostly differ in 2D
  connectivity, which a 2D graph already encodes. 3D input would mainly add stereo and conformational
  information. Most CASMI scoring is probably stereo-agnostic at the 2D/InChIKey-first-block level; check our
  metric before investing.
- Cost: 0.22 s of conformer generation per molecule (Sec. 3.1). Over a 500-candidate stage-2 shortlist that
  is about 110 s per query on CPU, which is a real T4/Kaggle budget concern unless conformers are cached
  offline.
- Recommendation: no adoption. A cheap test, if wanted: add RDKit-conformer distance-bucket attention biases
  to forward-v2 and measure same-formula top-1 on the generated-only subset. Expect little gain, because our
  losses are dominated by intensity on shared peaks, which they did not show 3D input improves for isomers.
  The CCS and retention-time transfer is irrelevant for us (no CCS or RT in our inputs, as far as the brief
  states).

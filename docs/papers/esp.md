# ESP: An Ensemble Spectral Prediction (ESP) model for metabolite annotation

| | |
|---|---|
| Authors, venue, year | Xinmeng Li, Yan Zhou Chen, Apurva Kalia, Hao Zhu, Li-ping Liu, Soha Hassoun; Bioinformatics 40(8), 2024 (preprint arXiv 2203.13783v1, March 2022) |
| Links | DOI 10.1093/bioinformatics/btae490 / PMC11344591 / arXiv 2203.13783 / code https://github.com/HassounLab/ESP |
| Full text | [full/esp.md](full/esp.md) (published Bioinformatics version) |
| Task | forward prediction (molecule → binned spectrum) used for candidate ranking |
| Input → output | candidate molecule (ECFP or graph) + precursor type + NCE → 1-Da binned spectrum (1000 bins); candidates ranked by cosine to the query |

## Claim in one paragraph

ESP trains two binned forward models with cosine loss: an MLP over ECFP (NEIMS-style) and a GINE GNN over the
molecular graph. Both get "peak dependency" (PD) add-ons: low-rank label-mixing matrices over the output bins
and an auxiliary task predicting LDA spectral-topic distributions. A small ensemble classifier then decides,
per query spectrum, how much weight to give the MLP-PD vs GNN-PD prediction. That classifier is trained on
which model *ranked the truth better* among same-formula candidates. The candidates are built by grouping the
training set by molecular formula, so every candidate has a real spectrum and no outside retrieval is needed.
Headline (published version, Table 1A): trained on NIST-20 [M+H]+ and tested against all same-formula PubChem
candidates, ESP has the best average rank (213.597, vs 279.964 MLP and 340.306 GNN). Its rank@1 (0.169) is
below the plain MLP (0.197) and MLP-PD (0.205). The authors also argue that spectral (cosine) loss correlates
only weakly with ranking, so ranking-aware training should beat pure spectral-loss training (Sec. 3.2, Sec. 4).

## Method

- Encoders (Sec. 2.1). MLP: z = NN(CONCAT(NN(X_FP), NN(X_IS))), where X_FP is ECFP and X_IS is the instrument
  setting (one-hot precursor type when there is more than one, plus normalized collision energy). GNN: GINE with
  K layers. Node features are atom type, atom mass and instrument settings; edges are bond types; readout is mean
  pooling. The authors say GINE beat GIN, GAT, R-GCN and WLN in their tests (no table given).
- Spectrum head (Sec. 2.2). y_hat = PRED(z) over P bins of 1 Da each, covering 0-1000. PRED is a two-layer
  MLP with NEIMS "bidirectional prediction" for large fragments and neutral losses. Loss L = -cos(y_hat, y).
- Peak dependencies (Sec. 2.3-2.4). Label mixing: y_co = sum_l tau_l * y_hat Q_l with Q_l = D_l D_l^T
  (D_l is P x M, M < P) and sum_l tau_l = 1. The final prediction is
  y_update = theta * y_hat + (1 - theta) * y_co, with theta a hyperparameter. LDA topics fitted on all NIST
  spectra add an auxiliary loss L_AUX = -sum_t r_t log r_hat_t. The PD-augmented models are called MLP-PD and
  GNN-PD.
- Ranking (Sec. 2.5). Candidates are scored by -cos(y_hat_c, y_query) and the rank of the target is computed.
- Rank-based ensemble (Sec. 2.6), the part that matters for us:
  1. Group training spectra by molecular formula. Each spectrum is a query, its molecule is the target, and
     every other molecule in the same formula group is a candidate. This gives same-formula candidate sets with
     measured spectra, taken entirely from inside the training set.
  2. Rank the target with MLP-PD and with GNN-PD. The label is d_MLP = 1 if Rank_MLP <= Rank_GNN, else 0.
  3. Each sample gets the SMAPE weight gamma = |Rank_GNN - Rank_MLP| / (Rank_GNN + Rank_MLP), which favours
     examples where one model clearly wins.
  4. Train a classifier d_MLP_hat = f_ENS(y) with weighted BCE, L_ENS = sum_i gamma_i * BCE(d_hat_i, d_i).
     Eq. 22 conditions it on the measured spectrum y.
  5. At test time, y_hat = d_MLP_hat * y_hat_MLP + d_GNN_hat * y_hat_GNN, then rank by cosine.
  So the ensemble learns query-dependent mixing weights for two fixed forward models; the forward models
  themselves are not trained with a ranking loss. Sec. 3.1 also mentions "predicted label probabilities for a
  candidate spectra", which is ambiguous, but Eq. 22-25 condition only on the query spectrum.
- Model selection was done on average rank (Sec. 4, "Fourth").
- Ablations (Sec. 3.3). ESP-SL builds the labels and weights from spectral-loss differences instead of ranks.
  ESP-RU uses rank labels with uniform weights instead of SMAPE.

## Data

- Training: **NIST-20** LC-MS/MS, positive mode, [M+H]+ (Sec. 3.1). This is **forbidden for us**; the LDA
  topics are also fitted on NIST (Sec. 2.4). Up to 5 spectra are sampled per molecule (with replacement):
  89 405 spectra from 17 881 molecules, split by molecule 8:1:1 at random. The test set is 12 375 spectra from
  2475 molecules (Sec. 3.1). Sec. 3.7 also trains on all NIST-20 positive adducts.
- Test candidates (Sec. 3.1): PubChem compounds with the **same molecular formula** as the target, with the
  target assumed to be present. The text says candidate sets are "sampled to allow for a fixed average size ...
  The default average size is 100 molecules, unless noted otherwise". However, the Table 1 footnote says Table
  1A uses the *full* PubChem candidate set, and Sec. 4 gives average rank 213.597 "for the full candidate set".
  Treat Table 1A/D as full same-formula PubChem lists (sometimes more than 10 000 candidates per formula;
  Sec. 3.4, Supplementary Fig. S3A).
- Other candidate sets: COCONUT (Table 1B, size not reported in the main text); the 100 PubChem candidates
  most MACCS-similar to the target (Table 1C); random subsets of 50/100/250/1000 (Fig. 4A).
- Splits: random by molecule; a "realistic split" made by UPGMA clustering of a t-SNE of MACCS fingerprints
  into 50 clusters, with the 29 largest clusters used for training and the 21 smallest for testing (Sec. 3.5).
- NPLIB1 (CANOPUS/MIST data from GNPS and MoNA; [M+H]+ only; 8030 spectra from 7131 compounds; MIST's split;
  no collision energies) (Sec. 3.6). This is the permitted public dataset. Its candidates are PubChem
  same-formula, full set (Table 1 footnote).
- No NPAtlas, NPASS or HMDB use is stated.

## Results

Table 1 (published version), [M+H]+. Average rank: lower is better. Rank@k: fraction with the truth in the top k.
Cosine: mean cosine between the predicted and true test spectra.

| Setting (Table 1) | Model | Avg rank | Rank@1 | Rank@3 | Rank@10 | Cosine |
|---|---|---|---|---|---|---|
| A. NIST-20 train; full same-formula PubChem candidates | MLP | 279.964 | 0.197 | 0.303 | 0.453 | 0.735 |
| | GNN | 340.306 | 0.056 | 0.137 | 0.291 | 0.699 |
| | MLP-PD | 299.007 | **0.205** | **0.318** | 0.463 | 0.733 |
| | GNN-PD | 320.726 | 0.075 | 0.170 | 0.333 | 0.694 |
| | ESP-SL | 275.182 | 0.190 | 0.312 | 0.473 | 0.738 |
| | ESP-RU | 214.226 | 0.167 | 0.301 | 0.482 | **0.750** |
| | ESP | **213.597** | 0.169 | 0.301 | **0.488** | **0.750** |
| B. NIST-20 train; COCONUT candidates | MLP-PD | 6.653 | 0.531 | 0.740 | 0.877 | 0.731 |
| | GNN-PD | 6.339 | 0.488 | 0.693 | 0.859 | 0.689 |
| | ESP | **5.659** | **0.551** | **0.763** | **0.900** | **0.746** |
| C. NIST-20 train; 100 most MACCS-similar PubChem candidates | MLP-PD | 14.333 | **0.283** | **0.435** | 0.646 | 0.733 |
| | GNN-PD | 17.823 | 0.120 | 0.256 | 0.521 | 0.694 |
| | ESP | **13.491** | 0.225 | 0.397 | **0.655** | **0.750** |
| D. NPLIB1 train/test (MIST split); full PubChem candidates | MLP-PD | 313.927 | **0.237** | **0.389** | **0.519** | **0.633** |
| | GNN-PD | **225.928** | 0.121 | 0.270 | 0.459 | 0.618 |
| | ESP | 291.104 | 0.178 | 0.331 | 0.479 | 0.624 |

MIST comparison (Sec. 3.6): on NPLIB1, MIST (rerun by the ESP authors, confirmed with the MIST lead author) has
rank@1 0.279, rank@3 0.533 and rank@10 0.719, with cosine "between 0.675 and 0.700" (read off MIST Fig. 6a).
ESP is below MIST on both cosine and top ranks. The ESP authors attribute this to MIST's use of precursor
formulas and peak annotations.

Candidate-set effects, ESP average rank (Sec. 4; the curves themselves are in Fig. 4 and not transcribed):
- Candidate-set size (Fig. 4A): 3.194 with 50 same-formula candidates vs 213.597 with the full set.
- Candidate similarity at a fixed 100 candidates (Fig. 4B): 4.488 with the least similar vs 13.491 with the
  most similar.
- Split at 100 random candidates (Fig. 4C): 5.504 on the random split vs 16.532 on the realistic split.
- Sec. 3.4: a 100-candidate set of the most similar molecules is harder than 1000 random candidates up to
  rank 17. MLP-PD beats ESP at ranks 1-8 on the most-similar sets.

Loss vs rank (Sec. 3.2, Fig. 3; figure only): on the test set, GNN ranks the target better for 24% of
targets, MLP for 32%, and they tie on 44%. The plot of loss difference against rank difference shows "little,
if any, correlation" (published text; no coefficient given). ESP-SL (labels from spectral loss) gets an
average rank of 275.182, versus 213.597 for rank-labelled ESP (Table 1A).

### Preprint vs published (arXiv 2203.13783v1, read from https://arxiv.org/html/2203.13783v1; full text in [full/esp-preprint.md](full/esp-preprint.md))

The preprint's Table 1 uses "[M+H] precursor mode and average 100-molecule candidate set size" (same-formula
PubChem, NIST-20, the same 89 405 / 17 881 / 12 375-spectrum data) and reports no cosine column:

| Model | Avg rank | Rank@1 | Rank@3 | Rank@10 |
|---|---|---|---|---|
| MLP | 7.768 | 0.530 | 0.716 | 0.859 |
| GNN | 6.629 | 0.588 | 0.778 | 0.894 |
| MLP-PD | 6.618 | 0.620 | 0.784 | 0.894 |
| GNN-PD | 5.981 | 0.624 | 0.799 | 0.906 |
| ESP-SL | 6.426 | 0.621 | 0.784 | 0.893 |
| ESP-RU | 4.903 | 0.631 | 0.818 | 0.916 |
| ESP | 4.621 | 0.666 | 0.824 | 0.921 |

Differences:
- In the preprint, ESP wins every metric and GNN beats MLP. In the published version (full candidate sets,
  retrained models), the MLP beats ESP at rank@1 and the GNN is far behind (rank@1 0.056).
- The preprint quantifies the loss-rank relationship as "weak (R^2 score is 0.579)" and reports a 24% / 25% /
  51% split (GNN better / MLP better / tie). The published version drops the R^2 and reports 24% / 32% / 44%.
- The published 100-random-candidate average rank on the random split is 5.504 (Sec. 4), not the preprint's
  4.621.

Do not mix numbers from the two versions.

## Limitations and caveats

- Training data is NIST-20 (forbidden for us). Only Table 1D (NPLIB1) is clean, and there **ESP loses**: GNN-PD
  has the best average rank and MLP-PD the best rank@k and cosine. The authors "conjecture that the underlying
  data distributions are different" (Sec. 3.6). The ensemble trick did not transfer to the natural-product-heavy
  public dataset.
- The ensemble gain is mostly in *average rank*, i.e. in the tail of very badly ranked targets (Sec. 3.2,
  Supplementary Fig. S2). On the top-heavy metrics that MRR@25 rewards, ESP is at or below MLP-PD in Table 1A,
  1C and 1D. Only COCONUT (1B) shows ESP winning rank@1.
- The ensemble is a two-way gate between fixed models. It does not show that ranking-aware training of the
  forward model itself helps.
- 1-Da binning: same-nominal-mass fragments with different formulas are indistinguishable.
- The target is assumed to be in the candidate set. Some sets have over 10 000 members, so average rank is
  dominated by set size. The "default average size 100" sentence contradicts Table 1A's "full candidate set"
  caption.
- Up to 5 spectra per molecule are sampled with replacement, so test molecules are weighted by spectrum
  count.
- The "weak correlation" claim rests on a scatter plot of *differences between two models*. That is not the
  same as the within-model question of whether lower loss means better rank across checkpoints.

## Relevance to CASMI

- **Same-formula stratification is our setting.** Their training candidate sets are same-formula groups with
  real spectra, which matches our known-formula, isomer-dominated problem. Their evidence that same-formula and
  structurally similar candidates are much harder agrees with ours (Table 1C vs 1A on a per-candidate basis;
  Sec. 3.4, MLP-PD rank@1 0.283 against only 100 most-similar candidates). The difference: their hard
  candidates are database isomers, ours are generated near-isomers that never appear in any spectral library.
- **Loss vs rank.** Their claim parallels our own findings: dropout 0.1 improved validation likelihood but
  hurt ranking, and likelihood and ranking gradients had cosine -0.95..-0.995. Their evidence is weaker,
  though: a cross-model scatter, R^2 0.579 only in the preprint, and no coefficient in the published version.
  It supports our practice of selecting forward checkpoints and fusion weights by ranking metrics
  (they select on average rank). It does not tell us how to train a ranking-aware forward head. Their only
  rank-trained component is a gate, and our "joint-rank-mined" head already tied fwd-v2.
- **What they do that we do not.** (a) Query-conditioned mixing of two forward models with different
  inductive biases (fingerprint MLP vs graph). (b) Peak-dependency output structure: low-rank bin co-occurrence
  and LDA topics. (c) SMAPE-weighted examples emphasizing decisive cases. We do not do (a) on the forward
  side; our LambdaRank fusion over many scores is a more general version of it. (b) is mostly irrelevant for
  us: our formula-resolved ion head already ties peaks through shared fragment formulas.
- **What their evidence predicts for us.** A fingerprint/ECFP-style forward model was the stronger rank@1
  model in three of the four published settings (Table 1A, 1C, 1D; also MassFormer's FP baseline at CASMI
  Top-1). Fingerprint models see substituent identity directly, while graph models smear it. A cheap
  fingerprint-to-binned-spectrum MLP (NEIMS-style, trained on our permitted libraries) is a plausible
  *orthogonal* LambdaRank feature: it is fast enough for the T4 budget and its errors are probably weakly
  correlated with fwd-v2's. That is extrapolation; ESP shows complementarity (24% / 32% / 44%
  better / better / tie) but not in our domain.
- **Concrete, testable recommendations.**
  1. Train a fingerprint MLP binned forward model (cosine loss, sqrt intensities, precursor-relative
     neutral-loss "bidirectional" head) on the same permitted ~2.18M spectra. Add its cosine to the ranker,
     and measure MRR@25 and the same-formula top-1 on the generated-only subset (currently 0.195). Stop if it
     adds less than the noise floor in ABLATIONS.md.
  2. Re-run our "loss vs rank" analysis ESP-style but within our setup: per query, correlate
     delta(fwd_ll) between two checkpoints with delta(rank). This gives a number comparable to their R^2 0.579
     (preprint) and tells us whether likelihood-based model selection is hopeless or merely noisy.
  3. Formula-stratified candidate sets from the training library, which is ESP's trick, are cheap ranking
     negatives with real spectra. For our generated near-isomer problem, though, we would need generated
     rivals, which have no spectra. ESP's design cannot supply that, so it complements and does not replace
     mining generated rivals.

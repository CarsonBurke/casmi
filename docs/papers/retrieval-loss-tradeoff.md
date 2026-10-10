# Retrieval loss tradeoff: Small molecule retrieval from tandem mass spectrometry: what are we optimizing for?

| | |
|---|---|
| Authors, venue, year | Gaetan De Waele, Marek Wydmuch, Krzysztof Dembczynski, Wojciech Kotlowski, Willem Waegeman (Ghent; Poznan; Snowflake). arXiv preprint 2602.16507v1, 2026-02-18. CC-BY 4.0 |
| Links | [arXiv](https://arxiv.org/abs/2602.16507) / [code](https://github.com/gdewael/ms-mole) |
| Full text | [full/retrieval-loss-tradeoff.md](full/retrieval-loss-tradeoff.md) (arXiv HTML conversion, CC-BY 4.0) |
| Task | inverse retrieval (fingerprint prediction; loss-function study + theory) |
| Input → output | binned MS/MS spectrum → predicted 4096-bit Morgan fingerprint or embedding → MassSpecGym candidates ranked by cosine |

## Claim in one paragraph

With a fixed MLP over binned spectra, the authors compare eight training losses on MassSpecGym:
- bitwise: BCE, focal
- vectorwise: cosine, soft-Tanimoto/IoU
- listwise contrastive over the candidate set: four variants

The losses that give the most accurate fingerprints (IoU: Tanimoto 19.42) give the worst retrieval (mass HR@1 5.58). Contrastive losses give the best retrieval (formula HR@1 13.62) but poor or undefined fingerprints (Table 1). Decision-theoretic analysis shows the Bayes-optimal predictions for fingerprint similarity and for HR@1 differ, so no predictor is optimal for both. The size of the regret depends on the fingerprint type and the candidate-set similarity structure (Sec. 4).

Practical takeaways:
- Train directly for retrieval with a listwise or contrastive loss over candidate sets.
- Score with cosine.
- Training negatives should match the candidate distribution used at test time.

## Method

- Input:
  - 0.1-Da binned spectrum, m/z 0-1005, 10,050 dims.
  - Encoder: MLP (10050 to 1024, then 1024-wide layers).
  - Output: sigmoid fingerprint head (Morgan r2, 4096 bits), or for Emb variants a learned embedding.
- Losses:
  - BCE.
  - Focal, gamma = 2 (Table 2).
  - Cosine loss.
  - IoU loss (1 - soft Tanimoto).
  - Contrastive, softmax over the true molecule plus the MassSpecGym candidate set:
    - Fp-Cos: cosine between the predicted and candidate fingerprints, tau = 1/256.
    - Emb-Cos: cosine in a learned embedding space, tau = 1/64.
    - Fp-MLP and Emb-MLP: learned MLP similarity, tau = 1/16.
- Training:
  - Adam, batch 64, ≤50 epochs, gradient clipping at 1.
  - Learning rate tuned per loss from {5e-5, 7e-5, 1e-4, 3e-4, 5e-4} on validation HR@20.
  - 5 seeds per configuration.
- Retrieval scoring: cosine between the prediction and the candidate fingerprint. Cosine beats Tanimoto even for the IoU-trained model (Table 4).

## Data

- MassSpecGym only: its MCES split and its candidate sets (≤256).
- The Appendix D hard-negative experiment also mines negatives from the 118M PubChem set distributed with MassSpecGym.
- No NIST, NPAtlas, NPASS or HMDB is used.

## Results

Table 1, MassSpecGym test set, mean ± sd over 5 runs. Mass = equal-mass candidates (standard track); formula = equal-formula candidates (bonus track).

| Model | Mass HR@1 | Mass HR@5 | Mass HR@20 | Formula HR@1 | Formula HR@5 | Formula HR@20 | Tanimoto |
|---|---|---|---|---|---|---|---|
| BCE | 10.12 | 19.44 | 34.96 | 10.08 | 22.60 | 40.79 | 16.75 |
| Focal | 11.54 | 20.84 | 36.72 | 11.15 | 23.82 | 42.76 | 16.58 |
| Cosine loss | 9.48 | 18.19 | 32.90 | 9.12 | 21.33 | 39.38 | 17.22 |
| IoU loss | 5.58 | 13.01 | 26.51 | 6.48 | 17.62 | 35.05 | 19.42 |
| Contrastive Fp-Cos | 12.30 | 26.38 | 42.65 | 11.37 | 25.28 | 45.04 | 7.86 (separate tau = 4 model) |
| Contrastive Emb-Cos | 12.29 | 26.09 | 45.05 | 13.62 | 26.33 | 46.50 | N/A |
| Contrastive Fp-MLP | 9.72 | 22.99 | 42.34 | 12.28 | 24.34 | 43.49 | N/A |
| Contrastive Emb-MLP | 11.08 | 25.66 | 43.91 | 12.46 | 25.15 | 44.72 | N/A |
| Random (MassSpecGym paper) | 0.37 | 2.01 | 8.22 | 3.06 | 11.35 | 27.74 | - |
| MIST (MassSpecGym paper) | 14.64 | 34.87 | 59.15 | 9.57 | 22.11 | 41.12 | - |

Standard deviations (for example ±1.12 on Emb-Cos formula HR@1) are in the full extract.

The authors' Table 1 note 2 says the MIST mass-track scores "were obtained by running the model with ground truth molecular formulas". They describe this as data leakage, or an oracle-formula setting, citing MassSpecGym GitHub issue #52.

Table 5 (Appendix D), the effect of the training negative set; Emb-Cos, always evaluated on MassSpecGym candidates:
- Training on MassSpecGym equal-mass candidates gives the best formula-track result: 14.17 / 28.36 / 48.86. Training on equal-formula candidates gives 13.62.
- Hard negatives mined from PubChem (top-n by Tanimoto to the truth) improve steadily with n:
  - equal-mass, mass HR@1: 7.74 at n = 64, rising to 11.64 at n = 1024
  - formula HR@1: 11.23, rising to 14.10
- Even so, they never beat MassSpecGym's own candidates. The authors' explanation: MassSpecGym candidates come in cascade from a 1M biological/environmental set, then a 4M diverse set, before PubChem, so the training negatives are metabolite-like, like the test candidates.

Table 7 (Appendix H), fingerprint type; mass track:
- Contrastive HR@1:
  - Morgan r2 12.29 is best; r4 10.55, r6 9.51, r8 8.72
  - RDKit 9.63
  - MAP4 10.95
- IoU-trained HR@1 is about 5.6-7.7 for every fingerprint type.

Table 6 (Appendix H): the median of the maximum Tanimoto between the truth and any MassSpecGym equal-mass candidate is 0.367 with Morgan r2, 0.512 with the RDKit fingerprint, and 0.198 with MAP4.

## Limitations and caveats

- One deliberately simple architecture (an MLP on 0.1-Da bins). It has no formula or peak annotations and no graph encoder, so absolute numbers are far below the state of the art: formula HR@1 13.62 vs FLARE 22.66 and ICEBERG retrieval 36.18 (MassSpecGym in the Wild, Table 3). The conclusions are about relative loss behaviour.
- Training and testing use only MassSpecGym candidates. The finding that "training negatives should match the test candidate distribution" may partly exploit candidate-set construction artifacts. MassSpecGym in the Wild and Gupta et al. 2026 show such artifacts can be learned without spectra.
- Contrastive losses use the provided candidates as negatives. The model can learn properties that separate library molecules from candidate-database molecules, which is the confound described in the spurious-evals and massspecgym-wild docs. The paper does not control for this.
- The theory gives existence and regret bounds; it does not prescribe a specific fingerprint or loss for a given dataset beyond the qualitative guidance.

## Relevance to CASMI

- v3_frag already follows the paper's main recommendation:
  - The retrieval tower is trained with a contrastive retrieval CE.
  - The cross head is trained with CE over 15 same-formula decoys.
  - Neither optimizes fingerprint accuracy.
  - The paper supports not adding a fingerprint-regression (BCE/IoU) head as a primary objective. As an auxiliary loss it may or may not help, and the paper does not test multi-task setups.
- Negative distribution matters (Table 5):
  - The best negatives are those resembling the test candidate pool.
  - For CASMI, the test candidate pool is whatever our retrieval produces: PubChem/COCONUT/LOTUS candidates around a natural-product truth.
  - So our decoys for the cross head should be drawn from the same retrieval pipeline and sources used at inference (same-formula hits from our databases, ranked by our retriever). That beats generic PubChem Tanimoto-nearest hard negatives, which in their Table 5 underperform even at n = 1024.
  - Check how our 15 same-formula decoys are sampled. If they come from a different source than inference candidates, this is a cheap experiment.
- Temperature and score function:
  - Very low temperatures were optimal for fingerprint-cosine contrastive training (tau = 1/256, Table 3).
  - Cosine scoring beat Tanimoto even for Tanimoto-trained models (Table 4).
  - Both are minor tuning knobs to verify in our retrieval CE.
- Fingerprint choice: Morgan r2 beat higher radii and RDKit/MAP4 for contrastive retrieval (Table 7). Our molecule tower uses Morgan r3 counts plus atom-pair and torsion inputs feeding a learned encoder, which is a different setup. This is weak evidence at most that higher-radius bits are not obviously better.
- Small model, CPU/T4 trivial. No checkpoint is needed; we would only reuse ideas.

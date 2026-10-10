# SpecBridge: Bridging Mass Spectrometry and Molecular Representations via Cross-Modal Alignment

| | |
|---|---|
| Authors, venue, year | Yinkai Wang, Yan Zhou Chen, Xiaohui Chen, Li-Ping Liu, Soha Hassoun (Tufts). arXiv preprint 2601.17204, v1 2026-01-23, v2 2026-01-27; **withdrawn as v3 on 2026-03-03** ("We have found a problem in the preprocessing/evaluation pipeline") |
| Links | [arXiv abs](https://arxiv.org/abs/2601.17204) / [v2 HTML](https://arxiv.org/html/2601.17204v2) / code linked from v2: https://github.com/HassounLab/SpecBridge (not inspected) |
| Full text | [full/specbridge.md](full/specbridge.md) (factual extract of v2; the licence is not open) |
| Task | inverse retrieval (foundation-model alignment) |
| Input → output | MS/MS spectrum (DreaMS input) + candidate set → candidates ranked by cosine between the mapped spectrum embedding and frozen ChemBERTa SMILES embeddings |

## Claim in one paragraph

SpecBridge fine-tunes the last two blocks of the self-supervised DreaMS spectrum transformer. A residual MLP mapper sends its output into the embedding space of a frozen ChemBERTa SMILES model. The pair is trained only with a cosine alignment loss: regression onto the target molecule's embedding, with no negatives.

It claimed 84.7% Recall@1 on MassSpecGym (formula candidates), against GLMR's 68.5% and MVP's 14.0% (Table 2). It also claimed 36.6% on Spectraverse and 53.4% on MSnLib with PubChem formula candidates.

The authors withdrew the paper five weeks later, citing a problem in the preprocessing/evaluation pipeline. MassSpecGym in the Wild (Table 3) re-evaluated a "DreaMS+ChemBERTa alignment" model: 82.41% hit@1 as originally evaluated, and 6.70% hit@1 once the ground-truth-vs-candidate SMILES canonicalization shortcut is removed.

A model that reads the SMILES string of each candidate can tell whether it is written in RDKit canonical form. In MassSpecGym only the decoys are RDKit-canonical, so this identifies the truth without using the spectrum. The MassSpecGym headline is therefore an artifact.

## Method

- **Spectrum encoder.** DreaMS checkpoint (d = 1024); only the last two transformer blocks are trainable. A projection head maps to 2048.
- **Molecule encoder.** ChemBERTa-2 ("Derify/ChemBERTa_augmented_pubchem_13m"), [CLS] embedding (d = 768), fully frozen. It reads the candidate's SMILES string as given.
- **Mapper.** Orthogonally initialized linear 2048 to 768, then 8 residual MLP blocks (768-2048-768, pre-LayerNorm).
- **Loss.**
  - L_align = mean(2 - 2 cos(z, y)), where z is the mapped spectrum embedding and y the molecule embedding.
  - Plus 1e-3 * ||W W^T - I||_F^2.
  - Table 4 hyperparameters: lr 1e-4, batch 128, 2 epochs, model selection on validation Recall@5.
- **Size.** 58.2M trainable parameters out of 172.6M (Table 5).
- **Retrieval.** Cosine against precomputed candidate embeddings.

## Data

- **MassSpecGym.** The paper uses the provided split and candidates. The mean pool size of 162.5 indicates the formula (bonus) candidate set.
- **Spectraverse** (Gupta et al.) and **MSnLib.** Formula-disjoint splits; candidates are PubChem compounds with the same neutral formula (mean pool 1,494 and 3,041).
- **Pretrained components.**
  - DreaMS is pretrained on GeMS, unlabeled MS/MS mined from MassIVE GNPS (per [full/dreams.md](full/dreams.md)).
  - ChemBERTa is trained on PubChem SMILES.
- **Forbidden sources.** No NIST/HMDB in the method itself. The sources of Spectraverse were not verified here.

## Results

Table 2, Recall@k / MRR / MCES@1. All MassSpecGym values here are invalidated by the withdrawal and by the canonicalization audit.

| Benchmark | Method | R@1 | R@5 | R@20 | MRR | MCES@1 |
|---|---|---|---|---|---|---|
| MassSpecGym (formula cands) | MIST | 10.942 | 23.815 | 44.634 | 18.257 | 12.75 |
| MassSpecGym | JESTR | 11.772 | 33.258 | 61.006 | 22.825 | 11.73 |
| MassSpecGym | MVP | 13.961 | 36.882 | 68.119 | 26.261 | 10.365 |
| MassSpecGym | GLMR | 68.478 | 78.087 | 84.216 | 72.472 | 5.05 |
| MassSpecGym | SpecBridge | 84.695 | 92.310 | 96.850 | 88.149 | 2.37 |
| Spectraverse (PubChem formula cands) | MIST | 7.827 | 31.508 | 53.755 | 19.610 | 7.306 |
| Spectraverse | JESTR | 5.688 | 17.782 | 39.022 | 10.173 | 12.725 |
| Spectraverse | MVP | 1.194 | 7.175 | 23.202 | 5.280 | 13.686 |
| Spectraverse | SpecBridge | 36.580 | 46.357 | 58.922 | 41.766 | 6.76 |
| MSnLib (PubChem formula cands) | MIST | 16.270 | 35.614 | 53.164 | 25.563 | 8.71 |
| MSnLib | SpecBridge | 53.368 | 59.874 | 67.087 | 56.875 | 6.14 |

Random, DeepSets and FFN rows are in the full extract.

Independent re-evaluation (MassSpecGym in the Wild, Table 3, formula track; see that paper's doc), hit@1 / hit@5 / hit@20 / MCES@1:

| Model | Setting | hit@1 | hit@5 | hit@20 | MCES@1 |
|---|---|---|---|---|---|
| DreaMS+ChemBERTa alignment | as originally evaluated | 82.41 | | | |
| DreaMS+ChemBERTa alignment | canonicalization fixed | 6.70 | 19.82 | 40.62 | 13.13 |
| ChemBERTa SMILES classifier (spectrum-blind) | as originally evaluated | 99.66 | | | |
| ChemBERTa SMILES classifier (spectrum-blind) | canonicalization fixed | 8.2 | 18.39 | 38.14 | 13.8 |

Ablations on Spectraverse (Tables 3, 7, 8):
- Alignment vs symmetric contrastive loss, same backbone: 36.58 vs 30.35 R@1.
- Frozen vs last-2 fine-tuned DreaMS: 31.33 vs 36.58.
- Random-init joint training: 24.34 (align) and 30.80 (contrastive).
- Unfreezing 4 blocks: 33.61.
- Orthogonal vs Xavier mapper init: 36.58 vs 34.24.
- These are internally consistent comparisons. Whether the Spectraverse/MSnLib pipeline shares the canonicalization problem is unknown, because the withdrawal does not say which pipeline step failed.

## Limitations and caveats

- **Withdrawn by the authors**, citing a preprocessing/evaluation problem. Do not cite its MassSpecGym numbers as a result.
- **Feeding raw candidate SMILES strings to a text encoder is exactly the setting the audit showed to be exploitable.** On MassSpecGym, ground-truth SMILES are not RDKit-canonical but decoys are, so any string model can recognise the truth without the spectrum (99.66% for a spectrum-blind classifier). After canonicalizing, alignment is at about the level of the structure-only baselines (6.70%).
- **Spectraverse/MSnLib numbers are unverified and may share the artifact.** Those candidates come from PubChem and the truth from library SMILES, so formatting differences are possible. The MVP and JESTR baselines collapse to near-random there (MVP 1.19% R@1), which is also suspicious.
- **Positive takeaways are only conditional.** The ablation trends (alignment vs contrastive, partial unfreezing, orthogonal init) are only meaningful if the evaluation is sound. Treat them as weak hints.

## Relevance to CASMI

- **Main lesson is a pitfall for us.** Any model component that reads candidate SMILES text, or any feature derived from how a SMILES is written, can exploit formatting differences between the truth and the candidate source.
  - In CASMI our candidates come from our own retrieval over PubChem/COCONUT/LOTUS-type sources. The hidden truth is never in our pool in a different format, so the shortcut cannot help at test time.
  - It can, however, poison validation. If our validation sets insert the truth from a library (MassSpecGym/GNPS SMILES) into a pool of PubChem-canonical decoys, a SMILES-based or canonicalization-sensitive feature would look great and fail on Kaggle.
  - Our towers use graph and fingerprint inputs from RDKit molecules, which removes most of this. Still, all candidate SMILES, including the truth, should go through one canonicalizer in every eval harness, and string-based features should be avoided.
- **Foundation-model alignment (DreaMS to a frozen chemical language model) is not supported by a valid MassSpecGym result.**
  - The corrected 6.70% is far below FLARE (22.66%) and ICEBERG retrieval (36.18%) on the same track.
  - Mapping into a frozen text-model space throws away isomer detail. ChemBERTa embeddings of same-formula isomers are close, and the formula track is precisely about isomers.
- **Possibly usable idea, untested for us.** Partial fine-tuning of a pretrained spectrum encoder (last 1-2 blocks) beat both frozen and full training in their Spectraverse ablation (Table 7).
  - DreaMS self-supervised weights are pretrained on GeMS mined from MassIVE GNPS (dreams doc); check the dreams doc for any NIST or HMDB use in fine-tuned checkpoints.
  - DreaMS initialization of our spectrum tower is a question for the dreams doc, not this paper.

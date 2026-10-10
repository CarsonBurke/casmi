# FlowMS: Flow Matching for De Novo Structure Elucidation from Mass Spectra

| | |
|---|---|
| Authors, venue, year | Jianan Nie, Peng Gao (Virginia Tech). ICLR 2026 (PDF header "Published as a conference paper at ICLR 2026"; the arXiv PDF is 7 pages). arXiv v1 19 Mar 2026 (only version) |
| Links | arXiv https://arxiv.org/abs/2603.18397 ; no code or weights linked in the paper, and none found by a GitHub search on 2026-10-09 |
| Full text | [full/flowms.md](full/flowms.md) |
| Task | de novo generation (formula-fixed graph generation, DiffMS-style, with discrete flow matching instead of diffusion) |
| Input → output | MS/MS spectrum + formula (fixes heavy atoms) → MIST precursor-token embedding → bond-type adjacency via DeFoG-style discrete flow matching → 100 samples ranked by frequency |

## Claim in one paragraph

FlowMS replaces DiffMS's discrete diffusion with DeFoG discrete flow matching (Qin et al. 2024) and keeps the rest of DiffMS: the MIST encoder, a Graph Transformer denoiser, the 2.8M fingerprint-molecule decoder pretraining, end-to-end fine-tuning, a formula-fixed atom set, and 100 samples ranked by frequency. On NPLIB1 only, it reports top-1 accuracy 9.15% vs DiffMS 8.34% (the "9.7% relative improvement"), top-1 MCES 9.32, top-1 Tanimoto 0.46, and top-10 MCES 7.96. That is state of the art on 5 of 6 metrics among the methods compared. Top-10 accuracy (12.05%) is below DiffMS (15.44%). There is no MassSpecGym evaluation.

## Method

- **Representation.** Molecule M = (A, X, y). A is a one-hot adjacency over n heavy atoms with b=5 classes (none, single, double, triple, aromatic). X holds atom types fixed by the formula. y is the spectrum conditioning vector. Only A is generated; hydrogens are implicit, so the heavy-atom formula is exact (Sec. 3.1).
- **Flow matching.**
  - Noising path per edge: p_{t|1}(a_t | a_1) = t * delta(a_t, a_1) + (1 - t) * p_0(a_t), with p_0 uniform over bond types. Applied to the upper triangle and symmetrized.
  - Sampling: a CTMC with rate R_t(a, b | a_1) = max(0, d/dt p_{t|1}(b | a_1) - d/dt p_{t|1}(a | a_1)) / (Z_t * p_{t|1}(a | a_1)), taking its expectation under the network's predicted p_{1|t}. Independent Euler steps of size delta_t (Eqs. 3-7).
  - Loss: cross-entropy on clean edge types, with t ~ U[0, 1] (Eq. 8).
  - The number of sampling steps and time distortion are not stated. The authors say they "generally followed the default settings" of DiffMS and DeFoG (App. B).
- **Encoder.** MIST formula transformer. The final hidden state at the precursor peak is the condition. It is pretrained to predict 2048-bit Morgan fingerprints "following Bohde et al. (2025)", on "the same dataset used for finetuning" (NPLIB1), with MIST's multi-objective loss and RAdam (Sec. 3.3, App. B).
- **Decoder.**
  - Graph Transformer: MLP encoders for A_t, X and y, then GT layers, then edge-distribution heads.
  - Pretraining on DiffMS's 2.8M fingerprint-molecule pairs with the true 2048-bit Morgan fingerprint as y: 100 epochs, AdamW (weight decay 1e-12), gradient clipping 1.0, cosine LR.
  - End-to-end fine-tuning: 50 epochs on NPLIB1, batch 128, cross-entropy only.
  - The code builds on the DiffMS and DeFoG codebases (App. B).
- **Ranking.** 100 samples per spectrum. Invalid or disconnected molecules are dropped and the rest ranked by generation frequency (Sec. 4.2), as in DiffMS.

## Data

- **Decoder pretraining.** DiffMS's 2.8M set sampled from DSSTox, **HMDB**, COCONUT and MOSES. **It contains HMDB, which is forbidden for us.** NPLIB1 and MassSpecGym molecules are excluded (Sec. 3.3).
- **Evaluation.** NPLIB1 (CANOPUS) only. The split is described as "based on molecular structure similarity, measured by the edit distance on Morgan fingerprints" (Sec. 4.1), which is the DiffMS/MIST NPLIB1 split.

## Results

**Table 1 (NPLIB1).** 100 samples ranked by frequency. The formula fixes the heavy atoms; the paper says "Given a tandem mass spectrum and molecular formula" (Fig. 1), presumably the ground truth as in DiffMS. Rows marked * are copied from DiffMS; the other baselines are copied from their own papers. MADGEN-Oracle and MS-BART with the gold fingerprint are deliberately excluded.

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|
| Spec2Mol* | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MIST + Neuraldecipher* | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist* | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.64 | 0.27 |
| DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| FlowMS | 9.15% | 9.32 | 0.46 | 12.05% | 7.96 | 0.51 |

The MADGEN top-10 MCES here (12.64) differs from the 12.69 in other papers' tables. FlowMS does not compare against MBGen (12.20% top-1, AAAI 2026) or FRIGID, both of which are higher.

There are no other quantitative results: no ablations, runtime, seeds or variance. Figures 2-4 are qualitative examples.

## Limitations and caveats

- **Thin evidence.** One benchmark (NPLIB1, roughly 800 test spectra). The top-1 gain over DiffMS is 0.81 points, about 6-7 spectra, with no seeds or confidence intervals, so it is within plausible run-to-run noise. Top-10 accuracy is worse than DiffMS.
- **No ablation.** Nothing isolates flow matching from other changes (for example the 2048-bit fingerprint or step counts). No sampling-step or speed comparison is given, even though speed motivates the paper ("diffusion-based generation ... remains computationally demanding").
- **Encoder provenance.**
  - The encoder is trained "following Bohde et al. (2025)" on NPLIB1, built on the DiffMS codebase. There is no statement that DiffMS's released MIST checkpoint was used, so we do not assume it.
  - The paper reports only NPLIB1, so the MassSpecGym-specific "MIST vDiffMS" checkpoint problem (MassSpecGym-in-the-Wild, Sec. 6.1.2) does not apply to any reported number.
  - The batched-MIST padding-mask bug existed in the DiffMS codebase until 2026-03-10. FlowMS's experiments predate or overlap that date, so it may be present. Its effect on NPLIB1 (few spectra per molecule) is likely smaller than on MassSpecGym, but it is untested.
- **Formula assumption.** Formula-given evaluation fixes the heavy-atom set exactly.

## Relevance to CASMI

- **Not usable.** No code or weights are released, and the pretraining set contains HMDB.
- **Takeaway.** Swapping diffusion for discrete flow matching in a DiffMS-style graph generator gives at most a marginal gain in exact match: 9.15% top-1 and 12.05% top-10 on NPLIB1 with the formula given. That is far below FRIGID (25.03% / 33.37%) on the same benchmark.
- **Expected value for us.** Low. A FlowMS-like generator would propose candidates with fair similarity (top-10 Tanimoto 0.51) but rarely the exact structure. It brings no ranking signal beyond frequency.
- **Possible use.** DeFoG-style flow matching allows flexible step counts at inference. That could make a formula-fixed graph generator cheaper on a T4, but the paper gives no speed numbers to support this.

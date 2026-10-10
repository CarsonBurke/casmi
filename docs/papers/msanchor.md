# MSAnchor: De Novo Molecular Generation from Mass Spectrometry Data with Anchor-Extended Molecular Scaffolds

| | |
|---|---|
| Authors, venue, year | Xiaohan Qin, Chao Wang, Zhengyang Zhou, Linjiang Chen, Wenjie Du, Yang Wang (USTC; ByteDance). AAAI-26, Proc. AAAI 40(2): 953-961, 2026 |
| Links | DOI 10.1609/aaai.v40i2.37064; https://ojs.aaai.org/index.php/AAAI/article/view/37064 . No arXiv version, no technical appendix and no code repository found (checked 2026-10-09) |
| Full text | [full/msanchor.md](full/msanchor.md) (AAAI PDF; Tables 1-2 transcribed from the PDF; the "Appendix" the paper refers to is not available) |
| Task | de novo generation (two-stage: scaffold prediction, then scaffold-conditioned graph diffusion) |
| Input → output | MS/MS spectrum + molecular formula → AEMS scaffold (Transformer, beam 5) → completed molecular graph(s) (discrete diffusion) |

## Claim in one paragraph

MSAnchor predicts an "Anchor-Extended Molecular Scaffold" (AEMS: the Murcko scaffold with a virtual atom "*" on every scaffold atom that carries a side chain) from spectrum + formula with a seq2seq Transformer, then completes the molecule with a DiGress-style discrete edge diffusion in which scaffold edges are frozen, conditioned on a compressed spectrum embedding (a "conditional information bottleneck", CIB) and on predicted per-anchor side-chain atom-type sets. With the true formula it reports 8.51% top-1 / 16.90% top-10 exact match on NPLIB1 ("CANOPUS") and 2.68% / 4.67% on MassSpecGym (Table 1), slightly above DiffMS (8.34/15.44 and 2.30/4.25 in the same table). All scaffolds at test time are predicted (no oracle-scaffold result is reported), but the paper reports no scaffold/AEMS prediction accuracy.

## Method

- AEMS construction (Sec. "Anchor-Extended Molecular Scaffold"; "Stage 1"): compute the Murcko scaffold, align it to the molecule, attach "*" at side-chain attachment atoms. Still a parsable SMILES. Fig. 6a anecdote (one PubChem query for one target): 21.4% of formula-matched retrieved candidates share the Murcko scaffold, 3.5% share the AEMS.
- Stage 1, AEMS prediction: seq2seq Transformer. Input = formula tokenized into element and count tokens, concatenated with the top-100 peaks as (m/z, relative intensity) pairs. Output = AEMS SMILES. Beam search width 5; candidates checked in beam order for RDKit validity, then for compatibility with the formula's atom composition; the first valid one is used. If none survive, the scaffold is set to empty (unconstrained generation). Pretrained 100,000 steps on spectra from "the National Institute of Advanced Science and Technology, SDBS Web" (footnote URL sdbs.db.aist.go.jp, i.e. Japan's AIST SDBS) plus the Alberts et al. 2024 multimodal (simulated-spectra) dataset, excluding molecules with MCES < 11 to any test molecule; finetuned 20,000 steps (Sec. "Datasets and Setups"). Only one scaffold (the first valid beam) feeds Stage 2, as far as the text says.
- Stage 2, completion: molecule tensors X (node features, N x d), A (bond types 0..4, N x N), M (scaffold mask). Forward noise only on edges, Qbar_t = alphabar_t I + (1 - alphabar_t) 1 m^T with m the empirical bond-type marginal, cosine schedule (Eqs. 9-12). Denoiser = graph transformer with edge-biased attention (Eqs. 13-14). Edge posterior p(a0_ij) = Softmax(f_edge(h_i, h_j, c_t)) on unmasked pairs, scaffold edges copied exactly (Eq. 16). Node set comes from the formula (heavy atoms), as in DiffMS (implied by the formula input and by the DiffMS lineage; the node-construction details are deferred to the unavailable Appendix).
- Conditioning vector c_t = W_c [z_S; t_emb; C] (Eq. 15): z_S from the CIB-compressed spectrum, C = predicted side-chain composition.
- CIB (Eqs. 2-6): per-peak-token gate p_j from an MLP, Gumbel-sigmoid lambda_j (temperature 1.0), s_j = lambda_j z_j + (1 - lambda_j) eps_j; two variational KL regularisers, one using the full input and one using scaffold-only features.
- Side-chain composition prior (Eqs. 7-8): GNN over the AEMS graph; for each anchor, concat node embedding with global spectrum vector, MLP + sigmoid → multi-label "which atom types occur in this branch"; BCE loss.
- Total loss L = L_pred (masked edge CE on non-scaffold edges) + lambda1 L_KL1 + lambda2 L_KL2 + lambda3 L_c (Eqs. 17-18). AdamW, batch 40, lr 1e-4, 100 epochs, 2 x A100 40 GB, PyTorch Lightning.
- Not stated in the available text: number of diffusion samples per spectrum, how top-k candidates are ranked (DiffMS uses frequency over 100 samples), diffusion steps T, model sizes, inference time, scaffold prediction accuracy. All deferred to the Appendix, which is not available.

## Data

- Evaluation: NPLIB1 (called "CANOPUS" in the paper; Dührkop et al.) and MassSpecGym, "official dataset splits" (Sec. "Datasets and Setups"). It does not say whether DiffMS's MassSpecGym test-set handling is replicated; baseline numbers are identical to DiffMS Table 1 (see Results), so the authors presumably follow DiffMS's protocol.
- Stage-1 pretraining: AIST SDBS spectra (the text's "National Institute of Advanced Science and Technology" is a garbled name for Japan's AIST; SDBS is mostly EI-MS/NMR/IR, not tandem MS) and Alberts et al. 2024 (simulated multimodal spectra for USPTO-derived molecules). Leakage filter: MCES < 11 to any test molecule excluded.
- Forbidden-data flags: NIST is not used as far as the text says (the "National Institute" is AIST/SDBS, not NIST). NPLIB1 itself contains NIST20 spectra (per the denovo-review-2026 description of NPLIB1), so any model trained on NPLIB1 has seen NIST-derived spectra. The Stage-2 decoder's pretraining (if any) is not described. If it reuses DiffMS's 2.8M-structure fingerprint-pretrained decoder, that set includes HMDB and COCONUT (per DiffMS). Not verifiable without the appendix or code.

## Results

Table 1 (main text). Formula = ground truth for all rows. MSAnchor numbers are means over 8 seeds with sd in parentheses. All baseline rows match DiffMS's Table 1 (copied, not re-run; two small transcription differences: MADGEN NPLIB1 top-10 MCES 12.69 here vs 12.64 in DiffMS, Random Generation MSG top-10 MCES 18.25 vs 18.26). Sample count and top-k ranking for MSAnchor not stated.

NPLIB1 ("CANOPUS"):

| Model | Top1 Acc | Top1 Tanimoto | Top1 MCES | Top10 Acc | Top10 Tanimoto | Top10 MCES |
|---|---|---|---|---|---|---|
| Spec2Mol | 0.00% | 0.12 | 27.82 | 0.00% | 0.16 | 23.13 |
| MADGEN (predicted scaffold) | 2.10% | 0.22 | 20.56 | 2.39% | 0.27 | 12.69 |
| MIST+Neuraldecipher | 2.32% | 0.35 | 12.11 | 6.11% | 0.43 | 9.91 |
| MIST+MSNovelist | 5.40% | 0.34 | 14.52 | 11.04% | 0.44 | 10.23 |
| DiffMS | 8.34% | 0.35 | 11.95 | 15.44% | 0.47 | 9.23 |
| MSAnchor | 8.51% (0.002) | 0.38 (0.006) | 11.12 (0.12) | 16.90% (0.003) | 0.49 (0.008) | 8.95 (0.09) |

MassSpecGym (MCES split):

| Model | Top1 Acc | Top1 Tanimoto | Top1 MCES | Top10 Acc | Top10 Tanimoto | Top10 MCES |
|---|---|---|---|---|---|---|
| Random generation | 0.00% | 0.08 | 21.11 | 0.00% | 0.11 | 18.25 |
| SMILES Transformer | 0.00% | 0.03 | 79.39 | 0.00% | 0.10 | 52.13 |
| SELFIES Transformer | 0.00% | 0.08 | 38.88 | 0.00% | 0.13 | 26.87 |
| Spec2Mol | 0.00% | 0.12 | 37.76 | 0.00% | 0.16 | 29.40 |
| MIST+Neuraldecipher | 0.00% | 0.14 | 33.19 | 0.00% | 0.16 | 31.89 |
| MIST+MSNovelist | 0.00% | 0.06 | 45.55 | 0.00% | 0.15 | 30.13 |
| MADGEN (predicted scaffold) | 1.31% | 0.20 | 27.47 | 1.54% | 0.26 | 16.84 |
| DiffMS | 2.30% | 0.28 | 18.45 | 4.25% | 0.39 | 14.73 |
| MSAnchor | 2.68% (0.017) | 0.32 (0.011) | 16.57 (0.28) | 4.67% (0.023) | 0.41 (0.012) | 14.12 (0.26) |

The "(0.002)"-style sds on percentages are printed that way in the PDF; they are probably fractions (0.2 percentage points), but the paper does not say.

Table 2 (MassSpecGym ablations; ground-truth formula unless "w/o Formula"):

| Variant | Top-1 Acc | Top-1 Tanimoto | Top-10 Acc | Top-10 Tanimoto |
|---|---|---|---|---|
| w/o CIB | 2.44% | 0.29 | 4.31% | 0.40 |
| w/o AEMS (plain Murcko scaffold, no anchors, no side-chain prior) | 2.28% | 0.27 | 4.17% | 0.38 |
| w/o Prior (no side-chain composition prior) | 2.35% | 0.28 | 4.29% | 0.39 |
| w/o Formula (MIST-CF predicted formula instead of ground truth) | 1.72% | 0.26 | 4.04% | 0.37 |
| MSAnchor | 2.68% | 0.32 | 4.67% | 0.42 |

Note Table 2's full-model top-10 Tanimoto is 0.42 vs 0.41 in Table 1. The "w/o Formula" row uses MIST-CF; how many formula candidates are used is not stated.

Conditioning summary: formula given (ground truth) for headline numbers; scaffold always predicted by Stage 1 (beam 5, first valid beam), never oracle; scaffold prediction accuracy not reported; no oracle-scaffold/anchor experiment in the main text; samples per spectrum and ranking rule not stated; NPLIB1 and MassSpecGym official splits; baselines copied from DiffMS.

Figure-only results (no numbers in text): Fig. 5 top-1 accuracy vs number of free (non-scaffold) atoms, MSAnchor above MADGEN at every bin (the text says this compares "second-stage performance", so it may use oracle scaffolds, but it does not say); Fig. 6b branch-level accuracy by atom type, gains largest for N- and S-containing branches.

## Limitations and caveats

- Authors concede little beyond formula-prediction errors (w/o Formula drops top-1 from 2.68% to 1.72% on MassSpecGym).
- The improvement over DiffMS is small (+0.17 pp top-1 on NPLIB1, +0.38 pp on MassSpecGym) and baselines are copied, not re-run under identical sampling.
- No scaffold prediction accuracy, no oracle-scaffold upper bound, no inference cost, no sample count and no candidate-ranking rule are reported in the available text. With a scaffold-first design, the Stage-1 hit rate dominates everything; MADGEN (same family) reports scaffold prediction accuracy of only 13.2%-40.3% (madgen.md), which is why its predicted-scaffold numbers collapse. MSAnchor's AEMS is a stricter target than a Murcko scaffold (anchors must also be right), yet exact-match accuracy is only a little above DiffMS, which suggests Stage 1 often fails and the empty-scaffold fallback (plain formula-conditioned diffusion) does much of the work. This is a guess the paper cannot confirm or refute.
- The empty-scaffold fallback means the method degrades to a DiffMS-like generator; the paper does not report how often it triggers.
- MassSpecGym-in-the-Wild style concerns apply as for all MassSpecGym de novo numbers: tiny absolute accuracies, sensitivity to test-set filtering, and top-k definitions that depend on how samples are deduplicated and ranked.
- Stage-1 pretraining data choice is odd (EI-heavy SDBS plus simulated spectra). Its contribution is not ablated.
- No code, no checkpoint, appendix not public. Not reproducible from the paper alone.

## Relevance to CASMI

- Most relevant idea for us: anchor-annotated scaffolds. Our retrieval top-20 often contains the truth's scaffold (nearest of top-20 has median Tanimoto 0.64 to the truth). An AEMS-style representation (Murcko scaffold + attachment atoms) taken from our own top retrieved candidates, instead of predicted by a Transformer, would give a cheap "seeded" scaffold for analog generation. That removes MSAnchor's weakest link (Stage-1 prediction) and turns the method into "complete the side chains of a retrieved scaffold, under the known formula". The formula fixes the heavy-atom count of the side chains.
- What to expect: there is no oracle-scaffold number in this paper. MADGEN's oracle-scaffold results (madgen.md: MassSpecGym top-1 10.5% / top-10 12.4%, CANOPUS 18.7% / 22.2%) are the closest available indication of how much a correct scaffold buys. MSAnchor's predicted-scaffold numbers (2.68% top-1 MSG, 8.51% NPLIB1) are what to expect without a reliable scaffold source, and they are no better than DiffMS in any practical sense.
- Ranking: MSAnchor only proposes. It has no spectrum-consistency scoring of its outputs, and no ranking rule is described. Generated candidates would have to go through our forward/inverse reranker; the 8.5% NPLIB1 top-1 and 16.9% top-10 suggest that, under known formula, maybe 15% of NP-like queries get the truth somewhere in a 10-candidate set. This is roughly DiffMS-level, and these candidates would overlap heavily with what DiffMS-style generation gives.
- Adoptable components: (a) the side-chain composition prior (per-anchor atom-type multi-label head) as a cheap constraint for any scaffold-decoration generator; (b) frozen-scaffold-edge diffusion (Eq. 16) for analog generation around retrieved scaffolds, which is straightforward to implement on top of a DiGress/DiffMS decoder; (c) CIB gating is a minor gain (Table 2: 2.68 vs 2.44 top-1) and not worth prioritising.
- Compute and availability: training on 2 x A100; inference cost not stated. No code, no checkpoints, no licence. Anything we use must be reimplemented, and any pretrained DiffMS-style decoder must be checked for HMDB/COCONUT content before reuse (forbidden data).

# MBGen: De Novo Molecular Generation from Mass Spectra via Many-Body Enhanced Diffusion

| | |
|---|---|
| Authors, venue, year | Xichen Sun, Wentao Wei, Jiahua Rao, Jiancong Xie, Yuedong Yang (Sun Yat-sen University; Pengcheng Lab; Shenzhen Loop Area Institute). AAAI 2026. arXiv v1 2 Feb 2026 (only version) |
| Links | arXiv https://arxiv.org/abs/2602.01643 ; code https://github.com/biomed-AI/MBGen (no license file; no checkpoints linked in the README) |
| Full text | [full/mbgen.md](full/mbgen.md). The arXiv version has no appendices, although the text cites Appendices A-E |
| Task | de novo generation (formula-fixed graph diffusion, DiffMS-style) |
| Input → output | MS/MS spectrum (+ formula, which fixes the heavy-atom set) → MIST embedding → adjacency matrix via discrete diffusion → 100 candidate molecules |

## Claim in one paragraph

MBGen is DiffMS with a different denoiser. It keeps DiffMS's three-stage recipe:
1. pretrain a MIST encoder on spectra to predict fingerprints;
2. pretrain a graph diffusion decoder on 2.8M fingerprint-molecule pairs;
3. fine-tune end-to-end.

The change is the denoiser. The Graph Transformer becomes an "edge-centric" network whose edge embeddings are updated by node-edge attention and then by a gated triangle-style "many-body" attention over pair embeddings (i,j), (j,k), (i,k), similar to AlphaFold/TGT triangle attention. The spectrum embedding is injected by FiLM. The authors argue that bond-bond (three-body) interactions match concerted multi-bond cleavages and help separate isomers. Headline results (Table 1): NPLIB1 top-1 12.20% vs DiffMS 8.34%; MassSpecGym top-1 7.58% vs DiffMS 2.30%. The "up to 230%" claim is the MassSpecGym top-1 relative gain over DiffMS.

## Method

- **Problem.** The molecule is a graph G=(H,E). The formula fixes the node set H (heavy atoms). The task is to predict the adjacency/bond-type tensor E (k classes including no-edge), conditioned on H and a spectrum embedding y (Sec. "Problem Formulation"). The formula "is obtainable from high-resolution MS data using tools like SIRIUS". The paper does not state whether evaluation uses the true formula; it follows DiffMS, whose benchmark gives the true formula. MARLIN (arXiv 2607.04774, Table II) classifies MBGen's numbers as formula given.
- **Encoder.** MIST Formula Transformer: SIRIUS-annotated peak formulas plus intensities; set-transformer attention with a formula-difference term (Eq. 3); mean pooling to y (Eq. 4). It is pretrained on NPLIB1 and MassSpecGym to predict fingerprints, "following the strategy of DiffMS".
- **Decoder.**
  - Node embeddings: h_i = NodeEmb(a_i).
  - Edge embeddings: e_ij = EdgeEmb(h_i, h_j, r_ij).
  - Node-edge attention per layer: alpha_ij = (W_Q h_i)(W_K h_j)^T / sqrt(d) + W_E e_ij; o_ij = W_alpha alpha_ij.
  - FiLM conditioning: FiLM(o, y) = y W2 + o * (y W1) + o; then e_ij <- FFN(e_ij + FiLM(o_ij, y)).
  - Many-body attention: z_ij = sum_k alpha_ijk v_jk, with alpha_ijk = softmax_k(q_ij . k_jk / sqrt(d) + b_ik) * sigmoid(g_ik), where q, k, v, g, b are linear projections of pair embeddings. Then e_ij <- e_ij + FiLM(z_ij, y).
  - Cost: O(n^3) per layer in heavy atoms. The analysis is promised in Appendix E, which is absent from arXiv.
  - Parameter count: not in the MBGen paper. The DualLGD (linegraph-diffusion) paper's Table 6 lists MBGen's denoiser at 62.38M versus 53.18M for DiffMS.
- **Diffusion.** DiGress-style discrete diffusion over edge types only. The forward transition is Q_t; noise is applied to the upper triangle and symmetrized. The network predicts E_0 and is trained with cross-entropy. Sampling marginalizes the predicted E_0 through the posterior (Eqs. 20-23). The number of steps and the noise schedule are not given in the arXiv text.
- **Decoding and ranking.** "All models generate 100 molecular candidates for each spectrum" (Experiment Setup). The ranking rule is not stated in the arXiv text; it is presumably DiffMS's frequency ranking, but that is unverified.
- **Code.** The repo is a DiffMS fork (Hydra configs, fp2mol_main.py and spec2mol_main.py, a vendored src/mist). The default config loads the encoder and decoder from local paths (/bigdat2/user/encoder_canopus.pt, /bigdat2/user/MBGen/decoder.ckpt). No released weights are listed.

## Data

- **Decoder pretraining.** 2.8M fingerprint-molecule pairs from DSSTox, **HMDB**, COCONUT and MOSES (Experiment Setup). This is DiffMS's fp2mol set. **It contains HMDB, which is forbidden for us.** Any MBGen decoder checkpoint is unusable as-is, and the Table 2 ablation shows the decoder pretraining is essential (top-1 4.17% without it).
- **Fine-tuning and evaluation.** NPLIB1 (CANOPUS split, as in DiffMS) and MassSpecGym (MCES-based split). The paper's text does not mention NIST.
- **Exclusion of test structures from pretraining.** Not stated in the MBGen text. FlowMS, which uses the same DiffMS 2.8M set, states that NPLIB1 and MassSpecGym molecules are excluded from it.

## Results

**Table 1.** 100 candidates per spectrum. The formula fixes the atoms (presumably the ground truth, as in DiffMS). The baselines are copied from DiffMS; the SMILES/SELFIES Transformer and random-generation rows are said to be reproduced from MassSpecGym.

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|
| **NPLIB1** | | | | | | |
| Spec2Mol | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MIST + Neuraldecipher | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MBGen | 12.20% | 7.72 | 0.41 | 22.29% | 6.71 | 0.50 |
| **MassSpecGym** | | | | | | |
| SMILES Transformer | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| MIST + MSNovelist | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| SELFIES Transformer | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| Spec2Mol | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MIST + Neuraldecipher | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| Random Chemical Generation | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |
| MBGen | 7.58% | 13.25 | 0.38 | 12.54% | 10.16 | 0.47 |

MS-BART is absent from MBGen's table. MS-BART reports NPLIB1 top-1 MCES 9.66 and Tanimoto 0.44 (per FRIGID and FlowMS tables), which is better than MBGen's 0.41 Tanimoto.

**Table 2 (NPLIB1 pretraining ablation).**

| Enc. pretrain | Dec. pretrain | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|---|
| no | no | 0.00% | 17.96 | 0.17 | 2.08% | 14.26 | 0.25 |
| yes | no | 4.17% | 15.73 | 0.26 | 8.33% | 13.25 | 0.36 |
| no | yes | 8.33% | 15.20 | 0.30 | 16.67% | 11.65 | 0.44 |
| yes | yes | 12.20% | 7.72 | 0.41 | 22.29% | 6.71 | 0.50 |

**Figure 4 (NPLIB1, MBGen versus no many-body module), figure only.**
- By average isomers per peak (MAGMa-annotated): the two are similar below 1 isomer per peak, and the ablated model degrades as isomer count grows.
- By atom count: they are similar below 23 atoms. For molecules with more than 40 atoms, Tanimoto is about 0.525 for MBGen versus 0.425 ablated (text).
- No table for the full-test-set ablation of the many-body module is given.

## Limitations and caveats

- **Ablation numbers look like a small subset.** The non-final rows of Table 2 (0.00, 2.08, 4.17, 8.33, 16.67%) are exact multiples of 1/48. That suggests those rows were evaluated on roughly 48 spectra, not the full NPLIB1 test set; this is our inference, not stated. The final row (12.20 / 22.29%) comes from Table 1 and is not a multiple of 1/48. If so, the ablation compares a small-subset evaluation against a full-test evaluation and is weak evidence.
- **No many-body ablation table.** Only Figure 4 subgroup curves support the many-body module.
- **Missing details.** No variance or seeds, no runtime numbers, and no ranking rule, diffusion steps or hyperparameters in the arXiv text (the appendices are missing).
- **Encoder provenance and the batched-MIST bug.**
  - The paper says only "we use the pretrained MIST ... Formula Transformer" and "following the strategy of DiffMS (Bohde et al. 2025), we first pretrain the spectrum encoder on NPLIB1 and MassSpecGym". There is no textual statement that the DiffMS-released MIST checkpoint was used, so we cannot claim it.
  - However, the MBGen repo's vendored MIST attention code (src/mist/models/transformer_layer.py) contains `attn += attn_mask` with a boolean mask. That is the batched padding-mask bug that MassSpecGym-in-the-Wild (Sec. 6.1.1) and FRIGID (App. A.3) report: padded peaks get a +1 attention offset instead of -inf. We checked the code; the paper says nothing about it. DiffMS fixed this upstream on 2026-03-10 (commit "fix: MIST correct masking for 0-padded peak-positions").
  - Size of the possible effect: FRIGID (Table 7) shows batched-MIST inflation on MassSpecGym taking MIST + MolForge from 10.73% to 31.75% top-1. CoRe-Gen (arXiv 2605.12980, App. B, Table 7) reports its own decoder's MassSpecGym de novo top-1 at 1.23% with an independently trained MIST versus 20.02% with the publicly released DiffMS MIST checkpoint. Only the encoder checkpoint changed between the two runs. MassSpecGym-in-the-Wild (Sec. 6.1.2, Table 3) calls that checkpoint "MIST vDiffMS", says it is unreproducible and leakage-like, and greys it out (retrieval hit@1 46.42% versus 9.57% for vanilla MIST).
  - So MBGen's MassSpecGym 7.58% could be inflated or deflated depending on batch composition and which checkpoint was used. Treat it as unverified.
- **Formula assumption.** Formula-given evaluation fixes the heavy-atom set exactly. Generated molecules can differ only in hydrogen placement.
- **Decoder pretraining data.** It includes HMDB, which overlaps heavily with metabolite benchmarks. The test-structure exclusion is inherited from DiffMS rather than described.

## Relevance to CASMI

- **Not directly usable.** The decoder pretraining set includes HMDB, no weights are published, the repo has no license, and the encoder code carries the batched-MIST mask bug. Using MBGen would mean retraining from scratch on a clean corpus with a fixed MIST.
- **Accuracy it implies.** At best, formula-given NPLIB1-like top-10 is about 22%, below FRIGID-base (24.41%) and FRIGID (33.37%) on the same benchmark (FRIGID Table 1). MBGen's MassSpecGym number is of uncertain validity.
- **Compute.** The O(n^3) triangle attention over all atom pairs, times DiffMS-like step counts and 100 samples, would be expensive on a T4 for NP-sized molecules (40-80 heavy atoms). DiffMS alone takes 131 s per spectrum for 100 samples on an RTX 6000 Ada (FRIGID Table 2). MBGen's runtime is not reported.
- **What could transfer.** The triangle-style pair attention could matter for graph-based scorers or forward models. Fig. 4 suggests its benefit concentrates on large molecules (more than 40 atoms), which is NP territory. This is weak evidence.
- **Priority.** Low for us. A SAFE/sequence diffusion decoder with forward-model-guided remasking (FRIGID) is cheaper and stronger, and fits our seeded analog-generation use better.

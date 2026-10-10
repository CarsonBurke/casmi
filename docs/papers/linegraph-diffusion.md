# DualLGD: Unlocking High-Fidelity Molecular Generation from Mass Spectra via Dual-Stream Line Graph Diffusion

| | |
|---|---|
| Authors, venue, year | Xujun Che, Xiuxia Du, Depeng Xu (UNC Charlotte; same group as MARLIN); arXiv preprint 7 May 2026 (v1, latest as of 2026-10-09); no venue stated |
| Links | arXiv 2605.07048 (https://arxiv.org/abs/2605.07048); code https://github.com/du-lab-data-science/DualLGD (MIT; adapted from DiffMS); checkpoints on Zenodo https://zenodo.org/records/20281201 (per README) |
| Full text | [full/linegraph-diffusion.md](full/linegraph-diffusion.md) |
| Task | de novo generation (formula-conditioned discrete graph diffusion; DiffMS successor) |
| Input → output | MS/MS spectrum (MIST encoder) + ground-truth formula (fixes heavy-atom set) → 100 sampled graphs; top-k (ranking presumably by DiffMS-style sample frequency, not stated explicitly; Fig. 7 says "ranked by model likelihood") |

## Claim in one paragraph

DualLGD keeps DiffMS's pipeline (MIST spectrum encoder → global conditioning vector; DiGress-style discrete diffusion over bond types with atoms fixed by the formula; fingerprint-conditioned decoder pretraining on the DiffMS corpus) and replaces the denoising network. A second "line graph" stream holds one 64-d state for every atom pair (M = N(N-1)/2), with global FAVOR+ linear self-attention across all bonds. The atom and bond streams are synchronized at every layer by bidirectional cross-attention masked by the incidence matrix (atoms attend only to their incident pairs, pairs only to their two endpoints). It reports 34.37% / 44.96% top-1/top-10 on NPLIB1 and 23.89% / 33.08% on MassSpecGym (Table 1), about 3x the prior best top-1 (MBGen 12.20% / 7.58%). Without any pretraining it reports 25.53% on NPLIB1.

## Method

- Problem (Sec. 3.1): heavy atoms X are fixed by the known formula, and noise is applied only to bond types E in {none, single, double, triple, aromatic}. Cosine schedule, marginal transitions, T = 500.
- Denoiser (Sec. 3.2-3.5; Table 4): 5 layers, node dim 256, edge dim 64, global dim 1024, 8 heads each for primal, line-graph and cross attention. Primal stream = DiffMS edge-modulated graph transformer. Line-graph node init z_ij = MLP([e_ij || h_i || h_j]). Line-graph self-attention is global (all pairs), FAVOR+ with R = 128 random features. Cross-attention with the incidence mask runs both ways each layer. A global fusion y(l+1) = LN(y + W[y_P || y_L || mean h || mean z]) feeds FiLM modulation of both streams. Output: bond logits from z plus a residual from the input edges.
- Parameters (Table 6): DualLGD 67.56M vs DiffMS 53.18M and MBGen 62.38M. The global fusion module accounts for 12.13M; the line-graph stream 0.58M; cross-attention 1.03M.
- Training (Sec. 4.1; Table 5): decoder pretraining on the fingerprint-conditioned corpus (75 epochs, batch 16, lr 1.5e-3, about 140 min/epoch on 4 H200), then end-to-end fine-tuning of encoder + decoder (NPLIB1 50 epochs, MassSpecGym 15 epochs, lr 2e-4, AdamW, OneCycle). The spectrum encoder is the MIST architecture "initialized from the pretrained weights released by DiffMS" (Sec. 4.1).
- Fast sampling (Sec. 4.4): skip-step posterior via closure of marginal transition matrices (DNDM-inspired) needs no retraining. 10 steps gives a 49x wall-clock speedup at 98.1% of the 500-step Tanimoto; 2 steps gives 237x at 88.8% (Figure 3; figure-derived numbers stated in text).
- Metrics (Sec. 4.1): 100 candidates per spectrum; accuracy "matched by InChI" (which layer is not specified); MCES min over top-K; Tanimoto Morgan r2 2048 max over top-K.

## Data

- Decoder pretraining corpus: HMDB, COCONUT, DSSTox, MOSES (the DiffMS corpus) (Sec. 4.1). HMDB is forbidden for us, so the released pretrained decoder and fine-tuned checkpoints are unusable as-is. The no-decoder-pretraining variants (Table 2 rows 1-2) avoid this but still use the DiffMS encoder weights.
- Encoder: initialized from the DiffMS-released MIST weights for each benchmark. For MassSpecGym this is the checkpoint that MassSpecGym-in-the-Wild flags as leakage-like (see Limitations). The encoder is then fine-tuned end-to-end.
- Benchmarks: NPLIB1 (the paper itself notes test molecules are structurally similar to training, Tanimoto > 0.85) and MassSpecGym (MCES >= 10 split). Splits follow DiffMS.

## Results

Table 1. Ground-truth formula given; 100 samples per spectrum; top-1/top-10. † = from DiffMS; ‡ = from MassSpecGym. Other baseline rows appear copied from the respective papers (MBGen, MSAnchor, MS-BART, MADGEN).

| Model | Top-1 Acc. | Top-1 MCES | Top-1 Tani. | Top-10 Acc. | Top-10 MCES | Top-10 Tani. |
|---|---|---|---|---|---|---|
| NPLIB1 | | | | | | |
| Spec2Mol† | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MIST + Neuraldecipher† | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist† | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| MSAnchor | 8.51% | 11.12 | 0.38 | 16.90% | 8.95 | 0.49 |
| MBGen | 12.20% | 7.72 | 0.41 | 22.29% | 6.71 | 0.50 |
| DualLGD | 34.37% | 5.44 | 0.60 | 44.96% | 4.12 | 0.68 |
| MassSpecGym | | | | | | |
| SMILES Transformer‡ | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| MIST + MSNovelist† | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| SELFIES Transformer‡ | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| Spec2Mol† | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MIST + Neuraldecipher† | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| Random Chemical Generation‡ | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |
| MS-BART | 1.07% | 16.47 | 0.23 | 1.11% | 15.12 | 0.28 |
| MSAnchor | 2.68% | 16.57 | 0.32 | 4.67% | 14.12 | 0.41 |
| MBGen | 7.58% | 13.25 | 0.38 | 12.54% | 10.16 | 0.47 |
| DualLGD | 23.89% | 10.11 | 0.52 | 33.08% | 7.69 | 0.61 |

Pretraining ablation (Table 2, NPLIB1; Enc. PT = DiffMS-released encoder weights, Dec. PT = fingerprint-conditioned decoder pretraining):

| Enc. PT | Dec. PT | Top-1 Acc. | Top-1 MCES | Top-1 Tani. | Top-10 Acc. | Top-10 MCES | Top-10 Tani. |
|---|---|---|---|---|---|---|---|
| - | - | 25.53% | 7.21 | 0.50 | 33.75% | 5.70 | 0.58 |
| yes | - | 28.89% | 6.69 | 0.53 | 37.26% | 5.28 | 0.60 |
| - | yes | 33.13% | 5.91 | 0.57 | 45.58% | 4.23 | 0.67 |
| yes | yes | 34.37% | 5.44 | 0.60 | 44.96% | 4.12 | 0.68 |

Also stated (Sec. 4.3): DiffMS trained from scratch gets 0.50% and MBGen 0.00% top-1 (presumably the authors' runs; no table).

Architecture ablation (Table 3, NPLIB1, from scratch; top-1 acc / MCES / Tani, top-10 acc / MCES / Tani): w/o line-graph stream 2.24% / 14.71 / 0.24, 6.23% / 10.72 / 0.35; w/o cross-attention 0.62% / 20.18 / 0.15, 1.37% / 16.52 / 0.22; A→B only 2.37% / 19.07 / 0.20, 3.99% / 13.89 / 0.29; B→A only 0.00% / 27.39 / 0.13, 1.00% / 23.01 / 0.19; w/o incidence mask 0.25% / 20.74 / 0.14, 1.00% / 16.88 / 0.20; full 25.53% / 7.21 / 0.50, 33.75% / 5.70 / 0.58.

Attention kernel (Table 7, NPLIB1, from scratch): softmax 26.03% / 7.12 / 0.50, 35.37% / 5.58 / 0.59; FAVOR+ 25.53% / 7.21 / 0.50, 33.75% / 5.70 / 0.58.

Scalability (Appendix C, one H200): full 500-step loop at N = 100 heavy atoms takes 7.5 s and 375 MiB with FAVOR+, vs 18.2 s and 2.6 GiB with softmax. Unclear whether that is per sample or per batch; the time for 100 candidates per spectrum is not reported.

Stratified NPLIB1 (Appendix D; values read from Figure 6 and stated approximately in the text): top-1 >50% for <=15 heavy atoms, about 48% at 31-35 atoms, about 20% at >=46 atoms; about 40% for 3-4 rings, about 24% for >=5 rings; about 32% with no aromatic rings vs about 44% with >=3.

## Limitations and caveats

- Unreplicated and implausibly large jump: 3x the prior state of the art on both benchmarks. The ablations that "explain" it are odd. Removing the line-graph stream gives 2.24%, and removing the cross-attention mask gives 0.25%, while DiffMS from scratch gets 0.50%. So every ablated variant is near zero and only the exact full configuration works, which is atypical for an architectural ablation and should be independently checked. No seeds or confidence intervals are given. Not compared against FRIGID, MS-GPT or CoRe-Gen, and MassSpecGym-in-the-Wild (arXiv 2606.19624) is not mentioned.
- MassSpecGym leakage risk: the encoder is "initialized from the pretrained weights released by DiffMS" (Sec. 4.1). For MassSpecGym that is the MIST vDiffMS checkpoint, which Wild (Sec. 6.1, Table 3) reports produces leakage-consistent fingerprints (retrieval hit@1 46.42% vs 9.57% for vanilla MIST) and which Wild could not reproduce from the recipe. CoRe-Gen's Table 7 shows that the same checkpoint alone lifts its MassSpecGym top-1 from 1.23% to 20.02%. DualLGD's MassSpecGym 23.89% / 33.08% is therefore possibly inflated. Wild also reports a batched-MIST padding-mask bug, and the DiffMS-derived code may carry it. Fine-tuning end-to-end from those weights does not remove the concern. NPLIB1 also uses DiffMS's NPLIB1 encoder weights, and NPLIB1 test molecules are close analogs of training ones, as the paper itself states.
- Decoder pretraining corpus includes HMDB (forbidden for us), and the overlap filtering against test sets is not described in this paper.
- The formula fixes the heavy-atom set exactly (DiffMS style), so this is the formula-known setting only. How implicit hydrogens are assigned is not described in this paper (presumably as in DiffMS).
- Accuracy matching "by InChI" is not specified as full vs first block. The candidate ranking rule for top-k is not stated.
- Memory scales as O(N^2) pair states. Larger natural products (>=46 heavy atoms) drop to about 20% top-1 even on NPLIB1.

## Relevance to CASMI

- If it holds, it is the strongest formula-known generator on NP-like data (NPLIB1 34% top-1 / 45% top-10). A formula-conditioned graph generator matches our setting: the formula is known, and the atom set can be fixed exactly. Its outputs would be merged into our candidate pool and reranked by our forward and inverse scorers.
- Reproducing it would require retraining. Released checkpoints use an HMDB-containing decoder pretraining corpus and DiffMS encoder weights of questionable provenance, so they are off-limits. The from-scratch variant (25.53% NPLIB1 top-1 claimed, no pretraining at all) is the attractive path: train on our allowed spectra only. That number is exactly what needs independent verification first, because the ablation pattern is suspicious.
- T4 feasibility: 500-step sampling of 100 graphs per query is expensive. The skip-step sampler (10 steps, 49x faster, about 98% of Tanimoto) is a training-free trick we could apply to any DiGress/DiffMS-style generator. FAVOR+ keeps pair-attention memory manageable (375 MiB at N = 100 per the paper's benchmark). No T4 timings are given.
- No scaffold or seed conditioning. It cannot directly use our retrieved near-neighbours (median nearest-candidate Tanimoto 0.64), although the diffusion framework would allow partial-noising from a seed graph (SDEdit-style). That idea is ours, not the paper's.
- Code is MIT, so components (the line-graph stream and incidence-masked cross-attention, the skip-step sampler, the MCES metric script) are reusable.

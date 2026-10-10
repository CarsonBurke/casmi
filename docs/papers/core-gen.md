# CoRe-Gen: Robust Spectrum-to-Structure Generation under Imperfect Fingerprint Conditions

| | |
|---|---|
| Authors, venue, year | Tianbo Liu, Chixiang Lu, Jing Hao, Hengyu Zhang, Lifei Wang, Haibo Jiang, Xiaojuan Qi (HKU, CUHK, Zhejiang Shuren); arXiv v1 13 May 2026, v2 27 Sep 2026 (summarized: v2); no venue on arXiv (AI-use statement mentions the ICLR 2027 template) |
| Links | arXiv 2605.12980 (https://arxiv.org/abs/2605.12980v2); no code or checkpoint link in the paper |
| Full text | [full/core-gen.md](full/core-gen.md) |
| Task | de novo generation (spectrum → fingerprint → SELFIES autoregressive decoder) |
| Input → output | MS/MS spectrum (+ MIST subformula features) + ground-truth formula (element mask + reranking) → 100 beam-search SELFIES candidates ranked by formula distance, then log-probability |

## Claim in one paragraph

CoRe-Gen keeps the two-stage spectrum → fingerprint → molecule design. It targets the gap between clean fingerprints used in decoder pretraining and noisy predicted fingerprints at test time, with four changes: (1) pretraining the MIST encoder on about 790K molecules with simulated spectra (CFM-ID 4.0 at 10/20/40 eV, ICEBERG, SCARF); (2) frequency-aware bit-swap corruption during decoder pretraining; (3) a differentiable "fingerprint-to-memory bridge" that turns the 4096 soft bit probabilities into 64 memory tokens, so the AR loss backpropagates into the encoder for joint fine-tuning; (4) a SELFIES decoder with factorized token embeddings, auxiliary count losses and rule-aware logit masks. It reports 21.49% / 35.42% top-1/top-10 on NPLIB1. On MassSpecGym it reports 20.02% / 22.45%, but only after swapping in the released DiffMS MIST checkpoint; with its own encoder the MassSpecGym numbers are 1.23% / 2.67% (Appendix B, Table 7). It generates 100 candidates in about 2 s per spectrum on an RTX 4090.

## Method

- Encoder: MIST (hidden 512, 8 heads, 3 peak-attention + 5 refinement layers) with an adapted FP-Growing head predicting Morgan 4096 bits. Inputs include subformula and MAGMa side information. Pretrained on simulated spectra (Alberts et al. 2024 corpus), batch 768, lr 8e-4, up to 100 epochs, cosine loss, MAGMa auxiliary weight 8. Then fine-tuned on real spectra (NPLIB1: cosine loss, lr 8e-5; MassSpecGym: BCE, lr 3e-5, bit-frequency reweighting w ~ 1/sqrt(f+1), clipped to [0.1, 10]) (Appendix A.3, G.2).
- Bridge (Appendix E): c_i = sum_k f_hat[i+64k] e[i+64k] / (sum_k f_hat[i+64k] + eps) for i = 0..63, with learned 512-d bit embeddings, then 6 Transformer layers (RoPE) → memory M of shape 64 x 512 used by decoder cross-attention. No thresholding, so it is differentiable.
- Decoder: 6-layer AR Transformer (512 hidden, 8 heads, FFN 2048) over "modified SELFIES". Tokens are factorized into (part type, element, bond prefix, ring/branch order, hex digit) embeddings that are summed, plus a residual embedding for frequent canonical tokens. Effective vocabulary 43 tokens. Loss = CE + 0.1 * (1.0 L_elem + 0.2 L_bond + 0.2 L_ring + 0.2 L_branch), where each auxiliary term is an MSE between expected token counts under the softmax and target counts (Appendix F.2).
- Corruption-aware decoder pretraining (Sec. 3.2): bits are bucketed by training frequency (very rare / rare / mid / frequent). Bucket FN/FP rates come from training-data recall/precision and are min-max scaled into weights. With probability p_corr (ramped 0.3 → 0.6) draw k ~ clip(Poisson(k_max/2)), k_max = 24, then drop k on-bits and add k off-bits sampled by bucket weights (sparsity-preserving swap). Schedule: 5 clean epochs, 5 ramp epochs, then full corruption. 40 epochs, batch 448, lr 3e-4.
- Joint fine-tuning: encoder + bridge + decoder, lr 1e-5, 20 epochs, loss AR + fingerprint loss + auxiliary.
- Inference (Sec. 4.1, A.4, Appendix C): ground-truth formula given. Atom tokens of elements absent from the formula are masked, ring/branch tokens must be followed by a hex continuation, and element counts are not enforced. Beam search with beam 100 gives 100 candidates, reranked by formula distance D = sum over elements |n_a - m_a| (MS-BART protocol), with ties broken by log-probability. Exact match is defined on the full InChIKey (Sec. 4.1); Morgan 4096 is used for Tanimoto.

## Data

- Encoder pretraining: simulated spectra for about 790K molecules from Alberts et al. (2024). The spectra come from CFM-ID 4.0, ICEBERG and SCARF. The paper does not say which data these simulators were trained on. Public CFM-ID/ICEBERG/SCARF models are commonly trained on NIST-containing data, so these synthetic spectra may transitively encode NIST. This needs checking before any reuse; treat as a NIST risk for us.
- Decoder pretraining: the DiffMS 2.8M fingerprint-molecule corpus drawn from DSSTox, HMDB, COCONUT and MOSES (Sec. 4.1). HMDB is forbidden for us, so the pretrained decoder is unusable as-is. NPLIB1/MassSpecGym test molecules were removed (exact overlap only).
- Fine-tuning and evaluation: NPLIB1 and MassSpecGym with the DiffMS splits and exports (Appendix A.1). NPLIB1 test n = 819 (Table 12). MassSpecGym test: 17,556 unique spectra after alignment (Table 12).
- MassSpecGym main-table numbers use the released DiffMS MIST encoder checkpoint (see Limitations).

## Results

Table 2 (main comparison). Ground-truth formula given. CoRe-Gen: 100 beam candidates, formula-distance rerank, top-1/top-10. * = copied from benchmark/prior reports. † = uses the publicly released DiffMS MassSpecGym encoder checkpoint. Non-starred baseline rows appear to be copied from their papers as well. FOAM and DiffMS MassSpecGym rows come from the FOAM and DiffMS papers; note DiffMS MCES 18.45/14.73 here vs FOAM's recalculated 13.96/11.68.

| Model | Top-1 Acc. | Top-1 MCES | Top-1 Tani. | Top-10 Acc. | Top-10 MCES | Top-10 Tani. |
|---|---|---|---|---|---|---|
| NPLIB1 | | | | | | |
| Spec2Mol* | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MIST + NeuralDecipher* | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist* | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| CoRe-Gen | 21.49% | 5.57 | 0.57 | 35.42% | 4.03 | 0.67 |
| MassSpecGym | | | | | | |
| SMILES Transformer* | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| SELFIES Transformer* | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| Random Generation* | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| Spec2Mol* | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MIST + NeuralDecipher* | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| MIST + MSNovelist* | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| MS-BART | 1.07% | 16.47 | 0.23 | 1.11% | 15.12 | 0.28 |
| FOAM (DiffMS + PubChem) | 1.50% | 12.21 | 0.35 | 10.28% | 6.06 | 0.53 |
| DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |
| CoRe-Gen† | 20.02% | 16.09 | 0.40 | 22.45% | 13.90 | 0.47 |

Encoder alignment (Appendix B, Table 7, MassSpecGym; only the encoder checkpoint changes):

| Encoder | Top-1 Acc. | Top-1 MCES | Top-1 Tani. | Top-10 Acc. | Top-10 MCES | Top-10 Tani. |
|---|---|---|---|---|---|---|
| Independently trained (CoRe-Gen's own) | 1.23% | 15.19 | 0.26 | 2.67% | 13.69 | 0.32 |
| DiffMS released checkpoint | 20.02% | 16.09 | 0.40 | 22.45% | 13.90 | 0.47 |

Fingerprint quality on MassSpecGym (Table 6; BCE / cosine / Tanimoto): CoRe-Gen before pretraining 0.063 / 0.490 / 0.251; CoRe-Gen 0.048 / 0.561 / 0.322; MS-BART 0.079 / 0.470 / 0.213; DiffMS released checkpoint 0.044 / 0.623 / 0.464. Encoder pretraining effect (Table 3): NPLIB1 BCE 0.031 → 0.022, cosine 0.705 → 0.756; MassSpecGym BCE 0.063 → 0.048, cosine 0.490 → 0.561.

Ablations (Table 5, NPLIB1; top-1 / top-10 / top-1 Tanimoto): full 21.49 / 35.42 / 0.57; w/o joint fine-tune 19.54 / 29.92 / 0.56; w/o encoder pretraining 11.46 / 19.80 / 0.48; w/o corruption pretraining 14.77 / 23.93 / 0.53; w/o compositional SELFIES 18.19 / 26.86 / 0.55; w/o soft regularization 19.23 / 29.34 / 0.56; w/o rule-aware generation 19.17 / 28.57 / 0.56; w/o all three "exploit" parts 17.95 / 26.98 / 0.55; ground-truth fingerprint 82.91 / 87.30 / 0.94.

Predicted formulas instead of the ground truth (Appendix C.1, Tables 9-10). MSBuddy top-5 formulas, candidates reranked by minimum weighted formula distance to the five. MSBuddy accuracy: NPLIB1 top-1 82.42%, top-5 84.86%; MassSpecGym 49.93% / 57.69%.

| Dataset | Metric | Top-1 | Top-10 | Top-20 |
|---|---|---|---|---|
| NPLIB1 | Exact match | 13.94% | 28.45% | 30.58% |
| NPLIB1 | Tanimoto | 0.5134 | 0.6404 | 0.6592 |
| NPLIB1 | Scaffold match | 38.95% | 56.04% | 57.51% |
| MassSpecGym | Exact match | 4.88% | 14.53% | 16.97% |
| MassSpecGym | Tanimoto | 0.3567 | 0.4702 | 0.4954 |
| MassSpecGym | Scaffold match | 11.62% | 24.66% | 27.08% |

(MassSpecGym rows here presumably also use the DiffMS checkpoint; not stated.)

Other analyses (NPLIB1, ground-truth formula):
- Seeds (Table 11): NPLIB1 top-1 21.49 ± 0.29%, top-10 35.42 ± 0.40%. MassSpecGym† top-1 20.02 ± 0.26%, top-10 22.45 ± 0.30%. Three runs.
- Top-1 by max ECFP4 similarity of the truth to the training set (Table 14): <0.4: 2.3%; 0.4-0.6: 11.2%; 0.6-0.8: 21.9%; 0.8-0.9: 35.3%; >0.9: 36.4%.
- Murcko scaffold recovery (Table 15): top-1 44.20%, top-10 57.43%.
- Families, top-20 (Table 16): flavonoid (n=38) exact 60.53%, scaffold 76.32%; flavonoid glycoside (n=28) 53.57% / 71.43%; benzylisoquinoline alkaloid (n=3) 0% / 66.67%; steroid/triterpenoid saponin (n=5) 0% / 20%; overall (n=74) 51.35% / 70.27%.
- Library depletion (Table 17; 261 molecules; library loses the truth, same-scaffold molecules and ECFP4 >= 0.6 analogs; library baseline = formula filter + modified cosine). Depleted library vs CoRe-Gen: Tanimoto@1 0.312 vs 0.616, Tanimoto@10 0.338 vs 0.721, MCES@1 9.746 vs 5.044, MCES@10 8.765 vs 3.398, exact@1 0 vs 0.245, exact@10 0 vs 0.398, no-hit 0.502 vs 0.
- MetFrag on PubChem isomers vs CoRe-Gen top-20 (Table 18; 100 queries): scaffold@1 27.37% vs 42.00%, @10 51.58% vs 59.00%, @20 62.11% vs 62.00%; runtime about 2 h 30 min vs about 200 s; MetFrag completed 95/100.
- Speed (Table 4; 100 candidates per spectrum, RTX 4090): DiffMS about 160 s, MADGEN about 29 s, CoRe-Gen about 2 s.

## Limitations and caveats

- The MassSpecGym headline is not CoRe-Gen's own result. Swapping only the encoder takes top-1 from 1.23% (independently trained) to 20.02% (released DiffMS MIST checkpoint) (Table 7), and the 20.02% is the number in the main table and abstract. MassSpecGym-in-the-Wild (arXiv 2606.19624, Sec. 6.1) reports that this "MIST vDiffMS" checkpoint produces fingerprints "consistent with patterns of data leakage or contamination" that cannot be reproduced from the documented recipe, at least in batched mode. Its Table 3 greys it out: retrieval hit@1 46.42% vs 9.57% for vanilla MIST. Wild also documents a padding-mask bug in batched MIST inference that inflates fingerprint quality on MassSpecGym. The authors themselves could not reproduce the checkpoint (Appendix B). Treat CoRe-Gen's MassSpecGym 20.02% / 22.45% as likely inflated. The defensible MassSpecGym number is 1.23% / 2.67% top-1/top-10. The near-equal top-1 and top-10 under the DiffMS checkpoint (20.02 vs 22.45) is also unusual and consistent with a near-memorized condition. The "GT fingerprint" ablation (82.91% top-1) shows how much a leaky fingerprint would inflate results.
- NPLIB1 numbers use CoRe-Gen's own encoder, but NPLIB1 test molecules are close to training (CoRe-Gen Table 14: accuracy collapses to 2.3% when max train similarity is <0.4). Decoder pretraining excluded only exact test molecules, not analogs (Wild recommends Tanimoto >= 0.7 exclusion). Synthetic encoder pretraining covered 790K molecules; test-molecule exclusion was by overlap, and the simulators' own training splits are unspecified, which is the transitive-leakage route Wild Sec. 4.2 describes.
- Formula: the ground truth is used for element masking and the formula-distance rerank. The rerank does most of the work at top-1. With MSBuddy formulas, NPLIB1 top-1 falls 21.49 → 13.94%.
- Exact match uses the full InChIKey (stereo included), which is stricter than the first-block matching used by FOAM and by us. If applied as stated, CoRe-Gen's exact-match numbers would be conservative relative to first-block numbers. The paper does not discuss stereo handling, so the size of the effect is unknown.
- Baseline rows are copied from other papers with differing MCES implementations (DiffMS MCES 18.45 here vs 13.96 in FOAM).
- No code or checkpoints are linked.

## Relevance to CASMI

- What it predicts for us: on NP-like data with the formula known (NPLIB1), a well-trained fingerprint→SELFIES generator gets about 21% top-1 and 35% top-10 exact. Our formula is near-certain, so the MSBuddy-degraded numbers do not apply. These are NPLIB1 numbers with training-set neighbours of the test molecules; on genuinely novel scaffolds expect single digits (Table 14). Flavonoids and flavonoid glycosides (common in CASMI-like NP sets) are the easy case (top-20 exact about 54-61%).
- Usable as a candidate proposer merged into our pool: 100 candidates in about 2 s on a 4090 makes an AR SELFIES decoder the cheapest generator in this cluster. On a T4 in fp16 that is plausibly 5-10 s per query (our extrapolation, not measured). Our reranker would replace the formula-distance rerank, so we would exact-filter by formula and rerank spectrally.
- Cannot reuse weights: the decoder is pretrained on the HMDB-containing DiffMS corpus, encoder pretraining uses simulator outputs of unknown (possibly NIST) provenance, and no code is released anyway.
- Ideas to adopt in our own fingerprint-conditioned generator or inverse scorer: (1) the soft-probability bridge (modulo-64 chunk pooling of all 4096 bits) instead of thresholded bit tokens, which allows end-to-end fine-tuning; (2) frequency-bucketed swap corruption calibrated on training-set precision/recall; (3) factorized SELFIES embeddings and expected-count auxiliary losses; (4) a hard element mask during decoding, which we can tighten to full per-element count budgets since our formula is known. The ablation ranks encoder quality first (no encoder pretraining: 21.49 → 11.46%).
- No scaffold or seed conditioning, so it cannot directly exploit our retrieved near-neighbours except by reranking.

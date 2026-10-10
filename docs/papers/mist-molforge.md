# MIST + MolForge: One Small Step with Fingerprints, One Giant Leap for De Novo Molecule Generation from Mass Spectra

| | |
|---|---|
| Authors, venue, year | Neng Kai Nigel Neo, Lim Jing, Ngoui Yong Zhau Preston, Koh Xue Ting Serene, Shen Bingquan (DSO National Laboratories, Singapore); AI4Mat workshop at NeurIPS 2025 (arXiv comment); arXiv v1 6 Aug 2025, v2 7 Aug, v3 4 Sep, v4 3 Nov 2025 (latest as of 2026-10-09) |
| Links | arXiv 2508.04180 (https://arxiv.org/abs/2508.04180). The authors released no code of their own; they used MIST (https://github.com/samgoldman97/mist/tree/main_v2), the DiffMS MIST checkpoints (Zenodo 15122968) and MolForge (https://github.com/knu-lcbc/MolForge; GitHub reports license NOASSERTION). Corrected re-implementation by MassSpecGym in the Wild: https://github.com/harrylaucngd/MIST-MolForge |
| Full text | [full/mist-molforge.md](full/mist-molforge.md) |
| Task | de novo generation (two-stage spectrum → fingerprint → SMILES) |
| Input → output | MS/MS spectrum with peak formula annotations (+ formula, used by MIST) → MIST 4096-bit Morgan fingerprint probabilities → thresholded on-bit indices → MolForge beam search → top-10 SMILES |

## Claim in one paragraph

The pipeline chains the DiffMS-released MIST spectrum-to-fingerprint encoder with MolForge, a transformer that translates fingerprint on-bit indices into SMILES. MolForge is trained on the roughly 2.8M-molecule DiffMS decoder corpus. MIST probabilities are binarized with a "prior-adjusted" threshold (t = 0.172, chosen so that 1.09% of bits are on, matching the training-set on-bit rate). The paper claims 30.97% top-1 / 40.04% top-10 exact match on the MassSpecGym formula-known de novo task, about 10x DiffMS (Table 1, v4). **The headline number is invalid.** MassSpecGym in the Wild (arXiv 2606.19624, Sec. 6.1, Table 4/Table 9) traces it to the released MIST (vDiffMS) checkpoint used in batched inference with a padding-mask bug. Wild's leakage-like fingerprints could not be reproduced from the documented recipe. With a corrected, data-safe MIST and single-spectrum inference, MIST + MolForge scores 10.73% top-1 / 14.48% top-10 (re-implementation). That is still a strong result, above DiffMS and below FRIGID.

## Method

- Encoder (Sec. 3.1, App. B): the pretrained MassSpecGym MIST models from DiffMS (Zenodo 15122968). These are used as-is with peak formula annotations, and the output of `test_step` is collected as fingerprint probabilities. They are not retrained. Sec. 4.2: removing peak annotations lowers MIST fingerprint Tanimoto from 0.731 to 0.627.
- Thresholding (Sec. 3.2, 4.4): bits >= t are passed as index tokens. t = 0.5 (fixed) or t = 0.172 (prior-adjusted: the on-bit fraction of the MassSpecGym training-set fingerprints is 1.09%, and t is set to the logit value at that top-1.09% quantile; the paper says this uses no test labels).
- Decoder (Sec. 3.2, App. B): MolForge encoder-decoder transformer, input = sorted on-bit indices of a 4096-bit Morgan r=2 fingerprint (RDKit), output = SMILES tokens. The SentencePiece tokenizer is retrained on the extra data. Training: lr 5e-4, batch 128, 6 epochs, about 3 days on one A40.
- Decoding: beam search, beam size 10, top-k by cumulative log-probability (Sec. 3.2, App. B). There is no formula constraint on the decoder, and the paper does not say whether invalid or formula-mismatched outputs are filtered.
- No end-to-end finetuning. Wild App. A.1.2 also notes that "end-to-end joint finetuning ... was observed to degrade performance" in its re-implementation.

## Data

- Evaluation: MassSpecGym de novo, formula-given ("bonus") track (App. A). The paper mentions no additional filtering. Wild's re-implementation drops 474 test spectra with atoms outside {C, O, P, N, S, Cl, F, H} (17,082 spectra, 2,905 molecules) for its Table 6 experiments.
- Decoder training: the DiffMS "combined" corpus from DSSTox, **HMDB**, COCONUT and MOSES, about 2.8M unique compounds, "does not include any molecules in the test set" (Sec. 3.2-3.3). v1-v3 say about 2M in Table 2. **Forbidden-data flag: HMDB.** The paper's decoder is unusable for us. Wild (Sec. 4.1, App. A.1, Table 5) shows this corpus contains many close analogs of MassSpecGym test molecules: 2,174 molecules at Tanimoto > 0.8 and 22,504 at > 0.6 in a 2.5M sample of the same source mix.
- Encoder: the DiffMS MIST trained on MassSpecGym. Wild Sec. 6.1.2 flags this checkpoint as unreproducible, with fingerprint predictions "consistent with patterns of data leakage or contamination", at least in batched mode.

## Results

As claimed by the paper (v4 Table 1; MassSpecGym, true formula given; MIST+MolForge with beam 10; MADGEN and DiffMS rows copied from those papers):

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tanimoto | Top-10 Acc | Top-10 MCES | Top-10 Tanimoto |
|---|---|---|---|---|---|---|
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |
| MIST+MolForge, t=0.5 | 28.27% | 14.72 | 0.64 | 36.11% | 10.69 | 0.70 |
| MIST+MolForge, t=0.172 | 30.97% | 12.38 | 0.68 | 40.04% | 8.63 | 0.74 |

Decoder ablation (v4 Table 2; t = 0.172 for the MIST rows):

| MolForge training set | Input FP | Top-1 Acc | Top-1 Tan | Top-10 Acc | Top-10 Tan |
|---|---|---|---|---|---|
| Combined DiffMS (~3M) | From MIST | 30.97% | 0.68 | 40.04% | 0.74 |
| Combined DiffMS (~3M) | Ground truth | 46.00% | 0.89 | 59.28% | 0.93 |
| MassSpecGym (~17k) | Ground truth | 0.00% | 0.18 | 0.00% | 0.19 |

Also from the paper: MolForge's top-1 output has higher Tanimoto to the truth than its input thresholded fingerprint for 27% (t = 0.5) and 36% (t = 0.172) of the test set (Sec. 4.3, Fig. 3).

Version history (checked from the arXiv abstracts and the v1 and v3 PDFs on 2026-10-09):
- v1-v3 headline: "top-1 28% / top-10 36%". This is the t = 0.5 setting, reported as 28.27% / 14.72 / 0.70 top-1 and 36.11% / 10.69 / 0.74 top-10.
- v4 headline: 31% / 40% via the added prior-adjusted threshold. The t = 0.5 top-1 Tanimoto is restated as 0.64 and top-10 as 0.70.
- There is no erratum, withdrawal or post-Wild version. v4 (Nov 2025) is the latest as of 2026-10-09.

Corrected numbers from MassSpecGym in the Wild (arXiv 2606.19624). These are not from this paper. Wild re-implemented the pipeline (†), with a MolForge decoder, threshold 0.172, MassSpecGym formula-known de novo task:

Wild Table 4 / Table 9:

| Setting | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan | MIST fingerprint Tanimoto |
|---|---|---|---|---|---|---|---|
| MIST + MolForge† (corrected) | 10.73% | 22.15 | 0.37 | 14.48% | 17.88 | 0.41 | 0.457 |
| MIST + MolForge† (inflated, batch size = 24) | 31.75% | 12.30 | 0.68 | 40.55% | 9.80 | 0.74 | 0.812 |

- The inflated row reproduces the paper's claim using the vDiffMS checkpoint with batched inference. "Corrected" uses single-spectrum inference with a data-safe MIST (Sec. 6.1.2).
- Wild's appendix SKILL text gives different inflation figures: "Tanimoto similarity inflates from 0.37 to 0.52; de novo Top-1 inflates by ~17 pp; retrieval Top-1 inflates from 10.73% to 28.50%". These are inconsistent with its own Table 4. Prefer Table 4.
- Wild Table 3 (retrieval, formula known): MIST+MolForge (generative retrieval)† has hit@1 39.09%. It is greyed as invalid.
- Wild Table 6: MolForge decoders retrained on 2.5M/10M/50M corpora with progressively stricter test exclusion, all paired with the same corrected MIST. Acc@1 / Acc@10 ranges from 14.1% / 16.7% (10M, test molecules included) to 7.8% / 11.5% (2.5M, Tanimoto < 0.6 exclusion). At 50M it is 11.1-12.7% top-1 regardless of exclusion.

## Limitations and caveats

- The headline is an artefact. The encoder was a reused checkpoint whose batched outputs were inflated: mean MIST fingerprint Tanimoto was 0.812 inflated vs 0.457 corrected (Wild Table 4). This paper's own reported MIST Tanimoto of 0.731 with annotations is likewise far above what a clean MassSpecGym MIST achieves. The paper neither audits the checkpoint nor runs single-spectrum inference.
- The decoder corpus contains HMDB and many close analogs of test molecules. Test exclusion was by molecule identity only. Wild shows accuracy depends on near-analog exposure (Fig. 2, Table 6).
- No formula constraint is applied in decoding. Exact-match counts are by InChI (App. A.2), and whether stereo is stripped is not stated.
- Workshop paper with a single run, no confidence intervals and no released code.

## Relevance to CASMI

- Valid takeaways (from the corrected numbers): a fingerprint → SMILES transformer decoder trained on millions of molecules, fed a decent MIST fingerprint, achieves about 10-12% top-1 / 12-15% top-10 exact match on MassSpecGym with the formula known (Wild Tables 4, 6, 9). That is several times DiffMS and cheap at inference (beam 10). With ground-truth fingerprints, MolForge reaches 46% / 59% (Table 2 here, though with an HMDB-containing near-analog corpus). Decoder quality is therefore high, and the encoder is the bottleneck.
- What it predicts for us: if our inverse model's fingerprint is as good as a clean MIST, a MolForge-style decoder trained on allowed corpora (PubChem/COCONUT/LOTUS, no HMDB) could add a meaningful number of exact hits to the candidate pool. Our reranker would then need to place them. Our queries are NP-heavy, and MassSpecGym results may not transfer.
- Adoptable pieces:
  - The prior-adjusted threshold (set t so the on-bit rate matches the training prior), a free, leakage-safe trick for any fingerprint → structure decoder.
  - Beam search over on-bit tokens.
  - Wild's data-safe 2.5M and 50M pretraining sets (MassSpecGym test analogs at Tanimoto >= 0.7 removed). The 2.5M set is drawn from DSSTox/HMDB/COCONUT/MOSES and so contains HMDB, which makes it forbidden. The 50M set is ZINC20 + UniChem; check whether UniChem includes HMDB/NPAtlas sources before use.
- Not adoptable: the paper's decoder (HMDB) and the vDiffMS MIST checkpoint (suspect). MolForge's license is unclear (NOASSERTION on GitHub).
- T4 feasibility: a single transformer beam search is far cheaper than 100-sample diffusion. It is plausible on a T4 in fp16, but the paper reports no inference timing.

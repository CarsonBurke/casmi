# MetGenX: Structure-informed deep generation enables de novo metabolite annotation in untargeted metabolomics

| | |
|---|---|
| Authors, venue, year | Hongmiao Wang, Haosong Zhang, Zheng-Jiang Zhu (Shanghai Institute of Organic Chemistry, CAS); Nature Communications 17:5426, 2026 (received 2025-07-22, published 2026-04-20) |
| Links | DOI https://doi.org/10.1038/s41467-026-72149-6 ; code https://github.com/ZhuMetLab/MetGenX (CC BY-NC-ND 4.0); weights and database https://doi.org/10.5281/zenodo.18907370 |
| Full text | [full/metgenx.md](full/metgenx.md) |
| Task | de novo generation (template/analog-conditioned), plus "database-restricted" candidate ranking |
| Input → output | MS/MS spectrum + molecular formula → retrieved structure templates (via spectral similarity) → SMILES candidates (formula-constrained beam search) → LightGBM-reranked list |

## Claim in one paragraph

MetGenX recasts spectrum-to-structure as structure-to-structure. It embeds the query spectrum with Word2Vec over peak and neutral-loss tokens and retrieves up to 10 library spectra with cosine >= 0.4. A transformer decoder then generates SMILES conditioned on the retrieved molecules' SIRIUS fingerprints, formulas and formula differences, with formula-constrained beam search (beam 128). Because the generator conditions on structures rather than spectra, it can be pretrained on 2.17M structures (template -> target) and fine-tuned on spectra. The paper reports two modes: "database-restricted", where candidates come from a 0.52M-structure database with the query formula and are scored by the generator, and "database-free". On a NIST20 test set the headline is 55.9% top-1 database-restricted and 21.7% top-1 database-free. On MassSpecGym (retrained without NIST), with formula constraint and no reranker, it reports 2.50% top-1 / 4.62% top-10 de novo (SI Table 2) and 18.34% hit@1 in retrieval mode (SI Table 1).

## Method

- Template search (Methods (1); SI Table 4):
  - Peaks below 1% relative intensity are dropped, keeping the top 100 peaks.
  - Neutral losses below 200 Da are computed.
  - Tokens are "peak@68.05" and "nl@18.01", embedded with Word2Vec (CBOW, dim 512, window 600, trained on 338,159 NIST20 spectra).
  - The spectrum vector is W_s = sum over peaks of W_t * I^0.5 (Eq. 1).
  - Search uses a Faiss inner-product index on L2-normalised vectors, with at most 10 templates per query at cosine >= 0.4. In the paper's tests, 92.5% of NIST test spectra and 97.7% of biological spectra get at least one template (Fig. 3b, Fig. 4b).
  - Word2Vec was chosen over modified cosine, DreaMS, spectral entropy, MSBert and MS2DeepScore mostly for speed, at "comparable" template-target structural similarity (SI Fig. 1; figure-only).
- Template encoding: a 3898-dim vector per template, made of the 3878-bit SIRIUS fingerprint, a 10-dim element-count formula vector and a 10-dim formula difference (template minus query). The vectors are concatenated across templates.
- Generator: a 3-layer MLP (2048-1024-512) maps the features to 512-d, which are pooled. A 6-layer transformer decoder (8 heads, FFN 1024) generates character-level SMILES whose atom tokens carry implicit-H counts (e.g. "C@3"), so the formula can be checked during decoding. Formula-constrained beam search (beam k = 128) blocks tokens that exceed the allowed composition; invalid outputs and formula mismatches are discarded. The model score is the normalised sum of token probabilities.
- Database-restricted mode: candidates with the query formula are taken from the 0.52M background database and scored by the generator ("the next token was generated based on the given candidates"). In effect this is generator-likelihood ranking of formula-matched database candidates.
- Reranker: LightGBM lambdarank (ndcg@10) with 12 features:
  - max, mean and min Tanimoto of the candidate to the templates;
  - max, mean and min spectral similarity of the query to the templates;
  - template count;
  - model score and candidate rank;
  - NP score, molecular complexity and SMILES length.
  It is trained on candidates generated for training and validation spectra. The true structure's own spectrum is allowed as a template, with its similarity randomised to 0.7-1.0.
- Training: pretraining on 2.17M structures. Templates are retrieved from the 0.52M background set by RDKit Tanimoto >= 0.4, excluding the target itself; the run took 33 epochs at lr 0.01 with warmup 400. Fine-tuning on NIST20 spectra took 4 epochs at lr 5e-5 with batch 32. Hardware: 4 x RTX 4090. Ablations (SI Fig. 5, figure-only) show that pretraining and real template search both matter.

## Data

- **Forbidden-data flags**: the pretraining set includes **HMDB and NIST20** structures (the 0.52M "metabolites and natural products" set from COCONUT, HMDB, NIST20 and GNPS, plus 1.76M PubChem). Fine-tuning, Word2Vec training and template libraries are **NIST20** MS/MS (positive, Orbitrap, 23,213 compounds after merging CEs). The released Zenodo weights and database are therefore unusable for us as-is. The MassSpecGym variant was pretrained on DiffMS's structure set, which includes **HMDB** (plus DSSTox, COCONUT, MOSES), so it is also tainted.
- NIST20 test set: 1500 [M+H]+ merged spectra chosen at random by compound, with structures removed from both pretraining and fine-tuning ("structure-disjoint" by identity, not by scaffold or MCES). 1388 of them got templates. There is also a negative-mode NIST test of 653 spectra (576 with templates).
- Biological data: in-house Orbitrap Exploris 480, level-1 identified spectra from cells, brain, liver, plasma and urine (1720 positive, 2417 negative). Only metabolites present in the background database were kept. Raw data are on MassIVE: MSV000097913 and MSV000101078 (spike-in).
- MassSpecGym: standard MCES split. Templates come from MassSpecGym train only; spectra are not merged.

## Results

All accuracies are InChIKey first-block matches, i.e. stereo ignored, which matches our metric. Top-N is computed only over spectra that retrieved at least one template unless stated (the coverage caveat applies).

NIST20 positive test (n = 1388 with templates; Sec. "The performance evaluation"; values quoted in text, plots in Fig. 3; formula = true formula):

| Mode | top-1 | top-3 |
|---|---|---|
| Database-restricted (0.52M DB), before rerank | 48.9% | 71.8% |
| Database-restricted, after LightGBM rerank | 55.9% | 76.1% |
| Database-free, after rerank | 21.7% | 35.0% |

In database-free mode, 75.0% of top-3 candidates had "high structural similarity" to the target (Fig. 3f; figure-only for the curve). The mean max Tanimoto of the best template to the target is 0.65, and the mean over all templates is 0.43 (SI Fig. 6f). When the best template's structural similarity exceeds 0.71, correct generation is much more likely (TPR 0.60, FPR 0.33).

NIST20 negative test, using the generator trained on positive mode with no retraining (n = 576): database-restricted 49.7% top-1 / 75.4% top-3; database-free 22.9% / 37.7% (Fig. 5b,c text).

Biological samples, database-restricted, true formula given, all tools on the same 0.52M DB:
- Positive mode (n = 1681 of 1720 annotated): 68.5% top-1, 89.2% top-3. Top-3 is 81.0% for ICEBERG (retrained on the same data) and 57.4% for MetFrag (Fig. 4 text). By adduct, top-3 is [M+H]+ 90.5%, [M-H2O+H]+ 76.8%, [M+Na]+ 60.0%.
- Negative mode (2319 of 2417): 60.7% top-1, 82.5% top-3. Top-3 is 71.2% for ICEBERG, 77.5% for MSNovelist, 60.4% for MS-FINDER, 57.4% for MetFrag and 53.0% for CFM-ID.
- Spike-ins: 76.8% / 92.1% top-1/top-3 in liver (177 compounds) and 74.1% / 89.2% in plasma (166).
- Versus MetDNA3: coverage 84.2% vs 68.1%, top-3 accuracy 78.1% vs 84.4%.

MassSpecGym, retrained without NIST but with HMDB-containing pretraining (see Data), no reranker; baselines copied from MassSpecGym and DiffMS papers:

SI Table 1, "database-restricted", constrained to MassSpecGym's candidate lists. The paper does not state whether these are the mass-based or formula-based lists, but the mode is formula-matched by design:

| Model | Hit@1 | Hit@5 | Hit@20 | MCES@1 |
|---|---|---|---|---|
| Random | 3.06% | 11.35% | 27.74% | 13.87 |
| DeepSets | 4.42% | 14.46% | 30.76% | 15.04 |
| Fingerprint FFN | 5.09% | 14.69% | 31.97% | 14.94 |
| DeepSets + Fourier | 6.56% | 16.46% | 33.46% | 14.14 |
| MIST | 9.57% | 22.11% | 41.12% | 12.75 |
| MetGenX | 18.34% | 31.39% | 48.43% | 11.89 |
| MetGenX-Full (no 0.4 template threshold; top-10 templates always) | 17.85% | 30.30% | 48.31% | 11.98 |

SI Table 2, database-free de novo generation. MetGenX is formula-constrained, so the true formula is given, as it is for DiffMS and MADGEN in the same table. Beam 128, ranked by model score with no reranker, top-1 and top-10 reported:

| Model | Top-1 acc | Top-1 MCES | Top-1 Tani | Top-10 acc | Top-10 MCES | Top-10 Tani |
|---|---|---|---|---|---|---|
| SMILES Transformer | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 |
| MIST + MSNovelist | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 |
| SELFIES Transformer | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 |
| Spec2Mol | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 |
| MIST + Neuraldecipher | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 |
| Random Generation | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 |
| MetGenX | 2.50% | 20.92 | 0.22 | 4.62% | 17.33 | 0.28 |
| MetGenX-Full | 2.22% | 20.65 | 0.22 | 4.25% | 17.18 | 0.28 |

The MetGenX row covers only spectra with templates at threshold 0.4, and the paper does not state that fraction for MassSpecGym. MetGenX-Full covers all spectra.

## Limitations and caveats

- The headline NIST and biological numbers are close to retrieval: the "database-restricted" mode ranks formula-matched structures from a 0.52M database that contains the answer (biological evaluation kept only metabolites present in that DB). NIST "structure-disjoint" means identity-disjoint only, so close analogs of test compounds are in the template library. That is exactly why templates work, and the performance depends on analog availability (top-1 accuracy rises strongly with template similarity; SI Fig. 6).
- The pretraining set includes NIST20 and HMDB structures. Test structures were removed from it, but the background DB is reused as the template source in pretraining. The comparison tools used their own pretrained models, and some (CFM-ID, MetFrag, MS-FINDER) were not retrained on NIST, so the comparison is not apples-to-apples.
- Top-N is reported over spectra with templates (coverage of 92.5% / 97.7% / unknown on MassSpecGym). MetGenX-Full addresses this on MassSpecGym with a small drop.
- On MassSpecGym (MCES split, no near analogs) it is roughly on par with DiffMS: higher exact match (2.50% vs 2.30% top-1) but worse MCES and Tanimoto (top-1 MCES 20.92 vs 18.45). Its large advantage is specific to analog-rich settings.
- Most per-condition breakdowns (ablations, template-number effects, chemical-class accuracy) are figure-only. The license is CC BY-NC-ND (non-commercial, no derivatives).

## Relevance to CASMI

- Conceptually this is the closest published method to the "seed/scaffold-conditioned analog generation around retrieved candidates" idea. Our top-20 retrieval candidates (median nearest Tanimoto 0.64 to the truth for the pub C3 truths missing from our pool; ABLATIONS.md "Repair reach") are almost exactly MetGenX's operating regime: its mean best-template Tanimoto is 0.65. Its accuracy rises sharply when the best template exceeds Tanimoto 0.71.
- Adoptable design pieces, reimplemented on allowed data:
  - Condition a SMILES decoder on a set of template fingerprints plus the query formula and formula differences.
  - Use implicit-H-annotated SMILES tokens with formula-constrained beam search, so every output has the right formula.
  - Pretrain template-to-target on a large allowed structure set (e.g. PubChem/COCONUT pairs selected by Tanimoto >= 0.4), with no spectra needed. Fine-tune on allowed spectra.
  - Use the reranker features: similarity of the candidate to the templates, and NP score.
  For us the templates would be our retrieved candidates, not spectral-library hits, and generated candidates would go into our existing reranker.
- What it predicts for us: with true formula and good analog templates, de novo exact-match of roughly 20% top-1 / 35% top-3 (NIST database-free). Without close analogs (MassSpecGym), about 2.5% top-1 and 4.6% top-10. Our setting (NP-heavy, 0.64 median nearest similarity) probably falls between these, so a plausible expectation is a meaningful number of new correct structures for queries whose truth is absent from our candidate pool. This is an inference, not a measured number.
- Not adoptable as-is: the released weights and template DB are trained on NIST20 and HMDB (forbidden), and the MassSpecGym variant uses DiffMS's HMDB-containing pretraining set. The code (CC BY-NC-ND 4.0) can be read for reference, but the license forbids derivatives, so reimplement rather than modify.
- Compute: no inference timings are stated. The generator is small (512-d, 6-layer decoder); beam 128 with per-step formula checks should be T4-feasible per query, but the cost is unmeasured.

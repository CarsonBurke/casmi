# SiTGen: Large-scale in silico spectral library supplies scalable structural priors for de novo molecular generation

| | |
|---|---|
| Authors, venue, year | Yingbin Xiang, Jie Hong, Ting Jiang (corresponding), Wei Xu (Beijing Institute of Technology; Kunshan Nier Precision Instrumentation). Research Square preprint (not peer reviewed), v1 posted 2026-08-13 |
| Links | DOI 10.21203/rs.3.rs-10484307/v1; PDF https://www.researchsquare.com/article/rs-10484307/latest.pdf; code https://github.com/Bitsinb/SiTGen; data and checkpoint https://huggingface.co/datasets/ybxiang/SiTGen |
| Full text | [full/sitgen.md](full/sitgen.md) (main text plus the Supplementary Information .docx) |
| Task | de novo generation (retrieval-augmented: retrieve, rerank, then reference-conditioned generation) |
| Input → output | [M+H]+ MS/MS spectrum + precursor mass + known molecular formula + up to 5 reranked reference structures (SMILES) → beam-searched SMILES |

## Claim in one paragraph

SiTGen uses a CFM-ID 4.0-predicted spectral library of 862,963 structures only as a *search index for reference structures*, not as generator training data. For each query it first searches the experimental training library with Flash Entropy Search. If the best entropy similarity is below 0.75, it searches the in silico library instead (5,000-candidate pool), reranks those hits with a LightGBM ranker (peak, neutral-loss, precursor-error and formula-difference features), and passes the top 5 reference SMILES to a 60M-parameter encoder-decoder Transformer. The decoder has one cross-attention over the references and one over the spectrum in every layer, and the formula is also an input. On the MassSpecGym test set it reports 9.48% top-1 and 18.74% top-10 exact-structure accuracy with the formula given (Table 1). That is about 4x the best baseline in the same table (MetGenX 2.50% / 4.62%). The paper's own interpretation is that the gain comes from reference coverage: reranking raises the share of queries with at least one reference at Tanimoto >= 0.6 from 4.4% to 34.3%.

## Method

- **Pipeline (Sec. 2.2, Fig. 1A):** (1) Flash Entropy Search against the experimental library (MassSpecGym training spectra), m/z tolerance 0.01 Da. If the top entropy similarity is >= 0.75, that hit's structure is the reference. The 0.75 threshold was chosen by self-retrieval on the training set (Supp. Fig. 1C). (2) Otherwise, Flash Entropy Search ("hybrid search", entropy threshold 0.1, Supp. Table 8) retrieves a 5,000-candidate pool from the in silico library. (3) The LightGBM reranker reorders the pool, and the top references go to the generator: top 5 in training (Sec. 2.3); "Final candidates 10" in Supp. Table 8; `max_references: 5` in the repo's `configs/inference.json`.
- **Reranker (Sec. 2.2.2, Supp. Tables 4-8):** LightGBM ranker (README: LambdaRank) with graded labels: 2 if Tanimoto >= 0.8, 1 if 0.6-0.8, 0 if < 0.6. It uses 49 features: matched-peak counts and ratios in low/mid/high bins, the same features for neutral losses, 22 elemental-difference features (signed and absolute difference per element), 4 DBE features and 3 precursor-error features. Training pairs come from MassSpecGym train and validation queries (22,755 training and 3,184 validation queries, one representative spectrum per structure). Each query gets up to 10 positives (Tanimoto >= 0.6) and up to 25 negatives: 5 "high" (high entropy score but Tanimoto < 0.3), 5 random, and 5 "m/z" (precursor-close), with formula-similar negatives also described in the main text. The hyperparameters are learning rate 0.03, 3,000 rounds, early stopping at 150, and 31 leaves. The reranker is the step that turns the noisy in silico hits into useful references.
- **Generator (Sec. 2.2.3, Supp. Tables 1-2):** encoder-decoder Transformer with d_model 512, 6 encoder and 6 decoder layers, 8 heads, d_ff 2048, GELU, Pre-LayerNorm and dropout 0.1, for 60,124,713 parameters in total. Spectrum encoding: up to 100 peaks. Each peak is a sinusoidal m/z encoding (wavelength constant 1000) plus an MLP intensity embedding. A precursor token is prepended. The formula is an 11-dimensional feature vector projected into the model, and Supp. Table 2 lists a "molecular-formula projection" next to the SMILES embedding. Each reference SMILES is embedded as tokens plus positions, passed through a 3-layer "reference Transformer encoder" (RefLayer), then flattened and concatenated across references along the sequence axis. Each decoder layer runs masked self-attention, then cross-attention to the references, then cross-attention to the spectrum, then the FFN. Tokens come from a 41-token character-level SMILES vocabulary, max length 150. Decoding uses beam search with max length 100; beam width is not stated in the paper, but the repo config uses `beam_width: 10`. The candidate ranking is the beam order.
- **Training (Sec. 2.3, Supp. Table 3):** two stages. Stage 1 is structure-only pretraining on 4M MassSpecGym molecules, excluding molecules with MCES < 2 to any test molecule. Each target is paired with up to 20 reference structures from the same structure DB at Morgan-2048 Tanimoto >= 0.6, and a fixed number is sampled per iteration. In this stage the generator learns "reconstruct the target from formula plus similar references", without spectra. Supp. Table 3 says only the decoder and reference encoder are trained in pretraining. Stage 2 fine-tunes on MassSpecGym train/val spectra, with references retrieved from the in silico library, reranked and truncated to the top 5; any reference identical to the target is excluded. The loss is token cross-entropy with teacher forcing, AdamW, OneCycleLR and bfloat16 mixed precision. The main text and Supp. Table 3 disagree on hyperparameters. Main text: pretraining batch 128 for 30 epochs; fine-tuning batch 64, LR 1e-6, early stopping patience 5, stopped at epoch 17. Supp. Table 3: pretraining batch 64 for 20 epochs; fine-tuning batch 32, at most 40 epochs, patience 10. Hardware was one RTX 5090.
- **Formula:** required. The authors list "requires a known molecular formula" as a limitation (Sec. 4). The formula is used both by the reranker (elemental-difference features) and by the generator. For the PRM set, formulas came from SIRIUS 6.3.3.0.

## Data

- **Benchmark:** MassSpecGym, official MCES split, used without reassignment (Data availability). Preprocessing removes peaks within 1.5 Da of the precursor, drops peaks below 0.01 relative intensity, and keeps the top 100 peaks. The reranker evaluation reports "17,759 MassSpecGym test spectra" (Sec. 3.1). This does not match the commonly cited MassSpecGym test size (17,556 spectra per MassSpecGym; see [massspecgym.md](massspecgym.md)), and the paper does not explain the difference. The Table 1 test-set size is not stated separately.
- **In silico library:** 1M "molecules of biological and environmental origin" from the MassSpecGym molecule collection, citing Kretschmer et al. for the set (Sec. 2.1). After RDKit standardization, stereo removal, MW <= 1000, element filter C,H,O,N,P,S,F,Cl,Br,I,Si, and removal of exact test-set overlaps, 862,963 structures remain. Spectra were predicted with CFM-ID 4.0 (locally run, [M+H]+ only) at 10/20/40 eV and merged into one spectrum per molecule. Mean cosine between predicted and experimental spectra for 1,000 shared structures is 0.3413 (Supp. Fig. 1D).
- **Forbidden data flag: HMDB (indirect).** The MassSpecGym 1M biological/environmental set comes from Kretschmer et al.'s "biomolecular structures" union. Per Kretschmer et al. (Nat. Commun. 2025, Methods; checked in the Europe PMC full text PMC11718084), that union combines KEGG, ChEBI, **HMDB**, YMDB, PlantCyc, MetaCyc, KNApSAcK, UNPD, MaConDa, HSDB, Super Natural II, COCONUT, NORMAN and PubChem subsets. So SiTGen's in silico library, and therefore the references seen during fine-tuning, contain HMDB-sourced structures. I did not check the provenance of the 4M pretraining set (MassSpecGym's "4 million molecules spanning a diverse range of chemical classes"). The released library and checkpoint should be treated as unusable for us as-is. NIST, NPAtlas and NPASS are not mentioned.
- **External sets:** (a) the 300-compound PFAS benchmark from MSGo (Yu et al., Nat. Mach. Intell. 2025), with 1 structure in SiTGen training data. (b) 100 Orbitrap PRM spectra (HCD 20/25/30/35 eV) of 25 psychoactive standards acquired in-house; 5 of the 25 structures are in the training data. The supplementary spreadsheet shows these 25 are all **fentanyl analogues**, a single congeneric series.

## Results

All results are in-paper. Conditioning for every SiTGen number: true formula given; up to 5 reranked references from the experimental library (if entropy >= 0.75) or the CFM-ID in silico library; beam search (beam width 10 per repo config; not stated in paper), ranked by beam order. No oracle scaffold. Baseline rows are **copied** from other papers (Reference column), not rerun.

**MassSpecGym test set, Table 1** (MCES split; formula given to SiTGen. For the copied baselines, the conditioning is whatever their source papers used. DiffMS/MADGEN rows from Bohde et al. 2025 are the formula-given DiffMS-paper numbers.)

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tanimoto | Top-10 Acc | Top-10 MCES | Top-10 Tanimoto | Numbers from |
|---|---|---|---|---|---|---|---|
| SMILES Transformer | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 | MassSpecGym (Bushuiev 2024) |
| MIST + MSNovelist | 0.00% | 45.55 | 0.06 | 0.00% | 30.13 | 0.15 | MassSpecGym |
| SELFIES Transformer | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 | MassSpecGym |
| Spec2Mol | 0.00% | 37.76 | 0.12 | 0.00% | 29.40 | 0.16 | DiffMS (Bohde 2025) |
| MIST + Neuraldecipher | 0.00% | 33.19 | 0.14 | 0.00% | 31.89 | 0.16 | DiffMS |
| Random Generation | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 | DiffMS |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 | DiffMS |
| DiffMS | 2.30% | 18.45 | 0.28 | 4.25% | 14.73 | 0.39 | DiffMS |
| MetGenX | 2.50% | 20.92 | 0.22 | 4.62% | 17.33 | 0.28 | Wang et al. 2026 |
| **SiTGen** | **9.48%** | **14.24** | **0.35** | **18.74%** | **10.48** | **0.45** | this work |

The row-to-source grouping of the Reference column is inferred from the PDF layout. The prose (Sec. 3.1) gives SiTGen MCES as 14.27 / 10.47, which differs slightly from the table's 14.24 / 10.48. The 9.48% / 18.74% accuracy figures are confirmed in the abstract, Sec. 1, Sec. 3.1 and Table 1.

**Reference quality and the reranker** (Sec. 3.1, Sec. 3.2, Supp. Fig. 2D; MassSpecGym test, 17,759 spectra as stated):

| Setting | Mean top-1 reference Tanimoto | Mean best-of-5 Tanimoto | Total retrieval time |
|---|---|---|---|
| In silico retrieval, entropy order (before rerank) | 0.121 | 0.188 | 1.3 min |
| After LightGBM rerank of a 5,000-candidate pool | 0.280 | 0.367 | 53 min |

- Share of queries with at least one reference at Tanimoto >= 0.6: 4.4% before reranking, 34.3% after (Sec. 3.2, Sec. 4; Supp. Fig. 2D).
- Reranking gains "plateaued beyond 3,000 candidates"; 5,000 was used anyway (Sec. 3.1).

**Ablations: with vs without references, and reference quality and count.** The paper gives **no numeric values** for these; they appear only in raster figures:
- Reference source (Fig. 3D): references from the reranked in silico library gave higher generation accuracy than references restricted to the experimental training library. Values are in the figure only.
- Reference similarity (Fig. 3E): accuracy was higher when the maximum reference Tanimoto exceeded 0.6. Values in the figure only.
- Reference count (Fig. 3C): accuracy rose from 1 to 5 references, with little gain beyond 5 at higher inference cost. Values in the figure only.
- In silico usage strategy (Supp. Fig. 3): (i) experimental training-set references only, (ii) in silico spectra used for pretraining, (iii) in silico retrieval plus rerank. Pretraining on predicted spectra "did not adversely affect" performance but was "less effective than retrieval-based integration" (Sec. 3.1). Values in the figure only.
- **There is no "no references at all" (spectrum + formula only) ablation reported in the text.** The closest comparison is reference source, experimental vs in silico. So the exact gain from conditioning on references versus a plain formula-conditioned spectrum-to-SMILES Transformer is **not quantified** in the paper.

**External PFAS (Sec. 3.3, Fig. 4A):** 300 compounds, ±5 mDa precursor filter on candidates, MSGo protocol. SiTGen got top-1 39.33% and top-10 65.67%. The paper quotes MSGo at 48.00% / 80.07% from Yu et al. (copied, not rerun). Retrieval against the MassSpecGym training library was weak for PFAS: only 11.34% of spectra had max spectral similarity > 0.7, and 63.33% were below 0.5.

**Orbitrap PRM, 25 fentanyl-type standards (100 spectra, Sec. 3.4, Fig. 4B-C):** formula from SIRIUS.

| Method | Top-1 | Top-3 | Top-5 | Top-10 |
|---|---|---|---|---|
| Reranked in silico retrieval alone (exact-structure hits among references) | 4% | n/a | n/a | 22% |
| SiTGen generation | 43% | 62% | 71% | 80% |

By collision energy: at 30 eV, 48% top-1 and 88% top-10; at 35 eV, 36% top-1 and 64% top-10 (Sec. 3.4). Ohmefentanyl example: the 5 references had Tanimoto 0.166-0.561 to the target, and the correct structure was generated at rank 1 (Fig. 4D-F).

## Limitations and caveats

- **Conceded by the authors (Sec. 4):** [M+H]+ only; no stereochemistry; requires a known formula; reference quality is bounded by library coverage and CFM-ID fidelity; large-scale reranking adds compute (1.3 to 53 min for the test set).
- **The library is drawn from the same 1M biomolecule pool as MassSpecGym's candidate structures, and only exact test overlaps were removed.** Close analogues, isomers, and possibly tautomer/charge variants of test molecules remain searchable. Removal was described only as "exact overlaps" after stereo removal; tautomer handling is not stated. Because MassSpecGym test molecules come from this biomolecular space, retrieving near-isomers is much easier than in a truly open setting. This is not test-set leakage in the strict sense, but it means the comparison with spectrum-only generators (DiffMS, MADGEN) is not like-for-like. MassSpecGym-in-the-Wild ([massspecgym-wild.md](massspecgym-wild.md)) recommends excluding training structures with Tanimoto >= 0.7 to the test set. SiTGen's pretraining set excludes only MCES < 2, and its retrieval library excludes only exact matches.
- **Baselines are copied, not rerun.** The test-spectrum count (17,759 stated) does not match the usual 17,556, and the test count behind Table 1 is not given. Beam width is not stated in the paper. The two sources of training hyperparameters (main text vs Supp. Table 3) contradict each other.
- **Ablations have no numbers.** The key retrieval-conditioning ablations (Fig. 3C-E, Supp. Fig. 3) are figure-only, and there is no no-reference baseline. The size of the "references help" effect cannot be checked from the text.
- **The PRM validation is weak evidence of generality.** It covers 25 compounds from a single fentanyl-analogue series (5 of them in training), and references from a congeneric series make generation easy. The PFAS result is below the specialised MSGo model.
- **No error bars and no repeated seeds.** The paper is a single preprint version, not peer reviewed.
- **Licensing is unclear.** The README says "No source-code license is currently included", while the GitHub API reports MIT. Model and data licences are stated to be separate.

## Relevance to CASMI

- **Closest published analogue to our seed/analog-conditioned generation idea.** The mechanism maps directly onto our pipeline. Our retrieval and scoring reranker already produces top candidates whose nearest-to-truth member has median Tanimoto 0.64. That is a far better reference set than SiTGen achieves even after reranking: mean top-1 reference Tanimoto 0.280, best-of-5 0.367, and only 34.3% of queries with any reference at >= 0.6. SiTGen's own analysis (Fig. 3E, figure only) says generation accuracy is higher when the best reference exceeds Tanimoto 0.6. Our queries mostly sit in that regime, so a SiTGen-style generator fed our top-5 reranked candidates should be operating where it works best. On MassSpecGym, whose MCES split starves it of good references, it already gets 9.48% top-1 and 18.74% top-10 with the formula known. We should expect higher rates for NP-like CASMI queries with good retrieval hits, but this is an extrapolation, not a measured number.
- **What we can adopt:**
  - (1) The architecture pattern: a spectrum encoder plus a decoder with per-layer cross-attention to *K reference SMILES* (a 3-layer reference encoder, then concatenation) plus a formula vector. It is small: 60.1M parameters, 6+6 layers at d = 512.
  - (2) Structure-only pretraining. Pair each structure with up to 20 Tanimoto >= 0.6 neighbours from an allowed structure DB and train "references + formula → target" with no spectra. This can be built entirely from our own allowed structure pool and teaches analog editing.
  - (3) Fine-tune with references taken from *our own retrieval pipeline's* output, excluding the exact target, so that train-time and test-time reference distributions match.
  - (4) Merge the beam outputs into the candidate pool and rerank them with our forward/inverse scorers. SiTGen ranks only by beam order; our scorer should do the final ordering, since generation mostly proposes candidates rather than ranking them well.
- **What not to adopt:** the released in silico library and checkpoint. The library is built from the MassSpecGym/Kretschmer biomolecular set, which includes HMDB, and the checkpoint was fine-tuned with references from it. The 4M pretraining set's provenance is also unverified. We would need to rebuild from allowed structure sources and retrain. CFM-ID-predicted spectra as the retrieval index are unnecessary for us, because we already have a retrieval stage.
- **T4 feasibility (my estimate, not stated by the paper):** a 60M-parameter encoder-decoder with beam 10 over 150-token SMILES is cheap on a 16 GB T4. The paper trained in bf16; at inference we would use fp16 or fp32. The expensive part in the paper is the 5,000-candidate LightGBM rerank (53 min for about 17.8k spectra, hardware unspecified), which we would replace with our existing reranker. Generating, then canonicalizing and formula-filtering the outputs adds per-query cost that must fit the Kaggle time limit.
- **Risk:** a reference-conditioned decoder may mostly copy or lightly edit the references. That is good when the truth is a close analog (our median case) but adds little when retrieval misses. Because the paper gives no numbers for the no-reference or reference-quality ablations, we must measure this effect ourselves on our validation queries, for example as the fraction of truths recovered by generation that were absent from the retrieved pool.

# Spurious evaluations: Confronting spurious evaluations of computational methods in small molecule mass spectrometry

| | |
|---|---|
| Authors, venue, year | Vishu Gupta, Chencheng Xu, Ehud Herbst, Fei Wang, David S. Wishart, Michael A. Skinnider (Princeton; U. Alberta). bioRxiv preprint, v1 2026-05-06 (Gupta and Skinnider only), v2 2026-07-14 |
| Links | DOI 10.64898/2026.05.03.722532 (v2 PDF https://www.biorxiv.org/content/10.64898/2026.05.03.722532v2.full.pdf); Spectraverse v1.0.2 with generated candidate sets: Zenodo 10.5281/zenodo.19927403; benchmark outputs with per-candidate scores: Zenodo 10.5281/zenodo.21089924 |
| Full text | [full/spurious-evals.md](full/spurious-evals.md) (v2; figure-only numbers unavailable) |
| Task | benchmark (retrieval/candidate-ranking evaluation; spectrum-free shortcut baselines; new decoy benchmark; comparison of 17 methods) |
| Input → output | MS/MS spectrum + candidate set (formula- or mass-matched) → ranked candidates; the "structure-only" baseline uses the candidate structures alone |

## Scope note (why this entry exists)

The paper does **not** evaluate de novo structure generation. MADGEN and DiffMS are cited only in the introduction. A chemical language model appears only as a *decoy generator* for building candidate sets. It is included because it documents a retrieval-benchmark pitfall on MassSpecGym that bears directly on our reranker and on mixing generated candidates into a database-retrieved pool. Relation to [massspecgym-wild.md](massspecgym-wild.md) (arXiv 2606.19624): different authors. Each paper cites the other. MassSpecGym-in-the-Wild calls this work "concurrent" and reports its own spectrum-blind baselines (PubChem default order, chiral-atom count, a ChemBERTa classifier). This paper says its phenomenon is distinct from Wild's PubChem-API-order effect and from "meta-scores" (citation counts, production volumes). The two are complementary: Wild audits many pitfalls in the MassSpecGym literature, and this paper goes deep on the query-vs-decoy distribution shift and builds a decoy benchmark that fixes it.

## Claim in one paragraph

Compounds that have reference MS/MS spectra are structurally distinguishable from the PubChem-style decoys in candidate sets. A ChemProp MPNN trained only to classify "ground truth vs candidate", never seeing a spectrum, therefore ranks the true structure first in 9.5% of MassSpecGym (mass-based) candidate sets. That beats four other MassSpecGym-paper baselines, but not the best one (14.6%), and it reaches 13.8% top-1 with formula-based candidates. Making candidate sets about 7-22x larger with PubChem does not remove the shortcut. Sampling decoys from an S4 chemical language model trained on library compounds, combined with an MCES split, reduces the structure-only model to near chance (1.9% vs random 0.8%). On this decoy benchmark (Spectraverse, 10-fold MCES CV), 7 of 17 published annotation models do not significantly beat the structure-only model, and 13 of 17 do not beat a modified-cosine nearest-neighbour fingerprint baseline. Only FraGNNet (20.1% top-1, formula candidates) and ICEBERG (14.1%) significantly beat it. A rank-product ensemble of the top 5 models reaches 24.0% top-1 and 50.8% top-10.

## Method

- **Structure-only model:** a ChemProp MPNN binary classifier trained on MassSpecGym candidate sets as distributed (HuggingFace `MassSpecGym_retrieval_candidates_{formula,mass}.json`, last updated 2024-08-20), using the official split. Candidates are ranked by predicted ground-truth probability. Results are the mean over 10 seeds. The paper also repeats this on a conventional structure-disjoint split (10 folds on the first InChIKey block).
- **Diagnostics on MassSpecGym** (mass candidates): nearest-neighbour Tanimoto to training ground truths (Fig. 1f), enrichment of ground truths among nearest neighbours (Fig. 1g), k-means cluster coverage against permutation (Fig. 1h), and UMAP (Fig. 1i). It also audits MassSpecGym candidate sets for stereoisomers, tautomers (same InChIKey), multi-fragment structures, isotopologues, extreme charges, and repeated representations of the ground truth (one example has the truth six times; Supp. Fig. 2).
- **Expanded PubChem candidates (Spectraverse):** 118.6M PubChem structures, standardized (cleanup, largest fragment, no stereo, canonical tautomer, neutralized). Formula candidates are all PubChem structures matching any valid protonation-state formula of the truth, deduplicated by InChIKey first block. Mass candidates are within ±10 ppm of the neutral monoisotopic mass. The truth is inserted if missing.
- **Generated decoys:** an S4 chemical language model (Özçelik et al. implementation) trained on all Spectraverse ground-truth structures with 50 SMILES enumerations each. 100M SMILES were sampled, standardized and deduplicated, then mass and formula candidate sets were built from them. An LSTM CLM produced decoys that were easier to tell apart (Supp. Fig. 7).
- **Split:** single-linkage clustering of the full MCES matrix over 44,237 ground-truth structures at MCES distance 3, grouped greedily into 10 folds. Only the MCES split, not the structure-disjoint one, abolished the structure-only model's advantage.
- **Benchmark protocol:** 10-fold CV with 8 folds for training, 1 for validation and 1 for test. All 17 models were retrained on Spectraverse. Ties are broken randomly and unscored candidates get similarity 0. Comparisons use paired t-tests across folds. Main-text results use formula candidates "because some models assume the ground-truth formula is known". Mass-candidate results are in Supp. Fig. 5.
- **Models benchmarked:** MassSpecGym Fingerprint FFN and DeepSets; ms-pred binned FFN/GNN; ChemEmbed; ESP (MLP); FIORA; FLARE; FraGNNet (v1.5, D3 NodeMLP); GrAFF-MS; ICEBERG; JESTR; MassFormer; MetFID (reimplemented); MIST (with contrastive fine-tuning); NEIMS (reimplemented); 3DMolMS. Baselines are random, structure-only, and nearest-neighbour fingerprint (Khoo and Barzilay) using cosine, neutral-loss cosine or modified cosine, with an open search. The ensemble is a rank product over the top-k models by top-1 accuracy.

## Data

- MassSpecGym candidate sets (official split) for the shortcut demonstration.
- Spectraverse v1.0.2 (Gupta et al., Anal. Chem. 2026): over 480,000 spectra from over 44,000 compounds across multiple ionization modes and adducts, with PubChem and CLM-generated candidate sets.
- **Forbidden-data flag: HMDB.** Per the Spectraverse paper (Europe PMC full text PMC12903054, Methods "Data Sources"), Spectraverse aggregates reference libraries from "GNPS, MoNA, MS-DIAL, HMDB, and MSnLib" plus literature libraries. **Spectraverse therefore contains HMDB spectra and is unusable for us as-is**, including its candidate sets and the models retrained on it. NIST, NPAtlas and NPASS are not named in that source list.

## Results

Only numbers stated in the prose are given. Per-model bars in Fig. 4 and Supp. Fig. 5 are raster figures, so values beyond the few quoted in the text are not recoverable.

**Structure-only (spectrum-free) model on MassSpecGym** (Results, Fig. 1; Discussion):

| Setting | Top-1 | Top-5 | Top-20 | Other |
|---|---|---|---|---|
| MassSpecGym official MCES split, mass candidates (<= 256) | 9.5% | 27.7% | 53.5% | binary accuracy 99.6%, AUROC 0.79 |
| Same, formula candidates ("bonus" challenge) | 13.8% (Discussion) | figure only | figure only | "apparently state-of-the-art" (Supp. Fig. 1b-c) |
| Structure-disjoint split (10-fold, InChIKey-14 groups) | 26.9% | 54.5% | 76.9% | |
| For comparison: best MassSpecGym-paper model, mass candidates (copied from MassSpecGym) | 14.6% | | | the structure-only model beat the other 4 MassSpecGym baselines |

Re-standardizing tautomers "slightly diminished" these numbers but left the ranking against the baselines unchanged (Supp. Fig. 1d; values in figure only).

**Expanded PubChem candidates (Spectraverse):** candidate sets are on average 22.4x (mass) and 6.8x (formula) larger than MassSpecGym's. The structure-only model still reaches 9.8% top-1 (formula) and 6.1% (mass) in structure-disjoint CV (Fig. 2c, Supp. Fig. 3e). It drops under an MCES split but stays "substantially" above random (figure only).

**CLM-generated decoys (MCES split):** structure-only top-1 is 1.9% vs random 0.8% (mass candidates; Fig. 3e). For formula candidates it is "only marginally above chance" (figure only). The residual signal comes from sets where only one candidate is chemically plausible.

**17-model benchmark on generated decoys (Spectraverse, 10-fold MCES CV; Fig. 4, Supp. Fig. 5):**

| Model | Top-1 (formula cands) | Top-1 (mass cands) | Top-10 (formula cands) |
|---|---|---|---|
| FraGNNet | 20.1% | 17.2% | 43.0% |
| ICEBERG | 14.1% | 9.4% | 36.2% |
| Rank-product of top 5 (FraGNNet, ICEBERG, FIORA, MIST, FLARE) | 24.0% | n/a in text | 50.8% |

- 7 of 17 models did not significantly outperform the structure-only model. 13 of 17 did not outperform the modified-cosine nearest-neighbour baseline. Only FraGNNet and ICEBERG had significantly higher top-1 than that baseline (paired t-test across folds).
- The ranks that the 17 models assign to the truth are only weakly correlated (Fig. 4e). There is no significant correlation between performance and parameter count (Supp. Fig. 5). No paradigm (spectrum prediction, fingerprint prediction or joint embedding) dominates.
- The paper reports no values for the other models; they are figure-only.

## Limitations and caveats

- **Not a generation benchmark.** It says nothing quantitative about de novo generators. Its decoy generator is a library-trained CLM, which by construction makes decoys look "library-like".
- **The CLM-decoy benchmark has a residual shortcut.** Some candidate sets contain only one plausible structure (Fig. 3g). Its difficulty also depends on the CLM, and the LSTM decoys were easier to separate.
- **Most per-model numbers are figure-only**, and the authors' retraining choices may underrepresent some models: reimplementations of MetFID and NEIMS; JESTR without its regularization; FraGNNet in the cheaper D3 variant; modified adduct handling for several models.
- **The benchmark data includes HMDB spectra** (forbidden for us). Results are averages across ionization modes and adducts, unlike CASMI-style [M+H]+-heavy data.
- **Overlap with MassSpecGym-in-the-Wild.** Wild reports its own corrected spectrum-blind baseline at 8.2% Hit@1 on MassSpecGym, per its Table 3 as summarised in [massspecgym-wild.md](massspecgym-wild.md). That is close to this paper's 9.5%. Do not double count the two as independent discoveries of different effects.

## Relevance to CASMI

- **For our scoring, the "spectrum-free prior" is a feature, not a bug.** Our queries are reference-standard compounds, largely natural products, which is exactly the library-like population the structure-only model learns to prefer. A prior learned from allowed data, of the kind "is this structure likely to have a measured MS/MS spectrum / be a known natural product", should improve MRR@25 when combined with our spectrum scores. The paper's 9.5-13.8% spectrum-free top-1 on MassSpecGym shows how strong such a prior can be. The training data must come from allowed sources: not Spectraverse, which contains HMDB.
- **For our validation, ablate the prior.** When we measure reranker gains, we should report a spectrum-masked or structure-only variant on the same candidate pools. Otherwise we cannot tell whether a feature helps through spectral evidence or through "library-likeness". Wild makes the same recommendation (mask spectra and confirm performance drops).
- **Mixing generated candidates with database candidates.** A reranker or prior trained on database-drawn negatives will learn "library-like vs PubChem-like". CLM- or generator-produced analogues of the top hits are library-like by construction, so the prior's discrimination on them is near chance (1.9% vs 0.8%). Generated candidates therefore need to win on spectral evidence. The structure prior will neither filter them out reliably nor favour the truth among them. We should also expect the prior to be miscalibrated on generated structures. If it was trained only on database candidates, generated structures are off-distribution in a different way, and some will be chemically implausible isomers that the prior should down-rank (Fig. 3g).
- **Ensembling is supported.** Weakly correlated model ranks and a rank-product gain of the top 5 (FraGNNet 20.1% to 24.0% top-1) support fusing our forward (spectrum-prediction) and inverse (fingerprint/embedding) scorers instead of picking one. The two best models are explicit fragmentation models (FraGNNet, ICEBERG), which favours keeping a fragmentation-based forward scorer. A modified-cosine nearest-neighbour fingerprint baseline beat 13 of 17 published models, so analogue-based spectral similarity features are a strong, cheap component.
- **Candidate hygiene.** MassSpecGym candidate sets contain duplicate tautomers, stereoisomers and isotopologues, and sometimes the truth several times. That is consistent with our use of tautomer-canonical InChIKey first-block deduplication before returning 25 SMILES. Duplicates waste MRR@25 slots.

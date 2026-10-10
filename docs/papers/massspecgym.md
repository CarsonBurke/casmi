# MassSpecGym: A benchmark for the discovery and identification of molecules

| | |
|---|---|
| Authors, venue, year | Roman Bushuiev, Anton Bushuiev, ..., Sebastian Böcker, Josef Sivic, Tomáš Pluskal (30 authors; IOCB Prague / CTU, Jena, Wageningen, Toronto, Tufts, NIST, ...). NeurIPS 2024 Datasets and Benchmarks Track (spotlight); arXiv 2410.23326 (v3, 14 Feb 2025) |
| Links | [arXiv](https://arxiv.org/abs/2410.23326) / [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/file/c6c31413d5c53b7d1c343c1498734b0f-Paper-Datasets_and_Benchmarks_Track.pdf) / [code](https://github.com/pluskal-lab/MassSpecGym) / [data (HF)](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) / leaderboard: [massspecgym-leaderboard.md](massspecgym-leaderboard.md) |
| Full text | [full/massspecgym.md](full/massspecgym.md) (main text + supplementary). Follow-up audit: [full/massspecgym-wild.md](full/massspecgym-wild.md) |
| Task | benchmark (de novo generation, inverse retrieval, forward simulation) |
| Input → output | MS/MS spectrum (+ precursor metadata; + formula in "bonus") → molecule or ranked ≤256 candidates; molecule + instrument/adduct/CE → spectrum |

## Claim in one paragraph

MassSpecGym is a curated, ML-ready set of 231,104 positive-mode LC-MS/MS spectra ([M+H]+ or [M+Na]+,
Orbitrap or QTOF) of 31,602 SMILES / 28,929 2D InChIKeys. The spectra come from MoNA, MassBank and 46 GNPS
libraries, plus the authors' own MSnLib measurements. The data carry a fixed train/val/test split built by
single-linkage clustering of molecules at MCES distance 10, so no test molecule is within 10 bond edits of
a training molecule. The benchmark defines three tasks: de novo generation (top-1/top-10 accuracy, MCES,
Tanimoto); retrieval against ≤256 candidates within 10 ppm of the true mass (hit rate @1/5/20, MCES@1);
and spectrum simulation (cosine, Jensen-Shannon, and retrieval hit rates). Generation and retrieval each
have a "bonus" variant where the formula is given (formula-matched candidates). Simulation's bonus is
retrieval among formula-matched candidates. With the paper's baselines no de novo model gets any exact
hit. The best retrieval baseline is MIST at 14.64% HR@1 (mass candidates) and 9.57% (formula
candidates). The best simulation baseline is FraGNNet at 0.52 cosine and 46.64% retrieval HR@1. A 2026
audit ("MassSpecGym in the Wild") found evaluation problems in at least 17 of 26 papers reporting
MassSpecGym results and released v1.5.

## Method

The contribution is the benchmark, not a model. The pieces that matter for using it are below. Full
details: Sections 3.2 to 3.4 and Supp. 2 of the [full text](full/massspecgym.md).

- **Spectra.** Intensities are normalized to the max. Spectra are dropped if they have >300 or <1 peaks
  after noise removal, precursor m/z >1000, or a peak above precursor+3 with >20% intensity. Precursor
  peaks are removed only in the simulation metrics. Collision energies are converted from NCE to eV with
  CE = m(p)·NCE/500 (Supp. Eq. 3). Instrument types are collapsed to QTOF and Orbitrap.
- **Molecules.** SMILES are standardized with the PubChem PUG standardizer in v1. v1.5 re-standardizes
  them with RDKit `MolToSmiles(canonical=True)`; see the canonicalization shortcut under caveats.
- **Quality filters (Supp. 2.3).**
  - SIRIUS subformula decomposition must explain ≥50% of sqrt-intensity. This removed 135,190 spectra but
    only 926 structures.
  - Spectra were compared with NIST20 (the datasheet says "NIST 23") spectra of the same structure. A
    spectrum was removed if it shared no peaks beyond the parent (14,600 in the text, 14,699 in Table S2),
    or if its max cosine was <0.2 or it had <5 shared peaks (9,290 spectra). This removed 126 structures
    in total.
  - Within-structure outliers were removed: max cosine <0.2 to any other spectrum of the same molecule,
    for molecules with ≥4 spectra (11,740 spectra).
  - SIRIUS 6.0.4 fragmentation trees are shipped for every spectrum.
- **Split (Supp. 2.5).**
  - Pairwise myopic-MCES (threshold 10) over unique standardized SMILES, then sklearn
    `AgglomerativeClustering(linkage="single", distance_threshold=10)`.
  - Clusters are assigned to folds with StratifiedGroupKFold. Strata are adduct, CE, instrument and
    spectra-per-molecule.
  - 65% of molecules fell in one giant cluster, so random val/test clusters were moved back to train to
    rebalance.
  - Final split: 194,119 / 19,429 / 17,556 spectra and 25,046 / 3,386 / 3,170 molecules (Table S2b).
- **Retrieval candidates (Algorithm 1).**
  - Candidates start with the query. Then all molecules with |mass − mass(q)| < 10 ppm (standard track)
    or the identical formula (bonus track) and a different 2D InChIKey are added. The pools are taken in
    order: the 1M "biological and environmental" set, then the 4M set, then all of PubChem (118M,
    31 May 2024).
  - The list is truncated to the first 256. Because of this ordering, decoys come preferentially from the
    curated bio-like pools.
  - 87% of molecules have the full 256 mass-based candidates. Only 66% have 256 formula-based
    candidates (Supp. Fig. 5).
- **Metrics.**
  - Hit rate @k is the % of test spectra whose true molecule is in the top k. MCES@1 is the MCES of the
    top hit, computed with myopicMCES (threshold 15, always_stronger_bound). Tanimoto uses Morgan
    fingerprints.
  - All metrics are averaged over test spectra, not molecules, with 99.9% bootstrap CIs (20,000
    resamples).
  - De novo outputs k=10 molecules per spectrum.
  - Simulation bins spectra at 0.01 Da up to m/z 1005 (d=100,500) and covers [M+H]+ only. That subset
    has 10,159 test spectra and 2,417 test molecules.
- **Baselines.**
  - De novo: random valid-molecule generation from the training formula with the closest mass, and
    SMILES (BPE) / SELFIES encoder-decoder transformers on (m/z, intensity) tokens.
  - Retrieval: Random; Fingerprint FFN on 1-Da bins → 4096-bit Morgan r2 (cosine loss); DeepSets on
    peaks; DeepSets + 6,000 Fourier features of m/z; MIST v2.0.0 (subformula-annotated chemical-formula
    transformer + MAGMa, no simulated spectra).
  - Simulation: precursor-only; FFN Fingerprint (NEIMS-style); GIN GNN; FraGNNet (combinatorial
    fragmentation DAG + GNN).
  - All baselines are ranked by fingerprint cosine (retrieval) or binned-spectrum cosine (simulation).

## Data

- **Spectra sources** (Supp. 2.2, downloaded 27 May 2024):
  - MoNA and MassBank.
  - 46 GNPS library files, quoted verbatim in the full text. They include `HMDB.mgf`,
    `GNPS-NIST14-MATCHES.mgf` and `CASMI.mgf`.
  - In-house MSnLib (Orbitrap ID-X; MedChemExpress bioactives and 5k scaffolds, NIH NPAC ACONN natural
    products, OTAVA peptidomimetics; ~20k compounds; Zenodo 11163381).
- **Sizes.**
  - 414,049 spectra had valid metadata before the quality filters. 231,104 remain.
  - Table 1 (main) counts 29K molecules. Table S1 counts 31,602 unique SMILES and 28,929 unique 2D
    InChIKeys.
  - 17,634 formulas; 98% [M+H]+; 98% have an instrument; 53% have a collision energy (main Fig. 3 caption).
- **Auxiliary sets.**
  - GeMS-A10: 24M unlabeled MassIVE spectra.
  - 1M molecule set (1,032,456 rows in the HF file; cited to Kretschmer et al.).
  - 4M set (3,891,780 rows; cited to CANOPUS, Dührkop et al. 2021).
  - PubChem 118M.
  - "MCES2-disjoint" 4M set for pretraining. Its HF README (2026-08) says it is disjoint at MCES ≤2 from
    both the val and test folds.
  - v1.5 adds 2.5M and 50M pretraining SMILES sets with Tanimoto <0.7 to all test molecules.

**Forbidden-source audit (AGENTS.md: NIST, NPAtlas, NPASS, HMDB).**

| Source | In MassSpecGym? | Evidence |
|---|---|---|
| NIST spectra | No NIST spectra are distributed, but **NIST was used to filter the data**. | Main text: "NIST libraries are not available for machine learning due to licensing restrictions." Supp. 2.3: "we applied ... spectral quality-based filtering utilizing SIRIUS software [9] and the NIST20 spectral library [10]" (24k spectra removed by NIST comparison). Datasheet 5.4: "comparison of our mass spectra with the spectra of the commercially available NIST 23 library ... NIST 23 spectra were never disclosed or used in any further analyses." |
| NIST-derived labels | **Possibly.** | `GNPS-NIST14-MATCHES.mgf` is one of the GNPS input libraries (Supp. 2.2 list and `notebooks/dataset_construction/1_Load_data_from_repositories.ipynb`). We believe its annotations come from matches to NIST14, but the paper does not describe it. How many of its spectra survive filtering is not reported; the TSV has no source column. |
| HMDB spectra | **Yes, as an input.** | `HMDB.mgf` (GNPS-hosted HMDB library) is in the Supp. 2.2 download list. Survival count unknown (no per-spectrum source field in the released TSV). |
| HMDB structures (candidate/pretraining pools) | **Yes.** | The 1M pool cites Kretschmer et al. The published version (Nat. Commun. 2025, doi 10.1038/s41467-024-55462-w) builds "biomolecular structures" from "KEGG ..., ChEBI ..., HMDB (Human Metabolome Database), YMDB, PlantCyc, MetaCyc, KNApSAcK, UNPD, MaConDa, HSDB, Super Natural II, COCONUT ..., and NORMAN" plus PubChem subsets (718,097 structures). The HF file has 1,032,456 rows, so the exact build is unverified. The 4M pool cites CANOPUS, whose preprint DNN training set is from "numerous public databases like KNApSAcK, HMDB, KEGG, UNDP, and others" (1,106,938 structures in the preprint). The 4M composition itself is not documented. The v1.5 2.5M pretraining set is "aggregated from DSSTox, HMDB, COCONUT, and MOSES" (HF card). |
| NPAtlas | Not named anywhere (paper, README, HF card, notebooks searched). | It could enter indirectly through COCONUT inside the 1M pool. Unverified. |
| NPASS | Not named anywhere. | No evidence either way. |

Our earlier source audit (`docs/history/external_data_sources.md` §6) says "NIST was not used". That is
too strong: NIST20/23 shaped the spectrum filtering, and the GNPS inputs include NIST14-matched and HMDB
libraries.

## Results

All numbers below are copied from the paper (v3 PDF; main Tables 2-4). All test spectra are used:
17,556 for generation and retrieval, the [M+H]+ simulation subset for simulation. Values are % for
accuracy and hit rate. Brackets give 99.9% bootstrap CIs.

**Main Table 2: de novo generation** (k=10 samples; standard = spectrum only, bonus = formula given)

| Method | Top-1 Acc | Top-1 MCES | Top-1 Tanimoto | Top-10 Acc | Top-10 MCES | Top-10 Tanimoto |
|---|---|---|---|---|---|---|
| Random chemical generation | 0.00 | 28.59 (28.33-28.84) | 0.07 | 0.00 | 25.72 (25.49-25.95) | 0.10 |
| SMILES Transformer | 0.00 | 53.80 (52.95-54.61) | 0.07 | 0.00 | 21.97 (21.79-22.16) | 0.17 |
| SELFIES Transformer | 0.00 | 33.28 (33.00-33.57) | 0.10 | 0.00 | 21.84 (21.67-22.00) | 0.15 |
| *Bonus (formula given)* | | | | | | |
| SMILES Transformer | 0.00 | 79.39 (78.64-80.08) | 0.03 | 0.00 | 52.13 (51.45-52.81) | 0.10 |
| SELFIES Transformer | 0.00 | 38.88 (38.57-39.20) | 0.08 | 0.00 | 26.87 (26.66-27.11) | 0.13 |
| Random chemical generation | 0.00 | 21.11 (20.97-21.26) | 0.08 | 0.00 | 18.25 (18.14-18.35) | 0.11 |

**Main Table 3: retrieval** (≤256 candidates; standard = 10-ppm mass-matched, bonus = formula-matched)

| Method | HR@1 | HR@5 | HR@20 | MCES@1 |
|---|---|---|---|---|
| Random | 0.37 (0.24-0.54) | 2.01 | 8.22 | 30.81 |
| DeepSets | 1.47 (1.18-1.77) | 6.21 | 19.23 | 25.11 |
| Fingerprint FFN | 2.54 (2.17-2.99) | 7.59 | 20.00 | 24.66 |
| DeepSets + Fourier features | 5.24 (4.71-5.83) | 12.58 | 28.21 | 22.13 |
| MIST | 14.64 (13.82-15.54) | 34.87 (33.69-36.10) | 59.15 (57.89-60.39) | 15.37 |
| *Bonus (formula candidates)* | | | | |
| Random | 3.06 (2.64-3.52) | 11.35 | 27.74 | 13.87 |
| DeepSets | 4.42 (3.92-4.97) | 14.46 | 30.76 | 15.04 |
| Fingerprint FFN | 5.09 (4.57-5.66) | 14.69 | 31.97 | 14.94 |
| DeepSets + Fourier features | 6.56 (5.95-7.16) | 16.46 | 33.46 | 14.14 |
| MIST | 9.57 (8.88-10.30) | 22.11 (21.10-23.13) | 41.12 (39.98-42.34) | 12.75 |

**Main Table 4: spectrum simulation** (bonus rows evaluate retrieval among formula-matched candidates only)

| Method | Cosine | JS sim. | HR@1 | HR@5 | HR@20 |
|---|---|---|---|---|---|
| Precursor m/z | 0.15 | 0.15 | 0.38 | 1.72 | 7.17 |
| FFN Fingerprint | 0.25 | 0.24 | 8.44 | 21.43 | 38.57 |
| GNN | 0.19 | 0.20 | 3.95 | 11.92 | 26.27 |
| FraGNNet | 0.52 (0.51-0.53) | 0.47 | 46.64 (44.98-48.26) | 72.56 | 83.58 |
| *Bonus (formula candidates)* | | | | | |
| Precursor m/z | - | - | 2.09 | 8.52 | 22.65 |
| FFN Fingerprint | - | - | 7.62 | 22.70 | 44.12 |
| GNN | - | - | 3.63 | 13.55 | 33.77 |
| FraGNNet | - | - | 31.93 (30.40-33.50) | 63.20 | 82.70 |

Notable patterns in these tables:

- Formula-matched pools are harder than mass-matched ones for every learned model. MIST drops from
  14.64 to 9.57 HR@1, and FraGNNet's simulation retrieval from 46.64 to 31.93.
- Random rises from 0.37 to 3.06 because formula pools are often smaller than 256 (66% are full).
- Supp. 3.4 / Fig. 6 (MCES@1 stratified, no numbers in text): every method is better on Orbitrap than on
  QTOF.

For later results (JESTR, MVP, FLARE, FRIGID, ICEBERG, ...) and the audit corrections, see
[massspecgym-leaderboard.md](massspecgym-leaderboard.md).

## Limitations and caveats

- **Stated by the authors (Supp. 2.7).** The benchmark covers positive mode, [M+H]+/[M+Na]+ and singly
  charged ions only. Isotope peaks and chimeric spectra are not handled. The libraries are heterogeneous
  and imbalanced. There is no EI or NMR data.
- **Retrieval candidate artifacts (from the 2026 audit, [full/massspecgym-wild.md](full/massspecgym-wild.md) §5).**
  - In v1, query SMILES kept the repository/PubChem formatting while decoys were RDKit-canonical. A
    ChemBERTa classifier on SMILES syntax alone reaches 99.66% HR@1. It drops to 8.2% once
    canonicalization is fixed (fixed in v1.5).
  - Ranking candidates by PubChem's default order, ignoring the spectrum, gives 49.98% HR@1 on the
    formula track.
  - Ranking by number of chiral atoms gives 4.88%, which beats the paper's FFN/DeepSets baselines.
  - Conclusion: the truths are systematically "more common" molecules than their decoys. Any model with
    a molecule-side prior can exploit this, which is our NP/PubChem-prior situation.
- **Formula leakage on the mass track (audit §4.3).**
  - Random restricted to ground-truth-formula candidates gives 12.98% HR@1, against 0.43% without.
  - MIST using ground-truth formulas gives 51.45%, against 26.64% with a data-safe MIST-CF top-1 formula.
  - Papers that assume the formula but report on the mass track are inflated. Note that the original
    MIST 14.64 used a different MIST setup from the audit's 51.45.
- **Pretraining and decoder leakage.** External decoders or encoders pretrained with only 2D-InChIKey
  exclusion memorize near-test analogs (audit §4.1-4.2). A batched MIST padding-mask bug and an
  unreproducible MIST checkpoint (vDiffMS) inflated several downstream results (§6.1).
- **Metric divergence.** Implementations differ in InChIKey layer, MCES threshold/bound and fingerprint
  settings. The audit pins 14-character InChIKey, 2048-bit ECFP4 and MCES threshold 15.
- **Inconsistencies in the paper itself.**
  - NIST20 (Supp. 2.3) vs NIST 23 (datasheet).
  - 14,600 vs 14,699 NIST-no-shared-peak removals.
  - "29K molecules" vs 31,602 SMILES / 28,929 2D InChIKeys.
  - The HTML rendering numbers tables 3/5/7 where the PDF has 2/3/4. The full text follows the PDF.
- **Leakage toward CASMI.** `CASMI.mgf` (GNPS) is a training input. Past CASMI challenge spectra may be in
  MassSpecGym's train fold. Irrelevant to the MSG split, but a leakage route if MSG-trained weights are
  validated on CASMI-like data.
- **Distribution shift to CASMI 2026.** Spectra are mostly Orbitrap and QTOF; our competition data are
  timsTOF (see the source audit).

## Relevance to CASMI

- **Closest analog to our problem.** The bonus retrieval track: formula known, ≤256 same-formula
  candidates, MCES-disjoint test molecules. That makes it the cleanest public yardstick for v3_frag's
  retrieval head.
- **Where it differs from CASMI.**
  - Our metric is MRR@25 rather than HR@k.
  - Our candidates "often share the truth's scaffold". MSG formula decoys are mostly random isomers
    drawn first from a 1M bio/NP-like pool. They are probably less scaffold-sharing than CASMI's
    (unmeasured here), and they carry the "truth is a more common molecule" bias.
  - A strong v3_frag score on MSG-bonus would therefore overstate fine-grained scaffold discrimination.
    The 15 same-formula decoys in our cross head are the part MSG tests only weakly.
- **Comparison with v3_frag.**
  - The MSG baselines are all fingerprint-cosine retrievers (FFN, DeepSets, MIST). v3_frag is closer to
    the later contrastive spectrum↔molecule models (JESTR/MVP/FLARE, InfoNCE on graph + spectrum
    encoders) plus a fragment-aware cross reranker. FRIGID/MIST-ICEBERG-style models are the
    strongest valid entries, and they get there through simulated-spectrum augmentation.
  - Our 2.18M spectra and 270k molecules are about 9× / 9× MSG's train set. However, our data are not
    MCES-disjoint from MSG test. If we ever evaluate on MSG, we must exclude all MSG test (and val)
    molecules at MCES <10 (or at least Tanimoto ≥0.7) from training. Otherwise our number is not
    comparable.
  - The audit's PubChem-order and chiral-count shortcuts are a warning that priors (PubChem/COCONUT
    counts, NP membership) can look like spectral skill. The audit recommends a spectrum-masked control
    run, which would quantify how much of v3_frag's inv/xe score is molecule prior.
- **What we could adopt (all allowed data except where flagged).**
  - (a) The MCES-10 split recipe for our own validation. It is a stricter analog of our C3
    (unseen-structure) split.
  - (b) The pinned v1.5 metrics.
  - (c) MSG spectra as extra training data. **This is a data-rule question for the user, not a free
    win.** The spectra include GNPS `HMDB.mgf` and `GNPS-NIST14-MATCHES.mgf` inputs and were filtered
    against NIST20/23. Under AGENTS.md ("Never use them, even for features, priors or validation") the
    safe options are:
    - skip MSG spectra;
    - drop any spectra traceable to those GNPS libraries, which needs re-deriving provenance because the
      TSV lacks a source column;
    - or accept that NIST only acted as a filter.

    Our own GNPS ingestion should already be checked for the same two libraries (the source audit flags
    `ALL_GNPS_NO_PROPOGATED` as containing GNPS-NIST14-MATCHES).
  - (d) Do not use the 1M/4M candidate pools or the v1.5 2.5M pretraining set as priors or decoys: they
    include HMDB structures. The PubChem-118M pool and the 50M ZINC/UniChem set have no forbidden source
    named (ZINC licensing unverified).
- **Prediction.**
  - Clean (MCES-disjoint) v3_frag-style contrastive + cross reranking should land in the JESTR-to-FLARE
    band on MSG-bonus HR@1 (about 12-23%).
  - Beating the valid simulation-augmented entries (FRIGID's MIST at 53.76%, ICEBERG forward retrieval
    at 36.18%) would likely need forward-model evidence, as the leaderboard shows.
  - This is a guess from architecture similarity, not a measurement.

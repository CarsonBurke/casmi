# MassSpecGym leaderboard (accessed 2026-10-09)

Companion to [massspecgym.md](massspecgym.md). Units are % for accuracy and hit rate unless a row says
otherwise. Candidate settings:

- Retrieval standard: ≤256 candidates within 10 ppm of the true mass.
- Retrieval bonus: ≤256 candidates with the true formula.
- De novo bonus: formula given.
- Simulation: retrieval among mass candidates; simulation bonus: among formula candidates.

## Status of the "live" leaderboard

- **No live leaderboard exists today.**
  - The README links [massspecgym.onrender.com](https://massspecgym.onrender.com). Fetched 2026-10-09,
    it returns an HTML page reading "This service has been suspended."
  - The paper (§1, datasheet 5.5) pointed to Papers with Code. paperswithcode.com/dataset/massspecgym now
    302-redirects to huggingface.co/papers/trending, which carries no leaderboard. The HF paper page has
    no leaderboard either.
- **The authoritative record** is the CSVs in the GitHub repo's `results/` folder (README: "To submit new
  results from your paper, please open a pull request that updates the results tables in the `results`
  folder"). The last change to `results/` was 2025-10-27 (ICEBERG, MARASON date fix). Upstream main HEAD
  was 2026-05-08 (v1.5 part 1).
- **Pending, unmerged.**
  - Upstream PR #67 (automated model-card submission workflow, opened 2026-05-11).
  - Upstream PR #68 (v1.5 model zoo).
  - Model-card PRs on the `mlederbauer/MassSpecGym` fork (MVP, FOAM, FRIGID, MS-GPT, MetGenX, GIF,
    SpectraLLM). These numbers are self-reported by submitters and are not reviewed.
- **Corrected numbers.** "MassSpecGym in the Wild" (arXiv 2606.19624; [full text](full/massspecgym-wild.md))
  publishes corrected tables (its Table 3 for retrieval-bonus, Table 9 for de novo-bonus) and greys out
  inflated entries. These are the most trustworthy numbers available.

The tables below compile all three sources. "GitHub CSV" = `pluskal-lab/MassSpecGym@main/results/*.csv`.
"Fork PR" = model cards on `mlederbauer/MassSpecGym`. "Audit" = Wild paper tables (grey status read from
the arXiv HTML `--ltx-fg-color:#808080` styling).

## Retrieval, standard (mass-matched candidates)

| Method | HR@1 | HR@5 | HR@20 | MCES@1 | Source | Notes |
|---|---|---|---|---|---|---|
| Random | 0.37 | 2.01 | 8.22 | 30.81 | GitHub CSV (= paper Table 3) | Audit Table 2 re-run: 0.43 / 2.01 / 7.99 / 30.91 |
| DeepSets | 1.47 | 6.21 | 19.23 | 25.11 | GitHub CSV | |
| Fingerprint FFN | 2.54 | 7.59 | **20.80** | 24.66 | GitHub CSV | Paper Table 3 says HR@20 = 20.00 (CI 19.01-20.98). The CSV value looks like a typo. |
| DeepSets + Fourier features | 5.24 | 12.58 | 28.21 | 22.13 | GitHub CSV | |
| ESP | 10.71 | 24.84 | 42.66 | - | GitHub CSV (from JESTR paper, 2025-06-10) | |
| MIST | 14.64 | 34.87 | 59.15 | 15.37 | GitHub CSV | |
| JESTR | 15.13 | 36.75 | 60.32 | - | GitHub CSV (JESTR, arXiv 2411.14464) | |
| MetGenX (database-restricted) | 0.1834 | 0.3139 | 0.4843 | - | Fork PR #24 (unmerged) | Values given as fractions in the card. Card says `uses_formula_at_inference: true` and pretraining on HMDB + NIST20 + GNPS + COCONUT structures, so per the audit's §4.3 rule it does not belong on the mass track. |
| MIST (MIST-CF top-1 formula, data-safe) | 26.64 | 38.47 | 54.90 | 16.41 | Audit Table 2 | Not on GitHub CSV. Formula inferred by a train-only MIST-CF. |
| **MVP (mol-cs view)** | **36.0** | **68.0** | **91.9** | **9.3** | Fork PR #15/#20 (unmerged), paper Anal. Chem. 2026 doi 10.1021/acs.analchem.5c05675 | Highest standard-track numbers found. The card says no formula at inference. It ranks with "graph-consensus spectra" (aggregate-then-rank across spectra), which may use test-time grouping of spectra by molecule. Not verified; we did not read the MVP paper. |
| *Inflated / invalid (audit)* | | | | | | |
| MIST (ground-truth formula) | 51.45 | 66.25 | 80.58 | 6.98 | Audit Table 2 | Leaks the true formula into the mass track. Upper bound, not a valid entry. |

**Valid SOTA, standard track:**

- Merged CSV: JESTR, 15.13% HR@1.
- Best submitted: MVP, 36.0% HR@1 / 91.9% HR@20 (unmerged, self-reported, aggregation caveat).
- Best audited data-safe result: MIST with MIST-CF formulas, 26.64%.

## Retrieval, bonus (formula-matched candidates)

| Method | HR@1 | HR@5 | HR@20 | MCES@1 | Source | Notes |
|---|---|---|---|---|---|---|
| Random | 3.06 | 11.35 | 27.74 | 13.87 | GitHub CSV / Audit Table 3 | |
| DeepSets | 4.42 | 14.46 | 30.76 | 15.04 | GitHub CSV / Audit | |
| Fingerprint FFN | 5.09 | **16.03** | 31.97 | 14.94 | GitHub CSV | Paper and audit: HR@5 = 14.69 (13.83-15.56). The CSV's 16.03 lies outside its own CI (15.38-15.56), so the CSV is likely wrong. |
| DeepSets + Fourier | 6.56 | 16.46 | 33.46 | 14.14 | GitHub CSV / Audit | |
| MIST (vMassSpecGym) | 9.57 | 22.11 | 41.12 | 12.75 | GitHub CSV / Audit | |
| Nearest Neighbor† | 9.58 | 22.26 | 39.92 | 13.82 | Audit Table 3 | Audit reimplementation (Khoo 2025 thesis) |
| ESP | 11.05 | 27.42 | 52.20 | - | GitHub CSV | |
| JESTR | 11.85 | 32.95 | 61.46 | - | GitHub CSV | Audit Table 3 lists 11.82 / 33.48 / 61.46 / 11.71 |
| MVP | 14.0 (audit: 13.96) | 36.9 (36.88) | 68.1 (68.12) | 10.4 (10.36) | Fork PR #15 / Audit Table 3 | Not grey in audit |
| FLARE | 22.66 | 50.00 | 75.15 | 9.00 | Audit Table 3 (bioRxiv 2026.01.27.702086) | Not grey in audit; not on GitHub CSV |
| ICEBERG (forward-model retrieval) | 36.18 | 60.70 | 78.83 | 6.61 | Audit Table 3 | Not grey. Full test split with imputed collision energies (audit App. A.5). |
| FRIGID (generative retrieval) | 45.27 | 58.30 | 69.46 | 6.28 | Audit Table 3 | Not grey |
| **MIST vFRIGID** | **53.76** | **65.32** | **74.71** | **5.16** | Audit Table 3 | Not grey. Equals audit Table 1 setting 3: MIST trained with spectra simulated by a train-split ICEBERG for PubChem structures, test molecules excluded. Highest valid HR@1 found. |
| *Grey in audit (inflated)* | | | | | | |
| MIST vDiffMS | 46.42 | 54.74 | 66.27 | 7.72 | Audit Table 3 | Batching bug / unreproducible checkpoint |
| DiffMS (generative retrieval) | 32.29 | 54.36 | 75.47 | 6.67 | Audit Table 3 | Uses MIST vDiffMS |
| MIST+MolForge† (generative retrieval) | 39.09 | 49.25 | 61.60 | 8.73 | Audit Table 3 | |
| DreaMS + ChemBERTa alignment | 82.41 (corrected 6.70) | 92.57 (19.82) | 97.41 (40.62) | 2.86 (13.13) | Audit Table 3 | SMILES-canonicalization shortcut |
| ChemFormer two-stage | 63.89 (corrected 7.60) | 70.52 (19.12) | 75.86 (39.31) | 5.39 (13.23) | Audit Table 3 | same |
| ChemBERTa SMILES classifier (no spectrum) | 99.66 (corrected 8.2) | 99.84 (18.39) | 99.99 (38.14) | 0.05 (13.8) | Audit Table 3 | same |
| PubChem default ranking (no spectrum) | 49.98 | 54.13 | 61.04 | 7.43 | Audit Table 3 | Candidate-prior shortcut |
| Rank by num. chiral atoms (no spectrum) | 4.88 | 16.85 | 37.86 | 14.4 | Audit Table 3 | |

**Valid SOTA, bonus track:**

- Merged CSV: JESTR, 11.85% HR@1.
- Audit (valid): MIST vFRIGID, 53.76 / 65.32 / 74.71 HR@1/5/20.
- Best pure contrastive retriever in the audit: FLARE, 22.66%.

Note that the PubChem-order spectrum-blind baseline (49.98%) sits close to the top valid entries at HR@1.

## De novo, standard (no formula)

| Method | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan | Source |
|---|---|---|---|---|---|---|---|
| Random chemical generation | 0.00 | 28.59 | 0.07 | 0.00 | 25.72 | 0.10 | Paper Table 2 |
| SMILES Transformer | 0.00 | 53.80 | 0.07 | 0.00 | 21.97 | 0.17 | Paper Table 2 |
| SELFIES Transformer | 0.00 | 33.28 | 0.10 | 0.00 | 21.84 | 0.15 | Paper Table 2 |
| MS-BART | 0.0107 (fraction, i.e. 1.07%) | 16.47 | 0.23 | 0.0111 | 15.12 | 0.28 | GitHub CSV (arXiv 2510.20615) |
| MetGenX (database-free) | 0.0250 | - | - | 0.0462 | - | - | Fork PR #24 (unmerged). Card says formula used in beam search, so it is really a bonus-track result. |
| SpectraLLM | Tanimoto 0.1533 only (no accuracy reported) | | | | | | Fork PR #21 (unmerged; "hard fail" per PR #67) |

**GitHub CSV bug:** `results/de_novo.csv` lists the three paper baselines with their *bonus* numbers
(79.39 / 38.88 / 21.11 Top-1 MCES). Paper Table 2's standard rows are 53.80 / 33.28 / 28.59. The audit
(Table 9) lists MS-BART under de novo *bonus*, while the GitHub CSV files it under standard.

## De novo, bonus (formula given)

| Method | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan | Source |
|---|---|---|---|---|---|---|---|
| SMILES Transformer | 0.00 | 79.39 | 0.03 | 0.00 | 52.13 | 0.10 | Paper / CSV |
| SELFIES Transformer | 0.00 | 38.88 | 0.08 | 0.00 | 26.87 | 0.13 | Paper / CSV |
| Random chemical generation | 0.00 | 21.11 | 0.08 | 0.00 | 18.25 | 0.11 | Paper / CSV |
| Spec2Mol | 0.00 | 45.89 | 0.09 | 0.00 | 32.60 | 0.13 | CSV (MADGEN paper) |
| Spec2Mol (DiffMS re-eval) | 0.00 | 37.76 | 0.12 | 0.00 | 29.40 | 0.16 | CSV |
| MIST + MSNovelist | 0.00 | 45.55 | 0.06 | 0.00 | 30.13 | 0.15 | CSV. Audit Table 9: 39.84 / 18.83 MCES |
| MIST + Neuraldecipher | 0.00 | 33.19 | 0.14 | 0.00 | 31.89 | 0.16 | CSV. Audit Table 9: 22.93 / 21.76 MCES |
| OMG (JESTR) | 0.32 | 58.16 | 0.09 | 2.55 | 56.99 | 0.14 | CSV (fractions 0.0032 / 0.0255) |
| OMG (ESP) | 0.85 | 57.74 | 0.11 | 2.82 | 56.77 | 0.15 | CSV |
| MS-BART | 1.07 | 16.47 | 0.23 | 1.11 | 15.12 | 0.28 | Audit Table 9 |
| MADGEN | 1.31 | 27.47 | 0.20 | 1.54 | 16.84 | 0.26 | CSV / Audit |
| FOAM (DiffMS + PubChem seeds) | 1.50 | 12.21 | 0.35 | 10.28 | 6.06 | 0.53 | Audit Table 9 / Fork PR #22. Card notes the ICEBERG used was trained on NIST20. |
| DiffMS | 2.30 | 18.45 (audit: 13.96) | 0.28 | 4.25 | 14.73 (audit: 11.68) | 0.39 | CSV / Audit Table 9 |
| MIST + MolForge† (corrected) | 10.73 | 22.15 | 0.37 | 14.48 | 17.88 | 0.41 | Audit Table 9 |
| **FRIGID** | **18.29** | 13.49 | **0.43** | **22.00** | 11.65 | 0.47 | Audit Table 9 / Fork PR #25. Pretrained on up to 1B SAFE-GPT structures, with ICEBERG-guided inference scaling. |
| MS-GPT | 23.91 | 15.50 | 0.52 | 28.65 | 11.74 | 0.54 | Fork PR #26 only (arXiv 2607.23607, 2026-07-26; after the audit). Card says formula given; pretrained on ~100M SAFE-GPT molecules with only 14-character-InChIKey test exclusion (the audit's §4.1 warns this is insufficient). Uses FRIGID's MIST encoder. |
| *Grey in audit* | | | | | | | |
| MIST + MolForge† (inflated, batch 24) | 31.75 | 12.30 | 0.68 | 40.55 | 9.80 | 0.74 | Audit Table 9 |

**Best valid de novo-bonus:** FRIGID at 18.29% top-1 (audit). MS-GPT reports 23.91% but is
self-reported, unaudited, and pretrained with only exact-match exclusion.

## Simulation (GitHub CSV; mass candidates)

| Method | Cosine | JSS | HR@1 | HR@5 | HR@20 |
|---|---|---|---|---|---|
| Precursor m/z | 0.15 | 0.15 | 0.38 | 1.72 | 7.17 |
| FFN Fingerprint | 0.25 | 0.24 | 8.44 | 21.43 | 38.57 |
| GNN | 0.19 | 0.20 | 3.95 | 11.92 | 26.27 |
| FraGNNet | 0.52 | 0.47 | 46.64 | 72.56 | 83.58 |
| GIF (GPT-4o-mini) | 0.35 | 0.37 | - | - | - |

GIF comes from Fork PR #23 (unmerged; arXiv 2511.09571).

## Simulation bonus (GitHub CSV; formula candidates)

| Method | Cosine | JSS | HR@1 | HR@5 | HR@20 | Source |
|---|---|---|---|---|---|---|
| Precursor m/z | 0.15 | 0.15 | 2.09 | 8.52 | 22.65 | paper |
| FFN Fingerprint | 0.25 | 0.24 | 7.62 | 22.70 | 44.12 | paper |
| GNN | 0.19 | 0.20 | 3.63 | 13.55 | 33.77 | paper |
| FraGNNet | 0.52 | 0.47 | 31.93 | 63.20 | 82.70 | paper |
| MARASON | - | - | 34.03 | 64.04 | 85.39 | arXiv 2502.17874 |
| **ICEBERG** | **0.58** | **0.48** | **45.95** | **75.43** | **91.69** | bioRxiv 10.1101/2025.05.28.656653 |

The README (update 10/27/2025) says ICEBERG has MassSpecGym-compatible weights in `coleygroup/ms-pred`.

## Gaps and uncertainty

- **Coverage.** The GitHub CSVs, fork PRs and audit tables are all we found. Other papers that report
  MassSpecGym numbers but never submitted are not in this compilation. Examples: GLACIER, which
  `docs/comparisons.md` records at 69.69% mass / 48.49% formula "Top-1" (unverified here). The audit
  counts 34 papers in its first-year review.
- **v1.5.** v1.5 (May 2026) changes SMILES canonicalization of queries and candidates. Results computed
  on v1 by models that read SMILES strings are not comparable to v1.5. Graph/fingerprint models should
  be unaffected. No v1.5 leaderboard has been published.
- **Discrepancies.** Several CSV values disagree with the paper (FFN HR@20 standard, FFN HR@5 bonus,
  de novo standard rows). We report both and trust the paper and audit.

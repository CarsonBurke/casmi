# MVP: Learning from All Views: A Multiview Contrastive Framework for Metabolite Annotation

| | |
|---|---|
| Authors, venue, year | Yan Zhou Chen, Soha Hassoun (Tufts, Hassoun lab). bioRxiv preprint posted 2025-11-13, not peer reviewed. CC-BY 4.0 |
| Links | [DOI 10.1101/2025.11.12.688047](https://doi.org/10.1101/2025.11.12.688047) / [code + pretrained models](https://github.com/HassounLab/MVP) / [HF Space demo](https://huggingface.co/spaces/HassounLab/MVP) |
| Full text | [full/mvp.md](full/mvp.md) (hand-checked extract + full PDF text conversion, CC-BY 4.0; Supporting Information with Tables S1-S4 not available) |
| Task | inverse retrieval (contrastive joint embedding, multiview) |
| Input → output | one MS/MS spectrum, or a consensus of several spectra, with formula-annotated peaks (needs precursor formula) + candidate set → candidates ranked by cosine of spectrum and molecule-graph embeddings |

## Claim in one paragraph

MVP extends JESTR's two-view contrastive learning to four views trained jointly with a CMC-style pairwise InfoNCE over all six view pairs:
- molecular graph (GCN)
- Morgan fingerprint (MLP)
- a single spectrum, as formula-annotated peaks in a transformer
- a "consensus spectrum" that merges all spectra of the same molecule

Results on MassSpecGym (Table 2):
- Ranking with the consensus spectrum against the graph (mol-cs): 35.99% rank@1 with mass candidates, 13.96% with formula candidates.
- With a single spectrum (mol-s): 26.37% and 11.10%. That is a large gain over JESTR on the mass track, but slightly below JESTR at rank@1 on the formula track (11.85).

Two main lessons:
- Formula-annotated peaks mostly help separate candidates with different formulas.
- Aggregating spectra before ranking beats ranking each spectrum and then aggregating.

## Method

- Molecule views:
  - JESTR graph featurizer, 3-layer GCN, pooling, then a 2-layer MLP.
  - Binary Morgan fingerprint, 1024 bits, radius 5, through a 3-layer MLP.
- Spectrum views:
  - Peaks annotated with MIST's enumeration given the ground-truth formula (±20 ppm, top 60 peaks).
  - Each peak is a 15-dimensional vector: 14 element counts scaled by the dataset maximum, plus intensity.
  - Encoder: a per-peak 3-layer MLP, then a 2-head transformer.
  - The consensus spectrum is the union of peaks over all spectra of the same molecule, keeping the max intensity for duplicate formulas, in train, val and test.
- Loss (Eq. 1-4): sum over all view pairs of a symmetric InfoNCE, with h = exp(cos / tau), tau = 0.05, in-batch negatives.
  - Adam, lr 7e-5, batch 64, 1,500 epochs.
  - No same-formula hard negatives.
- Ranking views at inference: mol-s, fp-s, mol-cs, fp-cs. The graph views beat the fingerprint views; mol-cs is best (Table S2, not available).
- Rank aggregation alternatives tested: average rank and reciprocal-rank sum over per-spectrum mol-s rankings ("rank-then-aggregate").

## Data

- MassSpecGym only, MCES split. Whole dataset: 194,119 / 19,429 / 17,556 spectra for train / val / test. An [M+H]+ subset (166,479 / 14,692 / 14,066) was also used (Table 1).
- No NIST, NPAtlas, NPASS or HMDB in training.
- The meat case study retrieved candidates from FoodDB, HMDB, MassSpecGym, NIST23 and GNPS Multiplex. This affects the case study only.
- The CFM-ID 4.0 comparison uses CFM-ID's public pretrained model. CFM-ID's own training data is not discussed.

## Results

Table 2 (MassSpecGym test set, ≤256 candidates; brackets are 99.99% bootstrap CIs from 20,000 resamples). Baselines were produced or collected by the authors. MIST and ESP numbers match the MassSpecGym paper; JESTR-NR is JESTR without its regularizer.

| Candidates | Model | rank@1 | rank@5 | rank@20 | MCES@1 |
|---|---|---|---|---|---|
| Mass | MIST | 14.64 (13.82-15.54) | 34.87 | 59.15 | 15.37 |
| Mass | ESP | 10.71 | 24.84 | 42.66 | 35.36 |
| Mass | JESTR | 15.13 | 36.75 | 60.32 | 20.71 |
| Mass | JESTR-NR | 15.60 | 37.47 | 60.55 | 19.98 |
| Mass | MVP (mol-s) | 26.37 (25.25-27.46) | 58.90 | 86.88 | 12.27 |
| Mass | MVP (mol-cs) | 35.99 (34.82-37.20) | 67.97 | 91.92 | 9.32 |
| Formula | MIST | 9.57 (8.88-10.30) | 22.11 | 41.12 | 12.75 |
| Formula | ESP | 11.05 | 27.42 | 52.20 | 16.44 |
| Formula | JESTR | 11.85 (11.06-12.66) | 32.95 | 61.46 | 11.68 |
| Formula | JESTR-NR | 11.82 | 33.48 | 61.46 | 11.71 |
| Formula | MVP (mol-s) | 11.10 (10.37-11.88) | 31.14 | 61.99 | 11.61 |
| Formula | MVP (mol-cs) | 13.96 (13.15-14.83) | 36.88 | 68.12 | 10.37 |

Full CIs for every cell are in [full/mvp.md](full/mvp.md).

Conditioning:
- Every MVP number uses peaks annotated with the ground-truth formula.
- mol-cs additionally merges all test spectra that share the true molecule. This is an oracle grouping: in deployment you would need to know which spectra come from the same compound.
- Note that MassSpecGym in the Wild (Table 3) lists MVP at 13.96 / 36.88 / 68.12 / 10.36 on the formula track, i.e. the consensus (mol-cs) figure.

Other numbers (main text):
- FormSpec vs BinnedSpec (same architecture with a binned-spectrum MLP), mass candidates:
  - mol-s: 26.37 vs 12.29.
  - mol-cs: 35.99 vs 16.63.
  - With formula candidates, BinnedSpec is better at rank@1 when trained on all data. FormSpec wins at higher ranks and on the [M+H]+ subset (values in Table S3, not available).
- View ablation, [M+H]+ subset, mass candidates, mol-s rank@1:
  - 29.73 with all four views vs 25.56 without the fingerprint view.
  - 29.22 for mol-fp-s vs 27.83 for mol-s alone.
  - On the whole dataset there is no consistent benefit from more views.
- Rank-then-aggregate vs aggregate-then-rank: on 1,531 test molecules with exactly three spectra, consensus ranking wins (Figures S5, values not in text).
- CFM-ID 4.0, formula candidates, one spectrum per energy, molecules in CFM-ID's training set excluded:
  - CFM-ID 2.00% (60/3,004) rank@1.
  - MVP consensus of 3 spectra: 13.91% (418/3,004).
  - MVP consensus of all spectra: 14.38% (432/3,004).

## Limitations and caveats

- **Formula leakage on the mass track.** The ground-truth formula is used to annotate peaks, so the mass-track gains (26 to 36%) largely reflect the formula being known. The authors themselves say formula-annotated peaks "help discern candidates of the same mass but different formulae". With formula candidates, single-spectrum MVP is not better than JESTR at rank@1.
- **The consensus view uses oracle grouping by true molecule identity**, applied in the test set too. Its benefit also partly reflects that MassSpecGym molecules have several spectra (median 3) at different energies.
- The authors concede that the formula representation makes the encoders learn "overall chemical composition" rather than structure. They also note the peak normalization fails for unseen elements or counts.
- The Supporting Information was not available, so the per-view table, the ablation tables and the architecture dimensions are unverified here.
- No same-formula negatives are used in training, which likely explains the weak formula-track result.
- In SpecBridge's (withdrawn) Spectraverse and MSnLib runs, MVP scored near random (1.19% and 2.48% R@1). These are third-party numbers from a paper withdrawn for pipeline problems, so they are unreliable either way.

## Relevance to CASMI

- v3_frag already uses three of MVP's ideas:
  - formula/fragment annotations on peaks: our cross head sees annotations
  - a fingerprint view: our molecule tower takes Morgan r3 4096, atom-pair 2048 and torsion 1024 counts alongside a graph transformer
  - a contrastive spectrum-molecule objective
  We go beyond MVP with same-formula decoy CE, which MVP lacks and which is exactly what the formula track needs.
- Since the formula is known for us, MVP's formula-track numbers are the relevant ones: 11.10% single spectrum and 13.96% consensus. These are below FLARE (22.66%), so MVP's architecture is not a target to copy.
- The idea worth testing is the consensus spectrum. CASMI queries can come with several spectra per compound (different collision energies or adducts, or MS2 at several energies); check how our pipeline currently combines them.
  - MVP's evidence: merging peaks (formula-level union, max intensity) and embedding once beats ranking per spectrum and aggregating ranks (Figures S5), and adds about 10 points rank@1 on the mass track and about 3 points on the formula track (Table 2, mol-cs vs mol-s).
  - For us, the identity grouping is legitimate: each CASMI query is one compound. So the oracle caveat does not apply.
  - Action: if we currently score spectra separately and average, try merging the annotated peaks into one consensus input to the spectrum tower and cross head. Alternatively, train with a consensus view as an extra contrastive view, as MVP does.
- The fingerprint-as-extra-view ablation (+4 points on [M+H]+ mass track) supports our fingerprint inputs in the molecule tower. It is not evidence for anything beyond what we already have.
- Code and checkpoints are trained on MassSpecGym only. The GitHub licence was not checked. A T4 can easily run a 3-layer GCN plus a 2-layer transformer.
